//! Pure-Rust, sandboxed DirectWrite (`dwrite.dll`) COM implementation
//! (`IDWriteFactory`, `IDWriteFontCollection`, `IDWriteFontList`, `IDWriteFontFamily`,
//! `IDWriteFont`, `IDWriteLocalizedStrings`, `IDWriteFontFile`, `IDWriteFontFace`,
//! `IDWriteRenderingParams`, `IDWriteTypography`, `IDWriteInlineObject`,
//! `IDWriteTextFormat`, `IDWriteTextLayout`) with a built-from-scratch SFNT
//! (`TTF` / `OTF` / `TTC`) binary parser and UTF-16 text layout engine.
//!
//! Written strictly from public specifications (Microsoft `dwrite.h` / `dwrite_1.h` /
//! `dwrite_2.h` / `dwrite_3.h` and the OpenType / TrueType SFNT specification)
//! using Rust `std` only.

use crate::d3d12_com::{
    Guid, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_OUTOFMEMORY, E_POINTER, IID_IUNKNOWN, S_OK,
};
use crate::win64_os_ext::{default_os_ext, read_guid_unaligned};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

#[path = "dwrite_glyph.rs"]
pub(crate) mod glyph;

const DWRITE_COM_MAGIC: u64 = 0x414C_4457_5249_5445;
const MIN_VALID_GUEST_PTR: usize = 0x10000;

fn dwrite_trace_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("AL_DWRITE_TRACE")
            .ok()
            .is_some_and(|v| !matches!(v.trim(), "" | "0" | "false" | "FALSE"))
    })
}

fn format_guid(g: &Guid) -> String {
    format!(
        "{:08x}-{:04x}-{:04x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        g.data1,
        g.data2,
        g.data3,
        g.data4[0],
        g.data4[1],
        g.data4[2],
        g.data4[3],
        g.data4[4],
        g.data4[5],
        g.data4[6],
        g.data4[7],
    )
}

/// Maximum font file size accepted by the SFNT parser (64 MiB).
pub const DWRITE_MAX_FONT_BYTES: usize = 64 * 1024 * 1024;
/// Maximum number of faces allowed in a TrueType Collection (`ttcf`).
pub const DWRITE_MAX_TTC_FACES: u32 = 256;
/// Maximum number of SFNT tables allowed in a single font face.
pub const DWRITE_MAX_SFNT_TABLES: u16 = 256;
/// Maximum number of `name` records parsed from a single `name` table.
pub const DWRITE_MAX_NAME_RECORDS: u16 = 4096;
/// Maximum number of `cmap` segments/groups parsed from a single subtable.
pub const DWRITE_MAX_CMAP_SEGMENTS: usize = 65_536;
/// Maximum UTF-16 code units accepted by `CreateTextLayout`.
pub const DWRITE_MAX_TEXT_UNITS: usize = 1_048_576;
/// Maximum font files scanned during system font discovery.
const MAX_SYSTEM_FONT_FILES: usize = 1024;
/// Maximum directory recursion depth during system font discovery.
const MAX_SYSTEM_FONT_DEPTH: usize = 6;
/// Maximum `name` table size read during lightweight header scanning (256 KiB).
const MAX_SYSTEM_FONT_NAME_TABLE_BYTES: usize = 256 * 1024;
/// Maximum `cmap` table size read lazily for `HasCharacter` checks (8 MiB).
const MAX_SYSTEM_FONT_CMAP_BYTES: usize = 8 * 1024 * 1024;
/// Maximum faces indexed from a single `.ttc` collection during discovery.
const MAX_TTC_DISCOVERY_FACES: u32 = 64;

// ---- HRESULT Constants (`winerror.h` / `dwrite.h`) ----

pub const S_FALSE: i32 = 1;
pub const E_NOT_SUFFICIENT_BUFFER: i32 = 0x8007_007Au32 as i32;
pub const DWRITE_E_FILEFORMAT: i32 = 0x8898_5000u32 as i32;
pub const DWRITE_E_UNEXPECTED: i32 = 0x8898_5001u32 as i32;
pub const DWRITE_E_NOFONT: i32 = 0x8898_5002u32 as i32;
pub const DWRITE_E_FILENOTFOUND: i32 = 0x8898_5003u32 as i32;
pub const DWRITE_E_FILEACCESS: i32 = 0x8898_5004u32 as i32;
pub const DWRITE_E_ALREADYREGISTERED: i32 = 0x8898_5006u32 as i32;
pub const DWRITE_E_UNSUPPORTEDOPERATION: i32 = 0x8898_5008u32 as i32;
pub const DWRITE_E_NOCOLOR: i32 = 0x8898_500Cu32 as i32;

// ---- DirectWrite Interface GUIDs (`dwrite.h` / `dwrite_1.h` / `dwrite_2.h` / `dwrite_3.h`) ----

/// `IID_IDWriteFactory` (`b859ee5a-d838-4b5b-a2e8-1adc7d93db48`).
pub const IID_IDWRITE_FACTORY: Guid = Guid::new(
    0xb859_ee5a,
    0xd838,
    0x4b5b,
    [0xa2, 0xe8, 0x1a, 0xdc, 0x7d, 0x93, 0xdb, 0x48],
);
/// `IID_IDWriteFactory1` (`30572f99-dac6-41db-a16e-0486307e606a`).
pub const IID_IDWRITE_FACTORY1: Guid = Guid::new(
    0x3057_2f99,
    0xdac6,
    0x41db,
    [0xa1, 0x6e, 0x04, 0x86, 0x30, 0x7e, 0x60, 0x6a],
);
/// `IID_IDWriteFactory2` (`0439fc60-ca44-4994-8dee-3a9af7b732ec`).
pub const IID_IDWRITE_FACTORY2: Guid = Guid::new(
    0x0439_fc60,
    0xca44,
    0x4994,
    [0x8d, 0xee, 0x3a, 0x9a, 0xf7, 0xb7, 0x32, 0xec],
);
/// `IID_IDWriteFactory3` (`9a1b41c3-d3bb-466a-87fc-fe67556a3b65`).
pub const IID_IDWRITE_FACTORY3: Guid = Guid::new(
    0x9a1b_41c3,
    0xd3bb,
    0x466a,
    [0x87, 0xfc, 0xfe, 0x67, 0x55, 0x6a, 0x3b, 0x65],
);
/// `IID_IDWriteFactory4` (`4b0b5bd3-0797-4549-8ac5-fe915cc53856`).
pub const IID_IDWRITE_FACTORY4: Guid = Guid::new(
    0x4b0b_5bd3,
    0x0797,
    0x4549,
    [0x8a, 0xc5, 0xfe, 0x91, 0x5c, 0xc5, 0x38, 0x56],
);
/// `IID_IDWriteFactory5` (`958db99a-be2a-4f09-af7d-65189803d1d3`).
pub const IID_IDWRITE_FACTORY5: Guid = Guid::new(
    0x958d_b99a,
    0xbe2a,
    0x4f09,
    [0xaf, 0x7d, 0x65, 0x18, 0x98, 0x03, 0xd1, 0xd3],
);
/// `IID_IDWriteFontCollection` (`a84cee02-3eea-4eee-a827-87c1a02a0fcc`).
pub const IID_IDWRITE_FONT_COLLECTION: Guid = Guid::new(
    0xa84c_ee02,
    0x3eea,
    0x4eee,
    [0xa8, 0x27, 0x87, 0xc1, 0xa0, 0x2a, 0x0f, 0xcc],
);
/// `IID_IDWriteFontCollection1` (`53585141-d9f8-4095-8321-d73cf6bd116c`).
pub const IID_IDWRITE_FONT_COLLECTION1: Guid = Guid::new(
    0x5358_5141,
    0xd9f8,
    0x4095,
    [0x83, 0x21, 0xd7, 0x3c, 0xf6, 0xbd, 0x11, 0x6c],
);
/// `IID_IDWriteFontSet` (`53585141-d9f8-4095-8321-d73cf6bd116b`).
pub const IID_IDWRITE_FONT_SET: Guid = Guid::new(
    0x5358_5141,
    0xd9f8,
    0x4095,
    [0x83, 0x21, 0xd7, 0x3c, 0xf6, 0xbd, 0x11, 0x6b],
);
/// `IID_IDWriteFontSetBuilder` (`2f642afe-9c68-4f40-b8be-457401afcb3d`).
pub const IID_IDWRITE_FONT_SET_BUILDER: Guid = Guid::new(
    0x2f64_2afe,
    0x9c68,
    0x4f40,
    [0xb8, 0xbe, 0x45, 0x74, 0x01, 0xaf, 0xcb, 0x3d],
);
/// `IID_IDWriteFontSetBuilder1` (`3ff7715f-3cdc-4dc6-9b72-ec5621dccafd`).
pub const IID_IDWRITE_FONT_SET_BUILDER1: Guid = Guid::new(
    0x3ff7_715f,
    0x3cdc,
    0x4dc6,
    [0x9b, 0x72, 0xec, 0x56, 0x21, 0xdc, 0xca, 0xfd],
);
/// `IID_IDWriteFontFaceReference` (`5e7fa7ca-dde3-424c-89f0-9fcd6fed58cd`).
pub const IID_IDWRITE_FONT_FACE_REFERENCE: Guid = Guid::new(
    0x5e7f_a7ca,
    0xdde3,
    0x424c,
    [0x89, 0xf0, 0x9f, 0xcd, 0x6f, 0xed, 0x58, 0xcd],
);
/// `IID_IDWriteInMemoryFontFileLoader` (`dc102f47-a12d-4b1c-822d-9e117e33043f`).
pub const IID_IDWRITE_IN_MEMORY_FONT_FILE_LOADER: Guid = Guid::new(
    0xdc10_2f47,
    0xa12d,
    0x4b1c,
    [0x82, 0x2d, 0x9e, 0x11, 0x7e, 0x33, 0x04, 0x3f],
);
/// `IID_IDWriteStringList` (`cfee3140-1157-47ca-8b85-31bfcf3f2d0e`).
pub const IID_IDWRITE_STRING_LIST: Guid = Guid::new(
    0xcfee_3140,
    0x1157,
    0x47ca,
    [0x8b, 0x85, 0x31, 0xbf, 0xcf, 0x3f, 0x2d, 0x0e],
);
/// `IID_IDWriteFontDownloadQueue` (`b71e6052-5aea-4fa3-832e-f60d431f7e91`).
pub const IID_IDWRITE_FONT_DOWNLOAD_QUEUE: Guid = Guid::new(
    0xb71e_6052,
    0x5aea,
    0x4fa3,
    [0x83, 0x2e, 0xf6, 0x0d, 0x43, 0x1f, 0x7e, 0x91],
);
/// `IID_IDWriteFontFallbackBuilder` (`fd882d06-8aba-4fb8-b849-8be8b73e14de`).
pub const IID_IDWRITE_FONT_FALLBACK_BUILDER: Guid = Guid::new(
    0xfd88_2d06,
    0x8aba,
    0x4fb8,
    [0xb8, 0x49, 0x8b, 0xe8, 0xb7, 0x3e, 0x14, 0xde],
);
/// `IID_IDWriteFontList` (`1a0d8438-1d97-4ec1-aef9-a2fb86ed6acb`).
pub const IID_IDWRITE_FONT_LIST: Guid = Guid::new(
    0x1a0d_8438,
    0x1d97,
    0x4ec1,
    [0xae, 0xf9, 0xa2, 0xfb, 0x86, 0xed, 0x6a, 0xcb],
);
/// `IID_IDWriteFontFamily` (`da20d8ef-812a-4c43-9802-62ec4abd7add`, `dwrite.h`).
pub const IID_IDWRITE_FONT_FAMILY: Guid = Guid::new(
    0xda20_d8ef,
    0x812a,
    0x4c43,
    [0x98, 0x02, 0x62, 0xec, 0x4a, 0xbd, 0x7a, 0xdd],
);
/// `IID_IDWriteFontFamily1` (`da20d8ef-812a-4c43-9802-62ec4abd7adf`, `dwrite_3.h`).
pub const IID_IDWRITE_FONT_FAMILY1: Guid = Guid::new(
    0xda20_d8ef,
    0x812a,
    0x4c43,
    [0x98, 0x02, 0x62, 0xec, 0x4a, 0xbd, 0x7a, 0xdf],
);
/// `IID_IDWriteFont` (`acd16696-8c14-4f5d-877e-fe3fc1d32737`).
pub const IID_IDWRITE_FONT: Guid = Guid::new(
    0xacd1_6696,
    0x8c14,
    0x4f5d,
    [0x87, 0x7e, 0xfe, 0x3f, 0xc1, 0xd3, 0x27, 0x37],
);
/// `IID_IDWriteLocalizedStrings` (`08256209-099a-4b34-b86d-c22b110e7771`).
pub const IID_IDWRITE_LOCALIZED_STRINGS: Guid = Guid::new(
    0x0825_6209,
    0x099a,
    0x4b34,
    [0xb8, 0x6d, 0xc2, 0x2b, 0x11, 0x0e, 0x77, 0x71],
);
/// `IID_IDWriteFontFile` (`739d886a-cef5-47dc-8769-1a8b41bebbb0`).
pub const IID_IDWRITE_FONT_FILE: Guid = Guid::new(
    0x739d_886a,
    0xcef5,
    0x47dc,
    [0x87, 0x69, 0x1a, 0x8b, 0x41, 0xbe, 0xbb, 0xb0],
);
/// `IID_IDWriteFontFileLoader` (`727cad4e-d6af-4c9e-8a08-d695b11caa49`).
pub const IID_IDWRITE_FONT_FILE_LOADER: Guid = Guid::new(
    0x727c_ad4e,
    0xd6af,
    0x4c9e,
    [0x8a, 0x08, 0xd6, 0x95, 0xb1, 0x1c, 0xaa, 0x49],
);
/// `IID_IDWriteLocalFontFileLoader` (`b2d9f3ec-c9fe-4a11-a2ec-d86208f7c0a2`).
pub const IID_IDWRITE_LOCAL_FONT_FILE_LOADER: Guid = Guid::new(
    0xb2d9_f3ec,
    0xc9fe,
    0x4a11,
    [0xa2, 0xec, 0xd8, 0x62, 0x08, 0xf7, 0xc0, 0xa2],
);
/// `IID_IDWriteFontFileStream` (`6d4865fe-0ab8-4d91-8f62-5dd6be34a3e0`).
pub const IID_IDWRITE_FONT_FILE_STREAM: Guid = Guid::new(
    0x6d48_65fe,
    0x0ab8,
    0x4d91,
    [0x8f, 0x62, 0x5d, 0xd6, 0xbe, 0x34, 0xa3, 0xe0],
);
/// `IID_IDWriteFontFace` (`5f49804d-7024-4d43-bfa9-d25984f53849`).
pub const IID_IDWRITE_FONT_FACE: Guid = Guid::new(
    0x5f49_804d,
    0x7024,
    0x4d43,
    [0xbf, 0xa9, 0xd2, 0x59, 0x84, 0xf5, 0x38, 0x49],
);
/// `IID_IDWriteFontFace1` (`a71efdb4-9fdb-4838-ad90-cfc3be8c3daf`).
pub const IID_IDWRITE_FONT_FACE1: Guid = Guid::new(
    0xa71e_fdb4,
    0x9fdb,
    0x4838,
    [0xad, 0x90, 0xcf, 0xc3, 0xbe, 0x8c, 0x3d, 0xaf],
);
/// `IID_IDWriteFontFace2` (`d8b768ff-64bc-4e66-982b-ec8e87f693f7`).
pub const IID_IDWRITE_FONT_FACE2: Guid = Guid::new(
    0xd8b7_68ff,
    0x64bc,
    0x4e66,
    [0x98, 0x2b, 0xec, 0x8e, 0x87, 0xf6, 0x93, 0xf7],
);
/// `IID_IDWriteFontFace3` (`d37d7598-09be-4222-a236-2081341cc1f2`).
pub const IID_IDWRITE_FONT_FACE3: Guid = Guid::new(
    0xd37d_7598,
    0x09be,
    0x4222,
    [0xa2, 0x36, 0x20, 0x81, 0x34, 0x1c, 0xc1, 0xf2],
);
/// `IID_IDWriteRenderingParams` (`2f0da53a-2add-47cd-82ee-d9ec34688e75`).
pub const IID_IDWRITE_RENDERING_PARAMS: Guid = Guid::new(
    0x2f0d_a53a,
    0x2add,
    0x47cd,
    [0x82, 0xee, 0xd9, 0xec, 0x34, 0x68, 0x8e, 0x75],
);
/// `IID_IDWriteRenderingParams1` (`94413cf4-a6fc-4248-8b50-6674348fcad3`).
pub const IID_IDWRITE_RENDERING_PARAMS1: Guid = Guid::new(
    0x9441_3cf4,
    0xa6fc,
    0x4248,
    [0x8b, 0x50, 0x66, 0x74, 0x34, 0x8f, 0xca, 0xd3],
);
/// `IID_IDWriteRenderingParams2` (`f9d711c3-9777-40ae-87e8-3e5af9bf0948`).
pub const IID_IDWRITE_RENDERING_PARAMS2: Guid = Guid::new(
    0xf9d7_11c3,
    0x9777,
    0x40ae,
    [0x87, 0xe8, 0x3e, 0x5a, 0xf9, 0xbf, 0x09, 0x48],
);
/// `IID_IDWriteRenderingParams3` (`b7924baa-391b-412a-8c5c-e44cc2d867dc`).
pub const IID_IDWRITE_RENDERING_PARAMS3: Guid = Guid::new(
    0xb792_4baa,
    0x391b,
    0x412a,
    [0x8c, 0x5c, 0xe4, 0x4c, 0xc2, 0xd8, 0x67, 0xdc],
);
/// `IID_IDWriteTypography` (`55f1112b-1dc2-4b3c-9541-f46894ed85b6`).
pub const IID_IDWRITE_TYPOGRAPHY: Guid = Guid::new(
    0x55f1_112b,
    0x1dc2,
    0x4b3c,
    [0x95, 0x41, 0xf4, 0x68, 0x94, 0xed, 0x85, 0xb6],
);
/// `IID_IDWriteInlineObject` (`8339fde3-106f-47ab-8373-1c6295eb10b3`).
pub const IID_IDWRITE_INLINE_OBJECT: Guid = Guid::new(
    0x8339_fde3,
    0x106f,
    0x47ab,
    [0x83, 0x73, 0x1c, 0x62, 0x95, 0xeb, 0x10, 0xb3],
);
/// `IID_IDWriteTextFormat` (`9c906818-31d7-4fd3-a151-7c5e225db55a`).
pub const IID_IDWRITE_TEXT_FORMAT: Guid = Guid::new(
    0x9c90_6818,
    0x31d7,
    0x4fd3,
    [0xa1, 0x51, 0x7c, 0x5e, 0x22, 0x5d, 0xb5, 0x5a],
);
/// `IID_IDWriteTextFormat1` (`5f174b49-0d8b-4cfb-8bca-f1cce9d06c67`).
pub const IID_IDWRITE_TEXT_FORMAT1: Guid = Guid::new(
    0x5f17_4b49,
    0x0d8b,
    0x4cfb,
    [0x8b, 0xca, 0xf1, 0xcc, 0xe9, 0xd0, 0x6c, 0x67],
);
/// `IID_IDWriteTextLayout` (`53737037-6d14-410b-9bfe-0b182bb70961`).
pub const IID_IDWRITE_TEXT_LAYOUT: Guid = Guid::new(
    0x5373_7037,
    0x6d14,
    0x410b,
    [0x9b, 0xfe, 0x0b, 0x18, 0x2b, 0xb7, 0x09, 0x61],
);
/// `IID_IDWriteGlyphRunAnalysis` (`7d97dbf7-e085-42d4-81e3-6a883bded118`).
pub const IID_IDWRITE_GLYPH_RUN_ANALYSIS: Guid = Guid::new(
    0x7d97_dbf7,
    0xe085,
    0x42d4,
    [0x81, 0xe3, 0x6a, 0x88, 0x3b, 0xde, 0xd1, 0x18],
);
/// `IID_IDWriteFontFallback` (`efa008f9-f7a1-48bf-b05c-f224713cc0ff`).
pub const IID_IDWRITE_FONT_FALLBACK: Guid = Guid::new(
    0xefa0_08f9,
    0xf7a1,
    0x48bf,
    [0xb0, 0x5c, 0xf2, 0x24, 0x71, 0x3c, 0xc0, 0xff],
);

pub const DWRITE_TEXTURE_ALIASED_1X1: u32 = 0;
pub const DWRITE_TEXTURE_CLEARTYPE_3X1: u32 = 1;
const DWRITE_MAX_ANALYSIS_GLYPHS: usize = 4096;
const DWRITE_MAX_ANALYSIS_PIXELS: usize = 16 * 1024 * 1024;
const DWRITE_MAX_IN_MEMORY_FONT_FILES: usize = 4096;
const DWRITE_MAX_FALLBACK_MAPPINGS: usize = 4096;

// ---- DirectWrite Enums & ABI Structs (`dwrite.h`) ----

pub const DWRITE_FACTORY_TYPE_SHARED: u32 = 0;
pub const DWRITE_FACTORY_TYPE_ISOLATED: u32 = 1;

pub const DWRITE_FONT_FILE_TYPE_UNKNOWN: u32 = 0;
pub const DWRITE_FONT_FILE_TYPE_CFF: u32 = 1;
pub const DWRITE_FONT_FILE_TYPE_TRUETYPE: u32 = 2;
pub const DWRITE_FONT_FILE_TYPE_OPENTYPE_COLLECTION: u32 = 3;

pub const DWRITE_FONT_FACE_TYPE_CFF: u32 = 0;
pub const DWRITE_FONT_FACE_TYPE_TRUETYPE: u32 = 1;
pub const DWRITE_FONT_FACE_TYPE_OPENTYPE_COLLECTION: u32 = 2;
pub const DWRITE_FONT_FACE_TYPE_UNKNOWN: u32 = 6;

pub const DWRITE_FONT_WEIGHT_NORMAL: u32 = 400;
pub const DWRITE_FONT_WEIGHT_BOLD: u32 = 700;

pub const DWRITE_FONT_STYLE_NORMAL: u32 = 0;
pub const DWRITE_FONT_STYLE_OBLIQUE: u32 = 1;
pub const DWRITE_FONT_STYLE_ITALIC: u32 = 2;

pub const DWRITE_FONT_STRETCH_NORMAL: u32 = 5;

pub const DWRITE_TEXT_ALIGNMENT_LEADING: u32 = 0;
pub const DWRITE_TEXT_ALIGNMENT_TRAILING: u32 = 1;
pub const DWRITE_TEXT_ALIGNMENT_CENTER: u32 = 2;
pub const DWRITE_TEXT_ALIGNMENT_JUSTIFIED: u32 = 3;

pub const DWRITE_PARAGRAPH_ALIGNMENT_NEAR: u32 = 0;
pub const DWRITE_PARAGRAPH_ALIGNMENT_FAR: u32 = 1;
pub const DWRITE_PARAGRAPH_ALIGNMENT_CENTER: u32 = 2;

pub const DWRITE_WORD_WRAPPING_WRAP: u32 = 0;
pub const DWRITE_WORD_WRAPPING_NO_WRAP: u32 = 1;
pub const DWRITE_WORD_WRAPPING_EMERGENCY_BREAK: u32 = 2;
pub const DWRITE_WORD_WRAPPING_WHOLE_WORD: u32 = 3;
pub const DWRITE_WORD_WRAPPING_CHARACTER: u32 = 4;

pub const DWRITE_LINE_SPACING_METHOD_DEFAULT: u32 = 0;
pub const DWRITE_LINE_SPACING_METHOD_UNIFORM: u32 = 1;
pub const DWRITE_LINE_SPACING_METHOD_PROPORTIONAL: u32 = 2;

pub const DWRITE_TRIMMING_GRANULARITY_NONE: u32 = 0;
pub const DWRITE_TRIMMING_GRANULARITY_CHARACTER: u32 = 1;
pub const DWRITE_TRIMMING_GRANULARITY_WORD: u32 = 2;

pub const DWRITE_PIXEL_GEOMETRY_RGB: u32 = 1;
pub const DWRITE_RENDERING_MODE_DEFAULT: u32 = 0;
pub const DWRITE_RENDERING_MODE_NATURAL: u32 = 4;

pub const DWRITE_LOCALITY_REMOTE: u32 = 0;
pub const DWRITE_LOCALITY_PARTIAL: u32 = 1;
pub const DWRITE_LOCALITY_LOCAL: u32 = 2;

pub const DWRITE_CONTAINER_TYPE_UNKNOWN: u32 = 0;
pub const DWRITE_CONTAINER_TYPE_WOFF: u32 = 1;
pub const DWRITE_CONTAINER_TYPE_WOFF2: u32 = 2;

pub const DWRITE_FONT_PROPERTY_ID_NONE: u32 = 0;
pub const DWRITE_FONT_PROPERTY_ID_WEIGHT_STRETCH_STYLE_FAMILY_NAME: u32 = 1;
pub const DWRITE_FONT_PROPERTY_ID_TYPOGRAPHIC_FAMILY_NAME: u32 = 2;
pub const DWRITE_FONT_PROPERTY_ID_WEIGHT_STRETCH_STYLE_FACE_NAME: u32 = 3;
pub const DWRITE_FONT_PROPERTY_ID_FULL_NAME: u32 = 4;
pub const DWRITE_FONT_PROPERTY_ID_WIN32_FAMILY_NAME: u32 = 5;
pub const DWRITE_FONT_PROPERTY_ID_POSTSCRIPT_NAME: u32 = 6;
pub const DWRITE_FONT_PROPERTY_ID_WEIGHT: u32 = 10;
pub const DWRITE_FONT_PROPERTY_ID_STRETCH: u32 = 11;
pub const DWRITE_FONT_PROPERTY_ID_STYLE: u32 = 12;
pub const DWRITE_FONT_PROPERTY_ID_TYPOGRAPHIC_FACE_NAME: u32 = 13;

/// `DWRITE_FONT_PROPERTY` (`dwrite_3.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DwriteFontProperty {
    pub property_id: u32,
    pub property_value: *const u16,
    pub locale_name: *const u16,
}

/// `DWRITE_FONT_METRICS1` (`dwrite_1.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DwriteFontMetrics1 {
    pub design_units_per_em: u16,
    pub ascent: u16,
    pub descent: u16,
    pub line_gap: i16,
    pub cap_height: u16,
    pub x_height: u16,
    pub underline_position: i16,
    pub underline_thickness: u16,
    pub strikethrough_position: i16,
    pub strikethrough_thickness: u16,
    pub glyph_box_left: i16,
    pub glyph_box_top: i16,
    pub glyph_box_right: i16,
    pub glyph_box_bottom: i16,
    pub subscript_position_x: i16,
    pub subscript_position_y: i16,
    pub subscript_size_x: i16,
    pub subscript_size_y: i16,
    pub superscript_position_x: i16,
    pub superscript_position_y: i16,
    pub superscript_size_x: i16,
    pub superscript_size_y: i16,
    pub has_typographic_metrics: i32,
}

/// `DWRITE_CARET_METRICS` (`dwrite_1.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DwriteCaretMetrics {
    pub slope_rise: i16,
    pub slope_run: i16,
    pub offset: i16,
}

/// `DWRITE_UNICODE_RANGE` (`dwrite_1.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DwriteUnicodeRange {
    pub first: u32,
    pub last: u32,
}

/// `DWRITE_PANOSE` (`dwrite_1.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DwritePanose {
    pub values: [u8; 10],
}

/// `DWRITE_COLOR_F` (`dwrite_2.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DwriteColorF {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

/// Win32 `FILETIME`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DwriteFileTime {
    pub low_date_time: u32,
    pub high_date_time: u32,
}

/// Builds a 4-byte OpenType table tag (`DWRITE_MAKE_OPENTYPE_TAG`).
#[must_use]
pub const fn dwrite_make_opentype_tag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    u32::from_le_bytes([a, b, c, d])
}

/// `DWRITE_FONT_METRICS` (`dwrite.h`, 20 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DwriteFontMetrics {
    pub design_units_per_em: u16,
    pub ascent: u16,
    pub descent: u16,
    pub line_gap: i16,
    pub cap_height: u16,
    pub x_height: u16,
    pub underline_position: i16,
    pub underline_thickness: u16,
    pub strikethrough_position: i16,
    pub strikethrough_thickness: u16,
}

/// `DWRITE_GLYPH_METRICS` (`dwrite.h`, 28 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DwriteGlyphMetrics {
    pub left_side_bearing: i32,
    pub advance_width: u32,
    pub right_side_bearing: i32,
    pub top_side_bearing: i32,
    pub advance_height: u32,
    pub bottom_side_bearing: i32,
    pub vertical_origin_y: i32,
}

/// `DWRITE_TEXT_RANGE` (`dwrite.h`, 8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DwriteTextRange {
    pub start_position: u32,
    pub length: u32,
}

/// `DWRITE_TRIMMING` (`dwrite.h`, 12 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DwriteTrimming {
    pub granularity: u32,
    pub delimiter: u32,
    pub delimiter_count: u32,
}

/// `DWRITE_TEXT_METRICS` (`dwrite.h`, 36 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DwriteTextMetrics {
    pub left: f32,
    pub top: f32,
    pub width: f32,
    pub width_including_trailing_whitespace: f32,
    pub height: f32,
    pub layout_width: f32,
    pub layout_height: f32,
    pub max_bidi_reordering_depth: u32,
    pub line_count: u32,
}

/// `DWRITE_LINE_METRICS` (`dwrite.h`, 24 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DwriteLineMetrics {
    pub length: u32,
    pub trailing_whitespace_length: u32,
    pub newline_length: u32,
    pub height: f32,
    pub baseline: f32,
    pub is_trimmed: i32,
}

/// `DWRITE_OVERHANG_METRICS` (`dwrite.h`, 16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DwriteOverhangMetrics {
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
}

/// `DWRITE_CLUSTER_METRICS` (`dwrite.h`, 8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DwriteClusterMetrics {
    pub width: f32,
    pub length: u16,
    /// Bit 0: canWrapLineAfter, Bit 1: isWhitespace, Bit 2: isNewline, Bit 3: isSoftHyphen, Bit 4: isRightToLeft.
    pub flags: u16,
}

/// `DWRITE_HIT_TEST_METRICS` (`dwrite.h`, 36 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DwriteHitTestMetrics {
    pub text_position: u32,
    pub length: u32,
    pub left: f32,
    pub top: f32,
    pub width: f32,
    pub height: f32,
    pub bidi_level: u32,
    pub is_text: i32,
    pub is_trimmed: i32,
}

/// `DWRITE_MATRIX` (`dwrite.h`, 24 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DwriteMatrix {
    pub m11: f32,
    pub m12: f32,
    pub m21: f32,
    pub m22: f32,
    pub dx: f32,
    pub dy: f32,
}

impl Default for DwriteMatrix {
    fn default() -> Self {
        Self {
            m11: 1.0,
            m12: 0.0,
            m21: 0.0,
            m22: 1.0,
            dx: 0.0,
            dy: 0.0,
        }
    }
}

/// `DWRITE_FONT_FEATURE` (`dwrite.h`, 8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DwriteFontFeature {
    pub name_tag: u32,
    pub parameter: u32,
}

/// `DWRITE_INLINE_OBJECT_METRICS` (`dwrite.h`, 16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DwriteInlineObjectMetrics {
    pub width: f32,
    pub height: f32,
    pub baseline: f32,
    pub supports_sideways: i32,
}

/// `DWRITE_GLYPH_OFFSET` (`dwrite.h`, 8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DwriteGlyphOffset {
    pub advance_offset: f32,
    pub ascender_offset: f32,
}

/// `DWRITE_GLYPH_RUN` (`dwrite.h`, 48 bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DwriteGlyphRun {
    pub font_face: *mut c_void,
    pub font_em_size: f32,
    pub glyph_count: u32,
    pub glyph_indices: *const u16,
    pub glyph_advances: *const f32,
    pub glyph_offsets: *const DwriteGlyphOffset,
    pub is_sideways: i32,
    pub bidi_level: u32,
}

/// `DWRITE_GLYPH_RUN_DESCRIPTION` (`dwrite.h`, 40 bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DwriteGlyphRunDescription {
    pub locale_name: *const u16,
    pub string: *const u16,
    pub string_length: u32,
    pub cluster_map: *const u16,
    pub text_position: u32,
}

/// `DWRITE_UNDERLINE` (`dwrite.h`, 40 bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DwriteUnderline {
    pub width: f32,
    pub thickness: f32,
    pub offset: f32,
    pub run_height: f32,
    pub reading_direction: u32,
    pub flow_direction: u32,
    pub locale_name: *const u16,
    pub measuring_mode: u32,
}

/// `DWRITE_STRIKETHROUGH` (`dwrite.h`, 40 bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DwriteStrikethrough {
    pub width: f32,
    pub thickness: f32,
    pub offset: f32,
    pub reading_direction: u32,
    pub flow_direction: u32,
    pub locale_name: *const u16,
    pub measuring_mode: u32,
}

/// Win32 `RECT` used by `IDWriteGlyphRunAnalysis` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DwriteRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

/// `D2D1_POINT_2F` layout used by `IDWriteGeometrySink` (8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct DwritePoint2F {
    x: f32,
    y: f32,
}

/// `D2D1_BEZIER_SEGMENT` layout used by `IDWriteGeometrySink::AddBeziers` (24 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct DwriteBezierSegment {
    point1: DwritePoint2F,
    point2: DwritePoint2F,
    point3: DwritePoint2F,
}

// ---- Pointer & String Helpers ----

#[cfg(target_arch = "x86_64")]
const MAX_VALID_GUEST_PTR: usize = 0x0000_7FFF_FFFF_FFFF;
#[cfg(not(target_arch = "x86_64"))]
const MAX_VALID_GUEST_PTR: usize = usize::MAX;

const MAX_DWRITE_FONT_SIZE: f32 = 16_384.0;
const MAX_DWRITE_GLYPH_INDICES_BATCH: u32 = 65_536;
const DWRITE_MAX_TEXT_RANGE_OVERRIDES: usize = 4_096;

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    let addr = ptr as usize;
    (MIN_VALID_GUEST_PTR..=MAX_VALID_GUEST_PTR).contains(&addr)
}

#[inline]
fn is_valid_guest_mut_ptr<T>(ptr: *mut T) -> bool {
    let addr = ptr as usize;
    (MIN_VALID_GUEST_PTR..=MAX_VALID_GUEST_PTR).contains(&addr)
}

#[inline]
fn is_valid_slice_range<T>(ptr: *const T, count: usize) -> bool {
    if count == 0 {
        return true;
    }
    let addr = ptr as usize;
    if !(MIN_VALID_GUEST_PTR..=MAX_VALID_GUEST_PTR).contains(&addr) {
        return false;
    }
    let Some(byte_len) = count.checked_mul(std::mem::size_of::<T>()) else {
        return false;
    };
    if byte_len > isize::MAX as usize {
        return false;
    }
    let Some(last) = addr.checked_add(byte_len.saturating_sub(1)) else {
        return false;
    };
    last <= MAX_VALID_GUEST_PTR
}

#[inline]
fn is_valid_mut_slice_range<T>(ptr: *mut T, count: usize) -> bool {
    is_valid_slice_range(ptr.cast_const(), count)
}

unsafe fn read_wstr_bounded(ptr: *const u16, max_units: usize) -> Option<String> {
    if !is_valid_guest_ptr(ptr) || max_units == 0 {
        return None;
    }
    let base = ptr as usize;
    let mut units = Vec::new();
    for i in 0..max_units {
        let addr = i.checked_mul(2).and_then(|off| base.checked_add(off))?;
        let p = addr as *const u16;
        if !is_valid_slice_range(p, 1) {
            return None;
        }
        let u = unsafe { ptr::read_unaligned(p) };
        if u == 0 {
            return Some(String::from_utf16_lossy(&units));
        }
        units.push(u);
    }
    Some(String::from_utf16_lossy(&units))
}

fn add_ref_saturating(rc: &AtomicU32) -> u32 {
    let mut cur = rc.load(Ordering::Relaxed);
    loop {
        if cur == 0 {
            return 0;
        }
        if cur == u32::MAX {
            return u32::MAX;
        }
        let next = cur + 1;
        match rc.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return next,
            Err(observed) => cur = observed,
        }
    }
}

unsafe fn write_wide_str_buf(s: &str, buf: *mut u16, size: u32) -> i32 {
    if !is_valid_guest_mut_ptr(buf) {
        return E_POINTER;
    }
    let units: Vec<u16> = s.encode_utf16().collect();
    let Some(needed) = units.len().checked_add(1) else {
        return E_OUTOFMEMORY;
    };
    if size == 0 || (size as usize) < needed {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    if !is_valid_mut_slice_range(buf, needed) {
        return E_INVALIDARG;
    }
    for (idx, u) in units.iter().copied().enumerate() {
        unsafe { ptr::write_unaligned(buf.add(idx), u) };
    }
    unsafe { ptr::write_unaligned(buf.add(units.len()), 0) };
    S_OK
}

// ---- Pure-Rust SFNT (`TTF` / `OTF` / `TTC`) Binary Parser ----

#[derive(Clone, Copy)]
struct BeReader<'a> {
    data: &'a [u8],
}

impl<'a> BeReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data }
    }

    #[inline]
    fn slice(&self, off: usize, len: usize) -> Result<&'a [u8], i32> {
        let end = off.checked_add(len).ok_or(DWRITE_E_FILEFORMAT)?;
        self.data.get(off..end).ok_or(DWRITE_E_FILEFORMAT)
    }

    #[inline]
    fn u16(&self, off: usize) -> Result<u16, i32> {
        let s = self.slice(off, 2)?;
        Ok(u16::from_be_bytes([s[0], s[1]]))
    }

    #[inline]
    fn i16(&self, off: usize) -> Result<i16, i32> {
        let s = self.slice(off, 2)?;
        Ok(i16::from_be_bytes([s[0], s[1]]))
    }

    #[inline]
    fn u32(&self, off: usize) -> Result<u32, i32> {
        let s = self.slice(off, 4)?;
        Ok(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
    }
}

#[derive(Debug, Clone)]
enum CmapMapping {
    Format4 {
        subtable: Vec<u8>,
        seg_count: usize,
        end_codes_off: usize,
        start_codes_off: usize,
        id_deltas_off: usize,
        id_range_offsets_off: usize,
    },
    Format12 {
        groups: Vec<(u32, u32, u32)>,
    },
}

impl CmapMapping {
    fn map_codepoint(&self, cp: u32, num_glyphs: u16) -> u16 {
        let gid = match self {
            Self::Format4 {
                subtable,
                seg_count,
                end_codes_off,
                start_codes_off,
                id_deltas_off,
                id_range_offsets_off,
            } => {
                if cp > 0xFFFF || *seg_count == 0 {
                    return 0;
                }
                let ch = cp as u16;
                let mut lo = 0usize;
                let mut hi = *seg_count;
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    let off = end_codes_off + mid * 2;
                    let end_c = u16::from_be_bytes([subtable[off], subtable[off + 1]]);
                    if end_c < ch {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                if lo >= *seg_count {
                    return 0;
                }
                let start_off = start_codes_off + lo * 2;
                let start_c = u16::from_be_bytes([subtable[start_off], subtable[start_off + 1]]);
                if ch < start_c {
                    return 0;
                }
                let delta_off = id_deltas_off + lo * 2;
                let id_delta = i16::from_be_bytes([subtable[delta_off], subtable[delta_off + 1]]);
                let range_off_pos = id_range_offsets_off + lo * 2;
                let id_range_offset =
                    u16::from_be_bytes([subtable[range_off_pos], subtable[range_off_pos + 1]]);
                if id_range_offset == 0 {
                    ((i32::from(ch) + i32::from(id_delta)) & 0xFFFF) as u16
                } else {
                    let glyph_pos = range_off_pos
                        .checked_add(usize::from(id_range_offset))
                        .and_then(|p| p.checked_add(2 * usize::from(ch - start_c)));
                    let Some(pos) = glyph_pos else {
                        return 0;
                    };
                    if pos.checked_add(2).map_or(true, |e| e > subtable.len()) {
                        return 0;
                    }
                    let raw = u16::from_be_bytes([subtable[pos], subtable[pos + 1]]);
                    if raw == 0 {
                        0
                    } else {
                        ((i32::from(raw) + i32::from(id_delta)) & 0xFFFF) as u16
                    }
                }
            }
            Self::Format12 { groups } => {
                let mut lo = 0usize;
                let mut hi = groups.len();
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    if groups[mid].1 < cp {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                if lo >= groups.len() {
                    return 0;
                }
                let (start_cp, end_cp, start_gid) = groups[lo];
                if cp < start_cp || cp > end_cp {
                    return 0;
                }
                let raw = start_gid.saturating_add(cp - start_cp);
                if raw > u32::from(u16::MAX) {
                    return 0;
                }
                raw as u16
            }
        };
        if gid >= num_glyphs {
            0
        } else {
            gid
        }
    }

    fn reverse_lookup(&self, glyph_id: u16, num_glyphs: u16) -> Option<char> {
        if glyph_id == 0 || glyph_id >= num_glyphs {
            return None;
        }
        // Fast path for printable ASCII first.
        for cp in 0x20u32..=0x7Eu32 {
            if self.map_codepoint(cp, num_glyphs) == glyph_id {
                return char::from_u32(cp);
            }
        }
        match self {
            Self::Format12 { groups } => {
                for &(start_cp, end_cp, start_gid) in groups {
                    if u32::from(glyph_id) >= start_gid {
                        let delta = u32::from(glyph_id) - start_gid;
                        let cp = start_cp.saturating_add(delta);
                        if cp <= end_cp {
                            return char::from_u32(cp);
                        }
                    }
                }
            }
            Self::Format4 {
                subtable,
                seg_count,
                end_codes_off,
                start_codes_off,
                ..
            } => {
                let limit = (*seg_count).min(256);
                for seg in 0..limit {
                    let s_off = start_codes_off + seg * 2;
                    let e_off = end_codes_off + seg * 2;
                    let sc = u16::from_be_bytes([subtable[s_off], subtable[s_off + 1]]);
                    let ec = u16::from_be_bytes([subtable[e_off], subtable[e_off + 1]]);
                    if sc == 0xFFFF {
                        continue;
                    }
                    let span_end = ec.min(sc.saturating_add(512));
                    for cp in sc..=span_end {
                        if self.map_codepoint(u32::from(cp), num_glyphs) == glyph_id {
                            return char::from_u32(u32::from(cp));
                        }
                    }
                }
            }
        }
        None
    }

    fn unicode_ranges(&self) -> Vec<DwriteUnicodeRange> {
        let mut raw: Vec<(u32, u32)> = Vec::new();
        match self {
            Self::Format12 { groups } => {
                for &(start, end, _) in groups {
                    if start <= end {
                        raw.push((start, end));
                    }
                }
            }
            Self::Format4 {
                subtable,
                seg_count,
                end_codes_off,
                start_codes_off,
                ..
            } => {
                for seg in 0..*seg_count {
                    let s_off = start_codes_off + seg * 2;
                    let e_off = end_codes_off + seg * 2;
                    if e_off + 2 > subtable.len() || s_off + 2 > subtable.len() {
                        break;
                    }
                    let sc = u16::from_be_bytes([subtable[s_off], subtable[s_off + 1]]);
                    let ec = u16::from_be_bytes([subtable[e_off], subtable[e_off + 1]]);
                    if sc == 0xFFFF && ec == 0xFFFF {
                        continue;
                    }
                    if sc <= ec {
                        raw.push((u32::from(sc), u32::from(ec)));
                    }
                }
            }
        }
        raw.sort_unstable();
        let mut merged: Vec<DwriteUnicodeRange> = Vec::with_capacity(raw.len());
        for (first, last) in raw {
            if let Some(prev) = merged.last_mut() {
                if first <= prev.last.saturating_add(1) {
                    if last > prev.last {
                        prev.last = last;
                    }
                    continue;
                }
            }
            merged.push(DwriteUnicodeRange { first, last });
        }
        merged
    }
}

/// Parsed SFNT font face metadata, metrics, character mapping, and raw tables.
#[derive(Debug, Clone)]
pub struct SfntFont {
    pub bytes: Arc<Vec<u8>>,
    pub file_type: u32,
    pub face_type: u32,
    pub face_index: u32,
    pub num_faces: u32,
    pub tables: BTreeMap<[u8; 4], (usize, usize)>,
    pub units_per_em: u16,
    pub bbox: [i16; 4],
    pub index_to_loc_format: i16,
    pub num_glyphs: u16,
    pub number_of_h_metrics: u16,
    pub weight: u32,
    pub stretch: u32,
    pub style: u32,
    pub is_symbol: bool,
    pub is_fixed_pitch: bool,
    pub is_serif: bool,
    pub metrics: DwriteFontMetrics,
    pub family_names: Vec<(String, String)>,
    pub face_names: Vec<(String, String)>,
    pub full_names: Vec<(String, String)>,
    pub h_metrics: Vec<(u16, i16)>,
    cmap: Option<CmapMapping>,
    pub(crate) source_ref_key: Option<Vec<u8>>,
}

impl SfntFont {
    /// Maps a Unicode scalar codepoint to a glyph index (`0` = `.notdef`).
    #[must_use]
    pub fn glyph_index(&self, codepoint: u32) -> u16 {
        self.cmap
            .as_ref()
            .map_or(0, |m| m.map_codepoint(codepoint, self.num_glyphs))
    }

    /// Returns `(advance_width, left_side_bearing)` in design units for `glyph_id`.
    #[must_use]
    pub fn h_metric(&self, glyph_id: u16) -> (u16, i16) {
        let idx = usize::from(glyph_id);
        if let Some(&m) = self.h_metrics.get(idx) {
            return m;
        }
        self.h_metrics
            .last()
            .copied()
            .unwrap_or((self.units_per_em / 2, 0))
    }

    /// Returns the preferred family name string (defaults to `"AnotherLayer Sans"` if unnamed).
    #[must_use]
    pub fn primary_family_name(&self) -> &str {
        self.family_names
            .first()
            .map_or("AnotherLayer Sans", |(_, s)| s.as_str())
    }

    /// Returns the unique file reference key for this font face (the original
    /// source path / loader key when known, or a deterministic content hash key
    /// for unnamed in-memory faces so distinct faces sharing a family name never collide).
    #[must_use]
    pub(crate) fn resolved_ref_key(&self) -> Vec<u8> {
        self.source_ref_key
            .clone()
            .unwrap_or_else(|| unique_memory_ref_key(&self.bytes))
    }

    /// Reads the exact per-glyph TrueType bounding box `[x_min, y_min, x_max, y_max]`
    /// directly from `loca`/`glyf`.
    ///
    /// Returns:
    /// - `Some(Some(bbox))` for a non-empty glyph in a TrueType font,
    /// - `Some(None)` for a valid empty glyph (such as space),
    /// - `None` if the font has no `loca`/`glyf` tables or the glyph entry is malformed.
    #[must_use]
    pub(crate) fn glyph_bbox(&self, glyph_id: u16) -> Option<Option<[i16; 4]>> {
        let (loca, glyf) = (self.raw_table(b"loca")?, self.raw_table(b"glyf")?);
        let (start, end) =
            glyph::parse_loca_range(loca, self.index_to_loc_format, self.num_glyphs, glyph_id)?;
        if start == end {
            return Some(None);
        }
        let header = glyf.get(start..start.checked_add(10)?)?;
        let x_min = i16::from_be_bytes([header[2], header[3]]);
        let y_min = i16::from_be_bytes([header[4], header[5]]);
        let x_max = i16::from_be_bytes([header[6], header[7]]);
        let y_max = i16::from_be_bytes([header[8], header[9]]);
        Some(Some([x_min, y_min, x_max, y_max]))
    }

    /// Returns a raw SFNT table slice by 4-byte tag if present and in bounds.
    #[must_use]
    pub fn raw_table(&self, tag: &[u8; 4]) -> Option<&[u8]> {
        let &(off, len) = self.tables.get(tag)?;
        self.bytes.get(off..off.checked_add(len)?)
    }

    /// Reverse-maps a glyph index back to a Unicode scalar if found in `cmap`.
    #[must_use]
    pub fn char_for_glyph(&self, glyph_id: u16) -> Option<char> {
        self.cmap
            .as_ref()
            .and_then(|m| m.reverse_lookup(glyph_id, self.num_glyphs))
    }

    /// Extracts a TrueType vector outline from `loca`/`glyf` when present,
    /// or returns a built-in 5x7 fallback outline when unavailable.
    #[must_use]
    pub fn glyph_outline(&self, glyph_id: u16, fallback_char: Option<char>) -> glyph::GlyphOutline {
        if let (Some(loca), Some(glyf)) = (self.raw_table(b"loca"), self.raw_table(b"glyf")) {
            if let Some(outline) = glyph::parse_glyf_outline(
                glyf,
                loca,
                self.index_to_loc_format,
                self.num_glyphs,
                glyph_id,
            ) {
                return outline;
            }
            return glyph::GlyphOutline::default();
        }
        let ch = fallback_char.or_else(|| self.char_for_glyph(glyph_id));
        if let Some(c) = ch {
            glyph::fallback_glyph_outline(c, self.units_per_em)
        } else {
            glyph::fallback_glyph_outline('\u{FFFD}', self.units_per_em)
        }
    }
}

/// Inspects font container headers without fully parsing tables (`IDWriteFontFile::Analyze`).
pub fn analyze_sfnt_header(data: &[u8]) -> Result<(u32, u32, u32), i32> {
    if data.len() < 12 || data.len() > DWRITE_MAX_FONT_BYTES {
        return Err(DWRITE_E_FILEFORMAT);
    }
    let r = BeReader::new(data);
    let tag = &data[0..4];
    if tag == b"ttcf" {
        let major = r.u16(4)?;
        if major != 1 && major != 2 {
            return Err(DWRITE_E_FILEFORMAT);
        }
        let num_faces = r.u32(8)?;
        if num_faces == 0 || num_faces > DWRITE_MAX_TTC_FACES {
            return Err(DWRITE_E_FILEFORMAT);
        }
        let _ = r.slice(12, (num_faces as usize) * 4)?;
        return Ok((
            DWRITE_FONT_FILE_TYPE_OPENTYPE_COLLECTION,
            DWRITE_FONT_FACE_TYPE_OPENTYPE_COLLECTION,
            num_faces,
        ));
    }
    if tag == b"OTTO" {
        Ok((DWRITE_FONT_FILE_TYPE_CFF, DWRITE_FONT_FACE_TYPE_CFF, 1))
    } else if tag == [0x00, 0x01, 0x00, 0x00] || tag == b"true" {
        Ok((
            DWRITE_FONT_FILE_TYPE_TRUETYPE,
            DWRITE_FONT_FACE_TYPE_TRUETYPE,
            1,
        ))
    } else {
        Err(DWRITE_E_FILEFORMAT)
    }
}

/// Parses an SFNT (`TTF` / `OTF` / `TTC`) font face at `face_index`.
pub fn parse_sfnt_font(bytes: Arc<Vec<u8>>, face_index: u32) -> Result<SfntFont, i32> {
    let data = bytes.as_slice();
    let (file_type, _, num_faces) = analyze_sfnt_header(data)?;
    if face_index >= num_faces {
        return Err(DWRITE_E_FILEFORMAT);
    }
    let r = BeReader::new(data);
    let sfnt_offset = if &data[0..4] == b"ttcf" {
        r.u32(12 + (face_index as usize) * 4)? as usize
    } else {
        0usize
    };

    let sfnt_header = r.slice(sfnt_offset, 12)?;
    let sfnt_tag = &sfnt_header[0..4];
    let face_type = if sfnt_tag == b"OTTO" {
        DWRITE_FONT_FACE_TYPE_CFF
    } else if sfnt_tag == [0x00, 0x01, 0x00, 0x00] || sfnt_tag == b"true" {
        DWRITE_FONT_FACE_TYPE_TRUETYPE
    } else {
        return Err(DWRITE_E_FILEFORMAT);
    };

    let num_tables = r.u16(sfnt_offset + 4)?;
    if num_tables == 0 || num_tables > DWRITE_MAX_SFNT_TABLES {
        return Err(DWRITE_E_FILEFORMAT);
    }
    let dir_off = sfnt_offset + 12;
    let _ = r.slice(dir_off, usize::from(num_tables) * 16)?;

    let mut tables = BTreeMap::new();
    for i in 0..usize::from(num_tables) {
        let rec_off = dir_off + i * 16;
        let rec = r.slice(rec_off, 16)?;
        let tag = [rec[0], rec[1], rec[2], rec[3]];
        let tbl_off = u32::from_be_bytes([rec[8], rec[9], rec[10], rec[11]]) as usize;
        let tbl_len = u32::from_be_bytes([rec[12], rec[13], rec[14], rec[15]]) as usize;
        let _ = r.slice(tbl_off, tbl_len)?;
        tables.insert(tag, (tbl_off, tbl_len));
    }

    let table_slice = |tag: &[u8; 4]| -> Option<&[u8]> {
        tables
            .get(tag)
            .and_then(|&(off, len)| data.get(off..off + len))
    };

    // 1. `head`
    let head = table_slice(b"head").ok_or(DWRITE_E_FILEFORMAT)?;
    if head.len() < 54 {
        return Err(DWRITE_E_FILEFORMAT);
    }
    let hr = BeReader::new(head);
    let units_per_em = hr.u16(18)?;
    if !(16..=16384).contains(&units_per_em) {
        return Err(DWRITE_E_FILEFORMAT);
    }
    let bbox = [hr.i16(36)?, hr.i16(38)?, hr.i16(40)?, hr.i16(42)?];
    let mac_style = hr.u16(44)?;
    let index_to_loc_format = hr.i16(50)?;

    // 2. `maxp`
    let maxp = table_slice(b"maxp").ok_or(DWRITE_E_FILEFORMAT)?;
    if maxp.len() < 6 {
        return Err(DWRITE_E_FILEFORMAT);
    }
    let num_glyphs = BeReader::new(maxp).u16(4)?;
    if num_glyphs == 0 {
        return Err(DWRITE_E_FILEFORMAT);
    }

    // 3. `hhea`
    let hhea = table_slice(b"hhea").ok_or(DWRITE_E_FILEFORMAT)?;
    if hhea.len() < 36 {
        return Err(DWRITE_E_FILEFORMAT);
    }
    let hh = BeReader::new(hhea);
    let hhea_ascender = hh.i16(4)?;
    let hhea_descender = hh.i16(6)?;
    let hhea_line_gap = hh.i16(8)?;
    let number_of_h_metrics = hh.u16(34)?;
    if number_of_h_metrics == 0 || number_of_h_metrics > num_glyphs {
        return Err(DWRITE_E_FILEFORMAT);
    }

    // 4. `OS/2` (versions 0..=5, optional)
    let mut weight = if (mac_style & 1) != 0 {
        DWRITE_FONT_WEIGHT_BOLD
    } else {
        DWRITE_FONT_WEIGHT_NORMAL
    };
    let mut stretch = DWRITE_FONT_STRETCH_NORMAL;
    let mut style = if (mac_style & 2) != 0 {
        DWRITE_FONT_STYLE_ITALIC
    } else {
        DWRITE_FONT_STYLE_NORMAL
    };
    let mut os2_typo_metrics = false;
    let mut os2_typo_ascender: i16 = 0;
    let mut os2_typo_descender: i16 = 0;
    let mut os2_typo_line_gap: i16 = 0;
    let mut os2_win_ascent: u16 = 0;
    let mut os2_win_descent: u16 = 0;
    let mut os2_x_height: Option<u16> = None;
    let mut os2_cap_height: Option<u16> = None;
    let mut os2_strike_size: Option<u16> = None;
    let mut os2_strike_pos: Option<i16> = None;
    let mut os2_serif_hint = false;
    let mut os2_mono_hint = false;

    if let Some(os2) = table_slice(b"OS/2") {
        if os2.len() >= 78 {
            let or = BeReader::new(os2);
            let version = or.u16(0)?;
            let us_weight = or.u16(4)?;
            if (1..=1000).contains(&us_weight) {
                weight = u32::from(us_weight);
            }
            let us_width = or.u16(6)?;
            if (1..=9).contains(&us_width) {
                stretch = u32::from(us_width);
            }
            let strike_sz = or.i16(26)?;
            let strike_pos = or.i16(28)?;
            if strike_sz > 0 {
                os2_strike_size = Some(strike_sz as u16);
                os2_strike_pos = Some(strike_pos);
            }
            let family_class_major = (or.u16(30)? >> 8) as u8;
            if matches!(family_class_major, 1..=5 | 7) {
                os2_serif_hint = true;
            }
            if os2.len() >= 36 && os2[32] == 2 && os2[35] == 9 {
                os2_mono_hint = true;
            }
            let fs_selection = or.u16(62)?;
            if (fs_selection & 0x0001) != 0 {
                style = DWRITE_FONT_STYLE_ITALIC;
            } else if (fs_selection & 0x0200) != 0 {
                style = DWRITE_FONT_STYLE_OBLIQUE;
            }
            if (fs_selection & 0x0020) != 0 && weight < DWRITE_FONT_WEIGHT_BOLD {
                weight = DWRITE_FONT_WEIGHT_BOLD;
            }
            os2_typo_metrics = (fs_selection & 0x0080) != 0;
            os2_typo_ascender = or.i16(68)?;
            os2_typo_descender = or.i16(70)?;
            os2_typo_line_gap = or.i16(72)?;
            os2_win_ascent = or.u16(74)?;
            os2_win_descent = or.u16(76)?;
            if version >= 2 && os2.len() >= 96 {
                let xh = or.i16(86)?;
                let ch = or.i16(88)?;
                if xh > 0 {
                    os2_x_height = Some(xh as u16);
                }
                if ch > 0 {
                    os2_cap_height = Some(ch as u16);
                }
            }
        }
    }

    // 5. `post` (optional)
    let mut underline_position = -((i32::from(units_per_em) / 10).max(1)) as i16;
    let mut underline_thickness = (units_per_em / 20).max(1);
    let mut is_fixed_pitch = os2_mono_hint;
    if let Some(post) = table_slice(b"post") {
        if post.len() >= 12 {
            let pr = BeReader::new(post);
            underline_position = pr.i16(8)?;
            let ut = pr.i16(10)?;
            if ut > 0 {
                underline_thickness = ut as u16;
            }
        }
        if post.len() >= 16 {
            let fp = u32::from_be_bytes([post[12], post[13], post[14], post[15]]);
            if fp != 0 {
                is_fixed_pitch = true;
            }
        }
    }

    let ascent = if os2_typo_metrics && os2_typo_ascender > 0 {
        os2_typo_ascender as u16
    } else if os2_win_ascent > 0 {
        os2_win_ascent
    } else if hhea_ascender > 0 {
        hhea_ascender as u16
    } else {
        ((u32::from(units_per_em) * 4) / 5) as u16
    };

    let descent = if os2_typo_metrics && os2_typo_descender != 0 {
        os2_typo_descender.unsigned_abs()
    } else if os2_win_descent > 0 {
        os2_win_descent
    } else if hhea_descender != 0 {
        hhea_descender.unsigned_abs()
    } else {
        units_per_em / 5
    };

    let line_gap = if os2_typo_metrics {
        os2_typo_line_gap
    } else {
        hhea_line_gap
    };

    let cap_height = os2_cap_height.unwrap_or_else(|| ((u32::from(ascent) * 7) / 10) as u16);
    let x_height = os2_x_height.unwrap_or_else(|| (ascent / 2).max(1));
    let strikethrough_thickness = os2_strike_size.unwrap_or(underline_thickness);
    let strikethrough_position = os2_strike_pos.unwrap_or((x_height as i16) / 2);

    let metrics = DwriteFontMetrics {
        design_units_per_em: units_per_em,
        ascent,
        descent,
        line_gap,
        cap_height,
        x_height,
        underline_position,
        underline_thickness,
        strikethrough_position,
        strikethrough_thickness,
    };

    // 6. `hmtx`
    let hmtx = table_slice(b"hmtx").ok_or(DWRITE_E_FILEFORMAT)?;
    let hm = BeReader::new(hmtx);
    let mut h_metrics = Vec::with_capacity(usize::from(num_glyphs));
    let long_count = usize::from(number_of_h_metrics);
    if hmtx.len() < long_count * 4 {
        return Err(DWRITE_E_FILEFORMAT);
    }
    for i in 0..long_count {
        let adv = hm.u16(i * 4)?;
        let lsb = hm.i16(i * 4 + 2)?;
        h_metrics.push((adv, lsb));
    }
    let last_adv = h_metrics.last().map_or(units_per_em / 2, |&(adv, _)| adv);
    let tail_off = long_count * 4;
    let remaining = usize::from(num_glyphs).saturating_sub(long_count);
    for j in 0..remaining {
        let pos = tail_off + j * 2;
        let lsb = if pos + 2 <= hmtx.len() {
            hm.i16(pos)?
        } else {
            0
        };
        h_metrics.push((last_adv, lsb));
    }

    // 7. `name`
    let (family_names, face_names, full_names) = table_slice(b"name")
        .map(parse_name_table)
        .unwrap_or_else(|| (Vec::new(), Vec::new(), Vec::new()));

    // 8. `cmap`
    let (cmap, is_symbol) = table_slice(b"cmap")
        .map(parse_cmap_table)
        .transpose()?
        .unwrap_or((None, false));

    Ok(SfntFont {
        bytes,
        file_type,
        face_type,
        face_index,
        num_faces,
        tables,
        units_per_em,
        bbox,
        index_to_loc_format,
        num_glyphs,
        number_of_h_metrics,
        weight,
        stretch,
        style,
        is_symbol,
        is_fixed_pitch,
        is_serif: os2_serif_hint,
        metrics,
        family_names,
        face_names,
        full_names,
        h_metrics,
        cmap,
        source_ref_key: None,
    })
}

fn decode_name_bytes(platform_id: u16, encoding_id: u16, raw: &[u8]) -> Option<String> {
    if raw.is_empty() {
        return None;
    }
    let s = if platform_id == 0 || (platform_id == 3 && matches!(encoding_id, 0 | 1 | 10)) {
        if raw.len() % 2 != 0 {
            return None;
        }
        let units: Vec<u16> = raw
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        String::from_utf16_lossy(&units)
    } else if platform_id == 1 {
        raw.iter()
            .map(|&b| if b < 0x80 { b as char } else { '?' })
            .collect()
    } else {
        return None;
    };
    let trimmed = s.trim_matches('\0').trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

fn locale_tag_for(platform_id: u16, language_id: u16) -> String {
    if platform_id == 3 {
        match language_id {
            0x0409 => "en-us".to_owned(),
            0x0809 => "en-gb".to_owned(),
            0x040C => "fr-fr".to_owned(),
            0x0407 => "de-de".to_owned(),
            0x0411 => "ja-jp".to_owned(),
            0x0804 => "zh-cn".to_owned(),
            _ => "en-us".to_owned(),
        }
    } else {
        "en-us".to_owned()
    }
}

struct ParsedNameTable {
    family_names: Vec<(String, String)>,
    win32_family_names: Vec<(String, String)>,
    win32_subfamily_names: Vec<(String, String)>,
    all_family_aliases: Vec<String>,
    face_names: Vec<(String, String)>,
    full_names: Vec<(String, String)>,
}

fn parse_name_table_full(name: &[u8]) -> ParsedNameTable {
    if name.len() < 6 {
        return ParsedNameTable {
            family_names: Vec::new(),
            win32_family_names: Vec::new(),
            win32_subfamily_names: Vec::new(),
            all_family_aliases: Vec::new(),
            face_names: Vec::new(),
            full_names: Vec::new(),
        };
    }
    let r = BeReader::new(name);
    let Ok(count) = r.u16(2) else {
        return ParsedNameTable {
            family_names: Vec::new(),
            win32_family_names: Vec::new(),
            win32_subfamily_names: Vec::new(),
            all_family_aliases: Vec::new(),
            face_names: Vec::new(),
            full_names: Vec::new(),
        };
    };
    let Ok(storage_off) = r.u16(4) else {
        return ParsedNameTable {
            family_names: Vec::new(),
            win32_family_names: Vec::new(),
            win32_subfamily_names: Vec::new(),
            all_family_aliases: Vec::new(),
            face_names: Vec::new(),
            full_names: Vec::new(),
        };
    };
    let count = count.min(DWRITE_MAX_NAME_RECORDS);
    let storage_off = usize::from(storage_off);

    let mut fam16: Vec<(u8, String, String)> = Vec::new();
    let mut fam1: Vec<(u8, String, String)> = Vec::new();
    let mut sub17: Vec<(u8, String, String)> = Vec::new();
    let mut sub2: Vec<(u8, String, String)> = Vec::new();
    let mut full4: Vec<(u8, String, String)> = Vec::new();

    for i in 0..usize::from(count) {
        let off = 6 + i * 12;
        let Ok(rec) = r.slice(off, 12) else {
            break;
        };
        let platform_id = u16::from_be_bytes([rec[0], rec[1]]);
        let encoding_id = u16::from_be_bytes([rec[2], rec[3]]);
        let language_id = u16::from_be_bytes([rec[4], rec[5]]);
        let name_id = u16::from_be_bytes([rec[6], rec[7]]);
        let length = usize::from(u16::from_be_bytes([rec[8], rec[9]]));
        let str_off = usize::from(u16::from_be_bytes([rec[10], rec[11]]));
        let Some(raw) = storage_off
            .checked_add(str_off)
            .and_then(|s| s.checked_add(length).map(|e| (s, e)))
            .and_then(|(s, e)| name.get(s..e))
        else {
            continue;
        };
        let Some(text) = decode_name_bytes(platform_id, encoding_id, raw) else {
            continue;
        };
        let locale = locale_tag_for(platform_id, language_id);
        let priority = match (platform_id, language_id) {
            (3, 0x0409) => 0,
            (3, _) => 1,
            (0, _) => 2,
            _ => 3,
        };
        match name_id {
            16 => fam16.push((priority, locale, text)),
            1 => fam1.push((priority, locale, text)),
            17 => sub17.push((priority, locale, text)),
            2 => sub2.push((priority, locale, text)),
            4 => full4.push((priority, locale, text)),
            _ => {}
        }
    }

    let finalize = |mut v: Vec<(u8, String, String)>| -> Vec<(String, String)> {
        v.sort_by_key(|item| item.0);
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        for (_, loc, val) in v {
            if seen.insert(loc.clone()) {
                out.push((loc, val));
            }
        }
        out
    };

    let win32_family_names = finalize(fam1);
    let typographic_family_names = finalize(fam16);
    let win32_subfamily_names = finalize(sub2);
    let typographic_subfamily_names = finalize(sub17);
    let full_names = finalize(full4);

    let mut alias_seen = BTreeSet::new();
    let mut all_family_aliases = Vec::new();
    for (_, s) in typographic_family_names
        .iter()
        .chain(win32_family_names.iter())
    {
        let key = s.to_ascii_lowercase();
        if alias_seen.insert(key) {
            all_family_aliases.push(s.clone());
        }
    }

    let family_names = if !typographic_family_names.is_empty() {
        typographic_family_names
    } else {
        win32_family_names.clone()
    };
    let face_names = if !typographic_subfamily_names.is_empty() {
        typographic_subfamily_names
    } else {
        win32_subfamily_names.clone()
    };

    ParsedNameTable {
        family_names,
        win32_family_names,
        win32_subfamily_names,
        all_family_aliases,
        face_names,
        full_names,
    }
}

#[allow(clippy::type_complexity)]
fn parse_name_table(
    name: &[u8],
) -> (
    Vec<(String, String)>,
    Vec<(String, String)>,
    Vec<(String, String)>,
) {
    let parsed = parse_name_table_full(name);
    (parsed.family_names, parsed.face_names, parsed.full_names)
}

fn parse_cmap_table(cmap: &[u8]) -> Result<(Option<CmapMapping>, bool), i32> {
    if cmap.len() < 4 {
        return Err(DWRITE_E_FILEFORMAT);
    }
    let r = BeReader::new(cmap);
    let num_tables = r.u16(2)?;
    let mut best: Option<(u8, CmapMapping)> = None;
    let mut is_symbol = false;

    for i in 0..usize::from(num_tables.min(64)) {
        let rec_off = 4 + i * 8;
        let Ok(rec) = r.slice(rec_off, 8) else {
            break;
        };
        let platform_id = u16::from_be_bytes([rec[0], rec[1]]);
        let encoding_id = u16::from_be_bytes([rec[2], rec[3]]);
        let sub_off = u32::from_be_bytes([rec[4], rec[5], rec[6], rec[7]]) as usize;
        if platform_id == 3 && encoding_id == 0 {
            is_symbol = true;
        }
        let prio = match (platform_id, encoding_id) {
            (3, 10) => 0,
            (0, 4) => 1,
            (3, 1) => 2,
            (0, 3) => 3,
            (0, _) | (3, _) => 4,
            _ => continue,
        };
        let Some(sub) = cmap.get(sub_off..) else {
            continue;
        };
        if let Some(parsed) = parse_cmap_subtable(sub) {
            if best.as_ref().map_or(true, |&(cur, _)| prio < cur) {
                best = Some((prio, parsed));
            }
        }
    }

    Ok((best.map(|(_, m)| m), is_symbol))
}

fn parse_cmap_subtable(sub: &[u8]) -> Option<CmapMapping> {
    if sub.len() < 4 {
        return None;
    }
    let format = u16::from_be_bytes([sub[0], sub[1]]);
    match format {
        4 => {
            if sub.len() < 16 {
                return None;
            }
            let length = usize::from(u16::from_be_bytes([sub[2], sub[3]]));
            let seg_count_x2 = usize::from(u16::from_be_bytes([sub[6], sub[7]]));
            if seg_count_x2 < 2 || seg_count_x2 % 2 != 0 {
                return None;
            }
            let seg_count = seg_count_x2 / 2;
            if seg_count > DWRITE_MAX_CMAP_SEGMENTS {
                return None;
            }
            let end_codes_off = 14usize;
            let start_codes_off = end_codes_off + seg_count_x2 + 2;
            let id_deltas_off = start_codes_off + seg_count_x2;
            let id_range_offsets_off = id_deltas_off + seg_count_x2;
            let min_len = id_range_offsets_off + seg_count_x2;
            let copy_len = length.max(min_len).min(sub.len());
            if copy_len < min_len {
                return None;
            }
            Some(CmapMapping::Format4 {
                subtable: sub[..copy_len].to_vec(),
                seg_count,
                end_codes_off,
                start_codes_off,
                id_deltas_off,
                id_range_offsets_off,
            })
        }
        12 => {
            if sub.len() < 16 {
                return None;
            }
            let num_groups = u32::from_be_bytes([sub[12], sub[13], sub[14], sub[15]]) as usize;
            if num_groups > DWRITE_MAX_CMAP_SEGMENTS {
                return None;
            }
            let needed = 16usize.checked_add(num_groups.checked_mul(12)?)?;
            if sub.len() < needed {
                return None;
            }
            let mut groups = Vec::with_capacity(num_groups);
            for i in 0..num_groups {
                let off = 16 + i * 12;
                let s_cp = u32::from_be_bytes([sub[off], sub[off + 1], sub[off + 2], sub[off + 3]]);
                let e_cp =
                    u32::from_be_bytes([sub[off + 4], sub[off + 5], sub[off + 6], sub[off + 7]]);
                let s_gid =
                    u32::from_be_bytes([sub[off + 8], sub[off + 9], sub[off + 10], sub[off + 11]]);
                if s_cp <= e_cp {
                    groups.push((s_cp, e_cp, s_gid));
                }
            }
            groups.sort_unstable_by_key(|g| g.0);
            Some(CmapMapping::Format12 { groups })
        }
        _ => None,
    }
}

// ---- Minimal Built-in Fallback SFNT Builder ----

fn build_fallback_sfnt_bytes() -> Arc<Vec<u8>> {
    // 1. `head` (54 bytes): unitsPerEm = 1000
    let mut head = vec![0u8; 54];
    head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes());
    head[18..20].copy_from_slice(&1000u16.to_be_bytes());
    head[36..38].copy_from_slice(&0i16.to_be_bytes());
    head[38..40].copy_from_slice(&(-200i16).to_be_bytes());
    head[40..42].copy_from_slice(&600i16.to_be_bytes());
    head[42..44].copy_from_slice(&800i16.to_be_bytes());

    // 2. `maxp` (6 bytes): numGlyphs = 97 (.notdef + printable ASCII 0x20..=0x7E + U+2026 ellipsis)
    let num_glyphs: u16 = 97;
    let mut maxp = vec![0u8; 6];
    maxp[0..4].copy_from_slice(&0x0000_5000u32.to_be_bytes());
    maxp[4..6].copy_from_slice(&num_glyphs.to_be_bytes());

    // 3. `hhea` (36 bytes)
    let mut hhea = vec![0u8; 36];
    hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    hhea[4..6].copy_from_slice(&800i16.to_be_bytes());
    hhea[6..8].copy_from_slice(&(-200i16).to_be_bytes());
    hhea[8..10].copy_from_slice(&200i16.to_be_bytes());
    hhea[10..12].copy_from_slice(&600u16.to_be_bytes());
    hhea[34..36].copy_from_slice(&num_glyphs.to_be_bytes());

    // 4. `OS/2` (96 bytes, version 4)
    let mut os2 = vec![0u8; 96];
    os2[0..2].copy_from_slice(&4u16.to_be_bytes());
    os2[2..4].copy_from_slice(&600i16.to_be_bytes());
    os2[4..6].copy_from_slice(&400u16.to_be_bytes());
    os2[6..8].copy_from_slice(&5u16.to_be_bytes());
    os2[26..28].copy_from_slice(&50i16.to_be_bytes());
    os2[28..30].copy_from_slice(&250i16.to_be_bytes());
    os2[62..64].copy_from_slice(&0x00C0u16.to_be_bytes()); // REGULAR + USE_TYPO_METRICS
    os2[68..70].copy_from_slice(&800i16.to_be_bytes());
    os2[70..72].copy_from_slice(&(-200i16).to_be_bytes());
    os2[72..74].copy_from_slice(&200i16.to_be_bytes());
    os2[74..76].copy_from_slice(&800u16.to_be_bytes());
    os2[76..78].copy_from_slice(&200u16.to_be_bytes());
    os2[86..88].copy_from_slice(&500i16.to_be_bytes());
    os2[88..90].copy_from_slice(&700i16.to_be_bytes());

    // 5. `post` (32 bytes)
    let mut post = vec![0u8; 32];
    post[0..4].copy_from_slice(&0x0003_0000u32.to_be_bytes());
    post[8..10].copy_from_slice(&(-100i16).to_be_bytes());
    post[10..12].copy_from_slice(&50i16.to_be_bytes());

    // 6. `hmtx` (97 * 4 bytes, 600 advance width, 50 lsb)
    let mut hmtx = Vec::with_capacity(usize::from(num_glyphs) * 4);
    for _ in 0..num_glyphs {
        hmtx.extend_from_slice(&600u16.to_be_bytes());
        hmtx.extend_from_slice(&50i16.to_be_bytes());
    }

    // 7. `name` (Family "AnotherLayer Sans", Face "Regular")
    let fam_utf16: Vec<u8> = "AnotherLayer Sans"
        .encode_utf16()
        .flat_map(|u| u.to_be_bytes())
        .collect();
    let sub_utf16: Vec<u8> = "Regular"
        .encode_utf16()
        .flat_map(|u| u.to_be_bytes())
        .collect();
    let mut name = Vec::new();
    name.extend_from_slice(&0u16.to_be_bytes()); // format
    name.extend_from_slice(&2u16.to_be_bytes()); // count
    name.extend_from_slice(&(6u16 + 24).to_be_bytes()); // storageOffset
                                                        // Record 0: family (nameID 1)
    for val in [
        3u16,
        1,
        0x0409,
        1,
        fam_utf16.len() as u16,
        0,
        3,
        1,
        0x0409,
        2,
        sub_utf16.len() as u16,
        fam_utf16.len() as u16,
    ] {
        name.extend_from_slice(&val.to_be_bytes());
    }
    name.extend_from_slice(&fam_utf16);
    name.extend_from_slice(&sub_utf16);

    // 8. `cmap` (Format 4 covering ASCII 0x20..=0x7E -> glyph 1..=95 and 0x2026 -> glyph 96)
    let mut sub4 = Vec::new();
    let seg_count = 3u16; // [0x20..=0x7E], [0x2026..=0x2026], [0xFFFF..=0xFFFF]
    let seg_count_x2 = seg_count * 2;
    let sub_len = 14 + usize::from(seg_count_x2) * 4 + 2;
    sub4.extend_from_slice(&4u16.to_be_bytes());
    sub4.extend_from_slice(&(sub_len as u16).to_be_bytes());
    sub4.extend_from_slice(&0u16.to_be_bytes());
    sub4.extend_from_slice(&seg_count_x2.to_be_bytes());
    sub4.extend_from_slice(&4u16.to_be_bytes());
    sub4.extend_from_slice(&1u16.to_be_bytes());
    sub4.extend_from_slice(&2u16.to_be_bytes());
    for end_c in [0x007Eu16, 0x2026, 0xFFFF] {
        sub4.extend_from_slice(&end_c.to_be_bytes());
    }
    sub4.extend_from_slice(&0u16.to_be_bytes());
    for start_c in [0x0020u16, 0x2026, 0xFFFF] {
        sub4.extend_from_slice(&start_c.to_be_bytes());
    }
    for delta in [-31i16, 96i16.wrapping_sub(0x2026u16 as i16), 1i16] {
        sub4.extend_from_slice(&delta.to_be_bytes());
    }
    for _ in 0..seg_count {
        sub4.extend_from_slice(&0u16.to_be_bytes());
    }
    let mut cmap = Vec::new();
    cmap.extend_from_slice(&0u16.to_be_bytes());
    cmap.extend_from_slice(&1u16.to_be_bytes());
    cmap.extend_from_slice(&3u16.to_be_bytes());
    cmap.extend_from_slice(&1u16.to_be_bytes());
    cmap.extend_from_slice(&12u32.to_be_bytes());
    cmap.extend_from_slice(&sub4);

    assemble_sfnt_tables(&[
        (*b"OS/2", &os2),
        (*b"cmap", &cmap),
        (*b"head", &head),
        (*b"hhea", &hhea),
        (*b"hmtx", &hmtx),
        (*b"maxp", &maxp),
        (*b"name", &name),
        (*b"post", &post),
    ])
}

fn assemble_sfnt_tables(tables: &[([u8; 4], &[u8])]) -> Arc<Vec<u8>> {
    let num_tables = tables.len() as u16;
    let dir_size = 12 + tables.len() * 16;
    let mut data_off = (dir_size + 3) & !3;
    let mut out = vec![0u8; data_off];
    out[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    out[4..6].copy_from_slice(&num_tables.to_be_bytes());
    let mut entry_shift = 0u16;
    while (1u16 << (entry_shift + 1)) <= num_tables {
        entry_shift += 1;
    }
    let search_range = (1u16 << entry_shift) * 16;
    let range_shift = num_tables * 16 - search_range;
    out[6..8].copy_from_slice(&search_range.to_be_bytes());
    out[8..10].copy_from_slice(&entry_shift.to_be_bytes());
    out[10..12].copy_from_slice(&range_shift.to_be_bytes());

    for (idx, (tag, payload)) in tables.iter().enumerate() {
        let rec_off = 12 + idx * 16;
        out[rec_off..rec_off + 4].copy_from_slice(tag);
        out[rec_off + 8..rec_off + 12].copy_from_slice(&(data_off as u32).to_be_bytes());
        out[rec_off + 12..rec_off + 16].copy_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(payload);
        let pad = (4 - (payload.len() & 3)) & 3;
        out.resize(out.len() + pad, 0);
        data_off = out.len();
    }
    Arc::new(out)
}

fn fallback_font() -> Arc<SfntFont> {
    static FALLBACK: OnceLock<Arc<SfntFont>> = OnceLock::new();
    Arc::clone(FALLBACK.get_or_init(|| {
        let bytes = build_fallback_sfnt_bytes();
        Arc::new(parse_sfnt_font(bytes, 0).expect("built-in fallback sfnt must parse"))
    }))
}

// ---- Font Collection & System Font Discovery ----

#[derive(Debug, Clone)]
struct FontFaceMeta {
    num_glyphs: u16,
    weight: u32,
    stretch: u32,
    style: u32,
    is_symbol: bool,
    is_fixed_pitch: bool,
    is_serif: bool,
    metrics: DwriteFontMetrics,
    family_names: Vec<(String, String)>,
    win32_family_names: Vec<(String, String)>,
    win32_subfamily_names: Vec<(String, String)>,
    family_aliases: Vec<String>,
    face_names: Vec<(String, String)>,
    full_names: Vec<(String, String)>,
}

impl FontFaceMeta {
    fn primary_family_name(&self) -> &str {
        self.family_names
            .first()
            .map_or("AnotherLayer Sans", |(_, s)| s.as_str())
    }
}

fn utf16le_path_ref_key(path: &Path) -> Vec<u8> {
    path.to_string_lossy()
        .encode_utf16()
        .flat_map(u16::to_le_bytes)
        .collect()
}

fn unique_memory_ref_key(bytes: &[u8]) -> Vec<u8> {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    for (idx, &b) in bytes.iter().enumerate() {
        h1 ^= u64::from(b);
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 ^= u64::from(b).wrapping_add(idx as u64 & 0xFF);
        h2 = h2.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("al_mem_{h1:016x}_{h2:016x}_{:x}", bytes.len()).into_bytes()
}

#[derive(Debug)]
enum FontFaceSource {
    Memory(Arc<SfntFont>),
    File {
        path: PathBuf,
        file_bytes: Arc<OnceLock<Option<Arc<Vec<u8>>>>>,
        face_index: u32,
        cmap_loc: Option<(u64, usize)>,
        cmap_cache: OnceLock<Option<CmapMapping>>,
        font_cache: OnceLock<Option<Arc<SfntFont>>>,
    },
}

/// Discovered font face entry storing lightweight parsed SFNT metadata up front
/// and lazily reading `cmap` / full font bytes on demand.
#[derive(Debug)]
struct SystemFontEntry {
    meta: FontFaceMeta,
    source: FontFaceSource,
}

impl SystemFontEntry {
    fn from_sfnt(font: Arc<SfntFont>) -> Arc<Self> {
        let primary = font.primary_family_name().to_owned();
        let meta = FontFaceMeta {
            num_glyphs: font.num_glyphs,
            weight: font.weight,
            stretch: font.stretch,
            style: font.style,
            is_symbol: font.is_symbol,
            is_fixed_pitch: font.is_fixed_pitch,
            is_serif: font.is_serif,
            metrics: font.metrics,
            family_names: font.family_names.clone(),
            win32_family_names: font.family_names.clone(),
            win32_subfamily_names: font.face_names.clone(),
            family_aliases: vec![primary],
            face_names: font.face_names.clone(),
            full_names: font.full_names.clone(),
        };
        Arc::new(Self {
            meta,
            source: FontFaceSource::Memory(font),
        })
    }

    fn primary_family_name(&self) -> &str {
        self.meta.primary_family_name()
    }

    fn has_char(&self, codepoint: u32) -> bool {
        match &self.source {
            FontFaceSource::Memory(font) => font.glyph_index(codepoint) != 0,
            FontFaceSource::File {
                path,
                cmap_loc,
                cmap_cache,
                font_cache,
                ..
            } => {
                if let Some(Some(font)) = font_cache.get() {
                    return font.glyph_index(codepoint) != 0;
                }
                let cached = cmap_cache.get_or_init(|| {
                    let &(off, len) = cmap_loc.as_ref()?;
                    if len == 0 || len > MAX_SYSTEM_FONT_CMAP_BYTES {
                        return None;
                    }
                    let mut file = std::fs::File::open(path).ok()?;
                    let file_len = file.metadata().ok()?.len();
                    let raw = read_exact_at(&mut file, off, len, file_len)?;
                    let (cmap, _) = parse_cmap_table(&raw).ok()?;
                    cmap
                });
                cached
                    .as_ref()
                    .is_some_and(|m| m.map_codepoint(codepoint, self.meta.num_glyphs) != 0)
            }
        }
    }

    fn load_sfnt(&self) -> Option<Arc<SfntFont>> {
        match &self.source {
            FontFaceSource::Memory(font) => Some(Arc::clone(font)),
            FontFaceSource::File {
                path,
                file_bytes,
                face_index,
                font_cache,
                ..
            } => font_cache
                .get_or_init(|| {
                    let raw_arc = file_bytes
                        .get_or_init(|| {
                            let meta = std::fs::metadata(path).ok()?;
                            if meta.len() == 0 || meta.len() > DWRITE_MAX_FONT_BYTES as u64 {
                                return None;
                            }
                            let raw = std::fs::read(path).ok()?;
                            Some(Arc::new(raw))
                        })
                        .as_ref()?;
                    let mut font = parse_sfnt_font(Arc::clone(raw_arc), *face_index).ok()?;
                    font.source_ref_key = Some(utf16le_path_ref_key(path));
                    Some(Arc::new(font))
                })
                .clone(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FontCategory {
    Sans,
    Monospace,
    Serif,
}

fn classify_family_name(name: &str) -> Option<FontCategory> {
    let lower = name.trim().to_ascii_lowercase();
    match lower.as_str() {
        "consolas" | "cascadia code" | "cascadia mono" | "courier new" | "courier"
        | "lucida console" | "dejavu sans mono" | "liberation mono" | "ubuntu mono"
        | "ubuntu sans mono" | "noto sans mono" | "monospace" | "ui-monospace"
        | "jetbrains mono" | "fira code" | "hack" | "source code pro" | "inconsolata"
        | "freemono" | "cousine" => Some(FontCategory::Monospace),
        "times new roman" | "times" | "georgia" | "cambria" | "palatino" | "palatino linotype"
        | "book antiqua" | "garamond" | "dejavu serif" | "liberation serif" | "noto serif"
        | "serif" | "ui-serif" | "freeserif" | "charter" | "bitstream charter" => {
            Some(FontCategory::Serif)
        }
        "segoe ui"
        | "arial"
        | "helvetica"
        | "calibri"
        | "tahoma"
        | "verdana"
        | "microsoft sans serif"
        | "trebuchet ms"
        | "candara"
        | "corbel"
        | "dejavu sans"
        | "liberation sans"
        | "ubuntu"
        | "ubuntu sans"
        | "noto sans"
        | "roboto"
        | "inter"
        | "cantarell"
        | "open sans"
        | "sans-serif"
        | "system-ui"
        | "ui-sans-serif"
        | "freesans"
        | "arimo" => Some(FontCategory::Sans),
        _ => None,
    }
}

fn preferred_families_for(category: FontCategory) -> &'static [&'static str] {
    match category {
        FontCategory::Monospace => &[
            "consolas",
            "cascadia mono",
            "cascadia code",
            "dejavu sans mono",
            "liberation mono",
            "ubuntu sans mono",
            "ubuntu mono",
            "noto sans mono",
            "jetbrains mono",
            "fira code",
            "hack",
            "source code pro",
            "inconsolata",
            "cousine",
            "courier new",
            "freemono",
        ],
        FontCategory::Serif => &[
            "times new roman",
            "liberation serif",
            "dejavu serif",
            "noto serif",
            "georgia",
            "cambria",
            "freeserif",
            "garamond",
            "palatino linotype",
            "charter",
            "bitstream charter",
        ],
        FontCategory::Sans => &[
            "segoe ui",
            "liberation sans",
            "dejavu sans",
            "ubuntu sans",
            "ubuntu",
            "noto sans",
            "inter",
            "roboto",
            "arial",
            "helvetica",
            "calibri",
            "tahoma",
            "verdana",
            "cantarell",
            "open sans",
            "freesans",
            "arimo",
        ],
    }
}

#[derive(Debug)]
struct FontFamilyData {
    names: Vec<(String, String)>,
    fonts: Vec<Arc<SystemFontEntry>>,
    is_fixed_pitch: bool,
    is_serif: bool,
    is_symbol: bool,
}

#[derive(Debug)]
struct FontSetEntry {
    entry: Arc<SystemFontEntry>,
    face_index: u32,
    simulations: u32,
    file_state: Option<Arc<FontFileState>>,
    custom_props: Vec<(u32, String, String)>,
}

impl FontSetEntry {
    fn from_system_entry(entry: Arc<SystemFontEntry>) -> Arc<Self> {
        let (face_index, file_state) = match &entry.source {
            FontFaceSource::Memory(sfnt) => {
                let fs = Arc::new(FontFileState {
                    bytes: Arc::clone(&sfnt.bytes),
                    ref_key: sfnt.resolved_ref_key(),
                    file_type: sfnt.file_type,
                    face_type: sfnt.face_type,
                    num_faces: sfnt.num_faces,
                });
                (sfnt.face_index, Some(fs))
            }
            FontFaceSource::File { face_index, .. } => (*face_index, None),
        };
        Arc::new(Self {
            entry,
            face_index,
            simulations: 0,
            file_state,
            custom_props: Vec::new(),
        })
    }

    fn from_sfnt_with_file(
        sfnt: Arc<SfntFont>,
        face_index: u32,
        simulations: u32,
        file_state: Arc<FontFileState>,
    ) -> Arc<Self> {
        Arc::new(Self {
            entry: SystemFontEntry::from_sfnt(sfnt),
            face_index,
            simulations,
            file_state: Some(file_state),
            custom_props: Vec::new(),
        })
    }

    fn resolve_file_state(&self) -> Option<Arc<FontFileState>> {
        if let Some(ref fs) = self.file_state {
            return Some(Arc::clone(fs));
        }
        match &self.entry.source {
            FontFaceSource::Memory(sfnt) => Some(Arc::new(FontFileState {
                bytes: Arc::clone(&sfnt.bytes),
                ref_key: sfnt.resolved_ref_key(),
                file_type: sfnt.file_type,
                face_type: sfnt.face_type,
                num_faces: sfnt.num_faces,
            })),
            FontFaceSource::File {
                path, file_bytes, ..
            } => {
                let raw_arc = file_bytes
                    .get_or_init(|| {
                        let meta = std::fs::metadata(path).ok()?;
                        if meta.len() == 0 || meta.len() > DWRITE_MAX_FONT_BYTES as u64 {
                            return None;
                        }
                        let raw = std::fs::read(path).ok()?;
                        Some(Arc::new(raw))
                    })
                    .as_ref()?;
                let (file_type, face_type, num_faces) = analyze_sfnt_header(raw_arc).unwrap_or((
                    DWRITE_FONT_FILE_TYPE_UNKNOWN,
                    DWRITE_FONT_FACE_TYPE_UNKNOWN,
                    0,
                ));
                let key = utf16le_path_ref_key(path);
                Some(Arc::new(FontFileState {
                    bytes: Arc::clone(raw_arc),
                    ref_key: key,
                    file_type,
                    face_type,
                    num_faces,
                }))
            }
        }
    }

    fn property_pairs(&self, property_id: u32) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = self
            .custom_props
            .iter()
            .filter(|(id, _, _)| *id == property_id)
            .map(|(_, loc, val)| (loc.clone(), val.clone()))
            .collect();
        if !out.is_empty() {
            return out;
        }
        match property_id {
            DWRITE_FONT_PROPERTY_ID_WEIGHT_STRETCH_STYLE_FAMILY_NAME
            | DWRITE_FONT_PROPERTY_ID_WIN32_FAMILY_NAME => {
                if !self.entry.meta.win32_family_names.is_empty() {
                    out = self.entry.meta.win32_family_names.clone();
                } else {
                    out = self.entry.meta.family_names.clone();
                }
            }
            DWRITE_FONT_PROPERTY_ID_TYPOGRAPHIC_FAMILY_NAME => {
                out = self.entry.meta.family_names.clone();
            }
            DWRITE_FONT_PROPERTY_ID_WEIGHT_STRETCH_STYLE_FACE_NAME => {
                if !self.entry.meta.win32_subfamily_names.is_empty() {
                    out = self.entry.meta.win32_subfamily_names.clone();
                } else {
                    out = self.entry.meta.face_names.clone();
                }
            }
            DWRITE_FONT_PROPERTY_ID_FULL_NAME => {
                out = self.entry.meta.full_names.clone();
            }
            DWRITE_FONT_PROPERTY_ID_POSTSCRIPT_NAME => {
                let ps = self
                    .entry
                    .meta
                    .full_names
                    .first()
                    .map(|(_, s)| s.replace(' ', ""))
                    .unwrap_or_else(|| self.entry.primary_family_name().replace(' ', ""));
                out.push(("en-us".to_owned(), ps));
            }
            DWRITE_FONT_PROPERTY_ID_WEIGHT => {
                out.push((String::new(), self.entry.meta.weight.to_string()));
            }
            DWRITE_FONT_PROPERTY_ID_STRETCH => {
                out.push((String::new(), self.entry.meta.stretch.to_string()));
            }
            DWRITE_FONT_PROPERTY_ID_STYLE => {
                out.push((String::new(), self.entry.meta.style.to_string()));
            }
            DWRITE_FONT_PROPERTY_ID_TYPOGRAPHIC_FACE_NAME => {
                out = self.entry.meta.face_names.clone();
            }
            _ => {}
        }
        out
    }

    fn matches_property(&self, prop_id: u32, value: &str, locale: Option<&str>) -> bool {
        let pairs = self.property_pairs(prop_id);
        pairs.iter().any(|(loc, val)| {
            val.eq_ignore_ascii_case(value)
                && locale.map_or(true, |want| {
                    want.is_empty() || loc.eq_ignore_ascii_case(want)
                })
        })
    }

    fn matches_same_source(&self, other: &Self) -> bool {
        if self.face_index != other.face_index || self.simulations != other.simulations {
            return false;
        }
        if Arc::ptr_eq(&self.entry, &other.entry) {
            return true;
        }
        match (&self.file_state, &other.file_state) {
            (Some(a), Some(b)) => {
                Arc::ptr_eq(&a.bytes, &b.bytes) || (a.ref_key == b.ref_key && !a.ref_key.is_empty())
            }
            _ => {
                self.entry
                    .primary_family_name()
                    .eq_ignore_ascii_case(other.entry.primary_family_name())
                    && self.entry.meta.weight == other.entry.meta.weight
                    && self.entry.meta.stretch == other.entry.meta.stretch
                    && self.entry.meta.style == other.entry.meta.style
            }
        }
    }
}

#[derive(Debug)]
struct FontSetData {
    entries: Vec<Arc<FontSetEntry>>,
}

#[derive(Debug, Default)]
struct FontSetBuilderState {
    entries: Vec<Arc<FontSetEntry>>,
}

#[derive(Debug, Default)]
struct InMemoryFontFileLoaderState {
    files: BTreeMap<u32, Arc<FontFileState>>,
    next_key: u32,
}

#[derive(Debug, Clone)]
struct FallbackMapping {
    ranges: Vec<DwriteUnicodeRange>,
    target_families: Vec<String>,
    collection: Option<Arc<FontCollectionData>>,
    base_family: Option<String>,
    scale: f32,
}

#[derive(Debug)]
struct FontFallbackData {
    base_coll: Arc<FontCollectionData>,
    mappings: Vec<FallbackMapping>,
}

#[derive(Debug)]
struct FontFallbackBuilderState {
    base_coll: Arc<FontCollectionData>,
    mappings: Vec<FallbackMapping>,
}

#[derive(Debug)]
struct FontDownloadQueueState {
    generation_count: AtomicU64,
    next_token: AtomicU32,
    listeners: Mutex<BTreeSet<u32>>,
}

impl Default for FontDownloadQueueState {
    fn default() -> Self {
        Self {
            generation_count: AtomicU64::new(1),
            next_token: AtomicU32::new(1),
            listeners: Mutex::new(BTreeSet::new()),
        }
    }
}

#[derive(Debug)]
struct FontCollectionData {
    families: Vec<Arc<FontFamilyData>>,
    /// Map from lowercase primary family name or alias (ID 1 / ID 16) to index in `families`.
    by_name: BTreeMap<String, usize>,
    entries: Vec<Arc<SystemFontEntry>>,
    font_set: Option<Arc<FontSetData>>,
    /// Stable interned `IDWriteFontFace*` COM pointers passed to
    /// `IDWriteTextRenderer::DrawGlyphRun`, keyed by `(resolved_ref_key, face_index)`.
    /// Prevents the heap allocator from reusing a freed `FontFace` pointer address
    /// for a different font face (which breaks callers that cache `FontId` by pointer).
    cached_draw_faces: Mutex<BTreeMap<(Vec<u8>, u32), usize>>,
}

fn oblique_draw_faces() -> &'static Mutex<BTreeSet<usize>> {
    static SET: OnceLock<Mutex<BTreeSet<usize>>> = OnceLock::new();
    SET.get_or_init(|| Mutex::new(BTreeSet::new()))
}

impl Drop for FontCollectionData {
    fn drop(&mut self) {
        if let Ok(mut map) = self.cached_draw_faces.lock() {
            let mut obq = oblique_draw_faces()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for (_, raw) in std::mem::take(&mut *map) {
                obq.remove(&raw);
                let ptr = raw as *mut c_void;
                if is_valid_guest_mut_ptr(ptr) {
                    unsafe { dw_release_impl(ptr) };
                }
            }
        }
    }
}

impl FontCollectionData {
    fn get_or_create_draw_face_with_sim(
        &self,
        font: &Arc<SfntFont>,
        oblique_sim: bool,
    ) -> *mut DWriteComObject {
        let idx_key = if oblique_sim {
            font.face_index | 0x8000_0000
        } else {
            font.face_index & 0x7FFF_FFFF
        };
        let key = (font.resolved_ref_key(), idx_key);
        let mut guard = self
            .cached_draw_faces
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(&raw) = guard.get(&key) {
            return raw as *mut DWriteComObject;
        }
        let obj = alloc_dwrite_com_untracked(DWritePayload::FontFace(Arc::clone(font)));
        if oblique_sim {
            oblique_draw_faces()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(obj as usize);
        }
        guard.insert(key, obj as usize);
        obj
    }
}

type FamilyGroupMap = BTreeMap<
    String,
    (
        Vec<(String, String)>,
        Vec<String>,
        Vec<Arc<SystemFontEntry>>,
    ),
>;

impl FontCollectionData {
    fn from_entries_with_set(
        entries: Vec<Arc<SystemFontEntry>>,
        font_set: Option<Arc<FontSetData>>,
    ) -> Arc<Self> {
        let mut flat_entries = entries.clone();
        let mut grouped: FamilyGroupMap = BTreeMap::new();
        for entry in entries {
            let fam = entry.primary_family_name().to_owned();
            let key = fam.to_ascii_lowercase();
            let slot = grouped.entry(key).or_insert_with(|| {
                let names = if entry.meta.family_names.is_empty() {
                    vec![("en-us".to_owned(), fam)]
                } else {
                    entry.meta.family_names.clone()
                };
                (names, Vec::new(), Vec::new())
            });
            for alias in &entry.meta.family_aliases {
                slot.1.push(alias.clone());
            }
            slot.2.push(entry);
        }

        if grouped.is_empty() {
            let fb = SystemFontEntry::from_sfnt(fallback_font());
            flat_entries.push(Arc::clone(&fb));
            grouped.insert(
                fb.primary_family_name().to_ascii_lowercase(),
                (
                    fb.meta.family_names.clone(),
                    fb.meta.family_aliases.clone(),
                    vec![fb],
                ),
            );
        }

        let mut families = Vec::with_capacity(grouped.len());
        let mut by_name = BTreeMap::new();
        let mut secondary_aliases: Vec<(String, usize)> = Vec::new();
        for (idx, (key, (names, aliases, mut fonts))) in grouped.into_iter().enumerate() {
            fonts.sort_by_key(|f| (f.meta.weight, f.meta.stretch, f.meta.style));
            let is_symbol = fonts.iter().all(|f| f.meta.is_symbol);
            let name_lower = key.as_str();
            let is_fixed_pitch = fonts.iter().any(|f| f.meta.is_fixed_pitch)
                || name_lower.contains("mono")
                || name_lower.contains("courier")
                || name_lower.contains("consolas");
            let is_serif = !is_fixed_pitch
                && (fonts.iter().any(|f| f.meta.is_serif) || name_lower.contains("serif"));
            by_name.insert(key, idx);
            for alias in aliases {
                let a_key = alias.to_ascii_lowercase();
                if !a_key.is_empty() {
                    secondary_aliases.push((a_key, idx));
                }
            }
            families.push(Arc::new(FontFamilyData {
                names,
                fonts,
                is_fixed_pitch,
                is_serif,
                is_symbol,
            }));
        }
        for (a_key, idx) in secondary_aliases {
            by_name.entry(a_key).or_insert(idx);
        }
        Arc::new(Self {
            families,
            by_name,
            entries: flat_entries,
            font_set,
            cached_draw_faces: Mutex::new(BTreeMap::new()),
        })
    }

    fn from_entries(entries: Vec<Arc<SystemFontEntry>>) -> Arc<Self> {
        Self::from_entries_with_set(entries, None)
    }

    fn from_font_set(font_set: Arc<FontSetData>) -> Arc<Self> {
        let entries = font_set
            .entries
            .iter()
            .map(|e| Arc::clone(&e.entry))
            .collect();
        Self::from_entries_with_set(entries, Some(font_set))
    }

    fn to_font_set(&self) -> Arc<FontSetData> {
        if let Some(ref fs) = self.font_set {
            return Arc::clone(fs);
        }
        let entries = self
            .entries
            .iter()
            .map(|e| FontSetEntry::from_system_entry(Arc::clone(e)))
            .collect();
        Arc::new(FontSetData { entries })
    }

    #[cfg(test)]
    fn from_fonts(fonts: Vec<Arc<SfntFont>>) -> Arc<Self> {
        let entries = fonts.into_iter().map(SystemFontEntry::from_sfnt).collect();
        Self::from_entries(entries)
    }

    fn find_exact_family(&self, name: &str) -> Option<usize> {
        self.by_name.get(&name.trim().to_ascii_lowercase()).copied()
    }

    fn best_family_for_category(&self, category: FontCategory) -> Option<usize> {
        for &pref in preferred_families_for(category) {
            if let Some(&idx) = self.by_name.get(pref) {
                if !self.families[idx].is_symbol {
                    return Some(idx);
                }
            }
        }
        match category {
            FontCategory::Monospace => {
                if let Some(idx) = self
                    .families
                    .iter()
                    .position(|f| !f.is_symbol && f.is_fixed_pitch)
                {
                    return Some(idx);
                }
            }
            FontCategory::Serif => {
                if let Some(idx) = self
                    .families
                    .iter()
                    .position(|f| !f.is_symbol && f.is_serif)
                {
                    return Some(idx);
                }
            }
            FontCategory::Sans => {
                if let Some(idx) = self
                    .families
                    .iter()
                    .position(|f| !f.is_symbol && !f.is_fixed_pitch && !f.is_serif)
                {
                    return Some(idx);
                }
            }
        }
        self.families
            .iter()
            .position(|f| !f.is_symbol)
            .or_else(|| (!self.families.is_empty()).then_some(0))
    }

    fn find_family(&self, name: &str) -> Option<usize> {
        if let Some(idx) = self.find_exact_family(name) {
            return Some(idx);
        }
        let category = classify_family_name(name)?;
        self.best_family_for_category(category)
    }

    fn resolve_entry_or_fallback(
        &self,
        family_name: &str,
        weight: u32,
        stretch: u32,
        style: u32,
    ) -> Option<Arc<SystemFontEntry>> {
        if let Some(idx) = self.find_family(family_name) {
            return Some(match_font_in_family(
                &self.families[idx],
                weight,
                stretch,
                style,
            ));
        }
        let cat = classify_family_name(family_name).unwrap_or(FontCategory::Sans);
        if let Some(idx) = self.best_family_for_category(cat) {
            return Some(match_font_in_family(
                &self.families[idx],
                weight,
                stretch,
                style,
            ));
        }
        self.families
            .first()
            .map(|first| match_font_in_family(first, weight, stretch, style))
    }

    fn resolve_font_or_fallback(
        &self,
        family_name: &str,
        weight: u32,
        stretch: u32,
        style: u32,
    ) -> Arc<SfntFont> {
        if let Some(entry) = self.resolve_entry_or_fallback(family_name, weight, stretch, style) {
            if let Some(font) = entry.load_sfnt() {
                return font;
            }
        }
        fallback_font()
    }
}

fn font_match_key(
    weight: u32,
    stretch: u32,
    style: u32,
    target_weight: u32,
    target_stretch: u32,
    target_style: u32,
) -> (u32, u32, u32) {
    let norm_stretch = if target_stretch == 0 {
        DWRITE_FONT_STRETCH_NORMAL
    } else {
        target_stretch
    };
    let norm_weight = if target_weight == 0 {
        DWRITE_FONT_WEIGHT_NORMAL
    } else {
        target_weight
    };
    let stretch_d = stretch.abs_diff(norm_stretch);
    let style_d = if style == target_style {
        0
    } else if style != DWRITE_FONT_STYLE_NORMAL && target_style != DWRITE_FONT_STYLE_NORMAL {
        1
    } else {
        2
    };
    let weight_d = weight.abs_diff(norm_weight);
    (stretch_d, style_d, weight_d)
}

fn match_font_in_family(
    family: &FontFamilyData,
    weight: u32,
    stretch: u32,
    style: u32,
) -> Arc<SystemFontEntry> {
    let best = family
        .fonts
        .iter()
        .min_by_key(|f| {
            font_match_key(
                f.meta.weight,
                f.meta.stretch,
                f.meta.style,
                weight,
                stretch,
                style,
            )
        })
        .expect("family always contains at least one font");
    Arc::clone(best)
}

fn map_fallback_for_text(
    coll: &FontCollectionData,
    base_coll: Option<&FontCollectionData>,
    text_utf16: &[u16],
    base_family: &str,
    weight: u32,
    stretch: u32,
    style: u32,
) -> (
    u32,
    Option<Arc<FontFamilyData>>,
    Option<Arc<SystemFontEntry>>,
    bool,
) {
    if text_utf16.is_empty() {
        return (0, None, None, false);
    }
    let decode_one = |slice: &[u16]| -> (u32, usize) {
        let u0 = slice[0];
        if (0xD800..=0xDBFF).contains(&u0) && slice.len() >= 2 {
            let u1 = slice[1];
            if (0xDC00..=0xDFFF).contains(&u1) {
                let cp = 0x10000 + (((u32::from(u0) - 0xD800) << 10) | (u32::from(u1) - 0xDC00));
                return (cp, 2);
            }
        }
        (u32::from(u0), 1)
    };

    let (first_cp, first_len) = decode_one(text_utf16);
    let mut chosen: Option<(Arc<FontFamilyData>, Arc<SystemFontEntry>, bool)> = None;

    let primary_coll = base_coll.unwrap_or(coll);
    if !base_family.is_empty() {
        if let Some(fam_idx) = primary_coll.find_family(base_family) {
            let fam = &primary_coll.families[fam_idx];
            let entry = match_font_in_family(fam, weight, stretch, style);
            if entry.has_char(first_cp) {
                chosen = Some((Arc::clone(fam), entry, base_coll.is_some()));
            }
        }
    }

    if chosen.is_none() {
        let desired_cat = classify_family_name(base_family).unwrap_or(FontCategory::Sans);
        let mut order: Vec<usize> = (0..coll.families.len()).collect();
        order.sort_by_key(|&idx| {
            let fam = &coll.families[idx];
            let cat_rank = if fam.is_symbol {
                3u8
            } else {
                match desired_cat {
                    FontCategory::Monospace if fam.is_fixed_pitch => 0,
                    FontCategory::Serif if fam.is_serif => 0,
                    FontCategory::Sans if !fam.is_fixed_pitch && !fam.is_serif => 0,
                    _ => 1,
                }
            };
            (cat_rank, idx)
        });
        for idx in order {
            let fam = &coll.families[idx];
            let entry = match_font_in_family(fam, weight, stretch, style);
            if entry.has_char(first_cp) {
                chosen = Some((Arc::clone(fam), entry, false));
                break;
            }
        }
    }

    let Some((fam, entry, from_base_coll)) = chosen else {
        return (first_len as u32, None, None, false);
    };
    let mut mapped_len = first_len;
    while mapped_len < text_utf16.len() {
        let (cp, step) = decode_one(&text_utf16[mapped_len..]);
        if !entry.has_char(cp) {
            break;
        }
        mapped_len += step;
    }
    (mapped_len as u32, Some(fam), Some(entry), from_base_coll)
}

fn read_exact_at(
    file: &mut std::fs::File,
    offset: u64,
    len: usize,
    file_len: u64,
) -> Option<Vec<u8>> {
    let end = offset.checked_add(len as u64)?;
    if end > file_len {
        return None;
    }
    file.seek(SeekFrom::Start(offset)).ok()?;
    let mut buf = vec![0u8; len];
    file.read_exact(&mut buf).ok()?;
    Some(buf)
}

fn scan_sfnt_face_header(
    file: &mut std::fs::File,
    file_len: u64,
    path: &Path,
    file_bytes: &Arc<OnceLock<Option<Arc<Vec<u8>>>>>,
    sfnt_offset: u64,
    face_index: u32,
) -> Option<Arc<SystemFontEntry>> {
    let sfnt_hdr = read_exact_at(file, sfnt_offset, 12, file_len)?;
    let sfnt_tag = &sfnt_hdr[0..4];
    if sfnt_tag != b"OTTO" && sfnt_tag != [0x00, 0x01, 0x00, 0x00] && sfnt_tag != b"true" {
        return None;
    }
    let num_tables = u16::from_be_bytes([sfnt_hdr[4], sfnt_hdr[5]]);
    if num_tables == 0 || num_tables > DWRITE_MAX_SFNT_TABLES {
        return None;
    }
    let dir = read_exact_at(
        file,
        sfnt_offset.checked_add(12)?,
        usize::from(num_tables) * 16,
        file_len,
    )?;

    let mut head_loc = None;
    let mut hhea_loc = None;
    let mut maxp_loc = None;
    let mut hmtx_present = false;
    let mut os2_loc = None;
    let mut post_loc = None;
    let mut name_loc = None;
    let mut cmap_loc: Option<(u64, usize)> = None;

    for i in 0..usize::from(num_tables) {
        let rec = &dir[i * 16..i * 16 + 16];
        let tag = [rec[0], rec[1], rec[2], rec[3]];
        let tbl_off = u64::from(u32::from_be_bytes([rec[8], rec[9], rec[10], rec[11]]));
        let tbl_len = u32::from_be_bytes([rec[12], rec[13], rec[14], rec[15]]) as usize;
        if tbl_off.checked_add(tbl_len as u64)? > file_len {
            return None;
        }
        match &tag {
            b"head" => head_loc = Some((tbl_off, tbl_len)),
            b"hhea" => hhea_loc = Some((tbl_off, tbl_len)),
            b"maxp" => maxp_loc = Some((tbl_off, tbl_len)),
            b"hmtx" => hmtx_present = tbl_len > 0,
            b"OS/2" => os2_loc = Some((tbl_off, tbl_len)),
            b"post" => post_loc = Some((tbl_off, tbl_len)),
            b"name" => name_loc = Some((tbl_off, tbl_len)),
            b"cmap" => cmap_loc = Some((tbl_off, tbl_len)),
            _ => {}
        }
    }

    let (head_off, head_len) = head_loc?;
    let (hhea_off, hhea_len) = hhea_loc?;
    let (maxp_off, maxp_len) = maxp_loc?;
    let (name_off, name_len) = name_loc?;
    if !hmtx_present
        || head_len < 54
        || hhea_len < 36
        || maxp_len < 6
        || !(6..=MAX_SYSTEM_FONT_NAME_TABLE_BYTES).contains(&name_len)
    {
        return None;
    }

    let head = read_exact_at(file, head_off, 54, file_len)?;
    let hr = BeReader::new(&head);
    let units_per_em = hr.u16(18).ok()?;
    if !(16..=16384).contains(&units_per_em) {
        return None;
    }
    let mac_style = hr.u16(44).ok()?;

    let maxp = read_exact_at(file, maxp_off, 6, file_len)?;
    let num_glyphs = BeReader::new(&maxp).u16(4).ok()?;
    if num_glyphs == 0 {
        return None;
    }

    let hhea = read_exact_at(file, hhea_off, 36, file_len)?;
    let hh = BeReader::new(&hhea);
    let hhea_ascender = hh.i16(4).ok()?;
    let hhea_descender = hh.i16(6).ok()?;
    let hhea_line_gap = hh.i16(8).ok()?;
    let number_of_h_metrics = hh.u16(34).ok()?;
    if number_of_h_metrics == 0 || number_of_h_metrics > num_glyphs {
        return None;
    }

    let mut weight = if (mac_style & 1) != 0 {
        DWRITE_FONT_WEIGHT_BOLD
    } else {
        DWRITE_FONT_WEIGHT_NORMAL
    };
    let mut stretch = DWRITE_FONT_STRETCH_NORMAL;
    let mut style = if (mac_style & 2) != 0 {
        DWRITE_FONT_STYLE_ITALIC
    } else {
        DWRITE_FONT_STYLE_NORMAL
    };
    let mut os2_typo_metrics = false;
    let mut os2_typo_ascender: i16 = 0;
    let mut os2_typo_descender: i16 = 0;
    let mut os2_typo_line_gap: i16 = 0;
    let mut os2_win_ascent: u16 = 0;
    let mut os2_win_descent: u16 = 0;
    let mut os2_x_height: Option<u16> = None;
    let mut os2_cap_height: Option<u16> = None;
    let mut os2_strike_size: Option<u16> = None;
    let mut os2_strike_pos: Option<i16> = None;
    let mut is_serif = false;
    let mut is_fixed_pitch = false;

    if let Some((os2_off, os2_len)) = os2_loc {
        if os2_len >= 78 {
            if let Some(os2) = read_exact_at(file, os2_off, os2_len.min(96), file_len) {
                let or = BeReader::new(&os2);
                if let (
                    Ok(version),
                    Ok(us_weight),
                    Ok(us_width),
                    Ok(strike_sz),
                    Ok(strike_pos),
                    Ok(family_class),
                    Ok(fs_selection),
                    Ok(typo_asc),
                    Ok(typo_desc),
                    Ok(typo_gap),
                    Ok(win_asc),
                    Ok(win_desc),
                ) = (
                    or.u16(0),
                    or.u16(4),
                    or.u16(6),
                    or.i16(26),
                    or.i16(28),
                    or.u16(30),
                    or.u16(62),
                    or.i16(68),
                    or.i16(70),
                    or.i16(72),
                    or.u16(74),
                    or.u16(76),
                ) {
                    if (1..=1000).contains(&us_weight) {
                        weight = u32::from(us_weight);
                    }
                    if (1..=9).contains(&us_width) {
                        stretch = u32::from(us_width);
                    }
                    if strike_sz > 0 {
                        os2_strike_size = Some(strike_sz as u16);
                        os2_strike_pos = Some(strike_pos);
                    }
                    let family_class_major = (family_class >> 8) as u8;
                    if matches!(family_class_major, 1..=5 | 7) {
                        is_serif = true;
                    }
                    if os2.len() >= 36 && os2[32] == 2 && os2[35] == 9 {
                        is_fixed_pitch = true;
                    }
                    if (fs_selection & 0x0001) != 0 {
                        style = DWRITE_FONT_STYLE_ITALIC;
                    } else if (fs_selection & 0x0200) != 0 {
                        style = DWRITE_FONT_STYLE_OBLIQUE;
                    }
                    if (fs_selection & 0x0020) != 0 && weight < DWRITE_FONT_WEIGHT_BOLD {
                        weight = DWRITE_FONT_WEIGHT_BOLD;
                    }
                    os2_typo_metrics = (fs_selection & 0x0080) != 0;
                    os2_typo_ascender = typo_asc;
                    os2_typo_descender = typo_desc;
                    os2_typo_line_gap = typo_gap;
                    os2_win_ascent = win_asc;
                    os2_win_descent = win_desc;
                    if version >= 2 && os2.len() >= 96 {
                        if let (Ok(xh), Ok(ch)) = (or.i16(86), or.i16(88)) {
                            if xh > 0 {
                                os2_x_height = Some(xh as u16);
                            }
                            if ch > 0 {
                                os2_cap_height = Some(ch as u16);
                            }
                        }
                    }
                }
            }
        }
    }

    let mut underline_position = -((i32::from(units_per_em) / 10).max(1)) as i16;
    let mut underline_thickness = (units_per_em / 20).max(1);
    if let Some((post_off, post_len)) = post_loc {
        if post_len >= 12 {
            if let Some(post) = read_exact_at(file, post_off, post_len.min(32), file_len) {
                let pr = BeReader::new(&post);
                if let (Ok(up), Ok(ut)) = (pr.i16(8), pr.i16(10)) {
                    underline_position = up;
                    if ut > 0 {
                        underline_thickness = ut as u16;
                    }
                }
                if post.len() >= 16 {
                    let fp = u32::from_be_bytes([post[12], post[13], post[14], post[15]]);
                    if fp != 0 {
                        is_fixed_pitch = true;
                    }
                }
            }
        }
    }

    let ascent = if os2_typo_metrics && os2_typo_ascender > 0 {
        os2_typo_ascender as u16
    } else if os2_win_ascent > 0 {
        os2_win_ascent
    } else if hhea_ascender > 0 {
        hhea_ascender as u16
    } else {
        ((u32::from(units_per_em) * 4) / 5) as u16
    };
    let descent = if os2_typo_metrics && os2_typo_descender != 0 {
        os2_typo_descender.unsigned_abs()
    } else if os2_win_descent > 0 {
        os2_win_descent
    } else if hhea_descender != 0 {
        hhea_descender.unsigned_abs()
    } else {
        units_per_em / 5
    };
    let line_gap = if os2_typo_metrics {
        os2_typo_line_gap
    } else {
        hhea_line_gap
    };
    let cap_height = os2_cap_height.unwrap_or_else(|| ((u32::from(ascent) * 7) / 10) as u16);
    let x_height = os2_x_height.unwrap_or_else(|| (ascent / 2).max(1));
    let strikethrough_thickness = os2_strike_size.unwrap_or(underline_thickness);
    let strikethrough_position = os2_strike_pos.unwrap_or((x_height as i16) / 2);

    let metrics = DwriteFontMetrics {
        design_units_per_em: units_per_em,
        ascent,
        descent,
        line_gap,
        cap_height,
        x_height,
        underline_position,
        underline_thickness,
        strikethrough_position,
        strikethrough_thickness,
    };

    // Inspect only the small `cmap` header directory to detect symbol encoding (3, 0).
    let mut is_symbol = false;
    if let Some((cmap_off, cmap_len)) = cmap_loc {
        if cmap_len >= 4 {
            if let Some(cmap_hdr) = read_exact_at(file, cmap_off, 4, file_len) {
                let n = u16::from_be_bytes([cmap_hdr[2], cmap_hdr[3]]).min(64);
                let dir_bytes = usize::from(n) * 8;
                if cmap_len >= 4 + dir_bytes {
                    if let Some(cmap_dir) = read_exact_at(file, cmap_off + 4, dir_bytes, file_len) {
                        for i in 0..usize::from(n) {
                            let rec = &cmap_dir[i * 8..i * 8 + 8];
                            let plat = u16::from_be_bytes([rec[0], rec[1]]);
                            let enc = u16::from_be_bytes([rec[2], rec[3]]);
                            if plat == 3 && enc == 0 {
                                is_symbol = true;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    let name_bytes = read_exact_at(file, name_off, name_len, file_len)?;
    let parsed_names = parse_name_table_full(&name_bytes);
    if parsed_names.family_names.is_empty() {
        return None;
    }

    Some(Arc::new(SystemFontEntry {
        meta: FontFaceMeta {
            num_glyphs,
            weight,
            stretch,
            style,
            is_symbol,
            is_fixed_pitch,
            is_serif,
            metrics,
            family_names: parsed_names.family_names,
            win32_family_names: parsed_names.win32_family_names,
            win32_subfamily_names: parsed_names.win32_subfamily_names,
            family_aliases: parsed_names.all_family_aliases,
            face_names: parsed_names.face_names,
            full_names: parsed_names.full_names,
        },
        source: FontFaceSource::File {
            path: path.to_path_buf(),
            file_bytes: Arc::clone(file_bytes),
            face_index,
            cmap_loc,
            cmap_cache: OnceLock::new(),
            font_cache: OnceLock::new(),
        },
    }))
}

fn scan_font_file_headers(path: &Path) -> Vec<Arc<SystemFontEntry>> {
    let Ok(mut file) = std::fs::File::open(path) else {
        return Vec::new();
    };
    let Ok(meta) = file.metadata() else {
        return Vec::new();
    };
    let file_len = meta.len();
    if file_len < 12 || file_len > DWRITE_MAX_FONT_BYTES as u64 {
        return Vec::new();
    }
    let Some(hdr) = read_exact_at(&mut file, 0, 12, file_len) else {
        return Vec::new();
    };
    let file_bytes = Arc::new(OnceLock::new());
    let tag = &hdr[0..4];
    let face_offsets: Vec<u64> = if tag == b"ttcf" {
        let major = u16::from_be_bytes([hdr[4], hdr[5]]);
        if major != 1 && major != 2 {
            return Vec::new();
        }
        let num_faces = u32::from_be_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
        if num_faces == 0 || num_faces > DWRITE_MAX_TTC_FACES {
            return Vec::new();
        }
        let scan_faces = num_faces.min(MAX_TTC_DISCOVERY_FACES);
        let Some(off_buf) = read_exact_at(&mut file, 12, (scan_faces as usize) * 4, file_len)
        else {
            return Vec::new();
        };
        off_buf
            .chunks_exact(4)
            .map(|c| u64::from(u32::from_be_bytes([c[0], c[1], c[2], c[3]])))
            .collect()
    } else if tag == b"OTTO" || tag == [0x00, 0x01, 0x00, 0x00] || tag == b"true" {
        vec![0u64]
    } else {
        return Vec::new();
    };

    let mut out = Vec::with_capacity(face_offsets.len());
    for (face_idx, sfnt_off) in face_offsets.into_iter().enumerate() {
        if let Some(entry) = scan_sfnt_face_header(
            &mut file,
            file_len,
            path,
            &file_bytes,
            sfnt_off,
            face_idx as u32,
        ) {
            out.push(entry);
        }
    }
    out
}

fn collect_font_files_recursive(
    dir: &Path,
    depth: usize,
    out: &mut Vec<PathBuf>,
    visited_dirs: &mut BTreeSet<PathBuf>,
    max_files: usize,
) {
    if depth > MAX_SYSTEM_FONT_DEPTH || out.len() >= max_files {
        return;
    }
    if let Ok(canon) = std::fs::canonicalize(dir) {
        if !visited_dirs.insert(canon) {
            return;
        }
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(Result::ok).map(|e| e.path()).collect();
    paths.sort();
    for path in paths {
        if out.len() >= max_files {
            break;
        }
        if path.is_dir() {
            collect_font_files_recursive(&path, depth + 1, out, visited_dirs, max_files);
        } else if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            if ext.eq_ignore_ascii_case("ttf")
                || ext.eq_ignore_ascii_case("otf")
                || ext.eq_ignore_ascii_case("ttc")
            {
                out.push(path);
            }
        }
    }
}

fn split_font_dirs(raw: &str) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut cur = String::new();
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let ch = bytes[i] as char;
        let is_drive_colon = ch == ':'
            && cur.len() == 1
            && cur.as_bytes()[0].is_ascii_alphabetic()
            && bytes.get(i + 1).is_some_and(|&b| b == b'\\' || b == b'/');
        if ch == ';' || (ch == ':' && !is_drive_colon) {
            let trimmed = cur.trim();
            if !trimmed.is_empty() {
                dirs.push(PathBuf::from(trimmed));
            }
            cur.clear();
        } else {
            cur.push(ch);
        }
        i += 1;
    }
    let trimmed = cur.trim();
    if !trimmed.is_empty() {
        dirs.push(PathBuf::from(trimmed));
    }
    dirs
}

fn default_system_font_dirs() -> Vec<PathBuf> {
    if let Ok(override_raw) = std::env::var("AL_FONT_DIRS") {
        let custom = split_font_dirs(&override_raw);
        if !custom.is_empty() {
            return custom;
        }
    }
    let mut dirs = Vec::new();
    #[cfg(target_os = "windows")]
    {
        if let Some(windir) = std::env::var_os("WINDIR") {
            dirs.push(PathBuf::from(windir).join("Fonts"));
        } else {
            dirs.push(PathBuf::from(r"C:\Windows\Fonts"));
        }
        if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA") {
            dirs.push(
                PathBuf::from(local_app_data)
                    .join("Microsoft")
                    .join("Windows")
                    .join("Fonts"),
            );
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        dirs.push(PathBuf::from("/usr/share/fonts"));
        dirs.push(PathBuf::from("/usr/local/share/fonts"));
        if let Some(xdg_data) = std::env::var_os("XDG_DATA_HOME") {
            if !xdg_data.is_empty() {
                dirs.push(PathBuf::from(xdg_data).join("fonts"));
            }
        }
        if let Some(home) = std::env::var_os("HOME") {
            let p = PathBuf::from(home).join(".local/share/fonts");
            if !dirs.contains(&p) {
                dirs.push(p);
            }
        }
    }
    dirs
}

/// Scans `dirs` for `.ttf` / `.otf` / `.ttc` files using bounded SFNT header reads
/// and builds a [`FontCollectionData`], falling back to the built-in font when empty.
fn build_collection_from_dirs(dirs: &[PathBuf]) -> Arc<FontCollectionData> {
    let mut files = Vec::new();
    let mut visited_dirs = BTreeSet::new();
    for dir in dirs {
        collect_font_files_recursive(dir, 0, &mut files, &mut visited_dirs, MAX_SYSTEM_FONT_FILES);
    }

    let mut entries = Vec::new();
    for path in files {
        let mut faces = scan_font_file_headers(&path);
        entries.append(&mut faces);
    }

    FontCollectionData::from_entries(entries)
}

fn system_font_collection(force_refresh: bool) -> Arc<FontCollectionData> {
    static SYS_COLLECTION: OnceLock<Mutex<Option<Arc<FontCollectionData>>>> = OnceLock::new();
    let lock = SYS_COLLECTION.get_or_init(|| Mutex::new(None));
    if !force_refresh {
        let guard = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = guard.as_ref() {
            return Arc::clone(existing);
        }
    }
    // Scan the filesystem outside the mutex to prevent contention and re-entrancy.
    let built = build_collection_from_dirs(&default_system_font_dirs());
    let mut guard = lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *guard = Some(Arc::clone(&built));
    built
}

// ---- UTF-16 Text Layout Engine ----

struct ComRefPtr(*mut c_void);

unsafe impl Send for ComRefPtr {}
unsafe impl Sync for ComRefPtr {}

impl ComRefPtr {
    unsafe fn from_raw_addref(ptr: *mut c_void) -> Option<Self> {
        if !is_valid_guest_mut_ptr(ptr) {
            return None;
        }
        let vtbl = unsafe { *ptr.cast::<*const *const c_void>() };
        if !is_valid_guest_ptr(vtbl) {
            return None;
        }
        #[cfg(target_arch = "x86_64")]
        type AddRefFn = unsafe extern "win64" fn(*mut c_void) -> u32;
        #[cfg(not(target_arch = "x86_64"))]
        type AddRefFn = unsafe extern "system" fn(*mut c_void) -> u32;
        let add_ref: AddRefFn = unsafe { std::mem::transmute_copy(&*vtbl.add(1)) };
        unsafe { add_ref(ptr) };
        Some(Self(ptr))
    }

    fn as_ptr(&self) -> *mut c_void {
        self.0
    }
}

impl std::fmt::Debug for ComRefPtr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("ComRefPtr").field(&self.0).finish()
    }
}

impl PartialEq for ComRefPtr {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl Clone for ComRefPtr {
    fn clone(&self) -> Self {
        unsafe { Self::from_raw_addref(self.0) }.expect("live COM pointer")
    }
}

impl Drop for ComRefPtr {
    fn drop(&mut self) {
        if !is_valid_guest_mut_ptr(self.0) {
            return;
        }
        let vtbl = unsafe { *self.0.cast::<*const *const c_void>() };
        if !is_valid_guest_ptr(vtbl) {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        type ReleaseFn = unsafe extern "win64" fn(*mut c_void) -> u32;
        #[cfg(not(target_arch = "x86_64"))]
        type ReleaseFn = unsafe extern "system" fn(*mut c_void) -> u32;
        let release: ReleaseFn = unsafe { std::mem::transmute_copy(&*vtbl.add(2)) };
        unsafe { release(self.0) };
    }
}

unsafe fn query_inline_object_metrics(ptr: *mut c_void) -> Option<DwriteInlineObjectMetrics> {
    if !is_valid_guest_mut_ptr(ptr) {
        return None;
    }
    let vtbl = unsafe { *ptr.cast::<*const *const c_void>() };
    if !is_valid_guest_ptr(vtbl) {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    type GetMetricsFn =
        unsafe extern "win64" fn(*mut c_void, *mut DwriteInlineObjectMetrics) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type GetMetricsFn =
        unsafe extern "system" fn(*mut c_void, *mut DwriteInlineObjectMetrics) -> i32;
    let get_metrics: GetMetricsFn = unsafe { std::mem::transmute_copy(&*vtbl.add(4)) };
    let mut m = DwriteInlineObjectMetrics::default();
    let hr = unsafe { get_metrics(ptr, &mut m) };
    if hr < 0
        || !m.width.is_finite()
        || !m.height.is_finite()
        || !m.baseline.is_finite()
        || m.width < 0.0
        || m.height < 0.0
    {
        return None;
    }
    Some(m)
}

#[allow(clippy::too_many_arguments)]
unsafe fn call_inline_object_draw(
    ptr: *mut c_void,
    ctx: *mut c_void,
    renderer: *mut c_void,
    origin_x: f32,
    origin_y: f32,
    is_sideways: i32,
    is_rtl: i32,
    effect: *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(ptr) {
        return E_INVALIDARG;
    }
    let vtbl = unsafe { *ptr.cast::<*const *const c_void>() };
    if !is_valid_guest_ptr(vtbl) {
        return E_INVALIDARG;
    }
    #[cfg(target_arch = "x86_64")]
    type DrawFn = unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        *mut c_void,
        f32,
        f32,
        i32,
        i32,
        *mut c_void,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type DrawFn = unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        *mut c_void,
        f32,
        f32,
        i32,
        i32,
        *mut c_void,
    ) -> i32;
    let draw: DrawFn = unsafe { std::mem::transmute_copy(&*vtbl.add(3)) };
    unsafe {
        draw(
            ptr,
            ctx,
            renderer,
            origin_x,
            origin_y,
            is_sideways,
            is_rtl,
            effect,
        )
    }
}

#[derive(Debug, Clone)]
struct EllipsisSignInfo {
    font: Arc<SfntFont>,
    font_size: f32,
    glyph_id: u16,
    glyph_count: usize,
    advance: f32,
    fallback_char: Option<char>,
}

#[derive(Debug, Clone)]
struct TextFormatState {
    font_family: String,
    font_collection: Arc<FontCollectionData>,
    font_weight: u32,
    font_style: u32,
    font_stretch: u32,
    font_size: f32,
    locale_name: String,
    text_alignment: u32,
    paragraph_alignment: u32,
    word_wrapping: u32,
    reading_direction: u32,
    flow_direction: u32,
    incremental_tab_stop: f32,
    trimming: DwriteTrimming,
    trimming_sign: Option<ComRefPtr>,
    trimming_sign_metrics: Option<DwriteInlineObjectMetrics>,
    line_spacing_method: u32,
    line_spacing: f32,
    baseline: f32,
}

impl TextFormatState {
    fn resolve_font(&self) -> Arc<SfntFont> {
        self.font_collection.resolve_font_or_fallback(
            &self.font_family,
            self.font_weight,
            self.font_stretch,
            self.font_style,
        )
    }
}

#[derive(Debug, Clone)]
struct TextRangeOverride {
    start: u32,
    end: u32,
    font_family: Option<String>,
    font_collection: Option<Arc<FontCollectionData>>,
    font_weight: Option<u32>,
    font_style: Option<u32>,
    font_stretch: Option<u32>,
    font_size: Option<f32>,
    underline: Option<bool>,
    strikethrough: Option<bool>,
    locale_name: Option<String>,
    inline_object: Option<ComRefPtr>,
    inline_object_metrics: Option<DwriteInlineObjectMetrics>,
    is_inline_clear: bool,
    drawing_effect: Option<ComRefPtr>,
    is_drawing_effect_clear: bool,
}

#[derive(Debug, Clone)]
struct LayoutCluster {
    utf16_start: u32,
    utf16_len: u16,
    codepoint: u32,
    glyph_id: u16,
    font: Arc<SfntFont>,
    font_size: f32,
    width: f32,
    is_whitespace: bool,
    is_newline: bool,
    can_wrap_after: bool,
    left: f32,
    inline_object: Option<ComRefPtr>,
    inline_metrics: Option<DwriteInlineObjectMetrics>,
    drawing_effect: Option<ComRefPtr>,
    oblique_sim: bool,
    underline: bool,
    strikethrough: bool,
}

#[derive(Debug, Clone)]
struct LaidOutLine {
    cluster_start: usize,
    cluster_end: usize,
    visible_cluster_end: usize,
    trimmed_suffix_start: Option<usize>,
    trimmed_suffix_x: f32,
    utf16_start: u32,
    utf16_len: u32,
    trailing_ws_utf16: u32,
    newline_utf16: u32,
    full_width: f32,
    left: f32,
    top: f32,
    height: f32,
    baseline: f32,
    is_trimmed: bool,
    trimming_sign_x: f32,
}

#[derive(Debug, Clone)]
struct ComputedLayout {
    clusters: Vec<LayoutCluster>,
    lines: Vec<LaidOutLine>,
    text_metrics: DwriteTextMetrics,
    overhang_metrics: DwriteOverhangMetrics,
    min_width: f32,
    font: Arc<SfntFont>,
}

#[derive(Debug)]
struct TextLayoutState {
    text_utf16: Vec<u16>,
    format: TextFormatState,
    max_width: f32,
    max_height: f32,
    overrides: Vec<TextRangeOverride>,
    cached: Option<ComputedLayout>,
}

impl TextLayoutState {
    fn invalidate(&mut self) {
        self.cached = None;
    }

    fn effective_style_and_requested_at(&self, pos: u32) -> (Arc<SfntFont>, f32, u32) {
        let mut family = self.format.font_family.as_str();
        let mut coll = &self.format.font_collection;
        let mut weight = self.format.font_weight;
        let mut style = self.format.font_style;
        let mut stretch = self.format.font_stretch;
        let mut size = self.format.font_size;

        for ov in &self.overrides {
            if pos >= ov.start && pos < ov.end {
                if let Some(ref f) = ov.font_family {
                    family = f.as_str();
                }
                if let Some(ref c) = ov.font_collection {
                    coll = c;
                }
                if let Some(w) = ov.font_weight {
                    weight = w;
                }
                if let Some(st) = ov.font_style {
                    style = st;
                }
                if let Some(sr) = ov.font_stretch {
                    stretch = sr;
                }
                if let Some(sz) = ov.font_size {
                    size = sz;
                }
            }
        }
        (
            coll.resolve_font_or_fallback(family, weight, stretch, style),
            size,
            style,
        )
    }

    fn effective_drawing_effect_at(&self, pos: u32) -> Option<ComRefPtr> {
        let mut res: Option<ComRefPtr> = None;
        for ov in &self.overrides {
            if pos >= ov.start && pos < ov.end {
                if ov.is_drawing_effect_clear {
                    res = None;
                } else if let Some(ref obj) = ov.drawing_effect {
                    res = Some(obj.clone());
                }
            }
        }
        res
    }

    fn effective_inline_object_at(
        &self,
        pos: u32,
    ) -> Option<(ComRefPtr, DwriteInlineObjectMetrics, u32)> {
        let mut res: Option<(ComRefPtr, DwriteInlineObjectMetrics, u32)> = None;
        for ov in &self.overrides {
            if pos >= ov.start && pos < ov.end {
                if ov.is_inline_clear {
                    res = None;
                } else if let (Some(ref obj), Some(metrics)) =
                    (&ov.inline_object, ov.inline_object_metrics)
                {
                    res = Some((obj.clone(), metrics, ov.end));
                }
            }
        }
        res
    }

    fn effective_decorations_at(&self, pos: u32) -> (bool, bool) {
        let mut underline = false;
        let mut strikethrough = false;
        for ov in &self.overrides {
            if pos >= ov.start && pos < ov.end {
                if let Some(u) = ov.underline {
                    underline = u;
                }
                if let Some(s) = ov.strikethrough {
                    strikethrough = s;
                }
            }
        }
        (underline, strikethrough)
    }

    fn contiguous_override_range<T: PartialEq>(
        &self,
        pos: u32,
        mut query: impl FnMut(u32) -> T,
    ) -> DwriteTextRange {
        let text_len = self.text_utf16.len() as u32;
        if pos >= text_len {
            return DwriteTextRange {
                start_position: pos,
                length: 0,
            };
        }
        let target = query(pos);
        let mut end = pos + 1;
        while end < text_len && query(end) == target {
            end += 1;
        }
        DwriteTextRange {
            start_position: pos,
            length: end - pos,
        }
    }

    fn ensure_computed(&mut self) -> &ComputedLayout {
        if self.cached.is_none() {
            self.recompute_layout();
        }
        self.cached.as_ref().expect("just computed")
    }

    fn recompute_layout(&mut self) {
        let base_font = self.format.resolve_font();
        let base_scale = self.format.font_size / f32::from(base_font.units_per_em.max(1));
        let default_asc = f32::from(base_font.metrics.ascent) * base_scale;
        let default_desc = f32::from(base_font.metrics.descent) * base_scale;
        let default_gap = f32::from(base_font.metrics.line_gap.max(0)) * base_scale;
        let natural_h = (default_asc + default_desc + default_gap).max(1.0);
        let (base_line_height, base_line_baseline) = match self.format.line_spacing_method {
            DWRITE_LINE_SPACING_METHOD_UNIFORM => {
                (self.format.line_spacing.max(1.0), self.format.baseline)
            }
            DWRITE_LINE_SPACING_METHOD_PROPORTIONAL => (
                (natural_h * self.format.line_spacing).max(1.0),
                default_asc * self.format.baseline,
            ),
            _ => (natural_h, default_asc),
        };

        // 1. Clusterize UTF-16 input into scalar codepoints, inline objects, & advance widths.
        let mut clusters = Vec::new();
        let mut i = 0usize;
        let units = &self.text_utf16;
        let has_overrides = !self.overrides.is_empty();
        while i < units.len() {
            let start = i as u32;
            if has_overrides {
                if let Some((io_obj, io_metrics, ov_end)) = self.effective_inline_object_at(start) {
                    let end = (ov_end as usize).min(units.len()).max(i + 1);
                    let u_len = (end - i).min(u16::MAX as usize) as u16;
                    i += usize::from(u_len);
                    let safe_io_width = if io_metrics.width.is_finite() {
                        io_metrics.width.clamp(0.0, MAX_DWRITE_FONT_SIZE * 4.0)
                    } else {
                        0.0
                    };
                    let safe_io_metrics = DwriteInlineObjectMetrics {
                        width: safe_io_width,
                        height: if io_metrics.height.is_finite() {
                            io_metrics.height.clamp(0.0, MAX_DWRITE_FONT_SIZE * 4.0)
                        } else {
                            0.0
                        },
                        baseline: if io_metrics.baseline.is_finite() {
                            io_metrics
                                .baseline
                                .clamp(-MAX_DWRITE_FONT_SIZE * 4.0, MAX_DWRITE_FONT_SIZE * 4.0)
                        } else {
                            0.0
                        },
                        supports_sideways: io_metrics.supports_sideways,
                    };
                    clusters.push(LayoutCluster {
                        utf16_start: start,
                        utf16_len: u_len,
                        codepoint: 0xFFFC,
                        glyph_id: 0,
                        font: Arc::clone(&base_font),
                        font_size: self.format.font_size,
                        width: safe_io_width,
                        is_whitespace: false,
                        is_newline: false,
                        can_wrap_after: true,
                        left: 0.0,
                        inline_object: Some(io_obj),
                        inline_metrics: Some(safe_io_metrics),
                        drawing_effect: self.effective_drawing_effect_at(start),
                        oblique_sim: false,
                        underline: false,
                        strikethrough: false,
                    });
                    continue;
                }
            }
            let u0 = units[i];
            let (cp, u_len) = if u0 == 0x000D && i + 1 < units.len() && units[i + 1] == 0x000A {
                i += 2;
                (0x000A_u32, 2u16)
            } else if (0xD800..=0xDBFF).contains(&u0)
                && i + 1 < units.len()
                && (0xDC00..=0xDFFF).contains(&units[i + 1])
            {
                let hi = u32::from(u0 - 0xD800);
                let lo = u32::from(units[i + 1] - 0xDC00);
                let scalar = 0x1_0000 + ((hi << 10) | lo);
                i += 2;
                (scalar, 2u16)
            } else {
                i += 1;
                (u32::from(u0), 1u16)
            };

            let is_newline = cp == 0x000A || cp == 0x000D;
            let ch = char::from_u32(cp);
            let is_whitespace =
                is_newline || ch.is_some_and(|c| c == ' ' || c == '\t' || c.is_whitespace());

            let (cluster_font, cluster_size, glyph_id, width, req_style, deco, effect) =
                if is_newline {
                    (
                        Arc::clone(&base_font),
                        self.format.font_size,
                        0,
                        0.0,
                        self.format.font_style,
                        (false, false),
                        None,
                    )
                } else if !has_overrides {
                    let gid = base_font.glyph_index(cp);
                    let (adv, _) = base_font.h_metric(gid);
                    (
                        Arc::clone(&base_font),
                        self.format.font_size,
                        gid,
                        f32::from(adv) * base_scale,
                        self.format.font_style,
                        (false, false),
                        None,
                    )
                } else {
                    let (f, sz, st) = self.effective_style_and_requested_at(start);
                    let gid = f.glyph_index(cp);
                    let (adv, _) = f.h_metric(gid);
                    let w = f32::from(adv) * (sz / f32::from(f.units_per_em.max(1)));
                    let deco = self.effective_decorations_at(start);
                    let eff = self.effective_drawing_effect_at(start);
                    (f, sz, gid, w, st, deco, eff)
                };
            let oblique_sim = req_style != DWRITE_FONT_STYLE_NORMAL
                && cluster_font.style == DWRITE_FONT_STYLE_NORMAL;

            clusters.push(LayoutCluster {
                utf16_start: start,
                utf16_len: u_len,
                codepoint: cp,
                glyph_id,
                font: cluster_font,
                font_size: cluster_size,
                width,
                is_whitespace,
                is_newline,
                can_wrap_after: is_whitespace || is_newline,
                left: 0.0,
                inline_object: None,
                inline_metrics: None,
                drawing_effect: effect,
                oblique_sim,
                underline: deco.0,
                strikethrough: deco.1,
            });
        }

        // 2. Break clusters into lines according to word_wrapping & max_width.
        let mut raw_lines: Vec<(usize, usize, u32)> = Vec::new(); // (start_idx, end_idx, newline_utf16)
        let wrap_mode = self.format.word_wrapping;
        let max_w = if self.max_width.is_finite() {
            self.max_width.max(0.0)
        } else {
            f32::INFINITY
        };

        let mut pos = 0usize;
        if clusters.is_empty() {
            raw_lines.push((0, 0, 0));
        } else {
            while pos < clusters.len() {
                let line_start = pos;
                let mut cur_w = 0.0f32;
                let mut last_break: Option<usize> = None;
                let mut hit_newline = 0u32;

                while pos < clusters.len() {
                    let c = &clusters[pos];
                    if c.is_newline {
                        hit_newline = u32::from(c.utf16_len);
                        pos += 1;
                        break;
                    }
                    let next_w = cur_w + c.width;
                    let exceeds = !c.is_whitespace
                        && wrap_mode != DWRITE_WORD_WRAPPING_NO_WRAP
                        && next_w > max_w + 1e-4;

                    if exceeds && pos > line_start {
                        if wrap_mode == DWRITE_WORD_WRAPPING_CHARACTER {
                            break;
                        }
                        if let Some(brk) = last_break {
                            pos = brk;
                            break;
                        }
                        if wrap_mode != DWRITE_WORD_WRAPPING_WHOLE_WORD {
                            break;
                        }
                    }

                    cur_w = next_w;
                    pos += 1;
                    if clusters[pos - 1].can_wrap_after {
                        last_break = Some(pos);
                    }
                }

                raw_lines.push((line_start, pos, hit_newline));
                if hit_newline > 0 && pos == clusters.len() {
                    // Trailing newline creates a final empty line in DirectWrite.
                    raw_lines.push((pos, pos, 0));
                }
            }
        }

        // 3. Compute per-line heights (accommodating inline objects under non-uniform spacing).
        let is_uniform = self.format.line_spacing_method == DWRITE_LINE_SPACING_METHOD_UNIFORM;
        let mut line_dims: Vec<(f32, f32)> = Vec::with_capacity(raw_lines.len());
        let mut total_height = 0.0f32;
        for &(c_start, c_end, _) in &raw_lines {
            let (lh, lb) = if is_uniform {
                (base_line_height, base_line_baseline)
            } else {
                let mut asc = base_line_baseline;
                let mut desc = (base_line_height - base_line_baseline).max(0.0);
                for c in &clusters[c_start..c_end] {
                    if let Some(m) = c.inline_metrics {
                        asc = asc.max(m.baseline.max(0.0));
                        desc = desc.max((m.height - m.baseline).max(0.0));
                    } else if !c.is_newline {
                        let c_scale = c.font_size / f32::from(c.font.units_per_em.max(1));
                        let c_asc = f32::from(c.font.metrics.ascent) * c_scale;
                        let c_desc = f32::from(c.font.metrics.descent) * c_scale;
                        let c_gap = f32::from(c.font.metrics.line_gap.max(0)) * c_scale;
                        asc = asc.max(c_asc);
                        desc = desc.max(c_desc + c_gap);
                    }
                }
                ((asc + desc).max(base_line_height), asc)
            };
            line_dims.push((lh, lb));
            total_height += lh;
        }

        // Apply vertical trimming if granularity != NONE and max_height is finite.
        let trim = self.format.trimming;
        let trim_enabled = trim.granularity != DWRITE_TRIMMING_GRANULARITY_NONE;
        let mut vertically_trimmed_last = false;
        if trim_enabled && self.max_height.is_finite() && raw_lines.len() > 1 {
            let mut acc_h = 0.0f32;
            let mut keep_lines = raw_lines.len();
            for (idx, &(lh, _)) in line_dims.iter().enumerate() {
                if idx > 0 && acc_h + lh > self.max_height + 1e-4 {
                    keep_lines = idx;
                    vertically_trimmed_last = true;
                    break;
                }
                acc_h += lh;
            }
            if keep_lines < raw_lines.len() {
                raw_lines.truncate(keep_lines);
                line_dims.truncate(keep_lines);
                total_height = line_dims.iter().map(|d| d.0).sum();
            }
        }

        let top_offset = if self.max_height.is_finite() {
            match self.format.paragraph_alignment {
                DWRITE_PARAGRAPH_ALIGNMENT_CENTER => (self.max_height - total_height) * 0.5,
                DWRITE_PARAGRAPH_ALIGNMENT_FAR => self.max_height - total_height,
                _ => 0.0,
            }
        } else {
            0.0
        };

        let sign_w = self.format.trimming_sign_metrics.map_or(0.0, |m| {
            if m.width.is_finite() {
                m.width.max(0.0)
            } else {
                0.0
            }
        });

        let mut laid_lines = Vec::with_capacity(raw_lines.len());
        let mut max_trimmed_w = 0.0f32;
        let mut max_full_w = 0.0f32;
        let mut min_left = f32::INFINITY;
        let mut max_right = f32::NEG_INFINITY;
        let mut cur_y = top_offset;
        let last_line_idx = raw_lines.len().saturating_sub(1);

        for (line_idx, (c_start, c_end, nl_len)) in raw_lines.into_iter().enumerate() {
            let (line_height, line_baseline) = line_dims[line_idx];
            let content_end = if nl_len > 0 && c_end > c_start {
                c_end - 1
            } else {
                c_end
            };
            let mut trimmed_end = content_end;
            while trimmed_end > c_start && clusters[trimmed_end - 1].is_whitespace {
                trimmed_end -= 1;
            }
            let raw_full_width: f32 = clusters[c_start..content_end].iter().map(|c| c.width).sum();
            let raw_trimmed_width: f32 =
                clusters[c_start..trimmed_end].iter().map(|c| c.width).sum();

            // Determine horizontal trimming for this line.
            let mut is_trimmed = vertically_trimmed_last && line_idx == last_line_idx;
            let mut vis_end = content_end;
            let mut suffix_start: Option<usize> = None;
            let mut visible_trimmed_w = raw_trimmed_width;
            let mut visible_full_w = raw_full_width;
            let mut sign_rel_x = raw_trimmed_width;
            let mut suffix_rel_x = 0.0f32;

            if trim_enabled && max_w.is_finite() && raw_trimmed_width > max_w + 1e-4 {
                is_trimmed = true;
                let budget = (max_w - sign_w).max(0.0);

                // Optional delimiter trimming (preserve tail starting at delimiter_count-th
                // occurrence from the right).
                let mut did_delim_trim = false;
                if trim.delimiter != 0 && trim.delimiter_count > 0 {
                    let mut seen = 0u32;
                    let mut found_idx: Option<usize> = None;
                    for k in (c_start..trimmed_end).rev() {
                        if clusters[k].codepoint == trim.delimiter {
                            seen += 1;
                            if seen == trim.delimiter_count {
                                found_idx = Some(k);
                                break;
                            }
                        }
                    }
                    if let Some(s_start) = found_idx {
                        let suf_w: f32 =
                            clusters[s_start..trimmed_end].iter().map(|c| c.width).sum();
                        if suf_w + sign_w <= max_w + 1e-4 {
                            let prefix_budget = (max_w - sign_w - suf_w).max(0.0);
                            let mut kept = c_start;
                            let mut kw = 0.0f32;
                            for (k, cluster) in
                                clusters.iter().enumerate().take(s_start).skip(c_start)
                            {
                                let w = cluster.width;
                                if kw + w <= prefix_budget + 1e-4 {
                                    kw += w;
                                    kept = k + 1;
                                } else {
                                    break;
                                }
                            }
                            vis_end = kept;
                            suffix_start = Some(s_start);
                            sign_rel_x = kw;
                            suffix_rel_x = kw + sign_w;
                            visible_trimmed_w = kw + sign_w + suf_w;
                            visible_full_w = visible_trimmed_w;
                            did_delim_trim = true;
                        }
                    }
                }

                if !did_delim_trim {
                    let mut kept = c_start;
                    let mut kw = 0.0f32;
                    if trim.granularity == DWRITE_TRIMMING_GRANULARITY_WORD {
                        let mut last_word_end = c_start;
                        let mut last_word_w = 0.0f32;
                        let mut run_w = 0.0f32;
                        for k in c_start..trimmed_end {
                            let w = clusters[k].width;
                            if run_w + w > budget + 1e-4 {
                                break;
                            }
                            run_w += w;
                            if clusters[k].is_whitespace || clusters[k].can_wrap_after {
                                // Trim trailing whitespace before the sign.
                                let mut w_end = k + 1;
                                while w_end > c_start && clusters[w_end - 1].is_whitespace {
                                    w_end -= 1;
                                }
                                let ww: f32 =
                                    clusters[c_start..w_end].iter().map(|c| c.width).sum();
                                last_word_end = w_end;
                                last_word_w = ww;
                            } else if k + 1 == trimmed_end {
                                last_word_end = k + 1;
                                last_word_w = run_w;
                            }
                        }
                        kept = last_word_end;
                        kw = last_word_w;
                    } else {
                        for (k, cluster) in
                            clusters.iter().enumerate().take(trimmed_end).skip(c_start)
                        {
                            let w = cluster.width;
                            if kw + w <= budget + 1e-4 {
                                kw += w;
                                kept = k + 1;
                            } else {
                                break;
                            }
                        }
                    }
                    vis_end = kept;
                    sign_rel_x = kw;
                    visible_trimmed_w = kw + sign_w;
                    visible_full_w = visible_trimmed_w;
                }
            }

            let line_left = if self.max_width.is_finite() {
                match self.format.text_alignment {
                    DWRITE_TEXT_ALIGNMENT_CENTER => (self.max_width - visible_trimmed_w) * 0.5,
                    DWRITE_TEXT_ALIGNMENT_TRAILING => self.max_width - visible_trimmed_w,
                    _ => 0.0,
                }
            } else {
                0.0
            };
            let line_top = cur_y;
            cur_y += line_height;

            // Position clusters (visible prefix, optional suffix, and remaining logical clusters).
            let mut pen_x = line_left;
            if let Some(s_start) = suffix_start {
                for c in &mut clusters[c_start..vis_end] {
                    c.left = pen_x;
                    pen_x += c.width;
                }
                let hidden_x = pen_x;
                for c in &mut clusters[vis_end..s_start] {
                    c.left = hidden_x;
                }
                let mut sp_x = line_left + suffix_rel_x;
                for c in &mut clusters[s_start..c_end] {
                    c.left = sp_x;
                    sp_x += c.width;
                }
            } else {
                for c in &mut clusters[c_start..vis_end] {
                    c.left = pen_x;
                    pen_x += c.width;
                }
                let hidden_x = if is_trimmed && vis_end < content_end {
                    line_left + sign_rel_x + sign_w
                } else {
                    pen_x
                };
                for c in &mut clusters[vis_end..c_end] {
                    c.left = hidden_x;
                }
            }

            let utf16_start = if c_start < clusters.len() {
                clusters[c_start].utf16_start
            } else {
                self.text_utf16.len() as u32
            };
            let utf16_len: u32 = clusters[c_start..c_end]
                .iter()
                .map(|c| u32::from(c.utf16_len))
                .sum();
            let trailing_ws_utf16: u32 = clusters[trimmed_end..c_end]
                .iter()
                .map(|c| u32::from(c.utf16_len))
                .sum();

            max_trimmed_w = max_trimmed_w.max(visible_trimmed_w);
            max_full_w = max_full_w.max(visible_full_w);
            min_left = min_left.min(line_left);
            max_right = max_right.max(line_left + visible_trimmed_w);

            laid_lines.push(LaidOutLine {
                cluster_start: c_start,
                cluster_end: c_end,
                visible_cluster_end: vis_end,
                trimmed_suffix_start: suffix_start,
                trimmed_suffix_x: line_left + suffix_rel_x,
                utf16_start,
                utf16_len,
                trailing_ws_utf16,
                newline_utf16: nl_len,
                full_width: visible_full_w,
                left: line_left,
                top: line_top,
                height: line_height,
                baseline: line_baseline,
                is_trimmed,
                trimming_sign_x: line_left + sign_rel_x,
            });
        }

        // Minimum unbreakable word width across all non-whitespace runs.
        let mut min_width = 0.0f32;
        let mut word_w = 0.0f32;
        for c in &clusters {
            if c.is_whitespace || c.is_newline {
                min_width = min_width.max(word_w);
                word_w = 0.0;
            } else {
                word_w += c.width;
            }
        }
        min_width = min_width.max(word_w);

        let left_bound = if min_left.is_finite() { min_left } else { 0.0 };
        let right_bound = if max_right.is_finite() {
            max_right
        } else {
            0.0
        };

        let text_metrics = DwriteTextMetrics {
            left: left_bound,
            top: top_offset,
            width: max_trimmed_w,
            width_including_trailing_whitespace: max_full_w,
            height: total_height,
            layout_width: self.max_width,
            layout_height: self.max_height,
            max_bidi_reordering_depth: 1,
            line_count: laid_lines.len() as u32,
        };

        let overhang_metrics = DwriteOverhangMetrics {
            left: -left_bound,
            top: -top_offset,
            right: if self.max_width.is_finite() {
                right_bound - self.max_width
            } else {
                0.0
            },
            bottom: if self.max_height.is_finite() {
                (top_offset + total_height) - self.max_height
            } else {
                0.0
            },
        };

        self.cached = Some(ComputedLayout {
            clusters,
            lines: laid_lines,
            text_metrics,
            overhang_metrics,
            min_width,
            font: base_font,
        });
    }
}

// ---- COM Object Wrapper & Refcount Tracker ----

#[derive(Debug, Default)]
struct DWriteTracker {
    live: Mutex<BTreeSet<usize>>,
}

impl DWriteTracker {
    fn register(&self, ptr: *mut DWriteComObject) {
        self.live
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(ptr as usize);
    }

    fn unregister(&self, ptr: *mut DWriteComObject) {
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

fn global_tracker() -> &'static Arc<DWriteTracker> {
    static TRACKER: OnceLock<Arc<DWriteTracker>> = OnceLock::new();
    TRACKER.get_or_init(|| Arc::new(DWriteTracker::default()))
}

/// Returns the number of currently live DirectWrite COM objects allocated via this module.
#[must_use]
pub fn active_dwrite_object_count() -> usize {
    global_tracker().count()
}

#[derive(Debug)]
struct FontFileState {
    bytes: Arc<Vec<u8>>,
    ref_key: Vec<u8>,
    file_type: u32,
    face_type: u32,
    num_faces: u32,
}

#[derive(Debug)]
struct RenderingParamsState {
    gamma: f32,
    enhanced_contrast: f32,
    grayscale_enhanced_contrast: f32,
    cleartype_level: f32,
    pixel_geometry: u32,
    rendering_mode: u32,
    grid_fit_mode: u32,
    rendering_mode1: u32,
}

#[derive(Clone)]
enum DWritePayload {
    Factory,
    FontCollection(Arc<FontCollectionData>),
    FontList(Arc<FontCollectionData>, Vec<Arc<SystemFontEntry>>),
    FontFamily(Arc<FontCollectionData>, Arc<FontFamilyData>),
    Font(
        Arc<FontCollectionData>,
        Arc<FontFamilyData>,
        Arc<SystemFontEntry>,
    ),
    FontFallback(Arc<FontFallbackData>),
    FontFallbackBuilder(Arc<Mutex<FontFallbackBuilderState>>),
    FontSet(Arc<FontSetData>),
    FontSetBuilder(Arc<Mutex<FontSetBuilderState>>),
    FontFaceReference(Arc<FontSetEntry>),
    InMemoryFontFileLoader(Arc<Mutex<InMemoryFontFileLoaderState>>),
    StringList(Vec<(String, String)>),
    FontDownloadQueue(Arc<FontDownloadQueueState>),
    LocalizedStrings(Vec<(String, String)>),
    FontFile(Arc<FontFileState>),
    LocalFontFileLoader(Arc<FontFileState>),
    FontFileStream(Arc<Vec<u8>>),
    FontFace(Arc<SfntFont>),
    RenderingParams(Arc<RenderingParamsState>),
    Typography(Arc<Mutex<Vec<DwriteFontFeature>>>),
    InlineObject(DwriteInlineObjectMetrics, Option<EllipsisSignInfo>),
    TextFormat(Arc<Mutex<TextFormatState>>),
    TextLayout(Arc<Mutex<TextLayoutState>>),
    GlyphRunAnalysis(Arc<glyph::GlyphBitmap>),
}

/// Binary Win64 COM object wrapper for DirectWrite interfaces (`lpVtbl` at offset 0).
#[repr(C)]
pub struct DWriteComObject {
    pub lp_vtbl: *const *const c_void,
    magic: u64,
    ref_count: AtomicU32,
    payload: DWritePayload,
    tracker: Arc<DWriteTracker>,
}

fn vtable_for(payload: &DWritePayload) -> *const *const c_void {
    match payload {
        DWritePayload::Factory => factory_vtable(),
        DWritePayload::FontCollection(_) => font_collection_vtable(),
        DWritePayload::FontList(_, _) => font_list_vtable(),
        DWritePayload::FontFamily(_, _) => font_family_vtable(),
        DWritePayload::Font(_, _, _) => font_vtable(),
        DWritePayload::FontFallback(_) => font_fallback_vtable(),
        DWritePayload::FontFallbackBuilder(_) => font_fallback_builder_vtable(),
        DWritePayload::FontSet(_) => font_set_vtable(),
        DWritePayload::FontSetBuilder(_) => font_set_builder_vtable(),
        DWritePayload::FontFaceReference(_) => font_face_ref_vtable(),
        DWritePayload::InMemoryFontFileLoader(_) => in_memory_font_file_loader_vtable(),
        DWritePayload::StringList(_) => string_list_vtable(),
        DWritePayload::FontDownloadQueue(_) => font_download_queue_vtable(),
        DWritePayload::LocalizedStrings(_) => localized_strings_vtable(),
        DWritePayload::FontFile(_) => font_file_vtable(),
        DWritePayload::LocalFontFileLoader(_) => font_file_loader_vtable(),
        DWritePayload::FontFileStream(_) => font_file_stream_vtable(),
        DWritePayload::FontFace(_) => font_face_vtable(),
        DWritePayload::RenderingParams(_) => rendering_params_vtable(),
        DWritePayload::Typography(_) => typography_vtable(),
        DWritePayload::InlineObject(..) => inline_object_vtable(),
        DWritePayload::TextFormat(_) => text_format1_vtable(),
        DWritePayload::TextLayout(_) => text_layout_vtable(),
        DWritePayload::GlyphRunAnalysis(_) => glyph_run_analysis_vtable(),
    }
}

fn live_dwrite_objects() -> &'static Mutex<std::collections::HashSet<usize>> {
    static LIVE: OnceLock<Mutex<std::collections::HashSet<usize>>> = OnceLock::new();
    LIVE.get_or_init(|| Mutex::new(std::collections::HashSet::new()))
}

/// Returns the number of currently live `DWriteComObject` instances.
#[must_use]
pub fn live_dwrite_com_object_count() -> usize {
    live_dwrite_objects()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .len()
}

fn alloc_dwrite_com_untracked(payload: DWritePayload) -> *mut DWriteComObject {
    let vtbl = vtable_for(&payload);
    let tracker = Arc::clone(global_tracker());
    let obj = Box::into_raw(Box::new(DWriteComObject {
        lp_vtbl: vtbl,
        magic: DWRITE_COM_MAGIC,
        ref_count: AtomicU32::new(1),
        payload,
        tracker,
    }));
    live_dwrite_objects()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(obj as usize);
    obj
}

fn alloc_dwrite_com(payload: DWritePayload) -> *mut DWriteComObject {
    let vtbl = vtable_for(&payload);
    let tracker = Arc::clone(global_tracker());
    let obj = Box::into_raw(Box::new(DWriteComObject {
        lp_vtbl: vtbl,
        magic: DWRITE_COM_MAGIC,
        ref_count: AtomicU32::new(1),
        payload,
        tracker: Arc::clone(&tracker),
    }));
    live_dwrite_objects()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(obj as usize);
    tracker.register(obj);
    obj
}

unsafe fn valid_dwrite_obj<'a>(ptr: *mut c_void) -> Option<&'a DWriteComObject> {
    if !is_valid_guest_mut_ptr(ptr) {
        return None;
    }
    let p = ptr.cast::<DWriteComObject>();
    if !p.is_aligned() {
        return None;
    }
    let is_live = live_dwrite_objects()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains(&(p as usize));
    if !is_live {
        return None;
    }
    let magic = unsafe { ptr::read_unaligned(ptr::addr_of!((*p).magic)) };
    if magic != DWRITE_COM_MAGIC {
        return None;
    }
    Some(unsafe { &*p })
}

fn supports_iid(payload: &DWritePayload, iid: &Guid) -> bool {
    if *iid == IID_IUNKNOWN {
        return true;
    }
    match payload {
        DWritePayload::Factory => {
            *iid == IID_IDWRITE_FACTORY
                || *iid == IID_IDWRITE_FACTORY1
                || *iid == IID_IDWRITE_FACTORY2
                || *iid == IID_IDWRITE_FACTORY3
                || *iid == IID_IDWRITE_FACTORY4
                || *iid == IID_IDWRITE_FACTORY5
        }
        DWritePayload::FontCollection(_) => {
            *iid == IID_IDWRITE_FONT_COLLECTION || *iid == IID_IDWRITE_FONT_COLLECTION1
        }
        DWritePayload::FontList(_, _) => *iid == IID_IDWRITE_FONT_LIST,
        DWritePayload::FontFamily(_, _) => {
            *iid == IID_IDWRITE_FONT_LIST
                || *iid == IID_IDWRITE_FONT_FAMILY
                || *iid == IID_IDWRITE_FONT_FAMILY1
        }
        DWritePayload::Font(_, _, _) => *iid == IID_IDWRITE_FONT,
        DWritePayload::FontFallback(_) => *iid == IID_IDWRITE_FONT_FALLBACK,
        DWritePayload::FontFallbackBuilder(_) => *iid == IID_IDWRITE_FONT_FALLBACK_BUILDER,
        DWritePayload::FontSet(_) => *iid == IID_IDWRITE_FONT_SET,
        DWritePayload::FontSetBuilder(_) => {
            *iid == IID_IDWRITE_FONT_SET_BUILDER || *iid == IID_IDWRITE_FONT_SET_BUILDER1
        }
        DWritePayload::FontFaceReference(_) => *iid == IID_IDWRITE_FONT_FACE_REFERENCE,
        DWritePayload::InMemoryFontFileLoader(_) => {
            *iid == IID_IDWRITE_FONT_FILE_LOADER || *iid == IID_IDWRITE_IN_MEMORY_FONT_FILE_LOADER
        }
        DWritePayload::StringList(_) => *iid == IID_IDWRITE_STRING_LIST,
        DWritePayload::FontDownloadQueue(_) => *iid == IID_IDWRITE_FONT_DOWNLOAD_QUEUE,
        DWritePayload::LocalizedStrings(_) => *iid == IID_IDWRITE_LOCALIZED_STRINGS,
        DWritePayload::FontFile(_) => *iid == IID_IDWRITE_FONT_FILE,
        DWritePayload::LocalFontFileLoader(_) => {
            *iid == IID_IDWRITE_FONT_FILE_LOADER || *iid == IID_IDWRITE_LOCAL_FONT_FILE_LOADER
        }
        DWritePayload::FontFileStream(_) => *iid == IID_IDWRITE_FONT_FILE_STREAM,
        DWritePayload::FontFace(_) => {
            *iid == IID_IDWRITE_FONT_FACE
                || *iid == IID_IDWRITE_FONT_FACE1
                || *iid == IID_IDWRITE_FONT_FACE2
                || *iid == IID_IDWRITE_FONT_FACE3
        }
        DWritePayload::RenderingParams(_) => {
            *iid == IID_IDWRITE_RENDERING_PARAMS
                || *iid == IID_IDWRITE_RENDERING_PARAMS1
                || *iid == IID_IDWRITE_RENDERING_PARAMS2
                || *iid == IID_IDWRITE_RENDERING_PARAMS3
        }
        DWritePayload::Typography(_) => *iid == IID_IDWRITE_TYPOGRAPHY,
        DWritePayload::InlineObject(..) => *iid == IID_IDWRITE_INLINE_OBJECT,
        DWritePayload::TextFormat(_) => {
            *iid == IID_IDWRITE_TEXT_FORMAT || *iid == IID_IDWRITE_TEXT_FORMAT1
        }
        DWritePayload::TextLayout(_) => {
            *iid == IID_IDWRITE_TEXT_FORMAT || *iid == IID_IDWRITE_TEXT_LAYOUT
        }
        DWritePayload::GlyphRunAnalysis(_) => *iid == IID_IDWRITE_GLYPH_RUN_ANALYSIS,
    }
}

macro_rules! dwrite_com_fn {
    ($name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty => $body:ident) => {
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret {
            unsafe { $body($($arg),*) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn $name($($arg: $ty),*) -> $ret {
            unsafe { $body($($arg),*) }
        }
    };
    ($name:ident($($arg:ident : $ty:ty),* $(,)?) => $body:ident) => {
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn $name($($arg: $ty),*) {
            unsafe { $body($($arg),*) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn $name($($arg: $ty),*) {
            unsafe { $body($($arg),*) }
        }
    };
}

// ---- `IUnknown` ----

unsafe fn dw_query_interface_impl(
    this: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(ppv) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let Some(iid) = (unsafe { read_guid_unaligned(riid) }) else {
        return E_INVALIDARG;
    };
    if supports_iid(&obj.payload, &iid) {
        if dwrite_trace_enabled() {
            eprintln!("[dwrite] QI OK iid={}", format_guid(&iid));
        }
        add_ref_saturating(&obj.ref_count);
        unsafe { ptr::write_unaligned(ppv, this) };
        S_OK
    } else {
        if dwrite_trace_enabled() {
            eprintln!("[dwrite] QI E_NOINTERFACE iid={}", format_guid(&iid));
        }
        E_NOINTERFACE
    }
}

unsafe fn dw_add_ref_impl(this: *mut c_void) -> u32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return 0;
    };
    add_ref_saturating(&obj.ref_count)
}

unsafe fn dw_release_impl(this: *mut c_void) -> u32 {
    let (next, tracker_opt) = {
        let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
            return 0;
        };
        let mut cur = obj.ref_count.load(Ordering::Acquire);
        loop {
            if cur == 0 {
                return 0;
            }
            let next = cur - 1;
            match obj.ref_count.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    let tracker_opt = (next == 0).then(|| Arc::clone(&obj.tracker));
                    break (next, tracker_opt);
                }
                Err(observed) => cur = observed,
            }
        }
    };
    if let Some(tracker) = tracker_opt {
        let ptr = this.cast::<DWriteComObject>();
        let removed = live_dwrite_objects()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(ptr as usize));
        if removed {
            tracker.unregister(ptr);
            let mut boxed = unsafe { Box::from_raw(ptr) };
            boxed.magic = 0;
            drop(boxed);
        }
    }
    next
}

unsafe fn dw_not_impl_impl(this: *mut c_void) -> i32 {
    if dwrite_trace_enabled() {
        let kind = unsafe { valid_dwrite_obj(this) }.map_or("invalid", |o| match o.payload {
            DWritePayload::Factory => "Factory",
            DWritePayload::FontCollection(_) => "FontCollection",
            DWritePayload::FontList(_, _) => "FontList",
            DWritePayload::FontFamily(_, _) => "FontFamily",
            DWritePayload::Font(_, _, _) => "Font",
            DWritePayload::FontFallback(_) => "FontFallback",
            DWritePayload::FontFallbackBuilder(_) => "FontFallbackBuilder",
            DWritePayload::FontSet(_) => "FontSet",
            DWritePayload::FontSetBuilder(_) => "FontSetBuilder",
            DWritePayload::FontFaceReference(_) => "FontFaceReference",
            DWritePayload::InMemoryFontFileLoader(_) => "InMemoryFontFileLoader",
            DWritePayload::StringList(_) => "StringList",
            DWritePayload::FontDownloadQueue(_) => "FontDownloadQueue",
            DWritePayload::LocalizedStrings(_) => "LocalizedStrings",
            DWritePayload::FontFile(_) => "FontFile",
            DWritePayload::LocalFontFileLoader(_) => "LocalFontFileLoader",
            DWritePayload::FontFileStream(_) => "FontFileStream",
            DWritePayload::FontFace(_) => "FontFace",
            DWritePayload::RenderingParams(_) => "RenderingParams",
            DWritePayload::Typography(_) => "Typography",
            DWritePayload::InlineObject(..) => "InlineObject",
            DWritePayload::TextFormat(_) => "TextFormat",
            DWritePayload::TextLayout(_) => "TextLayout",
            DWritePayload::GlyphRunAnalysis(_) => "GlyphRunAnalysis",
        });
        eprintln!("[dwrite] E_NOTIMPL on {kind}");
    }
    E_NOTIMPL
}

dwrite_com_fn!(dw_query_interface(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> i32 => dw_query_interface_impl);
dwrite_com_fn!(dw_add_ref(this: *mut c_void) -> u32 => dw_add_ref_impl);
dwrite_com_fn!(dw_release(this: *mut c_void) -> u32 => dw_release_impl);
#[cfg(test)]
dwrite_com_fn!(dw_not_impl(this: *mut c_void) -> i32 => dw_not_impl_impl);

// ---- `IDWriteFactory` ----

unsafe fn dw_factory_get_sys_collection_impl(
    this: *mut c_void,
    pp_coll: *mut *mut c_void,
    check_for_updates: i32,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_coll) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_coll, ptr::null_mut()) };
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    let coll = system_font_collection(check_for_updates != 0);
    let obj = alloc_dwrite_com(DWritePayload::FontCollection(coll));
    unsafe { ptr::write_unaligned(pp_coll, obj.cast()) };
    S_OK
}

fn load_font_bytes_from_path(path: &str) -> Result<Vec<u8>, i32> {
    let host_path = if let Some(vfs) = default_os_ext().wic.vfs() {
        match vfs.resolve_guest_path(path) {
            Ok((_, p)) => p,
            Err(err) if err.kind() == al_core::ErrorKind::PolicyViolation => {
                return Err(DWRITE_E_FILEACCESS);
            }
            Err(_) => {
                if path.contains("..") {
                    return Err(DWRITE_E_FILEACCESS);
                }
                PathBuf::from(path)
            }
        }
    } else {
        if path.contains("..") {
            return Err(DWRITE_E_FILEACCESS);
        }
        PathBuf::from(path)
    };
    let meta = std::fs::metadata(&host_path).map_err(|_| DWRITE_E_FILENOTFOUND)?;
    if meta.len() > DWRITE_MAX_FONT_BYTES as u64 {
        return Err(E_OUTOFMEMORY);
    }
    std::fs::read(&host_path).map_err(|_| DWRITE_E_FILENOTFOUND)
}

unsafe fn dw_factory_create_font_file_ref_impl(
    this: *mut c_void,
    file_path: *const u16,
    _last_write_time: *const c_void,
    pp_font_file: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_font_file) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_font_file, ptr::null_mut()) };
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    let Some(path) = (unsafe { read_wstr_bounded(file_path, 4096) }) else {
        return E_INVALIDARG;
    };
    if path.is_empty() {
        return E_INVALIDARG;
    }
    let raw = match load_font_bytes_from_path(&path) {
        Ok(b) => b,
        Err(hr) => return hr,
    };
    let (file_type, face_type, num_faces) = analyze_sfnt_header(&raw).unwrap_or((
        DWRITE_FONT_FILE_TYPE_UNKNOWN,
        DWRITE_FONT_FACE_TYPE_UNKNOWN,
        0,
    ));
    let key: Vec<u8> = path.encode_utf16().flat_map(|u| u.to_le_bytes()).collect();
    let state = Arc::new(FontFileState {
        bytes: Arc::new(raw),
        ref_key: key,
        file_type,
        face_type,
        num_faces,
    });
    let obj = alloc_dwrite_com(DWritePayload::FontFile(state));
    unsafe { ptr::write_unaligned(pp_font_file, obj.cast()) };
    S_OK
}

unsafe fn dw_factory_create_custom_font_file_ref_impl(
    this: *mut c_void,
    ref_key: *const c_void,
    ref_key_size: u32,
    loader: *mut c_void,
    pp_font_file: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_font_file) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_font_file, ptr::null_mut()) };
    if unsafe { valid_dwrite_obj(this) }.is_none()
        || !is_valid_guest_ptr(ref_key)
        || ref_key_size == 0
        || ref_key_size > 65_536
        || !is_valid_guest_mut_ptr(loader)
    {
        return E_INVALIDARG;
    }

    // Read stream via caller-supplied IDWriteFontFileLoader COM vtable.
    #[cfg(target_arch = "x86_64")]
    type FnCreateStream =
        unsafe extern "win64" fn(*mut c_void, *const c_void, u32, *mut *mut c_void) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type FnCreateStream =
        unsafe extern "system" fn(*mut c_void, *const c_void, u32, *mut *mut c_void) -> i32;
    #[cfg(target_arch = "x86_64")]
    type FnGetSize = unsafe extern "win64" fn(*mut c_void, *mut u64) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type FnGetSize = unsafe extern "system" fn(*mut c_void, *mut u64) -> i32;
    #[cfg(target_arch = "x86_64")]
    type FnReadFrag =
        unsafe extern "win64" fn(*mut c_void, *mut *const u8, u64, u64, *mut *mut c_void) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type FnReadFrag =
        unsafe extern "system" fn(*mut c_void, *mut *const u8, u64, u64, *mut *mut c_void) -> i32;
    #[cfg(target_arch = "x86_64")]
    type FnRelFrag = unsafe extern "win64" fn(*mut c_void, *mut c_void);
    #[cfg(not(target_arch = "x86_64"))]
    type FnRelFrag = unsafe extern "system" fn(*mut c_void, *mut c_void);
    #[cfg(target_arch = "x86_64")]
    type FnRelease = unsafe extern "win64" fn(*mut c_void) -> u32;
    #[cfg(not(target_arch = "x86_64"))]
    type FnRelease = unsafe extern "system" fn(*mut c_void) -> u32;

    let l_vtbl = unsafe { *loader.cast::<*const *const c_void>() };
    if !is_valid_guest_ptr(l_vtbl) {
        return E_INVALIDARG;
    }
    let create_stream: FnCreateStream = unsafe { std::mem::transmute_copy(&*l_vtbl.add(3)) };
    let mut stream: *mut c_void = ptr::null_mut();
    let hr = unsafe { create_stream(loader, ref_key, ref_key_size, &mut stream) };
    if hr < 0 || !is_valid_guest_mut_ptr(stream) {
        return if hr < 0 { hr } else { DWRITE_E_FILEFORMAT };
    }
    let s_vtbl = unsafe { *stream.cast::<*const *const c_void>() };
    if !is_valid_guest_ptr(s_vtbl) {
        return DWRITE_E_FILEFORMAT;
    }
    let get_size: FnGetSize = unsafe { std::mem::transmute_copy(&*s_vtbl.add(5)) };
    let read_frag: FnReadFrag = unsafe { std::mem::transmute_copy(&*s_vtbl.add(3)) };
    let rel_frag: FnRelFrag = unsafe { std::mem::transmute_copy(&*s_vtbl.add(4)) };
    let rel_stream: FnRelease = unsafe { std::mem::transmute_copy(&*s_vtbl.add(2)) };

    let mut file_size = 0u64;
    let hr_sz = unsafe { get_size(stream, &mut file_size) };
    if hr_sz < 0 || file_size == 0 || file_size > DWRITE_MAX_FONT_BYTES as u64 {
        let _ = unsafe { rel_stream(stream) };
        return if hr_sz < 0 {
            hr_sz
        } else {
            DWRITE_E_FILEFORMAT
        };
    }
    let mut frag_ptr: *const u8 = ptr::null();
    let mut frag_ctx: *mut c_void = ptr::null_mut();
    let hr_rd = unsafe { read_frag(stream, &mut frag_ptr, 0, file_size, &mut frag_ctx) };
    if hr_rd < 0 || !is_valid_guest_ptr(frag_ptr) {
        let _ = unsafe { rel_stream(stream) };
        return if hr_rd < 0 {
            hr_rd
        } else {
            DWRITE_E_FILEACCESS
        };
    }
    if !is_valid_slice_range(frag_ptr, file_size as usize)
        || !is_valid_slice_range(ref_key.cast::<u8>(), ref_key_size as usize)
    {
        unsafe { rel_frag(stream, frag_ctx) };
        let _ = unsafe { rel_stream(stream) };
        return DWRITE_E_FILEACCESS;
    }
    let raw = unsafe { std::slice::from_raw_parts(frag_ptr, file_size as usize) }.to_vec();
    unsafe { rel_frag(stream, frag_ctx) };
    let _ = unsafe { rel_stream(stream) };

    let key_bytes =
        unsafe { std::slice::from_raw_parts(ref_key.cast::<u8>(), ref_key_size as usize) }.to_vec();
    let (file_type, face_type, num_faces) = analyze_sfnt_header(&raw).unwrap_or((
        DWRITE_FONT_FILE_TYPE_UNKNOWN,
        DWRITE_FONT_FACE_TYPE_UNKNOWN,
        0,
    ));
    let state = Arc::new(FontFileState {
        bytes: Arc::new(raw),
        ref_key: key_bytes,
        file_type,
        face_type,
        num_faces,
    });
    let obj = alloc_dwrite_com(DWritePayload::FontFile(state));
    unsafe { ptr::write_unaligned(pp_font_file, obj.cast()) };
    S_OK
}

unsafe fn dw_factory_create_font_face_impl(
    this: *mut c_void,
    font_face_type: u32,
    number_of_files: u32,
    font_files: *const *mut c_void,
    face_index: u32,
    _simulations: u32,
    pp_font_face: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_font_face) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_font_face, ptr::null_mut()) };
    if unsafe { valid_dwrite_obj(this) }.is_none()
        || number_of_files == 0
        || !is_valid_guest_ptr(font_files)
    {
        return E_INVALIDARG;
    }
    let first_ptr = unsafe { ptr::read_unaligned(font_files) };
    let Some(file_obj) = (unsafe { valid_dwrite_obj(first_ptr) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFile(ref file_state) = file_obj.payload else {
        return E_INVALIDARG;
    };
    if !matches!(
        font_face_type,
        DWRITE_FONT_FACE_TYPE_CFF
            | DWRITE_FONT_FACE_TYPE_TRUETYPE
            | DWRITE_FONT_FACE_TYPE_OPENTYPE_COLLECTION
            | DWRITE_FONT_FACE_TYPE_UNKNOWN
    ) {
        return DWRITE_E_FILEFORMAT;
    }
    let mut parsed = match parse_sfnt_font(Arc::clone(&file_state.bytes), face_index) {
        Ok(f) => f,
        Err(hr) => return hr,
    };
    parsed.source_ref_key = Some(file_state.ref_key.clone());
    if dwrite_trace_enabled() {
        eprintln!(
            "[dwrite] Factory::CreateFontFace fam='{}' w={} st={} idx={} key_len={}",
            parsed.primary_family_name(),
            parsed.weight,
            parsed.style,
            face_index,
            file_state.ref_key.len()
        );
    }
    let obj = alloc_dwrite_com(DWritePayload::FontFace(Arc::new(parsed)));
    unsafe { ptr::write_unaligned(pp_font_face, obj.cast()) };
    S_OK
}

unsafe fn dw_factory_create_rendering_params_impl(
    this: *mut c_void,
    pp_params: *mut *mut c_void,
) -> i32 {
    unsafe {
        dw_factory_create_custom_rendering_params_impl(
            this,
            1.8,
            0.5,
            1.0,
            DWRITE_PIXEL_GEOMETRY_RGB,
            DWRITE_RENDERING_MODE_DEFAULT,
            pp_params,
        )
    }
}

unsafe fn dw_factory_create_monitor_rendering_params_impl(
    this: *mut c_void,
    _monitor: *mut c_void,
    pp_params: *mut *mut c_void,
) -> i32 {
    unsafe { dw_factory_create_rendering_params_impl(this, pp_params) }
}

unsafe fn dw_factory_create_custom_rendering_params_impl(
    this: *mut c_void,
    gamma: f32,
    enhanced_contrast: f32,
    cleartype_level: f32,
    pixel_geometry: u32,
    rendering_mode: u32,
    pp_params: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_params) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_params, ptr::null_mut()) };
    if unsafe { valid_dwrite_obj(this) }.is_none() || !gamma.is_finite() || gamma <= 0.0 {
        return E_INVALIDARG;
    }
    let obj = alloc_dwrite_com(DWritePayload::RenderingParams(Arc::new(
        RenderingParamsState {
            gamma,
            enhanced_contrast,
            grayscale_enhanced_contrast: enhanced_contrast,
            cleartype_level,
            pixel_geometry,
            rendering_mode,
            grid_fit_mode: 0,
            rendering_mode1: rendering_mode,
        },
    )));
    unsafe { ptr::write_unaligned(pp_params, obj.cast()) };
    S_OK
}

#[allow(clippy::too_many_arguments)]
unsafe fn dw_factory1_create_custom_rendering_params_impl(
    this: *mut c_void,
    gamma: f32,
    enhanced_contrast: f32,
    grayscale_enhanced_contrast: f32,
    cleartype_level: f32,
    pixel_geometry: u32,
    rendering_mode: u32,
    pp_params: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_params) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_params, ptr::null_mut()) };
    if unsafe { valid_dwrite_obj(this) }.is_none() || !gamma.is_finite() || gamma <= 0.0 {
        return E_INVALIDARG;
    }
    let obj = alloc_dwrite_com(DWritePayload::RenderingParams(Arc::new(
        RenderingParamsState {
            gamma,
            enhanced_contrast,
            grayscale_enhanced_contrast,
            cleartype_level,
            pixel_geometry,
            rendering_mode,
            grid_fit_mode: 0,
            rendering_mode1: rendering_mode,
        },
    )));
    unsafe { ptr::write_unaligned(pp_params, obj.cast()) };
    S_OK
}

#[allow(clippy::too_many_arguments)]
unsafe fn dw_factory2_create_custom_rendering_params_impl(
    this: *mut c_void,
    gamma: f32,
    enhanced_contrast: f32,
    grayscale_enhanced_contrast: f32,
    cleartype_level: f32,
    pixel_geometry: u32,
    rendering_mode: u32,
    grid_fit_mode: u32,
    pp_params: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_params) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_params, ptr::null_mut()) };
    if unsafe { valid_dwrite_obj(this) }.is_none() || !gamma.is_finite() || gamma <= 0.0 {
        return E_INVALIDARG;
    }
    let obj = alloc_dwrite_com(DWritePayload::RenderingParams(Arc::new(
        RenderingParamsState {
            gamma,
            enhanced_contrast,
            grayscale_enhanced_contrast,
            cleartype_level,
            pixel_geometry,
            rendering_mode,
            grid_fit_mode,
            rendering_mode1: rendering_mode,
        },
    )));
    unsafe { ptr::write_unaligned(pp_params, obj.cast()) };
    S_OK
}

dwrite_com_fn!(dw_factory1_create_custom_rendering_params(
    this: *mut c_void,
    gamma: f32,
    enhanced_contrast: f32,
    grayscale_enhanced_contrast: f32,
    cleartype_level: f32,
    pixel_geometry: u32,
    rendering_mode: u32,
    pp_params: *mut *mut c_void
) -> i32 => dw_factory1_create_custom_rendering_params_impl);
dwrite_com_fn!(dw_factory2_create_custom_rendering_params(
    this: *mut c_void,
    gamma: f32,
    enhanced_contrast: f32,
    grayscale_enhanced_contrast: f32,
    cleartype_level: f32,
    pixel_geometry: u32,
    rendering_mode: u32,
    grid_fit_mode: u32,
    pp_params: *mut *mut c_void
) -> i32 => dw_factory2_create_custom_rendering_params_impl);

#[allow(clippy::too_many_arguments)]
unsafe fn dw_factory_create_text_format_impl(
    this: *mut c_void,
    font_family_name: *const u16,
    font_collection: *mut c_void,
    font_weight: u32,
    font_style: u32,
    font_stretch: u32,
    font_size: f32,
    locale_name: *const u16,
    pp_text_format: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_text_format) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_text_format, ptr::null_mut()) };
    if unsafe { valid_dwrite_obj(this) }.is_none()
        || !font_size.is_finite()
        || font_size <= 0.0
        || font_size > MAX_DWRITE_FONT_SIZE
    {
        return E_INVALIDARG;
    }
    let Some(family) = (unsafe { read_wstr_bounded(font_family_name, 1024) }) else {
        return E_INVALIDARG;
    };
    let locale =
        unsafe { read_wstr_bounded(locale_name, 256) }.unwrap_or_else(|| "en-us".to_owned());
    let coll = if is_valid_guest_mut_ptr(font_collection) {
        let Some(fc_obj) = (unsafe { valid_dwrite_obj(font_collection) }) else {
            return E_INVALIDARG;
        };
        let DWritePayload::FontCollection(ref c) = fc_obj.payload else {
            return E_INVALIDARG;
        };
        Arc::clone(c)
    } else {
        system_font_collection(false)
    };

    let state = TextFormatState {
        font_family: family,
        font_collection: coll,
        font_weight: if font_weight == 0 {
            DWRITE_FONT_WEIGHT_NORMAL
        } else {
            font_weight
        },
        font_style,
        font_stretch: if font_stretch == 0 {
            DWRITE_FONT_STRETCH_NORMAL
        } else {
            font_stretch
        },
        font_size,
        locale_name: locale,
        text_alignment: DWRITE_TEXT_ALIGNMENT_LEADING,
        paragraph_alignment: DWRITE_PARAGRAPH_ALIGNMENT_NEAR,
        word_wrapping: DWRITE_WORD_WRAPPING_WRAP,
        reading_direction: 0,
        flow_direction: 0,
        incremental_tab_stop: font_size * 4.0,
        trimming: DwriteTrimming::default(),
        trimming_sign: None,
        trimming_sign_metrics: None,
        line_spacing_method: DWRITE_LINE_SPACING_METHOD_DEFAULT,
        line_spacing: 0.0,
        baseline: 0.0,
    };
    let obj = alloc_dwrite_com(DWritePayload::TextFormat(Arc::new(Mutex::new(state))));
    unsafe { ptr::write_unaligned(pp_text_format, obj.cast()) };
    S_OK
}

unsafe fn dw_factory_create_typography_impl(
    this: *mut c_void,
    pp_typography: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_typography) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_typography, ptr::null_mut()) };
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    let obj = alloc_dwrite_com(DWritePayload::Typography(Arc::new(Mutex::new(Vec::new()))));
    unsafe { ptr::write_unaligned(pp_typography, obj.cast()) };
    S_OK
}

unsafe fn dw_factory_create_text_layout_impl(
    this: *mut c_void,
    string: *const u16,
    string_length: u32,
    text_format: *mut c_void,
    max_width: f32,
    max_height: f32,
    pp_text_layout: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_text_layout) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_text_layout, ptr::null_mut()) };
    if unsafe { valid_dwrite_obj(this) }.is_none()
        || max_width.is_nan()
        || max_height.is_nan()
        || max_width == f32::NEG_INFINITY
        || max_height == f32::NEG_INFINITY
    {
        return E_INVALIDARG;
    }
    let len = string_length as usize;
    if len > DWRITE_MAX_TEXT_UNITS {
        return E_OUTOFMEMORY;
    }
    if len > 0 && !is_valid_slice_range(string, len) {
        return E_INVALIDARG;
    }
    let Some(tf_obj) = (unsafe { valid_dwrite_obj(text_format) }) else {
        return E_INVALIDARG;
    };
    let fmt = match &tf_obj.payload {
        DWritePayload::TextFormat(tf) => tf
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone(),
        DWritePayload::TextLayout(tl) => tl
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .format
            .clone(),
        _ => return E_INVALIDARG,
    };
    let mut text_utf16 = Vec::new();
    if text_utf16.try_reserve_exact(len).is_err() {
        return E_OUTOFMEMORY;
    }
    for idx in 0..len {
        text_utf16.push(unsafe { ptr::read_unaligned(string.add(idx)) });
    }
    let mut state = TextLayoutState {
        text_utf16,
        format: fmt,
        max_width: max_width.max(0.0),
        max_height: max_height.max(0.0),
        overrides: Vec::new(),
        cached: None,
    };
    state.ensure_computed();
    let obj = alloc_dwrite_com(DWritePayload::TextLayout(Arc::new(Mutex::new(state))));
    unsafe { ptr::write_unaligned(pp_text_layout, obj.cast()) };
    S_OK
}

#[allow(clippy::too_many_arguments)]
unsafe fn dw_factory_create_gdi_text_layout_impl(
    this: *mut c_void,
    string: *const u16,
    string_length: u32,
    text_format: *mut c_void,
    layout_width: f32,
    layout_height: f32,
    _pixels_per_dip: f32,
    _transform: *const DwriteMatrix,
    _use_gdi_natural: i32,
    pp_text_layout: *mut *mut c_void,
) -> i32 {
    unsafe {
        dw_factory_create_text_layout_impl(
            this,
            string,
            string_length,
            text_format,
            layout_width,
            layout_height,
            pp_text_layout,
        )
    }
}

unsafe fn dw_factory_create_ellipsis_impl(
    this: *mut c_void,
    text_format: *mut c_void,
    pp_trimming_sign: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_trimming_sign) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_trimming_sign, ptr::null_mut()) };
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    let Some(tf_obj) = (unsafe { valid_dwrite_obj(text_format) }) else {
        return E_INVALIDARG;
    };
    let (font, size) = match &tf_obj.payload {
        DWritePayload::TextFormat(tf) => {
            let g = tf.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            (g.resolve_font(), g.font_size)
        }
        DWritePayload::TextLayout(tl) => {
            let g = tl.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            (g.format.resolve_font(), g.format.font_size)
        }
        _ => return E_INVALIDARG,
    };
    let scale = size / f32::from(font.units_per_em.max(1));
    let gid = font.glyph_index(0x2026);
    let (width, use_gid, glyph_count, single_adv, fallback_char) = if gid != 0 {
        let adv = f32::from(font.h_metric(gid).0) * scale;
        (adv, gid, 1usize, adv, Some('\u{2026}'))
    } else {
        let dot = font.glyph_index(u32::from(b'.'));
        let dot_adv = f32::from(font.h_metric(dot).0) * scale;
        (dot_adv * 3.0, dot, 3usize, dot_adv, Some('.'))
    };
    let metrics = DwriteInlineObjectMetrics {
        width,
        height: (u32::from(font.metrics.ascent) + u32::from(font.metrics.descent)) as f32 * scale,
        baseline: f32::from(font.metrics.ascent) * scale,
        supports_sideways: 0,
    };
    let ellipsis = EllipsisSignInfo {
        font,
        font_size: size,
        glyph_id: use_gid,
        glyph_count,
        advance: single_adv,
        fallback_char,
    };
    let obj = alloc_dwrite_com(DWritePayload::InlineObject(metrics, Some(ellipsis)));
    unsafe { ptr::write_unaligned(pp_trimming_sign, obj.cast()) };
    S_OK
}

unsafe fn dw_factory3_get_sys_collection_impl(
    this: *mut c_void,
    _include_downloadable: i32,
    pp_coll: *mut *mut c_void,
    check_for_updates: i32,
) -> i32 {
    unsafe { dw_factory_get_sys_collection_impl(this, pp_coll, check_for_updates) }
}

unsafe fn dw_factory2_get_sys_font_fallback_impl(
    this: *mut c_void,
    pp_fallback: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_fallback) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_fallback, ptr::null_mut()) };
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    let coll = system_font_collection(false);
    let data = Arc::new(FontFallbackData {
        base_coll: coll,
        mappings: Vec::new(),
    });
    let obj = alloc_dwrite_com(DWritePayload::FontFallback(data));
    unsafe { ptr::write_unaligned(pp_fallback, obj.cast()) };
    S_OK
}

unsafe fn dw_factory2_create_font_fallback_builder_impl(
    this: *mut c_void,
    pp_builder: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_builder) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_builder, ptr::null_mut()) };
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    let state = Arc::new(Mutex::new(FontFallbackBuilderState {
        base_coll: system_font_collection(false),
        mappings: Vec::new(),
    }));
    let obj = alloc_dwrite_com(DWritePayload::FontFallbackBuilder(state));
    unsafe { ptr::write_unaligned(pp_builder, obj.cast()) };
    S_OK
}

#[allow(clippy::too_many_arguments)]
unsafe fn dw_factory2_translate_color_glyph_run_impl(
    this: *mut c_void,
    _baseline_origin_x: f32,
    _baseline_origin_y: f32,
    _glyph_run: *const DwriteGlyphRun,
    _glyph_run_desc: *const DwriteGlyphRunDescription,
    _measuring_mode: u32,
    _transform: *const DwriteMatrix,
    _color_palette_index: u32,
    pp_color_layers: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_color_layers) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_color_layers, ptr::null_mut()) };
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    DWRITE_E_NOCOLOR
}

#[allow(clippy::too_many_arguments)]
unsafe fn dw_factory4_translate_color_glyph_run_impl(
    this: *mut c_void,
    _baseline_origin: DwritePoint2F,
    _glyph_run: *const DwriteGlyphRun,
    _glyph_run_desc: *const DwriteGlyphRunDescription,
    _desired_formats: u32,
    _measuring_mode: u32,
    _transform: *const DwriteMatrix,
    _color_palette_index: u32,
    pp_color_layers: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_color_layers) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_color_layers, ptr::null_mut()) };
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    DWRITE_E_NOCOLOR
}

unsafe fn compute_glyph_origins_core(
    glyph_run: *const DwriteGlyphRun,
    baseline_origin: DwritePoint2F,
    glyph_origins: *mut DwritePoint2F,
) -> i32 {
    if !is_valid_guest_ptr(glyph_run) || !is_valid_guest_mut_ptr(glyph_origins) {
        return E_POINTER;
    }
    let gr = unsafe { ptr::read_unaligned(glyph_run) };
    let count = gr.glyph_count as usize;
    if count > DWRITE_MAX_ANALYSIS_GLYPHS {
        return E_INVALIDARG;
    }
    if count == 0 {
        return S_OK;
    }
    let rtl = (gr.bidi_level & 1) != 0;
    let mut pen_x = baseline_origin.x;
    let mut pen_y = baseline_origin.y;
    for i in 0..count {
        let adv = if is_valid_guest_ptr(gr.glyph_advances) {
            unsafe { ptr::read_unaligned(gr.glyph_advances.add(i)) }
        } else {
            0.0
        };
        let off = if is_valid_guest_ptr(gr.glyph_offsets) {
            unsafe { ptr::read_unaligned(gr.glyph_offsets.add(i)) }
        } else {
            DwriteGlyphOffset::default()
        };
        if gr.is_sideways != 0 {
            let pt = DwritePoint2F {
                x: pen_x + off.ascender_offset,
                y: pen_y + off.advance_offset,
            };
            unsafe { ptr::write_unaligned(glyph_origins.add(i), pt) };
            pen_y += adv;
        } else {
            if rtl {
                pen_x -= adv;
            }
            let pt = DwritePoint2F {
                x: pen_x
                    + if rtl {
                        -off.advance_offset
                    } else {
                        off.advance_offset
                    },
                y: pen_y - off.ascender_offset,
            };
            unsafe { ptr::write_unaligned(glyph_origins.add(i), pt) };
            if !rtl {
                pen_x += adv;
            }
        }
    }
    S_OK
}

unsafe fn dw_factory4_compute_glyph_origins_simple_impl(
    this: *mut c_void,
    glyph_run: *const DwriteGlyphRun,
    baseline_origin: DwritePoint2F,
    glyph_origins: *mut DwritePoint2F,
) -> i32 {
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    unsafe { compute_glyph_origins_core(glyph_run, baseline_origin, glyph_origins) }
}

unsafe fn dw_factory4_compute_glyph_origins_full_impl(
    this: *mut c_void,
    glyph_run: *const DwriteGlyphRun,
    _measuring_mode: u32,
    baseline_origin: DwritePoint2F,
    _world_and_dpi_transform: *const DwriteMatrix,
    glyph_origins: *mut DwritePoint2F,
) -> i32 {
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    unsafe { compute_glyph_origins_core(glyph_run, baseline_origin, glyph_origins) }
}

unsafe fn dw_factory3_create_font_face_ref_file_impl(
    this: *mut c_void,
    font_file: *mut c_void,
    face_index: u32,
    font_simulations: u32,
    pp_ref: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_ref) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_ref, ptr::null_mut()) };
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    let Some(file_obj) = (unsafe { valid_dwrite_obj(font_file) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFile(ref file_state) = file_obj.payload else {
        return E_INVALIDARG;
    };
    let parsed = match parse_sfnt_font(Arc::clone(&file_state.bytes), face_index) {
        Ok(f) => Arc::new(f),
        Err(hr) => return hr,
    };
    let set_entry = FontSetEntry::from_sfnt_with_file(
        parsed,
        face_index,
        font_simulations,
        Arc::clone(file_state),
    );
    let obj = alloc_dwrite_com(DWritePayload::FontFaceReference(set_entry));
    unsafe { ptr::write_unaligned(pp_ref, obj.cast()) };
    S_OK
}

unsafe fn dw_factory3_create_font_face_ref_path_impl(
    this: *mut c_void,
    file_path: *const u16,
    _last_write_time: *const DwriteFileTime,
    face_index: u32,
    font_simulations: u32,
    pp_ref: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_ref) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_ref, ptr::null_mut()) };
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    let Some(path) = (unsafe { read_wstr_bounded(file_path, 4096) }) else {
        return E_INVALIDARG;
    };
    if path.is_empty() {
        return E_INVALIDARG;
    }
    let raw = match load_font_bytes_from_path(&path) {
        Ok(b) => Arc::new(b),
        Err(hr) => return hr,
    };
    let (file_type, face_type, num_faces) = analyze_sfnt_header(&raw).unwrap_or((
        DWRITE_FONT_FILE_TYPE_UNKNOWN,
        DWRITE_FONT_FACE_TYPE_UNKNOWN,
        0,
    ));
    let parsed = match parse_sfnt_font(Arc::clone(&raw), face_index) {
        Ok(f) => Arc::new(f),
        Err(hr) => return hr,
    };
    let key: Vec<u8> = path.encode_utf16().flat_map(|u| u.to_le_bytes()).collect();
    let file_state = Arc::new(FontFileState {
        bytes: raw,
        ref_key: key,
        file_type,
        face_type,
        num_faces,
    });
    let set_entry =
        FontSetEntry::from_sfnt_with_file(parsed, face_index, font_simulations, file_state);
    let obj = alloc_dwrite_com(DWritePayload::FontFaceReference(set_entry));
    unsafe { ptr::write_unaligned(pp_ref, obj.cast()) };
    S_OK
}

unsafe fn dw_factory3_get_sys_font_set_impl(
    this: *mut c_void,
    pp_font_set: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_font_set) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_font_set, ptr::null_mut()) };
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    let coll = system_font_collection(false);
    let fs = coll.to_font_set();
    let obj = alloc_dwrite_com(DWritePayload::FontSet(fs));
    unsafe { ptr::write_unaligned(pp_font_set, obj.cast()) };
    S_OK
}

unsafe fn dw_factory3_create_font_set_builder_impl(
    this: *mut c_void,
    pp_builder: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_builder) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_builder, ptr::null_mut()) };
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    let builder = alloc_dwrite_com(DWritePayload::FontSetBuilder(Arc::new(Mutex::new(
        FontSetBuilderState::default(),
    ))));
    unsafe { ptr::write_unaligned(pp_builder, builder.cast()) };
    S_OK
}

unsafe fn dw_factory3_create_font_collection_from_font_set_impl(
    this: *mut c_void,
    font_set: *mut c_void,
    pp_collection: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_collection) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_collection, ptr::null_mut()) };
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    let Some(fs_obj) = (unsafe { valid_dwrite_obj(font_set) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontSet(ref fs_data) = fs_obj.payload else {
        return E_INVALIDARG;
    };
    let coll = FontCollectionData::from_font_set(Arc::clone(fs_data));
    let obj = alloc_dwrite_com(DWritePayload::FontCollection(coll));
    unsafe { ptr::write_unaligned(pp_collection, obj.cast()) };
    S_OK
}

unsafe fn dw_factory3_get_font_download_queue_impl(
    this: *mut c_void,
    pp_queue: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_queue) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_queue, ptr::null_mut()) };
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    let q = alloc_dwrite_com(DWritePayload::FontDownloadQueue(Arc::new(
        FontDownloadQueueState::default(),
    )));
    unsafe { ptr::write_unaligned(pp_queue, q.cast()) };
    S_OK
}

unsafe fn dw_factory5_create_in_memory_font_file_loader_impl(
    this: *mut c_void,
    pp_loader: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_loader) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_loader, ptr::null_mut()) };
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    let state = Arc::new(Mutex::new(InMemoryFontFileLoaderState::default()));
    let obj = alloc_dwrite_com(DWritePayload::InMemoryFontFileLoader(state));
    unsafe { ptr::write_unaligned(pp_loader, obj.cast()) };
    S_OK
}

unsafe fn dw_factory5_create_http_font_file_loader_impl(
    this: *mut c_void,
    _referrer_url: *const u16,
    _extra_headers: *const u16,
    pp_loader: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_loader) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_loader, ptr::null_mut()) };
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    E_NOTIMPL
}

unsafe fn dw_factory5_analyze_container_type_impl(
    this: *mut c_void,
    file_data: *const c_void,
    file_data_size: u32,
) -> u32 {
    if unsafe { valid_dwrite_obj(this) }.is_none()
        || file_data_size < 4
        || !is_valid_slice_range(file_data.cast::<u8>(), 4)
    {
        return DWRITE_CONTAINER_TYPE_UNKNOWN;
    }
    let magic = unsafe { std::slice::from_raw_parts(file_data.cast::<u8>(), 4) };
    match magic {
        b"wOFF" => DWRITE_CONTAINER_TYPE_WOFF,
        b"wOF2" => DWRITE_CONTAINER_TYPE_WOFF2,
        _ => DWRITE_CONTAINER_TYPE_UNKNOWN,
    }
}

unsafe fn dw_factory5_unpack_font_file_impl(
    this: *mut c_void,
    container_type: u32,
    file_data: *const c_void,
    file_data_size: u32,
    pp_stream: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_stream) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_stream, ptr::null_mut()) };
    if unsafe { valid_dwrite_obj(this) }.is_none()
        || file_data_size == 0
        || file_data_size as usize > DWRITE_MAX_FONT_BYTES
        || !is_valid_slice_range(file_data.cast::<u8>(), file_data_size as usize)
    {
        return E_INVALIDARG;
    }
    match container_type {
        DWRITE_CONTAINER_TYPE_UNKNOWN => E_INVALIDARG,
        DWRITE_CONTAINER_TYPE_WOFF | DWRITE_CONTAINER_TYPE_WOFF2 => DWRITE_E_UNSUPPORTEDOPERATION,
        _ => E_INVALIDARG,
    }
}

dwrite_com_fn!(dw_factory2_create_font_fallback_builder(this: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_factory2_create_font_fallback_builder_impl);
dwrite_com_fn!(dw_factory2_translate_color_glyph_run(
    this: *mut c_void,
    bx: f32,
    by: f32,
    gr: *const DwriteGlyphRun,
    gd: *const DwriteGlyphRunDescription,
    mm: u32,
    tr: *const DwriteMatrix,
    cpi: u32,
    pp: *mut *mut c_void
) -> i32 => dw_factory2_translate_color_glyph_run_impl);
dwrite_com_fn!(dw_factory4_translate_color_glyph_run(
    this: *mut c_void,
    bo: DwritePoint2F,
    gr: *const DwriteGlyphRun,
    gd: *const DwriteGlyphRunDescription,
    df: u32,
    mm: u32,
    tr: *const DwriteMatrix,
    cpi: u32,
    pp: *mut *mut c_void
) -> i32 => dw_factory4_translate_color_glyph_run_impl);
dwrite_com_fn!(dw_factory4_compute_glyph_origins_simple(
    this: *mut c_void,
    gr: *const DwriteGlyphRun,
    bo: DwritePoint2F,
    out: *mut DwritePoint2F
) -> i32 => dw_factory4_compute_glyph_origins_simple_impl);
dwrite_com_fn!(dw_factory4_compute_glyph_origins_full(
    this: *mut c_void,
    gr: *const DwriteGlyphRun,
    mm: u32,
    bo: DwritePoint2F,
    tr: *const DwriteMatrix,
    out: *mut DwritePoint2F
) -> i32 => dw_factory4_compute_glyph_origins_full_impl);
dwrite_com_fn!(dw_factory3_create_font_face_ref_file(
    this: *mut c_void,
    ff: *mut c_void,
    fi: u32,
    sim: u32,
    pp: *mut *mut c_void
) -> i32 => dw_factory3_create_font_face_ref_file_impl);
dwrite_com_fn!(dw_factory3_create_font_face_ref_path(
    this: *mut c_void,
    fp: *const u16,
    lwt: *const DwriteFileTime,
    fi: u32,
    sim: u32,
    pp: *mut *mut c_void
) -> i32 => dw_factory3_create_font_face_ref_path_impl);
dwrite_com_fn!(dw_factory3_get_sys_font_set(this: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_factory3_get_sys_font_set_impl);
dwrite_com_fn!(dw_factory3_create_font_set_builder(this: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_factory3_create_font_set_builder_impl);
dwrite_com_fn!(dw_factory3_create_font_collection_from_font_set(this: *mut c_void, fs: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_factory3_create_font_collection_from_font_set_impl);
dwrite_com_fn!(dw_factory3_get_font_download_queue(this: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_factory3_get_font_download_queue_impl);
dwrite_com_fn!(dw_factory5_create_in_memory_font_file_loader(this: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_factory5_create_in_memory_font_file_loader_impl);
dwrite_com_fn!(dw_factory5_create_http_font_file_loader(this: *mut c_void, ref_url: *const u16, hdrs: *const u16, pp: *mut *mut c_void) -> i32 => dw_factory5_create_http_font_file_loader_impl);
dwrite_com_fn!(dw_factory5_analyze_container_type(this: *mut c_void, data: *const c_void, sz: u32) -> u32 => dw_factory5_analyze_container_type_impl);
dwrite_com_fn!(dw_factory5_unpack_font_file(this: *mut c_void, ct: u32, data: *const c_void, sz: u32, pp: *mut *mut c_void) -> i32 => dw_factory5_unpack_font_file_impl);

#[allow(clippy::too_many_arguments)]
unsafe fn dw_fallback_map_characters_impl(
    this: *mut c_void,
    analysis_source: *mut c_void,
    text_position: u32,
    text_length: u32,
    base_font_collection: *mut c_void,
    base_family_name: *const u16,
    base_weight: u32,
    base_style: u32,
    base_stretch: u32,
    mapped_length: *mut u32,
    mapped_font: *mut *mut c_void,
    scale: *mut f32,
) -> i32 {
    if !is_valid_guest_mut_ptr(mapped_length)
        || !is_valid_guest_mut_ptr(mapped_font)
        || !is_valid_guest_mut_ptr(scale)
    {
        return E_POINTER;
    }
    unsafe {
        ptr::write_unaligned(mapped_length, 0);
        ptr::write_unaligned(mapped_font, ptr::null_mut());
        ptr::write_unaligned(scale, 1.0);
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFallback(ref fb_data) = obj.payload else {
        return E_INVALIDARG;
    };
    let sys_coll = &fb_data.base_coll;
    if text_length == 0 {
        return S_OK;
    }
    if !is_valid_guest_mut_ptr(analysis_source) {
        return E_INVALIDARG;
    }
    let src_vtbl = unsafe { *analysis_source.cast::<*const *const c_void>() };
    if !is_valid_slice_range(src_vtbl, 4) {
        return E_INVALIDARG;
    }
    #[cfg(target_arch = "x86_64")]
    type FnGetTextAtPos =
        unsafe extern "win64" fn(*mut c_void, u32, *mut *const u16, *mut u32) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type FnGetTextAtPos =
        unsafe extern "system" fn(*mut c_void, u32, *mut *const u16, *mut u32) -> i32;
    let get_text: FnGetTextAtPos = unsafe { std::mem::transmute_copy(&*src_vtbl.add(3)) };

    let mut text_ptr: *const u16 = ptr::null();
    let mut avail_len: u32 = 0;
    let hr = unsafe {
        get_text(
            analysis_source,
            text_position,
            &mut text_ptr,
            &mut avail_len,
        )
    };
    if hr < 0 {
        return hr;
    }
    let clamped_len = avail_len.min(text_length).min(DWRITE_MAX_TEXT_UNITS as u32) as usize;
    if clamped_len == 0 || !is_valid_slice_range(text_ptr, clamped_len) {
        return S_OK;
    }
    let mut utf16 = Vec::with_capacity(clamped_len);
    for i in 0..clamped_len {
        utf16.push(unsafe { ptr::read_unaligned(text_ptr.add(i)) });
    }

    let base_coll_owned = if is_valid_guest_mut_ptr(base_font_collection) {
        let Some(fc_obj) = (unsafe { valid_dwrite_obj(base_font_collection) }) else {
            return E_INVALIDARG;
        };
        let DWritePayload::FontCollection(ref c) = fc_obj.payload else {
            return E_INVALIDARG;
        };
        Some(Arc::clone(c))
    } else {
        None
    };

    let base_family = unsafe { read_wstr_bounded(base_family_name, 1024) }.unwrap_or_default();
    let decode_first_cp = |slice: &[u16]| -> (u32, usize) {
        let u0 = slice[0];
        if (0xD800..=0xDBFF).contains(&u0) && slice.len() >= 2 {
            let u1 = slice[1];
            if (0xDC00..=0xDFFF).contains(&u1) {
                let cp = 0x10000 + (((u32::from(u0) - 0xD800) << 10) | (u32::from(u1) - 0xDC00));
                return (cp, 2);
            }
        }
        (u32::from(u0), 1)
    };
    let (first_cp, first_step) = decode_first_cp(&utf16);
    for mapping in &fb_data.mappings {
        if let Some(ref want_base) = mapping.base_family {
            if !want_base.is_empty() && !want_base.eq_ignore_ascii_case(&base_family) {
                continue;
            }
        }
        if !mapping
            .ranges
            .iter()
            .any(|r| first_cp >= r.first && first_cp <= r.last)
        {
            continue;
        }
        let target_coll = mapping
            .collection
            .as_deref()
            .or(base_coll_owned.as_deref())
            .unwrap_or(sys_coll);
        for target_name in &mapping.target_families {
            if let Some(idx) = target_coll.find_family(target_name) {
                let fam = &target_coll.families[idx];
                let entry = match_font_in_family(fam, base_weight, base_stretch, base_style);
                if entry.has_char(first_cp) {
                    let mut m_len = first_step;
                    while m_len < utf16.len() {
                        let (cp, step) = decode_first_cp(&utf16[m_len..]);
                        let in_range = mapping.ranges.iter().any(|r| cp >= r.first && cp <= r.last);
                        if !in_range || !entry.has_char(cp) {
                            break;
                        }
                        m_len += step;
                    }
                    let out_coll = mapping
                        .collection
                        .clone()
                        .or_else(|| base_coll_owned.clone())
                        .unwrap_or_else(|| Arc::clone(sys_coll));
                    let f_obj =
                        alloc_dwrite_com(DWritePayload::Font(out_coll, Arc::clone(fam), entry));
                    unsafe {
                        ptr::write_unaligned(mapped_length, m_len as u32);
                        ptr::write_unaligned(mapped_font, f_obj.cast());
                        ptr::write_unaligned(scale, mapping.scale);
                    }
                    return S_OK;
                }
            }
        }
    }
    let (m_len, fam_opt, entry_opt, from_base_coll) = map_fallback_for_text(
        sys_coll,
        base_coll_owned.as_deref(),
        &utf16,
        &base_family,
        base_weight,
        base_stretch,
        base_style,
    );
    if dwrite_trace_enabled() {
        let txt: String = utf16
            .iter()
            .take(24)
            .map(|&u| char::from_u32(u32::from(u)).unwrap_or('?'))
            .collect();
        let chosen_name = entry_opt
            .as_ref()
            .map_or("<NONE>", |e| e.primary_family_name());
        let chosen_src = entry_opt
            .as_ref()
            .map_or("<NONE>".to_owned(), |e| match &e.source {
                FontFaceSource::Memory(_) => "mem".to_owned(),
                FontFaceSource::File { path, .. } => path.to_string_lossy().into_owned(),
            });
        eprintln!(
            "[dwrite] MapCharacters base='{base_family}' w={base_weight} st={base_style} txt='{txt}' -> len={m_len} fam='{chosen_name}' src='{chosen_src}' from_base={from_base_coll}"
        );
    }
    unsafe { ptr::write_unaligned(mapped_length, m_len) };
    if let (Some(fam), Some(entry)) = (fam_opt, entry_opt) {
        let out_coll = if from_base_coll {
            base_coll_owned.unwrap_or_else(|| Arc::clone(sys_coll))
        } else {
            Arc::clone(sys_coll)
        };
        let f_obj = alloc_dwrite_com(DWritePayload::Font(out_coll, fam, entry));
        unsafe { ptr::write_unaligned(mapped_font, f_obj.cast()) };
    }
    S_OK
}

dwrite_com_fn!(dw_factory2_get_sys_font_fallback(this: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_factory2_get_sys_font_fallback_impl);
dwrite_com_fn!(dw_fallback_map_characters(
    this: *mut c_void,
    src: *mut c_void,
    pos: u32,
    len: u32,
    base_coll: *mut c_void,
    base_fam: *const u16,
    w: u32,
    st: u32,
    sr: u32,
    mapped_len: *mut u32,
    mapped_font: *mut *mut c_void,
    scale: *mut f32
) -> i32 => dw_fallback_map_characters_impl);

unsafe fn rasterize_glyph_run_to_bitmap(
    glyph_run: *const DwriteGlyphRun,
    pixels_per_dip: f32,
    transform: *const DwriteMatrix,
    baseline_origin_x: f32,
    baseline_origin_y: f32,
) -> Result<glyph::GlyphBitmap, i32> {
    if !is_valid_guest_ptr(glyph_run) {
        return Err(E_INVALIDARG);
    }
    if !pixels_per_dip.is_finite()
        || pixels_per_dip <= 0.0
        || !baseline_origin_x.is_finite()
        || !baseline_origin_y.is_finite()
    {
        return Err(E_INVALIDARG);
    }
    let run = unsafe { ptr::read_unaligned(glyph_run) };
    if !run.font_em_size.is_finite()
        || run.font_em_size < 0.0
        || run.font_em_size > MAX_DWRITE_FONT_SIZE
    {
        return Err(E_INVALIDARG);
    }
    if run.glyph_count as usize > DWRITE_MAX_ANALYSIS_GLYPHS {
        return Err(E_INVALIDARG);
    }
    let Some(face_obj) = (unsafe { valid_dwrite_obj(run.font_face) }) else {
        return Err(E_INVALIDARG);
    };
    let DWritePayload::FontFace(ref sfnt) = face_obj.payload else {
        return Err(E_INVALIDARG);
    };
    let mat = if is_valid_guest_ptr(transform) {
        unsafe { ptr::read_unaligned(transform) }
    } else {
        DwriteMatrix::default()
    };
    if !mat.m11.is_finite()
        || !mat.m12.is_finite()
        || !mat.m21.is_finite()
        || !mat.m22.is_finite()
        || !mat.dx.is_finite()
        || !mat.dy.is_finite()
    {
        return Err(E_INVALIDARG);
    }
    if run.glyph_count == 0 {
        return Ok(glyph::GlyphBitmap::default());
    }
    if !is_valid_slice_range(run.glyph_indices, run.glyph_count as usize) {
        return Err(E_INVALIDARG);
    }
    let has_advances = !run.glyph_advances.is_null();
    if has_advances && !is_valid_slice_range(run.glyph_advances, run.glyph_count as usize) {
        return Err(E_INVALIDARG);
    }
    let has_offsets = !run.glyph_offsets.is_null();
    if has_offsets && !is_valid_slice_range(run.glyph_offsets, run.glyph_count as usize) {
        return Err(E_INVALIDARG);
    }

    if dwrite_trace_enabled() {
        let gids: Vec<u16> = (0..(run.glyph_count as usize).min(8))
            .map(|i| unsafe { ptr::read_unaligned(run.glyph_indices.add(i)) })
            .collect();
        eprintln!(
            "[dwrite] CreateGlyphRunAnalysis face={:p} fam='{}' w={} st={} em={:.1} ppd={:.2} bx={:.1} by={:.1} n={} gids={:?}",
            run.font_face,
            sfnt.primary_family_name(),
            sfnt.weight,
            sfnt.style,
            run.font_em_size,
            pixels_per_dip,
            baseline_origin_x,
            baseline_origin_y,
            run.glyph_count,
            gids
        );
    }
    let scale = run.font_em_size / f32::from(sfnt.units_per_em.max(1));
    let is_sideways = run.is_sideways != 0;
    let is_rtl = (run.bidi_level & 1) != 0;
    let mut pen_x = 0.0f32;
    let mut items = Vec::with_capacity(run.glyph_count as usize);

    for i in 0..run.glyph_count as usize {
        let gid = unsafe { ptr::read_unaligned(run.glyph_indices.add(i)) };
        let adv = if has_advances {
            let v = unsafe { ptr::read_unaligned(run.glyph_advances.add(i)) };
            if v.is_finite() {
                v
            } else {
                0.0
            }
        } else {
            f32::from(sfnt.h_metric(gid).0) * scale
        };
        let off = if has_offsets {
            let o = unsafe { ptr::read_unaligned(run.glyph_offsets.add(i)) };
            DwriteGlyphOffset {
                advance_offset: if o.advance_offset.is_finite() {
                    o.advance_offset
                } else {
                    0.0
                },
                ascender_offset: if o.ascender_offset.is_finite() {
                    o.ascender_offset
                } else {
                    0.0
                },
            }
        } else {
            DwriteGlyphOffset::default()
        };
        if is_rtl {
            pen_x -= adv;
        }
        let outline = sfnt.glyph_outline(gid, None);
        if !outline.is_empty() {
            // Map font design coordinates (Y-up) -> DIP run space (Y-down) -> transform -> pixels.
            let (lm11, lm12, lm21, lm22, lx, ly) = if !is_sideways {
                (
                    scale,
                    0.0,
                    0.0,
                    -scale,
                    pen_x + off.advance_offset,
                    -off.ascender_offset,
                )
            } else {
                (
                    0.0,
                    scale,
                    scale,
                    0.0,
                    pen_x + off.ascender_offset,
                    off.advance_offset,
                )
            };
            let full = glyph::GlyphTransform {
                m11: (lm11 * mat.m11 + lm12 * mat.m21) * pixels_per_dip,
                m12: (lm11 * mat.m12 + lm12 * mat.m22) * pixels_per_dip,
                m21: (lm21 * mat.m11 + lm22 * mat.m21) * pixels_per_dip,
                m22: (lm21 * mat.m12 + lm22 * mat.m22) * pixels_per_dip,
                dx: ((lx * mat.m11 + ly * mat.m21 + mat.dx) + baseline_origin_x) * pixels_per_dip,
                dy: ((lx * mat.m12 + ly * mat.m22 + mat.dy) + baseline_origin_y) * pixels_per_dip,
            };
            let bmp = glyph::rasterize_outline_matrix(&outline, full);
            if !bmp.is_empty() {
                items.push(bmp);
            }
        }
        if !is_rtl {
            pen_x += adv;
        }
    }

    Ok(glyph::composite_glyph_bitmaps(&items))
}

#[allow(clippy::too_many_arguments)]
unsafe fn dw_factory_create_glyph_run_analysis_impl(
    _this: *mut c_void,
    glyph_run: *const DwriteGlyphRun,
    pixels_per_dip: f32,
    transform: *const DwriteMatrix,
    _rendering_mode: u32,
    _measuring_mode: u32,
    baseline_origin_x: f32,
    baseline_origin_y: f32,
    pp_analysis: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_analysis) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_analysis, ptr::null_mut()) };
    let bmp = match unsafe {
        rasterize_glyph_run_to_bitmap(
            glyph_run,
            pixels_per_dip,
            transform,
            baseline_origin_x,
            baseline_origin_y,
        )
    } {
        Ok(b) => b,
        Err(hr) => return hr,
    };
    let obj = alloc_dwrite_com(DWritePayload::GlyphRunAnalysis(Arc::new(bmp)));
    unsafe { ptr::write_unaligned(pp_analysis, obj.cast()) };
    S_OK
}

#[allow(clippy::too_many_arguments)]
unsafe fn dw_factory2_create_glyph_run_analysis_impl(
    this: *mut c_void,
    glyph_run: *const DwriteGlyphRun,
    transform: *const DwriteMatrix,
    rendering_mode: u32,
    measuring_mode: u32,
    _grid_fit_mode: u32,
    _antialias_mode: u32,
    baseline_origin_x: f32,
    baseline_origin_y: f32,
    pp_analysis: *mut *mut c_void,
) -> i32 {
    unsafe {
        dw_factory_create_glyph_run_analysis_impl(
            this,
            glyph_run,
            1.0,
            transform,
            rendering_mode,
            measuring_mode,
            baseline_origin_x,
            baseline_origin_y,
            pp_analysis,
        )
    }
}

unsafe fn dw_gra_get_alpha_texture_bounds_impl(
    this: *mut c_void,
    texture_type: u32,
    texture_bounds: *mut DwriteRect,
) -> i32 {
    if !is_valid_guest_mut_ptr(texture_bounds) {
        return E_POINTER;
    }
    if texture_type != DWRITE_TEXTURE_ALIASED_1X1 && texture_type != DWRITE_TEXTURE_CLEARTYPE_3X1 {
        return E_INVALIDARG;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::GlyphRunAnalysis(ref bmp) = obj.payload else {
        return E_INVALIDARG;
    };
    let rect = if bmp.is_empty() {
        DwriteRect::default()
    } else {
        DwriteRect {
            left: bmp.offset_x,
            top: bmp.offset_y,
            right: bmp.offset_x.saturating_add(bmp.width as i32),
            bottom: bmp.offset_y.saturating_add(bmp.height as i32),
        }
    };
    unsafe { ptr::write_unaligned(texture_bounds, rect) };
    S_OK
}

unsafe fn dw_gra_create_alpha_texture_impl(
    this: *mut c_void,
    texture_type: u32,
    texture_bounds: *const DwriteRect,
    alpha_values: *mut u8,
    buffer_size: u32,
) -> i32 {
    if !is_valid_guest_ptr(texture_bounds) || !is_valid_guest_mut_ptr(alpha_values) {
        return E_POINTER;
    }
    let channels = match texture_type {
        DWRITE_TEXTURE_ALIASED_1X1 => 1usize,
        DWRITE_TEXTURE_CLEARTYPE_3X1 => 3usize,
        _ => return E_INVALIDARG,
    };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::GlyphRunAnalysis(ref bmp) = obj.payload else {
        return E_INVALIDARG;
    };
    let req = unsafe { ptr::read_unaligned(texture_bounds) };
    if req.right < req.left || req.bottom < req.top {
        return E_INVALIDARG;
    }
    let rw = (req.right as i64 - req.left as i64) as usize;
    let rh = (req.bottom as i64 - req.top as i64) as usize;
    let Some(pixel_count) = rw.checked_mul(rh) else {
        return E_INVALIDARG;
    };
    if pixel_count > DWRITE_MAX_ANALYSIS_PIXELS {
        return E_INVALIDARG;
    }
    let Some(needed) = pixel_count.checked_mul(channels) else {
        return E_INVALIDARG;
    };
    if (buffer_size as usize) < needed {
        return E_INVALIDARG;
    }
    if needed == 0 {
        return S_OK;
    }

    if !is_valid_mut_slice_range(alpha_values, needed) {
        return E_INVALIDARG;
    }
    let out = unsafe { std::slice::from_raw_parts_mut(alpha_values, needed) };
    out.fill(0);

    if !bmp.is_empty() {
        let bw = bmp.width as i64;
        let bh = bmp.height as i64;
        let bx0 = i64::from(bmp.offset_x);
        let by0 = i64::from(bmp.offset_y);
        for ry in 0..rh {
            let sy = i64::from(req.top) + ry as i64 - by0;
            if sy < 0 || sy >= bh {
                continue;
            }
            for rx in 0..rw {
                let sx = i64::from(req.left) + rx as i64 - bx0;
                if sx < 0 || sx >= bw {
                    continue;
                }
                let a = bmp.alpha[(sy * bw + sx) as usize];
                let dst = (ry * rw + rx) * channels;
                if channels == 1 {
                    out[dst] = a;
                } else {
                    out[dst] = a;
                    out[dst + 1] = a;
                    out[dst + 2] = a;
                }
            }
        }
    }
    S_OK
}

unsafe fn dw_gra_get_alpha_blend_params_impl(
    _this: *mut c_void,
    _rendering_params: *mut c_void,
    blend_gamma: *mut f32,
    blend_enhanced_contrast: *mut f32,
    blend_cleartype_level: *mut f32,
) -> i32 {
    if is_valid_guest_mut_ptr(blend_gamma) {
        unsafe { ptr::write_unaligned(blend_gamma, 2.2) };
    }
    if is_valid_guest_mut_ptr(blend_enhanced_contrast) {
        unsafe { ptr::write_unaligned(blend_enhanced_contrast, 0.5) };
    }
    if is_valid_guest_mut_ptr(blend_cleartype_level) {
        unsafe { ptr::write_unaligned(blend_cleartype_level, 1.0) };
    }
    S_OK
}

dwrite_com_fn!(dw_factory_create_glyph_run_analysis(this: *mut c_void, gr: *const DwriteGlyphRun, ppd: f32, tr: *const DwriteMatrix, rm: u32, mm: u32, bx: f32, by: f32, pp: *mut *mut c_void) -> i32 => dw_factory_create_glyph_run_analysis_impl);
dwrite_com_fn!(dw_factory2_create_glyph_run_analysis(this: *mut c_void, gr: *const DwriteGlyphRun, tr: *const DwriteMatrix, rm: u32, mm: u32, gfm: u32, aa: u32, bx: f32, by: f32, pp: *mut *mut c_void) -> i32 => dw_factory2_create_glyph_run_analysis_impl);
dwrite_com_fn!(dw_gra_get_alpha_texture_bounds(this: *mut c_void, tt: u32, tb: *mut DwriteRect) -> i32 => dw_gra_get_alpha_texture_bounds_impl);
dwrite_com_fn!(dw_gra_create_alpha_texture(this: *mut c_void, tt: u32, tb: *const DwriteRect, av: *mut u8, bs: u32) -> i32 => dw_gra_create_alpha_texture_impl);
dwrite_com_fn!(dw_gra_get_alpha_blend_params(this: *mut c_void, rp: *mut c_void, g: *mut f32, ec: *mut f32, ct: *mut f32) -> i32 => dw_gra_get_alpha_blend_params_impl);

dwrite_com_fn!(dw_factory_get_sys_collection(this: *mut c_void, pp: *mut *mut c_void, upd: i32) -> i32 => dw_factory_get_sys_collection_impl);
dwrite_com_fn!(dw_factory_create_font_file_ref(this: *mut c_void, p: *const u16, ft: *const c_void, pp: *mut *mut c_void) -> i32 => dw_factory_create_font_file_ref_impl);
dwrite_com_fn!(dw_factory_create_custom_font_file_ref(this: *mut c_void, k: *const c_void, ks: u32, l: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_factory_create_custom_font_file_ref_impl);
dwrite_com_fn!(dw_factory_create_font_face(this: *mut c_void, ft: u32, nf: u32, ff: *const *mut c_void, fi: u32, sim: u32, pp: *mut *mut c_void) -> i32 => dw_factory_create_font_face_impl);
dwrite_com_fn!(dw_factory_create_rendering_params(this: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_factory_create_rendering_params_impl);
dwrite_com_fn!(dw_factory_create_monitor_rendering_params(this: *mut c_void, m: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_factory_create_monitor_rendering_params_impl);
dwrite_com_fn!(dw_factory_create_custom_rendering_params(this: *mut c_void, g: f32, ec: f32, ct: f32, pg: u32, rm: u32, pp: *mut *mut c_void) -> i32 => dw_factory_create_custom_rendering_params_impl);
dwrite_com_fn!(dw_factory_create_text_format(this: *mut c_void, fam: *const u16, fc: *mut c_void, w: u32, st: u32, sr: u32, sz: f32, loc: *const u16, pp: *mut *mut c_void) -> i32 => dw_factory_create_text_format_impl);
dwrite_com_fn!(dw_factory_create_typography(this: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_factory_create_typography_impl);
dwrite_com_fn!(dw_factory_create_text_layout(this: *mut c_void, s: *const u16, l: u32, tf: *mut c_void, mw: f32, mh: f32, pp: *mut *mut c_void) -> i32 => dw_factory_create_text_layout_impl);
dwrite_com_fn!(dw_factory_create_gdi_text_layout(this: *mut c_void, s: *const u16, l: u32, tf: *mut c_void, lw: f32, lh: f32, ppd: f32, tr: *const DwriteMatrix, gdi: i32, pp: *mut *mut c_void) -> i32 => dw_factory_create_gdi_text_layout_impl);
dwrite_com_fn!(dw_factory_create_ellipsis(this: *mut c_void, tf: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_factory_create_ellipsis_impl);
dwrite_com_fn!(dw_factory3_get_sys_collection(this: *mut c_void, dl: i32, pp: *mut *mut c_void, upd: i32) -> i32 => dw_factory3_get_sys_collection_impl);

// ---- `IDWriteFontCollection` ----

unsafe fn dw_fc_get_family_count_impl(this: *mut c_void) -> u32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return 0;
    };
    let DWritePayload::FontCollection(ref coll) = obj.payload else {
        return 0;
    };
    coll.families.len() as u32
}

unsafe fn dw_fc_get_family_impl(this: *mut c_void, index: u32, pp_family: *mut *mut c_void) -> i32 {
    if !is_valid_guest_mut_ptr(pp_family) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_family, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontCollection(ref coll) = obj.payload else {
        return E_INVALIDARG;
    };
    let Some(fam) = coll.families.get(index as usize) else {
        return E_INVALIDARG;
    };
    let fam_obj = alloc_dwrite_com(DWritePayload::FontFamily(Arc::clone(coll), Arc::clone(fam)));
    unsafe { ptr::write_unaligned(pp_family, fam_obj.cast()) };
    S_OK
}

unsafe fn dw_fc_find_family_name_impl(
    this: *mut c_void,
    family_name: *const u16,
    index: *mut u32,
    exists: *mut i32,
) -> i32 {
    if !is_valid_guest_mut_ptr(index) || !is_valid_guest_mut_ptr(exists) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontCollection(ref coll) = obj.payload else {
        return E_INVALIDARG;
    };
    let Some(query) = (unsafe { read_wstr_bounded(family_name, 1024) }) else {
        return E_INVALIDARG;
    };
    if let Some(idx) = coll.find_family(&query) {
        if dwrite_trace_enabled() {
            eprintln!("[dwrite] FindFamilyName('{query}') -> idx={idx}");
        }
        unsafe {
            ptr::write_unaligned(index, idx as u32);
            ptr::write_unaligned(exists, 1);
        }
    } else {
        if dwrite_trace_enabled() {
            eprintln!(
                "[dwrite] FindFamilyName('{query}') -> NOT FOUND (families={})",
                coll.families.len()
            );
        }
        unsafe {
            ptr::write_unaligned(index, u32::MAX);
            ptr::write_unaligned(exists, 0);
        }
    }
    S_OK
}

unsafe fn dw_fc_get_font_from_face_impl(
    this: *mut c_void,
    font_face: *mut c_void,
    pp_font: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_font) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_font, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontCollection(ref coll) = obj.payload else {
        return E_INVALIDARG;
    };
    let Some(face_obj) = (unsafe { valid_dwrite_obj(font_face) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFace(ref sfnt) = face_obj.payload else {
        return E_INVALIDARG;
    };
    if dwrite_trace_enabled() {
        eprintln!(
            "[dwrite] FC::GetFontFromFontFace face={:p} fam='{}' w={} st={}",
            font_face,
            sfnt.primary_family_name(),
            sfnt.weight,
            sfnt.style
        );
    }
    let target_key = sfnt.resolved_ref_key();
    for fam in &coll.families {
        for entry in &fam.fonts {
            let source_match = match &entry.source {
                FontFaceSource::Memory(m) => {
                    m.face_index == sfnt.face_index
                        && (Arc::ptr_eq(&m.bytes, &sfnt.bytes)
                            || m.resolved_ref_key() == target_key)
                }
                FontFaceSource::File {
                    path, face_index, ..
                } => *face_index == sfnt.face_index && utf16le_path_ref_key(path) == target_key,
            };
            if source_match {
                let f_obj = alloc_dwrite_com(DWritePayload::Font(
                    Arc::clone(coll),
                    Arc::clone(fam),
                    Arc::clone(entry),
                ));
                unsafe { ptr::write_unaligned(pp_font, f_obj.cast()) };
                return S_OK;
            }
        }
    }
    if let Some(idx) = coll.find_family(sfnt.primary_family_name()) {
        let fam = &coll.families[idx];
        let matched = match_font_in_family(fam, sfnt.weight, sfnt.stretch, sfnt.style);
        let f_obj = alloc_dwrite_com(DWritePayload::Font(
            Arc::clone(coll),
            Arc::clone(fam),
            matched,
        ));
        unsafe { ptr::write_unaligned(pp_font, f_obj.cast()) };
        S_OK
    } else {
        DWRITE_E_NOFONT
    }
}

unsafe fn dw_fc1_get_font_set_impl(this: *mut c_void, pp_font_set: *mut *mut c_void) -> i32 {
    if !is_valid_guest_mut_ptr(pp_font_set) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_font_set, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontCollection(ref coll) = obj.payload else {
        return E_INVALIDARG;
    };
    let fs = coll.to_font_set();
    let fs_obj = alloc_dwrite_com(DWritePayload::FontSet(fs));
    unsafe { ptr::write_unaligned(pp_font_set, fs_obj.cast()) };
    S_OK
}

dwrite_com_fn!(dw_fc_get_family_count(this: *mut c_void) -> u32 => dw_fc_get_family_count_impl);
dwrite_com_fn!(dw_fc_get_family(this: *mut c_void, idx: u32, pp: *mut *mut c_void) -> i32 => dw_fc_get_family_impl);
dwrite_com_fn!(dw_fc_find_family_name(this: *mut c_void, name: *const u16, idx: *mut u32, exists: *mut i32) -> i32 => dw_fc_find_family_name_impl);
dwrite_com_fn!(dw_fc_get_font_from_face(this: *mut c_void, face: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_fc_get_font_from_face_impl);
dwrite_com_fn!(dw_fc1_get_font_set(this: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_fc1_get_font_set_impl);

// ---- `IDWriteFontSet`, `IDWriteFontSetBuilder`/`1`, `IDWriteFontFaceReference`, `IDWriteInMemoryFontFileLoader`, `IDWriteStringList`, `IDWriteFontDownloadQueue`, `IDWriteFontFallbackBuilder` ----

fn collect_font_set_strings(
    fs: &FontSetData,
    property_id: u32,
    preferred_locales: Option<&str>,
) -> Vec<(String, String)> {
    let want_locs: Vec<String> = preferred_locales
        .map(|s| {
            s.split(';')
                .map(|p| p.trim().to_ascii_lowercase())
                .filter(|p| !p.is_empty())
                .collect()
        })
        .unwrap_or_default();
    let mut seen: BTreeSet<(String, String)> = BTreeSet::new();
    let mut out = Vec::new();
    for item in &fs.entries {
        let pairs = item.property_pairs(property_id);
        if pairs.is_empty() {
            continue;
        }
        let chosen = if !want_locs.is_empty() {
            want_locs
                .iter()
                .find_map(|wl| {
                    pairs
                        .iter()
                        .find(|(loc, _)| loc.eq_ignore_ascii_case(wl))
                        .cloned()
                })
                .or_else(|| pairs.first().cloned())
        } else {
            pairs.first().cloned()
        };
        if let Some((loc, val)) = chosen {
            let key = (loc.to_ascii_lowercase(), val.to_ascii_lowercase());
            if seen.insert(key) {
                out.push((loc, val));
            }
        }
    }
    out
}

unsafe fn dw_fs_get_font_count_impl(this: *mut c_void) -> u32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return 0;
    };
    let DWritePayload::FontSet(ref fs) = obj.payload else {
        return 0;
    };
    fs.entries.len() as u32
}

unsafe fn dw_fs_get_font_face_ref_impl(
    this: *mut c_void,
    list_index: u32,
    pp_ref: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_ref) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_ref, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontSet(ref fs) = obj.payload else {
        return E_INVALIDARG;
    };
    let Some(entry) = fs.entries.get(list_index as usize) else {
        return E_INVALIDARG;
    };
    let ref_obj = alloc_dwrite_com(DWritePayload::FontFaceReference(Arc::clone(entry)));
    unsafe { ptr::write_unaligned(pp_ref, ref_obj.cast()) };
    S_OK
}

unsafe fn dw_fs_find_font_face_ref_impl(
    this: *mut c_void,
    font_face_ref: *mut c_void,
    list_index: *mut u32,
    exists: *mut i32,
) -> i32 {
    if !is_valid_guest_mut_ptr(list_index) || !is_valid_guest_mut_ptr(exists) {
        return E_POINTER;
    }
    unsafe {
        ptr::write_unaligned(list_index, u32::MAX);
        ptr::write_unaligned(exists, 0);
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontSet(ref fs) = obj.payload else {
        return E_INVALIDARG;
    };
    let Some(ref_obj) = (unsafe { valid_dwrite_obj(font_face_ref) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFaceReference(ref target) = ref_obj.payload else {
        return E_INVALIDARG;
    };
    if let Some(pos) = fs
        .entries
        .iter()
        .position(|e| e.matches_same_source(target))
    {
        unsafe {
            ptr::write_unaligned(list_index, pos as u32);
            ptr::write_unaligned(exists, 1);
        }
    }
    S_OK
}

unsafe fn dw_fs_find_font_face_impl(
    this: *mut c_void,
    font_face: *mut c_void,
    list_index: *mut u32,
    exists: *mut i32,
) -> i32 {
    if !is_valid_guest_mut_ptr(list_index) || !is_valid_guest_mut_ptr(exists) {
        return E_POINTER;
    }
    unsafe {
        ptr::write_unaligned(list_index, u32::MAX);
        ptr::write_unaligned(exists, 0);
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontSet(ref fs) = obj.payload else {
        return E_INVALIDARG;
    };
    let Some(face_obj) = (unsafe { valid_dwrite_obj(font_face) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFace(ref sfnt) = face_obj.payload else {
        return E_INVALIDARG;
    };
    let target_family = sfnt.primary_family_name();
    if dwrite_trace_enabled() {
        eprintln!(
            "[dwrite] FC::GetFontFromFontFace face={:p} fam='{}' w={} st={}",
            font_face,
            sfnt.primary_family_name(),
            sfnt.weight,
            sfnt.style
        );
    }
    let target_key = sfnt.resolved_ref_key();
    let pos = fs.entries.iter().position(|e| {
        if e.face_index == sfnt.face_index {
            if let Some(ref file_state) = e.file_state {
                if Arc::ptr_eq(&file_state.bytes, &sfnt.bytes)
                    || (!file_state.ref_key.is_empty() && file_state.ref_key == target_key)
                {
                    return true;
                }
            }
            if let FontFaceSource::File { path, .. } = &e.entry.source {
                if utf16le_path_ref_key(path) == target_key {
                    return true;
                }
            }
        }
        e.entry
            .primary_family_name()
            .eq_ignore_ascii_case(target_family)
            && e.face_index == sfnt.face_index
            && e.entry.meta.weight == sfnt.weight
            && e.entry.meta.stretch == sfnt.stretch
            && e.entry.meta.style == sfnt.style
    });
    if let Some(idx) = pos {
        unsafe {
            ptr::write_unaligned(list_index, idx as u32);
            ptr::write_unaligned(exists, 1);
        }
    }
    S_OK
}

unsafe fn dw_fs_get_prop_values_all_impl(
    this: *mut c_void,
    property_id: u32,
    pp_values: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_values) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_values, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontSet(ref fs) = obj.payload else {
        return E_INVALIDARG;
    };
    let values = collect_font_set_strings(fs, property_id, None);
    let list_obj = alloc_dwrite_com(DWritePayload::StringList(values));
    unsafe { ptr::write_unaligned(pp_values, list_obj.cast()) };
    S_OK
}

unsafe fn dw_fs_get_prop_values_locale_impl(
    this: *mut c_void,
    property_id: u32,
    preferred_locale_names: *const u16,
    pp_values: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_values) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_values, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontSet(ref fs) = obj.payload else {
        return E_INVALIDARG;
    };
    let locales = unsafe { read_wstr_bounded(preferred_locale_names, 1024) };
    let values = collect_font_set_strings(fs, property_id, locales.as_deref());
    let list_obj = alloc_dwrite_com(DWritePayload::StringList(values));
    unsafe { ptr::write_unaligned(pp_values, list_obj.cast()) };
    S_OK
}

unsafe fn dw_fs_get_prop_values_index_impl(
    this: *mut c_void,
    list_index: u32,
    property_id: u32,
    exists: *mut i32,
    pp_values: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(exists) || !is_valid_guest_mut_ptr(pp_values) {
        return E_POINTER;
    }
    unsafe {
        ptr::write_unaligned(exists, 0);
        ptr::write_unaligned(pp_values, ptr::null_mut());
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontSet(ref fs) = obj.payload else {
        return E_INVALIDARG;
    };
    let Some(entry) = fs.entries.get(list_index as usize) else {
        return E_INVALIDARG;
    };
    let pairs = entry.property_pairs(property_id);
    if !pairs.is_empty() {
        let ls = alloc_dwrite_com(DWritePayload::LocalizedStrings(pairs));
        unsafe {
            ptr::write_unaligned(exists, 1);
            ptr::write_unaligned(pp_values, ls.cast());
        }
    }
    S_OK
}

unsafe fn dw_fs_get_prop_occurrence_count_impl(
    this: *mut c_void,
    property: *const DwriteFontProperty,
    count_out: *mut u32,
) -> i32 {
    if !is_valid_guest_ptr(property) || !is_valid_guest_mut_ptr(count_out) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(count_out, 0) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontSet(ref fs) = obj.payload else {
        return E_INVALIDARG;
    };
    let prop = unsafe { ptr::read_unaligned(property) };
    let Some(val) = (unsafe { read_wstr_bounded(prop.property_value, 1024) }) else {
        return E_INVALIDARG;
    };
    let locale = unsafe { read_wstr_bounded(prop.locale_name, 128) };
    let count = fs
        .entries
        .iter()
        .filter(|e| e.matches_property(prop.property_id, &val, locale.as_deref()))
        .count() as u32;
    unsafe { ptr::write_unaligned(count_out, count) };
    S_OK
}

unsafe fn dw_fs_get_matching_fonts_family_impl(
    this: *mut c_void,
    family_name: *const u16,
    font_weight: u32,
    font_stretch: u32,
    font_style: u32,
    pp_filtered: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_filtered) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_filtered, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontSet(ref fs) = obj.payload else {
        return E_INVALIDARG;
    };
    let query = unsafe { read_wstr_bounded(family_name, 1024) }.unwrap_or_default();
    let mut matched: Vec<Arc<FontSetEntry>> = if query.is_empty() {
        fs.entries.iter().map(Arc::clone).collect()
    } else {
        let q_lower = query.trim().to_ascii_lowercase();
        let exact: Vec<Arc<FontSetEntry>> = fs
            .entries
            .iter()
            .filter(|e| {
                e.entry.primary_family_name().eq_ignore_ascii_case(&q_lower)
                    || e.entry
                        .meta
                        .family_aliases
                        .iter()
                        .any(|a| a.eq_ignore_ascii_case(&q_lower))
            })
            .map(Arc::clone)
            .collect();
        exact
    };
    matched.sort_by_key(|e| {
        font_match_key(
            e.entry.meta.weight,
            e.entry.meta.stretch,
            e.entry.meta.style,
            font_weight,
            font_stretch,
            font_style,
        )
    });
    let filtered = alloc_dwrite_com(DWritePayload::FontSet(Arc::new(FontSetData {
        entries: matched,
    })));
    unsafe { ptr::write_unaligned(pp_filtered, filtered.cast()) };
    S_OK
}

unsafe fn dw_fs_get_matching_fonts_props_impl(
    this: *mut c_void,
    properties: *const DwriteFontProperty,
    property_count: u32,
    pp_filtered: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_filtered) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_filtered, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontSet(ref fs) = obj.payload else {
        return E_INVALIDARG;
    };
    let count = (property_count as usize).min(64);
    if count > 0 && !is_valid_slice_range(properties, count) {
        return E_INVALIDARG;
    }
    let mut filters: Vec<(u32, String, Option<String>)> = Vec::with_capacity(count);
    for i in 0..count {
        let prop = unsafe { ptr::read_unaligned(properties.add(i)) };
        let Some(val) = (unsafe { read_wstr_bounded(prop.property_value, 1024) }) else {
            return E_INVALIDARG;
        };
        let loc = unsafe { read_wstr_bounded(prop.locale_name, 128) };
        filters.push((prop.property_id, val, loc));
    }
    let matched: Vec<Arc<FontSetEntry>> = fs
        .entries
        .iter()
        .filter(|e| {
            filters
                .iter()
                .all(|(id, val, loc)| e.matches_property(*id, val, loc.as_deref()))
        })
        .map(Arc::clone)
        .collect();
    let filtered = alloc_dwrite_com(DWritePayload::FontSet(Arc::new(FontSetData {
        entries: matched,
    })));
    unsafe { ptr::write_unaligned(pp_filtered, filtered.cast()) };
    S_OK
}

dwrite_com_fn!(dw_fs_get_font_count(this: *mut c_void) -> u32 => dw_fs_get_font_count_impl);
dwrite_com_fn!(dw_fs_get_font_face_ref(this: *mut c_void, idx: u32, pp: *mut *mut c_void) -> i32 => dw_fs_get_font_face_ref_impl);
dwrite_com_fn!(dw_fs_find_font_face_ref(this: *mut c_void, r: *mut c_void, idx: *mut u32, ex: *mut i32) -> i32 => dw_fs_find_font_face_ref_impl);
dwrite_com_fn!(dw_fs_find_font_face(this: *mut c_void, f: *mut c_void, idx: *mut u32, ex: *mut i32) -> i32 => dw_fs_find_font_face_impl);
dwrite_com_fn!(dw_fs_get_prop_values_all(this: *mut c_void, pid: u32, pp: *mut *mut c_void) -> i32 => dw_fs_get_prop_values_all_impl);
dwrite_com_fn!(dw_fs_get_prop_values_locale(this: *mut c_void, pid: u32, loc: *const u16, pp: *mut *mut c_void) -> i32 => dw_fs_get_prop_values_locale_impl);
dwrite_com_fn!(dw_fs_get_prop_values_index(this: *mut c_void, idx: u32, pid: u32, ex: *mut i32, pp: *mut *mut c_void) -> i32 => dw_fs_get_prop_values_index_impl);
dwrite_com_fn!(dw_fs_get_prop_occurrence_count(this: *mut c_void, prop: *const DwriteFontProperty, c: *mut u32) -> i32 => dw_fs_get_prop_occurrence_count_impl);
dwrite_com_fn!(dw_fs_get_matching_fonts_family(this: *mut c_void, fam: *const u16, w: u32, sr: u32, st: u32, pp: *mut *mut c_void) -> i32 => dw_fs_get_matching_fonts_family_impl);
dwrite_com_fn!(dw_fs_get_matching_fonts_props(this: *mut c_void, props: *const DwriteFontProperty, cnt: u32, pp: *mut *mut c_void) -> i32 => dw_fs_get_matching_fonts_props_impl);

// ---- `IDWriteFontSetBuilder` / `IDWriteFontSetBuilder1` ----

unsafe fn dw_fsb_add_font_face_ref_props_impl(
    this: *mut c_void,
    font_face_ref: *mut c_void,
    properties: *const DwriteFontProperty,
    property_count: u32,
) -> i32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontSetBuilder(ref builder_mutex) = obj.payload else {
        return E_INVALIDARG;
    };
    let Some(ref_obj) = (unsafe { valid_dwrite_obj(font_face_ref) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFaceReference(ref src) = ref_obj.payload else {
        return E_INVALIDARG;
    };
    if property_count > 0 && !is_valid_guest_ptr(properties) {
        return E_INVALIDARG;
    }
    let mut custom_props = src.custom_props.clone();
    let count = (property_count as usize).min(64);
    for i in 0..count {
        let prop = unsafe { ptr::read_unaligned(properties.add(i)) };
        let Some(val) = (unsafe { read_wstr_bounded(prop.property_value, 1024) }) else {
            return E_INVALIDARG;
        };
        let loc = unsafe { read_wstr_bounded(prop.locale_name, 128) }.unwrap_or_default();
        custom_props.push((prop.property_id, loc, val));
    }
    let new_entry = Arc::new(FontSetEntry {
        entry: Arc::clone(&src.entry),
        face_index: src.face_index,
        simulations: src.simulations,
        file_state: src.file_state.clone(),
        custom_props,
    });
    let mut guard = builder_mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.entries.push(new_entry);
    S_OK
}

unsafe fn dw_fsb_add_font_face_ref_impl(this: *mut c_void, font_face_ref: *mut c_void) -> i32 {
    unsafe { dw_fsb_add_font_face_ref_props_impl(this, font_face_ref, ptr::null(), 0) }
}

unsafe fn dw_fsb_add_font_set_impl(this: *mut c_void, font_set: *mut c_void) -> i32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontSetBuilder(ref builder_mutex) = obj.payload else {
        return E_INVALIDARG;
    };
    let Some(fs_obj) = (unsafe { valid_dwrite_obj(font_set) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontSet(ref fs) = fs_obj.payload else {
        return E_INVALIDARG;
    };
    let mut guard = builder_mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for e in &fs.entries {
        guard.entries.push(Arc::clone(e));
    }
    S_OK
}

unsafe fn dw_fsb_create_font_set_impl(this: *mut c_void, pp_font_set: *mut *mut c_void) -> i32 {
    if !is_valid_guest_mut_ptr(pp_font_set) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_font_set, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontSetBuilder(ref builder_mutex) = obj.payload else {
        return E_INVALIDARG;
    };
    let guard = builder_mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let fs = Arc::new(FontSetData {
        entries: guard.entries.clone(),
    });
    let fs_obj = alloc_dwrite_com(DWritePayload::FontSet(fs));
    unsafe { ptr::write_unaligned(pp_font_set, fs_obj.cast()) };
    S_OK
}

unsafe fn dw_fsb1_add_font_file_impl(this: *mut c_void, font_file: *mut c_void) -> i32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontSetBuilder(ref builder_mutex) = obj.payload else {
        return E_INVALIDARG;
    };
    let Some(file_obj) = (unsafe { valid_dwrite_obj(font_file) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFile(ref file_state) = file_obj.payload else {
        return E_INVALIDARG;
    };
    let count = file_state.num_faces.clamp(1, MAX_TTC_DISCOVERY_FACES);
    let mut added = Vec::new();
    for face_idx in 0..count {
        match parse_sfnt_font(Arc::clone(&file_state.bytes), face_idx) {
            Ok(sfnt) => {
                added.push(FontSetEntry::from_sfnt_with_file(
                    Arc::new(sfnt),
                    face_idx,
                    0,
                    Arc::clone(file_state),
                ));
            }
            Err(hr) => {
                if added.is_empty() {
                    return hr;
                }
                break;
            }
        }
    }
    let mut guard = builder_mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.entries.extend(added);
    S_OK
}

dwrite_com_fn!(dw_fsb_add_font_face_ref_props(this: *mut c_void, r: *mut c_void, props: *const DwriteFontProperty, cnt: u32) -> i32 => dw_fsb_add_font_face_ref_props_impl);
dwrite_com_fn!(dw_fsb_add_font_face_ref(this: *mut c_void, r: *mut c_void) -> i32 => dw_fsb_add_font_face_ref_impl);
dwrite_com_fn!(dw_fsb_add_font_set(this: *mut c_void, fs: *mut c_void) -> i32 => dw_fsb_add_font_set_impl);
dwrite_com_fn!(dw_fsb_create_font_set(this: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_fsb_create_font_set_impl);
dwrite_com_fn!(dw_fsb1_add_font_file(this: *mut c_void, ff: *mut c_void) -> i32 => dw_fsb1_add_font_file_impl);

// ---- `IDWriteFontFaceReference` ----

unsafe fn dw_ffr_create_font_face_impl(this: *mut c_void, pp_face: *mut *mut c_void) -> i32 {
    if !is_valid_guest_mut_ptr(pp_face) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_face, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFaceReference(ref fse) = obj.payload else {
        return E_INVALIDARG;
    };
    let Some(mut sfnt) = fse.entry.load_sfnt() else {
        return DWRITE_E_FILENOTFOUND;
    };
    if let Some(ref fs) = fse.file_state {
        if !fs.ref_key.is_empty() && sfnt.source_ref_key.as_deref() != Some(fs.ref_key.as_slice()) {
            let mut cloned = (*sfnt).clone();
            cloned.source_ref_key = Some(fs.ref_key.clone());
            sfnt = Arc::new(cloned);
        }
    }
    if dwrite_trace_enabled() {
        eprintln!(
            "[dwrite] FFR::CreateFontFace fam='{}' w={} st={} idx={} key_len={}",
            sfnt.primary_family_name(),
            sfnt.weight,
            sfnt.style,
            sfnt.face_index,
            sfnt.source_ref_key.as_ref().map_or(0, Vec::len)
        );
    }
    let face_obj = alloc_dwrite_com(DWritePayload::FontFace(sfnt));
    unsafe { ptr::write_unaligned(pp_face, face_obj.cast()) };
    S_OK
}

unsafe fn dw_ffr_create_font_face_with_sims_impl(
    this: *mut c_void,
    _simulations: u32,
    pp_face: *mut *mut c_void,
) -> i32 {
    unsafe { dw_ffr_create_font_face_impl(this, pp_face) }
}

unsafe fn dw_ffr_equals_impl(this: *mut c_void, other: *mut c_void) -> i32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return 0;
    };
    let DWritePayload::FontFaceReference(ref a) = obj.payload else {
        return 0;
    };
    let Some(other_obj) = (unsafe { valid_dwrite_obj(other) }) else {
        return 0;
    };
    let DWritePayload::FontFaceReference(ref b) = other_obj.payload else {
        return 0;
    };
    i32::from(a.matches_same_source(b))
}

unsafe fn dw_ffr_get_face_index_impl(this: *mut c_void) -> u32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return 0;
    };
    let DWritePayload::FontFaceReference(ref fse) = obj.payload else {
        return 0;
    };
    fse.face_index
}

unsafe fn dw_ffr_get_simulations_impl(this: *mut c_void) -> u32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return 0;
    };
    let DWritePayload::FontFaceReference(ref fse) = obj.payload else {
        return 0;
    };
    fse.simulations
}

unsafe fn dw_ffr_get_font_file_impl(this: *mut c_void, pp_file: *mut *mut c_void) -> i32 {
    if !is_valid_guest_mut_ptr(pp_file) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_file, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFaceReference(ref fse) = obj.payload else {
        return E_INVALIDARG;
    };
    let Some(fs) = fse.resolve_file_state() else {
        return DWRITE_E_FILENOTFOUND;
    };
    let ff_obj = alloc_dwrite_com(DWritePayload::FontFile(fs));
    unsafe { ptr::write_unaligned(pp_file, ff_obj.cast()) };
    S_OK
}

unsafe fn dw_ffr_get_file_size_impl(this: *mut c_void) -> u64 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return 0;
    };
    let DWritePayload::FontFaceReference(ref fse) = obj.payload else {
        return 0;
    };
    if let Some(ref fs) = fse.file_state {
        return fs.bytes.len() as u64;
    }
    match &fse.entry.source {
        FontFaceSource::Memory(sfnt) => sfnt.bytes.len() as u64,
        FontFaceSource::File { path, .. } => std::fs::metadata(path).map_or(0, |m| m.len()),
    }
}

unsafe fn dw_ffr_get_file_time_impl(
    this: *mut c_void,
    last_write_time: *mut DwriteFileTime,
) -> i32 {
    if !is_valid_guest_mut_ptr(last_write_time) {
        return E_POINTER;
    }
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    unsafe { ptr::write_unaligned(last_write_time, DwriteFileTime::default()) };
    S_OK
}

unsafe fn dw_ffr_get_locality_impl(_this: *mut c_void) -> u32 {
    DWRITE_LOCALITY_LOCAL
}

unsafe fn dw_ffr_enqueue_noop_impl(this: *mut c_void) -> i32 {
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    S_OK
}

unsafe fn dw_ffr_enqueue_chars_impl(this: *mut c_void, _chars: *const u16, _count: u32) -> i32 {
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    S_OK
}

unsafe fn dw_ffr_enqueue_glyphs_impl(this: *mut c_void, _glyphs: *const u16, _count: u32) -> i32 {
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    S_OK
}

unsafe fn dw_ffr_enqueue_fragment_impl(this: *mut c_void, _offset: u64, _size: u64) -> i32 {
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    S_OK
}

dwrite_com_fn!(dw_ffr_create_font_face(this: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_ffr_create_font_face_impl);
dwrite_com_fn!(dw_ffr_create_font_face_with_sims(this: *mut c_void, sim: u32, pp: *mut *mut c_void) -> i32 => dw_ffr_create_font_face_with_sims_impl);
dwrite_com_fn!(dw_ffr_equals(this: *mut c_void, other: *mut c_void) -> i32 => dw_ffr_equals_impl);
dwrite_com_fn!(dw_ffr_get_face_index(this: *mut c_void) -> u32 => dw_ffr_get_face_index_impl);
dwrite_com_fn!(dw_ffr_get_simulations(this: *mut c_void) -> u32 => dw_ffr_get_simulations_impl);
dwrite_com_fn!(dw_ffr_get_font_file(this: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_ffr_get_font_file_impl);
dwrite_com_fn!(dw_ffr_get_file_size(this: *mut c_void) -> u64 => dw_ffr_get_file_size_impl);
dwrite_com_fn!(dw_ffr_get_file_time(this: *mut c_void, ft: *mut DwriteFileTime) -> i32 => dw_ffr_get_file_time_impl);
dwrite_com_fn!(dw_ffr_get_locality(this: *mut c_void) -> u32 => dw_ffr_get_locality_impl);
dwrite_com_fn!(dw_ffr_enqueue_noop(this: *mut c_void) -> i32 => dw_ffr_enqueue_noop_impl);
dwrite_com_fn!(dw_ffr_enqueue_chars(this: *mut c_void, c: *const u16, n: u32) -> i32 => dw_ffr_enqueue_chars_impl);
dwrite_com_fn!(dw_ffr_enqueue_glyphs(this: *mut c_void, g: *const u16, n: u32) -> i32 => dw_ffr_enqueue_glyphs_impl);
dwrite_com_fn!(dw_ffr_enqueue_fragment(this: *mut c_void, off: u64, sz: u64) -> i32 => dw_ffr_enqueue_fragment_impl);

// ---- `IDWriteInMemoryFontFileLoader` ----

unsafe fn dw_imffl_create_stream_impl(
    this: *mut c_void,
    ref_key: *const c_void,
    ref_key_size: u32,
    pp_stream: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_stream) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_stream, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::InMemoryFontFileLoader(ref loader_mutex) = obj.payload else {
        return E_INVALIDARG;
    };
    if ref_key_size != 4 || !is_valid_slice_range(ref_key.cast::<u8>(), 4) {
        return E_INVALIDARG;
    }
    let key_bytes = unsafe { std::slice::from_raw_parts(ref_key.cast::<u8>(), 4) };
    let id = u32::from_le_bytes([key_bytes[0], key_bytes[1], key_bytes[2], key_bytes[3]]);
    let guard = loader_mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(state) = guard.files.get(&id) else {
        return DWRITE_E_FILENOTFOUND;
    };
    let stream = alloc_dwrite_com(DWritePayload::FontFileStream(Arc::clone(&state.bytes)));
    unsafe { ptr::write_unaligned(pp_stream, stream.cast()) };
    S_OK
}

unsafe fn dw_imffl_create_in_memory_ref_impl(
    this: *mut c_void,
    _factory: *mut c_void,
    font_data: *const c_void,
    font_data_size: u32,
    _owner_object: *mut c_void,
    pp_font_file: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_font_file) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_font_file, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::InMemoryFontFileLoader(ref loader_mutex) = obj.payload else {
        return E_INVALIDARG;
    };
    if font_data_size == 0
        || font_data_size as usize > DWRITE_MAX_FONT_BYTES
        || !is_valid_slice_range(font_data.cast::<u8>(), font_data_size as usize)
    {
        return E_INVALIDARG;
    }
    let raw =
        unsafe { std::slice::from_raw_parts(font_data.cast::<u8>(), font_data_size as usize) }
            .to_vec();
    let (file_type, face_type, num_faces) = analyze_sfnt_header(&raw).unwrap_or((
        DWRITE_FONT_FILE_TYPE_UNKNOWN,
        DWRITE_FONT_FACE_TYPE_UNKNOWN,
        0,
    ));
    let mut guard = loader_mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.files.len() >= DWRITE_MAX_IN_MEMORY_FONT_FILES {
        return E_OUTOFMEMORY;
    }
    let id = guard.next_key;
    guard.next_key = guard.next_key.wrapping_add(1);
    let state = Arc::new(FontFileState {
        bytes: Arc::new(raw),
        ref_key: id.to_le_bytes().to_vec(),
        file_type,
        face_type,
        num_faces,
    });
    guard.files.insert(id, Arc::clone(&state));
    drop(guard);
    let file_obj = alloc_dwrite_com(DWritePayload::FontFile(state));
    unsafe { ptr::write_unaligned(pp_font_file, file_obj.cast()) };
    S_OK
}

unsafe fn dw_imffl_get_file_count_impl(this: *mut c_void) -> u32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return 0;
    };
    let DWritePayload::InMemoryFontFileLoader(ref loader_mutex) = obj.payload else {
        return 0;
    };
    loader_mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .files
        .len() as u32
}

dwrite_com_fn!(dw_imffl_create_stream(this: *mut c_void, k: *const c_void, ks: u32, pp: *mut *mut c_void) -> i32 => dw_imffl_create_stream_impl);
dwrite_com_fn!(dw_imffl_create_in_memory_ref(this: *mut c_void, fac: *mut c_void, data: *const c_void, sz: u32, owner: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_imffl_create_in_memory_ref_impl);
dwrite_com_fn!(dw_imffl_get_file_count(this: *mut c_void) -> u32 => dw_imffl_get_file_count_impl);

// ---- `IDWriteStringList` ----

unsafe fn dw_sl_get_count_impl(this: *mut c_void) -> u32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return 0;
    };
    let DWritePayload::StringList(ref pairs) = obj.payload else {
        return 0;
    };
    pairs.len() as u32
}

unsafe fn dw_sl_get_locale_len_impl(this: *mut c_void, index: u32, length: *mut u32) -> i32 {
    if !is_valid_guest_mut_ptr(length) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::StringList(ref pairs) = obj.payload else {
        return E_INVALIDARG;
    };
    let Some((loc, _)) = pairs.get(index as usize) else {
        return E_INVALIDARG;
    };
    unsafe { ptr::write_unaligned(length, loc.encode_utf16().count() as u32) };
    S_OK
}

unsafe fn dw_sl_get_locale_impl(this: *mut c_void, index: u32, buf: *mut u16, size: u32) -> i32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::StringList(ref pairs) = obj.payload else {
        return E_INVALIDARG;
    };
    let Some((loc, _)) = pairs.get(index as usize) else {
        return E_INVALIDARG;
    };
    unsafe { write_wide_str_buf(loc, buf, size) }
}

unsafe fn dw_sl_get_string_len_impl(this: *mut c_void, index: u32, length: *mut u32) -> i32 {
    if !is_valid_guest_mut_ptr(length) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::StringList(ref pairs) = obj.payload else {
        return E_INVALIDARG;
    };
    let Some((_, s)) = pairs.get(index as usize) else {
        return E_INVALIDARG;
    };
    unsafe { ptr::write_unaligned(length, s.encode_utf16().count() as u32) };
    S_OK
}

unsafe fn dw_sl_get_string_impl(this: *mut c_void, index: u32, buf: *mut u16, size: u32) -> i32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::StringList(ref pairs) = obj.payload else {
        return E_INVALIDARG;
    };
    let Some((_, s)) = pairs.get(index as usize) else {
        return E_INVALIDARG;
    };
    unsafe { write_wide_str_buf(s, buf, size) }
}

dwrite_com_fn!(dw_sl_get_count(this: *mut c_void) -> u32 => dw_sl_get_count_impl);
dwrite_com_fn!(dw_sl_get_locale_len(this: *mut c_void, idx: u32, len: *mut u32) -> i32 => dw_sl_get_locale_len_impl);
dwrite_com_fn!(dw_sl_get_locale(this: *mut c_void, idx: u32, buf: *mut u16, sz: u32) -> i32 => dw_sl_get_locale_impl);
dwrite_com_fn!(dw_sl_get_string_len(this: *mut c_void, idx: u32, len: *mut u32) -> i32 => dw_sl_get_string_len_impl);
dwrite_com_fn!(dw_sl_get_string(this: *mut c_void, idx: u32, buf: *mut u16, sz: u32) -> i32 => dw_sl_get_string_impl);

// ---- `IDWriteFontDownloadQueue` ----

unsafe fn dw_fdq_add_listener_impl(
    this: *mut c_void,
    listener: *mut c_void,
    token: *mut u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(token) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontDownloadQueue(ref state) = obj.payload else {
        return E_INVALIDARG;
    };
    if !is_valid_guest_mut_ptr(listener) {
        return E_INVALIDARG;
    }
    let t = state.next_token.fetch_add(1, Ordering::Relaxed);
    state
        .listeners
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(t);
    unsafe { ptr::write_unaligned(token, t) };
    S_OK
}

unsafe fn dw_fdq_remove_listener_impl(this: *mut c_void, token: u32) -> i32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontDownloadQueue(ref state) = obj.payload else {
        return E_INVALIDARG;
    };
    let removed = state
        .listeners
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&token);
    if removed {
        S_OK
    } else {
        E_INVALIDARG
    }
}

unsafe fn dw_fdq_is_empty_impl(_this: *mut c_void) -> i32 {
    1
}

unsafe fn dw_fdq_begin_download_impl(this: *mut c_void, _context: *mut c_void) -> i32 {
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    S_OK
}

unsafe fn dw_fdq_cancel_download_impl(this: *mut c_void) -> i32 {
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    S_OK
}

unsafe fn dw_fdq_get_generation_count_impl(this: *mut c_void) -> u64 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return 0;
    };
    let DWritePayload::FontDownloadQueue(ref state) = obj.payload else {
        return 0;
    };
    state.generation_count.load(Ordering::Relaxed)
}

dwrite_com_fn!(dw_fdq_add_listener(this: *mut c_void, l: *mut c_void, tok: *mut u32) -> i32 => dw_fdq_add_listener_impl);
dwrite_com_fn!(dw_fdq_remove_listener(this: *mut c_void, tok: u32) -> i32 => dw_fdq_remove_listener_impl);
dwrite_com_fn!(dw_fdq_is_empty(this: *mut c_void) -> i32 => dw_fdq_is_empty_impl);
dwrite_com_fn!(dw_fdq_begin_download(this: *mut c_void, ctx: *mut c_void) -> i32 => dw_fdq_begin_download_impl);
dwrite_com_fn!(dw_fdq_cancel_download(this: *mut c_void) -> i32 => dw_fdq_cancel_download_impl);
dwrite_com_fn!(dw_fdq_get_generation_count(this: *mut c_void) -> u64 => dw_fdq_get_generation_count_impl);

// ---- `IDWriteFontFallbackBuilder` ----

#[allow(clippy::too_many_arguments)]
unsafe fn dw_ffb_add_mapping_impl(
    this: *mut c_void,
    ranges: *const DwriteUnicodeRange,
    ranges_count: u32,
    target_family_names: *const *const u16,
    target_family_names_count: u32,
    font_collection: *mut c_void,
    _locale_name: *const u16,
    base_family_name: *const u16,
    scale: f32,
) -> i32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFallbackBuilder(ref mutex) = obj.payload else {
        return E_INVALIDARG;
    };
    let capped_ranges = (ranges_count as usize).min(4096);
    let capped_fams = (target_family_names_count as usize).min(128);
    if ranges_count == 0
        || !is_valid_slice_range(ranges, capped_ranges)
        || target_family_names_count == 0
        || !is_valid_slice_range(target_family_names, capped_fams)
        || !scale.is_finite()
        || scale <= 0.0
    {
        return E_INVALIDARG;
    }
    let mut r_vec = Vec::with_capacity(capped_ranges);
    for i in 0..capped_ranges {
        r_vec.push(unsafe { ptr::read_unaligned(ranges.add(i)) });
    }
    let mut fam_vec = Vec::with_capacity(capped_fams);
    for i in 0..capped_fams {
        let name_ptr = unsafe { ptr::read_unaligned(target_family_names.add(i)) };
        if let Some(name) = unsafe { read_wstr_bounded(name_ptr, 1024) } {
            if !name.is_empty() {
                fam_vec.push(name);
            }
        }
    }
    let coll = if is_valid_guest_mut_ptr(font_collection) {
        let Some(fc_obj) = (unsafe { valid_dwrite_obj(font_collection) }) else {
            return E_INVALIDARG;
        };
        let DWritePayload::FontCollection(ref c) = fc_obj.payload else {
            return E_INVALIDARG;
        };
        Some(Arc::clone(c))
    } else {
        None
    };
    let base_family = unsafe { read_wstr_bounded(base_family_name, 1024) };
    let mut guard = mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.mappings.len() >= DWRITE_MAX_FALLBACK_MAPPINGS {
        return E_OUTOFMEMORY;
    }
    guard.mappings.push(FallbackMapping {
        ranges: r_vec,
        target_families: fam_vec,
        collection: coll,
        base_family,
        scale,
    });
    S_OK
}

unsafe fn dw_ffb_add_mappings_impl(this: *mut c_void, font_fallback: *mut c_void) -> i32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFallbackBuilder(ref mutex) = obj.payload else {
        return E_INVALIDARG;
    };
    let Some(fb_obj) = (unsafe { valid_dwrite_obj(font_fallback) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFallback(ref fb) = fb_obj.payload else {
        return E_INVALIDARG;
    };
    let mut guard = mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.mappings.len().saturating_add(fb.mappings.len()) > DWRITE_MAX_FALLBACK_MAPPINGS {
        return E_OUTOFMEMORY;
    }
    for m in &fb.mappings {
        guard.mappings.push(m.clone());
    }
    S_OK
}

unsafe fn dw_ffb_create_font_fallback_impl(
    this: *mut c_void,
    pp_fallback: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_fallback) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_fallback, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFallbackBuilder(ref mutex) = obj.payload else {
        return E_INVALIDARG;
    };
    let guard = mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let data = Arc::new(FontFallbackData {
        base_coll: Arc::clone(&guard.base_coll),
        mappings: guard.mappings.clone(),
    });
    let fb_obj = alloc_dwrite_com(DWritePayload::FontFallback(data));
    unsafe { ptr::write_unaligned(pp_fallback, fb_obj.cast()) };
    S_OK
}

dwrite_com_fn!(dw_ffb_add_mapping(
    this: *mut c_void,
    ranges: *const DwriteUnicodeRange,
    rc: u32,
    fams: *const *const u16,
    fc: u32,
    coll: *mut c_void,
    loc: *const u16,
    base: *const u16,
    scale: f32
) -> i32 => dw_ffb_add_mapping_impl);
dwrite_com_fn!(dw_ffb_add_mappings(this: *mut c_void, fb: *mut c_void) -> i32 => dw_ffb_add_mappings_impl);
dwrite_com_fn!(dw_ffb_create_font_fallback(this: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_ffb_create_font_fallback_impl);

// ---- `IDWriteFontList` & `IDWriteFontFamily` ----

unsafe fn dw_fl_get_collection_impl(this: *mut c_void, pp_coll: *mut *mut c_void) -> i32 {
    if !is_valid_guest_mut_ptr(pp_coll) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_coll, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let coll = match &obj.payload {
        DWritePayload::FontList(c, _) | DWritePayload::FontFamily(c, _) => Arc::clone(c),
        _ => return E_INVALIDARG,
    };
    let c_obj = alloc_dwrite_com(DWritePayload::FontCollection(coll));
    unsafe { ptr::write_unaligned(pp_coll, c_obj.cast()) };
    S_OK
}

unsafe fn dw_fl_get_font_count_impl(this: *mut c_void) -> u32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return 0;
    };
    match &obj.payload {
        DWritePayload::FontList(_, fonts) => fonts.len() as u32,
        DWritePayload::FontFamily(_, fam) => fam.fonts.len() as u32,
        _ => 0,
    }
}

unsafe fn dw_fl_get_font_impl(this: *mut c_void, index: u32, pp_font: *mut *mut c_void) -> i32 {
    if !is_valid_guest_mut_ptr(pp_font) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_font, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    match &obj.payload {
        DWritePayload::FontFamily(coll, fam) => {
            let Some(sfnt) = fam.fonts.get(index as usize) else {
                return E_INVALIDARG;
            };
            let f_obj = alloc_dwrite_com(DWritePayload::Font(
                Arc::clone(coll),
                Arc::clone(fam),
                Arc::clone(sfnt),
            ));
            unsafe { ptr::write_unaligned(pp_font, f_obj.cast()) };
            S_OK
        }
        DWritePayload::FontList(coll, fonts) => {
            let Some(entry) = fonts.get(index as usize) else {
                return E_INVALIDARG;
            };
            let fam = coll
                .find_exact_family(entry.primary_family_name())
                .map(|i| Arc::clone(&coll.families[i]))
                .unwrap_or_else(|| {
                    Arc::new(FontFamilyData {
                        names: entry.meta.family_names.clone(),
                        fonts: vec![Arc::clone(entry)],
                        is_fixed_pitch: entry.meta.is_fixed_pitch,
                        is_serif: entry.meta.is_serif,
                        is_symbol: entry.meta.is_symbol,
                    })
                });
            let f_obj = alloc_dwrite_com(DWritePayload::Font(
                Arc::clone(coll),
                fam,
                Arc::clone(entry),
            ));
            unsafe { ptr::write_unaligned(pp_font, f_obj.cast()) };
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

unsafe fn dw_fam_get_family_names_impl(this: *mut c_void, pp_names: *mut *mut c_void) -> i32 {
    if !is_valid_guest_mut_ptr(pp_names) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_names, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFamily(_, ref fam) = obj.payload else {
        return E_INVALIDARG;
    };
    let n_obj = alloc_dwrite_com(DWritePayload::LocalizedStrings(fam.names.clone()));
    unsafe { ptr::write_unaligned(pp_names, n_obj.cast()) };
    S_OK
}

unsafe fn dw_fam_get_first_matching_font_impl(
    this: *mut c_void,
    weight: u32,
    stretch: u32,
    style: u32,
    pp_font: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_font) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_font, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFamily(ref coll, ref fam) = obj.payload else {
        return E_INVALIDARG;
    };
    let matched = match_font_in_family(fam, weight, stretch, style);
    let f_obj = alloc_dwrite_com(DWritePayload::Font(
        Arc::clone(coll),
        Arc::clone(fam),
        matched,
    ));
    unsafe { ptr::write_unaligned(pp_font, f_obj.cast()) };
    S_OK
}

unsafe fn dw_fam_get_matching_fonts_impl(
    this: *mut c_void,
    weight: u32,
    stretch: u32,
    style: u32,
    pp_list: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_list) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_list, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFamily(ref coll, ref fam) = obj.payload else {
        return E_INVALIDARG;
    };
    let mut sorted = fam.fonts.clone();
    sorted.sort_by_key(|f| {
        font_match_key(
            f.meta.weight,
            f.meta.stretch,
            f.meta.style,
            weight,
            stretch,
            style,
        )
    });
    let l_obj = alloc_dwrite_com(DWritePayload::FontList(Arc::clone(coll), sorted));
    unsafe { ptr::write_unaligned(pp_list, l_obj.cast()) };
    S_OK
}

dwrite_com_fn!(dw_fl_get_collection(this: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_fl_get_collection_impl);
dwrite_com_fn!(dw_fl_get_font_count(this: *mut c_void) -> u32 => dw_fl_get_font_count_impl);
dwrite_com_fn!(dw_fl_get_font(this: *mut c_void, idx: u32, pp: *mut *mut c_void) -> i32 => dw_fl_get_font_impl);
dwrite_com_fn!(dw_fam_get_family_names(this: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_fam_get_family_names_impl);
dwrite_com_fn!(dw_fam_get_first_matching_font(this: *mut c_void, w: u32, sr: u32, st: u32, pp: *mut *mut c_void) -> i32 => dw_fam_get_first_matching_font_impl);
dwrite_com_fn!(dw_fam_get_matching_fonts(this: *mut c_void, w: u32, sr: u32, st: u32, pp: *mut *mut c_void) -> i32 => dw_fam_get_matching_fonts_impl);

unsafe fn dw_fam1_get_font_locality_impl(_this: *mut c_void, _list_index: u32) -> u32 {
    DWRITE_LOCALITY_LOCAL
}

unsafe fn dw_fam1_get_font_face_ref_impl(
    this: *mut c_void,
    list_index: u32,
    pp_ref: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_ref) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_ref, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFamily(_, ref fam) = obj.payload else {
        return E_INVALIDARG;
    };
    let Some(entry) = fam.fonts.get(list_index as usize) else {
        return E_INVALIDARG;
    };
    let fse = FontSetEntry::from_system_entry(Arc::clone(entry));
    let ref_obj = alloc_dwrite_com(DWritePayload::FontFaceReference(fse));
    unsafe { ptr::write_unaligned(pp_ref, ref_obj.cast()) };
    S_OK
}

dwrite_com_fn!(dw_fam1_get_font_locality(this: *mut c_void, idx: u32) -> u32 => dw_fam1_get_font_locality_impl);
dwrite_com_fn!(dw_fam1_get_font_face_ref(this: *mut c_void, idx: u32, pp: *mut *mut c_void) -> i32 => dw_fam1_get_font_face_ref_impl);

// ---- `IDWriteFont` ----

unsafe fn dw_font_get_family_impl(this: *mut c_void, pp_family: *mut *mut c_void) -> i32 {
    if !is_valid_guest_mut_ptr(pp_family) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_family, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::Font(ref coll, ref fam, _) = obj.payload else {
        return E_INVALIDARG;
    };
    let fam_obj = alloc_dwrite_com(DWritePayload::FontFamily(Arc::clone(coll), Arc::clone(fam)));
    unsafe { ptr::write_unaligned(pp_family, fam_obj.cast()) };
    S_OK
}

unsafe fn dw_font_get_weight_impl(this: *mut c_void) -> u32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return DWRITE_FONT_WEIGHT_NORMAL;
    };
    let DWritePayload::Font(_, _, ref f) = obj.payload else {
        return DWRITE_FONT_WEIGHT_NORMAL;
    };
    f.meta.weight
}

unsafe fn dw_font_get_stretch_impl(this: *mut c_void) -> u32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return DWRITE_FONT_STRETCH_NORMAL;
    };
    let DWritePayload::Font(_, _, ref f) = obj.payload else {
        return DWRITE_FONT_STRETCH_NORMAL;
    };
    f.meta.stretch
}

unsafe fn dw_font_get_style_impl(this: *mut c_void) -> u32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return DWRITE_FONT_STYLE_NORMAL;
    };
    let DWritePayload::Font(_, _, ref f) = obj.payload else {
        return DWRITE_FONT_STYLE_NORMAL;
    };
    f.meta.style
}

unsafe fn dw_font_is_symbol_impl(this: *mut c_void) -> i32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return 0;
    };
    let DWritePayload::Font(_, _, ref f) = obj.payload else {
        return 0;
    };
    i32::from(f.meta.is_symbol)
}

unsafe fn dw_font_get_face_names_impl(this: *mut c_void, pp_names: *mut *mut c_void) -> i32 {
    if !is_valid_guest_mut_ptr(pp_names) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_names, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::Font(_, _, ref f) = obj.payload else {
        return E_INVALIDARG;
    };
    let names = if f.meta.face_names.is_empty() {
        vec![("en-us".to_owned(), "Regular".to_owned())]
    } else {
        f.meta.face_names.clone()
    };
    let n_obj = alloc_dwrite_com(DWritePayload::LocalizedStrings(names));
    unsafe { ptr::write_unaligned(pp_names, n_obj.cast()) };
    S_OK
}

unsafe fn dw_font_get_info_strings_impl(
    this: *mut c_void,
    info_id: u32,
    pp_strings: *mut *mut c_void,
    exists: *mut i32,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_strings) || !is_valid_guest_mut_ptr(exists) {
        return E_POINTER;
    }
    unsafe {
        ptr::write_unaligned(pp_strings, ptr::null_mut());
        ptr::write_unaligned(exists, 0);
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::Font(_, _, ref f) = obj.payload else {
        return E_INVALIDARG;
    };
    // Per dwrite.h DWRITE_INFORMATIONAL_STRING_ID:
    // 11 = WIN32_FAMILY_NAMES, 12 = WIN32_SUBFAMILY_NAMES,
    // 13 = PREFERRED_FAMILY_NAMES, 14 = PREFERRED_SUBFAMILY_NAMES, 16 = FULL_NAME.
    let strings = match info_id {
        11 => &f.meta.win32_family_names,
        12 => &f.meta.win32_subfamily_names,
        13 => &f.meta.family_names,
        14 => &f.meta.face_names,
        16 => &f.meta.full_names,
        _ => return S_OK,
    };
    if !strings.is_empty() {
        let s_obj = alloc_dwrite_com(DWritePayload::LocalizedStrings(strings.clone()));
        unsafe {
            ptr::write_unaligned(pp_strings, s_obj.cast());
            ptr::write_unaligned(exists, 1);
        }
    }
    S_OK
}

unsafe fn dw_font_get_simulations_impl(_this: *mut c_void) -> u32 {
    0
}

unsafe fn dw_font_get_metrics_impl(this: *mut c_void, out_metrics: *mut DwriteFontMetrics) {
    if !is_valid_guest_mut_ptr(out_metrics) {
        return;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return;
    };
    let DWritePayload::Font(_, _, ref f) = obj.payload else {
        return;
    };
    unsafe { ptr::write_unaligned(out_metrics, f.meta.metrics) };
}

unsafe fn dw_font_has_character_impl(
    this: *mut c_void,
    unicode_value: u32,
    exists: *mut i32,
) -> i32 {
    if !is_valid_guest_mut_ptr(exists) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::Font(_, _, ref f) = obj.payload else {
        return E_INVALIDARG;
    };
    let has = f.has_char(unicode_value);
    unsafe { ptr::write_unaligned(exists, i32::from(has)) };
    S_OK
}

unsafe fn dw_font_create_font_face_impl(this: *mut c_void, pp_face: *mut *mut c_void) -> i32 {
    if !is_valid_guest_mut_ptr(pp_face) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_face, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::Font(_, _, ref f) = obj.payload else {
        return E_INVALIDARG;
    };
    let Some(sfnt) = f.load_sfnt() else {
        return DWRITE_E_FILENOTFOUND;
    };
    if dwrite_trace_enabled() {
        eprintln!(
            "[dwrite] Font::CreateFontFace fam='{}' w={} st={} key_len={}",
            sfnt.primary_family_name(),
            sfnt.weight,
            sfnt.style,
            sfnt.source_ref_key.as_ref().map_or(0, Vec::len)
        );
    }
    let face_obj = alloc_dwrite_com(DWritePayload::FontFace(sfnt));
    unsafe { ptr::write_unaligned(pp_face, face_obj.cast()) };
    S_OK
}

dwrite_com_fn!(dw_font_get_family(this: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_font_get_family_impl);
dwrite_com_fn!(dw_font_get_weight(this: *mut c_void) -> u32 => dw_font_get_weight_impl);
dwrite_com_fn!(dw_font_get_stretch(this: *mut c_void) -> u32 => dw_font_get_stretch_impl);
dwrite_com_fn!(dw_font_get_style(this: *mut c_void) -> u32 => dw_font_get_style_impl);
dwrite_com_fn!(dw_font_is_symbol(this: *mut c_void) -> i32 => dw_font_is_symbol_impl);
dwrite_com_fn!(dw_font_get_face_names(this: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_font_get_face_names_impl);
dwrite_com_fn!(dw_font_get_info_strings(this: *mut c_void, id: u32, pp: *mut *mut c_void, ex: *mut i32) -> i32 => dw_font_get_info_strings_impl);
dwrite_com_fn!(dw_font_get_simulations(this: *mut c_void) -> u32 => dw_font_get_simulations_impl);
dwrite_com_fn!(dw_font_get_metrics(this: *mut c_void, m: *mut DwriteFontMetrics) => dw_font_get_metrics_impl);
dwrite_com_fn!(dw_font_has_character(this: *mut c_void, cp: u32, ex: *mut i32) -> i32 => dw_font_has_character_impl);
dwrite_com_fn!(dw_font_create_font_face(this: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_font_create_font_face_impl);

// ---- `IDWriteLocalizedStrings` ----

unsafe fn dw_ls_get_count_impl(this: *mut c_void) -> u32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return 0;
    };
    let DWritePayload::LocalizedStrings(ref pairs) = obj.payload else {
        return 0;
    };
    pairs.len() as u32
}

unsafe fn dw_ls_find_locale_impl(
    this: *mut c_void,
    locale_name: *const u16,
    index: *mut u32,
    exists: *mut i32,
) -> i32 {
    if !is_valid_guest_mut_ptr(index) || !is_valid_guest_mut_ptr(exists) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::LocalizedStrings(ref pairs) = obj.payload else {
        return E_INVALIDARG;
    };
    let Some(query) = (unsafe { read_wstr_bounded(locale_name, 128) }) else {
        return E_INVALIDARG;
    };
    if let Some(pos) = pairs
        .iter()
        .position(|(loc, _)| loc.eq_ignore_ascii_case(&query))
    {
        unsafe {
            ptr::write_unaligned(index, pos as u32);
            ptr::write_unaligned(exists, 1);
        }
    } else {
        unsafe {
            ptr::write_unaligned(index, u32::MAX);
            ptr::write_unaligned(exists, 0);
        }
    }
    S_OK
}

unsafe fn dw_ls_get_locale_len_impl(this: *mut c_void, index: u32, length: *mut u32) -> i32 {
    if !is_valid_guest_mut_ptr(length) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::LocalizedStrings(ref pairs) = obj.payload else {
        return E_INVALIDARG;
    };
    let Some((loc, _)) = pairs.get(index as usize) else {
        return E_INVALIDARG;
    };
    unsafe { ptr::write_unaligned(length, loc.encode_utf16().count() as u32) };
    S_OK
}

unsafe fn dw_ls_get_locale_impl(this: *mut c_void, index: u32, buf: *mut u16, size: u32) -> i32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::LocalizedStrings(ref pairs) = obj.payload else {
        return E_INVALIDARG;
    };
    let Some((loc, _)) = pairs.get(index as usize) else {
        return E_INVALIDARG;
    };
    unsafe { write_wide_str_buf(loc, buf, size) }
}

unsafe fn dw_ls_get_string_len_impl(this: *mut c_void, index: u32, length: *mut u32) -> i32 {
    if !is_valid_guest_mut_ptr(length) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::LocalizedStrings(ref pairs) = obj.payload else {
        return E_INVALIDARG;
    };
    let Some((_, s)) = pairs.get(index as usize) else {
        return E_INVALIDARG;
    };
    unsafe { ptr::write_unaligned(length, s.encode_utf16().count() as u32) };
    S_OK
}

unsafe fn dw_ls_get_string_impl(this: *mut c_void, index: u32, buf: *mut u16, size: u32) -> i32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::LocalizedStrings(ref pairs) = obj.payload else {
        return E_INVALIDARG;
    };
    let Some((_, s)) = pairs.get(index as usize) else {
        return E_INVALIDARG;
    };
    unsafe { write_wide_str_buf(s, buf, size) }
}

dwrite_com_fn!(dw_ls_get_count(this: *mut c_void) -> u32 => dw_ls_get_count_impl);
dwrite_com_fn!(dw_ls_find_locale(this: *mut c_void, loc: *const u16, idx: *mut u32, ex: *mut i32) -> i32 => dw_ls_find_locale_impl);
dwrite_com_fn!(dw_ls_get_locale_len(this: *mut c_void, idx: u32, len: *mut u32) -> i32 => dw_ls_get_locale_len_impl);
dwrite_com_fn!(dw_ls_get_locale(this: *mut c_void, idx: u32, buf: *mut u16, sz: u32) -> i32 => dw_ls_get_locale_impl);
dwrite_com_fn!(dw_ls_get_string_len(this: *mut c_void, idx: u32, len: *mut u32) -> i32 => dw_ls_get_string_len_impl);
dwrite_com_fn!(dw_ls_get_string(this: *mut c_void, idx: u32, buf: *mut u16, sz: u32) -> i32 => dw_ls_get_string_impl);

// ---- `IDWriteFontFile` & `IDWriteFontFileLoader` ----

unsafe fn dw_ff_get_ref_key_impl(
    this: *mut c_void,
    key_out: *mut *const c_void,
    size_out: *mut u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(key_out) || !is_valid_guest_mut_ptr(size_out) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFile(ref state) = obj.payload else {
        return E_INVALIDARG;
    };
    unsafe {
        ptr::write_unaligned(key_out, state.ref_key.as_ptr().cast());
        ptr::write_unaligned(size_out, state.ref_key.len() as u32);
    }
    S_OK
}

unsafe fn dw_ff_get_loader_impl(this: *mut c_void, pp_loader: *mut *mut c_void) -> i32 {
    if !is_valid_guest_mut_ptr(pp_loader) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_loader, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFile(ref state) = obj.payload else {
        return E_INVALIDARG;
    };
    let loader = alloc_dwrite_com(DWritePayload::LocalFontFileLoader(Arc::clone(state)));
    unsafe { ptr::write_unaligned(pp_loader, loader.cast()) };
    S_OK
}

unsafe fn dw_ff_analyze_impl(
    this: *mut c_void,
    is_supported: *mut i32,
    font_file_type: *mut u32,
    font_face_type: *mut u32,
    number_of_faces: *mut u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(is_supported) || !is_valid_guest_mut_ptr(font_file_type) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFile(ref state) = obj.payload else {
        return E_INVALIDARG;
    };
    let supported = state.file_type != DWRITE_FONT_FILE_TYPE_UNKNOWN && state.num_faces > 0;
    unsafe {
        ptr::write_unaligned(is_supported, i32::from(supported));
        ptr::write_unaligned(font_file_type, state.file_type);
        if is_valid_guest_mut_ptr(font_face_type) {
            ptr::write_unaligned(font_face_type, state.face_type);
        }
        if is_valid_guest_mut_ptr(number_of_faces) {
            ptr::write_unaligned(number_of_faces, state.num_faces);
        }
    }
    S_OK
}

unsafe fn dw_ffl_create_stream_impl(
    this: *mut c_void,
    _key: *const c_void,
    _key_size: u32,
    pp_stream: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_stream) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_stream, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::LocalFontFileLoader(ref state) = obj.payload else {
        return E_INVALIDARG;
    };
    let bytes = &state.bytes;
    if dwrite_trace_enabled() {
        eprintln!(
            "[dwrite] LocalFontFileLoader::CreateStreamFromKey len={}",
            bytes.len()
        );
    }
    let stream = alloc_dwrite_com(DWritePayload::FontFileStream(Arc::clone(bytes)));
    unsafe { ptr::write_unaligned(pp_stream, stream.cast()) };
    S_OK
}

fn local_font_file_path_w(state: &FontFileState) -> Vec<u16> {
    if state.ref_key.len() >= 4 && state.ref_key.len() % 2 == 0 {
        let mut units = Vec::with_capacity(state.ref_key.len() / 2);
        for chunk in state.ref_key.chunks_exact(2) {
            let u = u16::from_le_bytes([chunk[0], chunk[1]]);
            if u == 0 {
                break;
            }
            units.push(u);
        }
        let s = String::from_utf16_lossy(&units);
        if s.contains('\\') || s.contains('/') || s.contains(':') {
            return units;
        }
    }
    let raw_name = String::from_utf8_lossy(&state.ref_key);
    let clean: String = raw_name
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .collect();
    let stem = if clean.is_empty() {
        "SegoeUI"
    } else {
        clean.as_str()
    };
    format!("C:\\Windows\\Fonts\\{stem}.ttf")
        .encode_utf16()
        .collect()
}

unsafe fn dw_ffl_get_file_path_len_impl(
    this: *mut c_void,
    _key: *const c_void,
    _key_size: u32,
    file_path_length: *mut u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(file_path_length) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::LocalFontFileLoader(ref state) = obj.payload else {
        return E_INVALIDARG;
    };
    let path_w = local_font_file_path_w(state);
    unsafe { ptr::write_unaligned(file_path_length, path_w.len() as u32) };
    S_OK
}

unsafe fn dw_ffl_get_file_path_impl(
    this: *mut c_void,
    _key: *const c_void,
    _key_size: u32,
    file_path: *mut u16,
    file_path_size: u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(file_path) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::LocalFontFileLoader(ref state) = obj.payload else {
        return E_INVALIDARG;
    };
    let path_w = local_font_file_path_w(state);
    if (file_path_size as usize) <= path_w.len() {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    unsafe {
        ptr::copy_nonoverlapping(path_w.as_ptr(), file_path, path_w.len());
        ptr::write_unaligned(file_path.add(path_w.len()), 0);
    }
    S_OK
}

unsafe fn dw_ffl_get_last_write_time_impl(
    this: *mut c_void,
    _key: *const c_void,
    _key_size: u32,
    last_write_time: *mut u64,
) -> i32 {
    if !is_valid_guest_mut_ptr(last_write_time) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::LocalFontFileLoader(_) = obj.payload else {
        return E_INVALIDARG;
    };
    unsafe { ptr::write_unaligned(last_write_time, 0) };
    S_OK
}

unsafe fn dw_ffs_read_fragment_impl(
    this: *mut c_void,
    fragment_start: *mut *const c_void,
    file_offset: u64,
    fragment_size: u64,
    fragment_context: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(fragment_start) || !is_valid_guest_mut_ptr(fragment_context) {
        return E_POINTER;
    }
    unsafe {
        ptr::write_unaligned(fragment_start, ptr::null());
        ptr::write_unaligned(fragment_context, ptr::null_mut());
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFileStream(ref bytes) = obj.payload else {
        return E_INVALIDARG;
    };
    let Some(start) = usize::try_from(file_offset).ok() else {
        return E_INVALIDARG;
    };
    let Some(size) = usize::try_from(fragment_size).ok() else {
        return E_INVALIDARG;
    };
    let Some(end) = start.checked_add(size) else {
        return E_INVALIDARG;
    };
    let Some(slice) = bytes.get(start..end) else {
        return DWRITE_E_FILEFORMAT;
    };
    let ctx = alloc_font_table_context(Arc::clone(bytes));
    unsafe {
        ptr::write_unaligned(fragment_start, slice.as_ptr().cast());
        ptr::write_unaligned(fragment_context, ctx);
    }
    S_OK
}

unsafe fn dw_ffs_release_fragment_impl(_this: *mut c_void, fragment_context: *mut c_void) {
    release_font_table_context(fragment_context);
}

unsafe fn dw_ffs_get_file_size_impl(this: *mut c_void, file_size: *mut u64) -> i32 {
    if !is_valid_guest_mut_ptr(file_size) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFileStream(ref bytes) = obj.payload else {
        return E_INVALIDARG;
    };
    unsafe { ptr::write_unaligned(file_size, bytes.len() as u64) };
    S_OK
}

unsafe fn dw_ffs_get_last_write_time_impl(this: *mut c_void, last_write_time: *mut u64) -> i32 {
    if !is_valid_guest_mut_ptr(last_write_time) {
        return E_POINTER;
    }
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    unsafe { ptr::write_unaligned(last_write_time, 0) };
    S_OK
}

dwrite_com_fn!(dw_ffs_read_fragment(t: *mut c_void, fs: *mut *const c_void, off: u64, sz: u64, ctx: *mut *mut c_void) -> i32 => dw_ffs_read_fragment_impl);
dwrite_com_fn!(dw_ffs_release_fragment(t: *mut c_void, ctx: *mut c_void) => dw_ffs_release_fragment_impl);
dwrite_com_fn!(dw_ffs_get_file_size(t: *mut c_void, sz: *mut u64) -> i32 => dw_ffs_get_file_size_impl);
dwrite_com_fn!(dw_ffs_get_last_write_time(t: *mut c_void, lwt: *mut u64) -> i32 => dw_ffs_get_last_write_time_impl);

dwrite_com_fn!(dw_ff_get_ref_key(this: *mut c_void, k: *mut *const c_void, s: *mut u32) -> i32 => dw_ff_get_ref_key_impl);
dwrite_com_fn!(dw_ff_get_loader(this: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_ff_get_loader_impl);
dwrite_com_fn!(dw_ff_analyze(this: *mut c_void, sup: *mut i32, fft: *mut u32, fct: *mut u32, nf: *mut u32) -> i32 => dw_ff_analyze_impl);
dwrite_com_fn!(dw_ffl_create_stream(this: *mut c_void, k: *const c_void, ks: u32, pp: *mut *mut c_void) -> i32 => dw_ffl_create_stream_impl);
dwrite_com_fn!(dw_ffl_get_file_path_len(this: *mut c_void, k: *const c_void, ks: u32, len: *mut u32) -> i32 => dw_ffl_get_file_path_len_impl);
dwrite_com_fn!(dw_ffl_get_file_path(this: *mut c_void, k: *const c_void, ks: u32, buf: *mut u16, sz: u32) -> i32 => dw_ffl_get_file_path_impl);
dwrite_com_fn!(dw_ffl_get_last_write_time(this: *mut c_void, k: *const c_void, ks: u32, lwt: *mut u64) -> i32 => dw_ffl_get_last_write_time_impl);

// ---- `IDWriteFontFace` ----

struct FontTableContext {
    _bytes: Arc<Vec<u8>>,
}

fn live_font_table_contexts() -> &'static Mutex<BTreeSet<usize>> {
    static LIVE: OnceLock<Mutex<BTreeSet<usize>>> = OnceLock::new();
    LIVE.get_or_init(|| Mutex::new(BTreeSet::new()))
}

fn alloc_font_table_context(bytes: Arc<Vec<u8>>) -> *mut c_void {
    let ctx = Box::into_raw(Box::new(FontTableContext { _bytes: bytes }));
    live_font_table_contexts()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(ctx as usize);
    ctx.cast()
}

fn release_font_table_context(ctx: *mut c_void) {
    if !is_valid_guest_mut_ptr(ctx) {
        return;
    }
    let removed = live_font_table_contexts()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(ctx as usize));
    if removed {
        unsafe { drop(Box::from_raw(ctx.cast::<FontTableContext>())) };
    }
}

unsafe fn dw_face_get_type_impl(this: *mut c_void) -> u32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return DWRITE_FONT_FACE_TYPE_UNKNOWN;
    };
    let DWritePayload::FontFace(ref f) = obj.payload else {
        return DWRITE_FONT_FACE_TYPE_UNKNOWN;
    };
    f.face_type
}

unsafe fn dw_face_get_files_impl(
    this: *mut c_void,
    number_of_files: *mut u32,
    font_files: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(number_of_files) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFace(ref f) = obj.payload else {
        return E_INVALIDARG;
    };
    let count = unsafe { ptr::read_unaligned(number_of_files) };
    unsafe { ptr::write_unaligned(number_of_files, 1) };
    if !is_valid_guest_mut_ptr(font_files) {
        return S_OK;
    }
    if count < 1 {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    let state = Arc::new(FontFileState {
        bytes: Arc::clone(&f.bytes),
        ref_key: f.resolved_ref_key(),
        file_type: f.file_type,
        face_type: f.face_type,
        num_faces: f.num_faces,
    });
    if dwrite_trace_enabled() {
        eprintln!(
            "[dwrite] Face::GetFiles fam='{}' idx={} ref_key_len={} key_utf8='{}'",
            f.primary_family_name(),
            f.face_index,
            state.ref_key.len(),
            String::from_utf8_lossy(&state.ref_key)
                .chars()
                .filter(|c| !c.is_control())
                .take(80)
                .collect::<String>()
        );
    }
    let file_obj = alloc_dwrite_com(DWritePayload::FontFile(state));
    unsafe { ptr::write_unaligned(font_files, file_obj.cast()) };
    S_OK
}

unsafe fn dw_face_get_index_impl(this: *mut c_void) -> u32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return 0;
    };
    let DWritePayload::FontFace(ref f) = obj.payload else {
        return 0;
    };
    f.face_index
}

unsafe fn dw_face_get_simulations_impl(this: *mut c_void) -> u32 {
    if oblique_draw_faces()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains(&(this as usize))
    {
        0x0002 // DWRITE_FONT_SIMULATIONS_OBLIQUE
    } else {
        0
    }
}

unsafe fn dw_face_is_symbol_impl(this: *mut c_void) -> i32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return 0;
    };
    let DWritePayload::FontFace(ref f) = obj.payload else {
        return 0;
    };
    i32::from(f.is_symbol)
}

unsafe fn dw_face_get_metrics_impl(this: *mut c_void, out_metrics: *mut DwriteFontMetrics) {
    if !is_valid_guest_mut_ptr(out_metrics) {
        return;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return;
    };
    let DWritePayload::FontFace(ref f) = obj.payload else {
        return;
    };
    unsafe { ptr::write_unaligned(out_metrics, f.metrics) };
}

unsafe fn dw_face_get_glyph_count_impl(this: *mut c_void) -> u16 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return 0;
    };
    let DWritePayload::FontFace(ref f) = obj.payload else {
        return 0;
    };
    f.num_glyphs
}

unsafe fn dw_face_get_design_glyph_metrics_impl(
    this: *mut c_void,
    glyph_indices: *const u16,
    glyph_count: u32,
    glyph_metrics: *mut DwriteGlyphMetrics,
    _is_sideways: i32,
) -> i32 {
    if glyph_count == 0 {
        return S_OK;
    }
    if glyph_count > MAX_DWRITE_GLYPH_INDICES_BATCH {
        return E_INVALIDARG;
    }
    if !is_valid_slice_range(glyph_indices, glyph_count as usize)
        || !is_valid_mut_slice_range(glyph_metrics, glyph_count as usize)
    {
        return E_INVALIDARG;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFace(ref f) = obj.payload else {
        return E_INVALIDARG;
    };
    let v_adv = u32::from(f.metrics.ascent) + u32::from(f.metrics.descent);
    let v_orig_y = i32::from(f.metrics.ascent);
    for idx in 0..(glyph_count as usize) {
        let gid = unsafe { ptr::read_unaligned(glyph_indices.add(idx)) };
        let (adv, hmtx_lsb) = f.h_metric(gid);
        let (lsb, rsb, tsb, bsb) = match f.glyph_bbox(gid) {
            Some(Some([x_min, y_min, x_max, y_max])) => (
                i32::from(x_min),
                i32::from(adv) - i32::from(x_max),
                v_orig_y - i32::from(y_max),
                i32::from(y_min) - (v_orig_y - v_adv as i32),
            ),
            Some(None) => (0, i32::from(adv), 0, v_adv as i32),
            None => {
                let box_w = i32::from(f.bbox[2].saturating_sub(f.bbox[0])).max(0);
                let l = i32::from(hmtx_lsb);
                let r = i32::from(adv) - l - box_w;
                (l, r, 0, 0)
            }
        };
        let gm = DwriteGlyphMetrics {
            left_side_bearing: lsb,
            advance_width: u32::from(adv),
            right_side_bearing: rsb,
            top_side_bearing: tsb,
            advance_height: v_adv,
            bottom_side_bearing: bsb,
            vertical_origin_y: v_orig_y,
        };
        unsafe { ptr::write_unaligned(glyph_metrics.add(idx), gm) };
    }
    S_OK
}

unsafe fn dw_face_get_glyph_indices_impl(
    this: *mut c_void,
    code_points: *const u32,
    code_point_count: u32,
    glyph_indices: *mut u16,
) -> i32 {
    if code_point_count == 0 {
        return S_OK;
    }
    if code_point_count > MAX_DWRITE_GLYPH_INDICES_BATCH {
        return E_INVALIDARG;
    }
    if !is_valid_slice_range(code_points, code_point_count as usize)
        || !is_valid_mut_slice_range(glyph_indices, code_point_count as usize)
    {
        return E_INVALIDARG;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFace(ref f) = obj.payload else {
        return E_INVALIDARG;
    };
    for idx in 0..(code_point_count as usize) {
        let cp = unsafe { ptr::read_unaligned(code_points.add(idx)) };
        let gid = f.glyph_index(cp);
        unsafe { ptr::write_unaligned(glyph_indices.add(idx), gid) };
    }
    if dwrite_trace_enabled() && code_point_count > 0 {
        let mut sample = String::new();
        for idx in 0..(code_point_count as usize).min(6) {
            let cp = unsafe { ptr::read_unaligned(code_points.add(idx)) };
            let gid = unsafe { ptr::read_unaligned(glyph_indices.add(idx)) };
            let ch = char::from_u32(cp).unwrap_or('?');
            sample.push_str(&format!("{ch}(U+{cp:04X})->{gid} "));
        }
        eprintln!(
            "[dwrite] GetGlyphIndices fam='{}' w={} st={} n={} [{}]",
            f.primary_family_name(),
            f.weight,
            f.style,
            code_point_count,
            sample.trim_end()
        );
    }
    S_OK
}

unsafe fn dw_face_try_get_font_table_impl(
    this: *mut c_void,
    opentype_table_tag: u32,
    table_data: *mut *const c_void,
    table_size: *mut u32,
    table_context: *mut *mut c_void,
    exists: *mut i32,
) -> i32 {
    if !is_valid_guest_mut_ptr(table_data)
        || !is_valid_guest_mut_ptr(table_size)
        || !is_valid_guest_mut_ptr(table_context)
        || !is_valid_guest_mut_ptr(exists)
    {
        return E_POINTER;
    }
    unsafe {
        ptr::write_unaligned(table_data, ptr::null());
        ptr::write_unaligned(table_size, 0);
        ptr::write_unaligned(table_context, ptr::null_mut());
        ptr::write_unaligned(exists, 0);
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFace(ref f) = obj.payload else {
        return E_INVALIDARG;
    };
    let tag = opentype_table_tag.to_le_bytes();
    if dwrite_trace_enabled() {
        eprintln!(
            "[dwrite] TryGetFontTable fam='{}' w={} st={} tag='{}'",
            f.primary_family_name(),
            f.weight,
            f.style,
            String::from_utf8_lossy(&tag)
        );
    }
    if let Some(&(off, len)) = f.tables.get(&tag) {
        if let Some(slice) = off.checked_add(len).and_then(|end| f.bytes.get(off..end)) {
            let ctx = alloc_font_table_context(Arc::clone(&f.bytes));
            unsafe {
                ptr::write_unaligned(table_data, slice.as_ptr().cast());
                ptr::write_unaligned(table_size, len as u32);
                ptr::write_unaligned(table_context, ctx);
                ptr::write_unaligned(exists, 1);
            }
        }
    }
    S_OK
}

unsafe fn dw_face_release_font_table_impl(_this: *mut c_void, table_context: *mut c_void) {
    release_font_table_context(table_context);
}

#[allow(clippy::too_many_arguments)]
unsafe fn dw_face_get_glyph_run_outline_impl(
    this: *mut c_void,
    em_size: f32,
    glyph_indices: *const u16,
    glyph_advances: *const f32,
    glyph_offsets: *const DwriteGlyphOffset,
    glyph_count: u32,
    is_sideways: i32,
    is_right_to_left: i32,
    geometry_sink: *mut c_void,
) -> i32 {
    if !em_size.is_finite() || em_size < 0.0 || em_size > MAX_DWRITE_FONT_SIZE {
        return E_INVALIDARG;
    }
    if !is_valid_guest_mut_ptr(geometry_sink) {
        return E_POINTER;
    }
    if glyph_count as usize > DWRITE_MAX_ANALYSIS_GLYPHS {
        return E_INVALIDARG;
    }
    if glyph_count > 0 && !is_valid_slice_range(glyph_indices, glyph_count as usize) {
        return E_INVALIDARG;
    }
    let has_advances = glyph_count > 0 && !glyph_advances.is_null();
    if has_advances && !is_valid_slice_range(glyph_advances, glyph_count as usize) {
        return E_INVALIDARG;
    }
    let has_offsets = glyph_count > 0 && !glyph_offsets.is_null();
    if has_offsets && !is_valid_slice_range(glyph_offsets, glyph_count as usize) {
        return E_INVALIDARG;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFace(ref sfnt) = obj.payload else {
        return E_INVALIDARG;
    };
    let vtbl = unsafe { *geometry_sink.cast::<*const *const c_void>() };
    if !is_valid_slice_range(vtbl, 10) {
        return E_INVALIDARG;
    }

    #[cfg(target_arch = "x86_64")]
    type FnSetFillMode = unsafe extern "win64" fn(*mut c_void, u32);
    #[cfg(not(target_arch = "x86_64"))]
    type FnSetFillMode = unsafe extern "system" fn(*mut c_void, u32);
    #[cfg(target_arch = "x86_64")]
    type FnBeginFigure = unsafe extern "win64" fn(*mut c_void, DwritePoint2F, u32);
    #[cfg(not(target_arch = "x86_64"))]
    type FnBeginFigure = unsafe extern "system" fn(*mut c_void, DwritePoint2F, u32);
    #[cfg(target_arch = "x86_64")]
    type FnAddLines = unsafe extern "win64" fn(*mut c_void, *const DwritePoint2F, u32);
    #[cfg(not(target_arch = "x86_64"))]
    type FnAddLines = unsafe extern "system" fn(*mut c_void, *const DwritePoint2F, u32);
    #[cfg(target_arch = "x86_64")]
    type FnAddBeziers = unsafe extern "win64" fn(*mut c_void, *const DwriteBezierSegment, u32);
    #[cfg(not(target_arch = "x86_64"))]
    type FnAddBeziers = unsafe extern "system" fn(*mut c_void, *const DwriteBezierSegment, u32);
    #[cfg(target_arch = "x86_64")]
    type FnEndFigure = unsafe extern "win64" fn(*mut c_void, u32);
    #[cfg(not(target_arch = "x86_64"))]
    type FnEndFigure = unsafe extern "system" fn(*mut c_void, u32);
    #[cfg(target_arch = "x86_64")]
    type FnClose = unsafe extern "win64" fn(*mut c_void) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type FnClose = unsafe extern "system" fn(*mut c_void) -> i32;

    let set_fill_mode: FnSetFillMode = unsafe { std::mem::transmute_copy(&*vtbl.add(3)) };
    let begin_figure: FnBeginFigure = unsafe { std::mem::transmute_copy(&*vtbl.add(5)) };
    let add_lines: FnAddLines = unsafe { std::mem::transmute_copy(&*vtbl.add(6)) };
    let add_beziers: FnAddBeziers = unsafe { std::mem::transmute_copy(&*vtbl.add(7)) };
    let end_figure: FnEndFigure = unsafe { std::mem::transmute_copy(&*vtbl.add(8)) };
    let close_sink: FnClose = unsafe { std::mem::transmute_copy(&*vtbl.add(9)) };

    // TrueType outlines use non-zero winding fill mode (`D2D1_FILL_MODE_WINDING = 1`).
    unsafe { set_fill_mode(geometry_sink, 1) };

    let scale = em_size / f32::from(sfnt.units_per_em.max(1));
    let sideways = is_sideways != 0;
    let rtl = is_right_to_left != 0;
    let mut pen_x = 0.0f32;
    let mut line_batch: Vec<DwritePoint2F> = Vec::new();
    let mut bezier_batch: Vec<DwriteBezierSegment> = Vec::new();

    for i in 0..glyph_count as usize {
        let gid = unsafe { ptr::read_unaligned(glyph_indices.add(i)) };
        let adv = if has_advances {
            let v = unsafe { ptr::read_unaligned(glyph_advances.add(i)) };
            if v.is_finite() {
                v
            } else {
                0.0
            }
        } else {
            f32::from(sfnt.h_metric(gid).0) * scale
        };
        let off = if has_offsets {
            let o = unsafe { ptr::read_unaligned(glyph_offsets.add(i)) };
            DwriteGlyphOffset {
                advance_offset: if o.advance_offset.is_finite() {
                    o.advance_offset
                } else {
                    0.0
                },
                ascender_offset: if o.ascender_offset.is_finite() {
                    o.ascender_offset
                } else {
                    0.0
                },
            }
        } else {
            DwriteGlyphOffset::default()
        };
        if rtl {
            pen_x -= adv;
        }

        let xform = |p: glyph::GlyphPoint| -> DwritePoint2F {
            if !sideways {
                DwritePoint2F {
                    x: pen_x + off.advance_offset + p.x * scale,
                    y: -off.ascender_offset - p.y * scale,
                }
            } else {
                DwritePoint2F {
                    x: pen_x + off.ascender_offset + p.y * scale,
                    y: off.advance_offset + p.x * scale,
                }
            }
        };

        let outline = sfnt.glyph_outline(gid, None);
        for contour in &outline.contours {
            let start = xform(contour.start);
            unsafe { begin_figure(geometry_sink, start, 0) };
            let mut cur = start;
            line_batch.clear();
            bezier_batch.clear();

            for seg in &contour.segments {
                match *seg {
                    glyph::GlyphSegment::LineTo(p) => {
                        if !bezier_batch.is_empty() {
                            unsafe {
                                add_beziers(
                                    geometry_sink,
                                    bezier_batch.as_ptr(),
                                    bezier_batch.len() as u32,
                                )
                            };
                            bezier_batch.clear();
                        }
                        let np = xform(p);
                        line_batch.push(np);
                        cur = np;
                    }
                    glyph::GlyphSegment::QuadTo { ctrl, end } => {
                        if !line_batch.is_empty() {
                            unsafe {
                                add_lines(
                                    geometry_sink,
                                    line_batch.as_ptr(),
                                    line_batch.len() as u32,
                                )
                            };
                            line_batch.clear();
                        }
                        let c = xform(ctrl);
                        let e = xform(end);
                        // Exact degree elevation from quadratic Bezier (cur, c, e) to cubic Bezier.
                        let c1 = DwritePoint2F {
                            x: cur.x + (c.x - cur.x) * (2.0 / 3.0),
                            y: cur.y + (c.y - cur.y) * (2.0 / 3.0),
                        };
                        let c2 = DwritePoint2F {
                            x: e.x + (c.x - e.x) * (2.0 / 3.0),
                            y: e.y + (c.y - e.y) * (2.0 / 3.0),
                        };
                        bezier_batch.push(DwriteBezierSegment {
                            point1: c1,
                            point2: c2,
                            point3: e,
                        });
                        cur = e;
                    }
                }
            }

            if !line_batch.is_empty() {
                unsafe { add_lines(geometry_sink, line_batch.as_ptr(), line_batch.len() as u32) };
            }
            if !bezier_batch.is_empty() {
                unsafe {
                    add_beziers(
                        geometry_sink,
                        bezier_batch.as_ptr(),
                        bezier_batch.len() as u32,
                    )
                };
            }
            unsafe { end_figure(geometry_sink, 1) };
        }

        if !rtl {
            pen_x += adv;
        }
    }

    unsafe { close_sink(geometry_sink) }
}

unsafe fn dw_face_get_rec_rendering_mode_impl(
    this: *mut c_void,
    _em_size: f32,
    _pixels_per_dip: f32,
    _measuring_mode: u32,
    _params: *mut c_void,
    rendering_mode: *mut u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(rendering_mode) {
        return E_POINTER;
    }
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    unsafe { ptr::write_unaligned(rendering_mode, DWRITE_RENDERING_MODE_NATURAL) };
    S_OK
}

unsafe fn dw_face_get_gdi_metrics_impl(
    this: *mut c_void,
    _em_size: f32,
    _pixels_per_dip: f32,
    _transform: *const DwriteMatrix,
    out_metrics: *mut DwriteFontMetrics,
) -> i32 {
    if !is_valid_guest_mut_ptr(out_metrics) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFace(ref f) = obj.payload else {
        return E_INVALIDARG;
    };
    unsafe { ptr::write_unaligned(out_metrics, f.metrics) };
    S_OK
}

#[allow(clippy::too_many_arguments)]
unsafe fn dw_face_get_gdi_glyph_metrics_impl(
    this: *mut c_void,
    _em_size: f32,
    _pixels_per_dip: f32,
    _transform: *const DwriteMatrix,
    _use_gdi_natural: i32,
    glyph_indices: *const u16,
    glyph_count: u32,
    glyph_metrics: *mut DwriteGlyphMetrics,
    is_sideways: i32,
) -> i32 {
    unsafe {
        dw_face_get_design_glyph_metrics_impl(
            this,
            glyph_indices,
            glyph_count,
            glyph_metrics,
            is_sideways,
        )
    }
}

dwrite_com_fn!(dw_face_get_type(this: *mut c_void) -> u32 => dw_face_get_type_impl);
dwrite_com_fn!(dw_face_get_files(this: *mut c_void, nf: *mut u32, ff: *mut *mut c_void) -> i32 => dw_face_get_files_impl);
dwrite_com_fn!(dw_face_get_index(this: *mut c_void) -> u32 => dw_face_get_index_impl);
dwrite_com_fn!(dw_face_get_simulations(this: *mut c_void) -> u32 => dw_face_get_simulations_impl);
dwrite_com_fn!(dw_face_is_symbol(this: *mut c_void) -> i32 => dw_face_is_symbol_impl);
dwrite_com_fn!(dw_face_get_metrics(this: *mut c_void, m: *mut DwriteFontMetrics) => dw_face_get_metrics_impl);
dwrite_com_fn!(dw_face_get_glyph_count(this: *mut c_void) -> u16 => dw_face_get_glyph_count_impl);
dwrite_com_fn!(dw_face_get_design_glyph_metrics(this: *mut c_void, gi: *const u16, gc: u32, gm: *mut DwriteGlyphMetrics, sw: i32) -> i32 => dw_face_get_design_glyph_metrics_impl);
dwrite_com_fn!(dw_face_get_glyph_indices(this: *mut c_void, cp: *const u32, cpc: u32, gi: *mut u16) -> i32 => dw_face_get_glyph_indices_impl);
dwrite_com_fn!(dw_face_try_get_font_table(this: *mut c_void, tag: u32, td: *mut *const c_void, ts: *mut u32, tc: *mut *mut c_void, ex: *mut i32) -> i32 => dw_face_try_get_font_table_impl);
dwrite_com_fn!(dw_face_release_font_table(this: *mut c_void, tc: *mut c_void) => dw_face_release_font_table_impl);
dwrite_com_fn!(dw_face_get_glyph_run_outline(this: *mut c_void, es: f32, gi: *const u16, ga: *const f32, go: *const DwriteGlyphOffset, gc: u32, sw: i32, rtl: i32, gs: *mut c_void) -> i32 => dw_face_get_glyph_run_outline_impl);
dwrite_com_fn!(dw_face_get_rec_rendering_mode(this: *mut c_void, es: f32, ppd: f32, mm: u32, rp: *mut c_void, rm: *mut u32) -> i32 => dw_face_get_rec_rendering_mode_impl);
dwrite_com_fn!(dw_face_get_gdi_metrics(this: *mut c_void, es: f32, ppd: f32, tr: *const DwriteMatrix, m: *mut DwriteFontMetrics) -> i32 => dw_face_get_gdi_metrics_impl);
dwrite_com_fn!(dw_face_get_gdi_glyph_metrics(this: *mut c_void, es: f32, ppd: f32, tr: *const DwriteMatrix, gn: i32, gi: *const u16, gc: u32, gm: *mut DwriteGlyphMetrics, sw: i32) -> i32 => dw_face_get_gdi_glyph_metrics_impl);

// ---- `IDWriteFontFace1`, `IDWriteFontFace2`, `IDWriteFontFace3` ----

fn sfnt_font_metrics1(f: &SfntFont) -> DwriteFontMetrics1 {
    let mut sub_x = 0i16;
    let mut sub_y = 0i16;
    let mut sub_sx = 0i16;
    let mut sub_sy = 0i16;
    let mut sup_x = 0i16;
    let mut sup_y = 0i16;
    let mut sup_sx = 0i16;
    let mut sup_sy = 0i16;
    let mut has_typo = 0i32;
    if let Some(os2) = f.raw_table(b"OS/2") {
        if os2.len() >= 26 {
            let r = BeReader::new(os2);
            sub_sx = r.i16(10).unwrap_or(0);
            sub_sy = r.i16(12).unwrap_or(0);
            sub_x = r.i16(14).unwrap_or(0);
            sub_y = r.i16(16).unwrap_or(0);
            sup_sx = r.i16(18).unwrap_or(0);
            sup_sy = r.i16(20).unwrap_or(0);
            sup_x = r.i16(22).unwrap_or(0);
            sup_y = r.i16(24).unwrap_or(0);
        }
        if os2.len() >= 64 {
            let fs_sel = BeReader::new(os2).u16(62).unwrap_or(0);
            has_typo = i32::from((fs_sel & 0x0080) != 0);
        }
    }
    DwriteFontMetrics1 {
        design_units_per_em: f.metrics.design_units_per_em,
        ascent: f.metrics.ascent,
        descent: f.metrics.descent,
        line_gap: f.metrics.line_gap,
        cap_height: f.metrics.cap_height,
        x_height: f.metrics.x_height,
        underline_position: f.metrics.underline_position,
        underline_thickness: f.metrics.underline_thickness,
        strikethrough_position: f.metrics.strikethrough_position,
        strikethrough_thickness: f.metrics.strikethrough_thickness,
        glyph_box_left: f.bbox[0],
        glyph_box_top: f.bbox[3],
        glyph_box_right: f.bbox[2],
        glyph_box_bottom: f.bbox[1],
        subscript_position_x: sub_x,
        subscript_position_y: sub_y,
        subscript_size_x: sub_sx,
        subscript_size_y: sub_sy,
        superscript_position_x: sup_x,
        superscript_position_y: sup_y,
        superscript_size_x: sup_sx,
        superscript_size_y: sup_sy,
        has_typographic_metrics: has_typo,
    }
}

fn sfnt_postscript_names(f: &SfntFont) -> Vec<(String, String)> {
    let Some(name_bytes) = f.raw_table(b"name") else {
        return Vec::new();
    };
    if name_bytes.len() < 6 {
        return Vec::new();
    }
    let r = BeReader::new(name_bytes);
    let Ok(count) = r.u16(2) else {
        return Vec::new();
    };
    let Ok(storage_off) = r.u16(4) else {
        return Vec::new();
    };
    let count = count.min(DWRITE_MAX_NAME_RECORDS);
    let storage_off = usize::from(storage_off);
    let mut out = Vec::new();
    for i in 0..usize::from(count) {
        let Ok(rec) = r.slice(6 + i * 12, 12) else {
            break;
        };
        let name_id = u16::from_be_bytes([rec[6], rec[7]]);
        if name_id != 6 {
            continue;
        }
        let platform_id = u16::from_be_bytes([rec[0], rec[1]]);
        let encoding_id = u16::from_be_bytes([rec[2], rec[3]]);
        let language_id = u16::from_be_bytes([rec[4], rec[5]]);
        let length = usize::from(u16::from_be_bytes([rec[8], rec[9]]));
        let str_off = usize::from(u16::from_be_bytes([rec[10], rec[11]]));
        let Some(raw) = storage_off
            .checked_add(str_off)
            .and_then(|s| s.checked_add(length).map(|e| (s, e)))
            .and_then(|(s, e)| name_bytes.get(s..e))
        else {
            continue;
        };
        if let Some(text) = decode_name_bytes(platform_id, encoding_id, raw) {
            out.push((locale_tag_for(platform_id, language_id), text));
        }
    }
    out
}

unsafe fn dw_face1_get_metrics_impl(this: *mut c_void, out_metrics: *mut DwriteFontMetrics1) {
    if !is_valid_guest_mut_ptr(out_metrics) {
        return;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return;
    };
    let DWritePayload::FontFace(ref f) = obj.payload else {
        return;
    };
    unsafe { ptr::write_unaligned(out_metrics, sfnt_font_metrics1(f)) };
}

unsafe fn dw_face1_get_gdi_metrics_impl(
    this: *mut c_void,
    _em_size: f32,
    _pixels_per_dip: f32,
    _transform: *const DwriteMatrix,
    out_metrics: *mut DwriteFontMetrics1,
) -> i32 {
    if !is_valid_guest_mut_ptr(out_metrics) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFace(ref f) = obj.payload else {
        return E_INVALIDARG;
    };
    unsafe { ptr::write_unaligned(out_metrics, sfnt_font_metrics1(f)) };
    S_OK
}

unsafe fn dw_face1_get_caret_metrics_impl(this: *mut c_void, out_metrics: *mut DwriteCaretMetrics) {
    if !is_valid_guest_mut_ptr(out_metrics) {
        return;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return;
    };
    let DWritePayload::FontFace(ref f) = obj.payload else {
        return;
    };
    let mut cm = DwriteCaretMetrics {
        slope_rise: 1,
        slope_run: 0,
        offset: 0,
    };
    if let Some(hhea) = f.raw_table(b"hhea") {
        if hhea.len() >= 24 {
            let r = BeReader::new(hhea);
            cm.slope_rise = r.i16(18).unwrap_or(1);
            cm.slope_run = r.i16(20).unwrap_or(0);
            cm.offset = r.i16(22).unwrap_or(0);
        }
    }
    unsafe { ptr::write_unaligned(out_metrics, cm) };
}

unsafe fn dw_face1_get_unicode_ranges_impl(
    this: *mut c_void,
    max_range_count: u32,
    unicode_ranges: *mut DwriteUnicodeRange,
    actual_range_count: *mut u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(actual_range_count) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFace(ref f) = obj.payload else {
        return E_INVALIDARG;
    };
    let ranges = f
        .cmap
        .as_ref()
        .map(CmapMapping::unicode_ranges)
        .unwrap_or_default();
    unsafe { ptr::write_unaligned(actual_range_count, ranges.len() as u32) };
    if (max_range_count as usize) < ranges.len() {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    if !ranges.is_empty() && !is_valid_guest_mut_ptr(unicode_ranges) {
        return E_POINTER;
    }
    for (i, &r) in ranges.iter().enumerate() {
        unsafe { ptr::write_unaligned(unicode_ranges.add(i), r) };
    }
    S_OK
}

unsafe fn dw_face1_is_monospaced_impl(this: *mut c_void) -> i32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return 0;
    };
    let DWritePayload::FontFace(ref f) = obj.payload else {
        return 0;
    };
    i32::from(f.is_fixed_pitch)
}

unsafe fn dw_face1_get_design_glyph_advances_impl(
    this: *mut c_void,
    glyph_count: u32,
    glyph_indices: *const u16,
    glyph_advances: *mut i32,
    _is_sideways: i32,
) -> i32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFace(ref f) = obj.payload else {
        return E_INVALIDARG;
    };
    if glyph_count == 0 {
        return S_OK;
    }
    if !is_valid_guest_ptr(glyph_indices) || !is_valid_guest_mut_ptr(glyph_advances) {
        return E_POINTER;
    }
    for i in 0..glyph_count as usize {
        let gid = unsafe { ptr::read_unaligned(glyph_indices.add(i)) };
        let (adv, _) = f.h_metric(gid);
        unsafe { ptr::write_unaligned(glyph_advances.add(i), i32::from(adv)) };
    }
    S_OK
}

#[allow(clippy::too_many_arguments)]
unsafe fn dw_face1_get_gdi_glyph_advances_impl(
    this: *mut c_void,
    _em_size: f32,
    _pixels_per_dip: f32,
    _transform: *const DwriteMatrix,
    _use_gdi_natural: i32,
    is_sideways: i32,
    glyph_count: u32,
    glyph_indices: *const u16,
    glyph_advances: *mut i32,
) -> i32 {
    unsafe {
        dw_face1_get_design_glyph_advances_impl(
            this,
            glyph_count,
            glyph_indices,
            glyph_advances,
            is_sideways,
        )
    }
}

unsafe fn dw_face1_get_kerning_adjustments_impl(
    this: *mut c_void,
    glyph_count: u32,
    glyph_indices: *const u16,
    adjustments: *mut i32,
) -> i32 {
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    if glyph_count == 0 {
        return S_OK;
    }
    if !is_valid_guest_ptr(glyph_indices) || !is_valid_guest_mut_ptr(adjustments) {
        return E_POINTER;
    }
    for i in 0..glyph_count as usize {
        unsafe { ptr::write_unaligned(adjustments.add(i), 0) };
    }
    S_OK
}

unsafe fn dw_face1_has_kerning_pairs_impl(_this: *mut c_void) -> i32 {
    0
}

#[allow(clippy::too_many_arguments)]
unsafe fn dw_face1_get_rec_rendering_mode_impl(
    this: *mut c_void,
    _font_em_size: f32,
    _dpi_x: f32,
    _dpi_y: f32,
    _transform: *const DwriteMatrix,
    _is_sideways: i32,
    _outline_threshold: u32,
    _measuring_mode: u32,
    rendering_mode: *mut u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(rendering_mode) {
        return E_POINTER;
    }
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    unsafe { ptr::write_unaligned(rendering_mode, DWRITE_RENDERING_MODE_NATURAL) };
    S_OK
}

unsafe fn dw_face1_get_vertical_glyph_variants_impl(
    this: *mut c_void,
    glyph_count: u32,
    nominal_glyph_indices: *const u16,
    vertical_glyph_indices: *mut u16,
) -> i32 {
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    if glyph_count == 0 {
        return S_OK;
    }
    if !is_valid_guest_ptr(nominal_glyph_indices) || !is_valid_guest_mut_ptr(vertical_glyph_indices)
    {
        return E_POINTER;
    }
    for i in 0..glyph_count as usize {
        let g = unsafe { ptr::read_unaligned(nominal_glyph_indices.add(i)) };
        unsafe { ptr::write_unaligned(vertical_glyph_indices.add(i), g) };
    }
    S_OK
}

unsafe fn dw_face1_has_vertical_glyph_variants_impl(_this: *mut c_void) -> i32 {
    0
}

unsafe fn dw_face2_is_color_font_impl(_this: *mut c_void) -> i32 {
    0
}
unsafe fn dw_face2_get_color_palette_count_impl(_this: *mut c_void) -> u32 {
    0
}
unsafe fn dw_face2_get_palette_entry_count_impl(_this: *mut c_void) -> u32 {
    0
}
unsafe fn dw_face2_get_palette_entries_impl(
    this: *mut c_void,
    _palette_index: u32,
    _first_entry: u32,
    entry_count: u32,
    entries: *mut DwriteColorF,
) -> i32 {
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    if entry_count == 0 {
        return S_OK;
    }
    if !is_valid_guest_mut_ptr(entries) {
        return E_POINTER;
    }
    DWRITE_E_NOCOLOR
}

#[allow(clippy::too_many_arguments)]
unsafe fn dw_face2_get_rec_rendering_mode_impl(
    this: *mut c_void,
    _font_em_size: f32,
    _dpi_x: f32,
    _dpi_y: f32,
    _transform: *const DwriteMatrix,
    _is_sideways: i32,
    _outline_threshold: u32,
    _measuring_mode: u32,
    _rendering_params: *mut c_void,
    rendering_mode: *mut u32,
    grid_fit_mode: *mut u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(rendering_mode) || !is_valid_guest_mut_ptr(grid_fit_mode) {
        return E_POINTER;
    }
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    unsafe {
        ptr::write_unaligned(rendering_mode, DWRITE_RENDERING_MODE_NATURAL);
        ptr::write_unaligned(grid_fit_mode, 0);
    }
    S_OK
}

unsafe fn dw_face3_get_font_face_ref_impl(this: *mut c_void, pp_ref: *mut *mut c_void) -> i32 {
    if !is_valid_guest_mut_ptr(pp_ref) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_ref, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFace(ref sfnt) = obj.payload else {
        return E_INVALIDARG;
    };
    let fs = Arc::new(FontFileState {
        bytes: Arc::clone(&sfnt.bytes),
        ref_key: sfnt.resolved_ref_key(),
        file_type: sfnt.file_type,
        face_type: sfnt.face_type,
        num_faces: sfnt.num_faces,
    });
    let fse = FontSetEntry::from_sfnt_with_file(Arc::clone(sfnt), sfnt.face_index, 0, fs);
    let ref_obj = alloc_dwrite_com(DWritePayload::FontFaceReference(fse));
    unsafe { ptr::write_unaligned(pp_ref, ref_obj.cast()) };
    S_OK
}

unsafe fn dw_face3_get_panose_impl(this: *mut c_void, out_panose: *mut DwritePanose) {
    if !is_valid_guest_mut_ptr(out_panose) {
        return;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return;
    };
    let DWritePayload::FontFace(ref f) = obj.payload else {
        return;
    };
    let mut panose = DwritePanose::default();
    if let Some(os2) = f.raw_table(b"OS/2") {
        if os2.len() >= 42 {
            panose.values.copy_from_slice(&os2[32..42]);
        }
    }
    unsafe { ptr::write_unaligned(out_panose, panose) };
}

unsafe fn dw_face3_get_weight_impl(this: *mut c_void) -> u32 {
    unsafe { valid_dwrite_obj(this) }
        .and_then(|o| match &o.payload {
            DWritePayload::FontFace(f) => Some(f.weight),
            _ => None,
        })
        .unwrap_or(DWRITE_FONT_WEIGHT_NORMAL)
}

unsafe fn dw_face3_get_stretch_impl(this: *mut c_void) -> u32 {
    unsafe { valid_dwrite_obj(this) }
        .and_then(|o| match &o.payload {
            DWritePayload::FontFace(f) => Some(f.stretch),
            _ => None,
        })
        .unwrap_or(DWRITE_FONT_STRETCH_NORMAL)
}

unsafe fn dw_face3_get_style_impl(this: *mut c_void) -> u32 {
    unsafe { valid_dwrite_obj(this) }
        .and_then(|o| match &o.payload {
            DWritePayload::FontFace(f) => Some(f.style),
            _ => None,
        })
        .unwrap_or(DWRITE_FONT_STYLE_NORMAL)
}

unsafe fn dw_face3_get_family_names_impl(this: *mut c_void, pp_names: *mut *mut c_void) -> i32 {
    if !is_valid_guest_mut_ptr(pp_names) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_names, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFace(ref f) = obj.payload else {
        return E_INVALIDARG;
    };
    let names = if f.family_names.is_empty() {
        vec![("en-us".to_owned(), "AnotherLayer Sans".to_owned())]
    } else {
        f.family_names.clone()
    };
    let n_obj = alloc_dwrite_com(DWritePayload::LocalizedStrings(names));
    unsafe { ptr::write_unaligned(pp_names, n_obj.cast()) };
    S_OK
}

unsafe fn dw_face3_get_face_names_impl(this: *mut c_void, pp_names: *mut *mut c_void) -> i32 {
    if !is_valid_guest_mut_ptr(pp_names) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_names, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFace(ref f) = obj.payload else {
        return E_INVALIDARG;
    };
    let names = if f.face_names.is_empty() {
        vec![("en-us".to_owned(), "Regular".to_owned())]
    } else {
        f.face_names.clone()
    };
    let n_obj = alloc_dwrite_com(DWritePayload::LocalizedStrings(names));
    unsafe { ptr::write_unaligned(pp_names, n_obj.cast()) };
    S_OK
}

unsafe fn dw_face3_get_info_strings_impl(
    this: *mut c_void,
    info_id: u32,
    pp_strings: *mut *mut c_void,
    exists: *mut i32,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_strings) || !is_valid_guest_mut_ptr(exists) {
        return E_POINTER;
    }
    unsafe {
        ptr::write_unaligned(pp_strings, ptr::null_mut());
        ptr::write_unaligned(exists, 0);
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::FontFace(ref f) = obj.payload else {
        return E_INVALIDARG;
    };
    let parsed_names = f.raw_table(b"name").map(parse_name_table_full);
    let strings: Vec<(String, String)> = match info_id {
        11 => parsed_names
            .map(|p| p.win32_family_names)
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| f.family_names.clone()),
        12 => parsed_names
            .map(|p| p.win32_subfamily_names)
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| f.face_names.clone()),
        13 => f.family_names.clone(),
        14 => f.face_names.clone(),
        16 => f.full_names.clone(),
        17 => sfnt_postscript_names(f),
        _ => Vec::new(),
    };
    if !strings.is_empty() {
        let s_obj = alloc_dwrite_com(DWritePayload::LocalizedStrings(strings));
        unsafe {
            ptr::write_unaligned(pp_strings, s_obj.cast());
            ptr::write_unaligned(exists, 1);
        }
    }
    S_OK
}

unsafe fn dw_face3_has_character_impl(this: *mut c_void, unicode_value: u32) -> i32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return 0;
    };
    let DWritePayload::FontFace(ref f) = obj.payload else {
        return 0;
    };
    i32::from(f.glyph_index(unicode_value) != 0)
}

unsafe fn dw_face3_is_local_char_impl(_this: *mut c_void, _unicode_value: u32) -> i32 {
    1
}

unsafe fn dw_face3_is_local_glyph_impl(_this: *mut c_void, _glyph_id: u16) -> i32 {
    1
}

unsafe fn dw_face3_are_chars_local_impl(
    this: *mut c_void,
    _characters: *const u16,
    _character_count: u32,
    _enqueue_if_not_local: i32,
    is_local: *mut i32,
) -> i32 {
    if !is_valid_guest_mut_ptr(is_local) {
        return E_POINTER;
    }
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    unsafe { ptr::write_unaligned(is_local, 1) };
    S_OK
}

unsafe fn dw_face3_are_glyphs_local_impl(
    this: *mut c_void,
    _glyph_indices: *const u16,
    _glyph_count: u32,
    _enqueue_if_not_local: i32,
    is_local: *mut i32,
) -> i32 {
    if !is_valid_guest_mut_ptr(is_local) {
        return E_POINTER;
    }
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    unsafe { ptr::write_unaligned(is_local, 1) };
    S_OK
}

dwrite_com_fn!(dw_face1_get_metrics(this: *mut c_void, m: *mut DwriteFontMetrics1) => dw_face1_get_metrics_impl);
dwrite_com_fn!(dw_face1_get_gdi_metrics(this: *mut c_void, es: f32, ppd: f32, tr: *const DwriteMatrix, m: *mut DwriteFontMetrics1) -> i32 => dw_face1_get_gdi_metrics_impl);
dwrite_com_fn!(dw_face1_get_caret_metrics(this: *mut c_void, cm: *mut DwriteCaretMetrics) => dw_face1_get_caret_metrics_impl);
dwrite_com_fn!(dw_face1_get_unicode_ranges(this: *mut c_void, max: u32, ur: *mut DwriteUnicodeRange, act: *mut u32) -> i32 => dw_face1_get_unicode_ranges_impl);
dwrite_com_fn!(dw_face1_is_monospaced(this: *mut c_void) -> i32 => dw_face1_is_monospaced_impl);
dwrite_com_fn!(dw_face1_get_design_glyph_advances(this: *mut c_void, gc: u32, gi: *const u16, ga: *mut i32, sw: i32) -> i32 => dw_face1_get_design_glyph_advances_impl);
dwrite_com_fn!(dw_face1_get_gdi_glyph_advances(this: *mut c_void, es: f32, ppd: f32, tr: *const DwriteMatrix, gn: i32, sw: i32, gc: u32, gi: *const u16, ga: *mut i32) -> i32 => dw_face1_get_gdi_glyph_advances_impl);
dwrite_com_fn!(dw_face1_get_kerning_adjustments(this: *mut c_void, gc: u32, gi: *const u16, adj: *mut i32) -> i32 => dw_face1_get_kerning_adjustments_impl);
dwrite_com_fn!(dw_face1_has_kerning_pairs(this: *mut c_void) -> i32 => dw_face1_has_kerning_pairs_impl);
dwrite_com_fn!(dw_face1_get_rec_rendering_mode(this: *mut c_void, es: f32, dx: f32, dy: f32, tr: *const DwriteMatrix, sw: i32, ot: u32, mm: u32, rm: *mut u32) -> i32 => dw_face1_get_rec_rendering_mode_impl);
dwrite_com_fn!(dw_face1_get_vertical_glyph_variants(this: *mut c_void, gc: u32, ng: *const u16, vg: *mut u16) -> i32 => dw_face1_get_vertical_glyph_variants_impl);
dwrite_com_fn!(dw_face1_has_vertical_glyph_variants(this: *mut c_void) -> i32 => dw_face1_has_vertical_glyph_variants_impl);
dwrite_com_fn!(dw_face2_is_color_font(this: *mut c_void) -> i32 => dw_face2_is_color_font_impl);
dwrite_com_fn!(dw_face2_get_color_palette_count(this: *mut c_void) -> u32 => dw_face2_get_color_palette_count_impl);
dwrite_com_fn!(dw_face2_get_palette_entry_count(this: *mut c_void) -> u32 => dw_face2_get_palette_entry_count_impl);
dwrite_com_fn!(dw_face2_get_palette_entries(this: *mut c_void, pi: u32, fi: u32, ec: u32, out: *mut DwriteColorF) -> i32 => dw_face2_get_palette_entries_impl);
dwrite_com_fn!(dw_face2_get_rec_rendering_mode(this: *mut c_void, es: f32, dx: f32, dy: f32, tr: *const DwriteMatrix, sw: i32, ot: u32, mm: u32, rp: *mut c_void, rm: *mut u32, gf: *mut u32) -> i32 => dw_face2_get_rec_rendering_mode_impl);
dwrite_com_fn!(dw_face3_get_font_face_ref(this: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_face3_get_font_face_ref_impl);
dwrite_com_fn!(dw_face3_get_panose(this: *mut c_void, p: *mut DwritePanose) => dw_face3_get_panose_impl);
dwrite_com_fn!(dw_face3_get_weight(this: *mut c_void) -> u32 => dw_face3_get_weight_impl);
dwrite_com_fn!(dw_face3_get_stretch(this: *mut c_void) -> u32 => dw_face3_get_stretch_impl);
dwrite_com_fn!(dw_face3_get_style(this: *mut c_void) -> u32 => dw_face3_get_style_impl);
dwrite_com_fn!(dw_face3_get_family_names(this: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_face3_get_family_names_impl);
dwrite_com_fn!(dw_face3_get_face_names(this: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_face3_get_face_names_impl);
dwrite_com_fn!(dw_face3_get_info_strings(this: *mut c_void, id: u32, pp: *mut *mut c_void, ex: *mut i32) -> i32 => dw_face3_get_info_strings_impl);
dwrite_com_fn!(dw_face3_has_character(this: *mut c_void, cp: u32) -> i32 => dw_face3_has_character_impl);
dwrite_com_fn!(dw_face3_is_local_char(this: *mut c_void, cp: u32) -> i32 => dw_face3_is_local_char_impl);
dwrite_com_fn!(dw_face3_is_local_glyph(this: *mut c_void, g: u16) -> i32 => dw_face3_is_local_glyph_impl);
dwrite_com_fn!(dw_face3_are_chars_local(this: *mut c_void, c: *const u16, n: u32, enq: i32, out: *mut i32) -> i32 => dw_face3_are_chars_local_impl);
dwrite_com_fn!(dw_face3_are_glyphs_local(this: *mut c_void, g: *const u16, n: u32, enq: i32, out: *mut i32) -> i32 => dw_face3_are_glyphs_local_impl);

// ---- `IDWriteRenderingParams`, `IDWriteTypography`, `IDWriteInlineObject` ----

unsafe fn dw_rp_get_gamma_impl(this: *mut c_void) -> f32 {
    unsafe { valid_dwrite_obj(this) }
        .and_then(|o| match &o.payload {
            DWritePayload::RenderingParams(p) => Some(p.gamma),
            _ => None,
        })
        .unwrap_or(1.8)
}
unsafe fn dw_rp_get_contrast_impl(this: *mut c_void) -> f32 {
    unsafe { valid_dwrite_obj(this) }
        .and_then(|o| match &o.payload {
            DWritePayload::RenderingParams(p) => Some(p.enhanced_contrast),
            _ => None,
        })
        .unwrap_or(0.5)
}
unsafe fn dw_rp_get_cleartype_impl(this: *mut c_void) -> f32 {
    unsafe { valid_dwrite_obj(this) }
        .and_then(|o| match &o.payload {
            DWritePayload::RenderingParams(p) => Some(p.cleartype_level),
            _ => None,
        })
        .unwrap_or(1.0)
}
unsafe fn dw_rp_get_geom_impl(this: *mut c_void) -> u32 {
    unsafe { valid_dwrite_obj(this) }
        .and_then(|o| match &o.payload {
            DWritePayload::RenderingParams(p) => Some(p.pixel_geometry),
            _ => None,
        })
        .unwrap_or(DWRITE_PIXEL_GEOMETRY_RGB)
}
unsafe fn dw_rp_get_mode_impl(this: *mut c_void) -> u32 {
    unsafe { valid_dwrite_obj(this) }
        .and_then(|o| match &o.payload {
            DWritePayload::RenderingParams(p) => Some(p.rendering_mode),
            _ => None,
        })
        .unwrap_or(DWRITE_RENDERING_MODE_DEFAULT)
}
unsafe fn dw_rp_get_grayscale_contrast_impl(this: *mut c_void) -> f32 {
    unsafe { valid_dwrite_obj(this) }
        .and_then(|o| match &o.payload {
            DWritePayload::RenderingParams(p) => Some(p.grayscale_enhanced_contrast),
            _ => None,
        })
        .unwrap_or(0.5)
}
unsafe fn dw_rp_get_grid_fit_mode_impl(this: *mut c_void) -> u32 {
    unsafe { valid_dwrite_obj(this) }
        .and_then(|o| match &o.payload {
            DWritePayload::RenderingParams(p) => Some(p.grid_fit_mode),
            _ => None,
        })
        .unwrap_or(0)
}
unsafe fn dw_rp_get_mode1_impl(this: *mut c_void) -> u32 {
    unsafe { valid_dwrite_obj(this) }
        .and_then(|o| match &o.payload {
            DWritePayload::RenderingParams(p) => Some(p.rendering_mode1),
            _ => None,
        })
        .unwrap_or(DWRITE_RENDERING_MODE_DEFAULT)
}

dwrite_com_fn!(dw_rp_get_gamma(this: *mut c_void) -> f32 => dw_rp_get_gamma_impl);
dwrite_com_fn!(dw_rp_get_contrast(this: *mut c_void) -> f32 => dw_rp_get_contrast_impl);
dwrite_com_fn!(dw_rp_get_cleartype(this: *mut c_void) -> f32 => dw_rp_get_cleartype_impl);
dwrite_com_fn!(dw_rp_get_geom(this: *mut c_void) -> u32 => dw_rp_get_geom_impl);
dwrite_com_fn!(dw_rp_get_mode(this: *mut c_void) -> u32 => dw_rp_get_mode_impl);
dwrite_com_fn!(dw_rp_get_grayscale_contrast(this: *mut c_void) -> f32 => dw_rp_get_grayscale_contrast_impl);
dwrite_com_fn!(dw_rp_get_grid_fit_mode(this: *mut c_void) -> u32 => dw_rp_get_grid_fit_mode_impl);
dwrite_com_fn!(dw_rp_get_mode1(this: *mut c_void) -> u32 => dw_rp_get_mode1_impl);

unsafe fn dw_typo_add_feature_impl(this: *mut c_void, feature: DwriteFontFeature) -> i32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::Typography(ref feats) = obj.payload else {
        return E_INVALIDARG;
    };
    feats
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(feature);
    S_OK
}
unsafe fn dw_typo_get_count_impl(this: *mut c_void) -> u32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return 0;
    };
    let DWritePayload::Typography(ref feats) = obj.payload else {
        return 0;
    };
    feats
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .len() as u32
}
unsafe fn dw_typo_get_feature_impl(
    this: *mut c_void,
    index: u32,
    out: *mut DwriteFontFeature,
) -> i32 {
    if !is_valid_guest_mut_ptr(out) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::Typography(ref feats) = obj.payload else {
        return E_INVALIDARG;
    };
    let g = feats
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(&f) = g.get(index as usize) else {
        return E_INVALIDARG;
    };
    unsafe { ptr::write_unaligned(out, f) };
    S_OK
}

dwrite_com_fn!(dw_typo_add_feature(this: *mut c_void, f: DwriteFontFeature) -> i32 => dw_typo_add_feature_impl);
dwrite_com_fn!(dw_typo_get_count(this: *mut c_void) -> u32 => dw_typo_get_count_impl);
dwrite_com_fn!(dw_typo_get_feature(this: *mut c_void, idx: u32, out: *mut DwriteFontFeature) -> i32 => dw_typo_get_feature_impl);

#[allow(clippy::too_many_arguments)]
unsafe fn dw_io_draw_impl(
    this: *mut c_void,
    ctx: *mut c_void,
    renderer: *mut c_void,
    x: f32,
    y: f32,
    sideways: i32,
    _rtl: i32,
    effect: *mut c_void,
) -> i32 {
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::InlineObject(metrics, Some(ref info)) = obj.payload else {
        return S_OK;
    };
    if !is_valid_guest_mut_ptr(renderer) {
        return E_INVALIDARG;
    }
    let r_vtbl = unsafe { *renderer.cast::<*const *const c_void>() };
    if !is_valid_guest_ptr(r_vtbl) {
        return E_INVALIDARG;
    }
    #[cfg(target_arch = "x86_64")]
    type FnDrawGlyphRun = unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        f32,
        f32,
        u32,
        *const DwriteGlyphRun,
        *const DwriteGlyphRunDescription,
        *mut c_void,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type FnDrawGlyphRun = unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        f32,
        f32,
        u32,
        *const DwriteGlyphRun,
        *const DwriteGlyphRunDescription,
        *mut c_void,
    ) -> i32;
    let draw_glyph_run: FnDrawGlyphRun = unsafe { std::mem::transmute_copy(&*r_vtbl.add(6)) };
    let indices = vec![info.glyph_id; info.glyph_count];
    let advances = vec![info.advance; info.glyph_count];
    let offsets = vec![DwriteGlyphOffset::default(); info.glyph_count];
    let face_obj = alloc_dwrite_com(DWritePayload::FontFace(Arc::clone(&info.font)));
    let run = DwriteGlyphRun {
        font_face: face_obj.cast(),
        font_em_size: info.font_size,
        glyph_count: indices.len() as u32,
        glyph_indices: indices.as_ptr(),
        glyph_advances: advances.as_ptr(),
        glyph_offsets: offsets.as_ptr(),
        is_sideways: sideways,
        bidi_level: 0,
    };
    let hr = unsafe {
        draw_glyph_run(
            renderer,
            ctx,
            x,
            y + metrics.baseline,
            0,
            &run,
            ptr::null(),
            effect,
        )
    };
    unsafe { dw_release_impl(face_obj.cast()) };
    hr
}
unsafe fn dw_io_get_metrics_impl(this: *mut c_void, out: *mut DwriteInlineObjectMetrics) -> i32 {
    if !is_valid_guest_mut_ptr(out) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_dwrite_obj(this) }) else {
        return E_INVALIDARG;
    };
    let DWritePayload::InlineObject(m, _) = obj.payload else {
        return E_INVALIDARG;
    };
    unsafe { ptr::write_unaligned(out, m) };
    S_OK
}
unsafe fn dw_io_get_overhang_impl(this: *mut c_void, out: *mut DwriteOverhangMetrics) -> i32 {
    if !is_valid_guest_mut_ptr(out) {
        return E_POINTER;
    }
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    unsafe { ptr::write_unaligned(out, DwriteOverhangMetrics::default()) };
    S_OK
}
unsafe fn dw_io_get_break_cond_impl(this: *mut c_void, before: *mut u32, after: *mut u32) -> i32 {
    if !is_valid_guest_mut_ptr(before) || !is_valid_guest_mut_ptr(after) {
        return E_POINTER;
    }
    if unsafe { valid_dwrite_obj(this) }.is_none() {
        return E_INVALIDARG;
    }
    unsafe {
        ptr::write_unaligned(before, 0);
        ptr::write_unaligned(after, 0);
    }
    S_OK
}

dwrite_com_fn!(dw_io_draw(this: *mut c_void, c: *mut c_void, r: *mut c_void, x: f32, y: f32, sw: i32, rtl: i32, ef: *mut c_void) -> i32 => dw_io_draw_impl);
dwrite_com_fn!(dw_io_get_metrics(this: *mut c_void, out: *mut DwriteInlineObjectMetrics) -> i32 => dw_io_get_metrics_impl);
dwrite_com_fn!(dw_io_get_overhang(this: *mut c_void, out: *mut DwriteOverhangMetrics) -> i32 => dw_io_get_overhang_impl);
dwrite_com_fn!(dw_io_get_break_cond(this: *mut c_void, b: *mut u32, a: *mut u32) -> i32 => dw_io_get_break_cond_impl);

// ---- `IDWriteTextFormat` (shared with `IDWriteTextLayout` slots 3..=27) ----

fn with_format_mut<R>(this: *mut c_void, f: impl FnOnce(&mut TextFormatState) -> R) -> Option<R> {
    let obj = unsafe { valid_dwrite_obj(this) }?;
    match &obj.payload {
        DWritePayload::TextFormat(tf) => {
            let mut g = tf.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            Some(f(&mut g))
        }
        DWritePayload::TextLayout(tl) => {
            let mut g = tl.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let res = f(&mut g.format);
            g.invalidate();
            Some(res)
        }
        _ => None,
    }
}

fn with_format_ref<R>(this: *mut c_void, f: impl FnOnce(&TextFormatState) -> R) -> Option<R> {
    let obj = unsafe { valid_dwrite_obj(this) }?;
    match &obj.payload {
        DWritePayload::TextFormat(tf) => {
            let g = tf.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            Some(f(&g))
        }
        DWritePayload::TextLayout(tl) => {
            let g = tl.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            Some(f(&g.format))
        }
        _ => None,
    }
}

unsafe fn dw_tf_set_text_align_impl(this: *mut c_void, val: u32) -> i32 {
    if val > DWRITE_TEXT_ALIGNMENT_JUSTIFIED {
        return E_INVALIDARG;
    }
    with_format_mut(this, |tf| tf.text_alignment = val).map_or(E_INVALIDARG, |_| S_OK)
}
unsafe fn dw_tf_set_para_align_impl(this: *mut c_void, val: u32) -> i32 {
    if val > DWRITE_PARAGRAPH_ALIGNMENT_CENTER {
        return E_INVALIDARG;
    }
    with_format_mut(this, |tf| tf.paragraph_alignment = val).map_or(E_INVALIDARG, |_| S_OK)
}
unsafe fn dw_tf_set_word_wrap_impl(this: *mut c_void, val: u32) -> i32 {
    if val > DWRITE_WORD_WRAPPING_CHARACTER {
        return E_INVALIDARG;
    }
    with_format_mut(this, |tf| tf.word_wrapping = val).map_or(E_INVALIDARG, |_| S_OK)
}
unsafe fn dw_tf_set_reading_dir_impl(this: *mut c_void, val: u32) -> i32 {
    if val > 3 {
        return E_INVALIDARG;
    }
    with_format_mut(this, |tf| tf.reading_direction = val).map_or(E_INVALIDARG, |_| S_OK)
}
unsafe fn dw_tf_set_flow_dir_impl(this: *mut c_void, val: u32) -> i32 {
    if val > 3 {
        return E_INVALIDARG;
    }
    with_format_mut(this, |tf| tf.flow_direction = val).map_or(E_INVALIDARG, |_| S_OK)
}
unsafe fn dw_tf_set_tab_stop_impl(this: *mut c_void, val: f32) -> i32 {
    if !val.is_finite() || val < 0.0 {
        return E_INVALIDARG;
    }
    with_format_mut(this, |tf| tf.incremental_tab_stop = val).map_or(E_INVALIDARG, |_| S_OK)
}
unsafe fn dw_tf_set_trimming_impl(
    this: *mut c_void,
    opts: *const DwriteTrimming,
    sign: *mut c_void,
) -> i32 {
    if !is_valid_guest_ptr(opts) {
        return E_INVALIDARG;
    }
    let trim = unsafe { ptr::read_unaligned(opts) };
    if trim.granularity > DWRITE_TRIMMING_GRANULARITY_WORD {
        return E_INVALIDARG;
    }
    let (new_sign, new_metrics) = if sign.is_null() {
        (None, None)
    } else {
        let Some(metrics) = (unsafe { query_inline_object_metrics(sign) }) else {
            return E_INVALIDARG;
        };
        let Some(s) = (unsafe { ComRefPtr::from_raw_addref(sign) }) else {
            return E_INVALIDARG;
        };
        (Some(s), Some(metrics))
    };
    let mut old_sign: Option<ComRefPtr> = None;
    let res = with_format_mut(this, |tf| {
        tf.trimming = trim;
        old_sign = std::mem::replace(&mut tf.trimming_sign, new_sign);
        tf.trimming_sign_metrics = new_metrics;
    });
    // Drop previous trimming sign outside the mutex to prevent re-entrant deadlocks.
    drop(old_sign);
    res.map_or(E_INVALIDARG, |_| S_OK)
}
unsafe fn dw_tf_set_line_spacing_impl(
    this: *mut c_void,
    method: u32,
    line_spacing: f32,
    baseline: f32,
) -> i32 {
    if method > 2
        || !line_spacing.is_finite()
        || !baseline.is_finite()
        || line_spacing < 0.0
        || line_spacing > MAX_DWRITE_FONT_SIZE
        || baseline.abs() > MAX_DWRITE_FONT_SIZE
    {
        return E_INVALIDARG;
    }
    with_format_mut(this, |tf| {
        tf.line_spacing_method = method;
        tf.line_spacing = line_spacing;
        tf.baseline = baseline;
    })
    .map_or(E_INVALIDARG, |_| S_OK)
}

unsafe fn dw_tf_get_text_align_impl(this: *mut c_void) -> u32 {
    with_format_ref(this, |tf| tf.text_alignment).unwrap_or(0)
}
unsafe fn dw_tf_get_para_align_impl(this: *mut c_void) -> u32 {
    with_format_ref(this, |tf| tf.paragraph_alignment).unwrap_or(0)
}
unsafe fn dw_tf_get_word_wrap_impl(this: *mut c_void) -> u32 {
    with_format_ref(this, |tf| tf.word_wrapping).unwrap_or(0)
}
unsafe fn dw_tf_get_reading_dir_impl(this: *mut c_void) -> u32 {
    with_format_ref(this, |tf| tf.reading_direction).unwrap_or(0)
}
unsafe fn dw_tf_get_flow_dir_impl(this: *mut c_void) -> u32 {
    with_format_ref(this, |tf| tf.flow_direction).unwrap_or(0)
}
unsafe fn dw_tf_get_tab_stop_impl(this: *mut c_void) -> f32 {
    with_format_ref(this, |tf| tf.incremental_tab_stop).unwrap_or(0.0)
}
unsafe fn dw_tf_get_trimming_impl(
    this: *mut c_void,
    opts: *mut DwriteTrimming,
    sign: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(opts) {
        return E_POINTER;
    }
    let Some((trim, sign_clone)) =
        with_format_ref(this, |tf| (tf.trimming, tf.trimming_sign.clone()))
    else {
        return E_INVALIDARG;
    };
    unsafe { ptr::write_unaligned(opts, trim) };
    if is_valid_guest_mut_ptr(sign) {
        let out_ptr = if let Some(s) = sign_clone {
            let raw = s.as_ptr();
            // Intentionally transfer the AddRef'd reference to the caller.
            std::mem::forget(s);
            raw
        } else {
            ptr::null_mut()
        };
        unsafe { ptr::write_unaligned(sign, out_ptr) };
    }
    S_OK
}
unsafe fn dw_tf_get_line_spacing_impl(
    this: *mut c_void,
    method: *mut u32,
    line_spacing: *mut f32,
    baseline: *mut f32,
) -> i32 {
    if !is_valid_guest_mut_ptr(method)
        || !is_valid_guest_mut_ptr(line_spacing)
        || !is_valid_guest_mut_ptr(baseline)
    {
        return E_POINTER;
    }
    let Some((m, ls, bl)) = with_format_ref(this, |tf| {
        (tf.line_spacing_method, tf.line_spacing, tf.baseline)
    }) else {
        return E_INVALIDARG;
    };
    unsafe {
        ptr::write_unaligned(method, m);
        ptr::write_unaligned(line_spacing, ls);
        ptr::write_unaligned(baseline, bl);
    }
    S_OK
}
unsafe fn dw_tf_get_font_collection_impl(this: *mut c_void, pp_coll: *mut *mut c_void) -> i32 {
    if !is_valid_guest_mut_ptr(pp_coll) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_coll, ptr::null_mut()) };
    let Some(coll) = with_format_ref(this, |tf| Arc::clone(&tf.font_collection)) else {
        return E_INVALIDARG;
    };
    let obj = alloc_dwrite_com(DWritePayload::FontCollection(coll));
    unsafe { ptr::write_unaligned(pp_coll, obj.cast()) };
    S_OK
}
unsafe fn dw_tf_get_family_len_impl(this: *mut c_void) -> u32 {
    with_format_ref(this, |tf| tf.font_family.encode_utf16().count() as u32).unwrap_or(0)
}
unsafe fn dw_tf_get_family_name_impl(this: *mut c_void, buf: *mut u16, size: u32) -> i32 {
    let Some(fam) = with_format_ref(this, |tf| tf.font_family.clone()) else {
        return E_INVALIDARG;
    };
    unsafe { write_wide_str_buf(&fam, buf, size) }
}
unsafe fn dw_tf_get_weight_impl(this: *mut c_void) -> u32 {
    with_format_ref(this, |tf| tf.font_weight).unwrap_or(DWRITE_FONT_WEIGHT_NORMAL)
}
unsafe fn dw_tf_get_style_impl(this: *mut c_void) -> u32 {
    with_format_ref(this, |tf| tf.font_style).unwrap_or(DWRITE_FONT_STYLE_NORMAL)
}
unsafe fn dw_tf_get_stretch_impl(this: *mut c_void) -> u32 {
    with_format_ref(this, |tf| tf.font_stretch).unwrap_or(DWRITE_FONT_STRETCH_NORMAL)
}
unsafe fn dw_tf_get_size_impl(this: *mut c_void) -> f32 {
    with_format_ref(this, |tf| tf.font_size).unwrap_or(0.0)
}
unsafe fn dw_tf_get_locale_len_impl(this: *mut c_void) -> u32 {
    with_format_ref(this, |tf| tf.locale_name.encode_utf16().count() as u32).unwrap_or(0)
}
unsafe fn dw_tf_get_locale_name_impl(this: *mut c_void, buf: *mut u16, size: u32) -> i32 {
    let Some(loc) = with_format_ref(this, |tf| tf.locale_name.clone()) else {
        return E_INVALIDARG;
    };
    unsafe { write_wide_str_buf(&loc, buf, size) }
}

dwrite_com_fn!(dw_tf_set_text_align(this: *mut c_void, v: u32) -> i32 => dw_tf_set_text_align_impl);
dwrite_com_fn!(dw_tf_set_para_align(this: *mut c_void, v: u32) -> i32 => dw_tf_set_para_align_impl);
dwrite_com_fn!(dw_tf_set_word_wrap(this: *mut c_void, v: u32) -> i32 => dw_tf_set_word_wrap_impl);
dwrite_com_fn!(dw_tf_set_reading_dir(this: *mut c_void, v: u32) -> i32 => dw_tf_set_reading_dir_impl);
dwrite_com_fn!(dw_tf_set_flow_dir(this: *mut c_void, v: u32) -> i32 => dw_tf_set_flow_dir_impl);
dwrite_com_fn!(dw_tf_set_tab_stop(this: *mut c_void, v: f32) -> i32 => dw_tf_set_tab_stop_impl);
dwrite_com_fn!(dw_tf_set_trimming(this: *mut c_void, o: *const DwriteTrimming, s: *mut c_void) -> i32 => dw_tf_set_trimming_impl);
dwrite_com_fn!(dw_tf_set_line_spacing(this: *mut c_void, m: u32, ls: f32, bl: f32) -> i32 => dw_tf_set_line_spacing_impl);
dwrite_com_fn!(dw_tf_get_text_align(this: *mut c_void) -> u32 => dw_tf_get_text_align_impl);
dwrite_com_fn!(dw_tf_get_para_align(this: *mut c_void) -> u32 => dw_tf_get_para_align_impl);
dwrite_com_fn!(dw_tf_get_word_wrap(this: *mut c_void) -> u32 => dw_tf_get_word_wrap_impl);
dwrite_com_fn!(dw_tf_get_reading_dir(this: *mut c_void) -> u32 => dw_tf_get_reading_dir_impl);
dwrite_com_fn!(dw_tf_get_flow_dir(this: *mut c_void) -> u32 => dw_tf_get_flow_dir_impl);
dwrite_com_fn!(dw_tf_get_tab_stop(this: *mut c_void) -> f32 => dw_tf_get_tab_stop_impl);
dwrite_com_fn!(dw_tf_get_trimming(this: *mut c_void, o: *mut DwriteTrimming, s: *mut *mut c_void) -> i32 => dw_tf_get_trimming_impl);
dwrite_com_fn!(dw_tf_get_line_spacing(this: *mut c_void, m: *mut u32, ls: *mut f32, bl: *mut f32) -> i32 => dw_tf_get_line_spacing_impl);
dwrite_com_fn!(dw_tf_get_font_collection(this: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_tf_get_font_collection_impl);
dwrite_com_fn!(dw_tf_get_family_len(this: *mut c_void) -> u32 => dw_tf_get_family_len_impl);
dwrite_com_fn!(dw_tf_get_family_name(this: *mut c_void, buf: *mut u16, sz: u32) -> i32 => dw_tf_get_family_name_impl);
dwrite_com_fn!(dw_tf_get_weight(this: *mut c_void) -> u32 => dw_tf_get_weight_impl);
dwrite_com_fn!(dw_tf_get_style(this: *mut c_void) -> u32 => dw_tf_get_style_impl);
dwrite_com_fn!(dw_tf_get_stretch(this: *mut c_void) -> u32 => dw_tf_get_stretch_impl);
dwrite_com_fn!(dw_tf_get_size(this: *mut c_void) -> f32 => dw_tf_get_size_impl);
dwrite_com_fn!(dw_tf_get_locale_len(this: *mut c_void) -> u32 => dw_tf_get_locale_len_impl);
dwrite_com_fn!(dw_tf_get_locale_name(this: *mut c_void, buf: *mut u16, sz: u32) -> i32 => dw_tf_get_locale_name_impl);

// ---- `IDWriteTextFormat1` (slots 28..=35) ----

unsafe fn dw_tf1_set_vertical_glyph_orientation_impl(_this: *mut c_void, _ori: u32) -> i32 {
    S_OK
}
unsafe fn dw_tf1_get_vertical_glyph_orientation_impl(_this: *mut c_void) -> u32 {
    0 // DWRITE_VERTICAL_GLYPH_ORIENTATION_DEFAULT
}
unsafe fn dw_tf1_set_last_line_wrapping_impl(_this: *mut c_void, _enabled: i32) -> i32 {
    S_OK
}
unsafe fn dw_tf1_get_last_line_wrapping_impl(_this: *mut c_void) -> i32 {
    0
}
unsafe fn dw_tf1_set_optical_alignment_impl(_this: *mut c_void, _alignment: u32) -> i32 {
    S_OK
}
unsafe fn dw_tf1_get_optical_alignment_impl(_this: *mut c_void) -> u32 {
    0 // DWRITE_OPTICAL_ALIGNMENT_NONE
}
unsafe fn dw_tf1_set_font_fallback_impl(_this: *mut c_void, _fallback: *mut c_void) -> i32 {
    S_OK
}
unsafe fn dw_tf1_get_font_fallback_impl(_this: *mut c_void, pp_fallback: *mut *mut c_void) -> i32 {
    if is_valid_guest_mut_ptr(pp_fallback) {
        unsafe { ptr::write_unaligned(pp_fallback, ptr::null_mut()) };
    }
    S_OK
}

dwrite_com_fn!(dw_tf1_set_vgo(this: *mut c_void, o: u32) -> i32 => dw_tf1_set_vertical_glyph_orientation_impl);
dwrite_com_fn!(dw_tf1_get_vgo(this: *mut c_void) -> u32 => dw_tf1_get_vertical_glyph_orientation_impl);
dwrite_com_fn!(dw_tf1_set_llw(this: *mut c_void, e: i32) -> i32 => dw_tf1_set_last_line_wrapping_impl);
dwrite_com_fn!(dw_tf1_get_llw(this: *mut c_void) -> i32 => dw_tf1_get_last_line_wrapping_impl);
dwrite_com_fn!(dw_tf1_set_oa(this: *mut c_void, a: u32) -> i32 => dw_tf1_set_optical_alignment_impl);
dwrite_com_fn!(dw_tf1_get_oa(this: *mut c_void) -> u32 => dw_tf1_get_optical_alignment_impl);
dwrite_com_fn!(dw_tf1_set_ff(this: *mut c_void, f: *mut c_void) -> i32 => dw_tf1_set_font_fallback_impl);
dwrite_com_fn!(dw_tf1_get_ff(this: *mut c_void, pp: *mut *mut c_void) -> i32 => dw_tf1_get_font_fallback_impl);

// ---- `IDWriteTextLayout` (slots 28..=66) ----

fn with_layout<R>(this: *mut c_void, f: impl FnOnce(&mut TextLayoutState) -> R) -> Option<R> {
    let obj = unsafe { valid_dwrite_obj(this) }?;
    let DWritePayload::TextLayout(ref tl) = obj.payload else {
        return None;
    };
    let mut g = tl.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    Some(f(&mut g))
}

fn push_range_override(
    tl: &mut TextLayoutState,
    range: DwriteTextRange,
    mut ov: TextRangeOverride,
) {
    if range.length == 0 {
        return;
    }
    ov.start = range.start_position;
    ov.end = range.start_position.saturating_add(range.length);
    if tl.overrides.len() >= DWRITE_MAX_TEXT_RANGE_OVERRIDES {
        let drop_n = tl
            .overrides
            .len()
            .saturating_sub(DWRITE_MAX_TEXT_RANGE_OVERRIDES - 1);
        tl.overrides.drain(0..drop_n);
    }
    tl.overrides.push(ov);
    tl.invalidate();
}

unsafe fn dw_tl_set_max_width_impl(this: *mut c_void, max_width: f32) -> i32 {
    if max_width.is_nan() || max_width == f32::NEG_INFINITY {
        return E_INVALIDARG;
    }
    with_layout(this, |tl| {
        tl.max_width = max_width.max(0.0);
        tl.invalidate();
    })
    .map_or(E_INVALIDARG, |_| S_OK)
}
unsafe fn dw_tl_set_max_height_impl(this: *mut c_void, max_height: f32) -> i32 {
    if max_height.is_nan() || max_height == f32::NEG_INFINITY {
        return E_INVALIDARG;
    }
    with_layout(this, |tl| {
        tl.max_height = max_height.max(0.0);
        tl.invalidate();
    })
    .map_or(E_INVALIDARG, |_| S_OK)
}

unsafe fn dw_tl_set_font_collection_impl(
    this: *mut c_void,
    fc: *mut c_void,
    range: DwriteTextRange,
) -> i32 {
    let coll = if is_valid_guest_mut_ptr(fc) {
        let Some(obj) = (unsafe { valid_dwrite_obj(fc) }) else {
            return E_INVALIDARG;
        };
        let DWritePayload::FontCollection(ref c) = obj.payload else {
            return E_INVALIDARG;
        };
        Some(Arc::clone(c))
    } else {
        None
    };
    with_layout(this, |tl| {
        push_range_override(
            tl,
            range,
            TextRangeOverride {
                start: 0,
                end: 0,
                font_family: None,
                font_collection: coll,
                font_weight: None,
                font_style: None,
                font_stretch: None,
                font_size: None,
                underline: None,
                strikethrough: None,
                locale_name: None,
                inline_object: None,
                inline_object_metrics: None,
                is_inline_clear: false,
                drawing_effect: None,
                is_drawing_effect_clear: false,
            },
        );
    })
    .map_or(E_INVALIDARG, |_| S_OK)
}

unsafe fn dw_tl_set_family_name_impl(
    this: *mut c_void,
    name: *const u16,
    range: DwriteTextRange,
) -> i32 {
    let Some(fam) = (unsafe { read_wstr_bounded(name, 1024) }) else {
        return E_INVALIDARG;
    };
    with_layout(this, |tl| {
        push_range_override(
            tl,
            range,
            TextRangeOverride {
                start: 0,
                end: 0,
                font_family: Some(fam),
                font_collection: None,
                font_weight: None,
                font_style: None,
                font_stretch: None,
                font_size: None,
                underline: None,
                strikethrough: None,
                locale_name: None,
                inline_object: None,
                inline_object_metrics: None,
                is_inline_clear: false,
                drawing_effect: None,
                is_drawing_effect_clear: false,
            },
        );
    })
    .map_or(E_INVALIDARG, |_| S_OK)
}

unsafe fn dw_tl_set_weight_impl(this: *mut c_void, w: u32, range: DwriteTextRange) -> i32 {
    with_layout(this, |tl| {
        push_range_override(
            tl,
            range,
            TextRangeOverride {
                start: 0,
                end: 0,
                font_family: None,
                font_collection: None,
                font_weight: Some(w),
                font_style: None,
                font_stretch: None,
                font_size: None,
                underline: None,
                strikethrough: None,
                locale_name: None,
                inline_object: None,
                inline_object_metrics: None,
                is_inline_clear: false,
                drawing_effect: None,
                is_drawing_effect_clear: false,
            },
        );
    })
    .map_or(E_INVALIDARG, |_| S_OK)
}
unsafe fn dw_tl_set_style_impl(this: *mut c_void, st: u32, range: DwriteTextRange) -> i32 {
    with_layout(this, |tl| {
        push_range_override(
            tl,
            range,
            TextRangeOverride {
                start: 0,
                end: 0,
                font_family: None,
                font_collection: None,
                font_weight: None,
                font_style: Some(st),
                font_stretch: None,
                font_size: None,
                underline: None,
                strikethrough: None,
                locale_name: None,
                inline_object: None,
                inline_object_metrics: None,
                is_inline_clear: false,
                drawing_effect: None,
                is_drawing_effect_clear: false,
            },
        );
    })
    .map_or(E_INVALIDARG, |_| S_OK)
}
unsafe fn dw_tl_set_stretch_impl(this: *mut c_void, sr: u32, range: DwriteTextRange) -> i32 {
    with_layout(this, |tl| {
        push_range_override(
            tl,
            range,
            TextRangeOverride {
                start: 0,
                end: 0,
                font_family: None,
                font_collection: None,
                font_weight: None,
                font_style: None,
                font_stretch: Some(sr),
                font_size: None,
                underline: None,
                strikethrough: None,
                locale_name: None,
                inline_object: None,
                inline_object_metrics: None,
                is_inline_clear: false,
                drawing_effect: None,
                is_drawing_effect_clear: false,
            },
        );
    })
    .map_or(E_INVALIDARG, |_| S_OK)
}
unsafe fn dw_tl_set_size_impl(this: *mut c_void, sz: f32, range: DwriteTextRange) -> i32 {
    if !sz.is_finite() || sz <= 0.0 || sz > MAX_DWRITE_FONT_SIZE {
        return E_INVALIDARG;
    }
    with_layout(this, |tl| {
        push_range_override(
            tl,
            range,
            TextRangeOverride {
                start: 0,
                end: 0,
                font_family: None,
                font_collection: None,
                font_weight: None,
                font_style: None,
                font_stretch: None,
                font_size: Some(sz),
                underline: None,
                strikethrough: None,
                locale_name: None,
                inline_object: None,
                inline_object_metrics: None,
                is_inline_clear: false,
                drawing_effect: None,
                is_drawing_effect_clear: false,
            },
        );
    })
    .map_or(E_INVALIDARG, |_| S_OK)
}
unsafe fn dw_tl_set_underline_impl(this: *mut c_void, u: i32, range: DwriteTextRange) -> i32 {
    with_layout(this, |tl| {
        push_range_override(
            tl,
            range,
            TextRangeOverride {
                start: 0,
                end: 0,
                font_family: None,
                font_collection: None,
                font_weight: None,
                font_style: None,
                font_stretch: None,
                font_size: None,
                underline: Some(u != 0),
                strikethrough: None,
                locale_name: None,
                inline_object: None,
                inline_object_metrics: None,
                is_inline_clear: false,
                drawing_effect: None,
                is_drawing_effect_clear: false,
            },
        );
    })
    .map_or(E_INVALIDARG, |_| S_OK)
}
unsafe fn dw_tl_set_strikethrough_impl(this: *mut c_void, s: i32, range: DwriteTextRange) -> i32 {
    with_layout(this, |tl| {
        push_range_override(
            tl,
            range,
            TextRangeOverride {
                start: 0,
                end: 0,
                font_family: None,
                font_collection: None,
                font_weight: None,
                font_style: None,
                font_stretch: None,
                font_size: None,
                underline: None,
                strikethrough: Some(s != 0),
                locale_name: None,
                inline_object: None,
                inline_object_metrics: None,
                is_inline_clear: false,
                drawing_effect: None,
                is_drawing_effect_clear: false,
            },
        );
    })
    .map_or(E_INVALIDARG, |_| S_OK)
}
unsafe fn dw_tl_set_inline_object_impl(
    this: *mut c_void,
    inline_obj: *mut c_void,
    range: DwriteTextRange,
) -> i32 {
    let (obj_opt, metrics_opt, is_clear) = if inline_obj.is_null() {
        (None, None, true)
    } else {
        let Some(metrics) = (unsafe { query_inline_object_metrics(inline_obj) }) else {
            return E_INVALIDARG;
        };
        let Some(r) = (unsafe { ComRefPtr::from_raw_addref(inline_obj) }) else {
            return E_INVALIDARG;
        };
        (Some(r), Some(metrics), false)
    };
    with_layout(this, |tl| {
        push_range_override(
            tl,
            range,
            TextRangeOverride {
                start: 0,
                end: 0,
                font_family: None,
                font_collection: None,
                font_weight: None,
                font_style: None,
                font_stretch: None,
                font_size: None,
                underline: None,
                strikethrough: None,
                locale_name: None,
                inline_object: obj_opt,
                inline_object_metrics: metrics_opt,
                is_inline_clear: is_clear,
                drawing_effect: None,
                is_drawing_effect_clear: false,
            },
        );
    })
    .map_or(E_INVALIDARG, |_| S_OK)
}
unsafe fn dw_tl_set_drawing_effect_impl(
    this: *mut c_void,
    effect: *mut c_void,
    range: DwriteTextRange,
) -> i32 {
    let (eff_opt, is_clear) = if effect.is_null() {
        (None, true)
    } else {
        let Some(r) = (unsafe { ComRefPtr::from_raw_addref(effect) }) else {
            return E_INVALIDARG;
        };
        (Some(r), false)
    };
    with_layout(this, |tl| {
        push_range_override(
            tl,
            range,
            TextRangeOverride {
                start: 0,
                end: 0,
                font_family: None,
                font_collection: None,
                font_weight: None,
                font_style: None,
                font_stretch: None,
                font_size: None,
                underline: None,
                strikethrough: None,
                locale_name: None,
                inline_object: None,
                inline_object_metrics: None,
                is_inline_clear: false,
                drawing_effect: eff_opt,
                is_drawing_effect_clear: is_clear,
            },
        );
    })
    .map_or(E_INVALIDARG, |_| S_OK)
}
unsafe fn dw_tl_get_drawing_effect_impl(
    this: *mut c_void,
    pos: u32,
    pp_obj: *mut *mut c_void,
    text_range: *mut DwriteTextRange,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_obj) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_obj, ptr::null_mut()) };
    let Some((found, range)) = with_layout(this, |tl| {
        let cur = tl.effective_drawing_effect_at(pos);
        let range = tl.contiguous_override_range(pos, |p| {
            tl.effective_drawing_effect_at(p).map(|o| o.as_ptr())
        });
        (cur, range)
    }) else {
        return E_INVALIDARG;
    };
    if let Some(s) = found {
        let raw = s.as_ptr();
        std::mem::forget(s);
        unsafe { ptr::write_unaligned(pp_obj, raw) };
    }
    if is_valid_guest_mut_ptr(text_range) {
        unsafe { ptr::write_unaligned(text_range, range) };
    }
    S_OK
}
unsafe fn dw_tl_set_noop_obj_impl(
    this: *mut c_void,
    _obj: *mut c_void,
    _range: DwriteTextRange,
) -> i32 {
    with_layout(this, |_| S_OK).unwrap_or(E_INVALIDARG)
}
unsafe fn dw_tl_set_locale_impl(
    this: *mut c_void,
    name: *const u16,
    range: DwriteTextRange,
) -> i32 {
    let Some(loc) = (unsafe { read_wstr_bounded(name, 256) }) else {
        return E_INVALIDARG;
    };
    with_layout(this, |tl| {
        push_range_override(
            tl,
            range,
            TextRangeOverride {
                start: 0,
                end: 0,
                font_family: None,
                font_collection: None,
                font_weight: None,
                font_style: None,
                font_stretch: None,
                font_size: None,
                underline: None,
                strikethrough: None,
                locale_name: Some(loc),
                inline_object: None,
                inline_object_metrics: None,
                is_inline_clear: false,
                drawing_effect: None,
                is_drawing_effect_clear: false,
            },
        );
    })
    .map_or(E_INVALIDARG, |_| S_OK)
}

unsafe fn dw_tl_get_inline_object_impl(
    this: *mut c_void,
    pos: u32,
    pp_obj: *mut *mut c_void,
    text_range: *mut DwriteTextRange,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_obj) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_obj, ptr::null_mut()) };
    let Some((found, range)) = with_layout(this, |tl| {
        let cur = tl.effective_inline_object_at(pos);
        let range = tl.contiguous_override_range(pos, |p| {
            tl.effective_inline_object_at(p).map(|(o, _, _)| o.as_ptr())
        });
        let ret_obj = cur.map(|(o, _, _)| o);
        (ret_obj, range)
    }) else {
        return E_INVALIDARG;
    };
    if let Some(s) = found {
        let raw = s.as_ptr();
        std::mem::forget(s);
        unsafe { ptr::write_unaligned(pp_obj, raw) };
    }
    if is_valid_guest_mut_ptr(text_range) {
        unsafe { ptr::write_unaligned(text_range, range) };
    }
    S_OK
}

unsafe fn dw_tl_get_max_width_impl(this: *mut c_void) -> f32 {
    with_layout(this, |tl| tl.max_width).unwrap_or(0.0)
}
unsafe fn dw_tl_get_max_height_impl(this: *mut c_void) -> f32 {
    with_layout(this, |tl| tl.max_height).unwrap_or(0.0)
}

fn write_optional_range(tl: &TextLayoutState, pos: u32, out: *mut DwriteTextRange) {
    if is_valid_guest_mut_ptr(out) {
        let len = (tl.text_utf16.len() as u32).saturating_sub(pos);
        unsafe {
            ptr::write_unaligned(
                out,
                DwriteTextRange {
                    start_position: pos,
                    length: len,
                },
            );
        }
    }
}

unsafe fn dw_tl_get_font_collection_impl(
    this: *mut c_void,
    pos: u32,
    pp_coll: *mut *mut c_void,
    range_out: *mut DwriteTextRange,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_coll) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_coll, ptr::null_mut()) };
    with_layout(this, |tl| {
        write_optional_range(tl, pos, range_out);
        let coll = tl
            .overrides
            .iter()
            .rev()
            .find_map(|o| {
                (pos >= o.start && pos < o.end)
                    .then_some(o.font_collection.as_ref())
                    .flatten()
            })
            .map_or_else(|| Arc::clone(&tl.format.font_collection), Arc::clone);
        let obj = alloc_dwrite_com(DWritePayload::FontCollection(coll));
        unsafe { ptr::write_unaligned(pp_coll, obj.cast()) };
        S_OK
    })
    .unwrap_or(E_INVALIDARG)
}

unsafe fn dw_tl_get_family_len_impl(
    this: *mut c_void,
    pos: u32,
    len_out: *mut u32,
    range_out: *mut DwriteTextRange,
) -> i32 {
    if !is_valid_guest_mut_ptr(len_out) {
        return E_POINTER;
    }
    with_layout(this, |tl| {
        write_optional_range(tl, pos, range_out);
        let fam = tl
            .overrides
            .iter()
            .rev()
            .find_map(|o| {
                (pos >= o.start && pos < o.end)
                    .then_some(o.font_family.as_deref())
                    .flatten()
            })
            .unwrap_or(tl.format.font_family.as_str());
        unsafe { ptr::write_unaligned(len_out, fam.encode_utf16().count() as u32) };
        S_OK
    })
    .unwrap_or(E_INVALIDARG)
}

unsafe fn dw_tl_get_family_name_impl(
    this: *mut c_void,
    pos: u32,
    buf: *mut u16,
    size: u32,
    range_out: *mut DwriteTextRange,
) -> i32 {
    with_layout(this, |tl| {
        write_optional_range(tl, pos, range_out);
        let fam = tl
            .overrides
            .iter()
            .rev()
            .find_map(|o| {
                (pos >= o.start && pos < o.end)
                    .then_some(o.font_family.as_deref())
                    .flatten()
            })
            .unwrap_or(tl.format.font_family.as_str())
            .to_owned();
        unsafe { write_wide_str_buf(&fam, buf, size) }
    })
    .unwrap_or(E_INVALIDARG)
}

unsafe fn dw_tl_get_weight_impl(
    this: *mut c_void,
    pos: u32,
    out: *mut u32,
    range_out: *mut DwriteTextRange,
) -> i32 {
    if !is_valid_guest_mut_ptr(out) {
        return E_POINTER;
    }
    with_layout(this, |tl| {
        let val_at = |p: u32| {
            tl.overrides
                .iter()
                .rev()
                .find_map(|o| {
                    (p >= o.start && p < o.end)
                        .then_some(o.font_weight)
                        .flatten()
                })
                .unwrap_or(tl.format.font_weight)
        };
        let w = val_at(pos);
        if is_valid_guest_mut_ptr(range_out) {
            unsafe { ptr::write_unaligned(range_out, tl.contiguous_override_range(pos, val_at)) };
        }
        unsafe { ptr::write_unaligned(out, w) };
        S_OK
    })
    .unwrap_or(E_INVALIDARG)
}

unsafe fn dw_tl_get_style_impl(
    this: *mut c_void,
    pos: u32,
    out: *mut u32,
    range_out: *mut DwriteTextRange,
) -> i32 {
    if !is_valid_guest_mut_ptr(out) {
        return E_POINTER;
    }
    with_layout(this, |tl| {
        let val_at = |p: u32| {
            tl.overrides
                .iter()
                .rev()
                .find_map(|o| {
                    (p >= o.start && p < o.end)
                        .then_some(o.font_style)
                        .flatten()
                })
                .unwrap_or(tl.format.font_style)
        };
        let st = val_at(pos);
        if is_valid_guest_mut_ptr(range_out) {
            unsafe { ptr::write_unaligned(range_out, tl.contiguous_override_range(pos, val_at)) };
        }
        unsafe { ptr::write_unaligned(out, st) };
        S_OK
    })
    .unwrap_or(E_INVALIDARG)
}

unsafe fn dw_tl_get_stretch_impl(
    this: *mut c_void,
    pos: u32,
    out: *mut u32,
    range_out: *mut DwriteTextRange,
) -> i32 {
    if !is_valid_guest_mut_ptr(out) {
        return E_POINTER;
    }
    with_layout(this, |tl| {
        let val_at = |p: u32| {
            tl.overrides
                .iter()
                .rev()
                .find_map(|o| {
                    (p >= o.start && p < o.end)
                        .then_some(o.font_stretch)
                        .flatten()
                })
                .unwrap_or(tl.format.font_stretch)
        };
        let sr = val_at(pos);
        if is_valid_guest_mut_ptr(range_out) {
            unsafe { ptr::write_unaligned(range_out, tl.contiguous_override_range(pos, val_at)) };
        }
        unsafe { ptr::write_unaligned(out, sr) };
        S_OK
    })
    .unwrap_or(E_INVALIDARG)
}

unsafe fn dw_tl_get_size_impl(
    this: *mut c_void,
    pos: u32,
    out: *mut f32,
    range_out: *mut DwriteTextRange,
) -> i32 {
    if !is_valid_guest_mut_ptr(out) {
        return E_POINTER;
    }
    with_layout(this, |tl| {
        let val_at = |p: u32| {
            tl.overrides
                .iter()
                .rev()
                .find_map(|o| (p >= o.start && p < o.end).then_some(o.font_size).flatten())
                .unwrap_or(tl.format.font_size)
        };
        let sz = val_at(pos);
        if is_valid_guest_mut_ptr(range_out) {
            unsafe {
                ptr::write_unaligned(
                    range_out,
                    tl.contiguous_override_range(pos, |p| val_at(p).to_bits()),
                );
            }
        }
        unsafe { ptr::write_unaligned(out, sz) };
        S_OK
    })
    .unwrap_or(E_INVALIDARG)
}

unsafe fn dw_tl_get_underline_impl(
    this: *mut c_void,
    pos: u32,
    out: *mut i32,
    range_out: *mut DwriteTextRange,
) -> i32 {
    if !is_valid_guest_mut_ptr(out) {
        return E_POINTER;
    }
    with_layout(this, |tl| {
        let val_at = |p: u32| tl.effective_decorations_at(p).0;
        let u = val_at(pos);
        if is_valid_guest_mut_ptr(range_out) {
            unsafe { ptr::write_unaligned(range_out, tl.contiguous_override_range(pos, val_at)) };
        }
        unsafe { ptr::write_unaligned(out, i32::from(u)) };
        S_OK
    })
    .unwrap_or(E_INVALIDARG)
}

unsafe fn dw_tl_get_strikethrough_impl(
    this: *mut c_void,
    pos: u32,
    out: *mut i32,
    range_out: *mut DwriteTextRange,
) -> i32 {
    if !is_valid_guest_mut_ptr(out) {
        return E_POINTER;
    }
    with_layout(this, |tl| {
        let val_at = |p: u32| tl.effective_decorations_at(p).1;
        let s = val_at(pos);
        if is_valid_guest_mut_ptr(range_out) {
            unsafe { ptr::write_unaligned(range_out, tl.contiguous_override_range(pos, val_at)) };
        }
        unsafe { ptr::write_unaligned(out, i32::from(s)) };
        S_OK
    })
    .unwrap_or(E_INVALIDARG)
}

unsafe fn dw_tl_get_null_obj_impl(
    this: *mut c_void,
    pos: u32,
    pp_out: *mut *mut c_void,
    range_out: *mut DwriteTextRange,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_out) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_out, ptr::null_mut()) };
    with_layout(this, |tl| {
        write_optional_range(tl, pos, range_out);
        S_OK
    })
    .unwrap_or(E_INVALIDARG)
}

unsafe fn dw_tl_get_locale_len_impl(
    this: *mut c_void,
    pos: u32,
    len_out: *mut u32,
    range_out: *mut DwriteTextRange,
) -> i32 {
    if !is_valid_guest_mut_ptr(len_out) {
        return E_POINTER;
    }
    with_layout(this, |tl| {
        write_optional_range(tl, pos, range_out);
        let loc = tl
            .overrides
            .iter()
            .rev()
            .find_map(|o| {
                (pos >= o.start && pos < o.end)
                    .then_some(o.locale_name.as_deref())
                    .flatten()
            })
            .unwrap_or(tl.format.locale_name.as_str());
        unsafe { ptr::write_unaligned(len_out, loc.encode_utf16().count() as u32) };
        S_OK
    })
    .unwrap_or(E_INVALIDARG)
}

unsafe fn dw_tl_get_locale_name_impl(
    this: *mut c_void,
    pos: u32,
    buf: *mut u16,
    size: u32,
    range_out: *mut DwriteTextRange,
) -> i32 {
    with_layout(this, |tl| {
        write_optional_range(tl, pos, range_out);
        let loc = tl
            .overrides
            .iter()
            .rev()
            .find_map(|o| {
                (pos >= o.start && pos < o.end)
                    .then_some(o.locale_name.as_deref())
                    .flatten()
            })
            .unwrap_or(tl.format.locale_name.as_str())
            .to_owned();
        unsafe { write_wide_str_buf(&loc, buf, size) }
    })
    .unwrap_or(E_INVALIDARG)
}

unsafe fn dw_tl_draw_impl(
    this: *mut c_void,
    client_drawing_context: *mut c_void,
    renderer: *mut c_void,
    origin_x: f32,
    origin_y: f32,
) -> i32 {
    if !is_valid_guest_mut_ptr(renderer) {
        return E_INVALIDARG;
    }
    let r_vtbl = unsafe { *renderer.cast::<*const *const c_void>() };
    if !is_valid_guest_ptr(r_vtbl) {
        return E_INVALIDARG;
    }
    #[cfg(target_arch = "x86_64")]
    type FnDrawGlyphRun = unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        f32,
        f32,
        u32,
        *const DwriteGlyphRun,
        *const DwriteGlyphRunDescription,
        *mut c_void,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type FnDrawGlyphRun = unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        f32,
        f32,
        u32,
        *const DwriteGlyphRun,
        *const DwriteGlyphRunDescription,
        *mut c_void,
    ) -> i32;

    #[cfg(target_arch = "x86_64")]
    type FnDrawUnderline = unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        f32,
        f32,
        *const DwriteUnderline,
        *mut c_void,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type FnDrawUnderline = unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        f32,
        f32,
        *const DwriteUnderline,
        *mut c_void,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type FnDrawStrikethrough = unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        f32,
        f32,
        *const DwriteStrikethrough,
        *mut c_void,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type FnDrawStrikethrough = unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        f32,
        f32,
        *const DwriteStrikethrough,
        *mut c_void,
    ) -> i32;

    let draw_glyph_run: FnDrawGlyphRun = unsafe { std::mem::transmute_copy(&*r_vtbl.add(6)) };
    let draw_underline_ptr = unsafe { *r_vtbl.add(7) };
    let draw_underline: Option<FnDrawUnderline> = if !draw_underline_ptr.is_null() {
        Some(unsafe { std::mem::transmute_copy(&draw_underline_ptr) })
    } else {
        None
    };
    let draw_strikethrough_ptr = unsafe { *r_vtbl.add(8) };
    let draw_strikethrough: Option<FnDrawStrikethrough> = if !draw_strikethrough_ptr.is_null() {
        Some(unsafe { std::mem::transmute_copy(&draw_strikethrough_ptr) })
    } else {
        None
    };

    enum DrawItem {
        GlyphRun {
            font: Arc<SfntFont>,
            font_size: f32,
            oblique_sim: bool,
            effect: Option<ComRefPtr>,
            bx: f32,
            by: f32,
            text_pos: u32,
            str_len: u32,
            indices: Vec<u16>,
            advances: Vec<f32>,
            offsets: Vec<DwriteGlyphOffset>,
            cluster_map: Vec<u16>,
        },
        Underline {
            bx: f32,
            by: f32,
            width: f32,
            thickness: f32,
            offset: f32,
            run_height: f32,
            effect: Option<ComRefPtr>,
        },
        Strikethrough {
            bx: f32,
            by: f32,
            width: f32,
            thickness: f32,
            offset: f32,
            effect: Option<ComRefPtr>,
        },
        InlineObj {
            obj: ComRefPtr,
            x: f32,
            y: f32,
            effect: Option<ComRefPtr>,
        },
    }

    let Some((locale, text_utf16, draw_coll, items)) = with_layout(this, |tl| {
        let locale: Vec<u16> = tl
            .format
            .locale_name
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        let text_utf16 = tl.text_utf16.clone();
        let draw_coll = Arc::clone(&tl.format.font_collection);
        let trim_sign = tl.format.trimming_sign.clone();
        let trim_sign_baseline = tl.format.trimming_sign_metrics.map_or(0.0, |m| m.baseline);
        let computed = tl.ensure_computed().clone();
        let mut items: Vec<DrawItem> = Vec::with_capacity(computed.lines.len());

        let flush_run = |items: &mut Vec<DrawItem>,
                         cur_font: &mut Option<Arc<SfntFont>>,
                         cur_size: f32,
                         cur_oblique: bool,
                         cur_effect: &mut Option<ComRefPtr>,
                         bx: f32,
                         by: f32,
                         start_pos: u32,
                         str_len: u32,
                         indices: &mut Vec<u16>,
                         advances: &mut Vec<f32>,
                         offsets: &mut Vec<DwriteGlyphOffset>,
                         cluster_map: &mut Vec<u16>| {
            if !indices.is_empty() {
                let run_font = cur_font
                    .take()
                    .unwrap_or_else(|| Arc::clone(&computed.font));
                items.push(DrawItem::GlyphRun {
                    font: run_font,
                    font_size: cur_size,
                    oblique_sim: cur_oblique,
                    effect: cur_effect.take(),
                    bx,
                    by,
                    text_pos: start_pos,
                    str_len,
                    indices: std::mem::take(indices),
                    advances: std::mem::take(advances),
                    offsets: std::mem::take(offsets),
                    cluster_map: std::mem::take(cluster_map),
                });
            } else {
                *cur_font = None;
                *cur_effect = None;
            }
        };

        for line in &computed.lines {
            let base_y = origin_y + line.top + line.baseline;
            let content_end = if line.newline_utf16 > 0 && line.cluster_end > line.cluster_start {
                line.cluster_end - 1
            } else {
                line.cluster_end
            };
            let vis_end = line.visible_cluster_end.min(content_end);
            let emit_clusters = |items: &mut Vec<DrawItem>, clusters_slice: &[LayoutCluster]| {
                let mut cur_font: Option<Arc<SfntFont>> = None;
                let mut cur_size = tl.format.font_size;
                let mut cur_oblique = false;
                let mut cur_effect: Option<ComRefPtr> = None;
                let mut indices = Vec::new();
                let mut advances = Vec::new();
                let mut offsets = Vec::new();
                let mut cluster_map = Vec::new();
                let mut str_len = 0u32;
                let mut run_x = origin_x + line.left;
                let mut run_start_pos = line.utf16_start;
                for c in clusters_slice {
                    if c.is_newline {
                        continue;
                    }
                    if let Some(ref io_obj) = c.inline_object {
                        flush_run(
                            items,
                            &mut cur_font,
                            cur_size,
                            cur_oblique,
                            &mut cur_effect,
                            run_x,
                            base_y,
                            run_start_pos,
                            str_len,
                            &mut indices,
                            &mut advances,
                            &mut offsets,
                            &mut cluster_map,
                        );
                        str_len = 0;
                        let io_baseline = c.inline_metrics.map_or(0.0, |m| m.baseline);
                        items.push(DrawItem::InlineObj {
                            obj: io_obj.clone(),
                            x: origin_x + c.left,
                            y: base_y - io_baseline,
                            effect: c.drawing_effect.clone(),
                        });
                        continue;
                    }
                    let c_eff_ptr = c.drawing_effect.as_ref().map(ComRefPtr::as_ptr);
                    let cur_eff_ptr = cur_effect.as_ref().map(ComRefPtr::as_ptr);
                    let style_changed = cur_font.as_ref().is_some_and(|rf| {
                        !Arc::ptr_eq(rf, &c.font)
                            || (cur_size - c.font_size).abs() >= 1e-4
                            || cur_oblique != c.oblique_sim
                            || cur_eff_ptr != c_eff_ptr
                    });
                    if style_changed {
                        flush_run(
                            items,
                            &mut cur_font,
                            cur_size,
                            cur_oblique,
                            &mut cur_effect,
                            run_x,
                            base_y,
                            run_start_pos,
                            str_len,
                            &mut indices,
                            &mut advances,
                            &mut offsets,
                            &mut cluster_map,
                        );
                        str_len = 0;
                    }
                    if indices.is_empty() {
                        cur_font = Some(Arc::clone(&c.font));
                        cur_size = c.font_size;
                        cur_oblique = c.oblique_sim;
                        cur_effect = c.drawing_effect.clone();
                        run_x = origin_x + c.left;
                        run_start_pos = c.utf16_start;
                    }
                    let g_idx = indices.len() as u16;
                    indices.push(c.glyph_id);
                    advances.push(c.width);
                    offsets.push(DwriteGlyphOffset::default());
                    for _ in 0..c.utf16_len {
                        cluster_map.push(g_idx);
                    }
                    str_len += u32::from(c.utf16_len);
                }
                flush_run(
                    items,
                    &mut cur_font,
                    cur_size,
                    cur_oblique,
                    &mut cur_effect,
                    run_x,
                    base_y,
                    run_start_pos,
                    str_len,
                    &mut indices,
                    &mut advances,
                    &mut offsets,
                    &mut cluster_map,
                );

                // Emit contiguous underline and strikethrough spans matching this line slice.
                let mut u_idx = 0usize;
                while u_idx < clusters_slice.len() {
                    let c = &clusters_slice[u_idx];
                    if c.is_newline || !c.underline {
                        u_idx += 1;
                        continue;
                    }
                    let eff_ptr = c.drawing_effect.as_ref().map(ComRefPtr::as_ptr);
                    let start_x = origin_x + c.left;
                    let mut width = c.width;
                    let mut max_size = c.font_size;
                    let mut thickness = (c.font_size / 16.0).max(1.0);
                    let mut offset = (c.font_size * 0.14).max(1.5);
                    if c.font.units_per_em > 0 {
                        let sc = c.font_size / f32::from(c.font.units_per_em);
                        let ut = f32::from(c.font.metrics.underline_thickness) * sc;
                        if ut.is_finite() && ut > 0.0 {
                            thickness = ut.max(1.0);
                        }
                        let up = -f32::from(c.font.metrics.underline_position) * sc;
                        if up.is_finite() && up > 0.0 {
                            offset = up.max(c.font_size * 0.16).max(2.0);
                        }
                    }
                    let mut j = u_idx + 1;
                    while j < clusters_slice.len() {
                        let nc = &clusters_slice[j];
                        if nc.is_newline
                            || !nc.underline
                            || nc.drawing_effect.as_ref().map(ComRefPtr::as_ptr) != eff_ptr
                        {
                            break;
                        }
                        width += nc.width;
                        max_size = max_size.max(nc.font_size);
                        j += 1;
                    }
                    if width > 0.0 {
                        items.push(DrawItem::Underline {
                            bx: start_x,
                            by: base_y,
                            width,
                            thickness,
                            offset,
                            run_height: max_size,
                            effect: c.drawing_effect.clone(),
                        });
                    }
                    u_idx = j;
                }

                let mut s_idx = 0usize;
                while s_idx < clusters_slice.len() {
                    let c = &clusters_slice[s_idx];
                    if c.is_newline || !c.strikethrough {
                        s_idx += 1;
                        continue;
                    }
                    let eff_ptr = c.drawing_effect.as_ref().map(ComRefPtr::as_ptr);
                    let start_x = origin_x + c.left;
                    let mut width = c.width;
                    let mut thickness = (c.font_size / 16.0).max(1.0);
                    let mut offset = -(c.font_size * 0.28);
                    if c.font.units_per_em > 0 {
                        let sc = c.font_size / f32::from(c.font.units_per_em);
                        let st = f32::from(c.font.metrics.strikethrough_thickness) * sc;
                        if st.is_finite() && st > 0.0 {
                            thickness = st.max(1.0);
                        }
                        let sp = -f32::from(c.font.metrics.strikethrough_position) * sc;
                        if sp.is_finite() {
                            offset = sp;
                        }
                    }
                    let mut j = s_idx + 1;
                    while j < clusters_slice.len() {
                        let nc = &clusters_slice[j];
                        if nc.is_newline
                            || !nc.strikethrough
                            || nc.drawing_effect.as_ref().map(ComRefPtr::as_ptr) != eff_ptr
                        {
                            break;
                        }
                        width += nc.width;
                        j += 1;
                    }
                    if width > 0.0 {
                        items.push(DrawItem::Strikethrough {
                            bx: start_x,
                            by: base_y,
                            width,
                            thickness,
                            offset,
                            effect: c.drawing_effect.clone(),
                        });
                    }
                    s_idx = j;
                }
            };

            emit_clusters(&mut items, &computed.clusters[line.cluster_start..vis_end]);
            if line.is_trimmed {
                if let Some(ref sign) = trim_sign {
                    items.push(DrawItem::InlineObj {
                        obj: sign.clone(),
                        x: origin_x + line.trimming_sign_x,
                        y: base_y - trim_sign_baseline,
                        effect: None,
                    });
                }
            }
            if let Some(s_start) = line.trimmed_suffix_start {
                if s_start < content_end {
                    emit_clusters(&mut items, &computed.clusters[s_start..content_end]);
                }
            }
        }
        (locale, text_utf16, draw_coll, items)
    }) else {
        return E_INVALIDARG;
    };

    if items.is_empty() {
        return S_OK;
    }

    let mut final_hr = S_OK;
    for item in &items {
        let hr = match item {
            DrawItem::GlyphRun {
                font,
                font_size,
                oblique_sim,
                effect,
                bx,
                by,
                text_pos,
                str_len,
                indices,
                advances,
                offsets,
                cluster_map,
            } => {
                let face_obj = draw_coll.get_or_create_draw_face_with_sim(font, *oblique_sim);
                let run = DwriteGlyphRun {
                    font_face: face_obj.cast(),
                    font_em_size: *font_size,
                    glyph_count: indices.len() as u32,
                    glyph_indices: indices.as_ptr(),
                    glyph_advances: advances.as_ptr(),
                    glyph_offsets: offsets.as_ptr(),
                    is_sideways: 0,
                    bidi_level: 0,
                };
                if dwrite_trace_enabled() {
                    eprintln!(
                        "[dwrite] TL::DrawGlyphRun face={:p} fam='{}' w={} st={} obq={} em={:.1} n={} gids={:?}",
                        face_obj,
                        font.primary_family_name(),
                        font.weight,
                        font.style,
                        oblique_sim,
                        font_size,
                        indices.len(),
                        &indices[..indices.len().min(8)]
                    );
                }
                let str_ptr = if (*text_pos as usize) < text_utf16.len() {
                    unsafe { text_utf16.as_ptr().add(*text_pos as usize) }
                } else {
                    text_utf16.as_ptr()
                };
                let desc = DwriteGlyphRunDescription {
                    locale_name: locale.as_ptr(),
                    string: str_ptr,
                    string_length: *str_len,
                    cluster_map: cluster_map.as_ptr(),
                    text_position: *text_pos,
                };
                let eff_ptr = effect.as_ref().map_or(ptr::null_mut(), ComRefPtr::as_ptr);
                unsafe {
                    draw_glyph_run(
                        renderer,
                        client_drawing_context,
                        *bx,
                        *by,
                        0,
                        &run,
                        &desc,
                        eff_ptr,
                    )
                }
            }
            DrawItem::Underline {
                bx,
                by,
                width,
                thickness,
                offset,
                run_height,
                effect,
            } => {
                if let Some(du) = draw_underline {
                    let ul = DwriteUnderline {
                        width: *width,
                        thickness: *thickness,
                        offset: *offset,
                        run_height: *run_height,
                        reading_direction: 0,
                        flow_direction: 0,
                        locale_name: locale.as_ptr(),
                        measuring_mode: 0,
                    };
                    let eff_ptr = effect.as_ref().map_or(ptr::null_mut(), ComRefPtr::as_ptr);
                    let _ = unsafe { du(renderer, client_drawing_context, *bx, *by, &ul, eff_ptr) };
                }
                S_OK
            }
            DrawItem::Strikethrough {
                bx,
                by,
                width,
                thickness,
                offset,
                effect,
            } => {
                if let Some(ds) = draw_strikethrough {
                    let st = DwriteStrikethrough {
                        width: *width,
                        thickness: *thickness,
                        offset: *offset,
                        reading_direction: 0,
                        flow_direction: 0,
                        locale_name: locale.as_ptr(),
                        measuring_mode: 0,
                    };
                    let eff_ptr = effect.as_ref().map_or(ptr::null_mut(), ComRefPtr::as_ptr);
                    let _ = unsafe { ds(renderer, client_drawing_context, *bx, *by, &st, eff_ptr) };
                }
                S_OK
            }
            DrawItem::InlineObj { obj, x, y, effect } => unsafe {
                let eff_ptr = effect.as_ref().map_or(ptr::null_mut(), ComRefPtr::as_ptr);
                call_inline_object_draw(
                    obj.as_ptr(),
                    client_drawing_context,
                    renderer,
                    *x,
                    *y,
                    0,
                    0,
                    eff_ptr,
                )
            },
        };
        if hr < 0 {
            final_hr = hr;
            break;
        }
    }
    final_hr
}

unsafe fn dw_tl_get_line_metrics_impl(
    this: *mut c_void,
    line_metrics: *mut DwriteLineMetrics,
    max_line_count: u32,
    actual_line_count: *mut u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(actual_line_count) {
        return E_POINTER;
    }
    with_layout(this, |tl| {
        let computed = tl.ensure_computed();
        let count = computed.lines.len() as u32;
        unsafe { ptr::write_unaligned(actual_line_count, count) };
        if count == 0 {
            return S_OK;
        }
        if !is_valid_mut_slice_range(line_metrics, count as usize) || max_line_count < count {
            return E_NOT_SUFFICIENT_BUFFER;
        }
        for (idx, line) in computed.lines.iter().enumerate() {
            let lm = DwriteLineMetrics {
                length: line.utf16_len,
                trailing_whitespace_length: line.trailing_ws_utf16,
                newline_length: line.newline_utf16,
                height: line.height,
                baseline: line.baseline,
                is_trimmed: i32::from(line.is_trimmed),
            };
            unsafe { ptr::write_unaligned(line_metrics.add(idx), lm) };
        }
        S_OK
    })
    .unwrap_or(E_INVALIDARG)
}

unsafe fn dw_tl_get_metrics_impl(this: *mut c_void, text_metrics: *mut DwriteTextMetrics) -> i32 {
    if !is_valid_guest_mut_ptr(text_metrics) {
        return E_POINTER;
    }
    with_layout(this, |tl| {
        let computed = tl.ensure_computed();
        unsafe { ptr::write_unaligned(text_metrics, computed.text_metrics) };
        S_OK
    })
    .unwrap_or(E_INVALIDARG)
}

unsafe fn dw_tl_get_overhang_metrics_impl(
    this: *mut c_void,
    overhangs: *mut DwriteOverhangMetrics,
) -> i32 {
    if !is_valid_guest_mut_ptr(overhangs) {
        return E_POINTER;
    }
    with_layout(this, |tl| {
        let computed = tl.ensure_computed();
        unsafe { ptr::write_unaligned(overhangs, computed.overhang_metrics) };
        S_OK
    })
    .unwrap_or(E_INVALIDARG)
}

unsafe fn dw_tl_get_cluster_metrics_impl(
    this: *mut c_void,
    cluster_metrics: *mut DwriteClusterMetrics,
    max_cluster_count: u32,
    actual_cluster_count: *mut u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(actual_cluster_count) {
        return E_POINTER;
    }
    with_layout(this, |tl| {
        let computed = tl.ensure_computed();
        let count = computed.clusters.len() as u32;
        unsafe { ptr::write_unaligned(actual_cluster_count, count) };
        if count == 0 {
            return S_OK;
        }
        if !is_valid_mut_slice_range(cluster_metrics, count as usize) || max_cluster_count < count {
            return E_NOT_SUFFICIENT_BUFFER;
        }
        for (idx, c) in computed.clusters.iter().enumerate() {
            let flags = u16::from(c.can_wrap_after)
                | (u16::from(c.is_whitespace) << 1)
                | (u16::from(c.is_newline) << 2);
            let cm = DwriteClusterMetrics {
                width: c.width,
                length: c.utf16_len,
                flags,
            };
            unsafe { ptr::write_unaligned(cluster_metrics.add(idx), cm) };
        }
        S_OK
    })
    .unwrap_or(E_INVALIDARG)
}

unsafe fn dw_tl_determine_min_width_impl(this: *mut c_void, min_width: *mut f32) -> i32 {
    if !is_valid_guest_mut_ptr(min_width) {
        return E_POINTER;
    }
    with_layout(this, |tl| {
        let computed = tl.ensure_computed();
        unsafe { ptr::write_unaligned(min_width, computed.min_width) };
        S_OK
    })
    .unwrap_or(E_INVALIDARG)
}

unsafe fn dw_tl_hit_test_point_impl(
    this: *mut c_void,
    point_x: f32,
    point_y: f32,
    is_trailing_hit: *mut i32,
    is_inside: *mut i32,
    hit_metrics: *mut DwriteHitTestMetrics,
) -> i32 {
    if !is_valid_guest_mut_ptr(is_trailing_hit)
        || !is_valid_guest_mut_ptr(is_inside)
        || !is_valid_guest_mut_ptr(hit_metrics)
    {
        return E_POINTER;
    }
    if !point_x.is_finite() || !point_y.is_finite() {
        return E_INVALIDARG;
    }
    with_layout(this, |tl| {
        let text_len = tl.text_utf16.len() as u32;
        let computed = tl.ensure_computed();
        if computed.lines.is_empty() {
            unsafe {
                ptr::write_unaligned(is_trailing_hit, 0);
                ptr::write_unaligned(is_inside, 0);
                ptr::write_unaligned(hit_metrics, DwriteHitTestMetrics::default());
            }
            return S_OK;
        }
        let line_idx = computed
            .lines
            .iter()
            .position(|l| point_y < l.top + l.height)
            .unwrap_or(computed.lines.len() - 1);
        let line = &computed.lines[line_idx];
        let inside_y = point_y >= line.top && point_y <= line.top + line.height;
        let inside_x = point_x >= line.left && point_x <= line.left + line.full_width;
        unsafe { ptr::write_unaligned(is_inside, i32::from(inside_x && inside_y)) };

        // Collect non-newline clusters on this line.
        let c_start = line.cluster_start.min(computed.clusters.len());
        let c_end = line.cluster_end.min(computed.clusters.len()).max(c_start);
        let non_nl_end = if line.newline_utf16 > 0 && c_end > c_start {
            c_end - 1
        } else {
            c_end
        };
        if non_nl_end == c_start {
            unsafe {
                ptr::write_unaligned(is_trailing_hit, 0);
                ptr::write_unaligned(
                    hit_metrics,
                    DwriteHitTestMetrics {
                        text_position: line.utf16_start.min(text_len),
                        length: 0,
                        left: line.left,
                        top: line.top,
                        width: 0.0,
                        height: line.height,
                        bidi_level: 0,
                        is_text: 1,
                        is_trimmed: i32::from(line.is_trimmed),
                    },
                );
            }
            return S_OK;
        }

        let vis_end = line.visible_cluster_end.min(non_nl_end);
        let slice = if vis_end > line.cluster_start {
            &computed.clusters[line.cluster_start..vis_end]
        } else {
            &computed.clusters[line.cluster_start..non_nl_end]
        };
        let mut chosen_idx = slice.len() - 1;
        for (i, c) in slice.iter().enumerate() {
            if point_x < c.left + c.width {
                chosen_idx = i;
                break;
            }
        }
        let c = &slice[chosen_idx];
        let trailing = point_x >= c.left + c.width * 0.5;
        let abs_idx = line.cluster_start + chosen_idx;
        let on_ellipsis_or_past =
            line.is_trimmed && vis_end < non_nl_end && point_x >= line.trimming_sign_x;
        let is_trimmed_hit = line.is_trimmed
            && (on_ellipsis_or_past
                || (abs_idx >= line.visible_cluster_end
                    && line.trimmed_suffix_start.map_or(true, |s| abs_idx < s)));
        unsafe {
            ptr::write_unaligned(is_trailing_hit, i32::from(trailing));
            ptr::write_unaligned(
                hit_metrics,
                DwriteHitTestMetrics {
                    text_position: c.utf16_start,
                    length: u32::from(c.utf16_len),
                    left: c.left,
                    top: line.top,
                    width: c.width,
                    height: line.height,
                    bidi_level: 0,
                    is_text: i32::from(c.inline_object.is_none()),
                    is_trimmed: i32::from(is_trimmed_hit),
                },
            );
        }
        S_OK
    })
    .unwrap_or(E_INVALIDARG)
}

unsafe fn dw_tl_hit_test_text_pos_impl(
    this: *mut c_void,
    text_position: u32,
    is_trailing_hit: i32,
    point_x: *mut f32,
    point_y: *mut f32,
    hit_metrics: *mut DwriteHitTestMetrics,
) -> i32 {
    if !is_valid_guest_mut_ptr(point_x)
        || !is_valid_guest_mut_ptr(point_y)
        || !is_valid_guest_mut_ptr(hit_metrics)
    {
        return E_POINTER;
    }
    with_layout(this, |tl| {
        let text_len = tl.text_utf16.len() as u32;
        let computed = tl.ensure_computed();
        let write_end_fallback = |is_trimmed_val: i32, clamped_pos: u32| {
            let (x, y, h) = computed.lines.last().map_or((0.0, 0.0, 0.0), |ll| {
                (ll.left + ll.full_width, ll.top, ll.height)
            });
            unsafe {
                ptr::write_unaligned(point_x, x);
                ptr::write_unaligned(point_y, y);
                ptr::write_unaligned(
                    hit_metrics,
                    DwriteHitTestMetrics {
                        text_position: clamped_pos,
                        length: 0,
                        left: x,
                        top: y,
                        width: 0.0,
                        height: h,
                        bidi_level: 0,
                        is_text: 1,
                        is_trimmed: is_trimmed_val,
                    },
                );
            }
        };
        if computed.clusters.is_empty() || text_position >= text_len {
            write_end_fallback(0, text_len);
            return S_OK;
        }

        for line in &computed.lines {
            for (rel_i, c) in computed.clusters[line.cluster_start..line.cluster_end]
                .iter()
                .enumerate()
            {
                let c_end = c.utf16_start + u32::from(c.utf16_len);
                if text_position >= c.utf16_start && text_position < c_end {
                    let abs_i = line.cluster_start + rel_i;
                    let is_trimmed_pos = line.is_trimmed
                        && abs_i >= line.visible_cluster_end
                        && line.trimmed_suffix_start.map_or(true, |s| abs_i < s);
                    let x = if is_trailing_hit != 0 {
                        c.left + c.width
                    } else {
                        c.left
                    };
                    unsafe {
                        ptr::write_unaligned(point_x, x);
                        ptr::write_unaligned(point_y, line.top);
                        ptr::write_unaligned(
                            hit_metrics,
                            DwriteHitTestMetrics {
                                text_position: c.utf16_start,
                                length: u32::from(c.utf16_len),
                                left: c.left,
                                top: line.top,
                                width: c.width,
                                height: line.height,
                                bidi_level: 0,
                                is_text: i32::from(c.inline_object.is_none()),
                                is_trimmed: i32::from(is_trimmed_pos),
                            },
                        );
                    }
                    return S_OK;
                }
            }
        }
        // Position fell into a line removed by vertical trimming (or unmatched cluster).
        let last_trimmed = computed.lines.last().map_or(0, |l| i32::from(l.is_trimmed));
        write_end_fallback(last_trimmed, text_position.min(text_len));
        S_OK
    })
    .unwrap_or(E_INVALIDARG)
}

#[allow(clippy::too_many_arguments)]
unsafe fn dw_tl_hit_test_text_range_impl(
    this: *mut c_void,
    text_position: u32,
    text_length: u32,
    origin_x: f32,
    origin_y: f32,
    hit_metrics: *mut DwriteHitTestMetrics,
    max_count: u32,
    actual_count: *mut u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(actual_count) {
        return E_POINTER;
    }
    if !origin_x.is_finite() || !origin_y.is_finite() {
        return E_INVALIDARG;
    }
    with_layout(this, |tl| {
        let computed = tl.ensure_computed();
        let range_start = text_position;
        let range_end = text_position.saturating_add(text_length);
        let mut boxes = Vec::new();
        let line_count = computed.lines.len();
        for (line_idx, line) in computed.lines.iter().enumerate() {
            let line_end = line.utf16_start + line.utf16_len;
            let ov_start = range_start.max(line.utf16_start);
            let ov_end = range_end.min(line_end);
            let empty_caret_here = text_length == 0
                && range_start >= line.utf16_start
                && (range_start < line_end
                    || (range_start == line_end && line_idx + 1 == line_count));
            if ov_start >= ov_end && !empty_caret_here {
                continue;
            }
            let mut has_text = true;
            let mut has_trimmed = false;
            let (left, width) = if empty_caret_here {
                let caret_hit = computed.clusters[line.cluster_start..line.cluster_end]
                    .iter()
                    .enumerate()
                    .find(|(_, c)| {
                        let c_end = c.utf16_start + u32::from(c.utf16_len);
                        range_start >= c.utf16_start && range_start < c_end
                    });
                if let Some((rel_i, c)) = caret_hit {
                    let abs_i = line.cluster_start + rel_i;
                    has_text = c.inline_object.is_none();
                    has_trimmed = line.is_trimmed
                        && abs_i >= line.visible_cluster_end
                        && line.trimmed_suffix_start.map_or(true, |s| abs_i < s);
                    (c.left, 0.0)
                } else {
                    (line.left + line.full_width, 0.0)
                }
            } else {
                let mut min_x = f32::INFINITY;
                let mut max_x = f32::NEG_INFINITY;
                let mut any_text = false;
                let mut any_inline = false;
                for (rel_i, c) in computed.clusters[line.cluster_start..line.cluster_end]
                    .iter()
                    .enumerate()
                {
                    let c_end = c.utf16_start + u32::from(c.utf16_len);
                    if c_end > ov_start && c.utf16_start < ov_end {
                        min_x = min_x.min(c.left);
                        max_x = max_x.max(c.left + c.width);
                        if c.inline_object.is_some() {
                            any_inline = true;
                        } else {
                            any_text = true;
                        }
                        let abs_i = line.cluster_start + rel_i;
                        if line.is_trimmed
                            && abs_i >= line.visible_cluster_end
                            && line.trimmed_suffix_start.map_or(true, |s| abs_i < s)
                        {
                            has_trimmed = true;
                        }
                    }
                }
                if any_inline && !any_text {
                    has_text = false;
                }
                if min_x.is_finite() {
                    (min_x, (max_x - min_x).max(0.0))
                } else {
                    (line.left, 0.0)
                }
            };
            boxes.push(DwriteHitTestMetrics {
                text_position: if empty_caret_here {
                    range_start
                } else {
                    ov_start
                },
                length: if empty_caret_here {
                    0
                } else {
                    ov_end.saturating_sub(ov_start)
                },
                left: origin_x + left,
                top: origin_y + line.top,
                width,
                height: line.height,
                bidi_level: 0,
                is_text: i32::from(has_text),
                is_trimmed: i32::from(has_trimmed),
            });
        }

        let count = boxes.len() as u32;
        unsafe { ptr::write_unaligned(actual_count, count) };
        if count == 0 {
            return S_OK;
        }
        if !is_valid_mut_slice_range(hit_metrics, count as usize) || max_count < count {
            return E_NOT_SUFFICIENT_BUFFER;
        }
        for (idx, b) in boxes.into_iter().enumerate() {
            unsafe { ptr::write_unaligned(hit_metrics.add(idx), b) };
        }
        S_OK
    })
    .unwrap_or(E_INVALIDARG)
}

dwrite_com_fn!(dw_tl_set_max_width(this: *mut c_void, w: f32) -> i32 => dw_tl_set_max_width_impl);
dwrite_com_fn!(dw_tl_set_max_height(this: *mut c_void, h: f32) -> i32 => dw_tl_set_max_height_impl);
dwrite_com_fn!(dw_tl_set_font_collection(this: *mut c_void, fc: *mut c_void, r: DwriteTextRange) -> i32 => dw_tl_set_font_collection_impl);
dwrite_com_fn!(dw_tl_set_family_name(this: *mut c_void, n: *const u16, r: DwriteTextRange) -> i32 => dw_tl_set_family_name_impl);
dwrite_com_fn!(dw_tl_set_weight(this: *mut c_void, w: u32, r: DwriteTextRange) -> i32 => dw_tl_set_weight_impl);
dwrite_com_fn!(dw_tl_set_style(this: *mut c_void, st: u32, r: DwriteTextRange) -> i32 => dw_tl_set_style_impl);
dwrite_com_fn!(dw_tl_set_stretch(this: *mut c_void, sr: u32, r: DwriteTextRange) -> i32 => dw_tl_set_stretch_impl);
dwrite_com_fn!(dw_tl_set_size(this: *mut c_void, sz: f32, r: DwriteTextRange) -> i32 => dw_tl_set_size_impl);
dwrite_com_fn!(dw_tl_set_underline(this: *mut c_void, u: i32, r: DwriteTextRange) -> i32 => dw_tl_set_underline_impl);
dwrite_com_fn!(dw_tl_set_strikethrough(this: *mut c_void, s: i32, r: DwriteTextRange) -> i32 => dw_tl_set_strikethrough_impl);
dwrite_com_fn!(dw_tl_set_inline_object(this: *mut c_void, o: *mut c_void, r: DwriteTextRange) -> i32 => dw_tl_set_inline_object_impl);
dwrite_com_fn!(dw_tl_set_drawing_effect(this: *mut c_void, o: *mut c_void, r: DwriteTextRange) -> i32 => dw_tl_set_drawing_effect_impl);
dwrite_com_fn!(dw_tl_set_noop_obj(this: *mut c_void, o: *mut c_void, r: DwriteTextRange) -> i32 => dw_tl_set_noop_obj_impl);
dwrite_com_fn!(dw_tl_set_locale(this: *mut c_void, n: *const u16, r: DwriteTextRange) -> i32 => dw_tl_set_locale_impl);
dwrite_com_fn!(dw_tl_get_max_width(this: *mut c_void) -> f32 => dw_tl_get_max_width_impl);
dwrite_com_fn!(dw_tl_get_max_height(this: *mut c_void) -> f32 => dw_tl_get_max_height_impl);
dwrite_com_fn!(dw_tl_get_font_collection(this: *mut c_void, p: u32, pp: *mut *mut c_void, r: *mut DwriteTextRange) -> i32 => dw_tl_get_font_collection_impl);
dwrite_com_fn!(dw_tl_get_family_len(this: *mut c_void, p: u32, l: *mut u32, r: *mut DwriteTextRange) -> i32 => dw_tl_get_family_len_impl);
dwrite_com_fn!(dw_tl_get_family_name(this: *mut c_void, p: u32, b: *mut u16, s: u32, r: *mut DwriteTextRange) -> i32 => dw_tl_get_family_name_impl);
dwrite_com_fn!(dw_tl_get_weight(this: *mut c_void, p: u32, o: *mut u32, r: *mut DwriteTextRange) -> i32 => dw_tl_get_weight_impl);
dwrite_com_fn!(dw_tl_get_style(this: *mut c_void, p: u32, o: *mut u32, r: *mut DwriteTextRange) -> i32 => dw_tl_get_style_impl);
dwrite_com_fn!(dw_tl_get_stretch(this: *mut c_void, p: u32, o: *mut u32, r: *mut DwriteTextRange) -> i32 => dw_tl_get_stretch_impl);
dwrite_com_fn!(dw_tl_get_size(this: *mut c_void, p: u32, o: *mut f32, r: *mut DwriteTextRange) -> i32 => dw_tl_get_size_impl);
dwrite_com_fn!(dw_tl_get_underline(this: *mut c_void, p: u32, o: *mut i32, r: *mut DwriteTextRange) -> i32 => dw_tl_get_underline_impl);
dwrite_com_fn!(dw_tl_get_strikethrough(this: *mut c_void, p: u32, o: *mut i32, r: *mut DwriteTextRange) -> i32 => dw_tl_get_strikethrough_impl);
dwrite_com_fn!(dw_tl_get_inline_object(this: *mut c_void, p: u32, pp: *mut *mut c_void, r: *mut DwriteTextRange) -> i32 => dw_tl_get_inline_object_impl);
dwrite_com_fn!(dw_tl_get_drawing_effect(this: *mut c_void, p: u32, pp: *mut *mut c_void, r: *mut DwriteTextRange) -> i32 => dw_tl_get_drawing_effect_impl);
dwrite_com_fn!(dw_tl_get_null_obj(this: *mut c_void, p: u32, pp: *mut *mut c_void, r: *mut DwriteTextRange) -> i32 => dw_tl_get_null_obj_impl);
dwrite_com_fn!(dw_tl_get_locale_len(this: *mut c_void, p: u32, l: *mut u32, r: *mut DwriteTextRange) -> i32 => dw_tl_get_locale_len_impl);
dwrite_com_fn!(dw_tl_get_locale_name(this: *mut c_void, p: u32, b: *mut u16, s: u32, r: *mut DwriteTextRange) -> i32 => dw_tl_get_locale_name_impl);
dwrite_com_fn!(dw_tl_draw(this: *mut c_void, c: *mut c_void, r: *mut c_void, x: f32, y: f32) -> i32 => dw_tl_draw_impl);
dwrite_com_fn!(dw_tl_get_line_metrics(this: *mut c_void, lm: *mut DwriteLineMetrics, mc: u32, ac: *mut u32) -> i32 => dw_tl_get_line_metrics_impl);
dwrite_com_fn!(dw_tl_get_metrics(this: *mut c_void, tm: *mut DwriteTextMetrics) -> i32 => dw_tl_get_metrics_impl);
dwrite_com_fn!(dw_tl_get_overhang_metrics(this: *mut c_void, om: *mut DwriteOverhangMetrics) -> i32 => dw_tl_get_overhang_metrics_impl);
dwrite_com_fn!(dw_tl_get_cluster_metrics(this: *mut c_void, cm: *mut DwriteClusterMetrics, mc: u32, ac: *mut u32) -> i32 => dw_tl_get_cluster_metrics_impl);
dwrite_com_fn!(dw_tl_determine_min_width(this: *mut c_void, mw: *mut f32) -> i32 => dw_tl_determine_min_width_impl);
dwrite_com_fn!(dw_tl_hit_test_point(this: *mut c_void, x: f32, y: f32, tr: *mut i32, ins: *mut i32, hm: *mut DwriteHitTestMetrics) -> i32 => dw_tl_hit_test_point_impl);
dwrite_com_fn!(dw_tl_hit_test_text_pos(this: *mut c_void, tp: u32, tr: i32, x: *mut f32, y: *mut f32, hm: *mut DwriteHitTestMetrics) -> i32 => dw_tl_hit_test_text_pos_impl);
dwrite_com_fn!(dw_tl_hit_test_text_range(this: *mut c_void, tp: u32, tl: u32, ox: f32, oy: f32, hm: *mut DwriteHitTestMetrics, mc: u32, ac: *mut u32) -> i32 => dw_tl_hit_test_text_range_impl);

// ---- COM Vtables ----

fn registered_font_file_loaders() -> &'static Mutex<BTreeSet<usize>> {
    static LOADERS: OnceLock<Mutex<BTreeSet<usize>>> = OnceLock::new();
    LOADERS.get_or_init(|| Mutex::new(BTreeSet::new()))
}

unsafe fn dw_factory_reg_font_file_loader_impl(this: *mut c_void, loader: *mut c_void) -> i32 {
    if unsafe { valid_dwrite_obj(this) }.is_none() || !is_valid_guest_mut_ptr(loader) {
        return E_INVALIDARG;
    }
    let key = loader as usize;
    let inserted = registered_font_file_loaders()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(key);
    if !inserted {
        if dwrite_trace_enabled() {
            eprintln!("[dwrite] RegisterFontFileLoader(0x{key:x}) -> ALREADYREGISTERED");
        }
        return DWRITE_E_ALREADYREGISTERED;
    }
    if dwrite_trace_enabled() {
        eprintln!("[dwrite] RegisterFontFileLoader(0x{key:x}) -> S_OK");
    }
    S_OK
}

unsafe fn dw_factory_unreg_font_file_loader_impl(this: *mut c_void, loader: *mut c_void) -> i32 {
    if unsafe { valid_dwrite_obj(this) }.is_none() || !is_valid_guest_mut_ptr(loader) {
        return E_INVALIDARG;
    }
    let key = loader as usize;
    let removed = registered_font_file_loaders()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&key);
    if !removed {
        return E_INVALIDARG;
    }
    if dwrite_trace_enabled() {
        eprintln!("[dwrite] UnregisterFontFileLoader(0x{key:x}) -> S_OK");
    }
    S_OK
}

dwrite_com_fn!(dw_factory_reg_font_file_loader(t: *mut c_void, loader: *mut c_void) -> i32 => dw_factory_reg_font_file_loader_impl);
dwrite_com_fn!(dw_factory_unreg_font_file_loader(t: *mut c_void, loader: *mut c_void) -> i32 => dw_factory_unreg_font_file_loader_impl);

fn registered_font_collection_loaders() -> &'static Mutex<BTreeSet<usize>> {
    static LOADERS: OnceLock<Mutex<BTreeSet<usize>>> = OnceLock::new();
    LOADERS.get_or_init(|| Mutex::new(BTreeSet::new()))
}

unsafe fn dw_factory_reg_font_collection_loader_impl(
    this: *mut c_void,
    loader: *mut c_void,
) -> i32 {
    if unsafe { valid_dwrite_obj(this) }.is_none() || !is_valid_guest_mut_ptr(loader) {
        return E_INVALIDARG;
    }
    let key = loader as usize;
    let inserted = registered_font_collection_loaders()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(key);
    if !inserted {
        if dwrite_trace_enabled() {
            eprintln!("[dwrite] RegisterFontCollectionLoader(0x{key:x}) -> ALREADYREGISTERED");
        }
        return DWRITE_E_ALREADYREGISTERED;
    }
    if dwrite_trace_enabled() {
        eprintln!("[dwrite] RegisterFontCollectionLoader(0x{key:x}) -> S_OK");
    }
    S_OK
}

unsafe fn dw_factory_unreg_font_collection_loader_impl(
    this: *mut c_void,
    loader: *mut c_void,
) -> i32 {
    if unsafe { valid_dwrite_obj(this) }.is_none() || !is_valid_guest_mut_ptr(loader) {
        return E_INVALIDARG;
    }
    let key = loader as usize;
    let removed = registered_font_collection_loaders()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&key);
    if !removed {
        return E_INVALIDARG;
    }
    if dwrite_trace_enabled() {
        eprintln!("[dwrite] UnregisterFontCollectionLoader(0x{key:x}) -> S_OK");
    }
    S_OK
}

unsafe fn dw_factory_create_custom_font_collection_impl(
    this: *mut c_void,
    loader: *mut c_void,
    collection_key: *const c_void,
    collection_key_size: u32,
    pp_coll: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_coll) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_coll, ptr::null_mut()) };
    if unsafe { valid_dwrite_obj(this) }.is_none()
        || !is_valid_guest_mut_ptr(loader)
        || (collection_key_size > 0 && !is_valid_guest_ptr(collection_key))
    {
        return E_INVALIDARG;
    }

    #[cfg(target_arch = "x86_64")]
    type FnCreateEnum = unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        *const c_void,
        u32,
        *mut *mut c_void,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type FnCreateEnum = unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        *const c_void,
        u32,
        *mut *mut c_void,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type FnMoveNext = unsafe extern "win64" fn(*mut c_void, *mut i32) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type FnMoveNext = unsafe extern "system" fn(*mut c_void, *mut i32) -> i32;
    #[cfg(target_arch = "x86_64")]
    type FnGetCurrent = unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type FnGetCurrent = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32;
    #[cfg(target_arch = "x86_64")]
    type FnRelease = unsafe extern "win64" fn(*mut c_void) -> u32;
    #[cfg(not(target_arch = "x86_64"))]
    type FnRelease = unsafe extern "system" fn(*mut c_void) -> u32;

    let l_vtbl = unsafe { *loader.cast::<*const *const c_void>() };
    if !is_valid_guest_ptr(l_vtbl) {
        return E_INVALIDARG;
    }
    let create_enum: FnCreateEnum = unsafe { std::mem::transmute_copy(&*l_vtbl.add(3)) };
    let mut enumerator: *mut c_void = ptr::null_mut();
    let hr = unsafe {
        create_enum(
            loader,
            this,
            collection_key,
            collection_key_size,
            &mut enumerator,
        )
    };
    if hr < 0 || !is_valid_guest_mut_ptr(enumerator) {
        if dwrite_trace_enabled() {
            eprintln!("[dwrite] CreateCustomFontCollection CreateEnumeratorFromKey hr=0x{hr:08x}");
        }
        return if hr < 0 { hr } else { DWRITE_E_NOFONT };
    }

    let e_vtbl = unsafe { *enumerator.cast::<*const *const c_void>() };
    if !is_valid_guest_ptr(e_vtbl) {
        return E_INVALIDARG;
    }
    let rel_enum: FnRelease = unsafe { std::mem::transmute_copy(&*e_vtbl.add(2)) };
    let move_next: FnMoveNext = unsafe { std::mem::transmute_copy(&*e_vtbl.add(3)) };
    let get_cur: FnGetCurrent = unsafe { std::mem::transmute_copy(&*e_vtbl.add(4)) };

    let mut entries = Vec::new();
    for _ in 0..MAX_SYSTEM_FONT_FILES {
        let mut has_current = 0i32;
        let hr_next = unsafe { move_next(enumerator, &mut has_current) };
        if hr_next < 0 || has_current == 0 {
            break;
        }
        let mut ff_ptr: *mut c_void = ptr::null_mut();
        let hr_ff = unsafe { get_cur(enumerator, &mut ff_ptr) };
        if hr_ff >= 0 && is_valid_guest_mut_ptr(ff_ptr) {
            if let Some(ff_obj) = unsafe { valid_dwrite_obj(ff_ptr) } {
                if let DWritePayload::FontFile(ref state) = ff_obj.payload {
                    let face_count = state.num_faces.clamp(1, MAX_TTC_DISCOVERY_FACES);
                    for face_idx in 0..face_count {
                        if let Ok(parsed) = parse_sfnt_font(Arc::clone(&state.bytes), face_idx) {
                            entries.push(SystemFontEntry::from_sfnt(Arc::new(parsed)));
                        }
                    }
                }
            }
            let _ = unsafe { dw_release_impl(ff_ptr) };
        }
    }
    let _ = unsafe { rel_enum(enumerator) };

    if dwrite_trace_enabled() {
        eprintln!(
            "[dwrite] CreateCustomFontCollection -> {} font faces loaded",
            entries.len()
        );
    }
    let coll = FontCollectionData::from_entries(entries);
    let obj = alloc_dwrite_com(DWritePayload::FontCollection(coll));
    unsafe { ptr::write_unaligned(pp_coll, obj.cast()) };
    S_OK
}

dwrite_com_fn!(dw_factory_reg_font_collection_loader(t: *mut c_void, loader: *mut c_void) -> i32 => dw_factory_reg_font_collection_loader_impl);
dwrite_com_fn!(dw_factory_unreg_font_collection_loader(t: *mut c_void, loader: *mut c_void) -> i32 => dw_factory_unreg_font_collection_loader_impl);
dwrite_com_fn!(dw_factory_create_custom_font_collection(t: *mut c_void, loader: *mut c_void, key: *const c_void, key_sz: u32, pp: *mut *mut c_void) -> i32 => dw_factory_create_custom_font_collection_impl);

unsafe fn dw_factory_ni_17(t: *mut c_void) -> i32 {
    if dwrite_trace_enabled() {
        eprintln!("[dwrite] E_NOTIMPL Factory::GetGdiInterop (slot 17)");
    }
    unsafe { dw_not_impl_impl(t) }
}
unsafe fn dw_factory_ni_21(t: *mut c_void) -> i32 {
    if dwrite_trace_enabled() {
        eprintln!("[dwrite] E_NOTIMPL Factory::CreateTextAnalyzer (slot 21)");
    }
    unsafe { dw_not_impl_impl(t) }
}
unsafe fn dw_factory_ni_22(t: *mut c_void) -> i32 {
    if dwrite_trace_enabled() {
        eprintln!("[dwrite] E_NOTIMPL Factory::CreateNumberSubstitution (slot 22)");
    }
    unsafe { dw_not_impl_impl(t) }
}
unsafe fn dw_factory_ni_24(t: *mut c_void) -> i32 {
    if dwrite_trace_enabled() {
        eprintln!("[dwrite] E_NOTIMPL Factory1::GetEudcFontCollection (slot 24)");
    }
    unsafe { dw_not_impl_impl(t) }
}

dwrite_com_fn!(dw_f_ni_17(t: *mut c_void) -> i32 => dw_factory_ni_17);
dwrite_com_fn!(dw_f_ni_21(t: *mut c_void) -> i32 => dw_factory_ni_21);
dwrite_com_fn!(dw_f_ni_22(t: *mut c_void) -> i32 => dw_factory_ni_22);
dwrite_com_fn!(dw_f_ni_24(t: *mut c_void) -> i32 => dw_factory_ni_24);

fn factory_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 48]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            dw_query_interface as *const () as usize, // 0 QueryInterface
            dw_add_ref as *const () as usize,         // 1 AddRef
            dw_release as *const () as usize,         // 2 Release
            dw_factory_get_sys_collection as *const () as usize, // 3 GetSystemFontCollection
            dw_factory_create_custom_font_collection as *const () as usize, // 4 CreateCustomFontCollection
            dw_factory_reg_font_collection_loader as *const () as usize, // 5 RegisterFontCollectionLoader
            dw_factory_unreg_font_collection_loader as *const () as usize, // 6 UnregisterFontCollectionLoader
            dw_factory_create_font_file_ref as *const () as usize, // 7 CreateFontFileReference
            dw_factory_create_custom_font_file_ref as *const () as usize, // 8 CreateCustomFontFileReference
            dw_factory_create_font_face as *const () as usize,            // 9 CreateFontFace
            dw_factory_create_rendering_params as *const () as usize, // 10 CreateRenderingParams
            dw_factory_create_monitor_rendering_params as *const () as usize, // 11 CreateMonitorRenderingParams
            dw_factory_create_custom_rendering_params as *const () as usize, // 12 CreateCustomRenderingParams
            dw_factory_reg_font_file_loader as *const () as usize, // 13 RegisterFontFileLoader
            dw_factory_unreg_font_file_loader as *const () as usize, // 14 UnregisterFontFileLoader
            dw_factory_create_text_format as *const () as usize,   // 15 CreateTextFormat
            dw_factory_create_typography as *const () as usize,    // 16 CreateTypography
            dw_f_ni_17 as *const () as usize,                      // 17 GetGdiInterop
            dw_factory_create_text_layout as *const () as usize,   // 18 CreateTextLayout
            dw_factory_create_gdi_text_layout as *const () as usize, // 19 CreateGdiCompatibleTextLayout
            dw_factory_create_ellipsis as *const () as usize, // 20 CreateEllipsisTrimmingSign
            dw_f_ni_21 as *const () as usize,                 // 21 CreateTextAnalyzer
            dw_f_ni_22 as *const () as usize,                 // 22 CreateNumberSubstitution
            dw_factory_create_glyph_run_analysis as *const () as usize, // 23 CreateGlyphRunAnalysis
            dw_f_ni_24 as *const () as usize,                 // 24 Factory1::GetEudcFontCollection
            dw_factory1_create_custom_rendering_params as *const () as usize, // 25 Factory1::CreateCustomRenderingParams
            dw_factory2_get_sys_font_fallback as *const () as usize, // 26 Factory2::GetSystemFontFallback
            dw_factory2_create_font_fallback_builder as *const () as usize, // 27 Factory2::CreateFontFallbackBuilder
            dw_factory2_translate_color_glyph_run as *const () as usize, // 28 Factory2::TranslateColorGlyphRun
            dw_factory2_create_custom_rendering_params as *const () as usize, // 29 Factory2::CreateCustomRenderingParams
            dw_factory2_create_glyph_run_analysis as *const () as usize, // 30 Factory2::CreateGlyphRunAnalysis
            dw_factory2_create_glyph_run_analysis as *const () as usize, // 31 Factory3::CreateGlyphRunAnalysis
            dw_factory2_create_custom_rendering_params as *const () as usize, // 32 Factory3::CreateCustomRenderingParams
            // MSVC C++ overload ordering within IDWriteFactory3 places the second declared
            // CreateFontFaceReference (IDWriteFontFile*) before the first (WCHAR const*).
            dw_factory3_create_font_face_ref_file as *const () as usize, // 33 Factory3::CreateFontFaceReference(IDWriteFontFile*)
            dw_factory3_create_font_face_ref_path as *const () as usize, // 34 Factory3::CreateFontFaceReference(WCHAR const*)
            dw_factory3_get_sys_font_set as *const () as usize, // 35 Factory3::GetSystemFontSet
            dw_factory3_create_font_set_builder as *const () as usize, // 36 Factory3::CreateFontSetBuilder
            dw_factory3_create_font_collection_from_font_set as *const () as usize, // 37 Factory3::CreateFontCollectionFromFontSet
            dw_factory3_get_sys_collection as *const () as usize, // 38 Factory3::GetSystemFontCollection
            dw_factory3_get_font_download_queue as *const () as usize, // 39 Factory3::GetFontDownloadQueue
            dw_factory4_translate_color_glyph_run as *const () as usize, // 40 Factory4::TranslateColorGlyphRun
            // MSVC C++ overload ordering within IDWriteFactory4 places the second declared
            // ComputeGlyphOrigins (3-arg) before the first (5-arg).
            dw_factory4_compute_glyph_origins_simple as *const () as usize, // 41 Factory4::ComputeGlyphOrigins(simple)
            dw_factory4_compute_glyph_origins_full as *const () as usize, // 42 Factory4::ComputeGlyphOrigins(full)
            dw_factory3_create_font_set_builder as *const () as usize, // 43 Factory5::CreateFontSetBuilder (IDWriteFontSetBuilder1)
            dw_factory5_create_in_memory_font_file_loader as *const () as usize, // 44 Factory5::CreateInMemoryFontFileLoader
            dw_factory5_create_http_font_file_loader as *const () as usize, // 45 Factory5::CreateHttpFontFileLoader
            dw_factory5_analyze_container_type as *const () as usize, // 46 Factory5::AnalyzeContainerType
            dw_factory5_unpack_font_file as *const () as usize,       // 47 Factory5::UnpackFontFile
        ]
    });
    table.as_ptr().cast()
}

fn font_fallback_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 4]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            dw_query_interface as *const () as usize,         // 0
            dw_add_ref as *const () as usize,                 // 1
            dw_release as *const () as usize,                 // 2
            dw_fallback_map_characters as *const () as usize, // 3 MapCharacters
        ]
    });
    table.as_ptr().cast()
}

fn font_fallback_builder_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 6]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            dw_query_interface as *const () as usize,          // 0
            dw_add_ref as *const () as usize,                  // 1
            dw_release as *const () as usize,                  // 2
            dw_ffb_add_mapping as *const () as usize,          // 3 AddMapping
            dw_ffb_add_mappings as *const () as usize,         // 4 AddMappings
            dw_ffb_create_font_fallback as *const () as usize, // 5 CreateFontFallback
        ]
    });
    table.as_ptr().cast()
}

fn font_set_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 13]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            dw_query_interface as *const () as usize,       // 0
            dw_add_ref as *const () as usize,               // 1
            dw_release as *const () as usize,               // 2
            dw_fs_get_font_count as *const () as usize,     // 3 GetFontCount
            dw_fs_get_font_face_ref as *const () as usize,  // 4 GetFontFaceReference
            dw_fs_find_font_face_ref as *const () as usize, // 5 FindFontFaceReference
            dw_fs_find_font_face as *const () as usize,     // 6 FindFontFace
            // MSVC C++ overload ordering within IDWriteFontSet reverses GetPropertyValues
            // (3rd -> slot 7, 2nd -> slot 8, 1st -> slot 9) and GetMatchingFonts (2nd -> 11, 1st -> 12).
            dw_fs_get_prop_values_all as *const () as usize, // 7 GetPropertyValues(id, ppStringList)
            dw_fs_get_prop_values_locale as *const () as usize, // 8 GetPropertyValues(id, locales, ppStringList)
            dw_fs_get_prop_values_index as *const () as usize, // 9 GetPropertyValues(idx, id, exists, ppLocalizedStrings)
            dw_fs_get_prop_occurrence_count as *const () as usize, // 10 GetPropertyOccurrenceCount
            dw_fs_get_matching_fonts_family as *const () as usize, // 11 GetMatchingFonts(family, w, sr, st, ppSet)
            dw_fs_get_matching_fonts_props as *const () as usize, // 12 GetMatchingFonts(props, count, ppSet)
        ]
    });
    table.as_ptr().cast()
}

fn font_set_builder_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 8]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            dw_query_interface as *const () as usize, // 0
            dw_add_ref as *const () as usize,         // 1
            dw_release as *const () as usize,         // 2
            // MSVC C++ overload ordering reverses AddFontFaceReference (2nd -> slot 3, 1st -> slot 4).
            dw_fsb_add_font_face_ref_props as *const () as usize, // 3 AddFontFaceReference(ref, props, count)
            dw_fsb_add_font_face_ref as *const () as usize,       // 4 AddFontFaceReference(ref)
            dw_fsb_add_font_set as *const () as usize,            // 5 AddFontSet
            dw_fsb_create_font_set as *const () as usize,         // 6 CreateFontSet
            dw_fsb1_add_font_file as *const () as usize,          // 7 Builder1::AddFontFile
        ]
    });
    table.as_ptr().cast()
}

fn font_face_ref_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 17]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            dw_query_interface as *const () as usize,                // 0
            dw_add_ref as *const () as usize,                        // 1
            dw_release as *const () as usize,                        // 2
            dw_ffr_create_font_face as *const () as usize,           // 3 CreateFontFace
            dw_ffr_create_font_face_with_sims as *const () as usize, // 4 CreateFontFaceWithSimulations
            dw_ffr_equals as *const () as usize,                     // 5 Equals
            dw_ffr_get_face_index as *const () as usize,             // 6 GetFontFaceIndex
            dw_ffr_get_simulations as *const () as usize,            // 7 GetSimulations
            dw_ffr_get_font_file as *const () as usize,              // 8 GetFontFile
            dw_ffr_get_file_size as *const () as usize,              // 9 GetLocalFileSize
            dw_ffr_get_file_size as *const () as usize,              // 10 GetFileSize
            dw_ffr_get_file_time as *const () as usize,              // 11 GetFileTime
            dw_ffr_get_locality as *const () as usize,               // 12 GetLocality
            dw_ffr_enqueue_noop as *const () as usize, // 13 EnqueueFontDownloadRequest
            dw_ffr_enqueue_chars as *const () as usize, // 14 EnqueueCharacterDownloadRequest
            dw_ffr_enqueue_glyphs as *const () as usize, // 15 EnqueueGlyphDownloadRequest
            dw_ffr_enqueue_fragment as *const () as usize, // 16 EnqueueFileFragmentDownloadRequest
        ]
    });
    table.as_ptr().cast()
}

fn in_memory_font_file_loader_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 6]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            dw_query_interface as *const () as usize,            // 0
            dw_add_ref as *const () as usize,                    // 1
            dw_release as *const () as usize,                    // 2
            dw_imffl_create_stream as *const () as usize,        // 3 CreateStreamFromKey
            dw_imffl_create_in_memory_ref as *const () as usize, // 4 CreateInMemoryFontFileReference
            dw_imffl_get_file_count as *const () as usize,       // 5 GetFileCount
        ]
    });
    table.as_ptr().cast()
}

fn string_list_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 8]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            dw_query_interface as *const () as usize,   // 0
            dw_add_ref as *const () as usize,           // 1
            dw_release as *const () as usize,           // 2
            dw_sl_get_count as *const () as usize,      // 3 GetCount
            dw_sl_get_locale_len as *const () as usize, // 4 GetLocaleNameLength
            dw_sl_get_locale as *const () as usize,     // 5 GetLocaleName
            dw_sl_get_string_len as *const () as usize, // 6 GetStringLength
            dw_sl_get_string as *const () as usize,     // 7 GetString
        ]
    });
    table.as_ptr().cast()
}

fn font_download_queue_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 9]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            dw_query_interface as *const () as usize,          // 0
            dw_add_ref as *const () as usize,                  // 1
            dw_release as *const () as usize,                  // 2
            dw_fdq_add_listener as *const () as usize,         // 3 AddListener
            dw_fdq_remove_listener as *const () as usize,      // 4 RemoveListener
            dw_fdq_is_empty as *const () as usize,             // 5 IsEmpty
            dw_fdq_begin_download as *const () as usize,       // 6 BeginDownload
            dw_fdq_cancel_download as *const () as usize,      // 7 CancelDownload
            dw_fdq_get_generation_count as *const () as usize, // 8 GetGenerationCount
        ]
    });
    table.as_ptr().cast()
}

fn font_collection_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 9]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            dw_query_interface as *const () as usize,       // 0
            dw_add_ref as *const () as usize,               // 1
            dw_release as *const () as usize,               // 2
            dw_fc_get_family_count as *const () as usize,   // 3 GetFontFamilyCount
            dw_fc_get_family as *const () as usize,         // 4 GetFontFamily
            dw_fc_find_family_name as *const () as usize,   // 5 FindFamilyName
            dw_fc_get_font_from_face as *const () as usize, // 6 GetFontFromFontFace
            dw_fc1_get_font_set as *const () as usize,      // 7 Collection1::GetFontSet
            dw_fc_get_family as *const () as usize,         // 8 Collection1::GetFontFamily
        ]
    });
    table.as_ptr().cast()
}

fn font_list_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 6]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            dw_query_interface as *const () as usize,   // 0
            dw_add_ref as *const () as usize,           // 1
            dw_release as *const () as usize,           // 2
            dw_fl_get_collection as *const () as usize, // 3 GetFontCollection
            dw_fl_get_font_count as *const () as usize, // 4 GetFontCount
            dw_fl_get_font as *const () as usize,       // 5 GetFont
        ]
    });
    table.as_ptr().cast()
}

fn font_family_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 12]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            dw_query_interface as *const () as usize,             // 0
            dw_add_ref as *const () as usize,                     // 1
            dw_release as *const () as usize,                     // 2
            dw_fl_get_collection as *const () as usize,           // 3 GetFontCollection
            dw_fl_get_font_count as *const () as usize,           // 4 GetFontCount
            dw_fl_get_font as *const () as usize,                 // 5 GetFont
            dw_fam_get_family_names as *const () as usize,        // 6 GetFamilyNames
            dw_fam_get_first_matching_font as *const () as usize, // 7 GetFirstMatchingFont
            dw_fam_get_matching_fonts as *const () as usize,      // 8 GetMatchingFonts
            dw_fam1_get_font_locality as *const () as usize,      // 9 Family1::GetFontLocality
            dw_fl_get_font as *const () as usize,                 // 10 Family1::GetFont
            dw_fam1_get_font_face_ref as *const () as usize, // 11 Family1::GetFontFaceReference
        ]
    });
    table.as_ptr().cast()
}

fn font_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 14]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            dw_query_interface as *const () as usize,       // 0
            dw_add_ref as *const () as usize,               // 1
            dw_release as *const () as usize,               // 2
            dw_font_get_family as *const () as usize,       // 3 GetFontFamily
            dw_font_get_weight as *const () as usize,       // 4 GetWeight
            dw_font_get_stretch as *const () as usize,      // 5 GetStretch
            dw_font_get_style as *const () as usize,        // 6 GetStyle
            dw_font_is_symbol as *const () as usize,        // 7 IsSymbolFont
            dw_font_get_face_names as *const () as usize,   // 8 GetFaceNames
            dw_font_get_info_strings as *const () as usize, // 9 GetInformationalStrings
            dw_font_get_simulations as *const () as usize,  // 10 GetSimulations
            dw_font_get_metrics as *const () as usize,      // 11 GetMetrics
            dw_font_has_character as *const () as usize,    // 12 HasCharacter
            dw_font_create_font_face as *const () as usize, // 13 CreateFontFace
        ]
    });
    table.as_ptr().cast()
}

fn localized_strings_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 9]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            dw_query_interface as *const () as usize,   // 0
            dw_add_ref as *const () as usize,           // 1
            dw_release as *const () as usize,           // 2
            dw_ls_get_count as *const () as usize,      // 3 GetCount
            dw_ls_find_locale as *const () as usize,    // 4 FindLocaleName
            dw_ls_get_locale_len as *const () as usize, // 5 GetLocaleNameLength
            dw_ls_get_locale as *const () as usize,     // 6 GetLocaleName
            dw_ls_get_string_len as *const () as usize, // 7 GetStringLength
            dw_ls_get_string as *const () as usize,     // 8 GetString
        ]
    });
    table.as_ptr().cast()
}

fn font_file_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 6]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            dw_query_interface as *const () as usize, // 0
            dw_add_ref as *const () as usize,         // 1
            dw_release as *const () as usize,         // 2
            dw_ff_get_ref_key as *const () as usize,  // 3 GetReferenceKey
            dw_ff_get_loader as *const () as usize,   // 4 GetLoader
            dw_ff_analyze as *const () as usize,      // 5 Analyze
        ]
    });
    table.as_ptr().cast()
}

fn font_file_loader_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 7]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            dw_query_interface as *const () as usize,         // 0
            dw_add_ref as *const () as usize,                 // 1
            dw_release as *const () as usize,                 // 2
            dw_ffl_create_stream as *const () as usize,       // 3 CreateStreamFromKey
            dw_ffl_get_file_path_len as *const () as usize,   // 4 GetFilePathLengthFromKey
            dw_ffl_get_file_path as *const () as usize,       // 5 GetFilePathFromKey
            dw_ffl_get_last_write_time as *const () as usize, // 6 GetLastWriteTimeFromKey
        ]
    });
    table.as_ptr().cast()
}

fn font_file_stream_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 7]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            dw_query_interface as *const () as usize,         // 0
            dw_add_ref as *const () as usize,                 // 1
            dw_release as *const () as usize,                 // 2
            dw_ffs_read_fragment as *const () as usize,       // 3 ReadFileFragment
            dw_ffs_release_fragment as *const () as usize,    // 4 ReleaseFileFragment
            dw_ffs_get_file_size as *const () as usize,       // 5 GetFileSize
            dw_ffs_get_last_write_time as *const () as usize, // 6 GetLastWriteTime
        ]
    });
    table.as_ptr().cast()
}

fn font_face_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 49]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            dw_query_interface as *const () as usize,               // 0
            dw_add_ref as *const () as usize,                       // 1
            dw_release as *const () as usize,                       // 2
            dw_face_get_type as *const () as usize,                 // 3 GetType
            dw_face_get_files as *const () as usize,                // 4 GetFiles
            dw_face_get_index as *const () as usize,                // 5 GetIndex
            dw_face_get_simulations as *const () as usize,          // 6 GetSimulations
            dw_face_is_symbol as *const () as usize,                // 7 IsSymbolFont
            dw_face_get_metrics as *const () as usize,              // 8 GetMetrics
            dw_face_get_glyph_count as *const () as usize,          // 9 GetGlyphCount
            dw_face_get_design_glyph_metrics as *const () as usize, // 10 GetDesignGlyphMetrics
            dw_face_get_glyph_indices as *const () as usize,        // 11 GetGlyphIndices
            dw_face_try_get_font_table as *const () as usize,       // 12 TryGetFontTable
            dw_face_release_font_table as *const () as usize,       // 13 ReleaseFontTable
            dw_face_get_glyph_run_outline as *const () as usize,    // 14 GetGlyphRunOutline
            dw_face_get_rec_rendering_mode as *const () as usize, // 15 GetRecommendedRenderingMode
            dw_face_get_gdi_metrics as *const () as usize,        // 16 GetGdiCompatibleMetrics
            dw_face_get_gdi_glyph_metrics as *const () as usize,  // 17 GetGdiCompatibleGlyphMetrics
            dw_face1_get_metrics as *const () as usize,           // 18 Face1::GetMetrics
            dw_face1_get_gdi_metrics as *const () as usize, // 19 Face1::GetGdiCompatibleMetrics
            dw_face1_get_caret_metrics as *const () as usize, // 20 Face1::GetCaretMetrics
            dw_face1_get_unicode_ranges as *const () as usize, // 21 Face1::GetUnicodeRanges
            dw_face1_is_monospaced as *const () as usize,   // 22 Face1::IsMonospacedFont
            dw_face1_get_design_glyph_advances as *const () as usize, // 23 Face1::GetDesignGlyphAdvances
            dw_face1_get_gdi_glyph_advances as *const () as usize, // 24 Face1::GetGdiCompatibleGlyphAdvances
            dw_face1_get_kerning_adjustments as *const () as usize, // 25 Face1::GetKerningPairAdjustments
            dw_face1_has_kerning_pairs as *const () as usize,       // 26 Face1::HasKerningPairs
            dw_face1_get_rec_rendering_mode as *const () as usize, // 27 Face1::GetRecommendedRenderingMode
            dw_face1_get_vertical_glyph_variants as *const () as usize, // 28 Face1::GetVerticalGlyphVariants
            dw_face1_has_vertical_glyph_variants as *const () as usize, // 29 Face1::HasVerticalGlyphVariants
            dw_face2_is_color_font as *const () as usize,               // 30 Face2::IsColorFont
            dw_face2_get_color_palette_count as *const () as usize, // 31 Face2::GetColorPaletteCount
            dw_face2_get_palette_entry_count as *const () as usize, // 32 Face2::GetPaletteEntryCount
            dw_face2_get_palette_entries as *const () as usize,     // 33 Face2::GetPaletteEntries
            dw_face2_get_rec_rendering_mode as *const () as usize, // 34 Face2::GetRecommendedRenderingMode
            dw_face3_get_font_face_ref as *const () as usize,      // 35 Face3::GetFontFaceReference
            dw_face3_get_panose as *const () as usize,             // 36 Face3::GetPanose
            dw_face3_get_weight as *const () as usize,             // 37 Face3::GetWeight
            dw_face3_get_stretch as *const () as usize,            // 38 Face3::GetStretch
            dw_face3_get_style as *const () as usize,              // 39 Face3::GetStyle
            dw_face3_get_family_names as *const () as usize,       // 40 Face3::GetFamilyNames
            dw_face3_get_face_names as *const () as usize,         // 41 Face3::GetFaceNames
            dw_face3_get_info_strings as *const () as usize, // 42 Face3::GetInformationalStrings
            dw_face3_has_character as *const () as usize,    // 43 Face3::HasCharacter
            dw_face2_get_rec_rendering_mode as *const () as usize, // 44 Face3::GetRecommendedRenderingMode
            dw_face3_is_local_char as *const () as usize,          // 45 Face3::IsCharacterLocal
            dw_face3_is_local_glyph as *const () as usize,         // 46 Face3::IsGlyphLocal
            dw_face3_are_chars_local as *const () as usize,        // 47 Face3::AreCharactersLocal
            dw_face3_are_glyphs_local as *const () as usize,       // 48 Face3::AreGlyphsLocal
        ]
    });
    table.as_ptr().cast()
}

fn rendering_params_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 11]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            dw_query_interface as *const () as usize,           // 0
            dw_add_ref as *const () as usize,                   // 1
            dw_release as *const () as usize,                   // 2
            dw_rp_get_gamma as *const () as usize,              // 3
            dw_rp_get_contrast as *const () as usize,           // 4
            dw_rp_get_cleartype as *const () as usize,          // 5
            dw_rp_get_geom as *const () as usize,               // 6
            dw_rp_get_mode as *const () as usize,               // 7
            dw_rp_get_grayscale_contrast as *const () as usize, // 8 Params1::GetGrayscaleEnhancedContrast
            dw_rp_get_grid_fit_mode as *const () as usize,      // 9 Params2::GetGridFitMode
            dw_rp_get_mode1 as *const () as usize,              // 10 Params3::GetRenderingMode1
        ]
    });
    table.as_ptr().cast()
}

fn glyph_run_analysis_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 6]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            dw_query_interface as *const () as usize,
            dw_add_ref as *const () as usize,
            dw_release as *const () as usize,
            dw_gra_get_alpha_texture_bounds as *const () as usize, // 3 GetAlphaTextureBounds
            dw_gra_create_alpha_texture as *const () as usize,     // 4 CreateAlphaTexture
            dw_gra_get_alpha_blend_params as *const () as usize,   // 5 GetAlphaBlendParams
        ]
    });
    table.as_ptr().cast()
}

/// Extracted positioned glyph run ready for CPU rasterization in `d2d1_com.rs`.
pub(crate) struct ExtractedGlyphRun {
    pub font: Arc<SfntFont>,
    pub font_em_size: f32,
    pub baseline_x: f32,
    pub baseline_y: f32,
    pub glyph_indices: Vec<u16>,
    pub glyph_advances: Vec<f32>,
    pub glyph_offsets: Vec<DwriteGlyphOffset>,
    pub fallback_chars: Vec<Option<char>>,
    pub is_sideways: bool,
    pub oblique_sim: bool,
    /// Optional per-run `ID2D1Brush*` drawing effect held alive by the source `TextLayoutState`.
    pub drawing_effect: Option<usize>,
}

fn decode_utf16_cluster(units: &[u16], start: usize, len: usize) -> Option<char> {
    let u0 = *units.get(start)?;
    if len >= 2 && (0xD800..=0xDBFF).contains(&u0) {
        let u1 = *units.get(start + 1)?;
        if (0xDC00..=0xDFFF).contains(&u1) {
            let hi = u32::from(u0 - 0xD800);
            let lo = u32::from(u1 - 0xDC00);
            return char::from_u32(0x1_0000 + ((hi << 10) | lo));
        }
    }
    char::from_u32(u32::from(u0))
}

/// Extracted text decoration rectangle (underline or strikethrough) ready for CPU rasterization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ExtractedTextDecoration {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub thickness: f32,
    /// Optional per-range `ID2D1Brush*` drawing effect held alive by the source `TextLayoutState`.
    pub drawing_effect: Option<usize>,
}

/// Extracted positioned glyph runs and decorations for a laid-out text block.
pub(crate) struct ExtractedTextLayout {
    pub runs: Vec<ExtractedGlyphRun>,
    pub decorations: Vec<ExtractedTextDecoration>,
}

fn push_or_extend_decoration(
    list: &mut Vec<ExtractedTextDecoration>,
    x: f32,
    y: f32,
    width: f32,
    thickness: f32,
    drawing_effect: Option<usize>,
) {
    if width <= 0.0 || thickness <= 0.0 {
        return;
    }
    if let Some(last) = list.last_mut() {
        let same_row = (last.y - y).abs() < 1e-3 && (last.thickness - thickness).abs() < 1e-3;
        let adjacent = (last.x + last.width - x).abs() < 0.25;
        let same_eff = last.drawing_effect == drawing_effect;
        if same_row && adjacent && same_eff {
            last.width += width;
            return;
        }
    }
    list.push(ExtractedTextDecoration {
        x,
        y,
        width,
        thickness,
        drawing_effect,
    });
}

fn extract_layout_from_state(
    tl: &mut TextLayoutState,
    origin_x: f32,
    origin_y: f32,
) -> ExtractedTextLayout {
    let has_overrides = !tl.overrides.is_empty();
    let _default_size = tl.format.font_size;
    let ellipsis_info = tl.format.trimming_sign.as_ref().and_then(|s| {
        let obj = unsafe { valid_dwrite_obj(s.as_ptr()) }?;
        if let DWritePayload::InlineObject(_, Some(ref info)) = obj.payload {
            Some(info.clone())
        } else {
            None
        }
    });
    let computed = tl.ensure_computed().clone();
    let mut runs = Vec::new();
    let mut decorations = Vec::new();

    for line in &computed.lines {
        let base_y = origin_y + line.top + line.baseline;
        let content_end = if line.newline_utf16 > 0 && line.cluster_end > line.cluster_start {
            line.cluster_end - 1
        } else {
            line.cluster_end
        };
        let vis_end = line.visible_cluster_end.min(content_end);
        let emit_slice = |runs: &mut Vec<ExtractedGlyphRun>,
                          decorations: &mut Vec<ExtractedTextDecoration>,
                          clusters_slice: &[LayoutCluster],
                          start_x: f32| {
            let mut cur_x = start_x;
            let mut current: Option<ExtractedGlyphRun> = None;

            for c in clusters_slice {
                if c.is_newline {
                    continue;
                }
                if c.inline_object.is_some() {
                    if let Some(prev) = current.take() {
                        runs.push(prev);
                    }
                    cur_x += c.width;
                    continue;
                }
                let (font, em_size) = (Arc::clone(&c.font), c.font_size);
                let (underline, strikethrough) = if has_overrides {
                    tl.effective_decorations_at(c.utf16_start)
                } else {
                    (false, false)
                };
                let drawing_effect = if has_overrides {
                    tl.effective_drawing_effect_at(c.utf16_start)
                        .map(|r| r.as_ptr() as usize)
                        .filter(|&p| p != 0)
                } else {
                    None
                };
                if underline || strikethrough {
                    let scale = em_size / f32::from(font.units_per_em.max(1));
                    if underline {
                        let uy = base_y - f32::from(font.metrics.underline_position) * scale;
                        let ut = (f32::from(font.metrics.underline_thickness) * scale).max(1.0);
                        push_or_extend_decoration(
                            decorations,
                            cur_x,
                            uy,
                            c.width,
                            ut,
                            drawing_effect,
                        );
                    }
                    if strikethrough {
                        let sy = base_y - f32::from(font.metrics.strikethrough_position) * scale;
                        let st = (f32::from(font.metrics.strikethrough_thickness) * scale).max(1.0);
                        push_or_extend_decoration(
                            decorations,
                            cur_x,
                            sy,
                            c.width,
                            st,
                            drawing_effect,
                        );
                    }
                }
                let ch = decode_utf16_cluster(
                    &tl.text_utf16,
                    c.utf16_start as usize,
                    usize::from(c.utf16_len),
                );
                let same_run = current.as_ref().is_some_and(|r| {
                    Arc::ptr_eq(&r.font, &font)
                        && (r.font_em_size - em_size).abs() < 1e-4
                        && r.oblique_sim == c.oblique_sim
                        && r.drawing_effect == drawing_effect
                });
                if !same_run {
                    if let Some(prev) = current.take() {
                        runs.push(prev);
                    }
                    current = Some(ExtractedGlyphRun {
                        font,
                        font_em_size: em_size,
                        baseline_x: cur_x,
                        baseline_y: base_y,
                        glyph_indices: Vec::new(),
                        glyph_advances: Vec::new(),
                        glyph_offsets: Vec::new(),
                        fallback_chars: Vec::new(),
                        is_sideways: false,
                        oblique_sim: c.oblique_sim,
                        drawing_effect,
                    });
                }
                if let Some(ref mut r) = current {
                    r.glyph_indices.push(c.glyph_id);
                    r.glyph_advances.push(c.width);
                    r.glyph_offsets.push(DwriteGlyphOffset::default());
                    r.fallback_chars.push(ch);
                }
                cur_x += c.width;
            }
            if let Some(last) = current.take() {
                runs.push(last);
            }
        };

        emit_slice(
            &mut runs,
            &mut decorations,
            &computed.clusters[line.cluster_start..vis_end],
            origin_x + line.left,
        );
        if line.is_trimmed {
            if let Some(ref info) = ellipsis_info {
                runs.push(ExtractedGlyphRun {
                    font: Arc::clone(&info.font),
                    font_em_size: info.font_size,
                    baseline_x: origin_x + line.trimming_sign_x,
                    baseline_y: base_y,
                    glyph_indices: vec![info.glyph_id; info.glyph_count],
                    glyph_advances: vec![info.advance; info.glyph_count],
                    glyph_offsets: vec![DwriteGlyphOffset::default(); info.glyph_count],
                    fallback_chars: vec![info.fallback_char; info.glyph_count],
                    is_sideways: false,
                    oblique_sim: false,
                    drawing_effect: None,
                });
            }
        }
        if let Some(s_start) = line.trimmed_suffix_start {
            if s_start < content_end {
                emit_slice(
                    &mut runs,
                    &mut decorations,
                    &computed.clusters[s_start..content_end],
                    origin_x + line.trimmed_suffix_x,
                );
            }
        }
    }

    ExtractedTextLayout { runs, decorations }
}

/// Safely extracts positioned glyph runs and decorations from an `IDWriteTextLayout` COM pointer.
pub(crate) unsafe fn extract_text_layout_runs(
    text_layout: *mut c_void,
    origin_x: f32,
    origin_y: f32,
) -> Option<ExtractedTextLayout> {
    with_layout(text_layout, |tl| {
        extract_layout_from_state(tl, origin_x, origin_y)
    })
}

/// Creates a transient layout from an `IDWriteTextFormat` COM pointer and UTF-16 slice,
/// returning positioned glyph runs and decorations ready for rasterization.
pub(crate) unsafe fn layout_text_format_runs(
    text_format: *mut c_void,
    text_utf16: &[u16],
    origin_x: f32,
    origin_y: f32,
    max_width: f32,
    max_height: f32,
) -> Option<ExtractedTextLayout> {
    if text_utf16.len() > DWRITE_MAX_TEXT_UNITS {
        return None;
    }
    let fmt = with_format_ref(text_format, |f| f.clone())?;
    let mut tl = TextLayoutState {
        text_utf16: text_utf16.to_vec(),
        format: fmt,
        max_width,
        max_height,
        overrides: Vec::new(),
        cached: None,
    };
    Some(extract_layout_from_state(&mut tl, origin_x, origin_y))
}

/// Safely returns the simulation bitmask for an `IDWriteFontFace` COM pointer.
pub(crate) unsafe fn font_face_simulations(font_face: *mut c_void) -> u32 {
    if oblique_draw_faces()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains(&(font_face as usize))
    {
        0x0002
    } else {
        0
    }
}

/// Safely extracts the underlying `SfntFont` from an `IDWriteFontFace` COM pointer.
pub(crate) unsafe fn font_face_sfnt(font_face: *mut c_void) -> Option<Arc<SfntFont>> {
    let obj = unsafe { valid_dwrite_obj(font_face) }?;
    match obj.payload {
        DWritePayload::FontFace(ref sfnt) => Some(Arc::clone(sfnt)),
        _ => None,
    }
}

fn typography_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 6]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            dw_query_interface as *const () as usize,
            dw_add_ref as *const () as usize,
            dw_release as *const () as usize,
            dw_typo_add_feature as *const () as usize,
            dw_typo_get_count as *const () as usize,
            dw_typo_get_feature as *const () as usize,
        ]
    });
    table.as_ptr().cast()
}

fn inline_object_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 7]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            dw_query_interface as *const () as usize,
            dw_add_ref as *const () as usize,
            dw_release as *const () as usize,
            dw_io_draw as *const () as usize,
            dw_io_get_metrics as *const () as usize,
            dw_io_get_overhang as *const () as usize,
            dw_io_get_break_cond as *const () as usize,
        ]
    });
    table.as_ptr().cast()
}

fn text_format_slots() -> [usize; 28] {
    [
        dw_query_interface as *const () as usize,        // 0
        dw_add_ref as *const () as usize,                // 1
        dw_release as *const () as usize,                // 2
        dw_tf_set_text_align as *const () as usize,      // 3 SetTextAlignment
        dw_tf_set_para_align as *const () as usize,      // 4 SetParagraphAlignment
        dw_tf_set_word_wrap as *const () as usize,       // 5 SetWordWrapping
        dw_tf_set_reading_dir as *const () as usize,     // 6 SetReadingDirection
        dw_tf_set_flow_dir as *const () as usize,        // 7 SetFlowDirection
        dw_tf_set_tab_stop as *const () as usize,        // 8 SetIncrementalTabStop
        dw_tf_set_trimming as *const () as usize,        // 9 SetTrimming
        dw_tf_set_line_spacing as *const () as usize,    // 10 SetLineSpacing
        dw_tf_get_text_align as *const () as usize,      // 11 GetTextAlignment
        dw_tf_get_para_align as *const () as usize,      // 12 GetParagraphAlignment
        dw_tf_get_word_wrap as *const () as usize,       // 13 GetWordWrapping
        dw_tf_get_reading_dir as *const () as usize,     // 14 GetReadingDirection
        dw_tf_get_flow_dir as *const () as usize,        // 15 GetFlowDirection
        dw_tf_get_tab_stop as *const () as usize,        // 16 GetIncrementalTabStop
        dw_tf_get_trimming as *const () as usize,        // 17 GetTrimming
        dw_tf_get_line_spacing as *const () as usize,    // 18 GetLineSpacing
        dw_tf_get_font_collection as *const () as usize, // 19 GetFontCollection
        dw_tf_get_family_len as *const () as usize,      // 20 GetFontFamilyNameLength
        dw_tf_get_family_name as *const () as usize,     // 21 GetFontFamilyName
        dw_tf_get_weight as *const () as usize,          // 22 GetFontWeight
        dw_tf_get_style as *const () as usize,           // 23 GetFontStyle
        dw_tf_get_stretch as *const () as usize,         // 24 GetFontStretch
        dw_tf_get_size as *const () as usize,            // 25 GetFontSize
        dw_tf_get_locale_len as *const () as usize,      // 26 GetLocaleNameLength
        dw_tf_get_locale_name as *const () as usize,     // 27 GetLocaleName
    ]
}

fn text_format1_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 36]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        let base = text_format_slots();
        let mut t = [0usize; 36];
        t[..28].copy_from_slice(&base);
        t[28] = dw_tf1_set_vgo as *const () as usize; // 28 SetVerticalGlyphOrientation
        t[29] = dw_tf1_get_vgo as *const () as usize; // 29 GetVerticalGlyphOrientation
        t[30] = dw_tf1_set_llw as *const () as usize; // 30 SetLastLineWrapping
        t[31] = dw_tf1_get_llw as *const () as usize; // 31 GetLastLineWrapping
        t[32] = dw_tf1_set_oa as *const () as usize; // 32 SetOpticalAlignment
        t[33] = dw_tf1_get_oa as *const () as usize; // 33 GetOpticalAlignment
        t[34] = dw_tf1_set_ff as *const () as usize; // 34 SetFontFallback
        t[35] = dw_tf1_get_ff as *const () as usize; // 35 GetFontFallback
        t
    });
    table.as_ptr().cast()
}

fn text_layout_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 67]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        let base = text_format_slots();
        let mut t = [0usize; 67];
        t[..28].copy_from_slice(&base);
        t[28] = dw_tl_set_max_width as *const () as usize; // 28 SetMaxWidth
        t[29] = dw_tl_set_max_height as *const () as usize; // 29 SetMaxHeight
        t[30] = dw_tl_set_font_collection as *const () as usize; // 30 SetFontCollection
        t[31] = dw_tl_set_family_name as *const () as usize; // 31 SetFontFamilyName
        t[32] = dw_tl_set_weight as *const () as usize; // 32 SetFontWeight
        t[33] = dw_tl_set_style as *const () as usize; // 33 SetFontStyle
        t[34] = dw_tl_set_stretch as *const () as usize; // 34 SetFontStretch
        t[35] = dw_tl_set_size as *const () as usize; // 35 SetFontSize
        t[36] = dw_tl_set_underline as *const () as usize; // 36 SetUnderline
        t[37] = dw_tl_set_strikethrough as *const () as usize; // 37 SetStrikethrough
        t[38] = dw_tl_set_drawing_effect as *const () as usize; // 38 SetDrawingEffect
        t[39] = dw_tl_set_inline_object as *const () as usize; // 39 SetInlineObject
        t[40] = dw_tl_set_noop_obj as *const () as usize; // 40 SetTypography
        t[41] = dw_tl_set_locale as *const () as usize; // 41 SetLocaleName
        t[42] = dw_tl_get_max_width as *const () as usize; // 42 GetMaxWidth
        t[43] = dw_tl_get_max_height as *const () as usize; // 43 GetMaxHeight
        t[44] = dw_tl_get_font_collection as *const () as usize; // 44 GetFontCollection
        t[45] = dw_tl_get_family_len as *const () as usize; // 45 GetFontFamilyNameLength
        t[46] = dw_tl_get_family_name as *const () as usize; // 46 GetFontFamilyName
        t[47] = dw_tl_get_weight as *const () as usize; // 47 GetFontWeight
        t[48] = dw_tl_get_style as *const () as usize; // 48 GetFontStyle
        t[49] = dw_tl_get_stretch as *const () as usize; // 49 GetFontStretch
        t[50] = dw_tl_get_size as *const () as usize; // 50 GetFontSize
        t[51] = dw_tl_get_underline as *const () as usize; // 51 GetUnderline
        t[52] = dw_tl_get_strikethrough as *const () as usize; // 52 GetStrikethrough
        t[53] = dw_tl_get_drawing_effect as *const () as usize; // 53 GetDrawingEffect
        t[54] = dw_tl_get_inline_object as *const () as usize; // 54 GetInlineObject
        t[55] = dw_tl_get_null_obj as *const () as usize; // 55 GetTypography
        t[56] = dw_tl_get_locale_len as *const () as usize; // 56 GetLocaleNameLength
        t[57] = dw_tl_get_locale_name as *const () as usize; // 57 GetLocaleName
        t[58] = dw_tl_draw as *const () as usize; // 58 Draw
        t[59] = dw_tl_get_line_metrics as *const () as usize; // 59 GetLineMetrics
        t[60] = dw_tl_get_metrics as *const () as usize; // 60 GetMetrics
        t[61] = dw_tl_get_overhang_metrics as *const () as usize; // 61 GetOverhangMetrics
        t[62] = dw_tl_get_cluster_metrics as *const () as usize; // 62 GetClusterMetrics
        t[63] = dw_tl_determine_min_width as *const () as usize; // 63 DetermineMinWidth
        t[64] = dw_tl_hit_test_point as *const () as usize; // 64 HitTestPoint
        t[65] = dw_tl_hit_test_text_pos as *const () as usize; // 65 HitTestTextPosition
        t[66] = dw_tl_hit_test_text_range as *const () as usize; // 66 HitTestTextRange
        t
    });
    table.as_ptr().cast()
}

// ---- `dwrite.dll` Export Entrypoint ----

unsafe fn dwrite_create_factory_core(
    factory_type: u32,
    iid: *const Guid,
    pp_factory: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(pp_factory) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_factory, ptr::null_mut()) };
    if factory_type > DWRITE_FACTORY_TYPE_ISOLATED {
        return E_INVALIDARG;
    }
    let Some(req_iid) = (unsafe { read_guid_unaligned(iid) }) else {
        return E_INVALIDARG;
    };
    if req_iid != IID_IUNKNOWN
        && req_iid != IID_IDWRITE_FACTORY
        && req_iid != IID_IDWRITE_FACTORY1
        && req_iid != IID_IDWRITE_FACTORY2
        && req_iid != IID_IDWRITE_FACTORY3
        && req_iid != IID_IDWRITE_FACTORY4
        && req_iid != IID_IDWRITE_FACTORY5
    {
        return E_NOINTERFACE;
    }
    let factory = alloc_dwrite_com(DWritePayload::Factory);
    if dwrite_trace_enabled() {
        eprintln!(
            "[dwrite] DWriteCreateFactory(type={factory_type}, iid={}) -> S_OK",
            format_guid(&req_iid)
        );
    }
    unsafe { ptr::write_unaligned(pp_factory, factory.cast()) };
    S_OK
}

/// HLE implementation of `dwrite.dll!DWriteCreateFactory`.
///
/// # Safety
/// `iid` and `pp_factory` must point to valid guest memory when non-null.
#[cfg(target_arch = "x86_64")]
pub unsafe extern "win64" fn hle_dwrite_create_factory(
    factory_type: u32,
    iid: *const Guid,
    pp_factory: *mut *mut c_void,
) -> i32 {
    unsafe { dwrite_create_factory_core(factory_type, iid, pp_factory) }
}

/// HLE implementation of `dwrite.dll!DWriteCreateFactory`.
///
/// # Safety
/// `iid` and `pp_factory` must point to valid guest memory when non-null.
#[cfg(not(target_arch = "x86_64"))]
pub unsafe extern "system" fn hle_dwrite_create_factory(
    factory_type: u32,
    iid: *const Guid,
    pp_factory: *mut *mut c_void,
) -> i32 {
    unsafe { dwrite_create_factory_core(factory_type, iid, pp_factory) }
}

/// Resolves an exported `dwrite.dll` function pointer (`u64`) by symbol name.
#[must_use]
pub fn lookup_export(sym: &str) -> Option<u64> {
    match sym {
        "DWriteCreateFactory" => Some(hle_dwrite_create_factory as *const () as usize as u64),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vfs::VfsRouter;
    use crate::win64_os_ext::{lock_global_os_ext_for_test, lookup_win64_os_export};

    unsafe fn vslot<T: Copy>(obj: *mut c_void, idx: usize) -> T {
        let vtbl = unsafe { *obj.cast::<*const *const c_void>() };
        unsafe { std::mem::transmute_copy(&*vtbl.add(idx)) }
    }

    fn wide_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn read_wide_z(buf: &[u16]) -> String {
        let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        String::from_utf16_lossy(&buf[..end])
    }

    /// Builds a deterministic valid TrueType `.ttf` byte blob with `head`, `hhea`, `maxp`,
    /// `OS/2` (v4), `post`, `name` (UTF-16BE family/subfamily/full), `cmap` (format 4 + format 12
    /// including supplementary emoji U+1F600), and `hmtx` (including repeated last-metric tail).
    fn build_synthetic_ttf(family: &str, subfamily: &str, weight: u16, italic: bool) -> Vec<u8> {
        // 6 glyphs:
        // 0: .notdef (adv 500)
        // 1: ' ' (adv 300)
        // 2: 'A' (adv 700)
        // 3: 'B' (adv 600)
        // 4: U+1F600 (adv 900)
        // 5: 'W' (adv 900, uses repeated last-entry tail in hmtx!)
        let num_glyphs: u16 = 6;
        let num_h_metrics: u16 = 5;

        let mut head = vec![0u8; 54];
        head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes());
        head[18..20].copy_from_slice(&1000u16.to_be_bytes()); // unitsPerEm = 1000
        head[36..38].copy_from_slice(&0i16.to_be_bytes());
        head[38..40].copy_from_slice(&(-250i16).to_be_bytes());
        head[40..42].copy_from_slice(&900i16.to_be_bytes());
        head[42..44].copy_from_slice(&850i16.to_be_bytes());
        let mac_style = u16::from(weight >= 700) | (u16::from(italic) << 1);
        head[44..46].copy_from_slice(&mac_style.to_be_bytes());
        head[50..52].copy_from_slice(&0i16.to_be_bytes());

        let mut maxp = vec![0u8; 6];
        maxp[0..4].copy_from_slice(&0x0000_5000u32.to_be_bytes());
        maxp[4..6].copy_from_slice(&num_glyphs.to_be_bytes());

        let mut hhea = vec![0u8; 36];
        hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        hhea[4..6].copy_from_slice(&850i16.to_be_bytes());
        hhea[6..8].copy_from_slice(&(-250i16).to_be_bytes());
        hhea[8..10].copy_from_slice(&100i16.to_be_bytes());
        hhea[10..12].copy_from_slice(&900u16.to_be_bytes());
        hhea[34..36].copy_from_slice(&num_h_metrics.to_be_bytes());

        let mut os2 = vec![0u8; 96];
        os2[0..2].copy_from_slice(&4u16.to_be_bytes());
        os2[4..6].copy_from_slice(&weight.to_be_bytes());
        os2[6..8].copy_from_slice(&5u16.to_be_bytes());
        os2[26..28].copy_from_slice(&60i16.to_be_bytes());
        os2[28..30].copy_from_slice(&260i16.to_be_bytes());
        let fs_sel = 0x0080u16 | u16::from(italic) | if weight >= 700 { 0x0020 } else { 0 };
        os2[62..64].copy_from_slice(&fs_sel.to_be_bytes());
        os2[68..70].copy_from_slice(&850i16.to_be_bytes());
        os2[70..72].copy_from_slice(&(-250i16).to_be_bytes());
        os2[72..74].copy_from_slice(&100i16.to_be_bytes());
        os2[74..76].copy_from_slice(&850u16.to_be_bytes());
        os2[76..78].copy_from_slice(&250u16.to_be_bytes());
        os2[86..88].copy_from_slice(&520i16.to_be_bytes());
        os2[88..90].copy_from_slice(&740i16.to_be_bytes());

        let mut post = vec![0u8; 32];
        post[0..4].copy_from_slice(&0x0003_0000u32.to_be_bytes());
        post[8..10].copy_from_slice(&(-120i16).to_be_bytes());
        post[10..12].copy_from_slice(&55i16.to_be_bytes());

        // hmtx: 5 full entries + 1 lsb-only entry repeating adv=900
        let mut hmtx = Vec::new();
        for (adv, lsb) in [(500u16, 0i16), (300, 0), (700, 40), (600, 35), (900, 20)] {
            hmtx.extend_from_slice(&adv.to_be_bytes());
            hmtx.extend_from_slice(&lsb.to_be_bytes());
        }
        hmtx.extend_from_slice(&15i16.to_be_bytes()); // glyph 5 lsb, advance = 900

        // name: UTF-16BE records for 1 (family), 2 (subfamily), 4 (full)
        let full_str = format!("{family} {subfamily}");
        let b1: Vec<u8> = family
            .encode_utf16()
            .flat_map(|u| u.to_be_bytes())
            .collect();
        let b2: Vec<u8> = subfamily
            .encode_utf16()
            .flat_map(|u| u.to_be_bytes())
            .collect();
        let b4: Vec<u8> = full_str
            .encode_utf16()
            .flat_map(|u| u.to_be_bytes())
            .collect();
        let mut name = Vec::new();
        name.extend_from_slice(&0u16.to_be_bytes());
        name.extend_from_slice(&3u16.to_be_bytes());
        name.extend_from_slice(&(6u16 + 36).to_be_bytes());
        for (nid, len, off) in [
            (1u16, b1.len() as u16, 0u16),
            (2u16, b2.len() as u16, b1.len() as u16),
            (4u16, b4.len() as u16, (b1.len() + b2.len()) as u16),
        ] {
            for v in [3u16, 1, 0x0409, nid, len, off] {
                name.extend_from_slice(&v.to_be_bytes());
            }
        }
        name.extend_from_slice(&b1);
        name.extend_from_slice(&b2);
        name.extend_from_slice(&b4);

        // cmap subtable 0: Format 4 (BMP: ' '->1, 'A'..'B'->2..3, 'W'->5)
        let mut sub4 = Vec::new();
        let seg_count = 4u16; // [0x20], [0x41..0x42], [0x57], [0xFFFF]
        let scx2 = seg_count * 2;
        let sub4_len = 14 + usize::from(scx2) * 4 + 2;
        sub4.extend_from_slice(&4u16.to_be_bytes());
        sub4.extend_from_slice(&(sub4_len as u16).to_be_bytes());
        sub4.extend_from_slice(&0u16.to_be_bytes());
        sub4.extend_from_slice(&scx2.to_be_bytes());
        sub4.extend_from_slice(&8u16.to_be_bytes());
        sub4.extend_from_slice(&2u16.to_be_bytes());
        sub4.extend_from_slice(&0u16.to_be_bytes());
        for e in [0x0020u16, 0x0042, 0x0057, 0xFFFF] {
            sub4.extend_from_slice(&e.to_be_bytes());
        }
        sub4.extend_from_slice(&0u16.to_be_bytes());
        for s in [0x0020u16, 0x0041, 0x0057, 0xFFFF] {
            sub4.extend_from_slice(&s.to_be_bytes());
        }
        for d in [1i16 - 0x20, 2 - 0x41, 5 - 0x57, 1] {
            sub4.extend_from_slice(&d.to_be_bytes());
        }
        for _ in 0..seg_count {
            sub4.extend_from_slice(&0u16.to_be_bytes());
        }

        // cmap subtable 1: Format 12 (includes BMP + U+1F600 -> glyph 4)
        let groups: &[(u32, u32, u32)] = &[
            (0x0020, 0x0020, 1),
            (0x0041, 0x0042, 2),
            (0x0057, 0x0057, 5),
            (0x1F600, 0x1F600, 4),
        ];
        let sub12_len = 16 + groups.len() * 12;
        let mut sub12 = Vec::with_capacity(sub12_len);
        sub12.extend_from_slice(&12u16.to_be_bytes());
        sub12.extend_from_slice(&0u16.to_be_bytes());
        sub12.extend_from_slice(&(sub12_len as u32).to_be_bytes());
        sub12.extend_from_slice(&0u32.to_be_bytes());
        sub12.extend_from_slice(&(groups.len() as u32).to_be_bytes());
        for &(s, e, g) in groups {
            sub12.extend_from_slice(&s.to_be_bytes());
            sub12.extend_from_slice(&e.to_be_bytes());
            sub12.extend_from_slice(&g.to_be_bytes());
        }

        let mut cmap = Vec::new();
        cmap.extend_from_slice(&0u16.to_be_bytes());
        cmap.extend_from_slice(&2u16.to_be_bytes());
        let off4 = 4u32 + 16;
        let off12 = off4 + sub4.len() as u32;
        for v in [3u16, 1] {
            cmap.extend_from_slice(&v.to_be_bytes());
        }
        cmap.extend_from_slice(&off4.to_be_bytes());
        for v in [3u16, 10] {
            cmap.extend_from_slice(&v.to_be_bytes());
        }
        cmap.extend_from_slice(&off12.to_be_bytes());
        cmap.extend_from_slice(&sub4);
        cmap.extend_from_slice(&sub12);

        (*assemble_sfnt_tables(&[
            (*b"OS/2", &os2),
            (*b"cmap", &cmap),
            (*b"head", &head),
            (*b"hhea", &hhea),
            (*b"hmtx", &hmtx),
            (*b"maxp", &maxp),
            (*b"name", &name),
            (*b"post", &post),
        ]))
        .clone()
    }

    #[test]
    fn dwrite_sfnt_parser_and_malformed_bounds() {
        let ttf = build_synthetic_ttf("TestFont", "Bold Italic", 700, true);
        let parsed = parse_sfnt_font(Arc::new(ttf), 0).expect("valid synthetic ttf");
        assert_eq!(parsed.units_per_em, 1000);
        assert_eq!(parsed.metrics.ascent, 850);
        assert_eq!(parsed.metrics.descent, 250);
        assert_eq!(parsed.metrics.line_gap, 100);
        assert_eq!(parsed.metrics.cap_height, 740);
        assert_eq!(parsed.metrics.x_height, 520);
        assert_eq!(parsed.metrics.underline_position, -120);
        assert_eq!(parsed.metrics.underline_thickness, 55);
        assert_eq!(parsed.metrics.strikethrough_position, 260);
        assert_eq!(parsed.metrics.strikethrough_thickness, 60);
        assert_eq!(parsed.weight, 700);
        assert_eq!(parsed.style, DWRITE_FONT_STYLE_ITALIC);
        assert_eq!(parsed.primary_family_name(), "TestFont");
        assert_eq!(parsed.face_names[0].1, "Bold Italic");

        // BMP + plane-1 emoji + repeated hmtx tail
        assert_eq!(parsed.glyph_index(u32::from(b' ')), 1);
        assert_eq!(parsed.glyph_index(u32::from(b'A')), 2);
        assert_eq!(parsed.glyph_index(u32::from(b'B')), 3);
        assert_eq!(parsed.glyph_index(0x1F600), 4);
        assert_eq!(parsed.glyph_index(u32::from(b'W')), 5);
        assert_eq!(parsed.h_metric(2), (700, 40));
        assert_eq!(parsed.h_metric(5), (900, 15));

        // Malformed / truncated / oversized SFNT inputs rejected without panic.
        assert_eq!(
            parse_sfnt_font(Arc::new(vec![]), 0).unwrap_err(),
            DWRITE_E_FILEFORMAT
        );
        assert_eq!(
            parse_sfnt_font(Arc::new(b"BAD!1234567890".to_vec()), 0).unwrap_err(),
            DWRITE_E_FILEFORMAT
        );
        // Oversized numTables
        let mut bad_tables = vec![0u8; 32];
        bad_tables[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        bad_tables[4..6].copy_from_slice(&999u16.to_be_bytes());
        assert_eq!(
            parse_sfnt_font(Arc::new(bad_tables), 0).unwrap_err(),
            DWRITE_E_FILEFORMAT
        );
        // Invalid ttcf face_index
        let mut bad_ttc = vec![0u8; 20];
        bad_ttc[0..4].copy_from_slice(b"ttcf");
        bad_ttc[4..6].copy_from_slice(&1u16.to_be_bytes());
        bad_ttc[8..12].copy_from_slice(&1u32.to_be_bytes());
        assert_eq!(
            parse_sfnt_font(Arc::new(bad_ttc), 5).unwrap_err(),
            DWRITE_E_FILEFORMAT
        );
    }

    static DWRITE_TRACKER_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn lock_dwrite_tracker_for_test() -> std::sync::MutexGuard<'static, ()> {
        DWRITE_TRACKER_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    #[test]
    fn dwrite_com_font_file_face_collection_and_text_layout() {
        let _os_ext_guard = lock_global_os_ext_for_test();
        let _tracker_guard = lock_dwrite_tracker_for_test();

        assert!(lookup_win64_os_export("dwrite.dll", "DWriteCreateFactory").is_some());

        let tmp_dir = std::env::temp_dir().join(format!(
            "al_dwrite_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&tmp_dir).expect("create temp dir");
        let ttf_bytes = build_synthetic_ttf("AnotherSynth", "Regular", 400, false);
        std::fs::write(tmp_dir.join("synth.ttf"), &ttf_bytes).expect("write ttf");
        let empty_dir = tmp_dir.join("empty_fonts");
        std::fs::create_dir_all(&empty_dir).expect("create empty dir");

        let vfs = Arc::new(VfsRouter::default());
        vfs.mount_root("W:\\", &tmp_dir).expect("mount W:\\");
        default_os_ext().wic.attach_vfs(vfs);

        let _ = active_dwrite_object_count();

        unsafe {
            #[cfg(target_arch = "x86_64")]
            type FnCreateFactory =
                unsafe extern "win64" fn(u32, *const Guid, *mut *mut c_void) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnCreateFactory =
                unsafe extern "system" fn(u32, *const Guid, *mut *mut c_void) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnRelease = unsafe extern "win64" fn(*mut c_void) -> u32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnRelease = unsafe extern "system" fn(*mut c_void) -> u32;
            #[cfg(target_arch = "x86_64")]
            type FnGetSysColl = unsafe extern "win64" fn(*mut c_void, *mut *mut c_void, i32) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnGetSysColl =
                unsafe extern "system" fn(*mut c_void, *mut *mut c_void, i32) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnCreateFontFile = unsafe extern "win64" fn(
                *mut c_void,
                *const u16,
                *const c_void,
                *mut *mut c_void,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnCreateFontFile = unsafe extern "system" fn(
                *mut c_void,
                *const u16,
                *const c_void,
                *mut *mut c_void,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnCreateFontFace = unsafe extern "win64" fn(
                *mut c_void,
                u32,
                u32,
                *const *mut c_void,
                u32,
                u32,
                *mut *mut c_void,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnCreateFontFace = unsafe extern "system" fn(
                *mut c_void,
                u32,
                u32,
                *const *mut c_void,
                u32,
                u32,
                *mut *mut c_void,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnCreateTextFormat = unsafe extern "win64" fn(
                *mut c_void,
                *const u16,
                *mut c_void,
                u32,
                u32,
                u32,
                f32,
                *const u16,
                *mut *mut c_void,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnCreateTextFormat = unsafe extern "system" fn(
                *mut c_void,
                *const u16,
                *mut c_void,
                u32,
                u32,
                u32,
                f32,
                *const u16,
                *mut *mut c_void,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnCreateTextLayout = unsafe extern "win64" fn(
                *mut c_void,
                *const u16,
                u32,
                *mut c_void,
                f32,
                f32,
                *mut *mut c_void,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnCreateTextLayout = unsafe extern "system" fn(
                *mut c_void,
                *const u16,
                u32,
                *mut c_void,
                f32,
                f32,
                *mut *mut c_void,
            ) -> i32;

            let create_factory: FnCreateFactory = std::mem::transmute(
                lookup_win64_os_export("dwrite.dll", "DWriteCreateFactory").unwrap() as usize,
            );

            // Unknown IID returns E_NOINTERFACE.
            let mut bad_fac: *mut c_void = ptr::null_mut();
            let bogus_iid = Guid::new(1, 2, 3, [4; 8]);
            assert_eq!(create_factory(0, &bogus_iid, &mut bad_fac), E_NOINTERFACE);

            let mut factory: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_factory(
                    DWRITE_FACTORY_TYPE_SHARED,
                    &IID_IDWRITE_FACTORY,
                    &mut factory
                ),
                S_OK
            );
            assert!(!factory.is_null());

            let rel_obj: FnRelease = vslot(factory, 2);
            let get_sys_coll: FnGetSysColl = vslot(factory, 3);
            let create_ff_ref: FnCreateFontFile = vslot(factory, 7);
            let create_face: FnCreateFontFace = vslot(factory, 9);
            let create_tf: FnCreateTextFormat = vslot(factory, 15);
            let create_tl: FnCreateTextLayout = vslot(factory, 18);

            // 1. FontFileReference + Analyze + FontFace + GetGlyphIndices + GetDesignGlyphMetrics + TryGetFontTable
            let font_path = wide_z("W:\\synth.ttf");
            let mut font_file: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_ff_ref(factory, font_path.as_ptr(), ptr::null(), &mut font_file),
                S_OK
            );
            #[cfg(target_arch = "x86_64")]
            type FnAnalyze = unsafe extern "win64" fn(
                *mut c_void,
                *mut i32,
                *mut u32,
                *mut u32,
                *mut u32,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnAnalyze = unsafe extern "system" fn(
                *mut c_void,
                *mut i32,
                *mut u32,
                *mut u32,
                *mut u32,
            ) -> i32;
            let analyze: FnAnalyze = vslot(font_file, 5);
            let (mut sup, mut fft, mut fct, mut nf) = (0i32, 0u32, 0u32, 0u32);
            assert_eq!(
                analyze(font_file, &mut sup, &mut fft, &mut fct, &mut nf),
                S_OK
            );
            assert_eq!(sup, 1);
            assert_eq!(fft, DWRITE_FONT_FILE_TYPE_TRUETYPE);
            assert_eq!(fct, DWRITE_FONT_FACE_TYPE_TRUETYPE);
            assert_eq!(nf, 1);

            let mut font_face: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_face(
                    factory,
                    DWRITE_FONT_FACE_TYPE_TRUETYPE,
                    1,
                    &font_file,
                    0,
                    0,
                    &mut font_face
                ),
                S_OK
            );
            assert_eq!(rel_obj(font_file), 0);

            #[cfg(target_arch = "x86_64")]
            type FnGetGlyphIndices =
                unsafe extern "win64" fn(*mut c_void, *const u32, u32, *mut u16) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnGetGlyphIndices =
                unsafe extern "system" fn(*mut c_void, *const u32, u32, *mut u16) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnGetDesignMetrics = unsafe extern "win64" fn(
                *mut c_void,
                *const u16,
                u32,
                *mut DwriteGlyphMetrics,
                i32,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnGetDesignMetrics = unsafe extern "system" fn(
                *mut c_void,
                *const u16,
                u32,
                *mut DwriteGlyphMetrics,
                i32,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnTryTable = unsafe extern "win64" fn(
                *mut c_void,
                u32,
                *mut *const c_void,
                *mut u32,
                *mut *mut c_void,
                *mut i32,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnTryTable = unsafe extern "system" fn(
                *mut c_void,
                u32,
                *mut *const c_void,
                *mut u32,
                *mut *mut c_void,
                *mut i32,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnRelTable = unsafe extern "win64" fn(*mut c_void, *mut c_void);
            #[cfg(not(target_arch = "x86_64"))]
            type FnRelTable = unsafe extern "system" fn(*mut c_void, *mut c_void);

            let get_gids: FnGetGlyphIndices = vslot(font_face, 11);
            let get_dgm: FnGetDesignMetrics = vslot(font_face, 10);
            let try_tbl: FnTryTable = vslot(font_face, 12);
            let rel_tbl: FnRelTable = vslot(font_face, 13);

            let cps = [u32::from(b'A'), u32::from(b'W'), 0x1F600];
            let mut gids = [0u16; 3];
            assert_eq!(
                get_gids(font_face, cps.as_ptr(), 3, gids.as_mut_ptr()),
                S_OK
            );
            assert_eq!(gids, [2, 5, 4]);

            let mut gms = [DwriteGlyphMetrics::default(); 3];
            assert_eq!(
                get_dgm(font_face, gids.as_ptr(), 3, gms.as_mut_ptr(), 0),
                S_OK
            );
            assert_eq!(gms[0].advance_width, 700);
            assert_eq!(gms[1].advance_width, 900);
            assert_eq!(gms[2].advance_width, 900);

            let mut tptr: *const c_void = ptr::null();
            let mut tsz = 0u32;
            let mut tctx: *mut c_void = ptr::null_mut();
            let mut texists = 0i32;
            assert_eq!(
                try_tbl(
                    font_face,
                    dwrite_make_opentype_tag(b'h', b'e', b'a', b'd'),
                    &mut tptr,
                    &mut tsz,
                    &mut tctx,
                    &mut texists,
                ),
                S_OK
            );
            assert_eq!(texists, 1);
            assert_eq!(tsz, 54);
            assert!(!tptr.is_null());
            rel_tbl(font_face, tctx);
            assert_eq!(rel_obj(font_face), 0);

            // 2. Live GetSystemFontCollection -> family -> FindFamilyName -> GetFirstMatchingFont -> IDWriteLocalizedStrings
            let mut sys_coll: *mut c_void = ptr::null_mut();
            assert_eq!(get_sys_coll(factory, &mut sys_coll, 0), S_OK);
            #[cfg(target_arch = "x86_64")]
            type FnGetFamCount = unsafe extern "win64" fn(*mut c_void) -> u32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnGetFamCount = unsafe extern "system" fn(*mut c_void) -> u32;
            #[cfg(target_arch = "x86_64")]
            type FnGetFam = unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnGetFam = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnFindFam =
                unsafe extern "win64" fn(*mut c_void, *const u16, *mut u32, *mut i32) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnFindFam =
                unsafe extern "system" fn(*mut c_void, *const u16, *mut u32, *mut i32) -> i32;

            let get_fam_cnt: FnGetFamCount = vslot(sys_coll, 3);
            let get_fam: FnGetFam = vslot(sys_coll, 4);
            let find_fam: FnFindFam = vslot(sys_coll, 5);
            assert!(get_fam_cnt(sys_coll) >= 1);

            let mut fam0: *mut c_void = ptr::null_mut();
            assert_eq!(get_fam(sys_coll, 0, &mut fam0), S_OK);
            #[cfg(target_arch = "x86_64")]
            type FnGetNames = unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnGetNames = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnGetMatchFont =
                unsafe extern "win64" fn(*mut c_void, u32, u32, u32, *mut *mut c_void) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnGetMatchFont =
                unsafe extern "system" fn(*mut c_void, u32, u32, u32, *mut *mut c_void) -> i32;

            let get_fam_names: FnGetNames = vslot(fam0, 6);
            let get_first_match: FnGetMatchFont = vslot(fam0, 7);
            let mut lstr: *mut c_void = ptr::null_mut();
            assert_eq!(get_fam_names(fam0, &mut lstr), S_OK);

            #[cfg(target_arch = "x86_64")]
            type FnLsLen = unsafe extern "win64" fn(*mut c_void, u32, *mut u32) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnLsLen = unsafe extern "system" fn(*mut c_void, u32, *mut u32) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnLsStr = unsafe extern "win64" fn(*mut c_void, u32, *mut u16, u32) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnLsStr = unsafe extern "system" fn(*mut c_void, u32, *mut u16, u32) -> i32;

            let ls_get_len: FnLsLen = vslot(lstr, 7);
            let ls_get_str: FnLsStr = vslot(lstr, 8);
            let mut slen = 0u32;
            assert_eq!(ls_get_len(lstr, 0, &mut slen), S_OK);
            let mut sbuf = vec![0u16; slen as usize + 1];
            assert_eq!(
                ls_get_str(lstr, 0, sbuf.as_mut_ptr(), sbuf.len() as u32),
                S_OK
            );
            let discovered_name = read_wide_z(&sbuf);
            assert!(!discovered_name.is_empty());

            let q_upper = wide_z(&discovered_name.to_ascii_uppercase());
            let (mut found_idx, mut found_ex) = (u32::MAX, 0i32);
            assert_eq!(
                find_fam(sys_coll, q_upper.as_ptr(), &mut found_idx, &mut found_ex),
                S_OK
            );
            assert_eq!((found_idx, found_ex), (0, 1));

            let mut matched_font: *mut c_void = ptr::null_mut();
            assert_eq!(get_first_match(fam0, 400, 5, 0, &mut matched_font), S_OK);
            assert!(!matched_font.is_null());
            assert_eq!(rel_obj(matched_font), 0);
            assert_eq!(rel_obj(lstr), 0);
            assert_eq!(rel_obj(fam0), 0);
            assert_eq!(rel_obj(sys_coll), 0);

            // Empty directory fallback collection test
            let fb_coll_data = build_collection_from_dirs(std::slice::from_ref(&empty_dir));
            let fb_coll =
                alloc_dwrite_com(DWritePayload::FontCollection(fb_coll_data)).cast::<c_void>();
            assert_eq!(get_fam_cnt(fb_coll), 1);
            let fb_q = wide_z("anotherlayer sans");
            let (mut fb_idx, mut fb_ex) = (u32::MAX, 0i32);
            assert_eq!(
                find_fam(fb_coll, fb_q.as_ptr(), &mut fb_idx, &mut fb_ex),
                S_OK
            );
            assert_eq!((fb_idx, fb_ex), (0, 1));
            assert_eq!(rel_obj(fb_coll), 0);

            // 3. Synthetic collection -> TextFormat + TextLayout wrapping, newlines, DetermineMinWidth, HitTest
            let synth_font = Arc::new(parse_sfnt_font(Arc::new(ttf_bytes), 0).unwrap());
            let synth_coll_data = FontCollectionData::from_fonts(vec![synth_font]);
            let synth_coll =
                alloc_dwrite_com(DWritePayload::FontCollection(synth_coll_data)).cast::<c_void>();

            let fam_w = wide_z("AnotherSynth");
            let loc_w = wide_z("en-us");
            let mut tf: *mut c_void = ptr::null_mut();
            // fontSize = 100.0 -> scale = 100 / 1000 = 0.1
            // 'A' = 70px, 'B' = 60px, ' ' = 30px, 'W' = 90px
            assert_eq!(
                create_tf(
                    factory,
                    fam_w.as_ptr(),
                    synth_coll,
                    400,
                    0,
                    5,
                    100.0,
                    loc_w.as_ptr(),
                    &mut tf
                ),
                S_OK
            );

            // "AB WA\nB":
            // With maxWidth = 150.0:
            // Line 0: "AB " (70 + 60 = 130 trimmed, 160 incl trailing space)
            // Line 1: "WA\n" (90 + 70 = 160 > 150? Wait: 'W' = 90, 'A' = 70 -> 160 > 150 so wraps to "W" then "A\n")
            // Let's use maxWidth = 170.0:
            // Line 0: "AB " (trimmed 130, full 160), Line 1: "WA\n" (160), Line 2: "B" (60) -> 3 lines!
            let txt: Vec<u16> = "AB WA\nB".encode_utf16().collect();
            let mut tl: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_tl(
                    factory,
                    txt.as_ptr(),
                    txt.len() as u32,
                    tf,
                    170.0,
                    500.0,
                    &mut tl
                ),
                S_OK
            );

            #[cfg(target_arch = "x86_64")]
            type FnGetMetrics =
                unsafe extern "win64" fn(*mut c_void, *mut DwriteTextMetrics) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnGetMetrics =
                unsafe extern "system" fn(*mut c_void, *mut DwriteTextMetrics) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnGetLineMetrics =
                unsafe extern "win64" fn(*mut c_void, *mut DwriteLineMetrics, u32, *mut u32) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnGetLineMetrics = unsafe extern "system" fn(
                *mut c_void,
                *mut DwriteLineMetrics,
                u32,
                *mut u32,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnDetermineMinW = unsafe extern "win64" fn(*mut c_void, *mut f32) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnDetermineMinW = unsafe extern "system" fn(*mut c_void, *mut f32) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnHitTestPt = unsafe extern "win64" fn(
                *mut c_void,
                f32,
                f32,
                *mut i32,
                *mut i32,
                *mut DwriteHitTestMetrics,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnHitTestPt = unsafe extern "system" fn(
                *mut c_void,
                f32,
                f32,
                *mut i32,
                *mut i32,
                *mut DwriteHitTestMetrics,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnHitTestPos = unsafe extern "win64" fn(
                *mut c_void,
                u32,
                i32,
                *mut f32,
                *mut f32,
                *mut DwriteHitTestMetrics,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnHitTestPos = unsafe extern "system" fn(
                *mut c_void,
                u32,
                i32,
                *mut f32,
                *mut f32,
                *mut DwriteHitTestMetrics,
            ) -> i32;

            let get_line_metrics: FnGetLineMetrics = vslot(tl, 59);
            let get_metrics: FnGetMetrics = vslot(tl, 60);
            let determine_min_w: FnDetermineMinW = vslot(tl, 63);
            let hit_pt: FnHitTestPt = vslot(tl, 64);
            let hit_pos: FnHitTestPos = vslot(tl, 65);

            let mut tm = DwriteTextMetrics::default();
            assert_eq!(get_metrics(tl, &mut tm), S_OK);
            assert_eq!(tm.line_count, 3);
            assert!((tm.width - 160.0).abs() < 1e-3);
            assert!((tm.width_including_trailing_whitespace - 160.0).abs() < 1e-3);
            // Line height = (850 + 250 + 100) * 0.1 = 120.0 -> 3 lines = 360.0
            assert!((tm.height - 360.0).abs() < 1e-3);

            // E_NOT_SUFFICIENT_BUFFER query pattern on GetLineMetrics
            let mut actual_lines = 0u32;
            assert_eq!(
                get_line_metrics(tl, ptr::null_mut(), 0, &mut actual_lines),
                E_NOT_SUFFICIENT_BUFFER
            );
            assert_eq!(actual_lines, 3);

            let mut lines = [DwriteLineMetrics::default(); 3];
            assert_eq!(
                get_line_metrics(tl, lines.as_mut_ptr(), 3, &mut actual_lines),
                S_OK
            );
            assert_eq!(lines[0].length, 3); // "AB "
            assert_eq!(lines[0].trailing_whitespace_length, 1);
            assert_eq!(lines[0].newline_length, 0);
            assert_eq!(lines[1].length, 3); // "WA\n"
            assert_eq!(lines[1].newline_length, 1);
            assert_eq!(lines[2].length, 1); // "B"

            let mut min_w = 0.0f32;
            assert_eq!(determine_min_w(tl, &mut min_w), S_OK);
            assert!((min_w - 160.0).abs() < 1e-3); // "WA" = 90 + 70 = 160

            // HitTestPoint inside 'B' on line 0 (x=85 -> inside [70, 130))
            let (mut trailing, mut inside) = (0i32, 0i32);
            let mut htm = DwriteHitTestMetrics::default();
            assert_eq!(
                hit_pt(tl, 85.0, 20.0, &mut trailing, &mut inside, &mut htm),
                S_OK
            );
            assert_eq!(inside, 1);
            assert_eq!(htm.text_position, 1);
            assert_eq!(trailing, 0); // 85 < 70 + 30

            // HitTestTextPosition for pos 3 ('W' on line 1, y=120.0, x=0.0)
            let (mut hx, mut hy) = (0.0f32, 0.0f32);
            assert_eq!(hit_pos(tl, 3, 0, &mut hx, &mut hy, &mut htm), S_OK);
            assert!((hx - 0.0).abs() < 1e-3);
            assert!((hy - 120.0).abs() < 1e-3);

            assert_eq!(rel_obj(tl), 0);
            assert_eq!(rel_obj(tf), 0);
            assert_eq!(rel_obj(synth_coll), 0);
            assert_eq!(rel_obj(factory), 0);
        }

        default_os_ext().wic.detach_runtime_hooks();
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn dwrite_ttc_collection_and_text_layout_draw_and_clusters() {
        let _os_ext_guard = lock_global_os_ext_for_test();
        let _tracker_guard = lock_dwrite_tracker_for_test();
        let _ = active_dwrite_object_count();

        // Build a 2-face TrueType Collection (`ttcf`) with file-relative table offsets.
        let mut f0 = build_synthetic_ttf("TtcFamily", "Regular", 400, false);
        let mut f1 = build_synthetic_ttf("TtcFamily", "Bold", 700, false);
        let off0 = 20usize;
        let off1 = off0 + f0.len();
        let rebase_sfnt = |sfnt: &mut [u8], base: u32| {
            let num_tables = u16::from_be_bytes([sfnt[4], sfnt[5]]) as usize;
            for i in 0..num_tables {
                let rec = 12 + i * 16;
                let cur = u32::from_be_bytes([
                    sfnt[rec + 8],
                    sfnt[rec + 9],
                    sfnt[rec + 10],
                    sfnt[rec + 11],
                ]);
                sfnt[rec + 8..rec + 12].copy_from_slice(&(cur + base).to_be_bytes());
            }
        };
        rebase_sfnt(&mut f0, off0 as u32);
        rebase_sfnt(&mut f1, off1 as u32);
        let mut ttc = Vec::with_capacity(off1 + f1.len());
        ttc.extend_from_slice(b"ttcf");
        ttc.extend_from_slice(&1u16.to_be_bytes());
        ttc.extend_from_slice(&0u16.to_be_bytes());
        ttc.extend_from_slice(&2u32.to_be_bytes());
        ttc.extend_from_slice(&(off0 as u32).to_be_bytes());
        ttc.extend_from_slice(&(off1 as u32).to_be_bytes());
        ttc.extend_from_slice(&f0);
        ttc.extend_from_slice(&f1);

        let ttc_arc = Arc::new(ttc);
        let (fft, fct, nf) = analyze_sfnt_header(&ttc_arc).expect("valid ttc");
        assert_eq!(fft, DWRITE_FONT_FILE_TYPE_OPENTYPE_COLLECTION);
        assert_eq!(fct, DWRITE_FONT_FACE_TYPE_OPENTYPE_COLLECTION);
        assert_eq!(nf, 2);
        let p0 = parse_sfnt_font(Arc::clone(&ttc_arc), 0).expect("face 0");
        let p1 = parse_sfnt_font(Arc::clone(&ttc_arc), 1).expect("face 1");
        assert_eq!(p0.weight, 400);
        assert_eq!(p1.weight, 700);

        // Mock IDWriteTextRenderer capturing DrawGlyphRun calls.
        #[repr(C)]
        struct MockRenderer {
            lp_vtbl: *const *const c_void,
            glyph_runs: usize,
            total_glyphs: u32,
        }
        unsafe fn mock_qi(this: *mut c_void, _riid: *const Guid, ppv: *mut *mut c_void) -> i32 {
            if !ppv.is_null() {
                unsafe { ptr::write_unaligned(ppv, this) };
            }
            S_OK
        }
        unsafe fn mock_ref(_this: *mut c_void) -> u32 {
            1
        }
        unsafe fn mock_snap(_this: *mut c_void, _ctx: *mut c_void, out: *mut i32) -> i32 {
            if !out.is_null() {
                unsafe { ptr::write_unaligned(out, 0) };
            }
            S_OK
        }
        #[allow(clippy::too_many_arguments)]
        unsafe fn mock_draw_glyph_run(
            this: *mut c_void,
            _ctx: *mut c_void,
            _bx: f32,
            _by: f32,
            _mm: u32,
            run: *const DwriteGlyphRun,
            _desc: *const DwriteGlyphRunDescription,
            _eff: *mut c_void,
        ) -> i32 {
            let r = unsafe { &mut *this.cast::<MockRenderer>() };
            r.glyph_runs += 1;
            r.total_glyphs += unsafe { (*run).glyph_count };
            S_OK
        }
        dwrite_com_fn!(m_qi(t: *mut c_void, g: *const Guid, p: *mut *mut c_void) -> i32 => mock_qi);
        dwrite_com_fn!(m_ar(t: *mut c_void) -> u32 => mock_ref);
        dwrite_com_fn!(m_sn(t: *mut c_void, c: *mut c_void, o: *mut i32) -> i32 => mock_snap);
        dwrite_com_fn!(m_dg(t: *mut c_void, c: *mut c_void, x: f32, y: f32, m: u32, r: *const DwriteGlyphRun, d: *const DwriteGlyphRunDescription, e: *mut c_void) -> i32 => mock_draw_glyph_run);

        let r_vtbl: [usize; 10] = [
            m_qi as *const () as usize,
            m_ar as *const () as usize,
            m_ar as *const () as usize,
            m_sn as *const () as usize,
            dw_not_impl as *const () as usize,
            dw_not_impl as *const () as usize,
            m_dg as *const () as usize,
            dw_not_impl as *const () as usize,
            dw_not_impl as *const () as usize,
            dw_not_impl as *const () as usize,
        ];
        let mut mock = MockRenderer {
            lp_vtbl: r_vtbl.as_ptr().cast(),
            glyph_runs: 0,
            total_glyphs: 0,
        };

        unsafe {
            #[cfg(target_arch = "x86_64")]
            type FnCreateFactory =
                unsafe extern "win64" fn(u32, *const Guid, *mut *mut c_void) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnCreateFactory =
                unsafe extern "system" fn(u32, *const Guid, *mut *mut c_void) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnRelease = unsafe extern "win64" fn(*mut c_void) -> u32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnRelease = unsafe extern "system" fn(*mut c_void) -> u32;
            #[cfg(target_arch = "x86_64")]
            type FnCreateTextFormat = unsafe extern "win64" fn(
                *mut c_void,
                *const u16,
                *mut c_void,
                u32,
                u32,
                u32,
                f32,
                *const u16,
                *mut *mut c_void,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnCreateTextFormat = unsafe extern "system" fn(
                *mut c_void,
                *const u16,
                *mut c_void,
                u32,
                u32,
                u32,
                f32,
                *const u16,
                *mut *mut c_void,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnCreateTextLayout = unsafe extern "win64" fn(
                *mut c_void,
                *const u16,
                u32,
                *mut c_void,
                f32,
                f32,
                *mut *mut c_void,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnCreateTextLayout = unsafe extern "system" fn(
                *mut c_void,
                *const u16,
                u32,
                *mut c_void,
                f32,
                f32,
                *mut *mut c_void,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnSetWrap = unsafe extern "win64" fn(*mut c_void, u32) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnSetWrap = unsafe extern "system" fn(*mut c_void, u32) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnGetMetrics =
                unsafe extern "win64" fn(*mut c_void, *mut DwriteTextMetrics) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnGetMetrics =
                unsafe extern "system" fn(*mut c_void, *mut DwriteTextMetrics) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnGetClusters = unsafe extern "win64" fn(
                *mut c_void,
                *mut DwriteClusterMetrics,
                u32,
                *mut u32,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnGetClusters = unsafe extern "system" fn(
                *mut c_void,
                *mut DwriteClusterMetrics,
                u32,
                *mut u32,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnHitRange = unsafe extern "win64" fn(
                *mut c_void,
                u32,
                u32,
                f32,
                f32,
                *mut DwriteHitTestMetrics,
                u32,
                *mut u32,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnHitRange = unsafe extern "system" fn(
                *mut c_void,
                u32,
                u32,
                f32,
                f32,
                *mut DwriteHitTestMetrics,
                u32,
                *mut u32,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnDraw =
                unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void, f32, f32) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnDraw =
                unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, f32, f32) -> i32;

            let create_factory: FnCreateFactory = std::mem::transmute(
                lookup_win64_os_export("dwrite.dll", "DWriteCreateFactory").unwrap() as usize,
            );
            let mut factory: *mut c_void = ptr::null_mut();
            assert_eq!(create_factory(0, &IID_IDWRITE_FACTORY3, &mut factory), S_OK);
            let rel: FnRelease = vslot(factory, 2);
            let create_tf: FnCreateTextFormat = vslot(factory, 15);
            let create_tl: FnCreateTextLayout = vslot(factory, 18);

            let synth_coll = alloc_dwrite_com(DWritePayload::FontCollection(
                FontCollectionData::from_fonts(vec![Arc::new(p0)]),
            ))
            .cast::<c_void>();

            // Missing family name falls back cleanly to collection font
            let missing_fam = wide_z("NonExistentFamilyName");
            let loc = wide_z("en-us");
            let mut tf: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_tf(
                    factory,
                    missing_fam.as_ptr(),
                    synth_coll,
                    400,
                    0,
                    5,
                    100.0,
                    loc.as_ptr(),
                    &mut tf
                ),
                S_OK
            );

            // UTF-16 with supplementary plane emoji U+1F600 (2 UTF-16 units) -> "AB\u{1F600}" = 4 UTF-16 units, 3 clusters
            let txt: Vec<u16> = "AB\u{1F600}".encode_utf16().collect();
            assert_eq!(txt.len(), 4);
            let mut tl: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_tl(
                    factory,
                    txt.as_ptr(),
                    txt.len() as u32,
                    tf,
                    80.0,
                    400.0,
                    &mut tl
                ),
                S_OK
            );

            let set_wrap: FnSetWrap = vslot(tl, 5);
            let draw: FnDraw = vslot(tl, 58);
            let get_metrics: FnGetMetrics = vslot(tl, 60);
            let get_clusters: FnGetClusters = vslot(tl, 62);
            let hit_range: FnHitRange = vslot(tl, 66);

            let mut c_count = 0u32;
            assert_eq!(
                get_clusters(tl, ptr::null_mut(), 0, &mut c_count),
                E_NOT_SUFFICIENT_BUFFER
            );
            assert_eq!(c_count, 3);
            let mut clusters = [DwriteClusterMetrics::default(); 3];
            assert_eq!(
                get_clusters(tl, clusters.as_mut_ptr(), 3, &mut c_count),
                S_OK
            );
            assert_eq!(clusters[2].length, 2); // surrogate pair

            // Switch to NO_WRAP -> single line even with narrow maxWidth
            assert_eq!(set_wrap(tl, DWRITE_WORD_WRAPPING_NO_WRAP), S_OK);
            let mut tm = DwriteTextMetrics::default();
            assert_eq!(get_metrics(tl, &mut tm), S_OK);
            assert_eq!(tm.line_count, 1);

            let mut r_cnt = 0u32;
            let mut r_box = [DwriteHitTestMetrics::default(); 2];
            assert_eq!(
                hit_range(tl, 0, 4, 10.0, 20.0, r_box.as_mut_ptr(), 2, &mut r_cnt),
                S_OK
            );
            assert_eq!(r_cnt, 1);
            assert!((r_box[0].left - 10.0).abs() < 1e-3);

            assert_eq!(
                draw(tl, ptr::null_mut(), ptr::null_mut(), 0.0, 0.0),
                E_INVALIDARG
            );
            assert_eq!(
                draw(tl, ptr::null_mut(), (&raw mut mock).cast(), 0.0, 0.0),
                S_OK
            );
            assert_eq!(mock.glyph_runs, 1);
            assert_eq!(mock.total_glyphs, 3);

            assert_eq!(rel(tl), 0);
            assert_eq!(rel(tf), 0);
            assert_eq!(rel(synth_coll), 0);
            assert_eq!(rel(factory), 0);
        }
    }

    fn encode_simple_glyph(contours: &[&[(i16, i16, bool)]]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut min_x = i16::MAX;
        let mut min_y = i16::MAX;
        let mut max_x = i16::MIN;
        let mut max_y = i16::MIN;
        let mut end_pts = Vec::with_capacity(contours.len());
        let mut all_pts = Vec::new();
        for c in contours {
            for &(x, y, on) in *c {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                all_pts.push((x, y, on));
            }
            end_pts.push((all_pts.len() - 1) as u16);
        }
        if all_pts.is_empty() {
            return out;
        }
        out.extend_from_slice(&(contours.len() as i16).to_be_bytes());
        out.extend_from_slice(&min_x.to_be_bytes());
        out.extend_from_slice(&min_y.to_be_bytes());
        out.extend_from_slice(&max_x.to_be_bytes());
        out.extend_from_slice(&max_y.to_be_bytes());
        for ep in end_pts {
            out.extend_from_slice(&ep.to_be_bytes());
        }
        out.extend_from_slice(&0u16.to_be_bytes()); // instructionLength
        for &(_, _, on) in &all_pts {
            out.push(if on { 0x01 } else { 0x00 });
        }
        let mut prev_x = 0i16;
        for &(x, _, _) in &all_pts {
            let dx = x - prev_x;
            prev_x = x;
            out.extend_from_slice(&dx.to_be_bytes());
        }
        let mut prev_y = 0i16;
        for &(_, y, _) in &all_pts {
            let dy = y - prev_y;
            prev_y = y;
            out.extend_from_slice(&dy.to_be_bytes());
        }
        if out.len() % 2 != 0 {
            out.push(0);
        }
        out
    }

    fn encode_compound_glyph(components: &[(u16, i16, i16)]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(-1i16).to_be_bytes());
        out.extend_from_slice(&0i16.to_be_bytes());
        out.extend_from_slice(&0i16.to_be_bytes());
        out.extend_from_slice(&800i16.to_be_bytes());
        out.extend_from_slice(&700i16.to_be_bytes());
        for (i, &(gid, dx, dy)) in components.iter().enumerate() {
            let more = if i + 1 < components.len() {
                0x0020u16
            } else {
                0
            };
            let flags = 0x0001u16 | 0x0002u16 | more; // WORDS | XY_VALUES | MORE
            out.extend_from_slice(&flags.to_be_bytes());
            out.extend_from_slice(&gid.to_be_bytes());
            out.extend_from_slice(&dx.to_be_bytes());
            out.extend_from_slice(&dy.to_be_bytes());
        }
        if out.len() % 2 != 0 {
            out.push(0);
        }
        out
    }

    fn build_glyf_test_ttf(index_to_loc_format: i16) -> Arc<Vec<u8>> {
        // Glyph 0: .notdef (empty)
        // Glyph 1: ' ' (empty)
        // Glyph 2: 'A' (simple filled triangle/rectangle-like polygon with diagonal edge)
        // Glyph 3: 'O' (simple quadratic Bezier contour with consecutive off-curve points)
        // Glyph 4: 'I' (thin vertical bar used as component for compound glyph)
        // Glyph 5: 'H' (compound glyph combining two translated Glyph 4 bars)
        let g0: Vec<u8> = Vec::new();
        let g1: Vec<u8> = Vec::new();
        let g2 = encode_simple_glyph(&[&[
            (100, 0, true),
            (700, 0, true),
            (700, 200, true),
            (400, 700, true),
            (100, 700, true),
        ]]);
        // All-off-curve closed contour exercises implicit midpoint insertion on every segment.
        let g3 = encode_simple_glyph(&[&[
            (100, 100, false),
            (700, 100, false),
            (700, 700, false),
            (100, 700, false),
        ]]);
        let g4 = encode_simple_glyph(&[&[
            (0, 0, true),
            (180, 0, true),
            (180, 700, true),
            (0, 700, true),
        ]]);
        let g5 = encode_compound_glyph(&[(4, 60, 0), (4, 460, 0)]);

        let glyphs = [&g0, &g1, &g2, &g3, &g4, &g5];
        let num_glyphs = glyphs.len() as u16;
        let mut glyf = Vec::new();
        let mut offsets = Vec::with_capacity(glyphs.len() + 1);
        for g in glyphs {
            offsets.push(glyf.len());
            glyf.extend_from_slice(g);
            if glyf.len() % 2 != 0 {
                glyf.push(0);
            }
        }
        offsets.push(glyf.len());

        let mut loca = Vec::new();
        for off in offsets {
            if index_to_loc_format == 0 {
                loca.extend_from_slice(&((off / 2) as u16).to_be_bytes());
            } else {
                loca.extend_from_slice(&(off as u32).to_be_bytes());
            }
        }

        let mut head = vec![0u8; 54];
        head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes());
        head[18..20].copy_from_slice(&1000u16.to_be_bytes());
        head[36..38].copy_from_slice(&0i16.to_be_bytes());
        head[38..40].copy_from_slice(&0i16.to_be_bytes());
        head[40..42].copy_from_slice(&800i16.to_be_bytes());
        head[42..44].copy_from_slice(&700i16.to_be_bytes());
        head[50..52].copy_from_slice(&index_to_loc_format.to_be_bytes());

        let mut maxp = vec![0u8; 6];
        maxp[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        maxp[4..6].copy_from_slice(&num_glyphs.to_be_bytes());

        let mut hhea = vec![0u8; 36];
        hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        hhea[4..6].copy_from_slice(&800i16.to_be_bytes());
        hhea[6..8].copy_from_slice(&(-200i16).to_be_bytes());
        hhea[8..10].copy_from_slice(&100i16.to_be_bytes());
        hhea[34..36].copy_from_slice(&num_glyphs.to_be_bytes());

        let mut hmtx = Vec::new();
        for adv in [500u16, 300, 800, 800, 260, 720] {
            hmtx.extend_from_slice(&adv.to_be_bytes());
            hmtx.extend_from_slice(&0i16.to_be_bytes());
        }

        // Format 4 cmap: ' '->1, 'A'->2, 'O'->3, 'I'->4, 'H'->5
        let segs: &[(u16, u16, i16)] = &[
            (0x0020, 0x0020, 1i16 - 0x0020i16),
            (0x0041, 0x0041, 2i16 - 0x0041i16),
            (0x0048, 0x0048, 5i16 - 0x0048i16),
            (0x0049, 0x0049, 4i16 - 0x0049i16),
            (0x004F, 0x004F, 3i16 - 0x004Fi16),
            (0xFFFF, 0xFFFF, 1),
        ];
        let seg_count = segs.len() as u16;
        let seg_x2 = seg_count * 2;
        let sub_len = 14 + usize::from(seg_x2) * 4 + 2;
        let mut sub4 = Vec::new();
        sub4.extend_from_slice(&4u16.to_be_bytes());
        sub4.extend_from_slice(&(sub_len as u16).to_be_bytes());
        sub4.extend_from_slice(&0u16.to_be_bytes());
        sub4.extend_from_slice(&seg_x2.to_be_bytes());
        sub4.extend_from_slice(&8u16.to_be_bytes());
        sub4.extend_from_slice(&2u16.to_be_bytes());
        sub4.extend_from_slice(&4u16.to_be_bytes());
        for &(_, end_c, _) in segs {
            sub4.extend_from_slice(&end_c.to_be_bytes());
        }
        sub4.extend_from_slice(&0u16.to_be_bytes());
        for &(start_c, _, _) in segs {
            sub4.extend_from_slice(&start_c.to_be_bytes());
        }
        for &(_, _, delta) in segs {
            sub4.extend_from_slice(&delta.to_be_bytes());
        }
        for _ in segs {
            sub4.extend_from_slice(&0u16.to_be_bytes());
        }
        let mut cmap = Vec::new();
        cmap.extend_from_slice(&0u16.to_be_bytes());
        cmap.extend_from_slice(&1u16.to_be_bytes());
        cmap.extend_from_slice(&3u16.to_be_bytes());
        cmap.extend_from_slice(&1u16.to_be_bytes());
        cmap.extend_from_slice(&12u32.to_be_bytes());
        cmap.extend_from_slice(&sub4);

        let fam_utf16: Vec<u8> = "GlyphTest"
            .encode_utf16()
            .flat_map(|u| u.to_be_bytes())
            .collect();
        let mut name = Vec::new();
        name.extend_from_slice(&0u16.to_be_bytes());
        name.extend_from_slice(&1u16.to_be_bytes());
        name.extend_from_slice(&(6u16 + 12).to_be_bytes());
        for v in [3u16, 1, 0x0409, 1, fam_utf16.len() as u16, 0] {
            name.extend_from_slice(&v.to_be_bytes());
        }
        name.extend_from_slice(&fam_utf16);

        assemble_sfnt_tables(&[
            (*b"cmap", &cmap),
            (*b"glyf", &glyf),
            (*b"head", &head),
            (*b"hhea", &hhea),
            (*b"hmtx", &hmtx),
            (*b"loca", &loca),
            (*b"maxp", &maxp),
            (*b"name", &name),
        ])
    }

    #[test]
    fn truetype_glyph_parser_rasterizer_and_analysis() {
        let _tracker_guard = lock_dwrite_tracker_for_test();
        // Test both short (`indexToLocFormat = 0`) and long (`indexToLocFormat = 1`) loca tables.
        for loc_fmt in [0i16, 1i16] {
            let bytes = build_glyf_test_ttf(loc_fmt);
            let font = Arc::new(parse_sfnt_font(bytes, 0).expect("valid glyph test ttf"));

            // 1. Space glyph -> empty outline
            let sp = font.glyph_outline(1, Some(' '));
            assert!(sp.is_empty());

            // 2. Simple polygon glyph 'A' (diagonal edge produces AA intermediate values)
            let oa = font.glyph_outline(2, Some('A'));
            assert_eq!(oa.contours.len(), 1);
            let bmp_a = glyph::rasterize_outline(&oa, 0.08, 0.08, 0.0, 0.0);
            assert!(bmp_a.width > 20 && bmp_a.height > 20);
            assert!(bmp_a.alpha.contains(&255), "interior must reach alpha 255");
            assert!(bmp_a.alpha.contains(&0), "exterior must include alpha 0");
            assert!(
                bmp_a.alpha.iter().any(|&a| a > 0 && a < 255),
                "diagonal edge must emit anti-aliased intermediate coverage"
            );

            // 3. Quadratic Bezier glyph 'O' with all-off-curve implicit midpoints
            let oo = font.glyph_outline(3, Some('O'));
            assert_eq!(oo.contours.len(), 1);
            let quad_count = oo.contours[0]
                .segments
                .iter()
                .filter(|s| matches!(s, glyph::GlyphSegment::QuadTo { .. }))
                .count();
            assert_eq!(quad_count, 4);
            let bmp_o = glyph::rasterize_outline(&oo, 0.08, 0.08, 0.0, 0.0);
            assert!(bmp_o.alpha.contains(&255));
            assert!(bmp_o.alpha.iter().any(|&a| a > 0 && a < 255));

            // 4. Compound glyph 'H' combining two translated bars
            let oh = font.glyph_outline(5, Some('H'));
            assert_eq!(oh.contours.len(), 2);
            let bmp_h = glyph::rasterize_outline(&oh, 0.08, 0.08, 0.0, 0.0);
            assert!(bmp_h.width > 30 && bmp_h.alpha.contains(&255));
        }

        // 5. Security bounds: cyclic compound glyph and truncated/oversized glyf data must fail safely.
        let mut cyc_glyf = Vec::new();
        let g0 = encode_compound_glyph(&[(1, 0, 0)]);
        let g1 = encode_compound_glyph(&[(0, 0, 0)]);
        let o0 = 0u32;
        let o1 = g0.len() as u32;
        cyc_glyf.extend_from_slice(&g0);
        cyc_glyf.extend_from_slice(&g1);
        let o2 = cyc_glyf.len() as u32;
        let mut cyc_loca = Vec::new();
        for o in [o0, o1, o2] {
            cyc_loca.extend_from_slice(&o.to_be_bytes());
        }
        assert!(glyph::parse_glyf_outline(&cyc_glyf, &cyc_loca, 1, 2, 0).is_none());
        // Truncated glyf slice
        assert!(glyph::parse_glyf_outline(&cyc_glyf[..4], &cyc_loca, 1, 2, 0).is_none());
        // Truncated loca slice
        assert!(glyph::parse_glyf_outline(&cyc_glyf, &cyc_loca[..4], 1, 2, 0).is_none());
        // Oversized contour count header (> MAX_GLYPH_CONTOURS)
        let mut huge = vec![0u8; 16];
        huge[0..2].copy_from_slice(&500i16.to_be_bytes());
        let huge_loca: [u8; 8] = [0, 0, 0, 0, 0, 0, 0, 16];
        assert!(glyph::parse_glyf_outline(&huge, &huge_loca, 1, 1, 0).is_none());

        // 6. Fallback 5x7 ASCII outline works with no glyf table present
        let fb = fallback_font();
        let fb_a = fb.glyph_outline(fb.glyph_index('A' as u32), Some('A'));
        assert!(!fb_a.is_empty());
        let fb_bmp = glyph::rasterize_outline(&fb_a, 0.04, 0.04, 0.0, 0.0);
        assert!(!fb_bmp.is_empty() && fb_bmp.alpha.contains(&255));

        // 7. COM roundtrip: GetGlyphRunOutline + CreateGlyphRunAnalysis -> CreateAlphaTexture
        #[repr(C)]
        struct MockSink {
            vtbl: *const *const c_void,
            fill_mode: u32,
            begins: u32,
            lines: u32,
            beziers: u32,
            ends: u32,
            closed: u32,
        }
        unsafe extern "win64" fn ms_qi(_: *mut c_void, _: *const Guid, _: *mut *mut c_void) -> i32 {
            E_NOINTERFACE
        }
        unsafe extern "win64" fn ms_ar(_: *mut c_void) -> u32 {
            1
        }
        unsafe extern "win64" fn ms_rel(_: *mut c_void) -> u32 {
            1
        }
        unsafe extern "win64" fn ms_fill(this: *mut c_void, fm: u32) {
            unsafe { (*this.cast::<MockSink>()).fill_mode = fm };
        }
        unsafe extern "win64" fn ms_seg(_: *mut c_void, _: u32) {}
        unsafe extern "win64" fn ms_begin(this: *mut c_void, _: DwritePoint2F, _: u32) {
            unsafe { (*this.cast::<MockSink>()).begins += 1 };
        }
        unsafe extern "win64" fn ms_lines(this: *mut c_void, _: *const DwritePoint2F, n: u32) {
            unsafe { (*this.cast::<MockSink>()).lines += n };
        }
        unsafe extern "win64" fn ms_bz(this: *mut c_void, _: *const DwriteBezierSegment, n: u32) {
            unsafe { (*this.cast::<MockSink>()).beziers += n };
        }
        unsafe extern "win64" fn ms_end(this: *mut c_void, _: u32) {
            unsafe { (*this.cast::<MockSink>()).ends += 1 };
        }
        unsafe extern "win64" fn ms_close(this: *mut c_void) -> i32 {
            unsafe { (*this.cast::<MockSink>()).closed += 1 };
            S_OK
        }
        #[cfg(not(target_arch = "x86_64"))]
        compile_error!("MockSink ABI wrapper expects x86_64");

        let sink_vtbl: [*const c_void; 10] = [
            ms_qi as *const () as *const c_void,
            ms_ar as *const () as *const c_void,
            ms_rel as *const () as *const c_void,
            ms_fill as *const () as *const c_void,
            ms_seg as *const () as *const c_void,
            ms_begin as *const () as *const c_void,
            ms_lines as *const () as *const c_void,
            ms_bz as *const () as *const c_void,
            ms_end as *const () as *const c_void,
            ms_close as *const () as *const c_void,
        ];
        let mut sink = MockSink {
            vtbl: sink_vtbl.as_ptr(),
            fill_mode: 0,
            begins: 0,
            lines: 0,
            beziers: 0,
            ends: 0,
            closed: 0,
        };

        let _ = active_dwrite_object_count();
        unsafe {
            let mut factory: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_dwrite_create_factory(
                    DWRITE_FACTORY_TYPE_SHARED,
                    &IID_IDWRITE_FACTORY,
                    &mut factory
                ),
                S_OK
            );
            let font = Arc::new(parse_sfnt_font(build_glyf_test_ttf(0), 0).unwrap());
            let face = alloc_dwrite_com(DWritePayload::FontFace(font)).cast::<c_void>();

            type FnGetOutline = unsafe extern "win64" fn(
                *mut c_void,
                f32,
                *const u16,
                *const f32,
                *const DwriteGlyphOffset,
                u32,
                i32,
                i32,
                *mut c_void,
            ) -> i32;
            let get_outline: FnGetOutline = vslot(face, 14);
            let gids = [2u16, 3u16, 5u16]; // 'A', 'O', 'H'
            assert_eq!(
                get_outline(
                    face,
                    48.0,
                    gids.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    gids.len() as u32,
                    0,
                    0,
                    (&raw mut sink).cast(),
                ),
                S_OK
            );
            assert_eq!(sink.fill_mode, 1);
            assert_eq!(sink.begins, 4); // 1 ('A') + 1 ('O') + 2 ('H')
            assert_eq!(sink.ends, 4);
            assert_eq!(sink.closed, 1);
            assert!(sink.lines > 0);
            assert_eq!(sink.beziers, 4); // 4 quadratic curves elevated to cubic

            type FnCreateGra = unsafe extern "win64" fn(
                *mut c_void,
                *const DwriteGlyphRun,
                f32,
                *const DwriteMatrix,
                u32,
                u32,
                f32,
                f32,
                *mut *mut c_void,
            ) -> i32;
            let create_gra: FnCreateGra = vslot(factory, 23);
            let gr = DwriteGlyphRun {
                font_face: face,
                font_em_size: 40.0,
                glyph_count: gids.len() as u32,
                glyph_indices: gids.as_ptr(),
                glyph_advances: ptr::null(),
                glyph_offsets: ptr::null(),
                is_sideways: 0,
                bidi_level: 0,
            };
            let mut gra: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_gra(factory, &gr, 1.0, ptr::null(), 0, 0, 10.0, 50.0, &mut gra),
                S_OK
            );
            assert!(!gra.is_null());

            type FnGetBounds = unsafe extern "win64" fn(*mut c_void, u32, *mut DwriteRect) -> i32;
            type FnCreateTex =
                unsafe extern "win64" fn(*mut c_void, u32, *const DwriteRect, *mut u8, u32) -> i32;
            let get_bounds: FnGetBounds = vslot(gra, 3);
            let create_tex: FnCreateTex = vslot(gra, 4);

            let mut rect = DwriteRect::default();
            assert_eq!(get_bounds(gra, DWRITE_TEXTURE_ALIASED_1X1, &mut rect), S_OK);
            let w = (rect.right - rect.left) as usize;
            let h = (rect.bottom - rect.top) as usize;
            assert!(w > 0 && h > 0);

            let mut a1 = vec![0u8; w * h];
            assert_eq!(
                create_tex(
                    gra,
                    DWRITE_TEXTURE_ALIASED_1X1,
                    &rect,
                    a1.as_mut_ptr(),
                    a1.len() as u32
                ),
                S_OK
            );
            assert!(a1.contains(&255));
            assert!(a1.iter().any(|&v| v > 0 && v < 255));

            let mut ct = vec![0u8; w * h * 3];
            assert_eq!(
                create_tex(
                    gra,
                    DWRITE_TEXTURE_CLEARTYPE_3X1,
                    &rect,
                    ct.as_mut_ptr(),
                    ct.len() as u32
                ),
                S_OK
            );
            for i in 0..a1.len() {
                assert_eq!(ct[i * 3], a1[i]);
                assert_eq!(ct[i * 3 + 1], a1[i]);
                assert_eq!(ct[i * 3 + 2], a1[i]);
            }
            // Buffer too small must fail cleanly.
            assert_eq!(
                create_tex(gra, DWRITE_TEXTURE_ALIASED_1X1, &rect, a1.as_mut_ptr(), 1),
                E_INVALIDARG
            );

            type FnRel = unsafe extern "win64" fn(*mut c_void) -> u32;
            let rel: FnRel = vslot(factory, 2);
            assert_eq!(rel(gra), 0);
            assert_eq!(rel(face), 0);
            assert_eq!(rel(factory), 0);
        }
    }

    #[test]
    fn dwrite_desktop_ui_wrapping_alignment_ranges_and_hit_testing() {
        let _os_ext_guard = lock_global_os_ext_for_test();
        let _tracker_guard = lock_dwrite_tracker_for_test();
        let _ = active_dwrite_object_count();

        #[cfg(target_arch = "x86_64")]
        macro_rules! abi {
            ($($tt:tt)*) => { unsafe extern "win64" $($tt)* };
        }
        #[cfg(not(target_arch = "x86_64"))]
        macro_rules! abi {
            ($($tt:tt)*) => { unsafe extern "system" $($tt)* };
        }

        let reg = parse_sfnt_font(
            Arc::new(build_synthetic_ttf("UiSans", "Regular", 400, false)),
            0,
        )
        .expect("reg");
        let bold = parse_sfnt_font(
            Arc::new(build_synthetic_ttf("UiSans", "Bold", 700, false)),
            0,
        )
        .expect("bold");
        let synth_coll = alloc_dwrite_com(DWritePayload::FontCollection(
            FontCollectionData::from_fonts(vec![Arc::new(reg), Arc::new(bold)]),
        ))
        .cast::<c_void>();

        let mut factory: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { hle_dwrite_create_factory(0, &IID_IDWRITE_FACTORY, &mut factory) },
            S_OK
        );

        unsafe {
            let rel: abi!(fn(*mut c_void) -> u32) = vslot(factory, 2);
            let create_tf: abi!(
                fn(
                    *mut c_void,
                    *const u16,
                    *mut c_void,
                    u32,
                    u32,
                    u32,
                    f32,
                    *const u16,
                    *mut *mut c_void,
                ) -> i32
            ) = vslot(factory, 15);
            let create_tl: abi!(
                fn(*mut c_void, *const u16, u32, *mut c_void, f32, f32, *mut *mut c_void) -> i32
            ) = vslot(factory, 18);

            let fam = wide_z("UiSans");
            let loc = wide_z("en-us");
            let mut tf: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_tf(
                    factory,
                    fam.as_ptr(),
                    synth_coll,
                    400,
                    0,
                    5,
                    100.0,
                    loc.as_ptr(),
                    &mut tf
                ),
                S_OK
            );

            // Synthetic font widths at size 100.0: A=70, B=60, space=40, W=90, fallback=50.
            // Text with \r\n, \n, word break, and long unbreakable word "WAAA".
            let text_str = "AB AB\r\nWAAA\nB";
            let txt: Vec<u16> = text_str.encode_utf16().collect();
            let mut tl: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_tl(
                    factory,
                    txt.as_ptr(),
                    txt.len() as u32,
                    tf,
                    200.0,
                    600.0,
                    &mut tl
                ),
                S_OK
            );

            let set_align: abi!(fn(*mut c_void, u32) -> i32) = vslot(tl, 3);
            let set_para: abi!(fn(*mut c_void, u32) -> i32) = vslot(tl, 4);
            let set_wrap: abi!(fn(*mut c_void, u32) -> i32) = vslot(tl, 5);
            let set_weight: abi!(fn(*mut c_void, u32, DwriteTextRange) -> i32) = vslot(tl, 32);
            let set_style: abi!(fn(*mut c_void, u32, DwriteTextRange) -> i32) = vslot(tl, 33);
            let set_ul: abi!(fn(*mut c_void, i32, DwriteTextRange) -> i32) = vslot(tl, 36);
            let set_st: abi!(fn(*mut c_void, i32, DwriteTextRange) -> i32) = vslot(tl, 37);
            let get_weight: abi!(fn(*mut c_void, u32, *mut u32, *mut DwriteTextRange) -> i32) =
                vslot(tl, 47);
            let get_style: abi!(fn(*mut c_void, u32, *mut u32, *mut DwriteTextRange) -> i32) =
                vslot(tl, 48);
            let get_ul: abi!(fn(*mut c_void, u32, *mut i32, *mut DwriteTextRange) -> i32) =
                vslot(tl, 51);
            let get_st: abi!(fn(*mut c_void, u32, *mut i32, *mut DwriteTextRange) -> i32) =
                vslot(tl, 52);
            let get_line_metrics: abi!(
                fn(*mut c_void, *mut DwriteLineMetrics, u32, *mut u32) -> i32
            ) = vslot(tl, 59);
            let get_metrics: abi!(fn(*mut c_void, *mut DwriteTextMetrics) -> i32) = vslot(tl, 60);
            let hit_pt: abi!(
                fn(*mut c_void, f32, f32, *mut i32, *mut i32, *mut DwriteHitTestMetrics) -> i32
            ) = vslot(tl, 64);
            let hit_pos: abi!(
                fn(*mut c_void, u32, i32, *mut f32, *mut f32, *mut DwriteHitTestMetrics) -> i32
            ) = vslot(tl, 65);
            let hit_range: abi!(
                fn(
                    *mut c_void,
                    u32,
                    u32,
                    f32,
                    f32,
                    *mut DwriteHitTestMetrics,
                    u32,
                    *mut u32,
                ) -> i32
            ) = vslot(tl, 66);

            // 1. WRAP: "AB " (170), "AB\r\n" (130), "WA" (160, emergency break), "AA\n" (140), "B" (60) -> 5 lines
            let mut tm = DwriteTextMetrics::default();
            assert_eq!(get_metrics(tl, &mut tm), S_OK);
            assert_eq!(tm.line_count, 5);
            assert_eq!(tm.max_bidi_reordering_depth, 1);

            let mut actual_lines = 0u32;
            let mut lm = [DwriteLineMetrics::default(); 5];
            assert_eq!(
                get_line_metrics(tl, lm.as_mut_ptr(), 5, &mut actual_lines),
                S_OK
            );
            assert_eq!(actual_lines, 5);
            assert_eq!(lm[0].trailing_whitespace_length, 1);
            assert_eq!(lm[1].newline_length, 2); // \r\n
            assert_eq!(lm[3].newline_length, 1); // \n
            assert!(lm[0].height > 0.0 && lm[0].baseline > 0.0);

            // 2. EMERGENCY_BREAK keeps identical character fallback for long words.
            assert_eq!(set_wrap(tl, DWRITE_WORD_WRAPPING_EMERGENCY_BREAK), S_OK);
            assert_eq!(get_metrics(tl, &mut tm), S_OK);
            assert_eq!(tm.line_count, 5);

            // 3. NO_WRAP honors explicit \r\n and \n -> 3 lines.
            assert_eq!(set_wrap(tl, DWRITE_WORD_WRAPPING_NO_WRAP), S_OK);
            assert_eq!(get_metrics(tl, &mut tm), S_OK);
            assert_eq!(tm.line_count, 3);

            // Restore WRAP for alignment & hit-test checks.
            assert_eq!(set_wrap(tl, DWRITE_WORD_WRAPPING_WRAP), S_OK);

            // 4. TextAlignment & ParagraphAlignment shift line origin properly.
            assert_eq!(set_align(tl, DWRITE_TEXT_ALIGNMENT_CENTER), S_OK);
            assert_eq!(set_para(tl, DWRITE_PARAGRAPH_ALIGNMENT_FAR), S_OK);
            assert_eq!(get_metrics(tl, &mut tm), S_OK);
            assert!(tm.left > 0.0, "centered text must have positive left");
            assert!(
                (tm.top + tm.height - 600.0).abs() < 1e-2,
                "far-aligned text must end at maxHeight"
            );

            // Trailing alignment shifts line 0 right edge to maxWidth (200.0).
            assert_eq!(set_align(tl, DWRITE_TEXT_ALIGNMENT_TRAILING), S_OK);
            assert_eq!(set_para(tl, DWRITE_PARAGRAPH_ALIGNMENT_NEAR), S_OK);
            let (mut x_end, mut y_end) = (0.0f32, 0.0f32);
            let mut htm = DwriteHitTestMetrics::default();
            assert_eq!(hit_pos(tl, 1, 1, &mut x_end, &mut y_end, &mut htm), S_OK);
            assert!(
                (x_end - 200.0).abs() < 1e-2,
                "trailing-aligned 'AB' end should be at maxWidth 200, got {x_end}"
            );

            // 5. HitTestPoint <-> HitTestTextPosition round-trip on every non-newline cluster.
            assert_eq!(set_align(tl, DWRITE_TEXT_ALIGNMENT_CENTER), S_OK);
            for pos in [0u32, 1, 3, 4, 7, 8, 9, 10, 12] {
                let (mut px, mut py) = (0.0f32, 0.0f32);
                let mut m1 = DwriteHitTestMetrics::default();
                assert_eq!(hit_pos(tl, pos, 0, &mut px, &mut py, &mut m1), S_OK);
                let (mut tr, mut ins) = (0i32, 0i32);
                let mut m2 = DwriteHitTestMetrics::default();
                assert_eq!(
                    hit_pt(
                        tl,
                        px + 1.0,
                        py + m1.height * 0.5,
                        &mut tr,
                        &mut ins,
                        &mut m2
                    ),
                    S_OK
                );
                assert_eq!(ins, 1, "pos {pos} should be inside");
                assert_eq!(tr, 0, "pos {pos} leading hit");
                assert_eq!(m2.text_position, pos, "round-trip mismatch at pos {pos}");

                // Trailing edge round-trip.
                assert_eq!(hit_pos(tl, pos, 1, &mut px, &mut py, &mut m1), S_OK);
                assert_eq!(
                    hit_pt(
                        tl,
                        px - 1.0,
                        py + m1.height * 0.5,
                        &mut tr,
                        &mut ins,
                        &mut m2
                    ),
                    S_OK
                );
                assert_eq!(ins, 1, "pos {pos} trailing should be inside");
                assert_eq!(tr, 1, "pos {pos} trailing hit");
                assert_eq!(
                    m2.text_position, pos,
                    "trailing round-trip mismatch at pos {pos}"
                );
            }

            // 6. HitTestTextRange across multiple lines + zero-length mid-line caret.
            let mut range_cnt = 0u32;
            let mut boxes = [DwriteHitTestMetrics::default(); 6];
            assert_eq!(
                hit_range(tl, 1, 9, 10.0, 20.0, boxes.as_mut_ptr(), 6, &mut range_cnt),
                S_OK
            );
            assert!(
                range_cnt >= 3,
                "range [1..10) must span 3+ lines, got {range_cnt}"
            );
            assert!(boxes[1].top > boxes[0].top);
            assert_eq!(
                hit_range(tl, 1, 0, 10.0, 20.0, boxes.as_mut_ptr(), 6, &mut range_cnt),
                S_OK
            );
            assert_eq!(range_cnt, 1, "mid-line zero-length caret must yield 1 box");
            assert_eq!(boxes[0].width, 0.0);
            assert_eq!(boxes[0].text_position, 1);

            // 7. Per-range font weight, style, underline, strikethrough & contiguous range getters.
            let r_bold = DwriteTextRange {
                start_position: 3,
                length: 2,
            };
            let r_ul = DwriteTextRange {
                start_position: 0,
                length: 2,
            };
            let r_st = DwriteTextRange {
                start_position: 7,
                length: 4,
            };
            assert_eq!(set_weight(tl, DWRITE_FONT_WEIGHT_BOLD, r_bold), S_OK);
            assert_eq!(set_style(tl, DWRITE_FONT_STYLE_ITALIC, r_bold), S_OK);
            assert_eq!(set_ul(tl, 1, r_ul), S_OK);
            assert_eq!(set_st(tl, 1, r_st), S_OK);

            let mut out_w = 0u32;
            let mut out_st_enum = 0u32;
            let mut out_ul = 0i32;
            let mut out_strike = 0i32;
            let mut out_range = DwriteTextRange::default();
            assert_eq!(get_weight(tl, 3, &mut out_w, &mut out_range), S_OK);
            assert_eq!(out_w, DWRITE_FONT_WEIGHT_BOLD);
            assert_eq!(out_range, r_bold);
            assert_eq!(get_style(tl, 3, &mut out_st_enum, &mut out_range), S_OK);
            assert_eq!(out_st_enum, DWRITE_FONT_STYLE_ITALIC);
            assert_eq!(out_range, r_bold);
            assert_eq!(get_ul(tl, 0, &mut out_ul, &mut out_range), S_OK);
            assert_eq!(out_ul, 1);
            assert_eq!(out_range, r_ul);
            assert_eq!(get_st(tl, 7, &mut out_strike, &mut out_range), S_OK);
            assert_eq!(out_strike, 1);
            assert_eq!(out_range, r_st);

            let extracted = extract_text_layout_runs(tl, 0.0, 0.0).expect("extract layout");
            assert!(extracted.runs.len() >= 3);
            assert!(
                extracted.decorations.len() >= 3,
                "expected coalesced underline + wrapped strikethrough spans, got {:?}",
                extracted.decorations
            );

            assert_eq!(rel(tl), 0);
            assert_eq!(rel(tf), 0);
            assert_eq!(rel(synth_coll), 0);
            assert_eq!(rel(factory), 0);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_custom_ttf_entry233(
        family_id1: &str,
        family_id16: Option<&str>,
        subfamily: &str,
        weight: u16,
        stretch: u16,
        style_bits: u16,
        is_fixed_pitch: bool,
        cmap_ranges: &[(u16, u16, u16)],
    ) -> Vec<u8> {
        let num_glyphs: u16 = 16;
        let mut head = vec![0u8; 54];
        head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes());
        head[18..20].copy_from_slice(&1000u16.to_be_bytes());
        head[36..38].copy_from_slice(&0i16.to_be_bytes());
        head[38..40].copy_from_slice(&(-200i16).to_be_bytes());
        head[40..42].copy_from_slice(&600i16.to_be_bytes());
        head[42..44].copy_from_slice(&800i16.to_be_bytes());

        let mut maxp = vec![0u8; 6];
        maxp[0..4].copy_from_slice(&0x0000_5000u32.to_be_bytes());
        maxp[4..6].copy_from_slice(&num_glyphs.to_be_bytes());

        let mut hhea = vec![0u8; 36];
        hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        hhea[4..6].copy_from_slice(&800i16.to_be_bytes());
        hhea[6..8].copy_from_slice(&(-200i16).to_be_bytes());
        hhea[8..10].copy_from_slice(&150i16.to_be_bytes());
        hhea[10..12].copy_from_slice(&600u16.to_be_bytes());
        hhea[34..36].copy_from_slice(&num_glyphs.to_be_bytes());

        let mut os2 = vec![0u8; 96];
        os2[0..2].copy_from_slice(&4u16.to_be_bytes());
        os2[4..6].copy_from_slice(&weight.to_be_bytes());
        os2[6..8].copy_from_slice(&stretch.to_be_bytes());
        os2[62..64].copy_from_slice(&style_bits.to_be_bytes());
        os2[68..70].copy_from_slice(&800i16.to_be_bytes());
        os2[70..72].copy_from_slice(&(-200i16).to_be_bytes());
        os2[72..74].copy_from_slice(&150i16.to_be_bytes());
        os2[74..76].copy_from_slice(&800u16.to_be_bytes());
        os2[76..78].copy_from_slice(&200u16.to_be_bytes());
        os2[86..88].copy_from_slice(&500i16.to_be_bytes());
        os2[88..90].copy_from_slice(&700i16.to_be_bytes());

        let mut post = vec![0u8; 32];
        post[0..4].copy_from_slice(&0x0003_0000u32.to_be_bytes());
        post[8..10].copy_from_slice(&(-100i16).to_be_bytes());
        post[10..12].copy_from_slice(&50i16.to_be_bytes());
        if is_fixed_pitch {
            post[12..16].copy_from_slice(&1u32.to_be_bytes());
        }

        let mut hmtx = Vec::with_capacity(usize::from(num_glyphs) * 4);
        for _ in 0..num_glyphs {
            hmtx.extend_from_slice(&600u16.to_be_bytes());
            hmtx.extend_from_slice(&50i16.to_be_bytes());
        }

        // Encode `name` records: ID 1, ID 2, optional ID 16, optional ID 17, ID 4 (full name).
        let full_name = format!("{family_id1} {subfamily}");
        let mut entries: Vec<(u16, String)> = vec![
            (1, family_id1.to_owned()),
            (2, subfamily.to_owned()),
            (4, full_name),
        ];
        if let Some(f16) = family_id16 {
            entries.push((16, f16.to_owned()));
            entries.push((17, subfamily.to_owned()));
        }
        let mut str_blob = Vec::new();
        let mut records = Vec::new();
        for (nid, text) in &entries {
            let utf16: Vec<u8> = text.encode_utf16().flat_map(|u| u.to_be_bytes()).collect();
            let off = str_blob.len() as u16;
            str_blob.extend_from_slice(&utf16);
            for v in [3u16, 1, 0x0409, *nid, utf16.len() as u16, off] {
                records.extend_from_slice(&v.to_be_bytes());
            }
        }
        let mut name = Vec::new();
        name.extend_from_slice(&0u16.to_be_bytes());
        name.extend_from_slice(&(entries.len() as u16).to_be_bytes());
        name.extend_from_slice(&((6 + records.len()) as u16).to_be_bytes());
        name.extend_from_slice(&records);
        name.extend_from_slice(&str_blob);

        // Encode Format 4 `cmap` from `(start_cp, end_cp, first_gid)` sorted segments.
        let seg_count = (cmap_ranges.len() + 1) as u16;
        let seg_count_x2 = seg_count * 2;
        let sub_len = 14 + usize::from(seg_count_x2) * 4 + 2;
        let mut sub4 = Vec::new();
        sub4.extend_from_slice(&4u16.to_be_bytes());
        sub4.extend_from_slice(&(sub_len as u16).to_be_bytes());
        sub4.extend_from_slice(&0u16.to_be_bytes());
        sub4.extend_from_slice(&seg_count_x2.to_be_bytes());
        sub4.extend_from_slice(&0u16.to_be_bytes());
        sub4.extend_from_slice(&0u16.to_be_bytes());
        sub4.extend_from_slice(&0u16.to_be_bytes());
        for &(_, end_c, _) in cmap_ranges {
            sub4.extend_from_slice(&end_c.to_be_bytes());
        }
        sub4.extend_from_slice(&0xFFFFu16.to_be_bytes());
        sub4.extend_from_slice(&0u16.to_be_bytes());
        for &(start_c, _, _) in cmap_ranges {
            sub4.extend_from_slice(&start_c.to_be_bytes());
        }
        sub4.extend_from_slice(&0xFFFFu16.to_be_bytes());
        for &(start_c, _, first_gid) in cmap_ranges {
            let delta = (first_gid as i32 - start_c as i32) as i16;
            sub4.extend_from_slice(&delta.to_be_bytes());
        }
        sub4.extend_from_slice(&1i16.to_be_bytes());
        for _ in 0..seg_count {
            sub4.extend_from_slice(&0u16.to_be_bytes());
        }
        let mut cmap = Vec::new();
        cmap.extend_from_slice(&0u16.to_be_bytes());
        cmap.extend_from_slice(&1u16.to_be_bytes());
        cmap.extend_from_slice(&3u16.to_be_bytes());
        cmap.extend_from_slice(&1u16.to_be_bytes());
        cmap.extend_from_slice(&12u32.to_be_bytes());
        cmap.extend_from_slice(&sub4);

        assemble_sfnt_tables(&[
            (*b"OS/2", &os2),
            (*b"cmap", &cmap),
            (*b"head", &head),
            (*b"hhea", &hhea),
            (*b"hmtx", &hmtx),
            (*b"maxp", &maxp),
            (*b"name", &name),
            (*b"post", &post),
        ])
        .as_ref()
        .clone()
    }

    fn build_ttc_container(faces: &[Vec<u8>]) -> Vec<u8> {
        let mut offsets = Vec::with_capacity(faces.len());
        let header_len = 12 + faces.len() * 4;
        let mut cur = header_len;
        for f in faces {
            offsets.push(cur as u32);
            cur += f.len();
        }
        let mut out = Vec::with_capacity(cur);
        out.extend_from_slice(b"ttcf");
        out.extend_from_slice(&1u16.to_be_bytes()); // majorVersion
        out.extend_from_slice(&0u16.to_be_bytes()); // minorVersion
        out.extend_from_slice(&(faces.len() as u32).to_be_bytes());
        for off in &offsets {
            out.extend_from_slice(&off.to_be_bytes());
        }
        // Relocate each face's table directory offsets relative to the TTC start.
        for (face_bytes, &base_off) in faces.iter().zip(offsets.iter()) {
            let mut relocated = face_bytes.clone();
            let num_tables = u16::from_be_bytes([relocated[4], relocated[5]]);
            for i in 0..usize::from(num_tables) {
                let rec = 12 + i * 16;
                let old_off = u32::from_be_bytes([
                    relocated[rec + 8],
                    relocated[rec + 9],
                    relocated[rec + 10],
                    relocated[rec + 11],
                ]);
                let new_off = old_off + base_off;
                relocated[rec + 8..rec + 12].copy_from_slice(&new_off.to_be_bytes());
            }
            out.extend_from_slice(&relocated);
        }
        out
    }

    #[test]
    fn entry233_real_system_font_discovery_and_rasterization() {
        let _tracker_guard = lock_dwrite_tracker_for_test();
        // Check every COM object returned to this test releases to refcount 0 (parallel-safe).
        let dirs = default_system_font_dirs();
        let mut files = Vec::new();
        let mut visited = BTreeSet::new();
        for dir in &dirs {
            collect_font_files_recursive(dir, 0, &mut files, &mut visited, MAX_SYSTEM_FONT_FILES);
        }
        let t0 = std::time::Instant::now();
        let coll_data = build_collection_from_dirs(&dirs);
        let scan_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let total_faces: usize = coll_data.families.iter().map(|f| f.fonts.len()).sum();
        println!(
            "entry233 host font scan: dirs={:?} files={} families={} faces={} scan_ms={:.2}",
            dirs,
            files.len(),
            coll_data.families.len(),
            total_faces,
            scan_ms
        );
        assert!(!coll_data.families.is_empty());
        assert!(
            scan_ms < 5000.0,
            "system font scan too slow: {scan_ms:.2} ms"
        );

        unsafe {
            let mut factory: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_dwrite_create_factory(
                    DWRITE_FACTORY_TYPE_SHARED,
                    &IID_IDWRITE_FACTORY2,
                    &mut factory
                ),
                S_OK
            );
            #[cfg(target_arch = "x86_64")]
            type FnRel = unsafe extern "win64" fn(*mut c_void) -> u32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnRel = unsafe extern "system" fn(*mut c_void) -> u32;
            #[cfg(target_arch = "x86_64")]
            type FnGetSysColl = unsafe extern "win64" fn(*mut c_void, *mut *mut c_void, i32) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnGetSysColl =
                unsafe extern "system" fn(*mut c_void, *mut *mut c_void, i32) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnFindFam =
                unsafe extern "win64" fn(*mut c_void, *const u16, *mut u32, *mut i32) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnFindFam =
                unsafe extern "system" fn(*mut c_void, *const u16, *mut u32, *mut i32) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnGetFam = unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnGetFam = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnGetFamCount = unsafe extern "win64" fn(*mut c_void) -> u32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnGetFamCount = unsafe extern "system" fn(*mut c_void) -> u32;
            #[cfg(target_arch = "x86_64")]
            type FnGetNames = unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnGetNames = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnFirstMatch =
                unsafe extern "win64" fn(*mut c_void, u32, u32, u32, *mut *mut c_void) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnFirstMatch =
                unsafe extern "system" fn(*mut c_void, u32, u32, u32, *mut *mut c_void) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnGetU32 = unsafe extern "win64" fn(*mut c_void) -> u32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnGetU32 = unsafe extern "system" fn(*mut c_void) -> u32;
            #[cfg(target_arch = "x86_64")]
            type FnGetMetrics = unsafe extern "win64" fn(*mut c_void, *mut DwriteFontMetrics);
            #[cfg(not(target_arch = "x86_64"))]
            type FnGetMetrics = unsafe extern "system" fn(*mut c_void, *mut DwriteFontMetrics);
            #[cfg(target_arch = "x86_64")]
            type FnHasChar = unsafe extern "win64" fn(*mut c_void, u32, *mut i32) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnHasChar = unsafe extern "system" fn(*mut c_void, u32, *mut i32) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnCreateFace = unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnCreateFace = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnLsLen = unsafe extern "win64" fn(*mut c_void, u32, *mut u32) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnLsLen = unsafe extern "system" fn(*mut c_void, u32, *mut u32) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnLsStr = unsafe extern "win64" fn(*mut c_void, u32, *mut u16, u32) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnLsStr = unsafe extern "system" fn(*mut c_void, u32, *mut u16, u32) -> i32;

            let rel: FnRel = vslot(factory, 2);
            let get_sys_coll: FnGetSysColl = vslot(factory, 3);
            let mut coll: *mut c_void = ptr::null_mut();
            assert_eq!(get_sys_coll(factory, &mut coll, 0), S_OK);
            let get_fam_cnt: FnGetFamCount = vslot(coll, 3);
            let get_fam: FnGetFam = vslot(coll, 4);
            let find_fam: FnFindFam = vslot(coll, 5);
            assert!(get_fam_cnt(coll) >= 1);

            // Verify Windows-to-Linux family aliasing via FindFamilyName.
            for alias in [
                "Segoe UI",
                "Consolas",
                "Cascadia Mono",
                "Arial",
                "Courier New",
                "Times New Roman",
                "Calibri",
            ] {
                let q = wide_z(alias);
                let (mut idx, mut ex) = (u32::MAX, 0i32);
                assert_eq!(find_fam(coll, q.as_ptr(), &mut idx, &mut ex), S_OK);
                assert_eq!(ex, 1, "expected alias '{alias}' to resolve");
                let mut fam: *mut c_void = ptr::null_mut();
                assert_eq!(get_fam(coll, idx, &mut fam), S_OK);
                let get_names: FnGetNames = vslot(fam, 6);
                let mut lstr: *mut c_void = ptr::null_mut();
                assert_eq!(get_names(fam, &mut lstr), S_OK);
                let ls_len: FnLsLen = vslot(lstr, 7);
                let ls_str: FnLsStr = vslot(lstr, 8);
                let mut nlen = 0u32;
                assert_eq!(ls_len(lstr, 0, &mut nlen), S_OK);
                let mut buf = vec![0u16; nlen as usize + 1];
                assert_eq!(ls_str(lstr, 0, buf.as_mut_ptr(), buf.len() as u32), S_OK);
                let resolved = read_wide_z(&buf);
                println!("  alias '{alias}' -> '{resolved}' (idx={idx})");
                assert!(!resolved.is_empty());

                // Inspect font metadata, HasCharacter('A'), CreateFontFace, and rasterize 'A'.
                if alias == "Segoe UI" || alias == "Consolas" || alias == "Times New Roman" {
                    let first_match: FnFirstMatch = vslot(fam, 7);
                    let mut font: *mut c_void = ptr::null_mut();
                    assert_eq!(
                        first_match(
                            fam,
                            DWRITE_FONT_WEIGHT_NORMAL,
                            DWRITE_FONT_STRETCH_NORMAL,
                            DWRITE_FONT_STYLE_NORMAL,
                            &mut font
                        ),
                        S_OK
                    );
                    let get_w: FnGetU32 = vslot(font, 4);
                    let get_sr: FnGetU32 = vslot(font, 5);
                    let get_face_names: FnGetNames = vslot(font, 8);
                    let get_metrics: FnGetMetrics = vslot(font, 11);
                    let has_char: FnHasChar = vslot(font, 12);
                    let create_face: FnCreateFace = vslot(font, 13);
                    assert!(get_w(font) >= 100);
                    assert!(get_sr(font) >= 1);
                    let mut fnames: *mut c_void = ptr::null_mut();
                    assert_eq!(get_face_names(font, &mut fnames), S_OK);
                    assert_eq!(rel(fnames), 0);
                    let mut fm = DwriteFontMetrics::default();
                    get_metrics(font, &mut fm);
                    assert!(fm.design_units_per_em > 0);
                    assert!(fm.ascent > 0);
                    let mut has_a = 0i32;
                    assert_eq!(has_char(font, u32::from(b'A'), &mut has_a), S_OK);
                    assert_eq!(has_a, 1, "expected '{resolved}' to contain 'A'");
                    let mut face: *mut c_void = ptr::null_mut();
                    assert_eq!(create_face(font, &mut face), S_OK);
                    let sfnt = font_face_sfnt(face).expect("face sfnt");
                    let gid = sfnt.glyph_index(u32::from(b'A'));
                    assert_ne!(gid, 0);
                    let outline = sfnt.glyph_outline(gid, Some('A'));
                    assert!(!outline.contours.is_empty());
                    let scale = 32.0 / f32::from(sfnt.units_per_em);
                    let xform = glyph::GlyphTransform {
                        m11: scale,
                        m12: 0.0,
                        m21: 0.0,
                        m22: -scale,
                        dx: 2.0,
                        dy: 30.0,
                    };
                    let bmp = glyph::rasterize_outline_matrix(&outline, xform);
                    let nonzero = bmp.alpha.iter().filter(|&&a| a > 0).count();
                    assert!(
                        nonzero > 0,
                        "expected real rasterized pixels for '{resolved}' 'A'"
                    );
                    assert_eq!(rel(face), 0);
                    assert_eq!(rel(font), 0);
                }

                assert_eq!(rel(lstr), 0);
                assert_eq!(rel(fam), 0);
            }

            // Verify checkForUpdates=1 refreshes cleanly without deadlocking.
            let mut coll2: *mut c_void = ptr::null_mut();
            assert_eq!(get_sys_coll(factory, &mut coll2, 1), S_OK);
            assert!(get_fam_cnt(coll2) >= 1);
            assert_eq!(rel(coll2), 0);
            assert_eq!(rel(coll), 0);
            assert_eq!(rel(factory), 0);
        }
    }

    #[test]
    fn entry233_ttc_multiface_aliases_and_matching() {
        let _tracker_guard = lock_dwrite_tracker_for_test();
        let tmp_dir =
            std::env::temp_dir().join(format!("al_dwrite_entry233_ttc_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let face0 = build_custom_ttf_entry233(
            "Studio Sans Alt",
            Some("Studio Sans"),
            "Regular",
            400,
            5,
            0x00C0,
            false,
            &[(0x0041, 0x0044, 1)],
        );
        let face1 = build_custom_ttf_entry233(
            "Studio Sans Bold",
            Some("Studio Sans"),
            "Bold Italic",
            700,
            5,
            0x00A1, // BOLD + ITALIC + USE_TYPO_METRICS
            false,
            &[(0x0041, 0x0044, 1)],
        );
        let face2 = build_custom_ttf_entry233(
            "Studio Mono",
            None,
            "Regular",
            400,
            5,
            0x00C0,
            true,
            &[(0x0041, 0x0044, 1)],
        );
        let ttc = build_ttc_container(&[face0, face1, face2]);
        std::fs::write(tmp_dir.join("studio_bundle.ttc"), &ttc).unwrap();

        let sym_ttf = build_custom_ttf_entry233(
            "Studio Symbols",
            None,
            "Regular",
            400,
            5,
            0x00C0,
            false,
            &[(0x03A9, 0x03A9, 1)],
        );
        std::fs::write(tmp_dir.join("studio_symbols.ttf"), &sym_ttf).unwrap();

        let coll_data = build_collection_from_dirs(std::slice::from_ref(&tmp_dir));
        let coll = alloc_dwrite_com(DWritePayload::FontCollection(coll_data)).cast::<c_void>();

        unsafe {
            #[cfg(target_arch = "x86_64")]
            type FnRel = unsafe extern "win64" fn(*mut c_void) -> u32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnRel = unsafe extern "system" fn(*mut c_void) -> u32;
            #[cfg(target_arch = "x86_64")]
            type FnFindFam =
                unsafe extern "win64" fn(*mut c_void, *const u16, *mut u32, *mut i32) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnFindFam =
                unsafe extern "system" fn(*mut c_void, *const u16, *mut u32, *mut i32) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnGetFam = unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnGetFam = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnGetU32 = unsafe extern "win64" fn(*mut c_void) -> u32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnGetU32 = unsafe extern "system" fn(*mut c_void) -> u32;
            #[cfg(target_arch = "x86_64")]
            type FnGetFont = unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnGetFont = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnMatch =
                unsafe extern "win64" fn(*mut c_void, u32, u32, u32, *mut *mut c_void) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnMatch =
                unsafe extern "system" fn(*mut c_void, u32, u32, u32, *mut *mut c_void) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnGetInfo =
                unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void, *mut i32) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnGetInfo =
                unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void, *mut i32) -> i32;

            let rel: FnRel = vslot(coll, 2);
            let get_fam_cnt: FnGetU32 = vslot(coll, 3);
            let get_fam: FnGetFam = vslot(coll, 4);
            let find_fam: FnFindFam = vslot(coll, 5);
            assert_eq!(get_fam_cnt(coll), 3);

            // Both ID 16 ("Studio Sans") and legacy ID 1 ("Studio Sans Alt", "Studio Sans Bold") resolve.
            let mut sans_idx = u32::MAX;
            for name in ["Studio Sans", "Studio Sans Alt", "studio sans bold"] {
                let q = wide_z(name);
                let (mut idx, mut ex) = (u32::MAX, 0i32);
                assert_eq!(find_fam(coll, q.as_ptr(), &mut idx, &mut ex), S_OK);
                assert_eq!(ex, 1, "expected '{name}' to resolve");
                if name == "Studio Sans" {
                    sans_idx = idx;
                } else {
                    assert_eq!(idx, sans_idx);
                }
            }

            // Windows-to-Linux aliasing resolves to matching category families.
            let q_mono = wide_z("Consolas");
            let (mut mono_idx, mut mono_ex) = (u32::MAX, 0i32);
            assert_eq!(
                find_fam(coll, q_mono.as_ptr(), &mut mono_idx, &mut mono_ex),
                S_OK
            );
            assert_eq!(mono_ex, 1);
            let q_segoe = wide_z("Segoe UI");
            let (mut seg_idx, mut seg_ex) = (u32::MAX, 0i32);
            assert_eq!(
                find_fam(coll, q_segoe.as_ptr(), &mut seg_idx, &mut seg_ex),
                S_OK
            );
            assert_eq!((seg_idx, seg_ex), (sans_idx, 1));
            assert_ne!(mono_idx, sans_idx);

            // GetFirstMatchingFont / GetMatchingFonts on TTC family sorted by (weight, stretch, style).
            let mut fam: *mut c_void = ptr::null_mut();
            assert_eq!(get_fam(coll, sans_idx, &mut fam), S_OK);
            let get_fcnt: FnGetU32 = vslot(fam, 4);
            let get_first: FnMatch = vslot(fam, 7);
            let get_matching: FnMatch = vslot(fam, 8);
            assert_eq!(get_fcnt(fam), 2);

            let mut f_bold_it: *mut c_void = ptr::null_mut();
            assert_eq!(
                get_first(fam, 700, 5, DWRITE_FONT_STYLE_ITALIC, &mut f_bold_it),
                S_OK
            );
            let get_w: FnGetU32 = vslot(f_bold_it, 4);
            let get_st: FnGetU32 = vslot(f_bold_it, 6);
            assert_eq!(
                (get_w(f_bold_it), get_st(f_bold_it)),
                (700, DWRITE_FONT_STYLE_ITALIC)
            );

            // Oblique (1) prefers Italic (2) over Normal (0).
            let mut f_oblique: *mut c_void = ptr::null_mut();
            assert_eq!(
                get_first(fam, 0, 0, DWRITE_FONT_STYLE_OBLIQUE, &mut f_oblique),
                S_OK
            );
            assert_eq!(get_st(f_oblique), DWRITE_FONT_STYLE_ITALIC);

            // Informational strings IDs 11, 12, 13, 14, 16 all exist.
            let get_info: FnGetInfo = vslot(f_bold_it, 9);
            for info_id in [11u32, 12, 13, 14, 16] {
                let mut ls: *mut c_void = ptr::null_mut();
                let mut ex = 0i32;
                assert_eq!(get_info(f_bold_it, info_id, &mut ls, &mut ex), S_OK);
                assert_eq!(ex, 1, "expected info string ID {info_id} to exist");
                assert!(!ls.is_null());
                assert_eq!(rel(ls), 0);
            }

            let mut list: *mut c_void = ptr::null_mut();
            assert_eq!(
                get_matching(fam, 400, 5, DWRITE_FONT_STYLE_NORMAL, &mut list),
                S_OK
            );
            let list_cnt: FnGetU32 = vslot(list, 4);
            let list_get: FnGetFont = vslot(list, 5);
            assert_eq!(list_cnt(list), 2);
            let mut first: *mut c_void = ptr::null_mut();
            assert_eq!(list_get(list, 0, &mut first), S_OK);
            assert_eq!(get_w(first), 400);

            assert_eq!(rel(first), 0);
            assert_eq!(rel(list), 0);
            assert_eq!(rel(f_oblique), 0);
            assert_eq!(rel(f_bold_it), 0);
            assert_eq!(rel(fam), 0);
            assert_eq!(rel(coll), 0);
        }
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn entry233_al_font_dirs_split_and_fallback_map_characters() {
        let _tracker_guard = lock_dwrite_tracker_for_test();
        assert_eq!(
            split_font_dirs("/usr/share/fonts:/usr/local/share/fonts"),
            vec![
                PathBuf::from("/usr/share/fonts"),
                PathBuf::from("/usr/local/share/fonts")
            ]
        );
        assert_eq!(
            split_font_dirs(r"C:\Windows\Fonts;D:\Custom\Fonts;"),
            vec![
                PathBuf::from(r"C:\Windows\Fonts"),
                PathBuf::from(r"D:\Custom\Fonts")
            ]
        );
        assert_eq!(
            split_font_dirs(r"C:\Fonts:D:/MoreFonts"),
            vec![PathBuf::from(r"C:\Fonts"), PathBuf::from(r"D:/MoreFonts")]
        );

        let base_font = Arc::new(
            parse_sfnt_font(
                Arc::new(build_custom_ttf_entry233(
                    "Base Mono",
                    None,
                    "Regular",
                    400,
                    5,
                    0x00C0,
                    true,
                    &[(0x0041, 0x0042, 1)],
                )),
                0,
            )
            .unwrap(),
        );
        let sym_font = Arc::new(
            parse_sfnt_font(
                Arc::new(build_custom_ttf_entry233(
                    "Fallback Omega",
                    None,
                    "Regular",
                    400,
                    5,
                    0x00C0,
                    false,
                    &[(0x03A9, 0x03A9, 1)],
                )),
                0,
            )
            .unwrap(),
        );
        let coll_data = FontCollectionData::from_fonts(vec![base_font, sym_font]);
        let fb_obj = alloc_dwrite_com(DWritePayload::FontFallback(Arc::new(FontFallbackData {
            base_coll: Arc::clone(&coll_data),
            mappings: Vec::new(),
        })))
        .cast::<c_void>();
        let base_coll_obj =
            alloc_dwrite_com(DWritePayload::FontCollection(coll_data)).cast::<c_void>();

        #[repr(C)]
        struct MockTextSource {
            vtbl: *const *const c_void,
            text: Vec<u16>,
        }
        unsafe extern "system" fn mock_get_text_sys(
            this: *mut c_void,
            pos: u32,
            out_ptr: *mut *const u16,
            out_len: *mut u32,
        ) -> i32 {
            let src = unsafe { &*this.cast::<MockTextSource>() };
            let start = (pos as usize).min(src.text.len());
            unsafe {
                ptr::write_unaligned(out_ptr, src.text.as_ptr().add(start));
                ptr::write_unaligned(out_len, (src.text.len() - start) as u32);
            }
            S_OK
        }
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn mock_get_text_win(
            this: *mut c_void,
            pos: u32,
            out_ptr: *mut *const u16,
            out_len: *mut u32,
        ) -> i32 {
            unsafe { mock_get_text_sys(this, pos, out_ptr, out_len) }
        }
        #[cfg(target_arch = "x86_64")]
        let mock_fn = mock_get_text_win as *const () as usize;
        #[cfg(not(target_arch = "x86_64"))]
        let mock_fn = mock_get_text_sys as *const () as usize;
        let mock_vtbl = [0usize, 0usize, 0usize, mock_fn];
        let mut mock_src = MockTextSource {
            vtbl: mock_vtbl.as_ptr().cast(),
            text: "AB\u{03A9}".encode_utf16().collect(),
        };

        unsafe {
            #[cfg(target_arch = "x86_64")]
            type FnRel = unsafe extern "win64" fn(*mut c_void) -> u32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnRel = unsafe extern "system" fn(*mut c_void) -> u32;
            #[cfg(target_arch = "x86_64")]
            type FnQi = unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnQi =
                unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnGetSysFb = unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnGetSysFb = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnMapChars = unsafe extern "win64" fn(
                *mut c_void,
                *mut c_void,
                u32,
                u32,
                *mut c_void,
                *const u16,
                u32,
                u32,
                u32,
                *mut u32,
                *mut *mut c_void,
                *mut f32,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnMapChars = unsafe extern "system" fn(
                *mut c_void,
                *mut c_void,
                u32,
                u32,
                *mut c_void,
                *const u16,
                u32,
                u32,
                u32,
                *mut u32,
                *mut *mut c_void,
                *mut f32,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnHasChar = unsafe extern "win64" fn(*mut c_void, u32, *mut i32) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnHasChar = unsafe extern "system" fn(*mut c_void, u32, *mut i32) -> i32;

            // Verify IDWriteFactory2::GetSystemFontFallback (slot 26) returns a valid object.
            let mut factory: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_dwrite_create_factory(
                    DWRITE_FACTORY_TYPE_SHARED,
                    &IID_IDWRITE_FACTORY2,
                    &mut factory
                ),
                S_OK
            );
            let get_sys_fb: FnGetSysFb = vslot(factory, 26);
            let mut sys_fb: *mut c_void = ptr::null_mut();
            assert_eq!(get_sys_fb(factory, &mut sys_fb), S_OK);
            let qi: FnQi = vslot(sys_fb, 0);
            let mut sys_fb_qi: *mut c_void = ptr::null_mut();
            assert_eq!(qi(sys_fb, &IID_IDWRITE_FONT_FALLBACK, &mut sys_fb_qi), S_OK);
            let rel: FnRel = vslot(sys_fb, 2);
            assert_eq!(rel(sys_fb_qi), 1);
            assert_eq!(rel(sys_fb), 0);
            assert_eq!(rel(factory), 0);

            let map_chars: FnMapChars = vslot(fb_obj, 3);
            let base_fam = wide_z("Base Mono");

            // Position 0 ("AB"): mapped to Base Mono, length 2.
            let (mut m_len, mut m_scale) = (0u32, 0.0f32);
            let mut m_font: *mut c_void = ptr::null_mut();
            assert_eq!(
                map_chars(
                    fb_obj,
                    (&mut mock_src as *mut MockTextSource).cast(),
                    0,
                    3,
                    base_coll_obj,
                    base_fam.as_ptr(),
                    400,
                    0,
                    5,
                    &mut m_len,
                    &mut m_font,
                    &mut m_scale
                ),
                S_OK
            );
            assert_eq!(m_len, 2);
            assert!((m_scale - 1.0).abs() < 1e-6);
            assert!(!m_font.is_null());
            assert_eq!(rel(m_font), 0);

            // Position 2 (U+03A9): Base Mono lacks Omega, so falls back to Fallback Omega.
            let (mut f_len, mut f_scale) = (0u32, 0.0f32);
            let mut f_font: *mut c_void = ptr::null_mut();
            assert_eq!(
                map_chars(
                    fb_obj,
                    (&mut mock_src as *mut MockTextSource).cast(),
                    2,
                    1,
                    base_coll_obj,
                    base_fam.as_ptr(),
                    400,
                    0,
                    5,
                    &mut f_len,
                    &mut f_font,
                    &mut f_scale
                ),
                S_OK
            );
            assert_eq!(f_len, 1);
            assert!((f_scale - 1.0).abs() < 1e-6);
            assert!(!f_font.is_null());
            let has_char: FnHasChar = vslot(f_font, 12);
            let mut has_omega = 0i32;
            assert_eq!(has_char(f_font, 0x03A9, &mut has_omega), S_OK);
            assert_eq!(has_omega, 1);
            assert_eq!(rel(f_font), 0);

            assert_eq!(rel(base_coll_obj), 0);
            assert_eq!(rel(fb_obj), 0);
        }
    }

    #[test]
    fn entry233_text_layout_auto_resolves_system_font() {
        let _tracker_guard = lock_dwrite_tracker_for_test();
        unsafe {
            let mut factory: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_dwrite_create_factory(
                    DWRITE_FACTORY_TYPE_SHARED,
                    &IID_IDWRITE_FACTORY,
                    &mut factory
                ),
                S_OK
            );
            #[cfg(target_arch = "x86_64")]
            type FnRel = unsafe extern "win64" fn(*mut c_void) -> u32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnRel = unsafe extern "system" fn(*mut c_void) -> u32;
            #[cfg(target_arch = "x86_64")]
            type FnCreateTf = unsafe extern "win64" fn(
                *mut c_void,
                *const u16,
                *mut c_void,
                u32,
                u32,
                u32,
                f32,
                *const u16,
                *mut *mut c_void,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnCreateTf = unsafe extern "system" fn(
                *mut c_void,
                *const u16,
                *mut c_void,
                u32,
                u32,
                u32,
                f32,
                *const u16,
                *mut *mut c_void,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type FnCreateTl = unsafe extern "win64" fn(
                *mut c_void,
                *const u16,
                u32,
                *mut c_void,
                f32,
                f32,
                *mut *mut c_void,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type FnCreateTl = unsafe extern "system" fn(
                *mut c_void,
                *const u16,
                u32,
                *mut c_void,
                f32,
                f32,
                *mut *mut c_void,
            ) -> i32;

            let rel: FnRel = vslot(factory, 2);
            let create_tf: FnCreateTf = vslot(factory, 15);
            let create_tl: FnCreateTl = vslot(factory, 18);

            let fam = wide_z("Segoe UI");
            let loc = wide_z("en-us");
            let mut tf: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_tf(
                    factory,
                    fam.as_ptr(),
                    ptr::null_mut(), // auto-resolve from system font collection
                    DWRITE_FONT_WEIGHT_NORMAL,
                    DWRITE_FONT_STYLE_NORMAL,
                    DWRITE_FONT_STRETCH_NORMAL,
                    24.0,
                    loc.as_ptr(),
                    &mut tf
                ),
                S_OK
            );
            let txt: Vec<u16> = "Hi!".encode_utf16().collect();
            let mut tl: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_tl(
                    factory,
                    txt.as_ptr(),
                    txt.len() as u32,
                    tf,
                    200.0,
                    60.0,
                    &mut tl
                ),
                S_OK
            );

            let extracted = extract_text_layout_runs(tl, 4.0, 4.0).expect("extract layout runs");
            assert!(!extracted.runs.is_empty());
            let run = &extracted.runs[0];
            assert!(!run.glyph_indices.is_empty());
            let scale = run.font_em_size / f32::from(run.font.units_per_em);
            let mut total_nonzero = 0usize;
            for &gid in &run.glyph_indices {
                let outline = run.font.glyph_outline(gid, None);
                let bmp = glyph::rasterize_outline_matrix(
                    &outline,
                    glyph::GlyphTransform {
                        m11: scale,
                        m12: 0.0,
                        m21: 0.0,
                        m22: -scale,
                        dx: 2.0,
                        dy: 24.0,
                    },
                );
                total_nonzero += bmp.alpha.iter().filter(|&&a| a > 0).count();
            }
            assert!(
                total_nonzero > 0,
                "expected non-zero rasterized glyph pixels from auto-resolved system font '{}'",
                run.font.primary_family_name()
            );

            assert_eq!(rel(tl), 0);
            assert_eq!(rel(tf), 0);
            assert_eq!(rel(factory), 0);
        }
    }

    #[test]
    fn dwrite_custom_loaders_and_font_file_stream_round_trip() {
        let _os_ext_guard = lock_global_os_ext_for_test();
        let _tracker_guard = lock_dwrite_tracker_for_test();
        #[cfg(target_arch = "x86_64")]
        macro_rules! abi_fn {
            (fn($($arg:ty),* $(,)?) -> $ret:ty) => { unsafe extern "win64" fn($($arg),*) -> $ret };
            (fn($($arg:ty),* $(,)?)) => { unsafe extern "win64" fn($($arg),*) };
        }
        #[cfg(not(target_arch = "x86_64"))]
        macro_rules! abi_fn {
            (fn($($arg:ty),* $(,)?) -> $ret:ty) => { unsafe extern "system" fn($($arg),*) -> $ret };
            (fn($($arg:ty),* $(,)?)) => { unsafe extern "system" fn($($arg),*) };
        }
        unsafe {
            let mut factory: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_dwrite_create_factory(0, &IID_IDWRITE_FACTORY2, &mut factory),
                S_OK
            );
            type FnRel = abi_fn!(fn(*mut c_void) -> u32);
            type FnRegUnreg = abi_fn!(fn(*mut c_void, *mut c_void) -> i32);
            type FnCreateCustomColl =
                abi_fn!(fn(*mut c_void, *mut c_void, *const c_void, u32, *mut *mut c_void) -> i32);
            type FnCreateFileRef =
                abi_fn!(fn(*mut c_void, *const u16, *const c_void, *mut *mut c_void) -> i32);
            type FnCreateFontFace = abi_fn!(
                fn(*mut c_void, u32, u32, *const *mut c_void, u32, u32, *mut *mut c_void) -> i32
            );
            type FnGetFiles = abi_fn!(fn(*mut c_void, *mut u32, *mut *mut c_void) -> i32);
            type FnGetRefKey = abi_fn!(fn(*mut c_void, *mut *const c_void, *mut u32) -> i32);
            type FnGetLoader = abi_fn!(fn(*mut c_void, *mut *mut c_void) -> i32);
            type FnCreateStream =
                abi_fn!(fn(*mut c_void, *const c_void, u32, *mut *mut c_void) -> i32);
            type FnReadFrag =
                abi_fn!(fn(*mut c_void, *mut *const c_void, u64, u64, *mut *mut c_void) -> i32);
            type FnRelFrag = abi_fn!(fn(*mut c_void, *mut c_void));
            type FnGetSize = abi_fn!(fn(*mut c_void, *mut u64) -> i32);
            type FnGetLwt = abi_fn!(fn(*mut c_void, *mut u64) -> i32);
            type FnCount = abi_fn!(fn(*mut c_void) -> u32);

            let rel: FnRel = vslot(factory, 2);
            let create_custom_coll: FnCreateCustomColl = vslot(factory, 4);
            let reg_coll: FnRegUnreg = vslot(factory, 5);
            let unreg_coll: FnRegUnreg = vslot(factory, 6);
            let create_file_ref: FnCreateFileRef = vslot(factory, 7);
            let create_face: FnCreateFontFace = vslot(factory, 9);
            let reg_file: FnRegUnreg = vslot(factory, 13);
            let unreg_file: FnRegUnreg = vslot(factory, 14);

            // 1. Register / duplicate / unregister font file loader and collection loader.
            let fake_file_loader = 0x5555_0100usize as *mut c_void;
            assert_eq!(reg_file(factory, fake_file_loader), S_OK);
            assert_eq!(
                reg_file(factory, fake_file_loader),
                DWRITE_E_ALREADYREGISTERED
            );
            assert_eq!(unreg_file(factory, fake_file_loader), S_OK);
            assert_eq!(unreg_file(factory, fake_file_loader), E_INVALIDARG);

            let fake_coll_loader = 0x5555_0200usize as *mut c_void;
            assert_eq!(reg_coll(factory, fake_coll_loader), S_OK);
            assert_eq!(
                reg_coll(factory, fake_coll_loader),
                DWRITE_E_ALREADYREGISTERED
            );
            assert_eq!(unreg_coll(factory, fake_coll_loader), S_OK);
            assert_eq!(unreg_coll(factory, fake_coll_loader), E_INVALIDARG);

            // 2. Write synthetic SFNT to a VFS-mounted temp dir and verify CreateCustomFontCollection + FontFileStream.
            let font_bytes = build_synthetic_ttf("Entry236 Mono", "Regular", 400, false);
            let tmp_dir = std::env::temp_dir().join(format!(
                "al_dwrite_entry236_{}_{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos())
            ));
            std::fs::create_dir_all(&tmp_dir).expect("create temp font dir");
            let tmp_path = tmp_dir.join("entry236.ttf");
            std::fs::write(&tmp_path, &font_bytes).expect("write temp font");
            let vfs = Arc::new(VfsRouter::default());
            vfs.mount_root("W:\\", &tmp_dir).expect("mount W:\\");
            default_os_ext().wic.attach_vfs(vfs);
            let path_w = wide_z("W:\\entry236.ttf");
            let mut ff: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_file_ref(factory, path_w.as_ptr(), ptr::null(), &mut ff),
                S_OK
            );

            // Synthetic IDWriteFontFileEnumerator returning `ff` once.
            #[repr(C)]
            struct FakeEnum {
                vtbl: *const usize,
                ff: *mut c_void,
                step: u32,
            }
            #[cfg(target_arch = "x86_64")]
            unsafe extern "win64" fn fake_enum_rel(_this: *mut c_void) -> u32 {
                0
            }
            #[cfg(not(target_arch = "x86_64"))]
            unsafe extern "system" fn fake_enum_rel(_this: *mut c_void) -> u32 {
                0
            }
            #[cfg(target_arch = "x86_64")]
            unsafe extern "win64" fn fake_move_next(this: *mut c_void, has: *mut i32) -> i32 {
                let e = unsafe { &mut *this.cast::<FakeEnum>() };
                if e.step == 0 {
                    e.step = 1;
                    unsafe { ptr::write_unaligned(has, 1) };
                } else {
                    unsafe { ptr::write_unaligned(has, 0) };
                }
                S_OK
            }
            #[cfg(not(target_arch = "x86_64"))]
            unsafe extern "system" fn fake_move_next(this: *mut c_void, has: *mut i32) -> i32 {
                let e = unsafe { &mut *this.cast::<FakeEnum>() };
                if e.step == 0 {
                    e.step = 1;
                    unsafe { ptr::write_unaligned(has, 1) };
                } else {
                    unsafe { ptr::write_unaligned(has, 0) };
                }
                S_OK
            }
            #[cfg(target_arch = "x86_64")]
            unsafe extern "win64" fn fake_get_cur(this: *mut c_void, out: *mut *mut c_void) -> i32 {
                let e = unsafe { &mut *this.cast::<FakeEnum>() };
                let add_ref: FnRel = unsafe { vslot(e.ff, 1) };
                let _ = unsafe { add_ref(e.ff) };
                unsafe { ptr::write_unaligned(out, e.ff) };
                S_OK
            }
            #[cfg(not(target_arch = "x86_64"))]
            unsafe extern "system" fn fake_get_cur(
                this: *mut c_void,
                out: *mut *mut c_void,
            ) -> i32 {
                let e = unsafe { &mut *this.cast::<FakeEnum>() };
                let add_ref: FnRel = unsafe { vslot(e.ff, 1) };
                let _ = unsafe { add_ref(e.ff) };
                unsafe { ptr::write_unaligned(out, e.ff) };
                S_OK
            }

            let enum_vtbl: [usize; 5] = [
                0,
                0,
                fake_enum_rel as *const () as usize,
                fake_move_next as *const () as usize,
                fake_get_cur as *const () as usize,
            ];
            let mut fake_enum = FakeEnum {
                vtbl: enum_vtbl.as_ptr(),
                ff,
                step: 0,
            };

            #[repr(C)]
            struct FakeCollLoader {
                vtbl: *const usize,
                enumerator: *mut c_void,
            }
            #[cfg(target_arch = "x86_64")]
            unsafe extern "win64" fn fake_create_enum(
                this: *mut c_void,
                _factory: *mut c_void,
                _key: *const c_void,
                _key_sz: u32,
                out: *mut *mut c_void,
            ) -> i32 {
                let l = unsafe { &*this.cast::<FakeCollLoader>() };
                unsafe { ptr::write_unaligned(out, l.enumerator) };
                S_OK
            }
            #[cfg(not(target_arch = "x86_64"))]
            unsafe extern "system" fn fake_create_enum(
                this: *mut c_void,
                _factory: *mut c_void,
                _key: *const c_void,
                _key_sz: u32,
                out: *mut *mut c_void,
            ) -> i32 {
                let l = unsafe { &*this.cast::<FakeCollLoader>() };
                unsafe { ptr::write_unaligned(out, l.enumerator) };
                S_OK
            }
            let coll_loader_vtbl: [usize; 4] = [0, 0, 0, fake_create_enum as *const () as usize];
            let mut fake_coll = FakeCollLoader {
                vtbl: coll_loader_vtbl.as_ptr(),
                enumerator: (&raw mut fake_enum).cast(),
            };

            let mut coll: *mut c_void = ptr::null_mut();
            let key = 0x1234u32;
            assert_eq!(
                create_custom_coll(
                    factory,
                    (&raw mut fake_coll).cast(),
                    (&raw const key).cast(),
                    4,
                    &mut coll
                ),
                S_OK
            );
            let get_fam_count: FnCount = vslot(coll, 3);
            assert_eq!(get_fam_count(coll), 1);
            assert_eq!(rel(coll), 0);

            // 3. Round-trip FontFace -> GetFiles -> GetLoader -> CreateStreamFromKey -> FontFileStream.
            let files = [ff];
            let mut face: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_face(
                    factory,
                    DWRITE_FONT_FACE_TYPE_TRUETYPE,
                    1,
                    files.as_ptr(),
                    0,
                    0,
                    &mut face
                ),
                S_OK
            );
            let get_files: FnGetFiles = vslot(face, 4);
            let mut num_files = 1u32;
            let mut out_ff: *mut c_void = ptr::null_mut();
            assert_eq!(get_files(face, &mut num_files, &mut out_ff), S_OK);
            assert_eq!(num_files, 1);

            let get_ref_key: FnGetRefKey = vslot(out_ff, 3);
            let get_loader: FnGetLoader = vslot(out_ff, 4);
            let mut ref_key: *const c_void = ptr::null();
            let mut ref_key_sz = 0u32;
            assert_eq!(get_ref_key(out_ff, &mut ref_key, &mut ref_key_sz), S_OK);
            let mut loader: *mut c_void = ptr::null_mut();
            assert_eq!(get_loader(out_ff, &mut loader), S_OK);

            let create_stream: FnCreateStream = vslot(loader, 3);
            let mut stream: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_stream(loader, ref_key, ref_key_sz, &mut stream),
                S_OK
            );

            let get_size: FnGetSize = vslot(stream, 5);
            let read_frag: FnReadFrag = vslot(stream, 3);
            let rel_frag: FnRelFrag = vslot(stream, 4);
            let get_lwt: FnGetLwt = vslot(stream, 6);
            let mut fsz = 0u64;
            assert_eq!(get_size(stream, &mut fsz), S_OK);
            assert_eq!(fsz as usize, font_bytes.len());
            let mut lwt = 42u64;
            assert_eq!(get_lwt(stream, &mut lwt), S_OK);
            assert_eq!(lwt, 0);
            let mut frag_ptr: *const c_void = ptr::null();
            let mut frag_ctx: *mut c_void = ptr::null_mut();
            assert_eq!(
                read_frag(stream, &mut frag_ptr, 0, fsz, &mut frag_ctx),
                S_OK
            );
            let round_trip = std::slice::from_raw_parts(frag_ptr.cast::<u8>(), fsz as usize);
            assert_eq!(round_trip, font_bytes.as_slice());
            rel_frag(stream, frag_ctx);

            assert_eq!(rel(stream), 0);
            assert_eq!(rel(loader), 0);
            assert_eq!(rel(out_ff), 0);
            assert_eq!(rel(face), 0);
            assert_eq!(rel(ff), 0);
            assert_eq!(rel(factory), 0);
            let _ = std::fs::remove_dir_all(&tmp_dir);
        }
    }

    #[test]
    fn dwrite_units_per_em_16384_and_glyph_extremes_do_not_overflow() {
        // units_per_em == 16384 previously panicked in debug on `(units_per_em * 4) / 5` u16 math.
        let mut head = vec![0u8; 54];
        head[18..20].copy_from_slice(&16384u16.to_be_bytes());
        let mut maxp = vec![0u8; 6];
        maxp[4..6].copy_from_slice(&1u16.to_be_bytes());
        let mut hhea = vec![0u8; 36];
        hhea[4..6].copy_from_slice(&(-1i16).to_be_bytes()); // forces fallback `(units_per_em * 4) / 5`
        hhea[34..36].copy_from_slice(&1u16.to_be_bytes());
        let hmtx = vec![0u8; 4];

        let mut tables: Vec<(&[u8; 4], Vec<u8>)> = vec![
            (b"head", head),
            (b"hhea", hhea),
            (b"hmtx", hmtx),
            (b"maxp", maxp),
        ];
        tables.sort_by_key(|(tag, _)| **tag);
        let dir_len = 12 + tables.len() * 16;
        let mut font = vec![0u8; dir_len];
        font[0..4].copy_from_slice(&[0x00, 0x01, 0x00, 0x00]);
        font[4..6].copy_from_slice(&(tables.len() as u16).to_be_bytes());
        let mut off = dir_len;
        for (i, (tag, body)) in tables.iter().enumerate() {
            let rec = 12 + i * 16;
            font[rec..rec + 4].copy_from_slice(*tag);
            font[rec + 8..rec + 12].copy_from_slice(&(off as u32).to_be_bytes());
            font[rec + 12..rec + 16].copy_from_slice(&(body.len() as u32).to_be_bytes());
            font.extend_from_slice(body);
            off += body.len();
        }
        let parsed = parse_sfnt_font(Arc::new(font), 0).expect("valid 16384 upm font");
        assert_eq!(parsed.metrics.ascent, 13107);

        // Extreme coordinates and truncated GlyphBitmap alpha must never panic.
        let extreme = glyph::GlyphOutline {
            contours: vec![glyph::GlyphContour {
                start: glyph::GlyphPoint::new(-1e12, -1e12),
                segments: vec![
                    glyph::GlyphSegment::LineTo(glyph::GlyphPoint::new(1e12, -1e12)),
                    glyph::GlyphSegment::LineTo(glyph::GlyphPoint::new(0.0, 1e12)),
                ],
            }],
        };
        let bmp = glyph::rasterize_outline_matrix(&extreme, glyph::GlyphTransform::identity());
        assert!(bmp.width <= glyph::MAX_GLYPH_BITMAP_DIM as u32);
        assert!(bmp.height <= glyph::MAX_GLYPH_BITMAP_DIM as u32);

        let bad_a = glyph::GlyphBitmap {
            width: 4,
            height: 4,
            offset_x: i32::MIN + 1,
            offset_y: 0,
            alpha: vec![255u8; 16],
        };
        let bad_b = glyph::GlyphBitmap {
            width: 4,
            height: 4,
            offset_x: i32::MAX - 10,
            offset_y: 0,
            alpha: vec![255u8; 2], // deliberately truncated
        };
        let comp = glyph::composite_glyph_bitmaps(&[bad_a, bad_b]);
        assert!(comp.width <= 4096 && comp.height <= 2048);
    }

    #[test]
    fn trimming_character_word_delimiter_and_ellipsis_sign_draw() {
        let _tracker_guard = lock_dwrite_tracker_for_test();
        let base_live = global_tracker().count();
        #[cfg(target_arch = "x86_64")]
        type FnRelease = unsafe extern "win64" fn(*mut c_void) -> u32;
        #[cfg(not(target_arch = "x86_64"))]
        type FnRelease = unsafe extern "system" fn(*mut c_void) -> u32;
        #[cfg(target_arch = "x86_64")]
        type FnCreateTextFormat = unsafe extern "win64" fn(
            *mut c_void,
            *const u16,
            *mut c_void,
            u32,
            u32,
            u32,
            f32,
            *const u16,
            *mut *mut c_void,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type FnCreateTextFormat = unsafe extern "system" fn(
            *mut c_void,
            *const u16,
            *mut c_void,
            u32,
            u32,
            u32,
            f32,
            *const u16,
            *mut *mut c_void,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type FnCreateTextLayout = unsafe extern "win64" fn(
            *mut c_void,
            *const u16,
            u32,
            *mut c_void,
            f32,
            f32,
            *mut *mut c_void,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type FnCreateTextLayout = unsafe extern "system" fn(
            *mut c_void,
            *const u16,
            u32,
            *mut c_void,
            f32,
            f32,
            *mut *mut c_void,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type FnCreateEllipsis =
            unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut *mut c_void) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type FnCreateEllipsis =
            unsafe extern "system" fn(*mut c_void, *mut c_void, *mut *mut c_void) -> i32;
        #[cfg(target_arch = "x86_64")]
        type FnSetTrim =
            unsafe extern "win64" fn(*mut c_void, *const DwriteTrimming, *mut c_void) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type FnSetTrim =
            unsafe extern "system" fn(*mut c_void, *const DwriteTrimming, *mut c_void) -> i32;
        #[cfg(target_arch = "x86_64")]
        type FnGetTrim =
            unsafe extern "win64" fn(*mut c_void, *mut DwriteTrimming, *mut *mut c_void) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type FnGetTrim =
            unsafe extern "system" fn(*mut c_void, *mut DwriteTrimming, *mut *mut c_void) -> i32;
        #[cfg(target_arch = "x86_64")]
        type FnSetWrap = unsafe extern "win64" fn(*mut c_void, u32) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type FnSetWrap = unsafe extern "system" fn(*mut c_void, u32) -> i32;
        #[cfg(target_arch = "x86_64")]
        type FnGetLineMetrics =
            unsafe extern "win64" fn(*mut c_void, *mut DwriteLineMetrics, u32, *mut u32) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type FnGetLineMetrics =
            unsafe extern "system" fn(*mut c_void, *mut DwriteLineMetrics, u32, *mut u32) -> i32;
        #[cfg(target_arch = "x86_64")]
        type FnGetMetrics = unsafe extern "win64" fn(*mut c_void, *mut DwriteTextMetrics) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type FnGetMetrics = unsafe extern "system" fn(*mut c_void, *mut DwriteTextMetrics) -> i32;
        #[cfg(target_arch = "x86_64")]
        type FnDraw =
            unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void, f32, f32) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type FnDraw =
            unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, f32, f32) -> i32;

        // Recording mock IDWriteTextRenderer capturing DrawGlyphRun calls.
        #[repr(C)]
        struct MockRenderer {
            lp_vtbl: *const *const c_void,
            runs: Mutex<Vec<(f32, f32, u32)>>,
        }
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn mock_qi(
            _: *mut c_void,
            _: *const Guid,
            out: *mut *mut c_void,
        ) -> i32 {
            if !out.is_null() {
                unsafe { ptr::write_unaligned(out, ptr::null_mut()) };
            }
            E_NOINTERFACE
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn mock_qi(
            _: *mut c_void,
            _: *const Guid,
            out: *mut *mut c_void,
        ) -> i32 {
            if !out.is_null() {
                unsafe { ptr::write_unaligned(out, ptr::null_mut()) };
            }
            E_NOINTERFACE
        }
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn mock_ref(_: *mut c_void) -> u32 {
            1
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn mock_ref(_: *mut c_void) -> u32 {
            1
        }
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn mock_draw_run(
            this: *mut c_void,
            _ctx: *mut c_void,
            bx: f32,
            by: f32,
            _mm: u32,
            run: *const DwriteGlyphRun,
            _desc: *const DwriteGlyphRunDescription,
            _ef: *mut c_void,
        ) -> i32 {
            let r = unsafe { &*this.cast::<MockRenderer>() };
            let gc = unsafe { (*run).glyph_count };
            r.runs.lock().unwrap().push((bx, by, gc));
            S_OK
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn mock_draw_run(
            this: *mut c_void,
            _ctx: *mut c_void,
            bx: f32,
            by: f32,
            _mm: u32,
            run: *const DwriteGlyphRun,
            _desc: *const DwriteGlyphRunDescription,
            _ef: *mut c_void,
        ) -> i32 {
            let r = unsafe { &*this.cast::<MockRenderer>() };
            let gc = unsafe { (*run).glyph_count };
            r.runs.lock().unwrap().push((bx, by, gc));
            S_OK
        }
        let r_vtbl: [usize; 10] = [
            mock_qi as *const () as usize,
            mock_ref as *const () as usize,
            mock_ref as *const () as usize,
            0,
            0,
            0,
            mock_draw_run as *const () as usize,
            0,
            0,
            0,
        ];
        let mut renderer = MockRenderer {
            lp_vtbl: r_vtbl.as_ptr().cast(),
            runs: Mutex::new(Vec::new()),
        };

        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { hle_dwrite_create_factory(0, &IID_IDWRITE_FACTORY, &mut fac) },
            S_OK
        );
        let create_tf: FnCreateTextFormat = unsafe { vslot(fac, 15) };
        let create_tl: FnCreateTextLayout = unsafe { vslot(fac, 18) };
        let create_ellipsis: FnCreateEllipsis = unsafe { vslot(fac, 20) };
        let fam = wide_z("TestTrim");
        let loc = wide_z("en-US");
        let mut tf: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_tf(
                    fac,
                    fam.as_ptr(),
                    ptr::null_mut(),
                    400,
                    0,
                    5,
                    16.0,
                    loc.as_ptr(),
                    &mut tf,
                )
            },
            S_OK
        );
        let mut ellipsis: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { create_ellipsis(fac, tf, &mut ellipsis) }, S_OK);
        let set_wrap: FnSetWrap = unsafe { vslot(tf, 5) };
        let set_trim: FnSetTrim = unsafe { vslot(tf, 9) };
        let get_trim: FnGetTrim = unsafe { vslot(tf, 17) };
        let release: FnRelease = unsafe { vslot(fac, 2) };

        assert_eq!(unsafe { set_wrap(tf, DWRITE_WORD_WRAPPING_NO_WRAP) }, S_OK);
        let char_trim = DwriteTrimming {
            granularity: DWRITE_TRIMMING_GRANULARITY_CHARACTER,
            delimiter: 0,
            delimiter_count: 0,
        };
        assert_eq!(unsafe { set_trim(tf, &char_trim, ellipsis) }, S_OK);

        // Invalid granularity is rejected cleanly.
        let bad_trim = DwriteTrimming {
            granularity: 99,
            delimiter: 0,
            delimiter_count: 0,
        };
        assert_eq!(
            unsafe { set_trim(tf, &bad_trim, ptr::null_mut()) },
            E_INVALIDARG
        );

        // Verify GetTrimming round-trip + AddRef ownership.
        let mut got_trim = DwriteTrimming::default();
        let mut got_sign: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { get_trim(tf, &mut got_trim, &mut got_sign) }, S_OK);
        assert_eq!(got_trim, char_trim);
        assert_eq!(got_sign, ellipsis);
        unsafe { release(got_sign) };

        // 1. Character trimming inherits from TextFormat into TextLayout.
        let long_text = wide_z("AAAAAAAAAA");
        let mut tl_char: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_tl(
                    fac,
                    long_text.as_ptr(),
                    long_text.len() as u32 - 1,
                    tf,
                    45.0,
                    40.0,
                    &mut tl_char,
                )
            },
            S_OK
        );
        let get_lm: FnGetLineMetrics = unsafe { vslot(tl_char, 59) };
        let get_tm: FnGetMetrics = unsafe { vslot(tl_char, 60) };
        let draw_tl: FnDraw = unsafe { vslot(tl_char, 58) };
        let mut lm = [DwriteLineMetrics::default(); 2];
        let mut actual_lines = 0u32;
        assert_eq!(
            unsafe { get_lm(tl_char, lm.as_mut_ptr(), 2, &mut actual_lines) },
            S_OK
        );
        assert_eq!(actual_lines, 1);
        assert_eq!(lm[0].is_trimmed, 1);
        let mut tm = DwriteTextMetrics::default();
        assert_eq!(unsafe { get_tm(tl_char, &mut tm) }, S_OK);
        assert!(
            tm.width <= 45.1,
            "trimmed width {} should fit max_width 45.0",
            tm.width
        );

        // Draw emits both truncated text run AND ellipsis trimming sign run.
        renderer.runs.lock().unwrap().clear();
        assert_eq!(
            unsafe {
                draw_tl(
                    tl_char,
                    ptr::null_mut(),
                    (&mut renderer as *mut MockRenderer).cast(),
                    0.0,
                    0.0,
                )
            },
            S_OK
        );
        assert!(
            renderer.runs.lock().unwrap().len() >= 2,
            "expected text run plus ellipsis sign run"
        );
        let extracted = unsafe { extract_text_layout_runs(tl_char, 0.0, 0.0) }.unwrap();
        assert!(
            extracted.runs.len() >= 2,
            "Direct2D extraction should include ellipsis sign run"
        );

        // 2. Word trimming on TextLayout directly.
        let word_text = wide_z("AA BBB CCCC");
        let mut tl_word: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_tl(
                    fac,
                    word_text.as_ptr(),
                    word_text.len() as u32 - 1,
                    tf,
                    52.0,
                    40.0,
                    &mut tl_word,
                )
            },
            S_OK
        );
        let tl_set_trim: FnSetTrim = unsafe { vslot(tl_word, 9) };
        let word_trim = DwriteTrimming {
            granularity: DWRITE_TRIMMING_GRANULARITY_WORD,
            delimiter: 0,
            delimiter_count: 0,
        };
        assert_eq!(unsafe { tl_set_trim(tl_word, &word_trim, ellipsis) }, S_OK);
        let mut w_lm = [DwriteLineMetrics::default(); 2];
        assert_eq!(
            unsafe { get_lm(tl_word, w_lm.as_mut_ptr(), 2, &mut actual_lines) },
            S_OK
        );
        assert_eq!(w_lm[0].is_trimmed, 1);
        let w_ext = unsafe { extract_text_layout_runs(tl_word, 0.0, 0.0) }.unwrap();
        assert!(w_ext.runs.len() >= 2);
        // Word-trimmed prefix must contain fewer glyphs than raw string before ellipsis.
        let prefix_glyphs: usize = w_ext.runs[0].glyph_indices.len();
        assert!(
            prefix_glyphs < 11,
            "word trimming must drop overflowing words, got {prefix_glyphs}"
        );

        // 3. Delimiter trimming (path-style preservation of suffix after '/').
        let path_text = wide_z("AAAA/BBBB/C");
        let mut tl_delim: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_tl(
                    fac,
                    path_text.as_ptr(),
                    path_text.len() as u32 - 1,
                    tf,
                    65.0,
                    40.0,
                    &mut tl_delim,
                )
            },
            S_OK
        );
        let delim_trim = DwriteTrimming {
            granularity: DWRITE_TRIMMING_GRANULARITY_CHARACTER,
            delimiter: u32::from(b'/'),
            delimiter_count: 1,
        };
        assert_eq!(
            unsafe { tl_set_trim(tl_delim, &delim_trim, ellipsis) },
            S_OK
        );
        let mut d_lm = [DwriteLineMetrics::default(); 2];
        assert_eq!(
            unsafe { get_lm(tl_delim, d_lm.as_mut_ptr(), 2, &mut actual_lines) },
            S_OK
        );
        assert_eq!(d_lm[0].is_trimmed, 1);
        let d_ext = unsafe { extract_text_layout_runs(tl_delim, 0.0, 0.0) }.unwrap();
        assert!(
            d_ext.runs.len() >= 3,
            "delimiter trimming should emit prefix, ellipsis, and suffix"
        );

        unsafe {
            assert_eq!(release(tl_delim), 0);
            assert_eq!(release(tl_word), 0);
            assert_eq!(release(tl_char), 0);
            assert_eq!(release(ellipsis), 1); // still held by tf
            assert_eq!(release(tf), 0); // drops ellipsis ref too!
            assert_eq!(release(fac), 0);
        }
        {
            let live = global_tracker()
                .live
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for p in [tl_delim, tl_word, tl_char, ellipsis, tf, fac] {
                assert!(
                    !live.contains(&(p as usize)),
                    "COM object {p:p} leaked in global tracker"
                );
            }
        }
        let _ = base_live;
    }

    #[test]
    fn line_spacing_uniform_and_proportional_drive_metrics_and_hit_testing() {
        let _tracker_guard = lock_dwrite_tracker_for_test();
        let base_live = global_tracker().count();
        #[cfg(target_arch = "x86_64")]
        type FnRelease = unsafe extern "win64" fn(*mut c_void) -> u32;
        #[cfg(not(target_arch = "x86_64"))]
        type FnRelease = unsafe extern "system" fn(*mut c_void) -> u32;
        #[cfg(target_arch = "x86_64")]
        type FnCreateTextFormat = unsafe extern "win64" fn(
            *mut c_void,
            *const u16,
            *mut c_void,
            u32,
            u32,
            u32,
            f32,
            *const u16,
            *mut *mut c_void,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type FnCreateTextFormat = unsafe extern "system" fn(
            *mut c_void,
            *const u16,
            *mut c_void,
            u32,
            u32,
            u32,
            f32,
            *const u16,
            *mut *mut c_void,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type FnCreateTextLayout = unsafe extern "win64" fn(
            *mut c_void,
            *const u16,
            u32,
            *mut c_void,
            f32,
            f32,
            *mut *mut c_void,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type FnCreateTextLayout = unsafe extern "system" fn(
            *mut c_void,
            *const u16,
            u32,
            *mut c_void,
            f32,
            f32,
            *mut *mut c_void,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type FnSetLineSpacing = unsafe extern "win64" fn(*mut c_void, u32, f32, f32) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type FnSetLineSpacing = unsafe extern "system" fn(*mut c_void, u32, f32, f32) -> i32;
        #[cfg(target_arch = "x86_64")]
        type FnGetLineSpacing =
            unsafe extern "win64" fn(*mut c_void, *mut u32, *mut f32, *mut f32) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type FnGetLineSpacing =
            unsafe extern "system" fn(*mut c_void, *mut u32, *mut f32, *mut f32) -> i32;
        #[cfg(target_arch = "x86_64")]
        type FnGetLineMetrics =
            unsafe extern "win64" fn(*mut c_void, *mut DwriteLineMetrics, u32, *mut u32) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type FnGetLineMetrics =
            unsafe extern "system" fn(*mut c_void, *mut DwriteLineMetrics, u32, *mut u32) -> i32;
        #[cfg(target_arch = "x86_64")]
        type FnGetMetrics = unsafe extern "win64" fn(*mut c_void, *mut DwriteTextMetrics) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type FnGetMetrics = unsafe extern "system" fn(*mut c_void, *mut DwriteTextMetrics) -> i32;
        #[cfg(target_arch = "x86_64")]
        type FnHitTestPoint = unsafe extern "win64" fn(
            *mut c_void,
            f32,
            f32,
            *mut i32,
            *mut i32,
            *mut DwriteHitTestMetrics,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type FnHitTestPoint = unsafe extern "system" fn(
            *mut c_void,
            f32,
            f32,
            *mut i32,
            *mut i32,
            *mut DwriteHitTestMetrics,
        ) -> i32;

        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { hle_dwrite_create_factory(0, &IID_IDWRITE_FACTORY, &mut fac) },
            S_OK
        );
        let create_tf: FnCreateTextFormat = unsafe { vslot(fac, 15) };
        let create_tl: FnCreateTextLayout = unsafe { vslot(fac, 18) };
        let release: FnRelease = unsafe { vslot(fac, 2) };
        let fam = wide_z("TestSpace");
        let loc = wide_z("en-US");
        let mut tf: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_tf(
                    fac,
                    fam.as_ptr(),
                    ptr::null_mut(),
                    400,
                    0,
                    5,
                    16.0,
                    loc.as_ptr(),
                    &mut tf,
                )
            },
            S_OK
        );
        let text = wide_z("Line1\nLine2\nLine3");
        let mut tl: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_tl(
                    fac,
                    text.as_ptr(),
                    text.len() as u32 - 1,
                    tf,
                    400.0,
                    400.0,
                    &mut tl,
                )
            },
            S_OK
        );
        let set_ls: FnSetLineSpacing = unsafe { vslot(tl, 10) };
        let get_ls: FnGetLineSpacing = unsafe { vslot(tl, 18) };
        let get_lm: FnGetLineMetrics = unsafe { vslot(tl, 59) };
        let get_tm: FnGetMetrics = unsafe { vslot(tl, 60) };
        let hit_pt: FnHitTestPoint = unsafe { vslot(tl, 64) };

        // Default baseline line height.
        let mut lm = [DwriteLineMetrics::default(); 3];
        let mut actual = 0u32;
        assert_eq!(unsafe { get_lm(tl, lm.as_mut_ptr(), 3, &mut actual) }, S_OK);
        let default_h = lm[0].height;
        let default_b = lm[0].baseline;

        // Invalid NaN/method rejected cleanly.
        assert_eq!(unsafe { set_ls(tl, 5, 30.0, 20.0) }, E_INVALIDARG);
        assert_eq!(
            unsafe { set_ls(tl, DWRITE_LINE_SPACING_METHOD_UNIFORM, f32::NAN, 20.0) },
            E_INVALIDARG
        );

        // Uniform line spacing: exact 32.0 height, 24.0 baseline.
        assert_eq!(
            unsafe { set_ls(tl, DWRITE_LINE_SPACING_METHOD_UNIFORM, 32.0, 24.0) },
            S_OK
        );
        let (mut m, mut ls, mut bl) = (0u32, 0.0f32, 0.0f32);
        assert_eq!(unsafe { get_ls(tl, &mut m, &mut ls, &mut bl) }, S_OK);
        assert_eq!(
            (m, ls, bl),
            (DWRITE_LINE_SPACING_METHOD_UNIFORM, 32.0, 24.0)
        );
        assert_eq!(unsafe { get_lm(tl, lm.as_mut_ptr(), 3, &mut actual) }, S_OK);
        assert!((lm[0].height - 32.0).abs() < 1e-3 && (lm[0].baseline - 24.0).abs() < 1e-3);
        let mut tm = DwriteTextMetrics::default();
        assert_eq!(unsafe { get_tm(tl, &mut tm) }, S_OK);
        assert!(
            (tm.height - 96.0).abs() < 1e-3,
            "3 uniform lines of 32.0 = 96.0, got {}",
            tm.height
        );

        // HitTestPoint at y=40.0 lands on line 1 (top=32.0, height=32.0).
        let (mut trailing, mut inside) = (0i32, 0i32);
        let mut hm = DwriteHitTestMetrics::default();
        assert_eq!(
            unsafe { hit_pt(tl, 2.0, 40.0, &mut trailing, &mut inside, &mut hm) },
            S_OK
        );
        assert!((hm.top - 32.0).abs() < 1e-3 && hm.text_position >= 6);

        // Proportional line spacing: 1.5x natural height, 1.25x natural baseline.
        assert_eq!(
            unsafe { set_ls(tl, DWRITE_LINE_SPACING_METHOD_PROPORTIONAL, 1.5, 1.25) },
            S_OK
        );
        assert_eq!(unsafe { get_lm(tl, lm.as_mut_ptr(), 3, &mut actual) }, S_OK);
        assert!((lm[0].height - default_h * 1.5).abs() < 1e-2);
        assert!((lm[0].baseline - default_b * 1.25).abs() < 1e-2);

        unsafe {
            assert_eq!(release(tl), 0);
            assert_eq!(release(tf), 0);
            assert_eq!(release(fac), 0);
        }
        {
            let live = global_tracker()
                .live
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for p in [tl, tf, fac] {
                assert!(
                    !live.contains(&(p as usize)),
                    "COM object {p:p} leaked in global tracker"
                );
            }
        }
        let _ = base_live;
    }

    #[test]
    fn inline_object_metrics_wrapping_hit_testing_and_draw_callback() {
        let _tracker_guard = lock_dwrite_tracker_for_test();
        let base_live = global_tracker().count();

        #[repr(C)]
        struct MockInlineObj {
            lp_vtbl: *const *const c_void,
            refs: AtomicU32,
            metrics: DwriteInlineObjectMetrics,
            draws: Mutex<Vec<(f32, f32)>>,
        }
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn io_qi(
            _: *mut c_void,
            _: *const Guid,
            out: *mut *mut c_void,
        ) -> i32 {
            if !out.is_null() {
                unsafe { ptr::write_unaligned(out, ptr::null_mut()) };
            }
            E_NOINTERFACE
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn io_qi(
            _: *mut c_void,
            _: *const Guid,
            out: *mut *mut c_void,
        ) -> i32 {
            if !out.is_null() {
                unsafe { ptr::write_unaligned(out, ptr::null_mut()) };
            }
            E_NOINTERFACE
        }
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn io_add_ref(this: *mut c_void) -> u32 {
            let o = unsafe { &*this.cast::<MockInlineObj>() };
            o.refs.fetch_add(1, Ordering::Relaxed) + 1
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn io_add_ref(this: *mut c_void) -> u32 {
            let o = unsafe { &*this.cast::<MockInlineObj>() };
            o.refs.fetch_add(1, Ordering::Relaxed) + 1
        }
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn io_release(this: *mut c_void) -> u32 {
            let o = unsafe { &*this.cast::<MockInlineObj>() };
            o.refs.fetch_sub(1, Ordering::Relaxed) - 1
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn io_release(this: *mut c_void) -> u32 {
            let o = unsafe { &*this.cast::<MockInlineObj>() };
            o.refs.fetch_sub(1, Ordering::Relaxed) - 1
        }
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn io_draw(
            this: *mut c_void,
            _ctx: *mut c_void,
            _renderer: *mut c_void,
            ox: f32,
            oy: f32,
            _sw: i32,
            _rtl: i32,
            _ef: *mut c_void,
        ) -> i32 {
            let o = unsafe { &*this.cast::<MockInlineObj>() };
            o.draws.lock().unwrap().push((ox, oy));
            S_OK
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn io_draw(
            this: *mut c_void,
            _ctx: *mut c_void,
            _renderer: *mut c_void,
            ox: f32,
            oy: f32,
            _sw: i32,
            _rtl: i32,
            _ef: *mut c_void,
        ) -> i32 {
            let o = unsafe { &*this.cast::<MockInlineObj>() };
            o.draws.lock().unwrap().push((ox, oy));
            S_OK
        }
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn io_get_metrics(
            this: *mut c_void,
            out: *mut DwriteInlineObjectMetrics,
        ) -> i32 {
            let o = unsafe { &*this.cast::<MockInlineObj>() };
            unsafe { ptr::write_unaligned(out, o.metrics) };
            S_OK
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn io_get_metrics(
            this: *mut c_void,
            out: *mut DwriteInlineObjectMetrics,
        ) -> i32 {
            let o = unsafe { &*this.cast::<MockInlineObj>() };
            unsafe { ptr::write_unaligned(out, o.metrics) };
            S_OK
        }
        let io_vtbl: [usize; 7] = [
            io_qi as *const () as usize,
            io_add_ref as *const () as usize,
            io_release as *const () as usize,
            io_draw as *const () as usize,
            io_get_metrics as *const () as usize,
            0,
            0,
        ];
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn noop_draw_run(
            _: *mut c_void,
            _: *mut c_void,
            _: f32,
            _: f32,
            _: u32,
            _: *const DwriteGlyphRun,
            _: *const DwriteGlyphRunDescription,
            _: *mut c_void,
        ) -> i32 {
            S_OK
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn noop_draw_run(
            _: *mut c_void,
            _: *mut c_void,
            _: f32,
            _: f32,
            _: u32,
            _: *const DwriteGlyphRun,
            _: *const DwriteGlyphRunDescription,
            _: *mut c_void,
        ) -> i32 {
            S_OK
        }
        let r_vtbl: [usize; 10] = [
            io_qi as *const () as usize,
            io_add_ref as *const () as usize,
            io_release as *const () as usize,
            0,
            0,
            0,
            noop_draw_run as *const () as usize,
            0,
            0,
            0,
        ];
        #[repr(C)]
        struct NoopRenderer {
            lp_vtbl: *const *const c_void,
        }
        let mut renderer = NoopRenderer {
            lp_vtbl: r_vtbl.as_ptr().cast(),
        };
        let mut mock_io = MockInlineObj {
            lp_vtbl: io_vtbl.as_ptr().cast(),
            refs: AtomicU32::new(1),
            metrics: DwriteInlineObjectMetrics {
                width: 40.0,
                height: 36.0,
                baseline: 30.0,
                supports_sideways: 0,
            },
            draws: Mutex::new(Vec::new()),
        };

        #[cfg(target_arch = "x86_64")]
        type FnRelease = unsafe extern "win64" fn(*mut c_void) -> u32;
        #[cfg(not(target_arch = "x86_64"))]
        type FnRelease = unsafe extern "system" fn(*mut c_void) -> u32;
        #[cfg(target_arch = "x86_64")]
        type FnCreateTextFormat = unsafe extern "win64" fn(
            *mut c_void,
            *const u16,
            *mut c_void,
            u32,
            u32,
            u32,
            f32,
            *const u16,
            *mut *mut c_void,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type FnCreateTextFormat = unsafe extern "system" fn(
            *mut c_void,
            *const u16,
            *mut c_void,
            u32,
            u32,
            u32,
            f32,
            *const u16,
            *mut *mut c_void,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type FnCreateTextLayout = unsafe extern "win64" fn(
            *mut c_void,
            *const u16,
            u32,
            *mut c_void,
            f32,
            f32,
            *mut *mut c_void,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type FnCreateTextLayout = unsafe extern "system" fn(
            *mut c_void,
            *const u16,
            u32,
            *mut c_void,
            f32,
            f32,
            *mut *mut c_void,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type FnSetInline =
            unsafe extern "win64" fn(*mut c_void, *mut c_void, DwriteTextRange) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type FnSetInline =
            unsafe extern "system" fn(*mut c_void, *mut c_void, DwriteTextRange) -> i32;
        #[cfg(target_arch = "x86_64")]
        type FnGetInline = unsafe extern "win64" fn(
            *mut c_void,
            u32,
            *mut *mut c_void,
            *mut DwriteTextRange,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type FnGetInline = unsafe extern "system" fn(
            *mut c_void,
            u32,
            *mut *mut c_void,
            *mut DwriteTextRange,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type FnGetLineMetrics =
            unsafe extern "win64" fn(*mut c_void, *mut DwriteLineMetrics, u32, *mut u32) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type FnGetLineMetrics =
            unsafe extern "system" fn(*mut c_void, *mut DwriteLineMetrics, u32, *mut u32) -> i32;
        #[cfg(target_arch = "x86_64")]
        type FnHitTestPos = unsafe extern "win64" fn(
            *mut c_void,
            u32,
            i32,
            *mut f32,
            *mut f32,
            *mut DwriteHitTestMetrics,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type FnHitTestPos = unsafe extern "system" fn(
            *mut c_void,
            u32,
            i32,
            *mut f32,
            *mut f32,
            *mut DwriteHitTestMetrics,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type FnDraw =
            unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void, f32, f32) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type FnDraw =
            unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, f32, f32) -> i32;

        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { hle_dwrite_create_factory(0, &IID_IDWRITE_FACTORY, &mut fac) },
            S_OK
        );
        let create_tf: FnCreateTextFormat = unsafe { vslot(fac, 15) };
        let create_tl: FnCreateTextLayout = unsafe { vslot(fac, 18) };
        let release: FnRelease = unsafe { vslot(fac, 2) };
        let fam = wide_z("TestIO");
        let loc = wide_z("en-US");
        let mut tf: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_tf(
                    fac,
                    fam.as_ptr(),
                    ptr::null_mut(),
                    400,
                    0,
                    5,
                    16.0,
                    loc.as_ptr(),
                    &mut tf,
                )
            },
            S_OK
        );
        let text = wide_z("A*B");
        let mut tl: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_tl(
                    fac,
                    text.as_ptr(),
                    text.len() as u32 - 1,
                    tf,
                    300.0,
                    200.0,
                    &mut tl,
                )
            },
            S_OK
        );
        let set_inline: FnSetInline = unsafe { vslot(tl, 39) };
        let get_inline: FnGetInline = unsafe { vslot(tl, 54) };
        let get_lm: FnGetLineMetrics = unsafe { vslot(tl, 59) };
        let hit_pos: FnHitTestPos = unsafe { vslot(tl, 65) };
        let draw_tl: FnDraw = unsafe { vslot(tl, 58) };

        let range = DwriteTextRange {
            start_position: 1,
            length: 1,
        };
        let io_ptr: *mut c_void = (&mut mock_io as *mut MockInlineObj).cast();
        assert_eq!(unsafe { set_inline(tl, io_ptr, range) }, S_OK);
        assert_eq!(mock_io.refs.load(Ordering::Relaxed), 2);

        // GetInlineObject round-trip returns AddRef'd object & exact range.
        let mut got_io: *mut c_void = ptr::null_mut();
        let mut got_range = DwriteTextRange::default();
        assert_eq!(
            unsafe { get_inline(tl, 1, &mut got_io, &mut got_range) },
            S_OK
        );
        assert_eq!(got_io, io_ptr);
        assert_eq!(got_range, range);
        assert_eq!(unsafe { io_release(got_io) }, 2);

        // Tall inline object (height 36, baseline 30) expands line height under DEFAULT spacing.
        let mut lm = [DwriteLineMetrics::default(); 2];
        let mut actual = 0u32;
        assert_eq!(unsafe { get_lm(tl, lm.as_mut_ptr(), 2, &mut actual) }, S_OK);
        assert!(lm[0].height >= 36.0 && (lm[0].baseline - 30.0).abs() < 1e-3);

        // Caret hit-testing reports is_text == 0 and exact inline object width 40.0.
        let (mut px, mut py) = (0.0f32, 0.0f32);
        let mut hm = DwriteHitTestMetrics::default();
        assert_eq!(
            unsafe { hit_pos(tl, 1, 0, &mut px, &mut py, &mut hm) },
            S_OK
        );
        assert_eq!(hm.is_text, 0);
        assert!((hm.width - 40.0).abs() < 1e-3);
        assert!(px > 0.0);

        // Draw invokes inline object's Draw callback with top-of-object Y (baseline - obj_baseline).
        assert_eq!(
            unsafe {
                draw_tl(
                    tl,
                    ptr::null_mut(),
                    (&mut renderer as *mut NoopRenderer).cast(),
                    10.0,
                    5.0,
                )
            },
            S_OK
        );
        let draws = mock_io.draws.lock().unwrap().clone();
        assert_eq!(draws.len(), 1);
        assert!((draws[0].0 - (10.0 + px)).abs() < 1e-3);
        assert!((draws[0].1 - (5.0 + lm[0].baseline - 30.0)).abs() < 1e-3);

        // Clearing inline object restores is_text == 1 cleanly.
        assert_eq!(unsafe { set_inline(tl, ptr::null_mut(), range) }, S_OK);
        assert_eq!(
            unsafe { hit_pos(tl, 1, 0, &mut px, &mut py, &mut hm) },
            S_OK
        );
        assert_eq!(hm.is_text, 1);

        unsafe {
            assert_eq!(release(tl), 0);
            assert_eq!(release(tf), 0);
            assert_eq!(release(fac), 0);
        }
        assert_eq!(
            mock_io.refs.load(Ordering::Relaxed),
            1,
            "mock inline object refs balanced"
        );
        {
            let live = global_tracker()
                .live
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for p in [tl, tf, fac] {
                assert!(
                    !live.contains(&(p as usize)),
                    "COM object {p:p} leaked in global tracker"
                );
            }
        }
        let _ = base_live;
    }

    #[cfg(target_arch = "x86_64")]
    macro_rules! dw270_fn {
        (fn($($a:ty),* $(,)?) $(-> $r:ty)?) => {
            unsafe extern "win64" fn($($a),*) $(-> $r)?
        };
    }
    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! dw270_fn {
        (fn($($a:ty),* $(,)?) $(-> $r:ty)?) => {
            unsafe extern "system" fn($($a),*) $(-> $r)?
        };
    }

    unsafe fn dw270_slot<T: Copy>(obj: *mut c_void, idx: usize) -> T {
        let vtbl = unsafe { *obj.cast::<*const *const c_void>() };
        unsafe { std::mem::transmute_copy(&*vtbl.add(idx)) }
    }

    unsafe fn dw270_release(obj: *mut c_void) -> u32 {
        let f: dw270_fn!(fn(*mut c_void) -> u32) = unsafe { dw270_slot(obj, 2) };
        unsafe { f(obj) }
    }

    unsafe fn dw270_qi(obj: *mut c_void, iid: &Guid, out: *mut *mut c_void) -> i32 {
        let f: dw270_fn!(fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32) =
            unsafe { dw270_slot(obj, 0) };
        unsafe { f(obj, iid, out) }
    }

    unsafe fn dw270_read_ls_first(ls: *mut c_void) -> String {
        let get_len: dw270_fn!(fn(*mut c_void, u32, *mut u32) -> i32) =
            unsafe { dw270_slot(ls, 7) };
        let get_str: dw270_fn!(fn(*mut c_void, u32, *mut u16, u32) -> i32) =
            unsafe { dw270_slot(ls, 8) };
        let mut len = 0u32;
        assert_eq!(unsafe { get_len(ls, 0, &mut len) }, S_OK);
        let mut buf = vec![0u16; len as usize + 1];
        assert_eq!(
            unsafe { get_str(ls, 0, buf.as_mut_ptr(), buf.len() as u32) },
            S_OK
        );
        String::from_utf16_lossy(&buf[..len as usize])
    }

    unsafe fn dw270_read_sl(sl: *mut c_void) -> Vec<String> {
        let get_count: dw270_fn!(fn(*mut c_void) -> u32) = unsafe { dw270_slot(sl, 3) };
        let get_len: dw270_fn!(fn(*mut c_void, u32, *mut u32) -> i32) =
            unsafe { dw270_slot(sl, 6) };
        let get_str: dw270_fn!(fn(*mut c_void, u32, *mut u16, u32) -> i32) =
            unsafe { dw270_slot(sl, 7) };
        let n = unsafe { get_count(sl) };
        let mut out = Vec::with_capacity(n as usize);
        for i in 0..n {
            let mut len = 0u32;
            assert_eq!(unsafe { get_len(sl, i, &mut len) }, S_OK);
            let mut buf = vec![0u16; len as usize + 1];
            assert_eq!(
                unsafe { get_str(sl, i, buf.as_mut_ptr(), buf.len() as u32) },
                S_OK
            );
            out.push(String::from_utf16_lossy(&buf[..len as usize]));
        }
        out
    }

    fn assert_none_tracked(ptrs: &[*mut c_void]) {
        let live = global_tracker()
            .live
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for &p in ptrs {
            assert!(
                !live.contains(&(p as usize)),
                "COM object {p:p} leaked in global tracker"
            );
        }
    }

    #[test]
    fn entry270_factory_chain_qi_and_vtable_slots() {
        let _tracker_guard = lock_dwrite_tracker_for_test();
        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                hle_dwrite_create_factory(
                    DWRITE_FACTORY_TYPE_SHARED,
                    &IID_IDWRITE_FACTORY5,
                    &mut fac,
                )
            },
            S_OK
        );
        assert!(!fac.is_null());
        let mut tracked = vec![fac];

        // QI chain across IDWriteFactory -> IDWriteFactory1..5
        for iid in [
            &IID_IUNKNOWN,
            &IID_IDWRITE_FACTORY,
            &IID_IDWRITE_FACTORY1,
            &IID_IDWRITE_FACTORY2,
            &IID_IDWRITE_FACTORY3,
            &IID_IDWRITE_FACTORY4,
            &IID_IDWRITE_FACTORY5,
        ] {
            let mut out: *mut c_void = ptr::null_mut();
            assert_eq!(unsafe { dw270_qi(fac, iid, &mut out) }, S_OK);
            assert_eq!(out, fac);
            unsafe { dw270_release(out) };
        }
        let bogus_iid = Guid::new(0x1111_2222, 0x3333, 0x4444, [0x55; 8]);
        let mut bad: *mut c_void = 0xDEADusize as *mut c_void;
        assert_eq!(
            unsafe { dw270_qi(fac, &bogus_iid, &mut bad) },
            E_NOINTERFACE
        );
        assert!(bad.is_null());

        // Factory1/2/3 CreateCustomRenderingParams (slots 25, 29, 32)
        let rp1_fn: dw270_fn!(
            fn(*mut c_void, f32, f32, f32, f32, u32, u32, *mut *mut c_void) -> i32
        ) = unsafe { dw270_slot(fac, 25) };
        let rp2_fn: dw270_fn!(
            fn(*mut c_void, f32, f32, f32, f32, u32, u32, u32, *mut *mut c_void) -> i32
        ) = unsafe { dw270_slot(fac, 29) };
        let mut rp1: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { rp1_fn(fac, 2.0, 0.5, 0.25, 0.75, 1, 4, &mut rp1) },
            S_OK
        );
        tracked.push(rp1);
        let mut rp1_qi: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { dw270_qi(rp1, &IID_IDWRITE_RENDERING_PARAMS1, &mut rp1_qi) },
            S_OK
        );
        assert_eq!(unsafe { dw270_release(rp1_qi) }, 1);
        let get_gray: dw270_fn!(fn(*mut c_void) -> f32) = unsafe { dw270_slot(rp1, 8) };
        assert!((unsafe { get_gray(rp1) } - 0.25).abs() < 1e-6);

        let mut rp2: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { rp2_fn(fac, 1.8, 0.5, 0.3, 0.9, 1, 4, 2, &mut rp2) },
            S_OK
        );
        tracked.push(rp2);
        let mut rp3_qi: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { dw270_qi(rp2, &IID_IDWRITE_RENDERING_PARAMS3, &mut rp3_qi) },
            S_OK
        );
        assert_eq!(unsafe { dw270_release(rp3_qi) }, 1);
        let get_gf: dw270_fn!(fn(*mut c_void) -> u32) = unsafe { dw270_slot(rp2, 9) };
        let get_m1: dw270_fn!(fn(*mut c_void) -> u32) = unsafe { dw270_slot(rp2, 10) };
        assert_eq!(unsafe { get_gf(rp2) }, 2);
        assert_eq!(unsafe { get_m1(rp2) }, 4);

        // Factory2::TranslateColorGlyphRun (slot 28) & Factory4::TranslateColorGlyphRun (slot 40)
        let trans2: dw270_fn!(
            fn(
                *mut c_void,
                f32,
                f32,
                *const DwriteGlyphRun,
                *const DwriteGlyphRunDescription,
                u32,
                *const DwriteMatrix,
                u32,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { dw270_slot(fac, 28) };
        let mut layers: *mut c_void = 0xBEEFusize as *mut c_void;
        assert_eq!(
            unsafe {
                trans2(
                    fac,
                    0.0,
                    0.0,
                    ptr::null(),
                    ptr::null(),
                    0,
                    ptr::null(),
                    0,
                    &mut layers,
                )
            },
            DWRITE_E_NOCOLOR
        );
        assert!(layers.is_null());

        let trans4: dw270_fn!(
            fn(
                *mut c_void,
                DwritePoint2F,
                *const DwriteGlyphRun,
                *const DwriteGlyphRunDescription,
                u32,
                u32,
                *const DwriteMatrix,
                u32,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { dw270_slot(fac, 40) };
        layers = 0xBEEFusize as *mut c_void;
        assert_eq!(
            unsafe {
                trans4(
                    fac,
                    DwritePoint2F { x: 0.0, y: 0.0 },
                    ptr::null(),
                    ptr::null(),
                    0xFF,
                    0,
                    ptr::null(),
                    0,
                    &mut layers,
                )
            },
            DWRITE_E_NOCOLOR
        );
        assert!(layers.is_null());

        // Factory4::ComputeGlyphOrigins simple (slot 41) & full (slot 42)
        let advances = [10.0f32, 12.0, 8.0];
        let offsets = [
            DwriteGlyphOffset {
                advance_offset: 1.0,
                ascender_offset: 2.0,
            },
            DwriteGlyphOffset::default(),
            DwriteGlyphOffset {
                advance_offset: -0.5,
                ascender_offset: 1.0,
            },
        ];
        let gr = DwriteGlyphRun {
            font_face: ptr::null_mut(),
            font_em_size: 16.0,
            glyph_count: 3,
            glyph_indices: ptr::null(),
            glyph_advances: advances.as_ptr(),
            glyph_offsets: offsets.as_ptr(),
            is_sideways: 0,
            bidi_level: 0,
        };
        let mut origins = [DwritePoint2F { x: 0.0, y: 0.0 }; 3];
        let cgo_simple: dw270_fn!(
            fn(*mut c_void, *const DwriteGlyphRun, DwritePoint2F, *mut DwritePoint2F) -> i32
        ) = unsafe { dw270_slot(fac, 41) };
        assert_eq!(
            unsafe {
                cgo_simple(
                    fac,
                    &gr,
                    DwritePoint2F { x: 5.0, y: 20.0 },
                    origins.as_mut_ptr(),
                )
            },
            S_OK
        );
        assert!((origins[0].x - 6.0).abs() < 1e-5 && (origins[0].y - 18.0).abs() < 1e-5);
        assert!((origins[1].x - 15.0).abs() < 1e-5 && (origins[1].y - 20.0).abs() < 1e-5);
        assert!((origins[2].x - 26.5).abs() < 1e-5 && (origins[2].y - 19.0).abs() < 1e-5);

        let mut origins_full = [DwritePoint2F { x: 0.0, y: 0.0 }; 3];
        let cgo_full: dw270_fn!(
            fn(
                *mut c_void,
                *const DwriteGlyphRun,
                u32,
                DwritePoint2F,
                *const DwriteMatrix,
                *mut DwritePoint2F,
            ) -> i32
        ) = unsafe { dw270_slot(fac, 42) };
        assert_eq!(
            unsafe {
                cgo_full(
                    fac,
                    &gr,
                    0,
                    DwritePoint2F { x: 5.0, y: 20.0 },
                    ptr::null(),
                    origins_full.as_mut_ptr(),
                )
            },
            S_OK
        );
        assert_eq!(origins[0].x, origins_full[0].x);
        assert_eq!(origins[2].y, origins_full[2].y);

        // Factory3::GetFontDownloadQueue (slot 39)
        let get_dlq: dw270_fn!(fn(*mut c_void, *mut *mut c_void) -> i32) =
            unsafe { dw270_slot(fac, 39) };
        let mut dlq: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { get_dlq(fac, &mut dlq) }, S_OK);
        tracked.push(dlq);
        let mut dlq_qi: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { dw270_qi(dlq, &IID_IDWRITE_FONT_DOWNLOAD_QUEUE, &mut dlq_qi) },
            S_OK
        );
        assert_eq!(unsafe { dw270_release(dlq_qi) }, 1);
        let dlq_empty: dw270_fn!(fn(*mut c_void) -> i32) = unsafe { dw270_slot(dlq, 5) };
        let dlq_gen: dw270_fn!(fn(*mut c_void) -> u64) = unsafe { dw270_slot(dlq, 8) };
        assert_eq!(unsafe { dlq_empty(dlq) }, 1);
        assert!(unsafe { dlq_gen(dlq) } >= 1);

        // Factory5::CreateHttpFontFileLoader (slot 45)
        let http_fn: dw270_fn!(fn(*mut c_void, *const u16, *const u16, *mut *mut c_void) -> i32) =
            unsafe { dw270_slot(fac, 45) };
        let mut http_loader: *mut c_void = 0xBEEFusize as *mut c_void;
        assert_eq!(
            unsafe { http_fn(fac, ptr::null(), ptr::null(), &mut http_loader) },
            E_NOTIMPL
        );
        assert!(http_loader.is_null());

        // Factory5::AnalyzeContainerType (slot 46) & UnpackFontFile (slot 47)
        let analyze_fn: dw270_fn!(fn(*mut c_void, *const c_void, u32) -> u32) =
            unsafe { dw270_slot(fac, 46) };
        let unpack_fn: dw270_fn!(
            fn(*mut c_void, u32, *const c_void, u32, *mut *mut c_void) -> i32
        ) = unsafe { dw270_slot(fac, 47) };
        let woff = b"wOFF\x00\x01\x00\x00";
        let woff2 = b"wOF2\x00\x01\x00\x00";
        let ttf = b"\x00\x01\x00\x00";
        assert_eq!(
            unsafe { analyze_fn(fac, woff.as_ptr().cast(), woff.len() as u32) },
            DWRITE_CONTAINER_TYPE_WOFF
        );
        assert_eq!(
            unsafe { analyze_fn(fac, woff2.as_ptr().cast(), woff2.len() as u32) },
            DWRITE_CONTAINER_TYPE_WOFF2
        );
        assert_eq!(
            unsafe { analyze_fn(fac, ttf.as_ptr().cast(), ttf.len() as u32) },
            DWRITE_CONTAINER_TYPE_UNKNOWN
        );
        assert_eq!(
            unsafe { analyze_fn(fac, ptr::null(), 0) },
            DWRITE_CONTAINER_TYPE_UNKNOWN
        );
        let mut stream_out: *mut c_void = 0xBEEFusize as *mut c_void;
        assert_eq!(
            unsafe {
                unpack_fn(
                    fac,
                    DWRITE_CONTAINER_TYPE_UNKNOWN,
                    ttf.as_ptr().cast(),
                    ttf.len() as u32,
                    &mut stream_out,
                )
            },
            E_INVALIDARG
        );
        assert!(stream_out.is_null());
        assert_eq!(
            unsafe {
                unpack_fn(
                    fac,
                    DWRITE_CONTAINER_TYPE_WOFF2,
                    woff2.as_ptr().cast(),
                    woff2.len() as u32,
                    &mut stream_out,
                )
            },
            DWRITE_E_UNSUPPORTEDOPERATION
        );
        assert!(stream_out.is_null());

        // Factory3::GetSystemFontCollection (slot 38) -> FontCollection1::GetFontSet (7) & GetFontFamily (8)
        let get_fc3: dw270_fn!(fn(*mut c_void, i32, *mut *mut c_void, i32) -> i32) =
            unsafe { dw270_slot(fac, 38) };
        let mut fc: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { get_fc3(fac, 0, &mut fc, 0) }, S_OK);
        tracked.push(fc);
        let mut fc1: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { dw270_qi(fc, &IID_IDWRITE_FONT_COLLECTION1, &mut fc1) },
            S_OK
        );
        assert_eq!(unsafe { dw270_release(fc1) }, 1);
        let fc1_get_fs: dw270_fn!(fn(*mut c_void, *mut *mut c_void) -> i32) =
            unsafe { dw270_slot(fc, 7) };
        let mut fs: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { fc1_get_fs(fc, &mut fs) }, S_OK);
        tracked.push(fs);
        let fs_count: dw270_fn!(fn(*mut c_void) -> u32) = unsafe { dw270_slot(fs, 3) };
        assert!(unsafe { fs_count(fs) } > 0);
        let fc1_get_fam: dw270_fn!(fn(*mut c_void, u32, *mut *mut c_void) -> i32) =
            unsafe { dw270_slot(fc, 8) };
        let mut fam: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { fc1_get_fam(fc, 0, &mut fam) }, S_OK);
        tracked.push(fam);
        let fam1_loc: dw270_fn!(fn(*mut c_void, u32) -> u32) = unsafe { dw270_slot(fam, 9) };
        let fam1_ref: dw270_fn!(fn(*mut c_void, u32, *mut *mut c_void) -> i32) =
            unsafe { dw270_slot(fam, 11) };
        assert_eq!(unsafe { fam1_loc(fam, 0) }, DWRITE_LOCALITY_LOCAL);
        let mut fref: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { fam1_ref(fam, 0, &mut fref) }, S_OK);
        tracked.push(fref);

        for &p in [fref, fam, fs, fc, dlq, rp2, rp1, fac].iter() {
            assert_eq!(unsafe { dw270_release(p) }, 0);
        }
        assert_none_tracked(&tracked);
    }

    #[test]
    fn entry270_system_font_fallback_and_builder_map_characters() {
        let _tracker_guard = lock_dwrite_tracker_for_test();
        #[repr(C)]
        struct TestTextSrc {
            vtbl: *const *const c_void,
            text: Vec<u16>,
        }
        unsafe fn get_text_impl(
            this: *mut c_void,
            pos: u32,
            out_ptr: *mut *const u16,
            out_len: *mut u32,
        ) -> i32 {
            let src = unsafe { &*this.cast::<TestTextSrc>() };
            let start = (pos as usize).min(src.text.len());
            unsafe {
                ptr::write_unaligned(out_ptr, src.text.as_ptr().add(start));
                ptr::write_unaligned(out_len, (src.text.len() - start) as u32);
            }
            S_OK
        }
        dwrite_com_fn!(test_get_text(this: *mut c_void, pos: u32, p: *mut *const u16, l: *mut u32) -> i32 => get_text_impl);
        let src_vtbl: [usize; 4] = [0, 0, 0, test_get_text as *const () as usize];
        let mut src = TestTextSrc {
            vtbl: src_vtbl.as_ptr().cast(),
            text: "Hello!".encode_utf16().collect(),
        };

        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                hle_dwrite_create_factory(
                    DWRITE_FACTORY_TYPE_SHARED,
                    &IID_IDWRITE_FACTORY5,
                    &mut fac,
                )
            },
            S_OK
        );
        let get_sys_fb: dw270_fn!(fn(*mut c_void, *mut *mut c_void) -> i32) =
            unsafe { dw270_slot(fac, 26) };
        let mut sys_fb: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { get_sys_fb(fac, &mut sys_fb) }, S_OK);
        let map_fn: dw270_fn!(
            fn(
                *mut c_void,
                *mut c_void,
                u32,
                u32,
                *mut c_void,
                *const u16,
                u32,
                u32,
                u32,
                *mut u32,
                *mut *mut c_void,
                *mut f32,
            ) -> i32
        ) = unsafe { dw270_slot(sys_fb, 3) };
        let mut mapped_len = 0u32;
        let mut mapped_font: *mut c_void = ptr::null_mut();
        let mut scale = 0.0f32;
        let base_fam = wide_z("Sans");
        assert_eq!(
            unsafe {
                map_fn(
                    sys_fb,
                    (&mut src as *mut TestTextSrc).cast(),
                    0,
                    src.text.len() as u32,
                    ptr::null_mut(),
                    base_fam.as_ptr(),
                    DWRITE_FONT_WEIGHT_NORMAL,
                    DWRITE_FONT_STYLE_NORMAL,
                    DWRITE_FONT_STRETCH_NORMAL,
                    &mut mapped_len,
                    &mut mapped_font,
                    &mut scale,
                )
            },
            S_OK
        );
        assert!(mapped_len > 0);
        assert!(!mapped_font.is_null());
        assert!((scale - 1.0).abs() < 1e-6);

        // Custom fallback via IDWriteFactory2::CreateFontFallbackBuilder (slot 27)
        let custom_ttf = Arc::new(build_custom_ttf_entry233(
            "Entry270 Custom",
            None,
            "Regular",
            400,
            5,
            0x00C0,
            false,
            &[(0x03B1, 0x03B3, 1)],
        ));
        let custom_coll =
            FontCollectionData::from_fonts(vec![Arc::new(parse_sfnt_font(custom_ttf, 0).unwrap())]);
        let custom_coll_obj =
            alloc_dwrite_com(DWritePayload::FontCollection(custom_coll)).cast::<c_void>();

        let create_ffb: dw270_fn!(fn(*mut c_void, *mut *mut c_void) -> i32) =
            unsafe { dw270_slot(fac, 27) };
        let mut ffb: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { create_ffb(fac, &mut ffb) }, S_OK);
        let mut ffb_qi: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { dw270_qi(ffb, &IID_IDWRITE_FONT_FALLBACK_BUILDER, &mut ffb_qi) },
            S_OK
        );
        assert_eq!(unsafe { dw270_release(ffb_qi) }, 1);

        let add_map: dw270_fn!(
            fn(
                *mut c_void,
                *const DwriteUnicodeRange,
                u32,
                *const *const u16,
                u32,
                *mut c_void,
                *const u16,
                *const u16,
                f32,
            ) -> i32
        ) = unsafe { dw270_slot(ffb, 3) };
        let add_maps: dw270_fn!(fn(*mut c_void, *mut c_void) -> i32) =
            unsafe { dw270_slot(ffb, 4) };
        let create_fb: dw270_fn!(fn(*mut c_void, *mut *mut c_void) -> i32) =
            unsafe { dw270_slot(ffb, 5) };

        let range = DwriteUnicodeRange {
            first: 0x03B1,
            last: 0x03B3,
        };
        let target_w = wide_z("Entry270 Custom");
        let target_ptrs = [target_w.as_ptr()];
        assert_eq!(
            unsafe {
                add_map(
                    ffb,
                    &range,
                    1,
                    target_ptrs.as_ptr(),
                    1,
                    custom_coll_obj,
                    ptr::null(),
                    ptr::null(),
                    1.25,
                )
            },
            S_OK
        );
        assert_eq!(unsafe { add_maps(ffb, sys_fb) }, S_OK);
        let mut custom_fb: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { create_fb(ffb, &mut custom_fb) }, S_OK);

        let mut greek_src = TestTextSrc {
            vtbl: src_vtbl.as_ptr().cast(),
            text: "\u{03B1}\u{03B2}x".encode_utf16().collect(),
        };
        let mut g_len = 0u32;
        let mut g_font: *mut c_void = ptr::null_mut();
        let mut g_scale = 0.0f32;
        let cmap_fn: dw270_fn!(
            fn(
                *mut c_void,
                *mut c_void,
                u32,
                u32,
                *mut c_void,
                *const u16,
                u32,
                u32,
                u32,
                *mut u32,
                *mut *mut c_void,
                *mut f32,
            ) -> i32
        ) = unsafe { dw270_slot(custom_fb, 3) };
        assert_eq!(
            unsafe {
                cmap_fn(
                    custom_fb,
                    (&mut greek_src as *mut TestTextSrc).cast(),
                    0,
                    greek_src.text.len() as u32,
                    ptr::null_mut(),
                    ptr::null(),
                    400,
                    0,
                    5,
                    &mut g_len,
                    &mut g_font,
                    &mut g_scale,
                )
            },
            S_OK
        );
        assert_eq!(g_len, 2);
        assert!(!g_font.is_null());
        assert!((g_scale - 1.25).abs() < 1e-6);

        let tracked = [
            g_font,
            custom_fb,
            ffb,
            custom_coll_obj,
            mapped_font,
            sys_fb,
            fac,
        ];
        for &p in &tracked {
            assert_eq!(unsafe { dw270_release(p) }, 0);
        }
        assert_none_tracked(&tracked);
    }

    #[test]
    fn entry270_in_memory_font_loader_font_set_builder1_and_font_face3() {
        let _tracker_guard = lock_dwrite_tracker_for_test();
        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                hle_dwrite_create_factory(
                    DWRITE_FACTORY_TYPE_SHARED,
                    &IID_IDWRITE_FACTORY5,
                    &mut fac,
                )
            },
            S_OK
        );

        // Factory5::CreateInMemoryFontFileLoader (slot 44)
        let create_imffl: dw270_fn!(fn(*mut c_void, *mut *mut c_void) -> i32) =
            unsafe { dw270_slot(fac, 44) };
        let mut imffl: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { create_imffl(fac, &mut imffl) }, S_OK);
        let mut qi_out: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { dw270_qi(imffl, &IID_IDWRITE_IN_MEMORY_FONT_FILE_LOADER, &mut qi_out) },
            S_OK
        );
        assert_eq!(unsafe { dw270_release(qi_out) }, 1);
        assert_eq!(
            unsafe { dw270_qi(imffl, &IID_IDWRITE_FONT_FILE_LOADER, &mut qi_out) },
            S_OK
        );
        assert_eq!(unsafe { dw270_release(qi_out) }, 1);

        let reg_loader: dw270_fn!(fn(*mut c_void, *mut c_void) -> i32) =
            unsafe { dw270_slot(fac, 13) };
        let unreg_loader: dw270_fn!(fn(*mut c_void, *mut c_void) -> i32) =
            unsafe { dw270_slot(fac, 14) };
        assert_eq!(unsafe { reg_loader(fac, imffl) }, S_OK);

        // CreateInMemoryFontFileReference (slot 4) & GetFileCount (slot 5)
        let font_bytes = build_custom_ttf_entry233(
            "InMem Sans",
            None,
            "Bold",
            700,
            5,
            0x00C1,
            true,
            &[(u16::from(b'A'), u16::from(b'Z'), 1)],
        );
        let create_im_ref: dw270_fn!(
            fn(*mut c_void, *mut c_void, *const c_void, u32, *mut c_void, *mut *mut c_void) -> i32
        ) = unsafe { dw270_slot(imffl, 4) };
        let get_im_count: dw270_fn!(fn(*mut c_void) -> u32) = unsafe { dw270_slot(imffl, 5) };
        assert_eq!(unsafe { get_im_count(imffl) }, 0);
        let mut ff: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_im_ref(
                    imffl,
                    fac,
                    font_bytes.as_ptr().cast(),
                    font_bytes.len() as u32,
                    ptr::null_mut(),
                    &mut ff,
                )
            },
            S_OK
        );
        assert_eq!(unsafe { get_im_count(imffl) }, 1);

        // Round-trip key -> CreateStreamFromKey (slot 3)
        let ff_get_key: dw270_fn!(fn(*mut c_void, *mut *const c_void, *mut u32) -> i32) =
            unsafe { dw270_slot(ff, 3) };
        let mut key_ptr: *const c_void = ptr::null();
        let mut key_sz = 0u32;
        assert_eq!(unsafe { ff_get_key(ff, &mut key_ptr, &mut key_sz) }, S_OK);
        assert_eq!(key_sz, 4);
        let im_stream_fn: dw270_fn!(fn(*mut c_void, *const c_void, u32, *mut *mut c_void) -> i32) =
            unsafe { dw270_slot(imffl, 3) };
        let mut stream: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { im_stream_fn(imffl, key_ptr, key_sz, &mut stream) },
            S_OK
        );
        let s_size_fn: dw270_fn!(fn(*mut c_void, *mut u64) -> i32) =
            unsafe { dw270_slot(stream, 5) };
        let mut s_sz = 0u64;
        assert_eq!(unsafe { s_size_fn(stream, &mut s_sz) }, S_OK);
        assert_eq!(s_sz as usize, font_bytes.len());

        // Factory5::CreateFontSetBuilder (slot 43) -> AddFontFile (slot 7) -> CreateFontSet (slot 6)
        let create_fsb1: dw270_fn!(fn(*mut c_void, *mut *mut c_void) -> i32) =
            unsafe { dw270_slot(fac, 43) };
        let mut fsb: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { create_fsb1(fac, &mut fsb) }, S_OK);
        assert_eq!(
            unsafe { dw270_qi(fsb, &IID_IDWRITE_FONT_SET_BUILDER, &mut qi_out) },
            S_OK
        );
        assert_eq!(unsafe { dw270_release(qi_out) }, 1);
        assert_eq!(
            unsafe { dw270_qi(fsb, &IID_IDWRITE_FONT_SET_BUILDER1, &mut qi_out) },
            S_OK
        );
        assert_eq!(unsafe { dw270_release(qi_out) }, 1);
        let add_file: dw270_fn!(fn(*mut c_void, *mut c_void) -> i32) =
            unsafe { dw270_slot(fsb, 7) };
        assert_eq!(unsafe { add_file(fsb, ff) }, S_OK);

        // Also test Factory3::CreateFontFaceReference(IDWriteFontFile*) (slot 33) + AddFontFaceReference(props) (slot 3)
        let create_ffr_file: dw270_fn!(
            fn(*mut c_void, *mut c_void, u32, u32, *mut *mut c_void) -> i32
        ) = unsafe { dw270_slot(fac, 33) };
        let mut ffr_direct: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { create_ffr_file(fac, ff, 0, 0, &mut ffr_direct) },
            S_OK
        );
        let prop_val = wide_z("InMem CustomTag");
        let prop_loc = wide_z("en-us");
        let prop = DwriteFontProperty {
            property_id: DWRITE_FONT_PROPERTY_ID_FULL_NAME,
            property_value: prop_val.as_ptr(),
            locale_name: prop_loc.as_ptr(),
        };
        let add_ref_props: dw270_fn!(
            fn(*mut c_void, *mut c_void, *const DwriteFontProperty, u32) -> i32
        ) = unsafe { dw270_slot(fsb, 3) };
        assert_eq!(unsafe { add_ref_props(fsb, ffr_direct, &prop, 1) }, S_OK);

        let create_fs: dw270_fn!(fn(*mut c_void, *mut *mut c_void) -> i32) =
            unsafe { dw270_slot(fsb, 6) };
        let mut fs: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { create_fs(fsb, &mut fs) }, S_OK);
        assert_eq!(
            unsafe { dw270_qi(fs, &IID_IDWRITE_FONT_SET, &mut qi_out) },
            S_OK
        );
        assert_eq!(unsafe { dw270_release(qi_out) }, 1);

        let fs_count: dw270_fn!(fn(*mut c_void) -> u32) = unsafe { dw270_slot(fs, 3) };
        assert_eq!(unsafe { fs_count(fs) }, 2);

        // GetPropertyValues(id, ppStringList) (slot 7) & (idx, id, exists, ppLS) (slot 9)
        let fs_prop_all: dw270_fn!(fn(*mut c_void, u32, *mut *mut c_void) -> i32) =
            unsafe { dw270_slot(fs, 7) };
        let mut sl: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { fs_prop_all(fs, DWRITE_FONT_PROPERTY_ID_TYPOGRAPHIC_FAMILY_NAME, &mut sl) },
            S_OK
        );
        let vals = unsafe { dw270_read_sl(sl) };
        assert_eq!(vals, vec!["InMem Sans".to_owned()]);

        let fs_prop_idx: dw270_fn!(fn(*mut c_void, u32, u32, *mut i32, *mut *mut c_void) -> i32) =
            unsafe { dw270_slot(fs, 9) };
        let mut p_exists = 0i32;
        let mut p_ls: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                fs_prop_idx(
                    fs,
                    1,
                    DWRITE_FONT_PROPERTY_ID_FULL_NAME,
                    &mut p_exists,
                    &mut p_ls,
                )
            },
            S_OK
        );
        assert_eq!(p_exists, 1);
        assert_eq!(unsafe { dw270_read_ls_first(p_ls) }, "InMem CustomTag");

        // GetPropertyOccurrenceCount (slot 10)
        let fs_occ: dw270_fn!(fn(*mut c_void, *const DwriteFontProperty, *mut u32) -> i32) =
            unsafe { dw270_slot(fs, 10) };
        let mut occ = 0u32;
        assert_eq!(unsafe { fs_occ(fs, &prop, &mut occ) }, S_OK);
        assert_eq!(occ, 1);

        // GetMatchingFonts(family, w, sr, st, ppSet) (slot 11) & (props, cnt, ppSet) (slot 12)
        let fs_match_fam: dw270_fn!(
            fn(*mut c_void, *const u16, u32, u32, u32, *mut *mut c_void) -> i32
        ) = unsafe { dw270_slot(fs, 11) };
        let fam_w = wide_z("InMem Sans");
        let mut filtered1: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { fs_match_fam(fs, fam_w.as_ptr(), 700, 5, 2, &mut filtered1) },
            S_OK
        );
        assert_eq!(unsafe { fs_count(filtered1) }, 2);

        let fs_match_props: dw270_fn!(
            fn(*mut c_void, *const DwriteFontProperty, u32, *mut *mut c_void) -> i32
        ) = unsafe { dw270_slot(fs, 12) };
        let mut filtered2: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { fs_match_props(fs, &prop, 1, &mut filtered2) },
            S_OK
        );
        assert_eq!(unsafe { fs_count(filtered2) }, 1);

        // CreateFontCollectionFromFontSet (slot 37) -> GetFontFamily -> GetFont -> CreateFontFace -> IDWriteFontFace3
        let fc_from_fs: dw270_fn!(fn(*mut c_void, *mut c_void, *mut *mut c_void) -> i32) =
            unsafe { dw270_slot(fac, 37) };
        let mut coll: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { fc_from_fs(fac, fs, &mut coll) }, S_OK);
        let get_fam: dw270_fn!(fn(*mut c_void, u32, *mut *mut c_void) -> i32) =
            unsafe { dw270_slot(coll, 4) };
        let mut fam: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { get_fam(coll, 0, &mut fam) }, S_OK);
        let get_font: dw270_fn!(fn(*mut c_void, u32, *mut *mut c_void) -> i32) =
            unsafe { dw270_slot(fam, 5) };
        let mut font: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { get_font(fam, 0, &mut font) }, S_OK);
        let create_face: dw270_fn!(fn(*mut c_void, *mut *mut c_void) -> i32) =
            unsafe { dw270_slot(font, 13) };
        let mut face: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { create_face(font, &mut face) }, S_OK);

        // FindFontFace (slot 6) & FindFontFaceReference (slot 5)
        let find_ff: dw270_fn!(fn(*mut c_void, *mut c_void, *mut u32, *mut i32) -> i32) =
            unsafe { dw270_slot(fs, 6) };
        let mut f_idx = 0u32;
        let mut f_ex = 0i32;
        assert_eq!(unsafe { find_ff(fs, face, &mut f_idx, &mut f_ex) }, S_OK);
        assert_eq!(f_ex, 1);
        assert_eq!(f_idx, 0);

        let find_ffr: dw270_fn!(fn(*mut c_void, *mut c_void, *mut u32, *mut i32) -> i32) =
            unsafe { dw270_slot(fs, 5) };
        assert_eq!(
            unsafe { find_ffr(fs, ffr_direct, &mut f_idx, &mut f_ex) },
            S_OK
        );
        assert_eq!(f_ex, 1);

        // Verify QI on IDWriteFontFace1..3
        for iid in [
            &IID_IDWRITE_FONT_FACE,
            &IID_IDWRITE_FONT_FACE1,
            &IID_IDWRITE_FONT_FACE2,
            &IID_IDWRITE_FONT_FACE3,
        ] {
            let mut out: *mut c_void = ptr::null_mut();
            assert_eq!(unsafe { dw270_qi(face, iid, &mut out) }, S_OK);
            assert_eq!(unsafe { dw270_release(out) }, 1);
        }

        // IDWriteFontFace1 checks
        let f1_ur: dw270_fn!(fn(*mut c_void, u32, *mut DwriteUnicodeRange, *mut u32) -> i32) =
            unsafe { dw270_slot(face, 21) };
        let mut ur_count = 0u32;
        assert_eq!(
            unsafe { f1_ur(face, 0, ptr::null_mut(), &mut ur_count) },
            E_NOT_SUFFICIENT_BUFFER
        );
        assert_eq!(ur_count, 1);
        let mut ranges = [DwriteUnicodeRange::default(); 1];
        assert_eq!(
            unsafe { f1_ur(face, 1, ranges.as_mut_ptr(), &mut ur_count) },
            S_OK
        );
        assert_eq!(ranges[0].first, b'A' as u32);
        assert_eq!(ranges[0].last, b'Z' as u32);

        let f1_mono: dw270_fn!(fn(*mut c_void) -> i32) = unsafe { dw270_slot(face, 22) };
        assert_eq!(unsafe { f1_mono(face) }, 1);
        let f1_adv: dw270_fn!(fn(*mut c_void, u32, *const u16, *mut i32, i32) -> i32) =
            unsafe { dw270_slot(face, 23) };
        let gids = [1u16];
        let mut advs = [0i32];
        assert_eq!(
            unsafe { f1_adv(face, 1, gids.as_ptr(), advs.as_mut_ptr(), 0) },
            S_OK
        );
        assert!(advs[0] > 0);

        // IDWriteFontFace2 checks
        let f2_color: dw270_fn!(fn(*mut c_void) -> i32) = unsafe { dw270_slot(face, 30) };
        assert_eq!(unsafe { f2_color(face) }, 0);

        // IDWriteFontFace3 checks
        let f3_ref: dw270_fn!(fn(*mut c_void, *mut *mut c_void) -> i32) =
            unsafe { dw270_slot(face, 35) };
        let f3_panose: dw270_fn!(fn(*mut c_void, *mut DwritePanose)) =
            unsafe { dw270_slot(face, 36) };
        let f3_weight: dw270_fn!(fn(*mut c_void) -> u32) = unsafe { dw270_slot(face, 37) };
        let f3_stretch: dw270_fn!(fn(*mut c_void) -> u32) = unsafe { dw270_slot(face, 38) };
        let f3_style: dw270_fn!(fn(*mut c_void) -> u32) = unsafe { dw270_slot(face, 39) };
        let f3_fam_names: dw270_fn!(fn(*mut c_void, *mut *mut c_void) -> i32) =
            unsafe { dw270_slot(face, 40) };
        let f3_face_names: dw270_fn!(fn(*mut c_void, *mut *mut c_void) -> i32) =
            unsafe { dw270_slot(face, 41) };
        let f3_has_char: dw270_fn!(fn(*mut c_void, u32) -> i32) = unsafe { dw270_slot(face, 43) };
        let f3_char_local: dw270_fn!(fn(*mut c_void, u32) -> i32) = unsafe { dw270_slot(face, 45) };
        let f3_glyph_local: dw270_fn!(fn(*mut c_void, u16) -> i32) =
            unsafe { dw270_slot(face, 46) };
        let f3_chars_local: dw270_fn!(fn(*mut c_void, *const u16, u32, i32, *mut i32) -> i32) =
            unsafe { dw270_slot(face, 47) };
        let f3_glyphs_local: dw270_fn!(fn(*mut c_void, *const u16, u32, i32, *mut i32) -> i32) =
            unsafe { dw270_slot(face, 48) };

        let mut face_ref: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { f3_ref(face, &mut face_ref) }, S_OK);
        let mut panose = DwritePanose::default();
        unsafe { f3_panose(face, &mut panose) };
        assert_eq!(unsafe { f3_weight(face) }, 700);
        assert_eq!(unsafe { f3_stretch(face) }, 5);
        assert_eq!(unsafe { f3_style(face) }, DWRITE_FONT_STYLE_ITALIC);
        assert_eq!(unsafe { f3_has_char(face, b'A' as u32) }, 1);
        assert_eq!(unsafe { f3_has_char(face, 0x0400) }, 0);
        assert_eq!(unsafe { f3_char_local(face, b'A' as u32) }, 1);
        assert_eq!(unsafe { f3_glyph_local(face, 1) }, 1);
        let mut is_loc = 0i32;
        assert_eq!(
            unsafe { f3_chars_local(face, ptr::null(), 0, 0, &mut is_loc) },
            S_OK
        );
        assert_eq!(is_loc, 1);
        is_loc = 0;
        assert_eq!(
            unsafe { f3_glyphs_local(face, ptr::null(), 0, 0, &mut is_loc) },
            S_OK
        );
        assert_eq!(is_loc, 1);

        let mut fam_ls: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { f3_fam_names(face, &mut fam_ls) }, S_OK);
        assert_eq!(unsafe { dw270_read_ls_first(fam_ls) }, "InMem Sans");
        let mut face_ls: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { f3_face_names(face, &mut face_ls) }, S_OK);
        assert_eq!(unsafe { dw270_read_ls_first(face_ls) }, "Bold");

        assert_eq!(unsafe { unreg_loader(fac, imffl) }, S_OK);

        let tracked = [
            face_ls, fam_ls, face_ref, face, font, fam, coll, filtered2, filtered1, p_ls, sl, fs,
            ffr_direct, fsb, stream, ff, imffl, fac,
        ];
        for &p in &tracked {
            assert_eq!(unsafe { dw270_release(p) }, 0);
        }
        assert_none_tracked(&tracked);
    }

    #[test]
    fn entry270_system_font_set_and_null_malformed_safety() {
        let _tracker_guard = lock_dwrite_tracker_for_test();
        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                hle_dwrite_create_factory(
                    DWRITE_FACTORY_TYPE_SHARED,
                    &IID_IDWRITE_FACTORY3,
                    &mut fac,
                )
            },
            S_OK
        );
        let get_sys_fs: dw270_fn!(fn(*mut c_void, *mut *mut c_void) -> i32) =
            unsafe { dw270_slot(fac, 35) };
        let mut fs: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { get_sys_fs(fac, &mut fs) }, S_OK);
        let fs_count: dw270_fn!(fn(*mut c_void) -> u32) = unsafe { dw270_slot(fs, 3) };
        assert!(unsafe { fs_count(fs) } > 0);

        let fs_match_fam: dw270_fn!(
            fn(*mut c_void, *const u16, u32, u32, u32, *mut *mut c_void) -> i32
        ) = unsafe { dw270_slot(fs, 11) };
        let missing = wide_z("__no_such_family_entry270__");
        let mut empty_fs: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { fs_match_fam(fs, missing.as_ptr(), 400, 5, 0, &mut empty_fs) },
            S_OK
        );
        assert_eq!(unsafe { fs_count(empty_fs) }, 0);

        // Null / malformed safety
        assert_eq!(unsafe { get_sys_fs(fac, ptr::null_mut()) }, E_POINTER);
        let fs_get_ref: dw270_fn!(fn(*mut c_void, u32, *mut *mut c_void) -> i32) =
            unsafe { dw270_slot(fs, 4) };
        let mut out: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { fs_get_ref(fs, u32::MAX, &mut out) }, E_INVALIDARG);
        assert!(out.is_null());

        let fc_from_fs: dw270_fn!(fn(*mut c_void, *mut c_void, *mut *mut c_void) -> i32) =
            unsafe { dw270_slot(fac, 37) };
        assert_eq!(
            unsafe { fc_from_fs(fac, ptr::null_mut(), &mut out) },
            E_INVALIDARG
        );
        assert_eq!(unsafe { fc_from_fs(fac, fs, ptr::null_mut()) }, E_POINTER);

        let create_imffl: dw270_fn!(fn(*mut c_void, *mut *mut c_void) -> i32) =
            unsafe { dw270_slot(fac, 44) };
        let mut imffl: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { create_imffl(fac, &mut imffl) }, S_OK);
        let create_im_ref: dw270_fn!(
            fn(*mut c_void, *mut c_void, *const c_void, u32, *mut c_void, *mut *mut c_void) -> i32
        ) = unsafe { dw270_slot(imffl, 4) };
        assert_eq!(
            unsafe { create_im_ref(imffl, fac, ptr::null(), 0, ptr::null_mut(), &mut out) },
            E_INVALIDARG
        );

        let tracked = [imffl, empty_fs, fs, fac];
        for &p in &tracked {
            assert_eq!(unsafe { dw270_release(p) }, 0);
        }
        assert_none_tracked(&tracked);
    }

    #[test]
    fn entry295_text_format1_qi_and_vtable_slots() {
        let _os_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _dw_guard = DWRITE_TRACKER_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { hle_dwrite_create_factory(0, &IID_IDWRITE_FACTORY, &mut fac) },
            S_OK
        );
        let create_tf: dw270_fn!(
            fn(
                *mut c_void,
                *const u16,
                *mut c_void,
                u32,
                u32,
                u32,
                f32,
                *const u16,
                *mut *mut c_void,
            ) -> i32
        ) = unsafe { dw270_slot(fac, 15) };
        let fam = wide_z("Segoe UI");
        let loc = wide_z("en-us");
        let mut tf: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_tf(
                    fac,
                    fam.as_ptr(),
                    ptr::null_mut(),
                    400,
                    0,
                    5,
                    14.0,
                    loc.as_ptr(),
                    &mut tf,
                )
            },
            S_OK
        );
        let qi: dw270_fn!(fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32) =
            unsafe { dw270_slot(tf, 0) };
        let mut tf1: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { qi(tf, &IID_IDWRITE_TEXT_FORMAT1, &mut tf1) }, S_OK);
        assert_eq!(tf1, tf);
        let set_u32: dw270_fn!(fn(*mut c_void, u32) -> i32) = unsafe { dw270_slot(tf1, 28) };
        let get_u32: dw270_fn!(fn(*mut c_void) -> u32) = unsafe { dw270_slot(tf1, 29) };
        assert_eq!(unsafe { set_u32(tf1, 0) }, S_OK);
        assert_eq!(unsafe { get_u32(tf1) }, 0);
        let set_i32: dw270_fn!(fn(*mut c_void, i32) -> i32) = unsafe { dw270_slot(tf1, 30) };
        let get_i32: dw270_fn!(fn(*mut c_void) -> i32) = unsafe { dw270_slot(tf1, 31) };
        assert_eq!(unsafe { set_i32(tf1, 0) }, S_OK);
        assert_eq!(unsafe { get_i32(tf1) }, 0);
        let set_oa: dw270_fn!(fn(*mut c_void, u32) -> i32) = unsafe { dw270_slot(tf1, 32) };
        let get_oa: dw270_fn!(fn(*mut c_void) -> u32) = unsafe { dw270_slot(tf1, 33) };
        assert_eq!(unsafe { set_oa(tf1, 0) }, S_OK);
        assert_eq!(unsafe { get_oa(tf1) }, 0);
        let set_ff: dw270_fn!(fn(*mut c_void, *mut c_void) -> i32) = unsafe { dw270_slot(tf1, 34) };
        let get_ff: dw270_fn!(fn(*mut c_void, *mut *mut c_void) -> i32) =
            unsafe { dw270_slot(tf1, 35) };
        let mut ff_out: *mut c_void = 1usize as *mut c_void;
        assert_eq!(unsafe { set_ff(tf1, ptr::null_mut()) }, S_OK);
        assert_eq!(unsafe { get_ff(tf1, &mut ff_out) }, S_OK);
        assert!(ff_out.is_null());

        assert_eq!(unsafe { dw270_release(tf1) }, 1);
        assert_eq!(unsafe { dw270_release(tf) }, 0);
        assert_eq!(unsafe { dw270_release(fac) }, 0);
        assert_none_tracked(&[tf, fac]);
    }

    fn build_ttf_with_glyf_entry303() -> Arc<Vec<u8>> {
        // unitsPerEm = 1000, ascent = 800, descent = 200, numGlyphs = 4:
        // gid 0: .notdef (empty, adv=500, lsb=0)
        // gid 1: 'I' (U+0049, adv=400, lsb=120, rect x=120..280, y=0..700)
        // gid 2: 'g' (U+0067, adv=600, lsb=60, rect x=60..540, y=-200..500)
        // gid 3: ' ' (U+0020, empty, adv=300, lsb=0)
        fn encode_simple_rect(x0: i16, y0: i16, x1: i16, y1: i16) -> Vec<u8> {
            let mut g = Vec::new();
            g.extend_from_slice(&1i16.to_be_bytes()); // 1 contour
            g.extend_from_slice(&x0.to_be_bytes());
            g.extend_from_slice(&y0.to_be_bytes());
            g.extend_from_slice(&x1.to_be_bytes());
            g.extend_from_slice(&y1.to_be_bytes());
            g.extend_from_slice(&3u16.to_be_bytes()); // endPtsOfContours[0] = 3 (4 points)
            g.extend_from_slice(&0u16.to_be_bytes()); // instructionLength = 0
                                                      // CCW rect: (x0,y0) -> (x1,y0) -> (x1,y1) -> (x0,y1), all on-curve, 16-bit deltas.
            g.extend_from_slice(&[0x01, 0x01, 0x01, 0x01]);
            for dx in [x0, x1 - x0, 0, x0 - x1] {
                g.extend_from_slice(&dx.to_be_bytes());
            }
            for dy in [y0, 0, y1 - y0, y0 - y1] {
                g.extend_from_slice(&dy.to_be_bytes());
            }
            if g.len() % 2 != 0 {
                g.push(0);
            }
            g
        }

        let num_glyphs: u16 = 4;
        let g1 = encode_simple_rect(120, 0, 280, 700);
        let g2 = encode_simple_rect(60, -200, 540, 500);
        let mut glyf = Vec::new();
        let off0 = 0usize;
        let off1 = glyf.len();
        glyf.extend_from_slice(&g1);
        let off2 = glyf.len();
        glyf.extend_from_slice(&g2);
        let off3 = glyf.len();
        let off4 = glyf.len();
        // loca format 0 (short offsets / 2)
        let mut loca = Vec::new();
        for off in [off0, off1, off2, off3, off4] {
            loca.extend_from_slice(&((off / 2) as u16).to_be_bytes());
        }

        let mut head = vec![0u8; 54];
        head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes());
        head[18..20].copy_from_slice(&1000u16.to_be_bytes());
        // Deliberately wide global head bbox so using it instead of glyf bbox is immediately caught!
        head[36..38].copy_from_slice(&(-100i16).to_be_bytes());
        head[38..40].copy_from_slice(&(-300i16).to_be_bytes());
        head[40..42].copy_from_slice(&1800i16.to_be_bytes());
        head[42..44].copy_from_slice(&1100i16.to_be_bytes());
        head[50..52].copy_from_slice(&0i16.to_be_bytes()); // short loca

        let mut maxp = vec![0u8; 32];
        maxp[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        maxp[4..6].copy_from_slice(&num_glyphs.to_be_bytes());

        let mut hhea = vec![0u8; 36];
        hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        hhea[4..6].copy_from_slice(&800i16.to_be_bytes());
        hhea[6..8].copy_from_slice(&(-200i16).to_be_bytes());
        hhea[8..10].copy_from_slice(&100i16.to_be_bytes());
        hhea[34..36].copy_from_slice(&num_glyphs.to_be_bytes());

        let mut hmtx = Vec::new();
        for &(adv, lsb) in &[(500u16, 0i16), (400, 120), (600, 60), (300, 0)] {
            hmtx.extend_from_slice(&adv.to_be_bytes());
            hmtx.extend_from_slice(&lsb.to_be_bytes());
        }

        let mut os2 = vec![0u8; 96];
        os2[0..2].copy_from_slice(&4u16.to_be_bytes());
        os2[4..6].copy_from_slice(&400u16.to_be_bytes());
        os2[6..8].copy_from_slice(&5u16.to_be_bytes());
        os2[62..64].copy_from_slice(&0x00C0u16.to_be_bytes()); // REGULAR + USE_TYPO_METRICS
        os2[68..70].copy_from_slice(&800i16.to_be_bytes());
        os2[70..72].copy_from_slice(&(-200i16).to_be_bytes());
        os2[72..74].copy_from_slice(&100i16.to_be_bytes());
        os2[74..76].copy_from_slice(&800u16.to_be_bytes());
        os2[76..78].copy_from_slice(&200u16.to_be_bytes());
        os2[86..88].copy_from_slice(&500i16.to_be_bytes());
        os2[88..90].copy_from_slice(&700i16.to_be_bytes());

        // cmap format 4: ' '->3, 'I'->1, 'g'->2
        let segs: [(u16, u16, i16); 4] = [
            (0x0020, 0x0020, 3i16 - 0x0020i16),
            (0x0049, 0x0049, 1i16 - 0x0049i16),
            (0x0067, 0x0067, 2i16 - 0x0067i16),
            (0xFFFF, 0xFFFF, 1),
        ];
        let sc_x2 = (segs.len() * 2) as u16;
        let sub_len = 16 + segs.len() * 8;
        let mut sub4 = Vec::new();
        sub4.extend_from_slice(&4u16.to_be_bytes());
        sub4.extend_from_slice(&(sub_len as u16).to_be_bytes());
        sub4.extend_from_slice(&0u16.to_be_bytes());
        sub4.extend_from_slice(&sc_x2.to_be_bytes());
        sub4.extend_from_slice(&8u16.to_be_bytes());
        sub4.extend_from_slice(&2u16.to_be_bytes());
        sub4.extend_from_slice(&0u16.to_be_bytes());
        for &(_, e, _) in &segs {
            sub4.extend_from_slice(&e.to_be_bytes());
        }
        sub4.extend_from_slice(&0u16.to_be_bytes());
        for &(s, _, _) in &segs {
            sub4.extend_from_slice(&s.to_be_bytes());
        }
        for &(_, _, d) in &segs {
            sub4.extend_from_slice(&d.to_be_bytes());
        }
        for _ in &segs {
            sub4.extend_from_slice(&0u16.to_be_bytes());
        }
        let mut cmap = Vec::new();
        cmap.extend_from_slice(&0u16.to_be_bytes());
        cmap.extend_from_slice(&1u16.to_be_bytes());
        cmap.extend_from_slice(&3u16.to_be_bytes());
        cmap.extend_from_slice(&1u16.to_be_bytes());
        cmap.extend_from_slice(&12u32.to_be_bytes());
        cmap.extend_from_slice(&sub4);

        let fam_utf16: Vec<u8> = "MetricsTest303"
            .encode_utf16()
            .flat_map(u16::to_be_bytes)
            .collect();
        let mut name = Vec::new();
        name.extend_from_slice(&0u16.to_be_bytes());
        name.extend_from_slice(&1u16.to_be_bytes());
        name.extend_from_slice(&18u16.to_be_bytes());
        for v in [3u16, 1, 0x0409, 1, fam_utf16.len() as u16, 0] {
            name.extend_from_slice(&v.to_be_bytes());
        }
        name.extend_from_slice(&fam_utf16);

        assemble_sfnt_tables(&[
            (*b"OS/2", &os2),
            (*b"cmap", &cmap),
            (*b"glyf", &glyf),
            (*b"head", &head),
            (*b"hhea", &hhea),
            (*b"hmtx", &hmtx),
            (*b"loca", &loca),
            (*b"maxp", &maxp),
            (*b"name", &name),
        ])
    }

    #[test]
    fn entry303_distinct_ref_keys_and_paths_for_same_family_faces() {
        let _tracker_guard = lock_dwrite_tracker_for_test();
        let tmp_dir =
            std::env::temp_dir().join(format!("al_dwrite_entry303_refkey_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        // Two distinct font files sharing the exact same family name (like UbuntuSans and UbuntuSans-Italic!).
        let regular_bytes = build_custom_ttf_entry233(
            "SharedSans303",
            None,
            "Regular",
            400,
            5,
            0x00C0,
            false,
            &[(0x0041, 0x0046, 1)],
        );
        let italic_bytes = build_custom_ttf_entry233(
            "SharedSans303",
            None,
            "Italic",
            400,
            5,
            0x0081, // ITALIC + USE_TYPO_METRICS
            false,
            &[(0x0041, 0x0046, 8)], // completely different GIDs
        );
        let reg_path = tmp_dir.join("SharedSans-Regular.ttf");
        let ita_path = tmp_dir.join("SharedSans-Italic.ttf");
        std::fs::write(&reg_path, &regular_bytes).unwrap();
        std::fs::write(&ita_path, &italic_bytes).unwrap();

        let coll_data = build_collection_from_dirs(std::slice::from_ref(&tmp_dir));
        let coll = alloc_dwrite_com(DWritePayload::FontCollection(coll_data)).cast::<c_void>();

        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { hle_dwrite_create_factory(0, &IID_IDWRITE_FACTORY3, &mut fac) },
            S_OK
        );

        unsafe {
            let find_fam: dw270_fn!(fn(*mut c_void, *const u16, *mut u32, *mut i32) -> i32) =
                dw270_slot(coll, 5);
            let get_fam: dw270_fn!(fn(*mut c_void, u32, *mut *mut c_void) -> i32) =
                dw270_slot(coll, 4);
            let get_font_from_face: dw270_fn!(
                fn(*mut c_void, *mut c_void, *mut *mut c_void) -> i32
            ) = dw270_slot(coll, 6);

            let fam_w = wide_z("SharedSans303");
            let mut fam_idx = 0u32;
            let mut exists = 0i32;
            assert_eq!(
                find_fam(coll, fam_w.as_ptr(), &mut fam_idx, &mut exists),
                S_OK
            );
            assert_eq!(exists, 1);

            let mut fam: *mut c_void = ptr::null_mut();
            assert_eq!(get_fam(coll, fam_idx, &mut fam), S_OK);
            let get_first: dw270_fn!(fn(*mut c_void, u32, u32, u32, *mut *mut c_void) -> i32) =
                dw270_slot(fam, 7);
            let mut font_reg: *mut c_void = ptr::null_mut();
            let mut font_ita: *mut c_void = ptr::null_mut();
            assert_eq!(
                get_first(fam, 400, 5, DWRITE_FONT_STYLE_NORMAL, &mut font_reg),
                S_OK
            );
            assert_eq!(
                get_first(fam, 400, 5, DWRITE_FONT_STYLE_ITALIC, &mut font_ita),
                S_OK
            );

            let create_face: dw270_fn!(fn(*mut c_void, *mut *mut c_void) -> i32) =
                dw270_slot(font_reg, 13);
            let mut face_reg: *mut c_void = ptr::null_mut();
            let mut face_ita: *mut c_void = ptr::null_mut();
            assert_eq!(create_face(font_reg, &mut face_reg), S_OK);
            assert_eq!(create_face(font_ita, &mut face_ita), S_OK);

            let read_key_and_path = |face: *mut c_void| -> (Vec<u8>, String) {
                let get_files: dw270_fn!(fn(*mut c_void, *mut u32, *mut *mut c_void) -> i32) =
                    dw270_slot(face, 4);
                let mut n = 1u32;
                let mut ff: *mut c_void = ptr::null_mut();
                assert_eq!(get_files(face, &mut n, &mut ff), S_OK);
                assert_eq!(n, 1);
                let get_ref_key: dw270_fn!(fn(*mut c_void, *mut *const c_void, *mut u32) -> i32) =
                    dw270_slot(ff, 3);
                let mut kp: *const c_void = ptr::null();
                let mut ks = 0u32;
                assert_eq!(get_ref_key(ff, &mut kp, &mut ks), S_OK);
                let key = std::slice::from_raw_parts(kp.cast::<u8>(), ks as usize).to_vec();

                let get_loader: dw270_fn!(fn(*mut c_void, *mut *mut c_void) -> i32) =
                    dw270_slot(ff, 4);
                let mut loader: *mut c_void = ptr::null_mut();
                assert_eq!(get_loader(ff, &mut loader), S_OK);
                let get_path_len: dw270_fn!(fn(*mut c_void, *const c_void, u32, *mut u32) -> i32) =
                    dw270_slot(loader, 4);
                let get_path: dw270_fn!(fn(*mut c_void, *const c_void, u32, *mut u16, u32) -> i32) =
                    dw270_slot(loader, 5);
                let mut plen = 0u32;
                assert_eq!(get_path_len(loader, kp, ks, &mut plen), S_OK);
                let mut pbuf = vec![0u16; plen as usize + 1];
                assert_eq!(
                    get_path(loader, kp, ks, pbuf.as_mut_ptr(), pbuf.len() as u32),
                    S_OK
                );
                let path = String::from_utf16_lossy(&pbuf[..plen as usize]);

                assert_eq!(dw270_release(loader), 0);
                assert_eq!(dw270_release(ff), 0);
                (key, path)
            };

            let (key_reg, path_reg) = read_key_and_path(face_reg);
            let (key_ita, path_ita) = read_key_and_path(face_ita);
            assert_ne!(
                key_reg, key_ita,
                "Regular and Italic files sharing family name must have distinct ref_keys"
            );
            assert_ne!(
                path_reg, path_ita,
                "Regular and Italic files sharing family name must have distinct file paths"
            );
            assert!(path_reg.contains("SharedSans-Regular.ttf"));
            assert!(path_ita.contains("SharedSans-Italic.ttf"));

            // IDWriteFontFace3::GetFontFaceReference must also preserve distinct keys.
            let get_ffr: dw270_fn!(fn(*mut c_void, *mut *mut c_void) -> i32) =
                dw270_slot(face_reg, 35);
            let mut ffr_reg: *mut c_void = ptr::null_mut();
            let mut ffr_ita: *mut c_void = ptr::null_mut();
            assert_eq!(get_ffr(face_reg, &mut ffr_reg), S_OK);
            assert_eq!(get_ffr(face_ita, &mut ffr_ita), S_OK);
            let ffr_eq: dw270_fn!(fn(*mut c_void, *mut c_void) -> i32) = dw270_slot(ffr_reg, 5);
            assert_eq!(ffr_eq(ffr_reg, ffr_ita), 0);
            assert_eq!(ffr_eq(ffr_reg, ffr_reg), 1);

            // GetFontFromFontFace must return the exact backing face (check style).
            let mut back_reg: *mut c_void = ptr::null_mut();
            let mut back_ita: *mut c_void = ptr::null_mut();
            assert_eq!(get_font_from_face(coll, face_reg, &mut back_reg), S_OK);
            assert_eq!(get_font_from_face(coll, face_ita, &mut back_ita), S_OK);
            let get_style: dw270_fn!(fn(*mut c_void) -> u32) = dw270_slot(back_reg, 6);
            assert_eq!(get_style(back_reg), DWRITE_FONT_STYLE_NORMAL);
            assert_eq!(get_style(back_ita), DWRITE_FONT_STYLE_ITALIC);

            // In-memory faces sharing a family name must also have distinct content-hash ref_keys.
            let mem_a = Arc::new(parse_sfnt_font(Arc::new(regular_bytes), 0).unwrap());
            let mem_b = Arc::new(parse_sfnt_font(Arc::new(italic_bytes), 0).unwrap());
            assert_ne!(mem_a.resolved_ref_key(), mem_b.resolved_ref_key());
            assert_eq!(mem_a.resolved_ref_key(), mem_a.resolved_ref_key());

            for p in [
                back_ita, back_reg, ffr_ita, ffr_reg, face_ita, face_reg, font_ita, font_reg, fam,
                coll, fac,
            ] {
                assert_eq!(dw270_release(p), 0);
            }
            assert_none_tracked(&[
                back_ita, back_reg, ffr_ita, ffr_reg, face_ita, face_reg, font_ita, font_reg, fam,
                coll, fac,
            ]);
        }

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn entry303_fallback_map_characters_glyph_id_consistency_and_symbols() {
        let _tracker_guard = lock_dwrite_tracker_for_test();
        #[repr(C)]
        struct TestTextSrc {
            vtbl: *const *const c_void,
            text: Vec<u16>,
        }
        unsafe fn get_text_impl(
            this: *mut c_void,
            pos: u32,
            out_ptr: *mut *const u16,
            out_len: *mut u32,
        ) -> i32 {
            let src = unsafe { &*this.cast::<TestTextSrc>() };
            let start = (pos as usize).min(src.text.len());
            unsafe {
                ptr::write_unaligned(out_ptr, src.text.as_ptr().add(start));
                ptr::write_unaligned(out_len, (src.text.len() - start) as u32);
            }
            S_OK
        }
        dwrite_com_fn!(test_get_text_303(this: *mut c_void, pos: u32, p: *mut *const u16, l: *mut u32) -> i32 => get_text_impl);
        let src_vtbl: [usize; 4] = [0, 0, 0, test_get_text_303 as *const () as usize];

        let primary_sfnt = Arc::new(
            parse_sfnt_font(
                Arc::new(build_custom_ttf_entry233(
                    "Primary303",
                    None,
                    "Regular",
                    400,
                    5,
                    0x00C0,
                    false,
                    &[(0x0061, 0x0066, 1)], // 'a'..'f' -> 1..6 (< num_glyphs=16)
                )),
                0,
            )
            .unwrap(),
        );
        let symbol_sfnt = Arc::new(
            parse_sfnt_font(
                Arc::new(build_custom_ttf_entry233(
                    "Symbols303",
                    None,
                    "Regular",
                    400,
                    5,
                    0x00C0,
                    false,
                    &[
                        (0x0061, 0x0066, 7),  // intentionally different ASCII GIDs (7..12)
                        (0x2191, 0x2193, 13), // up/right/down arrows -> 13..15
                        (0x2318, 0x2318, 12), // command icon -> 12
                        (0x2500, 0x2500, 11), // box-drawing horizontal -> 11
                    ],
                )),
                0,
            )
            .unwrap(),
        );
        let base_coll = FontCollectionData::from_fonts(vec![Arc::clone(&primary_sfnt)]);
        let sys_coll = FontCollectionData::from_fonts(vec![Arc::clone(&symbol_sfnt)]);
        let base_coll_ptr = alloc_dwrite_com(DWritePayload::FontCollection(Arc::clone(&base_coll)))
            .cast::<c_void>();
        let fb_ptr = alloc_dwrite_com(DWritePayload::FontFallback(Arc::new(FontFallbackData {
            base_coll: Arc::clone(&sys_coll),
            mappings: Vec::new(),
        })))
        .cast::<c_void>();

        let mixed = "ab\u{2192}\u{2191}cd\u{2318}ef\u{2603}"; // last char unmapped anywhere
        let mut src = TestTextSrc {
            vtbl: src_vtbl.as_ptr().cast(),
            text: mixed.encode_utf16().collect(),
        };
        let expected_runs: [(u32, u32, &str, u16, bool); 3] = [
            (
                0,
                2,
                "Primary303",
                primary_sfnt.glyph_index('a' as u32),
                true,
            ),
            (2, 7, "Symbols303", symbol_sfnt.glyph_index(0x2192), false),
            (9, 1, "", 0, false),
        ];

        unsafe {
            let map_fn: dw270_fn!(
                fn(
                    *mut c_void,
                    *mut c_void,
                    u32,
                    u32,
                    *mut c_void,
                    *const u16,
                    u32,
                    u32,
                    u32,
                    *mut u32,
                    *mut *mut c_void,
                    *mut f32,
                ) -> i32
            ) = dw270_slot(fb_ptr, 3);
            let base_fam = wide_z("Primary303");

            for (pos, exp_len, exp_fam, exp_gid, _from_base) in expected_runs {
                let mut mlen = 0u32;
                let mut mfont: *mut c_void = ptr::null_mut();
                let mut scale = 0.0f32;
                let rem = src.text.len() as u32 - pos;
                assert_eq!(
                    map_fn(
                        fb_ptr,
                        (&mut src as *mut TestTextSrc).cast(),
                        pos,
                        rem,
                        base_coll_ptr,
                        base_fam.as_ptr(),
                        400,
                        0,
                        5,
                        &mut mlen,
                        &mut mfont,
                        &mut scale,
                    ),
                    S_OK
                );
                assert_eq!(mlen, exp_len, "wrong mappedLength at pos={pos}");
                if exp_fam.is_empty() {
                    assert!(mfont.is_null(), "unmapped char must yield NULL font");
                } else {
                    assert!(!mfont.is_null());
                    let create_face: dw270_fn!(fn(*mut c_void, *mut *mut c_void) -> i32) =
                        dw270_slot(mfont, 13);
                    let mut face: *mut c_void = ptr::null_mut();
                    assert_eq!(create_face(mfont, &mut face), S_OK);
                    let cp = char::from_u32(u32::from(src.text[pos as usize])).unwrap() as u32;
                    let get_gids: dw270_fn!(fn(*mut c_void, *const u32, u32, *mut u16) -> i32) =
                        dw270_slot(face, 11);
                    let mut gid = 0u16;
                    assert_eq!(get_gids(face, &cp, 1, &mut gid), S_OK);
                    assert_eq!(
                        gid, exp_gid,
                        "glyph ID mismatch for U+{cp:04X} in {exp_fam}"
                    );
                    assert_ne!(gid, 0);
                    assert_eq!(dw270_release(face), 0);
                    assert_eq!(dw270_release(mfont), 0);
                }
            }

            assert_eq!(dw270_release(fb_ptr), 0);
            assert_eq!(dw270_release(base_coll_ptr), 0);
            assert_none_tracked(&[fb_ptr, base_coll_ptr]);
        }
    }

    #[test]
    fn entry303_exact_truetype_glyph_metrics_and_alpha_texture_bounds() {
        let _tracker_guard = lock_dwrite_tracker_for_test();
        let sfnt = Arc::new(parse_sfnt_font(build_ttf_with_glyf_entry303(), 0).unwrap());
        let face = alloc_dwrite_com(DWritePayload::FontFace(Arc::clone(&sfnt))).cast::<c_void>();
        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { hle_dwrite_create_factory(0, &IID_IDWRITE_FACTORY, &mut fac) },
            S_OK
        );

        unsafe {
            let get_gm: dw270_fn!(
                fn(*mut c_void, *const u16, u32, *mut DwriteGlyphMetrics, i32) -> i32
            ) = dw270_slot(face, 10);
            let gids = [1u16, 2u16, 3u16]; // 'I', 'g', ' '
            let mut gm = [DwriteGlyphMetrics::default(); 3];
            assert_eq!(get_gm(face, gids.as_ptr(), 3, gm.as_mut_ptr(), 0), S_OK);

            // Narrow 'I': adv=400, x=120..280, y=0..700, vOrig=800, vAdv=1000
            assert_eq!(gm[0].left_side_bearing, 120);
            assert_eq!(gm[0].advance_width, 400);
            assert_eq!(gm[0].right_side_bearing, 120);
            assert_eq!(gm[0].top_side_bearing, 100);
            assert_eq!(gm[0].bottom_side_bearing, 200);
            assert_eq!(gm[0].vertical_origin_y, 800);
            assert_eq!(gm[0].advance_height, 1000);

            // Descender 'g': adv=600, x=60..540, y=-200..500
            assert_eq!(gm[1].left_side_bearing, 60);
            assert_eq!(gm[1].advance_width, 600);
            assert_eq!(gm[1].right_side_bearing, 60);
            assert_eq!(gm[1].top_side_bearing, 300);
            assert_eq!(gm[1].bottom_side_bearing, 0);

            // Empty space ' ': adv=300, black box width = 0
            assert_eq!(gm[2].left_side_bearing, 0);
            assert_eq!(gm[2].advance_width, 300);
            assert_eq!(gm[2].right_side_bearing, 300);
            assert_eq!(gm[2].top_side_bearing, 0);
            assert_eq!(gm[2].bottom_side_bearing, 1000);

            // Glyph run analysis bounds at em_size=20.0, ppd=1.0, baseline=(10.0, 50.0)
            let create_gra: dw270_fn!(
                fn(
                    *mut c_void,
                    *const DwriteGlyphRun,
                    f32,
                    *const DwriteMatrix,
                    u32,
                    u32,
                    f32,
                    f32,
                    *mut *mut c_void,
                ) -> i32
            ) = dw270_slot(fac, 23);

            let check_bounds = |gid: u16| -> DwriteRect {
                let g = [gid];
                let run = DwriteGlyphRun {
                    font_face: face,
                    font_em_size: 20.0,
                    glyph_count: 1,
                    glyph_indices: g.as_ptr(),
                    glyph_advances: ptr::null(),
                    glyph_offsets: ptr::null(),
                    is_sideways: 0,
                    bidi_level: 0,
                };
                let mut gra: *mut c_void = ptr::null_mut();
                assert_eq!(
                    create_gra(fac, &run, 1.0, ptr::null(), 0, 0, 10.0, 50.0, &mut gra),
                    S_OK
                );
                let get_bounds: dw270_fn!(fn(*mut c_void, u32, *mut DwriteRect) -> i32) =
                    dw270_slot(gra, 3);
                let mut rect = DwriteRect::default();
                assert_eq!(get_bounds(gra, DWRITE_TEXTURE_ALIASED_1X1, &mut rect), S_OK);
                if gid != 3 {
                    let w = (rect.right - rect.left) as usize;
                    let h = (rect.bottom - rect.top) as usize;
                    let mut buf1 = vec![0u8; w * h];
                    let mut buf3 = vec![0u8; w * h * 3];
                    let create_tex: dw270_fn!(
                        fn(*mut c_void, u32, *const DwriteRect, *mut u8, u32) -> i32
                    ) = dw270_slot(gra, 4);
                    assert_eq!(
                        create_tex(
                            gra,
                            DWRITE_TEXTURE_ALIASED_1X1,
                            &rect,
                            buf1.as_mut_ptr(),
                            buf1.len() as u32
                        ),
                        S_OK
                    );
                    assert_eq!(
                        create_tex(
                            gra,
                            DWRITE_TEXTURE_CLEARTYPE_3X1,
                            &rect,
                            buf3.as_mut_ptr(),
                            buf3.len() as u32
                        ),
                        S_OK
                    );
                    assert!(buf1.iter().any(|&v| v > 0));
                    assert!(buf3.iter().any(|&v| v > 0));
                }
                assert_eq!(dw270_release(gra), 0);
                rect
            };

            let r_i = check_bounds(1);
            assert!(
                r_i.left >= 12 && r_i.right <= 16,
                "unexpected 'I' X bounds: {r_i:?}"
            );
            assert!(
                r_i.top >= 35 && r_i.bottom <= 51,
                "unexpected 'I' Y bounds: {r_i:?}"
            );

            let r_g = check_bounds(2);
            assert!(
                r_g.left >= 11 && r_g.right <= 21,
                "unexpected 'g' X bounds: {r_g:?}"
            );
            assert!(
                r_g.top >= 39 && r_g.bottom >= 53 && r_g.bottom <= 55,
                "unexpected 'g' Y bounds: {r_g:?}"
            );

            let r_sp = check_bounds(3);
            assert_eq!(r_sp, DwriteRect::default());

            assert_eq!(dw270_release(face), 0);
            assert_eq!(dw270_release(fac), 0);
            assert_none_tracked(&[face, fac]);
        }
    }

    #[test]
    fn entry303_cmap_format12_rejects_inverted_group() {
        let mut sub12 = Vec::new();
        sub12.extend_from_slice(&12u16.to_be_bytes());
        sub12.extend_from_slice(&0u16.to_be_bytes());
        sub12.extend_from_slice(&(16u32 + 24).to_be_bytes());
        sub12.extend_from_slice(&0u32.to_be_bytes());
        sub12.extend_from_slice(&2u32.to_be_bytes());
        // Group 0: valid 'A'..'C' -> 10..12
        for v in [0x41u32, 0x43, 10] {
            sub12.extend_from_slice(&v.to_be_bytes());
        }
        // Group 1: malformed inverted range (start > end) must be skipped safely
        for v in [0x90u32, 0x80, 99] {
            sub12.extend_from_slice(&v.to_be_bytes());
        }
        let parsed = parse_cmap_subtable(&sub12).expect("valid format 12 table");
        assert_eq!(parsed.map_codepoint(0x42, 128), 11);
        assert_eq!(parsed.map_codepoint(0x85, 128), 0);
        assert_eq!(parsed.unicode_ranges().len(), 1);
    }

    #[test]
    fn entry303_text_layout_draw_splits_runs_and_interns_font_face_pointers() {
        let _tracker_guard = lock_dwrite_tracker_for_test();
        let base_sfnt = Arc::new(
            parse_sfnt_font(
                Arc::new(build_custom_ttf_entry233(
                    "BaseLayout303",
                    None,
                    "Regular",
                    400,
                    5,
                    0x00C0,
                    false,
                    &[(0x0061, 0x0066, 1)], // 'a'..'f' -> 1..6
                )),
                0,
            )
            .unwrap(),
        );
        let override_sfnt = Arc::new(
            parse_sfnt_font(
                Arc::new(build_custom_ttf_entry233(
                    "OverrideLayout303",
                    None,
                    "Regular",
                    400,
                    5,
                    0x00C0,
                    false,
                    &[(0x0061, 0x0066, 8)], // 'a'..'f' -> 8..13
                )),
                0,
            )
            .unwrap(),
        );
        let coll_data = FontCollectionData::from_fonts(vec![
            Arc::clone(&base_sfnt),
            Arc::clone(&override_sfnt),
        ]);
        let coll_ptr = alloc_dwrite_com(DWritePayload::FontCollection(Arc::clone(&coll_data)))
            .cast::<c_void>();

        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { hle_dwrite_create_factory(0, &IID_IDWRITE_FACTORY, &mut fac) },
            S_OK
        );

        #[derive(Clone)]
        struct SeenRun {
            face: usize,
            em_size: f32,
            gids: Vec<u16>,
        }
        #[repr(C)]
        struct CaptureRenderer {
            vtbl: *const *const c_void,
            runs: Vec<SeenRun>,
        }
        #[allow(clippy::too_many_arguments)]
        unsafe fn cap_draw_glyph_run_impl(
            this: *mut c_void,
            _ctx: *mut c_void,
            _bx: f32,
            _by: f32,
            _mm: u32,
            run: *const DwriteGlyphRun,
            _desc: *const DwriteGlyphRunDescription,
            _eff: *mut c_void,
        ) -> i32 {
            let r = unsafe { &*run };
            let gids = unsafe {
                std::slice::from_raw_parts(r.glyph_indices, r.glyph_count as usize).to_vec()
            };
            let cap = unsafe { &mut *this.cast::<CaptureRenderer>() };
            cap.runs.push(SeenRun {
                face: r.font_face as usize,
                em_size: r.font_em_size,
                gids,
            });
            S_OK
        }
        dwrite_com_fn!(cap_dgr_303(
            this: *mut c_void,
            ctx: *mut c_void,
            bx: f32,
            by: f32,
            mm: u32,
            run: *const DwriteGlyphRun,
            desc: *const DwriteGlyphRunDescription,
            eff: *mut c_void
        ) -> i32 => cap_draw_glyph_run_impl);
        let r_vtbl: [usize; 10] = [0, 0, 0, 0, 0, 0, cap_dgr_303 as *const () as usize, 0, 0, 0];
        let mut renderer = CaptureRenderer {
            vtbl: r_vtbl.as_ptr().cast(),
            runs: Vec::new(),
        };

        unsafe {
            let create_tf: dw270_fn!(
                fn(
                    *mut c_void,
                    *const u16,
                    *mut c_void,
                    u32,
                    u32,
                    u32,
                    f32,
                    *const u16,
                    *mut *mut c_void,
                ) -> i32
            ) = dw270_slot(fac, 15);
            let create_tl: dw270_fn!(
                fn(*mut c_void, *const u16, u32, *mut c_void, f32, f32, *mut *mut c_void) -> i32
            ) = dw270_slot(fac, 18);

            let base_fam = wide_z("BaseLayout303");
            let ov_fam = wide_z("OverrideLayout303");
            let loc = wide_z("en-us");
            let mut tf: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_tf(
                    fac,
                    base_fam.as_ptr(),
                    coll_ptr,
                    400,
                    0,
                    5,
                    12.0,
                    loc.as_ptr(),
                    &mut tf
                ),
                S_OK
            );

            let text: Vec<u16> = "abcdef".encode_utf16().collect();
            let mut tl: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_tl(
                    fac,
                    text.as_ptr(),
                    text.len() as u32,
                    tf,
                    400.0,
                    100.0,
                    &mut tl
                ),
                S_OK
            );

            let set_fam: dw270_fn!(fn(*mut c_void, *const u16, DwriteTextRange) -> i32) =
                dw270_slot(tl, 31);
            let set_sz: dw270_fn!(fn(*mut c_void, f32, DwriteTextRange) -> i32) =
                dw270_slot(tl, 35);
            let mid = DwriteTextRange {
                start_position: 2,
                length: 2,
            };
            assert_eq!(set_fam(tl, ov_fam.as_ptr(), mid), S_OK);
            assert_eq!(set_sz(tl, 18.0, mid), S_OK);

            let draw_tl: dw270_fn!(fn(*mut c_void, *mut c_void, *mut c_void, f32, f32) -> i32) =
                dw270_slot(tl, 58);
            assert_eq!(
                draw_tl(
                    tl,
                    ptr::null_mut(),
                    (&mut renderer as *mut CaptureRenderer).cast(),
                    0.0,
                    0.0
                ),
                S_OK
            );
            assert_eq!(renderer.runs.len(), 3, "must split into 3 style runs");
            assert_eq!(renderer.runs[0].gids, vec![1, 2]);
            assert_eq!(renderer.runs[1].gids, vec![10, 11]);
            assert_eq!(renderer.runs[2].gids, vec![5, 6]);
            assert!((renderer.runs[0].em_size - 12.0).abs() < 1e-4);
            assert!((renderer.runs[1].em_size - 18.0).abs() < 1e-4);
            assert!((renderer.runs[2].em_size - 12.0).abs() < 1e-4);
            assert_ne!(
                renderer.runs[0].face, renderer.runs[1].face,
                "distinct font faces must never share or reuse the same COM pointer"
            );
            assert_eq!(
                renderer.runs[0].face, renderer.runs[2].face,
                "same font face must keep a stable interned COM pointer"
            );

            // Second draw must produce the exact same interned pointers.
            let first_base = renderer.runs[0].face;
            let first_ov = renderer.runs[1].face;
            renderer.runs.clear();
            assert_eq!(
                draw_tl(
                    tl,
                    ptr::null_mut(),
                    (&mut renderer as *mut CaptureRenderer).cast(),
                    0.0,
                    0.0
                ),
                S_OK
            );
            assert_eq!(renderer.runs[0].face, first_base);
            assert_eq!(renderer.runs[1].face, first_ov);
            assert_eq!(renderer.runs[2].face, first_base);

            for p in [tl, tf, coll_ptr, fac] {
                assert_eq!(dw270_release(p), 0);
            }
            assert_none_tracked(&[tl, tf, coll_ptr, fac]);
        }
    }

    #[test]
    fn entry429_rich_typography_effect_underline_line_height_and_oblique() {
        let _tracker_guard = lock_dwrite_tracker_for_test();
        let parsed = Arc::new(
            parse_sfnt_font(
                Arc::new(build_custom_ttf_entry233(
                    "TypoSans",
                    None,
                    "Regular",
                    400,
                    5,
                    0x00C0,
                    false,
                    &[(0x0061, 0x0064, 1)],
                )),
                0,
            )
            .expect("parse TypoSans"),
        );
        let coll_data = FontCollectionData::from_entries(vec![SystemFontEntry::from_sfnt(parsed)]);
        let coll_ptr = alloc_dwrite_com(DWritePayload::FontCollection(Arc::clone(&coll_data)))
            .cast::<c_void>();

        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { hle_dwrite_create_factory(0, &IID_IDWRITE_FACTORY, &mut fac) },
            S_OK
        );

        #[repr(C)]
        struct DummyEffect {
            vtbl: *const *const c_void,
            refs: AtomicU32,
        }
        unsafe fn eff_qi_impl(_t: *mut c_void, _riid: *const Guid, pp: *mut *mut c_void) -> i32 {
            if !pp.is_null() {
                unsafe { *pp = ptr::null_mut() };
            }
            E_NOINTERFACE
        }
        unsafe fn eff_add_ref_impl(t: *mut c_void) -> u32 {
            unsafe {
                (*t.cast::<DummyEffect>())
                    .refs
                    .fetch_add(1, Ordering::Relaxed)
                    + 1
            }
        }
        unsafe fn eff_release_impl(t: *mut c_void) -> u32 {
            unsafe {
                (*t.cast::<DummyEffect>())
                    .refs
                    .fetch_sub(1, Ordering::Relaxed)
                    - 1
            }
        }
        dwrite_com_fn!(eff_qi(t: *mut c_void, riid: *const Guid, pp: *mut *mut c_void) -> i32 => eff_qi_impl);
        dwrite_com_fn!(eff_add_ref(t: *mut c_void) -> u32 => eff_add_ref_impl);
        dwrite_com_fn!(eff_release(t: *mut c_void) -> u32 => eff_release_impl);
        let eff_vtbl = [
            eff_qi as *const () as usize,
            eff_add_ref as *const () as usize,
            eff_release as *const () as usize,
        ];
        let mut eff = DummyEffect {
            vtbl: eff_vtbl.as_ptr().cast(),
            refs: AtomicU32::new(1),
        };
        let eff_ptr = (&mut eff as *mut DummyEffect).cast::<c_void>();

        #[repr(C)]
        #[derive(Default)]
        struct RichRenderer {
            _vtbl: usize,
            glyph_effects: Vec<usize>,
            oblique_faces: Vec<bool>,
            underline_count: usize,
            underline_effects: Vec<usize>,
        }
        #[allow(clippy::too_many_arguments)]
        unsafe fn r_dgr_impl(
            this: *mut c_void,
            _ctx: *mut c_void,
            _bx: f32,
            _by: f32,
            _mm: u32,
            run: *const DwriteGlyphRun,
            _desc: *const DwriteGlyphRunDescription,
            eff: *mut c_void,
        ) -> i32 {
            let rr = unsafe { &mut *this.cast::<RichRenderer>() };
            let r = unsafe { &*run };
            rr.glyph_effects.push(eff as usize);
            let sim = unsafe { font_face_simulations(r.font_face) };
            rr.oblique_faces.push((sim & 0x0002) != 0);
            S_OK
        }
        unsafe fn r_dul_impl(
            this: *mut c_void,
            _ctx: *mut c_void,
            _bx: f32,
            _by: f32,
            ul: *const DwriteUnderline,
            eff: *mut c_void,
        ) -> i32 {
            let rr = unsafe { &mut *this.cast::<RichRenderer>() };
            let u = unsafe { &*ul };
            assert!(u.width > 0.0 && u.offset >= 2.0);
            rr.underline_count += 1;
            rr.underline_effects.push(eff as usize);
            S_OK
        }
        dwrite_com_fn!(r_dgr(
            this: *mut c_void,
            ctx: *mut c_void,
            bx: f32,
            by: f32,
            mm: u32,
            run: *const DwriteGlyphRun,
            desc: *const DwriteGlyphRunDescription,
            eff: *mut c_void
        ) -> i32 => r_dgr_impl);
        dwrite_com_fn!(r_dul(
            this: *mut c_void,
            ctx: *mut c_void,
            bx: f32,
            by: f32,
            ul: *const DwriteUnderline,
            eff: *mut c_void
        ) -> i32 => r_dul_impl);
        let r_vtbl: [usize; 10] = [
            0,
            0,
            0,
            0,
            0,
            0,
            r_dgr as *const () as usize,
            r_dul as *const () as usize,
            0,
            0,
        ];
        let mut renderer = RichRenderer {
            _vtbl: r_vtbl.as_ptr() as usize,
            ..RichRenderer::default()
        };

        unsafe {
            let create_tf: dw270_fn!(
                fn(
                    *mut c_void,
                    *const u16,
                    *mut c_void,
                    u32,
                    u32,
                    u32,
                    f32,
                    *const u16,
                    *mut *mut c_void,
                ) -> i32
            ) = dw270_slot(fac, 15);
            let create_tl: dw270_fn!(
                fn(*mut c_void, *const u16, u32, *mut c_void, f32, f32, *mut *mut c_void) -> i32
            ) = dw270_slot(fac, 18);
            let fam = wide_z("TypoSans");
            let loc = wide_z("en-us");
            let mut tf: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_tf(
                    fac,
                    fam.as_ptr(),
                    coll_ptr,
                    400,
                    DWRITE_FONT_STYLE_NORMAL,
                    5,
                    12.0,
                    loc.as_ptr(),
                    &mut tf
                ),
                S_OK
            );
            let txt: Vec<u16> = "abbc".encode_utf16().collect();
            let mut tl: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_tl(
                    fac,
                    txt.as_ptr(),
                    txt.len() as u32,
                    tf,
                    400.0,
                    200.0,
                    &mut tl
                ),
                S_OK
            );
            let set_style: dw270_fn!(fn(*mut c_void, u32, DwriteTextRange) -> i32) =
                dw270_slot(tl, 33);
            let set_size: dw270_fn!(fn(*mut c_void, f32, DwriteTextRange) -> i32) =
                dw270_slot(tl, 35);
            let set_ul: dw270_fn!(fn(*mut c_void, i32, DwriteTextRange) -> i32) =
                dw270_slot(tl, 36);
            let set_eff: dw270_fn!(fn(*mut c_void, *mut c_void, DwriteTextRange) -> i32) =
                dw270_slot(tl, 38);
            let get_eff: dw270_fn!(
                fn(*mut c_void, u32, *mut *mut c_void, *mut DwriteTextRange) -> i32
            ) = dw270_slot(tl, 53);
            let draw_tl: dw270_fn!(fn(*mut c_void, *mut c_void, *mut c_void, f32, f32) -> i32) =
                dw270_slot(tl, 58);
            let get_metrics: dw270_fn!(fn(*mut c_void, *mut DwriteTextMetrics) -> i32) =
                dw270_slot(tl, 60);

            let mut m_small = DwriteTextMetrics::default();
            assert_eq!(get_metrics(tl, &mut m_small), S_OK);
            let span = DwriteTextRange {
                start_position: 1,
                length: 2,
            };
            assert_eq!(set_size(tl, 24.0, span), S_OK);
            assert_eq!(set_style(tl, DWRITE_FONT_STYLE_ITALIC, span), S_OK);
            assert_eq!(set_ul(tl, 1, span), S_OK);
            assert_eq!(set_eff(tl, eff_ptr, span), S_OK);

            let mut m_big = DwriteTextMetrics::default();
            assert_eq!(get_metrics(tl, &mut m_big), S_OK);
            assert!(
                m_big.height > m_small.height * 1.5,
                "mixed 24pt span must expand line height ({} -> {})",
                m_small.height,
                m_big.height
            );

            let mut got_eff: *mut c_void = ptr::null_mut();
            let mut got_range = DwriteTextRange::default();
            assert_eq!(get_eff(tl, 1, &mut got_eff, &mut got_range), S_OK);
            assert_eq!(got_eff, eff_ptr);
            assert_eq!(got_range.start_position, 1);
            assert_eq!(got_range.length, 2);
            assert!(eff_release(got_eff) >= 1);

            assert_eq!(
                draw_tl(
                    tl,
                    ptr::null_mut(),
                    (&mut renderer as *mut RichRenderer).cast(),
                    0.0,
                    0.0
                ),
                S_OK
            );
            assert_eq!(renderer.glyph_effects, vec![0, eff_ptr as usize, 0]);
            assert_eq!(renderer.oblique_faces, vec![false, true, false]);
            assert_eq!(renderer.underline_count, 1);
            assert_eq!(renderer.underline_effects, vec![eff_ptr as usize]);

            for p in [tl, tf, coll_ptr, fac] {
                assert_eq!(dw270_release(p), 0);
            }
            assert_eq!(eff.refs.load(Ordering::Relaxed), 1);
            assert_none_tracked(&[tl, tf, coll_ptr, fac]);
        }
    }

    #[test]
    fn entry603_layout_range_queries_clusters_and_overhang() {
        let _os_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                hle_dwrite_create_factory(
                    DWRITE_FACTORY_TYPE_ISOLATED,
                    &IID_IDWRITE_FACTORY,
                    &mut fac,
                )
            },
            S_OK
        );
        unsafe {
            let get_sys_coll: dw270_fn!(fn(*mut c_void, *mut *mut c_void, i32) -> i32) =
                dw270_slot(fac, 3);
            let mut coll_ptr: *mut c_void = ptr::null_mut();
            assert_eq!(get_sys_coll(fac, &mut coll_ptr, 0), S_OK);

            let create_tf: dw270_fn!(
                fn(
                    *mut c_void,
                    *const u16,
                    *mut c_void,
                    u32,
                    u32,
                    u32,
                    f32,
                    *const u16,
                    *mut *mut c_void,
                ) -> i32
            ) = dw270_slot(fac, 15);
            let family: Vec<u16> = "Segoe UI\0".encode_utf16().collect();
            let locale: Vec<u16> = "en-US\0".encode_utf16().collect();
            let mut tf: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_tf(
                    fac,
                    family.as_ptr(),
                    coll_ptr,
                    DWRITE_FONT_WEIGHT_NORMAL,
                    DWRITE_FONT_STYLE_NORMAL,
                    DWRITE_FONT_STRETCH_NORMAL,
                    16.0,
                    locale.as_ptr(),
                    &mut tf
                ),
                S_OK
            );

            let text: Vec<u16> = "Hello World!\nSized".encode_utf16().collect();
            assert_eq!(text.len(), 18);
            let create_tl: dw270_fn!(
                fn(*mut c_void, *const u16, u32, *mut c_void, f32, f32, *mut *mut c_void) -> i32
            ) = dw270_slot(fac, 18);
            let mut tl: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_tl(
                    fac,
                    text.as_ptr(),
                    text.len() as u32,
                    tf,
                    320.0,
                    160.0,
                    &mut tl
                ),
                S_OK
            );

            let set_weight: dw270_fn!(fn(*mut c_void, u32, DwriteTextRange) -> i32) =
                dw270_slot(tl, 32);
            let set_style: dw270_fn!(fn(*mut c_void, u32, DwriteTextRange) -> i32) =
                dw270_slot(tl, 33);
            let set_stretch: dw270_fn!(fn(*mut c_void, u32, DwriteTextRange) -> i32) =
                dw270_slot(tl, 34);
            let set_size: dw270_fn!(fn(*mut c_void, f32, DwriteTextRange) -> i32) =
                dw270_slot(tl, 35);
            let set_ul: dw270_fn!(fn(*mut c_void, i32, DwriteTextRange) -> i32) =
                dw270_slot(tl, 36);
            let set_st: dw270_fn!(fn(*mut c_void, i32, DwriteTextRange) -> i32) =
                dw270_slot(tl, 37);

            let get_weight: dw270_fn!(fn(*mut c_void, u32, *mut u32, *mut DwriteTextRange) -> i32) =
                dw270_slot(tl, 47);
            let get_style: dw270_fn!(fn(*mut c_void, u32, *mut u32, *mut DwriteTextRange) -> i32) =
                dw270_slot(tl, 48);
            let get_stretch: dw270_fn!(
                fn(*mut c_void, u32, *mut u32, *mut DwriteTextRange) -> i32
            ) = dw270_slot(tl, 49);
            let get_size: dw270_fn!(fn(*mut c_void, u32, *mut f32, *mut DwriteTextRange) -> i32) =
                dw270_slot(tl, 50);
            let get_ul: dw270_fn!(fn(*mut c_void, u32, *mut i32, *mut DwriteTextRange) -> i32) =
                dw270_slot(tl, 51);
            let get_st: dw270_fn!(fn(*mut c_void, u32, *mut i32, *mut DwriteTextRange) -> i32) =
                dw270_slot(tl, 52);
            let get_overhang: dw270_fn!(fn(*mut c_void, *mut DwriteOverhangMetrics) -> i32) =
                dw270_slot(tl, 61);
            let get_clusters: dw270_fn!(
                fn(*mut c_void, *mut DwriteClusterMetrics, u32, *mut u32) -> i32
            ) = dw270_slot(tl, 62);

            assert_eq!(
                set_weight(
                    tl,
                    DWRITE_FONT_WEIGHT_BOLD,
                    DwriteTextRange {
                        start_position: 0,
                        length: 5
                    }
                ),
                S_OK
            );
            assert_eq!(
                set_style(
                    tl,
                    DWRITE_FONT_STYLE_ITALIC,
                    DwriteTextRange {
                        start_position: 6,
                        length: 6
                    }
                ),
                S_OK
            );
            assert_eq!(
                set_stretch(
                    tl,
                    7,
                    DwriteTextRange {
                        start_position: 2,
                        length: 4
                    }
                ),
                S_OK
            );
            assert_eq!(
                set_size(
                    tl,
                    28.0,
                    DwriteTextRange {
                        start_position: 13,
                        length: 5
                    }
                ),
                S_OK
            );
            assert_eq!(
                set_ul(
                    tl,
                    1,
                    DwriteTextRange {
                        start_position: 0,
                        length: 12
                    }
                ),
                S_OK
            );
            assert_eq!(
                set_st(
                    tl,
                    1,
                    DwriteTextRange {
                        start_position: 13,
                        length: 5
                    }
                ),
                S_OK
            );

            let mut u32_val = 0u32;
            let mut f32_val = 0.0f32;
            let mut bool_val = 0i32;
            let mut r = DwriteTextRange::default();

            assert_eq!(get_weight(tl, 0, &mut u32_val, &mut r), S_OK);
            assert_eq!(u32_val, DWRITE_FONT_WEIGHT_BOLD);
            assert_eq!(
                r,
                DwriteTextRange {
                    start_position: 0,
                    length: 5
                }
            );

            assert_eq!(get_style(tl, 6, &mut u32_val, &mut r), S_OK);
            assert_eq!(u32_val, DWRITE_FONT_STYLE_ITALIC);
            assert_eq!(
                r,
                DwriteTextRange {
                    start_position: 6,
                    length: 6
                }
            );

            assert_eq!(get_stretch(tl, 0, &mut u32_val, &mut r), S_OK);
            assert_eq!(u32_val, DWRITE_FONT_STRETCH_NORMAL);
            assert_eq!(
                r,
                DwriteTextRange {
                    start_position: 0,
                    length: 2
                }
            );
            assert_eq!(get_stretch(tl, 2, &mut u32_val, &mut r), S_OK);
            assert_eq!(u32_val, 7);
            assert_eq!(
                r,
                DwriteTextRange {
                    start_position: 2,
                    length: 4
                }
            );

            assert_eq!(get_size(tl, 0, &mut f32_val, &mut r), S_OK);
            assert!((f32_val - 16.0).abs() < 0.01);
            assert_eq!(
                r,
                DwriteTextRange {
                    start_position: 0,
                    length: 13
                }
            );
            assert_eq!(get_size(tl, 13, &mut f32_val, &mut r), S_OK);
            assert!((f32_val - 28.0).abs() < 0.01);
            assert_eq!(
                r,
                DwriteTextRange {
                    start_position: 13,
                    length: 5
                }
            );

            assert_eq!(get_ul(tl, 0, &mut bool_val, &mut r), S_OK);
            assert_eq!(bool_val, 1);
            assert_eq!(
                r,
                DwriteTextRange {
                    start_position: 0,
                    length: 12
                }
            );
            assert_eq!(get_st(tl, 13, &mut bool_val, &mut r), S_OK);
            assert_eq!(bool_val, 1);
            assert_eq!(
                r,
                DwriteTextRange {
                    start_position: 13,
                    length: 5
                }
            );

            let mut count = 0u32;
            assert_eq!(
                get_clusters(tl, ptr::null_mut(), 0, &mut count),
                E_NOT_SUFFICIENT_BUFFER
            );
            assert_eq!(count, 18);
            let mut clusters = vec![DwriteClusterMetrics::default(); count as usize];
            let mut fetched = 0u32;
            assert_eq!(
                get_clusters(tl, clusters.as_mut_ptr(), count, &mut fetched),
                S_OK
            );
            assert_eq!(fetched, 18);
            assert_ne!(clusters[5].flags & (1 << 1), 0); // whitespace
            assert_ne!(clusters[12].flags & (1 << 2), 0); // newline
            assert!(clusters[0].width > 0.0 && clusters[13].width > 0.0);

            let mut om = DwriteOverhangMetrics::default();
            assert_eq!(get_overhang(tl, &mut om), S_OK);
            assert!(
                om.left.is_finite()
                    && om.top.is_finite()
                    && om.right.is_finite()
                    && om.bottom.is_finite()
            );

            for p in [tl, tf, coll_ptr, fac] {
                assert_eq!(dw270_release(p), 0);
            }
            assert_none_tracked(&[tl, tf, coll_ptr, fac]);
        }
    }

    #[test]
    fn entry658_layout_metrics_hittest_roundtrips_trimming_and_collection() {
        let _os_ext_guard = lock_global_os_ext_for_test();
        let _tracker_guard = lock_dwrite_tracker_for_test();
        let _ = active_dwrite_object_count();

        #[cfg(target_arch = "x86_64")]
        macro_rules! abi {
            ($($tt:tt)*) => { unsafe extern "win64" $($tt)* };
        }
        #[cfg(not(target_arch = "x86_64"))]
        macro_rules! abi {
            ($($tt:tt)*) => { unsafe extern "system" $($tt)* };
        }

        let reg = parse_sfnt_font(
            Arc::new(build_synthetic_ttf("Entry658Sans", "Regular", 400, false)),
            0,
        )
        .expect("reg");
        let coll_ptr = alloc_dwrite_com(DWritePayload::FontCollection(
            FontCollectionData::from_fonts(vec![Arc::new(reg)]),
        ))
        .cast::<c_void>();

        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                hle_dwrite_create_factory(
                    DWRITE_FACTORY_TYPE_ISOLATED,
                    &IID_IDWRITE_FACTORY,
                    &mut fac,
                )
            },
            S_OK
        );

        unsafe {
            let rel: abi!(fn(*mut c_void) -> u32) = vslot(fac, 2);
            let create_tf: abi!(
                fn(
                    *mut c_void,
                    *const u16,
                    *mut c_void,
                    u32,
                    u32,
                    u32,
                    f32,
                    *const u16,
                    *mut *mut c_void,
                ) -> i32
            ) = vslot(fac, 15);
            let create_tl: abi!(
                fn(*mut c_void, *const u16, u32, *mut c_void, f32, f32, *mut *mut c_void) -> i32
            ) = vslot(fac, 18);
            let create_ellipsis: abi!(fn(*mut c_void, *mut c_void, *mut *mut c_void) -> i32) =
                vslot(fac, 20);

            // 1. FontCollection queries and fallback font family metrics.
            let get_fam_count: abi!(fn(*mut c_void) -> u32) = vslot(coll_ptr, 3);
            let get_fam: abi!(fn(*mut c_void, u32, *mut *mut c_void) -> i32) = vslot(coll_ptr, 4);
            let find_fam: abi!(fn(*mut c_void, *const u16, *mut u32, *mut i32) -> i32) =
                vslot(coll_ptr, 5);
            assert_eq!(get_fam_count(coll_ptr), 1);

            let mut idx = 99u32;
            let mut exists = 0i32;
            let q_hit = wide_z("entry658sans");
            assert_eq!(
                find_fam(coll_ptr, q_hit.as_ptr(), &mut idx, &mut exists),
                S_OK
            );
            assert_eq!(exists, 1);
            assert_eq!(idx, 0);

            let q_miss = wide_z("NoSuchFamily_658");
            assert_eq!(
                find_fam(coll_ptr, q_miss.as_ptr(), &mut idx, &mut exists),
                S_OK
            );
            assert_eq!(exists, 0);
            assert_eq!(idx, u32::MAX);
            assert_eq!(
                find_fam(coll_ptr, q_hit.as_ptr(), ptr::null_mut(), &mut exists),
                E_POINTER
            );

            let mut fam_obj: *mut c_void = ptr::null_mut();
            assert_eq!(get_fam(coll_ptr, 0, &mut fam_obj), S_OK);
            let get_font: abi!(fn(*mut c_void, u32, *mut *mut c_void) -> i32) = vslot(fam_obj, 5);
            let mut font_obj: *mut c_void = ptr::null_mut();
            assert_eq!(get_font(fam_obj, 0, &mut font_obj), S_OK);
            let get_font_metrics: abi!(fn(*mut c_void, *mut DwriteFontMetrics)) =
                vslot(font_obj, 11);
            let mut fm = DwriteFontMetrics::default();
            get_font_metrics(font_obj, &mut fm);
            assert!(fm.design_units_per_em > 0);
            assert!(fm.ascent > 0);
            assert!(fm.descent > 0);
            assert!(fm.cap_height > 0);
            assert!(fm.x_height > 0);
            assert_eq!(rel(font_obj), 0);
            assert_eq!(rel(fam_obj), 0);

            // Built-in fallback font metrics sanity.
            let fb = fallback_font();
            assert!(fb.metrics.design_units_per_em > 0);
            assert!(fb.metrics.ascent > 0);
            assert!(fb.metrics.descent > 0);

            // 2. Multi-line word wrapping metrics & cluster flags.
            // Synthetic widths at size 100.0: A=70, B=60, space=40, W=90.
            let fam_name = wide_z("Entry658Sans");
            let loc = wide_z("en-us");
            let mut tf: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_tf(
                    fac,
                    fam_name.as_ptr(),
                    coll_ptr,
                    400,
                    0,
                    5,
                    100.0,
                    loc.as_ptr(),
                    &mut tf
                ),
                S_OK
            );

            let text_str = "AB AB\nWAB";
            let txt: Vec<u16> = text_str.encode_utf16().collect();
            let mut tl: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_tl(
                    fac,
                    txt.as_ptr(),
                    txt.len() as u32,
                    tf,
                    200.0,
                    600.0,
                    &mut tl
                ),
                S_OK
            );
            let set_trim: abi!(fn(*mut c_void, *const DwriteTrimming, *mut c_void) -> i32) =
                vslot(tl, 9);
            let set_max_h: abi!(fn(*mut c_void, f32) -> i32) = vslot(tl, 29);
            let get_line_metrics: abi!(
                fn(*mut c_void, *mut DwriteLineMetrics, u32, *mut u32) -> i32
            ) = vslot(tl, 59);
            let get_metrics: abi!(fn(*mut c_void, *mut DwriteTextMetrics) -> i32) = vslot(tl, 60);
            let get_clusters: abi!(
                fn(*mut c_void, *mut DwriteClusterMetrics, u32, *mut u32) -> i32
            ) = vslot(tl, 62);
            let hit_pt: abi!(
                fn(*mut c_void, f32, f32, *mut i32, *mut i32, *mut DwriteHitTestMetrics) -> i32
            ) = vslot(tl, 64);
            let hit_pos: abi!(
                fn(*mut c_void, u32, i32, *mut f32, *mut f32, *mut DwriteHitTestMetrics) -> i32
            ) = vslot(tl, 65);
            let hit_range: abi!(
                fn(
                    *mut c_void,
                    u32,
                    u32,
                    f32,
                    f32,
                    *mut DwriteHitTestMetrics,
                    u32,
                    *mut u32,
                ) -> i32
            ) = vslot(tl, 66);

            // Expect lines: "AB " (len 3, trailing ws 1), "AB\n" (len 3, nl 1), "WA" (len 2), "B" (len 1).
            let mut tm = DwriteTextMetrics::default();
            assert_eq!(get_metrics(tl, &mut tm), S_OK);
            assert_eq!(tm.line_count, 4);

            let mut actual_lines = 0u32;
            assert_eq!(
                get_line_metrics(tl, ptr::null_mut(), 0, &mut actual_lines),
                E_NOT_SUFFICIENT_BUFFER
            );
            assert_eq!(actual_lines, 4);
            let mut lm = vec![DwriteLineMetrics::default(); 4];
            assert_eq!(
                get_line_metrics(tl, lm.as_mut_ptr(), 4, &mut actual_lines),
                S_OK
            );
            let sum_len: u32 = lm.iter().map(|l| l.length).sum();
            assert_eq!(sum_len, txt.len() as u32);
            assert_eq!(lm[0].trailing_whitespace_length, 1);
            assert_eq!(lm[1].newline_length, 1);
            assert!(lm[0].height > 0.0 && lm[0].baseline > 0.0);

            let mut actual_clusters = 0u32;
            assert_eq!(
                get_clusters(tl, ptr::null_mut(), 0, &mut actual_clusters),
                E_NOT_SUFFICIENT_BUFFER
            );
            assert_eq!(actual_clusters, txt.len() as u32);
            let mut cm = vec![DwriteClusterMetrics::default(); actual_clusters as usize];
            assert_eq!(
                get_clusters(tl, cm.as_mut_ptr(), actual_clusters, &mut actual_clusters),
                S_OK
            );
            assert_ne!(cm[2].flags & 0x03, 0); // space: canWrapAfter | isWhitespace
            assert_ne!(cm[5].flags & 0x04, 0); // '\n': isNewline

            // 3. HitTestTextPosition <-> HitTestPoint round-trips across all visible chars.
            for pos in [0u32, 1, 3, 4, 6, 7, 8] {
                for trailing in [0i32, 1] {
                    let mut x = -1.0f32;
                    let mut y = -1.0f32;
                    let mut hm = DwriteHitTestMetrics::default();
                    assert_eq!(hit_pos(tl, pos, trailing, &mut x, &mut y, &mut hm), S_OK);
                    assert_eq!(hm.text_position, pos);
                    let probe_x = if trailing == 0 {
                        x + hm.width * 0.25
                    } else {
                        x - hm.width * 0.25
                    };
                    let probe_y = y + hm.height * 0.5;
                    let mut got_trailing = -1i32;
                    let mut got_inside = -1i32;
                    let mut hpm = DwriteHitTestMetrics::default();
                    assert_eq!(
                        hit_pt(
                            tl,
                            probe_x,
                            probe_y,
                            &mut got_trailing,
                            &mut got_inside,
                            &mut hpm
                        ),
                        S_OK
                    );
                    assert_eq!(got_inside, 1);
                    assert_eq!(hpm.text_position, pos);
                    assert_eq!(got_trailing, trailing);
                }
            }

            // Out-of-bounds clamping & non-finite guard.
            let mut clamp_x = -1.0f32;
            let mut clamp_y = -1.0f32;
            let mut clamp_m = DwriteHitTestMetrics::default();
            assert_eq!(
                hit_pos(tl, 9999, 0, &mut clamp_x, &mut clamp_y, &mut clamp_m),
                S_OK
            );
            assert_eq!(clamp_m.text_position, txt.len() as u32);
            let mut dummy_t = 0i32;
            let mut dummy_i = 0i32;
            assert_eq!(
                hit_pt(tl, f32::NAN, 0.0, &mut dummy_t, &mut dummy_i, &mut clamp_m),
                E_INVALIDARG
            );
            let mut range_cnt = 0u32;
            assert_eq!(
                hit_range(
                    tl,
                    0,
                    2,
                    f32::INFINITY,
                    0.0,
                    ptr::null_mut(),
                    0,
                    &mut range_cnt
                ),
                E_INVALIDARG
            );

            // HitTestTextRange multi-line + buffer probe.
            assert_eq!(
                hit_range(tl, 1, 7, 10.0, 20.0, ptr::null_mut(), 0, &mut range_cnt),
                E_NOT_SUFFICIENT_BUFFER
            );
            assert_eq!(range_cnt, 3);
            let mut rboxes = vec![DwriteHitTestMetrics::default(); 3];
            assert_eq!(
                hit_range(tl, 1, 7, 10.0, 20.0, rboxes.as_mut_ptr(), 3, &mut range_cnt),
                S_OK
            );
            assert_eq!(range_cnt, 3);
            assert!(rboxes[0].top >= 20.0 && rboxes[1].top > rboxes[0].top);
            assert!(rboxes[2].top > rboxes[1].top);

            // 4. Vertical trimming + HitTestTextPosition writes initialized trimmed metrics.
            let mut ellipsis: *mut c_void = ptr::null_mut();
            assert_eq!(create_ellipsis(fac, tf, &mut ellipsis), S_OK);
            let trim = DwriteTrimming {
                granularity: DWRITE_TRIMMING_GRANULARITY_CHARACTER,
                delimiter: 0,
                delimiter_count: 0,
            };
            assert_eq!(set_trim(tl, &trim, ellipsis), S_OK);
            assert_eq!(set_max_h(tl, lm[0].height * 1.1), S_OK);
            let mut trimmed_x = -999.0f32;
            let mut trimmed_y = -999.0f32;
            let mut trimmed_hm = DwriteHitTestMetrics {
                is_trimmed: -1,
                ..DwriteHitTestMetrics::default()
            };
            assert_eq!(
                hit_pos(tl, 8, 0, &mut trimmed_x, &mut trimmed_y, &mut trimmed_hm),
                S_OK
            );
            assert!(trimmed_x >= 0.0 && trimmed_y >= 0.0);
            assert_eq!(trimmed_hm.is_trimmed, 1);

            // 5. Horizontal trimming: hitting visible prefix reports is_trimmed = 0, past ellipsis = 1.
            let h_txt: Vec<u16> = "AAAAAAA".encode_utf16().collect();
            let mut tl_h: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_tl(
                    fac,
                    h_txt.as_ptr(),
                    h_txt.len() as u32,
                    tf,
                    220.0,
                    200.0,
                    &mut tl_h
                ),
                S_OK
            );
            let set_wrap: abi!(fn(*mut c_void, u32) -> i32) = vslot(tl_h, 5);
            assert_eq!(set_wrap(tl_h, DWRITE_WORD_WRAPPING_NO_WRAP), S_OK);
            assert_eq!(set_trim(tl_h, &trim, ellipsis), S_OK);
            let mut h_lm = [DwriteLineMetrics::default(); 2];
            let mut h_lc = 0u32;
            assert_eq!(
                get_line_metrics(tl_h, h_lm.as_mut_ptr(), 2, &mut h_lc),
                S_OK
            );
            assert_eq!(h_lc, 1);
            assert_eq!(h_lm[0].is_trimmed, 1);
            let mut h_tr = -1i32;
            let mut h_in = -1i32;
            let mut h_hm = DwriteHitTestMetrics::default();
            assert_eq!(
                hit_pt(tl_h, 10.0, 20.0, &mut h_tr, &mut h_in, &mut h_hm),
                S_OK
            );
            assert_eq!(h_hm.text_position, 0);
            assert_eq!(h_hm.is_trimmed, 0);
            assert_eq!(
                hit_pt(tl_h, 215.0, 20.0, &mut h_tr, &mut h_in, &mut h_hm),
                S_OK
            );
            assert_eq!(h_hm.is_trimmed, 1);

            for p in [tl_h, tl, ellipsis, tf, coll_ptr, fac] {
                assert_eq!(rel(p), 0);
            }
            assert_none_tracked(&[tl_h, tl, ellipsis, tf, coll_ptr, fac]);
        }
    }

    struct SplitMix64(u64);
    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn next_u32(&mut self) -> u32 {
            self.next_u64() as u32
        }
    }

    #[test]
    fn hardening_dwrite_refcount_saturation_and_stale_release() {
        let fac = alloc_dwrite_com(DWritePayload::Factory).cast::<c_void>();
        assert!(!fac.is_null());
        unsafe {
            let obj = &*fac.cast::<DWriteComObject>();
            obj.ref_count.store(u32::MAX - 1, Ordering::Relaxed);
            assert_eq!(dw_add_ref_impl(fac), u32::MAX);
            assert_eq!(dw_add_ref_impl(fac), u32::MAX);
            let mut out: *mut c_void = ptr::null_mut();
            assert_eq!(
                dw_query_interface_impl(fac, &IID_IDWRITE_FACTORY, &mut out),
                S_OK
            );
            assert_eq!(out, fac);
            assert_eq!(obj.ref_count.load(Ordering::Relaxed), u32::MAX);

            obj.ref_count.store(1, Ordering::Relaxed);
            assert_eq!(dw_release_impl(fac), 0);
            assert_eq!(dw_release_impl(ptr::null_mut()), 0);
            assert_eq!(
                dw_release_impl(0xFFFF_8000_0000_0000usize as *mut c_void),
                0
            );
            assert_eq!(dw_release_impl((fac as usize + 1) as *mut c_void), 0);
        }
    }

    #[test]
    fn hardening_dwrite_bounds_nan_utf16_and_non_canonical_ptrs() {
        let fac = alloc_dwrite_com(DWritePayload::Factory).cast::<c_void>();
        assert!(!fac.is_null());
        let non_canon = 0xFFFF_8000_0000_1000usize as *const c_void;
        let family: Vec<u16> = "Segoe UI\0".encode_utf16().collect();
        unsafe {
            let mut out: *mut c_void = ptr::null_mut();
            // Reject NaN, Inf, zero, negative, and oversized font sizes.
            for bad_sz in [
                0.0f32,
                -12.0,
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                MAX_DWRITE_FONT_SIZE + 1.0,
            ] {
                assert_eq!(
                    dw_factory_create_text_format_impl(
                        fac,
                        family.as_ptr(),
                        ptr::null_mut(),
                        400,
                        0,
                        5,
                        bad_sz,
                        ptr::null(),
                        &mut out,
                    ),
                    E_INVALIDARG
                );
            }
            // Reject non-canonical family name pointer.
            assert_eq!(
                dw_factory_create_text_format_impl(
                    fac,
                    non_canon.cast(),
                    ptr::null_mut(),
                    400,
                    0,
                    5,
                    14.0,
                    ptr::null(),
                    &mut out,
                ),
                E_INVALIDARG
            );
            // Valid format for layout edge tests.
            let mut tf: *mut c_void = ptr::null_mut();
            assert_eq!(
                dw_factory_create_text_format_impl(
                    fac,
                    family.as_ptr(),
                    ptr::null_mut(),
                    400,
                    0,
                    5,
                    14.0,
                    ptr::null(),
                    &mut tf,
                ),
                S_OK
            );
            // Reject NaN / -Inf layout dims, huge UTF-16 length, and non-canonical string pointer.
            assert_eq!(
                dw_factory_create_text_layout_impl(
                    fac,
                    ptr::null(),
                    0,
                    tf,
                    f32::NAN,
                    100.0,
                    &mut out
                ),
                E_INVALIDARG
            );
            assert_eq!(
                dw_factory_create_text_layout_impl(
                    fac,
                    ptr::null(),
                    0,
                    tf,
                    100.0,
                    f32::NEG_INFINITY,
                    &mut out
                ),
                E_INVALIDARG
            );
            assert_eq!(
                dw_factory_create_text_layout_impl(
                    fac,
                    non_canon.cast(),
                    (DWRITE_MAX_TEXT_UNITS + 1) as u32,
                    tf,
                    100.0,
                    100.0,
                    &mut out
                ),
                E_OUTOFMEMORY
            );
            assert_eq!(
                dw_factory_create_text_layout_impl(
                    fac,
                    non_canon.cast(),
                    4,
                    tf,
                    100.0,
                    100.0,
                    &mut out
                ),
                E_INVALIDARG
            );
            // Create empty layout and verify hit-test guards + setters.
            let mut tl: *mut c_void = ptr::null_mut();
            assert_eq!(
                dw_factory_create_text_layout_impl(fac, ptr::null(), 0, tf, 100.0, 50.0, &mut tl),
                S_OK
            );
            assert_eq!(dw_tl_set_max_width_impl(tl, f32::NAN), E_INVALIDARG);
            assert_eq!(
                dw_tl_set_max_width_impl(tl, f32::NEG_INFINITY),
                E_INVALIDARG
            );
            assert_eq!(dw_tl_set_max_height_impl(tl, f32::NAN), E_INVALIDARG);
            assert_eq!(
                dw_tl_set_size_impl(
                    tl,
                    MAX_DWRITE_FONT_SIZE + 1.0,
                    DwriteTextRange {
                        start_position: 0,
                        length: 1
                    }
                ),
                E_INVALIDARG
            );
            let mut tr = 0i32;
            let mut inside = 0i32;
            let mut hm = DwriteHitTestMetrics::default();
            assert_eq!(
                dw_tl_hit_test_point_impl(tl, f32::NAN, 0.0, &mut tr, &mut inside, &mut hm),
                E_INVALIDARG
            );
            assert_eq!(
                dw_tl_hit_test_point_impl(tl, 0.0, f32::INFINITY, &mut tr, &mut inside, &mut hm),
                E_INVALIDARG
            );
            assert_eq!(
                dw_tl_hit_test_point_impl(tl, 0.0, 0.0, &mut tr, &mut inside, &mut hm),
                S_OK
            );
            let mut actual_cnt = 0u32;
            assert_eq!(
                dw_tl_hit_test_text_range_impl(
                    tl,
                    0,
                    10,
                    f32::NAN,
                    0.0,
                    ptr::null_mut(),
                    0,
                    &mut actual_cnt
                ),
                E_INVALIDARG
            );
            // write_wide_str_buf rejects non-canonical destination.
            assert_eq!(
                write_wide_str_buf("hi", 0xFFFF_8000_0000_1000usize as *mut u16, 10),
                E_POINTER
            );
            assert_eq!(dw_release_impl(tl), 0);
            assert_eq!(dw_release_impl(tf), 0);
            assert_eq!(dw_release_impl(fac), 0);
        }
    }

    #[test]
    fn fuzz_1000_dwrite_com_sequences() {
        let fac = alloc_dwrite_com(DWritePayload::Factory).cast::<c_void>();
        assert!(!fac.is_null());
        let family: Vec<u16> = "Segoe UI\0".encode_utf16().collect();
        let sample_u16: Vec<u16> = "Hello world\nLine 2\u{2026}".encode_utf16().collect();
        let mut rng = SplitMix64(0xD717_E723_0000_0723);
        let mut layouts: Vec<*mut c_void> = Vec::new();
        let mut formats: Vec<*mut c_void> = Vec::new();
        unsafe {
            let mut tf0: *mut c_void = ptr::null_mut();
            assert_eq!(
                dw_factory_create_text_format_impl(
                    fac,
                    family.as_ptr(),
                    ptr::null_mut(),
                    400,
                    0,
                    5,
                    14.0,
                    ptr::null(),
                    &mut tf0,
                ),
                S_OK
            );
            formats.push(tf0);

            for _case in 0..1000 {
                let op = rng.next_u32() % 9;
                let mut out: *mut c_void = ptr::null_mut();
                let weird_f32 = |r: &mut SplitMix64| -> f32 {
                    match r.next_u32() % 8 {
                        0 => f32::NAN,
                        1 => f32::INFINITY,
                        2 => f32::NEG_INFINITY,
                        3 => -10.0,
                        4 => 0.0,
                        5 => MAX_DWRITE_FONT_SIZE * 2.0,
                        _ => (r.next_u32() % 500) as f32,
                    }
                };
                match op {
                    0 => {
                        let sz = weird_f32(&mut rng);
                        if dw_factory_create_text_format_impl(
                            fac,
                            family.as_ptr(),
                            ptr::null_mut(),
                            rng.next_u32() % 1000,
                            rng.next_u32() % 4,
                            rng.next_u32() % 10,
                            sz,
                            ptr::null(),
                            &mut out,
                        ) == S_OK
                            && !out.is_null()
                        {
                            formats.push(out);
                        }
                    }
                    1 => {
                        let tf = formats[rng.next_u32() as usize % formats.len()];
                        let len = match rng.next_u32() % 6 {
                            0 => 0,
                            1 => u32::MAX,
                            2 => (DWRITE_MAX_TEXT_UNITS + 1) as u32,
                            _ => (rng.next_u32() as usize % (sample_u16.len() + 1)) as u32,
                        };
                        let s_ptr = if len as usize <= sample_u16.len() {
                            sample_u16.as_ptr()
                        } else {
                            0xFFFF_8000_0000_0000usize as *const u16
                        };
                        if dw_factory_create_text_layout_impl(
                            fac,
                            s_ptr,
                            len,
                            tf,
                            weird_f32(&mut rng),
                            weird_f32(&mut rng),
                            &mut out,
                        ) == S_OK
                            && !out.is_null()
                        {
                            layouts.push(out);
                        }
                    }
                    2 => {
                        if !layouts.is_empty() {
                            let tl = layouts[rng.next_u32() as usize % layouts.len()];
                            let _ = dw_tl_set_max_width_impl(tl, weird_f32(&mut rng));
                            let _ = dw_tl_set_max_height_impl(tl, weird_f32(&mut rng));
                            let _ = dw_tl_set_size_impl(
                                tl,
                                weird_f32(&mut rng),
                                DwriteTextRange {
                                    start_position: rng.next_u32(),
                                    length: rng.next_u32(),
                                },
                            );
                        }
                    }
                    3 => {
                        if !layouts.is_empty() {
                            let tl = layouts[rng.next_u32() as usize % layouts.len()];
                            let mut tr = 0i32;
                            let mut inside = 0i32;
                            let mut hm = DwriteHitTestMetrics::default();
                            let _ = dw_tl_hit_test_point_impl(
                                tl,
                                weird_f32(&mut rng),
                                weird_f32(&mut rng),
                                &mut tr,
                                &mut inside,
                                &mut hm,
                            );
                        }
                    }
                    4 => {
                        if !layouts.is_empty() {
                            let tl = layouts[rng.next_u32() as usize % layouts.len()];
                            let mut px = 0.0f32;
                            let mut py = 0.0f32;
                            let mut hm = DwriteHitTestMetrics::default();
                            let _ = dw_tl_hit_test_text_pos_impl(
                                tl,
                                rng.next_u32(),
                                (rng.next_u32() % 2) as i32,
                                &mut px,
                                &mut py,
                                &mut hm,
                            );
                        }
                    }
                    5 => {
                        if !layouts.is_empty() {
                            let tl = layouts[rng.next_u32() as usize % layouts.len()];
                            let mut actual = 0u32;
                            let mut buf = [DwriteHitTestMetrics::default(); 8];
                            let _ = dw_tl_hit_test_text_range_impl(
                                tl,
                                rng.next_u32(),
                                rng.next_u32(),
                                weird_f32(&mut rng),
                                weird_f32(&mut rng),
                                buf.as_mut_ptr(),
                                8,
                                &mut actual,
                            );
                        }
                    }
                    6 => {
                        if !layouts.is_empty() {
                            let tl = layouts[rng.next_u32() as usize % layouts.len()];
                            let mut actual = 0u32;
                            let mut lines = [DwriteLineMetrics::default(); 8];
                            let _ =
                                dw_tl_get_line_metrics_impl(tl, lines.as_mut_ptr(), 8, &mut actual);
                            let mut tm = DwriteTextMetrics::default();
                            let _ = dw_tl_get_metrics_impl(tl, &mut tm);
                        }
                    }
                    7 => {
                        let _ = dw_tf_set_tab_stop_impl(
                            formats[rng.next_u32() as usize % formats.len()],
                            weird_f32(&mut rng),
                        );
                        let _ = dw_tf_set_line_spacing_impl(
                            formats[rng.next_u32() as usize % formats.len()],
                            rng.next_u32() % 4,
                            weird_f32(&mut rng),
                            weird_f32(&mut rng),
                        );
                    }
                    _ => {
                        if layouts.len() > 16 {
                            let p = layouts.swap_remove(rng.next_u32() as usize % layouts.len());
                            assert_eq!(dw_release_impl(p), 0);
                        } else if formats.len() > 8 {
                            let idx = 1 + (rng.next_u32() as usize % (formats.len() - 1));
                            let p = formats.swap_remove(idx);
                            assert_eq!(dw_release_impl(p), 0);
                        }
                    }
                }
            }
            for p in layouts {
                assert_eq!(dw_release_impl(p), 0);
            }
            for p in formats {
                assert_eq!(dw_release_impl(p), 0);
            }
            assert_eq!(dw_release_impl(fac), 0);
        }
    }
}
