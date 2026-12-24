//! From-scratch pure-Rust PE64 resource payload decoders for Win32 classic UI resources:
//! - `RT_DIALOG` (type 5): standard `DLGTEMPLATE`/`DLGITEMTEMPLATE` and extended
//!   `DLGTEMPLATEEX`/`DLGITEMTEMPLATEEX` (with strict DWORD alignment).
//! - `RT_STRING` (type 6): 16-entry string table blocks mapping string ID -> `(block, index)`.
//! - `RT_VERSION` (type 16): full `VS_VERSIONINFO` decoder (`VS_FIXEDFILEINFO`, `StringFileInfo`,
//!   and `VarFileInfo` translation pairs).
//! - `RT_ICON` (type 3) and `RT_GROUP_ICON` (type 14): `GRPICONDIR` header parser and PNG vs DIB
//!   image descriptor inspection.
//! - `RT_MENU` (type 4): standard `MENUITEMTEMPLATE` and extended `MENUEX_TEMPLATE_ITEM` tree
//!   parser using iterative explicit stacks.
//!
//! Written strictly from the public Microsoft Win32 resource format specifications using safe
//! Rust `std` only (`#![forbid(unsafe_code)]`, checked arithmetic, bounded loops, panic-free on
//! adversarial inputs).
// Spec: https://learn.microsoft.com/en-us/windows/win32/dlgbox/dialog-box-template-structures
// Spec: https://learn.microsoft.com/en-us/windows/win32/menurc/stringtable-resource
// Spec: https://learn.microsoft.com/en-us/windows/win32/menurc/versioninfo-resource
// Spec: https://learn.microsoft.com/en-us/windows/win32/menurc/menu-resource
// Spec: https://devblogs.microsoft.com/oldnewthing/20120720-00/?p=7083

#![forbid(unsafe_code)]

use crate::resources::{
    find_resource_data, find_resource_data_in_pe, list_resources_of_type,
    list_resources_of_type_in_pe, parse_vs_fixed_file_info, DpiAwareness, VsFixedFileInfo,
    LANG_NEUTRAL, MAX_MANIFEST_BYTES, MAX_MANIFEST_XML_DEPTH, MAX_MANIFEST_XML_TAGS, RT_MANIFEST,
    RT_STRING, RT_VERSION, VS_FIXEDFILEINFO_SIZE,
};
use crate::Pe64Image;
use al_core::AlError;
use std::fmt;

// ---------------------------------------------------------------------------
// Shared limits & constants
// ---------------------------------------------------------------------------

/// `DS_SETFONT` dialog style bit indicating font metadata follows the template title.
pub const DS_SETFONT: u32 = 0x0000_0040;
/// `DS_FIXEDSYS` dialog style bit.
pub const DS_FIXEDSYS: u32 = 0x0000_0008;
/// `DS_SHELLFONT` dialog style bit (`DS_SETFONT | DS_FIXEDSYS`).
pub const DS_SHELLFONT: u32 = DS_SETFONT | DS_FIXEDSYS;

/// Standard dialog control class ordinals (`0xFFFF` prefix in `sz_Or_Ord`).
pub const DLG_CTRL_BUTTON: u16 = 0x0080;
pub const DLG_CTRL_EDIT: u16 = 0x0081;
pub const DLG_CTRL_STATIC: u16 = 0x0082;
pub const DLG_CTRL_LISTBOX: u16 = 0x0083;
pub const DLG_CTRL_SCROLLBAR: u16 = 0x0084;
pub const DLG_CTRL_COMBOBOX: u16 = 0x0085;

/// Signature word (`0xFFFF`) stored at offset 2 of an extended `DLGTEMPLATEEX` header.
pub const DLGTEMPLATEEX_SIGNATURE: u16 = 0xFFFF;
/// Standard `dlgVer` value (`1`) for `DLGTEMPLATEEX`.
pub const DLGTEMPLATEEX_VERSION: u16 = 1;

/// Safety cap on child controls accepted from a single `RT_DIALOG` template.
pub const MAX_DIALOG_ITEMS: usize = 4096;
/// Safety cap on UTF-16 code units in any single `RT_DIALOG` string field.
pub const MAX_DIALOG_STRING_UNITS: usize = 4096;

/// Number of string slots stored inside a single `RT_STRING` resource block.
pub const STRING_TABLE_BLOCK_SIZE: usize = 16;

/// Safety cap on total nodes processed inside a single `RT_VERSION` tree.
pub const MAX_VERSION_NODES: usize = 1024;
/// Safety cap on UTF-16 code units in any single `RT_VERSION` key or string value.
pub const MAX_VERSION_STRING_UNITS: usize = 4096;

/// PNG 8-byte file signature.
pub const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
/// Minimum byte size of a Windows `BITMAPINFOHEADER`.
pub const BITMAPINFOHEADER_SIZE: usize = 40;
/// `GRPICONDIR.idType` value for icon groups.
pub const ICON_TYPE_ICON: u16 = 1;
/// `GRPICONDIR.idType` value for cursor groups.
pub const ICON_TYPE_CURSOR: u16 = 2;
/// Safety cap on entries accepted from a single `RT_GROUP_ICON` resource.
pub const MAX_GROUP_ICON_ENTRIES: usize = 256;

/// Standard `MENUITEMTEMPLATE` option bit indicating a popup submenu (no command ID).
pub const MF_POPUP: u16 = 0x0010;
/// Standard `MENUITEMTEMPLATE` option bit marking the last item in a menu or submenu.
pub const MF_END: u16 = 0x0080;
/// Standard `MENUITEMTEMPLATE` / `MFT_SEPARATOR` bit marking a horizontal separator.
pub const MF_SEPARATOR: u16 = 0x0800;
/// Extended `MENUEX_TEMPLATE_ITEM.dwType` bit marking a horizontal separator.
pub const MFT_SEPARATOR: u32 = 0x0000_0800;
/// Extended `MENUEX_TEMPLATE_ITEM.bResInfo` bit indicating a popup submenu.
pub const MENUEX_RESINFO_POPUP: u16 = 0x0001;
/// Extended `MENUEX_TEMPLATE_ITEM.bResInfo` bit marking the last item in a menu or submenu.
pub const MENUEX_RESINFO_END: u16 = 0x0080;
/// Safety cap on nested submenu depth in `RT_MENU`.
pub const MAX_MENU_DEPTH: usize = 32;
/// Safety cap on total menu items parsed from a single `RT_MENU`.
pub const MAX_MENU_ITEMS: usize = 4096;
/// Safety cap on UTF-16 code units in any single menu item label.
pub const MAX_MENU_STRING_UNITS: usize = 4096;

/// Maximum number of `<supportedOS>` GUIDs retained from a decoded `RT_MANIFEST`.
pub const MAX_MANIFEST_SUPPORTED_OS: usize = 64;

/// Byte size of `BITMAPV4HEADER` (108 bytes).
pub const BITMAPV4HEADER_SIZE: usize = 108;
/// Byte size of `BITMAPV5HEADER` (124 bytes).
pub const BITMAPV5HEADER_SIZE: usize = 124;
/// Uncompressed RGB DIB encoding (`BI_RGB`).
pub const BI_RGB: u32 = 0;
/// Bitfield-masked RGB(A) DIB encoding (`BI_BITFIELDS`).
pub const BI_BITFIELDS: u32 = 3;
/// Safety cap on decoded DIB width in pixels.
pub const MAX_BITMAP_WIDTH: u32 = 16_384;
/// Safety cap on decoded DIB height in pixels.
pub const MAX_BITMAP_HEIGHT: u32 = 16_384;
/// Safety cap on total decoded DIB pixel count (`16M` pixels = 64 MiB RGBA8 max).
pub const MAX_BITMAP_PIXELS: usize = 16 * 1024 * 1024;

/// Byte size of a padded Win32 `ACCELTABLEENTRY` record in `RT_ACCELERATOR` (8 bytes).
pub const ACCELTABLEENTRY_SIZE: usize = 8;
/// `RT_ACCELERATOR` flag: `wAnsi` holds a virtual-key code rather than a character code.
pub const FVIRTKEY: u16 = 0x0001;
/// `RT_ACCELERATOR` flag: do not highlight the top-level menu item on match.
pub const FNOINVERT: u16 = 0x0002;
/// `RT_ACCELERATOR` flag: Shift modifier required.
pub const FSHIFT: u16 = 0x0004;
/// `RT_ACCELERATOR` flag: Ctrl modifier required.
pub const FCONTROL: u16 = 0x0008;
/// `RT_ACCELERATOR` flag: Alt modifier required.
pub const FALT: u16 = 0x0010;
/// `RT_ACCELERATOR` flag: final entry in the accelerator table.
pub const FEND: u16 = 0x0080;
/// Safety cap on the number of entries decoded from an `RT_ACCELERATOR` table.
pub const MAX_ACCELERATOR_ENTRIES: usize = 4096;

// ---------------------------------------------------------------------------
// RT_DIALOG (type 5): DLGTEMPLATE / DLGTEMPLATEEX
// ---------------------------------------------------------------------------

/// Variable-length `sz_Or_Ord` field used in Win32 dialog templates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DialogOrOrd {
    /// Leading `0x0000`: absent / empty.
    None,
    /// Leading `0xFFFF` followed by a 16-bit resource or standard control ordinal.
    Ordinal(u16),
    /// NUL-terminated UTF-16LE string name or text.
    Name(String),
}

impl DialogOrOrd {
    /// Returns the built-in Win32 class name for standard control ordinals (`0x0080..=0x0085`).
    #[must_use]
    pub const fn standard_control_class(&self) -> Option<&'static str> {
        match self {
            Self::Ordinal(DLG_CTRL_BUTTON) => Some("Button"),
            Self::Ordinal(DLG_CTRL_EDIT) => Some("Edit"),
            Self::Ordinal(DLG_CTRL_STATIC) => Some("Static"),
            Self::Ordinal(DLG_CTRL_LISTBOX) => Some("ListBox"),
            Self::Ordinal(DLG_CTRL_SCROLLBAR) => Some("ScrollBar"),
            Self::Ordinal(DLG_CTRL_COMBOBOX) => Some("ComboBox"),
            _ => None,
        }
    }
}

/// Optional font specification present when `style & DS_SETFONT != 0`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DialogFont {
    pub point_size: u16,
    /// Present in `DLGTEMPLATEEX` (always `None` for standard `DLGTEMPLATE`).
    pub weight: Option<u16>,
    /// Present in `DLGTEMPLATEEX` (always `None` for standard `DLGTEMPLATE`).
    pub italic: Option<bool>,
    /// Present in `DLGTEMPLATEEX` (always `None` for standard `DLGTEMPLATE`).
    pub charset: Option<u8>,
    pub typeface: String,
}

/// Parsed child control entry (`DLGITEMTEMPLATE` or `DLGITEMTEMPLATEEX`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DialogItemTemplate {
    /// Context help ID (`DLGITEMTEMPLATEEX` only; `0` for standard templates).
    pub help_id: u32,
    pub style: u32,
    pub ex_style: u32,
    pub x: i16,
    pub y: i16,
    pub cx: i16,
    pub cy: i16,
    /// Control ID (`u16` widened to `u32` for standard templates, full `u32` for extended).
    pub id: u32,
    pub window_class: DialogOrOrd,
    pub title: DialogOrOrd,
    /// Raw creation data bytes following the 16-bit length field.
    pub creation_data: Vec<u8>,
}

/// Parsed `RT_DIALOG` resource (`DLGTEMPLATE` or `DLGTEMPLATEEX`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DialogTemplate {
    /// `true` when decoded from `DLGTEMPLATEEX` (`signature == 0xFFFF`).
    pub is_extended: bool,
    /// Template version (`1` for `DLGTEMPLATEEX`, `0` for standard `DLGTEMPLATE`).
    pub dlg_ver: u16,
    /// Context help ID (`DLGTEMPLATEEX` only; `0` for standard templates).
    pub help_id: u32,
    pub style: u32,
    pub ex_style: u32,
    pub x: i16,
    pub y: i16,
    pub cx: i16,
    pub cy: i16,
    pub menu: DialogOrOrd,
    pub window_class: DialogOrOrd,
    pub title: String,
    pub font: Option<DialogFont>,
    pub items: Vec<DialogItemTemplate>,
}

/// Parses an `RT_DIALOG` (`5`) resource payload supporting both standard `DLGTEMPLATE`
/// and extended `DLGTEMPLATEEX` (`signature == 0xFFFF`).
///
/// Each child `DLGITEMTEMPLATE` / `DLGITEMTEMPLATEEX` is aligned to a 4-byte (`DWORD`)
/// boundary relative to the start of `data` per the Win32 specification.
pub fn parse_dialog_template(data: &[u8]) -> Result<DialogTemplate, AlError> {
    if data.len() < 18 {
        return Err(AlError::parse(
            "pe64::dialog",
            format!(
                "RT_DIALOG buffer length {} smaller than minimum 18-byte DLGTEMPLATE header",
                data.len()
            ),
        ));
    }

    let is_extended = read_u16_le(data, 2)? == DLGTEMPLATEEX_SIGNATURE;
    if is_extended {
        parse_dialog_template_ex(data)
    } else {
        parse_dialog_template_std(data)
    }
}

fn parse_dialog_template_std(data: &[u8]) -> Result<DialogTemplate, AlError> {
    let style = read_u32_le(data, 0)?;
    let ex_style = read_u32_le(data, 4)?;
    let item_count = read_u16_le(data, 8)? as usize;
    let x = read_i16_le(data, 10)?;
    let y = read_i16_le(data, 12)?;
    let cx = read_i16_le(data, 14)?;
    let cy = read_i16_le(data, 16)?;

    if item_count > MAX_DIALOG_ITEMS {
        return Err(AlError::parse(
            "pe64::dialog",
            format!("DLGTEMPLATE item count {item_count} exceeds cap ({MAX_DIALOG_ITEMS})"),
        ));
    }

    let mut cursor = 18usize;
    let menu = read_dialog_or_ord(data, &mut cursor, "pe64::dialog", MAX_DIALOG_STRING_UNITS)?;
    let window_class =
        read_dialog_or_ord(data, &mut cursor, "pe64::dialog", MAX_DIALOG_STRING_UNITS)?;
    let title = read_utf16_nul_str(data, &mut cursor, "pe64::dialog", MAX_DIALOG_STRING_UNITS)?;

    let font = if (style & DS_SETFONT) != 0 {
        let point_size = read_u16_advance(data, &mut cursor, "pe64::dialog")?;
        let typeface =
            read_utf16_nul_str(data, &mut cursor, "pe64::dialog", MAX_DIALOG_STRING_UNITS)?;
        Some(DialogFont {
            point_size,
            weight: None,
            italic: None,
            charset: None,
            typeface,
        })
    } else {
        None
    };

    let mut items = Vec::with_capacity(item_count.min(64));
    for idx in 0..item_count {
        cursor = align4_checked(cursor, "pe64::dialog")?;
        if cursor.checked_add(18).map_or(true, |end| end > data.len()) {
            return Err(AlError::parse(
                "pe64::dialog",
                format!("truncated DLGITEMTEMPLATE #{idx} at offset 0x{cursor:x}"),
            ));
        }
        let item_style = read_u32_le(data, cursor)?;
        let item_ex_style = read_u32_le(data, cursor + 4)?;
        let item_x = read_i16_le(data, cursor + 8)?;
        let item_y = read_i16_le(data, cursor + 10)?;
        let item_cx = read_i16_le(data, cursor + 12)?;
        let item_cy = read_i16_le(data, cursor + 14)?;
        let item_id = u32::from(read_u16_le(data, cursor + 16)?);
        cursor += 18;

        let item_class =
            read_dialog_or_ord(data, &mut cursor, "pe64::dialog", MAX_DIALOG_STRING_UNITS)?;
        let item_title =
            read_dialog_or_ord(data, &mut cursor, "pe64::dialog", MAX_DIALOG_STRING_UNITS)?;
        let creation_len = read_u16_advance(data, &mut cursor, "pe64::dialog")? as usize;
        let creation_data = read_bytes_slice(data, &mut cursor, creation_len, "pe64::dialog")?;

        items.push(DialogItemTemplate {
            help_id: 0,
            style: item_style,
            ex_style: item_ex_style,
            x: item_x,
            y: item_y,
            cx: item_cx,
            cy: item_cy,
            id: item_id,
            window_class: item_class,
            title: item_title,
            creation_data,
        });
    }

    Ok(DialogTemplate {
        is_extended: false,
        dlg_ver: 0,
        help_id: 0,
        style,
        ex_style,
        x,
        y,
        cx,
        cy,
        menu,
        window_class,
        title,
        font,
        items,
    })
}

fn parse_dialog_template_ex(data: &[u8]) -> Result<DialogTemplate, AlError> {
    if data.len() < 26 {
        return Err(AlError::parse(
            "pe64::dialog",
            format!(
                "RT_DIALOG buffer length {} smaller than 26-byte DLGTEMPLATEEX header",
                data.len()
            ),
        ));
    }

    let dlg_ver = read_u16_le(data, 0)?;
    if dlg_ver != DLGTEMPLATEEX_VERSION {
        return Err(AlError::parse(
            "pe64::dialog",
            format!(
                "unsupported DLGTEMPLATEEX dlgVer {dlg_ver} (expected {DLGTEMPLATEEX_VERSION})"
            ),
        ));
    }
    let help_id = read_u32_le(data, 4)?;
    let ex_style = read_u32_le(data, 8)?;
    let style = read_u32_le(data, 12)?;
    let item_count = read_u16_le(data, 16)? as usize;
    let x = read_i16_le(data, 18)?;
    let y = read_i16_le(data, 20)?;
    let cx = read_i16_le(data, 22)?;
    let cy = read_i16_le(data, 24)?;

    if item_count > MAX_DIALOG_ITEMS {
        return Err(AlError::parse(
            "pe64::dialog",
            format!("DLGTEMPLATEEX item count {item_count} exceeds cap ({MAX_DIALOG_ITEMS})"),
        ));
    }

    let mut cursor = 26usize;
    let menu = read_dialog_or_ord(data, &mut cursor, "pe64::dialog", MAX_DIALOG_STRING_UNITS)?;
    let window_class =
        read_dialog_or_ord(data, &mut cursor, "pe64::dialog", MAX_DIALOG_STRING_UNITS)?;
    let title = read_utf16_nul_str(data, &mut cursor, "pe64::dialog", MAX_DIALOG_STRING_UNITS)?;

    let font = if (style & DS_SETFONT) != 0 {
        let point_size = read_u16_advance(data, &mut cursor, "pe64::dialog")?;
        let weight = read_u16_advance(data, &mut cursor, "pe64::dialog")?;
        let italic_byte = read_u8_advance(data, &mut cursor, "pe64::dialog")?;
        let charset = read_u8_advance(data, &mut cursor, "pe64::dialog")?;
        let typeface =
            read_utf16_nul_str(data, &mut cursor, "pe64::dialog", MAX_DIALOG_STRING_UNITS)?;
        Some(DialogFont {
            point_size,
            weight: Some(weight),
            italic: Some(italic_byte != 0),
            charset: Some(charset),
            typeface,
        })
    } else {
        None
    };

    let mut items = Vec::with_capacity(item_count.min(64));
    for idx in 0..item_count {
        cursor = align4_checked(cursor, "pe64::dialog")?;
        if cursor.checked_add(24).map_or(true, |end| end > data.len()) {
            return Err(AlError::parse(
                "pe64::dialog",
                format!("truncated DLGITEMTEMPLATEEX #{idx} at offset 0x{cursor:x}"),
            ));
        }
        let item_help_id = read_u32_le(data, cursor)?;
        let item_ex_style = read_u32_le(data, cursor + 4)?;
        let item_style = read_u32_le(data, cursor + 8)?;
        let item_x = read_i16_le(data, cursor + 12)?;
        let item_y = read_i16_le(data, cursor + 14)?;
        let item_cx = read_i16_le(data, cursor + 16)?;
        let item_cy = read_i16_le(data, cursor + 18)?;
        let item_id = read_u32_le(data, cursor + 20)?;
        cursor += 24;

        let item_class =
            read_dialog_or_ord(data, &mut cursor, "pe64::dialog", MAX_DIALOG_STRING_UNITS)?;
        let item_title =
            read_dialog_or_ord(data, &mut cursor, "pe64::dialog", MAX_DIALOG_STRING_UNITS)?;
        let extra_count = read_u16_advance(data, &mut cursor, "pe64::dialog")? as usize;
        let creation_data = read_bytes_slice(data, &mut cursor, extra_count, "pe64::dialog")?;

        items.push(DialogItemTemplate {
            help_id: item_help_id,
            style: item_style,
            ex_style: item_ex_style,
            x: item_x,
            y: item_y,
            cx: item_cx,
            cy: item_cy,
            id: item_id,
            window_class: item_class,
            title: item_title,
            creation_data,
        });
    }

    Ok(DialogTemplate {
        is_extended: true,
        dlg_ver,
        help_id,
        style,
        ex_style,
        x,
        y,
        cx,
        cy,
        menu,
        window_class,
        title,
        font,
        items,
    })
}

fn read_dialog_or_ord(
    data: &[u8],
    cursor: &mut usize,
    subsystem: &'static str,
    max_units: usize,
) -> Result<DialogOrOrd, AlError> {
    let first = read_u16_le(data, *cursor)?;
    if first == 0x0000 {
        *cursor += 2;
        return Ok(DialogOrOrd::None);
    }
    if first == 0xFFFF {
        *cursor += 2;
        let ord = read_u16_advance(data, cursor, subsystem)?;
        return Ok(DialogOrOrd::Ordinal(ord));
    }
    let text = read_utf16_nul_str(data, cursor, subsystem, max_units)?;
    Ok(DialogOrOrd::Name(text))
}

// ---------------------------------------------------------------------------
// RT_STRING (type 6): 16-entry string table blocks
// ---------------------------------------------------------------------------

/// Maps a 16-bit Win32 string ID to its `(block_id, index_in_block)`.
///
/// Win32 stores strings in 1-based `RT_STRING` resource blocks of 16 entries each:
/// `block_id = (string_id / 16) + 1`, `index = string_id % 16`.
#[must_use]
pub const fn string_table_location(string_id: u16) -> (u32, usize) {
    let block_id = ((string_id / 16) as u32) + 1;
    let index = (string_id % 16) as usize;
    (block_id, index)
}

/// Decoded `RT_STRING` (`6`) resource block containing 16 UTF-8 strings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StringTableBlock {
    /// 1-based resource block ID (`1..=4096` for standard 16-bit string IDs).
    pub block_id: u32,
    /// Decoded UTF-8 strings for slots `0..16` (empty string for unused slots).
    pub entries: [String; STRING_TABLE_BLOCK_SIZE],
}

impl StringTableBlock {
    /// Returns the string at `index` (`0..16`), or `None` if out of range or empty.
    #[must_use]
    pub fn get_index(&self, index: usize) -> Option<&str> {
        let entry = self.entries.get(index)?;
        if entry.is_empty() {
            None
        } else {
            Some(entry.as_str())
        }
    }

    /// Returns the string matching `string_id` if it belongs to this block and is non-empty.
    #[must_use]
    pub fn get_id(&self, string_id: u16) -> Option<&str> {
        let (block_id, index) = string_table_location(string_id);
        if block_id != self.block_id {
            return None;
        }
        self.get_index(index)
    }
}

/// Parses a single `RT_STRING` (`6`) resource block containing 16 length-prefixed UTF-16LE
/// strings (non-NUL-terminated).
pub fn parse_string_table_block(block_id: u32, data: &[u8]) -> Result<StringTableBlock, AlError> {
    if block_id == 0 {
        return Err(AlError::parse(
            "pe64::string_table",
            "RT_STRING block_id must be 1-based (>= 1)",
        ));
    }

    let mut cursor = 0usize;
    let mut entries: [String; STRING_TABLE_BLOCK_SIZE] = Default::default();
    for slot in &mut entries {
        let len_units = read_u16_advance(data, &mut cursor, "pe64::string_table")? as usize;
        if len_units == 0 {
            continue;
        }
        let byte_len = len_units
            .checked_mul(2)
            .ok_or_else(|| AlError::parse("pe64::string_table", "UTF-16 byte length overflow"))?;
        let end = cursor
            .checked_add(byte_len)
            .ok_or_else(|| AlError::parse("pe64::string_table", "UTF-16 end offset overflow"))?;
        let raw = data.get(cursor..end).ok_or_else(|| {
            AlError::parse(
                "pe64::string_table",
                format!("RT_STRING block {block_id} string of {len_units} units exceeds buffer"),
            )
        })?;
        *slot = decode_utf16le_exact(raw, "pe64::string_table")?;
        cursor = end;
    }

    Ok(StringTableBlock { block_id, entries })
}

/// Parses a single string slot (`index < 16`) from an `RT_STRING` block slice.
pub fn parse_string_table_entry(data: &[u8], index: usize) -> Result<String, AlError> {
    if index >= STRING_TABLE_BLOCK_SIZE {
        return Err(AlError::parse(
            "pe64::string_table",
            format!(
                "string table index {index} out of range (must be < {STRING_TABLE_BLOCK_SIZE})"
            ),
        ));
    }
    let block = parse_string_table_block(1, data)?;
    Ok(block.entries[index].clone())
}

/// Looks up and decodes a Win32 string resource by `string_id` from a flat mapped PE64 buffer.
///
/// Returns `Ok(None)` when the owning `RT_STRING` block is absent or the slot is empty.
pub fn extract_string_resource(
    image_bytes: &[u8],
    rsrc_rva: u32,
    rsrc_size: u32,
    string_id: u16,
    lang_id: u16,
) -> Result<Option<String>, AlError> {
    let (block_id, index) = string_table_location(string_id);
    let Some((_, payload)) = find_resource_data(
        image_bytes,
        rsrc_rva,
        rsrc_size,
        RT_STRING,
        block_id,
        lang_id,
    )?
    else {
        return Ok(None);
    };
    let block = parse_string_table_block(block_id, payload)?;
    Ok(block.get_index(index).map(ToOwned::to_owned))
}

/// Looks up and decodes a Win32 string resource by `string_id` from raw on-disk PE64 bytes.
///
/// Returns `Ok(None)` when the owning `RT_STRING` block is absent or the slot is empty.
pub fn extract_string_resource_in_pe(
    bytes: &[u8],
    pe: &Pe64Image,
    string_id: u16,
    lang_id: u16,
) -> Result<Option<String>, AlError> {
    let (block_id, index) = string_table_location(string_id);
    let Some((_, payload)) = find_resource_data_in_pe(bytes, pe, RT_STRING, block_id, lang_id)?
    else {
        return Ok(None);
    };
    let block = parse_string_table_block(block_id, payload)?;
    Ok(block.get_index(index).map(ToOwned::to_owned))
}

// ---------------------------------------------------------------------------
// RT_VERSION (type 16): Full VS_VERSIONINFO + StringFileInfo + VarFileInfo
// ---------------------------------------------------------------------------

/// A single key/value entry inside a `StringFileInfo` `StringTable`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VersionStringEntry {
    pub key: String,
    pub value: String,
}

/// A localized `StringTable` under `StringFileInfo` (e.g. `"040904B0"`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VersionStringTable {
    /// 8-character hex identifier concatenating 16-bit LANGID and 16-bit code page.
    pub language_codepage: String,
    pub entries: Vec<VersionStringEntry>,
}

impl VersionStringTable {
    /// Looks up a string entry by key (case-insensitive per Win32 conventions).
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&str> {
        self.entries
            .iter()
            .find(|e| e.key.eq_ignore_ascii_case(key))
            .map(|e| e.value.as_str())
    }
}

/// Complete decoded `RT_VERSION` (`16`) resource payload.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct VersionInfo {
    /// Fixed binary version header (`VS_FIXEDFILEINFO`), if `wValueLength >= 52`.
    pub fixed_info: Option<VsFixedFileInfo>,
    /// Localized string tables from `StringFileInfo` children.
    pub string_tables: Vec<VersionStringTable>,
    /// `(language_id, code_page)` pairs extracted from `VarFileInfo` -> `Translation`.
    pub translations: Vec<(u16, u16)>,
}

impl VersionInfo {
    /// Returns the first matching `StringFileInfo` value for `key` across all string tables
    /// (case-insensitive).
    #[must_use]
    pub fn get_string(&self, key: &str) -> Option<&str> {
        self.string_tables.iter().find_map(|t| t.get(key))
    }

    /// Returns the `StringTable` matching `language_codepage` (case-insensitive), if present.
    #[must_use]
    pub fn string_table(&self, language_codepage: &str) -> Option<&VersionStringTable> {
        self.string_tables
            .iter()
            .find(|t| t.language_codepage.eq_ignore_ascii_case(language_codepage))
    }
}

struct VersionNodeHeader {
    node_end: usize,
    value_offset: usize,
    value_byte_len: usize,
    children_offset: usize,
    w_type: u16,
    key: String,
}

fn parse_version_node_header(
    data: &[u8],
    node_start: usize,
    parent_end: usize,
    node_count: &mut usize,
) -> Result<VersionNodeHeader, AlError> {
    *node_count = node_count
        .checked_add(1)
        .ok_or_else(|| AlError::parse("pe64::version", "version node counter overflow"))?;
    if *node_count > MAX_VERSION_NODES {
        return Err(AlError::parse(
            "pe64::version",
            format!("VS_VERSIONINFO node count exceeds cap ({MAX_VERSION_NODES})"),
        ));
    }

    let hdr_end = node_start
        .checked_add(6)
        .ok_or_else(|| AlError::parse("pe64::version", "node header offset overflow"))?;
    if hdr_end > parent_end || hdr_end > data.len() {
        return Err(AlError::parse(
            "pe64::version",
            format!("truncated VS_VERSIONINFO node header at 0x{node_start:x}"),
        ));
    }

    let w_length = read_u16_le(data, node_start)? as usize;
    let w_value_length = read_u16_le(data, node_start + 2)? as usize;
    let w_type = read_u16_le(data, node_start + 4)?;

    if w_length < 6 {
        return Err(AlError::parse(
            "pe64::version",
            format!("VS_VERSIONINFO node wLength ({w_length}) smaller than 6-byte header"),
        ));
    }
    if w_type > 1 {
        return Err(AlError::parse(
            "pe64::version",
            format!("VS_VERSIONINFO node wType ({w_type}) must be 0 or 1"),
        ));
    }

    let node_end = node_start
        .checked_add(w_length)
        .ok_or_else(|| AlError::parse("pe64::version", "node end offset overflow"))?;
    if node_end > parent_end || node_end > data.len() {
        return Err(AlError::parse(
            "pe64::version",
            format!("VS_VERSIONINFO node at 0x{node_start:x} with length {w_length} exceeds parent bounds"),
        ));
    }

    let node_slice = &data[..node_end];
    let mut cursor = hdr_end;
    let key = read_utf16_nul_str(
        node_slice,
        &mut cursor,
        "pe64::version",
        MAX_VERSION_STRING_UNITS,
    )?;

    // Padding1: align Value relative to node_start (node_start is always 4-byte aligned).
    let value_offset = align4_checked(cursor, "pe64::version")?;
    // Win32 spec quirk: wValueLength is UTF-16 code units when wType == 1, bytes when wType == 0.
    let value_byte_len = if w_type == 1 {
        w_value_length
            .checked_mul(2)
            .ok_or_else(|| AlError::parse("pe64::version", "text value byte length overflow"))?
    } else {
        w_value_length
    };
    let value_end = value_offset
        .checked_add(value_byte_len)
        .ok_or_else(|| AlError::parse("pe64::version", "value end offset overflow"))?;
    if value_end > node_end {
        return Err(AlError::parse(
            "pe64::version",
            format!("VS_VERSIONINFO node \"{key}\" value extends past node end"),
        ));
    }

    let children_offset = align4_checked(value_end, "pe64::version")?.min(node_end);
    Ok(VersionNodeHeader {
        node_end,
        value_offset,
        value_byte_len,
        children_offset,
        w_type,
        key,
    })
}

/// Parses a complete `RT_VERSION` (`16`) resource slice including `VS_FIXEDFILEINFO`,
/// `StringFileInfo` key/value tables, and `VarFileInfo` translation entries.
pub fn parse_version_info(data: &[u8]) -> Result<VersionInfo, AlError> {
    let mut node_count = 0usize;
    let root = parse_version_node_header(data, 0, data.len(), &mut node_count)?;
    if root.key != "VS_VERSION_INFO" {
        return Err(AlError::parse(
            "pe64::version",
            format!(
                "expected root key \"VS_VERSION_INFO\", got \"{}\"",
                root.key
            ),
        ));
    }

    let fixed_info = if root.value_byte_len > 0 {
        if root.w_type != 0 || root.value_byte_len < VS_FIXEDFILEINFO_SIZE {
            return Err(AlError::parse(
                "pe64::version",
                "invalid VS_FIXEDFILEINFO value length or type in VS_VERSIONINFO root",
            ));
        }
        Some(parse_vs_fixed_file_info(&data[..root.node_end])?)
    } else {
        None
    };

    let mut string_tables = Vec::new();
    let mut translations = Vec::new();

    let mut child_off = root.children_offset;
    while child_off.saturating_add(6) <= root.node_end {
        child_off = align4_checked(child_off, "pe64::version")?;
        if child_off.saturating_add(6) > root.node_end {
            break;
        }
        let child = parse_version_node_header(data, child_off, root.node_end, &mut node_count)?;
        if child.key.eq_ignore_ascii_case("StringFileInfo") {
            let mut tbl_off = child.children_offset;
            while tbl_off.saturating_add(6) <= child.node_end {
                tbl_off = align4_checked(tbl_off, "pe64::version")?;
                if tbl_off.saturating_add(6) > child.node_end {
                    break;
                }
                let tbl =
                    parse_version_node_header(data, tbl_off, child.node_end, &mut node_count)?;
                let mut entries = Vec::new();
                let mut str_off = tbl.children_offset;
                while str_off.saturating_add(6) <= tbl.node_end {
                    str_off = align4_checked(str_off, "pe64::version")?;
                    if str_off.saturating_add(6) > tbl.node_end {
                        break;
                    }
                    let str_node =
                        parse_version_node_header(data, str_off, tbl.node_end, &mut node_count)?;
                    let value_slice = &data
                        [str_node.value_offset..str_node.value_offset + str_node.value_byte_len];
                    let value = if str_node.w_type == 1 || str_node.value_byte_len % 2 == 0 {
                        decode_utf16le_trim_nul(value_slice, "pe64::version")?
                    } else {
                        return Err(AlError::parse(
                            "pe64::version",
                            format!(
                                "StringFileInfo entry \"{}\" has odd binary value length {}",
                                str_node.key, str_node.value_byte_len
                            ),
                        ));
                    };
                    entries.push(VersionStringEntry {
                        key: str_node.key,
                        value,
                    });
                    let next = align4_checked(str_node.node_end, "pe64::version")?;
                    if next <= str_off {
                        return Err(AlError::parse(
                            "pe64::version",
                            "non-advancing StringFileInfo entry offset",
                        ));
                    }
                    str_off = next;
                }
                string_tables.push(VersionStringTable {
                    language_codepage: tbl.key,
                    entries,
                });
                let next = align4_checked(tbl.node_end, "pe64::version")?;
                if next <= tbl_off {
                    return Err(AlError::parse(
                        "pe64::version",
                        "non-advancing StringTable offset",
                    ));
                }
                tbl_off = next;
            }
        } else if child.key.eq_ignore_ascii_case("VarFileInfo") {
            let mut var_off = child.children_offset;
            while var_off.saturating_add(6) <= child.node_end {
                var_off = align4_checked(var_off, "pe64::version")?;
                if var_off.saturating_add(6) > child.node_end {
                    break;
                }
                let var =
                    parse_version_node_header(data, var_off, child.node_end, &mut node_count)?;
                if var.key.eq_ignore_ascii_case("Translation") {
                    if var.w_type != 0 || var.value_byte_len % 4 != 0 {
                        return Err(AlError::parse(
                            "pe64::version",
                            "VarFileInfo Translation value must be binary and 4-byte aligned",
                        ));
                    }
                    let mut pos = var.value_offset;
                    let end = var.value_offset + var.value_byte_len;
                    while pos < end {
                        let lang = read_u16_le(data, pos)?;
                        let cp = read_u16_le(data, pos + 2)?;
                        translations.push((lang, cp));
                        pos += 4;
                    }
                }
                let next = align4_checked(var.node_end, "pe64::version")?;
                if next <= var_off {
                    return Err(AlError::parse("pe64::version", "non-advancing Var offset"));
                }
                var_off = next;
            }
        }

        let next = align4_checked(child.node_end, "pe64::version")?;
        if next <= child_off {
            return Err(AlError::parse(
                "pe64::version",
                "non-advancing VS_VERSIONINFO child offset",
            ));
        }
        child_off = next;
    }

    Ok(VersionInfo {
        fixed_info,
        string_tables,
        translations,
    })
}

/// Locates `RT_VERSION` (`16`, ID `1` or first available) in a flat mapped PE64 buffer
/// and parses its full [`VersionInfo`].
pub fn extract_version_info_full(
    image_bytes: &[u8],
    rsrc_rva: u32,
    rsrc_size: u32,
) -> Result<Option<VersionInfo>, AlError> {
    if let Some((_, payload)) = find_resource_data(
        image_bytes,
        rsrc_rva,
        rsrc_size,
        RT_VERSION,
        1u32,
        LANG_NEUTRAL,
    )? {
        return parse_version_info(payload).map(Some);
    }
    let entries = list_resources_of_type(image_bytes, rsrc_rva, rsrc_size, RT_VERSION)?;
    let Some(first) = entries.first() else {
        return Ok(None);
    };
    let payload = crate::resources::read_resource_data(image_bytes, &first.data)?;
    parse_version_info(payload).map(Some)
}

/// Locates `RT_VERSION` (`16`, ID `1` or first available) in raw on-disk PE64 bytes
/// and parses its full [`VersionInfo`].
pub fn extract_version_info_full_in_pe(
    bytes: &[u8],
    pe: &Pe64Image,
) -> Result<Option<VersionInfo>, AlError> {
    if let Some((_, payload)) = find_resource_data_in_pe(bytes, pe, RT_VERSION, 1u32, LANG_NEUTRAL)?
    {
        return parse_version_info(payload).map(Some);
    }
    let entries = list_resources_of_type_in_pe(bytes, pe, RT_VERSION)?;
    let Some(first) = entries.first() else {
        return Ok(None);
    };
    let payload = crate::resources::read_resource_data_in_pe(bytes, pe, &first.data)?;
    parse_version_info(payload).map(Some)
}

// ---------------------------------------------------------------------------
// RT_GROUP_ICON (type 14) & RT_ICON (type 3)
// ---------------------------------------------------------------------------

/// A single entry from a `GRPICONDIR` (`RT_GROUP_ICON`, type 14) resource.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupIconEntry {
    /// Raw width byte (`0` encodes `256` pixels).
    pub width: u8,
    /// Raw height byte (`0` encodes `256` pixels).
    pub height: u8,
    /// Palette color count (`0` when >= 256 colors or truecolor).
    pub color_count: u8,
    pub reserved: u8,
    pub planes: u16,
    pub bit_count: u16,
    pub bytes_in_res: u32,
    /// Numeric `RT_ICON` resource ID corresponding to this icon variant.
    pub icon_id: u16,
}

impl GroupIconEntry {
    /// Returns the effective icon width in pixels (`0` decoded as `256`).
    #[must_use]
    pub const fn effective_width(&self) -> u16 {
        if self.width == 0 {
            256
        } else {
            self.width as u16
        }
    }

    /// Returns the effective icon height in pixels (`0` decoded as `256`).
    #[must_use]
    pub const fn effective_height(&self) -> u16 {
        if self.height == 0 {
            256
        } else {
            self.height as u16
        }
    }
}

/// Parsed `GRPICONDIR` header and entries from an `RT_GROUP_ICON` (`14`) resource.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupIconDirectory {
    pub reserved: u16,
    /// Resource kind (`1` = icon, `2` = cursor).
    pub resource_type: u16,
    pub entries: Vec<GroupIconEntry>,
}

/// Parses an `RT_GROUP_ICON` (`14`) `GRPICONDIR` resource payload.
pub fn parse_group_icon(data: &[u8]) -> Result<GroupIconDirectory, AlError> {
    if data.len() < 6 {
        return Err(AlError::parse(
            "pe64::icon",
            format!(
                "GRPICONDIR length {} smaller than 6-byte header",
                data.len()
            ),
        ));
    }
    let reserved = read_u16_le(data, 0)?;
    let resource_type = read_u16_le(data, 2)?;
    let count = read_u16_le(data, 4)? as usize;

    if reserved != 0 {
        return Err(AlError::parse(
            "pe64::icon",
            format!("GRPICONDIR reserved field must be 0, got {reserved}"),
        ));
    }
    if resource_type != ICON_TYPE_ICON && resource_type != ICON_TYPE_CURSOR {
        return Err(AlError::parse(
            "pe64::icon",
            format!("invalid GRPICONDIR idType {resource_type} (expected 1 or 2)"),
        ));
    }
    if count > MAX_GROUP_ICON_ENTRIES {
        return Err(AlError::parse(
            "pe64::icon",
            format!("GRPICONDIR entry count {count} exceeds cap ({MAX_GROUP_ICON_ENTRIES})"),
        ));
    }
    let needed = count
        .checked_mul(14)
        .and_then(|n| n.checked_add(6))
        .ok_or_else(|| AlError::parse("pe64::icon", "GRPICONDIR size overflow"))?;
    if needed > data.len() {
        return Err(AlError::parse(
            "pe64::icon",
            format!(
                "GRPICONDIR declares {count} entries ({needed} bytes) exceeding buffer ({})",
                data.len()
            ),
        ));
    }

    let mut entries = Vec::with_capacity(count);
    for i in 0..count {
        let off = 6 + i * 14;
        entries.push(GroupIconEntry {
            width: data[off],
            height: data[off + 1],
            color_count: data[off + 2],
            reserved: data[off + 3],
            planes: read_u16_le(data, off + 4)?,
            bit_count: read_u16_le(data, off + 6)?,
            bytes_in_res: read_u32_le(data, off + 8)?,
            icon_id: read_u16_le(data, off + 12)?,
        });
    }

    Ok(GroupIconDirectory {
        reserved,
        resource_type,
        entries,
    })
}

/// Detected payload encoding of an `RT_ICON` (`3`) resource.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IconImageFormat {
    /// PNG-compressed icon payload (Vista+ standard for 256x256 and high-DPI icons).
    Png,
    /// Uncompressed Windows DIB (`BITMAPINFOHEADER` + pixels + AND mask).
    Dib,
}

/// Header summary extracted from an `RT_ICON` (`3`) resource slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IconImageInfo {
    pub format: IconImageFormat,
    /// Icon display width in pixels.
    pub width: u32,
    /// Icon display height in pixels (halved from `BITMAPINFOHEADER.biHeight` for DIB icons).
    pub height: u32,
    /// Effective bits per pixel.
    pub bit_count: u16,
    /// Total byte length of the icon resource payload.
    pub data_size: usize,
    /// Raw `BITMAPINFOHEADER.biHeight` when `format == IconImageFormat::Dib`.
    pub raw_dib_height: Option<i32>,
    /// Raw `BITMAPINFOHEADER.biCompression` when `format == IconImageFormat::Dib`.
    pub compression: Option<u32>,
    /// PNG `IHDR` color type byte when `format == IconImageFormat::Png`.
    pub png_color_type: Option<u8>,
}

/// Inspects an `RT_ICON` (`3`) resource slice, detecting PNG vs DIB format and extracting
/// display dimensions and bit depth.
pub fn parse_icon_image_info(data: &[u8]) -> Result<IconImageInfo, AlError> {
    if data.starts_with(&PNG_SIGNATURE) {
        if data.len() < 26 {
            return Err(AlError::parse(
                "pe64::icon",
                format!(
                    "PNG RT_ICON length {} smaller than 26-byte IHDR prefix",
                    data.len()
                ),
            ));
        }
        let ihdr_len = u32::from_be_bytes([data[8], data[9], data[10], data[11]]);
        if ihdr_len != 13 || &data[12..16] != b"IHDR" {
            return Err(AlError::parse(
                "pe64::icon",
                "PNG RT_ICON missing valid 13-byte IHDR header chunk",
            ));
        }
        let width = u32::from_be_bytes([data[16], data[17], data[18], data[19]]);
        let height = u32::from_be_bytes([data[20], data[21], data[22], data[23]]);
        let bit_depth = data[24];
        let color_type = data[25];
        if width == 0 || height == 0 {
            return Err(AlError::parse(
                "pe64::icon",
                "PNG RT_ICON declares zero width or height",
            ));
        }
        if width > MAX_BITMAP_WIDTH || height > MAX_BITMAP_HEIGHT {
            return Err(AlError::parse(
                "pe64::icon",
                format!(
                    "PNG RT_ICON dimensions {width}x{height} exceed safety cap ({MAX_BITMAP_WIDTH}x{MAX_BITMAP_HEIGHT})"
                ),
            ));
        }
        let (channels, valid_depth): (u16, bool) = match color_type {
            0 => (1, matches!(bit_depth, 1 | 2 | 4 | 8 | 16)),
            2 => (3, matches!(bit_depth, 8 | 16)),
            3 => (1, matches!(bit_depth, 1 | 2 | 4 | 8)),
            4 => (2, matches!(bit_depth, 8 | 16)),
            6 => (4, matches!(bit_depth, 8 | 16)),
            other => {
                return Err(AlError::parse(
                    "pe64::icon",
                    format!("unsupported PNG color type {other} in RT_ICON"),
                ));
            }
        };
        if !valid_depth {
            return Err(AlError::parse(
                "pe64::icon",
                format!("invalid PNG bit depth {bit_depth} for color type {color_type} in RT_ICON"),
            ));
        }
        let bit_count = u16::from(bit_depth) * channels;
        return Ok(IconImageInfo {
            format: IconImageFormat::Png,
            width,
            height,
            bit_count,
            data_size: data.len(),
            raw_dib_height: None,
            compression: None,
            png_color_type: Some(color_type),
        });
    }

    if data.len() < BITMAPINFOHEADER_SIZE {
        return Err(AlError::parse(
            "pe64::icon",
            format!(
                "RT_ICON length {} smaller than {BITMAPINFOHEADER_SIZE}-byte BITMAPINFOHEADER",
                data.len()
            ),
        ));
    }

    let bi_size = read_u32_le(data, 0)? as usize;
    if bi_size < BITMAPINFOHEADER_SIZE || bi_size > data.len() {
        return Err(AlError::parse(
            "pe64::icon",
            format!(
                "invalid DIB biSize {bi_size} for {}-byte RT_ICON payload",
                data.len()
            ),
        ));
    }
    let bi_width = read_i32_le(data, 4)?;
    let bi_height = read_i32_le(data, 8)?;
    let bi_bit_count = read_u16_le(data, 14)?;
    let bi_compression = read_u32_le(data, 16)?;

    if bi_width <= 0 {
        return Err(AlError::parse(
            "pe64::icon",
            format!("DIB RT_ICON width {bi_width} must be positive"),
        ));
    }
    if (bi_width as u32) > MAX_BITMAP_WIDTH {
        return Err(AlError::parse(
            "pe64::icon",
            format!("DIB RT_ICON width {bi_width} exceeds safety cap ({MAX_BITMAP_WIDTH})"),
        ));
    }
    if bi_height == i32::MIN {
        return Err(AlError::parse(
            "pe64::icon",
            "DIB RT_ICON height i32::MIN is invalid",
        ));
    }
    let abs_height = bi_height.unsigned_abs();
    if abs_height < 2 {
        return Err(AlError::parse(
            "pe64::icon",
            format!("DIB RT_ICON height {bi_height} too small for XOR+AND icon bitmap"),
        ));
    }
    // In Win32 RT_ICON DIBs, biHeight equals 2 * icon_height (color XOR bitmap + 1-bpp AND mask).
    let display_height = abs_height / 2;
    if display_height > MAX_BITMAP_HEIGHT {
        return Err(AlError::parse(
            "pe64::icon",
            format!(
                "DIB RT_ICON display height {display_height} exceeds safety cap ({MAX_BITMAP_HEIGHT})"
            ),
        ));
    }

    Ok(IconImageInfo {
        format: IconImageFormat::Dib,
        width: bi_width as u32,
        height: display_height,
        bit_count: bi_bit_count,
        data_size: data.len(),
        raw_dib_height: Some(bi_height),
        compression: Some(bi_compression),
        png_color_type: None,
    })
}

// ---------------------------------------------------------------------------
// RT_MENU (type 4): MENUITEMTEMPLATE & MENUEX_TEMPLATE_ITEM tree parser
// ---------------------------------------------------------------------------

/// A single menu item or popup submenu node inside a parsed `RT_MENU` resource.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MenuItem {
    /// Item flags (`mtOption` for standard menus, `dwType` low/full bits for `MENUEX`).
    pub flags: u32,
    /// Item state (`0` for standard menus, `dwState` for `MENUEX`).
    pub state: u32,
    /// Command ID (`0` for standard popup submenus and separators).
    pub id: u32,
    /// Help context ID (`MENUEX` popup menus only; `0` otherwise).
    pub help_id: u32,
    /// Display caption decoded from UTF-16LE.
    pub text: String,
    /// `true` when this node represents a horizontal separator.
    pub is_separator: bool,
    /// Child items when this node is a popup submenu.
    pub children: Vec<MenuItem>,
}

impl MenuItem {
    /// Returns `true` when this item represents a popup submenu.
    #[must_use]
    pub fn is_popup(&self) -> bool {
        !self.children.is_empty()
    }
}

/// Parsed `RT_MENU` (`4`) template tree (version 0 standard or version 1 `MENUEX`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MenuTemplate {
    /// `0` for standard `MENUITEMTEMPLATEHEADER`, `1` for `MENUEX_TEMPLATE_HEADER`.
    pub version: u16,
    /// Top-level menu items.
    pub items: Vec<MenuItem>,
}

struct MenuFrame {
    items: Vec<MenuItem>,
    header_flags: u32,
    header_state: u32,
    header_id: u32,
    header_help_id: u32,
    header_text: String,
    header_is_end: bool,
}

/// Parses an `RT_MENU` (`4`) resource payload supporting standard (`version == 0`) and extended
/// `MENUEX` (`version == 1`) templates using an iterative explicit stack.
pub fn parse_menu_template(data: &[u8]) -> Result<MenuTemplate, AlError> {
    if data.len() < 4 {
        return Err(AlError::parse(
            "pe64::menu",
            format!("RT_MENU length {} smaller than 4-byte header", data.len()),
        ));
    }

    let version = read_u16_le(data, 0)?;
    let offset = read_u16_le(data, 2)? as usize;
    let start = 4usize
        .checked_add(offset)
        .ok_or_else(|| AlError::parse("pe64::menu", "RT_MENU header offset overflow"))?;
    if start > data.len() {
        return Err(AlError::parse(
            "pe64::menu",
            format!(
                "RT_MENU header offset {offset} extends past buffer ({})",
                data.len()
            ),
        ));
    }

    let items = match version {
        0 => parse_menu_std(data, start)?,
        1 => parse_menu_ex(data, start)?,
        other => {
            return Err(AlError::parse(
                "pe64::menu",
                format!("unsupported RT_MENU template version {other} (expected 0 or 1)"),
            ));
        }
    };

    Ok(MenuTemplate { version, items })
}

fn parse_menu_std(data: &[u8], start: usize) -> Result<Vec<MenuItem>, AlError> {
    if start == data.len() {
        return Ok(Vec::new());
    }

    let mut cursor = start;
    let mut item_count = 0usize;
    let mut root_items = Vec::new();
    let mut stack: Vec<MenuFrame> = Vec::new();

    loop {
        if cursor >= data.len() {
            if stack.is_empty() {
                break;
            }
            return Err(AlError::parse(
                "pe64::menu",
                "unexpected EOF inside unclosed standard popup submenu",
            ));
        }

        item_count += 1;
        if item_count > MAX_MENU_ITEMS {
            return Err(AlError::parse(
                "pe64::menu",
                format!("RT_MENU item count exceeds cap ({MAX_MENU_ITEMS})"),
            ));
        }

        let flags = read_u16_advance(data, &mut cursor, "pe64::menu")?;
        let is_popup = (flags & MF_POPUP) != 0;
        let is_end = (flags & MF_END) != 0;

        if is_popup {
            let text = read_utf16_nul_str(data, &mut cursor, "pe64::menu", MAX_MENU_STRING_UNITS)?;
            if stack.len() >= MAX_MENU_DEPTH {
                return Err(AlError::parse(
                    "pe64::menu",
                    format!("RT_MENU popup nesting depth exceeds cap ({MAX_MENU_DEPTH})"),
                ));
            }
            stack.push(MenuFrame {
                items: Vec::new(),
                header_flags: u32::from(flags),
                header_state: 0,
                header_id: 0,
                header_help_id: 0,
                header_text: text,
                header_is_end: is_end,
            });
            continue;
        }

        let id = u32::from(read_u16_advance(data, &mut cursor, "pe64::menu")?);
        let text = read_utf16_nul_str(data, &mut cursor, "pe64::menu", MAX_MENU_STRING_UNITS)?;
        let is_separator = (flags & MF_SEPARATOR) != 0 || (id == 0 && text.is_empty());

        let node = MenuItem {
            flags: u32::from(flags),
            state: 0,
            id,
            help_id: 0,
            text,
            is_separator,
            children: Vec::new(),
        };

        push_menu_item(&mut root_items, &mut stack, node);

        if is_end && close_finished_menu_frames(&mut root_items, &mut stack) {
            break;
        }
    }

    Ok(root_items)
}

fn parse_menu_ex(data: &[u8], start: usize) -> Result<Vec<MenuItem>, AlError> {
    if start == data.len() {
        return Ok(Vec::new());
    }

    let mut cursor = start;
    let mut item_count = 0usize;
    let mut root_items = Vec::new();
    let mut stack: Vec<MenuFrame> = Vec::new();

    loop {
        cursor = align4_checked(cursor, "pe64::menu")?;
        if cursor >= data.len() {
            if stack.is_empty() {
                break;
            }
            return Err(AlError::parse(
                "pe64::menu",
                "unexpected EOF inside unclosed MENUEX popup submenu",
            ));
        }

        item_count += 1;
        if item_count > MAX_MENU_ITEMS {
            return Err(AlError::parse(
                "pe64::menu",
                format!("RT_MENU item count exceeds cap ({MAX_MENU_ITEMS})"),
            ));
        }

        if cursor.checked_add(14).map_or(true, |end| end > data.len()) {
            return Err(AlError::parse(
                "pe64::menu",
                format!("truncated MENUEX_TEMPLATE_ITEM header at 0x{cursor:x}"),
            ));
        }
        let dw_type = read_u32_le(data, cursor)?;
        let dw_state = read_u32_le(data, cursor + 4)?;
        let u_id = read_u32_le(data, cursor + 8)?;
        let res_info = read_u16_le(data, cursor + 12)?;
        cursor += 14;

        let text = read_utf16_nul_str(data, &mut cursor, "pe64::menu", MAX_MENU_STRING_UNITS)?;
        let is_popup = (res_info & MENUEX_RESINFO_POPUP) != 0;
        let is_end = (res_info & MENUEX_RESINFO_END) != 0;

        if is_popup {
            cursor = align4_checked(cursor, "pe64::menu")?;
            let help_id = read_u32_advance(data, &mut cursor, "pe64::menu")?;
            if stack.len() >= MAX_MENU_DEPTH {
                return Err(AlError::parse(
                    "pe64::menu",
                    format!("MENUEX popup nesting depth exceeds cap ({MAX_MENU_DEPTH})"),
                ));
            }
            stack.push(MenuFrame {
                items: Vec::new(),
                header_flags: dw_type,
                header_state: dw_state,
                header_id: u_id,
                header_help_id: help_id,
                header_text: text,
                header_is_end: is_end,
            });
            continue;
        }

        let is_separator = (dw_type & MFT_SEPARATOR) != 0 || (u_id == 0 && text.is_empty());
        let node = MenuItem {
            flags: dw_type,
            state: dw_state,
            id: u_id,
            help_id: 0,
            text,
            is_separator,
            children: Vec::new(),
        };

        push_menu_item(&mut root_items, &mut stack, node);

        if is_end && close_finished_menu_frames(&mut root_items, &mut stack) {
            break;
        }
    }

    Ok(root_items)
}

fn push_menu_item(root_items: &mut Vec<MenuItem>, stack: &mut [MenuFrame], item: MenuItem) {
    if let Some(frame) = stack.last_mut() {
        frame.items.push(item);
    } else {
        root_items.push(item);
    }
}

/// Closes finished popup submenu frames after an item marked `MF_END`.
/// Returns `true` when the root menu level itself has ended.
fn close_finished_menu_frames(root_items: &mut Vec<MenuItem>, stack: &mut Vec<MenuFrame>) -> bool {
    if stack.is_empty() {
        return true;
    }
    while let Some(frame) = stack.pop() {
        let popup_node = MenuItem {
            flags: frame.header_flags,
            state: frame.header_state,
            id: frame.header_id,
            help_id: frame.header_help_id,
            text: frame.header_text,
            is_separator: false,
            children: frame.items,
        };
        let parent_also_ends = frame.header_is_end;
        push_menu_item(root_items, stack, popup_node);
        if !parent_also_ends {
            return false;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// RT_MANIFEST (type 24): UTF-8 / UTF-16LE Side-by-Side XML manifest decoder
// ---------------------------------------------------------------------------

/// Requested UAC execution level declared in an `RT_MANIFEST` `<requestedExecutionLevel>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestedExecutionLevel {
    /// Run with the caller's existing token (`asInvoker`).
    AsInvoker,
    /// Run with the highest privileges available to the user (`highestAvailable`).
    HighestAvailable,
    /// Require administrator elevation (`requireAdministrator`).
    RequireAdministrator,
}

impl RequestedExecutionLevel {
    /// Returns the canonical Win32 manifest string for this execution level.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AsInvoker => "asInvoker",
            Self::HighestAvailable => "highestAvailable",
            Self::RequireAdministrator => "requireAdministrator",
        }
    }

    fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("asInvoker") {
            Some(Self::AsInvoker)
        } else if trimmed.eq_ignore_ascii_case("highestAvailable") {
            Some(Self::HighestAvailable)
        } else if trimmed.eq_ignore_ascii_case("requireAdministrator") {
            Some(Self::RequireAdministrator)
        } else {
            None
        }
    }
}

impl fmt::Display for RequestedExecutionLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Decoded metadata from a Win32 `RT_MANIFEST` (`24`) Side-by-Side XML resource.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DecodedManifest {
    /// Parsed boolean from legacy `<dpiAware>` (`true`, `true/pm`, `per monitor`, `false`).
    pub dpi_aware: Option<bool>,
    /// Effective DPI-awareness mode (`<dpiAwareness>` takes precedence over `<dpiAware>`).
    pub dpi_awareness: DpiAwareness,
    /// Raw trimmed inner text of `<dpiAwareness>`, if present.
    pub dpi_awareness_raw: Option<String>,
    /// Raw trimmed inner text of `<dpiAware>`, if present.
    pub dpi_aware_raw: Option<String>,
    /// `true` when a dependency on `Microsoft.Windows.Common-Controls` version `6.*` is declared.
    pub common_controls_v6: bool,
    /// Parsed UAC `<requestedExecutionLevel level="..."/>`, if recognized.
    pub requested_execution_level: Option<RequestedExecutionLevel>,
    /// Parsed `<longPathAware>` boolean flag, if present and recognized.
    pub long_path_aware: Option<bool>,
    /// Trimmed `<activeCodePage>` value (for example `"UTF-8"`), if present.
    pub active_code_page: Option<String>,
    /// Deduplicated `<supportedOS Id="..."/>` GUIDs declared under `<compatibility>`.
    pub supported_os_guids: Vec<String>,
    /// `true` when a root `<assembly>` element was observed.
    pub has_assembly_root: bool,
}

/// Decodes raw `RT_MANIFEST` bytes into a validated UTF-8 XML string, supporting UTF-8
/// (with or without BOM) and UTF-16LE (with or without BOM).
pub fn decode_manifest_text(data: &[u8]) -> Result<String, AlError> {
    if data.is_empty() {
        return Err(AlError::parse(
            "pe64::manifest",
            "empty RT_MANIFEST payload",
        ));
    }
    if data.len() > MAX_MANIFEST_BYTES {
        return Err(AlError::parse(
            "pe64::manifest",
            format!(
                "RT_MANIFEST byte length {} exceeds {MAX_MANIFEST_BYTES}-byte safety limit",
                data.len()
            ),
        ));
    }

    let text = if let Some(rest) = data.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
        std::str::from_utf8(rest)
            .map(str::to_owned)
            .map_err(|err| {
                AlError::parse(
                    "pe64::manifest",
                    format!("invalid UTF-8 BOM manifest: {err}"),
                )
            })?
    } else if let Some(rest) = data.strip_prefix(&[0xFF, 0xFE]) {
        decode_utf16le_exact(rest, "pe64::manifest")?
    } else if looks_like_utf16le_manifest(data) {
        decode_utf16le_exact(data, "pe64::manifest")?
    } else {
        std::str::from_utf8(data)
            .map(str::to_owned)
            .map_err(|err| {
                AlError::parse("pe64::manifest", format!("invalid UTF-8 manifest: {err}"))
            })?
    };

    if text.as_bytes().contains(&0) {
        return Err(AlError::parse(
            "pe64::manifest",
            "manifest XML contains interior NUL byte",
        ));
    }
    Ok(text)
}

/// Decodes a raw `RT_MANIFEST` (`24`) byte slice (UTF-8 or UTF-16LE, with or without BOM)
/// into structured [`DecodedManifest`] metadata.
pub fn decode_manifest(data: &[u8]) -> Result<DecodedManifest, AlError> {
    let xml = decode_manifest_text(data)?;
    decode_manifest_xml(&xml)
}

/// Parses an already-decoded `RT_MANIFEST` XML string into structured [`DecodedManifest`]
/// metadata using an iterative, quote-aware, comment-stripping scanner.
pub fn decode_manifest_xml(xml: &str) -> Result<DecodedManifest, AlError> {
    if xml.len() > MAX_MANIFEST_BYTES {
        return Err(AlError::parse(
            "pe64::manifest",
            format!(
                "manifest XML length {} exceeds {MAX_MANIFEST_BYTES}-byte safety limit",
                xml.len()
            ),
        ));
    }
    if xml.as_bytes().contains(&0) {
        return Err(AlError::parse(
            "pe64::manifest",
            "manifest XML contains interior NUL byte",
        ));
    }

    let clean = xml.strip_prefix('\u{FEFF}').unwrap_or(xml);
    let bytes = clean.as_bytes();
    let mut cursor = 0usize;
    let mut depth = 0usize;
    let mut dependency_depth = 0usize;
    let mut tag_count = 0usize;
    let mut has_assembly_root = false;
    let mut common_controls_v6 = false;
    let mut requested_execution_level: Option<RequestedExecutionLevel> = None;
    let mut supported_os_guids: Vec<String> = Vec::new();

    let mut active_tag: Option<(ManifestTextTag, usize)> = None;
    let mut dpi_awareness_raw: Option<String> = None;
    let mut dpi_aware_raw: Option<String> = None;
    let mut long_path_aware_raw: Option<String> = None;
    let mut active_code_page: Option<String> = None;

    while cursor < bytes.len() {
        let Some(rel_lt) = bytes[cursor..].iter().position(|&b| b == b'<') else {
            break;
        };
        let lt = cursor + rel_lt;
        let rest = &bytes[lt..];

        tag_count = tag_count.saturating_add(1);
        if tag_count > MAX_MANIFEST_XML_TAGS {
            return Err(AlError::parse(
                "pe64::manifest",
                format!("manifest XML tag count exceeds safety cap ({MAX_MANIFEST_XML_TAGS})"),
            ));
        }

        if rest.starts_with(b"<!--") {
            let body_start = lt + 4;
            let Some(rel_end) = bytes[body_start..].windows(3).position(|w| w == b"-->") else {
                return Err(AlError::parse(
                    "pe64::manifest",
                    "unterminated XML comment in RT_MANIFEST",
                ));
            };
            cursor = body_start + rel_end + 3;
            continue;
        }

        if rest.starts_with(b"<![CDATA[") {
            let body_start = lt + 9;
            let Some(rel_end) = bytes[body_start..].windows(3).position(|w| w == b"]]>") else {
                return Err(AlError::parse(
                    "pe64::manifest",
                    "unterminated CDATA section in RT_MANIFEST",
                ));
            };
            cursor = body_start + rel_end + 3;
            continue;
        }

        if rest.starts_with(b"<?") {
            let body_start = lt + 2;
            let Some(rel_end) = bytes[body_start..].windows(2).position(|w| w == b"?>") else {
                return Err(AlError::parse(
                    "pe64::manifest",
                    "unterminated XML processing instruction in RT_MANIFEST",
                ));
            };
            cursor = body_start + rel_end + 2;
            continue;
        }

        if rest.starts_with(b"<!") {
            let gt = find_xml_tag_close_quoted(bytes, lt + 2)?;
            cursor = gt + 1;
            continue;
        }

        let gt = find_xml_tag_close_quoted(bytes, lt + 1)?;
        let inside = clean[lt + 1..gt].trim();
        if inside.is_empty() {
            return Err(AlError::parse(
                "pe64::manifest",
                "empty XML tag <> in RT_MANIFEST",
            ));
        }

        if let Some(end_body) = inside.strip_prefix('/') {
            let raw_name = end_body
                .split(|c: char| c.is_ascii_whitespace())
                .next()
                .unwrap_or("");
            let local = manifest_xml_local_name(raw_name);
            if local.is_empty() {
                return Err(AlError::parse(
                    "pe64::manifest",
                    "empty closing XML tag name in RT_MANIFEST",
                ));
            }
            if depth == 0 {
                return Err(AlError::parse(
                    "pe64::manifest",
                    format!("unexpected closing XML tag </{local}> at depth 0"),
                ));
            }
            if let Some((tag_kind, text_start)) = active_tag.take() {
                if tag_kind.matches_local_name(local) {
                    let inner = strip_manifest_comments_and_cdata(&clean[text_start..lt])?;
                    let decoded = decode_xml_entities(inner.trim());
                    if !decoded.is_empty() {
                        match tag_kind {
                            ManifestTextTag::DpiAwareness => {
                                if dpi_awareness_raw.is_none() {
                                    dpi_awareness_raw = Some(decoded);
                                }
                            }
                            ManifestTextTag::DpiAware => {
                                if dpi_aware_raw.is_none() {
                                    dpi_aware_raw = Some(decoded);
                                }
                            }
                            ManifestTextTag::LongPathAware => {
                                if long_path_aware_raw.is_none() {
                                    long_path_aware_raw = Some(decoded);
                                }
                            }
                            ManifestTextTag::ActiveCodePage => {
                                if active_code_page.is_none() {
                                    active_code_page = Some(decoded);
                                }
                            }
                        }
                    }
                }
            }
            if local.eq_ignore_ascii_case("dependentAssembly")
                || local.eq_ignore_ascii_case("dependency")
            {
                dependency_depth = dependency_depth.saturating_sub(1);
            }
            depth = depth.saturating_sub(1);
        } else {
            let self_closing = inside.ends_with('/');
            let body = if self_closing {
                inside[..inside.len() - 1].trim_end()
            } else {
                inside
            };
            let split_idx = body
                .find(|c: char| c.is_ascii_whitespace() || c == '/')
                .unwrap_or(body.len());
            let raw_name = &body[..split_idx];
            let attrs = &body[split_idx..];
            let local = manifest_xml_local_name(raw_name);
            if local.is_empty() {
                return Err(AlError::parse(
                    "pe64::manifest",
                    "empty opening XML tag name in RT_MANIFEST",
                ));
            }

            if local.eq_ignore_ascii_case("assembly") {
                has_assembly_root = true;
            } else if local.eq_ignore_ascii_case("assemblyIdentity") && dependency_depth > 0 {
                if let (Some(name), Some(version)) = (
                    find_xml_attr(attrs, "name"),
                    find_xml_attr(attrs, "version"),
                ) {
                    if name.eq_ignore_ascii_case("Microsoft.Windows.Common-Controls")
                        && version_is_v6(&version)
                    {
                        common_controls_v6 = true;
                    }
                }
            } else if local.eq_ignore_ascii_case("requestedExecutionLevel") {
                if requested_execution_level.is_none() {
                    if let Some(level) = find_xml_attr(attrs, "level") {
                        requested_execution_level = RequestedExecutionLevel::parse(&level);
                    }
                }
            } else if local.eq_ignore_ascii_case("supportedOS")
                && supported_os_guids.len() < MAX_MANIFEST_SUPPORTED_OS
            {
                if let Some(id_val) = find_xml_attr(attrs, "Id") {
                    let trimmed = id_val.trim();
                    if !trimmed.is_empty()
                        && !supported_os_guids
                            .iter()
                            .any(|existing| existing.eq_ignore_ascii_case(trimmed))
                    {
                        supported_os_guids.push(trimmed.to_owned());
                    }
                }
            }

            if !self_closing {
                depth = depth.saturating_add(1);
                if depth > MAX_MANIFEST_XML_DEPTH {
                    return Err(AlError::parse(
                        "pe64::manifest",
                        format!(
                            "manifest XML nesting depth exceeds safety cap ({MAX_MANIFEST_XML_DEPTH})"
                        ),
                    ));
                }
                if local.eq_ignore_ascii_case("dependentAssembly")
                    || local.eq_ignore_ascii_case("dependency")
                {
                    dependency_depth = dependency_depth.saturating_add(1);
                }
                if let Some(kind) = ManifestTextTag::from_local_name(local) {
                    active_tag = Some((kind, gt + 1));
                }
            }
        }

        cursor = gt + 1;
    }

    if depth != 0 {
        return Err(AlError::parse(
            "pe64::manifest",
            format!("unclosed XML element(s) in RT_MANIFEST (remaining depth {depth})"),
        ));
    }

    let dpi_aware = dpi_aware_raw
        .as_deref()
        .and_then(parse_manifest_dpi_aware_bool);
    let dpi_awareness =
        resolve_manifest_dpi_awareness(dpi_awareness_raw.as_deref(), dpi_aware_raw.as_deref());
    let long_path_aware = long_path_aware_raw
        .as_deref()
        .and_then(parse_manifest_bool_value);

    Ok(DecodedManifest {
        dpi_aware,
        dpi_awareness,
        dpi_awareness_raw,
        dpi_aware_raw,
        common_controls_v6,
        requested_execution_level,
        long_path_aware,
        active_code_page,
        supported_os_guids,
        has_assembly_root,
    })
}

/// Extracts and decodes `RT_MANIFEST` (`24`) from a flat mapped PE64 buffer.
pub fn extract_decoded_manifest(
    image_bytes: &[u8],
    rsrc_rva: u32,
    rsrc_size: u32,
) -> Result<Option<DecodedManifest>, AlError> {
    let entries = list_resources_of_type(image_bytes, rsrc_rva, rsrc_size, RT_MANIFEST)?;
    let Some(entry) = select_preferred_manifest_entry(&entries) else {
        return Ok(None);
    };
    let data = crate::resources::read_resource_data(image_bytes, &entry.data)?;
    decode_manifest(data).map(Some)
}

/// Extracts and decodes `RT_MANIFEST` (`24`) from raw on-disk PE64 bytes.
pub fn extract_decoded_manifest_in_pe(
    bytes: &[u8],
    pe: &Pe64Image,
) -> Result<Option<DecodedManifest>, AlError> {
    let entries = list_resources_of_type_in_pe(bytes, pe, RT_MANIFEST)?;
    let Some(entry) = select_preferred_manifest_entry(&entries) else {
        return Ok(None);
    };
    let data = crate::resources::read_resource_data_in_pe(bytes, pe, &entry.data)?;
    decode_manifest(data).map(Some)
}

fn select_preferred_manifest_entry(
    entries: &[crate::resources::ResourceEntry],
) -> Option<&crate::resources::ResourceEntry> {
    use crate::resources::{
        ResourceId, CREATEPROCESS_MANIFEST_RESOURCE_ID, ISOLATIONAWARE_MANIFEST_RESOURCE_ID,
        ISOLATIONAWARE_NOSTATICIMPORT_MANIFEST_RESOURCE_ID,
    };
    for preferred in [
        CREATEPROCESS_MANIFEST_RESOURCE_ID,
        ISOLATIONAWARE_MANIFEST_RESOURCE_ID,
        ISOLATIONAWARE_NOSTATICIMPORT_MANIFEST_RESOURCE_ID,
    ] {
        if let Some(found) = entries
            .iter()
            .find(|e| matches!(e.res_name, ResourceId::Id(id) if id == preferred))
        {
            return Some(found);
        }
    }
    entries.first()
}

fn looks_like_utf16le_manifest(data: &[u8]) -> bool {
    if data.len() < 2 || data.len() % 2 != 0 {
        return false;
    }
    if data.len() >= 4 {
        data[0] != 0 && data[1] == 0 && data[2] != 0 && data[3] == 0
    } else {
        data[0] != 0 && data[1] == 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ManifestTextTag {
    DpiAwareness,
    DpiAware,
    LongPathAware,
    ActiveCodePage,
}

impl ManifestTextTag {
    fn from_local_name(name: &str) -> Option<Self> {
        if name.eq_ignore_ascii_case("dpiAwareness") {
            Some(Self::DpiAwareness)
        } else if name.eq_ignore_ascii_case("dpiAware") {
            Some(Self::DpiAware)
        } else if name.eq_ignore_ascii_case("longPathAware") {
            Some(Self::LongPathAware)
        } else if name.eq_ignore_ascii_case("activeCodePage") {
            Some(Self::ActiveCodePage)
        } else {
            None
        }
    }

    fn matches_local_name(self, name: &str) -> bool {
        Self::from_local_name(name) == Some(self)
    }
}

fn manifest_xml_local_name(raw_name: &str) -> &str {
    match raw_name.rsplit_once(':') {
        Some((_, local)) => local,
        None => raw_name,
    }
}

fn find_xml_tag_close_quoted(bytes: &[u8], start: usize) -> Result<usize, AlError> {
    let mut i = start;
    let mut quote: Option<u8> = None;
    while i < bytes.len() {
        let b = bytes[i];
        match quote {
            Some(q) => {
                if b == q {
                    quote = None;
                }
            }
            None => match b {
                b'"' | b'\'' => quote = Some(b),
                b'>' => return Ok(i),
                b'<' => {
                    return Err(AlError::parse(
                        "pe64::manifest",
                        "unexpected '<' inside XML tag in RT_MANIFEST",
                    ));
                }
                _ => {}
            },
        }
        i += 1;
    }
    Err(AlError::parse(
        "pe64::manifest",
        "unterminated XML tag in RT_MANIFEST",
    ))
}

fn strip_manifest_comments_and_cdata(raw: &str) -> Result<String, AlError> {
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(raw.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let rest = &bytes[i..];
        if rest.starts_with(b"<!--") {
            let body_start = i + 4;
            let Some(rel_end) = bytes[body_start..].windows(3).position(|w| w == b"-->") else {
                return Err(AlError::parse(
                    "pe64::manifest",
                    "unterminated XML comment inside manifest element text",
                ));
            };
            i = body_start + rel_end + 3;
        } else if rest.starts_with(b"<![CDATA[") {
            let body_start = i + 9;
            let Some(rel_end) = bytes[body_start..].windows(3).position(|w| w == b"]]>") else {
                return Err(AlError::parse(
                    "pe64::manifest",
                    "unterminated CDATA section inside manifest element text",
                ));
            };
            out.push_str(&raw[body_start..body_start + rel_end]);
            i = body_start + rel_end + 3;
        } else {
            let next_lt = bytes[i..]
                .iter()
                .position(|&b| b == b'<')
                .map_or(bytes.len(), |rel| i + rel);
            out.push_str(&raw[i..next_lt]);
            if next_lt == i {
                out.push('<');
                i += 1;
            } else {
                i = next_lt;
            }
        }
    }
    Ok(out)
}

fn find_xml_attr(attrs: &str, target_name: &str) -> Option<String> {
    let bytes = attrs.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let name_start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'=' {
            i += 1;
        }
        let name = &attrs[name_start..i];
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'=' {
            continue;
        }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            return None;
        }
        let quote = bytes[i];
        if quote != b'"' && quote != b'\'' {
            continue;
        }
        i += 1;
        let val_start = i;
        while i < bytes.len() && bytes[i] != quote {
            i += 1;
        }
        if i >= bytes.len() {
            return None;
        }
        let val = &attrs[val_start..i];
        i += 1;
        if manifest_xml_local_name(name).eq_ignore_ascii_case(target_name) {
            return Some(decode_xml_entities(val));
        }
    }
    None
}

fn decode_xml_entities(input: &str) -> String {
    if !input.contains('&') {
        return input.to_owned();
    }
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after_amp = &rest[amp + 1..];
        if let Some(semi) = after_amp.find(';') {
            let entity = &after_amp[..semi];
            match entity {
                "amp" => out.push('&'),
                "lt" => out.push('<'),
                "gt" => out.push('>'),
                "quot" => out.push('"'),
                "apos" => out.push('\''),
                _ => {
                    out.push('&');
                    out.push_str(entity);
                    out.push(';');
                }
            }
            rest = &after_amp[semi + 1..];
        } else {
            out.push('&');
            out.push_str(after_amp);
            return out;
        }
    }
    out.push_str(rest);
    out
}

fn version_is_v6(version: &str) -> bool {
    let trimmed = version.trim();
    if trimmed == "6" {
        return true;
    }
    trimmed.starts_with("6.")
}

fn parse_manifest_bool_value(raw: &str) -> Option<bool> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("true") {
        Some(true)
    } else if trimmed.eq_ignore_ascii_case("false") {
        Some(false)
    } else {
        None
    }
}

fn parse_manifest_dpi_aware_bool(raw: &str) -> Option<bool> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("true")
        || trimmed.eq_ignore_ascii_case("true/pm")
        || trimmed.eq_ignore_ascii_case("per monitor")
        || trimmed.eq_ignore_ascii_case("permonitor")
        || trimmed.eq_ignore_ascii_case("true/pmv2")
    {
        Some(true)
    } else if trimmed.eq_ignore_ascii_case("false") {
        Some(false)
    } else {
        None
    }
}

fn resolve_manifest_dpi_awareness(
    dpi_awareness_raw: Option<&str>,
    dpi_aware_raw: Option<&str>,
) -> DpiAwareness {
    if let Some(raw) = dpi_awareness_raw {
        for token in raw.split(',') {
            let clean = token.trim();
            if clean.eq_ignore_ascii_case("PerMonitorV2") {
                return DpiAwareness::PerMonitorV2;
            } else if clean.eq_ignore_ascii_case("PerMonitor") {
                return DpiAwareness::PerMonitor;
            } else if clean.eq_ignore_ascii_case("System") {
                return DpiAwareness::System;
            } else if clean.eq_ignore_ascii_case("Unaware") {
                return DpiAwareness::Unaware;
            }
        }
    }
    if let Some(raw) = dpi_aware_raw {
        let clean = raw.trim();
        if clean.eq_ignore_ascii_case("true/pmv2") {
            return DpiAwareness::PerMonitorV2;
        } else if clean.eq_ignore_ascii_case("true/pm")
            || clean.eq_ignore_ascii_case("per monitor")
            || clean.eq_ignore_ascii_case("permonitor")
        {
            return DpiAwareness::PerMonitor;
        } else if clean.eq_ignore_ascii_case("true") {
            return DpiAwareness::System;
        } else if clean.eq_ignore_ascii_case("false") {
            return DpiAwareness::Unaware;
        }
    }
    DpiAwareness::Unknown
}

// ---------------------------------------------------------------------------
// RT_BITMAP (type 2): DIB decoder (1/4/8/24/32-bpp BI_RGB & BI_BITFIELDS)
// ---------------------------------------------------------------------------

/// Decoded Win32 `RT_BITMAP` (`2`) Device-Independent Bitmap converted to RGBA8.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedBitmap {
    /// Image width in pixels (`1..=MAX_BITMAP_WIDTH`).
    pub width: u32,
    /// Image height in pixels (`1..=MAX_BITMAP_HEIGHT`).
    pub height: u32,
    /// `true` when `biHeight < 0` (top-down row order in source DIB).
    pub top_down: bool,
    /// Source bits per pixel (`1`, `4`, `8`, `24`, or `32`).
    pub bit_count: u16,
    /// Source compression code (`BI_RGB` = 0 or `BI_BITFIELDS` = 3).
    pub compression: u32,
    /// Source DIB header size (`40`, `108`, or `124` bytes).
    pub header_size: u32,
    /// Number of color palette entries parsed from the DIB header.
    pub colors_used: u32,
    /// Red channel bit mask when `compression == BI_BITFIELDS` (0 for `BI_RGB`).
    pub red_mask: u32,
    /// Green channel bit mask when `compression == BI_BITFIELDS` (0 for `BI_RGB`).
    pub green_mask: u32,
    /// Blue channel bit mask when `compression == BI_BITFIELDS` (0 for `BI_RGB`).
    pub blue_mask: u32,
    /// Alpha channel bit mask for V4/V5 `BI_BITFIELDS` (0 otherwise).
    pub alpha_mask: u32,
    /// Validated top-down RGBA8 pixel buffer of length `width * height * 4`.
    pub pixels_rgba8: Vec<u8>,
}

#[derive(Clone, Copy)]
struct BitfieldChannel {
    mask: u32,
    shift: u32,
    max_val: u32,
}

impl BitfieldChannel {
    fn from_mask(mask: u32, label: &str) -> Result<Self, AlError> {
        if mask == 0 {
            return Err(AlError::parse(
                "pe64::bitmap",
                format!("BI_BITFIELDS {label} mask must be non-zero"),
            ));
        }
        let shift = mask.trailing_zeros();
        let shifted = mask >> shift;
        let ones = shifted.count_ones();
        if ones == 0 || ones > 32 {
            return Err(AlError::parse(
                "pe64::bitmap",
                format!("BI_BITFIELDS {label} mask bit width out of range"),
            ));
        }
        let expected = ((1u64 << ones) - 1) as u32;
        if shifted != expected {
            return Err(AlError::parse(
                "pe64::bitmap",
                format!("BI_BITFIELDS {label} mask 0x{mask:08x} is non-contiguous"),
            ));
        }
        Ok(Self {
            mask,
            shift,
            max_val: expected,
        })
    }

    fn extract_u8(self, pixel: u32) -> u8 {
        let raw = (pixel & self.mask) >> self.shift;
        if self.max_val == 255 {
            raw as u8
        } else {
            ((u64::from(raw) * 255 + u64::from(self.max_val) / 2) / u64::from(self.max_val)) as u8
        }
    }
}

/// Decodes a Win32 `RT_BITMAP` (`2`) DIB resource (`BITMAPINFOHEADER` 40B, `BITMAPV4HEADER`
/// 108B, or `BITMAPV5HEADER` 124B) for 1/4/8/24/32-bpp `BI_RGB` and `BI_BITFIELDS` formats
/// into a validated top-down RGBA8 buffer.
///
/// For 32-bpp `BI_RGB` DIBs, output alpha is set to `255` because the fourth byte is reserved
/// (`rgbReserved`) in the Win32 DIB specification. For `BI_BITFIELDS`, output alpha is decoded
/// from `alpha_mask` when non-zero (V4/V5 headers) and set to `255` when `alpha_mask == 0`.
pub fn decode_bitmap(data: &[u8]) -> Result<DecodedBitmap, AlError> {
    if data.len() < BITMAPINFOHEADER_SIZE {
        return Err(AlError::parse(
            "pe64::bitmap",
            format!(
                "RT_BITMAP length {} smaller than {BITMAPINFOHEADER_SIZE}-byte BITMAPINFOHEADER",
                data.len()
            ),
        ));
    }

    let header_size = read_u32_le(data, 0)?;
    let header_len = match header_size as usize {
        BITMAPINFOHEADER_SIZE => BITMAPINFOHEADER_SIZE,
        BITMAPV4HEADER_SIZE => BITMAPV4HEADER_SIZE,
        BITMAPV5HEADER_SIZE => BITMAPV5HEADER_SIZE,
        other => {
            return Err(AlError::parse(
                "pe64::bitmap",
                format!("unsupported DIB header size {other} (expected 40, 108, or 124)"),
            ));
        }
    };
    if header_len > data.len() {
        return Err(AlError::parse(
            "pe64::bitmap",
            format!(
                "DIB header size {header_len} exceeds payload length {}",
                data.len()
            ),
        ));
    }

    let raw_width = read_i32_le(data, 4)?;
    let raw_height = read_i32_le(data, 8)?;
    let planes = read_u16_le(data, 12)?;
    let bit_count = read_u16_le(data, 14)?;
    let compression = read_u32_le(data, 16)?;
    let raw_clr_used = read_u32_le(data, 32)?;

    if raw_width <= 0 {
        return Err(AlError::parse(
            "pe64::bitmap",
            format!("DIB width {raw_width} must be positive"),
        ));
    }
    let width = raw_width as u32;
    if width > MAX_BITMAP_WIDTH {
        return Err(AlError::parse(
            "pe64::bitmap",
            format!("DIB width {width} exceeds safety cap ({MAX_BITMAP_WIDTH})"),
        ));
    }
    if raw_height == 0 || raw_height == i32::MIN {
        return Err(AlError::parse(
            "pe64::bitmap",
            format!("invalid DIB height {raw_height}"),
        ));
    }
    let top_down = raw_height < 0;
    let height = raw_height.unsigned_abs();
    if height > MAX_BITMAP_HEIGHT {
        return Err(AlError::parse(
            "pe64::bitmap",
            format!("DIB height {height} exceeds safety cap ({MAX_BITMAP_HEIGHT})"),
        ));
    }
    if planes != 1 {
        return Err(AlError::parse(
            "pe64::bitmap",
            format!("invalid DIB plane count {planes} (expected 1)"),
        ));
    }
    if !matches!(bit_count, 1 | 4 | 8 | 24 | 32) {
        return Err(AlError::parse(
            "pe64::bitmap",
            format!("unsupported DIB bit count {bit_count} (expected 1, 4, 8, 24, or 32)"),
        ));
    }

    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| AlError::parse("pe64::bitmap", "DIB pixel count overflow"))?;
    if pixel_count > MAX_BITMAP_PIXELS {
        return Err(AlError::parse(
            "pe64::bitmap",
            format!("DIB pixel count {pixel_count} exceeds safety cap ({MAX_BITMAP_PIXELS})"),
        ));
    }
    let rgba_len = pixel_count
        .checked_mul(4)
        .ok_or_else(|| AlError::parse("pe64::bitmap", "DIB RGBA8 buffer size overflow"))?;

    let mut cursor = header_len;
    let (red_mask, green_mask, blue_mask, alpha_mask, bitfields) = match compression {
        BI_RGB => (0, 0, 0, 0, None),
        BI_BITFIELDS => {
            if bit_count != 32 {
                return Err(AlError::parse(
                    "pe64::bitmap",
                    format!("BI_BITFIELDS unsupported for {bit_count}-bpp DIB (expected 32-bpp)"),
                ));
            }
            let (r_mask, g_mask, b_mask, a_mask) = if header_len >= BITMAPV4HEADER_SIZE {
                (
                    read_u32_le(data, 40)?,
                    read_u32_le(data, 44)?,
                    read_u32_le(data, 48)?,
                    read_u32_le(data, 52)?,
                )
            } else {
                let r = read_u32_advance(data, &mut cursor, "pe64::bitmap")?;
                let g = read_u32_advance(data, &mut cursor, "pe64::bitmap")?;
                let b = read_u32_advance(data, &mut cursor, "pe64::bitmap")?;
                (r, g, b, 0)
            };
            let r_ch = BitfieldChannel::from_mask(r_mask, "red")?;
            let g_ch = BitfieldChannel::from_mask(g_mask, "green")?;
            let b_ch = BitfieldChannel::from_mask(b_mask, "blue")?;
            if (r_mask & g_mask) != 0 || (r_mask & b_mask) != 0 || (g_mask & b_mask) != 0 {
                return Err(AlError::parse(
                    "pe64::bitmap",
                    "BI_BITFIELDS RGB channel masks overlap",
                ));
            }
            let a_ch = if a_mask != 0 {
                if (a_mask & (r_mask | g_mask | b_mask)) != 0 {
                    return Err(AlError::parse(
                        "pe64::bitmap",
                        "BI_BITFIELDS alpha mask overlaps RGB channel masks",
                    ));
                }
                Some(BitfieldChannel::from_mask(a_mask, "alpha")?)
            } else {
                None
            };
            (
                r_mask,
                g_mask,
                b_mask,
                a_mask,
                Some((r_ch, g_ch, b_ch, a_ch)),
            )
        }
        other => {
            return Err(AlError::parse(
                "pe64::bitmap",
                format!("unsupported DIB compression {other} (expected BI_RGB or BI_BITFIELDS)"),
            ));
        }
    };

    let palette_entries = if bit_count <= 8 {
        let max_entries = 1u32 << u32::from(bit_count);
        if raw_clr_used == 0 {
            max_entries
        } else if raw_clr_used <= max_entries {
            raw_clr_used
        } else {
            return Err(AlError::parse(
                "pe64::bitmap",
                format!(
                    "DIB palette count {raw_clr_used} exceeds maximum {max_entries} for {bit_count}-bpp"
                ),
            ));
        }
    } else if raw_clr_used <= 256 {
        raw_clr_used
    } else {
        return Err(AlError::parse(
            "pe64::bitmap",
            format!("DIB optional palette count {raw_clr_used} exceeds safety cap (256)"),
        ));
    };

    let palette_bytes = (palette_entries as usize)
        .checked_mul(4)
        .ok_or_else(|| AlError::parse("pe64::bitmap", "DIB palette byte size overflow"))?;
    let palette_end = cursor
        .checked_add(palette_bytes)
        .ok_or_else(|| AlError::parse("pe64::bitmap", "DIB palette offset overflow"))?;
    let palette_slice = data.get(cursor..palette_end).ok_or_else(|| {
        AlError::parse(
            "pe64::bitmap",
            format!(
                "DIB palette ({palette_bytes} bytes) exceeds payload length {}",
                data.len()
            ),
        )
    })?;
    cursor = palette_end;

    let row_bits = u64::from(width)
        .checked_mul(u64::from(bit_count))
        .ok_or_else(|| AlError::parse("pe64::bitmap", "DIB row bit width overflow"))?;
    let stride_u64 = row_bits
        .checked_add(31)
        .map(|v| (v / 32) * 4)
        .ok_or_else(|| AlError::parse("pe64::bitmap", "DIB row stride overflow"))?;
    let stride = usize::try_from(stride_u64)
        .map_err(|_| AlError::parse("pe64::bitmap", "DIB row stride overflows usize"))?;
    let total_pixel_bytes = stride
        .checked_mul(height as usize)
        .ok_or_else(|| AlError::parse("pe64::bitmap", "DIB pixel data size overflow"))?;
    let pixels_end = cursor
        .checked_add(total_pixel_bytes)
        .ok_or_else(|| AlError::parse("pe64::bitmap", "DIB pixel data offset overflow"))?;
    let src_pixels = data.get(cursor..pixels_end).ok_or_else(|| {
        AlError::parse(
            "pe64::bitmap",
            format!(
                "DIB pixel array ({total_pixel_bytes} bytes) exceeds payload length {}",
                data.len()
            ),
        )
    })?;

    let mut out = crate::try_alloc_zeroed(rgba_len, "pe64::bitmap", "decoded RGBA8 bitmap")?;
    let w = width as usize;
    let h = height as usize;

    for src_y in 0..h {
        let dst_y = if top_down { src_y } else { h - 1 - src_y };
        let src_row = &src_pixels[src_y * stride..(src_y + 1) * stride];
        let dst_row = &mut out[dst_y * w * 4..(dst_y + 1) * w * 4];

        match bit_count {
            1 => {
                for x in 0..w {
                    let idx = usize::from((src_row[x >> 3] >> (7 - (x & 7))) & 0x01);
                    write_palette_rgba(
                        palette_slice,
                        idx,
                        palette_entries as usize,
                        &mut dst_row[x * 4..x * 4 + 4],
                    )?;
                }
            }
            4 => {
                for x in 0..w {
                    let byte = src_row[x >> 1];
                    let idx = if (x & 1) == 0 {
                        usize::from((byte >> 4) & 0x0F)
                    } else {
                        usize::from(byte & 0x0F)
                    };
                    write_palette_rgba(
                        palette_slice,
                        idx,
                        palette_entries as usize,
                        &mut dst_row[x * 4..x * 4 + 4],
                    )?;
                }
            }
            8 => {
                for x in 0..w {
                    let idx = usize::from(src_row[x]);
                    write_palette_rgba(
                        palette_slice,
                        idx,
                        palette_entries as usize,
                        &mut dst_row[x * 4..x * 4 + 4],
                    )?;
                }
            }
            24 => {
                for x in 0..w {
                    let src_off = x * 3;
                    let dst_off = x * 4;
                    dst_row[dst_off] = src_row[src_off + 2];
                    dst_row[dst_off + 1] = src_row[src_off + 1];
                    dst_row[dst_off + 2] = src_row[src_off];
                    dst_row[dst_off + 3] = 255;
                }
            }
            32 => {
                if let Some((r_ch, g_ch, b_ch, a_ch)) = bitfields {
                    for x in 0..w {
                        let src_off = x * 4;
                        let pixel = u32::from_le_bytes([
                            src_row[src_off],
                            src_row[src_off + 1],
                            src_row[src_off + 2],
                            src_row[src_off + 3],
                        ]);
                        dst_row[src_off] = r_ch.extract_u8(pixel);
                        dst_row[src_off + 1] = g_ch.extract_u8(pixel);
                        dst_row[src_off + 2] = b_ch.extract_u8(pixel);
                        dst_row[src_off + 3] = a_ch.map_or(255, |ch| ch.extract_u8(pixel));
                    }
                } else {
                    for x in 0..w {
                        let src_off = x * 4;
                        dst_row[src_off] = src_row[src_off + 2];
                        dst_row[src_off + 1] = src_row[src_off + 1];
                        dst_row[src_off + 2] = src_row[src_off];
                        dst_row[src_off + 3] = 255;
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    Ok(DecodedBitmap {
        width,
        height,
        top_down,
        bit_count,
        compression,
        header_size,
        colors_used: palette_entries,
        red_mask,
        green_mask,
        blue_mask,
        alpha_mask,
        pixels_rgba8: out,
    })
}

fn write_palette_rgba(
    palette_slice: &[u8],
    index: usize,
    palette_len: usize,
    dst: &mut [u8],
) -> Result<(), AlError> {
    if index >= palette_len {
        return Err(AlError::parse(
            "pe64::bitmap",
            format!("DIB palette index {index} out of bounds for {palette_len}-entry palette"),
        ));
    }
    let off = index * 4;
    dst[0] = palette_slice[off + 2];
    dst[1] = palette_slice[off + 1];
    dst[2] = palette_slice[off];
    dst[3] = 255;
    Ok(())
}

// ---------------------------------------------------------------------------
// RT_ACCELERATOR (type 9): ACCELTABLEENTRY table decoder
// ---------------------------------------------------------------------------

/// A single decoded Win32 `ACCELTABLEENTRY` record from an `RT_ACCELERATOR` (`9`) resource.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedAccelerator {
    /// Raw modifier and sentinel flags (`fFlags`).
    pub flags: u16,
    /// ASCII character code or virtual-key code (`wAnsi`).
    pub key: u16,
    /// Command identifier sent when the accelerator is triggered (`wId`).
    pub id: u16,
    /// Trailing 16-bit alignment padding field (`padding`).
    pub padding: u16,
}

impl DecodedAccelerator {
    /// Returns `true` when `FVIRTKEY` is set.
    #[must_use]
    pub const fn is_virt_key(self) -> bool {
        (self.flags & FVIRTKEY) != 0
    }

    /// Returns `true` when `FNOINVERT` is set.
    #[must_use]
    pub const fn is_no_invert(self) -> bool {
        (self.flags & FNOINVERT) != 0
    }

    /// Returns `true` when `FSHIFT` is set.
    #[must_use]
    pub const fn is_shift(self) -> bool {
        (self.flags & FSHIFT) != 0
    }

    /// Returns `true` when `FCONTROL` is set.
    #[must_use]
    pub const fn is_control(self) -> bool {
        (self.flags & FCONTROL) != 0
    }

    /// Returns `true` when `FALT` is set.
    #[must_use]
    pub const fn is_alt(self) -> bool {
        (self.flags & FALT) != 0
    }

    /// Returns `true` when `FEND` is set (last entry in table).
    #[must_use]
    pub const fn is_end(self) -> bool {
        (self.flags & FEND) != 0
    }
}

/// Decodes a Win32 `RT_ACCELERATOR` (`9`) resource table of 8-byte `ACCELTABLEENTRY` records,
/// stopping at the first entry with `FEND` set and rejecting empty, unaligned, unterminated,
/// or oversized tables.
pub fn decode_accelerator_table(data: &[u8]) -> Result<Vec<DecodedAccelerator>, AlError> {
    if data.is_empty() {
        return Err(AlError::parse(
            "pe64::accelerator",
            "empty RT_ACCELERATOR payload",
        ));
    }
    if data.len() % ACCELTABLEENTRY_SIZE != 0 {
        return Err(AlError::parse(
            "pe64::accelerator",
            format!(
                "RT_ACCELERATOR length {} is not a multiple of {ACCELTABLEENTRY_SIZE} bytes",
                data.len()
            ),
        ));
    }

    let total_records = data.len() / ACCELTABLEENTRY_SIZE;
    if total_records > MAX_ACCELERATOR_ENTRIES {
        return Err(AlError::parse(
            "pe64::accelerator",
            format!(
                "RT_ACCELERATOR record count {total_records} exceeds safety cap ({MAX_ACCELERATOR_ENTRIES})"
            ),
        ));
    }

    let mut entries = Vec::with_capacity(total_records.min(64));
    let mut cursor = 0usize;
    let mut terminated = false;

    for _ in 0..total_records {
        let flags = read_u16_advance(data, &mut cursor, "pe64::accelerator")?;
        let key = read_u16_advance(data, &mut cursor, "pe64::accelerator")?;
        let id = read_u16_advance(data, &mut cursor, "pe64::accelerator")?;
        let padding = read_u16_advance(data, &mut cursor, "pe64::accelerator")?;
        let entry = DecodedAccelerator {
            flags,
            key,
            id,
            padding,
        };
        entries.push(entry);
        if entry.is_end() {
            terminated = true;
            break;
        }
    }

    if !terminated {
        return Err(AlError::parse(
            "pe64::accelerator",
            "RT_ACCELERATOR table ended without FEND terminator",
        ));
    }

    Ok(entries)
}

// ---------------------------------------------------------------------------
// Low-level checked binary readers
// ---------------------------------------------------------------------------

fn align4_checked(offset: usize, subsystem: &'static str) -> Result<usize, AlError> {
    offset
        .checked_add(3)
        .map(|v| v & !3)
        .ok_or_else(|| AlError::parse(subsystem, "4-byte alignment offset overflow"))
}

fn read_u8_advance(
    bytes: &[u8],
    cursor: &mut usize,
    subsystem: &'static str,
) -> Result<u8, AlError> {
    let val = *bytes
        .get(*cursor)
        .ok_or_else(|| AlError::parse(subsystem, "unexpected EOF reading u8"))?;
    *cursor += 1;
    Ok(val)
}

fn read_u16_le(bytes: &[u8], offset: usize) -> Result<u16, AlError> {
    let end = offset
        .checked_add(2)
        .ok_or_else(|| AlError::parse("pe64::resources", "u16 offset overflow"))?;
    let s = bytes
        .get(offset..end)
        .ok_or_else(|| AlError::parse("pe64::resources", "unexpected EOF reading u16"))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_i16_le(bytes: &[u8], offset: usize) -> Result<i16, AlError> {
    read_u16_le(bytes, offset).map(|v| v as i16)
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, AlError> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| AlError::parse("pe64::resources", "u32 offset overflow"))?;
    let s = bytes
        .get(offset..end)
        .ok_or_else(|| AlError::parse("pe64::resources", "unexpected EOF reading u32"))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_i32_le(bytes: &[u8], offset: usize) -> Result<i32, AlError> {
    read_u32_le(bytes, offset).map(|v| v as i32)
}

fn read_u16_advance(
    bytes: &[u8],
    cursor: &mut usize,
    subsystem: &'static str,
) -> Result<u16, AlError> {
    let end = cursor
        .checked_add(2)
        .ok_or_else(|| AlError::parse(subsystem, "u16 offset overflow"))?;
    let s = bytes
        .get(*cursor..end)
        .ok_or_else(|| AlError::parse(subsystem, "unexpected EOF reading u16"))?;
    *cursor = end;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_advance(
    bytes: &[u8],
    cursor: &mut usize,
    subsystem: &'static str,
) -> Result<u32, AlError> {
    let end = cursor
        .checked_add(4)
        .ok_or_else(|| AlError::parse(subsystem, "u32 offset overflow"))?;
    let s = bytes
        .get(*cursor..end)
        .ok_or_else(|| AlError::parse(subsystem, "unexpected EOF reading u32"))?;
    *cursor = end;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_bytes_slice(
    bytes: &[u8],
    cursor: &mut usize,
    len: usize,
    subsystem: &'static str,
) -> Result<Vec<u8>, AlError> {
    let end = cursor
        .checked_add(len)
        .ok_or_else(|| AlError::parse(subsystem, "byte slice length overflow"))?;
    let slice = bytes
        .get(*cursor..end)
        .ok_or_else(|| AlError::parse(subsystem, "unexpected EOF reading variable byte payload"))?;
    *cursor = end;
    Ok(slice.to_vec())
}

fn read_utf16_nul_str(
    bytes: &[u8],
    cursor: &mut usize,
    subsystem: &'static str,
    max_units: usize,
) -> Result<String, AlError> {
    let mut units = Vec::new();
    for _ in 0..max_units {
        let unit = read_u16_advance(bytes, cursor, subsystem)?;
        if unit == 0 {
            return String::from_utf16(&units)
                .map_err(|_| AlError::parse(subsystem, "invalid UTF-16LE sequence"));
        }
        units.push(unit);
    }
    Err(AlError::parse(
        subsystem,
        format!("UTF-16LE string exceeds safety cap ({max_units} code units)"),
    ))
}

fn decode_utf16le_exact(raw: &[u8], subsystem: &'static str) -> Result<String, AlError> {
    if raw.len() % 2 != 0 {
        return Err(AlError::parse(
            subsystem,
            "odd byte count in UTF-16LE string slice",
        ));
    }
    let mut units = Vec::with_capacity(raw.len() / 2);
    for chunk in raw.chunks_exact(2) {
        units.push(u16::from_le_bytes([chunk[0], chunk[1]]));
    }
    String::from_utf16(&units).map_err(|_| AlError::parse(subsystem, "invalid UTF-16LE sequence"))
}

fn decode_utf16le_trim_nul(raw: &[u8], subsystem: &'static str) -> Result<String, AlError> {
    if raw.len() % 2 != 0 {
        return Err(AlError::parse(
            subsystem,
            "odd byte count in UTF-16LE string value",
        ));
    }
    let mut units = Vec::with_capacity(raw.len() / 2);
    for chunk in raw.chunks_exact(2) {
        units.push(u16::from_le_bytes([chunk[0], chunk[1]]));
    }
    while units.last() == Some(&0) {
        units.pop();
    }
    String::from_utf16(&units).map_err(|_| AlError::parse(subsystem, "invalid UTF-16LE sequence"))
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resources::{
        IMAGE_RESOURCE_DATA_IS_DIRECTORY, LANG_EN_US, RT_DIALOG, RT_GROUP_ICON, RT_ICON, RT_MENU,
        VFT_APP, VOS_NT_WINDOWS32, VS_FFI_SIGNATURE, VS_FF_PRERELEASE,
    };

    fn push_utf16_nul(out: &mut Vec<u8>, s: &str) {
        for u in s.encode_utf16() {
            out.extend_from_slice(&u.to_le_bytes());
        }
        out.extend_from_slice(&0u16.to_le_bytes());
    }

    fn align4(out: &mut Vec<u8>) {
        while out.len() % 4 != 0 {
            out.push(0);
        }
    }

    #[test]
    fn parses_standard_dialog_template_with_font_and_aligned_controls() {
        let mut buf = Vec::new();
        // Standard DLGTEMPLATE header
        buf.extend_from_slice(&(0x80C8_0080u32 | DS_SETFONT).to_le_bytes()); // style
        buf.extend_from_slice(&0x0000_0004u32.to_le_bytes()); // exStyle
        buf.extend_from_slice(&2u16.to_le_bytes()); // cdit = 2 controls
        buf.extend_from_slice(&10i16.to_le_bytes());
        buf.extend_from_slice(&20i16.to_le_bytes());
        buf.extend_from_slice(&240i16.to_le_bytes());
        buf.extend_from_slice(&140i16.to_le_bytes());
        // menu: ordinal 101
        buf.extend_from_slice(&0xFFFFu16.to_le_bytes());
        buf.extend_from_slice(&101u16.to_le_bytes());
        // class: default (0)
        buf.extend_from_slice(&0u16.to_le_bytes());
        // title: "About"
        push_utf16_nul(&mut buf, "About");
        // font: 9pt "MS Shell Dlg"
        buf.extend_from_slice(&9u16.to_le_bytes());
        push_utf16_nul(&mut buf, "MS Shell Dlg");

        // Control 0 (DWORD aligned): Button "OK" with odd-length creation data (3 bytes)
        align4(&mut buf);
        buf.extend_from_slice(&0x5001_0001u32.to_le_bytes()); // style
        buf.extend_from_slice(&0u32.to_le_bytes()); // exStyle
        buf.extend_from_slice(&180i16.to_le_bytes());
        buf.extend_from_slice(&110i16.to_le_bytes());
        buf.extend_from_slice(&50i16.to_le_bytes());
        buf.extend_from_slice(&14i16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes()); // IDOK
        buf.extend_from_slice(&0xFFFFu16.to_le_bytes());
        buf.extend_from_slice(&DLG_CTRL_BUTTON.to_le_bytes());
        push_utf16_nul(&mut buf, "OK");
        buf.extend_from_slice(&3u16.to_le_bytes());
        buf.extend_from_slice(&[0x11, 0x22, 0x33]);

        // Control 1 (must align past odd-length creation data!): Static with icon ordinal 200
        align4(&mut buf);
        buf.extend_from_slice(&0x5000_0003u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&12i16.to_le_bytes());
        buf.extend_from_slice(&12i16.to_le_bytes());
        buf.extend_from_slice(&20i16.to_le_bytes());
        buf.extend_from_slice(&20i16.to_le_bytes());
        buf.extend_from_slice(&1000u16.to_le_bytes());
        buf.extend_from_slice(&0xFFFFu16.to_le_bytes());
        buf.extend_from_slice(&DLG_CTRL_STATIC.to_le_bytes());
        buf.extend_from_slice(&0xFFFFu16.to_le_bytes());
        buf.extend_from_slice(&200u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());

        let dlg = parse_dialog_template(&buf).expect("parse standard dialog");
        assert!(!dlg.is_extended);
        assert_eq!(dlg.dlg_ver, 0);
        assert_eq!((dlg.x, dlg.y, dlg.cx, dlg.cy), (10, 20, 240, 140));
        assert_eq!(dlg.menu, DialogOrOrd::Ordinal(101));
        assert_eq!(dlg.window_class, DialogOrOrd::None);
        assert_eq!(dlg.title, "About");
        let font = dlg.font.expect("font present");
        assert_eq!(font.point_size, 9);
        assert_eq!(font.typeface, "MS Shell Dlg");
        assert_eq!(font.weight, None);

        assert_eq!(dlg.items.len(), 2);
        assert_eq!(dlg.items[0].id, 1);
        assert_eq!(
            dlg.items[0].window_class.standard_control_class(),
            Some("Button")
        );
        assert_eq!(dlg.items[0].title, DialogOrOrd::Name("OK".to_owned()));
        assert_eq!(dlg.items[0].creation_data, vec![0x11, 0x22, 0x33]);

        assert_eq!(dlg.items[1].id, 1000);
        assert_eq!(
            dlg.items[1].window_class.standard_control_class(),
            Some("Static")
        );
        assert_eq!(dlg.items[1].title, DialogOrOrd::Ordinal(200));
        assert!(dlg.items[1].creation_data.is_empty());
    }

    #[test]
    fn parses_extended_dialog_template_ex() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&1u16.to_le_bytes()); // dlgVer
        buf.extend_from_slice(&0xFFFFu16.to_le_bytes()); // signature
        buf.extend_from_slice(&42u32.to_le_bytes()); // helpID
        buf.extend_from_slice(&0x0000_0008u32.to_le_bytes()); // exStyle
        buf.extend_from_slice(&(0x80C8_0080u32 | DS_SHELLFONT).to_le_bytes()); // style
        buf.extend_from_slice(&1u16.to_le_bytes()); // cDlgItems
        buf.extend_from_slice(&0i16.to_le_bytes());
        buf.extend_from_slice(&0i16.to_le_bytes());
        buf.extend_from_slice(&300i16.to_le_bytes());
        buf.extend_from_slice(&200i16.to_le_bytes());
        push_utf16_nul(&mut buf, "MAIN_MENU"); // named menu
        push_utf16_nul(&mut buf, "CustomDlgClass"); // named class
        push_utf16_nul(&mut buf, "Preferences");
        // Font (ex)
        buf.extend_from_slice(&10u16.to_le_bytes()); // pointsize
        buf.extend_from_slice(&700u16.to_le_bytes()); // weight (bold)
        buf.push(1); // italic
        buf.push(1); // charset
        push_utf16_nul(&mut buf, "Segoe UI");

        align4(&mut buf);
        buf.extend_from_slice(&99u32.to_le_bytes()); // item helpID
        buf.extend_from_slice(&0x200u32.to_le_bytes()); // exStyle
        buf.extend_from_slice(&0x5081_0000u32.to_le_bytes()); // style
        buf.extend_from_slice(&14i16.to_le_bytes());
        buf.extend_from_slice(&16i16.to_le_bytes());
        buf.extend_from_slice(&120i16.to_le_bytes());
        buf.extend_from_slice(&14i16.to_le_bytes());
        buf.extend_from_slice(&0x0001_2345u32.to_le_bytes()); // full 32-bit ID
        buf.extend_from_slice(&0xFFFFu16.to_le_bytes());
        buf.extend_from_slice(&DLG_CTRL_EDIT.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes()); // empty title
        buf.extend_from_slice(&0u16.to_le_bytes()); // extraCount

        let dlg = parse_dialog_template(&buf).expect("parse extended dialog");
        assert!(dlg.is_extended);
        assert_eq!(dlg.dlg_ver, 1);
        assert_eq!(dlg.help_id, 42);
        assert_eq!(dlg.menu, DialogOrOrd::Name("MAIN_MENU".to_owned()));
        assert_eq!(
            dlg.window_class,
            DialogOrOrd::Name("CustomDlgClass".to_owned())
        );
        assert_eq!(dlg.title, "Preferences");
        let font = dlg.font.expect("font present");
        assert_eq!(font.weight, Some(700));
        assert_eq!(font.italic, Some(true));
        assert_eq!(font.charset, Some(1));
        assert_eq!(font.typeface, "Segoe UI");
        assert_eq!(dlg.items.len(), 1);
        assert_eq!(dlg.items[0].help_id, 99);
        assert_eq!(dlg.items[0].id, 0x0001_2345);
        assert_eq!(
            dlg.items[0].window_class.standard_control_class(),
            Some("Edit")
        );
    }

    #[test]
    fn parses_string_table_blocks_and_maps_ids() {
        assert_eq!(string_table_location(0), (1, 0));
        assert_eq!(string_table_location(15), (1, 15));
        assert_eq!(string_table_location(16), (2, 0));
        assert_eq!(string_table_location(105), (7, 9));
        assert_eq!(string_table_location(u16::MAX), (4096, 15));

        let mut block = Vec::new();
        for idx in 0..16 {
            let s = match idx {
                0 => "Open",
                9 => "Ready \u{2713}",
                _ => "",
            };
            let units: Vec<u16> = s.encode_utf16().collect();
            block.extend_from_slice(&(units.len() as u16).to_le_bytes());
            for u in units {
                block.extend_from_slice(&u.to_le_bytes());
            }
        }
        // Trailing alignment padding
        block.extend_from_slice(&[0u8; 2]);

        let parsed = parse_string_table_block(7, &block).expect("parse block 7");
        assert_eq!(parsed.get_index(0), Some("Open"));
        assert_eq!(parsed.get_index(1), None);
        assert_eq!(parsed.get_id(105), Some("Ready \u{2713}"));
        assert_eq!(parsed.get_id(1), None);
        assert_eq!(
            parse_string_table_entry(&block, 9).unwrap(),
            "Ready \u{2713}"
        );
        assert!(parse_string_table_block(0, &block).is_err());
    }

    fn build_version_node(key: &str, w_type: u16, value: &[u8], children: &[Vec<u8>]) -> Vec<u8> {
        let mut node = Vec::new();
        node.extend_from_slice(&0u16.to_le_bytes()); // wLength placeholder
        let val_len = if w_type == 1 {
            value.len() / 2
        } else {
            value.len()
        };
        node.extend_from_slice(&(val_len as u16).to_le_bytes());
        node.extend_from_slice(&w_type.to_le_bytes());
        push_utf16_nul(&mut node, key);
        align4(&mut node);
        node.extend_from_slice(value);
        if !children.is_empty() {
            align4(&mut node);
            for (i, ch) in children.iter().enumerate() {
                node.extend_from_slice(ch);
                if i + 1 < children.len() {
                    align4(&mut node);
                }
            }
        }
        let len = node.len() as u16;
        node[0..2].copy_from_slice(&len.to_le_bytes());
        node
    }

    fn utf16_nul_bytes(s: &str) -> Vec<u8> {
        let mut v = Vec::new();
        push_utf16_nul(&mut v, s);
        v
    }

    #[test]
    fn parses_full_rt_version_with_string_file_info_and_translations() {
        let s1 = build_version_node("CompanyName", 1, &utf16_nul_bytes("AnotherLayer"), &[]);
        let s2 = build_version_node("ProductName", 1, &utf16_nul_bytes("Terminal Tool"), &[]);
        let s3 = build_version_node("FileVersion", 1, &utf16_nul_bytes("1.2.3.4"), &[]);
        let s4 = build_version_node("Comments", 1, &[], &[]); // empty string
        let tbl = build_version_node("040904B0", 1, &[], &[s1, s2, s3, s4]);
        let sfi = build_version_node("StringFileInfo", 1, &[], &[tbl]);

        let mut trans_bytes = Vec::new();
        trans_bytes.extend_from_slice(&0x0409u16.to_le_bytes());
        trans_bytes.extend_from_slice(&0x04B0u16.to_le_bytes());
        let var = build_version_node("Translation", 0, &trans_bytes, &[]);
        let vfi = build_version_node("VarFileInfo", 1, &[], &[var]);

        let mut ffi = Vec::new();
        for f in [
            VS_FFI_SIGNATURE,
            0x0001_0000,
            0x0001_0002,
            0x0003_0004,
            0x0001_0002,
            0x0000_0000,
            0x3F,
            VS_FF_PRERELEASE,
            VOS_NT_WINDOWS32,
            VFT_APP,
            0,
            0,
            0,
        ] {
            ffi.extend_from_slice(&f.to_le_bytes());
        }
        let root = build_version_node("VS_VERSION_INFO", 0, &ffi, &[sfi, vfi]);

        let parsed = parse_version_info(&root).expect("parse full RT_VERSION");
        let fixed = parsed.fixed_info.expect("fixed info present");
        assert_eq!(fixed.file_version(), (1, 2, 3, 4));
        assert_eq!(fixed.product_version(), (1, 2, 0, 0));
        assert_eq!(parsed.get_string("CompanyName"), Some("AnotherLayer"));
        assert_eq!(parsed.get_string("productname"), Some("Terminal Tool"));
        assert_eq!(parsed.get_string("FileVersion"), Some("1.2.3.4"));
        assert_eq!(parsed.get_string("Comments"), Some(""));
        assert_eq!(parsed.get_string("Missing"), None);
        assert_eq!(parsed.translations, vec![(0x0409, 0x04B0)]);
    }

    #[test]
    fn parses_group_icon_and_png_vs_dib_icons() {
        let mut grp = Vec::new();
        grp.extend_from_slice(&0u16.to_le_bytes()); // reserved
        grp.extend_from_slice(&ICON_TYPE_ICON.to_le_bytes());
        grp.extend_from_slice(&2u16.to_le_bytes());
        // Entry 0: 32x32 32bpp DIB icon ID 1
        grp.extend_from_slice(&[32, 32, 0, 0]);
        grp.extend_from_slice(&1u16.to_le_bytes());
        grp.extend_from_slice(&32u16.to_le_bytes());
        grp.extend_from_slice(&4264u32.to_le_bytes());
        grp.extend_from_slice(&1u16.to_le_bytes());
        // Entry 1: 256x256 (encoded as 0x0) PNG icon ID 2
        grp.extend_from_slice(&[0, 0, 0, 0]);
        grp.extend_from_slice(&1u16.to_le_bytes());
        grp.extend_from_slice(&32u16.to_le_bytes());
        grp.extend_from_slice(&1234u32.to_le_bytes());
        grp.extend_from_slice(&2u16.to_le_bytes());

        let dir = parse_group_icon(&grp).expect("parse GRPICONDIR");
        assert_eq!(dir.entries.len(), 2);
        assert_eq!(dir.entries[0].effective_width(), 32);
        assert_eq!(dir.entries[0].icon_id, 1);
        assert_eq!(dir.entries[1].effective_width(), 256);
        assert_eq!(dir.entries[1].effective_height(), 256);
        assert_eq!(dir.entries[1].icon_id, 2);

        // PNG icon
        let mut png = Vec::new();
        png.extend_from_slice(&PNG_SIGNATURE);
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&256u32.to_be_bytes());
        png.extend_from_slice(&256u32.to_be_bytes());
        png.push(8); // bit depth
        png.push(6); // RGBA
        let png_info = parse_icon_image_info(&png).expect("parse PNG icon");
        assert_eq!(png_info.format, IconImageFormat::Png);
        assert_eq!((png_info.width, png_info.height), (256, 256));
        assert_eq!(png_info.bit_count, 32);
        assert_eq!(png_info.png_color_type, Some(6));

        // DIB icon (32x64 raw header => 32x32 icon display dimensions)
        let mut dib = vec![0u8; BITMAPINFOHEADER_SIZE + 16];
        dib[0..4].copy_from_slice(&(BITMAPINFOHEADER_SIZE as u32).to_le_bytes());
        dib[4..8].copy_from_slice(&32i32.to_le_bytes());
        dib[8..12].copy_from_slice(&64i32.to_le_bytes());
        dib[12..14].copy_from_slice(&1u16.to_le_bytes());
        dib[14..16].copy_from_slice(&24u16.to_le_bytes());
        let dib_info = parse_icon_image_info(&dib).expect("parse DIB icon");
        assert_eq!(dib_info.format, IconImageFormat::Dib);
        assert_eq!((dib_info.width, dib_info.height), (32, 32));
        assert_eq!(dib_info.bit_count, 24);
        assert_eq!(dib_info.raw_dib_height, Some(64));
    }

    #[test]
    fn parses_standard_and_extended_menu_trees() {
        // Standard version 0 menu: &File -> (&Open [100], sep, &Exit [101]), &Help -> (&About [200])
        let mut std_menu = Vec::new();
        std_menu.extend_from_slice(&0u16.to_le_bytes()); // version
        std_menu.extend_from_slice(&0u16.to_le_bytes()); // offset
                                                         // &File popup
        std_menu.extend_from_slice(&MF_POPUP.to_le_bytes());
        push_utf16_nul(&mut std_menu, "&File");
        // &Open
        std_menu.extend_from_slice(&0u16.to_le_bytes());
        std_menu.extend_from_slice(&100u16.to_le_bytes());
        push_utf16_nul(&mut std_menu, "&Open");
        // separator
        std_menu.extend_from_slice(&0u16.to_le_bytes());
        std_menu.extend_from_slice(&0u16.to_le_bytes());
        push_utf16_nul(&mut std_menu, "");
        // &Exit (MF_END)
        std_menu.extend_from_slice(&MF_END.to_le_bytes());
        std_menu.extend_from_slice(&101u16.to_le_bytes());
        push_utf16_nul(&mut std_menu, "&Exit");
        // &Help popup (MF_END)
        std_menu.extend_from_slice(&(MF_POPUP | MF_END).to_le_bytes());
        push_utf16_nul(&mut std_menu, "&Help");
        // &About (MF_END)
        std_menu.extend_from_slice(&MF_END.to_le_bytes());
        std_menu.extend_from_slice(&200u16.to_le_bytes());
        push_utf16_nul(&mut std_menu, "&About");

        let parsed = parse_menu_template(&std_menu).expect("parse standard menu");
        assert_eq!(parsed.version, 0);
        assert_eq!(parsed.items.len(), 2);
        assert_eq!(parsed.items[0].text, "&File");
        assert_eq!(parsed.items[0].children.len(), 3);
        assert_eq!(parsed.items[0].children[0].id, 100);
        assert!(parsed.items[0].children[1].is_separator);
        assert_eq!(parsed.items[0].children[2].id, 101);
        assert_eq!(parsed.items[1].text, "&Help");
        assert_eq!(parsed.items[1].children[0].id, 200);

        // Extended version 1 MENUEX: &Edit (help_id=77) -> (&Copy [300])
        let mut ex_menu = Vec::new();
        ex_menu.extend_from_slice(&1u16.to_le_bytes()); // version 1
        ex_menu.extend_from_slice(&4u16.to_le_bytes()); // offset 4
        ex_menu.extend_from_slice(&0u32.to_le_bytes()); // padding/dwHelpId in header
                                                        // &Edit popup (MENUEX_RESINFO_POPUP | MENUEX_RESINFO_END)
        align4(&mut ex_menu);
        ex_menu.extend_from_slice(&0u32.to_le_bytes()); // dwType
        ex_menu.extend_from_slice(&0u32.to_le_bytes()); // dwState
        ex_menu.extend_from_slice(&0u32.to_le_bytes()); // uId
        ex_menu.extend_from_slice(&(MENUEX_RESINFO_POPUP | MENUEX_RESINFO_END).to_le_bytes());
        push_utf16_nul(&mut ex_menu, "&Edit");
        align4(&mut ex_menu);
        ex_menu.extend_from_slice(&77u32.to_le_bytes()); // popup helpID
                                                         // &Copy (MENUEX_RESINFO_END)
        align4(&mut ex_menu);
        ex_menu.extend_from_slice(&0u32.to_le_bytes());
        ex_menu.extend_from_slice(&0u32.to_le_bytes());
        ex_menu.extend_from_slice(&300u32.to_le_bytes());
        ex_menu.extend_from_slice(&MENUEX_RESINFO_END.to_le_bytes());
        push_utf16_nul(&mut ex_menu, "&Copy");

        let parsed_ex = parse_menu_template(&ex_menu).expect("parse MENUEX");
        assert_eq!(parsed_ex.version, 1);
        assert_eq!(parsed_ex.items.len(), 1);
        assert_eq!(parsed_ex.items[0].text, "&Edit");
        assert_eq!(parsed_ex.items[0].help_id, 77);
        assert_eq!(parsed_ex.items[0].children.len(), 1);
        assert_eq!(parsed_ex.items[0].children[0].id, 300);
        assert_eq!(parsed_ex.items[0].children[0].text, "&Copy");
    }

    #[test]
    fn extract_string_resource_end_to_end_via_rsrc_tree() {
        // Minimal mapped .rsrc containing RT_STRING block 1 (IDs 0..15)
        let mut rsrc = vec![0u8; 64]; // root(24) + name_dir(24) + lang_dir(24)... allocate below
        rsrc.clear();
        rsrc.resize(24 + 24 + 24, 0);
        let payload_off = rsrc.len();
        for i in 0..16 {
            let s = if i == 5 { "Hello Win32" } else { "" };
            let units: Vec<u16> = s.encode_utf16().collect();
            rsrc.extend_from_slice(&(units.len() as u16).to_le_bytes());
            for u in units {
                rsrc.extend_from_slice(&u.to_le_bytes());
            }
        }
        let payload_len = (rsrc.len() - payload_off) as u32;
        align4(&mut rsrc);
        let de_off = rsrc.len();
        rsrc.extend_from_slice(&(payload_off as u32).to_le_bytes());
        rsrc.extend_from_slice(&payload_len.to_le_bytes());
        rsrc.extend_from_slice(&1200u32.to_le_bytes());
        rsrc.extend_from_slice(&0u32.to_le_bytes());

        // Root -> RT_STRING -> block 1 -> 0x0409
        rsrc[14..16].copy_from_slice(&1u16.to_le_bytes());
        rsrc[16..20].copy_from_slice(&RT_STRING.to_le_bytes());
        rsrc[20..24].copy_from_slice(&(IMAGE_RESOURCE_DATA_IS_DIRECTORY | 24).to_le_bytes());

        rsrc[24 + 14..24 + 16].copy_from_slice(&1u16.to_le_bytes());
        rsrc[24 + 16..24 + 20].copy_from_slice(&1u32.to_le_bytes());
        rsrc[24 + 20..24 + 24]
            .copy_from_slice(&(IMAGE_RESOURCE_DATA_IS_DIRECTORY | 48).to_le_bytes());

        rsrc[48 + 14..48 + 16].copy_from_slice(&1u16.to_le_bytes());
        rsrc[48 + 16..48 + 20].copy_from_slice(&u32::from(LANG_EN_US).to_le_bytes());
        rsrc[48 + 20..48 + 24].copy_from_slice(&(de_off as u32).to_le_bytes());

        let sz = rsrc.len() as u32;
        assert_eq!(
            extract_string_resource(&rsrc, 0, sz, 5, 0).unwrap(),
            Some("Hello Win32".to_owned())
        );
        assert_eq!(extract_string_resource(&rsrc, 0, sz, 4, 0).unwrap(), None);
        assert_eq!(extract_string_resource(&rsrc, 0, sz, 20, 0).unwrap(), None);

        // Keep imports used cleanly for resource type constants.
        let _ = (RT_DIALOG, RT_MENU, RT_ICON, RT_GROUP_ICON);
    }
}
