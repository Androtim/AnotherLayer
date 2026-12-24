//! From-scratch PE32+ (PE64) Delay-Load Import Directory (`DataDirectory[13]`,
//! `IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT`) parser.
//!
//! Written strictly from the public Microsoft PE/COFF specification using safe Rust `std` only
//! (`unsafe`-free, bounds-checked, cycle-guarded, and panic-free on malformed inputs).
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#delay-load-import-tables-image-only

use crate::{
    read_u16, read_u32, read_u64, rva_raw_remaining, DataDirectory, ImportSymbol, Pe64Image,
    IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT, IMAGE_DOS_SIGNATURE, IMAGE_NT_OPTIONAL_HDR64_MAGIC,
    IMAGE_NT_SIGNATURE, IMAGE_ORDINAL_FLAG64, IMPORT_NAME_RVA_RESERVED_MASK64,
    IMPORT_ORDINAL_RESERVED_MASK64,
};
use al_core::AlError;
use std::collections::BTreeSet;

/// Loader error type shared across PE64 parsing modules.
pub type LoaderError = AlError;

/// Byte size of a single PE/COFF `ImgDelayDescr` delay-load descriptor (32 bytes).
pub const DELAY_IMPORT_DESCRIPTOR_SIZE: usize = 32;

/// `grAttrs` bit 0 (`dlattrRva`): `1` indicates RVA-based descriptor and thunk fields;
/// `0` indicates legacy VA-based fields requiring `image_base` subtraction.
pub const DLATTR_RVA: u32 = 1;

/// Safety cap on the number of delay-load import descriptors parsed per PE64 image.
pub const MAX_DELAY_IMPORT_DESCRIPTORS: usize = 4096;

/// Safety cap on the number of delay-load INT thunks parsed per DLL.
pub const MAX_DELAY_THUNKS_PER_DLL: usize = 65_536;

/// Safety cap on total delay-load import entries across all descriptors in one image.
pub const MAX_TOTAL_DELAY_IMPORT_ENTRIES: usize = 262_144;

/// Safety cap on total decoded delay-load DLL/symbol string bytes across one image.
pub const MAX_TOTAL_DELAY_NAME_BYTES: usize = 16 * 1024 * 1024;

/// Safety cap on a NUL-terminated DLL or symbol name byte length.
pub const MAX_DELAY_NAME_BYTES: usize = 4096;

const DOS_HEADER_SIZE: usize = 64;
const DOS_LFANEW_OFFSET: usize = 0x3C;
const COFF_HEADER_SIZE: usize = 20;
const PE64_OPTIONAL_HEADER_MIN_SIZE: usize = 112;
const DATA_DIRECTORY_ENTRY_SIZE: usize = 8;
const MAX_DATA_DIRECTORIES: usize = 16;

/// Single delay-loaded symbol entry within a [`DelayImportDescriptor`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DelayImportEntry {
    /// Zero-based slot index within the descriptor's Delay IAT (`pIAT`) and Delay INT (`pINT`).
    pub slot_index: usize,
    /// RVA of this entry's 8-byte Delay IAT slot (`descriptor.iat_rva + slot_index * 8`),
    /// or `0` if `descriptor.iat_rva == 0`.
    pub iat_rva: u32,
    /// Imported symbol (by Hint/Name or 16-bit ordinal).
    pub symbol: ImportSymbol,
}

/// Parsed PE32+ Delay-Load Import Descriptor (`ImgDelayDescr`, 32 bytes).
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#delay-load-import-tables-image-only
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DelayImportDescriptor {
    /// Descriptor flags (`grAttrs`): bit 0 (`dlattrRva` = 1) means RVA-based fields;
    /// 0 means legacy VA-based fields requiring `image_base` subtraction.
    pub attributes: u32,
    /// Delay-loaded DLL name (`szName`).
    pub dll_name: String,
    /// RVA of the cached `HMODULE` pointer slot (`phmod`), or `0` if absent.
    pub module_handle_rva: u32,
    /// RVA of the writable Delay Import Address Table (`pIAT`).
    pub iat_rva: u32,
    /// RVA of the Delay Import Name Table (`pINT`).
    pub int_rva: u32,
    /// Optional RVA of the bound Delay IAT (`pBoundIAT`), or `0`.
    pub bound_iat_rva: u32,
    /// Optional RVA of the unload Delay IAT (`pUnloadIAT`), or `0`.
    pub unload_iat_rva: u32,
    /// Optional timestamp (`dwTimeStamp`).
    pub timestamp: u32,
    /// Delay-loaded symbol entries in INT/IAT slot order.
    pub entries: Vec<DelayImportEntry>,
}

impl DelayImportDescriptor {
    /// Returns `true` when `grAttrs` bit 0 (`dlattrRva`) is set (modern RVA-based encoding).
    #[must_use]
    pub const fn uses_rva(&self) -> bool {
        (self.attributes & DLATTR_RVA) != 0
    }

    /// Looks up a delay-import entry by its 8-byte Delay IAT slot RVA.
    #[must_use]
    pub fn entry_by_iat_rva(&self, iat_rva: u32) -> Option<&DelayImportEntry> {
        self.entries
            .iter()
            .find(|entry| entry.iat_rva != 0 && entry.iat_rva == iat_rva)
    }
}

#[derive(Clone, Copy)]
enum ImageBacking<'a, 'b> {
    Mapped(&'a [u8]),
    RawPe { bytes: &'a [u8], pe: &'b Pe64Image },
}

impl<'a, 'b> ImageBacking<'a, 'b> {
    fn rva_slice(self, rva: u32, size: u32, what: &str) -> Result<&'a [u8], LoaderError> {
        let len = size as usize;
        match self {
            Self::Mapped(image) => {
                let start = rva as usize;
                let end = start.checked_add(len).ok_or_else(|| {
                    AlError::parse("pe64::delay_imports", format!("{what} RVA + size overflow"))
                })?;
                image.get(start..end).ok_or_else(|| {
                    AlError::parse(
                        "pe64::delay_imports",
                        format!(
                            "{what} RVA 0x{rva:08x} + {size} bytes extends past mapped image bounds ({})",
                            image.len()
                        ),
                    )
                })
            }
            Self::RawPe { bytes, pe } => rva_span_in_pe(bytes, pe, rva, size, what),
        }
    }

    fn read_c_string_rva(
        self,
        rva: u32,
        max_len: usize,
        what: &str,
    ) -> Result<String, LoaderError> {
        let tail = match self {
            Self::Mapped(image) => image.get(rva as usize..).ok_or_else(|| {
                AlError::parse(
                    "pe64::delay_imports",
                    format!("{what} RVA 0x{rva:08x} out of mapped image bounds"),
                )
            })?,
            Self::RawPe { bytes, pe } => rva_tail_in_pe(bytes, pe, rva, what)?,
        };
        read_bounded_utf8_c_string(tail, max_len, what)
    }
}

fn rva_span_in_pe<'a>(
    bytes: &'a [u8],
    pe: &Pe64Image,
    rva: u32,
    size: u32,
    what: &str,
) -> Result<&'a [u8], LoaderError> {
    let tail = rva_tail_in_pe(bytes, pe, rva, what)?;
    let len = size as usize;
    tail.get(..len).ok_or_else(|| {
        AlError::parse(
            "pe64::delay_imports",
            format!(
                "{what} RVA 0x{rva:08x} + {size} bytes exceeds section/file bounds ({} bytes remaining)",
                tail.len()
            ),
        )
    })
}

fn rva_tail_in_pe<'a>(
    bytes: &'a [u8],
    pe: &Pe64Image,
    rva: u32,
    what: &str,
) -> Result<&'a [u8], LoaderError> {
    let (off, sec_remaining) = rva_raw_remaining(&pe.sections, rva).ok_or_else(|| {
        AlError::parse(
            "pe64::delay_imports",
            format!("{what} RVA 0x{rva:08x} does not map to any PE section"),
        )
    })?;
    let file_tail = bytes.get(off..).ok_or_else(|| {
        AlError::parse(
            "pe64::delay_imports",
            format!("{what} file offset 0x{off:x} past end of PE buffer"),
        )
    })?;
    let bounded_len = file_tail.len().min(sec_remaining);
    Ok(&file_tail[..bounded_len])
}

/// Returns the PE Delay-Load Import [`DataDirectory`] (`DataDirectory[13]`) if present.
#[must_use]
pub fn delay_import_directory(pe: &Pe64Image) -> Option<DataDirectory> {
    pe.optional
        .data_directories
        .get(IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT)
        .copied()
        .filter(DataDirectory::is_present)
}

/// Parses `IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT` (`DataDirectory[13]`) from raw on-disk PE64 bytes.
///
/// Returns `Ok(vec![])` when data directory index 13 is absent or has size 0.
pub fn parse_delay_imports(
    pe: &Pe64Image,
    bytes: &[u8],
) -> Result<Vec<DelayImportDescriptor>, LoaderError> {
    let Some(dir) = delay_import_directory(pe) else {
        return Ok(Vec::new());
    };
    parse_delay_imports_with_backing(
        ImageBacking::RawPe { bytes, pe },
        dir,
        pe.optional.image_base,
    )
}

/// Parses `IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT` (`DataDirectory[13]`) from an already-mapped
/// PE64 memory image.
///
/// Returns `Ok(vec![])` when data directory index 13 is absent or has size 0.
/// `image_base` is subtracted from legacy VA-based descriptor/thunk fields (`grAttrs & 1 == 0`).
pub fn parse_delay_imports_from_mapped(
    image: &[u8],
    image_base: u64,
) -> Result<Vec<DelayImportDescriptor>, LoaderError> {
    let Some(dir) = read_delay_dir_from_mapped(image)? else {
        return Ok(Vec::new());
    };
    parse_delay_imports_with_backing(ImageBacking::Mapped(image), dir, image_base)
}

fn read_delay_dir_from_mapped(image: &[u8]) -> Result<Option<DataDirectory>, LoaderError> {
    if image.len() < DOS_HEADER_SIZE {
        return Err(AlError::parse(
            "pe64::delay_imports",
            "mapped image smaller than 64-byte DOS header",
        ));
    }
    let dos_magic = read_u16(image, 0)?;
    if dos_magic != IMAGE_DOS_SIGNATURE {
        return Err(AlError::parse(
            "pe64::delay_imports",
            format!("invalid DOS signature in mapped image: 0x{dos_magic:04x}"),
        ));
    }

    let e_lfanew = read_u32(image, DOS_LFANEW_OFFSET)?;
    let nt_offset = e_lfanew as usize;
    let nt_min_end = nt_offset
        .checked_add(4 + COFF_HEADER_SIZE)
        .ok_or_else(|| AlError::parse("pe64::delay_imports", "NT header offset overflow"))?;
    if nt_offset < DOS_HEADER_SIZE || nt_min_end > image.len() {
        return Err(AlError::parse(
            "pe64::delay_imports",
            format!("e_lfanew out of mapped image bounds: 0x{e_lfanew:08x}"),
        ));
    }

    let nt_sig = read_u32(image, nt_offset)?;
    if nt_sig != IMAGE_NT_SIGNATURE {
        return Err(AlError::parse(
            "pe64::delay_imports",
            format!("invalid NT PE signature in mapped image: 0x{nt_sig:08x}"),
        ));
    }

    let coff_offset = nt_offset + 4;
    let opt_size = usize::from(read_u16(image, coff_offset + 16)?);
    if opt_size < PE64_OPTIONAL_HEADER_MIN_SIZE {
        return Err(AlError::parse(
            "pe64::delay_imports",
            format!("optional header too small for PE32+: {opt_size} bytes"),
        ));
    }

    let opt_offset = coff_offset + COFF_HEADER_SIZE;
    let opt_end = opt_offset
        .checked_add(opt_size)
        .ok_or_else(|| AlError::parse("pe64::delay_imports", "optional header offset overflow"))?;
    if opt_end > image.len() {
        return Err(AlError::parse(
            "pe64::delay_imports",
            "optional header extends past mapped image bounds",
        ));
    }

    let magic = read_u16(image, opt_offset)?;
    if magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC {
        return Err(AlError::parse(
            "pe64::delay_imports",
            format!("expected PE32+ optional magic 0x020b, got 0x{magic:04x}"),
        ));
    }

    let number_of_rva_and_sizes = read_u32(image, opt_offset + 108)?;
    let dir_count = (number_of_rva_and_sizes as usize).min(MAX_DATA_DIRECTORIES);
    let needed_opt = PE64_OPTIONAL_HEADER_MIN_SIZE + dir_count * DATA_DIRECTORY_ENTRY_SIZE;
    if opt_size < needed_opt {
        return Err(AlError::parse(
            "pe64::delay_imports",
            "optional header size smaller than declared data directories",
        ));
    }

    if dir_count <= IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT {
        return Ok(None);
    }

    let dd_off = opt_offset
        + PE64_OPTIONAL_HEADER_MIN_SIZE
        + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * DATA_DIRECTORY_ENTRY_SIZE;
    let dir = DataDirectory {
        virtual_address: read_u32(image, dd_off)?,
        size: read_u32(image, dd_off + 4)?,
    };
    if !dir.is_present() {
        return Ok(None);
    }
    Ok(Some(dir))
}

fn parse_delay_imports_with_backing(
    backing: ImageBacking<'_, '_>,
    dir: DataDirectory,
    image_base: u64,
) -> Result<Vec<DelayImportDescriptor>, LoaderError> {
    let dir_size = dir.size as usize;
    if dir_size < DELAY_IMPORT_DESCRIPTOR_SIZE {
        return Err(AlError::parse(
            "pe64::delay_imports",
            format!(
                "delay-import directory size {dir_size} smaller than {DELAY_IMPORT_DESCRIPTOR_SIZE}-byte ImgDelayDescr"
            ),
        ));
    }
    if dir_size % DELAY_IMPORT_DESCRIPTOR_SIZE != 0 {
        return Err(AlError::parse(
            "pe64::delay_imports",
            format!(
                "delay-import directory size {dir_size} is not a multiple of {DELAY_IMPORT_DESCRIPTOR_SIZE} bytes"
            ),
        ));
    }

    // Verify the entire declared directory span is backed and in-bounds up front.
    let _ = backing.rva_slice(dir.virtual_address, dir.size, "delay-import directory")?;

    let mut descriptors = Vec::new();
    let mut visited_desc_rvas: BTreeSet<u32> = BTreeSet::new();
    let mut total_entries = 0usize;
    let mut total_name_bytes = 0usize;
    let mut terminated = false;

    for idx in 0..MAX_DELAY_IMPORT_DESCRIPTORS {
        let byte_off = idx
            .checked_mul(DELAY_IMPORT_DESCRIPTOR_SIZE)
            .and_then(|off| u32::try_from(off).ok())
            .ok_or_else(|| {
                AlError::parse(
                    "pe64::delay_imports",
                    "delay-import descriptor byte offset overflow",
                )
            })?;
        if (byte_off as usize) >= dir_size {
            return Err(AlError::parse(
                "pe64::delay_imports",
                "delay-import descriptor table reached directory size without terminator",
            ));
        }
        let desc_rva = dir.virtual_address.checked_add(byte_off).ok_or_else(|| {
            AlError::parse(
                "pe64::delay_imports",
                "delay-import descriptor RVA overflow",
            )
        })?;

        if !visited_desc_rvas.insert(desc_rva) {
            return Err(AlError::parse(
                "pe64::delay_imports",
                format!("duplicate delay-import descriptor RVA 0x{desc_rva:08x}"),
            ));
        }

        let desc = backing.rva_slice(
            desc_rva,
            DELAY_IMPORT_DESCRIPTOR_SIZE as u32,
            "delay-import descriptor",
        )?;

        let attributes = read_u32(desc, 0)?;
        let raw_name = read_u32(desc, 4)?;
        let raw_hmod = read_u32(desc, 8)?;
        let raw_iat = read_u32(desc, 12)?;
        let raw_int = read_u32(desc, 16)?;
        let raw_bound_iat = read_u32(desc, 20)?;
        let raw_unload_iat = read_u32(desc, 24)?;
        let timestamp = read_u32(desc, 28)?;

        let all_zero = attributes == 0
            && raw_name == 0
            && raw_hmod == 0
            && raw_iat == 0
            && raw_int == 0
            && raw_bound_iat == 0
            && raw_unload_iat == 0
            && timestamp == 0;
        if all_zero || raw_name == 0 {
            terminated = true;
            break;
        }

        let uses_rva = (attributes & DLATTR_RVA) != 0;
        let name_rva = field_to_rva(uses_rva, raw_name, image_base, "szName")?;
        let module_handle_rva = field_to_rva(uses_rva, raw_hmod, image_base, "phmod")?;
        let iat_rva = field_to_rva(uses_rva, raw_iat, image_base, "pIAT")?;
        let int_rva = field_to_rva(uses_rva, raw_int, image_base, "pINT")?;
        let bound_iat_rva = field_to_rva(uses_rva, raw_bound_iat, image_base, "pBoundIAT")?;
        let unload_iat_rva = field_to_rva(uses_rva, raw_unload_iat, image_base, "pUnloadIAT")?;

        if name_rva == 0 {
            return Err(AlError::parse(
                "pe64::delay_imports",
                "delay-import DLL name resolved to null RVA",
            ));
        }

        let dll_name =
            backing.read_c_string_rva(name_rva, MAX_DELAY_NAME_BYTES, "delay-import DLL name")?;
        if dll_name.is_empty() {
            return Err(AlError::parse(
                "pe64::delay_imports",
                "delay-import descriptor has empty DLL name",
            ));
        }
        charge_delay_name_bytes(&mut total_name_bytes, dll_name.len())?;

        let entries = if int_rva != 0 {
            parse_delay_int_entries64(
                backing,
                int_rva,
                iat_rva,
                uses_rva,
                image_base,
                &mut total_entries,
                &mut total_name_bytes,
            )?
        } else {
            Vec::new()
        };

        descriptors.push(DelayImportDescriptor {
            attributes,
            dll_name,
            module_handle_rva,
            iat_rva,
            int_rva,
            bound_iat_rva,
            unload_iat_rva,
            timestamp,
            entries,
        });
    }

    if !terminated {
        return Err(AlError::parse(
            "pe64::delay_imports",
            format!(
                "delay-import descriptor table exceeded safety limit ({MAX_DELAY_IMPORT_DESCRIPTORS}) without terminator"
            ),
        ));
    }

    Ok(descriptors)
}

fn charge_delay_entry_budget(total_entries: &mut usize) -> Result<(), LoaderError> {
    let next = total_entries.checked_add(1).ok_or_else(|| {
        AlError::parse("pe64::delay_imports", "delay-import entry count overflow")
    })?;
    if next > MAX_TOTAL_DELAY_IMPORT_ENTRIES {
        return Err(AlError::parse(
            "pe64::delay_imports",
            format!(
                "total delay-import entries exceed safety cap ({MAX_TOTAL_DELAY_IMPORT_ENTRIES})"
            ),
        ));
    }
    *total_entries = next;
    Ok(())
}

fn charge_delay_name_bytes(total_name_bytes: &mut usize, len: usize) -> Result<(), LoaderError> {
    let next = total_name_bytes.checked_add(len).ok_or_else(|| {
        AlError::parse(
            "pe64::delay_imports",
            "delay-import string byte count overflow",
        )
    })?;
    if next > MAX_TOTAL_DELAY_NAME_BYTES {
        return Err(AlError::parse(
            "pe64::delay_imports",
            format!(
                "total delay-import string bytes exceed safety cap ({MAX_TOTAL_DELAY_NAME_BYTES})"
            ),
        ));
    }
    *total_name_bytes = next;
    Ok(())
}

fn parse_delay_int_entries64(
    backing: ImageBacking<'_, '_>,
    int_rva: u32,
    iat_rva: u32,
    uses_rva: bool,
    image_base: u64,
    total_entries: &mut usize,
    total_name_bytes: &mut usize,
) -> Result<Vec<DelayImportEntry>, LoaderError> {
    let mut entries = Vec::new();
    let mut visited_thunk_rvas: BTreeSet<u32> = BTreeSet::new();
    let mut terminated = false;

    for slot_index in 0..MAX_DELAY_THUNKS_PER_DLL {
        let byte_off = slot_index
            .checked_mul(8)
            .and_then(|off| u32::try_from(off).ok())
            .ok_or_else(|| {
                AlError::parse(
                    "pe64::delay_imports",
                    "delay-import INT slot offset overflow",
                )
            })?;
        let thunk_rva = int_rva.checked_add(byte_off).ok_or_else(|| {
            AlError::parse("pe64::delay_imports", "delay-import INT thunk RVA overflow")
        })?;

        if !visited_thunk_rvas.insert(thunk_rva) {
            return Err(AlError::parse(
                "pe64::delay_imports",
                format!("duplicate delay-import INT thunk RVA 0x{thunk_rva:08x}"),
            ));
        }

        let thunk_slice = backing.rva_slice(thunk_rva, 8, "delay-import INT thunk")?;
        let raw_thunk = read_u64(thunk_slice, 0)?;
        if raw_thunk == 0 {
            terminated = true;
            break;
        }

        let symbol = if (raw_thunk & IMAGE_ORDINAL_FLAG64) != 0 {
            if (raw_thunk & IMPORT_ORDINAL_RESERVED_MASK64) != 0 {
                return Err(AlError::parse(
                    "pe64::delay_imports",
                    format!(
                        "delay-import ordinal entry 0x{raw_thunk:016x} has non-zero reserved bits"
                    ),
                ));
            }
            ImportSymbol::ByOrdinal((raw_thunk & 0xFFFF) as u16)
        } else {
            let hint_name_rva = if uses_rva {
                // Spec: PE32+ Import Lookup Table entries without bit 63 set store a 31-bit RVA
                // in bits [30:0]; bits [62:31] must be zero.
                if (raw_thunk & IMPORT_NAME_RVA_RESERVED_MASK64) != 0 {
                    return Err(AlError::parse(
                        "pe64::delay_imports",
                        format!(
                            "delay-import Hint/Name entry 0x{raw_thunk:016x} has non-zero reserved bits"
                        ),
                    ));
                }
                u32::try_from(raw_thunk).map_err(|_| {
                    AlError::parse(
                        "pe64::delay_imports",
                        format!(
                            "delay-import Hint/Name RVA 0x{raw_thunk:016x} exceeds 32-bit range"
                        ),
                    )
                })?
            } else {
                let delta = raw_thunk.checked_sub(image_base).ok_or_else(|| {
                    AlError::parse(
                        "pe64::delay_imports",
                        format!(
                            "legacy VA delay-import INT entry 0x{raw_thunk:016x} is below image_base 0x{image_base:016x}"
                        ),
                    )
                })?;
                u32::try_from(delta).map_err(|_| {
                    AlError::parse(
                        "pe64::delay_imports",
                        format!("legacy VA delay-import INT RVA 0x{delta:x} exceeds 32-bit range"),
                    )
                })?
            };

            if hint_name_rva == 0 {
                return Err(AlError::parse(
                    "pe64::delay_imports",
                    "delay-import Hint/Name RVA resolved to 0",
                ));
            }

            let hint_slice = backing.rva_slice(hint_name_rva, 2, "delay-import Hint/Name hint")?;
            let hint = read_u16(hint_slice, 0)?;
            let sym_name_rva = hint_name_rva.checked_add(2).ok_or_else(|| {
                AlError::parse("pe64::delay_imports", "delay-import Hint/Name RVA overflow")
            })?;
            let name = backing.read_c_string_rva(
                sym_name_rva,
                MAX_DELAY_NAME_BYTES,
                "delay-import symbol name",
            )?;
            if name.is_empty() {
                return Err(AlError::parse(
                    "pe64::delay_imports",
                    "delay-import Hint/Name entry has empty symbol name",
                ));
            }
            charge_delay_name_bytes(total_name_bytes, name.len())?;
            ImportSymbol::ByName { hint, name }
        };

        let entry_iat_rva = if iat_rva == 0 {
            0
        } else {
            let slot_rva = iat_rva.checked_add(byte_off).ok_or_else(|| {
                AlError::parse("pe64::delay_imports", "delay-import IAT slot RVA overflow")
            })?;
            if slot_rva.checked_add(8).is_none() {
                return Err(AlError::parse(
                    "pe64::delay_imports",
                    "delay-import IAT slot 8-byte span overflows u32",
                ));
            }
            slot_rva
        };

        charge_delay_entry_budget(total_entries)?;
        entries.push(DelayImportEntry {
            slot_index,
            iat_rva: entry_iat_rva,
            symbol,
        });
    }

    if !terminated {
        return Err(AlError::parse(
            "pe64::delay_imports",
            format!(
                "delay-import INT exceeded safety limit ({MAX_DELAY_THUNKS_PER_DLL}) without terminator"
            ),
        ));
    }

    Ok(entries)
}

fn field_to_rva(
    uses_rva: bool,
    raw_field: u32,
    image_base: u64,
    field_name: &str,
) -> Result<u32, LoaderError> {
    if raw_field == 0 || uses_rva {
        return Ok(raw_field);
    }
    let delta = u64::from(raw_field).checked_sub(image_base).ok_or_else(|| {
        AlError::parse(
            "pe64::delay_imports",
            format!(
                "legacy VA delay-import {field_name} 0x{raw_field:08x} is below image_base 0x{image_base:016x}"
            ),
        )
    })?;
    u32::try_from(delta).map_err(|_| {
        AlError::parse(
            "pe64::delay_imports",
            format!("legacy VA delay-import {field_name} RVA 0x{delta:x} exceeds 32-bit range"),
        )
    })
}

fn read_bounded_utf8_c_string(
    bytes: &[u8],
    max_len: usize,
    what: &str,
) -> Result<String, LoaderError> {
    let search_cap = bytes.len().min(max_len.saturating_add(1));
    let window = &bytes[..search_cap];
    let Some(nul_pos) = window.iter().position(|&b| b == 0) else {
        let reason = if bytes.len() > max_len {
            format!("{what} exceeds maximum length of {max_len} bytes")
        } else {
            format!("unterminated {what}")
        };
        return Err(AlError::parse("pe64::delay_imports", reason));
    };
    if nul_pos > max_len {
        return Err(AlError::parse(
            "pe64::delay_imports",
            format!("{what} exceeds maximum length of {max_len} bytes"),
        ));
    }
    let text = std::str::from_utf8(&window[..nul_pos]).map_err(|err| {
        AlError::parse(
            "pe64::delay_imports",
            format!("{what} is not valid UTF-8: {err}"),
        )
    })?;
    Ok(text.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{write_u16, write_u32, write_u64};
    use crate::{
        CoffHeader, OptionalHeader64, SectionHeader, IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64,
        IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
    };

    const DOS_LFANEW_OFF: usize = 0x3C;
    const COFF_SIZE: usize = 20;
    const OPT_MIN_SIZE: usize = 112;
    const SEC_SIZE: usize = 40;

    fn build_pe64_with_didat(
        image_base: u64,
        didat: &[u8],
        delay_dir: Option<DataDirectory>,
    ) -> Vec<u8> {
        let didat_va = 0x2000u32;
        let didat_raw_ptr = 0x600u32;
        let didat_raw_len = didat.len().max(0x200).div_ceil(0x200) * 0x200;
        let didat_virt_pages = (didat_raw_len as u32).div_ceil(0x1000) * 0x1000;
        let size_of_image = didat_va + didat_virt_pages;
        let total_len = (didat_raw_ptr as usize) + didat_raw_len;
        let mut img = vec![0u8; total_len];

        write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
        let e_lfanew = 0x80usize;
        write_u32(&mut img, DOS_LFANEW_OFF, e_lfanew as u32);
        write_u32(&mut img, e_lfanew, IMAGE_NT_SIGNATURE);

        let coff = e_lfanew + 4;
        write_u16(&mut img, coff, IMAGE_FILE_MACHINE_AMD64);
        write_u16(&mut img, coff + 2, 2); // .text + .didat
        write_u16(&mut img, coff + 16, 240);
        write_u16(&mut img, coff + 18, 0x0022);

        let opt = coff + COFF_SIZE;
        write_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
        write_u32(&mut img, opt + 16, 0x1000);
        write_u64(&mut img, opt + 24, image_base);
        write_u32(&mut img, opt + 32, 0x1000);
        write_u32(&mut img, opt + 36, 0x200);
        write_u32(&mut img, opt + 56, size_of_image);
        write_u32(&mut img, opt + 60, 0x400);
        write_u16(&mut img, opt + 68, 3);
        write_u32(&mut img, opt + 108, 16);

        if let Some(dd) = delay_dir {
            let dd_off = opt + OPT_MIN_SIZE + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8;
            write_u32(&mut img, dd_off, dd.virtual_address);
            write_u32(&mut img, dd_off + 4, dd.size);
        }

        let sec_base = opt + 240;
        img[sec_base..sec_base + 5].copy_from_slice(b".text");
        write_u32(&mut img, sec_base + 8, 0x100);
        write_u32(&mut img, sec_base + 12, 0x1000);
        write_u32(&mut img, sec_base + 16, 0x200);
        write_u32(&mut img, sec_base + 20, 0x400);
        write_u32(&mut img, sec_base + 36, 0x6000_0020);
        img[0x400] = 0xC3;

        let sec1 = sec_base + SEC_SIZE;
        img[sec1..sec1 + 6].copy_from_slice(b".didat");
        write_u32(&mut img, sec1 + 8, didat.len().max(0x200) as u32);
        write_u32(&mut img, sec1 + 12, didat_va);
        write_u32(&mut img, sec1 + 16, didat_raw_len as u32);
        write_u32(&mut img, sec1 + 20, didat_raw_ptr);
        write_u32(&mut img, sec1 + 36, 0xC000_0040);

        img[(didat_raw_ptr as usize)..(didat_raw_ptr as usize) + didat.len()]
            .copy_from_slice(didat);
        img
    }

    #[allow(clippy::too_many_arguments)]
    fn write_delay_descr(
        buf: &mut [u8],
        off: usize,
        attributes: u32,
        name: u32,
        hmod: u32,
        iat: u32,
        int: u32,
        bound_iat: u32,
        unload_iat: u32,
        timestamp: u32,
    ) {
        write_u32(buf, off, attributes);
        write_u32(buf, off + 4, name);
        write_u32(buf, off + 8, hmod);
        write_u32(buf, off + 12, iat);
        write_u32(buf, off + 16, int);
        write_u32(buf, off + 20, bound_iat);
        write_u32(buf, off + 24, unload_iat);
        write_u32(buf, off + 28, timestamp);
    }

    fn write_c_string(buf: &mut [u8], off: usize, text: &[u8]) {
        buf[off..off + text.len()].copy_from_slice(text);
        buf[off + text.len()] = 0;
    }

    fn write_hint_name(buf: &mut [u8], off: usize, hint: u16, name: &[u8]) {
        write_u16(buf, off, hint);
        write_c_string(buf, off + 2, name);
    }

    fn synthetic_pe_image(
        image_base: u64,
        didat_va: u32,
        didat_raw_ptr: u32,
        didat_raw_len: u32,
        delay_dir: Option<DataDirectory>,
    ) -> Pe64Image {
        let mut data_directories = vec![DataDirectory::default(); 16];
        if let Some(dd) = delay_dir {
            data_directories[IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT] = dd;
        }
        Pe64Image {
            e_lfanew: 0x80,
            coff: CoffHeader {
                machine: IMAGE_FILE_MACHINE_AMD64,
                number_of_sections: 1,
                time_date_stamp: 0,
                pointer_to_symbol_table: 0,
                number_of_symbols: 0,
                size_of_optional_header: 240,
                characteristics: 0x0022,
            },
            optional: OptionalHeader64 {
                magic: IMAGE_NT_OPTIONAL_HDR64_MAGIC,
                major_linker_version: 14,
                minor_linker_version: 0,
                size_of_code: 0x200,
                address_of_entry_point: 0x1000,
                image_base,
                section_alignment: 0x1000,
                file_alignment: 0x200,
                size_of_image: didat_va + 0x1000,
                size_of_headers: 0x400,
                subsystem: 3,
                dll_characteristics: 0,
                number_of_rva_and_sizes: 16,
                data_directories,
            },
            sections: vec![SectionHeader {
                name: ".didat".to_owned(),
                virtual_size: didat_raw_len,
                virtual_address: didat_va,
                size_of_raw_data: didat_raw_len,
                pointer_to_raw_data: didat_raw_ptr,
                characteristics: 0xC000_0040,
            }],
            imports: Vec::new(),
            delay_imports: Vec::new(),
        }
    }

    #[test]
    fn absent_or_empty_directory_returns_empty_vec() {
        let pe_bytes = build_pe64_with_didat(0x1_4000_0000, &[0u8; 0x200], None);
        let pe = Pe64Image::parse(&pe_bytes).expect("PE parse");
        assert!(parse_delay_imports(&pe, &pe_bytes)
            .expect("absent dir")
            .is_empty());

        let mapped = pe.map_image_buffer(&pe_bytes, None).expect("map image");
        assert!(
            parse_delay_imports_from_mapped(&mapped, pe.optional.image_base)
                .expect("absent dir mapped")
                .is_empty()
        );

        // Size == 0 with non-zero RVA also returns empty Vec.
        let mut pe_zero_size = pe;
        pe_zero_size.optional.data_directories[IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT] =
            DataDirectory {
                virtual_address: 0x2000,
                size: 0,
            };
        assert!(parse_delay_imports(&pe_zero_size, &pe_bytes)
            .expect("zero-size dir")
            .is_empty());
    }

    #[test]
    fn parses_single_and_multiple_rva_descriptors_with_mixed_thunks() {
        // Layout inside .didat (VA 0x2000):
        //   0x000..0x060: 2 descriptors + 1 null terminator (96 bytes)
        //   0x080: DLL 1 name ("user32.dll")
        //   0x0A0: DLL 2 name ("advapi32.dll")
        //   0x0C0: DLL 1 INT (3 entries: ByName, ByOrdinal, 0)
        //   0x0E0: DLL 2 INT (4 entries: ByOrdinal, ByName, ByOrdinal, 0)
        //   0x110: Hint/Name "MessageBoxW" (hint 42)
        //   0x130: Hint/Name "RegOpenKeyExW" (hint 108)
        let mut didat = vec![0u8; 0x200];
        let base_va = 0x2000u32;

        write_delay_descr(
            &mut didat,
            0x00,
            DLATTR_RVA,
            base_va + 0x080,
            base_va + 0x180,
            base_va + 0x190,
            base_va + 0x0C0,
            base_va + 0x1B0,
            base_va + 0x1C0,
            0x1234_5678,
        );
        write_delay_descr(
            &mut didat,
            0x20,
            DLATTR_RVA,
            base_va + 0x0A0,
            base_va + 0x188,
            base_va + 0x1D0,
            base_va + 0x0E0,
            0,
            0,
            0xABCD_EF01,
        );

        write_c_string(&mut didat, 0x080, b"user32.dll");
        write_c_string(&mut didat, 0x0A0, b"advapi32.dll");

        // DLL 1 INT: [ByName("MessageBoxW"), ByOrdinal(17), 0]
        write_u64(&mut didat, 0x0C0, u64::from(base_va + 0x110));
        write_u64(&mut didat, 0x0C8, IMAGE_ORDINAL_FLAG64 | 17);
        write_u64(&mut didat, 0x0D0, 0);

        // DLL 2 INT: [ByOrdinal(5), ByName("RegOpenKeyExW"), ByOrdinal(999), 0]
        write_u64(&mut didat, 0x0E0, IMAGE_ORDINAL_FLAG64 | 5);
        write_u64(&mut didat, 0x0E8, u64::from(base_va + 0x130));
        write_u64(&mut didat, 0x0F0, IMAGE_ORDINAL_FLAG64 | 999);
        write_u64(&mut didat, 0x0F8, 0);

        write_hint_name(&mut didat, 0x110, 42, b"MessageBoxW");
        write_hint_name(&mut didat, 0x130, 108, b"RegOpenKeyExW");

        let pe_bytes = build_pe64_with_didat(
            0x1_4000_0000,
            &didat,
            Some(DataDirectory {
                virtual_address: base_va,
                size: 96,
            }),
        );
        let pe = Pe64Image::parse(&pe_bytes).expect("PE parse");

        let parsed = parse_delay_imports(&pe, &pe_bytes).expect("parse delay imports");
        assert_eq!(parsed.len(), 2);

        let d0 = &parsed[0];
        assert!(d0.uses_rva());
        assert_eq!(d0.attributes, DLATTR_RVA);
        assert_eq!(d0.dll_name, "user32.dll");
        assert_eq!(d0.module_handle_rva, base_va + 0x180);
        assert_eq!(d0.iat_rva, base_va + 0x190);
        assert_eq!(d0.int_rva, base_va + 0x0C0);
        assert_eq!(d0.bound_iat_rva, base_va + 0x1B0);
        assert_eq!(d0.unload_iat_rva, base_va + 0x1C0);
        assert_eq!(d0.timestamp, 0x1234_5678);
        assert_eq!(
            d0.entries,
            vec![
                DelayImportEntry {
                    slot_index: 0,
                    iat_rva: base_va + 0x190,
                    symbol: ImportSymbol::ByName {
                        hint: 42,
                        name: "MessageBoxW".to_owned(),
                    },
                },
                DelayImportEntry {
                    slot_index: 1,
                    iat_rva: base_va + 0x198,
                    symbol: ImportSymbol::ByOrdinal(17),
                },
            ]
        );
        assert_eq!(d0.entry_by_iat_rva(base_va + 0x198), Some(&d0.entries[1]));
        assert_eq!(d0.entry_by_iat_rva(base_va + 0x1A0), None);

        let d1 = &parsed[1];
        assert_eq!(d1.dll_name, "advapi32.dll");
        assert_eq!(d1.bound_iat_rva, 0);
        assert_eq!(d1.unload_iat_rva, 0);
        assert_eq!(d1.timestamp, 0xABCD_EF01);
        assert_eq!(
            d1.entries,
            vec![
                DelayImportEntry {
                    slot_index: 0,
                    iat_rva: base_va + 0x1D0,
                    symbol: ImportSymbol::ByOrdinal(5),
                },
                DelayImportEntry {
                    slot_index: 1,
                    iat_rva: base_va + 0x1D8,
                    symbol: ImportSymbol::ByName {
                        hint: 108,
                        name: "RegOpenKeyExW".to_owned(),
                    },
                },
                DelayImportEntry {
                    slot_index: 2,
                    iat_rva: base_va + 0x1E0,
                    symbol: ImportSymbol::ByOrdinal(999),
                },
            ]
        );

        let mapped = pe.map_image_buffer(&pe_bytes, None).expect("map image");
        let parsed_mapped =
            parse_delay_imports_from_mapped(&mapped, pe.optional.image_base).expect("mapped");
        assert_eq!(parsed_mapped, parsed);
    }

    #[test]
    fn parses_legacy_va_based_descriptor_and_int_thunks() {
        let image_base = 0x1000_0000u64;
        let base_va = 0x2000u32;
        let mut didat = vec![0u8; 0x200];

        // grAttrs == 0: all address fields in descriptor and INT are VAs = image_base + RVA.
        write_delay_descr(
            &mut didat,
            0x00,
            0,
            (image_base as u32) + base_va + 0x060,
            (image_base as u32) + base_va + 0x140,
            (image_base as u32) + base_va + 0x150,
            (image_base as u32) + base_va + 0x080,
            (image_base as u32) + base_va + 0x170,
            (image_base as u32) + base_va + 0x180,
            0x55AA_1122,
        );
        write_c_string(&mut didat, 0x060, b"shell32.dll");
        write_u64(&mut didat, 0x080, image_base + u64::from(base_va + 0x0C0));
        write_u64(&mut didat, 0x088, IMAGE_ORDINAL_FLAG64 | 256);
        write_u64(&mut didat, 0x090, 0);
        write_hint_name(&mut didat, 0x0C0, 9, b"ShellExecuteW");

        let pe_bytes = build_pe64_with_didat(
            image_base,
            &didat,
            Some(DataDirectory {
                virtual_address: base_va,
                size: 64,
            }),
        );
        let pe = Pe64Image::parse(&pe_bytes).expect("PE parse");
        let parsed = parse_delay_imports(&pe, &pe_bytes).expect("legacy VA parse");
        assert_eq!(parsed.len(), 1);
        let d = &parsed[0];
        assert!(!d.uses_rva());
        assert_eq!(d.dll_name, "shell32.dll");
        assert_eq!(d.module_handle_rva, base_va + 0x140);
        assert_eq!(d.iat_rva, base_va + 0x150);
        assert_eq!(d.int_rva, base_va + 0x080);
        assert_eq!(d.bound_iat_rva, base_va + 0x170);
        assert_eq!(d.unload_iat_rva, base_va + 0x180);
        assert_eq!(
            d.entries,
            vec![
                DelayImportEntry {
                    slot_index: 0,
                    iat_rva: base_va + 0x150,
                    symbol: ImportSymbol::ByName {
                        hint: 9,
                        name: "ShellExecuteW".to_owned(),
                    },
                },
                DelayImportEntry {
                    slot_index: 1,
                    iat_rva: base_va + 0x158,
                    symbol: ImportSymbol::ByOrdinal(256),
                },
            ]
        );

        let mapped = pe.map_image_buffer(&pe_bytes, None).expect("map image");
        let parsed_mapped =
            parse_delay_imports_from_mapped(&mapped, image_base).expect("legacy VA mapped");
        assert_eq!(parsed_mapped, parsed);
    }

    #[test]
    fn rejects_va_underflow_in_descriptor_and_int() {
        // Case 1: descriptor raw_name VA < image_base
        let image_base = 0x1_4000_0000u64;
        let base_va = 0x2000u32;
        let mut didat = vec![0u8; 0x200];
        write_delay_descr(&mut didat, 0x00, 0, 0x2060, 0, 0x2080, 0x20A0, 0, 0, 0);

        let dd = DataDirectory {
            virtual_address: base_va,
            size: 64,
        };
        let pe = synthetic_pe_image(image_base, base_va, 0x600, 0x200, Some(dd));
        let raw_pe = build_pe64_with_didat(image_base, &didat, Some(dd));
        let err = parse_delay_imports(&pe, &raw_pe).expect_err("descriptor VA underflow");
        assert!(err.message().contains("below image_base"), "{err}");

        let mapped = pe.map_image_buffer(&raw_pe, None).expect("map image");
        assert!(parse_delay_imports_from_mapped(&mapped, image_base).is_err());

        // Case 2: INT 64-bit VA < image_base while descriptor fields are >= image_base
        let base_32 = 0x1000_0000u64;
        let mut didat2 = vec![0u8; 0x200];
        write_delay_descr(
            &mut didat2,
            0x00,
            0,
            (base_32 as u32) + base_va + 0x060,
            0,
            (base_32 as u32) + base_va + 0x100,
            (base_32 as u32) + base_va + 0x080,
            0,
            0,
            0,
        );
        write_c_string(&mut didat2, 0x060, b"gdi32.dll");
        write_u64(&mut didat2, 0x080, 0x0000_2100); // VA < 0x1000_0000!
        write_u64(&mut didat2, 0x088, 0);

        let pe2 = synthetic_pe_image(base_32, base_va, 0x600, 0x200, Some(dd));
        let raw_pe2 = build_pe64_with_didat(base_32, &didat2, Some(dd));
        let err2 = parse_delay_imports(&pe2, &raw_pe2).expect_err("INT VA underflow");
        assert!(err2.message().contains("below image_base"), "{err2}");

        let mapped2 = pe2.map_image_buffer(&raw_pe2, None).expect("map image");
        assert!(parse_delay_imports_from_mapped(&mapped2, base_32).is_err());
    }

    #[test]
    fn rejects_truncated_descriptor_and_truncated_thunk() {
        let base_va = 0x2000u32;
        let mut didat = vec![0u8; 0x200];
        write_delay_descr(
            &mut didat,
            0x00,
            DLATTR_RVA,
            base_va + 0x060,
            0,
            base_va + 0x100,
            base_va + 0x080,
            0,
            0,
            0,
        );
        write_c_string(&mut didat, 0x060, b"kernel32.dll");
        write_u64(&mut didat, 0x080, IMAGE_ORDINAL_FLAG64 | 1);
        write_u64(&mut didat, 0x088, 0);

        // Directory size < 32 bytes
        let small_dd = DataDirectory {
            virtual_address: base_va,
            size: 16,
        };
        let pe_small = synthetic_pe_image(0x1_4000_0000, base_va, 0x600, 0x200, Some(small_dd));
        let raw_small = build_pe64_with_didat(0x1_4000_0000, &didat, Some(small_dd));
        assert!(parse_delay_imports(&pe_small, &raw_small).is_err());
        let mapped_small = pe_small.map_image_buffer(&raw_small, None).expect("map");
        assert!(parse_delay_imports_from_mapped(&mapped_small, 0x1_4000_0000).is_err());

        // Directory size not a multiple of 32 bytes (e.g. 48)
        let unaligned_dd = DataDirectory {
            virtual_address: base_va,
            size: 48,
        };
        let pe_unaligned =
            synthetic_pe_image(0x1_4000_0000, base_va, 0x600, 0x200, Some(unaligned_dd));
        let raw_unaligned = build_pe64_with_didat(0x1_4000_0000, &didat, Some(unaligned_dd));
        assert!(parse_delay_imports(&pe_unaligned, &raw_unaligned).is_err());
        let mapped_unaligned = pe_unaligned
            .map_image_buffer(&raw_unaligned, None)
            .expect("map");
        assert!(parse_delay_imports_from_mapped(&mapped_unaligned, 0x1_4000_0000).is_err());

        // Truncated raw file mid-descriptor (descriptor at offset 0x600, file ends at 0x610)
        let valid_dd = DataDirectory {
            virtual_address: base_va,
            size: 64,
        };
        let pe_valid = synthetic_pe_image(0x1_4000_0000, base_va, 0x600, 0x200, Some(valid_dd));
        let raw_full = build_pe64_with_didat(0x1_4000_0000, &didat, Some(valid_dd));
        assert!(parse_delay_imports(&pe_valid, &raw_full[..0x610]).is_err());

        // Truncated thunk table: INT starts 4 bytes before end of section/mapped image
        let mut trunc_didat = vec![0u8; 0x200];
        write_delay_descr(
            &mut trunc_didat,
            0x00,
            DLATTR_RVA,
            base_va + 0x060,
            0,
            base_va + 0x100,
            base_va + 0x1FC, // only 4 bytes left in 0x200-byte section!
            0,
            0,
            0,
        );
        write_c_string(&mut trunc_didat, 0x060, b"kernel32.dll");
        let raw_trunc_thunk = build_pe64_with_didat(0x1_4000_0000, &trunc_didat, Some(valid_dd));
        assert!(parse_delay_imports(&pe_valid, &raw_trunc_thunk).is_err());
        let mapped_trunc_thunk = pe_valid
            .map_image_buffer(&raw_trunc_thunk, None)
            .expect("map");
        assert!(
            parse_delay_imports_from_mapped(&mapped_trunc_thunk[..0x2200], 0x1_4000_0000).is_err()
        );
    }

    #[test]
    fn rejects_out_of_bounds_rvas_and_missing_nul_terminators() {
        let base_va = 0x2000u32;
        let dd = DataDirectory {
            virtual_address: base_va,
            size: 64,
        };
        let pe = synthetic_pe_image(0x1_4000_0000, base_va, 0x600, 0x200, Some(dd));

        // 1. Out-of-bounds directory RVA
        let oob_dd = DataDirectory {
            virtual_address: 0x9000,
            size: 64,
        };
        let pe_oob_dir = synthetic_pe_image(0x1_4000_0000, base_va, 0x600, 0x200, Some(oob_dd));
        let raw_oob_dir = build_pe64_with_didat(0x1_4000_0000, &[0u8; 0x200], Some(oob_dd));
        assert!(parse_delay_imports(&pe_oob_dir, &raw_oob_dir).is_err());
        let mapped_oob_dir = pe_oob_dir
            .map_image_buffer(&raw_oob_dir, None)
            .expect("map");
        assert!(parse_delay_imports_from_mapped(&mapped_oob_dir, 0x1_4000_0000).is_err());

        // 2. Out-of-bounds DLL name RVA
        let mut didat_bad_name = vec![0u8; 0x200];
        write_delay_descr(
            &mut didat_bad_name,
            0x00,
            DLATTR_RVA,
            0x8888,
            0,
            base_va + 0x100,
            0,
            0,
            0,
            0,
        );
        let raw_bad_name = build_pe64_with_didat(0x1_4000_0000, &didat_bad_name, Some(dd));
        assert!(parse_delay_imports(&pe, &raw_bad_name).is_err());
        let mapped_bad_name = pe.map_image_buffer(&raw_bad_name, None).expect("map");
        assert!(parse_delay_imports_from_mapped(&mapped_bad_name, 0x1_4000_0000).is_err());

        // 3. Out-of-bounds Hint/Name RVA
        let mut didat_bad_hint = vec![0u8; 0x200];
        write_delay_descr(
            &mut didat_bad_hint,
            0x00,
            DLATTR_RVA,
            base_va + 0x060,
            0,
            base_va + 0x100,
            base_va + 0x080,
            0,
            0,
            0,
        );
        write_c_string(&mut didat_bad_hint, 0x060, b"user32.dll");
        write_u64(&mut didat_bad_hint, 0x080, 0x9999);
        write_u64(&mut didat_bad_hint, 0x088, 0);
        let raw_bad_hint = build_pe64_with_didat(0x1_4000_0000, &didat_bad_hint, Some(dd));
        assert!(parse_delay_imports(&pe, &raw_bad_hint).is_err());
        let mapped_bad_hint = pe.map_image_buffer(&raw_bad_hint, None).expect("map");
        assert!(parse_delay_imports_from_mapped(&mapped_bad_hint, 0x1_4000_0000).is_err());

        // 4. Non-32-bit Hint/Name RVA when grAttrs has dlattrRva = 1
        let mut didat_hi_rva = vec![0u8; 0x200];
        write_delay_descr(
            &mut didat_hi_rva,
            0x00,
            DLATTR_RVA,
            base_va + 0x060,
            0,
            base_va + 0x100,
            base_va + 0x080,
            0,
            0,
            0,
        );
        write_c_string(&mut didat_hi_rva, 0x060, b"user32.dll");
        write_u64(&mut didat_hi_rva, 0x080, 0x0001_0000_0000_2100);
        write_u64(&mut didat_hi_rva, 0x088, 0);
        let raw_hi_rva = build_pe64_with_didat(0x1_4000_0000, &didat_hi_rva, Some(dd));
        assert!(parse_delay_imports(&pe, &raw_hi_rva).is_err());

        // 5. Missing NUL terminator at end of section (filled with 'A')
        let mut didat_no_nul = vec![b'A'; 0x200];
        didat_no_nul[0x00..0x40].fill(0);
        write_delay_descr(
            &mut didat_no_nul,
            0x00,
            DLATTR_RVA,
            base_va + 0x1F0, // last 16 bytes of section: all 'A', no NUL
            0,
            base_va + 0x100,
            0,
            0,
            0,
            0,
        );
        let raw_no_nul = build_pe64_with_didat(0x1_4000_0000, &didat_no_nul, Some(dd));
        assert!(parse_delay_imports(&pe, &raw_no_nul).is_err());

        // Same for mapped image when tail of mapped buffer has no NUL
        let mut mapped_no_nul = pe.map_image_buffer(&raw_no_nul, None).expect("map");
        // Fill virtual page slack after 0x2200 with non-zero bytes so there is no NUL anywhere after 0x21F0
        mapped_no_nul[0x2200..].fill(b'B');
        let err = parse_delay_imports_from_mapped(&mapped_no_nul, 0x1_4000_0000)
            .expect_err("unterminated DLL name in mapped image");
        assert!(err.message().contains("unterminated"), "{err}");
    }

    #[test]
    fn rejects_excessive_descriptor_and_thunk_counts() {
        // 1. Exceed MAX_DELAY_IMPORT_DESCRIPTORS (4096) without terminator
        let base_va = 0x2000u32;
        let count = MAX_DELAY_IMPORT_DESCRIPTORS + 1;
        let didat_len = count * DELAY_IMPORT_DESCRIPTOR_SIZE + 0x100;
        let mut didat = vec![0u8; didat_len];
        let name_off = count * DELAY_IMPORT_DESCRIPTOR_SIZE;
        write_c_string(&mut didat, name_off, b"imm32.dll");
        for i in 0..count {
            write_delay_descr(
                &mut didat,
                i * DELAY_IMPORT_DESCRIPTOR_SIZE,
                DLATTR_RVA,
                base_va + name_off as u32,
                0,
                0,
                0,
                0,
                0,
                0,
            );
        }
        let dd = DataDirectory {
            virtual_address: base_va,
            size: (count * DELAY_IMPORT_DESCRIPTOR_SIZE) as u32,
        };
        let raw_pe = build_pe64_with_didat(0x1_4000_0000, &didat, Some(dd));
        let pe = synthetic_pe_image(0x1_4000_0000, base_va, 0x600, didat_len as u32, Some(dd));
        let err = parse_delay_imports(&pe, &raw_pe).expect_err("descriptor cap");
        assert!(err.message().contains("safety limit"), "{err}");

        // 2. Exceed MAX_DELAY_THUNKS_PER_DLL (65536) without terminator
        let thunk_count = MAX_DELAY_THUNKS_PER_DLL + 1;
        let int_off = 0x100usize;
        let didat2_len = int_off + thunk_count * 8;
        let mut didat2 = vec![0u8; didat2_len];
        write_delay_descr(
            &mut didat2,
            0x00,
            DLATTR_RVA,
            base_va + 0x060,
            0,
            base_va + 0x080,
            base_va + int_off as u32,
            0,
            0,
            0,
        );
        write_c_string(&mut didat2, 0x060, b"ole32.dll");
        for i in 0..thunk_count {
            write_u64(&mut didat2, int_off + i * 8, IMAGE_ORDINAL_FLAG64 | 1);
        }
        let dd2 = DataDirectory {
            virtual_address: base_va,
            size: 64,
        };
        let raw_pe2 = build_pe64_with_didat(0x1_4000_0000, &didat2, Some(dd2));
        let pe2 = synthetic_pe_image(0x1_4000_0000, base_va, 0x600, didat2_len as u32, Some(dd2));
        let err2 = parse_delay_imports(&pe2, &raw_pe2).expect_err("thunk cap");
        assert!(err2.message().contains("safety limit"), "{err2}");
    }

    #[test]
    fn rejects_invalid_mapped_image_headers() {
        assert!(parse_delay_imports_from_mapped(&[], 0x1_4000_0000).is_err());
        let mut bad_mz = vec![0u8; 0x200];
        bad_mz[0..2].copy_from_slice(b"NO");
        assert!(parse_delay_imports_from_mapped(&bad_mz, 0x1_4000_0000).is_err());
    }
}
