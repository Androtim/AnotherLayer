//! PE32+ Delay-Load Import Table (`IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT`) parser
//! and lazy on-demand IAT patcher.
//!
//! Real Windows x86-64 binaries compiled with `/DELAYLOAD:<dll>` store lazy
//! import descriptors (`ImgDelayDescr`) pointing to an initially-stubbed delay
//! IAT in `.didat`. On first call, the loader resolves the module (with API-Set
//! schema canonicalization), patches the target IAT slot and optional `HMODULE`
//! cache slot in mapped memory, and returns the resolved host/thunk address.

use al_core::AlError;

use crate::{
    apiset::canonical_module_name, charge_import_name_bytes, charge_import_symbol_budget,
    parse_thunk_table64, read_c_string, read_u32, rva_raw_remaining, DataDirectory, ImportSymbol,
    OptionalHeader64, SectionHeader, IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT, IMAGE_ORDINAL_FLAG64,
    IMPORT_ORDINAL_RESERVED_MASK64,
};

const DELAY_IMPORT_DESCRIPTOR_SIZE: usize = 32;
const MAX_DELAY_IMPORT_DESCRIPTORS: usize = 4096;
const MAX_DELAY_THUNKS_PER_DLL: usize = 65_536;
const DELAY_LOAD_ATTR_RVA: u32 = 1;

/// Parsed PE32+ `ImgDelayDescr` delay-load import entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DelayImportDescriptor {
    /// Descriptor flags (`grAttrs`, bit 0 = 1 indicates RVA encoding).
    pub attributes: u32,
    /// `true` when descriptor addresses are image-relative RVAs (`grAttrs & 1 != 0`).
    pub uses_rva: bool,
    /// Raw DLL name embedded in the PE binary.
    pub dll_name: String,
    /// Canonical module name resolved via [`crate::apiset::canonical_module_name`].
    pub canonical_dll_name: String,
    /// RVA of the cached `HMODULE` pointer slot (`phmod`), or `0` if absent.
    pub module_handle_rva: u32,
    /// RVA of the writable delay IAT (`pIAT`).
    pub iat_rva: u32,
    /// RVA of the delay Import Name Table (`pINT`).
    pub int_rva: u32,
    /// Optional RVA of the bound delay IAT (`pBoundIAT`).
    pub bound_iat_rva: u32,
    /// Optional RVA of the unload delay IAT (`pUnloadIAT`).
    pub unload_iat_rva: u32,
    /// Optional timestamp (`dwTimeStamp`).
    pub timestamp: u32,
    /// Delay-loaded symbols belonging to this descriptor in IAT slot order.
    pub symbols: Vec<ImportSymbol>,
}

/// Summary returned after resolving and patching a delay-load IAT slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DelayImportResolution {
    /// Raw DLL name on the descriptor.
    pub dll_name: String,
    /// Canonical host module name after API-Set schema lookup.
    pub canonical_dll_name: String,
    /// Resolved symbol metadata.
    pub symbol: ImportSymbol,
    /// Zero-based index within the descriptor's delay IAT.
    pub slot_index: usize,
    /// RVA of the patched 8-byte IAT slot.
    pub iat_slot_rva: u32,
    /// RVA of the patched `HMODULE` cache slot (`0` if descriptor had none).
    pub module_handle_rva: u32,
    /// Module handle written to `module_handle_rva` (if non-zero).
    pub module_handle: u64,
    /// Resolved 64-bit target function pointer written to `iat_slot_rva`.
    pub resolved_address: u64,
}

/// Parses `IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT` (`data_directories[13]`).
///
/// Returns an empty vector when the PE image has no delay-load directory.
pub fn parse_delay_imports(
    bytes: &[u8],
    optional: &OptionalHeader64,
    sections: &[SectionHeader],
) -> Result<Vec<DelayImportDescriptor>, AlError> {
    let Some(delay_dir) = optional
        .data_directories
        .get(IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT)
        .copied()
        .filter(DataDirectory::is_present)
    else {
        return Ok(Vec::new());
    };

    let dir_size = delay_dir.size as usize;
    if dir_size < DELAY_IMPORT_DESCRIPTOR_SIZE {
        return Err(AlError::parse(
            "pe64.delay_import",
            format!(
                "delay-import directory size {dir_size} smaller than {DELAY_IMPORT_DESCRIPTOR_SIZE}-byte ImgDelayDescr"
            ),
        ));
    }
    if dir_size % DELAY_IMPORT_DESCRIPTOR_SIZE != 0 {
        return Err(AlError::parse(
            "pe64.delay_import",
            format!(
                "delay-import directory size {dir_size} is not a multiple of {DELAY_IMPORT_DESCRIPTOR_SIZE} bytes"
            ),
        ));
    }

    let (base_desc_off, sec_remaining) = rva_raw_remaining(sections, delay_dir.virtual_address)
        .ok_or_else(|| {
            AlError::parse(
                "pe64.delay_import",
                "delay-import directory RVA does not map to any section",
            )
        })?;
    if dir_size > sec_remaining {
        return Err(AlError::parse(
            "pe64.delay_import",
            format!(
                "delay-import directory size {dir_size} exceeds containing section raw bounds ({sec_remaining} bytes)"
            ),
        ));
    }
    let dir_end = base_desc_off.checked_add(dir_size).ok_or_else(|| {
        AlError::parse(
            "pe64.delay_import",
            "delay-import directory offset overflow",
        )
    })?;
    if dir_end > bytes.len() {
        return Err(AlError::parse(
            "pe64.delay_import",
            "delay-import directory extends past end of PE buffer",
        ));
    }
    let mut desc_off = base_desc_off;

    let mut descriptors = Vec::new();
    let mut total_symbols = 0usize;
    let mut total_name_bytes = 0usize;
    let mut terminated = false;
    for idx in 0..MAX_DELAY_IMPORT_DESCRIPTORS {
        let byte_off = idx
            .checked_mul(DELAY_IMPORT_DESCRIPTOR_SIZE)
            .ok_or_else(|| {
                AlError::parse(
                    "pe64.delay_import",
                    "delay-import descriptor byte offset overflow",
                )
            })?;
        if byte_off >= dir_size {
            return Err(AlError::parse(
                "pe64.delay_import",
                "delay-import descriptor table reached directory size without terminator",
            ));
        }
        let desc_end = desc_off
            .checked_add(DELAY_IMPORT_DESCRIPTOR_SIZE)
            .ok_or_else(|| {
                AlError::parse(
                    "pe64.delay_import",
                    "delay-import descriptor offset overflow",
                )
            })?;
        if desc_end > dir_end {
            return Err(AlError::parse(
                "pe64.delay_import",
                "delay-import descriptor extends past directory or PE buffer bounds",
            ));
        }

        let attributes = read_u32(bytes, desc_off)?;
        let raw_name = read_u32(bytes, desc_off + 4)?;
        let raw_hmod = read_u32(bytes, desc_off + 8)?;
        let raw_iat = read_u32(bytes, desc_off + 12)?;
        let raw_int = read_u32(bytes, desc_off + 16)?;
        let raw_bound_iat = read_u32(bytes, desc_off + 20)?;
        let raw_unload_iat = read_u32(bytes, desc_off + 24)?;
        let timestamp = read_u32(bytes, desc_off + 28)?;

        if (attributes == 0
            && raw_name == 0
            && raw_hmod == 0
            && raw_iat == 0
            && raw_int == 0
            && raw_bound_iat == 0
            && raw_unload_iat == 0
            && timestamp == 0)
            || raw_name == 0
        {
            terminated = true;
            break;
        }

        let uses_rva = (attributes & DELAY_LOAD_ATTR_RVA) != 0;
        let name_rva = field_to_rva(uses_rva, raw_name, optional.image_base)?;
        let module_handle_rva = field_to_rva(uses_rva, raw_hmod, optional.image_base)?;
        let iat_rva = field_to_rva(uses_rva, raw_iat, optional.image_base)?;
        let int_rva = field_to_rva(uses_rva, raw_int, optional.image_base)?;
        let bound_iat_rva = field_to_rva(uses_rva, raw_bound_iat, optional.image_base)?;
        let unload_iat_rva = field_to_rva(uses_rva, raw_unload_iat, optional.image_base)?;

        if name_rva == 0 {
            return Err(AlError::parse(
                "pe64.delay_import",
                "delay-import DLL name RVA resolved to 0",
            ));
        }
        let dll_name = read_section_c_string(bytes, sections, name_rva, "DLL name")?;
        if dll_name.is_empty() {
            return Err(AlError::parse(
                "pe64.delay_import",
                "delay-import descriptor has empty DLL name",
            ));
        }
        charge_import_name_bytes(&mut total_name_bytes, dll_name.len(), "pe64.delay_import")?;
        let canonical_dll_name = canonical_module_name(&dll_name);

        // Spec: Delay-load `pIAT` holds helper-thunk VAs, never Hint/Name RVAs, so only
        // parse the Import Name Table (`int_rva`). Legacy VA descriptors (`!uses_rva`)
        // store 64-bit VAs in the INT that must be rebased by subtracting `image_base`.
        let symbols = if int_rva != 0 {
            parse_delay_int_table64(
                bytes,
                sections,
                int_rva,
                uses_rva,
                optional.image_base,
                &mut total_symbols,
                &mut total_name_bytes,
            )?
        } else {
            Vec::new()
        };

        descriptors.push(DelayImportDescriptor {
            attributes,
            uses_rva,
            dll_name,
            canonical_dll_name,
            module_handle_rva,
            iat_rva,
            int_rva,
            bound_iat_rva,
            unload_iat_rva,
            timestamp,
            symbols,
        });

        desc_off = desc_off
            .checked_add(DELAY_IMPORT_DESCRIPTOR_SIZE)
            .ok_or_else(|| {
                AlError::parse(
                    "pe64.delay_import",
                    "delay-import descriptor offset overflow",
                )
            })?;
    }

    if !terminated {
        return Err(AlError::parse(
            "pe64.delay_import",
            "delay-import descriptor table exceeded safety limit without terminator",
        ));
    }

    Ok(descriptors)
}

fn parse_delay_int_table64(
    bytes: &[u8],
    sections: &[SectionHeader],
    table_rva: u32,
    uses_rva: bool,
    image_base: u64,
    total_symbols: &mut usize,
    total_name_bytes: &mut usize,
) -> Result<Vec<ImportSymbol>, AlError> {
    if uses_rva {
        return parse_thunk_table64(bytes, sections, table_rva, total_symbols, total_name_bytes);
    }
    let (base_thunk_off, sec_remaining) =
        rva_raw_remaining(sections, table_rva).ok_or_else(|| {
            AlError::parse(
                "pe64.delay_import",
                format!("delay-import INT RVA 0x{table_rva:08x} unmapped"),
            )
        })?;
    let max_thunk_bytes = sec_remaining.min(bytes.len().saturating_sub(base_thunk_off));
    let thunk_limit_end = base_thunk_off
        .checked_add(max_thunk_bytes)
        .ok_or_else(|| AlError::parse("pe64.delay_import", "delay-import INT offset overflow"))?;
    let mut thunk_off = base_thunk_off;
    let mut symbols = Vec::new();
    let mut terminated = false;
    for _ in 0..MAX_DELAY_THUNKS_PER_DLL {
        let thunk_end = thunk_off.checked_add(8).ok_or_else(|| {
            AlError::parse("pe64.delay_import", "delay-import thunk offset overflow")
        })?;
        if thunk_end > thunk_limit_end {
            return Err(AlError::parse(
                "pe64.delay_import",
                "delay-import INT extends past section or buffer bounds",
            ));
        }
        let entry = crate::read_u64(bytes, thunk_off)?;
        if entry == 0 {
            terminated = true;
            break;
        }
        if (entry & IMAGE_ORDINAL_FLAG64) != 0 {
            if (entry & IMPORT_ORDINAL_RESERVED_MASK64) != 0 {
                return Err(AlError::parse(
                    "pe64.delay_import",
                    format!("delay-import ordinal entry 0x{entry:016x} has non-zero reserved bits"),
                ));
            }
            charge_import_symbol_budget(total_symbols, "pe64.delay_import")?;
            symbols.push(ImportSymbol::ByOrdinal((entry & 0xFFFF) as u16));
        } else {
            let delta = entry.checked_sub(image_base).ok_or_else(|| {
                AlError::parse(
                    "pe64.delay_import",
                    format!("legacy delay-import INT VA 0x{entry:016x} below image base"),
                )
            })?;
            let hint_name_rva = u32::try_from(delta).map_err(|_| {
                AlError::parse(
                    "pe64.delay_import",
                    "legacy delay-import INT RVA exceeds 32-bit range",
                )
            })?;
            if hint_name_rva == 0 {
                return Err(AlError::parse(
                    "pe64.delay_import",
                    "legacy delay-import hint/name RVA resolved to 0",
                ));
            }
            let (hint_name_off, sec_rem) =
                rva_raw_remaining(sections, hint_name_rva).ok_or_else(|| {
                    AlError::parse(
                        "pe64.delay_import",
                        format!("delay-import hint/name RVA 0x{hint_name_rva:08x} unmapped"),
                    )
                })?;
            if sec_rem < 2 {
                return Err(AlError::parse(
                    "pe64.delay_import",
                    "delay-import hint/name entry extends past section bounds",
                ));
            }
            let hint_end = hint_name_off.checked_add(sec_rem).ok_or_else(|| {
                AlError::parse(
                    "pe64.delay_import",
                    "delay-import hint/name offset overflow",
                )
            })?;
            let bounded_end = hint_end.min(bytes.len());
            let hint = crate::read_u16(&bytes[..bounded_end], hint_name_off)?;
            let name_off = hint_name_off.checked_add(2).ok_or_else(|| {
                AlError::parse(
                    "pe64.delay_import",
                    "delay-import hint/name offset overflow",
                )
            })?;
            let name = read_c_string(&bytes[..bounded_end], name_off)?;
            if name.is_empty() {
                return Err(AlError::parse(
                    "pe64.delay_import",
                    "delay-import hint/name entry has empty symbol name",
                ));
            }
            charge_import_name_bytes(total_name_bytes, name.len(), "pe64.delay_import")?;
            charge_import_symbol_budget(total_symbols, "pe64.delay_import")?;
            symbols.push(ImportSymbol::ByName { hint, name });
        }
        thunk_off = thunk_end;
    }
    if !terminated {
        return Err(AlError::parse(
            "pe64.delay_import",
            "delay-import INT exceeded safety limit without terminator",
        ));
    }
    Ok(symbols)
}

/// Looks up the descriptor, slot index, and symbol corresponding to a delay-IAT slot RVA.
#[must_use]
pub fn find_delay_import_slot(
    descriptors: &[DelayImportDescriptor],
    iat_slot_rva: u32,
) -> Option<(&DelayImportDescriptor, usize, &ImportSymbol)> {
    for desc in descriptors {
        if desc.iat_rva == 0 || iat_slot_rva < desc.iat_rva {
            continue;
        }
        let delta = iat_slot_rva - desc.iat_rva;
        if delta % 8 != 0 {
            continue;
        }
        let slot_index = (delta / 8) as usize;
        if let Some(sym) = desc.symbols.get(slot_index) {
            return Some((desc, slot_index, sym));
        }
    }
    None
}

/// Lazily resolves a delay-load import identified by `iat_slot_rva` and patches
/// both the 64-bit IAT slot and the descriptor's `HMODULE` cache slot inside
/// `mapped_image`.
///
/// The `resolver` closure receives `(canonical_dll_name, symbol)` and returns
/// `Some((module_handle, resolved_proc_address))` on success.
pub fn resolve_delay_import<F>(
    mapped_image: &mut [u8],
    descriptors: &[DelayImportDescriptor],
    iat_slot_rva: u32,
    mut resolver: F,
) -> Result<DelayImportResolution, AlError>
where
    F: FnMut(&str, &ImportSymbol) -> Option<(u64, u64)>,
{
    let (desc, slot_index, symbol) =
        find_delay_import_slot(descriptors, iat_slot_rva).ok_or_else(|| {
            AlError::invalid_input(
                "pe64.delay_import",
                format!("delay-import IAT slot RVA 0x{iat_slot_rva:08x} not registered"),
            )
        })?;

    let (module_handle, resolved_address) =
        resolver(&desc.canonical_dll_name, symbol).ok_or_else(|| {
            AlError::new(
                al_core::ErrorKind::Unsupported,
                "pe64.delay_import",
                format!(
                    "failed to resolve delay import {} ({}): {:?}",
                    desc.dll_name, desc.canonical_dll_name, symbol
                ),
            )
        })?;

    patch_delay_slot_in_image(
        mapped_image,
        desc,
        slot_index,
        symbol,
        module_handle,
        resolved_address,
    )
}

/// Patches a single delay-load slot index directly inside a mapped PE64 buffer.
pub fn patch_delay_slot_in_image(
    mapped_image: &mut [u8],
    descriptor: &DelayImportDescriptor,
    slot_index: usize,
    symbol: &ImportSymbol,
    module_handle: u64,
    resolved_address: u64,
) -> Result<DelayImportResolution, AlError> {
    if descriptor.iat_rva == 0 {
        return Err(AlError::invalid_input(
            "pe64.delay_import",
            "delay-import descriptor has null iat_rva",
        ));
    }
    let slot_offset = slot_index
        .checked_mul(8)
        .and_then(|b| u32::try_from(b).ok())
        .and_then(|b| descriptor.iat_rva.checked_add(b))
        .ok_or_else(|| AlError::parse("pe64.delay_import", "delay-IAT slot RVA overflow"))?;

    // Validate both target slots before mutating `mapped_image` so an out-of-bounds
    // `phmod` cache slot never leaves a half-patched delay IAT slot.
    let should_check_hmod = descriptor.module_handle_rva != 0 && module_handle != 0;
    let existing_hmod = if should_check_hmod {
        Some(read_u64_at_rva(mapped_image, descriptor.module_handle_rva)?)
    } else {
        None
    };

    write_u64_at_rva(mapped_image, slot_offset, resolved_address)?;

    if existing_hmod == Some(0) {
        write_u64_at_rva(mapped_image, descriptor.module_handle_rva, module_handle)?;
    }

    Ok(DelayImportResolution {
        dll_name: descriptor.dll_name.clone(),
        canonical_dll_name: descriptor.canonical_dll_name.clone(),
        symbol: symbol.clone(),
        slot_index,
        iat_slot_rva: slot_offset,
        module_handle_rva: descriptor.module_handle_rva,
        module_handle,
        resolved_address,
    })
}

fn read_section_c_string(
    bytes: &[u8],
    sections: &[SectionHeader],
    rva: u32,
    what: &str,
) -> Result<String, AlError> {
    let (off, sec_rem) = rva_raw_remaining(sections, rva).ok_or_else(|| {
        AlError::parse(
            "pe64.delay_import",
            format!("delay-import {what} RVA 0x{rva:08x} unmapped"),
        )
    })?;
    let end = off.checked_add(sec_rem).ok_or_else(|| {
        AlError::parse(
            "pe64.delay_import",
            format!("delay-import {what} offset overflow"),
        )
    })?;
    let bounded_end = end.min(bytes.len());
    read_c_string(&bytes[..bounded_end], off)
}

fn field_to_rva(uses_rva: bool, raw_field: u32, preferred_image_base: u64) -> Result<u32, AlError> {
    if raw_field == 0 || uses_rva {
        return Ok(raw_field);
    }
    let delta = u64::from(raw_field)
        .checked_sub(preferred_image_base)
        .ok_or_else(|| {
            AlError::parse(
                "pe64.delay_import",
                format!(
                    "legacy VA delay-import field 0x{raw_field:08x} below ImageBase 0x{preferred_image_base:016x}"
                ),
            )
        })?;
    u32::try_from(delta).map_err(|_| {
        AlError::parse(
            "pe64.delay_import",
            "legacy VA delay-import RVA exceeds 32-bit range",
        )
    })
}

fn read_u64_at_rva(mapped_image: &[u8], rva: u32) -> Result<u64, AlError> {
    let off = rva as usize;
    let end = off
        .checked_add(8)
        .ok_or_else(|| AlError::parse("pe64.delay_import", "delay-import read RVA overflow"))?;
    let slice = mapped_image.get(off..end).ok_or_else(|| {
        AlError::parse(
            "pe64.delay_import",
            format!("delay-import read RVA 0x{rva:08x} out of mapped image bounds"),
        )
    })?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn write_u64_at_rva(mapped_image: &mut [u8], rva: u32, value: u64) -> Result<(), AlError> {
    let off = rva as usize;
    let end = off
        .checked_add(8)
        .ok_or_else(|| AlError::parse("pe64.delay_import", "delay-import write RVA overflow"))?;
    let slice = mapped_image.get_mut(off..end).ok_or_else(|| {
        AlError::parse(
            "pe64.delay_import",
            format!("delay-import write RVA 0x{rva:08x} out of mapped image bounds"),
        )
    })?;
    slice.copy_from_slice(&value.to_le_bytes());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Pe64Image, IMAGE_ORDINAL_FLAG64};

    #[test]
    fn parses_and_lazily_patches_delay_import_descriptor_with_apiset() {
        let mut pe_bytes = vec![0u8; 0x1600];
        pe_bytes[0..2].copy_from_slice(b"MZ");
        pe_bytes[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        pe_bytes[0x80..0x84].copy_from_slice(b"PE\0\0");

        let coff = 0x84usize;
        pe_bytes[coff..coff + 2].copy_from_slice(&0x8664u16.to_le_bytes());
        pe_bytes[coff + 2..coff + 4].copy_from_slice(&2u16.to_le_bytes());
        pe_bytes[coff + 16..coff + 18].copy_from_slice(&0x00F0u16.to_le_bytes());
        pe_bytes[coff + 18..coff + 20].copy_from_slice(&0x0022u16.to_le_bytes());

        let opt = coff + 20;
        pe_bytes[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes());
        pe_bytes[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes());
        pe_bytes[opt + 24..opt + 32].copy_from_slice(&0x1_4000_0000u64.to_le_bytes());
        pe_bytes[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes());
        pe_bytes[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes());
        pe_bytes[opt + 56..opt + 60].copy_from_slice(&0x3000u32.to_le_bytes());
        pe_bytes[opt + 60..opt + 64].copy_from_slice(&0x400u32.to_le_bytes());
        pe_bytes[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());

        // DataDirectory[13] = IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT at RVA 0x2000, size 64
        let dd_delay = opt + 112 + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8;
        pe_bytes[dd_delay..dd_delay + 4].copy_from_slice(&0x2000u32.to_le_bytes());
        pe_bytes[dd_delay + 4..dd_delay + 8].copy_from_slice(&64u32.to_le_bytes());

        // Sections: .text (RVA 0x1000, raw 0x400), .didat (RVA 0x2000, raw 0x800, size 0xE00)
        let sec0 = opt + 0x00F0;
        pe_bytes[sec0..sec0 + 5].copy_from_slice(b".text");
        pe_bytes[sec0 + 8..sec0 + 12].copy_from_slice(&0x200u32.to_le_bytes());
        pe_bytes[sec0 + 12..sec0 + 16].copy_from_slice(&0x1000u32.to_le_bytes());
        pe_bytes[sec0 + 16..sec0 + 20].copy_from_slice(&0x200u32.to_le_bytes());
        pe_bytes[sec0 + 20..sec0 + 24].copy_from_slice(&0x400u32.to_le_bytes());
        pe_bytes[sec0 + 36..sec0 + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes());

        let sec1 = sec0 + 40;
        pe_bytes[sec1..sec1 + 6].copy_from_slice(b".didat");
        pe_bytes[sec1 + 8..sec1 + 12].copy_from_slice(&0xE00u32.to_le_bytes());
        pe_bytes[sec1 + 12..sec1 + 16].copy_from_slice(&0x2000u32.to_le_bytes());
        pe_bytes[sec1 + 16..sec1 + 20].copy_from_slice(&0xE00u32.to_le_bytes());
        pe_bytes[sec1 + 20..sec1 + 24].copy_from_slice(&0x800u32.to_le_bytes());
        pe_bytes[sec1 + 36..sec1 + 40].copy_from_slice(&0xC000_0040u32.to_le_bytes());

        // .text entry ret
        pe_bytes[0x400] = 0xC3;

        // Build ImgDelayDescr at RVA 0x2000 (file off 0x800):
        // hmod @ 0x2060, delay IAT @ 0x2080, delay INT @ 0x20A0, DLL name @ 0x20C0, Hint/Name @ 0x2100
        let d = 0x800usize;
        pe_bytes[d..d + 4].copy_from_slice(&1u32.to_le_bytes()); // grAttrs = 1 (RVA)
        pe_bytes[d + 4..d + 8].copy_from_slice(&0x20C0u32.to_le_bytes()); // szName
        pe_bytes[d + 8..d + 12].copy_from_slice(&0x2060u32.to_le_bytes()); // phmod
        pe_bytes[d + 12..d + 16].copy_from_slice(&0x2080u32.to_le_bytes()); // pIAT
        pe_bytes[d + 16..d + 20].copy_from_slice(&0x20A0u32.to_le_bytes()); // pINT

        // DLL name at 0x20C0 (file 0x8C0)
        let dll = b"api-ms-win-core-sysinfo-l1-2-0.dll\0";
        pe_bytes[0x8C0..0x8C0 + dll.len()].copy_from_slice(dll);

        // Stub value initially in IAT[0] (0x2080) and IAT[1] (0x2088)
        pe_bytes[0x880..0x888].copy_from_slice(&0x1_4000_1050u64.to_le_bytes());
        pe_bytes[0x888..0x890].copy_from_slice(&0x1_4000_1070u64.to_le_bytes());

        // INT at 0x20A0 (file 0x8A0): slot 0 = ByName("GetSystemInfo"), slot 1 = ByOrdinal(99)
        pe_bytes[0x8A0..0x8A8].copy_from_slice(&0x2100u64.to_le_bytes());
        pe_bytes[0x8A8..0x8B0].copy_from_slice(&(IMAGE_ORDINAL_FLAG64 | 99u64).to_le_bytes());
        pe_bytes[0x8B0..0x8B8].copy_from_slice(&0u64.to_le_bytes());

        // Hint/Name at 0x2100 (file 0x900)
        pe_bytes[0x900..0x902].copy_from_slice(&7u16.to_le_bytes());
        let sym = b"GetSystemInfo\0";
        pe_bytes[0x902..0x902 + sym.len()].copy_from_slice(sym);

        let pe = Pe64Image::parse(&pe_bytes).expect("PE parse should succeed");
        assert_eq!(pe.delay_imports.len(), 1);
        let desc = &pe.delay_imports[0];
        assert!(desc.uses_rva);
        assert_eq!(desc.dll_name, "api-ms-win-core-sysinfo-l1-2-0.dll");
        assert_eq!(desc.canonical_dll_name, "kernel32.dll");
        assert_eq!(desc.symbols.len(), 2);
        assert_eq!(
            desc.symbols[0],
            ImportSymbol::ByName {
                hint: 7,
                name: "GetSystemInfo".to_string(),
            }
        );
        assert_eq!(desc.symbols[1], ImportSymbol::ByOrdinal(99));

        let mut mapped = pe.map_image_buffer(&pe_bytes, None).expect("map image");
        let res = resolve_delay_import(&mut mapped, &pe.delay_imports, 0x2080, |dll, sym| {
            assert_eq!(dll, "kernel32.dll");
            match sym {
                ImportSymbol::ByName { name, .. } if name == "GetSystemInfo" => {
                    Some((0x7FFE_0001_0000, 0x7FFE_0001_1234))
                }
                _ => None,
            }
        })
        .expect("lazy delay import resolution should succeed");

        assert_eq!(res.resolved_address, 0x7FFE_0001_1234);
        assert_eq!(
            read_u64_at_rva(&mapped, 0x2080).expect("read patched IAT"),
            0x7FFE_0001_1234
        );
        assert_eq!(
            read_u64_at_rva(&mapped, 0x2060).expect("read patched HMODULE"),
            0x7FFE_0001_0000
        );
        // Second delay slot remains untouched until called lazily.
        assert_eq!(
            read_u64_at_rva(&mapped, 0x2088).expect("second slot remains stub"),
            0x1_4000_1070
        );
    }
}
