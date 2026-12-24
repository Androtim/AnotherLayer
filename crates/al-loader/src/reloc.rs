//! From-scratch PE32+ Base Relocation Directory (`.reloc`, `DataDirectory[5]`) parser and applier.
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#the-reloc-section-image-only

use crate::{read_u16, read_u32, rva_raw_remaining, Pe64Image, IMAGE_DIRECTORY_ENTRY_BASERELOC};
use al_core::{AlError, FlightRecorder, RelocKindMetric};
use std::time::Instant;

/// Byte size of an `IMAGE_BASE_RELOCATION` block header (`VirtualAddress` + `SizeOfBlock`).
pub const RELOC_BLOCK_HEADER_SIZE: usize = 8;
const MAX_RELOC_BLOCKS: usize = 65_536;
const MAX_RELOC_ENTRIES: usize = 4_194_304;

/// Canonical PE/COFF base relocation type codes (`IMAGE_REL_BASED_*`).
pub const IMAGE_REL_BASED_ABSOLUTE: u16 = 0;
pub const IMAGE_REL_BASED_HIGH: u16 = 1;
pub const IMAGE_REL_BASED_LOW: u16 = 2;
pub const IMAGE_REL_BASED_HIGHLOW: u16 = 3;
pub const IMAGE_REL_BASED_HIGHADJ: u16 = 4;
pub const IMAGE_REL_BASED_DIR64: u16 = 10;

/// Base relocation type codes defined in Microsoft PE/COFF `.reloc` blocks.
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#base-relocation-types
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelocationType {
    /// `IMAGE_REL_BASED_ABSOLUTE` (0) — skipped padding entry.
    Absolute,
    /// `IMAGE_REL_BASED_HIGH` (1) — adds high 16 bits of 32-bit delta to 16-bit field.
    High,
    /// `IMAGE_REL_BASED_LOW` (2) — adds low 16 bits of 32-bit delta to 16-bit field.
    Low,
    /// `IMAGE_REL_BASED_HIGHLOW` (3) — adds 32-bit delta to 32-bit field at RVA.
    HighLow,
    /// `IMAGE_REL_BASED_HIGHADJ` (4) — 2-slot entry: high 16 bits adjusted with trailing signed 16-bit low part.
    HighAdj(i16),
    /// `IMAGE_REL_BASED_DIR64` (10) — adds 64-bit delta to 64-bit field at RVA.
    Dir64,
    /// Unhandled or architecture-specific relocation type code.
    Unknown(u16),
}

impl RelocationType {
    #[must_use]
    pub const fn from_raw(raw: u16) -> Self {
        match raw {
            IMAGE_REL_BASED_ABSOLUTE => Self::Absolute,
            IMAGE_REL_BASED_HIGH => Self::High,
            IMAGE_REL_BASED_LOW => Self::Low,
            IMAGE_REL_BASED_HIGHLOW => Self::HighLow,
            IMAGE_REL_BASED_HIGHADJ => Self::HighAdj(0),
            IMAGE_REL_BASED_DIR64 => Self::Dir64,
            other => Self::Unknown(other),
        }
    }
}

/// Single parsed relocation fixup entry inside a `BaseRelocationBlock`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BaseRelocationEntry {
    pub kind: RelocationType,
    pub offset: u16,
    pub rva: u32,
}

/// Parsed `IMAGE_BASE_RELOCATION` block covering a 4 KiB page RVA.
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#base-relocation-block
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BaseRelocationBlock {
    pub page_rva: u32,
    pub block_size: u32,
    pub entries: Vec<BaseRelocationEntry>,
}

/// Complete parsed `.reloc` directory.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BaseRelocationTable {
    pub blocks: Vec<BaseRelocationBlock>,
    pub total_entries: usize,
}

/// Summary counters returned after applying relocations to a mapped image buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RelocationApplyReport {
    pub applied_total: u64,
    pub dir64_count: u64,
    pub highlow_count: u64,
    pub absolute_count: u64,
    pub delta: i64,
}

/// Parses `DataDirectory[5]` (`IMAGE_DIRECTORY_ENTRY_BASERELOC`) from raw PE32+ file bytes.
pub fn parse_base_relocations(
    bytes: &[u8],
    pe: &Pe64Image,
) -> Result<BaseRelocationTable, AlError> {
    let Some(dir) = pe
        .optional
        .data_directories
        .get(IMAGE_DIRECTORY_ENTRY_BASERELOC)
        .copied()
        .filter(|d| d.is_present())
    else {
        return Ok(BaseRelocationTable::default());
    };

    let (base_off, section_remaining) = rva_raw_remaining(&pe.sections, dir.virtual_address)
        .ok_or_else(|| {
            AlError::parse(
                "pe64::reloc",
                format!(
                    "base relocation directory RVA 0x{:08x} unmapped",
                    dir.virtual_address
                ),
            )
        })?;

    let dir_size = dir.size as usize;
    if dir_size > section_remaining {
        return Err(AlError::parse(
            "pe64::reloc",
            format!(
                "base relocation directory size {dir_size} exceeds containing section raw bounds ({section_remaining} bytes)"
            ),
        ));
    }
    let dir_end = base_off
        .checked_add(dir_size)
        .ok_or_else(|| AlError::parse("pe64::reloc", "relocation directory offset overflow"))?;
    if dir_end > bytes.len() {
        return Err(AlError::parse(
            "pe64::reloc",
            "base relocation directory extends past end of file",
        ));
    }

    let mut cursor = base_off;
    let mut blocks = Vec::new();
    let mut total_entries = 0usize;

    for _ in 0..MAX_RELOC_BLOCKS {
        if cursor >= dir_end {
            break;
        }
        let hdr_end = cursor
            .checked_add(RELOC_BLOCK_HEADER_SIZE)
            .ok_or_else(|| AlError::parse("pe64::reloc", "relocation block header overflow"))?;
        if hdr_end > dir_end {
            return Err(AlError::parse(
                "pe64::reloc",
                "truncated IMAGE_BASE_RELOCATION block header",
            ));
        }

        let page_rva = read_u32(bytes, cursor)?;
        let block_size = read_u32(bytes, cursor + 4)?;
        if block_size == 0 && page_rva == 0 {
            break;
        }
        let block_bytes = block_size as usize;
        if block_bytes < RELOC_BLOCK_HEADER_SIZE || (block_bytes & 1) != 0 {
            return Err(AlError::parse(
                "pe64::reloc",
                format!("invalid relocation block size {block_size}"),
            ));
        }
        let block_end = cursor
            .checked_add(block_bytes)
            .ok_or_else(|| AlError::parse("pe64::reloc", "relocation block size overflow"))?;
        if block_end > dir_end {
            return Err(AlError::parse(
                "pe64::reloc",
                "relocation block extends past directory bounds",
            ));
        }

        let entry_count = (block_bytes - RELOC_BLOCK_HEADER_SIZE) / 2;
        if total_entries.saturating_add(entry_count) > MAX_RELOC_ENTRIES {
            return Err(AlError::parse(
                "pe64::reloc",
                format!("base relocation table exceeded {MAX_RELOC_ENTRIES} entry safety limit"),
            ));
        }
        let mut entries = Vec::new();
        entries.try_reserve_exact(entry_count).map_err(|_| {
            AlError::parse(
                "pe64::reloc",
                format!("failed to reserve {entry_count} base relocation entries"),
            )
        })?;
        let mut idx = 0usize;
        while idx < entry_count {
            let raw_entry = read_u16(bytes, cursor + RELOC_BLOCK_HEADER_SIZE + idx * 2)?;
            let raw_kind = raw_entry >> 12;
            let offset = raw_entry & 0x0FFF;
            let kind = if raw_kind == 4 {
                // Spec: IMAGE_REL_BASED_HIGHADJ consumes a second 16-bit parameter slot.
                idx += 1;
                if idx >= entry_count {
                    return Err(AlError::parse(
                        "pe64::reloc",
                        "IMAGE_REL_BASED_HIGHADJ missing trailing 16-bit parameter slot",
                    ));
                }
                let param = read_u16(bytes, cursor + RELOC_BLOCK_HEADER_SIZE + idx * 2)? as i16;
                RelocationType::HighAdj(param)
            } else {
                RelocationType::from_raw(raw_kind)
            };
            let rva = page_rva
                .checked_add(u32::from(offset))
                .ok_or_else(|| AlError::parse("pe64::reloc", "relocation entry RVA overflow"))?;
            entries.push(BaseRelocationEntry { kind, offset, rva });
            idx += 1;
        }

        total_entries = total_entries.saturating_add(entries.len());
        blocks.push(BaseRelocationBlock {
            page_rva,
            block_size,
            entries,
        });
        cursor = block_end;
    }

    if cursor < dir_end {
        let trailing_zero = cursor
            .checked_add(RELOC_BLOCK_HEADER_SIZE)
            .is_some_and(|hdr_end| hdr_end <= dir_end)
            && read_u32(bytes, cursor)? == 0
            && read_u32(bytes, cursor + 4)? == 0;
        if !trailing_zero {
            return Err(AlError::parse(
                "pe64::reloc",
                format!("base relocation directory exceeded {MAX_RELOC_BLOCKS} block safety limit"),
            ));
        }
    }

    Ok(BaseRelocationTable {
        blocks,
        total_entries,
    })
}

/// Applies parsed base relocations to a flat `SizeOfImage`-sized mapped PE buffer.
pub fn apply_base_relocations(
    mapped_image: &mut [u8],
    table: &BaseRelocationTable,
    preferred_base: u64,
    actual_base: u64,
    recorder: Option<&FlightRecorder>,
) -> Result<RelocationApplyReport, AlError> {
    let start = Instant::now();
    let delta_u64 = actual_base.wrapping_sub(preferred_base);
    let delta_i64 = delta_u64 as i64;
    let mut report = RelocationApplyReport {
        delta: delta_i64,
        ..RelocationApplyReport::default()
    };

    if delta_u64 == 0 {
        if let Some(rec) = recorder {
            let wall_us = start.elapsed().as_micros() as u64;
            rec.record_base_reloc_pass(0, 0, 0, 0, wall_us);
        }
        return Ok(report);
    }

    // Pre-validate every relocation entry before mutating `mapped_image` so an
    // out-of-bounds RVA, unsupported relocation type, or 32-bit delta overflow
    // never leaves a half-patched image buffer.
    for block in &table.blocks {
        for entry in &block.entries {
            let rva = entry.rva as usize;
            let width = match entry.kind {
                RelocationType::Absolute => continue,
                RelocationType::High => {
                    let _ = i32::try_from(delta_i64).map_err(|_| {
                        AlError::invalid_input(
                            "pe64::reloc",
                            format!(
                                "16-bit HIGH relocation delta 0x{delta_u64:016x} overflows signed 32-bit range"
                            ),
                        )
                    })?;
                    2usize
                }
                RelocationType::Low => 2usize,
                RelocationType::HighAdj(_) => {
                    let _ = i32::try_from(delta_i64).map_err(|_| {
                        AlError::invalid_input(
                            "pe64::reloc",
                            format!(
                                "HIGHADJ relocation delta 0x{delta_u64:016x} overflows signed 32-bit range"
                            ),
                        )
                    })?;
                    2usize
                }
                RelocationType::HighLow => {
                    let _ = i32::try_from(delta_i64).map_err(|_| {
                        AlError::invalid_input(
                            "pe64::reloc",
                            format!(
                                "32-bit HIGHLOW relocation delta 0x{delta_u64:016x} overflows signed 32-bit range"
                            ),
                        )
                    })?;
                    4usize
                }
                RelocationType::Dir64 => 8usize,
                RelocationType::Unknown(code) => {
                    return Err(AlError::new(
                        al_core::ErrorKind::Unsupported,
                        "pe64::reloc",
                        format!(
                            "unsupported relocation type {code} at RVA 0x{:08x}",
                            entry.rva
                        ),
                    ));
                }
            };
            let end = rva
                .checked_add(width)
                .ok_or_else(|| AlError::parse("pe64::reloc", "relocation RVA overflow"))?;
            if end > mapped_image.len() {
                return Err(AlError::parse(
                    "pe64::reloc",
                    format!(
                        "relocation RVA 0x{:08x} (+{width} bytes) out of mapped image bounds ({})",
                        entry.rva,
                        mapped_image.len()
                    ),
                ));
            }
        }
    }

    for block in &table.blocks {
        for entry in &block.entries {
            let rva = entry.rva as usize;
            match entry.kind {
                RelocationType::Absolute => {
                    report.absolute_count += 1;
                    report.applied_total += 1;
                    if let Some(rec) = recorder {
                        rec.record_base_reloc(RelocKindMetric::Absolute, 0);
                    }
                }
                RelocationType::High => {
                    let delta_i32 = i32::try_from(delta_i64).map_err(|_| {
                        AlError::invalid_input(
                            "pe64::reloc",
                            format!(
                                "16-bit HIGH relocation delta 0x{delta_u64:016x} overflows signed 32-bit range"
                            ),
                        )
                    })?;
                    let end = rva.checked_add(2).ok_or_else(|| {
                        AlError::parse("pe64::reloc", "HIGH relocation RVA overflow")
                    })?;
                    let slice = mapped_image.get_mut(rva..end).ok_or_else(|| {
                        AlError::parse(
                            "pe64::reloc",
                            format!(
                                "HIGH relocation RVA 0x{:08x} out of mapped image bounds",
                                entry.rva
                            ),
                        )
                    })?;
                    let cur = u16::from_le_bytes([slice[0], slice[1]]);
                    let hi = ((delta_i32 as u32) >> 16) as u16;
                    slice.copy_from_slice(&cur.wrapping_add(hi).to_le_bytes());
                    report.highlow_count += 1;
                    report.applied_total += 1;
                }
                RelocationType::Low => {
                    let end = rva.checked_add(2).ok_or_else(|| {
                        AlError::parse("pe64::reloc", "LOW relocation RVA overflow")
                    })?;
                    let slice = mapped_image.get_mut(rva..end).ok_or_else(|| {
                        AlError::parse(
                            "pe64::reloc",
                            format!(
                                "LOW relocation RVA 0x{:08x} out of mapped image bounds",
                                entry.rva
                            ),
                        )
                    })?;
                    let cur = u16::from_le_bytes([slice[0], slice[1]]);
                    let lo = (delta_u64 & 0xFFFF) as u16;
                    slice.copy_from_slice(&cur.wrapping_add(lo).to_le_bytes());
                    report.highlow_count += 1;
                    report.applied_total += 1;
                }
                RelocationType::HighAdj(low_adj) => {
                    let delta_i32 = i32::try_from(delta_i64).map_err(|_| {
                        AlError::invalid_input(
                            "pe64::reloc",
                            format!(
                                "HIGHADJ relocation delta 0x{delta_u64:016x} overflows signed 32-bit range"
                            ),
                        )
                    })?;
                    let end = rva.checked_add(2).ok_or_else(|| {
                        AlError::parse("pe64::reloc", "HIGHADJ relocation RVA overflow")
                    })?;
                    let slice = mapped_image.get_mut(rva..end).ok_or_else(|| {
                        AlError::parse(
                            "pe64::reloc",
                            format!(
                                "HIGHADJ relocation RVA 0x{:08x} out of mapped image bounds",
                                entry.rva
                            ),
                        )
                    })?;
                    let cur = u16::from_le_bytes([slice[0], slice[1]]);
                    let combined = (i32::from(cur) << 16)
                        .wrapping_add(i32::from(low_adj))
                        .wrapping_add(delta_i32)
                        .wrapping_add(0x8000);
                    let patched = ((combined as u32) >> 16) as u16;
                    slice.copy_from_slice(&patched.to_le_bytes());
                    report.highlow_count += 1;
                    report.applied_total += 1;
                }
                RelocationType::HighLow => {
                    let delta_i32 = i32::try_from(delta_i64).map_err(|_| {
                        AlError::invalid_input(
                            "pe64::reloc",
                            format!(
                                "32-bit HIGHLOW relocation delta 0x{delta_u64:016x} overflows signed 32-bit range"
                            ),
                        )
                    })?;
                    let end = rva.checked_add(4).ok_or_else(|| {
                        AlError::parse("pe64::reloc", "HIGHLOW relocation RVA overflow")
                    })?;
                    let slice = mapped_image.get_mut(rva..end).ok_or_else(|| {
                        AlError::parse(
                            "pe64::reloc",
                            format!(
                                "HIGHLOW relocation RVA 0x{:08x} out of mapped image bounds",
                                entry.rva
                            ),
                        )
                    })?;
                    let cur = u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
                    let patched = cur.wrapping_add_signed(delta_i32);
                    slice.copy_from_slice(&patched.to_le_bytes());
                    report.highlow_count += 1;
                    report.applied_total += 1;
                }
                RelocationType::Dir64 => {
                    let end = rva.checked_add(8).ok_or_else(|| {
                        AlError::parse("pe64::reloc", "DIR64 relocation RVA overflow")
                    })?;
                    let slice = mapped_image.get_mut(rva..end).ok_or_else(|| {
                        AlError::parse(
                            "pe64::reloc",
                            format!(
                                "DIR64 relocation RVA 0x{:08x} out of mapped image bounds",
                                entry.rva
                            ),
                        )
                    })?;
                    let cur = u64::from_le_bytes([
                        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6],
                        slice[7],
                    ]);
                    let patched = cur.wrapping_add(delta_u64);
                    slice.copy_from_slice(&patched.to_le_bytes());
                    report.dir64_count += 1;
                    report.applied_total += 1;
                }
                RelocationType::Unknown(code) => {
                    return Err(AlError::new(
                        al_core::ErrorKind::Unsupported,
                        "pe64::reloc",
                        format!(
                            "unsupported relocation type {code} at RVA 0x{:08x}",
                            entry.rva
                        ),
                    ));
                }
            }
        }
    }

    if let Some(rec) = recorder {
        let wall_us = start.elapsed().as_micros() as u64;
        rec.record_base_reloc_pass(
            report.dir64_count,
            report.highlow_count,
            report.absolute_count,
            delta_i64,
            wall_us,
        );
    }

    Ok(report)
}

/// Selects a 64 KiB-aligned randomized ASLR slide guaranteed to differ from `preferred_base`
/// (`delta != 0`) using a deterministic or entropy-derived seed.
#[must_use]
pub fn choose_aslr_base(preferred_base: u64, seed: u64) -> u64 {
    // 64 KiB granularity (Windows allocation granularity), +/- 1..=255 slots -> +/- 16 MiB window
    let mixed = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17) ^ 0xA076_1D64_78BD_642F;
    let slots = ((mixed % 255) + 1) * 0x1_0000;
    let prefer_up = (mixed >> 8) & 1 == 0 || preferred_base <= slots + 0x10_0000;
    if prefer_up {
        if let Some(up) = preferred_base.checked_add(slots) {
            up
        } else {
            preferred_base.saturating_sub(slots)
        }
    } else {
        preferred_base.saturating_sub(slots)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{build_synthetic_pe64_with_extras, write_u16, write_u32, write_u64};
    use crate::{DataDirectory, SectionHeader};
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};

    #[test]
    fn parses_and_applies_dir64_highlow_and_absolute_relocations() {
        let bytes = build_synthetic_pe64_with_extras();
        let pe = Pe64Image::parse(&bytes).expect("synthetic PE64 parses");
        let table = parse_base_relocations(&bytes, &pe).expect("reloc directory parses");

        assert_eq!(table.blocks.len(), 1);
        assert_eq!(table.blocks[0].page_rva, 0x1000);
        assert_eq!(table.total_entries, 4);

        let mut mapped = vec![0u8; pe.optional.size_of_image as usize];
        // Copy .text raw bytes to VA 0x1000
        let text_sec = &pe.sections[0];
        let raw_start = text_sec.pointer_to_raw_data as usize;
        let raw_len = text_sec.size_of_raw_data as usize;
        mapped[text_sec.virtual_address as usize..text_sec.virtual_address as usize + raw_len]
            .copy_from_slice(&bytes[raw_start..raw_start + raw_len]);

        // Pre-verify initial values at RVA 0x1040 (DIR64) and 0x1050 (HIGHLOW)
        let init_qword = u64::from_le_bytes(mapped[0x1040..0x1048].try_into().unwrap());
        let init_dword = u32::from_le_bytes(mapped[0x1050..0x1054].try_into().unwrap());
        assert_eq!(init_qword, 0x0000_0001_4000_2000);
        assert_eq!(init_dword, 0x4000_2010);

        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "reloc-test",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));

        let new_base = pe.optional.image_base + 0x0020_0000;
        let report = apply_base_relocations(
            &mut mapped,
            &table,
            pe.optional.image_base,
            new_base,
            Some(&rec),
        )
        .expect("relocations apply cleanly");

        assert_eq!(report.dir64_count, 1);
        assert_eq!(report.highlow_count, 1);
        assert_eq!(report.absolute_count, 2);
        assert_eq!(report.applied_total, 4);

        let patched_qword = u64::from_le_bytes(mapped[0x1040..0x1048].try_into().unwrap());
        let patched_dword = u32::from_le_bytes(mapped[0x1050..0x1054].try_into().unwrap());
        assert_eq!(patched_qword, 0x0000_0001_4020_2000);
        assert_eq!(patched_dword, 0x4020_2010);

        let snap = rec.snapshot(8);
        assert_eq!(snap.loader.base_relocs_dir64, 1);
        assert_eq!(snap.loader.base_relocs_highlow, 1);
        assert_eq!(snap.loader.base_relocs_absolute, 2);
        assert_eq!(snap.rows_lost, 0);
    }

    #[test]
    fn rejects_highlow_overflow_and_truncated_reloc_block() {
        let mut bytes = build_synthetic_pe64_with_extras();
        let pe = Pe64Image::parse(&bytes).unwrap();
        let table = parse_base_relocations(&bytes, &pe).unwrap();
        let mut mapped = vec![0u8; pe.optional.size_of_image as usize];

        // Rebasing by > 4 GiB must fail on HIGHLOW overflow
        let huge_base = pe.optional.image_base + 0x0000_0002_0000_0000;
        let err =
            apply_base_relocations(&mut mapped, &table, pe.optional.image_base, huge_base, None)
                .unwrap_err();
        assert_eq!(err.kind(), al_core::ErrorKind::InvalidInput);

        // Corrupt block_size to invalid odd number
        let reloc_sec = pe.sections.iter().find(|s| s.name == ".reloc").unwrap();
        let reloc_raw = reloc_sec.pointer_to_raw_data as usize;
        write_u32(&mut bytes, reloc_raw + 4, 11);
        assert!(parse_base_relocations(&bytes, &pe).is_err());

        // Test helper sanity (keep unused warning away)
        let mut scratch = [0u8; 8];
        write_u16(&mut scratch, 0, 1);
        write_u64(&mut scratch, 0, 2);
    }

    #[test]
    fn rebases_downward_with_negative_aslr_delta() {
        let bytes = build_synthetic_pe64_with_extras();
        let pe = Pe64Image::parse(&bytes).unwrap();
        let table = parse_base_relocations(&bytes, &pe).unwrap();
        let mut mapped = pe.map_image_buffer(&bytes, None).unwrap();

        let lower_base = choose_aslr_base(pe.optional.image_base, 1);
        assert_ne!(lower_base, pe.optional.image_base);
        assert_eq!(lower_base & 0xFFFF, 0);

        let negative_base = pe.optional.image_base - 0x0010_0000;
        let report = apply_base_relocations(
            &mut mapped,
            &table,
            pe.optional.image_base,
            negative_base,
            None,
        )
        .expect("negative ASLR delta should apply cleanly");
        assert_eq!(report.delta, -0x0010_0000);
        assert_eq!(
            u64::from_le_bytes(mapped[0x1040..0x1048].try_into().unwrap()),
            0x0000_0001_3FF0_2000
        );
        assert_eq!(
            u32::from_le_bytes(mapped[0x1050..0x1054].try_into().unwrap()),
            0x3FF0_2010
        );
    }

    #[test]
    fn applies_high_low_and_highadj_relocations_cleanly() {
        let mut mapped = vec![0u8; 0x2000];
        mapped[0x1000..0x1002].copy_from_slice(&0x1000u16.to_le_bytes()); // HIGH
        mapped[0x1002..0x1004].copy_from_slice(&0x0004u16.to_le_bytes()); // LOW
        mapped[0x1004..0x1006].copy_from_slice(&0x1000u16.to_le_bytes()); // HIGHADJ

        let table = BaseRelocationTable {
            blocks: vec![BaseRelocationBlock {
                page_rva: 0x1000,
                block_size: 16,
                entries: vec![
                    BaseRelocationEntry {
                        kind: RelocationType::High,
                        offset: 0x000,
                        rva: 0x1000,
                    },
                    BaseRelocationEntry {
                        kind: RelocationType::Low,
                        offset: 0x002,
                        rva: 0x1002,
                    },
                    BaseRelocationEntry {
                        kind: RelocationType::HighAdj(-0x1000),
                        offset: 0x004,
                        rva: 0x1004,
                    },
                ],
            }],
            total_entries: 3,
        };
        // Delta = +0x0002_0008
        let report = apply_base_relocations(&mut mapped, &table, 0x0001_0000, 0x0003_0008, None)
            .expect("HIGH/LOW/HIGHADJ should apply cleanly");
        assert_eq!(report.applied_total, 3);
        assert_eq!(u16::from_le_bytes([mapped[0x1000], mapped[0x1001]]), 0x1002);
        assert_eq!(u16::from_le_bytes([mapped[0x1002], mapped[0x1003]]), 0x000C);
        // HIGHADJ: ((0x1000 << 16) + (-0x1000) + 0x0002_0008 + 0x8000) >> 16 = 0x1002
        assert_eq!(u16::from_le_bytes([mapped[0x1004], mapped[0x1005]]), 0x1002);
    }

    fn build_synthetic_reloc_blob(total_entries: usize) -> (Vec<u8>, Pe64Image) {
        const ENTRIES_PER_BLOCK: usize = 16_384;
        let mut blob = Vec::new();
        let mut remaining = total_entries;
        let mut block_idx = 0u32;
        while remaining > 0 {
            let count = remaining.min(ENTRIES_PER_BLOCK);
            let block_size = (RELOC_BLOCK_HEADER_SIZE + count * 2) as u32;
            let page_rva = 0x1000u32.wrapping_add(block_idx.wrapping_mul(0x1000));
            blob.extend_from_slice(&page_rva.to_le_bytes());
            blob.extend_from_slice(&block_size.to_le_bytes());
            // Use DIR64 entries with offset 0 so each block is valid and non-empty.
            let dir64_entry: u16 = IMAGE_REL_BASED_DIR64 << 12;
            for _ in 0..count {
                blob.extend_from_slice(&dir64_entry.to_le_bytes());
            }
            remaining -= count;
            block_idx += 1;
        }
        let dir_size = blob.len() as u32;
        let base_bytes = build_synthetic_pe64_with_extras();
        let mut pe = Pe64Image::parse(&base_bytes).expect("synthetic PE64 parses");
        pe.sections = vec![SectionHeader {
            name: ".reloc".to_string(),
            virtual_size: dir_size,
            virtual_address: 0x1000,
            size_of_raw_data: dir_size,
            pointer_to_raw_data: 0,
            characteristics: 0x4200_0040,
        }];
        // Ensure pointer_to_raw_data is non-zero so rva_to_file_offset treats it as file-backed.
        let pad = 16usize;
        let mut file_bytes = vec![0u8; pad];
        file_bytes.append(&mut blob);
        pe.sections[0].pointer_to_raw_data = pad as u32;
        pe.optional.data_directories[IMAGE_DIRECTORY_ENTRY_BASERELOC] = DataDirectory {
            virtual_address: 0x1000,
            size: dir_size,
        };
        (file_bytes, pe)
    }

    #[test]
    fn parses_large_reloc_table_above_1m_and_rejects_above_4m_cap() {
        // Large native binaries (e.g. GHC RTS executables) exceed 1,048,576 entries.
        let above_old_cap = 1_320_000usize;
        let (bytes, pe) = build_synthetic_reloc_blob(above_old_cap);
        let table = parse_base_relocations(&bytes, &pe)
            .expect("reloc table above old 1M cap should parse cleanly");
        assert_eq!(table.total_entries, above_old_cap);

        // Just above the 4M safety cap must still be rejected cleanly.
        let above_new_cap = MAX_RELOC_ENTRIES + 1;
        let (over_bytes, over_pe) = build_synthetic_reloc_blob(above_new_cap);
        let err = parse_base_relocations(&over_bytes, &over_pe)
            .expect_err("reloc table exceeding MAX_RELOC_ENTRIES must be rejected");
        assert_eq!(err.kind(), al_core::ErrorKind::ParseError);
        assert!(
            err.to_string().contains("4194304"),
            "unexpected error message: {err}"
        );
    }
}
