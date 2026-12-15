//! Clean-room PE32+ (PE64) header, section, and import directory parser.
//!
//! Written strictly from the public Microsoft PE/COFF format specification.
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format

use rexs_core::RexsError;

/// DOS header magic `"MZ"` (`0x5A4D`).
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#ms-dos-stub-image-only
pub const IMAGE_DOS_SIGNATURE: u16 = 0x5A4D;

/// NT PE signature `"PE\0\0"` (`0x00004550`).
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#signature-image-only
pub const IMAGE_NT_SIGNATURE: u32 = 0x0000_4550;

/// COFF machine constant for x86-64 / AMD64 (`0x8664`).
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#machine-types
pub const IMAGE_FILE_MACHINE_AMD64: u16 = 0x8664;

/// Optional Header magic for PE32+ (`0x020B`).
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#optional-header-image-only
pub const IMAGE_NT_OPTIONAL_HDR64_MAGIC: u16 = 0x020B;

/// Bit 63 ordinal import flag in PE32+ Import Lookup Tables (`0x8000_0000_0000_0000`).
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#import-lookup-table
pub const IMAGE_ORDINAL_FLAG64: u64 = 0x8000_0000_0000_0000;

/// Well-known data directory indices.
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#optional-header-data-directories-image-only
pub const IMAGE_DIRECTORY_ENTRY_EXPORT: usize = 0;
pub const IMAGE_DIRECTORY_ENTRY_IMPORT: usize = 1;
pub const IMAGE_DIRECTORY_ENTRY_EXCEPTION: usize = 3;
pub const IMAGE_DIRECTORY_ENTRY_BASERELOC: usize = 5;
pub const IMAGE_DIRECTORY_ENTRY_TLS: usize = 9;

const DOS_HEADER_SIZE: usize = 64;
const DOS_LFANEW_OFFSET: usize = 0x3C;
const COFF_HEADER_SIZE: usize = 20;
const PE64_OPTIONAL_HEADER_MIN_SIZE: usize = 112;
const DATA_DIRECTORY_ENTRY_SIZE: usize = 8;
const SECTION_HEADER_SIZE: usize = 40;
const IMPORT_DESCRIPTOR_SIZE: usize = 20;
const MAX_DATA_DIRECTORIES: usize = 16;
const MAX_IMPORT_DESCRIPTORS: usize = 4096;
const MAX_THUNKS_PER_DLL: usize = 65_536;

/// Parsed COFF file header (`IMAGE_FILE_HEADER`).
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#coff-file-header-object-and-image
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoffHeader {
    pub machine: u16,
    pub number_of_sections: u16,
    pub time_date_stamp: u32,
    pub pointer_to_symbol_table: u32,
    pub number_of_symbols: u32,
    pub size_of_optional_header: u16,
    pub characteristics: u16,
}

/// RVA + byte size pair from the PE Optional Header Data Directory array.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DataDirectory {
    pub virtual_address: u32,
    pub size: u32,
}

impl DataDirectory {
    /// Returns `true` when the directory entry is non-empty.
    #[must_use]
    pub const fn is_present(&self) -> bool {
        self.virtual_address != 0 && self.size != 0
    }
}

/// Parsed PE32+ Optional Header (`IMAGE_OPTIONAL_HEADER64`).
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#optional-header-image-only
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OptionalHeader64 {
    pub magic: u16,
    pub major_linker_version: u8,
    pub minor_linker_version: u8,
    pub size_of_code: u32,
    pub address_of_entry_point: u32,
    pub image_base: u64,
    pub section_alignment: u32,
    pub file_alignment: u32,
    pub size_of_image: u32,
    pub size_of_headers: u32,
    pub subsystem: u16,
    pub dll_characteristics: u16,
    pub number_of_rva_and_sizes: u32,
    pub data_directories: Vec<DataDirectory>,
}

/// Parsed PE Section Header (`IMAGE_SECTION_HEADER`).
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#section-table-section-headers
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SectionHeader {
    pub name: String,
    pub virtual_size: u32,
    pub virtual_address: u32,
    pub size_of_raw_data: u32,
    pub pointer_to_raw_data: u32,
    pub characteristics: u32,
}

impl SectionHeader {
    /// Effective mapped span of the section in virtual memory.
    #[must_use]
    pub fn mapped_span(&self) -> u32 {
        self.virtual_size.max(self.size_of_raw_data)
    }

    /// Translates an RVA within this section to a raw file offset if backed by file bytes.
    #[must_use]
    pub fn rva_to_file_offset(&self, rva: u32) -> Option<usize> {
        let span = self.mapped_span();
        if rva < self.virtual_address {
            return None;
        }
        let delta = rva - self.virtual_address;
        if delta >= span || delta >= self.size_of_raw_data {
            return None;
        }
        self.pointer_to_raw_data
            .checked_add(delta)
            .map(|off| off as usize)
    }
}

/// Single imported symbol inside an import descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImportSymbol {
    ByName { hint: u16, name: String },
    ByOrdinal(u16),
}

/// Parsed entry from the PE Import Directory (`IMAGE_IMPORT_DESCRIPTOR`).
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#import-directory-table
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportDescriptorEntry {
    pub dll_name: String,
    pub original_first_thunk_rva: u32,
    pub time_date_stamp: u32,
    pub forwarder_chain: u32,
    pub first_thunk_rva: u32,
    pub symbols: Vec<ImportSymbol>,
}

/// Parsed clean-room representation of a PE32+ executable/DLL image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pe64Image {
    pub e_lfanew: u32,
    pub coff: CoffHeader,
    pub optional: OptionalHeader64,
    pub sections: Vec<SectionHeader>,
    pub imports: Vec<ImportDescriptorEntry>,
}

impl Pe64Image {
    /// Parses a PE32+ image buffer from raw bytes without executing or mapping it.
    pub fn parse(bytes: &[u8]) -> Result<Self, RexsError> {
        if bytes.len() < DOS_HEADER_SIZE {
            return Err(RexsError::parse(
                "pe64",
                "buffer smaller than 64-byte DOS header",
            ));
        }

        let dos_magic = read_u16(bytes, 0)?;
        if dos_magic != IMAGE_DOS_SIGNATURE {
            return Err(RexsError::parse(
                "pe64",
                format!("invalid DOS signature: 0x{dos_magic:04x}"),
            ));
        }

        let e_lfanew = read_u32(bytes, DOS_LFANEW_OFFSET)?;
        let nt_offset = e_lfanew as usize;
        if nt_offset < DOS_HEADER_SIZE
            || nt_offset.saturating_add(4 + COFF_HEADER_SIZE) > bytes.len()
        {
            return Err(RexsError::parse(
                "pe64",
                format!("e_lfanew out of bounds: 0x{e_lfanew:08x}"),
            ));
        }

        let nt_sig = read_u32(bytes, nt_offset)?;
        if nt_sig != IMAGE_NT_SIGNATURE {
            return Err(RexsError::parse(
                "pe64",
                format!("invalid NT PE signature: 0x{nt_sig:08x}"),
            ));
        }

        let coff_offset = nt_offset + 4;
        let coff = CoffHeader {
            machine: read_u16(bytes, coff_offset)?,
            number_of_sections: read_u16(bytes, coff_offset + 2)?,
            time_date_stamp: read_u32(bytes, coff_offset + 4)?,
            pointer_to_symbol_table: read_u32(bytes, coff_offset + 8)?,
            number_of_symbols: read_u32(bytes, coff_offset + 12)?,
            size_of_optional_header: read_u16(bytes, coff_offset + 16)?,
            characteristics: read_u16(bytes, coff_offset + 18)?,
        };

        let opt_offset = coff_offset + COFF_HEADER_SIZE;
        let opt_size = coff.size_of_optional_header as usize;
        if opt_size < PE64_OPTIONAL_HEADER_MIN_SIZE {
            return Err(RexsError::parse(
                "pe64",
                format!("optional header too small for PE32+: {opt_size} bytes"),
            ));
        }
        if opt_offset.saturating_add(opt_size) > bytes.len() {
            return Err(RexsError::parse(
                "pe64",
                "optional header extends past end of buffer",
            ));
        }

        let magic = read_u16(bytes, opt_offset)?;
        if magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC {
            return Err(RexsError::parse(
                "pe64",
                format!("expected PE32+ optional magic 0x020b, got 0x{magic:04x}"),
            ));
        }

        let number_of_rva_and_sizes = read_u32(bytes, opt_offset + 108)?;
        let dir_count = (number_of_rva_and_sizes as usize).min(MAX_DATA_DIRECTORIES);
        let needed_opt = PE64_OPTIONAL_HEADER_MIN_SIZE + dir_count * DATA_DIRECTORY_ENTRY_SIZE;
        if opt_size < needed_opt {
            return Err(RexsError::parse(
                "pe64",
                "optional header size smaller than declared data directories",
            ));
        }

        let mut data_directories = Vec::with_capacity(dir_count);
        for idx in 0..dir_count {
            let dir_off =
                opt_offset + PE64_OPTIONAL_HEADER_MIN_SIZE + idx * DATA_DIRECTORY_ENTRY_SIZE;
            data_directories.push(DataDirectory {
                virtual_address: read_u32(bytes, dir_off)?,
                size: read_u32(bytes, dir_off + 4)?,
            });
        }

        let optional = OptionalHeader64 {
            magic,
            major_linker_version: bytes[opt_offset + 2],
            minor_linker_version: bytes[opt_offset + 3],
            size_of_code: read_u32(bytes, opt_offset + 4)?,
            address_of_entry_point: read_u32(bytes, opt_offset + 16)?,
            image_base: read_u64(bytes, opt_offset + 24)?,
            section_alignment: read_u32(bytes, opt_offset + 32)?,
            file_alignment: read_u32(bytes, opt_offset + 36)?,
            size_of_image: read_u32(bytes, opt_offset + 56)?,
            size_of_headers: read_u32(bytes, opt_offset + 60)?,
            subsystem: read_u16(bytes, opt_offset + 68)?,
            dll_characteristics: read_u16(bytes, opt_offset + 70)?,
            number_of_rva_and_sizes,
            data_directories,
        };

        let sec_table_offset = opt_offset + opt_size;
        let sec_count = coff.number_of_sections as usize;
        let sec_table_bytes = sec_count
            .checked_mul(SECTION_HEADER_SIZE)
            .ok_or_else(|| RexsError::parse("pe64", "section table size overflow"))?;
        if sec_table_offset.saturating_add(sec_table_bytes) > bytes.len() {
            return Err(RexsError::parse(
                "pe64",
                "section table extends past end of buffer",
            ));
        }

        let mut sections = Vec::with_capacity(sec_count);
        for idx in 0..sec_count {
            let off = sec_table_offset + idx * SECTION_HEADER_SIZE;
            let raw_name = &bytes[off..off + 8];
            let end = raw_name.iter().position(|&b| b == 0).unwrap_or(8);
            let name = String::from_utf8_lossy(&raw_name[..end]).into_owned();
            sections.push(SectionHeader {
                name,
                virtual_size: read_u32(bytes, off + 8)?,
                virtual_address: read_u32(bytes, off + 12)?,
                size_of_raw_data: read_u32(bytes, off + 16)?,
                pointer_to_raw_data: read_u32(bytes, off + 20)?,
                characteristics: read_u32(bytes, off + 36)?,
            });
        }

        let imports = parse_imports(bytes, &optional, &sections)?;

        Ok(Self {
            e_lfanew,
            coff,
            optional,
            sections,
            imports,
        })
    }

    /// Translates an image RVA into a raw byte offset inside the source buffer.
    #[must_use]
    pub fn rva_to_file_offset(&self, rva: u32) -> Option<usize> {
        rva_to_offset(&self.sections, rva)
    }

    /// Returns the `.pdata` exception directory entry if present.
    #[must_use]
    pub fn exception_directory(&self) -> Option<DataDirectory> {
        self.optional
            .data_directories
            .get(IMAGE_DIRECTORY_ENTRY_EXCEPTION)
            .copied()
            .filter(DataDirectory::is_present)
    }
}

fn rva_to_offset(sections: &[SectionHeader], rva: u32) -> Option<usize> {
    sections.iter().find_map(|s| s.rva_to_file_offset(rva))
}

fn parse_imports(
    bytes: &[u8],
    optional: &OptionalHeader64,
    sections: &[SectionHeader],
) -> Result<Vec<ImportDescriptorEntry>, RexsError> {
    let Some(import_dir) = optional
        .data_directories
        .get(IMAGE_DIRECTORY_ENTRY_IMPORT)
        .copied()
        .filter(DataDirectory::is_present)
    else {
        return Ok(Vec::new());
    };

    let mut desc_off = rva_to_offset(sections, import_dir.virtual_address).ok_or_else(|| {
        RexsError::parse("pe64", "import directory RVA does not map to any section")
    })?;

    let mut entries = Vec::new();
    for _ in 0..MAX_IMPORT_DESCRIPTORS {
        if desc_off.saturating_add(IMPORT_DESCRIPTOR_SIZE) > bytes.len() {
            return Err(RexsError::parse(
                "pe64",
                "import descriptor extends past end of buffer",
            ));
        }

        let original_first_thunk_rva = read_u32(bytes, desc_off)?;
        let time_date_stamp = read_u32(bytes, desc_off + 4)?;
        let forwarder_chain = read_u32(bytes, desc_off + 8)?;
        let name_rva = read_u32(bytes, desc_off + 12)?;
        let first_thunk_rva = read_u32(bytes, desc_off + 16)?;

        if original_first_thunk_rva == 0
            && time_date_stamp == 0
            && forwarder_chain == 0
            && name_rva == 0
            && first_thunk_rva == 0
        {
            break;
        }

        let dll_name_off = rva_to_offset(sections, name_rva).ok_or_else(|| {
            RexsError::parse(
                "pe64",
                format!("import DLL name RVA 0x{name_rva:08x} unmapped"),
            )
        })?;
        let dll_name = read_c_string(bytes, dll_name_off)?;

        let thunk_table_rva = if original_first_thunk_rva != 0 {
            original_first_thunk_rva
        } else {
            first_thunk_rva
        };

        let symbols = if thunk_table_rva != 0 {
            parse_thunk_table64(bytes, sections, thunk_table_rva)?
        } else {
            Vec::new()
        };

        entries.push(ImportDescriptorEntry {
            dll_name,
            original_first_thunk_rva,
            time_date_stamp,
            forwarder_chain,
            first_thunk_rva,
            symbols,
        });

        desc_off += IMPORT_DESCRIPTOR_SIZE;
    }

    Ok(entries)
}

fn parse_thunk_table64(
    bytes: &[u8],
    sections: &[SectionHeader],
    table_rva: u32,
) -> Result<Vec<ImportSymbol>, RexsError> {
    let mut thunk_off = rva_to_offset(sections, table_rva).ok_or_else(|| {
        RexsError::parse(
            "pe64",
            format!("import thunk table RVA 0x{table_rva:08x} unmapped"),
        )
    })?;

    let mut symbols = Vec::new();
    for _ in 0..MAX_THUNKS_PER_DLL {
        let entry = read_u64(bytes, thunk_off)?;
        if entry == 0 {
            break;
        }
        if (entry & IMAGE_ORDINAL_FLAG64) != 0 {
            let ordinal = (entry & 0xFFFF) as u16;
            symbols.push(ImportSymbol::ByOrdinal(ordinal));
        } else {
            let hint_name_rva = u32::try_from(entry & 0x7FFF_FFFF).map_err(|_| {
                RexsError::parse("pe64", "import hint/name RVA exceeds 32-bit range")
            })?;
            let hint_name_off = rva_to_offset(sections, hint_name_rva).ok_or_else(|| {
                RexsError::parse(
                    "pe64",
                    format!("import hint/name RVA 0x{hint_name_rva:08x} unmapped"),
                )
            })?;
            let hint = read_u16(bytes, hint_name_off)?;
            let name = read_c_string(bytes, hint_name_off + 2)?;
            symbols.push(ImportSymbol::ByName { hint, name });
        }
        thunk_off += 8;
    }

    Ok(symbols)
}

fn read_u16(bytes: &[u8], offset: usize) -> Result<u16, RexsError> {
    let slice = bytes
        .get(offset..offset + 2)
        .ok_or_else(|| RexsError::parse("pe64", "unexpected EOF reading u16"))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, RexsError> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| RexsError::parse("pe64", "unexpected EOF reading u32"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64(bytes: &[u8], offset: usize) -> Result<u64, RexsError> {
    let slice = bytes
        .get(offset..offset + 8)
        .ok_or_else(|| RexsError::parse("pe64", "unexpected EOF reading u64"))?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn read_c_string(bytes: &[u8], offset: usize) -> Result<String, RexsError> {
    let tail = bytes
        .get(offset..)
        .ok_or_else(|| RexsError::parse("pe64", "C-string offset out of bounds"))?;
    let nul_pos = tail
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| RexsError::parse("pe64", "unterminated C-string in PE64 image"))?;
    Ok(String::from_utf8_lossy(&tail[..nul_pos]).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_u16(buf: &mut [u8], off: usize, val: u16) {
        buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
    }

    fn write_u32(buf: &mut [u8], off: usize, val: u32) {
        buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    fn write_u64(buf: &mut [u8], off: usize, val: u64) {
        buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
    }

    fn build_synthetic_pe64() -> Vec<u8> {
        // Synthetic PE32+ image:
        // - Headers: 0x000..0x400
        // - .text : VA 0x1000, Raw 0x400, Size 0x200
        // - .rdata: VA 0x2000, Raw 0x600, Size 0x200 (contains Import Directory + thunks + strings)
        // - .pdata: VA 0x3000, Raw 0x800, Size 0x200
        let mut img = vec![0u8; 0xA00];

        // DOS header
        write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
        let e_lfanew = 0x80usize;
        write_u32(&mut img, DOS_LFANEW_OFFSET, e_lfanew as u32);

        // PE signature
        write_u32(&mut img, e_lfanew, IMAGE_NT_SIGNATURE);

        // COFF header (3 sections, 240-byte PE32+ optional header)
        let coff_off = e_lfanew + 4;
        write_u16(&mut img, coff_off, IMAGE_FILE_MACHINE_AMD64);
        write_u16(&mut img, coff_off + 2, 3);
        write_u16(&mut img, coff_off + 16, 240);
        write_u16(&mut img, coff_off + 18, 0x0022);

        // Optional header (PE32+)
        let opt_off = coff_off + COFF_HEADER_SIZE;
        write_u16(&mut img, opt_off, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
        img[opt_off + 2] = 14;
        img[opt_off + 3] = 0;
        write_u32(&mut img, opt_off + 4, 0x200); // size_of_code
        write_u32(&mut img, opt_off + 16, 0x1000); // entry point
        write_u64(&mut img, opt_off + 24, 0x0000_0001_4000_0000); // image base
        write_u32(&mut img, opt_off + 32, 0x1000); // section alignment
        write_u32(&mut img, opt_off + 36, 0x200); // file alignment
        write_u32(&mut img, opt_off + 56, 0x4000); // size_of_image
        write_u32(&mut img, opt_off + 60, 0x400); // size_of_headers
        write_u16(&mut img, opt_off + 68, 3); // CUI subsystem
        write_u32(&mut img, opt_off + 108, 16); // NumberOfRvaAndSizes

        // Data directory [1]: Import Table at VA 0x2000, size 60 (2 entries + null terminator)
        let dir_base = opt_off + PE64_OPTIONAL_HEADER_MIN_SIZE;
        write_u32(
            &mut img,
            dir_base + IMAGE_DIRECTORY_ENTRY_IMPORT * 8,
            0x2000,
        );
        write_u32(
            &mut img,
            dir_base + IMAGE_DIRECTORY_ENTRY_IMPORT * 8 + 4,
            60,
        );

        // Data directory [3]: Exception Table (.pdata) at VA 0x3000, size 24
        write_u32(
            &mut img,
            dir_base + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8,
            0x3000,
        );
        write_u32(
            &mut img,
            dir_base + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8 + 4,
            24,
        );

        // Section headers
        let sec_base = opt_off + 240;
        let sections_spec = [
            (
                *b".text\0\0\0",
                0x100u32,
                0x1000u32,
                0x200u32,
                0x400u32,
                0x6000_0020u32,
            ),
            (*b".rdata\0\0", 0x200, 0x2000, 0x200, 0x600, 0x4000_0040),
            (*b".pdata\0\0", 0x018, 0x3000, 0x200, 0x800, 0x4000_0040),
        ];
        for (i, (name, vsize, va, rsize, ptr, chars)) in sections_spec.iter().enumerate() {
            let s_off = sec_base + i * SECTION_HEADER_SIZE;
            img[s_off..s_off + 8].copy_from_slice(name);
            write_u32(&mut img, s_off + 8, *vsize);
            write_u32(&mut img, s_off + 12, *va);
            write_u32(&mut img, s_off + 16, *rsize);
            write_u32(&mut img, s_off + 20, *ptr);
            write_u32(&mut img, s_off + 36, *chars);
        }

        // Populate .rdata at raw 0x600 (VA 0x2000):
        // 0x2000..0x203C: 2 IMAGE_IMPORT_DESCRIPTOR + 20-byte null terminator
        // Descriptor 0: KERNEL32.dll -> ILT at 0x2040, name at 0x2080, IAT at 0x20A0
        write_u32(&mut img, 0x600, 0x2040);
        write_u32(&mut img, 0x600 + 12, 0x2080);
        write_u32(&mut img, 0x600 + 16, 0x20A0);

        // Descriptor 1: SYNTH.dll -> ILT at 0x2060, name at 0x2090, IAT at 0x20C0
        write_u32(&mut img, 0x600 + 20, 0x2060);
        write_u32(&mut img, 0x600 + 20 + 12, 0x2090);
        write_u32(&mut img, 0x600 + 20 + 16, 0x20C0);

        // ILT 0 at VA 0x2040 (raw 0x640): [by name 0x20E0, by ordinal 42, 0]
        write_u64(&mut img, 0x640, 0x20E0);
        write_u64(&mut img, 0x648, IMAGE_ORDINAL_FLAG64 | 42);
        write_u64(&mut img, 0x650, 0);

        // ILT 1 at VA 0x2060 (raw 0x660): [by name 0x20F4, 0]
        write_u64(&mut img, 0x660, 0x20F4);
        write_u64(&mut img, 0x668, 0);

        // DLL names
        img[0x680..0x68D].copy_from_slice(b"KERNEL32.dll\0");
        img[0x690..0x69A].copy_from_slice(b"SYNTH.dll\0");

        // Hint/Name entries
        write_u16(&mut img, 0x6E0, 7);
        img[0x6E2..0x6EE].copy_from_slice(b"VirtualAlloc"); // leaves trailing 0 at 0x6EE

        write_u16(&mut img, 0x6F4, 1);
        img[0x6F6..0x6FF].copy_from_slice(b"SynthInit"); // leaves trailing 0 at 0x6FF

        img
    }

    #[test]
    fn parses_synthetic_pe64_headers_sections_and_imports() {
        let bytes = build_synthetic_pe64();
        let pe = Pe64Image::parse(&bytes).expect("synthetic PE64 should parse");

        assert_eq!(pe.coff.machine, IMAGE_FILE_MACHINE_AMD64);
        assert_eq!(pe.optional.magic, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
        assert_eq!(pe.optional.image_base, 0x0000_0001_4000_0000);
        assert_eq!(pe.sections.len(), 3);
        assert_eq!(pe.sections[0].name, ".text");
        assert_eq!(pe.sections[1].name, ".rdata");
        assert_eq!(pe.sections[2].name, ".pdata");

        assert_eq!(pe.rva_to_file_offset(0x1010), Some(0x410));
        assert_eq!(pe.rva_to_file_offset(0x9000), None);
        assert_eq!(
            pe.exception_directory(),
            Some(DataDirectory {
                virtual_address: 0x3000,
                size: 24
            })
        );

        assert_eq!(pe.imports.len(), 2);
        assert_eq!(pe.imports[0].dll_name, "KERNEL32.dll");
        assert_eq!(
            pe.imports[0].symbols,
            vec![
                ImportSymbol::ByName {
                    hint: 7,
                    name: "VirtualAlloc".to_owned(),
                },
                ImportSymbol::ByOrdinal(42),
            ]
        );
        assert_eq!(pe.imports[1].dll_name, "SYNTH.dll");
        assert_eq!(
            pe.imports[1].symbols,
            vec![ImportSymbol::ByName {
                hint: 1,
                name: "SynthInit".to_owned(),
            }]
        );
    }

    #[test]
    fn rejects_invalid_and_truncated_buffers() {
        assert!(Pe64Image::parse(&[0u8; 16]).is_err());

        let mut bad_dos = build_synthetic_pe64();
        bad_dos[0] = b'X';
        assert!(Pe64Image::parse(&bad_dos).is_err());

        let mut bad_lfanew = build_synthetic_pe64();
        write_u32(&mut bad_lfanew, DOS_LFANEW_OFFSET, 0xFFFF_0000);
        assert!(Pe64Image::parse(&bad_lfanew).is_err());

        let mut bad_pe = build_synthetic_pe64();
        write_u32(&mut bad_pe, 0x80, 0x1234_5678);
        assert!(Pe64Image::parse(&bad_pe).is_err());

        let mut pe32_magic = build_synthetic_pe64();
        let opt_off = 0x80 + 4 + COFF_HEADER_SIZE;
        write_u16(&mut pe32_magic, opt_off, 0x010B);
        assert!(Pe64Image::parse(&pe32_magic).is_err());
    }
}
