//! From-scratch PE32+ (PE64) header, section, import, relocation, static TLS,
//! and `.pdata` AMD-ISA scanner/rewriter.
//!
//! Written strictly from the public Microsoft PE/COFF and AMD64 ISA specifications.
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format

pub mod apiset;
pub mod debug_exports;
pub mod delay_import;
pub mod delay_imports;
pub mod load_config;
pub mod pdata_isa;
pub mod reloc;
pub mod resource_decoders;
pub mod resources;
pub mod security;
pub mod tls;

pub use apiset::{
    canonical_module_name, is_api_set_name, normalize_dll_name, parse_apiset_v6_schema,
    resolve_api_set, ApiSetResolution, ApiSetResolver, ApiSetV6Entry, ApiSetV6Schema,
    ApiSetV6Value, API_SET_SCHEMA_VERSION_V6,
};
pub use debug_exports::{
    debug_directory, export_directory, is_forwarded_export_rva, parse_export_directory,
    parse_export_directory_from_mapped, parse_forwarder_string, resolve_export_chain,
    ExportDirectory, ExportEntry, ExportTarget, ForwardedSymbol, ResolvedExport,
    IMAGE_DIRECTORY_ENTRY_DEBUG,
};
pub use delay_import::{
    find_delay_import_slot, parse_delay_imports, patch_delay_slot_in_image, resolve_delay_import,
    DelayImportDescriptor, DelayImportResolution,
};
pub use load_config::{
    load_config_directory, parse_load_config, parse_load_config_from_mapped, CodeIntegrityInfo,
    GuardFlags, LoadConfig64, DEFAULT_SECURITY_COOKIE_64,
};
pub use pdata_isa::{
    build_lowering_stub, emulate_clzero, emulate_extrq_imm, emulate_extrq_reg, emulate_insertq_imm,
    emulate_insertq_reg, lookup_runtime_function, normalize_runtime_functions,
    parse_runtime_functions, parse_unwind_info, resolve_unwind_chain, resolve_unwind_info,
    rewrite_amd_isa_in_mapped_image, scan_code_buffer_amd_isa, scan_pdata_amd_isa, AmdIsaDetail,
    DetectedAmdInsn, IsaRewritePlan, PdataIsaScanReport, RewriteSite, RewriteStrategy,
    RuntimeFunction, UnwindCode, UnwindInfoHeader,
};
pub use reloc::{
    apply_base_relocations, choose_aslr_base, parse_base_relocations, BaseRelocationBlock,
    BaseRelocationEntry, BaseRelocationTable, RelocationApplyReport, RelocationType,
};
pub use resource_decoders::{
    decode_accelerator_table, decode_bitmap, decode_manifest, decode_manifest_text,
    decode_manifest_xml, extract_decoded_manifest, extract_decoded_manifest_in_pe,
    extract_string_resource, extract_string_resource_in_pe, extract_version_info_full,
    extract_version_info_full_in_pe, parse_dialog_template, parse_group_icon,
    parse_icon_image_info, parse_menu_template, parse_string_table_block, parse_string_table_entry,
    parse_version_info, string_table_location, DecodedAccelerator, DecodedBitmap, DecodedManifest,
    DialogFont, DialogItemTemplate, DialogOrOrd, DialogTemplate, GroupIconDirectory,
    GroupIconEntry, IconImageFormat, IconImageInfo, MenuItem, MenuTemplate,
    RequestedExecutionLevel, StringTableBlock, VersionInfo, VersionStringEntry, VersionStringTable,
    ACCELTABLEENTRY_SIZE, BITMAPINFOHEADER_SIZE, BITMAPV4HEADER_SIZE, BITMAPV5HEADER_SIZE,
    BI_BITFIELDS, BI_RGB, DLGTEMPLATEEX_SIGNATURE, DLGTEMPLATEEX_VERSION, DLG_CTRL_BUTTON,
    DLG_CTRL_COMBOBOX, DLG_CTRL_EDIT, DLG_CTRL_LISTBOX, DLG_CTRL_SCROLLBAR, DLG_CTRL_STATIC,
    DS_FIXEDSYS, DS_SETFONT, DS_SHELLFONT, FALT, FCONTROL, FEND, FNOINVERT, FSHIFT, FVIRTKEY,
    ICON_TYPE_CURSOR, ICON_TYPE_ICON, MAX_ACCELERATOR_ENTRIES, MAX_BITMAP_HEIGHT,
    MAX_BITMAP_PIXELS, MAX_BITMAP_WIDTH, MAX_DIALOG_ITEMS, MAX_DIALOG_STRING_UNITS,
    MAX_GROUP_ICON_ENTRIES, MAX_MANIFEST_SUPPORTED_OS, MAX_MENU_DEPTH, MAX_MENU_ITEMS,
    MAX_MENU_STRING_UNITS, MAX_VERSION_NODES, MAX_VERSION_STRING_UNITS, MENUEX_RESINFO_END,
    MENUEX_RESINFO_POPUP, MFT_SEPARATOR, MF_END, MF_POPUP, MF_SEPARATOR, PNG_SIGNATURE,
    STRING_TABLE_BLOCK_SIZE,
};
pub use resources::{
    extract_manifest_info, extract_manifest_info_in_pe, extract_manifest_utf8,
    extract_manifest_utf8_in_pe, extract_version_info, extract_version_info_in_pe, find_resource,
    find_resource_data, find_resource_data_in_pe, find_resource_in_pe, list_resource_types,
    list_resource_types_in_pe, list_resources, list_resources_in_pe, list_resources_of_type,
    list_resources_of_type_in_pe, parse_manifest_info, parse_vs_fixed_file_info,
    read_resource_data, read_resource_data_in_pe, resource_directory, ApplicationManifestInfo,
    DpiAwareness, ResourceDataEntry, ResourceEntry, ResourceId, VsFixedFileInfo, LANG_EN_US,
    LANG_NEUTRAL, RT_ACCELERATOR, RT_ANICURSOR, RT_ANIICON, RT_BITMAP, RT_CURSOR, RT_DIALOG,
    RT_DLGINCLUDE, RT_FONT, RT_FONTDIR, RT_GROUP_CURSOR, RT_GROUP_ICON, RT_HTML, RT_ICON,
    RT_MANIFEST, RT_MENU, RT_MESSAGETABLE, RT_PLUGPLAY, RT_RCDATA, RT_STRING, RT_VERSION, RT_VXD,
};
pub use security::{
    parse_security_directory, validate_security_directory_bounds, WinCertificate,
    MAX_SECURITY_CERTIFICATES, WIN_CERTIFICATE_HEADER_SIZE, WIN_CERT_REVISION_1_0,
    WIN_CERT_REVISION_2_0, WIN_CERT_TYPE_PKCS_SIGNED_DATA, WIN_CERT_TYPE_RESERVED_1,
    WIN_CERT_TYPE_TS_STACK_SIGNED, WIN_CERT_TYPE_X509,
};
pub use tls::{
    build_tls_slot0_trampoline_stub, parse_static_tls, parse_static_tls_from_mapped,
    parse_tls_directory, parse_tls_directory_from_mapped, rewrite_guest_tls_slot0_in_mapped_image,
    DecodedTlsDirectory, ImageTlsDirectory64, StaticTlsPlan, TlsSlot0RewriteReport, TlsSlotManager,
};

use al_core::{AlError, FlightRecorder};

/// DOS header magic `"MZ"` (`0x5A4D`).
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#ms-dos-stub-image-only
pub const IMAGE_DOS_SIGNATURE: u16 = 0x5A4D;

/// NT PE signature `"PE\0\0"` (`0x00004550`).
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#signature-image-only
pub const IMAGE_NT_SIGNATURE: u32 = 0x0000_4550;

/// COFF machine constant for x86 / i386 (`0x014C`).
pub const IMAGE_FILE_MACHINE_I386: u16 = 0x014C;
/// COFF machine constant for x86-64 / AMD64 (`0x8664`).
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#machine-types
pub const IMAGE_FILE_MACHINE_AMD64: u16 = 0x8664;
/// COFF machine constant for ARM64 (`0xAA64`).
pub const IMAGE_FILE_MACHINE_ARM64: u16 = 0xAA64;

/// Optional Header magic for PE32 (`0x010B`).
pub const IMAGE_NT_OPTIONAL_HDR32_MAGIC: u16 = 0x010B;
/// Optional Header magic for PE32+ (`0x020B`).
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#optional-header-image-only
pub const IMAGE_NT_OPTIONAL_HDR64_MAGIC: u16 = 0x020B;

/// Bit 63 ordinal import flag in PE32+ Import Lookup Tables (`0x8000_0000_0000_0000`).
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#import-lookup-table
pub const IMAGE_ORDINAL_FLAG64: u64 = 0x8000_0000_0000_0000;
/// Mask for reserved bits `[62:16]` in a PE32+ ordinal import thunk (must be zero per spec).
pub(crate) const IMPORT_ORDINAL_RESERVED_MASK64: u64 = 0x7FFF_FFFF_FFFF_0000;
/// Mask for reserved bits `[63:31]` in a PE32+ Hint/Name RVA import thunk (must be zero per spec).
pub(crate) const IMPORT_NAME_RVA_RESERVED_MASK64: u64 = !0x7FFF_FFFF;

/// Well-known PE/COFF Optional Header Data Directory indices (`0..=15`).
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#optional-header-data-directories-image-only
pub const IMAGE_DIRECTORY_ENTRY_EXPORT: usize = 0;
pub const IMAGE_DIRECTORY_ENTRY_IMPORT: usize = 1;
pub const IMAGE_DIRECTORY_ENTRY_RESOURCE: usize = 2;
pub const IMAGE_DIRECTORY_ENTRY_EXCEPTION: usize = 3;
pub const IMAGE_DIRECTORY_ENTRY_SECURITY: usize = 4;
pub const IMAGE_DIRECTORY_ENTRY_BASERELOC: usize = 5;
pub const IMAGE_DIRECTORY_ENTRY_ARCHITECTURE: usize = 7;
pub const IMAGE_DIRECTORY_ENTRY_GLOBALPTR: usize = 8;
pub const IMAGE_DIRECTORY_ENTRY_TLS: usize = 9;
pub const IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG: usize = 10;
pub const IMAGE_DIRECTORY_ENTRY_BOUND_IMPORT: usize = 11;
pub const IMAGE_DIRECTORY_ENTRY_IAT: usize = 12;
pub const IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT: usize = 13;
pub const IMAGE_DIRECTORY_ENTRY_COM_DESCRIPTOR: usize = 14;
pub const IMAGE_DIRECTORY_ENTRY_RESERVED: usize = 15;

/// Section header characteristics flags from Microsoft PE/COFF spec.
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#section-flags
pub const IMAGE_SCN_CNT_CODE: u32 = 0x0000_0020;
pub const IMAGE_SCN_CNT_INITIALIZED_DATA: u32 = 0x0000_0040;
pub const IMAGE_SCN_CNT_UNINITIALIZED_DATA: u32 = 0x0000_0080;
pub const IMAGE_SCN_MEM_DISCARDABLE: u32 = 0x0200_0000;
pub const IMAGE_SCN_MEM_NOT_CACHED: u32 = 0x0400_0000;
pub const IMAGE_SCN_MEM_NOT_PAGED: u32 = 0x0800_0000;
pub const IMAGE_SCN_MEM_SHARED: u32 = 0x1000_0000;
/// Section header characteristic: section is executable (`IMAGE_SCN_MEM_EXECUTE`).
pub const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
/// Section header characteristic: section is readable (`IMAGE_SCN_MEM_READ`).
pub const IMAGE_SCN_MEM_READ: u32 = 0x4000_0000;
/// Section header characteristic: section is writable (`IMAGE_SCN_MEM_WRITE`).
pub const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;

/// OptionalHeader `DllCharacteristics`: image can be relocated at load time (ASLR).
pub const IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE: u16 = 0x0040;
/// OptionalHeader `DllCharacteristics`: image is compatible with NX / Data Execution Prevention.
pub const IMAGE_DLLCHARACTERISTICS_NX_COMPAT: u16 = 0x0100;

/// Byte size of the MS-DOS header (`IMAGE_DOS_HEADER`).
pub const DOS_HEADER_SIZE: usize = 64;
const DOS_LFANEW_OFFSET: usize = 0x3C;
/// Byte size of the COFF file header (`IMAGE_FILE_HEADER`).
pub const COFF_HEADER_SIZE: usize = 20;
/// Minimum byte size of the PE32+ optional header excluding data directories.
pub const PE64_OPTIONAL_HEADER_MIN_SIZE: usize = 112;
/// Byte size of one `IMAGE_DATA_DIRECTORY` entry.
pub const DATA_DIRECTORY_ENTRY_SIZE: usize = 8;
/// Byte size of one `IMAGE_SECTION_HEADER` entry.
pub const SECTION_HEADER_SIZE: usize = 40;
/// Byte size of one `IMAGE_IMPORT_DESCRIPTOR` entry.
pub const IMPORT_DESCRIPTOR_SIZE: usize = 20;
const MAX_DATA_DIRECTORIES: usize = 16;
/// Maximum number of PE section headers accepted by [`Pe64Image::parse`].
pub const MAX_PE_SECTIONS: usize = 1024;
const MAX_OVERLAPPING_SECTION_PAIRS: usize = 4096;
const MAX_IMPORT_DESCRIPTORS: usize = 4096;
const MAX_THUNKS_PER_DLL: usize = 65_536;
pub(crate) const MAX_TOTAL_IMPORT_SYMBOLS: usize = 262_144;
pub(crate) const MAX_TOTAL_IMPORT_NAME_BYTES: usize = 16 * 1024 * 1024;
const MAX_PE_C_STRING_BYTES: usize = 4096;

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

    /// Returns `true` when the section requests both writable and executable memory (W^X violation).
    #[must_use]
    pub const fn is_writable_and_executable(&self) -> bool {
        (self.characteristics & (IMAGE_SCN_MEM_WRITE | IMAGE_SCN_MEM_EXECUTE))
            == (IMAGE_SCN_MEM_WRITE | IMAGE_SCN_MEM_EXECUTE)
    }

    /// Translates an RVA within this section to a raw file offset if backed by file bytes.
    #[must_use]
    pub fn rva_to_file_offset(&self, rva: u32) -> Option<usize> {
        // Spec: PE/COFF Section Table — `PointerToRawData == 0` means the section contains
        // only uninitialized data (no file backing).
        if self.pointer_to_raw_data == 0 || self.size_of_raw_data == 0 {
            return None;
        }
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

/// Parsed from-scratch representation of a PE32+ executable/DLL image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pe64Image {
    pub e_lfanew: u32,
    pub coff: CoffHeader,
    pub optional: OptionalHeader64,
    pub sections: Vec<SectionHeader>,
    pub imports: Vec<ImportDescriptorEntry>,
    pub delay_imports: Vec<DelayImportDescriptor>,
}

impl Pe64Image {
    /// Parses a PE32+ image buffer from raw bytes without executing or mapping it.
    pub fn parse(bytes: &[u8]) -> Result<Self, AlError> {
        if bytes.len() < DOS_HEADER_SIZE {
            return Err(AlError::parse(
                "pe64",
                "buffer smaller than 64-byte DOS header",
            ));
        }

        let dos_magic = read_u16(bytes, 0)?;
        if dos_magic != IMAGE_DOS_SIGNATURE {
            return Err(AlError::parse(
                "pe64",
                format!("invalid DOS signature: 0x{dos_magic:04x}"),
            ));
        }

        let e_lfanew = read_u32(bytes, DOS_LFANEW_OFFSET)?;
        let nt_offset = e_lfanew as usize;
        let nt_min_end = nt_offset
            .checked_add(4 + COFF_HEADER_SIZE)
            .ok_or_else(|| AlError::parse("pe64", "e_lfanew offset overflow"))?;
        if nt_offset < DOS_HEADER_SIZE || nt_min_end > bytes.len() {
            return Err(AlError::parse(
                "pe64",
                format!("e_lfanew out of bounds: 0x{e_lfanew:08x}"),
            ));
        }

        let nt_sig = read_u32(bytes, nt_offset)?;
        if nt_sig != IMAGE_NT_SIGNATURE {
            return Err(AlError::parse(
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
            return Err(AlError::parse(
                "pe64",
                format!("optional header too small for PE32+: {opt_size} bytes"),
            ));
        }
        let opt_end = opt_offset
            .checked_add(opt_size)
            .ok_or_else(|| AlError::parse("pe64", "optional header offset overflow"))?;
        if opt_end > bytes.len() {
            return Err(AlError::parse(
                "pe64",
                "optional header extends past end of buffer",
            ));
        }

        let magic = read_u16(bytes, opt_offset)?;
        if magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC {
            return Err(AlError::parse(
                "pe64",
                format!("expected PE32+ optional magic 0x020b, got 0x{magic:04x}"),
            ));
        }

        let number_of_rva_and_sizes = read_u32(bytes, opt_offset + 108)?;
        let dir_count = (number_of_rva_and_sizes as usize).min(MAX_DATA_DIRECTORIES);
        let needed_opt = PE64_OPTIONAL_HEADER_MIN_SIZE + dir_count * DATA_DIRECTORY_ENTRY_SIZE;
        if opt_size < needed_opt {
            return Err(AlError::parse(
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
        if sec_count > MAX_PE_SECTIONS {
            return Err(AlError::parse(
                "pe64",
                format!("section count {sec_count} exceeds safety cap ({MAX_PE_SECTIONS})"),
            ));
        }
        let sec_table_bytes = sec_count
            .checked_mul(SECTION_HEADER_SIZE)
            .ok_or_else(|| AlError::parse("pe64", "section table size overflow"))?;
        let sec_table_end = sec_table_offset
            .checked_add(sec_table_bytes)
            .ok_or_else(|| AlError::parse("pe64", "section table offset overflow"))?;
        if sec_table_end > bytes.len() {
            return Err(AlError::parse(
                "pe64",
                "section table extends past end of buffer",
            ));
        }

        let mut sections = Vec::new();
        sections.try_reserve_exact(sec_count).map_err(|_| {
            AlError::parse(
                "pe64",
                format!("failed to reserve {sec_count} section headers"),
            )
        })?;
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
        let delay_imports = parse_delay_imports(bytes, &optional, &sections)?;

        Ok(Self {
            e_lfanew,
            coff,
            optional,
            sections,
            imports,
            delay_imports,
        })
    }

    /// Translates an image RVA into a raw byte offset inside the source buffer.
    #[must_use]
    pub fn rva_to_file_offset(&self, rva: u32) -> Option<usize> {
        rva_to_offset(&self.sections, rva)
    }

    /// Returns the data directory at `index` if present and non-empty.
    #[must_use]
    pub fn data_directory(&self, index: usize) -> Option<DataDirectory> {
        self.optional
            .data_directories
            .get(index)
            .copied()
            .filter(DataDirectory::is_present)
    }

    /// Returns the export directory (`DataDirectory[0]`) if present.
    #[must_use]
    pub fn export_directory(&self) -> Option<DataDirectory> {
        self.data_directory(IMAGE_DIRECTORY_ENTRY_EXPORT)
    }

    /// Returns the import directory (`DataDirectory[1]`) if present.
    #[must_use]
    pub fn import_directory(&self) -> Option<DataDirectory> {
        self.data_directory(IMAGE_DIRECTORY_ENTRY_IMPORT)
    }

    /// Returns the resource directory (`DataDirectory[2]`) if present.
    #[must_use]
    pub fn resource_directory(&self) -> Option<DataDirectory> {
        self.data_directory(IMAGE_DIRECTORY_ENTRY_RESOURCE)
    }

    /// Returns the `.pdata` exception directory entry (`DataDirectory[3]`) if present.
    #[must_use]
    pub fn exception_directory(&self) -> Option<DataDirectory> {
        self.data_directory(IMAGE_DIRECTORY_ENTRY_EXCEPTION)
    }

    /// Returns the certificate/security directory (`DataDirectory[4]`) if present.
    /// Note: per PE/COFF spec, `virtual_address` is a raw file offset, not an RVA.
    #[must_use]
    pub fn security_directory(&self) -> Option<DataDirectory> {
        self.data_directory(IMAGE_DIRECTORY_ENTRY_SECURITY)
    }

    /// Returns the `.reloc` base relocation directory entry (`DataDirectory[5]`) if present.
    #[must_use]
    pub fn reloc_directory(&self) -> Option<DataDirectory> {
        self.data_directory(IMAGE_DIRECTORY_ENTRY_BASERELOC)
    }

    /// Returns the debug directory (`DataDirectory[6]`) if present.
    #[must_use]
    pub fn debug_directory(&self) -> Option<DataDirectory> {
        self.data_directory(IMAGE_DIRECTORY_ENTRY_DEBUG)
    }

    /// Returns the `.tls` static TLS directory entry (`DataDirectory[9]`) if present.
    #[must_use]
    pub fn tls_directory(&self) -> Option<DataDirectory> {
        self.data_directory(IMAGE_DIRECTORY_ENTRY_TLS)
    }

    /// Returns the load configuration directory entry (`DataDirectory[10]`) if present.
    #[must_use]
    pub fn load_config_directory(&self) -> Option<DataDirectory> {
        self.data_directory(IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG)
    }

    /// Returns the bound import directory (`DataDirectory[11]`) if present.
    #[must_use]
    pub fn bound_import_directory(&self) -> Option<DataDirectory> {
        self.data_directory(IMAGE_DIRECTORY_ENTRY_BOUND_IMPORT)
    }

    /// Returns the import address table directory (`DataDirectory[12]`) if present.
    #[must_use]
    pub fn iat_directory(&self) -> Option<DataDirectory> {
        self.data_directory(IMAGE_DIRECTORY_ENTRY_IAT)
    }

    /// Returns the delay-load import directory entry (`DataDirectory[13]`) if present.
    #[must_use]
    pub fn delay_import_directory(&self) -> Option<DataDirectory> {
        self.data_directory(IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT)
    }

    /// Returns the CLR/COM descriptor directory (`DataDirectory[14]`) if present.
    #[must_use]
    pub fn com_descriptor_directory(&self) -> Option<DataDirectory> {
        self.data_directory(IMAGE_DIRECTORY_ENTRY_COM_DESCRIPTOR)
    }

    /// Parses the export directory (`DataDirectory[0]`), including forwarders, from raw PE bytes.
    pub fn parse_exports(&self, bytes: &[u8]) -> Result<Option<ExportDirectory>, AlError> {
        parse_export_directory(bytes, self)
    }

    /// Returns all forwarded export entries (`DLL.Symbol` / `DLL.#Ordinal`) from raw PE bytes.
    pub fn forwarded_exports(&self, bytes: &[u8]) -> Result<Vec<ExportEntry>, AlError> {
        let Some(dir) = self.parse_exports(bytes)? else {
            return Ok(Vec::new());
        };
        Ok(dir.forwarded_entries().cloned().collect())
    }

    /// Parses delay-load imports with per-slot IAT RVAs using the strict `delay_imports` parser.
    pub fn parse_delay_imports_table(
        &self,
        bytes: &[u8],
    ) -> Result<Vec<delay_imports::DelayImportDescriptor>, AlError> {
        delay_imports::parse_delay_imports(self, bytes)
    }

    /// Returns `true` when `IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE` is set.
    #[must_use]
    pub const fn supports_dynamic_base(&self) -> bool {
        (self.optional.dll_characteristics & IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE) != 0
    }

    /// Returns all section headers marked both writable and executable (W^X violation).
    #[must_use]
    pub fn writable_executable_sections(&self) -> Vec<&SectionHeader> {
        self.sections
            .iter()
            .filter(|s| s.is_writable_and_executable())
            .collect()
    }

    /// Returns pairs of sections whose non-empty virtual spans overlap.
    #[must_use]
    pub fn overlapping_sections(&self) -> Vec<(&SectionHeader, &SectionHeader)> {
        let mut intervals: Vec<(u64, u64, usize)> = self
            .sections
            .iter()
            .enumerate()
            .filter_map(|(idx, s)| {
                let span = u64::from(s.mapped_span());
                if span == 0 {
                    return None;
                }
                let start = u64::from(s.virtual_address);
                let end = start.saturating_add(span);
                Some((start, end, idx))
            })
            .collect();
        intervals.sort_unstable_by_key(|&(start, end, idx)| (start, end, idx));

        let mut overlaps = Vec::new();
        for i in 0..intervals.len() {
            let (_a_start, a_end, a_idx) = intervals[i];
            for &(b_start, _b_end, b_idx) in &intervals[i + 1..] {
                if b_start >= a_end {
                    break;
                }
                let (lo, hi) = if a_idx < b_idx {
                    (a_idx, b_idx)
                } else {
                    (b_idx, a_idx)
                };
                overlaps.push((&self.sections[lo], &self.sections[hi]));
                if overlaps.len() >= MAX_OVERLAPPING_SECTION_PAIRS {
                    return overlaps;
                }
            }
        }
        overlaps
    }

    /// Resolves every eager and delay-loaded import DLL name through the API-Set schema.
    #[must_use]
    pub fn canonical_import_modules(&self) -> Vec<(String, String, bool)> {
        let mut out = Vec::new();
        let resolver = ApiSetResolver::new();
        for imp in &self.imports {
            let res = resolver.resolve(&imp.dll_name);
            out.push((imp.dll_name.clone(), res.canonical_module, false));
        }
        for delay in &self.delay_imports {
            out.push((
                delay.dll_name.clone(),
                delay.canonical_dll_name.clone(),
                true,
            ));
        }
        out
    }

    /// Materializes a flat virtual image buffer of `size_of_image` bytes with headers
    /// and section raw data copied to their virtual addresses.
    pub fn map_image_buffer(
        &self,
        bytes: &[u8],
        recorder: Option<&FlightRecorder>,
    ) -> Result<Vec<u8>, AlError> {
        let image_len = self.optional.size_of_image as usize;
        if image_len == 0 || image_len > 512 * 1024 * 1024 {
            return Err(AlError::parse(
                "pe64",
                format!("unreasonable size_of_image: {image_len} bytes"),
            ));
        }

        // Validate every section's virtual and raw bounds before allocating `image_len` bytes.
        let hdr_copy = (self.optional.size_of_headers as usize)
            .min(bytes.len())
            .min(image_len);
        let mut copy_plans = Vec::with_capacity(self.sections.len());
        let mut virtual_va_ranges: Vec<(usize, usize)> = Vec::with_capacity(self.sections.len());
        for sec in &self.sections {
            let va_start = sec.virtual_address as usize;
            let virt_len = sec.virtual_size as usize;
            let raw_len = sec.size_of_raw_data as usize;
            if virt_len > 0 {
                if va_start < hdr_copy {
                    return Err(AlError::parse(
                        "pe64",
                        format!(
                            "section {} virtual address 0x{va_start:x} overlaps PE headers (0x{hdr_copy:x})",
                            sec.name
                        ),
                    ));
                }
                let va_virt_end = va_start.checked_add(virt_len).ok_or_else(|| {
                    AlError::parse(
                        "pe64",
                        format!("section {} virtual span overflow", sec.name),
                    )
                })?;
                if va_virt_end > image_len {
                    return Err(AlError::parse(
                        "pe64",
                        format!("section {} exceeds size_of_image bounds", sec.name),
                    ));
                }
                virtual_va_ranges.push((va_start, va_virt_end));
            }
            if sec.size_of_raw_data == 0 || sec.pointer_to_raw_data == 0 {
                continue;
            }
            let raw_start = sec.pointer_to_raw_data as usize;
            // Spec: PE/COFF Section Table — when VirtualSize > 0 and VirtualSize < SizeOfRawData
            // (FileAlignment padding), only copy up to VirtualSize bytes into the mapped image.
            let copy_len = if virt_len > 0 {
                raw_len.min(virt_len)
            } else {
                raw_len
            };
            let raw_end = raw_start.checked_add(copy_len).ok_or_else(|| {
                AlError::parse("pe64", format!("section {} raw offset overflow", sec.name))
            })?;
            let va_end = va_start.checked_add(copy_len).ok_or_else(|| {
                AlError::parse(
                    "pe64",
                    format!("section {} virtual span overflow", sec.name),
                )
            })?;
            if raw_end > bytes.len() {
                return Err(AlError::parse(
                    "pe64",
                    format!("section {} raw bytes out of bounds", sec.name),
                ));
            }
            if va_end > image_len {
                return Err(AlError::parse(
                    "pe64",
                    format!("section {} exceeds size_of_image bounds", sec.name),
                ));
            }
            if virt_len == 0 && copy_len > 0 {
                if va_start < hdr_copy {
                    return Err(AlError::parse(
                        "pe64",
                        format!(
                            "section {} virtual address 0x{va_start:x} overlaps PE headers (0x{hdr_copy:x})",
                            sec.name
                        ),
                    ));
                }
                virtual_va_ranges.push((va_start, va_end));
            }
            copy_plans.push((raw_start..raw_end, va_start..va_end));
        }

        // Reject overlapping virtual destination ranges (including BSS/uninitialized tails,
        // matching Windows MmCreateSection behavior).
        virtual_va_ranges.retain(|(start, end)| start < end);
        virtual_va_ranges.sort_unstable();
        for pair in virtual_va_ranges.windows(2) {
            if pair[0].1 > pair[1].0 {
                return Err(AlError::parse(
                    "pe64",
                    format!(
                        "overlapping mapped section ranges [0x{:x}..0x{:x}) and [0x{:x}..0x{:x})",
                        pair[0].0, pair[0].1, pair[1].0, pair[1].1
                    ),
                ));
            }
        }

        let mut mapped = try_alloc_zeroed(image_len, "pe64", "mapped image buffer")?;
        mapped[..hdr_copy].copy_from_slice(&bytes[..hdr_copy]);

        for (src_range, dst_range) in copy_plans {
            mapped[dst_range].copy_from_slice(&bytes[src_range]);
        }

        if let Some(rec) = recorder {
            rec.record_pe_sections_mapped(self.sections.len() as u64, image_len as u64);
        }
        Ok(mapped)
    }
}

/// Complete M1 loader & `.pdata` AMD-ISA audit bundle for a parsed PE32+ image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pe64M1Audit {
    pub reloc_table: BaseRelocationTable,
    pub reloc_report: RelocationApplyReport,
    pub tls_plan: Option<StaticTlsPlan>,
    pub pdata_scan: PdataIsaScanReport,
    pub isa_rewrite_plan: IsaRewritePlan,
}

/// Runs the full M1 PE32+ loader pipeline (map -> reloc -> TLS -> `.pdata` scan -> ISA rewrite)
/// on a raw PE32+ buffer while recording lossless spans to `FlightRecorder`.
pub fn run_m1_loader_pipeline(
    bytes: &[u8],
    rebased_image_base: Option<u64>,
    trampoline_cursor_rva: Option<u32>,
    recorder: Option<&FlightRecorder>,
) -> Result<(Pe64Image, Vec<u8>, Pe64M1Audit), AlError> {
    let pe = Pe64Image::parse(bytes)?;
    let mut mapped = pe.map_image_buffer(bytes, recorder)?;

    let reloc_table = parse_base_relocations(bytes, &pe)?;
    let target_base = rebased_image_base.unwrap_or(pe.optional.image_base);
    let reloc_report = apply_base_relocations(
        &mut mapped,
        &reloc_table,
        pe.optional.image_base,
        target_base,
        recorder,
    )?;

    let tls_plan = parse_static_tls_from_mapped(&mapped, &pe, target_base, recorder)?;
    if let Some(plan) = &tls_plan {
        let mgr = TlsSlotManager::new(plan.clone(), 0);
        mgr.install_index_in_image(&mut mapped)?;
    }

    let pdata_scan = scan_pdata_amd_isa(bytes, &pe, recorder)?;
    let isa_rewrite_plan =
        rewrite_amd_isa_in_mapped_image(&mut mapped, &pdata_scan, trampoline_cursor_rva, recorder)?;

    Ok((
        pe,
        mapped,
        Pe64M1Audit {
            reloc_table,
            reloc_report,
            tls_plan,
            pdata_scan,
            isa_rewrite_plan,
        },
    ))
}

pub(crate) fn rva_to_offset(sections: &[SectionHeader], rva: u32) -> Option<usize> {
    sections.iter().find_map(|s| s.rva_to_file_offset(rva))
}

/// Returns `(file_offset, section_raw_bytes_remaining)` for the first file-backed section
/// covering `rva`.
pub(crate) fn rva_raw_remaining(sections: &[SectionHeader], rva: u32) -> Option<(usize, usize)> {
    for s in sections {
        if let Some(off) = s.rva_to_file_offset(rva) {
            let delta = (rva - s.virtual_address) as usize;
            let remaining = (s.size_of_raw_data as usize).saturating_sub(delta);
            return Some((off, remaining));
        }
    }
    None
}

fn parse_imports(
    bytes: &[u8],
    optional: &OptionalHeader64,
    sections: &[SectionHeader],
) -> Result<Vec<ImportDescriptorEntry>, AlError> {
    let Some(import_dir) = optional
        .data_directories
        .get(IMAGE_DIRECTORY_ENTRY_IMPORT)
        .copied()
        .filter(DataDirectory::is_present)
    else {
        return Ok(Vec::new());
    };

    let (base_desc_off, sec_remaining) = rva_raw_remaining(sections, import_dir.virtual_address)
        .ok_or_else(|| {
            AlError::parse("pe64", "import directory RVA does not map to any section")
        })?;
    let max_desc_bytes = sec_remaining.min(bytes.len().saturating_sub(base_desc_off));
    let desc_limit_end = base_desc_off
        .checked_add(max_desc_bytes)
        .ok_or_else(|| AlError::parse("pe64", "import directory offset overflow"))?;
    let mut desc_off = base_desc_off;

    let mut entries = Vec::new();
    let mut total_symbols = 0usize;
    let mut total_name_bytes = 0usize;
    let mut terminated = false;
    for _ in 0..MAX_IMPORT_DESCRIPTORS {
        let desc_end = desc_off
            .checked_add(IMPORT_DESCRIPTOR_SIZE)
            .ok_or_else(|| AlError::parse("pe64", "import descriptor offset overflow"))?;
        if desc_end > desc_limit_end {
            return Err(AlError::parse(
                "pe64",
                "import descriptor extends past section or buffer bounds",
            ));
        }

        let original_first_thunk_rva = read_u32(bytes, desc_off)?;
        let time_date_stamp = read_u32(bytes, desc_off + 4)?;
        let forwarder_chain = read_u32(bytes, desc_off + 8)?;
        let name_rva = read_u32(bytes, desc_off + 12)?;
        let first_thunk_rva = read_u32(bytes, desc_off + 16)?;

        // Spec: PE/COFF Import Directory / Windows LdrpSnapModule terminates on Name == 0
        // or when both OriginalFirstThunk and FirstThunk are 0.
        if name_rva == 0 || (original_first_thunk_rva == 0 && first_thunk_rva == 0) {
            terminated = true;
            break;
        }

        let (dll_name_off, dll_name_rem) =
            rva_raw_remaining(sections, name_rva).ok_or_else(|| {
                AlError::parse(
                    "pe64",
                    format!("import DLL name RVA 0x{name_rva:08x} unmapped"),
                )
            })?;
        let dll_name_end = dll_name_off
            .checked_add(dll_name_rem)
            .ok_or_else(|| AlError::parse("pe64", "import DLL name offset overflow"))?
            .min(bytes.len());
        let dll_name = read_c_string(&bytes[..dll_name_end], dll_name_off)?;
        if dll_name.is_empty() {
            return Err(AlError::parse(
                "pe64",
                "import descriptor has empty DLL name",
            ));
        }
        charge_import_name_bytes(&mut total_name_bytes, dll_name.len(), "pe64")?;

        let thunk_table_rva = if original_first_thunk_rva != 0 {
            original_first_thunk_rva
        } else {
            first_thunk_rva
        };

        let symbols = if thunk_table_rva != 0 {
            parse_thunk_table64(
                bytes,
                sections,
                thunk_table_rva,
                &mut total_symbols,
                &mut total_name_bytes,
            )?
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

        desc_off = desc_end;
    }

    if !terminated {
        return Err(AlError::parse(
            "pe64",
            "import descriptor table exceeded safety limit without terminator",
        ));
    }

    Ok(entries)
}

pub(crate) fn charge_import_symbol_budget(
    total_symbols: &mut usize,
    context: &'static str,
) -> Result<(), AlError> {
    let next = total_symbols
        .checked_add(1)
        .ok_or_else(|| AlError::parse(context, "total import symbol count overflow"))?;
    if next > MAX_TOTAL_IMPORT_SYMBOLS {
        return Err(AlError::parse(
            context,
            format!("total imported symbols exceed safety cap ({MAX_TOTAL_IMPORT_SYMBOLS})"),
        ));
    }
    *total_symbols = next;
    Ok(())
}

pub(crate) fn charge_import_name_bytes(
    total_name_bytes: &mut usize,
    len: usize,
    context: &'static str,
) -> Result<(), AlError> {
    let next = total_name_bytes
        .checked_add(len)
        .ok_or_else(|| AlError::parse(context, "total import string byte count overflow"))?;
    if next > MAX_TOTAL_IMPORT_NAME_BYTES {
        return Err(AlError::parse(
            context,
            format!(
                "total imported string bytes exceed safety cap ({MAX_TOTAL_IMPORT_NAME_BYTES})"
            ),
        ));
    }
    *total_name_bytes = next;
    Ok(())
}

pub(crate) fn try_alloc_zeroed(
    len: usize,
    context: &'static str,
    label: &str,
) -> Result<Vec<u8>, AlError> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).map_err(|_| {
        AlError::parse(
            context,
            format!("failed to allocate {len} bytes for {label}"),
        )
    })?;
    buf.resize(len, 0);
    Ok(buf)
}

pub(crate) fn parse_thunk_table64(
    bytes: &[u8],
    sections: &[SectionHeader],
    table_rva: u32,
    total_symbols: &mut usize,
    total_name_bytes: &mut usize,
) -> Result<Vec<ImportSymbol>, AlError> {
    let (base_thunk_off, sec_remaining) =
        rva_raw_remaining(sections, table_rva).ok_or_else(|| {
            AlError::parse(
                "pe64",
                format!("import thunk table RVA 0x{table_rva:08x} unmapped"),
            )
        })?;
    let max_thunk_bytes = sec_remaining.min(bytes.len().saturating_sub(base_thunk_off));
    let thunk_limit_end = base_thunk_off
        .checked_add(max_thunk_bytes)
        .ok_or_else(|| AlError::parse("pe64", "import thunk table offset overflow"))?;
    let mut thunk_off = base_thunk_off;

    let mut symbols = Vec::new();
    let mut terminated = false;
    for _ in 0..MAX_THUNKS_PER_DLL {
        let thunk_end = thunk_off
            .checked_add(8)
            .ok_or_else(|| AlError::parse("pe64", "import thunk offset overflow"))?;
        if thunk_end > thunk_limit_end {
            return Err(AlError::parse(
                "pe64",
                "import thunk table extends past section or buffer bounds",
            ));
        }
        let entry = read_u64(bytes, thunk_off)?;
        if entry == 0 {
            terminated = true;
            break;
        }
        if (entry & IMAGE_ORDINAL_FLAG64) != 0 {
            // Spec: PE32+ Import Lookup Table ordinal entries must have bits [62:16] cleared.
            if (entry & IMPORT_ORDINAL_RESERVED_MASK64) != 0 {
                return Err(AlError::parse(
                    "pe64",
                    format!("import ordinal entry 0x{entry:016x} has non-zero reserved bits"),
                ));
            }
            let ordinal = (entry & 0xFFFF) as u16;
            charge_import_symbol_budget(total_symbols, "pe64")?;
            symbols.push(ImportSymbol::ByOrdinal(ordinal));
        } else {
            // Spec: PE32+ Import Lookup Table entries without bit 63 set store a 31-bit RVA
            // in bits [30:0]; bits [62:31] must be zero.
            if (entry & IMPORT_NAME_RVA_RESERVED_MASK64) != 0 {
                return Err(AlError::parse(
                    "pe64",
                    format!("import hint/name entry 0x{entry:016x} has non-zero reserved bits"),
                ));
            }
            let hint_name_rva = u32::try_from(entry)
                .map_err(|_| AlError::parse("pe64", "import hint/name RVA exceeds 32-bit range"))?;
            if hint_name_rva == 0 {
                return Err(AlError::parse("pe64", "import hint/name RVA resolved to 0"));
            }
            let (hint_name_off, sec_rem) =
                rva_raw_remaining(sections, hint_name_rva).ok_or_else(|| {
                    AlError::parse(
                        "pe64",
                        format!("import hint/name RVA 0x{hint_name_rva:08x} unmapped"),
                    )
                })?;
            if sec_rem < 2 {
                return Err(AlError::parse(
                    "pe64",
                    "import hint/name entry extends past section bounds",
                ));
            }
            let hint_end = hint_name_off
                .checked_add(sec_rem)
                .ok_or_else(|| AlError::parse("pe64", "import hint/name offset overflow"))?
                .min(bytes.len());
            let hint = read_u16(&bytes[..hint_end], hint_name_off)?;
            let name_off = hint_name_off
                .checked_add(2)
                .ok_or_else(|| AlError::parse("pe64", "import hint/name offset overflow"))?;
            let name = read_c_string(&bytes[..hint_end], name_off)?;
            if name.is_empty() {
                return Err(AlError::parse(
                    "pe64",
                    "import hint/name entry has empty symbol name",
                ));
            }
            charge_import_name_bytes(total_name_bytes, name.len(), "pe64")?;
            charge_import_symbol_budget(total_symbols, "pe64")?;
            symbols.push(ImportSymbol::ByName { hint, name });
        }
        thunk_off = thunk_end;
    }

    if !terminated {
        return Err(AlError::parse(
            "pe64",
            "import thunk table exceeded safety limit without terminator",
        ));
    }

    Ok(symbols)
}

pub(crate) fn read_u16(bytes: &[u8], offset: usize) -> Result<u16, AlError> {
    let end = offset
        .checked_add(2)
        .ok_or_else(|| AlError::parse("pe64", "u16 offset overflow"))?;
    let slice = bytes
        .get(offset..end)
        .ok_or_else(|| AlError::parse("pe64", "unexpected EOF reading u16"))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

pub(crate) fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, AlError> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| AlError::parse("pe64", "u32 offset overflow"))?;
    let slice = bytes
        .get(offset..end)
        .ok_or_else(|| AlError::parse("pe64", "unexpected EOF reading u32"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

pub(crate) fn read_u64(bytes: &[u8], offset: usize) -> Result<u64, AlError> {
    let end = offset
        .checked_add(8)
        .ok_or_else(|| AlError::parse("pe64", "u64 offset overflow"))?;
    let slice = bytes
        .get(offset..end)
        .ok_or_else(|| AlError::parse("pe64", "unexpected EOF reading u64"))?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn read_c_string(bytes: &[u8], offset: usize) -> Result<String, AlError> {
    let tail = bytes
        .get(offset..)
        .ok_or_else(|| AlError::parse("pe64", "C-string offset out of bounds"))?;
    let search_cap = tail.len().min(MAX_PE_C_STRING_BYTES + 1);
    let window = &tail[..search_cap];
    let nul_pos = window.iter().position(|&b| b == 0).ok_or_else(|| {
        if tail.len() > MAX_PE_C_STRING_BYTES {
            AlError::parse(
                "pe64",
                format!("C-string exceeds maximum length of {MAX_PE_C_STRING_BYTES} bytes"),
            )
        } else {
            AlError::parse("pe64", "unterminated C-string in PE64 image")
        }
    })?;
    if nul_pos > MAX_PE_C_STRING_BYTES {
        return Err(AlError::parse(
            "pe64",
            format!("C-string exceeds maximum length of {MAX_PE_C_STRING_BYTES} bytes"),
        ));
    }
    Ok(String::from_utf8_lossy(&window[..nul_pos]).into_owned())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn write_u16(buf: &mut [u8], off: usize, val: u16) {
        buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
    }

    pub(crate) fn write_u32(buf: &mut [u8], off: usize, val: u32) {
        buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    pub(crate) fn write_u64(buf: &mut [u8], off: usize, val: u64) {
        buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
    }

    /// Rich synthetic PE32+ fixture with `.text` (AMD-ISA instructions + reloc targets + slack),
    /// `.rdata` (imports + IMAGE_TLS_DIRECTORY64 + TLS template + callbacks),
    /// `.pdata` (2 RUNTIME_FUNCTION entries), and `.reloc` (DIR64/HIGHLOW/ABSOLUTE).
    pub(crate) fn build_synthetic_pe64_with_extras() -> Vec<u8> {
        // Layout:
        // - Headers: 0x000..0x400
        // - .text : VA 0x1000, Raw 0x400, Size 0x200
        // - .rdata: VA 0x2000, Raw 0x600, Size 0x200
        // - .pdata: VA 0x3000, Raw 0x800, Size 0x200
        // - .reloc: VA 0x4000, Raw 0xA00, Size 0x200
        let mut img = vec![0u8; 0xC00];

        write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
        let e_lfanew = 0x80usize;
        write_u32(&mut img, DOS_LFANEW_OFFSET, e_lfanew as u32);
        write_u32(&mut img, e_lfanew, IMAGE_NT_SIGNATURE);

        let coff_off = e_lfanew + 4;
        write_u16(&mut img, coff_off, IMAGE_FILE_MACHINE_AMD64);
        write_u16(&mut img, coff_off + 2, 4);
        write_u16(&mut img, coff_off + 16, 240);
        write_u16(&mut img, coff_off + 18, 0x0022);

        let opt_off = coff_off + COFF_HEADER_SIZE;
        write_u16(&mut img, opt_off, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
        img[opt_off + 2] = 14;
        write_u32(&mut img, opt_off + 4, 0x200);
        write_u32(&mut img, opt_off + 16, 0x1000);
        write_u64(&mut img, opt_off + 24, 0x0000_0001_4000_0000);
        write_u32(&mut img, opt_off + 32, 0x1000);
        write_u32(&mut img, opt_off + 36, 0x200);
        write_u32(&mut img, opt_off + 56, 0x5000); // SizeOfImage
        write_u32(&mut img, opt_off + 60, 0x400);
        write_u16(&mut img, opt_off + 68, 3);
        write_u32(&mut img, opt_off + 108, 16);

        let dir_base = opt_off + PE64_OPTIONAL_HEADER_MIN_SIZE;
        // [1] Import Table: VA 0x2000, size 40
        write_u32(
            &mut img,
            dir_base + IMAGE_DIRECTORY_ENTRY_IMPORT * 8,
            0x2000,
        );
        write_u32(
            &mut img,
            dir_base + IMAGE_DIRECTORY_ENTRY_IMPORT * 8 + 4,
            40,
        );
        // [3] Exception Table (.pdata): VA 0x3000, size 24 (2 entries)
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
        // [5] Base Relocation Table (.reloc): VA 0x4000, size 16
        write_u32(
            &mut img,
            dir_base + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8,
            0x4000,
        );
        write_u32(
            &mut img,
            dir_base + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8 + 4,
            16,
        );
        // [9] TLS Table: VA 0x2100, size 40
        write_u32(&mut img, dir_base + IMAGE_DIRECTORY_ENTRY_TLS * 8, 0x2100);
        write_u32(&mut img, dir_base + IMAGE_DIRECTORY_ENTRY_TLS * 8 + 4, 40);

        let sec_base = opt_off + 240;
        let sections_spec = [
            (
                *b".text\0\0\0",
                0x180u32,
                0x1000u32,
                0x200u32,
                0x400u32,
                0x6000_0020u32,
            ),
            (*b".rdata\0\0", 0x200, 0x2000, 0x200, 0x600, 0x4000_0040),
            (*b".pdata\0\0", 0x018, 0x3000, 0x200, 0x800, 0x4000_0040),
            (*b".reloc\0\0", 0x010, 0x4000, 0x200, 0xA00, 0x4200_0040),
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

        // .text raw 0x400 (VA 0x1000):
        // Fill 0x400..0x4C0 with 0xCC (INT3 slack for short-jump relays)
        img[0x400..0x4C0].fill(0xCC);
        // Function 0 at VA 0x1000..0x1030 (raw 0x400..0x430):
        //   0x1000: 48 89 C8 (mov rax, rcx) [3 B]
        //   0x1003: 0F 01 FC (CLZERO) [3 B]
        //   0x1006: 66 0F 78 C0 08 04 (EXTRQ xmm0, 8, 4) [6 B]
        //   0x100C: 66 0F 79 C1 (EXTRQ xmm0, xmm1) [4 B]
        //   0x1010: F2 0F 78 D3 0C 10 (INSERTQ xmm2, xmm3, 12, 16) [6 B]
        //   0x1016: F2 0F 79 D4 (INSERTQ xmm2, xmm4) [4 B]
        //   0x101A: C3 (ret) [1 B]
        let fn0 = [
            0x48, 0x89, 0xC8, 0x0F, 0x01, 0xFC, 0x66, 0x0F, 0x78, 0xC0, 0x08, 0x04, 0x66, 0x0F,
            0x79, 0xC1, 0xF2, 0x0F, 0x78, 0xD3, 0x0C, 0x10, 0xF2, 0x0F, 0x79, 0xD4, 0xC3,
        ];
        img[0x400..0x400 + fn0.len()].copy_from_slice(&fn0);

        // Reloc data slots in .text:
        // RVA 0x1040 (raw 0x440): 64-bit pointer 0x0000_0001_4000_2000
        write_u64(&mut img, 0x440, 0x0000_0001_4000_2000);
        // RVA 0x1050 (raw 0x450): 32-bit pointer 0x4000_2010
        write_u32(&mut img, 0x450, 0x4000_2010);

        // Function 1 at VA 0x1060..0x1070 (raw 0x460..0x470):
        //   0x1060: 0F 01 FA (MONITORX) [3 B]
        //   0x1063: 0F 01 FB (MWAITX) [3 B]
        //   0x1066: C3 (ret) [1 B]
        let fn1 = [0x0F, 0x01, 0xFA, 0x0F, 0x01, 0xFB, 0xC3];
        img[0x460..0x460 + fn1.len()].copy_from_slice(&fn1);

        // .rdata raw 0x600 (VA 0x2000):
        // 1 import descriptor + terminator (40 B)
        write_u32(&mut img, 0x600, 0x2040);
        write_u32(&mut img, 0x600 + 12, 0x2060);
        write_u32(&mut img, 0x600 + 16, 0x2070);
        write_u64(&mut img, 0x640, 0x2080);
        write_u64(&mut img, 0x648, 0);
        img[0x660..0x66D].copy_from_slice(b"KERNEL32.dll\0");
        write_u16(&mut img, 0x680, 1);
        img[0x682..0x68A].copy_from_slice(b"TlsAlloc");

        // IMAGE_TLS_DIRECTORY64 at VA 0x2100 (raw 0x700):
        // template data at VA 0x2150..0x2160 (raw 0x750..0x760)
        // index at VA 0x2140 (raw 0x740)
        // callbacks at VA 0x2170 (raw 0x770): [0x140001010, 0x140001020, 0]
        write_u64(&mut img, 0x700, 0x0000_0001_4000_2150);
        write_u64(&mut img, 0x708, 0x0000_0001_4000_2160);
        write_u64(&mut img, 0x710, 0x0000_0001_4000_2140);
        write_u64(&mut img, 0x718, 0x0000_0001_4000_2170);
        write_u32(&mut img, 0x720, 32); // SizeOfZeroFill
        write_u32(&mut img, 0x724, 0x0050_0000); // 16-byte alignment (code 5)

        img[0x750..0x760].copy_from_slice(b"AL_TLS_INIT\0\0\0\0\0");
        write_u64(&mut img, 0x770, 0x0000_0001_4000_1010);
        write_u64(&mut img, 0x778, 0x0000_0001_4000_1020);
        write_u64(&mut img, 0x780, 0);

        // .pdata raw 0x800 (VA 0x3000): 2 RUNTIME_FUNCTION entries
        // [0]: 0x1000..0x101B
        write_u32(&mut img, 0x800, 0x1000);
        write_u32(&mut img, 0x804, 0x101B);
        write_u32(&mut img, 0x808, 0x21A0);
        // [1]: 0x1060..0x1067
        write_u32(&mut img, 0x80C, 0x1060);
        write_u32(&mut img, 0x810, 0x1067);
        write_u32(&mut img, 0x814, 0x21B0);

        // .reloc raw 0xA00 (VA 0x4000): 1 block (page 0x1000, size 16 = 8 + 4*2)
        write_u32(&mut img, 0xA00, 0x1000);
        write_u32(&mut img, 0xA04, 16);
        // Entry 0: DIR64 (10) at offset 0x040
        write_u16(&mut img, 0xA08, (10u16 << 12) | 0x040);
        // Entry 1: HIGHLOW (3) at offset 0x050
        write_u16(&mut img, 0xA0A, (3u16 << 12) | 0x050);
        // Entry 2 & 3: ABSOLUTE (0) padding
        write_u16(&mut img, 0xA0C, 0);
        write_u16(&mut img, 0xA0E, 0);

        img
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

    #[test]
    fn runs_end_to_end_m1_loader_pipeline_with_lossless_telemetry() {
        let bytes = build_synthetic_pe64_with_extras();
        let rec = FlightRecorder::new(al_core::ProvenanceMetadata::new(
            "m1-e2e",
            "AnotherLayer",
            "local",
            al_core::HostCpuFeatures::default(),
            false,
            al_core::RunKind::SyntheticUnitHarness,
        ));

        let (pe, mapped, audit) = run_m1_loader_pipeline(
            &bytes,
            Some(0x0000_0001_4010_0000),
            Some(0x1100),
            Some(&rec),
        )
        .expect("end-to-end M1 pipeline succeeds");

        assert_eq!(pe.sections.len(), 4);
        assert_eq!(mapped.len(), 0x5000);
        assert_eq!(audit.reloc_report.applied_total, 4);
        assert!(audit.tls_plan.is_some());
        assert_eq!(audit.pdata_scan.runtime_functions.len(), 2);
        assert_eq!(audit.isa_rewrite_plan.rewritten_inline_or_trampoline, 7);

        let snap = rec.snapshot(32);
        assert_eq!(snap.rows_lost, 0);
        assert_eq!(snap.loader.pe_sections_mapped, 4);
        assert_eq!(snap.loader.base_relocs_applied, 4);
        assert_eq!(snap.loader.static_tls_template_bytes, 16);
        assert_eq!(snap.loader.static_tls_zero_fill_bytes, 32);
        assert_eq!(snap.loader.static_tls_callbacks_count, 2);
        assert_eq!(snap.loader.pdata_runtime_functions_scanned, 2);
        assert_eq!(snap.loader.amd_isa_detected_total, 7);
        assert_eq!(snap.loader.amd_isa_rewritten_total, 7);
        assert_eq!(snap.loader.ud_traps_unhandled, 0);
    }

    #[test]
    fn loads_realistic_8_section_pe64_with_aslr_apiset_delay_tls_and_pdata() {
        // 8 realistic PE64 sections: .text, .rdata, .data, .idata, .didat, .pdata, .tls, .reloc
        const IMAGE_BASE: u64 = 0x0000_0001_4000_0000;
        const SIZE_OF_IMAGE: u32 = 0x9000;
        let mut pe = vec![0u8; 0x2400];

        pe[0..2].copy_from_slice(&IMAGE_DOS_SIGNATURE.to_le_bytes());
        write_u32(&mut pe, DOS_LFANEW_OFFSET, 0x80);
        write_u32(&mut pe, 0x80, IMAGE_NT_SIGNATURE);

        let coff = 0x84usize;
        write_u16(&mut pe, coff, IMAGE_FILE_MACHINE_AMD64);
        write_u16(&mut pe, coff + 2, 8);
        write_u16(&mut pe, coff + 16, 0x00F0);
        write_u16(&mut pe, coff + 18, 0x0022);

        let opt = coff + COFF_HEADER_SIZE;
        write_u16(&mut pe, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
        write_u32(&mut pe, opt + 16, 0x1000); // AddressOfEntryPoint
        write_u64(&mut pe, opt + 24, IMAGE_BASE);
        write_u32(&mut pe, opt + 32, 0x1000);
        write_u32(&mut pe, opt + 36, 0x200);
        write_u32(&mut pe, opt + 56, SIZE_OF_IMAGE);
        write_u32(&mut pe, opt + 60, 0x400);
        write_u16(&mut pe, opt + 68, 3);
        write_u16(
            &mut pe,
            opt + 70,
            IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE | IMAGE_DLLCHARACTERISTICS_NX_COMPAT,
        );
        write_u32(&mut pe, opt + 108, 16);

        let dd = opt + PE64_OPTIONAL_HEADER_MIN_SIZE;
        // [1] .idata (0x4000, size 40)
        write_u32(&mut pe, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8, 0x4000);
        write_u32(&mut pe, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8 + 4, 40);
        // [3] .pdata (0x6000, size 36 -> 3 functions)
        write_u32(&mut pe, dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8, 0x6000);
        write_u32(&mut pe, dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8 + 4, 36);
        // [5] .reloc (0x8000, size 24)
        write_u32(&mut pe, dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8, 0x8000);
        write_u32(&mut pe, dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8 + 4, 24);
        // [9] .tls (0x7000, size 40)
        write_u32(&mut pe, dd + IMAGE_DIRECTORY_ENTRY_TLS * 8, 0x7000);
        write_u32(&mut pe, dd + IMAGE_DIRECTORY_ENTRY_TLS * 8 + 4, 40);
        // [13] .didat (0x5000, size 64)
        write_u32(&mut pe, dd + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8, 0x5000);
        write_u32(&mut pe, dd + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8 + 4, 64);

        let specs: [(&str, u32, u32, u32); 8] = [
            (".text", 0x1000, 0x400, 0x6000_0020),
            (".rdata", 0x2000, 0x800, 0x4000_0040),
            (".data", 0x3000, 0xC00, 0xC000_0040),
            (".idata", 0x4000, 0x1000, 0xC000_0040),
            (".didat", 0x5000, 0x1400, 0xC000_0040),
            (".pdata", 0x6000, 0x1800, 0x4000_0040),
            (".tls", 0x7000, 0x1C00, 0xC000_0040),
            (".reloc", 0x8000, 0x2000, 0x4200_0040),
        ];
        let sec_table = opt + 0x00F0;
        for (idx, (name, va, raw, chars)) in specs.iter().enumerate() {
            let s = sec_table + idx * SECTION_HEADER_SIZE;
            pe[s..s + name.len()].copy_from_slice(name.as_bytes());
            write_u32(&mut pe, s + 8, 0x400);
            write_u32(&mut pe, s + 12, *va);
            write_u32(&mut pe, s + 16, 0x400);
            write_u32(&mut pe, s + 20, *raw);
            write_u32(&mut pe, s + 36, *chars);
        }

        // .text (raw 0x400, VA 0x1000): function 1 (0x1000..0x1020), func 2 (0x1040..0x1060), func 3 (0x1080..0x10A0)
        pe[0x400..0x404].copy_from_slice(&[0x31, 0xC0, 0xC3, 0x90]); // xor eax,eax; ret; nop
        pe[0x440] = 0xC3;
        pe[0x480] = 0xC3;

        // .rdata (raw 0x800, VA 0x2000): UNWIND_INFO at 0x2000 + DIR64 ptr at 0x2020 + HIGHLOW ptr at 0x2040
        pe[0x800..0x804].copy_from_slice(&[0x01, 0x00, 0x00, 0x00]); // UNWIND_INFO v1 no codes
        write_u64(&mut pe, 0x820, IMAGE_BASE + 0x3010); // relocated DIR64 pointer to .data
        write_u32(&mut pe, 0x840, 0x4000_3010); // relocated HIGHLOW low-32 pointer

        // .data (raw 0xC00, VA 0x3000): TLS raw template + index at 0x3040
        write_u64(&mut pe, 0xC10, 0xCAFE_BABE_1234_5678);

        // .idata (raw 0x1000, VA 0x4000): API-Set import api-ms-win-core-processthreads-l1-1-0.dll
        write_u32(&mut pe, 0x1000, 0x4040); // OFT
        write_u32(&mut pe, 0x100C, 0x4060); // Name
        write_u32(&mut pe, 0x1010, 0x4080); // FT
        write_u64(&mut pe, 0x1040, 0x40A0); // Hint/Name RVA
        pe[0x1060..0x1060 + 42].copy_from_slice(b"api-ms-win-core-processthreads-l1-1-0.dll\0");
        write_u16(&mut pe, 0x10A0, 1);
        pe[0x10A2..0x10A2 + 21].copy_from_slice(b"GetCurrentProcessId\0\0");

        // .didat (raw 0x1400, VA 0x5000): Delay-load ext-ms-win-ntuser-window-l1-1-0.dll
        write_u32(&mut pe, 0x1400, 1); // RVA attributes
        write_u32(&mut pe, 0x1404, 0x5080); // DLL name
        write_u32(&mut pe, 0x1408, 0x5060); // phmod
        write_u32(&mut pe, 0x140C, 0x5040); // pIAT
        write_u32(&mut pe, 0x1410, 0x5050); // pINT
        write_u64(&mut pe, 0x1440, IMAGE_BASE + 0x1040); // initial helper stub
        write_u64(&mut pe, 0x1450, 0x50C0); // Hint/Name RVA
        let delay_dll = b"ext-ms-win-ntuser-window-l1-1-0.dll\0";
        pe[0x1480..0x1480 + delay_dll.len()].copy_from_slice(delay_dll);
        write_u16(&mut pe, 0x14C0, 2);
        pe[0x14C2..0x14C2 + 12].copy_from_slice(b"MessageBoxW\0");

        // .pdata (raw 0x1800, VA 0x6000): 3 sorted RUNTIME_FUNCTION records
        for (i, (b, e)) in [(0x1000u32, 0x1020u32), (0x1040, 0x1060), (0x1080, 0x10A0)]
            .iter()
            .enumerate()
        {
            let p = 0x1800 + i * 12;
            write_u32(&mut pe, p, *b);
            write_u32(&mut pe, p + 4, *e);
            write_u32(&mut pe, p + 8, 0x2000);
        }

        // .tls (raw 0x1C00, VA 0x7000): IMAGE_TLS_DIRECTORY64 + callback VA list
        write_u64(&mut pe, 0x1C00, IMAGE_BASE + 0x3000); // StartAddressOfRawData
        write_u64(&mut pe, 0x1C08, IMAGE_BASE + 0x3020); // EndAddressOfRawData (32B)
        write_u64(&mut pe, 0x1C10, IMAGE_BASE + 0x3040); // AddressOfIndex
        write_u64(&mut pe, 0x1C18, IMAGE_BASE + 0x7060); // AddressOfCallBacks
        write_u32(&mut pe, 0x1C20, 16); // SizeOfZeroFill
        write_u64(&mut pe, 0x1C60, IMAGE_BASE + 0x1040); // callback #1 VA
        write_u64(&mut pe, 0x1C68, 0);

        // .reloc (raw 0x2000, VA 0x8000): Page 0x2000 (DIR64 @ 0x20, HIGHLOW @ 0x40), Page 0x7000 (DIR64 @ 0x60)
        write_u32(&mut pe, 0x2000, 0x2000);
        write_u32(&mut pe, 0x2004, 12);
        write_u16(&mut pe, 0x2008, (10u16 << 12) | 0x0020);
        write_u16(&mut pe, 0x200A, (3u16 << 12) | 0x0040);
        write_u32(&mut pe, 0x200C, 0x7000);
        write_u32(&mut pe, 0x2010, 12);
        write_u16(&mut pe, 0x2014, (10u16 << 12) | 0x0060);
        write_u16(&mut pe, 0x2016, 0); // ABSOLUTE padding

        let parsed = Pe64Image::parse(&pe).expect("8-section PE64 should parse");
        assert_eq!(parsed.sections.len(), 8);
        assert!(parsed.supports_dynamic_base());

        let canonical = parsed.canonical_import_modules();
        assert_eq!(canonical.len(), 2);
        assert_eq!(canonical[0].1, "kernel32.dll");
        assert!(!canonical[0].2);
        assert_eq!(canonical[1].1, "user32.dll");
        assert!(canonical[1].2);

        // Map at randomized ASLR base != ImageBase
        let aslr_base = choose_aslr_base(IMAGE_BASE, 0xDEAD_BEEF_CAFE_BABEu64);
        assert_ne!(aslr_base, IMAGE_BASE);
        let delta = aslr_base.wrapping_sub(IMAGE_BASE);

        let mut mapped = parsed.map_image_buffer(&pe, None).expect("map 8 sections");
        let reloc_tbl = parse_base_relocations(&pe, &parsed).expect("parse relocs");
        let reloc_rep =
            apply_base_relocations(&mut mapped, &reloc_tbl, IMAGE_BASE, aslr_base, None)
                .expect("apply relocs");
        assert_eq!(reloc_rep.dir64_count, 2);
        assert_eq!(reloc_rep.highlow_count, 1);
        assert_eq!(reloc_rep.absolute_count, 1);

        let relocated_qword = u64::from_le_bytes(mapped[0x2020..0x2028].try_into().unwrap());
        assert_eq!(relocated_qword, (IMAGE_BASE + 0x3010).wrapping_add(delta));
        let relocated_cb = u64::from_le_bytes(mapped[0x7060..0x7068].try_into().unwrap());
        assert_eq!(relocated_cb, (IMAGE_BASE + 0x1040).wrapping_add(delta));

        // Verify TLS plan extracts callback RVA cleanly
        let tls = parse_static_tls(&pe, &parsed, None)
            .expect("parse TLS")
            .expect("TLS present");
        assert_eq!(tls.callback_rvas, vec![0x1040]);
        assert_eq!(tls.template_data.len(), 32);

        // Verify .pdata binary search + UNWIND_INFO parsing
        let funcs = parse_runtime_functions(&pe, &parsed).expect("parse .pdata");
        assert_eq!(funcs.len(), 3);
        assert_eq!(lookup_runtime_function(&funcs, 0x1055), Some(funcs[1]));
        assert_eq!(lookup_runtime_function(&funcs, 0x1060), None);
        let unwind = parse_unwind_info(&mapped, funcs[1].unwind_info_rva as usize).unwrap();
        assert_eq!(unwind.version, 1);

        // Verify lazy delay-import IAT patching at .didat slot 0x5040
        let delay_res =
            resolve_delay_import(&mut mapped, &parsed.delay_imports, 0x5040, |dll, sym| {
                if dll == "user32.dll" {
                    if let ImportSymbol::ByName { name, .. } = sym {
                        if name == "MessageBoxW" {
                            return Some((0x7FFE_1000_0000, 0x7FFE_1000_ABCD));
                        }
                    }
                }
                None
            })
            .expect("lazy delay import resolves");
        assert_eq!(delay_res.resolved_address, 0x7FFE_1000_ABCD);
        assert_eq!(
            u64::from_le_bytes(mapped[0x5040..0x5048].try_into().unwrap()),
            0x7FFE_1000_ABCD
        );
        assert_eq!(
            u64::from_le_bytes(mapped[0x5060..0x5068].try_into().unwrap()),
            0x7FFE_1000_0000
        );
    }

    #[test]
    fn import_strings_cannot_bleed_past_section_raw_bounds() {
        let mut pe = build_synthetic_pe64_with_extras();
        // .rdata is raw 0x600..0x800 (VA 0x2000..0x2200), followed immediately by .pdata (0x800).
        // Point the import descriptor's DLL name RVA to the last 4 bytes of .rdata (0x21FC => 0x7FC)
        // filled with non-NUL bytes, while 0x800 starts with a NUL byte.
        write_u32(&mut pe, 0x600 + 12, 0x21FC);
        pe[0x7FC..0x800].copy_from_slice(b"ABCD");
        pe[0x800] = 0;

        let err = Pe64Image::parse(&pe).expect_err("unterminated DLL name in section must error");
        assert!(
            err.to_string().contains("unterminated"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn malformed_pe64_deterministic_fuzz_no_panics() {
        let seed_pe = build_synthetic_pe64_with_extras();
        let mut state: u64 = 0x5EED_0566_CAFE_BABEu64;
        let mut next_u64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        for iter in 0..1000usize {
            let mut buf = if iter % 5 == 0 {
                // Pure pseudo-random bytes of varying lengths (0..=512).
                let len = (next_u64() as usize) % 513;
                (0..len).map(|_| (next_u64() & 0xFF) as u8).collect()
            } else {
                let mut mutated = seed_pe.clone();
                if iter % 3 == 0 && !mutated.is_empty() {
                    let new_len = (next_u64() as usize) % (mutated.len() + 1);
                    mutated.truncate(new_len);
                }
                let flips = 1 + ((next_u64() as usize) % 16);
                if !mutated.is_empty() {
                    for _ in 0..flips {
                        let idx = (next_u64() as usize) % mutated.len();
                        let val = (next_u64() & 0xFF) as u8;
                        mutated[idx] = val;
                    }
                }
                mutated
            };

            if iter % 7 == 0 && buf.len() >= 4 {
                // Stress-test boundary values like 0xFFFFFFFF in header offsets/sizes.
                let pos = ((next_u64() as usize) % (buf.len() - 3)) & !3;
                if pos + 4 <= buf.len() {
                    buf[pos..pos + 4].copy_from_slice(&u32::MAX.to_le_bytes());
                }
            }

            if let Ok(pe) = Pe64Image::parse(&buf) {
                let _ = pe.map_image_buffer(&buf, None);
                let _ = parse_base_relocations(&buf, &pe);
                let _ = parse_runtime_functions(&buf, &pe);
                let _ = parse_tls_directory(&buf, &pe);
                let _ = pe.parse_delay_imports_table(&buf);
                let _ = pe.parse_exports(&buf);
                let _ = scan_pdata_amd_isa(&buf, &pe, None);
            }
        }
    }
}
