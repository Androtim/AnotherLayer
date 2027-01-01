//! From-scratch PE32+ (PE64) Load Configuration Directory (`DataDirectory[10]`,
//! `IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG` / `IMAGE_LOAD_CONFIG_DIRECTORY64`) parser.
//!
//! Written strictly from the public Microsoft PE/COFF specification using safe Rust `std` only
//! (`#![forbid(unsafe_code)]`, bounds-checked, and panic-free on malformed inputs).
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#the-load-configuration-structure-image-only

#![forbid(unsafe_code)]

use crate::{
    read_u16, read_u32, read_u64, rva_raw_remaining, DataDirectory, Pe64Image, IMAGE_DOS_SIGNATURE,
    IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
};
use al_core::AlError;

pub use crate::IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG;

/// Loader error type shared across PE64 parsing modules.
pub type LoaderError = AlError;

/// Minimum valid `IMAGE_LOAD_CONFIG_DIRECTORY64.Size` (72 bytes, covering through
/// `ProcessAffinityMask` at offset 64..72).
pub const MIN_LOAD_CONFIG64_SIZE: usize = 72;

/// Safety cap on `IMAGE_LOAD_CONFIG_DIRECTORY64.Size` (4 KiB).
pub const MAX_LOAD_CONFIG64_SIZE: usize = 4096;

/// Safety cap on entry counts for LoadConfig handler/GuardCF tables (1M entries).
pub const MAX_LOAD_CONFIG_TABLE_ENTRIES: u64 = 1_048_576;

/// Default MSVC `/GS` 64-bit security cookie sentinel value placed in `.data` prior to
/// CRT initialization (`__security_init_cookie`).
pub const DEFAULT_SECURITY_COOKIE_64: u64 = 0x0000_2B99_2DDF_A232_u64;

// Standard Microsoft `IMAGE_GUARD_*` flags for `IMAGE_LOAD_CONFIG_DIRECTORY64.GuardFlags`.
pub const IMAGE_GUARD_CF_INSTRUMENTED: u32 = 0x0000_0100;
pub const IMAGE_GUARD_CFW_INSTRUMENTED: u32 = 0x0000_0200;
pub const IMAGE_GUARD_CF_FUNCTION_TABLE_PRESENT: u32 = 0x0000_0400;
pub const IMAGE_GUARD_SECURITY_COOKIE_UNUSED: u32 = 0x0000_0800;
pub const IMAGE_GUARD_PROTECT_DELAYLOAD_IAT: u32 = 0x0000_1000;
pub const IMAGE_GUARD_DELAYLOAD_IAT_IN_ITS_OWN_SECTION: u32 = 0x0000_2000;
pub const IMAGE_GUARD_CF_EXPORT_SUPPRESSION_INFO_PRESENT: u32 = 0x0000_4000;
pub const IMAGE_GUARD_CF_ENABLE_EXPORT_SUPPRESSION: u32 = 0x0000_8000;
pub const IMAGE_GUARD_CF_LONGJUMP_TABLE_PRESENT: u32 = 0x0001_0000;
pub const IMAGE_GUARD_RF_INSTRUMENTED: u32 = 0x0002_0000;
pub const IMAGE_GUARD_RF_ENABLE: u32 = 0x0004_0000;
pub const IMAGE_GUARD_RF_STRICT: u32 = 0x0008_0000;
pub const IMAGE_GUARD_RETPOLINE_PRESENT: u32 = 0x0010_0000;
pub const IMAGE_GUARD_EH_CONTINUATION_TABLE_PRESENT: u32 = 0x0040_0000;
pub const IMAGE_GUARD_XFG_ENABLED: u32 = 0x0080_0000;
pub const IMAGE_GUARD_CF_FUNCTION_TABLE_SIZE_MASK: u32 = 0xF000_0000;
pub const IMAGE_GUARD_CF_FUNCTION_TABLE_SIZE_SHIFT: u32 = 28;

const DOS_HEADER_SIZE: usize = 64;
const DOS_LFANEW_OFFSET: usize = 0x3C;
const COFF_HEADER_SIZE: usize = 20;
const PE64_OPTIONAL_HEADER_MIN_SIZE: usize = 112;
const DATA_DIRECTORY_ENTRY_SIZE: usize = 8;
const MAX_DATA_DIRECTORIES: usize = 16;
const CODE_INTEGRITY_OFFSET: usize = 148;
const CODE_INTEGRITY_END: usize = 160;

/// Typed wrapper around `IMAGE_LOAD_CONFIG_DIRECTORY64.GuardFlags` (`u32` bitmask).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GuardFlags(pub u32);

impl GuardFlags {
    pub const CF_INSTRUMENTED: u32 = IMAGE_GUARD_CF_INSTRUMENTED;
    pub const CFW_INSTRUMENTED: u32 = IMAGE_GUARD_CFW_INSTRUMENTED;
    pub const CF_FUNCTION_TABLE_PRESENT: u32 = IMAGE_GUARD_CF_FUNCTION_TABLE_PRESENT;
    pub const SECURITY_COOKIE_UNUSED: u32 = IMAGE_GUARD_SECURITY_COOKIE_UNUSED;
    pub const PROTECT_DELAYLOAD_IAT: u32 = IMAGE_GUARD_PROTECT_DELAYLOAD_IAT;
    pub const DELAYLOAD_IAT_IN_ITS_OWN_SECTION: u32 = IMAGE_GUARD_DELAYLOAD_IAT_IN_ITS_OWN_SECTION;
    pub const CF_EXPORT_SUPPRESSION_INFO_PRESENT: u32 =
        IMAGE_GUARD_CF_EXPORT_SUPPRESSION_INFO_PRESENT;
    pub const CF_ENABLE_EXPORT_SUPPRESSION: u32 = IMAGE_GUARD_CF_ENABLE_EXPORT_SUPPRESSION;
    pub const CF_LONGJUMP_TABLE_PRESENT: u32 = IMAGE_GUARD_CF_LONGJUMP_TABLE_PRESENT;
    pub const RF_INSTRUMENTED: u32 = IMAGE_GUARD_RF_INSTRUMENTED;
    pub const RF_ENABLE: u32 = IMAGE_GUARD_RF_ENABLE;
    pub const RF_STRICT: u32 = IMAGE_GUARD_RF_STRICT;
    pub const RETPOLINE_PRESENT: u32 = IMAGE_GUARD_RETPOLINE_PRESENT;
    pub const EH_CONTINUATION_TABLE_PRESENT: u32 = IMAGE_GUARD_EH_CONTINUATION_TABLE_PRESENT;
    pub const XFG_ENABLED: u32 = IMAGE_GUARD_XFG_ENABLED;
    pub const CF_FUNCTION_TABLE_SIZE_MASK: u32 = IMAGE_GUARD_CF_FUNCTION_TABLE_SIZE_MASK;
    pub const CF_FUNCTION_TABLE_SIZE_SHIFT: u32 = IMAGE_GUARD_CF_FUNCTION_TABLE_SIZE_SHIFT;

    /// Wraps a raw `GuardFlags` `u32` value.
    #[must_use]
    pub const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }

    /// Returns the underlying raw `u32` bitmask.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// Returns `true` when all bits in `mask` are set.
    #[must_use]
    pub const fn contains(self, mask: u32) -> bool {
        (self.0 & mask) == mask
    }

    /// Returns `true` when `IMAGE_GUARD_CF_INSTRUMENTED` is set.
    #[must_use]
    pub const fn cf_instrumented(self) -> bool {
        self.contains(IMAGE_GUARD_CF_INSTRUMENTED)
    }

    /// Returns `true` when `IMAGE_GUARD_CF_FUNCTION_TABLE_PRESENT` is set.
    #[must_use]
    pub const fn cf_function_table_present(self) -> bool {
        self.contains(IMAGE_GUARD_CF_FUNCTION_TABLE_PRESENT)
    }

    /// Returns `true` when `IMAGE_GUARD_SECURITY_COOKIE_UNUSED` is set.
    #[must_use]
    pub const fn security_cookie_unused(self) -> bool {
        self.contains(IMAGE_GUARD_SECURITY_COOKIE_UNUSED)
    }

    /// Returns `true` when `IMAGE_GUARD_PROTECT_DELAYLOAD_IAT` is set.
    #[must_use]
    pub const fn protect_delayload_iat(self) -> bool {
        self.contains(IMAGE_GUARD_PROTECT_DELAYLOAD_IAT)
    }

    /// Returns `true` when `IMAGE_GUARD_DELAYLOAD_IAT_IN_ITS_OWN_SECTION` is set.
    #[must_use]
    pub const fn delayload_iat_in_its_own_section(self) -> bool {
        self.contains(IMAGE_GUARD_DELAYLOAD_IAT_IN_ITS_OWN_SECTION)
    }

    /// Returns `true` when `IMAGE_GUARD_CF_LONGJUMP_TABLE_PRESENT` is set.
    #[must_use]
    pub const fn cf_longjump_table_present(self) -> bool {
        self.contains(IMAGE_GUARD_CF_LONGJUMP_TABLE_PRESENT)
    }

    /// Returns `true` when `IMAGE_GUARD_EH_CONTINUATION_TABLE_PRESENT` is set.
    #[must_use]
    pub const fn eh_continuation_table_present(self) -> bool {
        self.contains(IMAGE_GUARD_EH_CONTINUATION_TABLE_PRESENT)
    }

    /// Byte stride of each entry in `GuardCFFunctionTable` (`4 + extra_bytes`).
    #[must_use]
    pub const fn cf_function_table_stride(self) -> usize {
        let extra = (self.0 & IMAGE_GUARD_CF_FUNCTION_TABLE_SIZE_MASK)
            >> IMAGE_GUARD_CF_FUNCTION_TABLE_SIZE_SHIFT;
        4 + (extra as usize)
    }
}

/// Parsed `IMAGE_LOAD_CONFIG_CODE_INTEGRITY` sub-structure (12 bytes at offset 148).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CodeIntegrityInfo {
    pub flags: u16,
    pub catalog: u16,
    pub catalog_offset: u32,
    pub reserved: u32,
}

/// Parsed PE32+ Load Configuration Directory (`IMAGE_LOAD_CONFIG_DIRECTORY64`).
///
/// Trailing fields added across successive Windows SDK / MSVC toolset versions are
/// populated as `Some(...)` only when `size` covers the full field.
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#the-load-configuration-structure-image-only
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadConfig64 {
    pub size: u32,
    pub time_date_stamp: u32,
    pub major_version: u16,
    pub minor_version: u16,
    pub global_flags_clear: u32,
    pub global_flags_set: u32,
    pub critical_section_default_timeout: u32,
    pub decommit_free_block_threshold: u64,
    pub decommit_total_free_threshold: u64,
    pub lock_prefix_table: u64,
    pub maximum_allocation_size: u64,
    pub virtual_memory_threshold: u64,
    pub process_affinity_mask: u64,
    pub process_heap_flags: Option<u32>,
    pub csd_version: Option<u16>,
    pub dependent_load_flags: Option<u16>,
    pub edit_list: Option<u64>,
    pub security_cookie: Option<u64>,
    pub se_handler_table: Option<u64>,
    pub se_handler_count: Option<u64>,
    pub guard_cf_check_function_pointer: Option<u64>,
    pub guard_cf_dispatch_function_pointer: Option<u64>,
    pub guard_cf_function_table: Option<u64>,
    pub guard_cf_function_count: Option<u64>,
    pub guard_flags: Option<u32>,
    pub code_integrity: Option<CodeIntegrityInfo>,
    pub guard_address_taken_iat_entry_table: Option<u64>,
    pub guard_address_taken_iat_entry_count: Option<u64>,
    pub guard_long_jump_target_table: Option<u64>,
    pub guard_long_jump_target_count: Option<u64>,
    pub dynamic_value_reloc_table: Option<u64>,
    pub chpe_metadata_pointer: Option<u64>,
    pub guard_rf_failure_routine: Option<u64>,
    pub guard_rf_failure_routine_function_pointer: Option<u64>,
    pub dynamic_value_reloc_table_offset: Option<u32>,
    pub dynamic_value_reloc_table_section: Option<u16>,
    pub reserved2: Option<u16>,
    pub guard_rf_verify_stack_pointer_function_pointer: Option<u64>,
    pub hot_patch_table_offset: Option<u32>,
    pub reserved3: Option<u32>,
    pub enclave_configuration_pointer: Option<u64>,
    pub volatile_metadata_pointer: Option<u64>,
    pub guard_eh_continuation_table: Option<u64>,
    pub guard_eh_continuation_count: Option<u64>,
    pub guard_xfg_check_function_pointer: Option<u64>,
    pub guard_xfg_dispatch_function_pointer: Option<u64>,
    pub guard_xfg_table_dispatch_function_pointer: Option<u64>,
    pub cast_guard_os_determined_failure_mode: Option<u64>,
    pub guard_memcpy_function_pointer: Option<u64>,
    pub uma_function_pointers: Option<u64>,
}

impl LoadConfig64 {
    /// Converts `security_cookie` from an absolute VA to an RVA relative to `image_base`.
    ///
    /// Returns `None` when `security_cookie` is absent, `0`, or smaller than `image_base`
    /// (underflow).
    #[must_use]
    pub const fn security_cookie_rva(&self, image_base: u64) -> Option<u64> {
        match self.security_cookie {
            Some(va) if va != 0 => va.checked_sub(image_base),
            _ => None,
        }
    }

    /// Converts an absolute VA from LoadConfig to a 32-bit RVA relative to `image_base`.
    ///
    /// Returns `None` when `va == 0`, `va < image_base`, or the delta exceeds `u32::MAX`.
    #[must_use]
    pub fn va_to_rva(va: u64, image_base: u64) -> Option<u32> {
        if va == 0 {
            return None;
        }
        u32::try_from(va.checked_sub(image_base)?).ok()
    }

    /// Converts `dynamic_value_reloc_table` from an absolute VA to a 32-bit RVA.
    #[must_use]
    pub fn dynamic_value_reloc_table_rva(&self, image_base: u64) -> Option<u32> {
        Self::va_to_rva(self.dynamic_value_reloc_table?, image_base)
    }

    /// Returns [`GuardFlags`] when `guard_flags` was covered by `size`.
    #[must_use]
    pub const fn parsed_guard_flags(&self) -> Option<GuardFlags> {
        match self.guard_flags {
            Some(bits) => Some(GuardFlags(bits)),
            None => None,
        }
    }

    /// Returns `true` when `security_cookie` is present and non-zero and
    /// `IMAGE_GUARD_SECURITY_COOKIE_UNUSED` is not set.
    #[must_use]
    pub const fn uses_security_cookie(&self) -> bool {
        let has_cookie = matches!(self.security_cookie, Some(va) if va != 0);
        if !has_cookie {
            return false;
        }
        match self.guard_flags {
            Some(bits) => (bits & IMAGE_GUARD_SECURITY_COOKIE_UNUSED) == 0,
            None => true,
        }
    }
}

/// Returns the PE Load Configuration [`DataDirectory`] (`DataDirectory[10]`) if present.
#[must_use]
pub fn load_config_directory(pe: &Pe64Image) -> Option<DataDirectory> {
    pe.optional
        .data_directories
        .get(IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG)
        .copied()
        .filter(DataDirectory::is_present)
}

/// Parses `IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG` (`DataDirectory[10]`) from raw on-disk PE64 bytes.
///
/// Returns `Ok(None)` when data directory index 10 is absent or has size 0.
pub fn parse_load_config(
    pe: &Pe64Image,
    bytes: &[u8],
) -> Result<Option<LoadConfig64>, LoaderError> {
    let Some(dir) = load_config_directory(pe) else {
        return Ok(None);
    };
    let tail = rva_tail_in_pe(bytes, pe, dir.virtual_address)?;
    parse_load_config_slice(tail, dir).map(Some)
}

/// Parses `IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG` (`DataDirectory[10]`) from an already-mapped
/// PE64 memory image.
///
/// Returns `Ok(None)` when data directory index 10 is absent or has size 0.
pub fn parse_load_config_from_mapped(image: &[u8]) -> Result<Option<LoadConfig64>, LoaderError> {
    let Some(dir) = read_load_config_dir_from_mapped(image)? else {
        return Ok(None);
    };
    let tail = image.get(dir.virtual_address as usize..).ok_or_else(|| {
        AlError::parse(
            "pe64::load_config",
            format!(
                "load config directory RVA 0x{:08x} out of mapped image bounds ({})",
                dir.virtual_address,
                image.len()
            ),
        )
    })?;
    parse_load_config_slice(tail, dir).map(Some)
}

fn rva_tail_in_pe<'a>(bytes: &'a [u8], pe: &Pe64Image, rva: u32) -> Result<&'a [u8], LoaderError> {
    let (off, sec_remaining) = rva_raw_remaining(&pe.sections, rva).ok_or_else(|| {
        AlError::parse(
            "pe64::load_config",
            format!("load config directory RVA 0x{rva:08x} does not map to any PE section"),
        )
    })?;
    let file_tail = bytes.get(off..).ok_or_else(|| {
        AlError::parse(
            "pe64::load_config",
            format!("load config file offset 0x{off:x} past end of PE buffer"),
        )
    })?;
    let bounded_len = file_tail.len().min(sec_remaining);
    Ok(&file_tail[..bounded_len])
}

fn read_load_config_dir_from_mapped(image: &[u8]) -> Result<Option<DataDirectory>, LoaderError> {
    if image.len() < DOS_HEADER_SIZE {
        return Err(AlError::parse(
            "pe64::load_config",
            "mapped image smaller than 64-byte DOS header",
        ));
    }
    let dos_magic = read_u16(image, 0)?;
    if dos_magic != IMAGE_DOS_SIGNATURE {
        return Err(AlError::parse(
            "pe64::load_config",
            format!("invalid DOS signature in mapped image: 0x{dos_magic:04x}"),
        ));
    }

    let e_lfanew = read_u32(image, DOS_LFANEW_OFFSET)?;
    let nt_offset = e_lfanew as usize;
    let nt_min_end = nt_offset
        .checked_add(4 + COFF_HEADER_SIZE)
        .ok_or_else(|| AlError::parse("pe64::load_config", "NT header offset overflow"))?;
    if nt_offset < DOS_HEADER_SIZE || nt_min_end > image.len() {
        return Err(AlError::parse(
            "pe64::load_config",
            format!("e_lfanew out of mapped image bounds: 0x{e_lfanew:08x}"),
        ));
    }

    let nt_sig = read_u32(image, nt_offset)?;
    if nt_sig != IMAGE_NT_SIGNATURE {
        return Err(AlError::parse(
            "pe64::load_config",
            format!("invalid NT PE signature in mapped image: 0x{nt_sig:08x}"),
        ));
    }

    let coff_offset = nt_offset + 4;
    let opt_size = usize::from(read_u16(image, coff_offset + 16)?);
    if opt_size < PE64_OPTIONAL_HEADER_MIN_SIZE {
        return Err(AlError::parse(
            "pe64::load_config",
            format!("optional header too small for PE32+: {opt_size} bytes"),
        ));
    }

    let opt_offset = coff_offset + COFF_HEADER_SIZE;
    let opt_end = opt_offset
        .checked_add(opt_size)
        .ok_or_else(|| AlError::parse("pe64::load_config", "optional header offset overflow"))?;
    if opt_end > image.len() {
        return Err(AlError::parse(
            "pe64::load_config",
            "optional header extends past mapped image bounds",
        ));
    }

    let magic = read_u16(image, opt_offset)?;
    if magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC {
        return Err(AlError::parse(
            "pe64::load_config",
            format!("expected PE32+ optional magic 0x020b, got 0x{magic:04x}"),
        ));
    }

    let number_of_rva_and_sizes = read_u32(image, opt_offset + 108)?;
    let dir_count = (number_of_rva_and_sizes as usize).min(MAX_DATA_DIRECTORIES);
    let needed_opt = PE64_OPTIONAL_HEADER_MIN_SIZE + dir_count * DATA_DIRECTORY_ENTRY_SIZE;
    if opt_size < needed_opt {
        return Err(AlError::parse(
            "pe64::load_config",
            "optional header size smaller than declared data directories",
        ));
    }

    if dir_count <= IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG {
        return Ok(None);
    }

    let dd_off = opt_offset
        + PE64_OPTIONAL_HEADER_MIN_SIZE
        + IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG * DATA_DIRECTORY_ENTRY_SIZE;
    let dir = DataDirectory {
        virtual_address: read_u32(image, dd_off)?,
        size: read_u32(image, dd_off + 4)?,
    };
    if !dir.is_present() {
        return Ok(None);
    }
    Ok(Some(dir))
}

fn parse_load_config_slice(tail: &[u8], dir: DataDirectory) -> Result<LoadConfig64, LoaderError> {
    let dir_size = dir.size as usize;
    if dir_size < MIN_LOAD_CONFIG64_SIZE {
        return Err(AlError::parse(
            "pe64::load_config",
            format!(
                "load config directory size {dir_size} smaller than minimum {MIN_LOAD_CONFIG64_SIZE} bytes"
            ),
        ));
    }
    if dir_size > tail.len() {
        return Err(AlError::parse(
            "pe64::load_config",
            format!(
                "load config directory RVA 0x{:08x} + {dir_size} bytes exceeds available section/image bounds ({} bytes remaining)",
                dir.virtual_address,
                tail.len()
            ),
        ));
    }

    let size = read_u32(tail, 0)?;
    let struct_len = size as usize;
    if struct_len < MIN_LOAD_CONFIG64_SIZE {
        return Err(AlError::parse(
            "pe64::load_config",
            format!(
                "IMAGE_LOAD_CONFIG_DIRECTORY64.Size ({struct_len}) smaller than minimum {MIN_LOAD_CONFIG64_SIZE} bytes"
            ),
        ));
    }
    if struct_len > MAX_LOAD_CONFIG64_SIZE {
        return Err(AlError::parse(
            "pe64::load_config",
            format!(
                "IMAGE_LOAD_CONFIG_DIRECTORY64.Size ({struct_len}) exceeds safety cap ({MAX_LOAD_CONFIG64_SIZE} bytes)"
            ),
        ));
    }
    let max_avail = dir_size.min(tail.len());
    if struct_len > max_avail {
        return Err(AlError::parse(
            "pe64::load_config",
            format!(
                "IMAGE_LOAD_CONFIG_DIRECTORY64.Size ({struct_len}) exceeds bounded directory length ({max_avail} bytes)"
            ),
        ));
    }

    let buf = &tail[..struct_len];
    let code_integrity = if buf.len() >= CODE_INTEGRITY_END {
        Some(CodeIntegrityInfo {
            flags: read_u16(buf, CODE_INTEGRITY_OFFSET)?,
            catalog: read_u16(buf, CODE_INTEGRITY_OFFSET + 2)?,
            catalog_offset: read_u32(buf, CODE_INTEGRITY_OFFSET + 4)?,
            reserved: read_u32(buf, CODE_INTEGRITY_OFFSET + 8)?,
        })
    } else {
        None
    };

    let cfg = LoadConfig64 {
        size,
        time_date_stamp: read_u32(buf, 4)?,
        major_version: read_u16(buf, 8)?,
        minor_version: read_u16(buf, 10)?,
        global_flags_clear: read_u32(buf, 12)?,
        global_flags_set: read_u32(buf, 16)?,
        critical_section_default_timeout: read_u32(buf, 20)?,
        decommit_free_block_threshold: read_u64(buf, 24)?,
        decommit_total_free_threshold: read_u64(buf, 32)?,
        lock_prefix_table: read_u64(buf, 40)?,
        maximum_allocation_size: read_u64(buf, 48)?,
        virtual_memory_threshold: read_u64(buf, 56)?,
        process_affinity_mask: read_u64(buf, 64)?,
        process_heap_flags: read_opt_u32(buf, 72)?,
        csd_version: read_opt_u16(buf, 76)?,
        dependent_load_flags: read_opt_u16(buf, 78)?,
        edit_list: read_opt_u64(buf, 80)?,
        security_cookie: read_opt_u64(buf, 88)?,
        se_handler_table: read_opt_u64(buf, 96)?,
        se_handler_count: read_opt_u64(buf, 104)?,
        guard_cf_check_function_pointer: read_opt_u64(buf, 112)?,
        guard_cf_dispatch_function_pointer: read_opt_u64(buf, 120)?,
        guard_cf_function_table: read_opt_u64(buf, 128)?,
        guard_cf_function_count: read_opt_u64(buf, 136)?,
        guard_flags: read_opt_u32(buf, 144)?,
        code_integrity,
        guard_address_taken_iat_entry_table: read_opt_u64(buf, 160)?,
        guard_address_taken_iat_entry_count: read_opt_u64(buf, 168)?,
        guard_long_jump_target_table: read_opt_u64(buf, 176)?,
        guard_long_jump_target_count: read_opt_u64(buf, 184)?,
        dynamic_value_reloc_table: read_opt_u64(buf, 192)?,
        chpe_metadata_pointer: read_opt_u64(buf, 200)?,
        guard_rf_failure_routine: read_opt_u64(buf, 208)?,
        guard_rf_failure_routine_function_pointer: read_opt_u64(buf, 216)?,
        dynamic_value_reloc_table_offset: read_opt_u32(buf, 224)?,
        dynamic_value_reloc_table_section: read_opt_u16(buf, 228)?,
        reserved2: read_opt_u16(buf, 230)?,
        guard_rf_verify_stack_pointer_function_pointer: read_opt_u64(buf, 232)?,
        hot_patch_table_offset: read_opt_u32(buf, 240)?,
        reserved3: read_opt_u32(buf, 244)?,
        enclave_configuration_pointer: read_opt_u64(buf, 248)?,
        volatile_metadata_pointer: read_opt_u64(buf, 256)?,
        guard_eh_continuation_table: read_opt_u64(buf, 264)?,
        guard_eh_continuation_count: read_opt_u64(buf, 272)?,
        guard_xfg_check_function_pointer: read_opt_u64(buf, 280)?,
        guard_xfg_dispatch_function_pointer: read_opt_u64(buf, 288)?,
        guard_xfg_table_dispatch_function_pointer: read_opt_u64(buf, 296)?,
        cast_guard_os_determined_failure_mode: read_opt_u64(buf, 304)?,
        guard_memcpy_function_pointer: read_opt_u64(buf, 312)?,
        uma_function_pointers: read_opt_u64(buf, 320)?,
    };

    let cf_stride = cfg
        .parsed_guard_flags()
        .map_or(4u64, |flags| flags.cf_function_table_stride() as u64);
    validate_load_config_table(
        cfg.se_handler_table,
        cfg.se_handler_count,
        4,
        "SEHandlerTable",
    )?;
    validate_load_config_table(
        cfg.guard_cf_function_table,
        cfg.guard_cf_function_count,
        cf_stride,
        "GuardCFFunctionTable",
    )?;
    validate_load_config_table(
        cfg.guard_address_taken_iat_entry_table,
        cfg.guard_address_taken_iat_entry_count,
        cf_stride,
        "GuardAddressTakenIatEntryTable",
    )?;
    validate_load_config_table(
        cfg.guard_long_jump_target_table,
        cfg.guard_long_jump_target_count,
        cf_stride,
        "GuardLongJumpTargetTable",
    )?;
    validate_load_config_table(
        cfg.guard_eh_continuation_table,
        cfg.guard_eh_continuation_count,
        cf_stride,
        "GuardEHContinuationTable",
    )?;

    Ok(cfg)
}

fn validate_load_config_table(
    table_va: Option<u64>,
    count: Option<u64>,
    entry_stride: u64,
    label: &str,
) -> Result<(), LoaderError> {
    let Some(count) = count else {
        return Ok(());
    };
    if count == 0 {
        return Ok(());
    }
    let Some(va) = table_va.filter(|&va| va != 0) else {
        return Err(AlError::parse(
            "pe64::load_config",
            format!("{label} has non-zero count ({count}) with null table VA"),
        ));
    };
    if count > MAX_LOAD_CONFIG_TABLE_ENTRIES {
        return Err(AlError::parse(
            "pe64::load_config",
            format!("{label} count ({count}) exceeds safety cap ({MAX_LOAD_CONFIG_TABLE_ENTRIES})"),
        ));
    }
    let byte_span = count.checked_mul(entry_stride).ok_or_else(|| {
        AlError::parse(
            "pe64::load_config",
            format!("{label} byte span overflows u64"),
        )
    })?;
    if va.checked_add(byte_span).is_none() {
        return Err(AlError::parse(
            "pe64::load_config",
            format!("{label} VA 0x{va:016x} + {byte_span} bytes overflows u64"),
        ));
    }
    Ok(())
}

fn read_opt_u16(buf: &[u8], offset: usize) -> Result<Option<u16>, LoaderError> {
    if buf.len() < offset + 2 {
        return Ok(None);
    }
    read_u16(buf, offset).map(Some)
}

fn read_opt_u32(buf: &[u8], offset: usize) -> Result<Option<u32>, LoaderError> {
    if buf.len() < offset + 4 {
        return Ok(None);
    }
    read_u32(buf, offset).map(Some)
}

fn read_opt_u64(buf: &[u8], offset: usize) -> Result<Option<u64>, LoaderError> {
    if buf.len() < offset + 8 {
        return Ok(None);
    }
    read_u64(buf, offset).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{write_u16, write_u32, write_u64};
    use crate::{
        CoffHeader, OptionalHeader64, SectionHeader, IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64,
        IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
    };

    const TEST_IMAGE_BASE: u64 = 0x0000_0001_4000_0000;
    const RDATA_VA: u32 = 0x2000;
    const RDATA_RAW_PTR: u32 = 0x600;

    fn build_pe64_with_rdata(
        image_base: u64,
        rdata: &[u8],
        load_config_dir: Option<DataDirectory>,
    ) -> Vec<u8> {
        let rdata_raw_len = rdata.len().max(0x200).div_ceil(0x200) * 0x200;
        let rdata_virt_pages = (rdata_raw_len as u32).div_ceil(0x1000) * 0x1000;
        let size_of_image = RDATA_VA + rdata_virt_pages;
        let total_len = (RDATA_RAW_PTR as usize) + rdata_raw_len;
        let mut img = vec![0u8; total_len];

        write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
        let e_lfanew = 0x80usize;
        write_u32(&mut img, DOS_LFANEW_OFFSET, e_lfanew as u32);
        write_u32(&mut img, e_lfanew, IMAGE_NT_SIGNATURE);

        let coff = e_lfanew + 4;
        write_u16(&mut img, coff, IMAGE_FILE_MACHINE_AMD64);
        write_u16(&mut img, coff + 2, 2);
        write_u16(&mut img, coff + 16, 240);
        write_u16(&mut img, coff + 18, 0x0022);

        let opt = coff + COFF_HEADER_SIZE;
        write_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
        write_u32(&mut img, opt + 16, 0x1000);
        write_u64(&mut img, opt + 24, image_base);
        write_u32(&mut img, opt + 32, 0x1000);
        write_u32(&mut img, opt + 36, 0x200);
        write_u32(&mut img, opt + 56, size_of_image);
        write_u32(&mut img, opt + 60, 0x400);
        write_u16(&mut img, opt + 68, 3);
        write_u32(&mut img, opt + 108, 16);

        if let Some(dd) = load_config_dir {
            let dd_off =
                opt + PE64_OPTIONAL_HEADER_MIN_SIZE + IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG * 8;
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

        let sec1 = sec_base + 40;
        img[sec1..sec1 + 6].copy_from_slice(b".rdata");
        write_u32(&mut img, sec1 + 8, rdata.len().max(0x200) as u32);
        write_u32(&mut img, sec1 + 12, RDATA_VA);
        write_u32(&mut img, sec1 + 16, rdata_raw_len as u32);
        write_u32(&mut img, sec1 + 20, RDATA_RAW_PTR);
        write_u32(&mut img, sec1 + 36, 0x4000_0040);

        img[(RDATA_RAW_PTR as usize)..(RDATA_RAW_PTR as usize) + rdata.len()]
            .copy_from_slice(rdata);
        img
    }

    fn populate_base_fields(buf: &mut [u8], size: u32) {
        write_u32(buf, 0, size);
        write_u32(buf, 4, 0x6543_2100);
        write_u16(buf, 8, 10);
        write_u16(buf, 10, 2);
        write_u32(buf, 12, 0x0000_0010);
        write_u32(buf, 16, 0x0000_0020);
        write_u32(buf, 20, 5000);
        write_u64(buf, 24, 0x1000);
        write_u64(buf, 32, 0x4000);
        write_u64(buf, 40, TEST_IMAGE_BASE + 0x2200);
        write_u64(buf, 48, 0x1_0000_0000);
        write_u64(buf, 56, 0x8000_0000);
        write_u64(buf, 64, 0x00FF);
    }

    fn synthetic_pe_with_dir(rdata_len: u32, dir: Option<DataDirectory>) -> Pe64Image {
        let mut data_directories = vec![DataDirectory::default(); 16];
        if let Some(dd) = dir {
            data_directories[IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG] = dd;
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
                image_base: TEST_IMAGE_BASE,
                section_alignment: 0x1000,
                file_alignment: 0x200,
                size_of_image: RDATA_VA + 0x1000,
                size_of_headers: 0x400,
                subsystem: 3,
                dll_characteristics: 0,
                number_of_rva_and_sizes: 16,
                data_directories,
            },
            sections: vec![SectionHeader {
                name: ".rdata".to_owned(),
                virtual_size: rdata_len,
                virtual_address: RDATA_VA,
                size_of_raw_data: rdata_len,
                pointer_to_raw_data: RDATA_RAW_PTR,
                characteristics: 0x4000_0040,
            }],
            imports: Vec::new(),
            delay_imports: Vec::new(),
        }
    }

    #[test]
    fn absent_or_zero_size_directory_returns_none() {
        let bytes = build_pe64_with_rdata(TEST_IMAGE_BASE, &[0u8; 0x200], None);
        let pe = Pe64Image::parse(&bytes).expect("PE parse");
        assert!(load_config_directory(&pe).is_none());
        assert!(pe.load_config_directory().is_none());
        assert_eq!(parse_load_config(&pe, &bytes).expect("absent dir"), None);

        let mapped = pe.map_image_buffer(&bytes, None).expect("map image");
        assert_eq!(
            parse_load_config_from_mapped(&mapped).expect("absent mapped dir"),
            None
        );

        let mut pe_zero_size = pe;
        pe_zero_size.optional.data_directories[IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG] = DataDirectory {
            virtual_address: RDATA_VA,
            size: 0,
        };
        assert_eq!(
            parse_load_config(&pe_zero_size, &bytes).expect("zero-size dir"),
            None
        );
    }

    #[test]
    fn parses_minimal_92_byte_struct_with_partial_optional_fields() {
        let mut rdata = vec![0u8; 0x200];
        populate_base_fields(&mut rdata, 92);
        write_u32(&mut rdata, 72, 0x0000_0004); // ProcessHeapFlags
        write_u16(&mut rdata, 76, 0x0601); // CSDVersion
        write_u16(&mut rdata, 78, 0x0800); // DependentLoadFlags
        write_u64(&mut rdata, 80, TEST_IMAGE_BASE + 0x2100); // EditList
                                                             // Offset 88..92 is only 4 bytes, so 8-byte SecurityCookie (88..96) is not covered.
        write_u32(&mut rdata, 88, 0xDEAD_BEEF);

        let dir = DataDirectory {
            virtual_address: RDATA_VA,
            size: 92,
        };
        let bytes = build_pe64_with_rdata(TEST_IMAGE_BASE, &rdata, Some(dir));
        let pe = Pe64Image::parse(&bytes).expect("PE parse");
        let parsed = parse_load_config(&pe, &bytes)
            .expect("parse 92-byte load config")
            .expect("present");

        assert_eq!(parsed.size, 92);
        assert_eq!(parsed.time_date_stamp, 0x6543_2100);
        assert_eq!(parsed.major_version, 10);
        assert_eq!(parsed.minor_version, 2);
        assert_eq!(parsed.process_affinity_mask, 0x00FF);
        assert_eq!(parsed.process_heap_flags, Some(0x0000_0004));
        assert_eq!(parsed.csd_version, Some(0x0601));
        assert_eq!(parsed.dependent_load_flags, Some(0x0800));
        assert_eq!(parsed.edit_list, Some(TEST_IMAGE_BASE + 0x2100));
        assert_eq!(parsed.security_cookie, None);
        assert_eq!(parsed.security_cookie_rva(TEST_IMAGE_BASE), None);
        assert!(!parsed.uses_security_cookie());
        assert_eq!(parsed.guard_flags, None);
        assert_eq!(parsed.guard_eh_continuation_table, None);
    }

    #[test]
    fn parses_112_byte_struct_with_security_cookie_and_se_handler() {
        let mut rdata = vec![0u8; 0x200];
        populate_base_fields(&mut rdata, 112);
        write_u32(&mut rdata, 72, 0x0002);
        write_u16(&mut rdata, 76, 0x0000);
        write_u16(&mut rdata, 78, 0x0001);
        write_u64(&mut rdata, 80, 0);
        write_u64(&mut rdata, 88, TEST_IMAGE_BASE + 0x2400);
        write_u64(&mut rdata, 96, TEST_IMAGE_BASE + 0x2500);
        write_u64(&mut rdata, 104, 12);

        let dir = DataDirectory {
            virtual_address: RDATA_VA,
            size: 112,
        };
        let bytes = build_pe64_with_rdata(TEST_IMAGE_BASE, &rdata, Some(dir));
        let pe = Pe64Image::parse(&bytes).expect("PE parse");
        let parsed = parse_load_config(&pe, &bytes)
            .expect("parse 112-byte load config")
            .expect("present");

        assert_eq!(parsed.size, 112);
        assert_eq!(parsed.security_cookie, Some(TEST_IMAGE_BASE + 0x2400));
        assert_eq!(parsed.security_cookie_rva(TEST_IMAGE_BASE), Some(0x2400));
        assert!(parsed.uses_security_cookie());
        assert_eq!(parsed.se_handler_table, Some(TEST_IMAGE_BASE + 0x2500));
        assert_eq!(parsed.se_handler_count, Some(12));
        assert_eq!(parsed.guard_cf_check_function_pointer, None);
        assert_eq!(parsed.guard_flags, None);
    }

    #[test]
    fn parses_full_modern_struct_from_raw_and_mapped_images() {
        let struct_size = 328u32;
        let mut rdata = vec![0u8; 0x200];
        populate_base_fields(&mut rdata, struct_size);
        write_u32(&mut rdata, 72, 0x0000_0008);
        write_u16(&mut rdata, 76, 0x0A00);
        write_u16(&mut rdata, 78, 0x0800);
        write_u64(&mut rdata, 80, TEST_IMAGE_BASE + 0x2100);
        write_u64(&mut rdata, 88, TEST_IMAGE_BASE + 0x2180);
        write_u64(&mut rdata, 96, 0);
        write_u64(&mut rdata, 104, 0);
        write_u64(&mut rdata, 112, TEST_IMAGE_BASE + 0x2200);
        write_u64(&mut rdata, 120, TEST_IMAGE_BASE + 0x2208);
        write_u64(&mut rdata, 128, TEST_IMAGE_BASE + 0x2210);
        write_u64(&mut rdata, 136, 42);
        let raw_guard_flags = IMAGE_GUARD_CF_INSTRUMENTED
            | IMAGE_GUARD_CF_FUNCTION_TABLE_PRESENT
            | IMAGE_GUARD_PROTECT_DELAYLOAD_IAT
            | IMAGE_GUARD_DELAYLOAD_IAT_IN_ITS_OWN_SECTION
            | IMAGE_GUARD_CF_LONGJUMP_TABLE_PRESENT
            | IMAGE_GUARD_EH_CONTINUATION_TABLE_PRESENT
            | (2u32 << IMAGE_GUARD_CF_FUNCTION_TABLE_SIZE_SHIFT);
        write_u32(&mut rdata, 144, raw_guard_flags);
        write_u16(&mut rdata, 148, 0x0001);
        write_u16(&mut rdata, 150, 0xFFFF);
        write_u32(&mut rdata, 152, 0x10);
        write_u32(&mut rdata, 156, 0x20);
        write_u64(&mut rdata, 160, TEST_IMAGE_BASE + 0x2240);
        write_u64(&mut rdata, 168, 7);
        write_u64(&mut rdata, 176, TEST_IMAGE_BASE + 0x2280);
        write_u64(&mut rdata, 184, 3);
        write_u64(&mut rdata, 192, TEST_IMAGE_BASE + 0x2300);
        write_u64(&mut rdata, 200, 0);
        write_u64(&mut rdata, 208, TEST_IMAGE_BASE + 0x2320);
        write_u64(&mut rdata, 216, TEST_IMAGE_BASE + 0x2328);
        write_u32(&mut rdata, 224, 0x40);
        write_u16(&mut rdata, 228, 3);
        write_u16(&mut rdata, 230, 0);
        write_u64(&mut rdata, 232, TEST_IMAGE_BASE + 0x2340);
        write_u32(&mut rdata, 240, 0x80);
        write_u32(&mut rdata, 244, 0);
        write_u64(&mut rdata, 248, TEST_IMAGE_BASE + 0x2360);
        write_u64(&mut rdata, 256, TEST_IMAGE_BASE + 0x2380);
        write_u64(&mut rdata, 264, TEST_IMAGE_BASE + 0x23A0);
        write_u64(&mut rdata, 272, 9);
        write_u64(&mut rdata, 280, TEST_IMAGE_BASE + 0x23C0);
        write_u64(&mut rdata, 288, TEST_IMAGE_BASE + 0x23C8);
        write_u64(&mut rdata, 296, TEST_IMAGE_BASE + 0x23D0);
        write_u64(&mut rdata, 304, TEST_IMAGE_BASE + 0x23D8);
        write_u64(&mut rdata, 312, TEST_IMAGE_BASE + 0x23E0);
        write_u64(&mut rdata, 320, TEST_IMAGE_BASE + 0x23E8);
        // Place default MSVC cookie sentinel at RVA 0x2180 to verify constant.
        write_u64(&mut rdata, 0x180, DEFAULT_SECURITY_COOKIE_64);

        let dir = DataDirectory {
            virtual_address: RDATA_VA,
            size: struct_size,
        };
        let bytes = build_pe64_with_rdata(TEST_IMAGE_BASE, &rdata, Some(dir));
        let pe = Pe64Image::parse(&bytes).expect("PE parse");
        let parsed = parse_load_config(&pe, &bytes)
            .expect("parse full load config")
            .expect("present");

        let mapped = pe.map_image_buffer(&bytes, None).expect("map image");
        let parsed_mapped = parse_load_config_from_mapped(&mapped)
            .expect("parse full mapped load config")
            .expect("present");
        assert_eq!(parsed, parsed_mapped);

        assert_eq!(parsed.size, 328);
        assert_eq!(parsed.security_cookie, Some(TEST_IMAGE_BASE + 0x2180));
        assert_eq!(parsed.security_cookie_rva(TEST_IMAGE_BASE), Some(0x2180));
        assert!(parsed.uses_security_cookie());
        assert_eq!(
            parsed.guard_cf_check_function_pointer,
            Some(TEST_IMAGE_BASE + 0x2200)
        );
        assert_eq!(
            parsed.guard_cf_dispatch_function_pointer,
            Some(TEST_IMAGE_BASE + 0x2208)
        );
        assert_eq!(
            parsed.guard_cf_function_table,
            Some(TEST_IMAGE_BASE + 0x2210)
        );
        assert_eq!(parsed.guard_cf_function_count, Some(42));
        assert_eq!(parsed.guard_flags, Some(raw_guard_flags));
        assert_eq!(
            parsed.code_integrity,
            Some(CodeIntegrityInfo {
                flags: 0x0001,
                catalog: 0xFFFF,
                catalog_offset: 0x10,
                reserved: 0x20,
            })
        );
        assert_eq!(
            parsed.guard_long_jump_target_table,
            Some(TEST_IMAGE_BASE + 0x2280)
        );
        assert_eq!(parsed.guard_long_jump_target_count, Some(3));
        assert_eq!(
            parsed.guard_eh_continuation_table,
            Some(TEST_IMAGE_BASE + 0x23A0)
        );
        assert_eq!(parsed.guard_eh_continuation_count, Some(9));
        assert_eq!(parsed.uma_function_pointers, Some(TEST_IMAGE_BASE + 0x23E8));

        let flags = parsed.parsed_guard_flags().expect("guard flags");
        assert!(flags.cf_instrumented());
        assert!(flags.cf_function_table_present());
        assert!(!flags.security_cookie_unused());
        assert!(flags.protect_delayload_iat());
        assert!(flags.delayload_iat_in_its_own_section());
        assert!(flags.cf_longjump_table_present());
        assert!(flags.eh_continuation_table_present());
        assert_eq!(flags.cf_function_table_stride(), 6);
    }

    #[test]
    fn security_cookie_rva_handles_valid_zero_and_underflow() {
        let mut cfg = LoadConfig64 {
            size: 148,
            time_date_stamp: 0,
            major_version: 0,
            minor_version: 0,
            global_flags_clear: 0,
            global_flags_set: 0,
            critical_section_default_timeout: 0,
            decommit_free_block_threshold: 0,
            decommit_total_free_threshold: 0,
            lock_prefix_table: 0,
            maximum_allocation_size: 0,
            virtual_memory_threshold: 0,
            process_affinity_mask: 0,
            process_heap_flags: Some(0),
            csd_version: Some(0),
            dependent_load_flags: Some(0),
            edit_list: Some(0),
            security_cookie: Some(TEST_IMAGE_BASE + 0x3450),
            se_handler_table: Some(0),
            se_handler_count: Some(0),
            guard_cf_check_function_pointer: Some(0),
            guard_cf_dispatch_function_pointer: Some(0),
            guard_cf_function_table: Some(0),
            guard_cf_function_count: Some(0),
            guard_flags: Some(0),
            code_integrity: None,
            guard_address_taken_iat_entry_table: None,
            guard_address_taken_iat_entry_count: None,
            guard_long_jump_target_table: None,
            guard_long_jump_target_count: None,
            dynamic_value_reloc_table: None,
            chpe_metadata_pointer: None,
            guard_rf_failure_routine: None,
            guard_rf_failure_routine_function_pointer: None,
            dynamic_value_reloc_table_offset: None,
            dynamic_value_reloc_table_section: None,
            reserved2: None,
            guard_rf_verify_stack_pointer_function_pointer: None,
            hot_patch_table_offset: None,
            reserved3: None,
            enclave_configuration_pointer: None,
            volatile_metadata_pointer: None,
            guard_eh_continuation_table: None,
            guard_eh_continuation_count: None,
            guard_xfg_check_function_pointer: None,
            guard_xfg_dispatch_function_pointer: None,
            guard_xfg_table_dispatch_function_pointer: None,
            cast_guard_os_determined_failure_mode: None,
            guard_memcpy_function_pointer: None,
            uma_function_pointers: None,
        };

        assert_eq!(cfg.security_cookie_rva(TEST_IMAGE_BASE), Some(0x3450));
        // Underflow when caller passes an image_base higher than the cookie VA.
        assert_eq!(cfg.security_cookie_rva(TEST_IMAGE_BASE + 0x5000), None);
        assert!(cfg.uses_security_cookie());

        cfg.guard_flags = Some(IMAGE_GUARD_SECURITY_COOKIE_UNUSED);
        assert!(!cfg.uses_security_cookie());

        cfg.security_cookie = Some(0);
        assert_eq!(cfg.security_cookie_rva(TEST_IMAGE_BASE), None);
        assert_eq!(cfg.security_cookie_rva(0), None);
        assert!(!cfg.uses_security_cookie());

        cfg.security_cookie = None;
        assert_eq!(cfg.security_cookie_rva(TEST_IMAGE_BASE), None);
    }

    #[test]
    fn rejects_size_below_minimum_72_bytes() {
        let mut rdata = vec![0u8; 0x200];
        populate_base_fields(&mut rdata, 64);

        let dir = DataDirectory {
            virtual_address: RDATA_VA,
            size: 112,
        };
        let bytes = build_pe64_with_rdata(TEST_IMAGE_BASE, &rdata, Some(dir));
        let pe = Pe64Image::parse(&bytes).expect("PE parse");
        let err = parse_load_config(&pe, &bytes).expect_err("must reject Size < 72");
        assert!(err.to_string().contains("72"), "err: {err}");

        // Also reject when DataDirectory.size itself is smaller than 72.
        let pe_small_dir = synthetic_pe_with_dir(
            0x200,
            Some(DataDirectory {
                virtual_address: RDATA_VA,
                size: 64,
            }),
        );
        assert!(parse_load_config(&pe_small_dir, &bytes).is_err());
    }

    #[test]
    fn rejects_truncated_directory_and_truncated_struct() {
        let mut rdata = vec![0u8; 0x200];
        populate_base_fields(&mut rdata, 256);

        // Case 1: Size field (256) exceeds dir.size (112).
        let dir_smaller = DataDirectory {
            virtual_address: RDATA_VA,
            size: 112,
        };
        let bytes = build_pe64_with_rdata(TEST_IMAGE_BASE, &rdata, Some(dir_smaller));
        let pe = Pe64Image::parse(&bytes).expect("PE parse");
        assert!(parse_load_config(&pe, &bytes).is_err());

        // Case 2: dir.size (256) exceeds remaining section/file bytes (100 bytes).
        let mut short_bytes = vec![0u8; (RDATA_RAW_PTR as usize) + 100];
        populate_base_fields(&mut short_bytes[RDATA_RAW_PTR as usize..], 100);
        let pe_short = synthetic_pe_with_dir(
            100,
            Some(DataDirectory {
                virtual_address: RDATA_VA,
                size: 256,
            }),
        );
        assert!(parse_load_config(&pe_short, &short_bytes).is_err());

        // Case 3: Mapped image truncated mid-directory.
        let dir_full = DataDirectory {
            virtual_address: RDATA_VA,
            size: 256,
        };
        let valid_bytes = build_pe64_with_rdata(TEST_IMAGE_BASE, &rdata, Some(dir_full));
        let valid_pe = Pe64Image::parse(&valid_bytes).expect("PE parse");
        let mapped = valid_pe.map_image_buffer(&valid_bytes, None).expect("map");
        let truncated_mapped = &mapped[..(RDATA_VA as usize) + 128];
        assert!(parse_load_config_from_mapped(truncated_mapped).is_err());
    }

    #[test]
    fn rejects_out_of_bounds_rva_and_excessive_size_cap() {
        let mut rdata = vec![0u8; 0x200];
        populate_base_fields(&mut rdata, 112);

        let base_bytes = build_pe64_with_rdata(TEST_IMAGE_BASE, &rdata, None);
        let pe_oob = synthetic_pe_with_dir(
            0x200,
            Some(DataDirectory {
                virtual_address: 0x9900_0000,
                size: 112,
            }),
        );
        assert!(parse_load_config(&pe_oob, &base_bytes).is_err());

        // Mapped image with out-of-bounds RVA in DataDirectory[10].
        let dir_oob = DataDirectory {
            virtual_address: 0x0010_0000,
            size: 112,
        };
        let oob_bytes = build_pe64_with_rdata(TEST_IMAGE_BASE, &rdata, Some(dir_oob));
        let pe_oob_mapped = Pe64Image::parse(&oob_bytes).expect("PE parse");
        let mapped_oob = pe_oob_mapped
            .map_image_buffer(&oob_bytes, None)
            .expect("map image");
        assert!(parse_load_config_from_mapped(&mapped_oob).is_err());

        // Excessive Size exceeding MAX_LOAD_CONFIG64_SIZE even if dir.size is large.
        let mut giant_rdata = vec![0u8; 0x2000];
        populate_base_fields(&mut giant_rdata, (MAX_LOAD_CONFIG64_SIZE as u32) + 8);
        let dir_giant = DataDirectory {
            virtual_address: RDATA_VA,
            size: (MAX_LOAD_CONFIG64_SIZE as u32) + 8,
        };
        let giant_bytes = build_pe64_with_rdata(TEST_IMAGE_BASE, &giant_rdata, Some(dir_giant));
        let pe_giant = Pe64Image::parse(&giant_bytes).expect("PE parse");
        assert!(parse_load_config(&pe_giant, &giant_bytes).is_err());
    }
}
