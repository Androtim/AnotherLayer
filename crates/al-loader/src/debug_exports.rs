//! From-scratch PE32+ (PE64) Debug Directory (`DataDirectory[6]`, `IMAGE_DEBUG_DIRECTORY`)
//! and Export Directory & Forwarder (`DataDirectory[0]`, `IMAGE_EXPORT_DIRECTORY`) parsers.
//!
//! Written strictly from the public Microsoft PE/COFF specification using safe Rust `std` only
//! (`unsafe`-free, bounds-checked, cycle-guarded, and panic-free on malformed inputs).
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#debug-directory-image-only
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#the-edata-section-image-only

use crate::apiset::{canonical_module_name, is_api_set_name, normalize_dll_name};
use crate::{rva_raw_remaining, DataDirectory, Pe64Image, IMAGE_DIRECTORY_ENTRY_EXPORT};
use al_core::{AlError, ErrorKind};
use std::collections::BTreeSet;
use std::fmt;

/// PE Optional Header Data Directory index for Debug info (`IMAGE_DIRECTORY_ENTRY_DEBUG`).
pub const IMAGE_DIRECTORY_ENTRY_DEBUG: usize = 6;

/// Byte size of a single `IMAGE_DEBUG_DIRECTORY` record.
pub const IMAGE_DEBUG_DIRECTORY_SIZE: usize = 28;

/// Safety cap on the number of `IMAGE_DEBUG_DIRECTORY` entries parsed from one image.
pub const MAX_DEBUG_DIRECTORY_ENTRIES: usize = 128;

/// Four-byte signature identifying a CodeView PDB 7.0 (`RSDS`) record.
pub const CODEVIEW_RSDS_SIGNATURE: [u8; 4] = *b"RSDS";

/// Fixed byte header size of a CodeView `RSDS` payload (`"RSDS"` + 16-byte GUID + `u32` age).
pub const CODEVIEW_RSDS_HEADER_SIZE: usize = 24;

/// Safety cap on a NUL-terminated UTF-8 PDB filename inside a CodeView `RSDS` record.
pub const MAX_PDB_PATH_BYTES: usize = 4096;

// Standard Microsoft `IMAGE_DEBUG_TYPE_*` constants.
pub const IMAGE_DEBUG_TYPE_UNKNOWN: u32 = 0;
pub const IMAGE_DEBUG_TYPE_COFF: u32 = 1;
pub const IMAGE_DEBUG_TYPE_CODEVIEW: u32 = 2;
pub const IMAGE_DEBUG_TYPE_FPO: u32 = 3;
pub const IMAGE_DEBUG_TYPE_MISC: u32 = 4;
pub const IMAGE_DEBUG_TYPE_EXCEPTION: u32 = 5;
pub const IMAGE_DEBUG_TYPE_FIXUP: u32 = 6;
pub const IMAGE_DEBUG_TYPE_OMAP_TO_SRC: u32 = 7;
pub const IMAGE_DEBUG_TYPE_OMAP_FROM_SRC: u32 = 8;
pub const IMAGE_DEBUG_TYPE_BORLAND: u32 = 9;
pub const IMAGE_DEBUG_TYPE_CLSID: u32 = 11;
pub const IMAGE_DEBUG_TYPE_VC_FEATURE: u32 = 12;
pub const IMAGE_DEBUG_TYPE_POGO: u32 = 13;
pub const IMAGE_DEBUG_TYPE_ILTCG: u32 = 14;
pub const IMAGE_DEBUG_TYPE_MPX: u32 = 15;
pub const IMAGE_DEBUG_TYPE_REPRO: u32 = 16;
pub const IMAGE_DEBUG_TYPE_EMBEDDED_PDB: u32 = 17;
pub const IMAGE_DEBUG_TYPE_PDBCHECKSUM: u32 = 19;
pub const IMAGE_DEBUG_TYPE_EX_DLLCHARACTERISTICS: u32 = 20;

// Extended DLL characteristics bitflags for `IMAGE_DEBUG_TYPE_EX_DLLCHARACTERISTICS` (20).
pub const IMAGE_DLLCHARACTERISTICS_EX_CET_COMPAT: u32 = 0x0001;
pub const IMAGE_DLLCHARACTERISTICS_EX_CET_COMPAT_STRICT_MODE: u32 = 0x0002;
pub const IMAGE_DLLCHARACTERISTICS_EX_CET_SET_CONTEXT_IP_VALIDATION_RELAXED_MODE: u32 = 0x0004;
pub const IMAGE_DLLCHARACTERISTICS_EX_CET_DYNAMIC_APIS_ALLOW_IN_PROC: u32 = 0x0008;
pub const IMAGE_DLLCHARACTERISTICS_EX_CET_DYNAMIC_APIS_ALLOW_IN_PROC_ONLY: u32 = 0x0010;
pub const IMAGE_DLLCHARACTERISTICS_EX_FORWARD_CFI_COMPAT: u32 = 0x0040;
pub const IMAGE_DLLCHARACTERISTICS_EX_HOTPATCH_COMPATIBLE: u32 = 0x0080;

/// Byte size of the `IMAGE_EXPORT_DIRECTORY` header.
pub const IMAGE_EXPORT_DIRECTORY_SIZE: usize = 40;

/// Safety cap on `NumberOfFunctions` and `NumberOfNames` in an export directory.
pub const MAX_EXPORT_ENTRIES: usize = 65_536;

/// Maximum forwarder hops allowed by [`resolve_export_chain`].
pub const MAX_EXPORT_FORWARD_DEPTH: usize = 16;

/// Safety cap on exported symbol, DLL, and forwarder string lengths.
pub const MAX_EXPORT_NAME_BYTES: usize = 4096;

/// Safety cap on total decoded export DLL, symbol, and forwarder string bytes in one directory.
pub const MAX_TOTAL_EXPORT_NAME_BYTES: usize = 16 * 1024 * 1024;

/// Recognized PE Debug Directory entry types (`IMAGE_DEBUG_DIRECTORY.Type`).
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#debug-type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DebugType {
    /// `IMAGE_DEBUG_TYPE_CODEVIEW` (2): Visual C++ / LLVM CodeView debug information (`RSDS`).
    CodeView,
    /// `IMAGE_DEBUG_TYPE_FPO` (3): Frame pointer omission records.
    Fpo,
    /// `IMAGE_DEBUG_TYPE_MISC` (4): Legacy miscellaneous `.dbg` image filename.
    Misc,
    /// `IMAGE_DEBUG_TYPE_REPRO` (16): PE determinism / reproducibility marker.
    Repro,
    /// `IMAGE_DEBUG_TYPE_EX_DLLCHARACTERISTICS` (20): Extended loader characteristics (`u32`).
    ExDllCharacteristics,
    /// Any other `IMAGE_DEBUG_TYPE_*` numeric value (e.g. `VC_FEATURE = 12`, `POGO = 13`).
    Unknown(u32),
}

impl DebugType {
    /// Converts a raw `IMAGE_DEBUG_DIRECTORY.Type` `u32` into [`DebugType`].
    #[must_use]
    pub const fn from_raw(raw: u32) -> Self {
        match raw {
            IMAGE_DEBUG_TYPE_CODEVIEW => Self::CodeView,
            IMAGE_DEBUG_TYPE_FPO => Self::Fpo,
            IMAGE_DEBUG_TYPE_MISC => Self::Misc,
            IMAGE_DEBUG_TYPE_REPRO => Self::Repro,
            IMAGE_DEBUG_TYPE_EX_DLLCHARACTERISTICS => Self::ExDllCharacteristics,
            other => Self::Unknown(other),
        }
    }

    /// Returns the raw PE `IMAGE_DEBUG_TYPE_*` integer code.
    #[must_use]
    pub const fn raw(self) -> u32 {
        match self {
            Self::CodeView => IMAGE_DEBUG_TYPE_CODEVIEW,
            Self::Fpo => IMAGE_DEBUG_TYPE_FPO,
            Self::Misc => IMAGE_DEBUG_TYPE_MISC,
            Self::Repro => IMAGE_DEBUG_TYPE_REPRO,
            Self::ExDllCharacteristics => IMAGE_DEBUG_TYPE_EX_DLLCHARACTERISTICS,
            Self::Unknown(other) => other,
        }
    }

    /// Returns a human-readable static label for recognized debug entry types.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::CodeView => "CODEVIEW",
            Self::Fpo => "FPO",
            Self::Misc => "MISC",
            Self::Repro => "REPRO",
            Self::ExDllCharacteristics => "EX_DLLCHARACTERISTICS",
            Self::Unknown(_) => "OTHER",
        }
    }
}

impl fmt::Display for DebugType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown(raw) => write!(f, "UNKNOWN({raw})"),
            _ => f.write_str(self.label()),
        }
    }
}

/// Decoded CodeView PDB 7.0 (`RSDS`) payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeViewRsds {
    /// Raw 16-byte Microsoft GUID bytes as stored in the PE file.
    pub guid: [u8; 16],
    /// Microsoft braced uppercase hex GUID (`{XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX}`).
    pub guid_string: String,
    /// Microsoft Symbol Server lookup key (`<32-uppercase-hex-guid><lowercase-hex-age>`).
    pub symbol_server_key: String,
    /// PDB age counter.
    pub age: u32,
    /// Raw NUL-terminated UTF-8 PDB path embedded in the binary.
    pub pdb_path: String,
    /// Privacy-safe PDB filename with any directory prefix stripped.
    pub pdb_basename: String,
}

impl CodeViewRsds {
    /// Returns the privacy-safe PDB filename with directory prefixes stripped.
    #[must_use]
    pub fn telemetry_pdb_name(&self) -> &str {
        &self.pdb_basename
    }
}

/// Parsed `IMAGE_DEBUG_DIRECTORY` entry from PE64 `DataDirectory[6]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DebugDirectoryEntry {
    pub characteristics: u32,
    pub time_date_stamp: u32,
    pub major_version: u16,
    pub minor_version: u16,
    pub debug_type: DebugType,
    pub size_of_data: u32,
    pub address_of_raw_data: u32,
    pub pointer_to_raw_data: u32,
    /// Decoded CodeView `RSDS` payload when `debug_type == DebugType::CodeView`.
    pub codeview: Option<CodeViewRsds>,
    /// Decoded 32-bit flags when `debug_type == DebugType::ExDllCharacteristics`.
    pub ex_dll_characteristics: Option<u32>,
}

/// Target symbol selector inside an export forwarder or chain lookup.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ForwardedSymbol {
    /// Forwarded by case-sensitive exported symbol name (e.g. `NTDLL.RtlAllocateHeap`).
    Name(String),
    /// Forwarded by 16-bit decimal ordinal (e.g. `NTDLL.#42`).
    Ordinal(u16),
}

impl fmt::Display for ForwardedSymbol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Name(name) => f.write_str(name),
            Self::Ordinal(ord) => write!(f, "#{ord}"),
        }
    }
}

/// Resolution target of a single export entry inside an [`ExportDirectory`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExportTarget {
    /// Export points to code/data within the current image at this RVA.
    LocalRva(u32),
    /// Export forwards to another DLL's symbol or ordinal (`TargetDll.TargetSym` or `TargetDll.#Ordinal`).
    Forwarded {
        dll: String,
        symbol: ForwardedSymbol,
    },
}

/// Single exported function or forwarder slot in a PE64 [`ExportDirectory`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportEntry {
    /// Exported ordinal (`ordinal_base + eat_index`).
    pub ordinal: u32,
    /// Primary exported name from the Export Name Pointer Table, or `None` if ordinal-only.
    pub name: Option<String>,
    /// Additional exported alias names pointing to the same EAT slot, if any.
    pub aliases: Vec<String>,
    /// Local RVA or parsed forwarder reference.
    pub target: ExportTarget,
}

impl ExportEntry {
    /// Returns `true` if `query` matches either [`Self::name`] or any entry in [`Self::aliases`].
    #[must_use]
    pub fn matches_name(&self, query: &str) -> bool {
        self.name.as_deref() == Some(query) || self.aliases.iter().any(|alias| alias == query)
    }

    /// Returns `true` if this export is forwarded to another DLL.
    #[must_use]
    pub const fn is_forwarded(&self) -> bool {
        matches!(self.target, ExportTarget::Forwarded { .. })
    }
}

/// Parsed PE64 Export Directory (`IMAGE_EXPORT_DIRECTORY`, `DataDirectory[0]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportDirectory {
    pub characteristics: u32,
    pub time_date_stamp: u32,
    pub major_version: u16,
    pub minor_version: u16,
    pub dll_name: String,
    pub ordinal_base: u32,
    pub number_of_functions: u32,
    pub number_of_names: u32,
    pub entries: Vec<ExportEntry>,
}

impl ExportDirectory {
    /// Looks up an exported entry by exact case-sensitive symbol name (including aliases).
    #[must_use]
    pub fn find_by_name(&self, name: &str) -> Option<&ExportEntry> {
        self.entries.iter().find(|entry| entry.matches_name(name))
    }

    /// Looks up an exported entry by numeric ordinal (`ordinal_base + eat_index`).
    #[must_use]
    pub fn find_by_ordinal(&self, ordinal: u32) -> Option<&ExportEntry> {
        self.entries.iter().find(|entry| entry.ordinal == ordinal)
    }

    /// Looks up an exported entry by [`ForwardedSymbol`] (`Name` or `Ordinal`).
    #[must_use]
    pub fn find_symbol(&self, symbol: &ForwardedSymbol) -> Option<&ExportEntry> {
        match symbol {
            ForwardedSymbol::Name(name) => self.find_by_name(name),
            ForwardedSymbol::Ordinal(ord) => self.find_by_ordinal(u32::from(*ord)),
        }
    }

    /// Iterates over all forwarded export entries in this directory.
    pub fn forwarded_entries(&self) -> impl Iterator<Item = &ExportEntry> {
        self.entries.iter().filter(|entry| entry.is_forwarded())
    }
}

/// Final target returned by [`resolve_export_chain`] after traversing 0..=[`MAX_EXPORT_FORWARD_DEPTH`] hops.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedExport {
    /// DLL name of the terminal [`ExportDirectory`] owning [`Self::rva`].
    pub module: String,
    /// Terminal ordinal inside `module`.
    pub ordinal: u32,
    /// Terminal primary export name inside `module`, if named.
    pub name: Option<String>,
    /// Final resolved local RVA inside `module`.
    pub rva: u32,
    /// Number of forwarder hops traversed (`0` for a direct local export).
    pub hops: usize,
    /// Ordered trace of `(module, symbol)` queries visited while resolving the chain.
    pub chain: Vec<(String, ForwardedSymbol)>,
}

#[derive(Clone, Copy)]
enum ImageBacking<'a, 'b> {
    Mapped(&'a [u8]),
    RawPe { bytes: &'a [u8], pe: &'b Pe64Image },
}

impl<'a, 'b> ImageBacking<'a, 'b> {
    fn rva_slice(
        self,
        rva: u32,
        size: u32,
        context: &'static str,
        what: &str,
    ) -> Result<&'a [u8], AlError> {
        let len = size as usize;
        match self {
            Self::Mapped(image) => {
                let start = rva as usize;
                let end = start.checked_add(len).ok_or_else(|| {
                    AlError::parse(context, format!("{what} RVA + size overflow"))
                })?;
                image.get(start..end).ok_or_else(|| {
                    AlError::parse(
                        context,
                        format!(
                            "{what} RVA 0x{rva:08x} + {size} bytes extends past mapped image bounds ({})",
                            image.len()
                        ),
                    )
                })
            }
            Self::RawPe { bytes, pe } => rva_span_in_pe(bytes, pe, rva, size, context, what),
        }
    }

    fn read_c_string_rva(
        self,
        rva: u32,
        max_len: usize,
        context: &'static str,
        what: &str,
    ) -> Result<String, AlError> {
        let tail = match self {
            Self::Mapped(image) => image.get(rva as usize..).ok_or_else(|| {
                AlError::parse(
                    context,
                    format!("{what} RVA 0x{rva:08x} out of mapped image bounds"),
                )
            })?,
            Self::RawPe { bytes, pe } => rva_tail_in_pe(bytes, pe, rva, context, what)?,
        };
        read_bounded_utf8_c_string(tail, max_len, context, what)
    }
}

fn rva_span_in_pe<'a>(
    bytes: &'a [u8],
    pe: &Pe64Image,
    rva: u32,
    size: u32,
    context: &'static str,
    what: &str,
) -> Result<&'a [u8], AlError> {
    let tail = rva_tail_in_pe(bytes, pe, rva, context, what)?;
    let len = size as usize;
    tail.get(..len).ok_or_else(|| {
        AlError::parse(
            context,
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
    context: &'static str,
    what: &str,
) -> Result<&'a [u8], AlError> {
    let (off, sec_remaining) = rva_raw_remaining(&pe.sections, rva).ok_or_else(|| {
        AlError::parse(
            context,
            format!("{what} RVA 0x{rva:08x} does not map to any PE section"),
        )
    })?;
    let file_tail = bytes.get(off..).ok_or_else(|| {
        AlError::parse(
            context,
            format!("{what} file offset 0x{off:x} past end of PE buffer"),
        )
    })?;
    let bounded_len = file_tail.len().min(sec_remaining);
    Ok(&file_tail[..bounded_len])
}

/// Returns the PE Debug [`DataDirectory`] (`DataDirectory[6]`) if present.
#[must_use]
pub fn debug_directory(pe: &Pe64Image) -> Option<DataDirectory> {
    pe.optional
        .data_directories
        .get(IMAGE_DIRECTORY_ENTRY_DEBUG)
        .copied()
        .filter(DataDirectory::is_present)
}

/// Returns the PE Export [`DataDirectory`] (`DataDirectory[0]`) if present.
#[must_use]
pub fn export_directory(pe: &Pe64Image) -> Option<DataDirectory> {
    pe.optional
        .data_directories
        .get(IMAGE_DIRECTORY_ENTRY_EXPORT)
        .copied()
        .filter(DataDirectory::is_present)
}

/// Formats a 16-byte Windows `GUID` in Microsoft braced uppercase hex:
/// `{XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX}`.
#[must_use]
pub fn format_microsoft_guid(guid: &[u8; 16]) -> String {
    let d1 = u32::from_le_bytes([guid[0], guid[1], guid[2], guid[3]]);
    let d2 = u16::from_le_bytes([guid[4], guid[5]]);
    let d3 = u16::from_le_bytes([guid[6], guid[7]]);
    format!(
        "{{{d1:08X}-{d2:04X}-{d3:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}",
        guid[8], guid[9], guid[10], guid[11], guid[12], guid[13], guid[14], guid[15]
    )
}

/// Formats a 16-byte Windows `GUID` as a compact 32-character uppercase hex string.
#[must_use]
pub fn format_guid_hex32(guid: &[u8; 16]) -> String {
    let d1 = u32::from_le_bytes([guid[0], guid[1], guid[2], guid[3]]);
    let d2 = u16::from_le_bytes([guid[4], guid[5]]);
    let d3 = u16::from_le_bytes([guid[6], guid[7]]);
    format!(
        "{d1:08X}{d2:04X}{d3:04X}{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}",
        guid[8], guid[9], guid[10], guid[11], guid[12], guid[13], guid[14], guid[15]
    )
}

/// Formats the Microsoft Symbol Server PDB signature key (`<32-uppercase-hex-guid><age-hex>`).
#[must_use]
pub fn format_symbol_server_key(guid: &[u8; 16], age: u32) -> String {
    let mut out = format_guid_hex32(guid);
    use std::fmt::Write as _;
    let _ = write!(out, "{age:x}");
    out
}

/// Strips any Windows/POSIX directory prefix and Windows drive designator from a PDB path
/// so telemetry and crash diagnostics never leak host usernames or workspace paths.
#[must_use]
pub fn strip_pdb_directory_prefix(pdb_path: &str) -> &str {
    let trimmed = pdb_path.trim_end_matches('\0');
    let tail = trimmed.rsplit(['\\', '/']).next().unwrap_or(trimmed);
    let bytes = tail.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        &tail[2..]
    } else {
        tail
    }
}

/// Parses a raw CodeView `RSDS` (`CV_INFO_PDB70`) byte payload.
pub fn parse_codeview_rsds(data: &[u8]) -> Result<CodeViewRsds, AlError> {
    if data.len() < CODEVIEW_RSDS_HEADER_SIZE {
        return Err(AlError::parse(
            "pe64::debug",
            format!(
                "CodeView RSDS payload truncated ({} bytes, need at least {CODEVIEW_RSDS_HEADER_SIZE})",
                data.len()
            ),
        ));
    }

    let sig = &data[0..4];
    if sig != CODEVIEW_RSDS_SIGNATURE {
        return Err(AlError::parse(
            "pe64::debug",
            format!(
                "invalid CodeView signature {:02x} {:02x} {:02x} {:02x} (expected RSDS)",
                sig[0], sig[1], sig[2], sig[3]
            ),
        ));
    }

    let mut guid = [0u8; 16];
    guid.copy_from_slice(&data[4..20]);
    let age = read_u32_checked(data, 20)?;

    let pdb_path = read_bounded_utf8_c_string(
        &data[CODEVIEW_RSDS_HEADER_SIZE..],
        MAX_PDB_PATH_BYTES,
        "pe64::debug",
        "CodeView RSDS PDB filename",
    )?;
    let guid_string = format_microsoft_guid(&guid);
    let symbol_server_key = format_symbol_server_key(&guid, age);
    let pdb_basename = strip_pdb_directory_prefix(&pdb_path).to_owned();

    Ok(CodeViewRsds {
        guid,
        guid_string,
        symbol_server_key,
        age,
        pdb_path,
        pdb_basename,
    })
}

/// Parses all `IMAGE_DEBUG_DIRECTORY` entries from a raw on-disk PE64 file buffer.
///
/// Returns an empty vector when `DataDirectory[6]` is absent or empty.
pub fn parse_debug_directory(
    bytes: &[u8],
    pe: &Pe64Image,
) -> Result<Vec<DebugDirectoryEntry>, AlError> {
    let Some(dir) = debug_directory(pe) else {
        return Ok(Vec::new());
    };
    parse_debug_directory_with_backing(
        ImageBacking::RawPe { bytes, pe },
        dir.virtual_address,
        dir.size,
    )
}

/// Parses all `IMAGE_DEBUG_DIRECTORY` entries from a flat mapped PE64 buffer.
///
/// Returns an empty vector when `debug_rva == 0` or `debug_size == 0`.
pub fn parse_debug_directory_from_mapped(
    image_bytes: &[u8],
    debug_rva: u32,
    debug_size: u32,
) -> Result<Vec<DebugDirectoryEntry>, AlError> {
    if debug_rva == 0 || debug_size == 0 {
        return Ok(Vec::new());
    }
    parse_debug_directory_with_backing(ImageBacking::Mapped(image_bytes), debug_rva, debug_size)
}

/// Returns the raw payload slice for a [`DebugDirectoryEntry`] inside a raw on-disk PE64 file.
pub fn read_debug_entry_data<'a>(
    bytes: &'a [u8],
    pe: &Pe64Image,
    entry: &DebugDirectoryEntry,
) -> Result<Option<&'a [u8]>, AlError> {
    read_debug_payload_slice(
        ImageBacking::RawPe { bytes, pe },
        entry.size_of_data,
        entry.address_of_raw_data,
        entry.pointer_to_raw_data,
    )
}

/// Extracts and decodes the first CodeView `RSDS` entry from a raw on-disk PE64 file, if any.
pub fn extract_codeview_rsds(
    bytes: &[u8],
    pe: &Pe64Image,
) -> Result<Option<CodeViewRsds>, AlError> {
    let entries = parse_debug_directory(bytes, pe)?;
    Ok(entries.into_iter().find_map(|entry| entry.codeview))
}

fn parse_debug_directory_with_backing(
    backing: ImageBacking<'_, '_>,
    debug_rva: u32,
    debug_size: u32,
) -> Result<Vec<DebugDirectoryEntry>, AlError> {
    let dir_size = debug_size as usize;
    if dir_size % IMAGE_DEBUG_DIRECTORY_SIZE != 0 {
        return Err(AlError::parse(
            "pe64::debug",
            format!(
                "debug directory size {dir_size} is not a multiple of {IMAGE_DEBUG_DIRECTORY_SIZE} bytes"
            ),
        ));
    }

    let count = dir_size / IMAGE_DEBUG_DIRECTORY_SIZE;
    if count > MAX_DEBUG_DIRECTORY_ENTRIES {
        return Err(AlError::parse(
            "pe64::debug",
            format!(
                "debug directory entry count {count} exceeds cap ({MAX_DEBUG_DIRECTORY_ENTRIES})"
            ),
        ));
    }

    let table = backing.rva_slice(debug_rva, debug_size, "pe64::debug", "debug directory")?;
    let mut entries = Vec::with_capacity(count);

    for idx in 0..count {
        let off = idx * IMAGE_DEBUG_DIRECTORY_SIZE;
        let characteristics = read_u32_checked(table, off)?;
        let time_date_stamp = read_u32_checked(table, off + 4)?;
        let major_version = read_u16_checked(table, off + 8)?;
        let minor_version = read_u16_checked(table, off + 10)?;
        let raw_type = read_u32_checked(table, off + 12)?;
        let size_of_data = read_u32_checked(table, off + 16)?;
        let address_of_raw_data = read_u32_checked(table, off + 20)?;
        let pointer_to_raw_data = read_u32_checked(table, off + 24)?;

        let debug_type = DebugType::from_raw(raw_type);
        let payload = read_debug_payload_slice(
            backing,
            size_of_data,
            address_of_raw_data,
            pointer_to_raw_data,
        )?;

        let codeview = if debug_type == DebugType::CodeView {
            match payload {
                Some(data) => Some(parse_codeview_rsds(data)?),
                None => match backing {
                    ImageBacking::RawPe { .. } => {
                        return Err(AlError::parse(
                            "pe64::debug",
                            "CodeView debug entry has empty payload",
                        ));
                    }
                    ImageBacking::Mapped(_) if size_of_data == 0 => {
                        return Err(AlError::parse(
                            "pe64::debug",
                            "CodeView debug entry has empty payload",
                        ));
                    }
                    ImageBacking::Mapped(_) => None,
                },
            }
        } else {
            None
        };

        let ex_dll_characteristics = if debug_type == DebugType::ExDllCharacteristics {
            match payload {
                Some(data) => {
                    if data.len() < 4 {
                        return Err(AlError::parse(
                            "pe64::debug",
                            format!(
                                "EX_DLLCHARACTERISTICS payload truncated ({} bytes, need 4)",
                                data.len()
                            ),
                        ));
                    }
                    Some(read_u32_checked(data, 0)?)
                }
                None => None,
            }
        } else {
            None
        };

        entries.push(DebugDirectoryEntry {
            characteristics,
            time_date_stamp,
            major_version,
            minor_version,
            debug_type,
            size_of_data,
            address_of_raw_data,
            pointer_to_raw_data,
            codeview,
            ex_dll_characteristics,
        });
    }

    Ok(entries)
}

fn read_debug_payload_slice<'a>(
    backing: ImageBacking<'a, '_>,
    size_of_data: u32,
    address_of_raw_data: u32,
    pointer_to_raw_data: u32,
) -> Result<Option<&'a [u8]>, AlError> {
    if size_of_data == 0 {
        return Ok(None);
    }
    let len = size_of_data as usize;
    match backing {
        ImageBacking::Mapped(image) => {
            if address_of_raw_data == 0 {
                return Ok(None);
            }
            let start = address_of_raw_data as usize;
            let end = start.checked_add(len).ok_or_else(|| {
                AlError::parse("pe64::debug", "debug payload RVA + size overflow")
            })?;
            let slice = image.get(start..end).ok_or_else(|| {
                AlError::parse(
                    "pe64::debug",
                    format!(
                        "debug payload RVA 0x{address_of_raw_data:08x} + {size_of_data} bytes extends past mapped image bounds ({})",
                        image.len()
                    ),
                )
            })?;
            Ok(Some(slice))
        }
        ImageBacking::RawPe { bytes, pe } => {
            if pointer_to_raw_data != 0 {
                let start = pointer_to_raw_data as usize;
                let end = start.checked_add(len).ok_or_else(|| {
                    AlError::parse("pe64::debug", "debug payload file offset overflow")
                })?;
                let slice = bytes.get(start..end).ok_or_else(|| {
                    AlError::parse(
                        "pe64::debug",
                        format!(
                            "debug payload offset 0x{pointer_to_raw_data:08x} + {size_of_data} bytes extends past PE file bounds ({})",
                            bytes.len()
                        ),
                    )
                })?;
                Ok(Some(slice))
            } else if address_of_raw_data != 0 {
                rva_span_in_pe(
                    bytes,
                    pe,
                    address_of_raw_data,
                    size_of_data,
                    "pe64::debug",
                    "debug payload",
                )
                .map(Some)
            } else {
                Err(AlError::parse(
                    "pe64::debug",
                    format!(
                        "debug entry declares {size_of_data} bytes with zero AddressOfRawData and PointerToRawData"
                    ),
                ))
            }
        }
    }
}

/// Returns `true` when an Export Address Table `rva` falls strictly inside
/// `[export_dir_rva, export_dir_rva + export_dir_size)`, identifying a forwarded export.
#[must_use]
pub fn is_forwarded_export_rva(rva: u32, export_dir_rva: u32, export_dir_size: u32) -> bool {
    if export_dir_rva == 0 || export_dir_size == 0 {
        return false;
    }
    let rva_u64 = u64::from(rva);
    let start = u64::from(export_dir_rva);
    let end = start + u64::from(export_dir_size);
    rva_u64 >= start && rva_u64 < end
}

/// Parses a PE forwarder string in `TargetDll.TargetSym` or `TargetDll.#Ordinal` form.
///
/// Uses the rightmost `.` separator so DLL names that contain dots (for example
/// `my.mod.dll.TargetSym`) split cleanly into `(dll, symbol)`.
pub fn parse_forwarder_string(raw: &str) -> Result<(String, ForwardedSymbol), AlError> {
    if raw.is_empty() {
        return Err(AlError::parse("pe64::exports", "empty forwarder string"));
    }
    if raw.len() > MAX_EXPORT_NAME_BYTES {
        return Err(AlError::parse(
            "pe64::exports",
            format!("forwarder string exceeds maximum length of {MAX_EXPORT_NAME_BYTES} bytes"),
        ));
    }
    let Some((dll, sym)) = raw.rsplit_once('.') else {
        return Err(AlError::parse(
            "pe64::exports",
            format!("forwarder string `{raw}` missing '.' separator"),
        ));
    };
    if dll.is_empty() || sym.is_empty() || dll.starts_with('.') || dll.ends_with('.') {
        return Err(AlError::parse(
            "pe64::exports",
            format!("forwarder string `{raw}` has invalid or empty DLL/symbol component"),
        ));
    }
    if !raw.is_ascii()
        || dll.chars().any(|c| c.is_whitespace() || c.is_control())
        || sym.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return Err(AlError::parse(
            "pe64::exports",
            format!(
                "forwarder string `{raw}` contains non-ASCII, whitespace, or control characters"
            ),
        ));
    }

    let symbol = if let Some(ord_digits) = sym.strip_prefix('#') {
        if ord_digits.is_empty() || !ord_digits.bytes().all(|b| b.is_ascii_digit()) {
            return Err(AlError::parse(
                "pe64::exports",
                format!("invalid ordinal forwarder `{raw}`"),
            ));
        }
        let ord = ord_digits.parse::<u16>().map_err(|_| {
            AlError::parse(
                "pe64::exports",
                format!("forwarder ordinal out of 16-bit range in `{raw}`"),
            )
        })?;
        ForwardedSymbol::Ordinal(ord)
    } else {
        ForwardedSymbol::Name(sym.to_owned())
    };

    Ok((dll.to_owned(), symbol))
}

/// Parses `IMAGE_EXPORT_DIRECTORY` (`DataDirectory[0]`) from raw on-disk PE64 bytes.
///
/// Returns `Ok(None)` when the image has no Export Directory.
pub fn parse_export_directory(
    bytes: &[u8],
    pe: &Pe64Image,
) -> Result<Option<ExportDirectory>, AlError> {
    let Some(dir) = export_directory(pe) else {
        return Ok(None);
    };
    parse_export_directory_with_backing(
        ImageBacking::RawPe { bytes, pe },
        dir.virtual_address,
        dir.size,
    )
    .map(Some)
}

/// Parses `IMAGE_EXPORT_DIRECTORY` from a flat mapped PE64 buffer.
///
/// Returns `Ok(None)` when `export_rva == 0` or `export_size == 0`.
pub fn parse_export_directory_from_mapped(
    image_bytes: &[u8],
    export_rva: u32,
    export_size: u32,
) -> Result<Option<ExportDirectory>, AlError> {
    if export_rva == 0 || export_size == 0 {
        return Ok(None);
    }
    parse_export_directory_with_backing(ImageBacking::Mapped(image_bytes), export_rva, export_size)
        .map(Some)
}

fn parse_export_directory_with_backing(
    backing: ImageBacking<'_, '_>,
    export_rva: u32,
    export_size: u32,
) -> Result<ExportDirectory, AlError> {
    if (export_size as usize) < IMAGE_EXPORT_DIRECTORY_SIZE {
        return Err(AlError::parse(
            "pe64::exports",
            format!(
                "export directory size {export_size} smaller than {IMAGE_EXPORT_DIRECTORY_SIZE}-byte IMAGE_EXPORT_DIRECTORY"
            ),
        ));
    }

    let dir_slice =
        backing.rva_slice(export_rva, export_size, "pe64::exports", "export directory")?;

    let characteristics = read_u32_checked(dir_slice, 0)?;
    let time_date_stamp = read_u32_checked(dir_slice, 4)?;
    let major_version = read_u16_checked(dir_slice, 8)?;
    let minor_version = read_u16_checked(dir_slice, 10)?;
    let name_rva = read_u32_checked(dir_slice, 12)?;
    let ordinal_base = read_u32_checked(dir_slice, 16)?;
    let number_of_functions = read_u32_checked(dir_slice, 20)?;
    let number_of_names = read_u32_checked(dir_slice, 24)?;
    let addr_of_functions = read_u32_checked(dir_slice, 28)?;
    let addr_of_names = read_u32_checked(dir_slice, 32)?;
    let addr_of_name_ordinals = read_u32_checked(dir_slice, 36)?;

    let func_count = number_of_functions as usize;
    if func_count > MAX_EXPORT_ENTRIES {
        return Err(AlError::parse(
            "pe64::exports",
            format!(
                "export AddressOfFunctions count {func_count} exceeds cap ({MAX_EXPORT_ENTRIES})"
            ),
        ));
    }
    let name_count = number_of_names as usize;
    if name_count > MAX_EXPORT_ENTRIES {
        return Err(AlError::parse(
            "pe64::exports",
            format!("export AddressOfNames count {name_count} exceeds cap ({MAX_EXPORT_ENTRIES})"),
        ));
    }

    let mut total_name_bytes = 0usize;
    let dll_name = if name_rva == 0 {
        String::new()
    } else {
        let name = backing.read_c_string_rva(
            name_rva,
            MAX_EXPORT_NAME_BYTES,
            "pe64::exports",
            "export DLL name",
        )?;
        charge_export_name_bytes(&mut total_name_bytes, name.len())?;
        name
    };

    let mut eat = Vec::new();
    if func_count > 0 {
        if addr_of_functions == 0 {
            return Err(AlError::parse(
                "pe64::exports",
                "AddressOfFunctions is 0 while NumberOfFunctions > 0",
            ));
        }
        let eat_bytes = u32::try_from(func_count * 4).map_err(|_| {
            AlError::parse("pe64::exports", "AddressOfFunctions byte size overflow")
        })?;
        let eat_slice = backing.rva_slice(
            addr_of_functions,
            eat_bytes,
            "pe64::exports",
            "AddressOfFunctions",
        )?;
        eat.try_reserve_exact(func_count).map_err(|_| {
            AlError::parse(
                "pe64::exports",
                format!("failed to reserve {func_count} export function entries"),
            )
        })?;
        for idx in 0..func_count {
            eat.push(read_u32_checked(eat_slice, idx * 4)?);
        }
    }

    let mut slot_names: Vec<Vec<String>> = Vec::new();
    if name_count > 0 {
        if addr_of_names == 0 || addr_of_name_ordinals == 0 {
            return Err(AlError::parse(
                "pe64::exports",
                "AddressOfNames or AddressOfNameOrdinals is 0 while NumberOfNames > 0",
            ));
        }
        let names_bytes = u32::try_from(name_count * 4)
            .map_err(|_| AlError::parse("pe64::exports", "AddressOfNames byte size overflow"))?;
        let ords_bytes = u32::try_from(name_count * 2).map_err(|_| {
            AlError::parse("pe64::exports", "AddressOfNameOrdinals byte size overflow")
        })?;

        let names_slice = backing.rva_slice(
            addr_of_names,
            names_bytes,
            "pe64::exports",
            "AddressOfNames",
        )?;
        let ords_slice = backing.rva_slice(
            addr_of_name_ordinals,
            ords_bytes,
            "pe64::exports",
            "AddressOfNameOrdinals",
        )?;

        slot_names.try_reserve_exact(func_count).map_err(|_| {
            AlError::parse(
                "pe64::exports",
                format!("failed to reserve {func_count} export name slots"),
            )
        })?;
        slot_names.resize_with(func_count, Vec::new);
        for idx in 0..name_count {
            let sym_name_rva = read_u32_checked(names_slice, idx * 4)?;
            if sym_name_rva == 0 {
                return Err(AlError::parse(
                    "pe64::exports",
                    format!("AddressOfNames[{idx}] is 0"),
                ));
            }
            let sym_name = backing.read_c_string_rva(
                sym_name_rva,
                MAX_EXPORT_NAME_BYTES,
                "pe64::exports",
                "export symbol name",
            )?;
            if sym_name.is_empty() {
                return Err(AlError::parse(
                    "pe64::exports",
                    format!("AddressOfNames[{idx}] points to an empty symbol name"),
                ));
            }
            charge_export_name_bytes(&mut total_name_bytes, sym_name.len())?;
            let eat_idx = usize::from(read_u16_checked(ords_slice, idx * 2)?);
            if eat_idx >= eat.len() {
                return Err(AlError::parse(
                    "pe64::exports",
                    format!(
                        "AddressOfNameOrdinals[{idx}] = {eat_idx} out of bounds for NumberOfFunctions ({})",
                        eat.len()
                    ),
                ));
            }
            if eat[eat_idx] == 0 {
                return Err(AlError::parse(
                    "pe64::exports",
                    format!("named export `{sym_name}` points to null EAT slot {eat_idx}"),
                ));
            }
            slot_names[eat_idx].push(sym_name);
        }
    }

    let mut entries = Vec::new();
    for (eat_idx, &func_rva) in eat.iter().enumerate() {
        if func_rva == 0 {
            continue;
        }
        let idx_u32 = u32::try_from(eat_idx)
            .map_err(|_| AlError::parse("pe64::exports", "export ordinal index overflow"))?;
        let ordinal = ordinal_base
            .checked_add(idx_u32)
            .ok_or_else(|| AlError::parse("pe64::exports", "export ordinal overflow"))?;

        let target = if is_forwarded_export_rva(func_rva, export_rva, export_size) {
            let rel = (func_rva - export_rva) as usize;
            if rel < IMAGE_EXPORT_DIRECTORY_SIZE {
                return Err(AlError::parse(
                    "pe64::exports",
                    format!(
                        "forwarder RVA 0x{func_rva:08x} points inside IMAGE_EXPORT_DIRECTORY header"
                    ),
                ));
            }
            let fwd_tail = dir_slice.get(rel..).ok_or_else(|| {
                AlError::parse("pe64::exports", "forwarder string offset out of bounds")
            })?;
            let fwd_str = read_bounded_utf8_c_string(
                fwd_tail,
                MAX_EXPORT_NAME_BYTES,
                "pe64::exports",
                "export forwarder string",
            )?;
            charge_export_name_bytes(&mut total_name_bytes, fwd_str.len())?;
            let (dll, symbol) = parse_forwarder_string(&fwd_str)?;
            ExportTarget::Forwarded { dll, symbol }
        } else {
            ExportTarget::LocalRva(func_rva)
        };

        let mut names = slot_names
            .get_mut(eat_idx)
            .map(std::mem::take)
            .unwrap_or_default();
        let primary_name = if names.is_empty() {
            None
        } else {
            Some(names.remove(0))
        };

        entries.push(ExportEntry {
            ordinal,
            name: primary_name,
            aliases: names,
            target,
        });
    }

    Ok(ExportDirectory {
        characteristics,
        time_date_stamp,
        major_version,
        minor_version,
        dll_name,
        ordinal_base,
        number_of_functions,
        number_of_names,
        entries,
    })
}

/// Resolves an exported symbol across one or more [`ExportDirectory`] modules, following
/// `TargetDll.TargetSym` and `TargetDll.#Ordinal` forwarders up to [`MAX_EXPORT_FORWARD_DEPTH`]
/// hops while rejecting cycles immediately.
pub fn resolve_export_chain<'a, F>(
    initial_dir: &'a ExportDirectory,
    symbol: &ForwardedSymbol,
    mut lookup_module: F,
) -> Result<ResolvedExport, AlError>
where
    F: FnMut(&str) -> Option<&'a ExportDirectory>,
{
    let mut current_dir = initial_dir;
    let mut current_label = if initial_dir.dll_name.is_empty() {
        "<root>".to_owned()
    } else {
        initial_dir.dll_name.clone()
    };
    let mut current_symbol = symbol.clone();
    let mut visited_slots: BTreeSet<(String, u32)> = BTreeSet::new();
    let mut chain = Vec::new();

    for hops in 0..=MAX_EXPORT_FORWARD_DEPTH {
        chain.push((current_label.clone(), current_symbol.clone()));

        let entry = current_dir.find_symbol(&current_symbol).ok_or_else(|| {
            AlError::parse(
                "pe64::exports",
                format!("export symbol `{current_symbol}` not found in `{current_label}`"),
            )
        })?;

        let slot_module_key = if current_dir.dll_name.is_empty() {
            normalize_dll_name(&current_label)
        } else {
            normalize_dll_name(&current_dir.dll_name)
        };
        if !visited_slots.insert((slot_module_key, entry.ordinal)) {
            return Err(AlError::parse(
                "pe64::exports",
                format!(
                    "export forwarder cycle detected at `{current_label}` (`{current_symbol}`, ordinal #{})",
                    entry.ordinal
                ),
            ));
        }

        match &entry.target {
            ExportTarget::LocalRva(rva) => {
                return Ok(ResolvedExport {
                    module: current_dir.dll_name.clone(),
                    ordinal: entry.ordinal,
                    name: entry.name.clone(),
                    rva: *rva,
                    hops,
                    chain,
                });
            }
            ExportTarget::Forwarded { dll, symbol: next } => {
                if hops >= MAX_EXPORT_FORWARD_DEPTH {
                    return Err(AlError::new(
                        ErrorKind::BudgetExhausted,
                        "pe64::exports",
                        format!(
                            "export forwarder chain exceeded depth cap ({MAX_EXPORT_FORWARD_DEPTH}) at `{dll}.{next}`"
                        ),
                    ));
                }

                let next_dir = lookup_module_with_fallbacks(dll, initial_dir, &mut lookup_module)
                    .ok_or_else(|| {
                    AlError::parse(
                        "pe64::exports",
                        format!("unresolved forwarder module `{dll}` for `{dll}.{next}`"),
                    )
                })?;

                current_dir = next_dir;
                current_label = if next_dir.dll_name.is_empty() {
                    dll.clone()
                } else {
                    next_dir.dll_name.clone()
                };
                current_symbol = next.clone();
            }
        }
    }

    Err(AlError::new(
        ErrorKind::BudgetExhausted,
        "pe64::exports",
        format!("export forwarder chain exceeded depth cap ({MAX_EXPORT_FORWARD_DEPTH})"),
    ))
}

fn lookup_module_with_fallbacks<'a, F>(
    dll: &str,
    initial_dir: &'a ExportDirectory,
    lookup_module: &mut F,
) -> Option<&'a ExportDirectory>
where
    F: FnMut(&str) -> Option<&'a ExportDirectory>,
{
    if let Some(dir) = lookup_module(dll) {
        return Some(dir);
    }
    let normalized = normalize_dll_name(dll);
    if normalized != dll {
        if let Some(dir) = lookup_module(&normalized) {
            return Some(dir);
        }
    }
    if is_api_set_name(dll) {
        let canonical = canonical_module_name(dll);
        if canonical != normalized {
            if let Some(dir) = lookup_module(&canonical) {
                return Some(dir);
            }
        }
    }
    if !initial_dir.dll_name.is_empty() && normalize_dll_name(&initial_dir.dll_name) == normalized {
        return Some(initial_dir);
    }
    None
}

fn charge_export_name_bytes(total_name_bytes: &mut usize, len: usize) -> Result<(), AlError> {
    let next = total_name_bytes
        .checked_add(len)
        .ok_or_else(|| AlError::parse("pe64::exports", "export string byte count overflow"))?;
    if next > MAX_TOTAL_EXPORT_NAME_BYTES {
        return Err(AlError::parse(
            "pe64::exports",
            format!("total export string bytes exceed safety cap ({MAX_TOTAL_EXPORT_NAME_BYTES})"),
        ));
    }
    *total_name_bytes = next;
    Ok(())
}

fn read_bounded_utf8_c_string(
    bytes: &[u8],
    max_len: usize,
    context: &'static str,
    what: &str,
) -> Result<String, AlError> {
    let search_cap = bytes.len().min(max_len.saturating_add(1));
    let window = &bytes[..search_cap];
    let Some(nul_pos) = window.iter().position(|&b| b == 0) else {
        let reason = if bytes.len() > max_len {
            format!("{what} exceeds maximum length of {max_len} bytes")
        } else {
            format!("unterminated {what}")
        };
        return Err(AlError::parse(context, reason));
    };
    if nul_pos > max_len {
        return Err(AlError::parse(
            context,
            format!("{what} exceeds maximum length of {max_len} bytes"),
        ));
    }
    let text = std::str::from_utf8(&window[..nul_pos])
        .map_err(|err| AlError::parse(context, format!("{what} is not valid UTF-8: {err}")))?;
    Ok(text.to_owned())
}

fn read_u16_checked(bytes: &[u8], offset: usize) -> Result<u16, AlError> {
    let end = offset
        .checked_add(2)
        .ok_or_else(|| AlError::parse("pe64::debug_exports", "u16 offset overflow"))?;
    let slice = bytes
        .get(offset..end)
        .ok_or_else(|| AlError::parse("pe64::debug_exports", "unexpected EOF reading u16"))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_checked(bytes: &[u8], offset: usize) -> Result<u32, AlError> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| AlError::parse("pe64::debug_exports", "u32 offset overflow"))?;
    let slice = bytes
        .get(offset..end)
        .ok_or_else(|| AlError::parse("pe64::debug_exports", "unexpected EOF reading u32"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{write_u16, write_u32, write_u64};
    use crate::{
        IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC,
        IMAGE_NT_SIGNATURE,
    };
    use std::collections::BTreeMap;

    const DOS_LFANEW_OFF: usize = 0x3C;
    const COFF_SIZE: usize = 20;
    const OPT_MIN_SIZE: usize = 112;
    const SEC_SIZE: usize = 40;

    fn build_rsds_blob(guid: [u8; 16], age: u32, pdb_path: &[u8], nul_terminate: bool) -> Vec<u8> {
        let mut out = Vec::with_capacity(24 + pdb_path.len() + 1);
        out.extend_from_slice(&CODEVIEW_RSDS_SIGNATURE);
        out.extend_from_slice(&guid);
        out.extend_from_slice(&age.to_le_bytes());
        out.extend_from_slice(pdb_path);
        if nul_terminate {
            out.push(0);
        }
        out
    }

    fn build_pe64_with_rdata(
        rdata: &[u8],
        export_dir: Option<DataDirectory>,
        debug_dir: Option<DataDirectory>,
    ) -> Vec<u8> {
        let rdata_raw_len = rdata.len().max(0x200).div_ceil(0x200) * 0x200;
        let rdata_va = 0x2000u32;
        let rdata_raw_ptr = 0x600u32;
        let size_of_image = rdata_va + ((rdata_raw_len as u32).div_ceil(0x1000) * 0x1000);
        let total_file_len = (rdata_raw_ptr as usize) + rdata_raw_len;
        let mut img = vec![0u8; total_file_len];

        write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
        let e_lfanew = 0x80usize;
        write_u32(&mut img, DOS_LFANEW_OFF, e_lfanew as u32);
        write_u32(&mut img, e_lfanew, IMAGE_NT_SIGNATURE);

        let coff = e_lfanew + 4;
        write_u16(&mut img, coff, IMAGE_FILE_MACHINE_AMD64);
        write_u16(&mut img, coff + 2, 2); // .text + .rdata
        write_u16(&mut img, coff + 16, 240);
        write_u16(&mut img, coff + 18, 0x2022); // DLL + executable

        let opt = coff + COFF_SIZE;
        write_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
        write_u32(&mut img, opt + 16, 0x1000);
        write_u64(&mut img, opt + 24, 0x0000_0001_8000_0000);
        write_u32(&mut img, opt + 32, 0x1000);
        write_u32(&mut img, opt + 36, 0x200);
        write_u32(&mut img, opt + 56, size_of_image);
        write_u32(&mut img, opt + 60, 0x400);
        write_u16(&mut img, opt + 68, 3);
        write_u32(&mut img, opt + 108, 16);

        let dd_base = opt + OPT_MIN_SIZE;
        if let Some(exp) = export_dir {
            write_u32(
                &mut img,
                dd_base + IMAGE_DIRECTORY_ENTRY_EXPORT * 8,
                exp.virtual_address,
            );
            write_u32(
                &mut img,
                dd_base + IMAGE_DIRECTORY_ENTRY_EXPORT * 8 + 4,
                exp.size,
            );
        }
        if let Some(dbg) = debug_dir {
            write_u32(
                &mut img,
                dd_base + IMAGE_DIRECTORY_ENTRY_DEBUG * 8,
                dbg.virtual_address,
            );
            write_u32(
                &mut img,
                dd_base + IMAGE_DIRECTORY_ENTRY_DEBUG * 8 + 4,
                dbg.size,
            );
        }

        let sec_base = opt + 240;
        img[sec_base..sec_base + 5].copy_from_slice(b".text");
        write_u32(&mut img, sec_base + 8, 0x100);
        write_u32(&mut img, sec_base + 12, 0x1000);
        write_u32(&mut img, sec_base + 16, 0x200);
        write_u32(&mut img, sec_base + 20, 0x400);
        write_u32(&mut img, sec_base + 36, 0x6000_0020);
        img[0x400] = 0xC3;

        let sec2 = sec_base + SEC_SIZE;
        img[sec2..sec2 + 6].copy_from_slice(b".rdata");
        write_u32(&mut img, sec2 + 8, rdata.len() as u32);
        write_u32(&mut img, sec2 + 12, rdata_va);
        write_u32(&mut img, sec2 + 16, rdata_raw_len as u32);
        write_u32(&mut img, sec2 + 20, rdata_raw_ptr);
        write_u32(&mut img, sec2 + 36, 0x4000_0040);

        img[(rdata_raw_ptr as usize)..(rdata_raw_ptr as usize) + rdata.len()]
            .copy_from_slice(rdata);
        img
    }

    #[derive(Default)]
    struct RdataBuilder {
        base_va: u32,
        base_file: u32,
        buf: Vec<u8>,
    }

    impl RdataBuilder {
        fn new(base_va: u32, base_file: u32) -> Self {
            Self {
                base_va,
                base_file,
                buf: Vec::new(),
            }
        }

        fn cur_va(&self) -> u32 {
            self.base_va + (self.buf.len() as u32)
        }

        fn cur_file(&self) -> u32 {
            self.base_file + (self.buf.len() as u32)
        }

        fn align4(&mut self) {
            while self.buf.len() % 4 != 0 {
                self.buf.push(0);
            }
        }

        fn push_bytes(&mut self, data: &[u8]) -> (u32, u32) {
            let va = self.cur_va();
            let file_off = self.cur_file();
            self.buf.extend_from_slice(data);
            (va, file_off)
        }

        fn push_c_str(&mut self, text: &str) -> u32 {
            let va = self.cur_va();
            self.buf.extend_from_slice(text.as_bytes());
            self.buf.push(0);
            va
        }

        fn push_zeroed(&mut self, len: usize) -> (usize, u32) {
            let off = self.buf.len();
            let va = self.cur_va();
            self.buf.resize(off + len, 0);
            (off, va)
        }
    }

    #[derive(Clone, Copy)]
    struct SpecExport<'a> {
        name: Option<&'a str>,
        target: SpecTarget<'a>,
    }

    #[derive(Clone, Copy)]
    enum SpecTarget<'a> {
        Gap,
        Rva(u32),
        Forward(&'a str),
    }

    fn build_export_pe(dll_name: &str, ordinal_base: u32, specs: &[SpecExport<'_>]) -> Vec<u8> {
        let mut b = RdataBuilder::new(0x2000, 0x600);
        let (dir_off, dir_va) = b.push_zeroed(IMAGE_EXPORT_DIRECTORY_SIZE);
        let dll_name_va = b.push_c_str(dll_name);
        b.align4();

        let (eat_off, eat_va) = b.push_zeroed(specs.len() * 4);

        let mut named_pairs: Vec<(u32, u16)> = Vec::new();
        for (idx, spec) in specs.iter().enumerate() {
            let rva = match spec.target {
                SpecTarget::Gap => 0,
                SpecTarget::Rva(addr) => addr,
                SpecTarget::Forward(fwd) => b.push_c_str(fwd),
            };
            write_u32(&mut b.buf, eat_off + idx * 4, rva);
            if let Some(name) = spec.name {
                let sym_va = b.push_c_str(name);
                named_pairs.push((sym_va, idx as u16));
            }
        }
        b.align4();

        let dir_end_va = b.cur_va();
        let (enpt_off, enpt_va) = b.push_zeroed(named_pairs.len() * 4);
        let (eot_off, eot_va) = b.push_zeroed(named_pairs.len() * 2);
        for (pos, (sym_va, eat_idx)) in named_pairs.iter().enumerate() {
            write_u32(&mut b.buf, enpt_off + pos * 4, *sym_va);
            write_u16(&mut b.buf, eot_off + pos * 2, *eat_idx);
        }
        b.align4();

        write_u32(&mut b.buf, dir_off + 12, dll_name_va);
        write_u32(&mut b.buf, dir_off + 16, ordinal_base);
        write_u32(&mut b.buf, dir_off + 20, specs.len() as u32);
        write_u32(&mut b.buf, dir_off + 24, named_pairs.len() as u32);
        write_u32(&mut b.buf, dir_off + 28, eat_va);
        write_u32(&mut b.buf, dir_off + 32, enpt_va);
        write_u32(&mut b.buf, dir_off + 36, eot_va);

        let dir_size = dir_end_va - dir_va;
        build_pe64_with_rdata(
            &b.buf,
            Some(DataDirectory {
                virtual_address: dir_va,
                size: dir_size,
            }),
            None,
        )
    }

    #[test]
    fn decodes_codeview_rsds_guid_symbol_key_and_basename() {
        // Real Microsoft GUID byte layout:
        // Data1=0x63950F81 LE, Data2=0x9AB0 LE, Data3=0x404D LE, Data4=85 C9 B5 F1 7E 1E B5 4E
        let guid = [
            0x81, 0x0F, 0x95, 0x63, 0xB0, 0x9A, 0x4D, 0x40, 0x85, 0xC9, 0xB5, 0xF1, 0x7E, 0x1E,
            0xB5, 0x4E,
        ];
        let rsds = build_rsds_blob(
            guid,
            10,
            br"C:\Users\Developer\builds\target\release\app_engine.pdb",
            true,
        );

        let parsed = parse_codeview_rsds(&rsds).expect("valid RSDS should parse");
        assert_eq!(parsed.guid, guid);
        assert_eq!(parsed.guid_string, "{63950F81-9AB0-404D-85C9-B5F17E1EB54E}");
        assert_eq!(
            parsed.symbol_server_key,
            "63950F819AB0404D85C9B5F17E1EB54Ea"
        );
        assert_eq!(parsed.age, 10);
        assert_eq!(
            parsed.pdb_path,
            r"C:\Users\Developer\builds\target\release\app_engine.pdb"
        );
        assert_eq!(parsed.pdb_basename, "app_engine.pdb");
        assert_eq!(parsed.telemetry_pdb_name(), "app_engine.pdb");

        assert_eq!(
            strip_pdb_directory_prefix("/home/ci/out/render.pdb"),
            "render.pdb"
        );
        assert_eq!(
            strip_pdb_directory_prefix("D:local_only.pdb"),
            "local_only.pdb"
        );
        assert_eq!(strip_pdb_directory_prefix("plain.pdb"), "plain.pdb");
        assert_eq!(strip_pdb_directory_prefix(r"\\server\share\dir\"), "");
    }

    #[test]
    fn rejects_invalid_and_truncated_codeview_rsds() {
        assert!(parse_codeview_rsds(&[0u8; 23]).is_err());

        let mut bad_sig = build_rsds_blob([0x11; 16], 1, b"test.pdb", true);
        bad_sig[0..4].copy_from_slice(b"NB10");
        assert!(parse_codeview_rsds(&bad_sig).is_err());

        let unterminated = build_rsds_blob([0x22; 16], 2, b"no_nul_terminator.pdb", false);
        assert!(parse_codeview_rsds(&unterminated).is_err());

        let invalid_utf8 = build_rsds_blob([0x33; 16], 1, &[0xFF, 0xFE, b'a'], true);
        assert!(parse_codeview_rsds(&invalid_utf8).is_err());
    }

    #[test]
    fn parses_debug_directory_types_from_raw_and_mapped_pe64() {
        let mut b = RdataBuilder::new(0x2000, 0x600);
        let guid = [
            0x78, 0x56, 0x34, 0x12, 0xBC, 0x9A, 0xF0, 0xDE, 0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC,
            0xDE, 0xF0,
        ];
        let rsds_bytes = build_rsds_blob(guid, 1, br"D:\build\symbols\sample.pdb", true);
        let (rsds_va, rsds_file) = b.push_bytes(&rsds_bytes);
        b.align4();

        let (ex_va, ex_file) = b.push_bytes(
            &(IMAGE_DLLCHARACTERISTICS_EX_CET_COMPAT
                | IMAGE_DLLCHARACTERISTICS_EX_FORWARD_CFI_COMPAT)
                .to_le_bytes(),
        );
        let (fpo_va, fpo_file) = b.push_bytes(&[0xAA; 16]);
        let (misc_va, misc_file) = b.push_bytes(&[0xBB; 12]);
        let (repro_va, repro_file) = b.push_bytes(&[0xCC; 36]);
        b.align4();

        let entry_specs = [
            (
                IMAGE_DEBUG_TYPE_CODEVIEW,
                rsds_bytes.len() as u32,
                rsds_va,
                rsds_file,
            ),
            (IMAGE_DEBUG_TYPE_FPO, 16, fpo_va, fpo_file),
            (IMAGE_DEBUG_TYPE_MISC, 12, misc_va, misc_file),
            (IMAGE_DEBUG_TYPE_REPRO, 36, repro_va, repro_file),
            (IMAGE_DEBUG_TYPE_EX_DLLCHARACTERISTICS, 4, ex_va, ex_file),
            (IMAGE_DEBUG_TYPE_REPRO, 0, 0, 0),
        ];

        let dir_bytes = entry_specs.len() * IMAGE_DEBUG_DIRECTORY_SIZE;
        let (dir_off, dir_va) = b.push_zeroed(dir_bytes);
        for (idx, (typ, sz, va, ptr)) in entry_specs.iter().enumerate() {
            let eoff = dir_off + idx * IMAGE_DEBUG_DIRECTORY_SIZE;
            write_u32(&mut b.buf, eoff + 4, 0x6500_0000 + idx as u32);
            write_u32(&mut b.buf, eoff + 12, *typ);
            write_u32(&mut b.buf, eoff + 16, *sz);
            write_u32(&mut b.buf, eoff + 20, *va);
            write_u32(&mut b.buf, eoff + 24, *ptr);
        }

        let pe_bytes = build_pe64_with_rdata(
            &b.buf,
            None,
            Some(DataDirectory {
                virtual_address: dir_va,
                size: dir_bytes as u32,
            }),
        );
        let pe = Pe64Image::parse(&pe_bytes).expect("PE64 should parse");
        let entries = parse_debug_directory(&pe_bytes, &pe).expect("debug directory should parse");
        assert_eq!(entries.len(), 6);
        assert_eq!(entries[0].debug_type, DebugType::CodeView);
        let cv = entries[0].codeview.as_ref().expect("CodeView decoded");
        assert_eq!(cv.guid_string, "{12345678-9ABC-DEF0-1234-56789ABCDEF0}");
        assert_eq!(cv.symbol_server_key, "123456789ABCDEF0123456789ABCDEF01");
        assert_eq!(cv.pdb_basename, "sample.pdb");

        assert_eq!(entries[1].debug_type, DebugType::Fpo);
        assert_eq!(entries[2].debug_type, DebugType::Misc);
        assert_eq!(entries[3].debug_type, DebugType::Repro);
        assert_eq!(entries[4].debug_type, DebugType::ExDllCharacteristics);
        assert_eq!(
            entries[4].ex_dll_characteristics,
            Some(
                IMAGE_DLLCHARACTERISTICS_EX_CET_COMPAT
                    | IMAGE_DLLCHARACTERISTICS_EX_FORWARD_CFI_COMPAT
            )
        );
        assert_eq!(entries[5].debug_type, DebugType::Repro);
        assert_eq!(entries[5].size_of_data, 0);

        let repro_slice = read_debug_entry_data(&pe_bytes, &pe, &entries[3])
            .expect("read payload")
            .expect("repro bytes");
        assert_eq!(repro_slice, &[0xCC; 36]);

        let extracted = extract_codeview_rsds(&pe_bytes, &pe)
            .expect("extract RSDS")
            .expect("RSDS present");
        assert_eq!(extracted.pdb_basename, "sample.pdb");

        let mapped = pe.map_image_buffer(&pe_bytes, None).expect("map PE64");
        let dbg_dd = debug_directory(&pe).expect("debug directory present");
        let mapped_entries =
            parse_debug_directory_from_mapped(&mapped, dbg_dd.virtual_address, dbg_dd.size)
                .expect("mapped debug directory should parse");
        assert_eq!(mapped_entries, entries);
    }

    #[test]
    fn rejects_debug_directory_bounds_and_cap_violations() {
        let mut b = RdataBuilder::new(0x2000, 0x600);
        let (dir_off, dir_va) = b.push_zeroed(IMAGE_DEBUG_DIRECTORY_SIZE);
        write_u32(&mut b.buf, dir_off + 12, IMAGE_DEBUG_TYPE_CODEVIEW);
        write_u32(&mut b.buf, dir_off + 16, 64);
        write_u32(&mut b.buf, dir_off + 20, 0x2200);
        write_u32(&mut b.buf, dir_off + 24, 0x0FFF_FFF0); // OOB file offset

        let pe_bytes = build_pe64_with_rdata(
            &b.buf,
            None,
            Some(DataDirectory {
                virtual_address: dir_va,
                size: IMAGE_DEBUG_DIRECTORY_SIZE as u32,
            }),
        );
        let pe = Pe64Image::parse(&pe_bytes).unwrap();
        assert!(parse_debug_directory(&pe_bytes, &pe).is_err());

        // Non-multiple of 28 bytes
        let mapped = pe.map_image_buffer(&pe_bytes, None).unwrap();
        assert!(parse_debug_directory_from_mapped(&mapped, dir_va, 20).is_err());
        // Exceeding MAX_DEBUG_DIRECTORY_ENTRIES (128)
        let too_many_bytes =
            ((MAX_DEBUG_DIRECTORY_ENTRIES + 1) * IMAGE_DEBUG_DIRECTORY_SIZE) as u32;
        assert!(parse_debug_directory_from_mapped(&mapped, dir_va, too_many_bytes).is_err());
    }

    #[test]
    fn parses_exports_by_name_ordinal_and_forwarders() {
        let pe_bytes = build_export_pe(
            "synth_core.dll",
            5,
            &[
                SpecExport {
                    name: Some("AlphaInit"),
                    target: SpecTarget::Rva(0x1000),
                },
                SpecExport {
                    name: None,
                    target: SpecTarget::Gap,
                },
                SpecExport {
                    name: None,
                    target: SpecTarget::Rva(0x1040),
                },
                SpecExport {
                    name: Some("HeapAllocFwd"),
                    target: SpecTarget::Forward("NTDLL.RtlAllocateHeap"),
                },
                SpecExport {
                    name: Some("OrdinalFwd"),
                    target: SpecTarget::Forward("KERNELBASE.#42"),
                },
                SpecExport {
                    name: Some("DottedDllFwd"),
                    target: SpecTarget::Forward("my.sub.dll.CustomSym"),
                },
            ],
        );

        let pe = Pe64Image::parse(&pe_bytes).expect("PE64 should parse");
        let dir = parse_export_directory(&pe_bytes, &pe)
            .expect("exports parse")
            .expect("export directory present");

        assert_eq!(dir.dll_name, "synth_core.dll");
        assert_eq!(dir.ordinal_base, 5);
        assert_eq!(dir.number_of_functions, 6);
        assert_eq!(dir.number_of_names, 4);
        assert_eq!(dir.entries.len(), 5); // slot 1 is a null gap

        let alpha = dir.find_by_name("AlphaInit").expect("AlphaInit present");
        assert_eq!(alpha.ordinal, 5);
        assert_eq!(alpha.target, ExportTarget::LocalRva(0x1000));

        let ord_only = dir.find_by_ordinal(7).expect("ordinal 7 present");
        assert_eq!(ord_only.name, None);
        assert_eq!(ord_only.target, ExportTarget::LocalRva(0x1040));

        let fwd_named = dir.find_by_name("HeapAllocFwd").unwrap();
        assert_eq!(
            fwd_named.target,
            ExportTarget::Forwarded {
                dll: "NTDLL".to_owned(),
                symbol: ForwardedSymbol::Name("RtlAllocateHeap".to_owned()),
            }
        );

        let fwd_ord = dir.find_by_name("OrdinalFwd").unwrap();
        assert_eq!(
            fwd_ord.target,
            ExportTarget::Forwarded {
                dll: "KERNELBASE".to_owned(),
                symbol: ForwardedSymbol::Ordinal(42),
            }
        );

        let fwd_dotted = dir.find_by_name("DottedDllFwd").unwrap();
        assert_eq!(
            fwd_dotted.target,
            ExportTarget::Forwarded {
                dll: "my.sub.dll".to_owned(),
                symbol: ForwardedSymbol::Name("CustomSym".to_owned()),
            }
        );

        assert_eq!(dir.forwarded_entries().count(), 3);

        let mapped = pe.map_image_buffer(&pe_bytes, None).unwrap();
        let dd = export_directory(&pe).unwrap();
        let mapped_dir = parse_export_directory_from_mapped(&mapped, dd.virtual_address, dd.size)
            .unwrap()
            .unwrap();
        assert_eq!(mapped_dir, dir);
    }

    #[test]
    fn resolves_multi_hop_forwarder_chain_and_rejects_cycles_and_depth_overflow() {
        let pe_a = build_export_pe(
            "mod_a.dll",
            1,
            &[
                SpecExport {
                    name: Some("Entry"),
                    target: SpecTarget::Forward("mod_b.Middle"),
                },
                SpecExport {
                    name: Some("SelfCycle"),
                    target: SpecTarget::Forward("MOD_A.SelfCycle"),
                },
                SpecExport {
                    name: Some("TwoStepCycle"),
                    target: SpecTarget::Forward("mod_b.BackToA"),
                },
            ],
        );
        let pe_b = build_export_pe(
            "mod_b.dll",
            10,
            &[
                SpecExport {
                    name: Some("Middle"),
                    target: SpecTarget::Forward("mod_c.#22"),
                },
                SpecExport {
                    name: Some("BackToA"),
                    target: SpecTarget::Forward("mod_a.TwoStepCycle"),
                },
            ],
        );
        let pe_c = build_export_pe(
            "mod_c.dll",
            20,
            &[
                SpecExport {
                    name: None,
                    target: SpecTarget::Gap,
                },
                SpecExport {
                    name: None,
                    target: SpecTarget::Gap,
                },
                SpecExport {
                    name: Some("LeafTarget"),
                    target: SpecTarget::Rva(0x1234),
                },
            ],
        );

        let dir_a = parse_export_directory(&pe_a, &Pe64Image::parse(&pe_a).unwrap())
            .unwrap()
            .unwrap();
        let dir_b = parse_export_directory(&pe_b, &Pe64Image::parse(&pe_b).unwrap())
            .unwrap()
            .unwrap();
        let dir_c = parse_export_directory(&pe_c, &Pe64Image::parse(&pe_c).unwrap())
            .unwrap()
            .unwrap();

        let mut modules: BTreeMap<String, &ExportDirectory> = BTreeMap::new();
        modules.insert("mod_a.dll".to_owned(), &dir_a);
        modules.insert("mod_b.dll".to_owned(), &dir_b);
        modules.insert("mod_c.dll".to_owned(), &dir_c);

        let resolved =
            resolve_export_chain(&dir_a, &ForwardedSymbol::Name("Entry".to_owned()), |name| {
                modules.get(&normalize_dll_name(name)).copied()
            })
            .expect("3-module forwarder chain resolves");
        assert_eq!(resolved.module, "mod_c.dll");
        assert_eq!(resolved.ordinal, 22);
        assert_eq!(resolved.name.as_deref(), Some("LeafTarget"));
        assert_eq!(resolved.rva, 0x1234);
        assert_eq!(resolved.hops, 2);
        assert_eq!(resolved.chain.len(), 3);

        let self_cycle = resolve_export_chain(
            &dir_a,
            &ForwardedSymbol::Name("SelfCycle".to_owned()),
            |name| modules.get(&normalize_dll_name(name)).copied(),
        );
        assert!(self_cycle.is_err());

        let two_step_cycle = resolve_export_chain(
            &dir_a,
            &ForwardedSymbol::Name("TwoStepCycle".to_owned()),
            |name| modules.get(&normalize_dll_name(name)).copied(),
        );
        assert!(two_step_cycle.is_err());

        // Depth cap = 16: 16 hops succeeds, 17 hops is rejected with BudgetExhausted.
        let mut chain_dirs: Vec<ExportDirectory> = Vec::new();
        for idx in 0..=17usize {
            let target = if idx == 17 {
                ExportTarget::LocalRva(0x1888)
            } else {
                ExportTarget::Forwarded {
                    dll: format!("hop{}", idx + 1),
                    symbol: ForwardedSymbol::Name("Go".to_owned()),
                }
            };
            chain_dirs.push(ExportDirectory {
                characteristics: 0,
                time_date_stamp: 0,
                major_version: 0,
                minor_version: 0,
                dll_name: format!("hop{idx}.dll"),
                ordinal_base: 1,
                number_of_functions: 1,
                number_of_names: 1,
                entries: vec![ExportEntry {
                    ordinal: 1,
                    name: Some("Go".to_owned()),
                    aliases: Vec::new(),
                    target,
                }],
            });
        }
        let mut chain_map: BTreeMap<String, &ExportDirectory> = BTreeMap::new();
        for dir in &chain_dirs {
            chain_map.insert(dir.dll_name.clone(), dir);
        }

        let ok_16_hops = resolve_export_chain(
            &chain_dirs[1],
            &ForwardedSymbol::Name("Go".to_owned()),
            |name| chain_map.get(&normalize_dll_name(name)).copied(),
        )
        .expect("exactly 16 forwarder hops should succeed");
        assert_eq!(ok_16_hops.hops, 16);
        assert_eq!(ok_16_hops.rva, 0x1888);

        let err_17_hops = resolve_export_chain(
            &chain_dirs[0],
            &ForwardedSymbol::Name("Go".to_owned()),
            |name| chain_map.get(&normalize_dll_name(name)).copied(),
        )
        .expect_err("17 forwarder hops must exceed depth cap of 16");
        assert_eq!(err_17_hops.kind(), ErrorKind::BudgetExhausted);
    }

    #[test]
    fn rejects_malformed_forwarders_and_oob_export_tables() {
        for bad in [
            "",
            "NoDot",
            ".LeadingDot",
            "TrailingDot.",
            "A.#",
            "A.#abc",
            "A.#70000",
            "A B.C",
        ] {
            assert!(
                parse_forwarder_string(bad).is_err(),
                "expected invalid forwarder `{bad}` to error"
            );
        }

        // OOB AddressOfNameOrdinals index into EAT
        let mut b = RdataBuilder::new(0x2000, 0x600);
        let (dir_off, dir_va) = b.push_zeroed(IMAGE_EXPORT_DIRECTORY_SIZE);
        let dll_va = b.push_c_str("bad.dll");
        let sym_va = b.push_c_str("BadExport");
        b.align4();
        let (eat_off, eat_va) = b.push_zeroed(4);
        write_u32(&mut b.buf, eat_off, 0x1000);
        let (enpt_off, enpt_va) = b.push_zeroed(4);
        write_u32(&mut b.buf, enpt_off, sym_va);
        let (eot_off, eot_va) = b.push_zeroed(2);
        write_u16(&mut b.buf, eot_off, 99); // out of range for NumberOfFunctions == 1
        b.align4();
        let dir_size = b.cur_va() - dir_va;

        write_u32(&mut b.buf, dir_off + 12, dll_va);
        write_u32(&mut b.buf, dir_off + 16, 1);
        write_u32(&mut b.buf, dir_off + 20, 1);
        write_u32(&mut b.buf, dir_off + 24, 1);
        write_u32(&mut b.buf, dir_off + 28, eat_va);
        write_u32(&mut b.buf, dir_off + 32, enpt_va);
        write_u32(&mut b.buf, dir_off + 36, eot_va);

        let pe_bytes = build_pe64_with_rdata(
            &b.buf,
            Some(DataDirectory {
                virtual_address: dir_va,
                size: dir_size,
            }),
            None,
        );
        let pe = Pe64Image::parse(&pe_bytes).unwrap();
        assert!(parse_export_directory(&pe_bytes, &pe).is_err());

        // Truncated / undersized export directory header
        let mapped = pe.map_image_buffer(&pe_bytes, None).unwrap();
        assert!(parse_export_directory_from_mapped(&mapped, dir_va, 20).is_err());
        assert!(parse_export_directory_from_mapped(&mapped, 0x9000, 64).is_err());

        // Exceeding MAX_EXPORT_ENTRIES cap (65_536) in NumberOfFunctions
        let mut capped = mapped.clone();
        write_u32(
            &mut capped,
            (dir_va as usize) + 20,
            (MAX_EXPORT_ENTRIES + 1) as u32,
        );
        assert!(parse_export_directory_from_mapped(&capped, dir_va, dir_size).is_err());
    }

    #[test]
    fn resolves_export_aliases_and_apiset_forwarder_and_catches_alias_cycle() {
        let mut b = RdataBuilder::new(0x2000, 0x600);
        let (dir_off, dir_va) = b.push_zeroed(IMAGE_EXPORT_DIRECTORY_SIZE);
        let dll_va = b.push_c_str("alias_host.dll");
        let sym_primary_va = b.push_c_str("PrimaryFn");
        let sym_alias_va = b.push_c_str("AliasFn");
        let sym_apiset_va = b.push_c_str("AllocViaApiSet");
        let sym_loop_a_va = b.push_c_str("AliasLoopA");
        let sym_loop_b_va = b.push_c_str("AliasLoopB");
        let fwd_apiset_va = b.push_c_str("api-ms-win-core-heap-l1-1-0.HeapAlloc");
        let fwd_loop_b_va = b.push_c_str("alias_host.AliasLoopB");
        b.align4();

        let (eat_off, eat_va) = b.push_zeroed(12);
        write_u32(&mut b.buf, eat_off, 0x1000);
        write_u32(&mut b.buf, eat_off + 4, fwd_apiset_va);
        write_u32(&mut b.buf, eat_off + 8, fwd_loop_b_va);
        b.align4();
        let dir_end_va = b.cur_va();

        let (enpt_off, enpt_va) = b.push_zeroed(20);
        write_u32(&mut b.buf, enpt_off, sym_primary_va);
        write_u32(&mut b.buf, enpt_off + 4, sym_alias_va);
        write_u32(&mut b.buf, enpt_off + 8, sym_apiset_va);
        write_u32(&mut b.buf, enpt_off + 12, sym_loop_a_va);
        write_u32(&mut b.buf, enpt_off + 16, sym_loop_b_va);
        let (eot_off, eot_va) = b.push_zeroed(10);
        write_u16(&mut b.buf, eot_off, 0);
        write_u16(&mut b.buf, eot_off + 2, 0); // AliasFn -> slot 0
        write_u16(&mut b.buf, eot_off + 4, 1);
        write_u16(&mut b.buf, eot_off + 6, 2); // AliasLoopA -> slot 2
        write_u16(&mut b.buf, eot_off + 8, 2); // AliasLoopB -> slot 2

        write_u32(&mut b.buf, dir_off + 12, dll_va);
        write_u32(&mut b.buf, dir_off + 16, 1);
        write_u32(&mut b.buf, dir_off + 20, 3);
        write_u32(&mut b.buf, dir_off + 24, 5);
        write_u32(&mut b.buf, dir_off + 28, eat_va);
        write_u32(&mut b.buf, dir_off + 32, enpt_va);
        write_u32(&mut b.buf, dir_off + 36, eot_va);

        let pe_bytes = build_pe64_with_rdata(
            &b.buf,
            Some(DataDirectory {
                virtual_address: dir_va,
                size: dir_end_va - dir_va,
            }),
            None,
        );
        let pe = Pe64Image::parse(&pe_bytes).unwrap();
        let dir = parse_export_directory(&pe_bytes, &pe).unwrap().unwrap();
        let slot0 = dir.find_by_name("AliasFn").expect("alias lookup works");
        assert_eq!(slot0.ordinal, 1);
        assert_eq!(slot0.name.as_deref(), Some("PrimaryFn"));
        assert_eq!(slot0.aliases, vec!["AliasFn".to_owned()]);

        let k32_pe = build_export_pe(
            "kernel32.dll",
            1,
            &[SpecExport {
                name: Some("HeapAlloc"),
                target: SpecTarget::Rva(0x1550),
            }],
        );
        let k32_dir = parse_export_directory(&k32_pe, &Pe64Image::parse(&k32_pe).unwrap())
            .unwrap()
            .unwrap();

        let resolved = resolve_export_chain(
            &dir,
            &ForwardedSymbol::Name("AllocViaApiSet".to_owned()),
            |dll| (dll == "kernel32.dll").then_some(&k32_dir),
        )
        .expect("API-Set forwarder should resolve through canonical kernel32.dll");
        assert_eq!(resolved.module, "kernel32.dll");
        assert_eq!(resolved.rva, 0x1550);
        assert_eq!(resolved.hops, 1);

        let alias_cycle = resolve_export_chain(
            &dir,
            &ForwardedSymbol::Name("AliasLoopA".to_owned()),
            |_| None,
        );
        assert!(
            alias_cycle.is_err(),
            "forwarding to another alias on the same EAT slot must be rejected as a cycle"
        );
    }

    #[test]
    fn parses_real_wgpu_native_dll_if_present() {
        let candidates = [
            r"D:\Temp\engines\wgpu-native\lib\wgpu_native.dll",
            "/mnt/d/Temp/engines/wgpu-native/lib/wgpu_native.dll",
        ];
        let Some(dll_bytes) = candidates.iter().find_map(|p| std::fs::read(p).ok()) else {
            return;
        };

        let pe = Pe64Image::parse(&dll_bytes).expect("wgpu_native.dll PE64 parses");
        let debug_entries =
            parse_debug_directory(&dll_bytes, &pe).expect("wgpu_native.dll debug directory parses");
        assert!(
            !debug_entries.is_empty(),
            "wgpu_native.dll should have debug entries"
        );
        let rsds = extract_codeview_rsds(&dll_bytes, &pe)
            .expect("CodeView RSDS parses")
            .expect("wgpu_native.dll includes CodeView RSDS");
        assert_eq!(rsds.pdb_basename, "wgpu_native.pdb");
        assert_eq!(rsds.guid_string.len(), 38);
        assert!(rsds.symbol_server_key.len() > 32);

        let exports = parse_export_directory(&dll_bytes, &pe)
            .expect("wgpu_native.dll export directory parses")
            .expect("wgpu_native.dll has exports");
        assert_eq!(exports.dll_name, "wgpu_native.dll");
        assert!(!exports.entries.is_empty());
        assert!(exports.find_by_name("wgpuAdapterAddRef").is_some());

        let mapped = pe
            .map_image_buffer(&dll_bytes, None)
            .expect("map wgpu_native.dll");
        let dbg_dd = debug_directory(&pe).unwrap();
        assert_eq!(
            parse_debug_directory_from_mapped(&mapped, dbg_dd.virtual_address, dbg_dd.size)
                .unwrap(),
            debug_entries
        );
        let exp_dd = export_directory(&pe).unwrap();
        assert_eq!(
            parse_export_directory_from_mapped(&mapped, exp_dd.virtual_address, exp_dd.size)
                .unwrap()
                .unwrap(),
            exports
        );
    }
}
