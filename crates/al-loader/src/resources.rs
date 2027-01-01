//! From-scratch PE32+ (PE64) `.rsrc` Resource Directory (`DataDirectory[2]`),
//! `VS_VERSIONINFO` / `VS_FIXEDFILEINFO`, and `RT_MANIFEST` parser.
//!
//! Written strictly from the public Microsoft PE/COFF and Win32 Resource
//! specifications using safe Rust `std` only (`unsafe`-free, bounds-checked,
//! cycle-guarded, and panic-free on malformed inputs).
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#the-rsrc-section
// Spec: https://learn.microsoft.com/en-us/windows/win32/menurc/vs-versioninfo
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/verrsrc/ns-verrsrc-vs_fixedfileinfo

use crate::{rva_raw_remaining, DataDirectory, Pe64Image};
use al_core::AlError;
use std::collections::BTreeSet;
use std::fmt;

/// PE Optional Header Data Directory index for `.rsrc` (`IMAGE_DIRECTORY_ENTRY_RESOURCE`).
pub const IMAGE_DIRECTORY_ENTRY_RESOURCE: usize = 2;

/// High bit set on `NameOffsetOrId` when the entry key is a UTF-16LE string offset.
pub const IMAGE_RESOURCE_NAME_IS_STRING: u32 = 0x8000_0000;

/// High bit set on `OffsetToDataOrDirectory` when the entry points to a child directory.
pub const IMAGE_RESOURCE_DATA_IS_DIRECTORY: u32 = 0x8000_0000;

const RESOURCE_OFFSET_MASK: u32 = 0x7FFF_FFFF;
const RESOURCE_DIRECTORY_SIZE: usize = 16;
const RESOURCE_DIRECTORY_ENTRY_SIZE: usize = 8;
const RESOURCE_DATA_ENTRY_SIZE: usize = 16;

/// Maximum permitted directory nesting depth in `.rsrc` traversal.
pub const MAX_RESOURCE_TREE_DEPTH: usize = 4;

/// Maximum total resource directory entries inspected or listed per traversal.
pub const MAX_RESOURCE_ENTRIES: usize = 4096;

/// Maximum UTF-16 code units permitted in a single `IMAGE_RESOURCE_DIR_STRING_U`.
pub const MAX_RESOURCE_STRING_UNITS: usize = 4096;

/// Maximum cumulative UTF-16 code units decoded across all directory names in one traversal.
pub const MAX_RESOURCE_TOTAL_STRING_UNITS: usize = 262_144;

/// Maximum UTF-8 manifest payload size accepted by [`extract_manifest_utf8`] (4 MiB).
pub const MAX_MANIFEST_BYTES: usize = 4 * 1024 * 1024;

/// Maximum XML element nesting depth accepted by [`parse_manifest_info`].
pub const MAX_MANIFEST_XML_DEPTH: usize = 64;

/// Maximum XML tags processed by [`parse_manifest_info`].
pub const MAX_MANIFEST_XML_TAGS: usize = 4096;

// Standard Win32 resource type IDs (`RT_*`).
pub const RT_CURSOR: u32 = 1;
pub const RT_BITMAP: u32 = 2;
pub const RT_ICON: u32 = 3;
pub const RT_MENU: u32 = 4;
pub const RT_DIALOG: u32 = 5;
pub const RT_STRING: u32 = 6;
pub const RT_FONTDIR: u32 = 7;
pub const RT_FONT: u32 = 8;
pub const RT_ACCELERATOR: u32 = 9;
pub const RT_RCDATA: u32 = 10;
pub const RT_MESSAGETABLE: u32 = 11;
pub const RT_GROUP_CURSOR: u32 = 12;
pub const RT_GROUP_ICON: u32 = 14;
pub const RT_VERSION: u32 = 16;
pub const RT_DLGINCLUDE: u32 = 17;
pub const RT_PLUGPLAY: u32 = 19;
pub const RT_VXD: u32 = 20;
pub const RT_ANICURSOR: u32 = 21;
pub const RT_ANIICON: u32 = 22;
pub const RT_HTML: u32 = 23;
pub const RT_MANIFEST: u32 = 24;

/// Standard Windows neutral language identifier (`LANG_NEUTRAL` / `SUBLANG_NEUTRAL`).
pub const LANG_NEUTRAL: u16 = 0x0000;

/// Standard English (United States) language identifier (`0x0409`).
pub const LANG_EN_US: u16 = 0x0409;

/// Standard Windows manifest IDs under `RT_MANIFEST`.
pub const CREATEPROCESS_MANIFEST_RESOURCE_ID: u32 = 1;
pub const ISOLATIONAWARE_MANIFEST_RESOURCE_ID: u32 = 2;
pub const ISOLATIONAWARE_NOSTATICIMPORT_MANIFEST_RESOURCE_ID: u32 = 3;

/// Expected `dwSignature` magic inside `VS_FIXEDFILEINFO` (`0xFEEF04BD`).
pub const VS_FFI_SIGNATURE: u32 = 0xFEEF_04BD;

/// Fixed byte length of `VS_FIXEDFILEINFO` (13 `DWORD` fields = 52 bytes).
pub const VS_FIXEDFILEINFO_SIZE: usize = 52;

// Standard `VS_FIXEDFILEINFO.dwFileFlags` bits.
pub const VS_FF_DEBUG: u32 = 0x0000_0001;
pub const VS_FF_PRERELEASE: u32 = 0x0000_0002;
pub const VS_FF_PATCHED: u32 = 0x0000_0004;
pub const VS_FF_PRIVATEBUILD: u32 = 0x0000_0008;
pub const VS_FF_INFOINFERRED: u32 = 0x0000_0010;
pub const VS_FF_SPECIALBUILD: u32 = 0x0000_0020;

// Common `VS_FIXEDFILEINFO.dwFileOS` values.
pub const VOS_UNKNOWN: u32 = 0x0000_0000;
pub const VOS_DOS: u32 = 0x0001_0000;
pub const VOS_NT: u32 = 0x0004_0000;
pub const VOS__WINDOWS32: u32 = 0x0000_0004;
pub const VOS_NT_WINDOWS32: u32 = 0x0004_0004;

// Common `VS_FIXEDFILEINFO.dwFileType` values.
pub const VFT_UNKNOWN: u32 = 0x0000_0000;
pub const VFT_APP: u32 = 0x0000_0001;
pub const VFT_DLL: u32 = 0x0000_0002;
pub const VFT_DRV: u32 = 0x0000_0003;
pub const VFT_FONT: u32 = 0x0000_0004;
pub const VFT_VXD: u32 = 0x0000_0005;
pub const VFT_STATIC_LIB: u32 = 0x0000_0007;

/// Resource directory entry key: either an integer ID or a UTF-16LE name string.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ResourceId {
    Id(u32),
    Name(String),
}

impl ResourceId {
    /// Returns `true` if `self` matches `other` using Win32 resource matching rules
    /// (exact equality for integer IDs, case-insensitive comparison for string names).
    #[must_use]
    pub fn matches(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Id(a), Self::Id(b)) => a == b,
            (Self::Name(a), Self::Name(b)) => a.to_uppercase() == b.to_uppercase(),
            _ => false,
        }
    }

    fn canonical_key(&self) -> ResourceId {
        match self {
            Self::Id(id) => Self::Id(*id),
            Self::Name(name) => Self::Name(name.to_uppercase()),
        }
    }
}

impl fmt::Display for ResourceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Id(id) => write!(f, "#{id}"),
            Self::Name(name) => f.write_str(name),
        }
    }
}

impl From<u32> for ResourceId {
    fn from(id: u32) -> Self {
        Self::Id(id)
    }
}

impl From<String> for ResourceId {
    fn from(name: String) -> Self {
        Self::Name(name)
    }
}

impl From<&str> for ResourceId {
    fn from(name: &str) -> Self {
        Self::Name(name.to_owned())
    }
}

impl From<&ResourceId> for ResourceId {
    fn from(id: &ResourceId) -> Self {
        id.clone()
    }
}

/// Resolved leaf `IMAGE_RESOURCE_DATA_ENTRY` paired with its matched language ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceDataEntry {
    /// RVA of the raw resource payload relative to the PE image base.
    pub data_rva: u32,
    /// Size of the raw resource payload in bytes.
    pub size: u32,
    /// Code page used to decode code-point strings in the resource data.
    pub code_page: u32,
    /// Matched 16-bit Win32 language identifier (`LANGID`).
    pub language: u16,
}

/// Complete 3-level `.rsrc` tree entry yielded by [`list_resources`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceEntry {
    /// Level-1 resource type (e.g. `RT_VERSION`, `RT_MANIFEST`, or named type).
    pub res_type: ResourceId,
    /// Level-2 resource name or integer identifier.
    pub res_name: ResourceId,
    /// Resolved leaf data entry and language ID.
    pub data: ResourceDataEntry,
}

/// Parsed `VS_FIXEDFILEINFO` block from an `RT_VERSION` (`16`) resource slice.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/verrsrc/ns-verrsrc-vs_fixedfileinfo
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VsFixedFileInfo {
    pub signature: u32,
    pub struc_version: u32,
    pub file_version_ms: u32,
    pub file_version_ls: u32,
    pub product_version_ms: u32,
    pub product_version_ls: u32,
    pub file_flags_mask: u32,
    pub file_flags: u32,
    pub file_os: u32,
    pub file_type: u32,
    pub file_subtype: u32,
    pub file_date_ms: u32,
    pub file_date_ls: u32,
}

impl VsFixedFileInfo {
    /// Unpacks the 4-part binary file version `(major, minor, build, revision)`.
    #[must_use]
    pub const fn file_version(&self) -> (u16, u16, u16, u16) {
        unpack_version_u32_pair(self.file_version_ms, self.file_version_ls)
    }

    /// Unpacks the 4-part product version `(major, minor, build, revision)`.
    #[must_use]
    pub const fn product_version(&self) -> (u16, u16, u16, u16) {
        unpack_version_u32_pair(self.product_version_ms, self.product_version_ls)
    }

    /// Formats [`Self::file_version`] as `"major.minor.build.revision"`.
    #[must_use]
    pub fn file_version_string(&self) -> String {
        let (a, b, c, d) = self.file_version();
        format!("{a}.{b}.{c}.{d}")
    }

    /// Formats [`Self::product_version`] as `"major.minor.build.revision"`.
    #[must_use]
    pub fn product_version_string(&self) -> String {
        let (a, b, c, d) = self.product_version();
        format!("{a}.{b}.{c}.{d}")
    }

    /// Returns active file flags masked by `file_flags_mask`.
    #[must_use]
    pub const fn effective_file_flags(&self) -> u32 {
        self.file_flags & self.file_flags_mask
    }
}

const fn unpack_version_u32_pair(ms: u32, ls: u32) -> (u16, u16, u16, u16) {
    (
        (ms >> 16) as u16,
        (ms & 0xFFFF) as u16,
        (ls >> 16) as u16,
        (ls & 0xFFFF) as u16,
    )
}

#[derive(Clone, Copy)]
enum ImageBacking<'a> {
    /// Flat mapped PE64 buffer (or raw `.rsrc` buffer when `rsrc_rva == 0`).
    Mapped(&'a [u8]),
    /// Raw on-disk PE64 file bytes backed by parsed section headers.
    RawPe { bytes: &'a [u8], pe: &'a Pe64Image },
}

impl<'a> ImageBacking<'a> {
    fn rsrc_slice(self, rsrc_rva: u32, rsrc_size: u32) -> Result<Option<&'a [u8]>, AlError> {
        if rsrc_size == 0 {
            return Ok(None);
        }
        let size = rsrc_size as usize;
        match self {
            Self::Mapped(image) => {
                let start = rsrc_rva as usize;
                let end = start.checked_add(size).ok_or_else(|| {
                    AlError::parse("pe64::resources", "resource directory span overflow")
                })?;
                let slice = image.get(start..end).ok_or_else(|| {
                    AlError::parse(
                        "pe64::resources",
                        format!(
                            "resource directory span 0x{rsrc_rva:08x}..0x{end:x} exceeds image bounds ({})",
                            image.len()
                        ),
                    )
                })?;
                Ok(Some(slice))
            }
            Self::RawPe { bytes, pe } => {
                rva_span_in_pe(bytes, pe, rsrc_rva, rsrc_size, "directory").map(Some)
            }
        }
    }

    fn data_slice(self, data_rva: u32, size: u32) -> Result<&'a [u8], AlError> {
        let len = size as usize;
        match self {
            Self::Mapped(image) => {
                let start = data_rva as usize;
                let end = start.checked_add(len).ok_or_else(|| {
                    AlError::parse("pe64::resources", "resource data RVA + size overflow")
                })?;
                image.get(start..end).ok_or_else(|| {
                    AlError::parse(
                        "pe64::resources",
                        format!(
                            "resource data RVA 0x{data_rva:08x} + {size} bytes extends past image bounds ({})",
                            image.len()
                        ),
                    )
                })
            }
            Self::RawPe { bytes, pe } => rva_span_in_pe(bytes, pe, data_rva, size, "data payload"),
        }
    }
}

fn rva_span_in_pe<'a>(
    bytes: &'a [u8],
    pe: &Pe64Image,
    rva: u32,
    size: u32,
    what: &str,
) -> Result<&'a [u8], AlError> {
    let (off, remaining) = rva_raw_remaining(&pe.sections, rva).ok_or_else(|| {
        AlError::parse(
            "pe64::resources",
            format!("resource {what} RVA 0x{rva:08x} does not map to any PE section"),
        )
    })?;
    let len = size as usize;
    if len > remaining {
        return Err(AlError::parse(
            "pe64::resources",
            format!(
                "resource {what} size {size} exceeds containing section raw bounds ({remaining} bytes)"
            ),
        ));
    }
    let end = off.checked_add(len).ok_or_else(|| {
        AlError::parse(
            "pe64::resources",
            format!("resource {what} offset overflow"),
        )
    })?;
    bytes.get(off..end).ok_or_else(|| {
        AlError::parse(
            "pe64::resources",
            format!("resource {what} extends past end of PE file buffer"),
        )
    })
}

/// Returns the `.rsrc` [`DataDirectory`] from a parsed [`Pe64Image`], if present.
#[must_use]
pub fn resource_directory(pe: &Pe64Image) -> Option<DataDirectory> {
    pe.optional
        .data_directories
        .get(IMAGE_DIRECTORY_ENTRY_RESOURCE)
        .copied()
        .filter(DataDirectory::is_present)
}

/// Finds a resource in a flat mapped PE64 buffer (where RVAs index directly into `image_bytes`).
///
/// When `lang_id == 0`, applies Windows neutral fallback: selects `0x0409` (en-US) if present,
/// otherwise the first available language entry. Returns `Ok(None)` if `.rsrc` is absent or the
/// requested `(res_type, res_name, lang_id)` triple does not exist.
pub fn find_resource(
    image_bytes: &[u8],
    rsrc_rva: u32,
    rsrc_size: u32,
    res_type: impl Into<ResourceId>,
    res_name: impl Into<ResourceId>,
    lang_id: u16,
) -> Result<Option<ResourceDataEntry>, AlError> {
    let res_type = res_type.into();
    let res_name = res_name.into();
    find_resource_with_backing(
        ImageBacking::Mapped(image_bytes),
        rsrc_rva,
        rsrc_size,
        &res_type,
        &res_name,
        lang_id,
    )
}

/// Finds a resource in raw on-disk PE64 bytes using section headers from [`Pe64Image`].
pub fn find_resource_in_pe(
    bytes: &[u8],
    pe: &Pe64Image,
    res_type: impl Into<ResourceId>,
    res_name: impl Into<ResourceId>,
    lang_id: u16,
) -> Result<Option<ResourceDataEntry>, AlError> {
    let Some(dir) = resource_directory(pe) else {
        return Ok(None);
    };
    let res_type = res_type.into();
    let res_name = res_name.into();
    find_resource_with_backing(
        ImageBacking::RawPe { bytes, pe },
        dir.virtual_address,
        dir.size,
        &res_type,
        &res_name,
        lang_id,
    )
}

/// Lists all top-level resource types in a flat mapped PE64 `.rsrc` directory.
pub fn list_resource_types(
    image_bytes: &[u8],
    rsrc_rva: u32,
    rsrc_size: u32,
) -> Result<Vec<ResourceId>, AlError> {
    list_resource_types_with_backing(ImageBacking::Mapped(image_bytes), rsrc_rva, rsrc_size)
}

/// Lists all top-level resource types from raw on-disk PE64 bytes.
pub fn list_resource_types_in_pe(bytes: &[u8], pe: &Pe64Image) -> Result<Vec<ResourceId>, AlError> {
    let Some(dir) = resource_directory(pe) else {
        return Ok(Vec::new());
    };
    list_resource_types_with_backing(
        ImageBacking::RawPe { bytes, pe },
        dir.virtual_address,
        dir.size,
    )
}

/// Walks the 3-level `.rsrc` directory (`Type -> Name -> Language`) in a flat mapped PE64 buffer,
/// returning all leaf resource entries up to [`MAX_RESOURCE_ENTRIES`].
pub fn list_resources(
    image_bytes: &[u8],
    rsrc_rva: u32,
    rsrc_size: u32,
) -> Result<Vec<ResourceEntry>, AlError> {
    list_resources_with_backing(ImageBacking::Mapped(image_bytes), rsrc_rva, rsrc_size)
}

/// Walks the 3-level `.rsrc` directory from raw on-disk PE64 bytes.
pub fn list_resources_in_pe(bytes: &[u8], pe: &Pe64Image) -> Result<Vec<ResourceEntry>, AlError> {
    let Some(dir) = resource_directory(pe) else {
        return Ok(Vec::new());
    };
    list_resources_with_backing(
        ImageBacking::RawPe { bytes, pe },
        dir.virtual_address,
        dir.size,
    )
}

/// Lists all leaf resource entries matching `res_type` in a flat mapped PE64 buffer.
pub fn list_resources_of_type(
    image_bytes: &[u8],
    rsrc_rva: u32,
    rsrc_size: u32,
    res_type: impl Into<ResourceId>,
) -> Result<Vec<ResourceEntry>, AlError> {
    let res_type = res_type.into();
    list_resources_of_type_with_backing(
        ImageBacking::Mapped(image_bytes),
        rsrc_rva,
        rsrc_size,
        &res_type,
    )
}

/// Lists all leaf resource entries matching `res_type` from raw on-disk PE64 bytes.
pub fn list_resources_of_type_in_pe(
    bytes: &[u8],
    pe: &Pe64Image,
    res_type: impl Into<ResourceId>,
) -> Result<Vec<ResourceEntry>, AlError> {
    let Some(dir) = resource_directory(pe) else {
        return Ok(Vec::new());
    };
    let res_type = res_type.into();
    list_resources_of_type_with_backing(
        ImageBacking::RawPe { bytes, pe },
        dir.virtual_address,
        dir.size,
        &res_type,
    )
}

/// Finds a resource and returns its resolved metadata and raw payload slice from a mapped PE64 buffer.
pub fn find_resource_data(
    image_bytes: &[u8],
    rsrc_rva: u32,
    rsrc_size: u32,
    res_type: impl Into<ResourceId>,
    res_name: impl Into<ResourceId>,
    lang_id: u16,
) -> Result<Option<(ResourceDataEntry, &[u8])>, AlError> {
    let Some(entry) = find_resource(
        image_bytes,
        rsrc_rva,
        rsrc_size,
        res_type,
        res_name,
        lang_id,
    )?
    else {
        return Ok(None);
    };
    let data = read_resource_data(image_bytes, &entry)?;
    Ok(Some((entry, data)))
}

/// Finds a resource and returns its resolved metadata and raw payload slice from raw on-disk PE64 bytes.
pub fn find_resource_data_in_pe<'a>(
    bytes: &'a [u8],
    pe: &Pe64Image,
    res_type: impl Into<ResourceId>,
    res_name: impl Into<ResourceId>,
    lang_id: u16,
) -> Result<Option<(ResourceDataEntry, &'a [u8])>, AlError> {
    let Some(entry) = find_resource_in_pe(bytes, pe, res_type, res_name, lang_id)? else {
        return Ok(None);
    };
    let data = read_resource_data_in_pe(bytes, pe, &entry)?;
    Ok(Some((entry, data)))
}

/// Returns the raw resource payload slice from a mapped PE64 buffer for `entry`.
pub fn read_resource_data<'a>(
    image_bytes: &'a [u8],
    entry: &ResourceDataEntry,
) -> Result<&'a [u8], AlError> {
    ImageBacking::Mapped(image_bytes).data_slice(entry.data_rva, entry.size)
}

/// Returns the raw resource payload slice from raw on-disk PE64 bytes for `entry`.
pub fn read_resource_data_in_pe<'a>(
    bytes: &'a [u8],
    pe: &Pe64Image,
    entry: &ResourceDataEntry,
) -> Result<&'a [u8], AlError> {
    rva_span_in_pe(bytes, pe, entry.data_rva, entry.size, "data payload")
}

/// Parses `VS_FIXEDFILEINFO` from an `RT_VERSION` (`16`) `VS_VERSIONINFO` resource slice.
pub fn parse_vs_fixed_file_info(data: &[u8]) -> Result<VsFixedFileInfo, AlError> {
    if data.len() < 6 {
        return Err(AlError::parse(
            "pe64::resources",
            "VS_VERSIONINFO buffer smaller than 6-byte header",
        ));
    }

    let w_length = read_u16_checked(data, 0)? as usize;
    let w_value_length = read_u16_checked(data, 2)? as usize;
    let w_type = read_u16_checked(data, 4)?;

    if w_length < 6 || w_length > data.len() {
        return Err(AlError::parse(
            "pe64::resources",
            format!(
                "VS_VERSIONINFO wLength ({w_length}) invalid for {}-byte slice",
                data.len()
            ),
        ));
    }
    if w_type > 1 {
        return Err(AlError::parse(
            "pe64::resources",
            format!("VS_VERSIONINFO wType ({w_type}) must be 0 or 1"),
        ));
    }

    let version_slice = &data[..w_length];
    let (key, key_end_off) = read_utf16_nul_bounded(version_slice, 6, 64)?;
    if key != "VS_VERSION_INFO" {
        return Err(AlError::parse(
            "pe64::resources",
            format!("expected VS_VERSIONINFO key \"VS_VERSION_INFO\", got \"{key}\""),
        ));
    }

    // Spec: VS_VERSIONINFO Value sits on the next 32-bit boundary after szKey.
    let value_off = (key_end_off + 3) & !3;
    if w_value_length < VS_FIXEDFILEINFO_SIZE {
        return Err(AlError::parse(
            "pe64::resources",
            format!(
                "VS_VERSIONINFO wValueLength ({w_value_length}) smaller than {VS_FIXEDFILEINFO_SIZE}-byte VS_FIXEDFILEINFO"
            ),
        ));
    }
    let value_end = value_off
        .checked_add(w_value_length)
        .ok_or_else(|| AlError::parse("pe64::resources", "VS_VERSIONINFO value offset overflow"))?;
    if value_end > w_length {
        return Err(AlError::parse(
            "pe64::resources",
            "VS_FIXEDFILEINFO extends past VS_VERSIONINFO wLength",
        ));
    }

    let signature = read_u32_checked(version_slice, value_off)?;
    if signature != VS_FFI_SIGNATURE {
        return Err(AlError::parse(
            "pe64::resources",
            format!(
                "invalid VS_FIXEDFILEINFO signature 0x{signature:08x} (expected 0x{VS_FFI_SIGNATURE:08x})"
            ),
        ));
    }

    Ok(VsFixedFileInfo {
        signature,
        struc_version: read_u32_checked(version_slice, value_off + 4)?,
        file_version_ms: read_u32_checked(version_slice, value_off + 8)?,
        file_version_ls: read_u32_checked(version_slice, value_off + 12)?,
        product_version_ms: read_u32_checked(version_slice, value_off + 16)?,
        product_version_ls: read_u32_checked(version_slice, value_off + 20)?,
        file_flags_mask: read_u32_checked(version_slice, value_off + 24)?,
        file_flags: read_u32_checked(version_slice, value_off + 28)?,
        file_os: read_u32_checked(version_slice, value_off + 32)?,
        file_type: read_u32_checked(version_slice, value_off + 36)?,
        file_subtype: read_u32_checked(version_slice, value_off + 40)?,
        file_date_ms: read_u32_checked(version_slice, value_off + 44)?,
        file_date_ls: read_u32_checked(version_slice, value_off + 48)?,
    })
}

/// Extracts and validates an embedded UTF-8 XML manifest (`RT_MANIFEST`, `24`) from a
/// mapped PE64 buffer, checking standard manifest IDs (`1`, `2`, `3`) before falling back
/// to the first available `RT_MANIFEST` entry. Strips an optional leading UTF-8 BOM.
pub fn extract_manifest_utf8(
    image_bytes: &[u8],
    rsrc_rva: u32,
    rsrc_size: u32,
) -> Result<Option<String>, AlError> {
    extract_manifest_utf8_with_backing(ImageBacking::Mapped(image_bytes), rsrc_rva, rsrc_size)
}

/// Parsed Windows DPI-awareness mode declared inside an `RT_MANIFEST` XML payload.
// Spec: https://learn.microsoft.com/en-us/windows/win32/hidpi/setting-the-default-dpi-awareness-for-a-process
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DpiAwareness {
    #[default]
    Unknown,
    Unaware,
    System,
    PerMonitor,
    PerMonitorV2,
}

impl DpiAwareness {
    /// Returns a stable human-readable label for this DPI awareness mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unknown => "Unknown",
            Self::Unaware => "Unaware",
            Self::System => "System",
            Self::PerMonitor => "PerMonitor",
            Self::PerMonitorV2 => "PerMonitorV2",
        }
    }
}

impl fmt::Display for DpiAwareness {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Summary metadata extracted from a Windows `RT_MANIFEST` (`24`) XML document.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ApplicationManifestInfo {
    /// Effective DPI-awareness mode, honoring `<dpiAwareness>` precedence over `<dpiAware>`.
    pub dpi_awareness: DpiAwareness,
    /// Raw trimmed inner text of `<dpiAwareness>` (Win10 1607+), if present.
    pub dpi_awareness_raw: Option<String>,
    /// Raw trimmed inner text of legacy `<dpiAware>` (Vista+), if present.
    pub dpi_aware_raw: Option<String>,
    /// Parsed `<longPathAware>` boolean flag, if present and recognized (`true` / `false`).
    pub long_path_aware: Option<bool>,
    /// `true` if a root `<assembly>` element was observed.
    pub has_assembly_root: bool,
}

/// Parses DPI-awareness and `longPathAware` settings from an `RT_MANIFEST` UTF-8 XML string
/// using a bounded, zero-recursion, comment-stripping scanner.
pub fn parse_manifest_info(xml: &str) -> Result<ApplicationManifestInfo, AlError> {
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
    let mut i = 0usize;
    let mut depth = 0usize;
    let mut tag_count = 0usize;
    let mut has_assembly_root = false;

    let mut active_tag: Option<(ActiveManifestTag, usize)> = None;
    let mut dpi_awareness_raw: Option<String> = None;
    let mut dpi_aware_raw: Option<String> = None;
    let mut long_path_aware_raw: Option<String> = None;

    while i < bytes.len() {
        let Some(rel_lt) = bytes[i..].iter().position(|&b| b == b'<') else {
            break;
        };
        let lt = i + rel_lt;
        let rest = &bytes[lt..];

        // Count every XML construct (comments, CDATA, PIs, declarations, and tags)
        // against the tag cap to prevent construct-flooding DoS.
        tag_count = tag_count.saturating_add(1);
        if tag_count > MAX_MANIFEST_XML_TAGS {
            return Err(AlError::parse(
                "pe64::manifest",
                format!("manifest XML tag count exceeds safety cap ({MAX_MANIFEST_XML_TAGS})"),
            ));
        }

        // XML comment: <!-- ... -->
        if rest.starts_with(b"<!--") {
            let body_start = lt + 4;
            let Some(rel_end) = bytes[body_start..].windows(3).position(|w| w == b"-->") else {
                return Err(AlError::parse(
                    "pe64::manifest",
                    "unterminated XML comment in RT_MANIFEST",
                ));
            };
            i = body_start + rel_end + 3;
            continue;
        }

        // CDATA section: <![CDATA[ ... ]]>
        if rest.starts_with(b"<![CDATA[") {
            let body_start = lt + 9;
            let Some(rel_end) = bytes[body_start..].windows(3).position(|w| w == b"]]>") else {
                return Err(AlError::parse(
                    "pe64::manifest",
                    "unterminated CDATA section in RT_MANIFEST",
                ));
            };
            i = body_start + rel_end + 3;
            continue;
        }

        // Processing instruction (<?xml ... ?>) or doctype/declaration (<!...>)
        if rest.starts_with(b"<?") {
            let body_start = lt + 2;
            let Some(rel_end) = bytes[body_start..].windows(2).position(|w| w == b"?>") else {
                return Err(AlError::parse(
                    "pe64::manifest",
                    "unterminated XML processing instruction in RT_MANIFEST",
                ));
            };
            i = body_start + rel_end + 2;
            continue;
        }

        if rest.starts_with(b"<!") {
            let gt = find_tag_close(bytes, lt + 2)?;
            i = gt + 1;
            continue;
        }

        // Normal start or end tag
        let gt = find_tag_close(bytes, lt + 1)?;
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
            let local = xml_local_name(raw_name);
            if local.is_empty() {
                return Err(AlError::parse(
                    "pe64::manifest",
                    "empty closing XML tag name in RT_MANIFEST",
                ));
            }
            if let Some((tag_kind, text_start)) = active_tag.take() {
                if tag_kind.matches_local_name(local) {
                    let inner = strip_xml_comments_and_cdata(&clean[text_start..lt])?;
                    let trimmed = inner.trim().to_owned();
                    match tag_kind {
                        ActiveManifestTag::DpiAwareness => {
                            if dpi_awareness_raw.is_none() && !trimmed.is_empty() {
                                dpi_awareness_raw = Some(trimmed);
                            }
                        }
                        ActiveManifestTag::DpiAware => {
                            if dpi_aware_raw.is_none() && !trimmed.is_empty() {
                                dpi_aware_raw = Some(trimmed);
                            }
                        }
                        ActiveManifestTag::LongPathAware => {
                            if long_path_aware_raw.is_none() && !trimmed.is_empty() {
                                long_path_aware_raw = Some(trimmed);
                            }
                        }
                    }
                }
            }
            if depth == 0 {
                return Err(AlError::parse(
                    "pe64::manifest",
                    format!("unexpected closing XML tag </{local}> at depth 0"),
                ));
            }
            depth = depth.saturating_sub(1);
        } else {
            let self_closing = inside.ends_with('/');
            let body = if self_closing {
                inside[..inside.len() - 1].trim_end()
            } else {
                inside
            };
            let raw_name = body
                .split(|c: char| c.is_ascii_whitespace() || c == '/')
                .next()
                .unwrap_or("");
            let local = xml_local_name(raw_name);
            if local.is_empty() {
                return Err(AlError::parse(
                    "pe64::manifest",
                    "empty opening XML tag name in RT_MANIFEST",
                ));
            }
            if local.eq_ignore_ascii_case("assembly") {
                has_assembly_root = true;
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
                if let Some(kind) = ActiveManifestTag::from_local_name(local) {
                    active_tag = Some((kind, gt + 1));
                }
            }
        }

        i = gt + 1;
    }

    if depth != 0 {
        return Err(AlError::parse(
            "pe64::manifest",
            format!("unclosed XML element(s) in RT_MANIFEST (remaining depth {depth})"),
        ));
    }

    let dpi_awareness =
        resolve_dpi_awareness(dpi_awareness_raw.as_deref(), dpi_aware_raw.as_deref());
    let long_path_aware = long_path_aware_raw.as_deref().and_then(parse_manifest_bool);

    Ok(ApplicationManifestInfo {
        dpi_awareness,
        dpi_awareness_raw,
        dpi_aware_raw,
        long_path_aware,
        has_assembly_root,
    })
}

/// Extracts `RT_MANIFEST` (`24`) from a flat mapped PE64 buffer and parses its
/// [`ApplicationManifestInfo`].
pub fn extract_manifest_info(
    image_bytes: &[u8],
    rsrc_rva: u32,
    rsrc_size: u32,
) -> Result<Option<ApplicationManifestInfo>, AlError> {
    let Some(xml) = extract_manifest_utf8(image_bytes, rsrc_rva, rsrc_size)? else {
        return Ok(None);
    };
    parse_manifest_info(&xml).map(Some)
}

/// Extracts `RT_MANIFEST` (`24`) from raw on-disk PE64 bytes and parses its
/// [`ApplicationManifestInfo`].
pub fn extract_manifest_info_in_pe(
    bytes: &[u8],
    pe: &Pe64Image,
) -> Result<Option<ApplicationManifestInfo>, AlError> {
    let Some(xml) = extract_manifest_utf8_in_pe(bytes, pe)? else {
        return Ok(None);
    };
    parse_manifest_info(&xml).map(Some)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveManifestTag {
    DpiAwareness,
    DpiAware,
    LongPathAware,
}

impl ActiveManifestTag {
    fn from_local_name(local: &str) -> Option<Self> {
        if local.eq_ignore_ascii_case("dpiAwareness") {
            Some(Self::DpiAwareness)
        } else if local.eq_ignore_ascii_case("dpiAware") {
            Some(Self::DpiAware)
        } else if local.eq_ignore_ascii_case("longPathAware") {
            Some(Self::LongPathAware)
        } else {
            None
        }
    }

    fn matches_local_name(self, local: &str) -> bool {
        Self::from_local_name(local) == Some(self)
    }
}

fn xml_local_name(raw_name: &str) -> &str {
    raw_name
        .rsplit_once(':')
        .map_or(raw_name, |(_, local)| local)
}

fn find_tag_close(bytes: &[u8], start: usize) -> Result<usize, AlError> {
    let mut i = start;
    let mut quote: Option<u8> = None;
    while i < bytes.len() {
        let b = bytes[i];
        match quote {
            Some(q) if b == q => quote = None,
            Some(_) => {}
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

fn strip_xml_comments_and_cdata(slice: &str) -> Result<String, AlError> {
    let bytes = slice.as_bytes();
    let mut out = String::with_capacity(slice.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"<!--") {
            let body_start = i + 4;
            let Some(rel_end) = bytes[body_start..].windows(3).position(|w| w == b"-->") else {
                return Err(AlError::parse(
                    "pe64::manifest",
                    "unterminated XML comment inside element text",
                ));
            };
            i = body_start + rel_end + 3;
        } else if bytes[i..].starts_with(b"<![CDATA[") {
            let body_start = i + 9;
            let Some(rel_end) = bytes[body_start..].windows(3).position(|w| w == b"]]>") else {
                return Err(AlError::parse(
                    "pe64::manifest",
                    "unterminated CDATA section inside element text",
                ));
            };
            out.push_str(&slice[body_start..body_start + rel_end]);
            i = body_start + rel_end + 3;
        } else {
            let next_lt = bytes[i..].iter().position(|&b| b == b'<');
            let end = next_lt.map_or(bytes.len(), |off| i + off);
            if end == i {
                out.push('<');
                i += 1;
            } else {
                out.push_str(&slice[i..end]);
                i = end;
            }
        }
    }
    Ok(out)
}

fn resolve_dpi_awareness(
    dpi_awareness_raw: Option<&str>,
    dpi_aware_raw: Option<&str>,
) -> DpiAwareness {
    // Per Windows docs, <dpiAwareness> (Win10 1607+) takes precedence over legacy <dpiAware>.
    if let Some(raw) = dpi_awareness_raw {
        for token in raw.split(',') {
            let norm = token.trim().to_ascii_lowercase();
            match norm.as_str() {
                "permonitorv2" | "per monitor v2" => return DpiAwareness::PerMonitorV2,
                "permonitor" | "per monitor" | "true/pm" => return DpiAwareness::PerMonitor,
                "system" => return DpiAwareness::System,
                "unaware" => return DpiAwareness::Unaware,
                _ => {}
            }
        }
    }
    if let Some(raw) = dpi_aware_raw {
        let norm = raw.trim().to_ascii_lowercase();
        return match norm.as_str() {
            "true/pm" | "permonitor" | "per monitor" | "permonitorv2" => DpiAwareness::PerMonitor,
            "true" | "system" => DpiAwareness::System,
            "false" | "unaware" => DpiAwareness::Unaware,
            _ => DpiAwareness::Unknown,
        };
    }
    DpiAwareness::Unknown
}

fn parse_manifest_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" => Some(true),
        "false" | "0" => Some(false),
        _ => None,
    }
}

/// Extracts and validates an embedded UTF-8 XML manifest (`RT_MANIFEST`, `24`) from raw
/// on-disk PE64 bytes.
pub fn extract_manifest_utf8_in_pe(
    bytes: &[u8],
    pe: &Pe64Image,
) -> Result<Option<String>, AlError> {
    let Some(dir) = resource_directory(pe) else {
        return Ok(None);
    };
    extract_manifest_utf8_with_backing(
        ImageBacking::RawPe { bytes, pe },
        dir.virtual_address,
        dir.size,
    )
}

/// Convenience helper locating `RT_VERSION` (`16`, ID `1` or first available) in a mapped
/// PE64 buffer and parsing its [`VsFixedFileInfo`].
pub fn extract_version_info(
    image_bytes: &[u8],
    rsrc_rva: u32,
    rsrc_size: u32,
) -> Result<Option<VsFixedFileInfo>, AlError> {
    extract_version_info_with_backing(ImageBacking::Mapped(image_bytes), rsrc_rva, rsrc_size)
}

/// Convenience helper locating `RT_VERSION` (`16`) in raw on-disk PE64 bytes and parsing
/// its [`VsFixedFileInfo`].
pub fn extract_version_info_in_pe(
    bytes: &[u8],
    pe: &Pe64Image,
) -> Result<Option<VsFixedFileInfo>, AlError> {
    let Some(dir) = resource_directory(pe) else {
        return Ok(None);
    };
    extract_version_info_with_backing(
        ImageBacking::RawPe { bytes, pe },
        dir.virtual_address,
        dir.size,
    )
}

#[derive(Debug, Clone)]
struct RawDirEntry {
    id: ResourceId,
    is_dir: bool,
    offset: usize,
}

fn find_resource_with_backing(
    backing: ImageBacking<'_>,
    rsrc_rva: u32,
    rsrc_size: u32,
    res_type: &ResourceId,
    res_name: &ResourceId,
    lang_id: u16,
) -> Result<Option<ResourceDataEntry>, AlError> {
    let Some(rsrc) = backing.rsrc_slice(rsrc_rva, rsrc_size)? else {
        return Ok(None);
    };
    let mut budget = ResourceTraversalBudget::default();
    let mut ancestors = Vec::with_capacity(MAX_RESOURCE_TREE_DEPTH);

    let type_entries = parse_directory_entries(rsrc, 0, 0, &ancestors, &mut budget)?;
    let Some(type_match) = type_entries.iter().find(|e| e.id.matches(res_type)) else {
        return Ok(None);
    };
    if !type_match.is_dir {
        return Err(AlError::parse(
            "pe64::resources",
            format!(
                "resource type entry {} points directly to data instead of name directory",
                type_match.id
            ),
        ));
    }
    ancestors.push(0);

    let name_entries =
        parse_directory_entries(rsrc, type_match.offset, 1, &ancestors, &mut budget)?;
    let Some(name_match) = name_entries.iter().find(|e| e.id.matches(res_name)) else {
        return Ok(None);
    };
    if !name_match.is_dir {
        return Err(AlError::parse(
            "pe64::resources",
            format!(
                "resource name entry {} points directly to data instead of language directory",
                name_match.id
            ),
        ));
    }
    ancestors.push(type_match.offset);

    let lang_entries =
        parse_directory_entries(rsrc, name_match.offset, 2, &ancestors, &mut budget)?;
    ancestors.push(name_match.offset);

    let mut parsed_langs = Vec::with_capacity(lang_entries.len());
    for lang_entry in &lang_entries {
        let data = parse_language_leaf(rsrc, backing, lang_entry, &ancestors, &mut budget)?;
        parsed_langs.push(data);
    }

    Ok(select_language_entry(&parsed_langs, lang_id))
}

fn list_resource_types_with_backing(
    backing: ImageBacking<'_>,
    rsrc_rva: u32,
    rsrc_size: u32,
) -> Result<Vec<ResourceId>, AlError> {
    let Some(rsrc) = backing.rsrc_slice(rsrc_rva, rsrc_size)? else {
        return Ok(Vec::new());
    };
    let mut budget = ResourceTraversalBudget::default();
    let ancestors = Vec::new();
    let entries = parse_directory_entries(rsrc, 0, 0, &ancestors, &mut budget)?;
    let mut out = Vec::with_capacity(entries.len());
    for entry in entries {
        if !entry.is_dir {
            return Err(AlError::parse(
                "pe64::resources",
                format!(
                    "resource type entry {} points directly to data instead of subdirectory",
                    entry.id
                ),
            ));
        }
        if entry.offset == 0 {
            return Err(AlError::parse(
                "pe64::resources",
                "cycle detected in resource directory at offset 0x0",
            ));
        }
        out.push(entry.id);
    }
    Ok(out)
}

fn list_resources_with_backing(
    backing: ImageBacking<'_>,
    rsrc_rva: u32,
    rsrc_size: u32,
) -> Result<Vec<ResourceEntry>, AlError> {
    let Some(rsrc) = backing.rsrc_slice(rsrc_rva, rsrc_size)? else {
        return Ok(Vec::new());
    };
    let mut budget = ResourceTraversalBudget::default();
    let mut ancestors = Vec::with_capacity(MAX_RESOURCE_TREE_DEPTH);
    let mut out = Vec::new();

    let type_entries = parse_directory_entries(rsrc, 0, 0, &ancestors, &mut budget)?;
    ancestors.push(0);

    for type_entry in type_entries {
        if !type_entry.is_dir {
            return Err(AlError::parse(
                "pe64::resources",
                format!(
                    "resource type entry {} points directly to data instead of name directory",
                    type_entry.id
                ),
            ));
        }
        let name_entries =
            parse_directory_entries(rsrc, type_entry.offset, 1, &ancestors, &mut budget)?;
        ancestors.push(type_entry.offset);

        for name_entry in name_entries {
            if !name_entry.is_dir {
                return Err(AlError::parse(
                    "pe64::resources",
                    format!(
                        "resource name entry {} points directly to data instead of language directory",
                        name_entry.id
                    ),
                ));
            }
            let lang_entries =
                parse_directory_entries(rsrc, name_entry.offset, 2, &ancestors, &mut budget)?;
            ancestors.push(name_entry.offset);

            for lang_entry in &lang_entries {
                let data = parse_language_leaf(rsrc, backing, lang_entry, &ancestors, &mut budget)?;
                if out.len() >= MAX_RESOURCE_ENTRIES {
                    return Err(AlError::parse(
                        "pe64::resources",
                        format!("resource entry count exceeds cap of {MAX_RESOURCE_ENTRIES}"),
                    ));
                }
                out.push(ResourceEntry {
                    res_type: type_entry.id.clone(),
                    res_name: name_entry.id.clone(),
                    data,
                });
            }

            ancestors.pop();
        }

        ancestors.pop();
    }

    Ok(out)
}

fn list_resources_of_type_with_backing(
    backing: ImageBacking<'_>,
    rsrc_rva: u32,
    rsrc_size: u32,
    res_type: &ResourceId,
) -> Result<Vec<ResourceEntry>, AlError> {
    let Some(rsrc) = backing.rsrc_slice(rsrc_rva, rsrc_size)? else {
        return Ok(Vec::new());
    };
    let mut budget = ResourceTraversalBudget::default();
    let mut ancestors = Vec::with_capacity(MAX_RESOURCE_TREE_DEPTH);
    let mut out = Vec::new();

    let type_entries = parse_directory_entries(rsrc, 0, 0, &ancestors, &mut budget)?;
    let Some(type_entry) = type_entries.into_iter().find(|e| e.id.matches(res_type)) else {
        return Ok(Vec::new());
    };
    if !type_entry.is_dir {
        return Err(AlError::parse(
            "pe64::resources",
            format!(
                "resource type entry {} points directly to data instead of name directory",
                type_entry.id
            ),
        ));
    }
    ancestors.push(0);

    let name_entries =
        parse_directory_entries(rsrc, type_entry.offset, 1, &ancestors, &mut budget)?;
    ancestors.push(type_entry.offset);

    for name_entry in name_entries {
        if !name_entry.is_dir {
            return Err(AlError::parse(
                "pe64::resources",
                format!(
                    "resource name entry {} points directly to data instead of language directory",
                    name_entry.id
                ),
            ));
        }
        let lang_entries =
            parse_directory_entries(rsrc, name_entry.offset, 2, &ancestors, &mut budget)?;
        ancestors.push(name_entry.offset);

        for lang_entry in &lang_entries {
            let data = parse_language_leaf(rsrc, backing, lang_entry, &ancestors, &mut budget)?;
            if out.len() >= MAX_RESOURCE_ENTRIES {
                return Err(AlError::parse(
                    "pe64::resources",
                    format!("resource entry count exceeds cap of {MAX_RESOURCE_ENTRIES}"),
                ));
            }
            out.push(ResourceEntry {
                res_type: type_entry.id.clone(),
                res_name: name_entry.id.clone(),
                data,
            });
        }

        ancestors.pop();
    }

    Ok(out)
}

fn extract_manifest_utf8_with_backing(
    backing: ImageBacking<'_>,
    rsrc_rva: u32,
    rsrc_size: u32,
) -> Result<Option<String>, AlError> {
    let preferred_ids = [
        CREATEPROCESS_MANIFEST_RESOURCE_ID,
        ISOLATIONAWARE_MANIFEST_RESOURCE_ID,
        ISOLATIONAWARE_NOSTATICIMPORT_MANIFEST_RESOURCE_ID,
    ];
    let mut found = None;
    for id in preferred_ids {
        if let Some(entry) = find_resource_with_backing(
            backing,
            rsrc_rva,
            rsrc_size,
            &ResourceId::Id(RT_MANIFEST),
            &ResourceId::Id(id),
            LANG_NEUTRAL,
        )? {
            found = Some(entry);
            break;
        }
    }
    if found.is_none() {
        found = first_resource_of_type_with_backing(backing, rsrc_rva, rsrc_size, RT_MANIFEST)?;
    }
    let Some(entry) = found else {
        return Ok(None);
    };

    if entry.size as usize > MAX_MANIFEST_BYTES {
        return Err(AlError::parse(
            "pe64::resources",
            format!(
                "RT_MANIFEST size {} exceeds {MAX_MANIFEST_BYTES}-byte safety limit",
                entry.size
            ),
        ));
    }
    let payload = backing.data_slice(entry.data_rva, entry.size)?;
    let text = std::str::from_utf8(payload).map_err(|err| {
        AlError::parse(
            "pe64::resources",
            format!("RT_MANIFEST payload is not valid UTF-8: {err}"),
        )
    })?;
    if text.as_bytes().contains(&0) {
        return Err(AlError::parse(
            "pe64::resources",
            "RT_MANIFEST payload contains interior NUL byte",
        ));
    }
    let trimmed = text.strip_prefix('\u{FEFF}').unwrap_or(text);
    Ok(Some(trimmed.to_owned()))
}

fn extract_version_info_with_backing(
    backing: ImageBacking<'_>,
    rsrc_rva: u32,
    rsrc_size: u32,
) -> Result<Option<VsFixedFileInfo>, AlError> {
    let mut entry = find_resource_with_backing(
        backing,
        rsrc_rva,
        rsrc_size,
        &ResourceId::Id(RT_VERSION),
        &ResourceId::Id(1),
        LANG_NEUTRAL,
    )?;
    if entry.is_none() {
        entry = first_resource_of_type_with_backing(backing, rsrc_rva, rsrc_size, RT_VERSION)?;
    }
    let Some(found) = entry else {
        return Ok(None);
    };
    let slice = backing.data_slice(found.data_rva, found.size)?;
    parse_vs_fixed_file_info(slice).map(Some)
}

fn first_resource_of_type_with_backing(
    backing: ImageBacking<'_>,
    rsrc_rva: u32,
    rsrc_size: u32,
    res_type_id: u32,
) -> Result<Option<ResourceDataEntry>, AlError> {
    let Some(rsrc) = backing.rsrc_slice(rsrc_rva, rsrc_size)? else {
        return Ok(None);
    };
    let mut budget = ResourceTraversalBudget::default();
    let mut ancestors = Vec::with_capacity(MAX_RESOURCE_TREE_DEPTH);
    let type_entries = parse_directory_entries(rsrc, 0, 0, &ancestors, &mut budget)?;
    let target = ResourceId::Id(res_type_id);
    let Some(type_match) = type_entries.iter().find(|e| e.id == target) else {
        return Ok(None);
    };
    if !type_match.is_dir {
        return Err(AlError::parse(
            "pe64::resources",
            format!(
                "resource type entry {} points directly to data instead of name directory",
                type_match.id
            ),
        ));
    }
    ancestors.push(0);

    let name_entries =
        parse_directory_entries(rsrc, type_match.offset, 1, &ancestors, &mut budget)?;
    ancestors.push(type_match.offset);
    for name_entry in &name_entries {
        if !name_entry.is_dir {
            return Err(AlError::parse(
                "pe64::resources",
                format!(
                    "resource name entry {} points directly to data instead of language directory",
                    name_entry.id
                ),
            ));
        }
        let lang_entries =
            parse_directory_entries(rsrc, name_entry.offset, 2, &ancestors, &mut budget)?;
        ancestors.push(name_entry.offset);
        let mut parsed_langs = Vec::with_capacity(lang_entries.len());
        for lang_entry in &lang_entries {
            parsed_langs.push(parse_language_leaf(
                rsrc,
                backing,
                lang_entry,
                &ancestors,
                &mut budget,
            )?);
        }
        ancestors.pop();
        if let Some(selected) = select_language_entry(&parsed_langs, LANG_NEUTRAL) {
            return Ok(Some(selected));
        }
    }
    Ok(None)
}

fn select_language_entry(entries: &[ResourceDataEntry], lang_id: u16) -> Option<ResourceDataEntry> {
    if lang_id == LANG_NEUTRAL {
        if let Some(en_us) = entries.iter().copied().find(|e| e.language == LANG_EN_US) {
            return Some(en_us);
        }
        return entries.first().copied();
    }
    entries.iter().copied().find(|e| e.language == lang_id)
}

#[derive(Default)]
struct ResourceTraversalBudget {
    entries: usize,
    string_units: usize,
}

fn parse_directory_entries(
    rsrc: &[u8],
    dir_off: usize,
    depth: usize,
    ancestors: &[usize],
    budget: &mut ResourceTraversalBudget,
) -> Result<Vec<RawDirEntry>, AlError> {
    if depth >= MAX_RESOURCE_TREE_DEPTH {
        return Err(AlError::parse(
            "pe64::resources",
            format!("resource directory depth {depth} reaches cap ({MAX_RESOURCE_TREE_DEPTH})"),
        ));
    }
    if ancestors.contains(&dir_off) {
        return Err(AlError::parse(
            "pe64::resources",
            format!("cycle detected in resource directory at offset 0x{dir_off:x}"),
        ));
    }

    let entries_start = dir_off
        .checked_add(RESOURCE_DIRECTORY_SIZE)
        .ok_or_else(|| AlError::parse("pe64::resources", "directory header offset overflow"))?;
    if entries_start > rsrc.len() {
        return Err(AlError::parse(
            "pe64::resources",
            format!("truncated IMAGE_RESOURCE_DIRECTORY at offset 0x{dir_off:x}"),
        ));
    }

    let num_named = read_u16_checked(rsrc, dir_off + 12)? as usize;
    let num_id = read_u16_checked(rsrc, dir_off + 14)? as usize;
    let count = num_named
        .checked_add(num_id)
        .ok_or_else(|| AlError::parse("pe64::resources", "directory entry count overflow"))?;
    if count > MAX_RESOURCE_ENTRIES {
        return Err(AlError::parse(
            "pe64::resources",
            format!("resource directory entry count {count} exceeds cap ({MAX_RESOURCE_ENTRIES})"),
        ));
    }

    budget.entries = budget
        .entries
        .checked_add(count)
        .ok_or_else(|| AlError::parse("pe64::resources", "resource entry budget overflow"))?;
    if budget.entries > MAX_RESOURCE_ENTRIES {
        return Err(AlError::parse(
            "pe64::resources",
            format!("total visited resource entries exceed cap ({MAX_RESOURCE_ENTRIES})"),
        ));
    }

    let entries_bytes = count
        .checked_mul(RESOURCE_DIRECTORY_ENTRY_SIZE)
        .ok_or_else(|| AlError::parse("pe64::resources", "directory table size overflow"))?;
    let entries_end = entries_start
        .checked_add(entries_bytes)
        .ok_or_else(|| AlError::parse("pe64::resources", "directory table end overflow"))?;
    if entries_end > rsrc.len() {
        return Err(AlError::parse(
            "pe64::resources",
            format!(
                "resource directory at 0x{dir_off:x} declares {count} entries extending past .rsrc bounds"
            ),
        ));
    }

    let mut seen_keys = BTreeSet::new();
    let mut entries = Vec::with_capacity(count);
    for idx in 0..count {
        let entry_off = entries_start + idx * RESOURCE_DIRECTORY_ENTRY_SIZE;
        let name_or_id = read_u32_checked(rsrc, entry_off)?;
        let data_or_dir = read_u32_checked(rsrc, entry_off + 4)?;

        let id = if (name_or_id & IMAGE_RESOURCE_NAME_IS_STRING) != 0 {
            let str_off = (name_or_id & RESOURCE_OFFSET_MASK) as usize;
            ResourceId::Name(read_dir_string_u16(
                rsrc,
                str_off,
                &mut budget.string_units,
            )?)
        } else {
            ResourceId::Id(name_or_id)
        };

        if !seen_keys.insert(id.canonical_key()) {
            return Err(AlError::parse(
                "pe64::resources",
                format!("duplicate entry {id} in resource directory at 0x{dir_off:x}"),
            ));
        }

        let is_dir = (data_or_dir & IMAGE_RESOURCE_DATA_IS_DIRECTORY) != 0;
        let offset = (data_or_dir & RESOURCE_OFFSET_MASK) as usize;
        if offset >= rsrc.len() {
            return Err(AlError::parse(
                "pe64::resources",
                format!("resource directory entry target offset 0x{offset:x} out of .rsrc bounds"),
            ));
        }

        entries.push(RawDirEntry { id, is_dir, offset });
    }

    Ok(entries)
}

fn parse_language_leaf(
    rsrc: &[u8],
    backing: ImageBacking<'_>,
    lang_entry: &RawDirEntry,
    ancestors: &[usize],
    budget: &mut ResourceTraversalBudget,
) -> Result<ResourceDataEntry, AlError> {
    if lang_entry.is_dir {
        // Check nested directories to report cycles or depth-cap violations accurately.
        let mut probe_ancestors = ancestors.to_vec();
        let mut cur_off = lang_entry.offset;
        let mut cur_depth = 3usize;
        loop {
            let nested =
                parse_directory_entries(rsrc, cur_off, cur_depth, &probe_ancestors, budget)?;
            probe_ancestors.push(cur_off);
            let Some(next_dir) = nested.into_iter().find(|e| e.is_dir) else {
                break;
            };
            cur_off = next_dir.offset;
            cur_depth += 1;
        }
        return Err(AlError::parse(
            "pe64::resources",
            "unexpected subdirectory at language level (expected leaf IMAGE_RESOURCE_DATA_ENTRY)",
        ));
    }

    let language = match &lang_entry.id {
        ResourceId::Id(raw) => u16::try_from(*raw).map_err(|_| {
            AlError::parse(
                "pe64::resources",
                format!("resource language ID 0x{raw:08x} exceeds 16-bit LANGID range"),
            )
        })?,
        ResourceId::Name(name) => {
            return Err(AlError::parse(
                "pe64::resources",
                format!("language level entry \"{name}\" must be numeric ID, not string"),
            ));
        }
    };

    let data_end = lang_entry
        .offset
        .checked_add(RESOURCE_DATA_ENTRY_SIZE)
        .ok_or_else(|| AlError::parse("pe64::resources", "data entry offset overflow"))?;
    if data_end > rsrc.len() {
        return Err(AlError::parse(
            "pe64::resources",
            format!(
                "truncated IMAGE_RESOURCE_DATA_ENTRY at offset 0x{:x}",
                lang_entry.offset
            ),
        ));
    }

    let data_rva = read_u32_checked(rsrc, lang_entry.offset)?;
    let size = read_u32_checked(rsrc, lang_entry.offset + 4)?;
    let code_page = read_u32_checked(rsrc, lang_entry.offset + 8)?;
    let _reserved = read_u32_checked(rsrc, lang_entry.offset + 12)?;

    backing.data_slice(data_rva, size)?;

    Ok(ResourceDataEntry {
        data_rva,
        size,
        code_page,
        language,
    })
}

fn read_dir_string_u16(
    rsrc: &[u8],
    offset: usize,
    total_units: &mut usize,
) -> Result<String, AlError> {
    let len_units = read_u16_checked(rsrc, offset)? as usize;
    if len_units == 0 {
        // Real-world Windows PE images (for example Godot icon-patched executables)
        // can contain an empty `IMAGE_RESOURCE_DIR_STRING_U` name (`Length == 0`),
        // which the Windows loader accepts as `""`.
        return Ok(String::new());
    }
    if len_units > MAX_RESOURCE_STRING_UNITS {
        return Err(AlError::parse(
            "pe64::resources",
            format!(
                "resource name string length {len_units} exceeds cap ({MAX_RESOURCE_STRING_UNITS})"
            ),
        ));
    }
    let next_total = total_units
        .checked_add(len_units)
        .ok_or_else(|| AlError::parse("pe64::resources", "resource string budget overflow"))?;
    if next_total > MAX_RESOURCE_TOTAL_STRING_UNITS {
        return Err(AlError::parse(
            "pe64::resources",
            format!(
                "total resource name string units exceed cap ({MAX_RESOURCE_TOTAL_STRING_UNITS})"
            ),
        ));
    }
    let byte_len = len_units
        .checked_mul(2)
        .ok_or_else(|| AlError::parse("pe64::resources", "resource string byte length overflow"))?;
    let chars_start = offset
        .checked_add(2)
        .ok_or_else(|| AlError::parse("pe64::resources", "resource string offset overflow"))?;
    let chars_end = chars_start
        .checked_add(byte_len)
        .ok_or_else(|| AlError::parse("pe64::resources", "resource string end overflow"))?;
    if chars_end > rsrc.len() {
        return Err(AlError::parse(
            "pe64::resources",
            format!("IMAGE_RESOURCE_DIR_STRING_U at 0x{offset:x} extends past .rsrc bounds"),
        ));
    }
    *total_units = next_total;
    let mut units = Vec::with_capacity(len_units);
    for idx in 0..len_units {
        let unit = read_u16_checked(rsrc, chars_start + idx * 2)?;
        if unit == 0 {
            return Err(AlError::parse(
                "pe64::resources",
                format!("resource name at 0x{offset:x} contains interior NUL code unit"),
            ));
        }
        units.push(unit);
    }
    String::from_utf16(&units).map_err(|_| {
        AlError::parse(
            "pe64::resources",
            format!("invalid UTF-16LE sequence in resource name at 0x{offset:x}"),
        )
    })
}

fn read_utf16_nul_bounded(
    bytes: &[u8],
    start: usize,
    max_units: usize,
) -> Result<(String, usize), AlError> {
    let mut units = Vec::new();
    let mut cursor = start;
    for _ in 0..max_units {
        let Some(end) = cursor.checked_add(2) else {
            return Err(AlError::parse(
                "pe64::resources",
                "VS_VERSIONINFO offset overflow",
            ));
        };
        if end > bytes.len() {
            return Err(AlError::parse(
                "pe64::resources",
                "unterminated UTF-16LE string in VS_VERSIONINFO",
            ));
        }
        let unit = read_u16_checked(bytes, cursor)?;
        cursor += 2;
        if unit == 0 {
            let decoded = String::from_utf16(&units).map_err(|_| {
                AlError::parse("pe64::resources", "invalid UTF-16LE key in VS_VERSIONINFO")
            })?;
            return Ok((decoded, cursor));
        }
        units.push(unit);
    }
    Err(AlError::parse(
        "pe64::resources",
        "VS_VERSIONINFO key exceeds maximum length",
    ))
}

fn read_u16_checked(bytes: &[u8], offset: usize) -> Result<u16, AlError> {
    let end = offset
        .checked_add(2)
        .ok_or_else(|| AlError::parse("pe64::resources", "u16 offset overflow"))?;
    let slice = bytes
        .get(offset..end)
        .ok_or_else(|| AlError::parse("pe64::resources", "unexpected EOF reading u16"))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_checked(bytes: &[u8], offset: usize) -> Result<u32, AlError> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| AlError::parse("pe64::resources", "u32 offset overflow"))?;
    let slice = bytes
        .get(offset..end)
        .ok_or_else(|| AlError::parse("pe64::resources", "unexpected EOF reading u32"))?;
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

    #[derive(Default)]
    struct RsrcBuilder {
        buf: Vec<u8>,
    }

    impl RsrcBuilder {
        fn new() -> Self {
            Self { buf: Vec::new() }
        }

        fn alloc_zeroed(&mut self, len: usize) -> usize {
            let off = self.buf.len();
            self.buf.resize(off + len, 0);
            off
        }

        fn align4(&mut self) {
            let rem = self.buf.len() % 4;
            if rem != 0 {
                self.buf.resize(self.buf.len() + (4 - rem), 0);
            }
        }

        fn write_dir_header(&mut self, off: usize, num_named: u16, num_id: u16) {
            write_u16(&mut self.buf, off + 12, num_named);
            write_u16(&mut self.buf, off + 14, num_id);
        }

        fn write_dir_entry(&mut self, off: usize, name_or_id: u32, data_or_dir: u32) {
            write_u32(&mut self.buf, off, name_or_id);
            write_u32(&mut self.buf, off + 4, data_or_dir);
        }

        fn push_dir_string(&mut self, s: &str) -> u32 {
            self.align4();
            let off = self.buf.len();
            let units: Vec<u16> = s.encode_utf16().collect();
            self.buf
                .extend_from_slice(&(units.len() as u16).to_le_bytes());
            for u in units {
                self.buf.extend_from_slice(&u.to_le_bytes());
            }
            IMAGE_RESOURCE_NAME_IS_STRING | (off as u32)
        }

        fn push_data_entry(&mut self, data_rva: u32, size: u32, code_page: u32) -> u32 {
            self.align4();
            let off = self.buf.len();
            self.buf.extend_from_slice(&data_rva.to_le_bytes());
            self.buf.extend_from_slice(&size.to_le_bytes());
            self.buf.extend_from_slice(&code_page.to_le_bytes());
            self.buf.extend_from_slice(&0u32.to_le_bytes());
            off as u32
        }
    }

    fn build_vs_version_info_blob(
        file_ver: (u16, u16, u16, u16),
        prod_ver: (u16, u16, u16, u16),
        flags_mask: u32,
        flags: u32,
        file_os: u32,
        file_type: u32,
        file_subtype: u32,
    ) -> Vec<u8> {
        let mut blob = Vec::new();
        // Placeholder wLength (u16), wValueLength (52), wType (0 = binary)
        blob.extend_from_slice(&0u16.to_le_bytes());
        blob.extend_from_slice(&(VS_FIXEDFILEINFO_SIZE as u16).to_le_bytes());
        blob.extend_from_slice(&0u16.to_le_bytes());
        for u in "VS_VERSION_INFO\0".encode_utf16() {
            blob.extend_from_slice(&u.to_le_bytes());
        }
        while blob.len() % 4 != 0 {
            blob.push(0);
        }
        let file_ms = (u32::from(file_ver.0) << 16) | u32::from(file_ver.1);
        let file_ls = (u32::from(file_ver.2) << 16) | u32::from(file_ver.3);
        let prod_ms = (u32::from(prod_ver.0) << 16) | u32::from(prod_ver.1);
        let prod_ls = (u32::from(prod_ver.2) << 16) | u32::from(prod_ver.3);

        let fields = [
            VS_FFI_SIGNATURE,
            0x0001_0000,
            file_ms,
            file_ls,
            prod_ms,
            prod_ls,
            flags_mask,
            flags,
            file_os,
            file_type,
            file_subtype,
            0x01DB_0001,
            0x0000_0042,
        ];
        for f in fields {
            blob.extend_from_slice(&f.to_le_bytes());
        }
        // Append trailing StringFileInfo-like padding bytes to ensure wLength bounding works.
        blob.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
        let w_len = blob.len() as u16;
        write_u16(&mut blob, 0, w_len);
        blob
    }

    fn build_full_synthetic_rsrc(rsrc_rva: u32) -> (Vec<u8>, u32, u32) {
        // Tree layout:
        //   Type "CUSTOM_TYPE" -> Name "MAIN_CONFIG" -> Langs [0x0407, 0x0409]
        //   Type RT_VERSION (16) -> Name 1 -> Lang [0x040C] (non-en-US for fallback check)
        //   Type RT_MANIFEST (24) -> Name 1 -> Lang [0x0409] (UTF-8 with BOM)
        let mut b = RsrcBuilder::new();
        let root_off = b.alloc_zeroed(RESOURCE_DIRECTORY_SIZE + 3 * RESOURCE_DIRECTORY_ENTRY_SIZE);
        let custom_name_dir =
            b.alloc_zeroed(RESOURCE_DIRECTORY_SIZE + RESOURCE_DIRECTORY_ENTRY_SIZE);
        let custom_lang_dir =
            b.alloc_zeroed(RESOURCE_DIRECTORY_SIZE + 2 * RESOURCE_DIRECTORY_ENTRY_SIZE);
        let ver_name_dir = b.alloc_zeroed(RESOURCE_DIRECTORY_SIZE + RESOURCE_DIRECTORY_ENTRY_SIZE);
        let ver_lang_dir = b.alloc_zeroed(RESOURCE_DIRECTORY_SIZE + RESOURCE_DIRECTORY_ENTRY_SIZE);
        let man_name_dir = b.alloc_zeroed(RESOURCE_DIRECTORY_SIZE + RESOURCE_DIRECTORY_ENTRY_SIZE);
        let man_lang_dir = b.alloc_zeroed(RESOURCE_DIRECTORY_SIZE + RESOURCE_DIRECTORY_ENTRY_SIZE);

        let custom_type_str = b.push_dir_string("CUSTOM_TYPE");
        let custom_name_str = b.push_dir_string("MAIN_CONFIG");

        b.align4();
        let payload_de_off = b.buf.len();
        let payload_de = b"cfg-de";
        b.buf.extend_from_slice(payload_de);

        b.align4();
        let payload_en_off = b.buf.len();
        let payload_en = b"cfg-en";
        b.buf.extend_from_slice(payload_en);

        b.align4();
        let ver_off = b.buf.len();
        let ver_blob = build_vs_version_info_blob(
            (2, 5, 19, 96),
            (2, 5, 0, 0),
            0x3F,
            VS_FF_PRERELEASE | VS_FF_SPECIALBUILD,
            VOS_NT_WINDOWS32,
            VFT_APP,
            0,
        );
        b.buf.extend_from_slice(&ver_blob);

        b.align4();
        let man_off = b.buf.len();
        let mut man_blob = vec![0xEF, 0xBB, 0xBF];
        man_blob.extend_from_slice(br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?><assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0"/>"#);
        b.buf.extend_from_slice(&man_blob);

        let de_custom_de = b.push_data_entry(
            rsrc_rva + payload_de_off as u32,
            payload_de.len() as u32,
            1252,
        );
        let de_custom_en = b.push_data_entry(
            rsrc_rva + payload_en_off as u32,
            payload_en.len() as u32,
            65001,
        );
        let de_ver = b.push_data_entry(rsrc_rva + ver_off as u32, ver_blob.len() as u32, 1200);
        let de_man = b.push_data_entry(rsrc_rva + man_off as u32, man_blob.len() as u32, 65001);

        // Root directory: 1 named + 2 id
        b.write_dir_header(root_off, 1, 2);
        b.write_dir_entry(
            root_off + 16,
            custom_type_str,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (custom_name_dir as u32),
        );
        b.write_dir_entry(
            root_off + 24,
            RT_VERSION,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (ver_name_dir as u32),
        );
        b.write_dir_entry(
            root_off + 32,
            RT_MANIFEST,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (man_name_dir as u32),
        );

        // Custom type -> 1 named
        b.write_dir_header(custom_name_dir, 1, 0);
        b.write_dir_entry(
            custom_name_dir + 16,
            custom_name_str,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (custom_lang_dir as u32),
        );

        // Custom name -> 2 languages (0x0407 first, 0x0409 second)
        b.write_dir_header(custom_lang_dir, 0, 2);
        b.write_dir_entry(custom_lang_dir + 16, 0x0407, de_custom_de);
        b.write_dir_entry(custom_lang_dir + 24, u32::from(LANG_EN_US), de_custom_en);

        // Version -> ID 1 -> Lang 0x040C (French)
        b.write_dir_header(ver_name_dir, 0, 1);
        b.write_dir_entry(
            ver_name_dir + 16,
            1,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (ver_lang_dir as u32),
        );
        b.write_dir_header(ver_lang_dir, 0, 1);
        b.write_dir_entry(ver_lang_dir + 16, 0x040C, de_ver);

        // Manifest -> ID 1 -> Lang 0x0409 (en-US)
        b.write_dir_header(man_name_dir, 0, 1);
        b.write_dir_entry(
            man_name_dir + 16,
            CREATEPROCESS_MANIFEST_RESOURCE_ID,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (man_lang_dir as u32),
        );
        b.write_dir_header(man_lang_dir, 0, 1);
        b.write_dir_entry(man_lang_dir + 16, u32::from(LANG_EN_US), de_man);

        let rsrc_size = b.buf.len() as u32;
        let mut image = vec![0u8; (rsrc_rva as usize) + b.buf.len()];
        image[rsrc_rva as usize..].copy_from_slice(&b.buf);
        (image, rsrc_rva, rsrc_size)
    }

    #[test]
    fn finds_id_and_named_entries_with_language_fallback() {
        let (image, rsrc_rva, rsrc_size) = build_full_synthetic_rsrc(0x2000);

        // Exact language lookup (German 0x0407)
        let de = find_resource(
            &image,
            rsrc_rva,
            rsrc_size,
            "CUSTOM_TYPE",
            "MAIN_CONFIG",
            0x0407,
        )
        .expect("valid lookup")
        .expect("German resource exists");
        assert_eq!(de.language, 0x0407);
        assert_eq!(de.code_page, 1252);
        assert_eq!(read_resource_data(&image, &de).unwrap(), b"cfg-de");

        // Case-insensitive named lookup + neutral lang_id == 0 prefers 0x0409 even when second
        let en = find_resource(&image, rsrc_rva, rsrc_size, "custom_type", "main_config", 0)
            .expect("valid lookup")
            .expect("en-US fallback chosen");
        assert_eq!(en.language, LANG_EN_US);
        assert_eq!(en.code_page, 65001);
        assert_eq!(read_resource_data(&image, &en).unwrap(), b"cfg-en");

        // Neutral lang_id == 0 picks first available when 0x0409 is absent (RT_VERSION has 0x040C)
        let ver = find_resource(&image, rsrc_rva, rsrc_size, RT_VERSION, 1u32, 0)
            .expect("valid lookup")
            .expect("first available chosen");
        assert_eq!(ver.language, 0x040C);

        // Missing language when explicit non-zero lang_id requested
        assert_eq!(
            find_resource(&image, rsrc_rva, rsrc_size, RT_VERSION, 1u32, 0x0409).unwrap(),
            None
        );
        // Missing type or name returns Ok(None)
        assert_eq!(
            find_resource(&image, rsrc_rva, rsrc_size, RT_ICON, 1u32, 0).unwrap(),
            None
        );
        assert_eq!(
            find_resource(&image, rsrc_rva, rsrc_size, "CUSTOM_TYPE", "NOPE", 0).unwrap(),
            None
        );
    }

    #[test]
    fn lists_types_and_all_resources() {
        let (image, rsrc_rva, rsrc_size) = build_full_synthetic_rsrc(0x1000);

        let types = list_resource_types(&image, rsrc_rva, rsrc_size).unwrap();
        assert_eq!(
            types,
            vec![
                ResourceId::Name("CUSTOM_TYPE".to_owned()),
                ResourceId::Id(RT_VERSION),
                ResourceId::Id(RT_MANIFEST),
            ]
        );

        let entries = list_resources(&image, rsrc_rva, rsrc_size).unwrap();
        assert_eq!(entries.len(), 4);
        assert_eq!(entries[0].data.language, 0x0407);
        assert_eq!(entries[1].data.language, LANG_EN_US);
        assert_eq!(entries[2].res_type, ResourceId::Id(RT_VERSION));
        assert_eq!(entries[2].data.language, 0x040C);
        assert_eq!(entries[3].res_type, ResourceId::Id(RT_MANIFEST));
    }

    #[test]
    fn parses_vs_fixed_file_info_and_manifest_utf8() {
        let (image, rsrc_rva, rsrc_size) = build_full_synthetic_rsrc(0x3000);

        let ffi = extract_version_info(&image, rsrc_rva, rsrc_size)
            .unwrap()
            .expect("RT_VERSION present");
        assert_eq!(ffi.signature, VS_FFI_SIGNATURE);
        assert_eq!(ffi.file_version(), (2, 5, 19, 96));
        assert_eq!(ffi.product_version(), (2, 5, 0, 0));
        assert_eq!(ffi.file_version_string(), "2.5.19.96");
        assert_eq!(ffi.product_version_string(), "2.5.0.0");
        assert_eq!(ffi.file_os, VOS_NT_WINDOWS32);
        assert_eq!(ffi.file_type, VFT_APP);
        assert_eq!(
            ffi.effective_file_flags(),
            VS_FF_PRERELEASE | VS_FF_SPECIALBUILD
        );

        let manifest = extract_manifest_utf8(&image, rsrc_rva, rsrc_size)
            .unwrap()
            .expect("RT_MANIFEST present");
        assert!(manifest.starts_with("<?xml version=\"1.0\""));
        assert!(manifest.contains("manifestVersion=\"1.0\""));
    }

    #[test]
    fn extracts_dll_manifest_id2_and_handles_absent_rsrc() {
        let empty = vec![0u8; 64];
        assert_eq!(
            find_resource(&empty, 0, 0, RT_MANIFEST, 1u32, 0).unwrap(),
            None
        );
        assert!(list_resource_types(&empty, 0, 0).unwrap().is_empty());
        assert!(list_resources(&empty, 0, 0).unwrap().is_empty());
        assert_eq!(extract_manifest_utf8(&empty, 0, 0).unwrap(), None);

        // Build a DLL-style RT_MANIFEST with ID 2 only
        let mut b = RsrcBuilder::new();
        let root = b.alloc_zeroed(RESOURCE_DIRECTORY_SIZE + RESOURCE_DIRECTORY_ENTRY_SIZE);
        let name_dir = b.alloc_zeroed(RESOURCE_DIRECTORY_SIZE + RESOURCE_DIRECTORY_ENTRY_SIZE);
        let lang_dir = b.alloc_zeroed(RESOURCE_DIRECTORY_SIZE + RESOURCE_DIRECTORY_ENTRY_SIZE);
        let xml = b"<assembly manifestVersion=\"1.0\"/>";
        let xml_off = b.buf.len();
        b.buf.extend_from_slice(xml);
        let de_off = b.push_data_entry(xml_off as u32, xml.len() as u32, 65001);

        b.write_dir_header(root, 0, 1);
        b.write_dir_entry(
            root + 16,
            RT_MANIFEST,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (name_dir as u32),
        );
        b.write_dir_header(name_dir, 0, 1);
        b.write_dir_entry(
            name_dir + 16,
            ISOLATIONAWARE_MANIFEST_RESOURCE_ID,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (lang_dir as u32),
        );
        b.write_dir_header(lang_dir, 0, 1);
        b.write_dir_entry(lang_dir + 16, u32::from(LANG_EN_US), de_off);

        let rsrc_size = b.buf.len() as u32;
        let extracted = extract_manifest_utf8(&b.buf, 0, rsrc_size)
            .unwrap()
            .expect("ID 2 manifest extracted");
        assert_eq!(extracted, std::str::from_utf8(xml).unwrap());
    }

    #[test]
    fn parses_real_pe64_file_and_mapped_image_round_trip() {
        // Construct a minimal PE64 file where .rsrc sits at Raw 0x400 / VA 0x2000.
        let (mapped_rsrc_only, _, rsrc_size) = build_full_synthetic_rsrc(0x2000);
        let rsrc_raw_bytes = &mapped_rsrc_only[0x2000..];
        let raw_len = rsrc_raw_bytes.len().div_ceil(0x200) * 0x200;

        let mut pe_bytes = vec![0u8; 0x400 + raw_len];
        write_u16(&mut pe_bytes, 0, IMAGE_DOS_SIGNATURE);
        write_u32(&mut pe_bytes, 0x3C, 0x80);
        write_u32(&mut pe_bytes, 0x80, IMAGE_NT_SIGNATURE);

        let coff = 0x84usize;
        write_u16(&mut pe_bytes, coff, IMAGE_FILE_MACHINE_AMD64);
        write_u16(&mut pe_bytes, coff + 2, 1); // 1 section (.rsrc)
        write_u16(&mut pe_bytes, coff + 16, 240);
        write_u16(&mut pe_bytes, coff + 18, 0x2022);

        let opt = coff + 20;
        write_u16(&mut pe_bytes, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
        write_u64(&mut pe_bytes, opt + 24, 0x1_4000_0000);
        write_u32(&mut pe_bytes, opt + 32, 0x1000);
        write_u32(&mut pe_bytes, opt + 36, 0x200);
        write_u32(&mut pe_bytes, opt + 56, 0x3000); // SizeOfImage
        write_u32(&mut pe_bytes, opt + 60, 0x400);
        write_u32(&mut pe_bytes, opt + 108, 16);

        let dd_rsrc = opt + 112 + IMAGE_DIRECTORY_ENTRY_RESOURCE * 8;
        write_u32(&mut pe_bytes, dd_rsrc, 0x2000);
        write_u32(&mut pe_bytes, dd_rsrc + 4, rsrc_size);

        let sec = opt + 240;
        pe_bytes[sec..sec + 5].copy_from_slice(b".rsrc");
        write_u32(&mut pe_bytes, sec + 8, rsrc_size);
        write_u32(&mut pe_bytes, sec + 12, 0x2000);
        write_u32(&mut pe_bytes, sec + 16, raw_len as u32);
        write_u32(&mut pe_bytes, sec + 20, 0x400);
        write_u32(&mut pe_bytes, sec + 36, 0x4000_0040);

        pe_bytes[0x400..0x400 + rsrc_raw_bytes.len()].copy_from_slice(rsrc_raw_bytes);

        let pe = Pe64Image::parse(&pe_bytes).expect("PE64 parses");
        let dir = resource_directory(&pe).expect("resource directory present");
        assert_eq!(dir.virtual_address, 0x2000);

        // Raw PE64 mode (PointerToRawData != VirtualAddress)
        let types = list_resource_types_in_pe(&pe_bytes, &pe).unwrap();
        assert_eq!(types.len(), 3);
        let entries = list_resources_in_pe(&pe_bytes, &pe).unwrap();
        assert_eq!(entries.len(), 4);
        let ffi_raw = extract_version_info_in_pe(&pe_bytes, &pe)
            .unwrap()
            .expect("version info in raw PE");
        assert_eq!(ffi_raw.file_version(), (2, 5, 19, 96));
        let man_raw = extract_manifest_utf8_in_pe(&pe_bytes, &pe)
            .unwrap()
            .expect("manifest in raw PE");
        assert!(man_raw.contains("manifestVersion"));

        // Mapped PE64 mode via Pe64Image::map_image_buffer
        let mapped = pe.map_image_buffer(&pe_bytes, None).expect("map image");
        let ffi_mapped = extract_version_info(&mapped, dir.virtual_address, dir.size)
            .unwrap()
            .expect("version info in mapped PE");
        assert_eq!(ffi_mapped, ffi_raw);
    }

    #[test]
    fn rejects_truncated_headers_and_oob_offsets() {
        // Truncated root header (< 16 bytes)
        let short = vec![0u8; 12];
        assert!(list_resource_types(&short, 0, 12).is_err());

        // rsrc span extends past image_bytes
        assert!(find_resource(&short, 0x10, 0x20, RT_VERSION, 1u32, 0).is_err());
        assert!(find_resource(&short, u32::MAX, 16, RT_VERSION, 1u32, 0).is_err());

        // Entry count extends past .rsrc slice
        let mut trunc_entries = vec![0u8; 20];
        write_u16(&mut trunc_entries, 14, 2); // declares 2 entries (needs 32 bytes)
        assert!(list_resources(&trunc_entries, 0, 20).is_err());

        // OOB string name offset
        let mut oob_name = vec![0u8; 32];
        write_u16(&mut oob_name, 12, 1);
        write_u32(&mut oob_name, 16, IMAGE_RESOURCE_NAME_IS_STRING | 0x200);
        write_u32(&mut oob_name, 20, IMAGE_RESOURCE_DATA_IS_DIRECTORY | 24);
        assert!(list_resource_types(&oob_name, 0, 32).is_err());

        // Truncated UTF-16 string length exceeding .rsrc
        let mut trunc_str = vec![0u8; 32];
        write_u16(&mut trunc_str, 12, 1);
        write_u32(&mut trunc_str, 16, IMAGE_RESOURCE_NAME_IS_STRING | 24);
        write_u32(&mut trunc_str, 20, IMAGE_RESOURCE_DATA_IS_DIRECTORY | 24);
        write_u16(&mut trunc_str, 24, 100); // claims 100 u16 chars
        assert!(list_resource_types(&trunc_str, 0, 32).is_err());

        // OOB data_rva in leaf IMAGE_RESOURCE_DATA_ENTRY
        let mut b = RsrcBuilder::new();
        let d0 = b.alloc_zeroed(24);
        let d1 = b.alloc_zeroed(24);
        let d2 = b.alloc_zeroed(24);
        let de = b.push_data_entry(0x0010_0000, 64, 0); // OOB RVA
        b.write_dir_header(d0, 0, 1);
        b.write_dir_entry(
            d0 + 16,
            RT_RCDATA,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (d1 as u32),
        );
        b.write_dir_header(d1, 0, 1);
        b.write_dir_entry(d1 + 16, 1, IMAGE_RESOURCE_DATA_IS_DIRECTORY | (d2 as u32));
        b.write_dir_header(d2, 0, 1);
        b.write_dir_entry(d2 + 16, 0x0409, de);
        let sz = b.buf.len() as u32;
        assert!(find_resource(&b.buf, 0, sz, RT_RCDATA, 1u32, 0).is_err());
        assert!(list_resources(&b.buf, 0, sz).is_err());
    }

    #[test]
    fn rejects_cycles_and_depth_overflow() {
        // 1) Self-loop at root (0 -> 0)
        let mut self_loop = vec![0u8; 32];
        write_u16(&mut self_loop, 14, 1);
        write_u32(&mut self_loop, 16, RT_VERSION);
        write_u32(&mut self_loop, 20, IMAGE_RESOURCE_DATA_IS_DIRECTORY);
        assert!(find_resource(&self_loop, 0, 32, RT_VERSION, 1u32, 0).is_err());
        assert!(list_resources(&self_loop, 0, 32).is_err());
        assert!(list_resource_types(&self_loop, 0, 32).is_err());

        // 2) Cycle from level 2 back to level 1 (d0 -> d1 -> d2 -> d1)
        let mut cyc = vec![0u8; 72];
        write_u16(&mut cyc, 14, 1);
        write_u32(&mut cyc, 16, RT_VERSION);
        write_u32(&mut cyc, 20, IMAGE_RESOURCE_DATA_IS_DIRECTORY | 24);
        write_u16(&mut cyc, 24 + 14, 1);
        write_u32(&mut cyc, 24 + 16, 1);
        write_u32(&mut cyc, 24 + 20, IMAGE_RESOURCE_DATA_IS_DIRECTORY | 48);
        write_u16(&mut cyc, 48 + 14, 1);
        write_u32(&mut cyc, 48 + 16, 0x0409);
        write_u32(&mut cyc, 48 + 20, IMAGE_RESOURCE_DATA_IS_DIRECTORY | 24);
        let err = find_resource(&cyc, 0, 72, RT_VERSION, 1u32, 0).unwrap_err();
        assert!(err.message().contains("cycle"));
        assert!(list_resources(&cyc, 0, 72).is_err());

        // 3) Depth overflow without cycle: d0 -> d1 -> d2 -> d3 -> d4 -> leaf
        let mut b = RsrcBuilder::new();
        let dirs: Vec<usize> = (0..5).map(|_| b.alloc_zeroed(24)).collect();
        let de = b.push_data_entry(0, 4, 0);
        for i in 0..4 {
            b.write_dir_header(dirs[i], 0, 1);
            b.write_dir_entry(
                dirs[i] + 16,
                1,
                IMAGE_RESOURCE_DATA_IS_DIRECTORY | (dirs[i + 1] as u32),
            );
        }
        b.write_dir_header(dirs[4], 0, 1);
        b.write_dir_entry(dirs[4] + 16, 1, de);
        let sz = b.buf.len() as u32;
        let depth_err = find_resource(&b.buf, 0, sz, 1u32, 1u32, 0).unwrap_err();
        assert!(depth_err.message().contains("depth"));
        assert!(list_resources(&b.buf, 0, sz).is_err());
    }

    #[test]
    fn rejects_duplicates_and_huge_entry_counts() {
        // 1) Huge counts (0xFFFF + 0xFFFF)
        let mut huge = vec![0u8; 64];
        write_u16(&mut huge, 12, u16::MAX);
        write_u16(&mut huge, 14, u16::MAX);
        assert!(list_resource_types(&huge, 0, 64).is_err());

        // 2) Directory exceeding MAX_RESOURCE_ENTRIES even with valid backing size
        let huge_buf_len = 16 + (MAX_RESOURCE_ENTRIES + 1) * 8;
        let mut too_many = vec![0u8; huge_buf_len];
        write_u16(&mut too_many, 14, (MAX_RESOURCE_ENTRIES + 1) as u16);
        assert!(list_resource_types(&too_many, 0, huge_buf_len as u32).is_err());

        // 3) Duplicate sibling IDs in the same directory
        let mut b = RsrcBuilder::new();
        let d0 = b.alloc_zeroed(16 + 2 * 8);
        let d1 = b.alloc_zeroed(24);
        let d2 = b.alloc_zeroed(24);
        let de = b.push_data_entry(0, 4, 0);
        b.write_dir_header(d0, 0, 2);
        b.write_dir_entry(
            d0 + 16,
            RT_RCDATA,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (d1 as u32),
        );
        b.write_dir_entry(
            d0 + 24,
            RT_RCDATA,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (d1 as u32),
        );
        b.write_dir_header(d1, 0, 1);
        b.write_dir_entry(d1 + 16, 1, IMAGE_RESOURCE_DATA_IS_DIRECTORY | (d2 as u32));
        b.write_dir_header(d2, 0, 1);
        b.write_dir_entry(d2 + 16, 0x0409, de);
        let sz = b.buf.len() as u32;
        let dup_err = list_resources(&b.buf, 0, sz).unwrap_err();
        assert!(dup_err.message().contains("duplicate"));

        // 4) Duplicate named siblings (case-insensitive)
        let mut b2 = RsrcBuilder::new();
        let r0 = b2.alloc_zeroed(16 + 2 * 8);
        let s1 = b2.push_dir_string("Font");
        let s2 = b2.push_dir_string("FONT");
        let dummy_sub = b2.alloc_zeroed(16);
        b2.write_dir_header(r0, 2, 0);
        b2.write_dir_entry(
            r0 + 16,
            s1,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (dummy_sub as u32),
        );
        b2.write_dir_entry(
            r0 + 24,
            s2,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (dummy_sub as u32),
        );
        let sz2 = b2.buf.len() as u32;
        assert!(list_resource_types(&b2.buf, 0, sz2).is_err());
    }

    #[test]
    fn rejects_malformed_version_info_and_invalid_utf8_manifest() {
        // Truncated VS_VERSIONINFO
        assert!(parse_vs_fixed_file_info(&[0u8; 4]).is_err());

        // Bad signature
        let mut bad_sig = build_vs_version_info_blob(
            (1, 0, 0, 0),
            (1, 0, 0, 0),
            0,
            0,
            VOS_NT_WINDOWS32,
            VFT_DLL,
            0,
        );
        write_u32(&mut bad_sig, 40, 0xDEAD_BEEF);
        assert!(parse_vs_fixed_file_info(&bad_sig).is_err());

        // Zero wValueLength
        let mut no_val = bad_sig.clone();
        write_u16(&mut no_val, 2, 0);
        assert!(parse_vs_fixed_file_info(&no_val).is_err());

        // Wrong szKey
        let mut wrong_key = build_vs_version_info_blob(
            (1, 0, 0, 0),
            (1, 0, 0, 0),
            0,
            0,
            VOS_NT_WINDOWS32,
            VFT_DLL,
            0,
        );
        write_u16(&mut wrong_key, 6, b'X' as u16);
        assert!(parse_vs_fixed_file_info(&wrong_key).is_err());

        // Invalid UTF-8 in RT_MANIFEST
        let mut b = RsrcBuilder::new();
        let root = b.alloc_zeroed(24);
        let name_dir = b.alloc_zeroed(24);
        let lang_dir = b.alloc_zeroed(24);
        let bad_off = b.buf.len();
        b.buf.extend_from_slice(&[0xFF, 0xFE, 0xFD]);
        let de = b.push_data_entry(bad_off as u32, 3, 65001);
        b.write_dir_header(root, 0, 1);
        b.write_dir_entry(
            root + 16,
            RT_MANIFEST,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (name_dir as u32),
        );
        b.write_dir_header(name_dir, 0, 1);
        b.write_dir_entry(
            name_dir + 16,
            1,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (lang_dir as u32),
        );
        b.write_dir_header(lang_dir, 0, 1);
        b.write_dir_entry(lang_dir + 16, 0x0409, de);
        let sz = b.buf.len() as u32;
        assert!(extract_manifest_utf8(&b.buf, 0, sz).is_err());
    }

    #[test]
    fn rejects_diamond_dag_budget_overflow_and_invalid_level_shapes() {
        // 1) Diamond DAG without cycles whose total visited entries exceed MAX_RESOURCE_ENTRIES
        //    Root: 17 entries -> all point to L1 (20 entries) -> all point to L2 (20 entries)
        //    Visited entries = 17 + 17*20 + 17*20*20 > 4096.
        let mut b = RsrcBuilder::new();
        let l0 = b.alloc_zeroed(16 + 17 * 8);
        let l1 = b.alloc_zeroed(16 + 20 * 8);
        let l2 = b.alloc_zeroed(16 + 20 * 8);
        let de = b.push_data_entry(0, 4, 0);
        b.write_dir_header(l0, 0, 17);
        for i in 0..17u32 {
            b.write_dir_entry(
                l0 + 16 + (i as usize) * 8,
                i + 1,
                IMAGE_RESOURCE_DATA_IS_DIRECTORY | (l1 as u32),
            );
        }
        b.write_dir_header(l1, 0, 20);
        for i in 0..20u32 {
            b.write_dir_entry(
                l1 + 16 + (i as usize) * 8,
                i + 1,
                IMAGE_RESOURCE_DATA_IS_DIRECTORY | (l2 as u32),
            );
        }
        b.write_dir_header(l2, 0, 20);
        for i in 0..20u32 {
            b.write_dir_entry(l2 + 16 + (i as usize) * 8, i + 1, de);
        }
        let sz = b.buf.len() as u32;
        assert!(list_resources(&b.buf, 0, sz).is_err());

        // 2) Premature leaf data entry at Level 0 (Type directory)
        let mut leaf_l0 = RsrcBuilder::new();
        let r0 = leaf_l0.alloc_zeroed(24);
        let de0 = leaf_l0.push_data_entry(0, 4, 0);
        leaf_l0.write_dir_header(r0, 0, 1);
        leaf_l0.write_dir_entry(r0 + 16, RT_RCDATA, de0);
        assert!(find_resource(
            &leaf_l0.buf,
            0,
            leaf_l0.buf.len() as u32,
            RT_RCDATA,
            1u32,
            0
        )
        .is_err());
        assert!(list_resource_types(&leaf_l0.buf, 0, leaf_l0.buf.len() as u32).is_err());

        // 3) Unpaired UTF-16 surrogate in resource name string
        let mut bad_utf16 = RsrcBuilder::new();
        let r = bad_utf16.alloc_zeroed(24);
        let str_off = bad_utf16.buf.len();
        bad_utf16.buf.extend_from_slice(&1u16.to_le_bytes()); // length = 1 unit
        bad_utf16.buf.extend_from_slice(&0xD800u16.to_le_bytes()); // lone high surrogate
        let sub = bad_utf16.alloc_zeroed(16);
        bad_utf16.write_dir_header(r, 1, 0);
        bad_utf16.write_dir_entry(
            r + 16,
            IMAGE_RESOURCE_NAME_IS_STRING | (str_off as u32),
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (sub as u32),
        );
        assert!(list_resource_types(&bad_utf16.buf, 0, bad_utf16.buf.len() as u32).is_err());

        // 4) Language entry with ID > 0xFFFF or named string
        let mut bad_lang = RsrcBuilder::new();
        let d0 = bad_lang.alloc_zeroed(24);
        let d1 = bad_lang.alloc_zeroed(24);
        let d2 = bad_lang.alloc_zeroed(24);
        let de_lang = bad_lang.push_data_entry(0, 4, 0);
        bad_lang.write_dir_header(d0, 0, 1);
        bad_lang.write_dir_entry(
            d0 + 16,
            RT_RCDATA,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (d1 as u32),
        );
        bad_lang.write_dir_header(d1, 0, 1);
        bad_lang.write_dir_entry(d1 + 16, 1, IMAGE_RESOURCE_DATA_IS_DIRECTORY | (d2 as u32));
        bad_lang.write_dir_header(d2, 0, 1);
        bad_lang.write_dir_entry(d2 + 16, 0x0001_0409, de_lang);
        assert!(list_resources(&bad_lang.buf, 0, bad_lang.buf.len() as u32).is_err());
    }

    #[test]
    fn empty_resource_name_string_is_accepted() {
        let mut r = RsrcBuilder::new();
        let d0 = r.alloc_zeroed(24);
        let d1 = r.alloc_zeroed(24);
        let d2 = r.alloc_zeroed(24);
        let empty_name = r.alloc_zeroed(2);
        let de = r.push_data_entry(0, 4, 0);
        r.write_dir_header(d0, 0, 1);
        r.write_dir_entry(d0 + 16, 14, IMAGE_RESOURCE_DATA_IS_DIRECTORY | (d1 as u32));
        r.write_dir_header(d1, 1, 0);
        r.write_dir_entry(
            d1 + 16,
            IMAGE_RESOURCE_NAME_IS_STRING | (empty_name as u32),
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (d2 as u32),
        );
        r.write_dir_header(d2, 0, 1);
        r.write_dir_entry(d2 + 16, 0x0409, de);
        let entries = list_resources(&r.buf, 0, r.buf.len() as u32).expect("empty name allowed");
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].res_name, ResourceId::Name(String::new()));
    }
}
