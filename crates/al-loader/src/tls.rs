//! From-scratch PE32+ Static TLS Directory (`DataDirectory[9]`, `IMAGE_TLS_DIRECTORY64`)
//! parser, template extractor, and per-thread TLS slot initializer.
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#the-tls-section

use crate::{read_u32, read_u64, rva_raw_remaining, Pe64Image, IMAGE_DIRECTORY_ENTRY_TLS};
use al_core::{AlError, FlightRecorder};
use std::sync::atomic::{AtomicU32, Ordering};

/// Byte size of `IMAGE_TLS_DIRECTORY64` (40 bytes).
pub const TLS_DIRECTORY64_SIZE: usize = 40;
const MAX_TLS_TEMPLATE_BYTES: usize = 16 * 1024 * 1024;
const MAX_TLS_TOTAL_SLOT_BYTES: usize = 64 * 1024 * 1024;
const MAX_TLS_CALLBACKS: usize = 1024;

/// Parsed `IMAGE_TLS_DIRECTORY64` structure from PE32+ `DataDirectory[9]`.
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#tls-directory-64-bit-pe32
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageTlsDirectory64 {
    pub start_address_of_raw_data: u64,
    pub end_address_of_raw_data: u64,
    pub address_of_index: u64,
    pub address_of_callbacks: u64,
    pub size_of_zero_fill: u32,
    pub characteristics: u32,
}

impl ImageTlsDirectory64 {
    /// Returns the alignment in bytes encoded in bits `[23:20]` of `Characteristics`
    /// (`IMAGE_SCN_ALIGN_*`), defaulting to 16-byte alignment when unspecified.
    #[must_use]
    pub const fn alignment_bytes(&self) -> usize {
        let code = (self.characteristics >> 20) & 0x0F;
        if code == 0 || code > 14 {
            16
        } else {
            1usize << (code - 1)
        }
    }
}

/// Decoded PE32+ TLS Directory (`DataDirectory[9]`) metadata and bounded callback list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedTlsDirectory {
    pub start_address_of_raw_data: u64,
    pub end_address_of_raw_data: u64,
    pub raw_data_size: u64,
    pub address_of_index: u64,
    pub index_rva: Option<u32>,
    pub address_of_callbacks: u64,
    pub size_of_zero_fill: u32,
    pub characteristics: u32,
    pub alignment_bytes: usize,
    pub callback_vas: Vec<u64>,
    pub callback_rvas: Vec<u32>,
}

/// Extracted static TLS initialization blueprint for a parsed PE32+ image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaticTlsPlan {
    pub directory: ImageTlsDirectory64,
    pub template_data: Vec<u8>,
    pub zero_fill_bytes: u32,
    pub index_rva: Option<u32>,
    pub callback_vas: Vec<u64>,
    pub callback_rvas: Vec<u32>,
}

impl StaticTlsPlan {
    /// Total byte size of one thread's TLS slot (`template_data.len() + zero_fill_bytes`).
    #[must_use]
    pub fn total_slot_bytes(&self) -> usize {
        self.template_data
            .len()
            .saturating_add(self.zero_fill_bytes as usize)
    }

    /// Fallibly materializes a fresh per-thread TLS block initialized with `template_data`
    /// followed by `zero_fill_bytes` zeroes, enforcing the 64 MiB slot safety cap.
    pub fn try_materialize_thread_slot(&self) -> Result<Vec<u8>, AlError> {
        let total = self
            .template_data
            .len()
            .checked_add(self.zero_fill_bytes as usize)
            .ok_or_else(|| AlError::parse("pe64::tls", "TLS total slot size overflow"))?;
        if total > MAX_TLS_TOTAL_SLOT_BYTES {
            return Err(AlError::parse(
                "pe64::tls",
                format!(
                    "TLS total slot size {total} exceeds {MAX_TLS_TOTAL_SLOT_BYTES}-byte safety cap"
                ),
            ));
        }
        let mut slot = crate::try_alloc_zeroed(total, "pe64::tls", "TLS thread slot")?;
        slot[..self.template_data.len()].copy_from_slice(&self.template_data);
        Ok(slot)
    }

    /// Materializes a fresh per-thread TLS block initialized with `template_data`
    /// followed by `zero_fill_bytes` zeroes.
    #[must_use]
    pub fn materialize_thread_slot(&self) -> Vec<u8> {
        self.try_materialize_thread_slot().unwrap_or_default()
    }
}

/// From-scratch thread-local slot allocator managing sequential TLS indices.
#[derive(Debug)]
pub struct TlsSlotManager {
    plan: StaticTlsPlan,
    tls_index: u32,
    allocated_slots: AtomicU32,
}

impl TlsSlotManager {
    /// Creates a new manager with the assigned 0-based TLS index for this module.
    #[must_use]
    pub const fn new(plan: StaticTlsPlan, tls_index: u32) -> Self {
        Self {
            plan,
            tls_index,
            allocated_slots: AtomicU32::new(0),
        }
    }

    /// Writes `tls_index` into `AddressOfIndex` inside a mapped `SizeOfImage` buffer.
    pub fn install_index_in_image(&self, mapped_image: &mut [u8]) -> Result<(), AlError> {
        let Some(rva) = self.plan.index_rva else {
            return Ok(());
        };
        let off = rva as usize;
        let end = off
            .checked_add(4)
            .ok_or_else(|| AlError::parse("pe64::tls", "TLS AddressOfIndex RVA overflow"))?;
        let slice = mapped_image.get_mut(off..end).ok_or_else(|| {
            AlError::parse(
                "pe64::tls",
                format!("TLS AddressOfIndex RVA 0x{rva:08x} out of mapped image bounds"),
            )
        })?;
        slice.copy_from_slice(&self.tls_index.to_le_bytes());
        Ok(())
    }

    /// Allocates and initializes a thread's static TLS slot (`template_data` + zero-fill).
    #[must_use]
    pub fn allocate_thread_slot(&self) -> Vec<u8> {
        self.allocated_slots.fetch_add(1, Ordering::Relaxed);
        self.plan.materialize_thread_slot()
    }

    /// Number of per-thread TLS slots created so far.
    #[must_use]
    pub fn allocated_slot_count(&self) -> u32 {
        self.allocated_slots.load(Ordering::Relaxed)
    }

    /// Returns the assigned TLS module index.
    #[must_use]
    pub const fn tls_index(&self) -> u32 {
        self.tls_index
    }
}

/// Parses `DataDirectory[9]` (`IMAGE_DIRECTORY_ENTRY_TLS`) from raw on-disk PE32+ bytes and
/// returns validated TLS metadata and bounded callback RVAs without copying the raw template.
pub fn parse_tls_directory(
    bytes: &[u8],
    pe: &Pe64Image,
) -> Result<Option<DecodedTlsDirectory>, AlError> {
    // Spec: Windows PE loader ignores DataDirectory[9].Size when VirtualAddress != 0
    // and always reads the full 40-byte IMAGE_TLS_DIRECTORY64 if within bounds.
    let Some(dir) = pe
        .optional
        .data_directories
        .get(IMAGE_DIRECTORY_ENTRY_TLS)
        .copied()
        .filter(|d| d.virtual_address != 0)
    else {
        return Ok(None);
    };

    let (off, sec_remaining) =
        rva_raw_remaining(&pe.sections, dir.virtual_address).ok_or_else(|| {
            AlError::parse(
                "pe64::tls",
                format!("TLS directory RVA 0x{:08x} unmapped", dir.virtual_address),
            )
        })?;
    if sec_remaining < TLS_DIRECTORY64_SIZE {
        return Err(AlError::parse(
            "pe64::tls",
            format!(
                "IMAGE_TLS_DIRECTORY64 exceeds containing section raw bounds ({sec_remaining} bytes remaining)"
            ),
        ));
    }
    let dir_end = off
        .checked_add(TLS_DIRECTORY64_SIZE)
        .ok_or_else(|| AlError::parse("pe64::tls", "TLS directory offset overflow"))?;
    if dir_end > bytes.len() {
        return Err(AlError::parse(
            "pe64::tls",
            "IMAGE_TLS_DIRECTORY64 extends past end of buffer",
        ));
    }

    let directory = ImageTlsDirectory64 {
        start_address_of_raw_data: read_u64(bytes, off)?,
        end_address_of_raw_data: read_u64(bytes, off + 8)?,
        address_of_index: read_u64(bytes, off + 16)?,
        address_of_callbacks: read_u64(bytes, off + 24)?,
        size_of_zero_fill: read_u32(bytes, off + 32)?,
        characteristics: read_u32(bytes, off + 36)?,
    };

    let image_base = pe.optional.image_base;
    let image_size = pe.optional.size_of_image;

    let raw_data_size = if directory.start_address_of_raw_data == 0
        && directory.end_address_of_raw_data == 0
    {
        0
    } else {
        if directory.start_address_of_raw_data == 0 {
            return Err(AlError::parse(
                "pe64::tls",
                "TLS StartAddressOfRawData is null while EndAddressOfRawData is non-zero",
            ));
        }
        if directory.end_address_of_raw_data < directory.start_address_of_raw_data {
            return Err(AlError::parse(
                "pe64::tls",
                "TLS EndAddressOfRawData precedes StartAddressOfRawData",
            ));
        }
        let template_len_u64 = directory
            .end_address_of_raw_data
            .saturating_sub(directory.start_address_of_raw_data);
        let template_len = usize::try_from(template_len_u64)
            .map_err(|_| AlError::parse("pe64::tls", "TLS raw template size overflows usize"))?;
        if template_len > MAX_TLS_TEMPLATE_BYTES {
            return Err(AlError::parse(
                "pe64::tls",
                format!("TLS raw template size {template_len} exceeds 16 MiB safety cap"),
            ));
        }
        if template_len > 0 {
            let start_rva = va_to_rva(directory.start_address_of_raw_data, image_base, image_size)?;
            let end_rva = start_rva
                .checked_add(u32::try_from(template_len).map_err(|_| {
                    AlError::parse("pe64::tls", "TLS raw template length exceeds u32")
                })?)
                .ok_or_else(|| AlError::parse("pe64::tls", "TLS raw template RVA overflow"))?;
            if end_rva > image_size {
                return Err(AlError::parse(
                    "pe64::tls",
                    "TLS raw template extends past SizeOfImage",
                ));
            }
            let sec = pe
                .sections
                .iter()
                .find(|s| {
                    start_rva >= s.virtual_address
                        && (start_rva - s.virtual_address) < s.mapped_span()
                })
                .ok_or_else(|| {
                    AlError::parse(
                        "pe64::tls",
                        format!("TLS raw template start RVA 0x{start_rva:08x} unmapped"),
                    )
                })?;
            let delta = u64::from(start_rva - sec.virtual_address);
            if delta.saturating_add(template_len_u64) > u64::from(sec.mapped_span()) {
                return Err(AlError::parse(
                    "pe64::tls",
                    "TLS raw template extends past containing section virtual bounds",
                ));
            }
        }
        template_len_u64
    };

    let index_rva = if directory.address_of_index == 0 {
        None
    } else {
        let rva = va_to_rva(directory.address_of_index, image_base, image_size)?;
        if !matches!(rva.checked_add(4), Some(end) if end <= image_size) {
            return Err(AlError::parse(
                "pe64::tls",
                format!("TLS AddressOfIndex RVA 0x{rva:08x} extends past SizeOfImage"),
            ));
        }
        Some(rva)
    };

    let mut callback_vas = Vec::new();
    let mut callback_rvas = Vec::new();
    if directory.address_of_callbacks != 0 {
        let cb_table_rva = va_to_rva(directory.address_of_callbacks, image_base, image_size)?;
        let (base_cb_off, cb_sec_remaining) = rva_raw_remaining(&pe.sections, cb_table_rva)
            .ok_or_else(|| {
                AlError::parse(
                    "pe64::tls",
                    format!("TLS callback table RVA 0x{cb_table_rva:08x} unmapped"),
                )
            })?;
        let cb_max_bytes = cb_sec_remaining.min(bytes.len().saturating_sub(base_cb_off));
        let cb_limit_end = base_cb_off
            .checked_add(cb_max_bytes)
            .ok_or_else(|| AlError::parse("pe64::tls", "TLS callback table offset overflow"))?;
        let mut cb_off = base_cb_off;
        let mut terminated = false;
        for _ in 0..MAX_TLS_CALLBACKS {
            let cb_end = cb_off
                .checked_add(8)
                .ok_or_else(|| AlError::parse("pe64::tls", "TLS callback table offset overflow"))?;
            if cb_end > cb_limit_end {
                return Err(AlError::parse(
                    "pe64::tls",
                    "TLS callback table extends past section or buffer bounds",
                ));
            }
            let cb_va = read_u64(bytes, cb_off)?;
            if cb_va == 0 {
                terminated = true;
                break;
            }
            let cb_rva = va_to_rva(cb_va, image_base, image_size)?;
            callback_vas.push(cb_va);
            callback_rvas.push(cb_rva);
            cb_off = cb_end;
        }
        if !terminated {
            return Err(AlError::parse(
                "pe64::tls",
                format!(
                    "TLS callback table exceeded safety cap ({MAX_TLS_CALLBACKS}) without terminator"
                ),
            ));
        }
    }

    let total_slot_bytes = (raw_data_size as usize)
        .checked_add(directory.size_of_zero_fill as usize)
        .ok_or_else(|| AlError::parse("pe64::tls", "TLS total slot size overflow"))?;
    if total_slot_bytes > MAX_TLS_TOTAL_SLOT_BYTES {
        return Err(AlError::parse(
            "pe64::tls",
            format!("TLS total slot size {total_slot_bytes} exceeds 64 MiB safety cap"),
        ));
    }

    Ok(Some(DecodedTlsDirectory {
        start_address_of_raw_data: directory.start_address_of_raw_data,
        end_address_of_raw_data: directory.end_address_of_raw_data,
        raw_data_size,
        address_of_index: directory.address_of_index,
        index_rva,
        address_of_callbacks: directory.address_of_callbacks,
        size_of_zero_fill: directory.size_of_zero_fill,
        characteristics: directory.characteristics,
        alignment_bytes: directory.alignment_bytes(),
        callback_vas,
        callback_rvas,
    }))
}

/// Parses `DataDirectory[9]` (`IMAGE_DIRECTORY_ENTRY_TLS`) from a relocated flat `SizeOfImage`
/// mapped buffer and returns validated TLS metadata and bounded callback RVAs.
pub fn parse_tls_directory_from_mapped(
    mapped: &[u8],
    pe: &Pe64Image,
    actual_base: u64,
) -> Result<Option<DecodedTlsDirectory>, AlError> {
    let Some(plan) = parse_static_tls_from_mapped(mapped, pe, actual_base, None)? else {
        return Ok(None);
    };
    let raw_data_size = plan.template_data.len() as u64;
    Ok(Some(DecodedTlsDirectory {
        start_address_of_raw_data: plan.directory.start_address_of_raw_data,
        end_address_of_raw_data: plan.directory.end_address_of_raw_data,
        raw_data_size,
        address_of_index: plan.directory.address_of_index,
        index_rva: plan.index_rva,
        address_of_callbacks: plan.directory.address_of_callbacks,
        size_of_zero_fill: plan.zero_fill_bytes,
        characteristics: plan.directory.characteristics,
        alignment_bytes: plan.directory.alignment_bytes(),
        callback_vas: plan.callback_vas,
        callback_rvas: plan.callback_rvas,
    }))
}

/// Parses `DataDirectory[9]` (`IMAGE_DIRECTORY_ENTRY_TLS`) if present and extracts
/// the static TLS initialization template and callback table.
pub fn parse_static_tls(
    bytes: &[u8],
    pe: &Pe64Image,
    recorder: Option<&FlightRecorder>,
) -> Result<Option<StaticTlsPlan>, AlError> {
    // Spec: Windows PE loader ignores DataDirectory[9].Size when VirtualAddress != 0
    // and always reads the full 40-byte IMAGE_TLS_DIRECTORY64 if within bounds.
    let Some(dir) = pe
        .optional
        .data_directories
        .get(IMAGE_DIRECTORY_ENTRY_TLS)
        .copied()
        .filter(|d| d.virtual_address != 0)
    else {
        return Ok(None);
    };

    let (off, sec_remaining) =
        rva_raw_remaining(&pe.sections, dir.virtual_address).ok_or_else(|| {
            AlError::parse(
                "pe64::tls",
                format!("TLS directory RVA 0x{:08x} unmapped", dir.virtual_address),
            )
        })?;
    if sec_remaining < TLS_DIRECTORY64_SIZE {
        return Err(AlError::parse(
            "pe64::tls",
            format!(
                "IMAGE_TLS_DIRECTORY64 exceeds containing section raw bounds ({sec_remaining} bytes remaining)"
            ),
        ));
    }

    let dir_end = off
        .checked_add(TLS_DIRECTORY64_SIZE)
        .ok_or_else(|| AlError::parse("pe64::tls", "TLS directory offset overflow"))?;
    if dir_end > bytes.len() {
        return Err(AlError::parse(
            "pe64::tls",
            "IMAGE_TLS_DIRECTORY64 extends past end of buffer",
        ));
    }

    let directory = ImageTlsDirectory64 {
        start_address_of_raw_data: read_u64(bytes, off)?,
        end_address_of_raw_data: read_u64(bytes, off + 8)?,
        address_of_index: read_u64(bytes, off + 16)?,
        address_of_callbacks: read_u64(bytes, off + 24)?,
        size_of_zero_fill: read_u32(bytes, off + 32)?,
        characteristics: read_u32(bytes, off + 36)?,
    };

    let image_base = pe.optional.image_base;
    let image_size = pe.optional.size_of_image;

    let template_data = if directory.start_address_of_raw_data == 0
        && directory.end_address_of_raw_data == 0
    {
        Vec::new()
    } else {
        if directory.start_address_of_raw_data == 0 {
            return Err(AlError::parse(
                "pe64::tls",
                "TLS StartAddressOfRawData is null while EndAddressOfRawData is non-zero",
            ));
        }
        if directory.end_address_of_raw_data < directory.start_address_of_raw_data {
            return Err(AlError::parse(
                "pe64::tls",
                "TLS EndAddressOfRawData precedes StartAddressOfRawData",
            ));
        }
        let template_len_u64 = directory
            .end_address_of_raw_data
            .saturating_sub(directory.start_address_of_raw_data);
        let template_len = usize::try_from(template_len_u64)
            .map_err(|_| AlError::parse("pe64::tls", "TLS raw template size overflows usize"))?;
        if template_len > MAX_TLS_TEMPLATE_BYTES {
            return Err(AlError::parse(
                "pe64::tls",
                format!("TLS raw template size {template_len} exceeds 16 MiB safety cap"),
            ));
        }
        if template_len == 0 {
            Vec::new()
        } else {
            let start_rva = va_to_rva(directory.start_address_of_raw_data, image_base, image_size)?;
            let end_rva = start_rva
                .checked_add(u32::try_from(template_len).map_err(|_| {
                    AlError::parse("pe64::tls", "TLS raw template length exceeds u32")
                })?)
                .ok_or_else(|| AlError::parse("pe64::tls", "TLS raw template RVA overflow"))?;
            if end_rva > image_size {
                return Err(AlError::parse(
                    "pe64::tls",
                    "TLS raw template extends past SizeOfImage",
                ));
            }
            let sec = pe
                .sections
                .iter()
                .find(|s| {
                    start_rva >= s.virtual_address
                        && (start_rva - s.virtual_address) < s.mapped_span()
                })
                .ok_or_else(|| {
                    AlError::parse(
                        "pe64::tls",
                        format!("TLS raw template start RVA 0x{start_rva:08x} unmapped"),
                    )
                })?;
            // Spec: PE/COFF `.tls` virtual tail beyond `SizeOfRawData` is zero-initialized.
            let delta = start_rva - sec.virtual_address;
            if u64::from(delta).saturating_add(template_len_u64) > u64::from(sec.mapped_span()) {
                return Err(AlError::parse(
                    "pe64::tls",
                    "TLS raw template extends past containing section virtual bounds",
                ));
            }
            let raw_slice = if sec.pointer_to_raw_data != 0 && delta < sec.size_of_raw_data {
                let avail_raw = (sec.size_of_raw_data - delta) as usize;
                let copy_len = template_len.min(avail_raw);
                let start_off = sec.pointer_to_raw_data.checked_add(delta).ok_or_else(|| {
                    AlError::parse("pe64::tls", "TLS raw template file offset overflow")
                })? as usize;
                let end_off = start_off.checked_add(copy_len).ok_or_else(|| {
                    AlError::parse("pe64::tls", "TLS raw template file offset overflow")
                })?;
                Some(bytes.get(start_off..end_off).ok_or_else(|| {
                    AlError::parse("pe64::tls", "TLS raw template extends past end of buffer")
                })?)
            } else {
                None
            };
            let mut buf = crate::try_alloc_zeroed(template_len, "pe64::tls", "TLS template")?;
            if let Some(slice) = raw_slice {
                buf[..slice.len()].copy_from_slice(slice);
            }
            buf
        }
    };

    let index_rva = if directory.address_of_index == 0 {
        None
    } else {
        let rva = va_to_rva(directory.address_of_index, image_base, image_size)?;
        if !matches!(rva.checked_add(4), Some(end) if end <= image_size) {
            return Err(AlError::parse(
                "pe64::tls",
                format!("TLS AddressOfIndex RVA 0x{rva:08x} extends past SizeOfImage"),
            ));
        }
        Some(rva)
    };

    let mut callback_vas = Vec::new();
    let mut callback_rvas = Vec::new();
    if directory.address_of_callbacks != 0 {
        let cb_table_rva = va_to_rva(directory.address_of_callbacks, image_base, image_size)?;
        let (base_cb_off, cb_sec_remaining) = rva_raw_remaining(&pe.sections, cb_table_rva)
            .ok_or_else(|| {
                AlError::parse(
                    "pe64::tls",
                    format!("TLS callback table RVA 0x{cb_table_rva:08x} unmapped"),
                )
            })?;
        let cb_max_bytes = cb_sec_remaining.min(bytes.len().saturating_sub(base_cb_off));
        let cb_limit_end = base_cb_off
            .checked_add(cb_max_bytes)
            .ok_or_else(|| AlError::parse("pe64::tls", "TLS callback table offset overflow"))?;
        let mut cb_off = base_cb_off;
        let mut terminated = false;
        for _ in 0..MAX_TLS_CALLBACKS {
            let cb_end = cb_off
                .checked_add(8)
                .ok_or_else(|| AlError::parse("pe64::tls", "TLS callback table offset overflow"))?;
            if cb_end > cb_limit_end {
                return Err(AlError::parse(
                    "pe64::tls",
                    "TLS callback table extends past section or buffer bounds",
                ));
            }
            let cb_va = read_u64(bytes, cb_off)?;
            if cb_va == 0 {
                terminated = true;
                break;
            }
            let cb_rva = va_to_rva(cb_va, image_base, image_size)?;
            callback_vas.push(cb_va);
            callback_rvas.push(cb_rva);
            cb_off = cb_end;
        }
        if !terminated {
            return Err(AlError::parse(
                "pe64::tls",
                format!("TLS callback table exceeded safety cap ({MAX_TLS_CALLBACKS}) without terminator"),
            ));
        }
    }

    let total_slot_bytes = template_data
        .len()
        .checked_add(directory.size_of_zero_fill as usize)
        .ok_or_else(|| AlError::parse("pe64::tls", "TLS total slot size overflow"))?;
    if total_slot_bytes > MAX_TLS_TOTAL_SLOT_BYTES {
        return Err(AlError::parse(
            "pe64::tls",
            format!("TLS total slot size {total_slot_bytes} exceeds 64 MiB safety cap"),
        ));
    }

    let plan = StaticTlsPlan {
        directory,
        template_data,
        zero_fill_bytes: directory.size_of_zero_fill,
        index_rva,
        callback_vas,
        callback_rvas,
    };

    if let Some(rec) = recorder {
        rec.record_static_tls(
            plan.template_data.len() as u64,
            u64::from(plan.zero_fill_bytes),
            plan.callback_rvas.len() as u64,
        );
    }

    Ok(Some(plan))
}

/// Parses `DataDirectory[9]` (`IMAGE_DIRECTORY_ENTRY_TLS`) from a **relocated** flat
/// `SizeOfImage`-sized mapped PE buffer loaded at `actual_base`.
///
/// Unlike [`parse_static_tls`], reading post-relocation from `mapped` preserves pointers
/// inside the TLS template and `AddressOfCallBacks` that were patched by `.reloc`.
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#the-tls-section
pub fn parse_static_tls_from_mapped(
    mapped: &[u8],
    pe: &Pe64Image,
    actual_base: u64,
    recorder: Option<&FlightRecorder>,
) -> Result<Option<StaticTlsPlan>, AlError> {
    // Spec: Windows PE loader ignores DataDirectory[9].Size when VirtualAddress != 0
    // and always reads the full 40-byte IMAGE_TLS_DIRECTORY64 if within bounds.
    let Some(dir) = pe
        .optional
        .data_directories
        .get(IMAGE_DIRECTORY_ENTRY_TLS)
        .copied()
        .filter(|d| d.virtual_address != 0)
    else {
        return Ok(None);
    };

    let image_size = pe.optional.size_of_image;
    let off = dir.virtual_address as usize;
    let dir_end = off
        .checked_add(TLS_DIRECTORY64_SIZE)
        .ok_or_else(|| AlError::parse("pe64::tls", "TLS directory RVA overflow"))?;
    if dir_end > mapped.len() || dir_end > (image_size as usize) {
        return Err(AlError::parse(
            "pe64::tls",
            "IMAGE_TLS_DIRECTORY64 extends past mapped image bounds",
        ));
    }

    let directory = ImageTlsDirectory64 {
        start_address_of_raw_data: read_u64(mapped, off)?,
        end_address_of_raw_data: read_u64(mapped, off + 8)?,
        address_of_index: read_u64(mapped, off + 16)?,
        address_of_callbacks: read_u64(mapped, off + 24)?,
        size_of_zero_fill: read_u32(mapped, off + 32)?,
        characteristics: read_u32(mapped, off + 36)?,
    };

    let va_to_mapped_rva = |va: u64| -> Result<u32, AlError> {
        va_to_rva(va, actual_base, image_size)
            .or_else(|_| va_to_rva(va, pe.optional.image_base, image_size))
    };

    let template_data = if directory.start_address_of_raw_data == 0
        && directory.end_address_of_raw_data == 0
    {
        Vec::new()
    } else {
        if directory.start_address_of_raw_data == 0 {
            return Err(AlError::parse(
                "pe64::tls",
                "TLS StartAddressOfRawData is null while EndAddressOfRawData is non-zero",
            ));
        }
        if directory.end_address_of_raw_data < directory.start_address_of_raw_data {
            return Err(AlError::parse(
                "pe64::tls",
                "TLS EndAddressOfRawData precedes StartAddressOfRawData",
            ));
        }
        let template_len_u64 = directory
            .end_address_of_raw_data
            .saturating_sub(directory.start_address_of_raw_data);
        let template_len = usize::try_from(template_len_u64)
            .map_err(|_| AlError::parse("pe64::tls", "TLS raw template size overflows usize"))?;
        if template_len > MAX_TLS_TEMPLATE_BYTES {
            return Err(AlError::parse(
                "pe64::tls",
                format!("TLS raw template size {template_len} exceeds 16 MiB safety cap"),
            ));
        }
        if template_len == 0 {
            Vec::new()
        } else {
            let start_rva = va_to_mapped_rva(directory.start_address_of_raw_data)? as usize;
            let end_rva = start_rva
                .checked_add(template_len)
                .ok_or_else(|| AlError::parse("pe64::tls", "TLS raw template RVA overflow"))?;
            if end_rva > (image_size as usize) {
                return Err(AlError::parse(
                    "pe64::tls",
                    "TLS raw template extends past SizeOfImage",
                ));
            }
            let slice = mapped.get(start_rva..end_rva).ok_or_else(|| {
                AlError::parse("pe64::tls", "TLS raw template extends past mapped image")
            })?;
            let mut buf = crate::try_alloc_zeroed(template_len, "pe64::tls", "TLS template")?;
            buf.copy_from_slice(slice);
            buf
        }
    };

    let index_rva = if directory.address_of_index == 0 {
        None
    } else {
        let rva = va_to_mapped_rva(directory.address_of_index)?;
        if !matches!(
            rva.checked_add(4),
            Some(end) if end <= image_size && (end as usize) <= mapped.len()
        ) {
            return Err(AlError::parse(
                "pe64::tls",
                format!("TLS AddressOfIndex RVA 0x{rva:08x} extends past mapped image bounds"),
            ));
        }
        Some(rva)
    };

    let mut callback_vas = Vec::new();
    let mut callback_rvas = Vec::new();
    if directory.address_of_callbacks != 0 {
        let cb_limit = mapped.len().min(image_size as usize);
        let mut cb_off = va_to_mapped_rva(directory.address_of_callbacks)? as usize;
        let mut terminated = false;
        for _ in 0..MAX_TLS_CALLBACKS {
            let cb_end = cb_off
                .checked_add(8)
                .ok_or_else(|| AlError::parse("pe64::tls", "TLS callback table offset overflow"))?;
            if cb_end > cb_limit {
                return Err(AlError::parse(
                    "pe64::tls",
                    "TLS callback table extends past mapped image bounds",
                ));
            }
            let cb_va = read_u64(mapped, cb_off)?;
            if cb_va == 0 {
                terminated = true;
                break;
            }
            let cb_rva = va_to_mapped_rva(cb_va)?;
            let resolved_va = actual_base
                .checked_add(u64::from(cb_rva))
                .ok_or_else(|| AlError::parse("pe64::tls", "TLS callback VA overflow"))?;
            callback_vas.push(resolved_va);
            callback_rvas.push(cb_rva);
            cb_off = cb_end;
        }
        if !terminated {
            return Err(AlError::parse(
                "pe64::tls",
                format!("TLS callback table exceeded safety cap ({MAX_TLS_CALLBACKS}) without terminator"),
            ));
        }
    }

    let total_slot_bytes = template_data
        .len()
        .checked_add(directory.size_of_zero_fill as usize)
        .ok_or_else(|| AlError::parse("pe64::tls", "TLS total slot size overflow"))?;
    if total_slot_bytes > MAX_TLS_TOTAL_SLOT_BYTES {
        return Err(AlError::parse(
            "pe64::tls",
            format!("TLS total slot size {total_slot_bytes} exceeds 64 MiB safety cap"),
        ));
    }

    let plan = StaticTlsPlan {
        directory,
        template_data,
        zero_fill_bytes: directory.size_of_zero_fill,
        index_rva,
        callback_vas,
        callback_rvas,
    };

    if let Some(rec) = recorder {
        rec.record_static_tls(
            plan.template_data.len() as u64,
            u64::from(plan.zero_fill_bytes),
            plan.callback_rvas.len() as u64,
        );
    }

    Ok(Some(plan))
}

fn va_to_rva(va: u64, image_base: u64, size_of_image: u32) -> Result<u32, AlError> {
    let delta = va.checked_sub(image_base).ok_or_else(|| {
        AlError::parse(
            "pe64::tls",
            format!("TLS VA 0x{va:016x} below ImageBase 0x{image_base:016x}"),
        )
    })?;
    let rva = u32::try_from(delta).map_err(|_| {
        AlError::parse(
            "pe64::tls",
            format!("TLS VA 0x{va:016x} exceeds 32-bit RVA"),
        )
    })?;
    if rva >= size_of_image {
        return Err(AlError::parse(
            "pe64::tls",
            format!("TLS RVA 0x{rva:08x} exceeds SizeOfImage 0x{size_of_image:08x}"),
        ));
    }
    Ok(rva)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{build_synthetic_pe64_with_extras, write_u64};
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};

    #[test]
    fn parses_static_tls_template_callbacks_and_initializes_thread_slots() {
        let bytes = build_synthetic_pe64_with_extras();
        let pe = Pe64Image::parse(&bytes).unwrap();
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "tls-test",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));

        let plan = parse_static_tls(&bytes, &pe, Some(&rec))
            .expect("TLS parses cleanly")
            .expect("TLS directory is present");

        assert_eq!(plan.template_data, b"AL_TLS_INIT\0\0\0\0\0");
        assert_eq!(plan.zero_fill_bytes, 32);
        assert_eq!(plan.total_slot_bytes(), 48);
        assert_eq!(plan.callback_rvas, vec![0x1010, 0x1020]);
        assert_eq!(plan.index_rva, Some(0x2140));
        assert_eq!(plan.directory.alignment_bytes(), 16);

        let mgr = TlsSlotManager::new(plan, 7);
        let mut mapped = vec![0u8; pe.optional.size_of_image as usize];
        mgr.install_index_in_image(&mut mapped).unwrap();
        let idx_val = u32::from_le_bytes(mapped[0x2140..0x2144].try_into().unwrap());
        assert_eq!(idx_val, 7);

        let slot_a = mgr.allocate_thread_slot();
        let slot_b = mgr.allocate_thread_slot();
        assert_eq!(slot_a.len(), 48);
        assert_eq!(&slot_a[..16], b"AL_TLS_INIT\0\0\0\0\0");
        assert!(slot_a[16..].iter().all(|&b| b == 0));
        assert_eq!(slot_a, slot_b);
        assert_eq!(mgr.allocated_slot_count(), 2);

        let snap = rec.snapshot(8);
        assert_eq!(snap.loader.static_tls_template_bytes, 16);
        assert_eq!(snap.loader.static_tls_zero_fill_bytes, 32);
        assert_eq!(snap.loader.static_tls_callbacks_count, 2);
    }

    #[test]
    fn rejects_inverted_tls_template_range() {
        let mut bytes = build_synthetic_pe64_with_extras();
        let pe = Pe64Image::parse(&bytes).unwrap();
        let tls_dir = pe
            .optional
            .data_directories
            .get(IMAGE_DIRECTORY_ENTRY_TLS)
            .unwrap();
        let off = pe.rva_to_file_offset(tls_dir.virtual_address).unwrap();
        // Set end_address_of_raw_data < start_address_of_raw_data
        let start_va = read_u64(&bytes, off).unwrap();
        write_u64(&mut bytes, off + 8, start_va - 4);
        assert!(parse_static_tls(&bytes, &pe, None).is_err());
    }

    #[test]
    fn parses_tls_directory_with_short_or_zero_size_when_in_bounds() {
        let bytes = build_synthetic_pe64_with_extras();
        let base_pe = Pe64Image::parse(&bytes).unwrap();
        let mapped = base_pe.map_image_buffer(&bytes, None).unwrap();
        let image_base = base_pe.optional.image_base;

        for reported_size in [24u32, 0u32, 40u32] {
            let mut pe = base_pe.clone();
            pe.optional.data_directories[IMAGE_DIRECTORY_ENTRY_TLS].size = reported_size;

            let decoded = parse_tls_directory(&bytes, &pe)
                .unwrap_or_else(|e| {
                    panic!("parse_tls_directory failed for size {reported_size}: {e}")
                })
                .expect("TLS directory should be present when VA != 0");
            assert_eq!(decoded.raw_data_size, 16);
            assert_eq!(decoded.size_of_zero_fill, 32);
            assert_eq!(decoded.alignment_bytes, 16);
            assert_eq!(decoded.callback_rvas, vec![0x1010, 0x1020]);

            let plan = parse_static_tls(&bytes, &pe, None)
                .unwrap_or_else(|e| panic!("parse_static_tls failed for size {reported_size}: {e}"))
                .expect("TLS plan should be present when VA != 0");
            assert_eq!(plan.template_data, b"AL_TLS_INIT\0\0\0\0\0");
            assert_eq!(plan.zero_fill_bytes, 32);
            assert_eq!(plan.callback_rvas, vec![0x1010, 0x1020]);

            let mapped_plan = parse_static_tls_from_mapped(&mapped, &pe, image_base, None)
                .unwrap_or_else(|e| {
                    panic!("parse_static_tls_from_mapped failed for size {reported_size}: {e}")
                })
                .expect("mapped TLS plan should be present when VA != 0");
            assert_eq!(mapped_plan.template_data, b"AL_TLS_INIT\0\0\0\0\0");
            assert_eq!(mapped_plan.zero_fill_bytes, 32);
            assert_eq!(mapped_plan.callback_rvas, vec![0x1010, 0x1020]);
        }
    }

    #[test]
    fn rejects_short_size_tls_directory_when_truncated_out_of_bounds() {
        let bytes = build_synthetic_pe64_with_extras();
        let base_pe = Pe64Image::parse(&bytes).unwrap();
        let mapped = base_pe.map_image_buffer(&bytes, None).unwrap();
        let image_base = base_pe.optional.image_base;

        let tls_dir = base_pe.optional.data_directories[IMAGE_DIRECTORY_ENTRY_TLS];
        let tls_sec = base_pe
            .sections
            .iter()
            .find(|s| {
                tls_dir.virtual_address >= s.virtual_address
                    && tls_dir.virtual_address
                        < s.virtual_address.saturating_add(s.size_of_raw_data)
            })
            .expect("TLS directory is inside a section");
        let sec_end_rva = tls_sec.virtual_address + tls_sec.size_of_raw_data;

        // Only 24 bytes remaining in section raw data (40-byte read must be rejected).
        let mut pe_sec_oob = base_pe.clone();
        pe_sec_oob.optional.data_directories[IMAGE_DIRECTORY_ENTRY_TLS].virtual_address =
            sec_end_rva - 24;
        pe_sec_oob.optional.data_directories[IMAGE_DIRECTORY_ENTRY_TLS].size = 24;
        assert!(parse_tls_directory(&bytes, &pe_sec_oob).is_err());
        assert!(parse_static_tls(&bytes, &pe_sec_oob, None).is_err());

        // Only 24 bytes remaining in file buffer even if section claims enough raw bytes.
        let tls_off = base_pe.rva_to_file_offset(tls_dir.virtual_address).unwrap();
        let truncated_bytes = &bytes[..tls_off + 24];
        let mut pe_file_oob = base_pe.clone();
        pe_file_oob.optional.data_directories[IMAGE_DIRECTORY_ENTRY_TLS].size = 24;
        assert!(parse_tls_directory(truncated_bytes, &pe_file_oob).is_err());
        assert!(parse_static_tls(truncated_bytes, &pe_file_oob, None).is_err());

        // Only 24 bytes remaining in mapped image.
        let mut pe_mapped_oob = base_pe.clone();
        pe_mapped_oob.optional.data_directories[IMAGE_DIRECTORY_ENTRY_TLS].virtual_address =
            base_pe.optional.size_of_image - 24;
        pe_mapped_oob.optional.data_directories[IMAGE_DIRECTORY_ENTRY_TLS].size = 24;
        assert!(parse_static_tls_from_mapped(&mapped, &pe_mapped_oob, image_base, None).is_err());
    }

    #[test]
    fn returns_none_when_tls_virtual_address_is_zero() {
        let bytes = build_synthetic_pe64_with_extras();
        let base_pe = Pe64Image::parse(&bytes).unwrap();
        let mapped = base_pe.map_image_buffer(&bytes, None).unwrap();
        let image_base = base_pe.optional.image_base;

        for reported_size in [0u32, 24u32, 40u32] {
            let mut pe = base_pe.clone();
            pe.optional.data_directories[IMAGE_DIRECTORY_ENTRY_TLS].virtual_address = 0;
            pe.optional.data_directories[IMAGE_DIRECTORY_ENTRY_TLS].size = reported_size;
            assert!(parse_tls_directory(&bytes, &pe).unwrap().is_none());
            assert!(parse_static_tls(&bytes, &pe, None).unwrap().is_none());
            assert!(parse_static_tls_from_mapped(&mapped, &pe, image_base, None)
                .unwrap()
                .is_none());
        }
    }
}
