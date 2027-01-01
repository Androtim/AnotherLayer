//! From-scratch PE32+ Static TLS Directory (`DataDirectory[9]`, `IMAGE_TLS_DIRECTORY64`)
//! parser, template extractor, and per-thread TLS slot initializer.
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#the-tls-section

use crate::pdata_isa::{decode_x64_instruction_len, RuntimeFunction};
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

const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const TEB_TLS_POINTER_OFFSET: u32 = 0x58;

/// Summary of `gs:[0x58]` static TLS Slot-0 redirection applied to a mapped PE64 image.
///
/// Windows `.exe` binaries compiled with `local-exec` static TLS emit both `_tls_index`-indexed
/// loads (`mov eax, [_tls_index]; mov rdx, gs:[0x58]; mov rax, [rdx + rax*8]`) and hardcoded
/// Slot-0 loads (`mov reg, gs:[0x58]; mov reg, [reg]`). When a host runner manually maps the
/// guest executable, the OS loader reserves `gs:[0x58][0]` for the host process and assigns the
/// guest a non-zero slot `K`.
///
/// Setting the guest's `_tls_index` to `0` and rewriting each guest `mov r64, gs:[0x58]` to call
/// a shared per-GPR stub returning `gs:[0x58] + K*8` makes both access forms resolve to the exact
/// same OS-managed per-thread guest TLS block on every thread (main, worker, threadpool, and TLS
/// callbacks) without touching host `slot[0]` (`std::thread_local!` or `LdrShutdownThread`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TlsSlot0RewriteReport {
    pub guest_tls_index: u32,
    pub sites_rewritten: usize,
    pub stub_bytes_written: usize,
    pub distinct_gprs: usize,
}

/// Builds a flag-preserving x86-64 trampoline stub that loads `&TEB.ThreadLocalStoragePointer[slot_index]`
/// into `dst_reg` (`0..16`, excluding `4` = `rsp`) and returns via `ret`.
///
/// Machine code emitted (17 bytes, or 18 bytes for `r12`):
/// - `mov rA, qword ptr gs:[0x58]` (9 bytes)
/// - `lea rA, [rA + slot_index * 8]` (7 bytes, or 8 bytes for `r12`; preserves all `RFLAGS`)
/// - `ret` (1 byte)
pub fn build_tls_slot0_trampoline_stub(dst_reg: u8, slot_index: u32) -> Result<Vec<u8>, AlError> {
    if dst_reg >= 16 || dst_reg == 4 {
        return Err(AlError::invalid_input(
            "pe64::tls",
            format!("invalid TLS trampoline destination GPR {dst_reg}"),
        ));
    }
    let byte_offset_i64 = i64::from(slot_index)
        .checked_mul(8)
        .ok_or_else(|| AlError::invalid_input("pe64::tls", "TLS slot byte offset overflow"))?;
    let disp32 = i32::try_from(byte_offset_i64).map_err(|_| {
        AlError::invalid_input(
            "pe64::tls",
            format!("TLS slot index {slot_index} byte offset exceeds i32"),
        )
    })?;

    let hi = dst_reg >> 3;
    let lo = dst_reg & 0x07;
    let mut stub = Vec::with_capacity(18);

    // mov rA, qword ptr gs:[0x58]
    stub.push(0x65);
    stub.push(0x48 | (hi << 2)); // REX.W | REX.R
    stub.push(0x8B);
    stub.push((lo << 3) | 0x04); // ModRM: mod=00, reg=lo, rm=100 (SIB)
    stub.push(0x25); // SIB: scale=0, index=4 (none), base=5 (disp32)
    stub.extend_from_slice(&TEB_TLS_POINTER_OFFSET.to_le_bytes());

    // lea rA, [rA + disp32] (preserves RFLAGS)
    stub.push(0x48 | (hi << 2) | hi); // REX.W | REX.R | REX.B
    stub.push(0x8D);
    stub.push(0x80 | (lo << 3) | lo); // ModRM: mod=10 (disp32), reg=lo, rm=lo
    if lo == 4 {
        // r12 (rm=4) requires SIB byte 0x24 (index=none, base=r12).
        stub.push(0x24);
    }
    stub.extend_from_slice(&disp32.to_le_bytes());

    // ret
    stub.push(0xC3);
    Ok(stub)
}

/// Matches an x86-64 `mov r64, qword ptr gs:[0x58]` instruction at `bytes[0..]` and returns
/// `(insn_len, dst_reg)` if matched (excluding `rsp` as a sanity guard).
#[must_use]
fn match_mov_r64_gs_58(bytes: &[u8]) -> Option<(usize, u8)> {
    // Form 1 (9 bytes): 65 (48|4C) 8B [mod=00, rm=100] 25 58 00 00 00
    if bytes.len() >= 9
        && bytes[0] == 0x65
        && (bytes[1] == 0x48 || bytes[1] == 0x4C)
        && bytes[2] == 0x8B
        && (bytes[3] & 0xC7) == 0x04
        && bytes[4] == 0x25
        && bytes[5..9] == TEB_TLS_POINTER_OFFSET.to_le_bytes()
    {
        let hi = (bytes[1] >> 2) & 1;
        let lo = (bytes[3] >> 3) & 0x07;
        let dst_reg = (hi << 3) | lo;
        if dst_reg != 4 {
            return Some((9, dst_reg));
        }
    }

    // Form 2 (11 bytes): 65 48 A1 58 00 00 00 00 00 00 00 (mov rax, gs:[moffs64])
    if bytes.len() >= 11
        && bytes[0] == 0x65
        && bytes[1] == 0x48
        && bytes[2] == 0xA1
        && bytes[3..11] == u64::from(TEB_TLS_POINTER_OFFSET).to_le_bytes()
    {
        return Some((11, 0));
    }

    None
}

/// Rewrites all `mov r64, qword ptr gs:[0x58]` sites across executable sections of a mapped PE64
/// image (both inside `.pdata` functions and non-`.pdata` leaf functions) to call shared per-GPR
/// stubs placed at `trampoline_base_rva` that return `&TEB.ThreadLocalStoragePointer[guest_tls_index]`.
///
/// Must be called while the mapped image (including its executable trampoline tail) is still
/// writable (`PAGE_READWRITE`) and before `finalize_wx_protections`.
pub fn rewrite_guest_tls_slot0_in_mapped_image(
    mapped_with_tail: &mut [u8],
    pe: &Pe64Image,
    runtime_functions: &[RuntimeFunction],
    guest_tls_index: u32,
    trampoline_base_rva: u32,
) -> Result<TlsSlot0RewriteReport, AlError> {
    if guest_tls_index == 0 {
        return Ok(TlsSlot0RewriteReport {
            guest_tls_index: 0,
            sites_rewritten: 0,
            stub_bytes_written: 0,
            distinct_gprs: 0,
        });
    }

    let image_limit = (pe.optional.size_of_image as usize).min(mapped_with_tail.len());
    let tramp_base = trampoline_base_rva as usize;
    if tramp_base > mapped_with_tail.len() {
        return Err(AlError::invalid_input(
            "pe64::tls",
            format!(
                "TLS trampoline base RVA 0x{trampoline_base_rva:08x} exceeds mapped buffer ({})",
                mapped_with_tail.len()
            ),
        ));
    }

    // Merge `.pdata` ranges so instructions inside registered functions are walked strictly at
    // decoded x86-64 boundaries.
    let mut pdata_ranges: Vec<(usize, usize)> = runtime_functions
        .iter()
        .filter(|rf| rf.end_rva > rf.begin_rva)
        .map(|rf| (rf.begin_rva as usize, rf.end_rva as usize))
        .collect();
    pdata_ranges.sort_unstable();
    let mut merged_pdata: Vec<(usize, usize)> = Vec::with_capacity(pdata_ranges.len());
    for (b, e) in pdata_ranges {
        if let Some(last) = merged_pdata.last_mut() {
            if b <= last.1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged_pdata.push((b, e));
    }

    let mut sites: Vec<(u32, usize, u8)> = Vec::new();

    for sec in &pe.sections {
        if (sec.characteristics & IMAGE_SCN_MEM_EXECUTE) == 0 {
            continue;
        }
        let sec_start = (sec.virtual_address as usize).min(image_limit);
        let sec_end = sec_start
            .saturating_add(sec.mapped_span() as usize)
            .min(image_limit);
        if sec_end <= sec_start {
            continue;
        }

        // Partition `[sec_start, sec_end)` into `.pdata` intervals (walked via instruction decoder)
        // and non-`.pdata` gaps (e.g. leaf functions or images without `.pdata`, scanned for exact
        // 9-byte/11-byte `mov r64, gs:[0x58]` encodings).
        let mut cursor = sec_start;
        for &(pb, pe_end) in &merged_pdata {
            if pe_end <= cursor {
                continue;
            }
            if pb >= sec_end {
                break;
            }
            let gap_end = pb.min(sec_end);
            if gap_end > cursor {
                scan_non_pdata_gap_for_gs_58(mapped_with_tail, cursor, gap_end, &mut sites);
            }
            let fn_start = pb.max(cursor);
            let fn_end = pe_end.min(sec_end);
            if fn_end > fn_start {
                scan_pdata_range_for_gs_58(mapped_with_tail, fn_start, fn_end, &mut sites);
            }
            cursor = fn_end;
        }
        if cursor < sec_end {
            scan_non_pdata_gap_for_gs_58(mapped_with_tail, cursor, sec_end, &mut sites);
        }
    }

    if sites.is_empty() {
        return Ok(TlsSlot0RewriteReport {
            guest_tls_index,
            sites_rewritten: 0,
            stub_bytes_written: 0,
            distinct_gprs: 0,
        });
    }

    let mut stub_rvas: [Option<u32>; 16] = [None; 16];
    let mut stub_cursor = tramp_base;
    let mut distinct_gprs = 0usize;

    for &(site_rva, insn_len, dst_reg) in &sites {
        let stub_rva = if let Some(existing) = stub_rvas[usize::from(dst_reg)] {
            existing
        } else {
            let aligned_cursor = stub_cursor
                .checked_add(15)
                .map(|v| v & !15)
                .ok_or_else(|| AlError::parse("pe64::tls", "TLS trampoline cursor overflow"))?;
            let stub_bytes = build_tls_slot0_trampoline_stub(dst_reg, guest_tls_index)?;
            let stub_end = aligned_cursor
                .checked_add(stub_bytes.len())
                .ok_or_else(|| AlError::parse("pe64::tls", "TLS trampoline end overflow"))?;
            if stub_end > mapped_with_tail.len() {
                return Err(AlError::parse(
                    "pe64::tls",
                    format!(
                        "TLS trampoline tail exhausted at 0x{aligned_cursor:x} (need {} B, buffer len {})",
                        stub_bytes.len(),
                        mapped_with_tail.len()
                    ),
                ));
            }
            mapped_with_tail[aligned_cursor..stub_end].copy_from_slice(&stub_bytes);
            let rva = u32::try_from(aligned_cursor)
                .map_err(|_| AlError::parse("pe64::tls", "TLS trampoline stub RVA exceeds u32"))?;
            stub_rvas[usize::from(dst_reg)] = Some(rva);
            stub_cursor = stub_end;
            distinct_gprs += 1;
            rva
        };

        let next_ip = i64::from(site_rva) + 5;
        let disp = i64::from(stub_rva) - next_ip;
        let rel32 = i32::try_from(disp).map_err(|_| {
            AlError::parse(
                "pe64::tls",
                format!(
                    "TLS trampoline CALL rel32 out of range from 0x{site_rva:08x} to 0x{stub_rva:08x}"
                ),
            )
        })?;

        let site_off = site_rva as usize;
        let site_end = site_off + insn_len;
        mapped_with_tail[site_off] = 0xE8;
        mapped_with_tail[site_off + 1..site_off + 5].copy_from_slice(&rel32.to_le_bytes());
        mapped_with_tail[site_off + 5..site_end].fill(0x90);
    }

    Ok(TlsSlot0RewriteReport {
        guest_tls_index,
        sites_rewritten: sites.len(),
        stub_bytes_written: stub_cursor.saturating_sub(tramp_base),
        distinct_gprs,
    })
}

fn scan_pdata_range_for_gs_58(
    mapped: &[u8],
    start: usize,
    end: usize,
    sites: &mut Vec<(u32, usize, u8)>,
) {
    let mut off = start;
    while off < end {
        let slice = &mapped[off..end];
        if let Some((len, dst_reg)) = match_mov_r64_gs_58(slice) {
            if let Ok(rva) = u32::try_from(off) {
                sites.push((rva, len, dst_reg));
            }
            off += len;
            continue;
        }
        let step = usize::from(decode_x64_instruction_len(slice)).min(end - off);
        off += step.max(1);
    }
}

fn scan_non_pdata_gap_for_gs_58(
    mapped: &[u8],
    start: usize,
    end: usize,
    sites: &mut Vec<(u32, usize, u8)>,
) {
    let mut off = start;
    while off + 9 <= end {
        if mapped[off] == 0x65 {
            if let Some((len, dst_reg)) = match_mov_r64_gs_58(&mapped[off..end]) {
                if let Ok(rva) = u32::try_from(off) {
                    sites.push((rva, len, dst_reg));
                }
                off += len;
                continue;
            }
        }
        off += 1;
    }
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

    #[test]
    fn builds_tls_slot0_stubs_for_all_valid_gprs_and_rejects_rsp() {
        assert!(build_tls_slot0_trampoline_stub(4, 7).is_err());
        assert!(build_tls_slot0_trampoline_stub(16, 7).is_err());

        for reg in 0u8..16 {
            if reg == 4 {
                continue;
            }
            let stub = build_tls_slot0_trampoline_stub(reg, 7).expect("valid GPR stub");
            let expected_len = if reg == 12 { 18 } else { 17 };
            assert_eq!(
                stub.len(),
                expected_len,
                "unexpected stub length for r{reg}"
            );
            assert_eq!(stub[0], 0x65);
            assert_eq!(stub[2], 0x8B);
            assert_eq!(stub[4], 0x25);
            assert_eq!(&stub[5..9], &0x58u32.to_le_bytes());
            assert_eq!(stub[10], 0x8D); // LEA preserves RFLAGS
            if reg == 12 {
                assert_eq!(stub[12], 0x24); // SIB for r12
                assert_eq!(&stub[13..17], &(7i32 * 8).to_le_bytes());
            } else {
                assert_eq!(&stub[12..16], &(7i32 * 8).to_le_bytes());
            }
            assert_eq!(*stub.last().unwrap(), 0xC3); // ret
        }
    }

    #[test]
    fn rewrites_gs_58_in_pdata_and_non_pdata_leaf_functions() {
        let bytes = build_synthetic_pe64_with_extras();
        let pe = Pe64Image::parse(&bytes).unwrap();
        let mut mapped = pe.map_image_buffer(&bytes, None).unwrap();
        let tail_rva = mapped.len() as u32;
        mapped.resize(mapped.len() + 4096, 0xCC);

        // Place 3 sites in `.text` (RVA 0x1000):
        // 1) inside a `.pdata` function: mov rax, gs:[0x58] (9 B) + mov r12, gs:[0x58] (9 B)
        // 2) outside `.pdata` (leaf function): mov rax, gs:[moffs64 0x58] (11 B)
        let fn_start = 0x1040usize;
        let mov_rax_gs58 = [0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00];
        let mov_r12_gs58 = [0x65, 0x4C, 0x8B, 0x24, 0x25, 0x58, 0x00, 0x00, 0x00];
        let mov_rax_moffs = [
            0x65, 0x48, 0xA1, 0x58, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        ];
        mapped[fn_start..fn_start + 9].copy_from_slice(&mov_rax_gs58);
        mapped[fn_start + 9..fn_start + 18].copy_from_slice(&mov_r12_gs58);
        mapped[fn_start + 18] = 0xC3;

        let leaf_start = 0x1080usize;
        mapped[leaf_start..leaf_start + 11].copy_from_slice(&mov_rax_moffs);
        mapped[leaf_start + 11] = 0xC3;

        let rfs = [RuntimeFunction {
            begin_rva: fn_start as u32,
            end_rva: (fn_start + 19) as u32,
            unwind_info_rva: 0,
        }];

        // Index 0 is a no-op.
        let noop =
            rewrite_guest_tls_slot0_in_mapped_image(&mut mapped, &pe, &rfs, 0, tail_rva).unwrap();
        assert_eq!(noop.sites_rewritten, 0);
        assert_eq!(&mapped[fn_start..fn_start + 9], &mov_rax_gs58);

        // Non-zero index rewrites all 3 sites into CALL rel32 + NOPs targeting 2 shared stubs.
        let rep =
            rewrite_guest_tls_slot0_in_mapped_image(&mut mapped, &pe, &rfs, 7, tail_rva).unwrap();
        assert_eq!(rep.guest_tls_index, 7);
        assert_eq!(rep.sites_rewritten, 3);
        assert_eq!(rep.distinct_gprs, 2); // rax + r12
        assert!(rep.stub_bytes_written >= 35);

        // Verify site 1 and site 3 share the same rax stub, while site 2 calls the r12 stub.
        assert_eq!(mapped[fn_start], 0xE8);
        assert_eq!(&mapped[fn_start + 5..fn_start + 9], &[0x90; 4]);
        let rel1 = i32::from_le_bytes(mapped[fn_start + 1..fn_start + 5].try_into().unwrap());
        let target1 = (fn_start as i64 + 5 + i64::from(rel1)) as usize;

        assert_eq!(mapped[fn_start + 9], 0xE8);
        assert_eq!(&mapped[fn_start + 14..fn_start + 18], &[0x90; 4]);
        let rel2 = i32::from_le_bytes(mapped[fn_start + 10..fn_start + 14].try_into().unwrap());
        let target2 = (fn_start as i64 + 14 + i64::from(rel2)) as usize;

        assert_eq!(mapped[leaf_start], 0xE8);
        assert_eq!(&mapped[leaf_start + 5..leaf_start + 11], &[0x90; 6]);
        let rel3 = i32::from_le_bytes(mapped[leaf_start + 1..leaf_start + 5].try_into().unwrap());
        let target3 = (leaf_start as i64 + 5 + i64::from(rel3)) as usize;

        assert_eq!(target1, target3, "both rax sites share one stub");
        assert_ne!(target1, target2, "r12 uses its own stub");
        assert_eq!(target1, tail_rva as usize);
        assert_eq!(target2 % 16, 0);
    }
}
