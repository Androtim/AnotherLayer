//! Aligned virtual-memory PE64 image mapper and W^X page-protection manager.
//!
//! - On Windows (`#[cfg(windows)]`), allocates committed virtual memory via `VirtualAlloc`
//!   (`PAGE_READWRITE`) and enforces per-section `W^X` protections (`PAGE_READONLY`,
//!   `PAGE_READWRITE`, `PAGE_EXECUTE_READ` — never `RWX`) via `VirtualProtect`.
//! - On Linux (`#[cfg(target_os = "linux")]`), uses `mmap` / `mprotect` / `munmap` with
//!   identical `W^X` semantics so headless CI exercises real virtual memory transitions.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-virtualalloc
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#section-flags

use al_core::{AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryValue};
use al_loader::Pe64Image;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr::{self, NonNull};
use std::slice;

const PAGE_SIZE: usize = 4096;
/// Maximum allowed PE64 `SizeOfImage` (1 GiB), backed by lazy OS virtual reservation
/// so large real-world binaries map cleanly without eager zero-fill heap spikes.
pub const MAX_PE64_IMAGE_SIZE: usize = 1024 * 1024 * 1024;
/// Maximum allowed `ExecutableThunkArena` allocation size (64 MiB).
pub const MAX_THUNK_ARENA_SIZE: usize = 64 * 1024 * 1024;
const IMAGE_FILE_RELOCS_STRIPPED: u16 = 0x0001;
const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;

/// Strict `W^X` memory protection states (never `RWX`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageProtection {
    ReadOnly,
    ReadWrite,
    ExecuteRead,
}

impl PageProtection {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ReadOnly => "R",
            Self::ReadWrite => "RW",
            Self::ExecuteRead => "RX",
        }
    }

    #[must_use]
    pub const fn from_section_characteristics(characteristics: u32) -> Self {
        if (characteristics & IMAGE_SCN_MEM_EXECUTE) != 0 {
            // Enforce W^X: executable code sections are never mapped writable at runtime.
            Self::ExecuteRead
        } else if (characteristics & IMAGE_SCN_MEM_WRITE) != 0 {
            Self::ReadWrite
        } else {
            Self::ReadOnly
        }
    }
}

/// Recorded protection span for one mapped PE64 section or header region.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MappedSectionProtection {
    pub name: String,
    pub rva: u32,
    pub mapped_bytes: usize,
    pub protection: PageProtection,
}

#[cfg(windows)]
mod os_vm {
    use super::{c_void, ptr, PageProtection};
    use al_core::{AlError, ErrorKind};

    const MEM_COMMIT: u32 = 0x0000_1000;
    const MEM_RESERVE: u32 = 0x0000_2000;
    const MEM_RELEASE: u32 = 0x0000_8000;

    const PAGE_READONLY: u32 = 0x02;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_EXECUTE_READ: u32 = 0x20;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualAlloc(
            lp_address: *mut c_void,
            dw_size: usize,
            fl_allocation_type: u32,
            fl_protect: u32,
        ) -> *mut c_void;
        fn VirtualProtect(
            lp_address: *mut c_void,
            dw_size: usize,
            fl_new_protect: u32,
            lpfl_old_protect: *mut u32,
        ) -> i32;
        fn VirtualFree(lp_address: *mut c_void, dw_size: usize, dw_free_type: u32) -> i32;
    }

    const fn to_win32_prot(prot: PageProtection) -> u32 {
        match prot {
            PageProtection::ReadOnly => PAGE_READONLY,
            PageProtection::ReadWrite => PAGE_READWRITE,
            PageProtection::ExecuteRead => PAGE_EXECUTE_READ,
        }
    }

    pub unsafe fn alloc_rw(size: usize) -> Result<(*mut u8, bool), AlError> {
        let p = VirtualAlloc(
            ptr::null_mut(),
            size,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_READWRITE,
        );
        if p.is_null() {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "runtime::mapper",
                format!("VirtualAlloc({size} bytes, RW) failed"),
            ));
        }
        Ok((p.cast::<u8>(), true))
    }

    pub unsafe fn alloc_rw_at(
        preferred_base: u64,
        size: usize,
    ) -> Result<(*mut u8, bool), AlError> {
        let aligned_size = super::align_up_page(size);
        let addr_usize = usize::try_from(preferred_base).map_err(|_| {
            AlError::invalid_input(
                "runtime::mapper",
                format!("preferred_base 0x{preferred_base:016x} exceeds host address space"),
            )
        })?;
        if addr_usize == 0 || (addr_usize & (super::PAGE_SIZE - 1)) != 0 {
            return Err(AlError::invalid_input(
                "runtime::mapper",
                format!("preferred_base 0x{preferred_base:016x} is not page-aligned"),
            ));
        }
        if addr_usize.checked_add(aligned_size).is_none() {
            return Err(AlError::invalid_input(
                "runtime::mapper",
                "preferred_base + SizeOfImage overflow",
            ));
        }
        let p = VirtualAlloc(
            addr_usize as *mut c_void,
            aligned_size,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_READWRITE,
        );
        if p.is_null() {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "runtime::mapper",
                format!(
                    "VirtualAlloc at preferred_base 0x{preferred_base:016x} ({aligned_size} bytes, RW) failed: range occupied or invalid"
                ),
            ));
        }
        if (p as usize) != addr_usize {
            let _ = VirtualFree(p, 0, MEM_RELEASE);
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "runtime::mapper",
                format!("VirtualAlloc relocated away from preferred_base 0x{preferred_base:016x}"),
            ));
        }
        Ok((p.cast::<u8>(), true))
    }

    pub unsafe fn protect_range(
        base: *mut u8,
        offset: usize,
        size: usize,
        prot: PageProtection,
    ) -> Result<(), AlError> {
        if size == 0 {
            return Ok(());
        }
        let mut old_prot = 0u32;
        let ok = VirtualProtect(
            base.add(offset).cast::<c_void>(),
            size,
            to_win32_prot(prot),
            &mut old_prot,
        );
        if ok == 0 {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "runtime::mapper",
                format!(
                    "VirtualProtect(offset=0x{offset:x}, size=0x{size:x}, prot={}) failed",
                    prot.as_str()
                ),
            ));
        }
        Ok(())
    }

    pub unsafe fn free_vm(base: *mut u8, _size: usize, _os_backed: bool) {
        if !base.is_null() {
            let _ = VirtualFree(base.cast::<c_void>(), 0, MEM_RELEASE);
        }
    }
}

#[cfg(target_os = "linux")]
mod os_vm {
    use super::{c_void, ptr, PageProtection};
    use al_core::{AlError, ErrorKind};

    const PROT_READ: i32 = 0x1;
    const PROT_WRITE: i32 = 0x2;
    const PROT_EXEC: i32 = 0x4;
    const MAP_PRIVATE: i32 = 0x02;
    const MAP_ANONYMOUS: i32 = 0x20;
    const MAP_FIXED_NOREPLACE: i32 = 0x100_000;
    const MAP_FAILED: *mut c_void = (!0usize) as *mut c_void;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: isize,
        ) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut c_void, length: usize) -> i32;
    }

    const fn to_posix_prot(prot: PageProtection) -> i32 {
        match prot {
            PageProtection::ReadOnly => PROT_READ,
            PageProtection::ReadWrite => PROT_READ | PROT_WRITE,
            PageProtection::ExecuteRead => PROT_READ | PROT_EXEC,
        }
    }

    pub unsafe fn alloc_rw(size: usize) -> Result<(*mut u8, bool), AlError> {
        const WIN32_ALLOC_GRANULARITY: usize = 65_536;
        let aligned_size = super::align_up_page(size);
        let extra = WIN32_ALLOC_GRANULARITY - super::PAGE_SIZE;
        let over_size = aligned_size.checked_add(extra).ok_or_else(|| {
            AlError::new(
                ErrorKind::BackendFailure,
                "runtime::mapper",
                "PE64 allocation size overflow",
            )
        })?;
        let raw = mmap(
            ptr::null_mut(),
            over_size,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0,
        );
        if raw == MAP_FAILED || raw.is_null() {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "runtime::mapper",
                format!("mmap({size} bytes, RW) failed"),
            ));
        }
        let raw_addr = raw as usize;
        let aligned_addr =
            (raw_addr + (WIN32_ALLOC_GRANULARITY - 1)) & !(WIN32_ALLOC_GRANULARITY - 1);
        let prefix = aligned_addr - raw_addr;
        if prefix > 0 {
            let _ = munmap(raw, prefix);
        }
        let suffix_start = aligned_addr + aligned_size;
        let raw_end = raw_addr + over_size;
        if raw_end > suffix_start {
            let _ = munmap(suffix_start as *mut c_void, raw_end - suffix_start);
        }
        Ok((aligned_addr as *mut u8, true))
    }

    pub unsafe fn alloc_rw_at(
        preferred_base: u64,
        size: usize,
    ) -> Result<(*mut u8, bool), AlError> {
        let aligned_size = super::align_up_page(size);
        let addr_usize = usize::try_from(preferred_base).map_err(|_| {
            AlError::invalid_input(
                "runtime::mapper",
                format!("preferred_base 0x{preferred_base:016x} exceeds host address space"),
            )
        })?;
        if addr_usize == 0 || (addr_usize & (super::PAGE_SIZE - 1)) != 0 {
            return Err(AlError::invalid_input(
                "runtime::mapper",
                format!("preferred_base 0x{preferred_base:016x} is not page-aligned"),
            ));
        }
        if addr_usize.checked_add(aligned_size).is_none() {
            return Err(AlError::invalid_input(
                "runtime::mapper",
                "preferred_base + SizeOfImage overflow",
            ));
        }
        if addr_usize.checked_add(aligned_size).is_none() {
            return Err(AlError::invalid_input(
                "runtime::mapper",
                "preferred_base + SizeOfImage overflow",
            ));
        }
        let raw = mmap(
            addr_usize as *mut c_void,
            aligned_size,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE,
            -1,
            0,
        );
        if raw == MAP_FAILED || raw.is_null() {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "runtime::mapper",
                format!(
                    "mmap at preferred_base 0x{preferred_base:016x} ({aligned_size} bytes, RW) failed: range occupied or unsupported"
                ),
            ));
        }
        if (raw as usize) != addr_usize {
            let _ = munmap(raw, aligned_size);
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "runtime::mapper",
                format!("mmap relocated away from preferred_base 0x{preferred_base:016x}"),
            ));
        }
        Ok((raw.cast::<u8>(), true))
    }

    pub unsafe fn protect_range(
        base: *mut u8,
        offset: usize,
        size: usize,
        prot: PageProtection,
    ) -> Result<(), AlError> {
        if size == 0 {
            return Ok(());
        }
        let rc = mprotect(base.add(offset).cast::<c_void>(), size, to_posix_prot(prot));
        if rc != 0 {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "runtime::mapper",
                format!(
                    "mprotect(offset=0x{offset:x}, size=0x{size:x}, prot={}) failed",
                    prot.as_str()
                ),
            ));
        }
        Ok(())
    }

    pub unsafe fn free_vm(base: *mut u8, size: usize, os_backed: bool) {
        if os_backed && !base.is_null() {
            let _ = munmap(base.cast::<c_void>(), size);
        }
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod os_vm {
    use super::PageProtection;
    use al_core::{AlError, ErrorKind};

    const MAX_HEAP_FALLBACK_SIZE: usize = 64 * 1024 * 1024;

    pub unsafe fn alloc_rw(size: usize) -> Result<(*mut u8, bool), AlError> {
        if size > MAX_HEAP_FALLBACK_SIZE {
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "runtime::mapper",
                format!("OS virtual memory reservation required for {size} byte PE64 image"),
            ));
        }
        let mut buf = vec![0u8; size].into_boxed_slice();
        let ptr = buf.as_mut_ptr();
        std::mem::forget(buf);
        Ok((ptr, false))
    }

    pub unsafe fn alloc_rw_at(
        preferred_base: u64,
        _size: usize,
    ) -> Result<(*mut u8, bool), AlError> {
        Err(AlError::new(
            al_core::ErrorKind::Unsupported,
            "runtime::mapper",
            format!("fixed preferred_base 0x{preferred_base:016x} mapping unsupported on this OS"),
        ))
    }

    pub unsafe fn protect_range(
        _base: *mut u8,
        _offset: usize,
        _size: usize,
        _prot: PageProtection,
    ) -> Result<(), AlError> {
        Ok(())
    }

    pub unsafe fn free_vm(base: *mut u8, size: usize, os_backed: bool) {
        if !os_backed && !base.is_null() {
            let _ = Vec::from_raw_parts(base, size, size);
        }
    }
}

const fn align_up_page(val: usize) -> usize {
    val.saturating_add(PAGE_SIZE - 1) & !(PAGE_SIZE - 1)
}

/// Real virtual-memory mapped PE64 image enforcing `RW -> patch/bind -> W^X (RX/RO/RW)`.
pub struct MappedPe64Image {
    base: NonNull<u8>,
    aligned_size: usize,
    total_alloc_size: usize,
    image_size: usize,
    entry_point_rva: u32,
    size_of_headers: u32,
    sections: Vec<MappedSectionProtection>,
    wx_finalized: bool,
    os_backed: bool,
}

impl MappedPe64Image {
    /// Allocates an aligned virtual-memory buffer (`PAGE_READWRITE`), copies PE headers
    /// and section raw data into their virtual addresses, and leaves the image writable
    /// for relocation, TLS setup, `.pdata` ISA patching, and IAT binding.
    pub fn map_from_pe(
        bytes: &[u8],
        pe: &Pe64Image,
        recorder: Option<&FlightRecorder>,
    ) -> Result<Self, AlError> {
        Self::map_from_pe_with_exec_tail(bytes, pe, 0, recorder)
    }

    /// Same as [`Self::map_from_pe`], optionally reserving `exec_tail_pages` extra contiguous
    /// 4 KiB pages immediately after `aligned_size` (guaranteed within `+/- 2 GiB` for `CALL rel32`
    /// loader trampolines, initialized to `0xCC` and locked to `PAGE_EXECUTE_READ` on `W^X` finalize).
    pub fn map_from_pe_with_exec_tail(
        bytes: &[u8],
        pe: &Pe64Image,
        exec_tail_pages: usize,
        recorder: Option<&FlightRecorder>,
    ) -> Result<Self, AlError> {
        let image_size = pe.optional.size_of_image as usize;
        if image_size == 0 || image_size > MAX_PE64_IMAGE_SIZE {
            return Err(AlError::invalid_input(
                "runtime::mapper",
                format!("invalid SizeOfImage: {image_size} bytes (max {MAX_PE64_IMAGE_SIZE})"),
            ));
        }

        // Pre-validate every section's bounds before reserving OS virtual memory so
        // crafted tiny files with bogus sections fail fast without touching VM.
        let mut sections = Vec::with_capacity(pe.sections.len());
        let mut copy_plans = Vec::with_capacity(pe.sections.len());
        for sec in &pe.sections {
            let va_start = sec.virtual_address as usize;
            let mapped_span = usize::try_from(sec.mapped_span()).map_err(|_| {
                AlError::parse(
                    "runtime::mapper",
                    format!("section {} virtual span exceeds host usize", sec.name),
                )
            })?;
            if va_start > image_size || va_start.checked_add(mapped_span).is_none() {
                return Err(AlError::parse(
                    "runtime::mapper",
                    format!("section {} virtual address exceeds SizeOfImage", sec.name),
                ));
            }
            let span = align_up_page(mapped_span).max(PAGE_SIZE);
            let prot = PageProtection::from_section_characteristics(sec.characteristics);
            sections.push(MappedSectionProtection {
                name: sec.name.clone(),
                rva: sec.virtual_address,
                mapped_bytes: span,
                protection: prot,
            });

            if sec.size_of_raw_data == 0 {
                continue;
            }
            let raw_start = sec.pointer_to_raw_data as usize;
            let raw_len = sec.size_of_raw_data as usize;
            let raw_end = raw_start.checked_add(raw_len).ok_or_else(|| {
                AlError::parse(
                    "runtime::mapper",
                    format!("section {} raw offset overflow", sec.name),
                )
            })?;
            let copy_len = raw_len.min(mapped_span);
            let va_end = va_start.checked_add(copy_len).ok_or_else(|| {
                AlError::parse(
                    "runtime::mapper",
                    format!("section {} virtual span overflow", sec.name),
                )
            })?;
            if bytes.get(raw_start..raw_end).is_none() {
                return Err(AlError::parse(
                    "runtime::mapper",
                    format!("section {} raw bytes out of bounds", sec.name),
                ));
            }
            if va_end > image_size {
                return Err(AlError::parse(
                    "runtime::mapper",
                    format!("section {} exceeds SizeOfImage", sec.name),
                ));
            }
            copy_plans.push((raw_start..raw_start + copy_len, va_start..va_end));
        }

        let aligned_size = align_up_page(image_size);
        let tail_bytes = exec_tail_pages.checked_mul(PAGE_SIZE).ok_or_else(|| {
            AlError::invalid_input("runtime::mapper", "exec_tail_pages byte size overflow")
        })?;
        let total_alloc_size = aligned_size.checked_add(tail_bytes).ok_or_else(|| {
            AlError::invalid_input("runtime::mapper", "PE64 total allocation size overflow")
        })?;
        let relocs_stripped = (pe.coff.characteristics & IMAGE_FILE_RELOCS_STRIPPED) != 0;
        let no_reloc_dir = pe.reloc_directory().is_none();
        let (raw_ptr, os_backed) =
            if (relocs_stripped || no_reloc_dir) && pe.optional.image_base != 0 {
                match unsafe { os_vm::alloc_rw_at(pe.optional.image_base, total_alloc_size) } {
                    Ok(res) => res,
                    Err(err) => {
                        if relocs_stripped {
                            return Err(err);
                        }
                        unsafe { os_vm::alloc_rw(total_alloc_size)? }
                    }
                }
            } else {
                unsafe { os_vm::alloc_rw(total_alloc_size)? }
            };
        let base = NonNull::new(raw_ptr).ok_or_else(|| {
            AlError::new(
                ErrorKind::BackendFailure,
                "runtime::mapper",
                "virtual memory allocator returned null",
            )
        })?;

        if tail_bytes > 0 {
            unsafe {
                ptr::write_bytes(base.as_ptr().add(aligned_size), 0xCC, tail_bytes);
            }
        }

        let mapped = Self {
            base,
            aligned_size,
            total_alloc_size,
            image_size,
            entry_point_rva: pe.optional.address_of_entry_point,
            size_of_headers: pe.optional.size_of_headers,
            sections,
            wx_finalized: false,
            os_backed,
        };

        // OS-backed mappings (VirtualAlloc / mmap MAP_ANONYMOUS) and fallback Vec buffers
        // are already guaranteed zero-initialized; avoid eager full-span zero-fill so
        // large images stay lazily demand-paged without spiking RAM.
        let dst = unsafe { slice::from_raw_parts_mut(mapped.base.as_ptr(), mapped.image_size) };

        let hdr_copy = (pe.optional.size_of_headers as usize)
            .min(bytes.len())
            .min(mapped.image_size);
        dst[..hdr_copy].copy_from_slice(&bytes[..hdr_copy]);

        for (src_range, dst_range) in copy_plans {
            dst[dst_range].copy_from_slice(&bytes[src_range]);
        }

        if let Some(rec) = recorder {
            rec.record_pe_sections_mapped(pe.sections.len() as u64, mapped.aligned_size as u64);
            let mut fields = BTreeMap::new();
            fields.insert(
                "actual_base".to_owned(),
                TelemetryValue::U64(mapped.base_addr()),
            );
            fields.insert(
                "aligned_size".to_owned(),
                TelemetryValue::U64(mapped.aligned_size as u64),
            );
            fields.insert("os_backed".to_owned(), TelemetryValue::Bool(os_backed));
            rec.emit_event(
                SubsystemDomain::Loader,
                "runtime.map_image_rw",
                None,
                format!(
                    "Mapped PE64 image at 0x{:016x} ({} B, {} sections, initial RW)",
                    mapped.base_addr(),
                    mapped.aligned_size,
                    mapped.sections.len()
                ),
                fields,
            );
        }

        Ok(mapped)
    }

    /// Actual mapped virtual base address in host process memory.
    #[must_use]
    pub fn base_addr(&self) -> u64 {
        self.base.as_ptr() as usize as u64
    }

    /// Logical `SizeOfImage` in bytes.
    #[must_use]
    pub const fn image_size(&self) -> usize {
        self.image_size
    }

    /// Page-aligned mapped allocation size in bytes.
    #[must_use]
    pub const fn aligned_size(&self) -> usize {
        self.aligned_size
    }

    /// Starting RVA of the contiguous executable trampoline tail, if reserved.
    #[must_use]
    pub fn exec_tail_rva(&self) -> Option<u32> {
        if self.total_alloc_size > self.aligned_size {
            u32::try_from(self.aligned_size).ok()
        } else {
            None
        }
    }

    /// Entry-point RVA from the Optional Header.
    #[must_use]
    pub const fn entry_point_rva(&self) -> u32 {
        self.entry_point_rva
    }

    /// Host virtual address of the mapped entry point (`base_addr + entry_point_rva`).
    #[must_use]
    pub fn entry_point_addr(&self) -> Option<u64> {
        if self.entry_point_rva == 0 || (self.entry_point_rva as usize) >= self.image_size {
            return None;
        }
        Some(
            self.base_addr()
                .wrapping_add(u64::from(self.entry_point_rva)),
        )
    }

    /// Host virtual address for an arbitrary RVA inside `[0, image_size)`.
    #[must_use]
    pub fn rva_to_host_addr(&self, rva: u32) -> Option<u64> {
        if (rva as usize) >= self.image_size {
            return None;
        }
        Some(self.base_addr().wrapping_add(u64::from(rva)))
    }

    /// Returns `true` once `W^X` section protections have been locked.
    #[must_use]
    pub const fn is_wx_finalized(&self) -> bool {
        self.wx_finalized
    }

    /// Returns `true` when backed by OS `VirtualAlloc`/`mmap` virtual memory.
    #[must_use]
    pub const fn is_os_backed(&self) -> bool {
        self.os_backed
    }

    /// Per-section target/enforced `W^X` protections.
    #[must_use]
    pub fn section_protections(&self) -> &[MappedSectionProtection] {
        &self.sections
    }

    /// Read-only view of the mapped `SizeOfImage` bytes.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { slice::from_raw_parts(self.base.as_ptr(), self.image_size) }
    }

    /// Mutable view of the mapped `SizeOfImage` bytes (rejected once `W^X` is finalized).
    pub fn as_mut_slice(&mut self) -> Result<&mut [u8], AlError> {
        if self.wx_finalized {
            return Err(AlError::new(
                ErrorKind::InvalidInput,
                "runtime::mapper",
                "cannot mutate mapped PE64 image after W^X protections are finalized",
            ));
        }
        Ok(unsafe { slice::from_raw_parts_mut(self.base.as_ptr(), self.image_size) })
    }

    /// Mutable view covering both the mapped image and its contiguous executable trampoline tail
    /// (rejected once `W^X` is finalized).
    pub fn as_mut_slice_with_exec_tail(&mut self) -> Result<&mut [u8], AlError> {
        if self.wx_finalized {
            return Err(AlError::new(
                ErrorKind::InvalidInput,
                "runtime::mapper",
                "cannot mutate mapped PE64 image after W^X protections are finalized",
            ));
        }
        Ok(unsafe { slice::from_raw_parts_mut(self.base.as_ptr(), self.total_alloc_size) })
    }

    /// Mutable view of an `RW`-protected section region (for example `.didat` lazy delay-IAT
    /// patching) that stays strictly W^X-compliant after `finalize_wx_protections`.
    /// Rejects writes targeting `ReadOnly` or `ExecuteRead` (`RX`) regions.
    pub fn writable_section_mut_slice(
        &mut self,
        rva: u32,
        len: usize,
    ) -> Result<&mut [u8], AlError> {
        let start = rva as usize;
        let end = start.checked_add(len).ok_or_else(|| {
            AlError::invalid_input("runtime::mapper", "writable section slice overflow")
        })?;
        if end > self.image_size {
            return Err(AlError::invalid_input(
                "runtime::mapper",
                format!("range 0x{rva:08x}+{len} exceeds mapped image size"),
            ));
        }
        if self.wx_finalized && len > 0 {
            let first_sec_rva = self
                .sections
                .iter()
                .map(|s| s.rva as usize)
                .min()
                .unwrap_or(self.aligned_size);
            let hdr_end = align_up_page(self.size_of_headers as usize).min(first_sec_rva);
            let first_page = start & !(PAGE_SIZE - 1);
            let last_page = (end - 1) & !(PAGE_SIZE - 1);
            let mut page = first_page;
            loop {
                // Compute effective final protection for `page` using the exact same
                // order as `finalize_wx_protections` (headers RO, then sections in order).
                let mut effective = if page < hdr_end {
                    Some(PageProtection::ReadOnly)
                } else {
                    None
                };
                for sec in &self.sections {
                    let sec_start = (sec.rva as usize) & !(PAGE_SIZE - 1);
                    let sec_end =
                        align_up_page((sec.rva as usize).saturating_add(sec.mapped_bytes))
                            .min(self.aligned_size);
                    if page >= sec_start && page < sec_end {
                        effective = Some(sec.protection);
                    }
                }
                if effective != Some(PageProtection::ReadWrite) {
                    return Err(AlError::new(
                        ErrorKind::PolicyViolation,
                        "runtime::mapper",
                        format!(
                            "W^X policy blocked write to non-RW range 0x{rva:08x}..0x{end:08x}"
                        ),
                    ));
                }
                if page == last_page {
                    break;
                }
                page += PAGE_SIZE;
            }
        }
        let whole = unsafe { slice::from_raw_parts_mut(self.base.as_ptr(), self.image_size) };
        Ok(&mut whole[start..end])
    }

    /// Applies strict `W^X` per-section OS page protections (`PAGE_READONLY` for headers/rdata/pdata/reloc,
    /// `PAGE_READWRITE` for writable data, `PAGE_EXECUTE_READ` for executable `.text` — never `RWX`).
    pub fn finalize_wx_protections(
        &mut self,
        recorder: Option<&FlightRecorder>,
    ) -> Result<(), AlError> {
        if self.wx_finalized {
            return Ok(());
        }

        let first_sec_rva = self
            .sections
            .iter()
            .map(|s| s.rva as usize)
            .min()
            .unwrap_or(self.aligned_size);
        let hdr_end = align_up_page(self.size_of_headers as usize).min(first_sec_rva);
        if hdr_end > 0 {
            unsafe {
                os_vm::protect_range(self.base.as_ptr(), 0, hdr_end, PageProtection::ReadOnly)?;
            }
        }

        for sec in &self.sections {
            let start = (sec.rva as usize) & !(PAGE_SIZE - 1);
            let end = align_up_page((sec.rva as usize).saturating_add(sec.mapped_bytes))
                .min(self.aligned_size);
            if end > start {
                unsafe {
                    os_vm::protect_range(self.base.as_ptr(), start, end - start, sec.protection)?;
                }
            }
        }

        if self.total_alloc_size > self.aligned_size {
            unsafe {
                os_vm::protect_range(
                    self.base.as_ptr(),
                    self.aligned_size,
                    self.total_alloc_size - self.aligned_size,
                    PageProtection::ExecuteRead,
                )?;
            }
        }

        self.wx_finalized = true;

        if let Some(rec) = recorder {
            let mut fields = BTreeMap::new();
            fields.insert(
                "sections_protected".to_owned(),
                TelemetryValue::U64(self.sections.len() as u64),
            );
            fields.insert("wx_enforced".to_owned(), TelemetryValue::Bool(true));
            rec.emit_event(
                SubsystemDomain::Loader,
                "runtime.finalize_wx",
                None,
                format!(
                    "Finalized W^X page protections across {} PE64 sections at 0x{:016x}",
                    self.sections.len(),
                    self.base_addr()
                ),
                fields,
            );
        }

        Ok(())
    }
}

impl Drop for MappedPe64Image {
    fn drop(&mut self) {
        unsafe {
            os_vm::free_vm(self.base.as_ptr(), self.total_alloc_size, self.os_backed);
        }
    }
}

// Once `W^X` is finalized, code/rodata pages are immutable (`RX`/`RO`) and `.data` is guest-owned.
unsafe impl Send for MappedPe64Image {}
unsafe impl Sync for MappedPe64Image {}

/// Separate `W^X`-protected executable memory arena for native x86-64 IAT trampoline stubs.
pub struct ExecutableThunkArena {
    base: NonNull<u8>,
    capacity: usize,
    cursor: usize,
    finalized: bool,
    os_backed: bool,
}

impl ExecutableThunkArena {
    /// Allocates a page-aligned `PAGE_READWRITE` arena to emit IAT dispatch stubs.
    pub fn new(min_bytes: usize) -> Result<Self, AlError> {
        if min_bytes > MAX_THUNK_ARENA_SIZE {
            return Err(AlError::invalid_input(
                "runtime::mapper",
                format!("thunk arena size {min_bytes} exceeds limit {MAX_THUNK_ARENA_SIZE} bytes"),
            ));
        }
        let capacity = align_up_page(min_bytes.max(PAGE_SIZE));
        let (raw_ptr, os_backed) = unsafe { os_vm::alloc_rw(capacity)? };
        let base = NonNull::new(raw_ptr).ok_or_else(|| {
            AlError::new(
                ErrorKind::BackendFailure,
                "runtime::mapper",
                "thunk arena allocator returned null",
            )
        })?;
        unsafe {
            ptr::write_bytes(base.as_ptr(), 0xCC, capacity);
        }
        Ok(Self {
            base,
            capacity,
            cursor: 0,
            finalized: false,
            os_backed,
        })
    }

    /// Emits a 16-byte-aligned stub into the writable arena and returns its host address.
    pub fn emit_stub(&mut self, bytes: &[u8]) -> Result<u64, AlError> {
        if self.finalized {
            return Err(AlError::new(
                ErrorKind::InvalidInput,
                "runtime::mapper",
                "cannot emit IAT stub after W^X finalization",
            ));
        }
        let aligned_cursor = self
            .cursor
            .checked_add(15)
            .map(|v| v & !15)
            .ok_or_else(|| AlError::invalid_input("runtime::mapper", "thunk cursor overflow"))?;
        let end = aligned_cursor.checked_add(bytes.len()).ok_or_else(|| {
            AlError::invalid_input("runtime::mapper", "thunk stub offset overflow")
        })?;
        if end > self.capacity {
            return Err(AlError::invalid_input(
                "runtime::mapper",
                "IAT thunk arena exhausted",
            ));
        }
        unsafe {
            ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.base.as_ptr().add(aligned_cursor),
                bytes.len(),
            );
        }
        self.cursor = end;
        Ok((self.base.as_ptr() as usize + aligned_cursor) as u64)
    }

    /// Switches the thunk arena from `RW` to `RX` (`PAGE_EXECUTE_READ`, never `RWX`).
    pub fn finalize_rx(&mut self) -> Result<(), AlError> {
        if self.finalized {
            return Ok(());
        }
        unsafe {
            os_vm::protect_range(
                self.base.as_ptr(),
                0,
                self.capacity,
                PageProtection::ExecuteRead,
            )?;
        }
        self.finalized = true;
        Ok(())
    }

    #[must_use]
    pub const fn is_finalized(&self) -> bool {
        self.finalized
    }

    #[must_use]
    pub fn base_addr(&self) -> u64 {
        self.base.as_ptr() as usize as u64
    }
}

impl Drop for ExecutableThunkArena {
    fn drop(&mut self) {
        unsafe {
            os_vm::free_vm(self.base.as_ptr(), self.capacity, self.os_backed);
        }
    }
}

unsafe impl Send for ExecutableThunkArena {}
unsafe impl Sync for ExecutableThunkArena {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_protection_enforces_wx_never_rwx() {
        // Section marked Execute + Read + Write must still map to ExecuteRead (W^X).
        assert_eq!(
            PageProtection::from_section_characteristics(0xE000_0020),
            PageProtection::ExecuteRead
        );
        assert_eq!(
            PageProtection::from_section_characteristics(0xC000_0040),
            PageProtection::ReadWrite
        );
        assert_eq!(
            PageProtection::from_section_characteristics(0x4000_0040),
            PageProtection::ReadOnly
        );
    }

    #[test]
    fn thunk_arena_rejects_writes_after_rx_finalization() {
        let mut arena = ExecutableThunkArena::new(4096).unwrap();
        let addr = arena.emit_stub(&[0xC3]).unwrap();
        assert_ne!(addr, 0);
        arena.finalize_rx().unwrap();
        assert!(arena.is_finalized());
        assert!(arena.emit_stub(&[0xC3]).is_err());
    }

    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    fn build_minimal_pe64_for_mapper(image_base: u64, characteristics: u16) -> Vec<u8> {
        let mut pe = vec![0u8; 0x600];
        let write_u16 = |buf: &mut [u8], off: usize, v: u16| {
            buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
        };
        let write_u32 = |buf: &mut [u8], off: usize, v: u32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        let write_u64 = |buf: &mut [u8], off: usize, v: u64| {
            buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
        };
        write_u16(&mut pe, 0, 0x5A4D); // MZ
        write_u32(&mut pe, 0x3C, 0x80);
        write_u32(&mut pe, 0x80, 0x0000_4550); // PE\0\0
        let coff = 0x84;
        write_u16(&mut pe, coff, 0x8664); // AMD64
        write_u16(&mut pe, coff + 2, 1); // 1 section
        write_u16(&mut pe, coff + 16, 240); // SizeOfOptionalHeader
        write_u16(&mut pe, coff + 18, characteristics);
        let opt = coff + 20;
        write_u16(&mut pe, opt, 0x020B); // PE32+
        write_u32(&mut pe, opt + 16, 0x1000); // AddressOfEntryPoint
        write_u64(&mut pe, opt + 24, image_base);
        write_u32(&mut pe, opt + 32, 0x1000); // SectionAlignment
        write_u32(&mut pe, opt + 36, 0x200); // FileAlignment
        write_u32(&mut pe, opt + 56, 0x2000); // SizeOfImage
        write_u32(&mut pe, opt + 60, 0x400); // SizeOfHeaders
        write_u16(&mut pe, opt + 68, 3); // Console
        write_u32(&mut pe, opt + 108, 16); // NumberOfRvaAndSizes
        let sec0 = opt + 240;
        pe[sec0..sec0 + 5].copy_from_slice(b".text");
        write_u32(&mut pe, sec0 + 8, 0x200);
        write_u32(&mut pe, sec0 + 12, 0x1000);
        write_u32(&mut pe, sec0 + 16, 0x200);
        write_u32(&mut pe, sec0 + 20, 0x400);
        write_u32(&mut pe, sec0 + 36, 0x6000_0020); // CODE | EXECUTE | READ
        pe[0x400] = 0xC3; // ret
        pe
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn non_relocatable_pe64_maps_at_preferred_base_without_clobbering() {
        // Choose a high canonical user-space address well away from PIE/heap/stack.
        let pref_base = 0x0000_0001_9200_0000u64;
        let raw_stripped =
            build_minimal_pe64_for_mapper(pref_base, 0x0022 | IMAGE_FILE_RELOCS_STRIPPED);
        let pe_stripped = Pe64Image::parse(&raw_stripped).expect("parse stripped PE64");

        let mut mapped = MappedPe64Image::map_from_pe(&raw_stripped, &pe_stripped, None)
            .expect("map non-relocatable PE64 at preferred_base");
        assert_eq!(mapped.base_addr(), pref_base);
        assert_eq!(mapped.as_slice()[0x1000], 0xC3);
        mapped.finalize_wx_protections(None).expect("finalize W^X");
        assert!(mapped.is_wx_finalized());
        assert_eq!(
            mapped.section_protections()[0].protection,
            PageProtection::ExecuteRead
        );

        // Second RELOCS_STRIPPED mapping at the same occupied address must fail cleanly
        // without clobbering the first mapping.
        let collision = MappedPe64Image::map_from_pe(&raw_stripped, &pe_stripped, None);
        assert!(collision.is_err());
        assert_eq!(mapped.as_slice()[0x1000], 0xC3);

        // Without RELOCS_STRIPPED (no .reloc directory only), an occupied preferred_base
        // falls back cleanly to a non-overlapping address.
        let raw_no_reloc = build_minimal_pe64_for_mapper(pref_base, 0x0022);
        let pe_no_reloc = Pe64Image::parse(&raw_no_reloc).expect("parse no-reloc PE64");
        let fallback = MappedPe64Image::map_from_pe(&raw_no_reloc, &pe_no_reloc, None)
            .expect("fallback mapping when preferred_base is occupied");
        assert_ne!(fallback.base_addr(), pref_base);
        assert_eq!(mapped.as_slice()[0x1000], 0xC3);
    }

    #[test]
    fn large_pe64_images_up_to_1gib_map_lazily_and_reject_oversized() {
        let build_with_size = |size_of_image: u32, sec_raw_end_oob: bool| {
            let mut pe = build_minimal_pe64_for_mapper(0x0000_0001_4000_0000, 0x0022);
            let opt = 0x84 + 20;
            pe[opt + 56..opt + 60].copy_from_slice(&size_of_image.to_le_bytes());
            if sec_raw_end_oob {
                let sec0 = opt + 240;
                pe[sec0 + 16..sec0 + 20].copy_from_slice(&(0x4000u32).to_le_bytes());
            }
            pe
        };

        // 588.8 MiB (solidcraft.exe v0.68.0 SizeOfImage) maps cleanly via OS virtual memory.
        let raw_589 = build_with_size(617_435_136, false);
        let pe_589 = Pe64Image::parse(&raw_589).expect("parse 589 MiB PE64");
        let mut mapped_589 =
            MappedPe64Image::map_from_pe(&raw_589, &pe_589, None).expect("map 589 MiB PE64");
        assert_eq!(mapped_589.image_size(), 617_435_136);
        assert_eq!(mapped_589.as_slice()[0x1000], 0xC3);
        assert_eq!(mapped_589.as_slice()[617_435_135], 0);
        #[cfg(any(windows, target_os = "linux"))]
        assert!(mapped_589.is_os_backed());
        mapped_589
            .finalize_wx_protections(None)
            .expect("finalize W^X for 589 MiB image");
        drop(mapped_589);

        // Exact 1 GiB ceiling maps cleanly without eager zero-fill.
        let raw_1g = build_with_size(MAX_PE64_IMAGE_SIZE as u32, false);
        let pe_1g = Pe64Image::parse(&raw_1g).expect("parse 1 GiB PE64");
        let mapped_1g =
            MappedPe64Image::map_from_pe(&raw_1g, &pe_1g, None).expect("map 1 GiB PE64");
        assert_eq!(mapped_1g.image_size(), MAX_PE64_IMAGE_SIZE);
        assert_eq!(mapped_1g.as_slice()[0x1000], 0xC3);
        drop(mapped_1g);

        // Over 1 GiB is cleanly rejected.
        let raw_over = build_with_size((MAX_PE64_IMAGE_SIZE + PAGE_SIZE) as u32, false);
        let pe_over = Pe64Image::parse(&raw_over).expect("parse oversized PE64");
        assert!(MappedPe64Image::map_from_pe(&raw_over, &pe_over, None).is_err());

        // Tiny crafted 1 GiB PE64 with out-of-bounds section fails before VM allocation.
        let raw_bad = build_with_size(MAX_PE64_IMAGE_SIZE as u32, true);
        let pe_bad = Pe64Image::parse(&raw_bad).expect("parse bad-section 1 GiB PE64");
        assert!(MappedPe64Image::map_from_pe(&raw_bad, &pe_bad, None).is_err());
    }
}
