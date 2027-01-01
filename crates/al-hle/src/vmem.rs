//! From-scratch thread-safe, `W^X`-enforcing Guest Virtual Memory & Win64 Heap Manager.
//!
//! Implements Windows `VirtualAlloc`, `VirtualProtect`, `VirtualFree`, `VirtualQuery`,
//! and `HeapCreate` / `HeapAlloc` / `HeapReAlloc` / `HeapFree` / `HeapDestroy` /
//! `GetProcessHeap` semantics with strict `W^X` enforcement (rejecting `PAGE_EXECUTE_READWRITE`
//! and `HEAP_CREATE_ENABLE_EXECUTE`), zero overlapping address ranges, and free-range coalescing.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-virtualalloc
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-virtualprotect
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-virtualfree
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-virtualquery
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/heapapi/nf-heapapi-heapcreate
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/heapapi/nf-heapapi-heapalloc
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/heapapi/nf-heapapi-heaprealloc
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/heapapi/nf-heapapi-heapfree

use al_core::{AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryValue};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Standard Win64 guest page size (4 KiB).
pub const GUEST_PAGE_SIZE: u64 = 4096;
/// Standard Win64 `dwAllocationGranularity` (64 KiB).
pub const GUEST_ALLOC_GRANULARITY: u64 = 65_536;

/// Win32 allocation type flags.
pub const MEM_COMMIT: u32 = 0x0000_1000;
pub const MEM_RESERVE: u32 = 0x0000_2000;
pub const MEM_DECOMMIT: u32 = 0x0000_4000;
pub const MEM_RELEASE: u32 = 0x0000_8000;
pub const MEM_FREE: u32 = 0x0001_0000;
pub const MEM_RESERVE_PLACEHOLDER: u32 = 0x0004_0000;
pub const MEM_REPLACE_PLACEHOLDER: u32 = 0x0000_4000;
pub const MEM_COALESCE_PLACEHOLDERS: u32 = 0x0000_0001;
pub const MEM_PRESERVE_PLACEHOLDER: u32 = 0x0000_0002;
pub const SEC_COMMIT: u32 = 0x0800_0000;
pub const SEC_RESERVE: u32 = 0x0400_0000;
pub const FILE_MAP_WRITE: u32 = 0x0002;
pub const FILE_MAP_READ: u32 = 0x0004;
pub const FILE_MAP_ALL_ACCESS: u32 = 0x000F_001F;

/// Win32 page protection flags (`W^X` enforced: `RWX` is strictly rejected).
pub const PAGE_NOACCESS: u32 = 0x01;
pub const PAGE_READONLY: u32 = 0x02;
pub const PAGE_READWRITE: u32 = 0x04;
pub const PAGE_WRITECOPY: u32 = 0x08;
pub const PAGE_EXECUTE: u32 = 0x10;
pub const PAGE_EXECUTE_READ: u32 = 0x20;
pub const PAGE_EXECUTE_READWRITE: u32 = 0x40;
pub const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
pub const PAGE_GUARD: u32 = 0x100;

/// Win32 heap flags.
pub const HEAP_NO_SERIALIZE: u32 = 0x0000_0001;
pub const HEAP_GENERATE_EXCEPTIONS: u32 = 0x0000_0004;
pub const HEAP_ZERO_MEMORY: u32 = 0x0000_0008;
pub const HEAP_CREATE_ENABLE_EXECUTE: u32 = 0x0004_0000;

const DEFAULT_VA_BASE: u64 = 0x0000_0200_0000_0000;
const DEFAULT_VA_LIMIT: u64 = 0x0000_07FF_FFFF_0000;
const DEFAULT_HEAP_SLAB_BYTES: u64 = 256 * 1024;
const HEAP_BLOCK_ALIGNMENT: u64 = 16;
/// Maximum backing allocation permitted for a single `CreateFileMapping2` section (512 MiB).
pub const MAX_FILE_MAPPING_BYTES: u64 = 512 * 1024 * 1024;
/// Maximum size permitted for a single `VirtualAlloc` / `VirtualAlloc2` region (1 GiB).
pub const MAX_VIRTUAL_ALLOC_BYTES: u64 = 1024 * 1024 * 1024;
/// Maximum size permitted for a single Win64 heap slab or allocation (256 MiB).
pub const MAX_HEAP_SLAB_BYTES: u64 = 256 * 1024 * 1024;
/// Maximum cumulative backing bytes across all active `CreateFileMapping2` sections (1 GiB).
pub const MAX_TOTAL_FILE_MAPPING_BYTES: u64 = 1024 * 1024 * 1024;
/// Maximum active virtual memory regions tracked simultaneously.
pub const MAX_ACTIVE_REGIONS: usize = 32_768;
/// Maximum active private heaps tracked simultaneously.
pub const MAX_ACTIVE_HEAPS: usize = 1_024;
/// Maximum active `CreateFileMapping2` section handles tracked simultaneously.
pub const MAX_ACTIVE_FILE_MAPPINGS: usize = 1_024;

const PAGE_ALLOWED_MODIFIER_MASK: u32 = PAGE_GUARD | 0x0200 | 0x0400;

/// Handle identifying a Win64 guest heap instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HeapHandle(pub u64);

/// Handle identifying a `CreateFileMapping2` section object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FileMappingHandle(pub u64);

/// Win32 `MEM_ADDRESS_REQUIREMENTS` for `VirtualAlloc2` and `MapViewOfFile3`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MemAddressRequirements {
    pub lowest_starting_address: u64,
    pub highest_ending_address: u64,
    pub alignment: u64,
}

/// Extended parameter passed to `VirtualAlloc2` / `CreateFileMapping2` / `MapViewOfFile3`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemExtendedParameter {
    AddressRequirements(MemAddressRequirements),
    NumaNode(u32),
}

/// Default process heap handle returned by `GetProcessHeap`.
pub const DEFAULT_PROCESS_HEAP: HeapHandle = HeapHandle(0x0001_0000);

/// Validated `W^X` guest page protection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageProtection {
    NoAccess,
    ReadOnly,
    ReadWrite,
    Execute,
    ExecuteRead,
}

impl PageProtection {
    /// Converts a Win32 `PAGE_*` protection constant into a `W^X`-validated `PageProtection`
    /// plus whether `PAGE_GUARD` (`0x100`) is set.
    /// Rejects `PAGE_EXECUTE_READWRITE` (`0x40`), `PAGE_EXECUTE_WRITECOPY` (`0x80`),
    /// and `PAGE_NOACCESS | PAGE_GUARD`.
    pub fn from_win32_with_guard(protect: u32) -> Result<(Self, bool), AlError> {
        let base = protect & 0xFF;
        let modifiers = protect & !0xFF;
        if (modifiers & !PAGE_ALLOWED_MODIFIER_MASK) != 0 {
            return Err(AlError::invalid_input(
                "hle::vmem",
                format!("unsupported page protection modifier flags 0x{protect:x}"),
            ));
        }
        let has_guard = (protect & PAGE_GUARD) != 0;
        let prot = match base {
            PAGE_NOACCESS => {
                if has_guard {
                    return Err(AlError::invalid_input(
                        "hle::vmem",
                        "PAGE_GUARD cannot be combined with PAGE_NOACCESS",
                    ));
                }
                Self::NoAccess
            }
            PAGE_READONLY => Self::ReadOnly,
            PAGE_READWRITE | PAGE_WRITECOPY => Self::ReadWrite,
            PAGE_EXECUTE => Self::Execute,
            PAGE_EXECUTE_READ => Self::ExecuteRead,
            PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY => {
                return Err(AlError::new(
                    ErrorKind::PolicyViolation,
                    "hle::vmem",
                    format!(
                        "W^X policy violation: writable+executable protection 0x{protect:x} is forbidden"
                    ),
                ))
            }
            other => {
                return Err(AlError::invalid_input(
                    "hle::vmem",
                    format!("unsupported page protection 0x{other:x}"),
                ))
            }
        };
        Ok((prot, has_guard))
    }

    /// Converts a Win32 `PAGE_*` protection constant into a `W^X`-validated `PageProtection`.
    /// Rejects `PAGE_EXECUTE_READWRITE` (`0x40`) and `PAGE_EXECUTE_WRITECOPY` (`0x80`).
    pub fn from_win32(protect: u32) -> Result<Self, AlError> {
        Self::from_win32_with_guard(protect).map(|(prot, _)| prot)
    }

    /// Converts back to the canonical Win32 `PAGE_*` constant.
    #[must_use]
    pub const fn to_win32(self) -> u32 {
        match self {
            Self::NoAccess => PAGE_NOACCESS,
            Self::ReadOnly => PAGE_READONLY,
            Self::ReadWrite => PAGE_READWRITE,
            Self::Execute => PAGE_EXECUTE,
            Self::ExecuteRead => PAGE_EXECUTE_READ,
        }
    }

    #[must_use]
    pub const fn is_writable(self) -> bool {
        matches!(self, Self::ReadWrite)
    }

    #[must_use]
    pub const fn is_readable(self) -> bool {
        !matches!(self, Self::NoAccess)
    }

    #[must_use]
    pub const fn is_executable(self) -> bool {
        matches!(self, Self::Execute | Self::ExecuteRead)
    }
}

/// Guest `MEMORY_BASIC_INFORMATION` returned by `VirtualQuery`.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-memory_basic_information
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryBasicInformation {
    pub base_address: u64,
    pub allocation_base: u64,
    pub allocation_protect: u32,
    pub region_size: u64,
    pub state: u32,
    pub protect: u32,
}

/// Live snapshot of guest virtual memory and Win64 heap usage/health counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VmemStats {
    pub active_regions: usize,
    pub reserved_bytes: u64,
    pub committed_bytes: u64,
    pub free_va_blocks: usize,
    pub active_heaps: usize,
    pub active_heap_allocations: usize,
    pub active_heap_bytes: u64,
    pub rwx_rejections: u64,
    pub total_virtual_allocs: u64,
    pub total_virtual_protects: u64,
    pub total_virtual_frees: u64,
    pub total_virtual_queries: u64,
    pub total_heap_creates: u64,
    pub total_heap_allocs: u64,
    pub total_heap_reallocs: u64,
    pub total_heap_frees: u64,
    pub overlapping_regions_found: usize,
}

/// Hardware-style guest memory fault emitted on guard-page touch or protection violation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuestMemoryFault {
    /// One-shot `PAGE_GUARD` trigger (`STATUS_GUARD_PAGE_VIOLATION` = `0x8000_0001`).
    GuardPage { fault_va: u64, is_write: bool },
    /// Access violation (`STATUS_ACCESS_VIOLATION` = `0xC000_0005`).
    AccessViolation { fault_va: u64, is_write: bool },
    /// Unmapped or out-of-bounds guest address.
    InvalidAddress { fault_va: u64, is_write: bool },
}

impl GuestMemoryFault {
    /// Win32/NT exception code corresponding to this memory fault.
    #[must_use]
    pub const fn exception_code(self) -> u32 {
        match self {
            Self::GuardPage { .. } => 0x8000_0001,
            Self::AccessViolation { .. } | Self::InvalidAddress { .. } => 0xC000_0005,
        }
    }

    /// Guest virtual address that triggered the fault.
    #[must_use]
    pub const fn fault_va(self) -> u64 {
        match self {
            Self::GuardPage { fault_va, .. }
            | Self::AccessViolation { fault_va, .. }
            | Self::InvalidAddress { fault_va, .. } => fault_va,
        }
    }

    /// `ExceptionInformation[0]` access type (`0` = read, `1` = write).
    #[must_use]
    pub const fn access_kind(self) -> u64 {
        let is_write = match self {
            Self::GuardPage { is_write, .. }
            | Self::AccessViolation { is_write, .. }
            | Self::InvalidAddress { is_write, .. } => is_write,
        };
        if is_write {
            1
        } else {
            0
        }
    }

    /// Converts the fault into an `AlError`.
    #[must_use]
    pub fn into_error(self) -> AlError {
        match self {
            Self::GuardPage { fault_va, is_write } => AlError::new(
                ErrorKind::PolicyViolation,
                "hle::vmem",
                format!(
                    "guard page fault ({}) at guest VA 0x{fault_va:016x}",
                    if is_write { "write" } else { "read" }
                ),
            ),
            Self::AccessViolation { fault_va, is_write } => AlError::new(
                ErrorKind::PolicyViolation,
                "hle::vmem",
                format!(
                    "{} fault at guest VA 0x{fault_va:016x}",
                    if is_write { "write" } else { "read" }
                ),
            ),
            Self::InvalidAddress { fault_va, is_write } => AlError::invalid_input(
                "hle::vmem",
                format!(
                    "unmapped {} address 0x{fault_va:016x}",
                    if is_write { "write" } else { "read" }
                ),
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PageEntry {
    committed: bool,
    protect: PageProtection,
    guard: bool,
}

#[derive(Debug, Clone)]
struct FileMappingSection {
    max_size: u64,
    max_protect: PageProtection,
    committed: bool,
    backing: Arc<Mutex<Vec<u8>>>,
}

#[derive(Debug, Clone)]
struct VmemRegion {
    base: u64,
    size: u64,
    va_span: u64,
    alloc_protect: PageProtection,
    max_protect: Option<PageProtection>,
    is_placeholder: bool,
    is_heap_slab: bool,
    mapping_backing: Option<(Arc<Mutex<Vec<u8>>>, u64)>,
    pages: Vec<PageEntry>,
    page_data: BTreeMap<u64, Vec<u8>>,
}

impl VmemRegion {
    fn end(&self) -> u64 {
        self.base.saturating_add(self.va_span)
    }

    fn committed_end(&self) -> u64 {
        self.base.saturating_add(self.size)
    }
}

#[derive(Debug, Clone, Copy)]
struct HeapAllocMeta {
    slab_idx: usize,
    offset: u64,
    aligned_len: u64,
    requested_len: u64,
}

#[derive(Debug, Clone)]
struct HeapSlab {
    base: u64,
    size: u64,
    free_blocks: BTreeMap<u64, u64>,
    live_count: usize,
    data: Vec<u8>,
}

impl HeapSlab {
    fn new(base: u64, size: u64) -> Self {
        let mut free_blocks = BTreeMap::new();
        free_blocks.insert(0, size);
        Self {
            base,
            size,
            free_blocks,
            live_count: 0,
            data: vec![0u8; size as usize],
        }
    }

    fn alloc_block(&mut self, aligned_len: u64, zero: bool) -> Option<u64> {
        let found = self
            .free_blocks
            .iter()
            .find(|(_, len)| **len >= aligned_len)
            .map(|(off, len)| (*off, *len));
        let (off, avail) = found?;
        let next_off = off.checked_add(aligned_len)?;
        let start = usize::try_from(off).ok()?;
        let end = usize::try_from(next_off).ok()?;
        if end > self.data.len() {
            return None;
        }
        self.free_blocks.remove(&off);
        if avail > aligned_len {
            self.free_blocks.insert(next_off, avail - aligned_len);
        }
        if zero {
            self.data[start..end].fill(0);
        }
        self.live_count = self.live_count.saturating_add(1);
        Some(off)
    }

    fn free_block(&mut self, offset: u64, aligned_len: u64) {
        self.live_count = self.live_count.saturating_sub(1);
        insert_coalesced_range(&mut self.free_blocks, offset, aligned_len);
    }

    fn try_extend_in_place(&mut self, offset: u64, old_len: u64, new_len: u64, zero: bool) -> bool {
        let Some(tail) = offset.checked_add(old_len) else {
            return false;
        };
        let Some(extra) = new_len.checked_sub(old_len) else {
            return false;
        };
        let Some(&avail_after) = self.free_blocks.get(&tail) else {
            return false;
        };
        if avail_after < extra {
            return false;
        }
        let Some(next_tail) = tail.checked_add(extra) else {
            return false;
        };
        let (Ok(start), Ok(end)) = (usize::try_from(tail), usize::try_from(next_tail)) else {
            return false;
        };
        if end > self.data.len() {
            return false;
        }
        self.free_blocks.remove(&tail);
        if avail_after > extra {
            self.free_blocks.insert(next_tail, avail_after - extra);
        }
        if zero {
            self.data[start..end].fill(0);
        }
        true
    }

    fn shrink_in_place(&mut self, offset: u64, old_len: u64, new_len: u64) {
        if new_len < old_len {
            if let Some(tail) = offset.checked_add(new_len) {
                insert_coalesced_range(&mut self.free_blocks, tail, old_len - new_len);
            }
        }
    }
}

#[derive(Debug)]
struct HeapState {
    max_size: u64,
    slabs: Vec<HeapSlab>,
    allocs: BTreeMap<u64, HeapAllocMeta>,
}

struct VmemState {
    next_va_cursor: u64,
    va_limit: u64,
    free_va_ranges: BTreeMap<u64, u64>,
    regions: BTreeMap<u64, VmemRegion>,
    next_mapping_id: u64,
    file_mappings: BTreeMap<u64, FileMappingSection>,
    mapped_views: BTreeMap<u64, u64>,
    next_heap_id: u64,
    heaps: BTreeMap<u64, HeapState>,
    ptr_to_heap: BTreeMap<u64, u64>,
}

/// Thread-safe, `W^X`-enforcing guest virtual memory and Win64 heap manager.
pub struct GuestVmemManager {
    state: Mutex<VmemState>,
    rwx_rejections: AtomicU64,
    total_virtual_allocs: AtomicU64,
    total_virtual_protects: AtomicU64,
    total_virtual_frees: AtomicU64,
    total_virtual_queries: AtomicU64,
    total_heap_creates: AtomicU64,
    total_heap_allocs: AtomicU64,
    total_heap_reallocs: AtomicU64,
    total_heap_frees: AtomicU64,
}

impl Default for GuestVmemManager {
    fn default() -> Self {
        Self::new()
    }
}

impl GuestVmemManager {
    /// Creates an isolated guest virtual memory manager pre-seeded with the default process heap.
    #[must_use]
    pub fn new() -> Self {
        let mut inner = VmemState {
            next_va_cursor: DEFAULT_VA_BASE,
            va_limit: DEFAULT_VA_LIMIT,
            free_va_ranges: BTreeMap::new(),
            regions: BTreeMap::new(),
            next_mapping_id: 0x0002_0000,
            file_mappings: BTreeMap::new(),
            mapped_views: BTreeMap::new(),
            next_heap_id: DEFAULT_PROCESS_HEAP.0 + 0x1000,
            heaps: BTreeMap::new(),
            ptr_to_heap: BTreeMap::new(),
        };
        let slab_base = virtual_alloc_locked(
            &mut inner,
            None,
            DEFAULT_HEAP_SLAB_BYTES,
            MEM_RESERVE | MEM_COMMIT,
            PageProtection::ReadWrite,
            false,
        )
        .expect("initial process heap slab fits in guest VA space");
        if let Some(reg) = inner.regions.get_mut(&slab_base) {
            reg.is_heap_slab = true;
        }
        inner.heaps.insert(
            DEFAULT_PROCESS_HEAP.0,
            HeapState {
                max_size: 0,
                slabs: vec![HeapSlab::new(slab_base, DEFAULT_HEAP_SLAB_BYTES)],
                allocs: BTreeMap::new(),
            },
        );

        Self {
            state: Mutex::new(inner),
            rwx_rejections: AtomicU64::new(0),
            total_virtual_allocs: AtomicU64::new(0),
            total_virtual_protects: AtomicU64::new(0),
            total_virtual_frees: AtomicU64::new(0),
            total_virtual_queries: AtomicU64::new(0),
            total_heap_creates: AtomicU64::new(0),
            total_heap_allocs: AtomicU64::new(0),
            total_heap_reallocs: AtomicU64::new(0),
            total_heap_frees: AtomicU64::new(0),
        }
    }

    /// Returns the default process heap handle (`GetProcessHeap`).
    #[must_use]
    pub const fn get_process_heap(&self) -> HeapHandle {
        DEFAULT_PROCESS_HEAP
    }

    /// Enforces `W^X` protection validation, counting rejected RWX attempts.
    fn validate_wx_with_guard(&self, protect: u32) -> Result<(PageProtection, bool), AlError> {
        match PageProtection::from_win32_with_guard(protect) {
            Ok(p) => Ok(p),
            Err(err) => {
                if err.kind() == ErrorKind::PolicyViolation {
                    self.rwx_rejections.fetch_add(1, Ordering::Relaxed);
                }
                Err(err)
            }
        }
    }

    /// Win32 `VirtualAlloc`: reserves and/or commits guest pages with strict `W^X` enforcement.
    pub fn virtual_alloc(
        &self,
        addr: Option<u64>,
        size: u64,
        alloc_type: u32,
        protect: u32,
    ) -> Result<u64, AlError> {
        let (validated_prot, guard_flag) = self.validate_wx_with_guard(protect)?;
        let req_addr = addr.filter(|&a| a != 0);
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let base = match virtual_alloc_locked(
            &mut guard,
            req_addr,
            size,
            alloc_type,
            validated_prot,
            guard_flag,
        ) {
            Ok(b) => b,
            Err(err) => {
                if err.kind() == ErrorKind::PolicyViolation {
                    self.rwx_rejections.fetch_add(1, Ordering::Relaxed);
                }
                return Err(err);
            }
        };
        self.total_virtual_allocs.fetch_add(1, Ordering::Relaxed);
        Ok(base)
    }

    /// Win32 `VirtualAlloc2`: supports placeholder reservation/replacement, custom alignment,
    /// address-window constraints (`MEM_ADDRESS_REQUIREMENTS`), and strict `W^X`.
    pub fn virtual_alloc2(
        &self,
        addr: Option<u64>,
        size: u64,
        alloc_type: u32,
        protect: u32,
        extended_params: &[MemExtendedParameter],
    ) -> Result<u64, AlError> {
        let (validated_prot, guard_flag) = self.validate_wx_with_guard(protect)?;
        let req_addr = addr.filter(|&a| a != 0);
        let addr_reqs = extract_addr_requirements(extended_params)?;
        let is_placeholder = (alloc_type & MEM_RESERVE_PLACEHOLDER) != 0;
        let is_replace =
            (alloc_type & MEM_REPLACE_PLACEHOLDER) != 0 && (alloc_type & MEM_RESERVE) != 0;

        if is_placeholder && is_replace {
            return Err(AlError::invalid_input(
                "hle::vmem",
                "VirtualAlloc2 cannot combine MEM_RESERVE_PLACEHOLDER and MEM_REPLACE_PLACEHOLDER",
            ));
        }
        if is_placeholder
            && ((alloc_type & MEM_COMMIT) != 0 || validated_prot != PageProtection::NoAccess)
        {
            return Err(AlError::invalid_input(
                "hle::vmem",
                "MEM_RESERVE_PLACEHOLDER requires MEM_RESERVE | MEM_RESERVE_PLACEHOLDER and PAGE_NOACCESS",
            ));
        }
        if is_placeholder {
            if size == 0 || (size % GUEST_ALLOC_GRANULARITY) != 0 {
                return Err(AlError::invalid_input(
                    "hle::vmem",
                    "MEM_RESERVE_PLACEHOLDER requires 64 KiB aligned non-zero size",
                ));
            }
            if let Some(a) = req_addr {
                if (a % GUEST_ALLOC_GRANULARITY) != 0 {
                    return Err(AlError::invalid_input(
                        "hle::vmem",
                        "MEM_RESERVE_PLACEHOLDER requires 64 KiB aligned base address",
                    ));
                }
            }
        }

        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let base = if is_replace {
            let target = req_addr.ok_or_else(|| {
                AlError::invalid_input(
                    "hle::vmem",
                    "MEM_REPLACE_PLACEHOLDER requires non-null target address",
                )
            })?;
            replace_placeholder_locked(
                &mut guard,
                target,
                size,
                (alloc_type & MEM_COMMIT) != 0,
                validated_prot,
                guard_flag,
                None,
            )?
        } else {
            match virtual_alloc2_locked(
                &mut guard,
                req_addr,
                size,
                alloc_type,
                validated_prot,
                guard_flag,
                is_placeholder,
                addr_reqs,
            ) {
                Ok(b) => b,
                Err(err) => {
                    if err.kind() == ErrorKind::PolicyViolation {
                        self.rwx_rejections.fetch_add(1, Ordering::Relaxed);
                    }
                    return Err(err);
                }
            }
        };
        self.total_virtual_allocs.fetch_add(1, Ordering::Relaxed);
        Ok(base)
    }

    /// Win32 `CreateFileMapping2`: creates a virtual section backed by anonymous pagefile storage
    /// with strict `W^X` protection enforcement.
    pub fn create_file_mapping2(
        &self,
        protect: u32,
        maximum_size: u64,
        extended_params: &[MemExtendedParameter],
    ) -> Result<FileMappingHandle, AlError> {
        if maximum_size == 0 {
            return Err(AlError::invalid_input(
                "hle::vmem",
                "CreateFileMapping2 requires non-zero maximum_size",
            ));
        }
        let sec_flags = protect & 0xFF00_0000;
        let page_prot = protect & 0x00FF_FFFF;
        let _ = extract_addr_requirements(extended_params)?;
        let (max_protect, has_guard) = self.validate_wx_with_guard(page_prot)?;
        if has_guard {
            return Err(AlError::invalid_input(
                "hle::vmem",
                "CreateFileMapping2 does not permit PAGE_GUARD",
            ));
        }
        let aligned_max = align_up_checked(maximum_size, GUEST_PAGE_SIZE)?;
        if aligned_max > MAX_FILE_MAPPING_BYTES {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::vmem",
                format!(
                    "CreateFileMapping2 aligned size {aligned_max} exceeds {MAX_FILE_MAPPING_BYTES} byte limit"
                ),
            ));
        }
        let committed = (sec_flags & SEC_RESERVE) == 0;
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.file_mappings.len() >= MAX_ACTIVE_FILE_MAPPINGS {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::vmem",
                format!(
                    "CreateFileMapping2 active handle limit ({MAX_ACTIVE_FILE_MAPPINGS}) reached"
                ),
            ));
        }
        let mut seen_backings = std::collections::BTreeSet::new();
        let mut current_total_mapping_bytes = 0u64;
        for s in guard.file_mappings.values() {
            if seen_backings.insert(Arc::as_ptr(&s.backing) as usize) {
                current_total_mapping_bytes =
                    current_total_mapping_bytes.saturating_add(s.max_size);
            }
        }
        for reg in guard.regions.values() {
            if let Some((backing, _)) = &reg.mapping_backing {
                if seen_backings.insert(Arc::as_ptr(backing) as usize) {
                    let len = backing
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .len() as u64;
                    current_total_mapping_bytes = current_total_mapping_bytes.saturating_add(len);
                }
            }
        }
        if current_total_mapping_bytes.saturating_add(aligned_max) > MAX_TOTAL_FILE_MAPPING_BYTES {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::vmem",
                format!(
                    "CreateFileMapping2 cumulative backing exceeds {MAX_TOTAL_FILE_MAPPING_BYTES} byte limit"
                ),
            ));
        }
        let id = guard.next_mapping_id;
        guard.next_mapping_id = id.checked_add(1).ok_or_else(|| {
            AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::vmem",
                "file mapping handle space exhausted",
            )
        })?;
        guard.file_mappings.insert(
            id,
            FileMappingSection {
                max_size: aligned_max,
                max_protect,
                committed,
                backing: Arc::new(Mutex::new(vec![0u8; aligned_max as usize])),
            },
        );
        Ok(FileMappingHandle(id))
    }

    /// Win32 `MapViewOfFile3`: maps a file mapping section view into guest VA space,
    /// supporting `MEM_REPLACE_PLACEHOLDER` and `MemAddressRequirements`.
    #[allow(clippy::too_many_arguments)]
    pub fn map_view_of_file3(
        &self,
        mapping: FileMappingHandle,
        base_address: Option<u64>,
        offset: u64,
        view_size: u64,
        alloc_type: u32,
        page_protection: u32,
        extended_params: &[MemExtendedParameter],
    ) -> Result<u64, AlError> {
        if (offset % GUEST_ALLOC_GRANULARITY) != 0 {
            return Err(AlError::invalid_input(
                "hle::vmem",
                format!("MapViewOfFile3 offset 0x{offset:x} must be 64 KiB aligned"),
            ));
        }
        if let Some(a) = base_address {
            if a != 0 && (a % GUEST_ALLOC_GRANULARITY) != 0 {
                return Err(AlError::invalid_input(
                    "hle::vmem",
                    format!("MapViewOfFile3 base_address 0x{a:x} must be 64 KiB aligned"),
                ));
            }
        }
        let (prot, has_guard) = self.validate_wx_with_guard(page_protection)?;
        if has_guard {
            return Err(AlError::invalid_input(
                "hle::vmem",
                "MapViewOfFile3 cannot combine PAGE_GUARD",
            ));
        }
        let addr_reqs = extract_addr_requirements(extended_params)?;
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let section = guard
            .file_mappings
            .get(&mapping.0)
            .cloned()
            .ok_or_else(|| {
                AlError::invalid_input(
                    "hle::vmem",
                    format!("unknown file mapping handle 0x{:x}", mapping.0),
                )
            })?;
        if prot.is_writable() && !section.max_protect.is_writable() {
            if section.max_protect.is_executable() {
                self.rwx_rejections.fetch_add(1, Ordering::Relaxed);
                return Err(AlError::new(
                    ErrorKind::PolicyViolation,
                    "hle::vmem",
                    "W^X policy violation: MapViewOfFile3 cannot map executable section as writable",
                ));
            }
            return Err(AlError::invalid_input(
                "hle::vmem",
                "MapViewOfFile3 requested write access on read-only section",
            ));
        }
        if prot.is_executable() && !section.max_protect.is_executable() {
            if section.max_protect.is_writable() {
                self.rwx_rejections.fetch_add(1, Ordering::Relaxed);
                return Err(AlError::new(
                    ErrorKind::PolicyViolation,
                    "hle::vmem",
                    "W^X policy violation: MapViewOfFile3 cannot map writable section as executable",
                ));
            }
            return Err(AlError::invalid_input(
                "hle::vmem",
                "MapViewOfFile3 requested execute access on non-executable section",
            ));
        }
        if offset >= section.max_size {
            return Err(AlError::invalid_input(
                "hle::vmem",
                "MapViewOfFile3 offset exceeds section maximum size",
            ));
        }
        let effective_size = if view_size == 0 {
            section.max_size - offset
        } else {
            let aligned = align_up_checked(view_size, GUEST_PAGE_SIZE)?;
            let end_off = offset.checked_add(aligned).ok_or_else(|| {
                AlError::invalid_input("hle::vmem", "MapViewOfFile3 offset + view_size overflow")
            })?;
            if end_off > section.max_size {
                return Err(AlError::invalid_input(
                    "hle::vmem",
                    "MapViewOfFile3 view range exceeds section maximum size",
                ));
            }
            aligned
        };

        let is_replace = (alloc_type & MEM_REPLACE_PLACEHOLDER) != 0;
        let view_base = if is_replace {
            let target = base_address.filter(|&a| a != 0).ok_or_else(|| {
                AlError::invalid_input(
                    "hle::vmem",
                    "MapViewOfFile3(MEM_REPLACE_PLACEHOLDER) requires non-null base_address",
                )
            })?;
            let base = replace_placeholder_locked(
                &mut guard,
                target,
                effective_size,
                section.committed,
                prot,
                false,
                Some((Arc::clone(&section.backing), offset)),
            )?;
            if let Some(reg) = guard.regions.get_mut(&base) {
                reg.max_protect = Some(section.max_protect);
            }
            base
        } else {
            let base = virtual_alloc2_locked(
                &mut guard,
                base_address.filter(|&a| a != 0),
                effective_size,
                MEM_RESERVE | if section.committed { MEM_COMMIT } else { 0 },
                prot,
                false,
                false,
                addr_reqs,
            )?;
            if let Some(reg) = guard.regions.get_mut(&base) {
                reg.mapping_backing = Some((Arc::clone(&section.backing), offset));
                reg.max_protect = Some(section.max_protect);
            }
            base
        };
        guard.mapped_views.insert(view_base, mapping.0);
        self.total_virtual_allocs.fetch_add(1, Ordering::Relaxed);
        Ok(view_base)
    }

    /// Win32 `UnmapViewOfFile` / `UnmapViewOfFile2`: unmaps a view created by `MapViewOfFile3`
    /// and returns `MEM_RELEASE` (or restores placeholder if `MEM_PRESERVE_PLACEHOLDER` is set).
    pub fn unmap_view_of_file(&self, base_address: u64, flags: u32) -> Result<(), AlError> {
        if (flags & !MEM_PRESERVE_PLACEHOLDER) != 0 {
            return Err(AlError::invalid_input(
                "hle::vmem",
                format!("UnmapViewOfFile2 unsupported flags 0x{flags:x}"),
            ));
        }
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.mapped_views.remove(&base_address).ok_or_else(|| {
            AlError::invalid_input(
                "hle::vmem",
                format!("UnmapViewOfFile2 unknown view base 0x{base_address:016x}"),
            )
        })?;
        if (flags & MEM_PRESERVE_PLACEHOLDER) != 0 {
            let reg = guard.regions.get_mut(&base_address).ok_or_else(|| {
                AlError::invalid_input("hle::vmem", "missing mapped region for UnmapViewOfFile2")
            })?;
            reg.mapping_backing = None;
            reg.max_protect = None;
            reg.is_placeholder = true;
            reg.alloc_protect = PageProtection::NoAccess;
            reg.size = reg.va_span;
            let page_count = (reg.va_span / GUEST_PAGE_SIZE) as usize;
            reg.pages = vec![
                PageEntry {
                    committed: false,
                    protect: PageProtection::NoAccess,
                    guard: false,
                };
                page_count
            ];
            reg.page_data.clear();
        } else {
            let _ = virtual_free_locked(&mut guard, base_address, 0, MEM_RELEASE, true)?;
        }
        Ok(())
    }

    /// Closes a `CreateFileMapping2` handle (existing mapped views continue holding `Arc` backing).
    pub fn close_file_mapping(&self, mapping: FileMappingHandle) -> bool {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .file_mappings
            .remove(&mapping.0)
            .is_some()
    }

    /// Win32 `VirtualProtect`: updates page protections on committed pages and returns old protection.
    /// Rejects `PAGE_EXECUTE_READWRITE` / `PAGE_EXECUTE_WRITECOPY` (`W^X`).
    pub fn virtual_protect(&self, addr: u64, size: u64, new_protect: u32) -> Result<u32, AlError> {
        let (new_prot, new_guard) = self.validate_wx_with_guard(new_protect)?;
        if addr == 0 || size == 0 {
            return Err(AlError::invalid_input(
                "hle::vmem",
                "VirtualProtect requires non-zero addr and size",
            ));
        }
        let page_start = align_down(addr, GUEST_PAGE_SIZE);
        let raw_end = addr.checked_add(size).ok_or_else(|| {
            AlError::invalid_input("hle::vmem", "VirtualProtect addr + size overflow")
        })?;
        let page_end = align_up_checked(raw_end, GUEST_PAGE_SIZE)?;

        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (_, region) = find_region_mut(&mut guard.regions, page_start, page_end)?;
        if region.is_placeholder {
            return Err(AlError::invalid_input(
                "hle::vmem",
                format!(
                    "VirtualProtect cannot protect unreplaced placeholder at 0x{page_start:016x}"
                ),
            ));
        }
        if let Some(max_prot) = region.max_protect {
            if new_prot.is_writable() && !max_prot.is_writable() {
                if max_prot.is_executable() {
                    self.rwx_rejections.fetch_add(1, Ordering::Relaxed);
                    return Err(AlError::new(
                        ErrorKind::PolicyViolation,
                        "hle::vmem",
                        "W^X policy violation: VirtualProtect cannot make executable section view writable",
                    ));
                }
                return Err(AlError::invalid_input(
                    "hle::vmem",
                    "VirtualProtect cannot grant write access on read-only file mapping view",
                ));
            }
            if new_prot.is_executable() && !max_prot.is_executable() {
                if max_prot.is_writable() {
                    self.rwx_rejections.fetch_add(1, Ordering::Relaxed);
                    return Err(AlError::new(
                        ErrorKind::PolicyViolation,
                        "hle::vmem",
                        "W^X policy violation: VirtualProtect cannot make writable section view executable",
                    ));
                }
                return Err(AlError::invalid_input(
                    "hle::vmem",
                    "VirtualProtect cannot grant execute access on non-executable file mapping view",
                ));
            }
        }
        let start_idx = ((page_start - region.base) / GUEST_PAGE_SIZE) as usize;
        let end_idx = ((page_end - region.base) / GUEST_PAGE_SIZE) as usize;

        for entry in &region.pages[start_idx..end_idx] {
            if !entry.committed {
                return Err(AlError::invalid_input(
                    "hle::vmem",
                    format!("VirtualProtect on uncommitted page at 0x{page_start:016x}"),
                ));
            }
        }
        let old_prot = region.pages[start_idx].protect.to_win32()
            | if region.pages[start_idx].guard {
                PAGE_GUARD
            } else {
                0
            };
        for entry in &mut region.pages[start_idx..end_idx] {
            entry.protect = new_prot;
            entry.guard = new_guard;
        }
        self.total_virtual_protects.fetch_add(1, Ordering::Relaxed);
        Ok(old_prot)
    }

    /// Win32 `VirtualFree`: supports `MEM_DECOMMIT` (for committed pages) and `MEM_RELEASE` (`size == 0`).
    pub fn virtual_free(&self, addr: u64, size: u64, free_type: u32) -> Result<u64, AlError> {
        if addr == 0 {
            return Err(AlError::invalid_input(
                "hle::vmem",
                "VirtualFree requires non-null address",
            ));
        }
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let freed = virtual_free_locked(&mut guard, addr, size, free_type, false)?;
        self.total_virtual_frees.fetch_add(1, Ordering::Relaxed);
        Ok(freed)
    }

    /// Win32 `VirtualQuery`: inspects the contiguous region state & protection starting at `addr`.
    pub fn virtual_query(&self, addr: u64) -> Result<MemoryBasicInformation, AlError> {
        let page_addr = align_down(addr, GUEST_PAGE_SIZE);
        let guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.total_virtual_queries.fetch_add(1, Ordering::Relaxed);

        if let Some((_, region)) = guard
            .regions
            .range(..=page_addr)
            .next_back()
            .filter(|(_, r)| page_addr >= r.base && page_addr < r.committed_end())
        {
            let idx = ((page_addr - region.base) / GUEST_PAGE_SIZE) as usize;
            let first = region.pages[idx];
            let mut run = 1usize;
            while idx + run < region.pages.len() && region.pages[idx + run] == first {
                run += 1;
            }
            return Ok(MemoryBasicInformation {
                base_address: page_addr,
                allocation_base: region.base,
                allocation_protect: region.alloc_protect.to_win32(),
                region_size: (run as u64) * GUEST_PAGE_SIZE,
                state: if first.committed {
                    MEM_COMMIT
                } else {
                    MEM_RESERVE
                },
                protect: if first.committed {
                    first.protect.to_win32() | if first.guard { PAGE_GUARD } else { 0 }
                } else {
                    0
                },
            });
        }

        let next_base = guard
            .regions
            .range(page_addr..)
            .next()
            .map_or(guard.va_limit, |(b, _)| *b);
        let region_size = next_base.saturating_sub(page_addr).max(GUEST_PAGE_SIZE);
        Ok(MemoryBasicInformation {
            base_address: page_addr,
            allocation_base: 0,
            allocation_protect: 0,
            region_size,
            state: MEM_FREE,
            protect: PAGE_NOACCESS,
        })
    }

    /// Writes bytes into committed, writable guest pages inside `GuestVmemManager`,
    /// returning structured [`GuestMemoryFault`] details on `PAGE_GUARD` or access violations.
    pub fn write_guest_bytes_fault_aware(
        &self,
        addr: u64,
        data: &[u8],
    ) -> Result<(), GuestMemoryFault> {
        if data.is_empty() {
            return Ok(());
        }
        let end_addr =
            addr.checked_add(data.len() as u64)
                .ok_or(GuestMemoryFault::InvalidAddress {
                    fault_va: addr,
                    is_write: true,
                })?;
        let page_start = align_down(addr, GUEST_PAGE_SIZE);
        let page_end = align_up_checked(end_addr, GUEST_PAGE_SIZE).map_err(|_| {
            GuestMemoryFault::InvalidAddress {
                fault_va: addr,
                is_write: true,
            }
        })?;
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let is_heap_slab =
            {
                let (_, region) = find_region_mut(&mut guard.regions, page_start, page_end)
                    .map_err(|_| GuestMemoryFault::InvalidAddress {
                        fault_va: addr,
                        is_write: true,
                    })?;
                let start_idx = ((page_start - region.base) / GUEST_PAGE_SIZE) as usize;
                let end_idx = ((page_end - region.base) / GUEST_PAGE_SIZE) as usize;
                for (rel_idx, entry) in region.pages[start_idx..end_idx].iter_mut().enumerate() {
                    let page_va = page_start + (rel_idx as u64) * GUEST_PAGE_SIZE;
                    let fault_va = addr.max(page_va);
                    if !entry.committed || !entry.protect.is_writable() {
                        return Err(GuestMemoryFault::AccessViolation {
                            fault_va,
                            is_write: true,
                        });
                    }
                    if entry.guard {
                        // Windows PAGE_GUARD is one-shot: clearing the guard bit on first touch.
                        entry.guard = false;
                        return Err(GuestMemoryFault::GuardPage {
                            fault_va,
                            is_write: true,
                        });
                    }
                }
                region.is_heap_slab
            };
        if is_heap_slab {
            if let Some(&heap_id) = guard.ptr_to_heap.range(..=addr).next_back().map(|(_, h)| h) {
                if let Some(heap) = guard.heaps.get_mut(&heap_id) {
                    if let Some((&alloc_base, meta)) = heap.allocs.range(..=addr).next_back() {
                        if alloc_base
                            .checked_add(meta.aligned_len)
                            .is_some_and(|alloc_end| end_addr <= alloc_end)
                        {
                            let inner_off = (addr - alloc_base) as usize;
                            let slab = &mut heap.slabs[meta.slab_idx];
                            let s = meta.offset as usize + inner_off;
                            if s.checked_add(data.len())
                                .is_some_and(|e| e <= slab.data.len())
                            {
                                slab.data[s..s + data.len()].copy_from_slice(data);
                                return Ok(());
                            }
                        }
                    }
                }
            }
            return Err(GuestMemoryFault::AccessViolation {
                fault_va: addr,
                is_write: true,
            });
        }
        let (_, region) =
            find_region_mut(&mut guard.regions, page_start, page_end).map_err(|_| {
                GuestMemoryFault::InvalidAddress {
                    fault_va: addr,
                    is_write: true,
                }
            })?;
        if let Some((backing, map_off)) = &region.mapping_backing {
            let rel_off = map_off
                .checked_add(addr - region.base)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or(GuestMemoryFault::AccessViolation {
                    fault_va: addr,
                    is_write: true,
                })?;
            let mut slice = backing
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if rel_off
                .checked_add(data.len())
                .is_some_and(|end| end <= slice.len())
            {
                slice[rel_off..rel_off + data.len()].copy_from_slice(data);
                return Ok(());
            }
            return Err(GuestMemoryFault::AccessViolation {
                fault_va: addr,
                is_write: true,
            });
        }
        let mut cursor = 0usize;
        while cursor < data.len() {
            let cur_va = addr + cursor as u64;
            let page_base = align_down(cur_va, GUEST_PAGE_SIZE);
            let page_off = (cur_va - page_base) as usize;
            let chunk = (GUEST_PAGE_SIZE as usize - page_off).min(data.len() - cursor);
            let page_buf = region
                .page_data
                .entry(page_base)
                .or_insert_with(|| vec![0u8; GUEST_PAGE_SIZE as usize]);
            page_buf[page_off..page_off + chunk].copy_from_slice(&data[cursor..cursor + chunk]);
            cursor += chunk;
        }
        Ok(())
    }

    /// Writes bytes into committed, writable guest pages inside `GuestVmemManager`.
    pub fn write_guest_bytes(&self, addr: u64, data: &[u8]) -> Result<(), AlError> {
        self.write_guest_bytes_fault_aware(addr, data)
            .map_err(GuestMemoryFault::into_error)
    }

    /// Reads bytes from committed, readable guest pages inside `GuestVmemManager`,
    /// returning structured [`GuestMemoryFault`] details on `PAGE_GUARD` or access violations.
    pub fn read_guest_bytes_fault_aware(
        &self,
        addr: u64,
        len: usize,
    ) -> Result<Vec<u8>, GuestMemoryFault> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let end_addr = addr
            .checked_add(len as u64)
            .ok_or(GuestMemoryFault::InvalidAddress {
                fault_va: addr,
                is_write: false,
            })?;
        let page_start = align_down(addr, GUEST_PAGE_SIZE);
        let page_end = align_up_checked(end_addr, GUEST_PAGE_SIZE).map_err(|_| {
            GuestMemoryFault::InvalidAddress {
                fault_va: addr,
                is_write: false,
            }
        })?;
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let is_heap_slab =
            {
                let (_, region) = find_region_mut(&mut guard.regions, page_start, page_end)
                    .map_err(|_| GuestMemoryFault::InvalidAddress {
                        fault_va: addr,
                        is_write: false,
                    })?;
                let start_idx = ((page_start - region.base) / GUEST_PAGE_SIZE) as usize;
                let end_idx = ((page_end - region.base) / GUEST_PAGE_SIZE) as usize;
                for (rel_idx, entry) in region.pages[start_idx..end_idx].iter_mut().enumerate() {
                    let page_va = page_start + (rel_idx as u64) * GUEST_PAGE_SIZE;
                    let fault_va = addr.max(page_va);
                    if !entry.committed || !entry.protect.is_readable() {
                        return Err(GuestMemoryFault::AccessViolation {
                            fault_va,
                            is_write: false,
                        });
                    }
                    if entry.guard {
                        entry.guard = false;
                        return Err(GuestMemoryFault::GuardPage {
                            fault_va,
                            is_write: false,
                        });
                    }
                }
                region.is_heap_slab
            };
        if is_heap_slab {
            if let Some(&heap_id) = guard.ptr_to_heap.range(..=addr).next_back().map(|(_, h)| h) {
                if let Some(heap) = guard.heaps.get(&heap_id) {
                    if let Some((&alloc_base, meta)) = heap.allocs.range(..=addr).next_back() {
                        if alloc_base
                            .checked_add(meta.aligned_len)
                            .is_some_and(|alloc_end| end_addr <= alloc_end)
                        {
                            let inner_off = (addr - alloc_base) as usize;
                            let slab = &heap.slabs[meta.slab_idx];
                            let s = meta.offset as usize + inner_off;
                            if s.checked_add(len).is_some_and(|e| e <= slab.data.len()) {
                                return Ok(slab.data[s..s + len].to_vec());
                            }
                        }
                    }
                }
            }
            return Err(GuestMemoryFault::AccessViolation {
                fault_va: addr,
                is_write: false,
            });
        }
        let (_, region) =
            find_region_mut(&mut guard.regions, page_start, page_end).map_err(|_| {
                GuestMemoryFault::InvalidAddress {
                    fault_va: addr,
                    is_write: false,
                }
            })?;
        if let Some((backing, map_off)) = &region.mapping_backing {
            let rel_off = map_off
                .checked_add(addr - region.base)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or(GuestMemoryFault::AccessViolation {
                    fault_va: addr,
                    is_write: false,
                })?;
            let slice = backing
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if rel_off
                .checked_add(len)
                .is_some_and(|end| end <= slice.len())
            {
                return Ok(slice[rel_off..rel_off + len].to_vec());
            }
            return Err(GuestMemoryFault::AccessViolation {
                fault_va: addr,
                is_write: false,
            });
        }
        let mut out = vec![0u8; len];
        let mut cursor = 0usize;
        while cursor < len {
            let cur_va = addr + cursor as u64;
            let page_base = align_down(cur_va, GUEST_PAGE_SIZE);
            let page_off = (cur_va - page_base) as usize;
            let chunk = (GUEST_PAGE_SIZE as usize - page_off).min(len - cursor);
            if let Some(page_buf) = region.page_data.get(&page_base) {
                out[cursor..cursor + chunk].copy_from_slice(&page_buf[page_off..page_off + chunk]);
            }
            cursor += chunk;
        }
        Ok(out)
    }

    /// Reads bytes from committed, readable guest pages inside `GuestVmemManager`.
    pub fn read_guest_bytes(&self, addr: u64, len: usize) -> Result<Vec<u8>, AlError> {
        self.read_guest_bytes_fault_aware(addr, len)
            .map_err(GuestMemoryFault::into_error)
    }

    /// Win32 `HeapCreate`: creates a private non-executable heap backed by `VirtualAlloc`.
    /// Rejects `HEAP_CREATE_ENABLE_EXECUTE` (`W^X`).
    pub fn heap_create(
        &self,
        options: u32,
        initial_size: u64,
        maximum_size: u64,
    ) -> Result<HeapHandle, AlError> {
        if options & HEAP_CREATE_ENABLE_EXECUTE != 0 {
            self.rwx_rejections.fetch_add(1, Ordering::Relaxed);
            return Err(AlError::new(
                ErrorKind::PolicyViolation,
                "hle::vmem",
                "W^X policy violation: HEAP_CREATE_ENABLE_EXECUTE is forbidden",
            ));
        }
        let slab_bytes = align_up_checked(
            initial_size.max(GUEST_ALLOC_GRANULARITY),
            GUEST_ALLOC_GRANULARITY,
        )?;
        if slab_bytes > MAX_HEAP_SLAB_BYTES {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::vmem",
                format!(
                    "HeapCreate initial slab {slab_bytes} exceeds {MAX_HEAP_SLAB_BYTES} byte limit"
                ),
            ));
        }
        if maximum_size != 0 && maximum_size < slab_bytes {
            return Err(AlError::invalid_input(
                "hle::vmem",
                "HeapCreate maximum_size cannot be smaller than initial_size",
            ));
        }
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.heaps.len() >= MAX_ACTIVE_HEAPS {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::vmem",
                format!("HeapCreate active heap limit ({MAX_ACTIVE_HEAPS}) reached"),
            ));
        }
        let slab_base = virtual_alloc_locked(
            &mut guard,
            None,
            slab_bytes,
            MEM_RESERVE | MEM_COMMIT,
            PageProtection::ReadWrite,
            false,
        )?;
        if let Some(reg) = guard.regions.get_mut(&slab_base) {
            reg.is_heap_slab = true;
        }
        let id = guard.next_heap_id;
        guard.next_heap_id = id.checked_add(0x1000).ok_or_else(|| {
            AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::vmem",
                "heap handle space exhausted",
            )
        })?;
        let handle = HeapHandle(id);
        guard.heaps.insert(
            id,
            HeapState {
                max_size: maximum_size,
                slabs: vec![HeapSlab::new(slab_base, slab_bytes)],
                allocs: BTreeMap::new(),
            },
        );
        self.total_heap_creates.fetch_add(1, Ordering::Relaxed);
        Ok(handle)
    }

    /// Win32 `HeapAlloc`: allocates a 16-byte aligned block from `heap` (grows via `VirtualAlloc`).
    pub fn heap_alloc(&self, heap: HeapHandle, flags: u32, bytes: u64) -> Result<u64, AlError> {
        let aligned_len = align_up_checked(bytes.max(1), HEAP_BLOCK_ALIGNMENT)?;
        if aligned_len > MAX_HEAP_SLAB_BYTES {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::vmem",
                format!("HeapAlloc size {aligned_len} exceeds {MAX_HEAP_SLAB_BYTES} byte limit"),
            ));
        }
        let zero = (flags & HEAP_ZERO_MEMORY) != 0;

        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let ptr = heap_alloc_locked(&mut guard, heap, aligned_len, bytes, zero)?;
        self.total_heap_allocs.fetch_add(1, Ordering::Relaxed);
        Ok(ptr)
    }

    /// Win32 `HeapReAlloc`: resizes an active heap allocation, preserving existing contents.
    pub fn heap_realloc(
        &self,
        heap: HeapHandle,
        flags: u32,
        ptr: u64,
        bytes: u64,
    ) -> Result<u64, AlError> {
        if ptr == 0 {
            return Err(AlError::invalid_input(
                "hle::vmem",
                "HeapReAlloc requires non-null pointer",
            ));
        }
        let aligned_new = align_up_checked(bytes.max(1), HEAP_BLOCK_ALIGNMENT)?;
        if aligned_new > MAX_HEAP_SLAB_BYTES {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::vmem",
                format!("HeapReAlloc size {aligned_new} exceeds {MAX_HEAP_SLAB_BYTES} byte limit"),
            ));
        }
        let zero = (flags & HEAP_ZERO_MEMORY) != 0;

        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let hstate = guard.heaps.get_mut(&heap.0).ok_or_else(|| {
            AlError::invalid_input("hle::vmem", format!("unknown heap handle 0x{:x}", heap.0))
        })?;
        let old_meta = *hstate.allocs.get(&ptr).ok_or_else(|| {
            AlError::invalid_input("hle::vmem", format!("invalid HeapReAlloc ptr 0x{ptr:016x}"))
        })?;

        if aligned_new <= old_meta.aligned_len {
            let slab = &mut hstate.slabs[old_meta.slab_idx];
            slab.shrink_in_place(old_meta.offset, old_meta.aligned_len, aligned_new);
            if zero && bytes > old_meta.requested_len {
                let z_start = old_meta.offset as usize + old_meta.requested_len as usize;
                let z_end = old_meta.offset as usize + (bytes.min(aligned_new) as usize);
                if z_start < z_end && z_end <= slab.data.len() {
                    slab.data[z_start..z_end].fill(0);
                }
            }
            if let Some(m) = hstate.allocs.get_mut(&ptr) {
                m.aligned_len = aligned_new;
                m.requested_len = bytes;
            }
            self.total_heap_reallocs.fetch_add(1, Ordering::Relaxed);
            return Ok(ptr);
        }

        if hstate.slabs[old_meta.slab_idx].try_extend_in_place(
            old_meta.offset,
            old_meta.aligned_len,
            aligned_new,
            zero,
        ) {
            if zero
                && bytes > old_meta.requested_len
                && old_meta.requested_len < old_meta.aligned_len
            {
                let slab = &mut hstate.slabs[old_meta.slab_idx];
                let z_start = old_meta.offset as usize + old_meta.requested_len as usize;
                let z_end = old_meta.offset as usize + (bytes.min(old_meta.aligned_len) as usize);
                if z_start < z_end && z_end <= slab.data.len() {
                    slab.data[z_start..z_end].fill(0);
                }
            }
            if let Some(m) = hstate.allocs.get_mut(&ptr) {
                m.aligned_len = aligned_new;
                m.requested_len = bytes;
            }
            self.total_heap_reallocs.fetch_add(1, Ordering::Relaxed);
            return Ok(ptr);
        }

        let copy_len = old_meta.requested_len.min(bytes) as usize;
        let saved = hstate.slabs[old_meta.slab_idx].data
            [old_meta.offset as usize..old_meta.offset as usize + copy_len]
            .to_vec();

        let new_ptr = heap_alloc_locked(&mut guard, heap, aligned_new, bytes, zero)?;
        {
            let hstate = guard.heaps.get_mut(&heap.0).expect("heap still exists");
            let new_meta = hstate.allocs[&new_ptr];
            let dst_off = new_meta.offset as usize;
            hstate.slabs[new_meta.slab_idx].data[dst_off..dst_off + copy_len]
                .copy_from_slice(&saved);
        }
        heap_free_locked(&mut guard, heap, ptr)?;
        self.total_heap_reallocs.fetch_add(1, Ordering::Relaxed);
        Ok(new_ptr)
    }

    /// Win32 `HeapFree`: frees a heap allocation and coalesces adjacent free blocks.
    pub fn heap_free(&self, heap: HeapHandle, _flags: u32, ptr: u64) -> Result<bool, AlError> {
        if ptr == 0 {
            return Ok(true);
        }
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        heap_free_locked(&mut guard, heap, ptr)?;
        self.total_heap_frees.fetch_add(1, Ordering::Relaxed);
        Ok(true)
    }

    /// Win32 `HeapDestroy`: releases all backing virtual slabs of a private heap.
    pub fn heap_destroy(&self, heap: HeapHandle) -> Result<bool, AlError> {
        if heap == DEFAULT_PROCESS_HEAP {
            return Err(AlError::invalid_input(
                "hle::vmem",
                "HeapDestroy cannot destroy the default process heap",
            ));
        }
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let hstate = guard.heaps.remove(&heap.0).ok_or_else(|| {
            AlError::invalid_input("hle::vmem", format!("unknown heap handle 0x{:x}", heap.0))
        })?;
        for ptr in hstate.allocs.keys() {
            guard.ptr_to_heap.remove(ptr);
        }
        for slab in hstate.slabs {
            if slab.size > 0 {
                let _ = virtual_free_locked(&mut guard, slab.base, 0, MEM_RELEASE, true);
            }
        }
        Ok(true)
    }

    /// Returns a consistent snapshot of guest VMem & heap state, including overlap audit.
    #[must_use]
    pub fn stats(&self) -> VmemStats {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut reserved_bytes = 0u64;
        let mut committed_bytes = 0u64;
        let mut prev_end: Option<u64> = None;
        let mut overlapping = 0usize;

        for region in guard.regions.values() {
            if let Some(pe) = prev_end {
                if region.base < pe {
                    overlapping += 1;
                }
            }
            prev_end = Some(region.end());
            reserved_bytes = reserved_bytes.saturating_add(region.size);
            let comm = region.pages.iter().filter(|p| p.committed).count() as u64 * GUEST_PAGE_SIZE;
            committed_bytes = committed_bytes.saturating_add(comm);
        }

        let mut active_heap_allocations = 0usize;
        let mut active_heap_bytes = 0u64;
        for h in guard.heaps.values() {
            active_heap_allocations += h.allocs.len();
            for m in h.allocs.values() {
                active_heap_bytes = active_heap_bytes.saturating_add(m.aligned_len);
            }
        }

        VmemStats {
            active_regions: guard.regions.len(),
            reserved_bytes,
            committed_bytes,
            free_va_blocks: guard.free_va_ranges.len(),
            active_heaps: guard.heaps.len(),
            active_heap_allocations,
            active_heap_bytes,
            rwx_rejections: self.rwx_rejections.load(Ordering::Relaxed),
            total_virtual_allocs: self.total_virtual_allocs.load(Ordering::Relaxed),
            total_virtual_protects: self.total_virtual_protects.load(Ordering::Relaxed),
            total_virtual_frees: self.total_virtual_frees.load(Ordering::Relaxed),
            total_virtual_queries: self.total_virtual_queries.load(Ordering::Relaxed),
            total_heap_creates: self.total_heap_creates.load(Ordering::Relaxed),
            total_heap_allocs: self.total_heap_allocs.load(Ordering::Relaxed),
            total_heap_reallocs: self.total_heap_reallocs.load(Ordering::Relaxed),
            total_heap_frees: self.total_heap_frees.load(Ordering::Relaxed),
            overlapping_regions_found: overlapping,
        }
    }
}

/// Summary produced by [`run_vmem_concurrent_stress`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VmemStressReport {
    pub threads: usize,
    pub total_cycles: u64,
    pub rwx_attempts: u64,
    pub rwx_rejections: u64,
    pub overlapping_regions: usize,
    pub leaked_heap_allocations: usize,
    pub leaked_heap_bytes: u64,
    pub final_active_regions: usize,
    pub rows_lost: u64,
}

/// Runs a multi-threaded `GuestVmemManager` stress test across `threads` OS threads
/// (`cycles_per_thread` reserve/commit/protect/RWX-probe/heap-alloc/realloc/free cycles each).
pub fn run_vmem_concurrent_stress(
    threads: usize,
    cycles_per_thread: usize,
    recorder: Option<&FlightRecorder>,
) -> Result<VmemStressReport, AlError> {
    let vmem = Arc::new(GuestVmemManager::new());
    let base_regions = vmem.stats().active_regions;
    let total_cycles = (threads * cycles_per_thread) as u64;
    let rwx_attempts = (threads * cycles_per_thread * 2) as u64;

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let vm = Arc::clone(&vmem);
            handles.push(scope.spawn(move || -> Result<(), AlError> {
                let priv_heap = vm.heap_create(0, 64 * 1024, 0)?;
                // Verify HEAP_CREATE_ENABLE_EXECUTE is always rejected (W^X).
                let exec_heap = vm.heap_create(HEAP_CREATE_ENABLE_EXECUTE, 64 * 1024, 0);
                if exec_heap.is_ok() {
                    return Err(AlError::new(
                        ErrorKind::PolicyViolation,
                        "hle::vmem",
                        "HEAP_CREATE_ENABLE_EXECUTE was unexpectedly accepted",
                    ));
                }

                let proc_heap = vm.get_process_heap();
                for iter in 0..cycles_per_thread {
                    let req_size = GUEST_PAGE_SIZE * (((tid + iter) % 4 + 1) as u64);
                    // 1. Reserve -> Query -> Commit -> Protect -> Query -> RWX-Reject -> Decommit -> Release
                    let va = vm.virtual_alloc(None, req_size, MEM_RESERVE, PAGE_NOACCESS)?;
                    let q_res = vm.virtual_query(va)?;
                    if q_res.state != MEM_RESERVE || q_res.allocation_base != va {
                        return Err(AlError::invalid_input(
                            "hle::vmem",
                            "VirtualQuery mismatch after MEM_RESERVE",
                        ));
                    }
                    vm.virtual_alloc(Some(va), req_size, MEM_COMMIT, PAGE_READWRITE)?;
                    let pattern = [(tid as u8).wrapping_add(iter as u8); 16];
                    vm.write_guest_bytes(va, &pattern)?;
                    let old_prot = vm.virtual_protect(va, req_size, PAGE_EXECUTE_READ)?;
                    if old_prot != PAGE_READWRITE {
                        return Err(AlError::invalid_input(
                            "hle::vmem",
                            "VirtualProtect did not report PAGE_READWRITE as prior protection",
                        ));
                    }
                    let q_rx = vm.virtual_query(va)?;
                    if q_rx.state != MEM_COMMIT || q_rx.protect != PAGE_EXECUTE_READ {
                        return Err(AlError::invalid_input(
                            "hle::vmem",
                            "VirtualQuery mismatch after VirtualProtect(RX)",
                        ));
                    }
                    if vm
                        .virtual_protect(va, req_size, PAGE_EXECUTE_READWRITE)
                        .is_ok()
                    {
                        return Err(AlError::new(
                            ErrorKind::PolicyViolation,
                            "hle::vmem",
                            "VirtualProtect(PAGE_EXECUTE_READWRITE) was unexpectedly accepted",
                        ));
                    }
                    if vm
                        .virtual_alloc(
                            None,
                            GUEST_PAGE_SIZE,
                            MEM_RESERVE | MEM_COMMIT,
                            PAGE_EXECUTE_READWRITE,
                        )
                        .is_ok()
                    {
                        return Err(AlError::new(
                            ErrorKind::PolicyViolation,
                            "hle::vmem",
                            "VirtualAlloc(PAGE_EXECUTE_READWRITE) was unexpectedly accepted",
                        ));
                    }
                    let read_back = vm.read_guest_bytes(va, pattern.len())?;
                    if read_back != pattern {
                        return Err(AlError::invalid_input(
                            "hle::vmem",
                            "guest page bytes corrupted across VirtualProtect",
                        ));
                    }
                    vm.virtual_free(va, req_size, MEM_DECOMMIT)?;
                    vm.virtual_free(va, 0, MEM_RELEASE)?;

                    // 2. Private Heap + Shared Process Heap: HeapAlloc -> ReAlloc -> Free
                    let p1 = vm.heap_alloc(priv_heap, HEAP_ZERO_MEMORY, 128)?;
                    vm.write_guest_bytes(p1, &[0xAB, 0xCD, 0xEF, 0x01])?;
                    let p1_grow = vm.heap_realloc(priv_heap, HEAP_ZERO_MEMORY, p1, 512)?;
                    let check = vm.read_guest_bytes(p1_grow, 4)?;
                    if check != [0xAB, 0xCD, 0xEF, 0x01] {
                        return Err(AlError::invalid_input(
                            "hle::vmem",
                            "HeapReAlloc failed to preserve payload",
                        ));
                    }
                    let p1_shrink = vm.heap_realloc(priv_heap, 0, p1_grow, 64)?;
                    vm.heap_free(priv_heap, 0, p1_shrink)?;

                    let ps = vm.heap_alloc(proc_heap, HEAP_ZERO_MEMORY, 96)?;
                    vm.heap_free(proc_heap, 0, ps)?;
                }

                vm.heap_destroy(priv_heap)?;
                Ok(())
            }));
        }

        for h in handles {
            let res = h.join().map_err(|_| {
                AlError::new(
                    ErrorKind::BackendFailure,
                    "hle::vmem",
                    "stress thread panicked",
                )
            })?;
            res?;
        }
        Ok::<(), AlError>(())
    })?;

    let stats = vmem.stats();
    if stats.overlapping_regions_found != 0 {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "hle::vmem",
            format!(
                "detected {} overlapping guest regions",
                stats.overlapping_regions_found
            ),
        ));
    }
    if stats.active_heap_allocations != 0 || stats.active_heap_bytes != 0 {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "hle::vmem",
            format!(
                "leaked {} heap allocations ({} B)",
                stats.active_heap_allocations, stats.active_heap_bytes
            ),
        ));
    }
    if stats.active_regions != base_regions {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "hle::vmem",
            format!(
                "leaked virtual regions: expected {base_regions}, got {}",
                stats.active_regions
            ),
        ));
    }

    if let Some(rec) = recorder {
        let mut fields = BTreeMap::new();
        fields.insert("threads".to_owned(), TelemetryValue::U64(threads as u64));
        fields.insert("total_cycles".to_owned(), TelemetryValue::U64(total_cycles));
        fields.insert(
            "rwx_rejections".to_owned(),
            TelemetryValue::U64(stats.rwx_rejections),
        );
        fields.insert(
            "overlapping_regions".to_owned(),
            TelemetryValue::U64(stats.overlapping_regions_found as u64),
        );
        rec.emit_event(
            SubsystemDomain::Hle,
            "hle.vmem_stress",
            None,
            format!(
                "VMem {threads}-thread stress ({total_cycles} cycles): 0 leaks, 0 overlaps, {}/{} RWX blocked",
                stats.rwx_rejections,
                rwx_attempts + threads as u64
            ),
            fields,
        );
    }

    let rows_lost = recorder.map_or(0, |r| r.snapshot(16).rows_lost);
    Ok(VmemStressReport {
        threads,
        total_cycles,
        rwx_attempts: rwx_attempts + threads as u64,
        rwx_rejections: stats.rwx_rejections,
        overlapping_regions: stats.overlapping_regions_found,
        leaked_heap_allocations: stats.active_heap_allocations,
        leaked_heap_bytes: stats.active_heap_bytes,
        final_active_regions: stats.active_regions,
        rows_lost,
    })
}

fn align_down(val: u64, align: u64) -> u64 {
    val & !(align - 1)
}

fn align_up_checked(val: u64, align: u64) -> Result<u64, AlError> {
    let rem = val % align;
    if rem == 0 {
        Ok(val)
    } else {
        val.checked_add(align - rem)
            .ok_or_else(|| AlError::invalid_input("hle::vmem", "size alignment overflow"))
    }
}

fn insert_coalesced_range(map: &mut BTreeMap<u64, u64>, start: u64, len: u64) {
    if len == 0 {
        return;
    }
    let Some(mut new_end) = start.checked_add(len) else {
        return;
    };
    let mut new_start = start;

    if let Some((&prev_start, &prev_len)) = map.range(..=start).next_back() {
        if prev_start.checked_add(prev_len) == Some(new_start) {
            map.remove(&prev_start);
            new_start = prev_start;
        }
    }
    if let Some(&next_len) = map.get(&new_end) {
        if let Some(merged_end) = new_end.checked_add(next_len) {
            map.remove(&new_end);
            new_end = merged_end;
        }
    }
    map.insert(new_start, new_end - new_start);
}

fn find_region_mut(
    regions: &mut BTreeMap<u64, VmemRegion>,
    page_start: u64,
    page_end: u64,
) -> Result<(u64, &mut VmemRegion), AlError> {
    let Some((&base, region)) = regions.range_mut(..=page_start).next_back() else {
        return Err(AlError::invalid_input(
            "hle::vmem",
            format!("no virtual region at 0x{page_start:016x}"),
        ));
    };
    if page_start < region.base || page_end > region.committed_end() {
        return Err(AlError::invalid_input(
            "hle::vmem",
            format!(
                "range [0x{page_start:016x}, 0x{page_end:016x}) outside region [0x{:016x}, 0x{:016x})",
                region.base,
                region.committed_end()
            ),
        ));
    }
    Ok((base, region))
}

fn extract_addr_requirements(
    extended_params: &[MemExtendedParameter],
) -> Result<MemAddressRequirements, AlError> {
    let mut req = MemAddressRequirements::default();
    for p in extended_params {
        if let MemExtendedParameter::AddressRequirements(r) = p {
            if r.alignment != 0 && (!r.alignment.is_power_of_two() || r.alignment < GUEST_PAGE_SIZE)
            {
                return Err(AlError::invalid_input(
                    "hle::vmem",
                    format!(
                        "MEM_ADDRESS_REQUIREMENTS invalid alignment 0x{:x}",
                        r.alignment
                    ),
                ));
            }
            if r.highest_ending_address != 0
                && r.highest_ending_address <= r.lowest_starting_address
            {
                return Err(AlError::invalid_input(
                    "hle::vmem",
                    "MEM_ADDRESS_REQUIREMENTS highest_ending_address must exceed lowest_starting_address",
                ));
            }
            req = *r;
        }
    }
    Ok(req)
}

fn allocate_va_span_aligned(
    state: &mut VmemState,
    va_span: u64,
    req: MemAddressRequirements,
) -> Result<u64, AlError> {
    let align = req.alignment.max(GUEST_ALLOC_GRANULARITY);
    let min_addr = req.lowest_starting_address.max(DEFAULT_VA_BASE);
    // Spec: Win32 `MEM_ADDRESS_REQUIREMENTS::HighestEndingAddress` is an inclusive byte address
    // (typically a 64 KiB multiple minus 1), so add 1 for the exclusive upper bound.
    let max_end = if req.highest_ending_address == 0 {
        state.va_limit
    } else {
        req.highest_ending_address
            .saturating_add(1)
            .min(state.va_limit)
    };
    if min_addr >= max_end {
        return Err(AlError::new(
            ErrorKind::BudgetExhausted,
            "hle::vmem",
            "guest VA window empty for MEM_ADDRESS_REQUIREMENTS",
        ));
    }

    let mut chosen: Option<(u64, u64, u64)> = None;
    for (&fs, &fl) in &state.free_va_ranges {
        let Some(fe) = fs.checked_add(fl) else {
            continue;
        };
        let Ok(cand_start) = align_up_checked(fs.max(min_addr), align) else {
            continue;
        };
        let Some(cand_end) = cand_start.checked_add(va_span) else {
            continue;
        };
        if cand_end <= fe.min(max_end) {
            chosen = Some((fs, fl, cand_start));
            break;
        }
    }
    if let Some((fs, fl, cand_start)) = chosen {
        state.free_va_ranges.remove(&fs);
        let fe = fs.saturating_add(fl);
        if cand_start > fs {
            insert_coalesced_range(&mut state.free_va_ranges, fs, cand_start - fs);
        }
        let cand_end = cand_start.saturating_add(va_span);
        if fe > cand_end {
            insert_coalesced_range(&mut state.free_va_ranges, cand_end, fe - cand_end);
        }
        return Ok(cand_start);
    }

    let cursor_start = state.next_va_cursor.max(min_addr);
    let aligned_addr = align_up_checked(cursor_start, align).map_err(|_| {
        AlError::new(
            ErrorKind::BudgetExhausted,
            "hle::vmem",
            "guest VA alignment overflow for address requirements",
        )
    })?;
    let next = aligned_addr
        .checked_add(va_span)
        .ok_or_else(|| AlError::new(ErrorKind::BudgetExhausted, "hle::vmem", "VA overflow"))?;
    if next > max_end {
        return Err(AlError::new(
            ErrorKind::BudgetExhausted,
            "hle::vmem",
            "guest VA space exhausted for address requirements",
        ));
    }
    if aligned_addr > state.next_va_cursor {
        insert_coalesced_range(
            &mut state.free_va_ranges,
            state.next_va_cursor,
            aligned_addr - state.next_va_cursor,
        );
    }
    state.next_va_cursor = next;
    Ok(aligned_addr)
}

fn reserve_specific_va_span(
    state: &mut VmemState,
    base: u64,
    va_span: u64,
) -> Result<u64, AlError> {
    let end = base
        .checked_add(va_span)
        .ok_or_else(|| AlError::invalid_input("hle::vmem", "VA overflow"))?;
    if base < DEFAULT_VA_BASE || end > state.va_limit {
        return Err(AlError::invalid_input(
            "hle::vmem",
            format!("requested VA 0x{base:016x} outside guest address window"),
        ));
    }
    for region in state.regions.values() {
        if base < region.end() && end > region.base {
            return Err(AlError::invalid_input(
                "hle::vmem",
                format!("requested VA 0x{base:016x} overlaps existing region"),
            ));
        }
    }
    // Remove or split any free_va_ranges overlapping [base, end).
    let overlapping_free: Vec<(u64, u64)> = state
        .free_va_ranges
        .iter()
        .filter(|(&fs, &fl)| fs < end && fs.saturating_add(fl) > base)
        .map(|(&fs, &fl)| (fs, fl))
        .collect();
    for (fs, fl) in overlapping_free {
        state.free_va_ranges.remove(&fs);
        let fe = fs.saturating_add(fl);
        if fs < base {
            state.free_va_ranges.insert(fs, base - fs);
        }
        if fe > end {
            state.free_va_ranges.insert(end, fe - end);
        }
    }
    if end > state.next_va_cursor {
        if state.next_va_cursor < base {
            insert_coalesced_range(
                &mut state.free_va_ranges,
                state.next_va_cursor,
                base - state.next_va_cursor,
            );
        }
        state.next_va_cursor = end;
    }
    Ok(base)
}

fn virtual_alloc_locked(
    state: &mut VmemState,
    req_addr: Option<u64>,
    size: u64,
    alloc_type: u32,
    prot: PageProtection,
    guard_flag: bool,
) -> Result<u64, AlError> {
    virtual_alloc2_locked(
        state,
        req_addr,
        size,
        alloc_type,
        prot,
        guard_flag,
        false,
        MemAddressRequirements::default(),
    )
}

#[allow(clippy::too_many_arguments)]
fn virtual_alloc2_locked(
    state: &mut VmemState,
    req_addr: Option<u64>,
    size: u64,
    alloc_type: u32,
    prot: PageProtection,
    guard_flag: bool,
    is_placeholder: bool,
    addr_reqs: MemAddressRequirements,
) -> Result<u64, AlError> {
    if size == 0 {
        return Err(AlError::invalid_input(
            "hle::vmem",
            "VirtualAlloc size must be > 0",
        ));
    }
    if (alloc_type & (MEM_RELEASE | MEM_DECOMMIT)) != 0 {
        return Err(AlError::invalid_input(
            "hle::vmem",
            format!("VirtualAlloc rejects free flags in alloc_type 0x{alloc_type:x}"),
        ));
    }
    let has_reserve = (alloc_type & MEM_RESERVE) != 0;
    let has_commit = (alloc_type & MEM_COMMIT) != 0;
    if !has_reserve && !has_commit {
        return Err(AlError::invalid_input(
            "hle::vmem",
            format!("VirtualAlloc invalid alloc_type 0x{alloc_type:x}"),
        ));
    }

    if !has_reserve && has_commit {
        if let Some(addr) = req_addr {
            let page_start = align_down(addr, GUEST_PAGE_SIZE);
            let raw_end = addr.checked_add(size).ok_or_else(|| {
                AlError::invalid_input("hle::vmem", "VirtualAlloc(MEM_COMMIT) addr + size overflow")
            })?;
            let page_end = align_up_checked(raw_end, GUEST_PAGE_SIZE)?;
            let (_, region) = find_region_mut(&mut state.regions, page_start, page_end)?;
            if region.is_placeholder {
                return Err(AlError::invalid_input(
                    "hle::vmem",
                    "VirtualAlloc(MEM_COMMIT) cannot commit an unreplaced placeholder",
                ));
            }
            if let Some(max_prot) = region.max_protect {
                if prot.is_writable() && !max_prot.is_writable() {
                    if max_prot.is_executable() {
                        return Err(AlError::new(
                            ErrorKind::PolicyViolation,
                            "hle::vmem",
                            "W^X policy violation: VirtualAlloc(MEM_COMMIT) cannot commit executable section view as writable",
                        ));
                    }
                    return Err(AlError::invalid_input(
                        "hle::vmem",
                        "VirtualAlloc(MEM_COMMIT) cannot grant write access on read-only file mapping view",
                    ));
                }
                if prot.is_executable() && !max_prot.is_executable() {
                    if max_prot.is_writable() {
                        return Err(AlError::new(
                            ErrorKind::PolicyViolation,
                            "hle::vmem",
                            "W^X policy violation: VirtualAlloc(MEM_COMMIT) cannot commit writable section view as executable",
                        ));
                    }
                    return Err(AlError::invalid_input(
                        "hle::vmem",
                        "VirtualAlloc(MEM_COMMIT) cannot grant execute access on non-executable file mapping view",
                    ));
                }
            }
            let start_idx = ((page_start - region.base) / GUEST_PAGE_SIZE) as usize;
            let end_idx = ((page_end - region.base) / GUEST_PAGE_SIZE) as usize;
            for entry in &mut region.pages[start_idx..end_idx] {
                entry.committed = true;
                entry.protect = prot;
                entry.guard = guard_flag;
            }
            return Ok(page_start);
        }
    }

    if state.regions.len() >= MAX_ACTIVE_REGIONS {
        return Err(AlError::new(
            ErrorKind::BudgetExhausted,
            "hle::vmem",
            format!("VirtualAlloc active region limit ({MAX_ACTIVE_REGIONS}) reached"),
        ));
    }

    let (base, aligned_size, va_span) = match req_addr {
        Some(a) => {
            // Spec: Win32 `VirtualAlloc` rounds `lpAddress` down to 64 KiB allocation granularity
            // and covers the entire requested `[a, a + size)` span.
            let req_base = align_down(a, GUEST_ALLOC_GRANULARITY);
            let req_end = a.checked_add(size).ok_or_else(|| {
                AlError::invalid_input("hle::vmem", "VirtualAlloc address + size overflow")
            })?;
            let aligned_end = align_up_checked(req_end, GUEST_PAGE_SIZE)?;
            let aligned_size = aligned_end - req_base;
            if aligned_size > MAX_VIRTUAL_ALLOC_BYTES {
                return Err(AlError::new(
                    ErrorKind::BudgetExhausted,
                    "hle::vmem",
                    format!(
                        "VirtualAlloc aligned size {aligned_size} exceeds {MAX_VIRTUAL_ALLOC_BYTES} byte limit"
                    ),
                ));
            }
            let va_span = align_up_checked(aligned_size, GUEST_ALLOC_GRANULARITY)?;
            let reserved = reserve_specific_va_span(state, req_base, va_span)?;
            (reserved, aligned_size, va_span)
        }
        None => {
            let aligned_size = align_up_checked(size, GUEST_PAGE_SIZE)?;
            if aligned_size > MAX_VIRTUAL_ALLOC_BYTES {
                return Err(AlError::new(
                    ErrorKind::BudgetExhausted,
                    "hle::vmem",
                    format!(
                        "VirtualAlloc aligned size {aligned_size} exceeds {MAX_VIRTUAL_ALLOC_BYTES} byte limit"
                    ),
                ));
            }
            let va_span = align_up_checked(aligned_size, GUEST_ALLOC_GRANULARITY)?;
            let allocated = allocate_va_span_aligned(state, va_span, addr_reqs)?;
            (allocated, aligned_size, va_span)
        }
    };

    let page_count = (aligned_size / GUEST_PAGE_SIZE) as usize;
    let initial_entry = if has_commit {
        PageEntry {
            committed: true,
            protect: prot,
            guard: guard_flag,
        }
    } else {
        PageEntry {
            committed: false,
            protect: PageProtection::NoAccess,
            guard: false,
        }
    };

    state.regions.insert(
        base,
        VmemRegion {
            base,
            size: aligned_size,
            va_span,
            alloc_protect: prot,
            max_protect: None,
            is_placeholder,
            is_heap_slab: false,
            mapping_backing: None,
            pages: vec![initial_entry; page_count],
            page_data: BTreeMap::new(),
        },
    );
    Ok(base)
}

fn replace_placeholder_locked(
    state: &mut VmemState,
    target: u64,
    size: u64,
    committed: bool,
    prot: PageProtection,
    guard_flag: bool,
    mapping_backing: Option<(Arc<Mutex<Vec<u8>>>, u64)>,
) -> Result<u64, AlError> {
    if (target % GUEST_ALLOC_GRANULARITY) != 0 || size == 0 {
        return Err(AlError::invalid_input(
            "hle::vmem",
            "placeholder replacement requires 64 KiB aligned target and non-zero size",
        ));
    }
    let aligned_size = align_up_checked(size, GUEST_PAGE_SIZE)?;
    if aligned_size > MAX_VIRTUAL_ALLOC_BYTES {
        return Err(AlError::new(
            ErrorKind::BudgetExhausted,
            "hle::vmem",
            format!(
                "placeholder replacement size {aligned_size} exceeds {MAX_VIRTUAL_ALLOC_BYTES} byte limit"
            ),
        ));
    }
    let span = align_up_checked(aligned_size, GUEST_ALLOC_GRANULARITY)?;
    let end = target.checked_add(span).ok_or_else(|| {
        AlError::invalid_input("hle::vmem", "placeholder replacement range overflow")
    })?;
    let (&reg_base, region) = state.regions.range(..=target).next_back().ok_or_else(|| {
        AlError::invalid_input(
            "hle::vmem",
            format!("no placeholder region covering 0x{target:016x}"),
        )
    })?;
    if !region.is_placeholder || target < reg_base || end > region.end() {
        return Err(AlError::invalid_input(
            "hle::vmem",
            format!("range [0x{target:016x}, 0x{end:016x}) is not an uncommitted placeholder"),
        ));
    }
    let added_regions = usize::from(target > reg_base) + usize::from(end < region.end());
    if state.regions.len().saturating_add(added_regions) > MAX_ACTIVE_REGIONS {
        return Err(AlError::new(
            ErrorKind::BudgetExhausted,
            "hle::vmem",
            format!("placeholder split would exceed active region limit ({MAX_ACTIVE_REGIONS})"),
        ));
    }
    let old = state.regions.remove(&reg_base).ok_or_else(|| {
        AlError::invalid_input(
            "hle::vmem",
            format!("placeholder region at 0x{reg_base:016x} disappeared"),
        )
    })?;
    if target > reg_base {
        let prefix_span = target - reg_base;
        let prefix_pages = (prefix_span / GUEST_PAGE_SIZE) as usize;
        state.regions.insert(
            reg_base,
            VmemRegion {
                base: reg_base,
                size: prefix_span,
                va_span: prefix_span,
                alloc_protect: PageProtection::NoAccess,
                max_protect: None,
                is_placeholder: true,
                is_heap_slab: false,
                mapping_backing: None,
                pages: vec![
                    PageEntry {
                        committed: false,
                        protect: PageProtection::NoAccess,
                        guard: false
                    };
                    prefix_pages
                ],
                page_data: BTreeMap::new(),
            },
        );
    }
    if end < old.end() {
        let suffix_span = old.end() - end;
        let suffix_pages = (suffix_span / GUEST_PAGE_SIZE) as usize;
        state.regions.insert(
            end,
            VmemRegion {
                base: end,
                size: suffix_span,
                va_span: suffix_span,
                alloc_protect: PageProtection::NoAccess,
                max_protect: None,
                is_placeholder: true,
                is_heap_slab: false,
                mapping_backing: None,
                pages: vec![
                    PageEntry {
                        committed: false,
                        protect: PageProtection::NoAccess,
                        guard: false
                    };
                    suffix_pages
                ],
                page_data: BTreeMap::new(),
            },
        );
    }
    let page_count = (aligned_size / GUEST_PAGE_SIZE) as usize;
    state.regions.insert(
        target,
        VmemRegion {
            base: target,
            size: aligned_size,
            va_span: span,
            alloc_protect: prot,
            max_protect: None,
            is_placeholder: false,
            is_heap_slab: false,
            mapping_backing,
            pages: vec![
                PageEntry {
                    committed,
                    protect: if committed {
                        prot
                    } else {
                        PageProtection::NoAccess
                    },
                    guard: committed && guard_flag,
                };
                page_count
            ],
            page_data: BTreeMap::new(),
        },
    );
    Ok(target)
}

fn virtual_free_locked(
    state: &mut VmemState,
    addr: u64,
    size: u64,
    free_type: u32,
    allow_internal_release: bool,
) -> Result<u64, AlError> {
    if free_type == (MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) {
        if size == 0
            || (addr % GUEST_ALLOC_GRANULARITY) != 0
            || (size % GUEST_ALLOC_GRANULARITY) != 0
        {
            return Err(AlError::invalid_input(
                "hle::vmem",
                "MEM_PRESERVE_PLACEHOLDER split requires 64 KiB aligned addr and size",
            ));
        }
        return replace_placeholder_locked(
            state,
            addr,
            size,
            false,
            PageProtection::NoAccess,
            false,
            None,
        )
        .map(|_| {
            if let Some(r) = state.regions.get_mut(&addr) {
                r.is_placeholder = true;
            }
            size
        });
    }

    if free_type == (MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) {
        if size == 0
            || (addr % GUEST_ALLOC_GRANULARITY) != 0
            || (size % GUEST_ALLOC_GRANULARITY) != 0
        {
            return Err(AlError::invalid_input(
                "hle::vmem",
                "MEM_COALESCE_PLACEHOLDERS requires 64 KiB aligned addr and size",
            ));
        }
        if size > MAX_VIRTUAL_ALLOC_BYTES {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::vmem",
                format!(
                    "MEM_COALESCE_PLACEHOLDERS size {size} exceeds {MAX_VIRTUAL_ALLOC_BYTES} byte limit"
                ),
            ));
        }
        let target_end = addr
            .checked_add(size)
            .ok_or_else(|| AlError::invalid_input("hle::vmem", "placeholder range overflow"))?;
        let keys: Vec<u64> = state
            .regions
            .range(addr..target_end)
            .map(|(&k, _)| k)
            .collect();
        if keys.is_empty() {
            return Err(AlError::invalid_input(
                "hle::vmem",
                "no placeholders in coalesce range",
            ));
        }
        let mut cursor = addr;
        for &k in &keys {
            let r = &state.regions[&k];
            if !r.is_placeholder || r.base != cursor {
                return Err(AlError::invalid_input(
                    "hle::vmem",
                    "MEM_COALESCE_PLACEHOLDERS requires contiguous placeholder regions",
                ));
            }
            cursor = r.end();
        }
        if cursor != target_end {
            return Err(AlError::invalid_input(
                "hle::vmem",
                "MEM_COALESCE_PLACEHOLDERS span mismatch",
            ));
        }
        for k in keys {
            state.regions.remove(&k);
        }
        let page_count = (size / GUEST_PAGE_SIZE) as usize;
        state.regions.insert(
            addr,
            VmemRegion {
                base: addr,
                size,
                va_span: size,
                alloc_protect: PageProtection::NoAccess,
                max_protect: None,
                is_placeholder: true,
                is_heap_slab: false,
                mapping_backing: None,
                pages: vec![
                    PageEntry {
                        committed: false,
                        protect: PageProtection::NoAccess,
                        guard: false,
                    };
                    page_count
                ],
                page_data: BTreeMap::new(),
            },
        );
        return Ok(size);
    }

    if free_type == MEM_RELEASE {
        if size != 0 {
            return Err(AlError::invalid_input(
                "hle::vmem",
                "VirtualFree(MEM_RELEASE) requires dwSize == 0",
            ));
        }
        if !allow_internal_release {
            if state.mapped_views.contains_key(&addr) {
                return Err(AlError::invalid_input(
                    "hle::vmem",
                    format!(
                        "VirtualFree(MEM_RELEASE) cannot release mapped view 0x{addr:016x}; use UnmapViewOfFile"
                    ),
                ));
            }
            if state.regions.get(&addr).is_some_and(|r| r.is_heap_slab) {
                return Err(AlError::invalid_input(
                    "hle::vmem",
                    format!(
                        "VirtualFree(MEM_RELEASE) cannot release active heap slab 0x{addr:016x}"
                    ),
                ));
            }
        }
        let region = state.regions.remove(&addr).ok_or_else(|| {
            AlError::invalid_input(
                "hle::vmem",
                format!("VirtualFree(MEM_RELEASE) base 0x{addr:016x} not found"),
            )
        })?;
        insert_coalesced_range(&mut state.free_va_ranges, region.base, region.va_span);
        return Ok(region.size);
    }

    if free_type == MEM_DECOMMIT {
        if size == 0 {
            return Err(AlError::invalid_input(
                "hle::vmem",
                "VirtualFree(MEM_DECOMMIT) requires non-zero size",
            ));
        }
        let page_start = align_down(addr, GUEST_PAGE_SIZE);
        let raw_end = addr.checked_add(size).ok_or_else(|| {
            AlError::invalid_input(
                "hle::vmem",
                "VirtualFree(MEM_DECOMMIT) addr + size overflow",
            )
        })?;
        let page_end = align_up_checked(raw_end, GUEST_PAGE_SIZE)?;
        let (_, region) = find_region_mut(&mut state.regions, page_start, page_end)?;
        if region.is_placeholder {
            return Err(AlError::invalid_input(
                "hle::vmem",
                "VirtualFree(MEM_DECOMMIT) cannot decommit an unreplaced placeholder",
            ));
        }
        if region.is_heap_slab {
            return Err(AlError::invalid_input(
                "hle::vmem",
                "VirtualFree(MEM_DECOMMIT) cannot decommit an active heap slab",
            ));
        }
        if region.mapping_backing.is_some() {
            return Err(AlError::invalid_input(
                "hle::vmem",
                "VirtualFree(MEM_DECOMMIT) cannot decommit a mapped file view",
            ));
        }
        let start_idx = ((page_start - region.base) / GUEST_PAGE_SIZE) as usize;
        let end_idx = ((page_end - region.base) / GUEST_PAGE_SIZE) as usize;
        for (idx, entry) in region.pages[start_idx..end_idx].iter_mut().enumerate() {
            entry.committed = false;
            entry.protect = PageProtection::NoAccess;
            entry.guard = false;
            let p_va = page_start + (idx as u64) * GUEST_PAGE_SIZE;
            region.page_data.remove(&p_va);
        }
        return Ok(page_end - page_start);
    }

    Err(AlError::invalid_input(
        "hle::vmem",
        format!("unsupported VirtualFree type 0x{free_type:x}"),
    ))
}

fn heap_alloc_locked(
    state: &mut VmemState,
    heap: HeapHandle,
    aligned_len: u64,
    requested_len: u64,
    zero: bool,
) -> Result<u64, AlError> {
    let mut found_loc: Option<(usize, u64, u64)> = None;
    {
        let hstate = state.heaps.get_mut(&heap.0).ok_or_else(|| {
            AlError::invalid_input("hle::vmem", format!("unknown heap handle 0x{:x}", heap.0))
        })?;
        for (slab_idx, slab) in hstate.slabs.iter_mut().enumerate() {
            if let Some(off) = slab.alloc_block(aligned_len, zero) {
                found_loc = Some((slab_idx, off, slab.base + off));
                break;
            }
        }
    }

    if let Some((slab_idx, offset, ptr)) = found_loc {
        let hstate = state.heaps.get_mut(&heap.0).expect("heap exists");
        hstate.allocs.insert(
            ptr,
            HeapAllocMeta {
                slab_idx,
                offset,
                aligned_len,
                requested_len,
            },
        );
        state.ptr_to_heap.insert(ptr, heap.0);
        return Ok(ptr);
    }

    // Grow heap with a new VirtualAlloc slab.
    let current_total: u64 = state.heaps[&heap.0].slabs.iter().map(|s| s.size).sum();
    let max_size = state.heaps[&heap.0].max_size;
    let grow_bytes = align_up_checked(
        aligned_len.max(DEFAULT_HEAP_SLAB_BYTES),
        GUEST_ALLOC_GRANULARITY,
    )?;
    if grow_bytes > MAX_HEAP_SLAB_BYTES {
        return Err(AlError::new(
            ErrorKind::BudgetExhausted,
            "hle::vmem",
            format!("heap slab growth {grow_bytes} exceeds {MAX_HEAP_SLAB_BYTES} byte limit"),
        ));
    }
    if max_size != 0 && current_total.saturating_add(grow_bytes) > max_size {
        return Err(AlError::new(
            ErrorKind::BudgetExhausted,
            "hle::vmem",
            format!("heap 0x{:x} max_size ({max_size} B) exhausted", heap.0),
        ));
    }

    let new_base = virtual_alloc_locked(
        state,
        None,
        grow_bytes,
        MEM_RESERVE | MEM_COMMIT,
        PageProtection::ReadWrite,
        false,
    )?;
    if let Some(reg) = state.regions.get_mut(&new_base) {
        reg.is_heap_slab = true;
    }
    let mut new_slab = HeapSlab::new(new_base, grow_bytes);
    let offset = new_slab.alloc_block(aligned_len, zero).ok_or_else(|| {
        AlError::new(ErrorKind::BudgetExhausted, "hle::vmem", "slab alloc failed")
    })?;
    let ptr = new_base + offset;

    let hstate = state.heaps.get_mut(&heap.0).expect("heap exists");
    let slab_idx = if let Some(reused) = hstate
        .slabs
        .iter()
        .enumerate()
        .skip(1)
        .find_map(|(i, s)| (s.size == 0).then_some(i))
    {
        hstate.slabs[reused] = new_slab;
        reused
    } else {
        let idx = hstate.slabs.len();
        hstate.slabs.push(new_slab);
        idx
    };
    hstate.allocs.insert(
        ptr,
        HeapAllocMeta {
            slab_idx,
            offset,
            aligned_len,
            requested_len,
        },
    );
    state.ptr_to_heap.insert(ptr, heap.0);
    Ok(ptr)
}

fn heap_free_locked(state: &mut VmemState, heap: HeapHandle, ptr: u64) -> Result<(), AlError> {
    let hstate = state.heaps.get_mut(&heap.0).ok_or_else(|| {
        AlError::invalid_input("hle::vmem", format!("unknown heap handle 0x{:x}", heap.0))
    })?;
    let meta = hstate.allocs.remove(&ptr).ok_or_else(|| {
        AlError::invalid_input(
            "hle::vmem",
            format!(
                "double-free or invalid pointer 0x{ptr:016x} in heap 0x{:x}",
                heap.0
            ),
        )
    })?;
    state.ptr_to_heap.remove(&ptr);
    let slab = &mut hstate.slabs[meta.slab_idx];
    slab.free_block(meta.offset, meta.aligned_len);
    if meta.slab_idx > 0 && slab.live_count == 0 && slab.size > 0 {
        let base = slab.base;
        slab.size = 0;
        slab.data = Vec::new();
        slab.free_blocks = BTreeMap::new();
        let _ = virtual_free_locked(state, base, 0, MEM_RELEASE, true);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};

    #[test]
    fn vmem_enforces_wx_and_supports_reserve_commit_protect_query_free() {
        let vm = GuestVmemManager::new();
        assert_eq!(
            vm.virtual_alloc(None, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE)
                .unwrap_err()
                .kind(),
            ErrorKind::PolicyViolation
        );
        assert_eq!(
            vm.virtual_alloc(None, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_WRITECOPY)
                .unwrap_err()
                .kind(),
            ErrorKind::PolicyViolation
        );

        let base = vm
            .virtual_alloc(None, 8192, MEM_RESERVE, PAGE_NOACCESS)
            .expect("MEM_RESERVE");
        let q1 = vm.virtual_query(base).unwrap();
        assert_eq!(q1.state, MEM_RESERVE);
        assert_eq!(q1.region_size, 8192);

        // Cannot protect uncommitted memory.
        assert!(vm.virtual_protect(base, 4096, PAGE_READWRITE).is_err());

        // Commit first page only.
        vm.virtual_alloc(Some(base), 4096, MEM_COMMIT, PAGE_READWRITE)
            .unwrap();
        let q2 = vm.virtual_query(base).unwrap();
        assert_eq!(q2.state, MEM_COMMIT);
        assert_eq!(q2.protect, PAGE_READWRITE);
        assert_eq!(q2.region_size, 4096);

        let q3 = vm.virtual_query(base + 4096).unwrap();
        assert_eq!(q3.state, MEM_RESERVE);
        assert_eq!(q3.region_size, 4096);

        vm.write_guest_bytes(base, b"AnotherLayer").unwrap();
        let old = vm.virtual_protect(base, 4096, PAGE_EXECUTE_READ).unwrap();
        assert_eq!(old, PAGE_READWRITE);
        assert!(vm.write_guest_bytes(base, b"Nope").is_err());
        assert_eq!(vm.read_guest_bytes(base, 12).unwrap(), b"AnotherLayer");

        // RWX protect rejected.
        assert_eq!(
            vm.virtual_protect(base, 4096, PAGE_EXECUTE_READWRITE)
                .unwrap_err()
                .kind(),
            ErrorKind::PolicyViolation
        );

        // Release with non-zero size rejected per Win32 spec.
        assert!(vm.virtual_free(base, 4096, MEM_RELEASE).is_err());
        assert_eq!(vm.virtual_free(base, 0, MEM_RELEASE).unwrap(), 8192);

        let q_free = vm.virtual_query(base).unwrap();
        assert_eq!(q_free.state, MEM_FREE);
        assert_eq!(vm.stats().rwx_rejections, 3);
    }

    #[test]
    fn vmem_8_thread_stress_test_zero_leaks_and_rwx_rejected() {
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "vmem-8t-stress",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let report =
            run_vmem_concurrent_stress(8, 550, Some(&rec)).expect("8-thread stress passes");
        assert_eq!(report.threads, 8);
        assert_eq!(report.total_cycles, 4400);
        assert_eq!(report.overlapping_regions, 0);
        assert_eq!(report.leaked_heap_allocations, 0);
        assert_eq!(report.leaked_heap_bytes, 0);
        assert_eq!(report.rwx_rejections, report.rwx_attempts);
        assert_eq!(report.rows_lost, 0);
    }

    #[test]
    fn virtual_alloc2_placeholders_alignment_and_map_view_of_file3_roundtrip() {
        let vm = GuestVmemManager::new();
        // 1) Aligned VirtualAlloc2 (1 MiB aligned) + W^X check
        assert_eq!(
            vm.virtual_alloc2(
                None,
                65_536,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_EXECUTE_READWRITE,
                &[],
            )
            .unwrap_err()
            .kind(),
            ErrorKind::PolicyViolation
        );
        let aligned = vm
            .virtual_alloc2(
                None,
                65_536,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
                &[MemExtendedParameter::AddressRequirements(
                    MemAddressRequirements {
                        lowest_starting_address: 0,
                        highest_ending_address: 0,
                        alignment: 1024 * 1024,
                    },
                )],
            )
            .expect("aligned VirtualAlloc2");
        assert_eq!(aligned % (1024 * 1024), 0);
        assert_eq!(vm.virtual_free(aligned, 0, MEM_RELEASE).unwrap(), 65_536);

        // 2) Placeholder reserve -> split -> replace with MapViewOfFile3 -> alias write/read -> coalesce
        let ph = vm
            .virtual_alloc2(
                None,
                256 * 1024,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                &[],
            )
            .expect("placeholder reserve");
        vm.virtual_free(ph + 65_536, 65_536, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)
            .expect("split placeholder");

        let sec = vm
            .create_file_mapping2(PAGE_READWRITE | SEC_COMMIT, 128 * 1024, &[])
            .expect("CreateFileMapping2");
        let view1 = vm
            .map_view_of_file3(
                sec,
                Some(ph + 65_536),
                0,
                65_536,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                &[],
            )
            .expect("MapViewOfFile3 replace placeholder");
        assert_eq!(view1, ph + 65_536);
        let view2 = vm
            .map_view_of_file3(sec, None, 0, 65_536, 0, PAGE_READONLY, &[])
            .expect("second read-only alias view");
        vm.write_guest_bytes(view1 + 128, b"DirectMapping3!")
            .expect("write shared view");
        assert_eq!(
            vm.read_guest_bytes(view2 + 128, 15).expect("read alias"),
            b"DirectMapping3!"
        );
        assert!(vm.write_guest_bytes(view2, b"Denied").is_err());

        vm.unmap_view_of_file(view2, 0).expect("unmap view2");
        vm.unmap_view_of_file(view1, MEM_PRESERVE_PLACEHOLDER)
            .expect("unmap view1 preserving placeholder");
        vm.virtual_free(ph, 256 * 1024, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS)
            .expect("coalesce placeholders");
        vm.virtual_free(ph, 0, MEM_RELEASE)
            .expect("release placeholder");
        assert!(vm.close_file_mapping(sec));
    }

    #[test]
    fn create_file_mapping2_rejects_sizes_exceeding_budget() {
        let vm = GuestVmemManager::new();
        let over_by_one = vm
            .create_file_mapping2(PAGE_READWRITE | SEC_COMMIT, MAX_FILE_MAPPING_BYTES + 1, &[])
            .unwrap_err();
        assert_eq!(over_by_one.kind(), ErrorKind::BudgetExhausted);

        let huge = vm
            .create_file_mapping2(PAGE_READWRITE | SEC_COMMIT, 1u64 << 40, &[])
            .unwrap_err();
        assert_eq!(huge.kind(), ErrorKind::BudgetExhausted);
    }

    #[test]
    fn placeholder_coalesce_and_replace_reject_address_overflow() {
        let vm = GuestVmemManager::new();
        let near_max = u64::MAX - GUEST_ALLOC_GRANULARITY + 1;

        let coalesce_err = vm
            .virtual_free(
                near_max,
                GUEST_ALLOC_GRANULARITY,
                MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS,
            )
            .unwrap_err();
        assert_eq!(coalesce_err.kind(), ErrorKind::InvalidInput);

        let replace_err = vm
            .virtual_alloc2(
                Some(near_max),
                GUEST_ALLOC_GRANULARITY,
                MEM_RESERVE | MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                &[],
            )
            .unwrap_err();
        assert_eq!(replace_err.kind(), ErrorKind::InvalidInput);

        let split_err = vm
            .virtual_free(
                near_max,
                GUEST_ALLOC_GRANULARITY,
                MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            )
            .unwrap_err();
        assert_eq!(split_err.kind(), ErrorKind::InvalidInput);
    }

    #[test]
    fn misaligned_req_addr_placeholder_commit_decommit_guard_and_inclusive_highest_end() {
        let vm = GuestVmemManager::new();

        // 1. Misaligned req_addr must cover the full [req, req + size) range (2 * 64 KiB).
        let req_base_expected = DEFAULT_VA_BASE + 0x1000_0000;
        let req_addr = req_base_expected + 0xF000;
        let base = vm
            .virtual_alloc(
                Some(req_addr),
                0x4000,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
            .unwrap();
        assert_eq!(base, req_base_expected);
        // Tail at req_addr + 0x3000 = base + 0x12000 must be committed and writable.
        vm.write_guest_bytes(req_addr + 0x3000, &[0x5A, 0xA5])
            .unwrap();
        assert_eq!(
            vm.read_guest_bytes(req_addr + 0x3000, 2).unwrap(),
            vec![0x5A, 0xA5]
        );

        // 2. MEM_COMMIT on an unreplaced placeholder must be rejected.
        let ph = vm
            .virtual_alloc2(
                None,
                GUEST_ALLOC_GRANULARITY,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                &[],
            )
            .unwrap();
        assert_eq!(
            vm.virtual_alloc(Some(ph), GUEST_PAGE_SIZE, MEM_COMMIT, PAGE_READWRITE)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );

        // 3. MEM_DECOMMIT must clear PAGE_GUARD so VirtualQuery merges contiguous reserved pages.
        let guarded = vm
            .virtual_alloc(
                None,
                GUEST_PAGE_SIZE * 2,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE | PAGE_GUARD,
            )
            .unwrap();
        vm.virtual_free(guarded, GUEST_PAGE_SIZE * 2, MEM_DECOMMIT)
            .unwrap();
        let mbi = vm.virtual_query(guarded).unwrap();
        assert_eq!(mbi.region_size, GUEST_PAGE_SIZE * 2);

        // 4. Inclusive HighestEndingAddress (exact-fit 64 KiB window) must succeed.
        let win_lo = DEFAULT_VA_BASE + 0x2000_0000;
        let win_hi_inclusive = win_lo + GUEST_ALLOC_GRANULARITY - 1;
        let fit = vm
            .virtual_alloc2(
                None,
                GUEST_ALLOC_GRANULARITY,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
                &[MemExtendedParameter::AddressRequirements(
                    MemAddressRequirements {
                        lowest_starting_address: win_lo,
                        highest_ending_address: win_hi_inclusive,
                        alignment: GUEST_ALLOC_GRANULARITY,
                    },
                )],
            )
            .unwrap();
        assert_eq!(fit, win_lo);
    }

    #[test]
    fn vmem_overflow_zero_unaligned_guard_and_query_span_hardening() {
        let vm = GuestVmemManager::new();

        // Zero-size and invalid flag combinations rejected.
        assert_eq!(
            vm.virtual_alloc(None, 0, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            vm.virtual_alloc(None, GUEST_PAGE_SIZE, MEM_RELEASE, PAGE_READWRITE)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            vm.virtual_alloc(None, GUEST_PAGE_SIZE, MEM_DECOMMIT, PAGE_READWRITE)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            vm.virtual_alloc(
                None,
                GUEST_PAGE_SIZE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_NOACCESS | PAGE_GUARD
            )
            .unwrap_err()
            .kind(),
            ErrorKind::InvalidInput
        );

        // Overflow rejected cleanly across alloc, protect, and decommit.
        assert_eq!(
            vm.virtual_alloc(
                Some(u64::MAX - 0x1000),
                0x4000,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE
            )
            .unwrap_err()
            .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            vm.virtual_protect(u64::MAX - 0x100, 0x1000, PAGE_READONLY)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            vm.virtual_free(u64::MAX - 0x100, 0x1000, MEM_DECOMMIT)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );

        // VirtualQuery contiguous span accuracy across mixed reserved/committed/guard pages.
        let base = vm
            .virtual_alloc(None, GUEST_PAGE_SIZE * 4, MEM_RESERVE, PAGE_NOACCESS)
            .unwrap();
        vm.virtual_alloc(Some(base), GUEST_PAGE_SIZE * 2, MEM_COMMIT, PAGE_READWRITE)
            .unwrap();
        vm.virtual_protect(base + GUEST_PAGE_SIZE, GUEST_PAGE_SIZE, PAGE_READONLY)
            .unwrap();

        let q0 = vm.virtual_query(base).unwrap();
        assert_eq!(q0.state, MEM_COMMIT);
        assert_eq!(q0.protect, PAGE_READWRITE);
        assert_eq!(q0.region_size, GUEST_PAGE_SIZE);

        let q1 = vm.virtual_query(base + GUEST_PAGE_SIZE).unwrap();
        assert_eq!(q1.state, MEM_COMMIT);
        assert_eq!(q1.protect, PAGE_READONLY);
        assert_eq!(q1.region_size, GUEST_PAGE_SIZE);

        let q2 = vm.virtual_query(base + GUEST_PAGE_SIZE * 2).unwrap();
        assert_eq!(q2.state, MEM_RESERVE);
        assert_eq!(q2.region_size, GUEST_PAGE_SIZE * 2);

        // One-shot PAGE_GUARD trigger.
        vm.virtual_protect(base, GUEST_PAGE_SIZE, PAGE_READWRITE | PAGE_GUARD)
            .unwrap();
        let fault = vm.write_guest_bytes_fault_aware(base, b"x").unwrap_err();
        assert_eq!(fault.exception_code(), 0x8000_0001);
        vm.write_guest_bytes_fault_aware(base, b"ok").unwrap();

        // Idempotent decommit and unaligned MEM_RELEASE rejection.
        vm.virtual_free(base, GUEST_PAGE_SIZE * 2, MEM_DECOMMIT)
            .unwrap();
        vm.virtual_free(base, GUEST_PAGE_SIZE * 2, MEM_DECOMMIT)
            .unwrap();
        assert!(vm
            .virtual_free(base + GUEST_PAGE_SIZE, 0, MEM_RELEASE)
            .is_err());
        assert_eq!(
            vm.virtual_free(base, 0, MEM_RELEASE).unwrap(),
            GUEST_PAGE_SIZE * 4
        );
        // Double release rejected.
        assert!(vm.virtual_free(base, 0, MEM_RELEASE).is_err());

        // Decommit on placeholder rejected.
        let ph = vm
            .virtual_alloc2(
                None,
                GUEST_ALLOC_GRANULARITY,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                &[],
            )
            .unwrap();
        assert_eq!(
            vm.virtual_free(ph, GUEST_PAGE_SIZE, MEM_DECOMMIT)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        vm.virtual_free(ph, 0, MEM_RELEASE).unwrap();
    }

    #[test]
    fn vmem_fuzz_1000_alloc_protect_query_decommit_release_no_leaks() {
        let vm = GuestVmemManager::new();
        let base_regions = vm.stats().active_regions;
        let mut seed: u64 = 0x564D_454D_0693_1234;
        let mut next_u64 = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        let mut live: Vec<(u64, u64)> = Vec::new();
        for _ in 0..1000 {
            let op = next_u64() % 6;
            match op {
                0 => {
                    let pages = (next_u64() % 6) + 1;
                    let sz = pages * GUEST_PAGE_SIZE;
                    let alloc_type = if (next_u64() & 1) == 0 {
                        MEM_RESERVE
                    } else {
                        MEM_RESERVE | MEM_COMMIT
                    };
                    let prot = match next_u64() % 5 {
                        0 => PAGE_READWRITE,
                        1 => PAGE_READONLY,
                        2 => PAGE_EXECUTE_READ,
                        3 => PAGE_READWRITE | PAGE_GUARD,
                        _ => PAGE_EXECUTE_READWRITE,
                    };
                    match vm.virtual_alloc(None, sz, alloc_type, prot) {
                        Ok(base) => {
                            assert_ne!(prot, PAGE_EXECUTE_READWRITE);
                            live.push((base, sz));
                        }
                        Err(e) => {
                            if prot == PAGE_EXECUTE_READWRITE {
                                assert_eq!(e.kind(), ErrorKind::PolicyViolation);
                            }
                        }
                    }
                }
                1 => {
                    if let Some(&(base, sz)) = live.get((next_u64() as usize) % live.len().max(1)) {
                        let prot = match next_u64() % 4 {
                            0 => PAGE_READWRITE,
                            1 => PAGE_READONLY,
                            2 => PAGE_EXECUTE_READ,
                            _ => PAGE_EXECUTE_READWRITE,
                        };
                        let _ = vm.virtual_alloc(Some(base), sz, MEM_COMMIT, prot);
                    }
                }
                2 => {
                    if let Some(&(base, sz)) = live.get((next_u64() as usize) % live.len().max(1)) {
                        let prot = match next_u64() % 5 {
                            0 => PAGE_READWRITE,
                            1 => PAGE_READONLY,
                            2 => PAGE_EXECUTE_READ,
                            3 => PAGE_NOACCESS,
                            _ => PAGE_EXECUTE_READWRITE,
                        };
                        let _ = vm.virtual_protect(base, sz, prot);
                    }
                }
                3 => {
                    if let Some(&(base, _)) = live.get((next_u64() as usize) % live.len().max(1)) {
                        let mbi = vm.virtual_query(base).unwrap();
                        assert!(mbi.region_size >= GUEST_PAGE_SIZE);
                        assert!(mbi.state == MEM_COMMIT || mbi.state == MEM_RESERVE);
                    }
                }
                4 => {
                    if let Some(&(base, sz)) = live.get((next_u64() as usize) % live.len().max(1)) {
                        let _ = vm.virtual_free(base, sz, MEM_DECOMMIT);
                    }
                }
                _ => {
                    if !live.is_empty() {
                        let idx = (next_u64() as usize) % live.len();
                        let (base, _) = live.swap_remove(idx);
                        vm.virtual_free(base, 0, MEM_RELEASE).unwrap();
                    }
                }
            }
        }

        for (base, _) in live {
            vm.virtual_free(base, 0, MEM_RELEASE).unwrap();
        }
        let stats = vm.stats();
        assert_eq!(stats.overlapping_regions_found, 0);
        assert_eq!(stats.active_regions, base_regions);
    }
}
