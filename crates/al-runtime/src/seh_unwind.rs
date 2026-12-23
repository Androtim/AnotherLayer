//! Pure-Rust Windows x64 SEH virtual unwind engine (`RtlVirtualUnwind` and
//! `RtlLookupFunctionEntry` table registry).
//!
//! Built strictly from the public Microsoft PE/COFF and x64 exception handling
//! specifications, reusing `.pdata` / `UNWIND_INFO` decoders from `al_loader`.
// Spec: https://learn.microsoft.com/en-us/cpp/build/exception-handling-x64
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winnt/nf-winnt-rtlvirtualunwind

use al_core::AlError;
use al_loader::{
    normalize_runtime_functions, resolve_unwind_info, RuntimeFunction, UnwindInfoHeader,
};
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, RwLock};

/// `UNWIND_INFO::Flags`: function has no exception or termination handler.
pub const UNW_FLAG_NHANDLER: u8 = 0x0;
/// `UNWIND_INFO::Flags`: function has an exception handler (`__except` / C++ EH).
pub const UNW_FLAG_EHANDLER: u8 = 0x1;
/// `UNWIND_INFO::Flags`: function has a termination / unwind handler (`__finally`).
pub const UNW_FLAG_UHANDLER: u8 = 0x2;
/// `UNWIND_INFO::Flags`: function chains to another `RUNTIME_FUNCTION` entry.
pub const UNW_FLAG_CHAININFO: u8 = 0x4;

/// `UNWIND_CODE` operation: push a nonvolatile integer register (`op_info` = reg 0..15).
pub const UWOP_PUSH_NONVOL: u8 = 0;
/// `UNWIND_CODE` operation: large stack allocation (`op_info=0`: u16*8, `op_info=1`: u32).
pub const UWOP_ALLOC_LARGE: u8 = 1;
/// `UNWIND_CODE` operation: small stack allocation (`(op_info * 8) + 8` bytes).
pub const UWOP_ALLOC_SMALL: u8 = 2;
/// `UNWIND_CODE` operation: establish frame pointer (`RSP = FP - FrameOffset * 16`).
pub const UWOP_SET_FPREG: u8 = 3;
/// `UNWIND_CODE` operation: save integer register via `MOV` (`u16 * 8` offset).
pub const UWOP_SAVE_NONVOL: u8 = 4;
/// `UNWIND_CODE` operation: save integer register via `MOV` (`u32` byte offset).
pub const UWOP_SAVE_NONVOL_FAR: u8 = 5;
/// `UNWIND_CODE` v2 epilog descriptor (no-op during prologue unwinding).
pub const UWOP_EPILOG: u8 = 6;
/// `UNWIND_CODE` reserved spare code (no-op during prologue unwinding).
pub const UWOP_SPARE_CODE: u8 = 7;
/// `UNWIND_CODE` operation: save 128-bit XMM register (`u16 * 16` offset).
pub const UWOP_SAVE_XMM128: u8 = 8;
/// `UNWIND_CODE` operation: save 128-bit XMM register (`u32` byte offset).
pub const UWOP_SAVE_XMM128_FAR: u8 = 9;
/// `UNWIND_CODE` operation: hardware interrupt/exception machine frame (`op_info` 0 or 1).
pub const UWOP_PUSH_MACHFRAME: u8 = 10;

const RUNTIME_FUNCTION_SIZE: usize = 12;
const MAX_INDIRECTION_DEPTH: usize = 16;
const MAX_CHAININFO_DEPTH: usize = 32;
/// Hard ceiling on frames collected by [`unwind_stack_trace`] to prevent unbounded allocations.
pub const MAX_UNWIND_TRACE_FRAMES: usize = 4_096;
const MAX_REGISTERED_TABLES: usize = 4_096;
const MAX_TOTAL_FUNCTION_ENTRIES: usize = 4_000_000;

/// Safe reader abstraction over guest virtual address space for unwinding.
pub trait GuestMemReader {
    /// Copies `dst.len()` bytes starting at guest virtual address `addr`.
    fn read_bytes(&self, addr: u64, dst: &mut [u8]) -> bool;

    /// Reads a little-endian `u64` from guest virtual address `addr`.
    fn read_u64(&self, addr: u64) -> Option<u64> {
        let mut buf = [0u8; 8];
        if self.read_bytes(addr, &mut buf) {
            Some(u64::from_le_bytes(buf))
        } else {
            None
        }
    }

    /// Reads a little-endian `u128` from guest virtual address `addr`.
    fn read_u128(&self, addr: u64) -> Option<u128> {
        let mut buf = [0u8; 16];
        if self.read_bytes(addr, &mut buf) {
            Some(u128::from_le_bytes(buf))
        } else {
            None
        }
    }
}

impl<T: GuestMemReader + ?Sized> GuestMemReader for &T {
    fn read_bytes(&self, addr: u64, dst: &mut [u8]) -> bool {
        (*self).read_bytes(addr, dst)
    }

    fn read_u64(&self, addr: u64) -> Option<u64> {
        (*self).read_u64(addr)
    }

    fn read_u128(&self, addr: u64) -> Option<u128> {
        (*self).read_u128(addr)
    }
}

/// Safe in-memory mock/region map implementing [`GuestMemReader`] with zero `unsafe`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GuestMemoryMap {
    regions: Vec<(u64, Vec<u8>)>,
}

impl GuestMemoryMap {
    /// Creates an empty guest memory map.
    #[must_use]
    pub fn new() -> Self {
        Self {
            regions: Vec::new(),
        }
    }

    /// Maps a zero-initialized guest memory region `[base, base + size)`.
    pub fn map_region(&mut self, base: u64, size: usize) {
        self.regions.push((base, vec![0u8; size]));
    }

    /// Maps a guest memory region initialized from `bytes`.
    pub fn map_bytes(&mut self, base: u64, bytes: &[u8]) {
        self.regions.push((base, bytes.to_vec()));
    }

    /// Writes `bytes` into an already-mapped region at `addr`.
    pub fn write_bytes(&mut self, addr: u64, bytes: &[u8]) -> bool {
        for (base, data) in &mut self.regions {
            let Some(off) = addr.checked_sub(*base) else {
                continue;
            };
            let Ok(start) = usize::try_from(off) else {
                continue;
            };
            let Some(end) = start.checked_add(bytes.len()) else {
                continue;
            };
            if end <= data.len() {
                data[start..end].copy_from_slice(bytes);
                return true;
            }
        }
        false
    }

    /// Writes a little-endian `u32` into an already-mapped region at `addr`.
    pub fn write_u32(&mut self, addr: u64, val: u32) -> bool {
        self.write_bytes(addr, &val.to_le_bytes())
    }

    /// Writes a little-endian `u64` into an already-mapped region at `addr`.
    pub fn write_u64(&mut self, addr: u64, val: u64) -> bool {
        self.write_bytes(addr, &val.to_le_bytes())
    }

    /// Writes a little-endian `u128` into an already-mapped region at `addr`.
    pub fn write_u128(&mut self, addr: u64, val: u128) -> bool {
        self.write_bytes(addr, &val.to_le_bytes())
    }

    /// Returns `true` if `[addr, addr + len)` lies completely within a mapped region
    /// without allocating any temporary buffer.
    #[must_use]
    pub fn contains_range(&self, addr: u64, len: usize) -> bool {
        if len == 0 {
            return true;
        }
        if addr.checked_add(len as u64).is_none() {
            return false;
        }
        for (base, data) in &self.regions {
            let Some(off) = addr.checked_sub(*base) else {
                continue;
            };
            let Ok(start) = usize::try_from(off) else {
                continue;
            };
            let Some(end) = start.checked_add(len) else {
                continue;
            };
            if end <= data.len() {
                return true;
            }
        }
        false
    }
}

impl GuestMemReader for GuestMemoryMap {
    fn read_bytes(&self, addr: u64, dst: &mut [u8]) -> bool {
        if dst.is_empty() {
            return true;
        }
        for (base, data) in &self.regions {
            let Some(off) = addr.checked_sub(*base) else {
                continue;
            };
            let Ok(start) = usize::try_from(off) else {
                continue;
            };
            let Some(end) = start.checked_add(dst.len()) else {
                continue;
            };
            if end <= data.len() {
                dst.copy_from_slice(&data[start..end]);
                return true;
            }
        }
        false
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct StaticImageTable {
    image_base: u64,
    size_of_image: u64,
    entries: Box<[RuntimeFunction]>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DynamicFunctionTable {
    table_id: u64,
    base_address: u64,
    entries: Box<[RuntimeFunction]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct IndexedRuntimeFunction {
    begin_va: u64,
    end_va: u64,
    image_base: u64,
    entry: RuntimeFunction,
}

/// Sorted, lock-free-friendly registry of static PE64 `.pdata` tables and
/// dynamic `RtlAddFunctionTable` / `RtlDeleteFunctionTable` tables.
///
/// Lookups through `&self` perform zero locking and zero allocations, running
/// in `O(log N)` binary search across all registered static and dynamic tables.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FunctionTableRegistry {
    static_tables: Vec<StaticImageTable>,
    dynamic_tables: Vec<DynamicFunctionTable>,
    flat_entries: Box<[IndexedRuntimeFunction]>,
    max_end_prefix: Box<[u64]>,
    has_overlaps: bool,
}

impl FunctionTableRegistry {
    /// Creates an empty function table registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers or replaces a static PE64 image's `.pdata` table.
    ///
    /// When `size_of_image > 0`, entries whose `end_rva` exceeds `size_of_image`
    /// are excluded. Returns the number of accepted entries.
    pub fn register_image_table(
        &mut self,
        image_base: u64,
        size_of_image: u64,
        functions: &[RuntimeFunction],
    ) -> usize {
        let already_exists = self
            .static_tables
            .iter()
            .any(|t| t.image_base == image_base);
        if !already_exists
            && self
                .static_tables
                .len()
                .saturating_add(self.dynamic_tables.len())
                >= MAX_REGISTERED_TABLES
        {
            return 0;
        }
        let existing_other: usize = self
            .static_tables
            .iter()
            .filter(|t| t.image_base != image_base)
            .map(|t| t.entries.len())
            .fold(0usize, usize::saturating_add)
            .saturating_add(
                self.dynamic_tables
                    .iter()
                    .map(|t| t.entries.len())
                    .fold(0usize, usize::saturating_add),
            );
        let remaining_budget = MAX_TOTAL_FUNCTION_ENTRIES.saturating_sub(existing_other);
        let mut filtered: Vec<RuntimeFunction> = functions
            .iter()
            .copied()
            .filter(|rf| {
                rf.begin_rva < rf.end_rva
                    && (size_of_image == 0
                        || (u64::from(rf.end_rva) <= size_of_image
                            && u64::from(rf.unwind_info_rva & !1) < size_of_image))
                    && image_base.checked_add(u64::from(rf.end_rva)).is_some()
                    && image_base
                        .checked_add(u64::from(rf.unwind_info_rva & !1))
                        .is_some()
            })
            .take(remaining_budget)
            .collect();
        normalize_runtime_functions(&mut filtered);
        let count = filtered.len();

        self.static_tables.retain(|t| t.image_base != image_base);
        self.static_tables.push(StaticImageTable {
            image_base,
            size_of_image,
            entries: filtered.into_boxed_slice(),
        });
        self.rebuild_index();
        count
    }

    /// Unregisters a static PE64 image's `.pdata` table by `image_base`.
    pub fn unregister_image_table(&mut self, image_base: u64) -> bool {
        let before = self.static_tables.len();
        self.static_tables.retain(|t| t.image_base != image_base);
        if self.static_tables.len() != before {
            self.rebuild_index();
            true
        } else {
            false
        }
    }

    /// Registers a dynamic runtime function table (`RtlAddFunctionTable` semantics).
    ///
    /// `table_id` identifies the table (for example, the guest address of the
    /// `RUNTIME_FUNCTION` array) for later removal via [`Self::rtl_delete_function_table`].
    /// Returns `false` if `table_id == 0`.
    pub fn rtl_add_function_table(
        &mut self,
        table_id: u64,
        functions: &[RuntimeFunction],
        base_address: u64,
    ) -> bool {
        if table_id == 0 {
            return false;
        }
        let already_exists = self.dynamic_tables.iter().any(|t| t.table_id == table_id);
        if !already_exists
            && self
                .static_tables
                .len()
                .saturating_add(self.dynamic_tables.len())
                >= MAX_REGISTERED_TABLES
        {
            return false;
        }
        let existing_other: usize = self
            .static_tables
            .iter()
            .map(|t| t.entries.len())
            .fold(0usize, usize::saturating_add)
            .saturating_add(
                self.dynamic_tables
                    .iter()
                    .filter(|t| t.table_id != table_id)
                    .map(|t| t.entries.len())
                    .fold(0usize, usize::saturating_add),
            );
        if existing_other.saturating_add(functions.len()) > MAX_TOTAL_FUNCTION_ENTRIES {
            return false;
        }
        let mut filtered: Vec<RuntimeFunction> = functions
            .iter()
            .copied()
            .filter(|rf| {
                rf.begin_rva < rf.end_rva
                    && base_address.checked_add(u64::from(rf.end_rva)).is_some()
                    && base_address
                        .checked_add(u64::from(rf.unwind_info_rva & !1))
                        .is_some()
            })
            .collect();
        normalize_runtime_functions(&mut filtered);

        self.dynamic_tables.retain(|t| t.table_id != table_id);
        self.dynamic_tables.push(DynamicFunctionTable {
            table_id,
            base_address,
            entries: filtered.into_boxed_slice(),
        });
        self.rebuild_index();
        true
    }

    /// Removes a previously registered dynamic function table (`RtlDeleteFunctionTable`).
    pub fn rtl_delete_function_table(&mut self, table_id: u64) -> bool {
        if table_id == 0 {
            return false;
        }
        let before = self.dynamic_tables.len();
        self.dynamic_tables.retain(|t| t.table_id != table_id);
        if self.dynamic_tables.len() != before {
            self.rebuild_index();
            true
        } else {
            false
        }
    }

    /// Performs an `O(log N)` binary search across all registered tables for `rip`
    /// (`begin_va <= rip < end_va`), returning `(image_base, RuntimeFunction)`.
    #[must_use]
    pub fn lookup(&self, rip: u64) -> Option<(u64, RuntimeFunction)> {
        if self.flat_entries.is_empty() {
            return None;
        }
        let idx = self.flat_entries.partition_point(|e| e.begin_va <= rip);
        if idx == 0 {
            return None;
        }
        let cand = self.flat_entries[idx - 1];
        if rip >= cand.begin_va && rip < cand.end_va {
            return Some((cand.image_base, cand.entry));
        }
        if !self.has_overlaps || self.max_end_prefix[idx - 1] <= rip {
            return None;
        }
        let mut i = idx - 1;
        while i > 0 {
            i -= 1;
            if self.max_end_prefix[i] <= rip {
                break;
            }
            let e = self.flat_entries[i];
            if rip >= e.begin_va && rip < e.end_va {
                return Some((e.image_base, e.entry));
            }
        }
        None
    }

    /// Total number of indexed `RUNTIME_FUNCTION` entries across all tables.
    #[must_use]
    pub fn entry_count(&self) -> usize {
        self.flat_entries.len()
    }

    /// Total number of registered tables (static + dynamic).
    #[must_use]
    pub fn table_count(&self) -> usize {
        self.static_tables.len() + self.dynamic_tables.len()
    }

    /// Returns `true` if any static or dynamic table is still registered for `base_address`.
    #[must_use]
    pub fn has_base(&self, base_address: u64) -> bool {
        self.static_tables
            .iter()
            .any(|t| t.image_base == base_address)
            || self
                .dynamic_tables
                .iter()
                .any(|t| t.base_address == base_address)
    }

    /// Returns the base address currently associated with dynamic `table_id`, if any.
    #[must_use]
    pub fn dynamic_table_base(&self, table_id: u64) -> Option<u64> {
        self.dynamic_tables
            .iter()
            .find(|t| t.table_id == table_id)
            .map(|t| t.base_address)
    }

    /// Creates an immutable `Arc` snapshot for lock-free concurrent lookups.
    #[must_use]
    pub fn snapshot(&self) -> Arc<Self> {
        Arc::new(self.clone())
    }

    fn rebuild_index(&mut self) {
        let total: usize = self
            .static_tables
            .iter()
            .map(|t| t.entries.len())
            .fold(0usize, usize::saturating_add)
            .saturating_add(
                self.dynamic_tables
                    .iter()
                    .map(|t| t.entries.len())
                    .fold(0usize, usize::saturating_add),
            )
            .min(MAX_TOTAL_FUNCTION_ENTRIES);
        let mut flat = Vec::with_capacity(total);

        for tbl in &self.static_tables {
            for &entry in tbl.entries.iter() {
                if let (Some(begin_va), Some(end_va)) = (
                    tbl.image_base.checked_add(u64::from(entry.begin_rva)),
                    tbl.image_base.checked_add(u64::from(entry.end_rva)),
                ) {
                    if tbl.size_of_image == 0 || u64::from(entry.end_rva) <= tbl.size_of_image {
                        flat.push(IndexedRuntimeFunction {
                            begin_va,
                            end_va,
                            image_base: tbl.image_base,
                            entry,
                        });
                    }
                }
            }
        }

        for tbl in &self.dynamic_tables {
            for &entry in tbl.entries.iter() {
                if let (Some(begin_va), Some(end_va)) = (
                    tbl.base_address.checked_add(u64::from(entry.begin_rva)),
                    tbl.base_address.checked_add(u64::from(entry.end_rva)),
                ) {
                    flat.push(IndexedRuntimeFunction {
                        begin_va,
                        end_va,
                        image_base: tbl.base_address,
                        entry,
                    });
                }
            }
        }

        flat.sort_by_key(|e| (e.begin_va, e.end_va));

        let mut max_end = Vec::with_capacity(flat.len());
        let mut running_max = 0u64;
        let mut has_overlaps = false;
        for (idx, item) in flat.iter().enumerate() {
            if idx > 0 && item.begin_va < running_max {
                has_overlaps = true;
            }
            running_max = running_max.max(item.end_va);
            max_end.push(running_max);
        }

        self.flat_entries = flat.into_boxed_slice();
        self.max_end_prefix = max_end.into_boxed_slice();
        self.has_overlaps = has_overlaps;
    }
}

/// Thread-safe RCU-style wrapper around [`FunctionTableRegistry`] that publishes
/// immutable sorted snapshots so readers can perform lock-free lookups.
#[derive(Debug, Default)]
pub struct SharedFunctionTableRegistry {
    write_guard: Mutex<()>,
    published: RwLock<Arc<FunctionTableRegistry>>,
}

impl SharedFunctionTableRegistry {
    /// Creates an empty shared registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Acquires a lock-free `Arc<FunctionTableRegistry>` snapshot for lookups.
    #[must_use]
    pub fn snapshot(&self) -> Arc<FunctionTableRegistry> {
        let guard = self
            .published
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Arc::clone(&guard)
    }

    /// Looks up `rip` in the currently published registry snapshot.
    #[must_use]
    pub fn lookup(&self, rip: u64) -> Option<(u64, RuntimeFunction)> {
        self.snapshot().lookup(rip)
    }

    /// Registers or replaces a static PE64 `.pdata` table and publishes the new snapshot.
    pub fn register_image_table(
        &self,
        image_base: u64,
        size_of_image: u64,
        functions: &[RuntimeFunction],
    ) -> usize {
        self.mutate(|reg| reg.register_image_table(image_base, size_of_image, functions))
    }

    /// Unregisters a static PE64 `.pdata` table and publishes the new snapshot.
    pub fn unregister_image_table(&self, image_base: u64) -> bool {
        self.mutate(|reg| reg.unregister_image_table(image_base))
    }

    /// Registers a dynamic table (`RtlAddFunctionTable`) and publishes the new snapshot.
    pub fn rtl_add_function_table(
        &self,
        table_id: u64,
        functions: &[RuntimeFunction],
        base_address: u64,
    ) -> bool {
        self.mutate(|reg| reg.rtl_add_function_table(table_id, functions, base_address))
    }

    /// Deletes a dynamic table (`RtlDeleteFunctionTable`) and publishes the new snapshot.
    pub fn rtl_delete_function_table(&self, table_id: u64) -> bool {
        self.mutate(|reg| reg.rtl_delete_function_table(table_id))
    }

    fn mutate<R>(&self, f: impl FnOnce(&mut FunctionTableRegistry) -> R) -> R {
        let _writer = self
            .write_guard
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut next = (*self.snapshot()).clone();
        let result = f(&mut next);
        let next_arc = Arc::new(next);
        let mut pub_guard = self
            .published
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *pub_guard = next_arc;
        result
    }
}

/// Win64 `CONTEXT` architectural register subset used during x64 virtual unwinding.
///
/// Includes all 16 general-purpose integer registers (`rax..r15`), `rip`, `eflags`,
/// and the 10 nonvolatile 128-bit XMM registers (`xmm6..xmm15`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct UnwindContext {
    pub rax: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rbx: u64,
    pub rsp: u64,
    pub rbp: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
    pub rip: u64,
    pub eflags: u32,
    pub xmm6: u128,
    pub xmm7: u128,
    pub xmm8: u128,
    pub xmm9: u128,
    pub xmm10: u128,
    pub xmm11: u128,
    pub xmm12: u128,
    pub xmm13: u128,
    pub xmm14: u128,
    pub xmm15: u128,
}

impl UnwindContext {
    /// Reads a general-purpose register using the Win64 `UNWIND_CODE` encoding (`0..=15`).
    #[must_use]
    pub const fn gp(&self, reg: u8) -> Option<u64> {
        match reg {
            0 => Some(self.rax),
            1 => Some(self.rcx),
            2 => Some(self.rdx),
            3 => Some(self.rbx),
            4 => Some(self.rsp),
            5 => Some(self.rbp),
            6 => Some(self.rsi),
            7 => Some(self.rdi),
            8 => Some(self.r8),
            9 => Some(self.r9),
            10 => Some(self.r10),
            11 => Some(self.r11),
            12 => Some(self.r12),
            13 => Some(self.r13),
            14 => Some(self.r14),
            15 => Some(self.r15),
            _ => None,
        }
    }

    /// Writes a general-purpose register using the Win64 `UNWIND_CODE` encoding (`0..=15`).
    pub fn set_gp(&mut self, reg: u8, val: u64) -> Result<(), AlError> {
        match reg {
            0 => self.rax = val,
            1 => self.rcx = val,
            2 => self.rdx = val,
            3 => self.rbx = val,
            4 => self.rsp = val,
            5 => self.rbp = val,
            6 => self.rsi = val,
            7 => self.rdi = val,
            8 => self.r8 = val,
            9 => self.r9 = val,
            10 => self.r10 = val,
            11 => self.r11 = val,
            12 => self.r12 = val,
            13 => self.r13 = val,
            14 => self.r14 = val,
            15 => self.r15 = val,
            _ => {
                return Err(AlError::parse(
                    "runtime::seh_unwind",
                    format!("invalid x64 GP register index {reg}"),
                ));
            }
        }
        Ok(())
    }

    /// Reads a nonvolatile XMM register (`6..=15`).
    #[must_use]
    pub const fn xmm(&self, reg: u8) -> Option<u128> {
        match reg {
            6 => Some(self.xmm6),
            7 => Some(self.xmm7),
            8 => Some(self.xmm8),
            9 => Some(self.xmm9),
            10 => Some(self.xmm10),
            11 => Some(self.xmm11),
            12 => Some(self.xmm12),
            13 => Some(self.xmm13),
            14 => Some(self.xmm14),
            15 => Some(self.xmm15),
            _ => None,
        }
    }

    /// Writes a nonvolatile XMM register (`6..=15`); volatile indices (`0..=5`) are ignored.
    pub fn set_xmm(&mut self, reg: u8, val: u128) -> Result<(), AlError> {
        match reg {
            0..=5 => {}
            6 => self.xmm6 = val,
            7 => self.xmm7 = val,
            8 => self.xmm8 = val,
            9 => self.xmm9 = val,
            10 => self.xmm10 = val,
            11 => self.xmm11 = val,
            12 => self.xmm12 = val,
            13 => self.xmm13 = val,
            14 => self.xmm14 = val,
            15 => self.xmm15 = val,
            _ => {
                return Err(AlError::parse(
                    "runtime::seh_unwind",
                    format!("invalid x64 XMM register index {reg}"),
                ));
            }
        }
        Ok(())
    }
}

/// Output produced by a single [`virtual_unwind_step`] frame unwind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnwindStepResult {
    pub caller_rip: u64,
    pub caller_rsp: u64,
    pub establisher_frame: u64,
    pub handler_rva: Option<u32>,
    pub handler_data_rva: Option<u32>,
}

/// Stop reason reported by [`unwind_stack_trace`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnwindStopReason {
    /// Reached a null return address (`rip == 0`).
    ZeroRip,
    /// Reached a frame with no `.pdata` `RUNTIME_FUNCTION` entry (leaf or external frame).
    LeafFrame,
    /// Detected a repeated `(rip, rsp)` state cycle while walking frames.
    CycleDetected,
    /// Stopped because `max_frames` frames were collected.
    MaxFramesReached,
}

/// Single frame captured by [`unwind_stack_trace`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnwindFrame {
    pub rip: u64,
    pub rsp: u64,
    pub image_base: Option<u64>,
    pub function: Option<RuntimeFunction>,
    pub step: Option<UnwindStepResult>,
}

/// Complete call stack trace returned by [`unwind_stack_trace`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnwindTrace {
    pub frames: Vec<UnwindFrame>,
    pub stop_reason: UnwindStopReason,
}

/// Reads `UNWIND_INFO` bytes from guest memory (including bit-0 indirect `RUNTIME_FUNCTION`
/// hops) into a compact buffer and decodes via `al_loader::resolve_unwind_info`.
fn resolve_guest_unwind_info<M: GuestMemReader + ?Sized>(
    mem: &M,
    image_base: u64,
    rf: RuntimeFunction,
) -> Result<(u32, UnwindInfoHeader), AlError> {
    let mut hops: Vec<RuntimeFunction> = Vec::new();
    let mut visited_indirect: Vec<u32> = Vec::new();
    let mut cur_rva = rf.unwind_info_rva;
    let mut exceeded = false;

    while (cur_rva & 1) != 0 {
        if hops.len() >= MAX_INDIRECTION_DEPTH {
            exceeded = true;
            break;
        }
        let target_rva = cur_rva & !1;
        if visited_indirect.contains(&target_rva) {
            return Err(AlError::parse(
                "runtime::seh_unwind",
                format!("cyclic indirect RUNTIME_FUNCTION at RVA 0x{target_rva:08x}"),
            ));
        }
        visited_indirect.push(target_rva);
        let addr = image_base
            .checked_add(u64::from(target_rva))
            .ok_or_else(|| {
                AlError::parse(
                    "runtime::seh_unwind",
                    "indirect RUNTIME_FUNCTION address overflow",
                )
            })?;
        let mut raw = [0u8; RUNTIME_FUNCTION_SIZE];
        if !mem.read_bytes(addr, &mut raw) {
            return Err(AlError::parse(
                "runtime::seh_unwind",
                format!("failed to read indirect RUNTIME_FUNCTION at 0x{addr:016x}"),
            ));
        }
        let next = RuntimeFunction {
            begin_rva: u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
            end_rva: u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
            unwind_info_rva: u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
        };
        hops.push(next);
        cur_rva = next.unwind_info_rva;
    }

    if exceeded {
        return Err(AlError::parse(
            "runtime::seh_unwind",
            format!(
                "indirect RUNTIME_FUNCTION indirection depth exceeded limit ({MAX_INDIRECTION_DEPTH})"
            ),
        ));
    }

    let final_rva = cur_rva;
    let info_addr = image_base
        .checked_add(u64::from(final_rva))
        .ok_or_else(|| AlError::parse("runtime::seh_unwind", "UNWIND_INFO address overflow"))?;
    let mut hdr = [0u8; 4];
    if !mem.read_bytes(info_addr, &mut hdr) {
        return Err(AlError::parse(
            "runtime::seh_unwind",
            format!("failed to read UNWIND_INFO header at 0x{info_addr:016x}"),
        ));
    }

    let flags = hdr[0] >> 3;
    let code_count = usize::from(hdr[2]);
    let is_chained = (flags & UNW_FLAG_CHAININFO) != 0;
    let has_handler = (flags & (UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER)) != 0 && !is_chained;
    let trailing_bytes = if is_chained {
        RUNTIME_FUNCTION_SIZE
    } else if has_handler {
        4
    } else {
        0
    };
    let info_len = if trailing_bytes == 0 {
        4 + code_count * 2
    } else {
        4 + code_count.div_ceil(2) * 4 + trailing_bytes
    };
    if info_addr.checked_add(info_len as u64).is_none() {
        return Err(AlError::parse(
            "runtime::seh_unwind",
            "UNWIND_INFO span overflows 64-bit guest address space",
        ));
    }

    let hops_bytes = hops.len() * RUNTIME_FUNCTION_SIZE;
    let mut buf = vec![0u8; hops_bytes + info_len];
    for (idx, hop) in hops.iter().enumerate() {
        let off = idx * RUNTIME_FUNCTION_SIZE;
        let remapped_rva = if idx + 1 < hops.len() {
            (((idx + 1) * RUNTIME_FUNCTION_SIZE) as u32) | 1
        } else {
            hops_bytes as u32
        };
        buf[off..off + 4].copy_from_slice(&hop.begin_rva.to_le_bytes());
        buf[off + 4..off + 8].copy_from_slice(&hop.end_rva.to_le_bytes());
        buf[off + 8..off + 12].copy_from_slice(&remapped_rva.to_le_bytes());
    }

    if !mem.read_bytes(info_addr, &mut buf[hops_bytes..]) {
        return Err(AlError::parse(
            "runtime::seh_unwind",
            format!("failed to read {info_len}-byte UNWIND_INFO at 0x{info_addr:016x}"),
        ));
    }

    let synth_rf = RuntimeFunction {
        unwind_info_rva: if hops.is_empty() { 0 } else { 1 },
        ..rf
    };
    let header = resolve_unwind_info(&buf, synth_rf)?;
    Ok((final_rva, header))
}

fn compute_establisher_frame(
    info: &UnwindInfoHeader,
    prolog_offset: u8,
    ctx: &UnwindContext,
) -> Result<u64, AlError> {
    if info.frame_register == 0 {
        return Ok(ctx.rsp);
    }
    let pending_set_fpreg = info
        .unwind_codes
        .iter()
        .any(|c| c.unwind_op == UWOP_SET_FPREG && c.code_offset > prolog_offset);
    if pending_set_fpreg {
        return Ok(ctx.rsp);
    }
    let fp_val = ctx.gp(info.frame_register).ok_or_else(|| {
        AlError::parse(
            "runtime::seh_unwind",
            format!("invalid UNWIND_INFO frame_register {}", info.frame_register),
        )
    })?;
    fp_val
        .checked_sub(u64::from(info.frame_offset) * 16)
        .ok_or_else(|| {
            AlError::parse(
                "runtime::seh_unwind",
                "UNWIND_INFO establisher frame pointer underflow",
            )
        })
}

fn read_guest_u64<M: GuestMemReader + ?Sized>(
    mem: &M,
    addr: u64,
    what: &str,
) -> Result<u64, AlError> {
    mem.read_u64(addr).ok_or_else(|| {
        AlError::parse(
            "runtime::seh_unwind",
            format!("failed to read {what} at guest 0x{addr:016x}"),
        )
    })
}

fn read_guest_u128<M: GuestMemReader + ?Sized>(
    mem: &M,
    addr: u64,
    what: &str,
) -> Result<u128, AlError> {
    mem.read_u128(addr).ok_or_else(|| {
        AlError::parse(
            "runtime::seh_unwind",
            format!("failed to read {what} at guest 0x{addr:016x}"),
        )
    })
}

fn apply_unwind_codes<M: GuestMemReader + ?Sized>(
    mem: &M,
    info: &UnwindInfoHeader,
    prolog_offset: u8,
    frame_base: u64,
    ctx: &mut UnwindContext,
    machine_frame_unwound: &mut bool,
) -> Result<(), AlError> {
    for code in &info.unwind_codes {
        if code.unwind_op == UWOP_EPILOG || code.unwind_op == UWOP_SPARE_CODE {
            continue;
        }
        if code.code_offset > prolog_offset {
            continue;
        }
        match code.unwind_op {
            UWOP_PUSH_NONVOL => {
                let val = read_guest_u64(mem, ctx.rsp, "UWOP_PUSH_NONVOL slot")?;
                ctx.set_gp(code.op_info, val)?;
                if code.op_info != 4 {
                    ctx.rsp = ctx.rsp.checked_add(8).ok_or_else(|| {
                        AlError::parse("runtime::seh_unwind", "UWOP_PUSH_NONVOL RSP overflow")
                    })?;
                }
            }
            UWOP_ALLOC_LARGE => {
                let alloc_bytes = match code.op_info {
                    0 => u64::from(code.operand) * 8,
                    1 => u64::from(code.operand),
                    other => {
                        return Err(AlError::parse(
                            "runtime::seh_unwind",
                            format!("invalid UWOP_ALLOC_LARGE op_info {other}"),
                        ));
                    }
                };
                ctx.rsp = ctx.rsp.checked_add(alloc_bytes).ok_or_else(|| {
                    AlError::parse("runtime::seh_unwind", "UWOP_ALLOC_LARGE RSP overflow")
                })?;
            }
            UWOP_ALLOC_SMALL => {
                let alloc_bytes = (u64::from(code.op_info) * 8) + 8;
                ctx.rsp = ctx.rsp.checked_add(alloc_bytes).ok_or_else(|| {
                    AlError::parse("runtime::seh_unwind", "UWOP_ALLOC_SMALL RSP overflow")
                })?;
            }
            UWOP_SET_FPREG => {
                if info.frame_register == 0 {
                    return Err(AlError::parse(
                        "runtime::seh_unwind",
                        "UWOP_SET_FPREG used with frame_register == 0",
                    ));
                }
                let fp_val = ctx.gp(info.frame_register).ok_or_else(|| {
                    AlError::parse(
                        "runtime::seh_unwind",
                        format!("invalid frame_register {}", info.frame_register),
                    )
                })?;
                ctx.rsp = fp_val
                    .checked_sub(u64::from(info.frame_offset) * 16)
                    .ok_or_else(|| {
                        AlError::parse("runtime::seh_unwind", "UWOP_SET_FPREG RSP underflow")
                    })?;
            }
            UWOP_SAVE_NONVOL => {
                let addr = frame_base
                    .checked_add(u64::from(code.operand) * 8)
                    .ok_or_else(|| {
                        AlError::parse("runtime::seh_unwind", "UWOP_SAVE_NONVOL address overflow")
                    })?;
                let val = read_guest_u64(mem, addr, "UWOP_SAVE_NONVOL slot")?;
                ctx.set_gp(code.op_info, val)?;
            }
            UWOP_SAVE_NONVOL_FAR => {
                let addr = frame_base
                    .checked_add(u64::from(code.operand))
                    .ok_or_else(|| {
                        AlError::parse(
                            "runtime::seh_unwind",
                            "UWOP_SAVE_NONVOL_FAR address overflow",
                        )
                    })?;
                let val = read_guest_u64(mem, addr, "UWOP_SAVE_NONVOL_FAR slot")?;
                ctx.set_gp(code.op_info, val)?;
            }
            UWOP_SAVE_XMM128 => {
                let addr = frame_base
                    .checked_add(u64::from(code.operand) * 16)
                    .ok_or_else(|| {
                        AlError::parse("runtime::seh_unwind", "UWOP_SAVE_XMM128 address overflow")
                    })?;
                let val = read_guest_u128(mem, addr, "UWOP_SAVE_XMM128 slot")?;
                ctx.set_xmm(code.op_info, val)?;
            }
            UWOP_SAVE_XMM128_FAR => {
                let addr = frame_base
                    .checked_add(u64::from(code.operand))
                    .ok_or_else(|| {
                        AlError::parse(
                            "runtime::seh_unwind",
                            "UWOP_SAVE_XMM128_FAR address overflow",
                        )
                    })?;
                let val = read_guest_u128(mem, addr, "UWOP_SAVE_XMM128_FAR slot")?;
                ctx.set_xmm(code.op_info, val)?;
            }
            UWOP_PUSH_MACHFRAME => {
                let has_error_code = match code.op_info {
                    0 => false,
                    1 => true,
                    other => {
                        return Err(AlError::parse(
                            "runtime::seh_unwind",
                            format!("invalid UWOP_PUSH_MACHFRAME op_info {other}"),
                        ));
                    }
                };
                // Hardware machine frame layout: [Rip, SegCs, EFlags, OldRsp, SegSs],
                // preceded by an 8-byte error code when op_info == 1.
                // Matches Windows RtlVirtualUnwind: restores RIP and RSP and preserves EFLAGS.
                let frame_addr = if has_error_code {
                    ctx.rsp.checked_add(8).ok_or_else(|| {
                        AlError::parse("runtime::seh_unwind", "UWOP_PUSH_MACHFRAME RSP overflow")
                    })?
                } else {
                    ctx.rsp
                };
                let rsp_slot_addr = frame_addr.checked_add(24).ok_or_else(|| {
                    AlError::parse(
                        "runtime::seh_unwind",
                        "UWOP_PUSH_MACHFRAME RSP slot overflow",
                    )
                })?;
                let mach_rip = read_guest_u64(mem, frame_addr, "UWOP_PUSH_MACHFRAME RIP")?;
                let mach_rsp = read_guest_u64(mem, rsp_slot_addr, "UWOP_PUSH_MACHFRAME RSP")?;
                ctx.rip = mach_rip;
                ctx.rsp = mach_rsp;
                *machine_frame_unwound = true;
            }
            other => {
                return Err(AlError::parse(
                    "runtime::seh_unwind",
                    format!("unsupported x64 UNWIND_CODE op {other}"),
                ));
            }
        }
    }
    Ok(())
}

/// Performs one virtual unwind step matching Windows x64 `RtlVirtualUnwind`.
///
/// Updates `ctx` in place to represent the caller's architectural register state,
/// follows any `UNW_FLAG_CHAININFO` chain safely with cycle/depth bounds, and
/// returns [`UnwindStepResult`].
pub fn virtual_unwind_step<M: GuestMemReader + ?Sized>(
    mem: &M,
    image_base: u64,
    function: RuntimeFunction,
    ctx: &mut UnwindContext,
) -> Result<UnwindStepResult, AlError> {
    let control_rva_u64 = ctx.rip.checked_sub(image_base).ok_or_else(|| {
        AlError::invalid_input(
            "runtime::seh_unwind",
            format!(
                "control RIP 0x{:016x} below image_base 0x{image_base:016x}",
                ctx.rip
            ),
        )
    })?;
    let control_rva = u32::try_from(control_rva_u64).map_err(|_| {
        AlError::invalid_input(
            "runtime::seh_unwind",
            format!("control RVA 0x{control_rva_u64:x} exceeds 32-bit RVA range"),
        )
    })?;
    if control_rva < function.begin_rva || control_rva >= function.end_rva {
        return Err(AlError::invalid_input(
            "runtime::seh_unwind",
            format!(
                "control RVA 0x{control_rva:08x} outside RUNTIME_FUNCTION [0x{:08x}, 0x{:08x})",
                function.begin_rva, function.end_rva
            ),
        ));
    }

    let (primary_info_rva, primary_info) = resolve_guest_unwind_info(mem, image_base, function)?;
    let offset_in_fn = control_rva - function.begin_rva;
    let primary_prolog_offset = if offset_in_fn < u32::from(primary_info.size_of_prolog) {
        offset_in_fn as u8
    } else {
        u8::MAX
    };

    let mut working_ctx = *ctx;
    let frame_base = compute_establisher_frame(&primary_info, primary_prolog_offset, &working_ctx)?;
    let establisher_frame = frame_base;

    let mut cur_rf = function;
    let mut cur_info_rva = primary_info_rva;
    let mut cur_info = primary_info;
    let mut cur_prolog_offset = primary_prolog_offset;
    let mut visited_chain: Vec<(u32, u32, u32)> = Vec::new();
    let mut visited_info_rvas: Vec<u32> = Vec::new();
    let mut machine_frame_unwound = false;

    let (handler_rva, handler_data_rva) = loop {
        let key = (cur_rf.begin_rva, cur_rf.end_rva, cur_rf.unwind_info_rva);
        if visited_chain.contains(&key)
            || visited_info_rvas.contains(&cur_info_rva)
            || visited_chain.len() >= MAX_CHAININFO_DEPTH
        {
            return Err(AlError::parse(
                "runtime::seh_unwind",
                "UNW_FLAG_CHAININFO chain cycle or depth limit exceeded",
            ));
        }
        visited_chain.push(key);
        visited_info_rvas.push(cur_info_rva);

        apply_unwind_codes(
            mem,
            &cur_info,
            cur_prolog_offset,
            frame_base,
            &mut working_ctx,
            &mut machine_frame_unwound,
        )?;

        if (cur_info.flags & UNW_FLAG_CHAININFO) != 0 {
            let chained = cur_info.chained_function.ok_or_else(|| {
                AlError::parse(
                    "runtime::seh_unwind",
                    "UNW_FLAG_CHAININFO set without chained RUNTIME_FUNCTION",
                )
            })?;
            let (next_info_rva, next_info) = resolve_guest_unwind_info(mem, image_base, chained)?;
            cur_rf = chained;
            cur_info_rva = next_info_rva;
            cur_info = next_info;
            // Parent chained entries have already completed their full prologue before entering the child.
            cur_prolog_offset = u8::MAX;
        } else {
            let h_rva = cur_info.exception_handler_rva;
            if h_rva == Some(0) {
                return Err(AlError::parse(
                    "runtime::seh_unwind",
                    "UNWIND_INFO has null ExceptionHandler RVA",
                ));
            }
            let hdata_rva = if h_rva.is_some() {
                let codes_bytes = u32::from(cur_info.count_of_codes).div_ceil(2) * 4;
                let data_rva = cur_info_rva
                    .checked_add(4)
                    .and_then(|v| v.checked_add(codes_bytes))
                    .and_then(|v| v.checked_add(4))
                    .ok_or_else(|| {
                        AlError::parse(
                            "runtime::seh_unwind",
                            "UNWIND_INFO HandlerData RVA overflow",
                        )
                    })?;
                Some(data_rva)
            } else {
                None
            };
            break (h_rva, hdata_rva);
        }
    };

    if !machine_frame_unwound {
        let ret_addr = read_guest_u64(mem, working_ctx.rsp, "caller return address")?;
        working_ctx.rsp = working_ctx.rsp.checked_add(8).ok_or_else(|| {
            AlError::parse(
                "runtime::seh_unwind",
                "caller return address pop RSP overflow",
            )
        })?;
        working_ctx.rip = ret_addr;
    }

    *ctx = working_ctx;

    Ok(UnwindStepResult {
        caller_rip: ctx.rip,
        caller_rsp: ctx.rsp,
        establisher_frame,
        handler_rva,
        handler_data_rva,
    })
}

/// Walks a multi-frame x64 call stack up to `max_frames` frames, stopping cleanly
/// on leaf frames (no `.pdata` entry), zero RIP, or `(rip, rsp)` state cycles.
pub fn unwind_stack_trace<M: GuestMemReader + ?Sized>(
    registry: &FunctionTableRegistry,
    mem: &M,
    initial_context: &UnwindContext,
    max_frames: usize,
) -> Result<UnwindTrace, AlError> {
    let effective_max = max_frames.min(MAX_UNWIND_TRACE_FRAMES);
    if effective_max == 0 {
        return Ok(UnwindTrace {
            frames: Vec::new(),
            stop_reason: UnwindStopReason::MaxFramesReached,
        });
    }

    let mut ctx = *initial_context;
    let mut frames = Vec::with_capacity(effective_max.min(64));
    let mut visited = BTreeSet::new();

    loop {
        if ctx.rip == 0 {
            return Ok(UnwindTrace {
                frames,
                stop_reason: UnwindStopReason::ZeroRip,
            });
        }
        if !visited.insert((ctx.rip, ctx.rsp)) {
            return Ok(UnwindTrace {
                frames,
                stop_reason: UnwindStopReason::CycleDetected,
            });
        }
        if frames.len() >= effective_max {
            return Ok(UnwindTrace {
                frames,
                stop_reason: UnwindStopReason::MaxFramesReached,
            });
        }

        let Some((image_base, rf)) = registry.lookup(ctx.rip) else {
            frames.push(UnwindFrame {
                rip: ctx.rip,
                rsp: ctx.rsp,
                image_base: None,
                function: None,
                step: None,
            });
            return Ok(UnwindTrace {
                frames,
                stop_reason: UnwindStopReason::LeafFrame,
            });
        };

        let frame_rip = ctx.rip;
        let frame_rsp = ctx.rsp;
        let step = virtual_unwind_step(mem, image_base, rf, &mut ctx)?;
        frames.push(UnwindFrame {
            rip: frame_rip,
            rsp: frame_rsp,
            image_base: Some(image_base),
            function: Some(rf),
            step: Some(step),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_unwind_code_word(code_offset: u8, op: u8, op_info: u8) -> [u8; 2] {
        [code_offset, (op & 0x0F) | ((op_info & 0x0F) << 4)]
    }

    #[derive(Default)]
    struct UnwindInfoBuilder {
        version: u8,
        flags: u8,
        size_of_prolog: u8,
        frame_register: u8,
        frame_offset: u8,
        slots: Vec<[u8; 2]>,
        handler_rva: Option<u32>,
        chained: Option<RuntimeFunction>,
    }

    impl UnwindInfoBuilder {
        fn new(size_of_prolog: u8) -> Self {
            Self {
                version: 1,
                size_of_prolog,
                ..Self::default()
            }
        }

        fn version(mut self, version: u8) -> Self {
            self.version = version;
            self
        }

        fn flags(mut self, flags: u8) -> Self {
            self.flags = flags;
            self
        }

        fn frame_reg(mut self, reg: u8, scaled_offset_16: u8) -> Self {
            self.frame_register = reg;
            self.frame_offset = scaled_offset_16;
            self
        }

        fn push_code1(mut self, code_offset: u8, op: u8, op_info: u8) -> Self {
            self.slots
                .push(encode_unwind_code_word(code_offset, op, op_info));
            self
        }

        fn push_code_u16(mut self, code_offset: u8, op: u8, op_info: u8, operand: u16) -> Self {
            self.slots
                .push(encode_unwind_code_word(code_offset, op, op_info));
            self.slots.push(operand.to_le_bytes());
            self
        }

        fn push_code_u32(mut self, code_offset: u8, op: u8, op_info: u8, operand: u32) -> Self {
            self.slots
                .push(encode_unwind_code_word(code_offset, op, op_info));
            let b = operand.to_le_bytes();
            self.slots.push([b[0], b[1]]);
            self.slots.push([b[2], b[3]]);
            self
        }

        fn handler(mut self, rva: u32) -> Self {
            self.handler_rva = Some(rva);
            self
        }

        fn chained_rf(mut self, rf: RuntimeFunction) -> Self {
            self.chained = Some(rf);
            self
        }

        fn build(self) -> Vec<u8> {
            let count_of_codes = u8::try_from(self.slots.len()).expect("slots fit u8");
            let mut out = vec![
                (self.version & 0x07) | ((self.flags & 0x1F) << 3),
                self.size_of_prolog,
                count_of_codes,
                (self.frame_register & 0x0F) | ((self.frame_offset & 0x0F) << 4),
            ];
            for slot in &self.slots {
                out.extend_from_slice(slot);
            }
            if self.slots.len() % 2 != 0 && (self.handler_rva.is_some() || self.chained.is_some()) {
                out.extend_from_slice(&[0u8, 0u8]);
            }
            if let Some(h) = self.handler_rva {
                out.extend_from_slice(&h.to_le_bytes());
            } else if let Some(rf) = self.chained {
                out.extend_from_slice(&rf.begin_rva.to_le_bytes());
                out.extend_from_slice(&rf.end_rva.to_le_bytes());
                out.extend_from_slice(&rf.unwind_info_rva.to_le_bytes());
            }
            out
        }
    }

    #[test]
    fn registry_binary_search_static_and_dynamic_add_delete() {
        let mut reg = FunctionTableRegistry::new();
        let img1_base = 0x0000_0001_4000_0000u64;
        let img2_base = 0x0000_7FF8_1000_0000u64;

        // Provide unsorted static entries plus an out-of-bounds entry to test normalization.
        let img1_funcs = [
            RuntimeFunction {
                begin_rva: 0x3000,
                end_rva: 0x3100,
                unwind_info_rva: 0x8000,
            },
            RuntimeFunction {
                begin_rva: 0x1000,
                end_rva: 0x1080,
                unwind_info_rva: 0x8020,
            },
            RuntimeFunction {
                begin_rva: 0x9000,
                end_rva: 0x12000, // exceeds size_of_image 0x10000 -> filtered out
                unwind_info_rva: 0x8040,
            },
        ];
        let accepted = reg.register_image_table(img1_base, 0x1_0000, &img1_funcs);
        assert_eq!(accepted, 2);

        let img2_funcs = [RuntimeFunction {
            begin_rva: 0x2000,
            end_rva: 0x2040,
            unwind_info_rva: 0x4000,
        }];
        assert_eq!(
            reg.register_image_table(img2_base, 0x1_0000, &img2_funcs),
            1
        );

        assert_eq!(
            reg.lookup(img1_base + 0x1000),
            Some((img1_base, img1_funcs[1]))
        );
        assert_eq!(
            reg.lookup(img1_base + 0x107F),
            Some((img1_base, img1_funcs[1]))
        );
        assert_eq!(reg.lookup(img1_base + 0x1080), None);
        assert_eq!(
            reg.lookup(img1_base + 0x3050),
            Some((img1_base, img1_funcs[0]))
        );
        assert_eq!(reg.lookup(img1_base + 0x9000), None);
        assert_eq!(
            reg.lookup(img2_base + 0x2010),
            Some((img2_base, img2_funcs[0]))
        );

        // Dynamic table (RtlAddFunctionTable / RtlDeleteFunctionTable) sharing a JIT heap base.
        let jit_base = 0x0000_0200_0000_0000u64;
        let dyn_handle_a = 0x0000_0200_0090_0000u64;
        let dyn_handle_b = 0x0000_0200_0091_0000u64;
        assert!(!reg.rtl_add_function_table(0, &img2_funcs, jit_base));
        assert!(reg.rtl_add_function_table(
            dyn_handle_a,
            &[RuntimeFunction {
                begin_rva: 0x100,
                end_rva: 0x200,
                unwind_info_rva: 0x300,
            }],
            jit_base
        ));
        assert!(reg.rtl_add_function_table(
            dyn_handle_b,
            &[RuntimeFunction {
                begin_rva: 0x500,
                end_rva: 0x600,
                unwind_info_rva: 0x700,
            }],
            jit_base
        ));
        assert_eq!(reg.table_count(), 4);
        assert_eq!(reg.entry_count(), 5);
        assert_eq!(
            reg.lookup(jit_base + 0x150),
            Some((
                jit_base,
                RuntimeFunction {
                    begin_rva: 0x100,
                    end_rva: 0x200,
                    unwind_info_rva: 0x300,
                }
            ))
        );
        assert_eq!(
            reg.lookup(jit_base + 0x550),
            Some((
                jit_base,
                RuntimeFunction {
                    begin_rva: 0x500,
                    end_rva: 0x600,
                    unwind_info_rva: 0x700,
                }
            ))
        );

        assert!(reg.rtl_delete_function_table(dyn_handle_a));
        assert!(!reg.rtl_delete_function_table(dyn_handle_a));
        assert_eq!(reg.lookup(jit_base + 0x150), None);
        assert!(reg.lookup(jit_base + 0x550).is_some());

        // Lock-free snapshot shares the immutable sorted index cleanly.
        let shared = SharedFunctionTableRegistry::new();
        shared.register_image_table(img1_base, 0x1_0000, &img1_funcs);
        let snap1 = shared.snapshot();
        assert!(shared.rtl_add_function_table(
            dyn_handle_a,
            &[RuntimeFunction {
                begin_rva: 0x100,
                end_rva: 0x200,
                unwind_info_rva: 0x300,
            }],
            jit_base
        ));
        assert!(snap1.lookup(jit_base + 0x150).is_none());
        assert!(shared.lookup(jit_base + 0x150).is_some());
        assert!(shared.unregister_image_table(img1_base));
        assert!(shared.lookup(img1_base + 0x1010).is_none());
    }

    #[test]
    fn unwind_push_nonvol_alloc_small_and_alloc_large_both_forms() {
        let base = 0x0000_0001_4000_0000u64;
        let stack_base = 0x0000_0000_007F_0000u64;
        let mut mem = GuestMemoryMap::new();
        mem.map_region(base, 0x8000);
        mem.map_region(stack_base, 0x4000);

        // Form 0: UWOP_ALLOC_LARGE (info=0, u16*8 = 0x0040*8 = 0x200) + ALLOC_SMALL (0x18) + PUSH_NONVOL(RBX, R12)
        let uw0 = UnwindInfoBuilder::new(20)
            .push_code_u16(20, UWOP_ALLOC_LARGE, 0, 0x0040) // 0x200 bytes
            .push_code1(12, UWOP_ALLOC_SMALL, 2) // (2*8)+8 = 0x18 bytes
            .push_code1(4, UWOP_PUSH_NONVOL, 12) // R12
            .push_code1(1, UWOP_PUSH_NONVOL, 3) // RBX
            .build();
        mem.write_bytes(base + 0x4000, &uw0);

        let rsp0 = stack_base + 0x1000;
        // Total alloc = 0x200 + 0x18 = 0x218 -> pushed R12 at rsp0 + 0x218, RBX at +0x220, ret at +0x228
        mem.write_u64(rsp0 + 0x218, 0x1212_3434_5656_7878);
        mem.write_u64(rsp0 + 0x220, 0x3333_4444_5555_6666);
        mem.write_u64(rsp0 + 0x228, 0x0000_0001_4000_9999);

        let rf0 = RuntimeFunction {
            begin_rva: 0x1000,
            end_rva: 0x1060,
            unwind_info_rva: 0x4000,
        };
        let mut ctx = UnwindContext {
            rip: base + 0x1030,
            rsp: rsp0,
            rbx: 0xDEAD,
            r12: 0xBEEF,
            ..Default::default()
        };
        let step0 = virtual_unwind_step(&mem, base, rf0, &mut ctx).expect("form 0 unwind");
        assert_eq!(step0.establisher_frame, rsp0);
        assert_eq!(step0.caller_rip, 0x0000_0001_4000_9999);
        assert_eq!(step0.caller_rsp, rsp0 + 0x230);
        assert_eq!(ctx.r12, 0x1212_3434_5656_7878);
        assert_eq!(ctx.rbx, 0x3333_4444_5555_6666);

        // Form 1: UWOP_ALLOC_LARGE (info=1, unscaled u32 = 0x1200) + PUSH_NONVOL(RDI)
        let uw1 = UnwindInfoBuilder::new(10)
            .push_code_u32(10, UWOP_ALLOC_LARGE, 1, 0x1200)
            .push_code1(2, UWOP_PUSH_NONVOL, 7) // RDI
            .build();
        mem.write_bytes(base + 0x4100, &uw1);

        let rsp1 = stack_base + 0x0200;
        mem.write_u64(rsp1 + 0x1200, 0x7777_8888_9999_AAAA);
        mem.write_u64(rsp1 + 0x1208, 0x0000_0001_4000_BBBB);

        let rf1 = RuntimeFunction {
            begin_rva: 0x2000,
            end_rva: 0x2080,
            unwind_info_rva: 0x4100,
        };
        let mut ctx1 = UnwindContext {
            rip: base + 0x2040,
            rsp: rsp1,
            ..Default::default()
        };
        let step1 = virtual_unwind_step(&mem, base, rf1, &mut ctx1).expect("form 1 unwind");
        assert_eq!(step1.caller_rip, 0x0000_0001_4000_BBBB);
        assert_eq!(step1.caller_rsp, rsp1 + 0x1210);
        assert_eq!(ctx1.rdi, 0x7777_8888_9999_AAAA);
    }

    #[test]
    fn unwind_set_fpreg_recovers_after_dynamic_alloca_and_before_set_fpreg() {
        let base = 0x0000_0001_4000_0000u64;
        let stack_base = 0x0000_0000_0080_0000u64;
        let mut mem = GuestMemoryMap::new();
        mem.map_region(base, 0x6000);
        mem.map_region(stack_base, 0x4000);

        // FrameReg = RBP (5), FrameOffset = 2 -> FP = RSP_body + 0x20.
        let uw = UnwindInfoBuilder::new(14)
            .frame_reg(5, 2)
            .push_code1(14, UWOP_SET_FPREG, 0)
            .push_code_u16(10, UWOP_SAVE_NONVOL, 3, 4) // [frame_base + 0x20] = RBX
            .push_code1(5, UWOP_ALLOC_SMALL, 5) // 0x30 bytes
            .push_code1(1, UWOP_PUSH_NONVOL, 5) // push RBP
            .build();
        mem.write_bytes(base + 0x4000, &uw);
        let rf = RuntimeFunction {
            begin_rva: 0x1000,
            end_rva: 0x1080,
            unwind_info_rva: 0x4000,
        };

        let rsp_body = stack_base + 0x1000;
        mem.write_u64(rsp_body + 0x20, 0xCAFE_BABE_1111_2222); // saved RBX
        mem.write_u64(rsp_body + 0x30, 0x5555_6666_7777_8888); // saved RBP
        mem.write_u64(rsp_body + 0x38, 0x0000_0001_4000_ABCD); // caller RIP

        // In body after alloca dropped RSP by 0x400 bytes:
        let mut ctx_body = UnwindContext {
            rip: base + 0x1040,
            rsp: rsp_body - 0x400,
            rbp: rsp_body + 0x20,
            ..Default::default()
        };
        let res_body = virtual_unwind_step(&mem, base, rf, &mut ctx_body).expect("fp body unwind");
        assert_eq!(res_body.establisher_frame, rsp_body);
        assert_eq!(res_body.caller_rip, 0x0000_0001_4000_ABCD);
        assert_eq!(res_body.caller_rsp, rsp_body + 0x40);
        assert_eq!(ctx_body.rbx, 0xCAFE_BABE_1111_2222);
        assert_eq!(ctx_body.rbp, 0x5555_6666_7777_8888);

        // Partial prolog at offset 10 (before UWOP_SET_FPREG at 14): RBP is still caller's RBP!
        let mut ctx_prolog = UnwindContext {
            rip: base + 0x100A,
            rsp: rsp_body,
            rbp: 0x9999_0000_0000_1111,
            ..Default::default()
        };
        let res_prolog =
            virtual_unwind_step(&mem, base, rf, &mut ctx_prolog).expect("before set_fpreg");
        assert_eq!(res_prolog.establisher_frame, rsp_body);
        assert_eq!(res_prolog.caller_rip, 0x0000_0001_4000_ABCD);
        assert_eq!(res_prolog.caller_rsp, rsp_body + 0x40);
        assert_eq!(ctx_prolog.rbx, 0xCAFE_BABE_1111_2222);
        assert_eq!(ctx_prolog.rbp, 0x5555_6666_7777_8888);
    }

    #[test]
    fn unwind_save_nonvol_and_save_xmm128_near_and_far() {
        let base = 0x0000_0001_4000_0000u64;
        let stack_base = 0x0000_0000_0090_0000u64;
        let mut mem = GuestMemoryMap::new();
        mem.map_region(base, 0x6000);
        mem.map_region(stack_base, 0x4000);

        let uw = UnwindInfoBuilder::new(28)
            .push_code_u32(28, UWOP_SAVE_XMM128_FAR, 15, 0x100) // XMM15 at +0x100
            .push_code_u16(22, UWOP_SAVE_XMM128, 6, 3) // XMM6 at 3*16 = +0x30
            .push_code_u32(16, UWOP_SAVE_NONVOL_FAR, 14, 0x120) // R14 at +0x120
            .push_code_u16(10, UWOP_SAVE_NONVOL, 6, 4) // RSI at 4*8 = +0x20
            .push_code_u16(4, UWOP_ALLOC_LARGE, 0, 0x0028) // 0x28*8 = 0x140 bytes
            .build();
        mem.write_bytes(base + 0x4000, &uw);

        let rsp = stack_base + 0x1000;
        let xmm6_val = 0x1122_3344_5566_7788_99AA_BBCC_DDEE_FF00u128;
        let xmm15_val = 0xAABB_CCDD_EEFF_0011_2233_4455_6677_8899u128;
        mem.write_u64(rsp + 0x20, 0x0102_0304_0506_0708);
        mem.write_u128(rsp + 0x30, xmm6_val);
        mem.write_u128(rsp + 0x100, xmm15_val);
        mem.write_u64(rsp + 0x120, 0xF0E0_D0C0_B0A0_9080);
        mem.write_u64(rsp + 0x140, 0x0000_0001_4000_5555);

        let rf = RuntimeFunction {
            begin_rva: 0x1000,
            end_rva: 0x1090,
            unwind_info_rva: 0x4000,
        };
        let mut ctx = UnwindContext {
            rip: base + 0x1050,
            rsp,
            ..Default::default()
        };
        let step = virtual_unwind_step(&mem, base, rf, &mut ctx).expect("save_nonvol + xmm128");
        assert_eq!(step.caller_rip, 0x0000_0001_4000_5555);
        assert_eq!(step.caller_rsp, rsp + 0x148);
        assert_eq!(ctx.rsi, 0x0102_0304_0506_0708);
        assert_eq!(ctx.r14, 0xF0E0_D0C0_B0A0_9080);
        assert_eq!(ctx.xmm6, xmm6_val);
        assert_eq!(ctx.xmm15, xmm15_val);
    }

    #[test]
    fn unwind_push_machframe_without_and_with_error_code() {
        let base = 0x0000_0001_4000_0000u64;
        let stack_base = 0x0000_0000_00A0_0000u64;
        let mut mem = GuestMemoryMap::new();
        mem.map_region(base, 0x6000);
        mem.map_region(stack_base, 0x4000);

        // Info = 0: no error code -> [Rip, Cs, EFlags, Rsp, Ss] at RSP
        let uw0 = UnwindInfoBuilder::new(4)
            .push_code1(4, UWOP_ALLOC_SMALL, 1) // 16 bytes local alloc before machine frame
            .push_code1(0, UWOP_PUSH_MACHFRAME, 0)
            .build();
        mem.write_bytes(base + 0x4000, &uw0);

        let rsp0 = stack_base + 0x1000;
        let mf0 = rsp0 + 16;
        mem.write_u64(mf0, 0x0000_0001_4000_7777); // RIP
        mem.write_u64(mf0 + 8, 0x33); // CS
        mem.write_u64(mf0 + 16, 0x246); // EFLAGS
        mem.write_u64(mf0 + 24, stack_base + 0x2000); // interrupted RSP
        mem.write_u64(mf0 + 32, 0x2B); // SS

        let rf0 = RuntimeFunction {
            begin_rva: 0x1000,
            end_rva: 0x1040,
            unwind_info_rva: 0x4000,
        };
        let mut ctx0 = UnwindContext {
            rip: base + 0x1010,
            rsp: rsp0,
            eflags: 0x202,
            ..Default::default()
        };
        let step0 = virtual_unwind_step(&mem, base, rf0, &mut ctx0).expect("machframe 0");
        assert_eq!(step0.caller_rip, 0x0000_0001_4000_7777);
        assert_eq!(step0.caller_rsp, stack_base + 0x2000);
        assert_eq!(ctx0.eflags, 0x202);

        // Info = 1: error code present -> [ErrorCode, Rip, Cs, EFlags, Rsp, Ss] at RSP
        let uw1 = UnwindInfoBuilder::new(0)
            .push_code1(0, UWOP_PUSH_MACHFRAME, 1)
            .build();
        mem.write_bytes(base + 0x4100, &uw1);

        let rsp1 = stack_base + 0x1400;
        mem.write_u64(rsp1, 0x0000_000E); // error code
        mem.write_u64(rsp1 + 8, 0x0000_0001_4000_8888); // RIP
        mem.write_u64(rsp1 + 16, 0x33); // CS
        mem.write_u64(rsp1 + 24, 0x206); // EFLAGS
        mem.write_u64(rsp1 + 32, stack_base + 0x2800); // interrupted RSP
        mem.write_u64(rsp1 + 40, 0x2B); // SS

        let rf1 = RuntimeFunction {
            begin_rva: 0x2000,
            end_rva: 0x2040,
            unwind_info_rva: 0x4100,
        };
        let mut ctx1 = UnwindContext {
            rip: base + 0x2000,
            rsp: rsp1,
            ..Default::default()
        };
        let step1 = virtual_unwind_step(&mem, base, rf1, &mut ctx1).expect("machframe 1");
        assert_eq!(step1.caller_rip, 0x0000_0001_4000_8888);
        assert_eq!(step1.caller_rsp, stack_base + 0x2800);
    }

    #[test]
    fn unwind_chaininfo_handler_rvas_and_indirection_with_cycle_guard() {
        let base = 0x0000_0001_4000_0000u64;
        let stack_base = 0x0000_0000_00B0_0000u64;
        let mut mem = GuestMemoryMap::new();
        mem.map_region(base, 0x8000);
        mem.map_region(stack_base, 0x4000);

        // Parent UNWIND_INFO at 0x4000: UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER (0x3), handler=0x1900
        let parent_uw = UnwindInfoBuilder::new(8)
            .flags(UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER)
            .push_code1(8, UWOP_ALLOC_SMALL, 3) // 0x20 bytes
            .push_code1(1, UWOP_PUSH_NONVOL, 3) // RBX
            .handler(0x1900)
            .build();
        let parent_expected_hdata_rva = 0x4000 + parent_uw.len() as u32;
        mem.write_bytes(base + 0x4000, &parent_uw);

        let parent_rf = RuntimeFunction {
            begin_rva: 0x1000,
            end_rva: 0x1100,
            unwind_info_rva: 0x4000,
        };

        // Child UNWIND_INFO at 0x4100: UNW_FLAG_CHAININFO -> parent_rf
        let child_uw = UnwindInfoBuilder::new(4)
            .flags(UNW_FLAG_CHAININFO)
            .push_code1(4, UWOP_ALLOC_SMALL, 1) // 0x10 bytes
            .chained_rf(parent_rf)
            .build();
        mem.write_bytes(base + 0x4100, &child_uw);

        // Indirect RUNTIME_FUNCTION at 0x5000 pointing to child UNWIND_INFO at 0x4100
        mem.write_u32(base + 0x5000, 0x1200);
        mem.write_u32(base + 0x5004, 0x1280);
        mem.write_u32(base + 0x5008, 0x4100);
        let leaf_chunk_rf = RuntimeFunction {
            begin_rva: 0x1200,
            end_rva: 0x1280,
            unwind_info_rva: 0x5000 | 1,
        };

        let rsp = stack_base + 0x1000;
        // Child alloc = 0x10, parent alloc = 0x20 -> RBX at +0x30, ret addr at +0x38
        mem.write_u64(rsp + 0x30, 0x4444_5555_6666_7777);
        mem.write_u64(rsp + 0x38, 0x0000_0001_4000_CCCC);

        let mut ctx = UnwindContext {
            rip: base + 0x1230,
            rsp,
            ..Default::default()
        };
        let step =
            virtual_unwind_step(&mem, base, leaf_chunk_rf, &mut ctx).expect("chained unwind");
        assert_eq!(step.establisher_frame, rsp);
        assert_eq!(step.caller_rip, 0x0000_0001_4000_CCCC);
        assert_eq!(step.caller_rsp, rsp + 0x40);
        assert_eq!(ctx.rbx, 0x4444_5555_6666_7777);
        assert_eq!(step.handler_rva, Some(0x1900));
        assert_eq!(step.handler_data_rva, Some(parent_expected_hdata_rva));

        // Self-looping UNW_FLAG_CHAININFO must trigger cycle guard and return Err.
        let cycle_rf = RuntimeFunction {
            begin_rva: 0x3000,
            end_rva: 0x3040,
            unwind_info_rva: 0x4200,
        };
        let cycle_uw = UnwindInfoBuilder::new(0)
            .flags(UNW_FLAG_CHAININFO)
            .chained_rf(cycle_rf)
            .build();
        mem.write_bytes(base + 0x4200, &cycle_uw);
        let mut cycle_ctx = UnwindContext {
            rip: base + 0x3010,
            rsp,
            ..Default::default()
        };
        assert!(virtual_unwind_step(&mem, base, cycle_rf, &mut cycle_ctx).is_err());
    }

    #[test]
    fn partial_prolog_skips_unexecuted_codes_and_ignores_v2_epilog_codes() {
        let base = 0x0000_0001_4000_0000u64;
        let stack_base = 0x0000_0000_00C0_0000u64;
        let mut mem = GuestMemoryMap::new();
        mem.map_region(base, 0x6000);
        mem.map_region(stack_base, 0x4000);

        // Version 2 UNWIND_INFO with UWOP_EPILOG (op=6), ALLOC_SMALL at off 8, PUSH_NONVOL(RBX) at off 2
        let uw = UnwindInfoBuilder::new(8)
            .version(2)
            .push_code1(4, UWOP_EPILOG, 0)
            .push_code1(8, UWOP_ALLOC_SMALL, 3) // 0x20 bytes at off 8
            .push_code1(2, UWOP_PUSH_NONVOL, 3) // RBX at off 2
            .build();
        mem.write_bytes(base + 0x4000, &uw);

        let rf = RuntimeFunction {
            begin_rva: 0x1000,
            end_rva: 0x1060,
            unwind_info_rva: 0x4000,
        };

        // At prolog offset 4 (< 8): ALLOC_SMALL(8) is skipped, only PUSH_NONVOL(RBX) at 2 executes.
        let rsp = stack_base + 0x1000;
        mem.write_u64(rsp, 0x1111_AAAA_2222_BBBB);
        mem.write_u64(rsp + 8, 0x0000_0001_4000_9000);
        let mut ctx = UnwindContext {
            rip: base + 0x1004,
            rsp,
            ..Default::default()
        };
        let step = virtual_unwind_step(&mem, base, rf, &mut ctx).expect("partial prolog unwind");
        assert_eq!(step.caller_rip, 0x0000_0001_4000_9000);
        assert_eq!(step.caller_rsp, rsp + 16);
        assert_eq!(ctx.rbx, 0x1111_AAAA_2222_BBBB);

        // At prolog offset 0: neither code executes, pops return address directly.
        let mut ctx0 = UnwindContext {
            rip: base + 0x1000,
            rsp: rsp + 8,
            rbx: 0x1234,
            ..Default::default()
        };
        let step0 = virtual_unwind_step(&mem, base, rf, &mut ctx0).expect("entry byte unwind");
        assert_eq!(step0.caller_rip, 0x0000_0001_4000_9000);
        assert_eq!(step0.caller_rsp, rsp + 16);
        assert_eq!(ctx0.rbx, 0x1234);
    }

    #[test]
    fn unwind_stack_trace_multi_frame_and_stop_conditions() {
        let base = 0x0000_0001_4000_0000u64;
        let stack_base = 0x0000_0000_00D0_0000u64;
        let mut mem = GuestMemoryMap::new();
        mem.map_region(base, 0x8000);
        mem.map_region(stack_base, 0x4000);

        // Frame 0: fn_a [0x1000..0x1080), prolog: push rsi (off 1), sub rsp, 0x20 (off 5)
        let uw_a = UnwindInfoBuilder::new(5)
            .push_code1(5, UWOP_ALLOC_SMALL, 3) // 0x20
            .push_code1(1, UWOP_PUSH_NONVOL, 6) // RSI
            .build();
        mem.write_bytes(base + 0x4000, &uw_a);

        // Frame 1: fn_b [0x2000..0x2080), prolog: push r13 (off 2), sub rsp, 0x30 (off 6)
        let uw_b = UnwindInfoBuilder::new(6)
            .flags(UNW_FLAG_EHANDLER)
            .push_code1(6, UWOP_ALLOC_SMALL, 5) // 0x30
            .push_code1(2, UWOP_PUSH_NONVOL, 13) // R13
            .handler(0x2500)
            .build();
        mem.write_bytes(base + 0x4100, &uw_b);

        // Frame 2: fn_c [0x3000..0x3040), prolog: sub rsp, 0x18 (off 4)
        let uw_c = UnwindInfoBuilder::new(4)
            .push_code1(4, UWOP_ALLOC_SMALL, 2) // 0x18
            .build();
        mem.write_bytes(base + 0x4200, &uw_c);

        let mut reg = FunctionTableRegistry::new();
        reg.register_image_table(
            base,
            0x8000,
            &[
                RuntimeFunction {
                    begin_rva: 0x1000,
                    end_rva: 0x1080,
                    unwind_info_rva: 0x4000,
                },
                RuntimeFunction {
                    begin_rva: 0x2000,
                    end_rva: 0x2080,
                    unwind_info_rva: 0x4100,
                },
                RuntimeFunction {
                    begin_rva: 0x3000,
                    end_rva: 0x3040,
                    unwind_info_rva: 0x4200,
                },
            ],
        );

        let rsp_a = stack_base + 0x1000;
        // fn_a frame: [rsp_a + 0x20] = saved RSI, [rsp_a + 0x28] = ret to fn_b + 0x30
        mem.write_u64(rsp_a + 0x20, 0xAAAA_1111_2222_3333);
        mem.write_u64(rsp_a + 0x28, base + 0x2030);
        let rsp_b = rsp_a + 0x30;
        // fn_b frame: [rsp_b + 0x30] = saved R13, [rsp_b + 0x38] = ret to fn_c + 0x10
        mem.write_u64(rsp_b + 0x30, 0xBBBB_4444_5555_6666);
        mem.write_u64(rsp_b + 0x38, base + 0x3010);
        let rsp_c = rsp_b + 0x40;
        // fn_c frame: [rsp_c + 0x18] = 0 (terminates cleanly with ZeroRip)
        mem.write_u64(rsp_c + 0x18, 0);

        let init_ctx = UnwindContext {
            rip: base + 0x1020,
            rsp: rsp_a,
            ..Default::default()
        };

        // 1. Complete walk ending at ZeroRip
        let trace = unwind_stack_trace(&reg, &mem, &init_ctx, 16).expect("full trace");
        assert_eq!(trace.stop_reason, UnwindStopReason::ZeroRip);
        assert_eq!(trace.frames.len(), 3);
        assert_eq!(trace.frames[0].rip, base + 0x1020);
        assert_eq!(trace.frames[1].rip, base + 0x2030);
        assert_eq!(trace.frames[1].step.unwrap().handler_rva, Some(0x2500));
        assert_eq!(trace.frames[2].rip, base + 0x3010);

        // 2. MaxFramesReached
        let limited = unwind_stack_trace(&reg, &mem, &init_ctx, 2).expect("max frames");
        assert_eq!(limited.stop_reason, UnwindStopReason::MaxFramesReached);
        assert_eq!(limited.frames.len(), 2);

        // 3. LeafFrame stop when caller RIP has no .pdata entry
        mem.write_u64(rsp_c + 0x18, 0x0000_7FF8_0000_1234);
        let leaf_stop = unwind_stack_trace(&reg, &mem, &init_ctx, 16).expect("leaf stop");
        assert_eq!(leaf_stop.stop_reason, UnwindStopReason::LeafFrame);
        assert_eq!(leaf_stop.frames.len(), 4);
        assert_eq!(leaf_stop.frames[3].rip, 0x0000_7FF8_0000_1234);
        assert!(leaf_stop.frames[3].function.is_none());

        // 4. CycleDetected when a frame returns to identical (rip, rsp) via MACHFRAME
        let uw_loop = UnwindInfoBuilder::new(0)
            .push_code1(0, UWOP_PUSH_MACHFRAME, 0)
            .build();
        mem.write_bytes(base + 0x4300, &uw_loop);
        reg.rtl_add_function_table(
            0xDEAD_0001,
            &[RuntimeFunction {
                begin_rva: 0x3800,
                end_rva: 0x3840,
                unwind_info_rva: 0x4300,
            }],
            base,
        );
        let loop_rsp = stack_base + 0x2000;
        mem.write_u64(loop_rsp, base + 0x3810);
        mem.write_u64(loop_rsp + 24, loop_rsp);
        let loop_ctx = UnwindContext {
            rip: base + 0x3810,
            rsp: loop_rsp,
            ..Default::default()
        };
        let cycle_trace = unwind_stack_trace(&reg, &mem, &loop_ctx, 16).expect("cycle stop");
        assert_eq!(cycle_trace.stop_reason, UnwindStopReason::CycleDetected);
        assert_eq!(cycle_trace.frames.len(), 1);
    }

    #[test]
    fn handler_rva_and_data_rva_extracted_for_ehandler_and_uhandler() {
        let base = 0x0000_0001_4000_0000u64;
        let stack_base = 0x0000_0000_00E0_0000u64;
        let mut mem = GuestMemoryMap::new();
        mem.map_region(base, 0x6000);
        mem.map_region(stack_base, 0x2000);

        // Odd count_of_codes (1 slot) -> 2-byte alignment pad before handler RVA.
        let uw_e = UnwindInfoBuilder::new(4)
            .flags(UNW_FLAG_EHANDLER)
            .push_code1(4, UWOP_ALLOC_SMALL, 1) // 0x10 bytes
            .handler(0x2100)
            .build();
        let uw_u = UnwindInfoBuilder::new(0)
            .flags(UNW_FLAG_UHANDLER)
            .handler(0x2200)
            .build();
        mem.write_bytes(base + 0x4000, &uw_e);
        mem.write_bytes(base + 0x4100, &uw_u);

        let rsp = stack_base + 0x800;
        mem.write_u64(rsp + 0x10, 0x0000_0001_4000_7000);
        mem.write_u64(rsp, 0x0000_0001_4000_8000);

        let mut ctx_e = UnwindContext {
            rip: base + 0x1010,
            rsp,
            ..Default::default()
        };
        let step_e = virtual_unwind_step(
            &mem,
            base,
            RuntimeFunction {
                begin_rva: 0x1000,
                end_rva: 0x1050,
                unwind_info_rva: 0x4000,
            },
            &mut ctx_e,
        )
        .expect("ehandler unwind");
        assert_eq!(step_e.handler_rva, Some(0x2100));
        assert_eq!(step_e.handler_data_rva, Some(0x4000 + uw_e.len() as u32));

        let mut ctx_u = UnwindContext {
            rip: base + 0x1110,
            rsp,
            ..Default::default()
        };
        let step_u = virtual_unwind_step(
            &mem,
            base,
            RuntimeFunction {
                begin_rva: 0x1100,
                end_rva: 0x1150,
                unwind_info_rva: 0x4100,
            },
            &mut ctx_u,
        )
        .expect("uhandler unwind");
        assert_eq!(step_u.handler_rva, Some(0x2200));
        assert_eq!(step_u.handler_data_rva, Some(0x4100 + uw_u.len() as u32));
    }
}
