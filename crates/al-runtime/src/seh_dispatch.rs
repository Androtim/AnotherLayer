//! Win64 ABI SEH runtime dispatch bridge backed by [`crate::seh_unwind`].
//!
//! Connects [`SharedFunctionTableRegistry`] and [`virtual_unwind_step`] to live
//! guest pointer inputs/outputs with explicit bounds/null validation and Win64
//! `CONTEXT` (`1232`-byte) marshalling:
//! - Static PE64 `.pdata` image registration and RAII unregistration (`ImagePdataGuard`)
//! - Dynamic tables (`RtlAddFunctionTable`, `RtlDeleteFunctionTable`, `RtlLookupFunctionEntry`)
//! - Stack frame virtual unwinding (`RtlVirtualUnwind`)
//! - Context capture (`RtlCaptureContext`), target/collided unwind (`RtlUnwindEx`,
//!   `RtlUnwind`), and `__C_specific_handler` (`SCOPE_TABLE`) dispatch
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winnt/nf-winnt-rtladdfunctiontable
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winnt/nf-winnt-rtldeletefunctiontable
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winnt/nf-winnt-rtllookupfunctionentry
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winnt/nf-winnt-rtlvirtualunwind
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winnt/nf-winnt-rtlcapturecontext
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winnt/nf-winnt-rtlunwindex
// Spec: https://learn.microsoft.com/en-us/cpp/build/exception-handling-x64

use crate::seh::RuntimeFunctionEntry;
use crate::seh_unwind::{
    virtual_unwind_step, GuestMemReader, GuestMemoryMap, SharedFunctionTableRegistry,
    UnwindContext, UNW_FLAG_CHAININFO, UNW_FLAG_EHANDLER, UNW_FLAG_UHANDLER,
};
pub use crate::seh_unwind_ex::{
    c_specific_handler_dispatch, c_specific_handler_unwind, read_captured_context_snapshot,
    rtl_capture_context, CScopeEntry, CScopeTable, CSpecificHandlerOutcome, CaptureContextSnapshot,
    ExceptionDisposition, RtlUnwindExReport, RtlUnwindExStopReason, ScopeFilterOutcome,
    ScopeTerminationOutcome, UnwindHandlerInvocation, Win64DispatcherContext, Win64ExceptionRecord,
    CONTEXT_AMD64, CONTEXT_CONTROL, CONTEXT_DEBUG_REGISTERS, CONTEXT_FLOATING_POINT, CONTEXT_FULL,
    CONTEXT_INTEGER, CONTEXT_SEGMENTS, EXCEPTION_COLLIDED_UNWIND, EXCEPTION_CONTINUE_EXECUTION,
    EXCEPTION_CONTINUE_SEARCH, EXCEPTION_EXECUTE_HANDLER, EXCEPTION_EXIT_UNWIND,
    EXCEPTION_MAXIMUM_PARAMETERS, EXCEPTION_NESTED_CALL, EXCEPTION_NONCONTINUABLE,
    EXCEPTION_STACK_INVALID, EXCEPTION_TARGET_UNWIND, EXCEPTION_UNWIND, EXCEPTION_UNWINDING,
    MAX_SCOPE_TABLE_ENTRIES, MAX_UNWIND_EX_FRAMES, STATUS_UNWIND, UNWIND_HISTORY_TABLE_ENTRY_COUNT,
    WIN64_DISPATCHER_CONTEXT_SIZE, WIN64_EXCEPTION_RECORD_SIZE, WIN64_UNWIND_HISTORY_TABLE_SIZE,
};
use al_loader::RuntimeFunction;
use std::collections::BTreeMap;
use std::pin::Pin;
use std::ptr;
use std::sync::{Arc, Mutex, RwLock};

/// Size of the Windows x64 `CONTEXT` structure in bytes (`0x4D0`).
pub const WIN64_CONTEXT_SIZE: usize = 1232;

/// Minimum plausible user-mode guest address (64 KiB null guard region).
pub const MIN_VALID_GUEST_ADDR: u64 = 0x1_0000;

/// Upper bound for user-mode x86-64 virtual addresses (supports 4-level and 5-level paging).
pub const MAX_VALID_USER_ADDR: u64 = 0x0100_0000_0000_0000;

/// Sanity cap on `RtlAddFunctionTable` entry counts to prevent multiplication overflow or OOM.
pub const MAX_DYNAMIC_FUNCTION_ENTRIES: u32 = 4_000_000;

const RUNTIME_FUNCTION_SIZE: usize = 12;
const MAX_INDIRECTION_DEPTH: usize = 16;
const MAX_CHAININFO_DEPTH: usize = 32;

pub(crate) const CTX_OFF_EFLAGS: usize = 0x44;
pub(crate) const CTX_OFF_RIP: usize = 0xF8;
pub(crate) const CTX_OFF_XMM0: usize = 0x1A0;
pub(crate) const CTX_GP_OFFSETS: [usize; 16] = [
    0x78, // RAX
    0x80, // RCX
    0x88, // RDX
    0x90, // RBX
    0x98, // RSP
    0xA0, // RBP
    0xA8, // RSI
    0xB0, // RDI
    0xB8, // R8
    0xC0, // R9
    0xC8, // R10
    0xD0, // R11
    0xD8, // R12
    0xE0, // R13
    0xE8, // R14
    0xF0, // R15
];

const _: () = assert!(std::mem::size_of::<RuntimeFunctionEntry>() == RUNTIME_FUNCTION_SIZE);

/// Bounds-checked read/write guest memory abstraction for SEH dispatch.
pub trait GuestMemAccess: GuestMemReader {
    /// Returns `true` when `[addr, addr + len)` is entirely valid to write.
    fn can_write(&self, addr: u64, len: usize) -> bool;

    /// Writes `src` into `[addr, addr + src.len())`, returning `false` on bounds/permission failure.
    fn write_bytes(&self, addr: u64, src: &[u8]) -> bool;

    /// Writes a little-endian `u64` to guest address `addr`.
    fn write_u64(&self, addr: u64, val: u64) -> bool {
        self.write_bytes(addr, &val.to_le_bytes())
    }
}

impl<T: GuestMemAccess + ?Sized> GuestMemAccess for &T {
    fn can_write(&self, addr: u64, len: usize) -> bool {
        (*self).can_write(addr, len)
    }

    fn write_bytes(&self, addr: u64, src: &[u8]) -> bool {
        (*self).write_bytes(addr, src)
    }

    fn write_u64(&self, addr: u64, val: u64) -> bool {
        (*self).write_u64(addr, val)
    }
}

/// Thread-safe pure-Rust wrapper around [`GuestMemoryMap`] implementing [`GuestMemAccess`].
#[derive(Debug, Default)]
pub struct SafeGuestMemory {
    inner: RwLock<GuestMemoryMap>,
}

impl SafeGuestMemory {
    /// Creates a new [`SafeGuestMemory`] from a [`GuestMemoryMap`].
    #[must_use]
    pub fn new(map: GuestMemoryMap) -> Self {
        Self {
            inner: RwLock::new(map),
        }
    }

    /// Runs a read-only closure against the underlying [`GuestMemoryMap`].
    pub fn with_read<R>(&self, f: impl FnOnce(&GuestMemoryMap) -> R) -> R {
        let guard = self
            .inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f(&guard)
    }

    /// Runs a mutable closure against the underlying [`GuestMemoryMap`].
    pub fn with_write<R>(&self, f: impl FnOnce(&mut GuestMemoryMap) -> R) -> R {
        let mut guard = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f(&mut guard)
    }
}

impl GuestMemReader for SafeGuestMemory {
    fn read_bytes(&self, addr: u64, dst: &mut [u8]) -> bool {
        self.with_read(|map| map.read_bytes(addr, dst))
    }
}

impl GuestMemAccess for SafeGuestMemory {
    fn can_write(&self, addr: u64, len: usize) -> bool {
        self.with_read(|map| map.contains_range(addr, len))
    }

    fn write_bytes(&self, addr: u64, src: &[u8]) -> bool {
        if src.is_empty() {
            return true;
        }
        self.with_write(|map| map.write_bytes(addr, src))
    }
}

/// Validated virtual memory span in the host address space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckedMemSpan {
    pub start: u64,
    pub end: u64,
    pub writable: bool,
}

/// Bounds-checked memory reader/writer over explicitly registered host address spans.
///
/// All reads and writes validate canonical user-space address bounds, integer
/// overflow, and full span coverage before touching any raw pointer.
#[derive(Debug, Clone, Default)]
pub struct HostCheckedMemory {
    spans: Vec<CheckedMemSpan>,
}

impl HostCheckedMemory {
    /// Creates an empty [`HostCheckedMemory`] with no accessible regions.
    #[must_use]
    pub fn new() -> Self {
        Self { spans: Vec::new() }
    }

    /// Registers a read-only host byte slice as readable guest memory.
    pub fn add_readable_slice(&mut self, slice: &[u8]) {
        if !slice.is_empty() {
            // SAFETY: `slice` points to `slice.len()` valid readable bytes; caller controls lifetime.
            unsafe {
                self.push_raw_span(slice.as_ptr() as usize as u64, slice.len(), false);
            }
        }
    }

    /// Registers a mutable host byte slice as readable and writable guest memory.
    pub fn add_writable_slice(&mut self, slice: &mut [u8]) {
        if !slice.is_empty() {
            // SAFETY: `slice` points to `slice.len()` valid writable bytes; caller controls lifetime.
            unsafe {
                self.push_raw_span(slice.as_mut_ptr() as usize as u64, slice.len(), true);
            }
        }
    }

    /// Registers a raw address span `[start, start + len)` after validating bounds.
    ///
    /// # Safety
    /// The caller must guarantee that the registered address range remains mapped
    /// with at least the specified read/write permissions while this [`HostCheckedMemory`]
    /// is used.
    pub unsafe fn push_raw_span(&mut self, start: u64, len: usize, writable: bool) {
        if len == 0 {
            return;
        }
        let Some(raw_end) = start.checked_add(len as u64) else {
            return;
        };
        let clamped_start = start.max(MIN_VALID_GUEST_ADDR);
        let clamped_end = raw_end.min(MAX_VALID_USER_ADDR);
        if clamped_start >= clamped_end {
            return;
        }
        self.spans.push(CheckedMemSpan {
            start: clamped_start,
            end: clamped_end,
            writable,
        });
        self.spans.sort_by_key(|s| (s.start, s.end));
    }

    /// Parses Linux `/proc/self/maps` text into a [`HostCheckedMemory`] snapshot.
    #[must_use]
    pub fn parse_proc_maps_str(maps: &str) -> Self {
        let mut out = Self::new();
        for line in maps.lines() {
            let mut parts = line.split_whitespace();
            let Some(range) = parts.next() else {
                continue;
            };
            let Some(perms) = parts.next() else {
                continue;
            };
            let pbytes = perms.as_bytes();
            if pbytes.len() != 4
                || !matches!(pbytes[0], b'r' | b'-')
                || !matches!(pbytes[1], b'w' | b'-')
                || !matches!(pbytes[2], b'x' | b'-')
                || !matches!(pbytes[3], b'p' | b's')
            {
                continue;
            }
            if pbytes[0] != b'r' {
                continue;
            }
            let writable = pbytes[1] == b'w';
            // Skip special kernel-shared pages (for example `[vvar]`, `[vvar_vclock]`, `[vsyscall]`).
            if matches!(
                parts.clone().last(),
                Some("[vvar]" | "[vvar_vclock]" | "[vsyscall]")
            ) {
                continue;
            }
            let Some((low_s, high_s)) = range.split_once('-') else {
                continue;
            };
            let (Ok(low), Ok(high)) = (
                u64::from_str_radix(low_s, 16),
                u64::from_str_radix(high_s, 16),
            ) else {
                continue;
            };
            let start = low.max(MIN_VALID_GUEST_ADDR);
            let end = high.min(MAX_VALID_USER_ADDR);
            if start < end {
                out.spans.push(CheckedMemSpan {
                    start,
                    end,
                    writable,
                });
            }
        }
        out.spans.sort_by_key(|s| (s.start, s.end));
        out
    }

    /// Snapshots readable and writable user-space VMAs from `/proc/self/maps` on Linux.
    #[cfg(target_os = "linux")]
    #[must_use]
    pub fn from_linux_proc_maps() -> Self {
        match std::fs::read_to_string("/proc/self/maps") {
            Ok(maps) => Self::parse_proc_maps_str(&maps),
            Err(_) => Self::new(),
        }
    }

    /// Returns the registered spans sorted by start address.
    #[must_use]
    pub fn spans(&self) -> &[CheckedMemSpan] {
        &self.spans
    }

    /// Returns `true` if `[addr, addr + len)` is completely covered by registered spans
    /// matching `require_writable`.
    #[must_use]
    pub fn covers_range(&self, addr: u64, len: usize, require_writable: bool) -> bool {
        if len == 0 {
            return (MIN_VALID_GUEST_ADDR..MAX_VALID_USER_ADDR).contains(&addr);
        }
        if addr < MIN_VALID_GUEST_ADDR {
            return false;
        }
        let Some(end) = addr.checked_add(len as u64) else {
            return false;
        };
        if end > MAX_VALID_USER_ADDR {
            return false;
        }
        if usize::try_from(addr).is_err() || usize::try_from(end).is_err() {
            return false;
        }

        let mut cursor = addr;
        for span in &self.spans {
            if span.start > cursor {
                break;
            }
            if require_writable && !span.writable {
                continue;
            }
            if span.end > cursor {
                cursor = span.end;
                if cursor >= end {
                    return true;
                }
            }
        }
        false
    }
}

impl GuestMemReader for HostCheckedMemory {
    fn read_bytes(&self, addr: u64, dst: &mut [u8]) -> bool {
        if dst.is_empty() {
            return true;
        }
        if !self.covers_range(addr, dst.len(), false) {
            return false;
        }
        // SAFETY: `covers_range` verified `[addr, addr + dst.len())` is non-null,
        // canonical user-space, non-overflowing, and covered by readable registered spans.
        unsafe {
            ptr::copy_nonoverlapping(addr as usize as *const u8, dst.as_mut_ptr(), dst.len());
        }
        true
    }
}

impl GuestMemAccess for HostCheckedMemory {
    fn can_write(&self, addr: u64, len: usize) -> bool {
        if len == 0 {
            return true;
        }
        self.covers_range(addr, len, true)
    }

    fn write_bytes(&self, addr: u64, src: &[u8]) -> bool {
        if src.is_empty() {
            return true;
        }
        if !self.covers_range(addr, src.len(), true) {
            return false;
        }
        // SAFETY: `covers_range` verified `[addr, addr + src.len())` is non-null,
        // canonical user-space, non-overflowing, and covered by writable registered spans.
        unsafe {
            ptr::copy_nonoverlapping(src.as_ptr(), addr as usize as *mut u8, src.len());
        }
        true
    }
}

pub(crate) fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

pub(crate) fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

pub(crate) fn read_u128_le(buf: &[u8], off: usize) -> u128 {
    let mut b = [0u8; 16];
    b.copy_from_slice(&buf[off..off + 16]);
    u128::from_le_bytes(b)
}

/// Decodes Win64 `CONTEXT` GPRs (`rax..r15`), `rip`, `eflags`, and `xmm6..xmm15` into [`UnwindContext`].
#[must_use]
pub fn context_bytes_to_unwind(raw: &[u8; WIN64_CONTEXT_SIZE]) -> UnwindContext {
    let mut ctx = UnwindContext {
        rip: read_u64_le(raw, CTX_OFF_RIP),
        eflags: read_u32_le(raw, CTX_OFF_EFLAGS),
        ..Default::default()
    };
    for (reg, &off) in CTX_GP_OFFSETS.iter().enumerate() {
        let _ = ctx.set_gp(reg as u8, read_u64_le(raw, off));
    }
    for reg in 6..=15u8 {
        let off = CTX_OFF_XMM0 + usize::from(reg) * 16;
        let _ = ctx.set_xmm(reg, read_u128_le(raw, off));
    }
    ctx
}

/// Writes [`UnwindContext`] GPRs (`rax..r15`), `rip`, `eflags`, and `xmm6..xmm15` back into a
/// raw Win64 `CONTEXT` buffer, preserving all unrelated fields.
pub fn write_unwind_to_context_bytes(ctx: &UnwindContext, raw: &mut [u8; WIN64_CONTEXT_SIZE]) {
    raw[CTX_OFF_EFLAGS..CTX_OFF_EFLAGS + 4].copy_from_slice(&ctx.eflags.to_le_bytes());
    raw[CTX_OFF_RIP..CTX_OFF_RIP + 8].copy_from_slice(&ctx.rip.to_le_bytes());
    for (reg, &off) in CTX_GP_OFFSETS.iter().enumerate() {
        if let Some(val) = ctx.gp(reg as u8) {
            raw[off..off + 8].copy_from_slice(&val.to_le_bytes());
        }
    }
    for reg in 6..=15u8 {
        if let Some(val) = ctx.xmm(reg) {
            let off = CTX_OFF_XMM0 + usize::from(reg) * 16;
            raw[off..off + 16].copy_from_slice(&val.to_le_bytes());
        }
    }
}

fn parse_runtime_function_bytes(raw: &[u8; RUNTIME_FUNCTION_SIZE]) -> RuntimeFunction {
    RuntimeFunction {
        begin_rva: read_u32_le(raw, 0),
        end_rva: read_u32_le(raw, 4),
        unwind_info_rva: read_u32_le(raw, 8),
    }
}

fn read_runtime_function<M: GuestMemReader + ?Sized>(
    mem: &M,
    addr: u64,
) -> Option<RuntimeFunction> {
    let mut raw = [0u8; RUNTIME_FUNCTION_SIZE];
    if !mem.read_bytes(addr, &mut raw) {
        return None;
    }
    Some(parse_runtime_function_bytes(&raw))
}

pub(crate) fn resolve_terminal_unwind_flags<M: GuestMemReader + ?Sized>(
    mem: &M,
    image_base: u64,
    mut rf: RuntimeFunction,
) -> Option<u8> {
    let mut visited_chain = Vec::with_capacity(4);
    let mut visited_info_rvas = Vec::with_capacity(4);
    for _ in 0..MAX_CHAININFO_DEPTH {
        let key = (rf.begin_rva, rf.end_rva, rf.unwind_info_rva);
        if visited_chain.contains(&key) {
            return None;
        }
        visited_chain.push(key);

        let mut cur_rva = rf.unwind_info_rva;
        let mut visited_indirect = Vec::with_capacity(4);
        for _ in 0..MAX_INDIRECTION_DEPTH {
            if (cur_rva & 1) == 0 {
                break;
            }
            let target_rva = cur_rva & !1;
            if visited_indirect.contains(&target_rva) {
                return None;
            }
            visited_indirect.push(target_rva);
            let addr = image_base.checked_add(u64::from(target_rva))?;
            let next = read_runtime_function(mem, addr)?;
            cur_rva = next.unwind_info_rva;
        }
        if (cur_rva & 1) != 0 {
            return None;
        }
        if visited_info_rvas.contains(&cur_rva) {
            return None;
        }
        visited_info_rvas.push(cur_rva);

        let info_addr = image_base.checked_add(u64::from(cur_rva))?;
        let mut hdr = [0u8; 4];
        if !mem.read_bytes(info_addr, &mut hdr) {
            return None;
        }
        let version = hdr[0] & 0x07;
        if version != 1 && version != 2 {
            return None;
        }
        let flags = hdr[0] >> 3;
        if (flags & !0x07) != 0 {
            return None;
        }
        if (flags & UNW_FLAG_CHAININFO) != 0
            && (flags & (UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER)) != 0
        {
            return None;
        }
        if (flags & UNW_FLAG_CHAININFO) == 0 {
            return Some(flags);
        }
        let codes_bytes = usize::from(hdr[2]).div_ceil(2) * 4;
        let chained_addr = info_addr.checked_add((4 + codes_bytes) as u64)?;
        rf = read_runtime_function(mem, chained_addr)?;
    }
    None
}

#[derive(Debug, Default)]
struct PinnedEntryStore {
    by_key: BTreeMap<(u64, u32, u32, u32), Pin<Box<RuntimeFunctionEntry>>>,
    by_addr: BTreeMap<u64, RuntimeFunction>,
}

impl PinnedEntryStore {
    fn prune_base(&mut self, image_base: u64) {
        let mut removed_addrs = Vec::new();
        self.by_key.retain(|key, entry| {
            if key.0 == image_base {
                removed_addrs.push(&raw const **entry as usize as u64);
                false
            } else {
                true
            }
        });
        for addr in removed_addrs {
            self.by_addr.remove(&addr);
        }
    }
}

/// RAII guard that unregisters a PE64 image's static `.pdata` table on [`Drop`].
#[derive(Debug)]
pub struct ImagePdataGuard {
    dispatcher: Arc<SehDispatcher>,
    image_base: u64,
    accepted_entries: usize,
}

impl ImagePdataGuard {
    /// Number of `.pdata` `RUNTIME_FUNCTION` entries accepted into the registry.
    #[must_use]
    pub const fn accepted_entries(&self) -> usize {
        self.accepted_entries
    }
}

impl Drop for ImagePdataGuard {
    fn drop(&mut self) {
        self.dispatcher.unregister_image_pdata(self.image_base);
    }
}

/// Runtime SEH dispatcher owning a [`SharedFunctionTableRegistry`] and pinned
/// `RUNTIME_FUNCTION` lookup targets for Win64 guest execution.
#[derive(Debug, Default)]
pub struct SehDispatcher {
    registry: SharedFunctionTableRegistry,
    pinned: Mutex<PinnedEntryStore>,
}

impl SehDispatcher {
    /// Creates an empty [`SehDispatcher`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Borrows the underlying lock-free RCU [`SharedFunctionTableRegistry`].
    #[must_use]
    pub const fn registry(&self) -> &SharedFunctionTableRegistry {
        &self.registry
    }

    /// Registers or replaces a mapped PE64 image's `.pdata` table.
    pub fn register_image_pdata(
        &self,
        image_base: u64,
        size_of_image: u64,
        functions: &[RuntimeFunction],
    ) -> usize {
        self.registry
            .register_image_table(image_base, size_of_image, functions)
    }

    /// Unregisters a PE64 image's `.pdata` table by `image_base` and prunes stale
    /// pinned lookup entries when no remaining table references `image_base`.
    pub fn unregister_image_pdata(&self, image_base: u64) -> bool {
        let removed = self.registry.unregister_image_table(image_base);
        if removed && !self.registry.snapshot().has_base(image_base) {
            self.pinned
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .prune_base(image_base);
        }
        removed
    }

    /// Registers a PE64 image's `.pdata` table and returns an RAII [`ImagePdataGuard`]
    /// that automatically unregisters `image_base` when dropped.
    #[must_use]
    pub fn register_image_guard(
        self: &Arc<Self>,
        image_base: u64,
        size_of_image: u64,
        functions: &[RuntimeFunction],
    ) -> ImagePdataGuard {
        let accepted_entries = self.register_image_pdata(image_base, size_of_image, functions);
        ImagePdataGuard {
            dispatcher: Arc::clone(self),
            image_base,
            accepted_entries,
        }
    }

    /// Runtime bridge for Win64 `RtlAddFunctionTable`.
    pub fn rtl_add_function_table<M: GuestMemReader + ?Sized>(
        &self,
        mem: &M,
        function_table_addr: u64,
        entry_count: u32,
        base_address: u64,
    ) -> bool {
        if !(MIN_VALID_GUEST_ADDR..MAX_VALID_USER_ADDR).contains(&function_table_addr)
            || entry_count > MAX_DYNAMIC_FUNCTION_ENTRIES
        {
            return false;
        }
        if entry_count == 0 {
            return self
                .registry
                .rtl_add_function_table(function_table_addr, &[], base_address);
        }
        let Some(byte_len) = usize::try_from(entry_count)
            .ok()
            .and_then(|n| n.checked_mul(RUNTIME_FUNCTION_SIZE))
        else {
            return false;
        };
        let Some(end_addr) = function_table_addr.checked_add(byte_len as u64) else {
            return false;
        };
        if end_addr > MAX_VALID_USER_ADDR {
            return false;
        }
        // Probe the first and last entries before allocating `Vec::with_capacity` so
        // an unmapped or truncated large table fails immediately with zero heap allocation.
        let mut probe = [0u8; RUNTIME_FUNCTION_SIZE];
        let last_entry_addr = end_addr - (RUNTIME_FUNCTION_SIZE as u64);
        if !mem.read_bytes(function_table_addr, &mut probe)
            || !mem.read_bytes(last_entry_addr, &mut probe)
        {
            return false;
        }
        const CHUNK_ENTRIES: usize = 256;
        let mut chunk_buf = [0u8; CHUNK_ENTRIES * RUNTIME_FUNCTION_SIZE];
        let mut funcs = Vec::new();
        if funcs.try_reserve_exact(entry_count as usize).is_err() {
            return false;
        }
        let mut remaining = entry_count as usize;
        let mut cur_addr = function_table_addr;
        while remaining > 0 {
            let batch = remaining.min(CHUNK_ENTRIES);
            let batch_bytes = batch * RUNTIME_FUNCTION_SIZE;
            if !mem.read_bytes(cur_addr, &mut chunk_buf[..batch_bytes]) {
                return false;
            }
            for chunk in chunk_buf[..batch_bytes].chunks_exact(RUNTIME_FUNCTION_SIZE) {
                funcs.push(RuntimeFunction {
                    begin_rva: read_u32_le(chunk, 0),
                    end_rva: read_u32_le(chunk, 4),
                    unwind_info_rva: read_u32_le(chunk, 8),
                });
            }
            cur_addr += batch_bytes as u64;
            remaining -= batch;
        }
        self.registry
            .rtl_add_function_table(function_table_addr, &funcs, base_address)
    }

    /// Runtime bridge for Win64 `RtlDeleteFunctionTable`.
    pub fn rtl_delete_function_table(&self, function_table_addr: u64) -> bool {
        let base_opt = self
            .registry
            .snapshot()
            .dynamic_table_base(function_table_addr);
        let removed = self.registry.rtl_delete_function_table(function_table_addr);
        if removed {
            if let Some(base) = base_opt {
                if !self.registry.snapshot().has_base(base) {
                    self.pinned
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .prune_base(base);
                }
            }
        }
        removed
    }

    fn pin_runtime_function(&self, base: u64, rf: RuntimeFunction) -> *const RuntimeFunctionEntry {
        let key = (base, rf.begin_rva, rf.end_rva, rf.unwind_info_rva);
        let mut store = self
            .pinned
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = store.by_key.get(&key) {
            &raw const **existing
        } else {
            let entry = Box::pin(RuntimeFunctionEntry {
                begin_address: rf.begin_rva,
                end_address: rf.end_rva,
                unwind_info_address: rf.unwind_info_rva,
            });
            let raw_ptr = &raw const *entry;
            store.by_key.insert(key, entry);
            store.by_addr.insert(raw_ptr as usize as u64, rf);
            raw_ptr
        }
    }

    /// Runtime bridge for Win64 `RtlLookupFunctionEntry`.
    ///
    /// When `control_pc` matches a static or dynamic entry, writes `base` into
    /// `image_base_out` (when non-zero and writable) and returns a stable pointer
    /// to the matching [`RuntimeFunctionEntry`]. Returns null on miss or invalid
    /// non-null `image_base_out`.
    pub fn rtl_lookup_function_entry<M: GuestMemAccess + ?Sized>(
        &self,
        mem: &M,
        control_pc: u64,
        image_base_out: u64,
    ) -> *const RuntimeFunctionEntry {
        if control_pc == 0 {
            return ptr::null();
        }
        let Some((base, rf)) = self.registry.lookup(control_pc) else {
            return ptr::null();
        };
        if image_base_out != 0
            && (image_base_out < MIN_VALID_GUEST_ADDR
                || !image_base_out
                    .checked_add(8)
                    .is_some_and(|end| end <= MAX_VALID_USER_ADDR)
                || !mem.write_u64(image_base_out, base))
        {
            return ptr::null();
        }
        self.pin_runtime_function(base, rf)
    }

    fn lookup_pinned_entry(&self, addr: u64) -> Option<RuntimeFunction> {
        let store = self
            .pinned
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        store.by_addr.get(&addr).copied()
    }

    /// Runtime bridge for Win64 `RtlVirtualUnwind`.
    ///
    /// Performs one virtual unwind step for `(image_base, control_pc, function_entry_addr)`,
    /// updates the Win64 `CONTEXT` at `context_addr`, writes `*establisher_frame_out` and
    /// `*handler_data_out` (when non-zero), and returns the language-specific handler VA
    /// when `handler_type` matches the terminal `UNWIND_INFO` flags (or `0` otherwise).
    #[allow(clippy::too_many_arguments)]
    pub fn rtl_virtual_unwind<M: GuestMemAccess + ?Sized>(
        &self,
        mem: &M,
        handler_type: u32,
        image_base: u64,
        control_pc: u64,
        function_entry_addr: u64,
        context_addr: u64,
        handler_data_out: u64,
        establisher_frame_out: u64,
    ) -> u64 {
        let is_valid_range = |addr: u64, len: usize| -> bool {
            addr >= MIN_VALID_GUEST_ADDR
                && addr
                    .checked_add(len as u64)
                    .is_some_and(|end| end <= MAX_VALID_USER_ADDR)
        };
        let clear_outputs = || {
            if handler_data_out != 0
                && is_valid_range(handler_data_out, 8)
                && mem.can_write(handler_data_out, 8)
            {
                let _ = mem.write_u64(handler_data_out, 0);
            }
            if establisher_frame_out != 0
                && is_valid_range(establisher_frame_out, 8)
                && mem.can_write(establisher_frame_out, 8)
            {
                let _ = mem.write_u64(establisher_frame_out, 0);
            }
        };

        if function_entry_addr == 0
            || !is_valid_range(context_addr, WIN64_CONTEXT_SIZE)
            || !mem.can_write(context_addr, WIN64_CONTEXT_SIZE)
            || (handler_data_out != 0
                && (!is_valid_range(handler_data_out, 8) || !mem.can_write(handler_data_out, 8)))
            || (establisher_frame_out != 0
                && (!is_valid_range(establisher_frame_out, 8)
                    || !mem.can_write(establisher_frame_out, 8)))
        {
            clear_outputs();
            return 0;
        }

        let Some(rf) = self
            .lookup_pinned_entry(function_entry_addr)
            .or_else(|| read_runtime_function(mem, function_entry_addr))
        else {
            clear_outputs();
            return 0;
        };

        let mut raw_ctx = [0u8; WIN64_CONTEXT_SIZE];
        if !mem.read_bytes(context_addr, &mut raw_ctx) {
            clear_outputs();
            return 0;
        }

        let mut unwind_ctx = context_bytes_to_unwind(&raw_ctx);
        unwind_ctx.rip = control_pc;

        let Ok(step) = virtual_unwind_step(mem, image_base, rf, &mut unwind_ctx) else {
            clear_outputs();
            return 0;
        };

        let want_mask = (handler_type as u8) & (UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER);
        let (handler_va, handler_data_va) = match (step.handler_rva, want_mask != 0) {
            (Some(h_rva), true) => {
                let matches_flags = resolve_terminal_unwind_flags(mem, image_base, rf)
                    .is_some_and(|flags| (flags & want_mask) != 0);
                if matches_flags {
                    let Some(h_va) = image_base
                        .checked_add(u64::from(h_rva))
                        .filter(|&va| (MIN_VALID_GUEST_ADDR..MAX_VALID_USER_ADDR).contains(&va))
                    else {
                        clear_outputs();
                        return 0;
                    };
                    let hdata_va = step
                        .handler_data_rva
                        .and_then(|rva| image_base.checked_add(u64::from(rva)))
                        .filter(|&va| (MIN_VALID_GUEST_ADDR..MAX_VALID_USER_ADDR).contains(&va))
                        .unwrap_or(0);
                    (h_va, hdata_va)
                } else {
                    (0, 0)
                }
            }
            _ => (0, 0),
        };

        write_unwind_to_context_bytes(&unwind_ctx, &mut raw_ctx);
        if !mem.write_bytes(context_addr, &raw_ctx) {
            clear_outputs();
            return 0;
        }
        if establisher_frame_out != 0
            && !mem.write_u64(establisher_frame_out, step.establisher_frame)
        {
            clear_outputs();
            return 0;
        }
        if handler_data_out != 0 && !mem.write_u64(handler_data_out, handler_data_va) {
            clear_outputs();
            return 0;
        }
        handler_va
    }

    /// Runtime bridge for Win64 `RtlCaptureContext`.
    ///
    /// Populates a 1232-byte Win64 `CONTEXT` at `context_addr` from `snapshot` with
    /// `ContextFlags = CONTEXT_AMD64 | CONTEXT_CONTROL | CONTEXT_INTEGER | CONTEXT_FLOATING_POINT`.
    pub fn rtl_capture_context<M: GuestMemAccess + ?Sized>(
        &self,
        mem: &M,
        context_addr: u64,
        snapshot: &CaptureContextSnapshot,
    ) -> bool {
        rtl_capture_context(mem, context_addr, snapshot)
    }

    /// Runtime bridge for Win64 `RtlUnwindEx`.
    ///
    /// Unwinds frames using `self.registry()` + `virtual_unwind_step` up to `target_frame` /
    /// `target_ip` (or leaf/zero-RIP/cycle/max-depth guard), sets `EXCEPTION_UNWINDING` /
    /// `EXCEPTION_TARGET_UNWIND` in `EXCEPTION_RECORD`, invokes `handler` for each frame with
    /// `UNW_FLAG_UHANDLER`, and sets `rax = return_value` and `rip = target_ip` at the target.
    #[allow(clippy::too_many_arguments)]
    pub fn rtl_unwind_ex<M, F>(
        &self,
        mem: &M,
        target_frame: u64,
        target_ip: u64,
        exception_record_addr: u64,
        return_value: u64,
        context_record_addr: u64,
        history_table_addr: u64,
        handler: F,
    ) -> RtlUnwindExReport
    where
        M: GuestMemAccess + ?Sized,
        F: FnMut(&mut UnwindHandlerInvocation<'_>) -> ExceptionDisposition,
    {
        self.rtl_unwind_ex_with_limit(
            mem,
            target_frame,
            target_ip,
            exception_record_addr,
            return_value,
            context_record_addr,
            history_table_addr,
            MAX_UNWIND_EX_FRAMES,
            handler,
        )
    }

    /// Bounded variant of [`Self::rtl_unwind_ex`] allowing callers to specify `max_frames`.
    #[allow(clippy::too_many_arguments)]
    pub fn rtl_unwind_ex_with_limit<M, F>(
        &self,
        mem: &M,
        target_frame: u64,
        target_ip: u64,
        exception_record_addr: u64,
        return_value: u64,
        context_record_addr: u64,
        history_table_addr: u64,
        max_frames: usize,
        handler: F,
    ) -> RtlUnwindExReport
    where
        M: GuestMemAccess + ?Sized,
        F: FnMut(&mut UnwindHandlerInvocation<'_>) -> ExceptionDisposition,
    {
        crate::seh_unwind_ex::execute_rtl_unwind_ex(
            &self.registry,
            mem,
            |base, rf| self.pin_runtime_function(base, rf),
            target_frame,
            target_ip,
            exception_record_addr,
            return_value,
            context_record_addr,
            history_table_addr,
            max_frames,
            handler,
        )
    }

    /// Runtime bridge for Win64 `RtlUnwind` starting from a captured [`CaptureContextSnapshot`].
    #[allow(clippy::too_many_arguments)]
    pub fn rtl_unwind<M, F>(
        &self,
        mem: &M,
        target_frame: u64,
        target_ip: u64,
        exception_record_addr: u64,
        return_value: u64,
        snapshot: &CaptureContextSnapshot,
        handler: F,
    ) -> RtlUnwindExReport
    where
        M: GuestMemAccess + ?Sized,
        F: FnMut(&mut UnwindHandlerInvocation<'_>) -> ExceptionDisposition,
    {
        crate::seh_unwind_ex::execute_rtl_unwind(
            &self.registry,
            mem,
            |base, rf| self.pin_runtime_function(base, rf),
            target_frame,
            target_ip,
            exception_record_addr,
            return_value,
            snapshot,
            MAX_UNWIND_EX_FRAMES,
            handler,
        )
    }

    /// Runtime bridge for Win64 `__C_specific_handler` (`SCOPE_TABLE` dispatch).
    pub fn c_specific_handler_dispatch<M, FF, TF>(
        &self,
        mem: &M,
        exception_record: &Win64ExceptionRecord,
        establisher_frame: u64,
        dispatcher: &mut Win64DispatcherContext,
        on_filter: FF,
        on_termination: TF,
    ) -> CSpecificHandlerOutcome
    where
        M: GuestMemReader + ?Sized,
        FF: FnMut(u64, u64, u32, CScopeEntry) -> ScopeFilterOutcome,
        TF: FnMut(u64, bool, u64, u32, CScopeEntry) -> ScopeTerminationOutcome,
    {
        c_specific_handler_dispatch(
            mem,
            exception_record,
            establisher_frame,
            dispatcher,
            on_filter,
            on_termination,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seh_unwind::{
        UNW_FLAG_NHANDLER, UWOP_ALLOC_SMALL, UWOP_PUSH_NONVOL, UWOP_SAVE_XMM128,
    };

    #[repr(C, align(16))]
    struct AlignedWin64Context([u8; WIN64_CONTEXT_SIZE]);

    impl AlignedWin64Context {
        fn new_zeroed() -> Self {
            Self([0u8; WIN64_CONTEXT_SIZE])
        }

        fn addr(&mut self) -> u64 {
            self.0.as_mut_ptr() as usize as u64
        }

        fn write_u32(&mut self, off: usize, v: u32) {
            self.0[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }

        fn write_u64(&mut self, off: usize, v: u64) {
            self.0[off..off + 8].copy_from_slice(&v.to_le_bytes());
        }

        fn write_u128(&mut self, off: usize, v: u128) {
            self.0[off..off + 16].copy_from_slice(&v.to_le_bytes());
        }
    }

    fn encode_unwind_code(code_offset: u8, op: u8, op_info: u8) -> [u8; 2] {
        [code_offset, (op & 0x0F) | ((op_info & 0x0F) << 4)]
    }

    #[test]
    fn rtl_add_lookup_delete_function_table_round_trip() {
        let disp = Arc::new(SehDispatcher::new());
        let static_base = 0x0000_0001_4000_0000u64;
        let dyn_base = 0x0000_0200_1000_0000u64;

        let static_funcs = [RuntimeFunction {
            begin_rva: 0x1000,
            end_rva: 0x1080,
            unwind_info_rva: 0x3000,
        }];
        let mut dyn_entries = vec![
            RuntimeFunctionEntry {
                begin_address: 0x0400,
                end_address: 0x0460,
                unwind_info_address: 0x1400,
            },
            RuntimeFunctionEntry {
                begin_address: 0x0100,
                end_address: 0x0200,
                unwind_info_address: 0x1200,
            },
        ];

        let dyn_bytes = unsafe {
            std::slice::from_raw_parts(
                dyn_entries.as_ptr().cast::<u8>(),
                dyn_entries.len() * RUNTIME_FUNCTION_SIZE,
            )
        };
        let mut out_image_base_buf = [0u8; 8];
        let out_base_addr = out_image_base_buf.as_mut_ptr() as usize as u64;
        let mut mem = HostCheckedMemory::new();
        mem.add_readable_slice(dyn_bytes);
        mem.add_writable_slice(&mut out_image_base_buf);

        let table_addr = dyn_entries.as_mut_ptr() as usize as u64;
        {
            let _guard = disp.register_image_guard(static_base, 0x1_0000, &static_funcs);

            assert!(disp.rtl_add_function_table(
                &mem,
                table_addr,
                dyn_entries.len() as u32,
                dyn_base
            ));

            // Static lookup works and writes *image_base.
            let static_ptr =
                disp.rtl_lookup_function_entry(&mem, static_base + 0x1024, out_base_addr);
            assert!(!static_ptr.is_null());
            assert_eq!(mem.read_u64(out_base_addr), Some(static_base));
            let static_rf = unsafe { *static_ptr };
            assert_eq!(static_rf.begin_address, 0x1000);
            assert_eq!(static_rf.end_address, 0x1080);

            // Dynamic lookup works (including unsorted entry sorting) and writes *image_base.
            assert!(mem.write_u64(out_base_addr, 0));
            let dyn_ptr = disp.rtl_lookup_function_entry(&mem, dyn_base + 0x0150, out_base_addr);
            assert!(!dyn_ptr.is_null());
            assert_eq!(mem.read_u64(out_base_addr), Some(dyn_base));
            let dyn_rf = unsafe { *dyn_ptr };
            assert_eq!(dyn_rf.begin_address, 0x0100);
            assert_eq!(dyn_rf.end_address, 0x0200);
            assert_eq!(dyn_rf.unwind_info_address, 0x1200);

            // Boundary miss at exclusive end_address.
            assert!(disp
                .rtl_lookup_function_entry(&mem, dyn_base + 0x0200, out_base_addr)
                .is_null());

            // Delete dynamic table removes dynamic entries while keeping static entries intact.
            assert!(disp.rtl_delete_function_table(table_addr));
            assert!(!disp.rtl_delete_function_table(table_addr));
            assert!(disp
                .rtl_lookup_function_entry(&mem, dyn_base + 0x0150, out_base_addr)
                .is_null());
            assert!(!disp
                .rtl_lookup_function_entry(&mem, static_base + 0x1024, out_base_addr)
                .is_null());
        }

        // Guard drop unregistered static image table cleanly.
        assert!(disp
            .rtl_lookup_function_entry(&mem, static_base + 0x1024, out_base_addr)
            .is_null());
    }

    #[test]
    fn rtl_virtual_unwind_steps_prolog_updates_win64_context_and_outputs() {
        let disp = SehDispatcher::new();

        // Build a guest image buffer in host memory containing UNWIND_INFO + handler data.
        let mut image = vec![0u8; 0x6000];
        let image_base = image.as_ptr() as usize as u64;

        // Prolog (20 bytes):
        //   off 1:  push rbx (reg 3)
        //   off 4:  push r12 (reg 12)
        //   off 10: sub rsp, 0x30 (UWOP_ALLOC_SMALL op_info=5 -> 48 bytes)
        //   off 18: movaps [rsp + 0x10], xmm6 (UWOP_SAVE_XMM128 reg=6, scaled=1 -> +0x10)
        // Codes (5 u16 slots -> padded to 6 slots = 12 bytes) + handler RVA (0x2400) + handler data (0xCAFE_BABE).
        let uw_off = 0x4000usize;
        let mut uw = vec![
            1 | (UNW_FLAG_EHANDLER << 3), // Version=1, Flags=UNW_FLAG_EHANDLER
            20,                           // SizeOfProlog
            5,                            // CountOfCodes (5 slots -> 12 aligned bytes)
            0,                            // FrameRegister=0, FrameOffset=0
        ];
        uw.extend_from_slice(&encode_unwind_code(18, UWOP_SAVE_XMM128, 6));
        uw.extend_from_slice(&1u16.to_le_bytes()); // offset 1 * 16 = 0x10
        uw.extend_from_slice(&encode_unwind_code(10, UWOP_ALLOC_SMALL, 5)); // 0x30 bytes
        uw.extend_from_slice(&encode_unwind_code(4, UWOP_PUSH_NONVOL, 12)); // R12
        uw.extend_from_slice(&encode_unwind_code(1, UWOP_PUSH_NONVOL, 3)); // RBX
        uw.extend_from_slice(&[0u8, 0u8]); // 4-byte alignment padding for odd slot count
        uw.extend_from_slice(&0x2400u32.to_le_bytes()); // ExceptionHandler RVA
        let expected_hdata_rva = (uw_off + uw.len()) as u32;
        uw.extend_from_slice(&0xCAFE_BABEu32.to_le_bytes()); // Language-specific HandlerData
        image[uw_off..uw_off + uw.len()].copy_from_slice(&uw);

        let rf_rva = 0x4800usize;
        let rf_entry = RuntimeFunctionEntry {
            begin_address: 0x1000,
            end_address: 0x1100,
            unwind_info_address: uw_off as u32,
        };
        image[rf_rva..rf_rva + 4].copy_from_slice(&rf_entry.begin_address.to_le_bytes());
        image[rf_rva + 4..rf_rva + 8].copy_from_slice(&rf_entry.end_address.to_le_bytes());
        image[rf_rva + 8..rf_rva + 12].copy_from_slice(&rf_entry.unwind_info_address.to_le_bytes());

        // Guest stack layout at initial RSP:
        //   [rsp + 0x10] = saved XMM6 (16 bytes)
        //   [rsp + 0x30] = saved R12 (8 bytes)
        //   [rsp + 0x38] = saved RBX (8 bytes)
        //   [rsp + 0x40] = caller return RIP (8 bytes)
        //   caller RSP   = rsp + 0x48
        let mut stack = vec![0u8; 0x2000];
        let stack_base = stack.as_ptr() as usize as u64;
        let rsp_in = stack_base + 0x800;
        let saved_xmm6 = 0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3210u128;
        let saved_r12 = 0x1111_2222_3333_4444u64;
        let saved_rbx = 0x5555_6666_7777_8888u64;
        let caller_rip = image_base + 0x3210;
        stack[0x810..0x820].copy_from_slice(&saved_xmm6.to_le_bytes());
        stack[0x830..0x838].copy_from_slice(&saved_r12.to_le_bytes());
        stack[0x838..0x840].copy_from_slice(&saved_rbx.to_le_bytes());
        stack[0x840..0x848].copy_from_slice(&caller_rip.to_le_bytes());

        let mut ctx = AlignedWin64Context::new_zeroed();
        ctx.write_u32(0x30, 0x0010_000B); // ContextFlags sentinel
        ctx.write_u32(0x34, 0x1F80); // MxCsr sentinel
        ctx.write_u32(CTX_OFF_EFLAGS, 0x0246);
        ctx.write_u64(CTX_GP_OFFSETS[3], 0xDEAD_BEEF_0000_0001); // RBX
        ctx.write_u64(CTX_GP_OFFSETS[4], rsp_in); // RSP
        ctx.write_u64(CTX_GP_OFFSETS[12], 0xDEAD_BEEF_0000_0002); // R12
        ctx.write_u64(CTX_GP_OFFSETS[15], 0x9999_8888_7777_6666); // R15 unchanged
        ctx.write_u64(CTX_OFF_RIP, image_base + 0x1040);
        ctx.write_u128(CTX_OFF_XMM0, 0xAAAA_BBBB_CCCC_DDDD_1111_2222_3333_4444); // XMM0 sentinel
        ctx.write_u128(CTX_OFF_XMM0 + 6 * 16, 0x1234); // XMM6 overwritten during unwind

        let mut handler_data_buf = [0u8; 8];
        let mut establisher_frame_buf = [0u8; 8];
        let mut lookup_base_buf = [0u8; 8];
        let ctx_addr = ctx.addr();
        let hdata_out_addr = handler_data_buf.as_mut_ptr() as usize as u64;
        let est_out_addr = establisher_frame_buf.as_mut_ptr() as usize as u64;
        let lookup_base_addr = lookup_base_buf.as_mut_ptr() as usize as u64;

        let mut mem = HostCheckedMemory::new();
        mem.add_readable_slice(&image);
        mem.add_readable_slice(&stack);
        mem.add_writable_slice(&mut ctx.0);
        mem.add_writable_slice(&mut handler_data_buf);
        mem.add_writable_slice(&mut establisher_frame_buf);
        mem.add_writable_slice(&mut lookup_base_buf);

        disp.register_image_pdata(
            image_base,
            image.len() as u64,
            &[RuntimeFunction {
                begin_rva: 0x1000,
                end_rva: 0x1100,
                unwind_info_rva: uw_off as u32,
            }],
        );
        let pinned_rf_ptr =
            disp.rtl_lookup_function_entry(&mem, image_base + 0x1040, lookup_base_addr);
        assert!(!pinned_rf_ptr.is_null());
        assert_eq!(mem.read_u64(lookup_base_addr), Some(image_base));

        // Unwind with UNW_FLAG_EHANDLER using pinned RuntimeFunctionEntry returned by lookup.
        let handler_va = disp.rtl_virtual_unwind(
            &mem,
            u32::from(UNW_FLAG_EHANDLER),
            image_base,
            image_base + 0x1040,
            pinned_rf_ptr as usize as u64,
            ctx_addr,
            hdata_out_addr,
            est_out_addr,
        );
        assert_eq!(handler_va, image_base + 0x2400);
        assert_eq!(mem.read_u64(est_out_addr), Some(rsp_in));
        assert_eq!(
            mem.read_u64(hdata_out_addr),
            Some(image_base + u64::from(expected_hdata_rva))
        );
        assert_eq!(
            mem.read_u64(ctx_addr + CTX_OFF_RIP as u64),
            Some(caller_rip)
        );
        assert_eq!(
            mem.read_u64(ctx_addr + CTX_GP_OFFSETS[4] as u64),
            Some(rsp_in + 0x48)
        );
        assert_eq!(
            mem.read_u64(ctx_addr + CTX_GP_OFFSETS[3] as u64),
            Some(saved_rbx)
        );
        assert_eq!(
            mem.read_u64(ctx_addr + CTX_GP_OFFSETS[12] as u64),
            Some(saved_r12)
        );
        assert_eq!(
            mem.read_u64(ctx_addr + CTX_GP_OFFSETS[15] as u64),
            Some(0x9999_8888_7777_6666)
        );
        assert_eq!(
            mem.read_u128(ctx_addr + (CTX_OFF_XMM0 + 6 * 16) as u64),
            Some(saved_xmm6)
        );
        let mut eflags_buf = [0u8; 4];
        assert!(mem.read_bytes(ctx_addr + CTX_OFF_EFLAGS as u64, &mut eflags_buf));
        assert_eq!(u32::from_le_bytes(eflags_buf), 0x0246);
        let mut flags_buf = [0u8; 8];
        assert!(mem.read_bytes(ctx_addr + 0x30, &mut flags_buf));
        assert_eq!(
            u32::from_le_bytes(flags_buf[0..4].try_into().unwrap()),
            0x0010_000B
        );
        assert_eq!(
            u32::from_le_bytes(flags_buf[4..8].try_into().unwrap()),
            0x1F80
        );
        assert_eq!(
            mem.read_u128(ctx_addr + CTX_OFF_XMM0 as u64),
            Some(0xAAAA_BBBB_CCCC_DDDD_1111_2222_3333_4444)
        );

        // Calling again with guest-mapped RUNTIME_FUNCTION and UNW_FLAG_NHANDLER returns 0
        // and zeroes handler_data while still unwinding CONTEXT and writing establisher_frame.
        assert!(mem.write_u64(ctx_addr + CTX_GP_OFFSETS[4] as u64, rsp_in));
        assert!(mem.write_u64(ctx_addr + CTX_OFF_RIP as u64, image_base + 0x1040));
        assert!(mem.write_u64(hdata_out_addr, 0xDEAD_BEEF));
        assert!(mem.write_u64(est_out_addr, 0));
        let handler_none = disp.rtl_virtual_unwind(
            &mem,
            u32::from(UNW_FLAG_NHANDLER),
            image_base,
            image_base + 0x1040,
            image_base + rf_rva as u64,
            ctx_addr,
            hdata_out_addr,
            est_out_addr,
        );
        assert_eq!(handler_none, 0);
        assert_eq!(mem.read_u64(hdata_out_addr), Some(0));
        assert_eq!(mem.read_u64(est_out_addr), Some(rsp_in));
        assert_eq!(
            mem.read_u64(ctx_addr + CTX_OFF_RIP as u64),
            Some(caller_rip)
        );

        // Mismatched UNW_FLAG_UHANDLER on an EHANDLER-only frame returns 0 without handler_data.
        assert!(mem.write_u64(ctx_addr + CTX_GP_OFFSETS[4] as u64, rsp_in));
        assert!(mem.write_u64(ctx_addr + CTX_OFF_RIP as u64, image_base + 0x1040));
        assert!(mem.write_u64(hdata_out_addr, 0xDEAD_BEEF));
        let handler_u = disp.rtl_virtual_unwind(
            &mem,
            u32::from(UNW_FLAG_UHANDLER),
            image_base,
            image_base + 0x1040,
            pinned_rf_ptr as usize as u64,
            ctx_addr,
            hdata_out_addr,
            est_out_addr,
        );
        assert_eq!(handler_u, 0);
        assert_eq!(mem.read_u64(hdata_out_addr), Some(0));
    }

    #[test]
    fn null_invalid_and_out_of_range_pointers_are_safe() {
        let disp = SehDispatcher::new();
        let base = 0x0000_0001_4000_0000u64;
        let ro_buf = [0u8; WIN64_CONTEXT_SIZE];
        let mut small_rw_backing = [0u8; 1024];
        let mut valid_ctx = AlignedWin64Context::new_zeroed();
        valid_ctx.write_u64(CTX_OFF_RIP, base + 0x1010);
        valid_ctx.write_u64(CTX_GP_OFFSETS[4], 0x0000_0200_0000_1000);

        let mut valid_rf_backing = [0u8; 64];
        valid_rf_backing[0..4].copy_from_slice(&0x1000u32.to_le_bytes());
        valid_rf_backing[4..8].copy_from_slice(&0x1050u32.to_le_bytes());
        valid_rf_backing[8..12].copy_from_slice(&0x2000u32.to_le_bytes());

        let mut mem = HostCheckedMemory::new();
        mem.add_readable_slice(&ro_buf);
        mem.add_readable_slice(&valid_rf_backing[..RUNTIME_FUNCTION_SIZE]);
        mem.add_writable_slice(&mut small_rw_backing[..512]);
        mem.add_writable_slice(&mut valid_ctx.0);

        let ro_addr = ro_buf.as_ptr() as usize as u64;
        let small_rw_addr = small_rw_backing.as_ptr() as usize as u64;
        let valid_rf_addr = valid_rf_backing.as_ptr() as usize as u64;
        let valid_ctx_addr = valid_ctx.addr();

        // 1. RtlAddFunctionTable / RtlDeleteFunctionTable bounds & null checks.
        assert!(!disp.rtl_add_function_table(&mem, 0, 1, base));
        assert!(!disp.rtl_add_function_table(&mem, 0x10, 1, base));
        assert!(!disp.rtl_add_function_table(&mem, 0x0000_7FFF_DEAD_BEEF, 1, base));
        assert!(!disp.rtl_add_function_table(&mem, u64::MAX - 4, 1, base));
        assert!(!disp.rtl_add_function_table(&mem, valid_rf_addr, u32::MAX, base));
        assert!(!disp.rtl_add_function_table(&mem, valid_rf_addr, 2, base)); // 24 > 12 bytes
        assert!(!disp.rtl_delete_function_table(0));
        assert!(!disp.rtl_delete_function_table(0x1234_5678));

        // 2. RtlLookupFunctionEntry with null / RO / out-of-range image_base_out.
        disp.register_image_pdata(
            base,
            0x8000,
            &[RuntimeFunction {
                begin_rva: 0x1000,
                end_rva: 0x1050,
                unwind_info_rva: 0x2000,
            }],
        );
        assert!(disp
            .rtl_lookup_function_entry(&mem, 0, small_rw_addr)
            .is_null());
        // Null image_base_out is safe and returns entry.
        assert!(!disp
            .rtl_lookup_function_entry(&mem, base + 0x1010, 0)
            .is_null());
        // Low / unmapped / RO / partial-end image_base_out must fail safely without writing.
        assert!(disp
            .rtl_lookup_function_entry(&mem, base + 0x1010, 0x10)
            .is_null());
        assert!(disp
            .rtl_lookup_function_entry(&mem, base + 0x1010, ro_addr)
            .is_null());
        assert_eq!(ro_buf[0..8], [0u8; 8]);
        assert!(disp
            .rtl_lookup_function_entry(&mem, base + 0x1010, small_rw_addr + 508)
            .is_null());

        // 3. RtlVirtualUnwind null, invalid, read-only, truncated, and wraparound pointers.
        assert_eq!(
            disp.rtl_virtual_unwind(&mem, 1, base, base + 0x1010, 0, valid_ctx_addr, 0, 0),
            0
        );
        assert_eq!(
            disp.rtl_virtual_unwind(&mem, 1, base, base + 0x1010, valid_rf_addr, 0, 0, 0),
            0
        );
        assert_eq!(
            disp.rtl_virtual_unwind(&mem, 1, base, base + 0x1010, 0x10, valid_ctx_addr, 0, 0),
            0
        );
        assert_eq!(
            disp.rtl_virtual_unwind(
                &mem,
                1,
                base,
                base + 0x1010,
                valid_rf_addr,
                ro_addr, // read-only CONTEXT rejected
                0,
                0
            ),
            0
        );
        assert_eq!(
            disp.rtl_virtual_unwind(
                &mem,
                1,
                base,
                base + 0x1010,
                valid_rf_addr,
                small_rw_addr, // 512 < 1232 bytes rejected
                0,
                0
            ),
            0
        );
        assert_eq!(
            disp.rtl_virtual_unwind(
                &mem,
                1,
                base,
                base + 0x1010,
                valid_rf_addr,
                valid_ctx_addr,
                0x10, // invalid non-null handler_data
                0
            ),
            0
        );
        assert_eq!(
            disp.rtl_virtual_unwind(
                &mem,
                1,
                base,
                base + 0x1010,
                valid_rf_addr,
                valid_ctx_addr,
                0,
                ro_addr // read-only establisher_frame
            ),
            0
        );
        // Unmapped image_base / RSP stack target returns 0 without panicking or corrupting CONTEXT.
        assert_eq!(
            disp.rtl_virtual_unwind(
                &mem,
                1,
                base,
                base + 0x1010,
                valid_rf_addr,
                valid_ctx_addr,
                small_rw_addr,
                small_rw_addr + 8
            ),
            0
        );
        assert_eq!(
            mem.read_u64(valid_ctx_addr + CTX_OFF_RIP as u64),
            Some(base + 0x1010)
        );
        assert_eq!(
            mem.read_u64(valid_ctx_addr + CTX_GP_OFFSETS[4] as u64),
            Some(0x0000_0200_0000_1000)
        );
    }

    #[test]
    fn safe_guest_memory_supports_add_lookup_and_delete() {
        let mut raw_map = GuestMemoryMap::new();
        let dyn_table_addr = 0x0000_0200_0000_1000u64;
        let image_base = 0x0000_0200_0010_0000u64;
        let out_base_addr = 0x0000_0200_0000_2000u64;
        raw_map.map_region(0x0000_0200_0000_0000, 0x4000);
        raw_map.write_u32(dyn_table_addr, 0x100);
        raw_map.write_u32(dyn_table_addr + 4, 0x200);
        raw_map.write_u32(dyn_table_addr + 8, 0x300);

        let mem = SafeGuestMemory::new(raw_map);
        let disp = SehDispatcher::new();
        assert!(disp.rtl_add_function_table(&mem, dyn_table_addr, 1, image_base));
        assert!(!disp
            .rtl_lookup_function_entry(&mem, image_base + 0x140, out_base_addr)
            .is_null());
        assert_eq!(mem.read_u64(out_base_addr), Some(image_base));
        assert!(disp.rtl_delete_function_table(dyn_table_addr));
        assert!(disp
            .rtl_lookup_function_entry(&mem, image_base + 0x140, out_base_addr)
            .is_null());
    }

    #[test]
    fn win64_context_roundtrip_and_proc_maps_parser_preserve_bounds() {
        let mut raw = [0u8; WIN64_CONTEXT_SIZE];
        let mut unwind = UnwindContext {
            eflags: 0x0293,
            rip: 0x0000_7FF6_1234_5678,
            ..Default::default()
        };
        for reg in 0..16u8 {
            unwind
                .set_gp(reg, 0x1000_0000_0000_0000 + u64::from(reg) * 0x1111)
                .unwrap();
        }
        for reg in 6..=15u8 {
            unwind
                .set_xmm(
                    reg,
                    0xABCD_0000_0000_0000_0000_0000_0000_0000 + u128::from(reg),
                )
                .unwrap();
        }
        write_unwind_to_context_bytes(&unwind, &mut raw);
        let decoded = context_bytes_to_unwind(&raw);
        assert_eq!(decoded, unwind);

        let fake_maps = "\
00000000-00010000 ---p 00000000 00:00 0\n\
00400000-00405000 r-xp 00000000 00:00 0\n\
00405000-00407000 rw-p 00000000 00:00 0\n\
7ffd12340000-7ffd12350000 rw-p 00000000 00:00 0          [stack]\n\
7ffd12350000-7ffd12352000 r--p 00000000 00:00 0          [vvar]\n\
ffffffffff600000-ffffffffff601000 r-xp 00000000 00:00 0  [vsyscall]\n";
        let parsed = HostCheckedMemory::parse_proc_maps_str(fake_maps);
        assert!(parsed.covers_range(0x0040_0000, 0x5000, false));
        assert!(!parsed.covers_range(0x0040_0000, 0x5000, true));
        assert!(parsed.covers_range(0x0040_4FF0, 0x20, false)); // spans RX->RW
        assert!(!parsed.covers_range(0x0040_4FF0, 0x20, true)); // first half is RX
        assert!(parsed.covers_range(0x0040_5000, 0x2000, true));
        assert!(!parsed.covers_range(0x7ffd_1235_0000, 8, false)); // [vvar] skipped
        assert!(!parsed.covers_range(0xffff_ffff_ff60_0000, 8, false)); // kernel vsyscall skipped

        #[cfg(target_os = "linux")]
        {
            let live = HostCheckedMemory::from_linux_proc_maps();
            let mut local_u64 = 0x1122_3344_5566_7788u64;
            let addr = &raw mut local_u64 as usize as u64;
            assert!(live.can_write(addr, 8));
            assert_eq!(live.read_u64(addr), Some(0x1122_3344_5566_7788));
            assert!(!live.can_write(0x10, 8));
            assert!(live.read_u64(0).is_none());
        }
    }

    #[test]
    fn dispatcher_end_to_end_seh_except_filter_and_finally_unwind() {
        use crate::seh_unwind::UWOP_PUSH_MACHFRAME;

        let disp = SehDispatcher::new();
        let base = 0x0000_0001_4000_0000u64;
        let stack_base = 0x0000_0000_00D0_0000u64;
        let mut raw_mem = GuestMemoryMap::new();
        raw_mem.map_region(base, 0x1_0000);
        raw_mem.map_region(stack_base, 0x6000);

        // Build 3 frames:
        // Frame 0 [0x1000..0x1080): has __finally @ 0x7000
        // Frame 1 [0x2000..0x2080): has __finally @ 0x7100
        // Frame 2 [0x3000..0x3100): has inner __finally @ 0x7200 and outer __except(inline 1) -> JumpTarget 0x30C0
        let build_uw_with_scope = |mem: &mut GuestMemoryMap,
                                   uw_rva: u32,
                                   alloc_info: u8,
                                   flags: u8,
                                   handler_rva: u32,
                                   scope: &CScopeTable| {
            let mut uw = vec![1 | (flags << 3), 4, 1, 0];
            uw.extend_from_slice(&encode_unwind_code(4, UWOP_ALLOC_SMALL, alloc_info));
            uw.extend_from_slice(&[0u8, 0u8]);
            uw.extend_from_slice(&handler_rva.to_le_bytes());
            uw.extend_from_slice(&scope.to_bytes());
            mem.write_bytes(base + u64::from(uw_rva), &uw);
        };

        let scope0 = CScopeTable {
            entries: vec![CScopeEntry {
                begin_address: 0x1000,
                end_address: 0x1080,
                handler_address: 0x7000,
                jump_target: 0,
            }],
        };
        let scope1 = CScopeTable {
            entries: vec![CScopeEntry {
                begin_address: 0x2000,
                end_address: 0x2080,
                handler_address: 0x7100,
                jump_target: 0,
            }],
        };
        let scope2 = CScopeTable {
            entries: vec![
                CScopeEntry {
                    begin_address: 0x3020,
                    end_address: 0x3080,
                    handler_address: 0x7200,
                    jump_target: 0,
                },
                CScopeEntry {
                    begin_address: 0x3010,
                    end_address: 0x30B0,
                    handler_address: 1,
                    jump_target: 0x30C0,
                },
            ],
        };

        build_uw_with_scope(
            &mut raw_mem,
            0x5000,
            1, // 0x10 bytes
            UNW_FLAG_UHANDLER,
            0x8000,
            &scope0,
        );
        build_uw_with_scope(
            &mut raw_mem,
            0x5200,
            3, // 0x20 bytes
            UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER,
            0x8000,
            &scope1,
        );
        build_uw_with_scope(
            &mut raw_mem,
            0x5400,
            5, // 0x30 bytes
            UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER,
            0x8000,
            &scope2,
        );

        let rsp0 = stack_base + 0x1000;
        let rsp1 = rsp0 + 0x18;
        let rsp2 = rsp1 + 0x28;
        raw_mem.write_u64(rsp0 + 0x10, base + 0x2030);
        raw_mem.write_u64(rsp1 + 0x20, base + 0x3040);
        raw_mem.write_u64(rsp2 + 0x30, 0);

        let ctx_addr = stack_base + 0x3000;
        let exc_addr = stack_base + 0x3800;
        let mem = SafeGuestMemory::new(raw_mem);

        disp.register_image_pdata(
            base,
            0x1_0000,
            &[
                RuntimeFunction {
                    begin_rva: 0x1000,
                    end_rva: 0x1080,
                    unwind_info_rva: 0x5000,
                },
                RuntimeFunction {
                    begin_rva: 0x2000,
                    end_rva: 0x2080,
                    unwind_info_rva: 0x5200,
                },
                RuntimeFunction {
                    begin_rva: 0x3000,
                    end_rva: 0x3100,
                    unwind_info_rva: 0x5400,
                },
            ],
        );

        let exc = Win64ExceptionRecord::new(0xC000_0005, 0, base + 0x1020, &[]);
        assert!(exc.write_to_guest(&mem, exc_addr));

        // Capture initial context in Frame 0.
        let snap = CaptureContextSnapshot::from_unwind_context(UnwindContext {
            rip: base + 0x1020,
            rsp: rsp0,
            ..Default::default()
        });
        assert!(disp.rtl_capture_context(&mem, ctx_addr, &snap));

        // Pass 1: find matching __except in Frame 2 by inspecting ScopeTables along the stack.
        let mut search_ctx = snap.unwind;
        let mut target: Option<(u64, u64)> = None;
        for _ in 0..8 {
            let Some((img_base, rf)) = disp.registry().lookup(search_ctx.rip) else {
                break;
            };
            let frame_rip = search_ctx.rip;
            let step = virtual_unwind_step(&mem, img_base, rf, &mut search_ctx).unwrap();
            if let Some(hdata_rva) = step.handler_data_rva {
                let mut dc = Win64DispatcherContext {
                    control_pc: frame_rip,
                    image_base: img_base,
                    handler_data: img_base + u64::from(hdata_rva),
                    ..Default::default()
                };
                if let CSpecificHandlerOutcome::ExecuteHandler { jump_target_va, .. } = disp
                    .c_specific_handler_dispatch(
                        &mem,
                        &exc,
                        step.establisher_frame,
                        &mut dc,
                        |_, _, _, _| ScopeFilterOutcome::ContinueSearch,
                        |_, _, _, _, _| ScopeTerminationOutcome::Completed,
                    )
                {
                    target = Some((step.establisher_frame, jump_target_va));
                    break;
                }
            }
        }
        let (target_frame, target_ip) = target.expect("Frame 2 __except must match");
        assert_eq!(target_frame, rsp2);
        assert_eq!(target_ip, base + 0x30C0);

        // Pass 2: RtlUnwindEx drives __C_specific_handler across Frame 0, Frame 1, and Frame 2!
        let mut finally_log = Vec::new();
        let report = disp.rtl_unwind_ex(
            &mem,
            target_frame,
            target_ip,
            exc_addr,
            u64::from(exc.exception_code),
            ctx_addr,
            0,
            |inv| {
                c_specific_handler_unwind(
                    &mem,
                    inv.exception_record,
                    inv.establisher_frame,
                    inv.dispatcher,
                    |term_va, abnormal, frame, _, _| {
                        finally_log.push((term_va, abnormal, frame));
                        ScopeTerminationOutcome::Completed
                    },
                )
            },
        );

        assert_eq!(report.stop_reason, RtlUnwindExStopReason::TargetReached);
        assert_eq!(report.frames_unwound, 2);
        assert_eq!(report.final_context.rax, 0xC000_0005);
        assert_eq!(report.final_context.rip, base + 0x30C0);
        assert_eq!(report.final_context.rsp, rsp2);
        assert_eq!(
            finally_log,
            vec![
                (base + 0x7000, true, rsp0),
                (base + 0x7100, true, rsp1),
                (base + 0x7200, true, rsp2),
            ]
        );

        // Also verify ZeroRip, LeafFrame, and CycleDetected guards in SehDispatcher::rtl_unwind.
        let mut zero_mem = GuestMemoryMap::new();
        zero_mem.map_region(base, 0x6000);
        zero_mem.map_region(stack_base, 0x2000);
        let uw_leaf = [1 | (UNW_FLAG_NHANDLER << 3), 0, 0, 0];
        zero_mem.write_bytes(base + 0x5000, &uw_leaf);
        // Cycle frame via UWOP_PUSH_MACHFRAME jumping back to itself.
        let mut uw_cycle = vec![1 | (UNW_FLAG_NHANDLER << 3), 0, 1, 0];
        uw_cycle.extend_from_slice(&encode_unwind_code(0, UWOP_PUSH_MACHFRAME, 0));
        zero_mem.write_bytes(base + 0x5100, &uw_cycle);
        zero_mem.write_u64(stack_base + 0x800, 0); // ZeroRip after 1 frame
        zero_mem.write_u64(stack_base + 0x900, base + 0x2010); // Cycle RIP
        zero_mem.write_u64(stack_base + 0x918, stack_base + 0x900); // Cycle RSP

        let zmem = SafeGuestMemory::new(zero_mem);
        let zdisp = SehDispatcher::new();
        zdisp.register_image_pdata(
            base,
            0x6000,
            &[
                RuntimeFunction {
                    begin_rva: 0x1000,
                    end_rva: 0x1040,
                    unwind_info_rva: 0x5000,
                },
                RuntimeFunction {
                    begin_rva: 0x2000,
                    end_rva: 0x2040,
                    unwind_info_rva: 0x5100,
                },
            ],
        );

        let zero_rep = zdisp.rtl_unwind(
            &zmem,
            0,
            0,
            0,
            7,
            &CaptureContextSnapshot::from_unwind_context(UnwindContext {
                rip: base + 0x1010,
                rsp: stack_base + 0x800,
                ..Default::default()
            }),
            |_| ExceptionDisposition::ExceptionContinueSearch,
        );
        assert_eq!(zero_rep.stop_reason, RtlUnwindExStopReason::ZeroRip);
        assert_eq!(zero_rep.frames_unwound, 1);
        assert_eq!(zero_rep.final_context.rax, 7);

        let leaf_rep = zdisp.rtl_unwind(
            &zmem,
            0,
            0,
            0,
            0,
            &CaptureContextSnapshot::from_unwind_context(UnwindContext {
                rip: base + 0x4000, // outside registered .pdata
                rsp: stack_base + 0x800,
                ..Default::default()
            }),
            |_| ExceptionDisposition::ExceptionContinueSearch,
        );
        assert_eq!(leaf_rep.stop_reason, RtlUnwindExStopReason::LeafFrame);

        let cycle_rep = zdisp.rtl_unwind(
            &zmem,
            0,
            0,
            0,
            0,
            &CaptureContextSnapshot::from_unwind_context(UnwindContext {
                rip: base + 0x2010,
                rsp: stack_base + 0x900,
                ..Default::default()
            }),
            |_| ExceptionDisposition::ExceptionContinueSearch,
        );
        assert_eq!(cycle_rep.stop_reason, RtlUnwindExStopReason::CycleDetected);
    }
}
