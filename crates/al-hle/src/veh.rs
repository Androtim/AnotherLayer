//! From-scratch thread-safe Win64 Vectored Exception Handling (`VEH`) chain
//! (`AddVectoredExceptionHandler`, `RemoveVectoredExceptionHandler`, `RaiseException`,
//! and guest `PAGE_GUARD` / `EXCEPTION_ACCESS_VIOLATION` fault dispatch).
//!
//! Pure-Rust (`std` only) and deterministic across Windows and Linux.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/errhandlingapi/nf-errhandlingapi-addvectoredexceptionhandler
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/errhandlingapi/nf-errhandlingapi-removevectoredexceptionhandler
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/errhandlingapi/nf-errhandlingapi-raiseexception

use crate::vmem::{GuestMemoryFault, GuestVmemManager};
use al_core::{AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryValue};
use std::cell::Cell;
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Vectored handler return value: resume execution at (possibly updated) context.
pub const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
/// Vectored handler return value: pass exception to the next handler in the chain.
pub const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
/// SEH disposition constant (`EXCEPTION_EXECUTE_HANDLER`).
pub const EXCEPTION_EXECUTE_HANDLER: i32 = 1;

/// NT exception code: memory access violation (`0xC000_0005`).
pub const EXCEPTION_ACCESS_VIOLATION: u32 = 0xC000_0005;
/// NT exception code: one-shot guard page touch (`0x8000_0001`).
pub const EXCEPTION_GUARD_PAGE: u32 = 0x8000_0001;
/// NT exception code: software breakpoint (`0x8000_0003`).
pub const EXCEPTION_BREAKPOINT: u32 = 0x8000_0003;
/// NT exception code: illegal instruction (`0xC000_001D`).
pub const EXCEPTION_ILLEGAL_INSTRUCTION: u32 = 0xC000_001D;
/// NT exception code: stack overflow (`0xC000_00FD`).
pub const EXCEPTION_STACK_OVERFLOW: u32 = 0xC000_00FD;
/// NT exception code: attempt to continue a non-continuable exception (`0xC000_0025`).
pub const STATUS_NONCONTINUABLE_EXCEPTION: u32 = 0xC000_0025;

/// Exception flag prohibiting `EXCEPTION_CONTINUE_EXECUTION`.
pub const EXCEPTION_NONCONTINUABLE: u32 = 0x0000_0001;
/// Maximum number of parameters stored in a Win32 `EXCEPTION_RECORD`.
pub const EXCEPTION_MAXIMUM_PARAMETERS: usize = 15;
/// Hard per-thread nested exception recursion cap preventing infinite handler loops.
pub const MAX_NESTED_EXCEPTION_DEPTH: usize = 16;

/// Opaque handle returned by [`VehManager::add_vectored_exception_handler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VehHandle(pub u64);

/// Guest Win64 `EXCEPTION_RECORD` equivalent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuestExceptionRecord {
    pub exception_code: u32,
    pub exception_flags: u32,
    pub exception_address: u64,
    pub exception_information: Vec<u64>,
}

impl GuestExceptionRecord {
    /// Creates a new exception record, clamping parameters to [`EXCEPTION_MAXIMUM_PARAMETERS`].
    #[must_use]
    pub fn new(code: u32, flags: u32, address: u64, info: &[u64]) -> Self {
        let clamped_len = info.len().min(EXCEPTION_MAXIMUM_PARAMETERS);
        Self {
            exception_code: code,
            exception_flags: flags,
            exception_address: address,
            exception_information: info[..clamped_len].to_vec(),
        }
    }

    /// Creates an `EXCEPTION_RECORD` from a guest memory fault.
    #[must_use]
    pub fn from_vmem_fault(fault: GuestMemoryFault, rip: u64) -> Self {
        Self::new(
            fault.exception_code(),
            0,
            rip,
            &[fault.access_kind(), fault.fault_va()],
        )
    }
}

/// Guest Win64 register context passed to VEH callbacks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GuestContextRecord {
    pub rip: u64,
    pub rsp: u64,
    pub rflags: u64,
    pub rax: u64,
    pub rbx: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub rbp: u64,
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
}

/// Mutable view of exception record and register context passed to each handler.
pub struct GuestExceptionPointers<'a> {
    pub record: &'a mut GuestExceptionRecord,
    pub context: &'a mut GuestContextRecord,
}

/// Callback type stored in the guest VEH chain.
pub type VehCallback = Arc<dyn Fn(&mut GuestExceptionPointers<'_>) -> i32 + Send + Sync>;

/// Outcome of dispatching an exception through the VEH chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VehDispatchResult {
    /// A handler returned `EXCEPTION_CONTINUE_EXECUTION` (`-1`).
    ContinueExecution {
        handler_index: usize,
        handlers_invoked: usize,
    },
    /// Every handler returned `EXCEPTION_CONTINUE_SEARCH` (`0`) or chain was empty.
    ContinueSearch { handlers_invoked: usize },
    /// Handler returned `EXCEPTION_CONTINUE_EXECUTION` on an `EXCEPTION_NONCONTINUABLE` record.
    NoncontinuableViolation { handler_index: usize },
    /// Per-thread nested recursion guard (`MAX_NESTED_EXCEPTION_DEPTH`) tripped cleanly.
    NestedRecursionGuarded { depth: usize },
}

#[derive(Clone)]
struct VehEntry {
    handle: VehHandle,
    callback: VehCallback,
}

/// Thread-safe ordered guest Vectored Exception Handler chain.
pub struct VehManager {
    next_id: Arc<AtomicU64>,
    chain: Mutex<VecDeque<VehEntry>>,
    dispatched_count: AtomicU64,
    continued_count: AtomicU64,
    recursion_guarded_count: AtomicU64,
    guard_faults_recovered: AtomicU64,
}

thread_local! {
    static VEH_NEST_DEPTH: Cell<usize> = const { Cell::new(0) };
}

struct NestDepthGuard;

impl NestDepthGuard {
    fn enter() -> Result<Self, usize> {
        let next = VEH_NEST_DEPTH.with(|c| {
            let cur = c.get();
            if cur >= MAX_NESTED_EXCEPTION_DEPTH {
                Err(cur)
            } else {
                c.set(cur + 1);
                Ok(cur + 1)
            }
        })?;
        let _ = next;
        Ok(Self)
    }
}

impl Drop for NestDepthGuard {
    fn drop(&mut self) {
        VEH_NEST_DEPTH.with(|c| {
            let cur = c.get();
            c.set(cur.saturating_sub(1));
        });
    }
}

impl VehManager {
    /// Creates an empty thread-safe VEH manager sharing the runtime handle generator.
    #[must_use]
    pub fn new(next_id: Arc<AtomicU64>) -> Self {
        Self {
            next_id,
            chain: Mutex::new(VecDeque::new()),
            dispatched_count: AtomicU64::new(0),
            continued_count: AtomicU64::new(0),
            recursion_guarded_count: AtomicU64::new(0),
            guard_faults_recovered: AtomicU64::new(0),
        }
    }

    /// Win32 `AddVectoredExceptionHandler(First, Handler)`:
    /// if `first != 0`, prepends to the front of the chain; if `first == 0`, appends to the back.
    pub fn add_vectored_exception_handler(&self, first: u32, handler: VehCallback) -> VehHandle {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let handle = VehHandle(0xE000_0000 | id);
        let entry = VehEntry {
            handle,
            callback: handler,
        };
        let mut guard = self
            .chain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if first != 0 {
            guard.push_front(entry);
        } else {
            guard.push_back(entry);
        }
        handle
    }

    /// Win32 `RemoveVectoredExceptionHandler(Handle)`:
    /// returns `1` (`TRUE`) if removed, or `0` (`FALSE`) if not found.
    pub fn remove_vectored_exception_handler(&self, handle: VehHandle) -> u32 {
        let mut guard = self
            .chain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(pos) = guard.iter().position(|e| e.handle == handle) {
            guard.remove(pos);
            1
        } else {
            0
        }
    }

    /// Number of currently registered VEH handlers.
    #[must_use]
    pub fn handler_count(&self) -> usize {
        self.chain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Snapshot metrics (`(dispatched, continued, recursion_guarded, guard_faults_recovered)`).
    #[must_use]
    pub fn stats(&self) -> (u64, u64, u64, u64) {
        (
            self.dispatched_count.load(Ordering::Relaxed),
            self.continued_count.load(Ordering::Relaxed),
            self.recursion_guarded_count.load(Ordering::Relaxed),
            self.guard_faults_recovered.load(Ordering::Relaxed),
        )
    }

    /// Dispatches an exception record across a lock-free snapshot of the VEH chain,
    /// enforcing [`MAX_NESTED_EXCEPTION_DEPTH`] and `EXCEPTION_NONCONTINUABLE`.
    pub fn dispatch_exception(
        &self,
        record: &mut GuestExceptionRecord,
        context: &mut GuestContextRecord,
        recorder: Option<&FlightRecorder>,
    ) -> VehDispatchResult {
        let Ok(_depth_guard) = NestDepthGuard::enter() else {
            self.recursion_guarded_count.fetch_add(1, Ordering::Relaxed);
            if let Some(rec) = recorder {
                let mut fields = BTreeMap::new();
                fields.insert(
                    "exception_code".to_owned(),
                    TelemetryValue::U64(u64::from(record.exception_code)),
                );
                fields.insert(
                    "max_depth".to_owned(),
                    TelemetryValue::U64(MAX_NESTED_EXCEPTION_DEPTH as u64),
                );
                rec.emit_event(
                    SubsystemDomain::Hle,
                    "hle.veh_recursion_guard",
                    None,
                    format!(
                        "VEH nested exception recursion guard tripped at depth {} (code=0x{:08x})",
                        MAX_NESTED_EXCEPTION_DEPTH, record.exception_code
                    ),
                    fields,
                );
            }
            return VehDispatchResult::NestedRecursionGuarded {
                depth: MAX_NESTED_EXCEPTION_DEPTH,
            };
        };

        self.dispatched_count.fetch_add(1, Ordering::Relaxed);
        // Snapshot Arc callbacks before invoking so handlers may mutate the VEH chain
        // or trigger nested exceptions without deadlocking.
        let snapshot: Vec<VehCallback> = {
            let guard = self
                .chain
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.iter().map(|e| Arc::clone(&e.callback)).collect()
        };

        let mut invoked = 0usize;
        for (idx, cb) in snapshot.iter().enumerate() {
            invoked += 1;
            let mut ptrs = GuestExceptionPointers { record, context };
            let disposition = cb(&mut ptrs);
            if disposition == EXCEPTION_CONTINUE_EXECUTION {
                if (ptrs.record.exception_flags & EXCEPTION_NONCONTINUABLE) != 0 {
                    return VehDispatchResult::NoncontinuableViolation { handler_index: idx };
                }
                self.continued_count.fetch_add(1, Ordering::Relaxed);
                return VehDispatchResult::ContinueExecution {
                    handler_index: idx,
                    handlers_invoked: invoked,
                };
            }
        }

        VehDispatchResult::ContinueSearch {
            handlers_invoked: invoked,
        }
    }

    /// Win32 `RaiseException(dwExceptionCode, dwExceptionFlags, nNumberOfArguments, lpArguments)`.
    pub fn raise_exception(
        &self,
        code: u32,
        flags: u32,
        args: &[u64],
        context: &mut GuestContextRecord,
        recorder: Option<&FlightRecorder>,
    ) -> Result<VehDispatchResult, AlError> {
        let mut record = GuestExceptionRecord::new(code, flags, context.rip, args);
        let res = self.dispatch_exception(&mut record, context, recorder);
        match res {
            VehDispatchResult::NoncontinuableViolation { .. } => Err(AlError::new(
                ErrorKind::PolicyViolation,
                "hle::veh",
                format!(
                    "STATUS_NONCONTINUABLE_EXCEPTION (0x{STATUS_NONCONTINUABLE_EXCEPTION:08x}) on code 0x{code:08x}"
                ),
            )),
            other => Ok(other),
        }
    }

    /// Attempts a guest memory write through [`GuestVmemManager`], dispatching any
    /// `PAGE_GUARD` (`0x8000_0001`) or `EXCEPTION_ACCESS_VIOLATION` (`0xC000_0005`)
    /// through the VEH chain and retrying when a handler returns `EXCEPTION_CONTINUE_EXECUTION`.
    /// Returns the number of fault recoveries performed.
    pub fn dispatch_vmem_write_with_veh(
        &self,
        vmem: &GuestVmemManager,
        addr: u64,
        data: &[u8],
        context: &mut GuestContextRecord,
        recorder: Option<&FlightRecorder>,
    ) -> Result<u32, AlError> {
        const MAX_RETRY_FAULTS: u32 = 8;
        let mut recovered = 0u32;
        loop {
            match vmem.write_guest_bytes_fault_aware(addr, data) {
                Ok(()) => return Ok(recovered),
                Err(fault) => {
                    if recovered >= MAX_RETRY_FAULTS {
                        return Err(fault.into_error());
                    }
                    let mut record = GuestExceptionRecord::from_vmem_fault(fault, context.rip);
                    match self.dispatch_exception(&mut record, context, recorder) {
                        VehDispatchResult::ContinueExecution { .. } => {
                            recovered += 1;
                            if matches!(fault, GuestMemoryFault::GuardPage { .. }) {
                                self.guard_faults_recovered.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        _ => return Err(fault.into_error()),
                    }
                }
            }
        }
    }

    /// Attempts a guest memory read through [`GuestVmemManager`], dispatching any
    /// `PAGE_GUARD` or `EXCEPTION_ACCESS_VIOLATION` through the VEH chain and retrying
    /// when a handler returns `EXCEPTION_CONTINUE_EXECUTION`.
    pub fn dispatch_vmem_read_with_veh(
        &self,
        vmem: &GuestVmemManager,
        addr: u64,
        len: usize,
        context: &mut GuestContextRecord,
        recorder: Option<&FlightRecorder>,
    ) -> Result<(Vec<u8>, u32), AlError> {
        const MAX_RETRY_FAULTS: u32 = 8;
        let mut recovered = 0u32;
        loop {
            match vmem.read_guest_bytes_fault_aware(addr, len) {
                Ok(bytes) => return Ok((bytes, recovered)),
                Err(fault) => {
                    if recovered >= MAX_RETRY_FAULTS {
                        return Err(fault.into_error());
                    }
                    let mut record = GuestExceptionRecord::from_vmem_fault(fault, context.rip);
                    match self.dispatch_exception(&mut record, context, recorder) {
                        VehDispatchResult::ContinueExecution { .. } => {
                            recovered += 1;
                            if matches!(fault, GuestMemoryFault::GuardPage { .. }) {
                                self.guard_faults_recovered.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        _ => return Err(fault.into_error()),
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vmem::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_GUARD, PAGE_NOACCESS, PAGE_READWRITE,
    };
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
    use std::sync::atomic::AtomicUsize;
    use std::thread;

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "hle-veh-unit",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    #[test]
    fn veh_first_and_last_ordering_plus_remove_semantics() {
        let next_id = Arc::new(AtomicU64::new(1));
        let veh = VehManager::new(next_id);
        let log = Arc::new(Mutex::new(Vec::<u32>::new()));

        let l1 = Arc::clone(&log);
        let h_last1 = veh.add_vectored_exception_handler(
            0,
            Arc::new(move |_| {
                l1.lock().unwrap().push(10);
                EXCEPTION_CONTINUE_SEARCH
            }),
        );
        let l2 = Arc::clone(&log);
        let h_first = veh.add_vectored_exception_handler(
            1,
            Arc::new(move |_| {
                l2.lock().unwrap().push(1);
                EXCEPTION_CONTINUE_SEARCH
            }),
        );
        let l3 = Arc::clone(&log);
        let h_last2 = veh.add_vectored_exception_handler(
            0,
            Arc::new(move |ptrs| {
                l3.lock().unwrap().push(20);
                ptrs.context.rax = 0xCAFE_BABE;
                EXCEPTION_CONTINUE_EXECUTION
            }),
        );
        let l4 = Arc::clone(&log);
        let _h_never = veh.add_vectored_exception_handler(
            0,
            Arc::new(move |_| {
                l4.lock().unwrap().push(99);
                EXCEPTION_CONTINUE_SEARCH
            }),
        );

        let mut ctx = GuestContextRecord {
            rip: 0x0001_4000_1000,
            ..GuestContextRecord::default()
        };
        let res = veh
            .raise_exception(EXCEPTION_BREAKPOINT, 0, &[0x11, 0x22], &mut ctx, None)
            .expect("breakpoint handled");
        assert_eq!(
            res,
            VehDispatchResult::ContinueExecution {
                handler_index: 2,
                handlers_invoked: 3
            }
        );
        assert_eq!(ctx.rax, 0xCAFE_BABE);
        assert_eq!(*log.lock().unwrap(), vec![1, 10, 20]);

        assert_eq!(veh.remove_vectored_exception_handler(h_first), 1);
        assert_eq!(veh.remove_vectored_exception_handler(h_first), 0);
        assert_eq!(veh.remove_vectored_exception_handler(h_last1), 1);
        assert_eq!(veh.remove_vectored_exception_handler(h_last2), 1);

        log.lock().unwrap().clear();
        let res2 = veh
            .raise_exception(EXCEPTION_BREAKPOINT, 0, &[], &mut ctx, None)
            .expect("falls through remaining handler");
        assert_eq!(
            res2,
            VehDispatchResult::ContinueSearch {
                handlers_invoked: 1
            }
        );
        assert_eq!(*log.lock().unwrap(), vec![99]);
    }

    #[test]
    fn veh_nested_recursion_guard_prevents_overflow() {
        let next_id = Arc::new(AtomicU64::new(1));
        let veh = Arc::new(VehManager::new(next_id));
        let rec = test_recorder();
        let calls = Arc::new(AtomicUsize::new(0));

        let veh_ref = Arc::clone(&veh);
        let calls_ref = Arc::clone(&calls);
        let rec_ref = rec.clone();
        veh.add_vectored_exception_handler(
            1,
            Arc::new(move |ptrs| {
                calls_ref.fetch_add(1, Ordering::Relaxed);
                let inner = veh_ref
                    .raise_exception(
                        EXCEPTION_ILLEGAL_INSTRUCTION,
                        0,
                        &[],
                        ptrs.context,
                        Some(&rec_ref),
                    )
                    .expect("nested exception guarded");
                if matches!(
                    inner,
                    VehDispatchResult::NestedRecursionGuarded { .. }
                        | VehDispatchResult::ContinueExecution { .. }
                ) {
                    EXCEPTION_CONTINUE_EXECUTION
                } else {
                    EXCEPTION_CONTINUE_SEARCH
                }
            }),
        );

        let mut ctx = GuestContextRecord::default();
        let res = veh
            .raise_exception(EXCEPTION_ILLEGAL_INSTRUCTION, 0, &[], &mut ctx, Some(&rec))
            .expect("outer finishes cleanly");
        assert!(matches!(res, VehDispatchResult::ContinueExecution { .. }));
        assert_eq!(calls.load(Ordering::Relaxed), MAX_NESTED_EXCEPTION_DEPTH);
        let (_, _, guarded, _) = veh.stats();
        assert_eq!(guarded, 1);
    }

    #[test]
    fn veh_noncontinuable_exception_is_rejected() {
        let veh = VehManager::new(Arc::new(AtomicU64::new(1)));
        veh.add_vectored_exception_handler(1, Arc::new(|_| EXCEPTION_CONTINUE_EXECUTION));
        let mut ctx = GuestContextRecord::default();
        let err = veh
            .raise_exception(0xE000_0001, EXCEPTION_NONCONTINUABLE, &[], &mut ctx, None)
            .expect_err("noncontinuable must fail");
        assert_eq!(err.kind(), ErrorKind::PolicyViolation);
    }

    #[test]
    fn veh_guard_page_and_noaccess_fault_recovery_deterministic() {
        let next_id = Arc::new(AtomicU64::new(1));
        let veh = Arc::new(VehManager::new(next_id));
        let vmem = Arc::new(GuestVmemManager::new());
        let rec = test_recorder();

        // 1. Allocate 2 pages: page 0 = PAGE_READWRITE | PAGE_GUARD, page 1 = PAGE_NOACCESS
        let base = vmem
            .virtual_alloc(
                None,
                8192,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE | PAGE_GUARD,
            )
            .expect("alloc guard region");
        vmem.virtual_protect(base + 4096, 4096, PAGE_NOACCESS)
            .expect("protect page 1 noaccess");

        let guard_hits = Arc::new(AtomicUsize::new(0));
        let av_hits = Arc::new(AtomicUsize::new(0));

        let g_hits = Arc::clone(&guard_hits);
        let a_hits = Arc::clone(&av_hits);
        let vmem_ref = Arc::clone(&vmem);
        veh.add_vectored_exception_handler(
            1,
            Arc::new(move |ptrs| match ptrs.record.exception_code {
                EXCEPTION_GUARD_PAGE => {
                    g_hits.fetch_add(1, Ordering::Relaxed);
                    // One-shot guard bit was already cleared by GuestVmemManager; resume!
                    ptrs.context.rax += 1;
                    EXCEPTION_CONTINUE_EXECUTION
                }
                EXCEPTION_ACCESS_VIOLATION => {
                    a_hits.fetch_add(1, Ordering::Relaxed);
                    let fault_va = ptrs
                        .record
                        .exception_information
                        .get(1)
                        .copied()
                        .unwrap_or(0);
                    let page_va = fault_va & !4095;
                    if vmem_ref
                        .virtual_protect(page_va, 4096, PAGE_READWRITE)
                        .is_ok()
                    {
                        EXCEPTION_CONTINUE_EXECUTION
                    } else {
                        EXCEPTION_CONTINUE_SEARCH
                    }
                }
                _ => EXCEPTION_CONTINUE_SEARCH,
            }),
        );

        let mut ctx = GuestContextRecord {
            rip: 0x0001_4000_5500,
            ..GuestContextRecord::default()
        };

        // Write to PAGE_GUARD page -> triggers EXCEPTION_GUARD_PAGE once, recovers, succeeds
        let payload0 = b"GUARD_PAGE_OK_1234";
        let rec0 = veh
            .dispatch_vmem_write_with_veh(&vmem, base + 64, payload0, &mut ctx, Some(&rec))
            .expect("guard page write recovers");
        assert_eq!(rec0, 1);
        assert_eq!(guard_hits.load(Ordering::Relaxed), 1);
        assert_eq!(ctx.rax, 1);

        // One-shot PAGE_GUARD should now be cleared (VirtualQuery shows PAGE_READWRITE)
        let mbi = vmem.virtual_query(base).expect("query page 0");
        assert_eq!(mbi.protect, PAGE_READWRITE);

        // Subsequent read on page 0 causes 0 faults
        let (read0, rec_r0) = veh
            .dispatch_vmem_read_with_veh(&vmem, base + 64, payload0.len(), &mut ctx, Some(&rec))
            .expect("read after guard clear");
        assert_eq!(rec_r0, 0);
        assert_eq!(read0, payload0);

        // Write to PAGE_NOACCESS page 1 -> triggers EXCEPTION_ACCESS_VIOLATION, handler upgrades to RW, succeeds
        let payload1 = b"LAZY_COMMIT_RECOVERED";
        let rec1 = veh
            .dispatch_vmem_write_with_veh(&vmem, base + 4096 + 128, payload1, &mut ctx, Some(&rec))
            .expect("noaccess write recovers via VirtualProtect");
        assert_eq!(rec1, 1);
        assert_eq!(av_hits.load(Ordering::Relaxed), 1);

        let (read1, _) = veh
            .dispatch_vmem_read_with_veh(
                &vmem,
                base + 4096 + 128,
                payload1.len(),
                &mut ctx,
                Some(&rec),
            )
            .expect("read page 1");
        assert_eq!(read1, payload1);

        vmem.virtual_free(base, 0, MEM_RELEASE)
            .expect("release test pages");
        let (_, _, _, guard_recovered) = veh.stats();
        assert_eq!(guard_recovered, 1);
    }

    #[test]
    fn veh_multithreaded_concurrent_dispatch_is_race_free() {
        let veh = Arc::new(VehManager::new(Arc::new(AtomicU64::new(1))));
        let vmem = Arc::new(GuestVmemManager::new());
        let handled = Arc::new(AtomicUsize::new(0));
        let h_cnt = Arc::clone(&handled);
        veh.add_vectored_exception_handler(
            0,
            Arc::new(move |ptrs| {
                if ptrs.record.exception_code == EXCEPTION_GUARD_PAGE {
                    h_cnt.fetch_add(1, Ordering::Relaxed);
                    EXCEPTION_CONTINUE_EXECUTION
                } else {
                    EXCEPTION_CONTINUE_SEARCH
                }
            }),
        );

        let mut threads = Vec::new();
        for tid in 0..8u64 {
            let veh_t = Arc::clone(&veh);
            let vmem_t = Arc::clone(&vmem);
            threads.push(thread::spawn(move || {
                for iter in 0..25u64 {
                    let temp = veh_t
                        .add_vectored_exception_handler(1, Arc::new(|_| EXCEPTION_CONTINUE_SEARCH));
                    let page = vmem_t
                        .virtual_alloc(
                            None,
                            4096,
                            MEM_RESERVE | MEM_COMMIT,
                            PAGE_READWRITE | PAGE_GUARD,
                        )
                        .expect("alloc guard page");
                    let mut ctx = GuestContextRecord {
                        rip: 0x0001_4000_0000 + tid * 0x1000 + iter,
                        ..GuestContextRecord::default()
                    };
                    let val = ((tid << 32) | iter).to_le_bytes();
                    let faults = veh_t
                        .dispatch_vmem_write_with_veh(&vmem_t, page, &val, &mut ctx, None)
                        .expect("guard recovery");
                    assert_eq!(faults, 1);
                    let (got, r_faults) = veh_t
                        .dispatch_vmem_read_with_veh(&vmem_t, page, 8, &mut ctx, None)
                        .expect("read back");
                    assert_eq!(r_faults, 0);
                    assert_eq!(got, val);
                    assert_eq!(veh_t.remove_vectored_exception_handler(temp), 1);
                    vmem_t.virtual_free(page, 0, MEM_RELEASE).expect("free");
                }
            }));
        }
        for t in threads {
            t.join().expect("thread completes without panic");
        }
        assert_eq!(handled.load(Ordering::Relaxed), 8 * 25);
        assert_eq!(veh.handler_count(), 1);
    }
}
