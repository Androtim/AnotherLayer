//! PE64 image binder: `.reloc` base relocation, per-thread static TLS setup,
//! eager `.pdata` AMD-ISA patching, `.pdata` SEH unwind registration (`RtlAddFunctionTable`),
//! `W^X` protection locking, and thread-safe live IAT -> `al-hle` trampolines.
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format
// Spec: https://learn.microsoft.com/en-us/cpp/build/x64-calling-convention

use crate::mapper::{ExecutableThunkArena, MappedPe64Image};
use crate::seh::SehUnwindTable;
use al_core::{
    AlError, ErrorKind, FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue,
};
use al_hle::{
    classify_import, HleCallArgs, HleCallValue, HleDispatchTable, HleRuntimeConfig,
    HleRuntimeContext, ImportResolution, SeekOrigin, SimulatedRhiDevice, ThreadingRuntime,
    VfsHandle, VfsRouter, XAsyncStatus, XSystemDeviceType, XTaskQueueHandle, WAIT_FAILED,
};
use al_loader::{
    apply_base_relocations, parse_base_relocations, parse_static_tls,
    rewrite_amd_isa_in_mapped_image, scan_pdata_amd_isa, ImportSymbol, IsaRewritePlan,
    PdataIsaScanReport, Pe64Image, RelocationApplyReport, TlsSlotManager,
};
use std::collections::{BTreeMap, HashMap};
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{self, ThreadId};

/// Configuration for binding and preparing a PE64 image for execution.
#[derive(Debug, Clone)]
pub struct RuntimeBindConfig {
    /// Optional explicit RVA inside `.text` where AMD-ISA lowering stubs are written.
    /// If `None`, the binder automatically locates `0xCC`/`0x00` slack in executable sections.
    pub trampoline_cursor_rva: Option<u32>,
    /// Assigned 0-based static TLS module index.
    pub tls_index: u32,
    /// Configuration for the HLE runtime context.
    pub hle_config: HleRuntimeConfig,
    /// Optional simulated or live RHI device bridged to `DXGI`/`D3D12`/`XMem` shims.
    pub rhi_device: Option<SimulatedRhiDevice>,
}

impl Default for RuntimeBindConfig {
    fn default() -> Self {
        Self {
            trampoline_cursor_rva: None,
            tls_index: 0,
            hle_config: HleRuntimeConfig::default(),
            rhi_device: Some(SimulatedRhiDevice::vulkan_baseline(
                "AnotherLayer Runtime RHI Bridge",
                8 * 1024 * 1024 * 1024,
            )),
        }
    }
}

/// Static TLS setup state extracted and initialized for a mapped PE64 image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundTlsState {
    pub tls_index: u32,
    pub template_bytes: Vec<u8>,
    pub zero_fill_bytes: u32,
    pub thread_slot_bytes: usize,
    pub callback_rvas: Vec<u32>,
    pub callback_vas_rebased: Vec<u64>,
    pub initial_thread_slot: Vec<u8>,
}

/// Thread-safe per-thread static TLS block allocator (`[template_data | zero_fill]`).
/// Each OS worker thread gets an isolated pinned heap buffer so concurrent threads
/// never overwrite each other's static TLS slots.
#[derive(Debug)]
pub struct PerThreadStaticTls {
    template_bytes: Vec<u8>,
    zero_fill_bytes: u32,
    slots: Mutex<HashMap<ThreadId, Pin<Box<[u8]>>>>,
}

impl PerThreadStaticTls {
    #[must_use]
    pub fn new(template_bytes: Vec<u8>, zero_fill_bytes: u32) -> Self {
        Self {
            template_bytes,
            zero_fill_bytes,
            slots: Mutex::new(HashMap::new()),
        }
    }

    fn materialize(&self) -> Pin<Box<[u8]>> {
        let total = self
            .template_bytes
            .len()
            .saturating_add(self.zero_fill_bytes as usize);
        let mut buf = Vec::with_capacity(total);
        buf.extend_from_slice(&self.template_bytes);
        buf.resize(total, 0);
        Pin::new(buf.into_boxed_slice())
    }

    /// Ensures the calling OS thread owns an isolated `[template_data | zero_fill]` block
    /// and returns its stable host virtual address.
    pub fn ensure_current_thread_slot(&self) -> u64 {
        let tid = thread::current().id();
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = guard.entry(tid).or_insert_with(|| self.materialize());
        entry.as_ptr() as usize as u64
    }

    /// Writes a 64-bit value into the calling thread's isolated static TLS block at `offset`.
    pub fn write_current_thread_u64(&self, offset: usize, val: u64) -> Result<(), AlError> {
        let tid = thread::current().id();
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = guard.entry(tid).or_insert_with(|| self.materialize());
        let dst = entry
            .as_mut()
            .get_mut()
            .get_mut(offset..offset + 8)
            .ok_or_else(|| {
                AlError::invalid_input(
                    "runtime::tls",
                    format!("static TLS offset {offset} out of bounds"),
                )
            })?;
        dst.copy_from_slice(&val.to_le_bytes());
        Ok(())
    }

    /// Reads a copy of the calling thread's static TLS block if allocated.
    #[must_use]
    pub fn snapshot_current_thread_slot(&self) -> Option<Vec<u8>> {
        let tid = thread::current().id();
        let guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.get(&tid).map(|b| b.as_ref().to_vec())
    }

    /// Number of distinct OS threads with materialized static TLS blocks.
    #[must_use]
    pub fn slot_count(&self) -> usize {
        self.slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }
}

/// Bound Import Address Table slot metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundIatEntry {
    pub dll_name: String,
    pub symbol_name: String,
    pub iat_slot_rva: u32,
    pub thunk_addr: u64,
    pub resolution: ImportResolution,
}

/// Summary of binding & optional execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeExecutionReport {
    pub actual_base: u64,
    pub preferred_base: u64,
    pub reloc_delta: i64,
    pub wx_finalized: bool,
    pub bound_iat_slots: usize,
    pub tls_callbacks_count: usize,
    pub unwind_entry_count: usize,
    pub amd_isa_rewritten: u64,
    pub native_executed: bool,
    pub entry_return_value: u64,
}

struct RuntimeEnv {
    hle: Arc<Mutex<HleRuntimeContext>>,
    rhi: Arc<Mutex<Option<SimulatedRhiDevice>>>,
    recorder: FlightRecorder,
    static_tls: Option<Arc<PerThreadStaticTls>>,
}

impl RuntimeEnv {
    fn ensure_current_thread_static_tls(&self) -> Option<u64> {
        self.static_tls
            .as_ref()
            .map(|tls| tls.ensure_current_thread_slot())
    }
}

#[cfg_attr(not(all(windows, target_arch = "x86_64")), allow(dead_code))]
struct IatSlotContext {
    dll_name: String,
    symbol_name: String,
    resolution: ImportResolution,
    env: Arc<RuntimeEnv>,
}

/// Complete bound & `W^X`-protected PE64 runtime ready for concurrent multi-threaded
/// native x86-64 execution (Windows) or cross-platform IAT dispatch verification.
pub struct Pe64Runtime {
    pub pe: Pe64Image,
    // Declared BEFORE `mapped` so `RtlDeleteFunctionTable` runs before `VirtualFree` on Drop.
    pub seh_table: SehUnwindTable,
    pub mapped: MappedPe64Image,
    pub reloc_report: RelocationApplyReport,
    pub tls: Option<BoundTlsState>,
    pub pdata_scan: PdataIsaScanReport,
    pub isa_rewrite_plan: IsaRewritePlan,
    pub bound_iat: Vec<BoundIatEntry>,
    _thunk_arena: ExecutableThunkArena,
    _slot_contexts: Box<[IatSlotContext]>,
    env: Arc<RuntimeEnv>,
}

/// Backwards-compatible alias for the bound PE64 runtime state.
pub type BoundPe64Image = Pe64Runtime;

impl Pe64Runtime {
    /// Returns a reference to the attached `FlightRecorder`.
    #[must_use]
    pub fn recorder(&self) -> &FlightRecorder {
        &self.env.recorder
    }

    /// Locks and returns a guard to the stateful `HleRuntimeContext`.
    pub fn hle_context(&self) -> MutexGuard<'_, HleRuntimeContext> {
        self.env
            .hle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Returns a shared handle to `HleRuntimeContext` for concurrent multi-thread callers.
    #[must_use]
    pub fn shared_hle(&self) -> Arc<Mutex<HleRuntimeContext>> {
        Arc::clone(&self.env.hle)
    }

    /// Returns a thread-safe handle to the sandboxed `VfsRouter`.
    #[must_use]
    pub fn vfs(&self) -> Arc<VfsRouter> {
        self.hle_context().vfs_handle()
    }

    /// Returns a thread-safe handle to the `ThreadingRuntime`.
    #[must_use]
    pub fn threading(&self) -> Arc<ThreadingRuntime> {
        self.hle_context().threading_handle()
    }

    /// Number of `.pdata` SEH `RUNTIME_FUNCTION` entries registered for this image.
    #[must_use]
    pub fn unwind_entry_count(&self) -> usize {
        self.seh_table.unwind_entry_count()
    }

    /// Ensures the calling OS thread owns an isolated per-thread static TLS block
    /// (`[template_data | zero_fill]`) and returns its host virtual address.
    pub fn ensure_current_thread_static_tls(&self) -> Option<u64> {
        self.env.ensure_current_thread_static_tls()
    }

    /// Writes a `u64` into the calling OS thread's isolated static TLS block at `offset`.
    pub fn write_current_thread_static_tls_u64(
        &self,
        offset: usize,
        val: u64,
    ) -> Result<(), AlError> {
        let Some(tls) = &self.env.static_tls else {
            return Err(AlError::invalid_input(
                "runtime::tls",
                "PE64 image does not declare static TLS",
            ));
        };
        tls.write_current_thread_u64(offset, val)
    }

    /// Reads a snapshot of the calling OS thread's isolated static TLS block.
    #[must_use]
    pub fn snapshot_current_thread_static_tls(&self) -> Option<Vec<u8>> {
        self.env
            .static_tls
            .as_ref()
            .and_then(|t| t.snapshot_current_thread_slot())
    }

    /// Number of distinct OS threads with materialized static TLS blocks.
    #[must_use]
    pub fn static_tls_slot_count(&self) -> usize {
        self.env.static_tls.as_ref().map_or(0, |t| t.slot_count())
    }

    /// Invokes a bound IAT symbol directly through `HleDispatchTable::dispatch_shared`.
    /// Safe to invoke concurrently from multiple OS threads.
    pub fn invoke_iat_symbol(
        &self,
        symbol_name: &str,
        arg0: u64,
        arg1: u64,
        arg2: u64,
        arg3: u64,
    ) -> Result<u64, AlError> {
        let entry = self
            .bound_iat
            .iter()
            .find(|e| e.symbol_name == symbol_name)
            .ok_or_else(|| {
                AlError::invalid_input(
                    "runtime::binder",
                    format!("IAT symbol `{symbol_name}` not found in bound table"),
                )
            })?;
        dispatch_iat_call(
            &self.env,
            &entry.dll_name,
            &entry.symbol_name,
            entry.resolution,
            arg0,
            arg1,
            arg2,
            arg3,
        )
    }

    /// Executes the mapped PE64 `AddressOfEntryPoint` natively as `extern "win64" fn() -> u64`
    /// on Windows `x86_64` (requires `W^X` protections finalized). Safe for concurrent worker calls.
    #[cfg(all(windows, target_arch = "x86_64"))]
    pub fn execute_entry_point(&self) -> Result<u64, AlError> {
        if !self.mapped.is_wx_finalized() {
            return Err(AlError::invalid_input(
                "runtime::runner",
                "W^X protections must be finalized before executing PE64 entry point",
            ));
        }
        let _ = self.ensure_current_thread_static_tls();
        let entry_addr = self.mapped.entry_point_addr().ok_or_else(|| {
            AlError::invalid_input(
                "runtime::runner",
                "PE64 image has no valid AddressOfEntryPoint",
            )
        })?;
        let entry_fn: extern "win64" fn() -> u64 = unsafe {
            std::mem::transmute::<usize, extern "win64" fn() -> u64>(entry_addr as usize)
        };
        let ret = entry_fn();

        let mut fields = BTreeMap::new();
        fields.insert("entry_addr".to_owned(), TelemetryValue::U64(entry_addr));
        fields.insert("return_value".to_owned(), TelemetryValue::U64(ret));
        self.env.recorder.emit_event(
            SubsystemDomain::Loader,
            "runtime.execute_entry_point",
            None,
            format!("Executed PE64 entry point 0x{entry_addr:016x} -> 0x{ret:016x}"),
            fields,
        );
        Ok(ret)
    }

    /// On non-Windows or non-x86_64 targets, returns `ErrorKind::Unsupported` for native
    /// Win64 execution while keeping all mapping, relocation, TLS, `.pdata`, SEH, and IAT binding active.
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    pub fn execute_entry_point(&self) -> Result<u64, AlError> {
        Err(AlError::new(
            ErrorKind::Unsupported,
            "runtime::runner",
            "native PE64 Win64 entry-point execution requires Windows x86_64 host",
        ))
    }

    /// Executes an arbitrary mapped RVA `extern "win64" fn(u64) -> u64` on Windows `x86_64`.
    #[cfg(all(windows, target_arch = "x86_64"))]
    pub fn execute_rva(&self, rva: u32, arg0: u64) -> Result<u64, AlError> {
        if !self.mapped.is_wx_finalized() {
            return Err(AlError::invalid_input(
                "runtime::runner",
                "W^X protections must be finalized before executing PE64 code",
            ));
        }
        let _ = self.ensure_current_thread_static_tls();
        let addr = self.mapped.rva_to_host_addr(rva).ok_or_else(|| {
            AlError::invalid_input(
                "runtime::runner",
                format!("RVA 0x{rva:08x} out of mapped image bounds"),
            )
        })?;
        let func: extern "win64" fn(u64) -> u64 =
            unsafe { std::mem::transmute::<usize, extern "win64" fn(u64) -> u64>(addr as usize) };
        Ok(func(arg0))
    }

    #[cfg(not(all(windows, target_arch = "x86_64")))]
    pub fn execute_rva(&self, _rva: u32, _arg0: u64) -> Result<u64, AlError> {
        Err(AlError::new(
            ErrorKind::Unsupported,
            "runtime::runner",
            "native PE64 Win64 execution requires Windows x86_64 host",
        ))
    }

    /// Produces a summary report of the bound image state.
    #[must_use]
    pub fn report(&self, native_executed: bool, entry_return_value: u64) -> RuntimeExecutionReport {
        RuntimeExecutionReport {
            actual_base: self.mapped.base_addr(),
            preferred_base: self.pe.optional.image_base,
            reloc_delta: self.reloc_report.delta,
            wx_finalized: self.mapped.is_wx_finalized(),
            bound_iat_slots: self.bound_iat.len(),
            tls_callbacks_count: self.tls.as_ref().map_or(0, |t| t.callback_rvas.len()),
            unwind_entry_count: self.seh_table.unwind_entry_count(),
            amd_isa_rewritten: self.isa_rewrite_plan.rewritten_inline_or_trampoline,
            native_executed,
            entry_return_value,
        }
    }
}

/// Parses, maps, relocates, initializes per-thread static TLS, eagerly patches `.pdata` AMD-ISA sites,
/// binds IAT slots to thread-safe `al-hle` trampolines, locks `W^X` page protections, and
/// registers `.pdata` SEH unwind tables via `RtlAddFunctionTable`.
pub fn bind_and_prepare_pe64(
    pe_bytes: &[u8],
    config: RuntimeBindConfig,
    recorder: FlightRecorder,
) -> Result<Pe64Runtime, AlError> {
    let pe = Pe64Image::parse(pe_bytes)?;
    let mut mapped = MappedPe64Image::map_from_pe(pe_bytes, &pe, Some(&recorder))?;
    let actual_base = mapped.base_addr();

    // 1. Apply .reloc base relocations against actual mapped base delta
    let reloc_table = parse_base_relocations(pe_bytes, &pe)?;
    let reloc_report = {
        let slice = mapped.as_mut_slice()?;
        apply_base_relocations(
            slice,
            &reloc_table,
            pe.optional.image_base,
            actual_base,
            Some(&recorder),
        )?
    };

    // 2. Initialize static TLS template, zero-fill slot, per-thread allocator, and callback VAs
    let tls_plan = parse_static_tls(pe_bytes, &pe, Some(&recorder))?;
    let (tls, per_thread_tls) = if let Some(plan) = tls_plan {
        let mgr = TlsSlotManager::new(plan.clone(), config.tls_index);
        {
            let slice = mapped.as_mut_slice()?;
            mgr.install_index_in_image(slice)?;
        }
        let initial_thread_slot = mgr.allocate_thread_slot();
        let callback_vas_rebased = plan
            .callback_rvas
            .iter()
            .map(|&rva| actual_base.wrapping_add(u64::from(rva)))
            .collect();
        let thread_slot_bytes = plan.total_slot_bytes();
        let per_thread = Arc::new(PerThreadStaticTls::new(
            plan.template_data.clone(),
            plan.zero_fill_bytes,
        ));
        let _ = per_thread.ensure_current_thread_slot();
        (
            Some(BoundTlsState {
                tls_index: config.tls_index,
                template_bytes: plan.template_data,
                zero_fill_bytes: plan.zero_fill_bytes,
                thread_slot_bytes,
                callback_rvas: plan.callback_rvas,
                callback_vas_rebased,
                initial_thread_slot,
            }),
            Some(per_thread),
        )
    } else {
        (None, None)
    };

    // 3. Eager .pdata AMD-ISA scan + binary rewrite into writable .text BEFORE W^X RX lock
    let pdata_scan = scan_pdata_amd_isa(pe_bytes, &pe, Some(&recorder))?;
    let trampoline_cursor = config
        .trampoline_cursor_rva
        .or_else(|| find_exec_trampoline_cursor(&pe, mapped.as_slice()));
    let isa_rewrite_plan = {
        let slice = mapped.as_mut_slice()?;
        rewrite_amd_isa_in_mapped_image(slice, &pdata_scan, trampoline_cursor, Some(&recorder))?
    };

    // 4. Construct thread-safe shared HLE runtime environment & bind IAT slots
    let hle = Arc::new(Mutex::new(HleRuntimeContext::new(config.hle_config)?));
    let env = Arc::new(RuntimeEnv {
        hle,
        rhi: Arc::new(Mutex::new(config.rhi_device)),
        recorder,
        static_tls: per_thread_tls,
    });

    let total_symbols: usize = pe.imports.iter().map(|d| d.symbols.len()).sum();
    let mut slot_contexts_vec = Vec::with_capacity(total_symbols);
    let mut thunk_arena = ExecutableThunkArena::new((total_symbols.max(1) * 64).max(4096))?;

    for desc in &pe.imports {
        for sym in &desc.symbols {
            let symbol_name = match sym {
                ImportSymbol::ByName { name, .. } => name.clone(),
                ImportSymbol::ByOrdinal(ord) => format!("#{ord}"),
            };
            let resolution = classify_import(&desc.dll_name, sym);
            slot_contexts_vec.push(IatSlotContext {
                dll_name: desc.dll_name.clone(),
                symbol_name,
                resolution,
                env: Arc::clone(&env),
            });
        }
    }
    let slot_contexts = slot_contexts_vec.into_boxed_slice();
    let mut bound_iat = Vec::with_capacity(total_symbols);

    {
        let mapped_slice = mapped.as_mut_slice()?;
        let mut flat_idx = 0usize;
        for desc in &pe.imports {
            if desc.first_thunk_rva == 0 && !desc.symbols.is_empty() {
                return Err(AlError::parse(
                    "runtime::binder",
                    format!("import `{}` missing FirstThunk (IAT) RVA", desc.dll_name),
                ));
            }
            for (sym_idx, _) in desc.symbols.iter().enumerate() {
                let slot_rva = desc.first_thunk_rva.saturating_add((sym_idx as u32) * 8);
                let slot_off = slot_rva as usize;
                let slot_dst = mapped_slice
                    .get_mut(slot_off..slot_off + 8)
                    .ok_or_else(|| {
                        AlError::parse(
                            "runtime::binder",
                            format!(
                                "IAT slot RVA 0x{slot_rva:08x} for `{}!{}` out of image bounds",
                                desc.dll_name, slot_contexts[flat_idx].symbol_name
                            ),
                        )
                    })?;

                let ctx_ptr: *const IatSlotContext = &slot_contexts[flat_idx];
                let thunk_addr = emit_iat_thunk(&mut thunk_arena, ctx_ptr, flat_idx)?;
                slot_dst.copy_from_slice(&thunk_addr.to_le_bytes());

                bound_iat.push(BoundIatEntry {
                    dll_name: slot_contexts[flat_idx].dll_name.clone(),
                    symbol_name: slot_contexts[flat_idx].symbol_name.clone(),
                    iat_slot_rva: slot_rva,
                    thunk_addr,
                    resolution: slot_contexts[flat_idx].resolution,
                });
                flat_idx += 1;
            }
        }
    }

    // 5. Enforce W^X on both thunk arena and mapped PE64 image (RW -> RX / RO / RW)
    thunk_arena.finalize_rx()?;
    mapped.finalize_wx_protections(Some(&env.recorder))?;

    // 6. Register .pdata RUNTIME_FUNCTION unwind table (RtlAddFunctionTable on Win64)
    let seh_table = SehUnwindTable::register(
        actual_base,
        &pdata_scan.runtime_functions,
        Some(&env.recorder),
    )?;

    {
        let mut fields = BTreeMap::new();
        fields.insert(
            "bound_iat_slots".to_owned(),
            TelemetryValue::U64(bound_iat.len() as u64),
        );
        fields.insert(
            "reloc_delta".to_owned(),
            TelemetryValue::I64(reloc_report.delta),
        );
        fields.insert(
            "unwind_entry_count".to_owned(),
            TelemetryValue::U64(seh_table.unwind_entry_count() as u64),
        );
        env.recorder.emit_event(
            SubsystemDomain::Loader,
            "runtime.bind_complete",
            None,
            format!(
                "Bound PE64 image (IAT slots={}, relocs={}, seh_entries={}, amd_isa_rewritten={}, W^X=true)",
                bound_iat.len(),
                reloc_report.applied_total,
                seh_table.unwind_entry_count(),
                isa_rewrite_plan.rewritten_inline_or_trampoline
            ),
            fields,
        );
    }

    Ok(Pe64Runtime {
        pe,
        seh_table,
        mapped,
        reloc_report,
        tls,
        pdata_scan,
        isa_rewrite_plan,
        bound_iat,
        _thunk_arena: thunk_arena,
        _slot_contexts: slot_contexts,
        env,
    })
}

fn find_exec_trampoline_cursor(pe: &Pe64Image, mapped: &[u8]) -> Option<u32> {
    const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
    let exec_sec = pe
        .sections
        .iter()
        .find(|s| (s.characteristics & IMAGE_SCN_MEM_EXECUTE) != 0)?;
    let start = exec_sec.virtual_address as usize;
    let end = start
        .saturating_add(exec_sec.mapped_span() as usize)
        .min(mapped.len());
    if end <= start + 64 {
        return None;
    }
    let slice = &mapped[start..end];
    let mut run = 0usize;
    for (idx, &b) in slice.iter().enumerate() {
        if b == 0xCC || b == 0x00 {
            run += 1;
            if run >= 128 {
                let raw_rva = start + idx + 1 - run;
                // Reserve at least 16 bytes ahead of the stub cursor for short-jump relays.
                let aligned = (raw_rva + 16 + 15) & !15;
                if aligned + 96 <= end {
                    return Some(aligned as u32);
                }
            }
        } else {
            run = 0;
        }
    }
    None
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn emit_iat_thunk(
    arena: &mut ExecutableThunkArena,
    slot_ctx: *const IatSlotContext,
    _flat_idx: usize,
) -> Result<u64, AlError> {
    // Win64 ABI x86-64 trampoline preserving RCX, RDX, R8, R9 and forwarding `slot_ctx`
    // as the 5th stack argument `[rsp + 0x20]` to `al_iat_trampoline`:
    //   mov rax, imm64 (slot_ctx)         ; 48 B8 <8B>
    //   sub rsp, 0x38                     ; 48 83 EC 38
    //   mov qword ptr [rsp + 0x20], rax   ; 48 89 44 24 20
    //   mov rax, imm64 (trampoline_fn)    ; 48 B8 <8B>
    //   call rax                          ; FF D0
    //   add rsp, 0x38                     ; 48 83 C4 38
    //   ret                               ; C3
    let fn_addr = al_iat_trampoline as *const () as usize as u64;
    let ctx_addr = slot_ctx as usize as u64;
    let mut stub = Vec::with_capacity(36);
    stub.extend_from_slice(&[0x48, 0xB8]);
    stub.extend_from_slice(&ctx_addr.to_le_bytes());
    stub.extend_from_slice(&[0x48, 0x83, 0xEC, 0x38]);
    stub.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, 0x20]);
    stub.extend_from_slice(&[0x48, 0xB8]);
    stub.extend_from_slice(&fn_addr.to_le_bytes());
    stub.extend_from_slice(&[0xFF, 0xD0]);
    stub.extend_from_slice(&[0x48, 0x83, 0xC4, 0x38, 0xC3]);
    arena.emit_stub(&stub)
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
fn emit_iat_thunk(
    arena: &mut ExecutableThunkArena,
    _slot_ctx: *const IatSlotContext,
    flat_idx: usize,
) -> Result<u64, AlError> {
    let _ = arena.emit_stub(&[0xCC; 16])?;
    Ok(0x7F00_0000_0000_0000 | (flat_idx as u64))
}

#[cfg(all(windows, target_arch = "x86_64"))]
extern "win64" fn al_iat_trampoline(
    arg0: u64,
    arg1: u64,
    arg2: u64,
    arg3: u64,
    slot_ctx: *const IatSlotContext,
) -> u64 {
    if slot_ctx.is_null() {
        return 0;
    }
    unsafe {
        let slot = &*slot_ctx;
        dispatch_iat_call(
            &slot.env,
            &slot.dll_name,
            &slot.symbol_name,
            slot.resolution,
            arg0,
            arg1,
            arg2,
            arg3,
        )
        .unwrap_or(u64::MAX)
    }
}

const fn device_type_code(dt: XSystemDeviceType) -> u64 {
    match dt {
        XSystemDeviceType::Unknown => 0,
        XSystemDeviceType::Pc => 1,
        XSystemDeviceType::XboxOne => 2,
        XSystemDeviceType::XboxOneS => 3,
        XSystemDeviceType::XboxOneX => 4,
        XSystemDeviceType::XboxScarlettLockhart => 5,
        XSystemDeviceType::XboxScarlettAnaconda => 6,
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
mod win64_abi_mem {
    pub fn read_c_str(ptr_val: u64) -> Option<String> {
        if ptr_val < 0x10000 {
            return None;
        }
        let ptr = ptr_val as usize as *const u8;
        let mut bytes = Vec::new();
        for i in 0..4096usize {
            let b = unsafe { *ptr.add(i) };
            if b == 0 {
                return Some(String::from_utf8_lossy(&bytes).into_owned());
            }
            bytes.push(b);
        }
        None
    }

    pub fn read_utf16_str(ptr_val: u64) -> Option<String> {
        if ptr_val < 0x10000 {
            return None;
        }
        let ptr = ptr_val as usize as *const u16;
        let mut units = Vec::new();
        for i in 0..2048usize {
            let u = unsafe { *ptr.add(i) };
            if u == 0 {
                return Some(String::from_utf16_lossy(&units));
            }
            units.push(u);
        }
        None
    }

    pub fn write_u32(ptr_val: u64, val: u32) {
        if ptr_val >= 0x10000 {
            unsafe {
                std::ptr::write_unaligned(ptr_val as usize as *mut u32, val);
            }
        }
    }

    pub fn write_u64(ptr_val: u64, val: u64) {
        if ptr_val >= 0x10000 {
            unsafe {
                std::ptr::write_unaligned(ptr_val as usize as *mut u64, val);
            }
        }
    }

    pub fn copy_to_guest(ptr_val: u64, data: &[u8]) -> bool {
        if ptr_val < 0x10000 {
            return false;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr_val as usize as *mut u8, data.len());
        }
        true
    }

    pub fn read_u64_slice(ptr_val: u64, count: usize) -> Option<Vec<u64>> {
        if ptr_val < 0x10000 || count == 0 || count > 64 {
            return None;
        }
        let ptr = ptr_val as usize as *const u64;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            out.push(unsafe { std::ptr::read_unaligned(ptr.add(i)) });
        }
        Some(out)
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_iat_call(
    env: &Arc<RuntimeEnv>,
    dll_name: &str,
    symbol_name: &str,
    resolution: ImportResolution,
    arg0: u64,
    arg1: u64,
    arg2: u64,
    arg3: u64,
) -> Result<u64, AlError> {
    // Handle Win64 pointer-heavy or thread-spawning ABI shims cleanly.
    match symbol_name {
        "CreateThread" => {
            #[cfg(all(windows, target_arch = "x86_64"))]
            {
                if arg2 < 0x10000 {
                    return Ok(0);
                }
                let start_addr = arg2;
                let param = arg3;
                let env_ref = Arc::clone(env);
                let threading = env
                    .hle
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .threading_handle();
                let (handle, win_tid) = threading.spawn_thread(
                    "al-guest-thread",
                    Box::new(move || {
                        let _ = env_ref.ensure_current_thread_static_tls();
                        let func: extern "win64" fn(u64) -> u32 = unsafe {
                            std::mem::transmute::<usize, extern "win64" fn(u64) -> u32>(
                                start_addr as usize,
                            )
                        };
                        func(param)
                    }),
                    &env.recorder,
                )?;
                let _ = win_tid;
                return Ok(handle);
            }
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            {
                let _ = (arg2, arg3);
                let threading = env
                    .hle
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .threading_handle();
                let (handle, _tid) = threading.spawn_thread(
                    "al-guest-thread",
                    Box::new(move || arg0 as u32),
                    &env.recorder,
                )?;
                return Ok(handle);
            }
        }
        "CreateFileA" | "CreateFileW" => {
            #[cfg(all(windows, target_arch = "x86_64"))]
            {
                let path_opt = if symbol_name == "CreateFileW" {
                    win64_abi_mem::read_utf16_str(arg0)
                } else {
                    win64_abi_mem::read_c_str(arg0)
                };
                let Some(path) = path_opt else {
                    return Ok(u64::MAX);
                };
                let vfs = env
                    .hle
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .vfs_handle();
                return Ok(
                    match vfs.create_file(&path, symbol_name == "CreateFileW", &env.recorder) {
                        Ok(h) => h.0,
                        Err(_) => u64::MAX,
                    },
                );
            }
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            {
                return Ok(u64::MAX);
            }
        }
        "ReadFile" => {
            #[cfg(all(windows, target_arch = "x86_64"))]
            {
                let vfs = env
                    .hle
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .vfs_handle();
                return match vfs.read_file(VfsHandle(arg0), arg2 as usize, &env.recorder) {
                    Ok(bytes) => {
                        if !win64_abi_mem::copy_to_guest(arg1, &bytes) {
                            return Ok(0);
                        }
                        win64_abi_mem::write_u32(arg3, bytes.len() as u32);
                        Ok(1)
                    }
                    Err(_) => Ok(0),
                };
            }
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            {
                return Ok(0);
            }
        }
        "GetFileSizeEx" => {
            #[cfg(all(windows, target_arch = "x86_64"))]
            {
                let vfs = env
                    .hle
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .vfs_handle();
                return match vfs.get_file_size_ex(VfsHandle(arg0), &env.recorder) {
                    Ok(sz) => {
                        win64_abi_mem::write_u64(arg1, sz);
                        Ok(1)
                    }
                    Err(_) => Ok(0),
                };
            }
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            {
                return Ok(0);
            }
        }
        "SetFilePointerEx" => {
            #[cfg(all(windows, target_arch = "x86_64"))]
            {
                let Ok(origin) = SeekOrigin::try_from_u32(arg3 as u32) else {
                    return Ok(0);
                };
                let vfs = env
                    .hle
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .vfs_handle();
                return match vfs.set_file_pointer_ex(
                    VfsHandle(arg0),
                    arg1 as i64,
                    origin,
                    &env.recorder,
                ) {
                    Ok(pos) => {
                        win64_abi_mem::write_u64(arg2, pos);
                        Ok(1)
                    }
                    Err(_) => Ok(0),
                };
            }
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            {
                let _ = SeekOrigin::Begin;
                return Ok(0);
            }
        }
        "WaitForMultipleObjects" => {
            #[cfg(all(windows, target_arch = "x86_64"))]
            {
                let Some(handles) = win64_abi_mem::read_u64_slice(arg1, arg0 as usize) else {
                    return Ok(u64::from(WAIT_FAILED));
                };
                let threading = env
                    .hle
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .threading_handle();
                return Ok(u64::from(threading.wait_for_multiple_objects(
                    &handles,
                    arg2 != 0,
                    arg3 as u32,
                    &env.recorder,
                )));
            }
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            {
                return Ok(u64::from(WAIT_FAILED));
            }
        }
        "WaitOnAddress" => {
            #[cfg(all(windows, target_arch = "x86_64"))]
            {
                let size = arg2 as usize;
                if arg0 == 0 || arg1 == 0 || !matches!(size, 1 | 2 | 4 | 8) {
                    return Ok(0);
                }
                let compare_bytes =
                    unsafe { std::slice::from_raw_parts(arg1 as *const u8, size) }.to_vec();
                let threading = env
                    .hle
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .threading_handle();
                let ok = threading.wait_on_address_with_reader(
                    arg0,
                    &compare_bytes,
                    arg3 as u32,
                    |addr, dst| {
                        let ptr = addr as *const u8;
                        // SAFETY: Win64 guest ABI passes a valid aligned Address of `dst.len()` bytes.
                        unsafe {
                            match dst.len() {
                                1 => dst[0] = std::ptr::read_volatile(ptr),
                                2 => dst.copy_from_slice(
                                    &std::ptr::read_volatile(ptr as *const u16).to_le_bytes(),
                                ),
                                4 => dst.copy_from_slice(
                                    &std::ptr::read_volatile(ptr as *const u32).to_le_bytes(),
                                ),
                                8 => dst.copy_from_slice(
                                    &std::ptr::read_volatile(ptr as *const u64).to_le_bytes(),
                                ),
                                _ => return false,
                            }
                        }
                        true
                    },
                    &env.recorder,
                );
                return Ok(u64::from(ok));
            }
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            {
                return Ok(0);
            }
        }
        _ => {}
    }

    let args = match symbol_name {
        "XMemAlloc" | "XMemAllocDefault" => HleCallArgs::Alloc {
            size: arg0.max(4096),
            alignment: arg1.max(4096),
            tag: arg2,
        },
        "XMemFree" | "XMemFreeDefault" => HleCallArgs::Free { addr: arg0 },
        "VirtualAlloc" => {
            if arg2 == 0 && arg3 == 0 {
                HleCallArgs::Alloc {
                    size: arg0.max(4096),
                    alignment: arg1.max(4096),
                    tag: arg2,
                }
            } else {
                HleCallArgs::VirtualAlloc {
                    addr: arg0,
                    size: arg1.max(4096),
                    alloc_type: arg2 as u32,
                    protect: arg3 as u32,
                }
            }
        }
        "VirtualProtect" => HleCallArgs::VirtualProtect {
            addr: arg0,
            size: arg1,
            new_protect: arg2 as u32,
        },
        "VirtualFree" => {
            if arg1 == 0 && arg2 == 0 {
                HleCallArgs::Free { addr: arg0 }
            } else {
                HleCallArgs::VirtualFree {
                    addr: arg0,
                    size: arg1,
                    free_type: arg2 as u32,
                }
            }
        }
        "VirtualQuery" => HleCallArgs::VirtualQuery { addr: arg0 },
        "HeapCreate" => HleCallArgs::HeapCreate {
            options: arg0 as u32,
            initial_size: arg1,
            maximum_size: arg2,
        },
        "HeapAlloc" => HleCallArgs::HeapAlloc {
            heap: arg0,
            flags: arg1 as u32,
            bytes: arg2,
        },
        "HeapReAlloc" => HleCallArgs::HeapReAlloc {
            heap: arg0,
            flags: arg1 as u32,
            ptr: arg2,
            bytes: arg3,
        },
        "HeapFree" => HleCallArgs::HeapFree {
            heap: arg0,
            flags: arg1 as u32,
            ptr: arg2,
        },
        "HeapDestroy" => HleCallArgs::HeapDestroy { heap: arg0 },
        "TlsSetValue" => HleCallArgs::TlsSet {
            slot: arg0 as u32,
            value: arg1,
        },
        "TlsGetValue" | "TlsFree" => HleCallArgs::TlsSlot(arg0 as u32),
        "FlsSetValue" => HleCallArgs::FlsSet {
            slot: arg0 as u32,
            value: arg1,
        },
        "FlsGetValue" | "FlsFree" => HleCallArgs::FlsSlot(arg0 as u32),
        "CreateWaitableTimerW" => HleCallArgs::CreateWaitableTimer {
            flags: u32::from(arg1 != 0),
        },
        "CreateWaitableTimerExW" => HleCallArgs::CreateWaitableTimer { flags: arg2 as u32 },
        "SetWaitableTimer" => HleCallArgs::SetWaitableTimer {
            handle: arg0,
            due_time_100ns: arg1 as i64,
            period_ms: arg2 as i32,
        },
        "CancelWaitableTimer" => HleCallArgs::Handle(arg0),
        "AddVectoredExceptionHandler" => HleCallArgs::AddVectoredExceptionHandler {
            first: arg0 as u32,
            handler_addr: arg1,
            default_disposition: 0,
        },
        "RemoveVectoredExceptionHandler" => {
            HleCallArgs::RemoveVectoredExceptionHandler { handle: arg0 }
        }
        "RaiseException" => HleCallArgs::RaiseException {
            code: arg0 as u32,
            flags: arg1 as u32,
            args: Vec::new(),
        },
        "InitializeSRWLock"
        | "AcquireSRWLockExclusive"
        | "ReleaseSRWLockExclusive"
        | "AcquireSRWLockShared"
        | "ReleaseSRWLockShared"
        | "TryAcquireSRWLockExclusive"
        | "TryAcquireSRWLockShared" => HleCallArgs::SrwLock(arg0),
        "InitializeConditionVariable" | "WakeConditionVariable" | "WakeAllConditionVariable" => {
            HleCallArgs::ConditionVariable(arg0)
        }
        "SleepConditionVariableSRW" => HleCallArgs::SleepConditionVariableSrw {
            cv_addr: arg0,
            lock_addr: arg1,
            timeout_ms: arg2 as u32,
            flags: arg3 as u32,
        },
        "WakeByAddressSingle" | "WakeByAddressAll" => HleCallArgs::Address(arg0),
        "CreateEventW" => HleCallArgs::CreateEvent {
            manual_reset: arg1 != 0,
            initial_state: arg2 != 0,
        },
        "SetEvent" | "ResetEvent" | "CloseHandle" => HleCallArgs::Handle(arg0),
        "WaitForSingleObject" => HleCallArgs::WaitSingle {
            handle: arg0,
            timeout_ms: arg1 as u32,
        },
        "XAsyncBegin" => {
            if arg1 != 0 {
                HleCallArgs::AsyncReadFile {
                    queue: XTaskQueueHandle(arg0),
                    handle: VfsHandle(arg1),
                    offset: arg2,
                    len: arg3 as usize,
                }
            } else {
                HleCallArgs::AsyncBegin {
                    queue: XTaskQueueHandle(arg0),
                    label: "guest_xasync".to_owned(),
                    payload: Vec::new(),
                }
            }
        }
        "XAsyncGetStatus" => HleCallArgs::AsyncQuery {
            async_id: al_hle::XAsyncBlockId(arg0),
        },
        "XAsyncWait" => HleCallArgs::AsyncWait {
            async_id: al_hle::XAsyncBlockId(arg0),
            timeout_ms: arg1 as u32,
        },
        _ => HleCallArgs::None,
    };

    let outcome = HleDispatchTable::dispatch_shared(
        &env.hle,
        Some(&env.rhi),
        dll_name,
        symbol_name,
        args,
        &env.recorder,
    )?;

    if outcome.disposition == HleCallDisposition::Unhandled
        && resolution == ImportResolution::Unsupported
    {
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "runtime::binder",
            format!("unhandled IAT call {dll_name}!{symbol_name}"),
        ));
    }

    Ok(match outcome.value {
        HleCallValue::Unit => 0,
        HleCallValue::Bool(b) => u64::from(b),
        HleCallValue::U32(v) => u64::from(v),
        HleCallValue::U64(v) => v,
        HleCallValue::VfsHandle(h) => h.0,
        HleCallValue::DeviceType(dt) => device_type_code(dt),
        HleCallValue::TitleMemory(tm) => tm.available_bytes,
        HleCallValue::TaskQueue(q) => q.0,
        HleCallValue::AsyncId(id) => id.0,
        HleCallValue::AsyncStatus(st) => match st {
            XAsyncStatus::Pending => 0x8000_000A,
            XAsyncStatus::Completed(hr) => hr as u64,
            XAsyncStatus::Canceled => 0x8000_4004,
        },
        HleCallValue::DxgiFactory(f) => f.0,
        HleCallValue::D3D12Device(d) => d.0,
        HleCallValue::D3D12Queue(q) => q.0,
        HleCallValue::Fence(f) => f.0,
        HleCallValue::DStorageFactory(f) => f.0,
        HleCallValue::DStorageQueue(q) => q.0,
        _ => 0,
    })
}
