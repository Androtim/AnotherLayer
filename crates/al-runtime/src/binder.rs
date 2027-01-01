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
    classify_import, resolve_import_symbol_name, resolve_ordinal_symbol, AudioInputComBridge,
    D3D12ComBridge, DynamicModuleRegistry, HleCallArgs, HleCallValue, HleDispatchTable,
    HleRuntimeConfig, HleRuntimeContext, ImportResolution, SeekOrigin, SimulatedRhiDevice,
    ThreadingRuntime, VfsHandle, VfsRouter, XAsyncStatus, XSystemDeviceType, XTaskQueueHandle,
    WAIT_FAILED,
};
use al_loader::{
    apply_base_relocations, parse_base_relocations, parse_static_tls_from_mapped,
    resolve_delay_import, rewrite_amd_isa_in_mapped_image, scan_pdata_amd_isa,
    DelayImportResolution, ImportSymbol, IsaRewritePlan, PdataIsaScanReport, Pe64Image,
    RelocationApplyReport, TlsSlotManager,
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
    /// Optional explicit Win64 `DXGI` / `D3D12` COM vtable bridge (e.g., bound to a live Vulkan 1.4 device).
    pub d3d12_com_bridge: Option<Arc<D3D12ComBridge>>,
    /// Optional explicit Win64 `IXAudio2` / `IGameInput` COM vtable bridge.
    pub audio_input_com_bridge: Option<Arc<AudioInputComBridge>>,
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
            d3d12_com_bridge: None,
            audio_input_com_bridge: None,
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

/// Safety cap for materialized per-thread static TLS slots (64 MiB).
const MAX_STATIC_TLS_SLOT_BYTES: usize = 64 * 1024 * 1024;
/// Safety cap on distinct OS thread static TLS slots tracked simultaneously.
pub const MAX_STATIC_TLS_THREAD_SLOTS: usize = 4_096;
/// Safety cap on total eager + delay-load IAT symbols bound per PE64 image.
const MAX_BOUND_IMPORT_SYMBOLS: usize = 65_536;
/// Safety cap on delay-load staging buffer size (64 MiB).
const MAX_DELAY_IMPORT_STAGE_BYTES: usize = 64 * 1024 * 1024;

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
            .saturating_add(self.zero_fill_bytes as usize)
            .min(MAX_STATIC_TLS_SLOT_BYTES);
        let copy_len = self.template_bytes.len().min(total);
        let mut buf = Vec::with_capacity(total);
        buf.extend_from_slice(&self.template_bytes[..copy_len]);
        buf.resize(total, 0);
        Pin::new(buf.into_boxed_slice())
    }

    /// Ensures the calling OS thread owns an isolated `[template_data | zero_fill]` block
    /// and returns its stable host virtual address, returning an error if the thread slot
    /// cap ([`MAX_STATIC_TLS_THREAD_SLOTS`]) is reached.
    pub fn try_ensure_current_thread_slot(&self) -> Result<u64, AlError> {
        let tid = thread::current().id();
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = guard.get(&tid) {
            return Ok(existing.as_ptr() as usize as u64);
        }
        if guard.len() >= MAX_STATIC_TLS_THREAD_SLOTS {
            return Err(AlError::new(
                ErrorKind::PolicyViolation,
                "runtime::tls",
                format!("static TLS thread slot limit ({MAX_STATIC_TLS_THREAD_SLOTS}) reached"),
            ));
        }
        let entry = guard.entry(tid).or_insert_with(|| self.materialize());
        Ok(entry.as_ptr() as usize as u64)
    }

    /// Releases the calling OS thread's materialized static TLS block, returning `true` if removed.
    pub fn release_current_thread_slot(&self) -> bool {
        let tid = thread::current().id();
        self.slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&tid)
            .is_some()
    }

    /// Ensures the calling OS thread owns an isolated `[template_data | zero_fill]` block
    /// and returns its stable host virtual address (or `0` if the slot cap is exhausted).
    pub fn ensure_current_thread_slot(&self) -> u64 {
        self.try_ensure_current_thread_slot().unwrap_or(0)
    }

    /// Writes a 64-bit value into the calling thread's isolated static TLS block at `offset`.
    pub fn write_current_thread_u64(&self, offset: usize, val: u64) -> Result<(), AlError> {
        let tid = thread::current().id();
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !guard.contains_key(&tid) && guard.len() >= MAX_STATIC_TLS_THREAD_SLOTS {
            return Err(AlError::new(
                ErrorKind::PolicyViolation,
                "runtime::tls",
                format!("static TLS thread slot limit ({MAX_STATIC_TLS_THREAD_SLOTS}) reached"),
            ));
        }
        let entry = guard.entry(tid).or_insert_with(|| self.materialize());
        let end = offset.checked_add(8).ok_or_else(|| {
            AlError::invalid_input(
                "runtime::tls",
                format!("static TLS offset {offset} overflows usize"),
            )
        })?;
        let dst = entry
            .as_mut()
            .get_mut()
            .get_mut(offset..end)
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

#[cfg(all(windows, target_arch = "x86_64"))]
type PinnedPdataMap = BTreeMap<(u64, u32, u32, u32), Pin<Box<[u32; 3]>>>;

struct RuntimeEnv {
    hle: Arc<Mutex<HleRuntimeContext>>,
    rhi: Arc<Mutex<Option<SimulatedRhiDevice>>>,
    d3d12_com: Arc<D3D12ComBridge>,
    audio_input_com: Arc<AudioInputComBridge>,
    recorder: FlightRecorder,
    static_tls: Option<Arc<PerThreadStaticTls>>,
    #[cfg(all(windows, target_arch = "x86_64"))]
    cmdline_a: Pin<Box<[u8]>>,
    #[cfg(all(windows, target_arch = "x86_64"))]
    cmdline_w: Pin<Box<[u16]>>,
    #[cfg(all(windows, target_arch = "x86_64"))]
    pinned_pdata: Mutex<PinnedPdataMap>,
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

    /// Returns a shared handle to the Win64 `DXGI` / `D3D12` COM vtable bridge.
    #[must_use]
    pub fn d3d12_com_bridge(&self) -> Arc<D3D12ComBridge> {
        Arc::clone(&self.env.d3d12_com)
    }

    /// Returns the attached [`AudioInputComBridge`] (`IXAudio2` & `IGameInput`).
    #[must_use]
    pub fn audio_input_com_bridge(&self) -> Arc<AudioInputComBridge> {
        Arc::clone(&self.env.audio_input_com)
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
            0,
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

    /// Executes every rebased `.tls` callback (`DLL_PROCESS_ATTACH = 1`, etc.) before
    /// `AddressOfEntryPoint`, matching native Win64 PE loader startup order.
    #[cfg(all(windows, target_arch = "x86_64"))]
    pub fn execute_tls_callbacks(&self, reason: u32) -> Result<usize, AlError> {
        if !self.mapped.is_wx_finalized() {
            return Err(AlError::invalid_input(
                "runtime::runner",
                "W^X protections must be finalized before executing .tls callbacks",
            ));
        }
        let Some(tls) = &self.tls else {
            return Ok(0);
        };
        let _ = self.ensure_current_thread_static_tls();
        let dll_handle = self.mapped.base_addr();
        let img_end = dll_handle.saturating_add(self.mapped.image_size() as u64);
        let mut executed = 0usize;

        for &cb_va in &tls.callback_vas_rebased {
            if cb_va < dll_handle || cb_va >= img_end {
                return Err(AlError::invalid_input(
                    "runtime::runner",
                    format!("TLS callback VA 0x{cb_va:016x} outside mapped PE64 image"),
                ));
            }
            let cb_fn: extern "win64" fn(u64, u32, u64) = unsafe {
                std::mem::transmute::<usize, extern "win64" fn(u64, u32, u64)>(cb_va as usize)
            };
            cb_fn(dll_handle, reason, 0);
            executed += 1;

            let mut fields = BTreeMap::new();
            fields.insert("callback_va".to_owned(), TelemetryValue::U64(cb_va));
            fields.insert("reason".to_owned(), TelemetryValue::U64(u64::from(reason)));
            self.env.recorder.emit_event(
                SubsystemDomain::Loader,
                "runtime.execute_tls_callback",
                None,
                format!("Executed TLS callback #{executed} @ 0x{cb_va:016x} (reason={reason})"),
                fields,
            );
        }

        Ok(executed)
    }

    #[cfg(not(all(windows, target_arch = "x86_64")))]
    pub fn execute_tls_callbacks(&self, _reason: u32) -> Result<usize, AlError> {
        Err(AlError::new(
            ErrorKind::Unsupported,
            "runtime::runner",
            "native PE64 Win64 TLS callback execution requires Windows x86_64 host",
        ))
    }

    /// Runs `DLL_PROCESS_ATTACH` `.tls` callbacks (if present) and then executes `AddressOfEntryPoint`.
    pub fn execute_with_tls_callbacks(&self) -> Result<(usize, u64), AlError> {
        let cb_count = self.execute_tls_callbacks(1)?;
        let ret = self.execute_entry_point()?;
        Ok((cb_count, ret))
    }

    /// Lazily resolves a delay-load import slot (`.didat` IAT RVA) and patches the mapped
    /// writable `.didat` slot + `HMODULE` cache while keeping `W^X` enforced on `RX`/`RO` pages.
    pub fn resolve_delay_import_rva(
        &mut self,
        iat_slot_rva: u32,
    ) -> Result<DelayImportResolution, AlError> {
        if self.pe.delay_imports.is_empty() {
            return Err(AlError::invalid_input(
                "runtime::binder",
                "PE64 image contains no delay-load import descriptors",
            ));
        }

        let delay_descriptors = &self.pe.delay_imports;
        let (desc_ref, _, _) = al_loader::find_delay_import_slot(delay_descriptors, iat_slot_rva)
            .ok_or_else(|| {
            AlError::invalid_input(
                "runtime::binder",
                format!("delay IAT slot RVA 0x{iat_slot_rva:08x} not found"),
            )
        })?;
        let find_slot_section = |rva: u32| -> Result<al_loader::SectionHeader, AlError> {
            let slot_end = rva
                .checked_add(8)
                .ok_or_else(|| AlError::parse("runtime::binder", "delay-load slot RVA overflow"))?;
            self.pe
                .sections
                .iter()
                .find(|s| {
                    s.virtual_address
                        .checked_add(s.mapped_span())
                        .is_some_and(|sec_end| rva >= s.virtual_address && slot_end <= sec_end)
                })
                .cloned()
                .ok_or_else(|| {
                    AlError::parse(
                        "runtime::binder",
                        format!("delay-load slot RVA 0x{rva:08x} does not map into any PE section"),
                    )
                })
        };

        let iat_section = find_slot_section(iat_slot_rva)?;
        let hmod_section = if desc_ref.module_handle_rva != 0 {
            let sec = find_slot_section(desc_ref.module_handle_rva)?;
            if sec.virtual_address == iat_section.virtual_address {
                None
            } else {
                Some(sec)
            }
        } else {
            None
        };

        let checked_sec_bounds = |s: &al_loader::SectionHeader| -> Result<(usize, usize), AlError> {
            let start = s.virtual_address as usize;
            let len = s.mapped_span() as usize;
            let end = start.checked_add(len).ok_or_else(|| {
                AlError::parse("runtime::binder", "delay-load section span overflows usize")
            })?;
            if end > self.mapped.image_size() {
                return Err(AlError::parse(
                    "runtime::binder",
                    "delay-load section span exceeds mapped PE64 image size",
                ));
            }
            Ok((start, end))
        };

        let (iat_start, iat_end) = checked_sec_bounds(&iat_section)?;
        let hmod_bounds = match hmod_section.as_ref() {
            Some(sec) => Some(checked_sec_bounds(sec)?),
            None => None,
        };
        let stage_end = iat_end.max(hmod_bounds.map_or(0, |(_, end)| end));
        if stage_end > MAX_DELAY_IMPORT_STAGE_BYTES {
            return Err(AlError::parse(
                "runtime::binder",
                format!(
                    "delay-load staging size {stage_end} exceeds limit {MAX_DELAY_IMPORT_STAGE_BYTES}"
                ),
            ));
        }

        let mut stage = vec![0u8; stage_end];
        {
            let sec_len = iat_end - iat_start;
            let cur_rw = self
                .mapped
                .writable_section_mut_slice(iat_section.virtual_address, sec_len)?;
            stage
                .get_mut(iat_start..iat_end)
                .ok_or_else(|| {
                    AlError::parse(
                        "runtime::binder",
                        "delay-load IAT staging range out of bounds",
                    )
                })?
                .copy_from_slice(cur_rw);
        }
        if let (Some(ref sec), Some((sec_start, sec_end))) = (&hmod_section, hmod_bounds) {
            let sec_len = sec_end - sec_start;
            let cur_rw = self
                .mapped
                .writable_section_mut_slice(sec.virtual_address, sec_len)?;
            stage
                .get_mut(sec_start..sec_end)
                .ok_or_else(|| {
                    AlError::parse(
                        "runtime::binder",
                        "delay-load HMODULE staging range out of bounds",
                    )
                })?
                .copy_from_slice(cur_rw);
        }

        let dyn_loader = self.hle_context().dynamic_loader_handle();
        let res = resolve_delay_import(&mut stage, delay_descriptors, iat_slot_rva, |dll, sym| {
            dyn_loader.resolve_export_for_module(dll, sym)
        })?;

        {
            let sec_len = iat_end - iat_start;
            let cur_rw = self
                .mapped
                .writable_section_mut_slice(iat_section.virtual_address, sec_len)?;
            let src = stage.get(iat_start..iat_end).ok_or_else(|| {
                AlError::parse(
                    "runtime::binder",
                    "delay-load IAT commit range out of bounds",
                )
            })?;
            cur_rw.copy_from_slice(src);
        }
        if let (Some(ref sec), Some((sec_start, sec_end))) = (&hmod_section, hmod_bounds) {
            let sec_len = sec_end - sec_start;
            let cur_rw = self
                .mapped
                .writable_section_mut_slice(sec.virtual_address, sec_len)?;
            let src = stage.get(sec_start..sec_end).ok_or_else(|| {
                AlError::parse(
                    "runtime::binder",
                    "delay-load HMODULE commit range out of bounds",
                )
            })?;
            cur_rw.copy_from_slice(src);
        }

        self.env.recorder.record_hle_call(
            &res.dll_name,
            "DelayLoadResolve",
            HleCallDisposition::Handled,
        );
        Ok(res)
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
    // using post-relocation mapped bytes so relocated TLS pointers and callback tables are preserved.
    let tls_plan =
        parse_static_tls_from_mapped(mapped.as_slice(), &pe, actual_base, Some(&recorder))?;
    let (tls, per_thread_tls) = if let Some(plan) = tls_plan {
        let thread_slot_bytes = plan.total_slot_bytes();
        if thread_slot_bytes > MAX_STATIC_TLS_SLOT_BYTES {
            return Err(AlError::parse(
                "runtime::binder",
                format!(
                    "static TLS slot size {thread_slot_bytes} exceeds limit {MAX_STATIC_TLS_SLOT_BYTES} bytes"
                ),
            ));
        }
        let mgr = TlsSlotManager::new(plan.clone(), config.tls_index);
        {
            let slice = mapped.as_mut_slice()?;
            mgr.install_index_in_image(slice)?;
        }
        let initial_thread_slot = mgr.allocate_thread_slot();
        let callback_vas_rebased = plan
            .callback_rvas
            .iter()
            .map(|&rva| {
                actual_base.checked_add(u64::from(rva)).ok_or_else(|| {
                    AlError::parse(
                        "runtime::binder",
                        format!("TLS callback RVA 0x{rva:08x} overflows actual image base"),
                    )
                })
            })
            .collect::<Result<Vec<u64>, AlError>>()?;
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

    // 4. Construct thread-safe shared HLE runtime environment & bind IAT + Delay-IAT thunks
    let d3d12_com = if let Some(existing) = config.d3d12_com_bridge {
        existing
    } else {
        let (caps, budget) = if let Some(ref rhi) = config.rhi_device {
            (
                al_rhi::GraphicsDevice::capabilities(rhi).clone(),
                al_rhi::GraphicsDevice::query_memory_budget(rhi)?,
            )
        } else {
            let sim = SimulatedRhiDevice::vulkan_baseline(
                "AnotherLayer Runtime RHI Bridge",
                8 * 1024 * 1024 * 1024,
            );
            (
                al_rhi::GraphicsDevice::capabilities(&sim).clone(),
                al_rhi::GraphicsDevice::query_memory_budget(&sim)?,
            )
        };
        D3D12ComBridge::new(caps, budget, None, None, recorder.clone())?
    };

    let hle = Arc::new(Mutex::new(HleRuntimeContext::new(config.hle_config)?));
    let audio_input_com = {
        let mut hle_guard = hle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        d3d12_com.attach_threading(hle_guard.threading_handle());
        hle_guard.attach_d3d12_com_bridge(Arc::clone(&d3d12_com));
        let audio_input_com = config.audio_input_com_bridge.unwrap_or_else(|| {
            AudioInputComBridge::new(recorder.clone(), hle_guard.input_handle())
        });
        hle_guard.attach_audio_input_com_bridge(Arc::clone(&audio_input_com));
        hle_guard.dynamic_loader.register_guest_image(
            "guest.exe",
            actual_base,
            "C:\\Program Files\\AnotherLayer\\guest.exe",
        );
        hle_guard.sys_services.register_unwind_table(
            actual_base,
            u64::from(pe.optional.size_of_image),
            pdata_scan.runtime_functions.clone(),
        );
        audio_input_com
    };

    #[cfg(all(windows, target_arch = "x86_64"))]
    let (cmdline_a, cmdline_w) = {
        let hle_guard = hle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let cmd = hle_guard.sys_services.get_command_line(false, &recorder);
        let mut a: Vec<u8> = cmd.as_bytes().to_vec();
        a.push(0);
        let mut w: Vec<u16> = cmd.encode_utf16().collect();
        w.push(0);
        (
            Pin::new(a.into_boxed_slice()),
            Pin::new(w.into_boxed_slice()),
        )
    };

    let env = Arc::new(RuntimeEnv {
        hle,
        rhi: Arc::new(Mutex::new(config.rhi_device)),
        d3d12_com,
        audio_input_com,
        recorder,
        static_tls: per_thread_tls,
        #[cfg(all(windows, target_arch = "x86_64"))]
        cmdline_a,
        #[cfg(all(windows, target_arch = "x86_64"))]
        cmdline_w,
        #[cfg(all(windows, target_arch = "x86_64"))]
        pinned_pdata: Mutex::new(BTreeMap::new()),
    });

    let eager_symbols = pe
        .imports
        .iter()
        .try_fold(0usize, |acc, d| acc.checked_add(d.symbols.len()))
        .ok_or_else(|| AlError::parse("runtime::binder", "eager import symbol count overflow"))?;
    let delay_symbols = pe
        .delay_imports
        .iter()
        .try_fold(0usize, |acc, d| acc.checked_add(d.symbols.len()))
        .ok_or_else(|| AlError::parse("runtime::binder", "delay import symbol count overflow"))?;
    let total_symbols = eager_symbols
        .checked_add(delay_symbols)
        .ok_or_else(|| AlError::parse("runtime::binder", "total import symbol count overflow"))?;
    if total_symbols > MAX_BOUND_IMPORT_SYMBOLS {
        return Err(AlError::parse(
            "runtime::binder",
            format!("import symbol count {total_symbols} exceeds limit {MAX_BOUND_IMPORT_SYMBOLS}"),
        ));
    }
    let arena_bytes = total_symbols
        .max(1)
        .checked_mul(64)
        .ok_or_else(|| AlError::parse("runtime::binder", "IAT thunk arena size overflow"))?
        .max(4096);
    let mut slot_contexts_vec = Vec::with_capacity(total_symbols);
    let mut thunk_arena = ExecutableThunkArena::new(arena_bytes)?;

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
    for desc in &pe.delay_imports {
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
    let mut bound_iat = Vec::with_capacity(eager_symbols);

    {
        let mapped_slice = mapped.as_mut_slice()?;
        let dyn_loader = env
            .hle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .dynamic_loader_handle();
        let mut flat_idx = 0usize;
        for desc in &pe.imports {
            if desc.first_thunk_rva == 0 && !desc.symbols.is_empty() {
                return Err(AlError::parse(
                    "runtime::binder",
                    format!("import `{}` missing FirstThunk (IAT) RVA", desc.dll_name),
                ));
            }
            for (sym_idx, sym) in desc.symbols.iter().enumerate() {
                let slot_rva = u32::try_from(sym_idx)
                    .ok()
                    .and_then(|idx| idx.checked_mul(8))
                    .and_then(|off| desc.first_thunk_rva.checked_add(off))
                    .ok_or_else(|| {
                        AlError::parse(
                            "runtime::binder",
                            format!(
                                "IAT slot RVA overflow for `{}!{}`",
                                desc.dll_name, slot_contexts[flat_idx].symbol_name
                            ),
                        )
                    })?;
                let slot_off = slot_rva as usize;
                let slot_end = slot_off.checked_add(8).ok_or_else(|| {
                    AlError::parse("runtime::binder", "IAT slot offset overflows usize")
                })?;
                let slot_dst = mapped_slice.get_mut(slot_off..slot_end).ok_or_else(|| {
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

                register_thunk_export(&dyn_loader, &desc.dll_name, sym, thunk_addr);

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
        // Pre-build RX thunks for delay imports and register them in DynamicModuleRegistry
        // while keeping the `.didat` IAT untouched until lazily resolved.
        for desc in &pe.delay_imports {
            for sym in &desc.symbols {
                let ctx_ptr: *const IatSlotContext = &slot_contexts[flat_idx];
                let thunk_addr = emit_iat_thunk(&mut thunk_arena, ctx_ptr, flat_idx)?;
                register_thunk_export(&dyn_loader, &desc.dll_name, sym, thunk_addr);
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

fn register_thunk_export(
    dyn_loader: &DynamicModuleRegistry,
    dll_name: &str,
    sym: &ImportSymbol,
    thunk_addr: u64,
) {
    match sym {
        ImportSymbol::ByName { name, .. } => {
            dyn_loader.register_export(dll_name, name, thunk_addr, None);
        }
        ImportSymbol::ByOrdinal(ord) => {
            let sym_name = resolve_ordinal_symbol(dll_name, *ord)
                .map(str::to_owned)
                .unwrap_or_else(|| format!("#{ord}"));
            dyn_loader.register_export(dll_name, &sym_name, thunk_addr, Some(*ord));
        }
    }
}

fn find_exec_trampoline_cursor(pe: &Pe64Image, mapped: &[u8]) -> Option<u32> {
    const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
    let exec_sec = pe
        .sections
        .iter()
        .find(|s| (s.characteristics & IMAGE_SCN_MEM_EXECUTE) != 0)?;
    let start = exec_sec.virtual_address as usize;
    if start >= mapped.len() {
        return None;
    }
    let end = start
        .saturating_add(exec_sec.mapped_span() as usize)
        .min(mapped.len());
    if end <= start.checked_add(64)? {
        return None;
    }
    let slice = mapped.get(start..end)?;
    let mut run = 0usize;
    for (idx, &b) in slice.iter().enumerate() {
        if b == 0xCC || b == 0x00 {
            run += 1;
            if run >= 128 {
                let raw_rva = start.checked_add(idx)?.checked_add(1)?.checked_sub(run)?;
                // Reserve at least 16 bytes ahead of the stub cursor for short-jump relays.
                let aligned = raw_rva.checked_add(31)? & !15;
                if aligned.checked_add(96)? <= end {
                    return u32::try_from(aligned).ok();
                }
            }
        } else {
            run = 0;
        }
    }
    None
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn emit_iat_thunk_with_target(
    arena: &mut ExecutableThunkArena,
    slot_ctx: *const IatSlotContext,
    fn_addr: u64,
) -> Result<u64, AlError> {
    // Win64 ABI x86-64 trampoline preserving RCX, RDX, R8, R9, forwarding caller's
    // 5th stack argument (`[rsp + 0x70]` after `sub rsp, 0x48`) to `[rsp + 0x20]`,
    // and passing `slot_ctx` as the 6th argument in `[rsp + 0x28]`:
    //   sub rsp, 0x48                    ; 48 83 EC 48
    //   mov rax, qword ptr [rsp + 0x70]  ; 48 8B 44 24 70
    //   mov qword ptr [rsp + 0x20], rax  ; 48 89 44 24 20
    //   mov rax, imm64 (slot_ctx)        ; 48 B8 <8B>
    //   mov qword ptr [rsp + 0x28], rax  ; 48 89 44 24 28
    //   mov rax, imm64 (trampoline_fn)   ; 48 B8 <8B>
    //   call rax                         ; FF D0
    //   add rsp, 0x48                    ; 48 83 C4 48
    //   ret                              ; C3
    let ctx_addr = slot_ctx as usize as u64;
    let mut stub = Vec::with_capacity(46);
    stub.extend_from_slice(&[0x48, 0x83, 0xEC, 0x48]);
    stub.extend_from_slice(&[0x48, 0x8B, 0x44, 0x24, 0x70]);
    stub.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, 0x20]);
    stub.extend_from_slice(&[0x48, 0xB8]);
    stub.extend_from_slice(&ctx_addr.to_le_bytes());
    stub.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, 0x28]);
    stub.extend_from_slice(&[0x48, 0xB8]);
    stub.extend_from_slice(&fn_addr.to_le_bytes());
    stub.extend_from_slice(&[0xFF, 0xD0]);
    stub.extend_from_slice(&[0x48, 0x83, 0xC4, 0x48, 0xC3]);
    arena.emit_stub(&stub)
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn emit_iat_thunk(
    arena: &mut ExecutableThunkArena,
    slot_ctx: *const IatSlotContext,
    _flat_idx: usize,
) -> Result<u64, AlError> {
    emit_iat_thunk_with_target(
        arena,
        slot_ctx,
        al_iat_trampoline as *const () as usize as u64,
    )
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
    arg4: u64,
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
            arg4,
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
    use al_hle::{VfsFileAttributeData, VfsFindData};

    const MIN_VALID_USER_ADDR: u64 = 0x1_0000;
    const MAX_VALID_USER_ADDR: u64 = 0x0000_7FFF_FFFF_FFFF;

    #[inline]
    pub fn is_canonical_user_range(ptr_val: u64, len: usize) -> bool {
        if ptr_val < MIN_VALID_USER_ADDR {
            return false;
        }
        ptr_val
            .checked_add(len as u64)
            .is_some_and(|end| end <= MAX_VALID_USER_ADDR)
    }

    pub fn read_c_str(ptr_val: u64) -> Option<String> {
        if !is_canonical_user_range(ptr_val, 1) {
            return None;
        }
        let ptr = ptr_val as usize as *const u8;
        let mut bytes = Vec::new();
        for i in 0..4096usize {
            if !is_canonical_user_range(ptr_val, i + 1) {
                return None;
            }
            let b = unsafe { *ptr.add(i) };
            if b == 0 {
                return Some(String::from_utf8_lossy(&bytes).into_owned());
            }
            bytes.push(b);
        }
        None
    }

    pub fn read_utf16_str(ptr_val: u64) -> Option<String> {
        if !is_canonical_user_range(ptr_val, 2) {
            return None;
        }
        let ptr = ptr_val as usize as *const u16;
        let mut units = Vec::new();
        for i in 0..2048usize {
            if !is_canonical_user_range(ptr_val, (i + 1) * 2) {
                return None;
            }
            let u = unsafe { std::ptr::read_unaligned(ptr.add(i)) };
            if u == 0 {
                return Some(String::from_utf16_lossy(&units));
            }
            units.push(u);
        }
        None
    }

    pub fn read_u32(ptr_val: u64) -> Option<u32> {
        if !is_canonical_user_range(ptr_val, 4) {
            return None;
        }
        Some(unsafe { std::ptr::read_unaligned(ptr_val as usize as *const u32) })
    }

    pub fn write_u32(ptr_val: u64, val: u32) {
        if is_canonical_user_range(ptr_val, 4) {
            unsafe {
                std::ptr::write_unaligned(ptr_val as usize as *mut u32, val);
            }
        }
    }

    pub fn write_u64(ptr_val: u64, val: u64) {
        if is_canonical_user_range(ptr_val, 8) {
            unsafe {
                std::ptr::write_unaligned(ptr_val as usize as *mut u64, val);
            }
        }
    }

    pub fn copy_to_guest(ptr_val: u64, data: &[u8]) -> bool {
        if !is_canonical_user_range(ptr_val, data.len()) {
            return false;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr_val as usize as *mut u8, data.len());
        }
        true
    }

    pub fn guest_mut_slice<'a>(ptr_val: u64, len: usize) -> Option<&'a mut [u8]> {
        if len == 0 || len > 16 * 1024 * 1024 || !is_canonical_user_range(ptr_val, len) {
            return None;
        }
        Some(unsafe { std::slice::from_raw_parts_mut(ptr_val as usize as *mut u8, len) })
    }

    pub fn write_c_str_nul(ptr_val: u64, max_bytes: usize, value: &str) -> u32 {
        if max_bytes == 0 {
            return 0;
        }
        let raw = value.as_bytes();
        let copy_len = raw.len().min(max_bytes - 1);
        if !is_canonical_user_range(ptr_val, copy_len + 1) {
            return 0;
        }
        let dst = ptr_val as usize as *mut u8;
        unsafe {
            std::ptr::copy_nonoverlapping(raw.as_ptr(), dst, copy_len);
            *dst.add(copy_len) = 0;
        }
        u32::try_from(copy_len).unwrap_or(u32::MAX)
    }

    pub fn write_utf16_str_nul(ptr_val: u64, max_chars: usize, value: &str) -> u32 {
        if max_chars == 0 {
            return 0;
        }
        let units: Vec<u16> = value.encode_utf16().collect();
        let copy_chars = units.len().min(max_chars - 1);
        let Some(byte_len) = (copy_chars + 1).checked_mul(2) else {
            return 0;
        };
        if !is_canonical_user_range(ptr_val, byte_len) {
            return 0;
        }
        let dst = ptr_val as usize as *mut u8;
        unsafe {
            for (idx, &unit) in units[..copy_chars].iter().enumerate() {
                let le = unit.to_le_bytes();
                *dst.add(idx * 2) = le[0];
                *dst.add(idx * 2 + 1) = le[1];
            }
            *dst.add(copy_chars * 2) = 0;
            *dst.add(copy_chars * 2 + 1) = 0;
        }
        u32::try_from(copy_chars).unwrap_or(u32::MAX)
    }

    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/minwinbase/ns-minwinbase-win32_find_dataa
    pub fn write_win32_find_data_a(ptr_val: u64, data: &VfsFindData) -> bool {
        // WIN32_FIND_DATAA is 320 bytes on Win64 (`CHAR cFileName[260]` + `CHAR cAlternateFileName[14]`).
        let Some(buf) = guest_mut_slice(ptr_val, 320) else {
            return false;
        };
        buf.fill(0);
        buf[0..4].copy_from_slice(&data.file_attributes.to_le_bytes());
        buf[4..12].copy_from_slice(&data.creation_time_100ns.to_le_bytes());
        buf[12..20].copy_from_slice(&data.last_write_time_100ns.to_le_bytes());
        buf[20..28].copy_from_slice(&data.last_write_time_100ns.to_le_bytes());
        let hi = (data.file_size >> 32) as u32;
        let lo = data.file_size as u32;
        buf[28..32].copy_from_slice(&hi.to_le_bytes());
        buf[32..36].copy_from_slice(&lo.to_le_bytes());
        // cFileName starts at offset 44 (`[u8; 260]`), written directly into `buf` to avoid aliasing UB.
        let raw_name = data.file_name.as_bytes();
        let copy_len = raw_name.len().min(259);
        buf[44..44 + copy_len].copy_from_slice(&raw_name[..copy_len]);
        buf[44 + copy_len] = 0;
        true
    }

    pub fn write_win32_find_data_w(ptr_val: u64, data: &VfsFindData) -> bool {
        // WIN32_FIND_DATAW is 592 bytes on Win64.
        let Some(buf) = guest_mut_slice(ptr_val, 592) else {
            return false;
        };
        buf.fill(0);
        buf[0..4].copy_from_slice(&data.file_attributes.to_le_bytes());
        buf[4..12].copy_from_slice(&data.creation_time_100ns.to_le_bytes());
        buf[12..20].copy_from_slice(&data.last_write_time_100ns.to_le_bytes());
        buf[20..28].copy_from_slice(&data.last_write_time_100ns.to_le_bytes());
        let hi = (data.file_size >> 32) as u32;
        let lo = data.file_size as u32;
        buf[28..32].copy_from_slice(&hi.to_le_bytes());
        buf[32..36].copy_from_slice(&lo.to_le_bytes());
        // cFileName starts at offset 44 (`[u16; 260]`), written directly into `buf` to avoid aliasing UB.
        for (idx, unit) in data.file_name.encode_utf16().take(259).enumerate() {
            let off = 44 + idx * 2;
            buf[off..off + 2].copy_from_slice(&unit.to_le_bytes());
        }
        true
    }

    pub fn write_win32_file_attribute_data(ptr_val: u64, data: &VfsFileAttributeData) -> bool {
        let Some(buf) = guest_mut_slice(ptr_val, 36) else {
            return false;
        };
        buf[0..4].copy_from_slice(&data.file_attributes.to_le_bytes());
        buf[4..12].copy_from_slice(&data.creation_time_100ns.to_le_bytes());
        buf[12..20].copy_from_slice(&data.last_write_time_100ns.to_le_bytes());
        buf[20..28].copy_from_slice(&data.last_write_time_100ns.to_le_bytes());
        let hi = (data.file_size >> 32) as u32;
        let lo = data.file_size as u32;
        buf[28..32].copy_from_slice(&hi.to_le_bytes());
        buf[32..36].copy_from_slice(&lo.to_le_bytes());
        true
    }

    pub fn read_u64_slice(ptr_val: u64, count: usize) -> Option<Vec<u64>> {
        if count == 0 || count > 64 || !is_canonical_user_range(ptr_val, count * 8) {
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
    arg4: u64,
) -> Result<u64, AlError> {
    let _ = arg4;
    let symbol_name = resolve_import_symbol_name(dll_name, symbol_name);

    // Handle Win64 pointer-heavy or thread-spawning ABI shims cleanly.
    match symbol_name {
        "LoadLibraryA" | "LoadLibraryW" | "LoadLibraryExA" | "LoadLibraryExW" => {
            #[cfg(all(windows, target_arch = "x86_64"))]
            {
                let wide = symbol_name.ends_with('W');
                let Some(name) = (if wide {
                    win64_abi_mem::read_utf16_str(arg0)
                } else {
                    win64_abi_mem::read_c_str(arg0)
                }) else {
                    return Ok(0);
                };
                let loader = env
                    .hle
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .dynamic_loader_handle();
                return Ok(loader.load_library(&name, wide, &env.recorder).unwrap_or(0));
            }
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            {
                let _ = (arg0, arg1, arg2, arg3);
                return Ok(0);
            }
        }
        "GetModuleHandleA" | "GetModuleHandleW" => {
            #[cfg(all(windows, target_arch = "x86_64"))]
            {
                let wide = symbol_name.ends_with('W');
                let name = if arg0 == 0 {
                    None
                } else if wide {
                    win64_abi_mem::read_utf16_str(arg0)
                } else {
                    win64_abi_mem::read_c_str(arg0)
                };
                let loader = env
                    .hle
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .dynamic_loader_handle();
                return Ok(loader
                    .get_module_handle(name.as_deref(), wide, &env.recorder)
                    .unwrap_or(0));
            }
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            {
                return Ok(0);
            }
        }
        "GetProcAddress" => {
            #[cfg(all(windows, target_arch = "x86_64"))]
            {
                use al_hle::ProcLookup;
                let loader = env
                    .hle
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .dynamic_loader_handle();
                if arg1 <= 0xFFFF {
                    return Ok(loader
                        .get_proc_address(arg0, ProcLookup::Ordinal(arg1 as u16), &env.recorder)
                        .unwrap_or(0));
                }
                let Some(sym) = win64_abi_mem::read_c_str(arg1) else {
                    return Ok(0);
                };
                return Ok(loader
                    .get_proc_address(arg0, ProcLookup::Name(&sym), &env.recorder)
                    .unwrap_or(0));
            }
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            {
                return Ok(0);
            }
        }
        "FreeLibrary" => {
            let loader = env
                .hle
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .dynamic_loader_handle();
            return Ok(u64::from(loader.free_library(arg0, &env.recorder)));
        }
        "GetModuleFileNameW" | "GetModuleFileNameA" => {
            #[cfg(all(windows, target_arch = "x86_64"))]
            {
                let wide = symbol_name.ends_with('W');
                let loader = env
                    .hle
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .dynamic_loader_handle();
                let Ok(path) = loader.get_module_file_name(
                    if arg0 == 0 { None } else { Some(arg0) },
                    wide,
                    &env.recorder,
                ) else {
                    return Ok(0);
                };
                let written = if wide {
                    win64_abi_mem::write_utf16_str_nul(arg1, arg2 as usize, &path)
                } else {
                    win64_abi_mem::write_c_str_nul(arg1, arg2 as usize, &path)
                };
                return Ok(u64::from(written));
            }
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            {
                return Ok(0);
            }
        }
        "GetSystemInfo" | "GetNativeSystemInfo" => {
            #[cfg(all(windows, target_arch = "x86_64"))]
            {
                let sys = env
                    .hle
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .sys_services_handle();
                let bytes = sys.get_system_info(&env.recorder).to_win64_bytes();
                let _ = win64_abi_mem::copy_to_guest(arg0, &bytes);
                return Ok(0);
            }
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            {
                return Ok(0);
            }
        }
        "GetLogicalProcessorInformationEx" => {
            #[cfg(all(windows, target_arch = "x86_64"))]
            {
                use al_hle::LogicalProcessorRelation;
                let rel = match arg0 as u32 {
                    1 => LogicalProcessorRelation::NumaNode,
                    2 => LogicalProcessorRelation::Cache,
                    3 => LogicalProcessorRelation::ProcessorPackage,
                    4 => LogicalProcessorRelation::Group,
                    0xFFFF => LogicalProcessorRelation::All,
                    _ => LogicalProcessorRelation::ProcessorCore,
                };
                let sys = env
                    .hle
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .sys_services_handle();
                let bytes = sys
                    .get_logical_processor_information_ex(rel, &env.recorder)
                    .to_win64_bytes();
                let cap = win64_abi_mem::read_u32(arg2).unwrap_or(0) as usize;
                win64_abi_mem::write_u32(arg2, bytes.len() as u32);
                if cap >= bytes.len() && win64_abi_mem::copy_to_guest(arg1, &bytes) {
                    return Ok(1);
                }
                return Ok(0);
            }
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            {
                return Ok(0);
            }
        }
        "QueryPerformanceCounter" => {
            let sys = env
                .hle
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .sys_services_handle();
            let ticks = sys.query_performance_counter(&env.recorder);
            #[cfg(all(windows, target_arch = "x86_64"))]
            if win64_abi_mem::is_canonical_user_range(arg0, 8) {
                win64_abi_mem::write_u64(arg0, ticks);
                return Ok(1);
            }
            return Ok(ticks);
        }
        "QueryPerformanceFrequency" => {
            let sys = env
                .hle
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .sys_services_handle();
            let freq = sys.query_performance_frequency(&env.recorder);
            #[cfg(all(windows, target_arch = "x86_64"))]
            if win64_abi_mem::is_canonical_user_range(arg0, 8) {
                win64_abi_mem::write_u64(arg0, freq);
                return Ok(1);
            }
            return Ok(freq);
        }
        "GetSystemTimeAsFileTime" | "GetSystemTimePreciseAsFileTime" => {
            let sys = env
                .hle
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .sys_services_handle();
            let ft = if symbol_name == "GetSystemTimePreciseAsFileTime" {
                sys.get_system_time_precise_as_file_time(&env.recorder)
            } else {
                sys.get_system_time_as_file_time(&env.recorder)
            };
            #[cfg(all(windows, target_arch = "x86_64"))]
            if win64_abi_mem::is_canonical_user_range(arg0, 8) {
                win64_abi_mem::write_u64(arg0, ft);
                return Ok(0);
            }
            return Ok(ft);
        }
        "QueryThreadCycleTime" => {
            let sys = env
                .hle
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .sys_services_handle();
            let cycles = sys.query_thread_cycle_time(arg0, &env.recorder);
            #[cfg(all(windows, target_arch = "x86_64"))]
            if win64_abi_mem::is_canonical_user_range(arg1, 8) {
                win64_abi_mem::write_u64(arg1, cycles);
                return Ok(1);
            }
            return Ok(cycles);
        }
        "GetCurrentProcessorNumberEx" => {
            let sys = env
                .hle
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .sys_services_handle();
            let pn = sys.get_current_processor_number_ex(&env.recorder);
            #[cfg(all(windows, target_arch = "x86_64"))]
            if arg0 >= 0x10000 {
                let _ = win64_abi_mem::copy_to_guest(arg0, &pn.to_win64_bytes());
            }
            return Ok(u64::from(pn.number));
        }
        "OutputDebugStringA" | "OutputDebugStringW" => {
            let wide = symbol_name.ends_with('W');
            #[cfg(all(windows, target_arch = "x86_64"))]
            let msg = if wide {
                win64_abi_mem::read_utf16_str(arg0).unwrap_or_default()
            } else {
                win64_abi_mem::read_c_str(arg0).unwrap_or_default()
            };
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            let msg = String::new();
            let sys = env
                .hle
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .sys_services_handle();
            sys.output_debug_string(wide, &msg, &env.recorder);
            return Ok(0);
        }
        "SetThreadDescription" => {
            #[cfg(all(windows, target_arch = "x86_64"))]
            let desc = win64_abi_mem::read_utf16_str(arg1).unwrap_or_default();
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            let desc = String::new();
            let threading = env
                .hle
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .threading_handle();
            return Ok(
                match threading.set_thread_description(arg0, desc, &env.recorder) {
                    Ok(()) => 0,
                    Err(_) => al_hle::E_INVALIDARG as u64,
                },
            );
        }
        "GetCommandLineA" => {
            let sys = env
                .hle
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .sys_services_handle();
            let _ = sys.get_command_line(false, &env.recorder);
            #[cfg(all(windows, target_arch = "x86_64"))]
            {
                return Ok(env.cmdline_a.as_ptr() as usize as u64);
            }
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            {
                return Ok(0);
            }
        }
        "GetCommandLineW" => {
            let sys = env
                .hle
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .sys_services_handle();
            let _ = sys.get_command_line(true, &env.recorder);
            #[cfg(all(windows, target_arch = "x86_64"))]
            {
                return Ok(env.cmdline_w.as_ptr() as usize as u64);
            }
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            {
                return Ok(0);
            }
        }
        "GetEnvironmentVariableW" | "GetEnvironmentVariableA" => {
            #[cfg(all(windows, target_arch = "x86_64"))]
            {
                let wide = symbol_name.ends_with('W');
                let Some(var_name) = (if wide {
                    win64_abi_mem::read_utf16_str(arg0)
                } else {
                    win64_abi_mem::read_c_str(arg0)
                }) else {
                    return Ok(0);
                };
                let sys = env
                    .hle
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .sys_services_handle();
                let Some(val) = sys.get_environment_variable(&var_name, wide, &env.recorder) else {
                    return Ok(0);
                };
                // Spec: https://learn.microsoft.com/en-us/windows/win32/api/processenv/nf-processenv-getenvironmentvariablew
                // When buffer is NULL or too small, return required length including terminating NUL.
                let needed = if wide {
                    val.encode_utf16().count() + 1
                } else {
                    val.len() + 1
                };
                let cap = arg2 as usize;
                if arg1 < 0x10000 || cap < needed {
                    return Ok(needed as u64);
                }
                let written = if wide {
                    win64_abi_mem::write_utf16_str_nul(arg1, cap, &val)
                } else {
                    win64_abi_mem::write_c_str_nul(arg1, cap, &val)
                };
                return Ok(u64::from(written));
            }
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            {
                return Ok(0);
            }
        }
        "FlushInstructionCache" => {
            let sys = env
                .hle
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .sys_services_handle();
            return Ok(u64::from(sys.flush_instruction_cache(
                arg0,
                arg1,
                arg2 as usize,
                &env.recorder,
            )));
        }
        "FindFirstFileW" | "FindFirstFileA" => {
            #[cfg(all(windows, target_arch = "x86_64"))]
            {
                let wide = symbol_name.ends_with('W');
                let Some(pat) = (if wide {
                    win64_abi_mem::read_utf16_str(arg0)
                } else {
                    win64_abi_mem::read_c_str(arg0)
                }) else {
                    return Ok(u64::MAX);
                };
                let vfs = env
                    .hle
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .vfs_handle();
                return match vfs.find_first_file(&pat, wide, &env.recorder) {
                    Ok(Some((handle, data))) => {
                        let ok = if wide {
                            win64_abi_mem::write_win32_find_data_w(arg1, &data)
                        } else {
                            win64_abi_mem::write_win32_find_data_a(arg1, &data)
                        };
                        if ok {
                            Ok(handle.0)
                        } else {
                            let _ = vfs.find_close(handle, &env.recorder);
                            Ok(u64::MAX)
                        }
                    }
                    _ => Ok(u64::MAX),
                };
            }
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            {
                return Ok(u64::MAX);
            }
        }
        "FindNextFileW" | "FindNextFileA" => {
            #[cfg(all(windows, target_arch = "x86_64"))]
            {
                use al_hle::VfsFindHandle;
                let wide = symbol_name.ends_with('W');
                let vfs = env
                    .hle
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .vfs_handle();
                return match vfs.find_next_file(VfsFindHandle(arg0), wide, &env.recorder) {
                    Ok(Some(data)) => {
                        let ok = if wide {
                            win64_abi_mem::write_win32_find_data_w(arg1, &data)
                        } else {
                            win64_abi_mem::write_win32_find_data_a(arg1, &data)
                        };
                        Ok(u64::from(ok))
                    }
                    _ => Ok(0),
                };
            }
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            {
                return Ok(0);
            }
        }
        "FindClose" => {
            use al_hle::VfsFindHandle;
            let vfs = env
                .hle
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .vfs_handle();
            return Ok(u64::from(
                vfs.find_close(VfsFindHandle(arg0), &env.recorder),
            ));
        }
        "GetFileAttributesExW" | "GetFileAttributesExA" => {
            #[cfg(all(windows, target_arch = "x86_64"))]
            {
                let wide = symbol_name.ends_with('W');
                let Some(path) = (if wide {
                    win64_abi_mem::read_utf16_str(arg0)
                } else {
                    win64_abi_mem::read_c_str(arg0)
                }) else {
                    return Ok(0);
                };
                let vfs = env
                    .hle
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .vfs_handle();
                return match vfs.get_file_attributes_ex(&path, wide, &env.recorder) {
                    Ok(data) => Ok(u64::from(win64_abi_mem::write_win32_file_attribute_data(
                        arg2, &data,
                    ))),
                    Err(_) => Ok(0),
                };
            }
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            {
                return Ok(0);
            }
        }
        "BCryptGenRandom" => {
            #[cfg(all(windows, target_arch = "x86_64"))]
            {
                use al_hle::{bcrypt_gen_random, NTSTATUS_INVALID_PARAMETER};
                let Some(dst) = win64_abi_mem::guest_mut_slice(arg1, arg2 as usize) else {
                    return Ok(u64::from(NTSTATUS_INVALID_PARAMETER));
                };
                return Ok(u64::from(
                    bcrypt_gen_random(dst, &env.recorder).unwrap_or(NTSTATUS_INVALID_PARAMETER),
                ));
            }
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            {
                return Ok(0);
            }
        }
        "RtlLookupFunctionEntry" => {
            #[cfg(all(windows, target_arch = "x86_64"))]
            {
                let sys = env
                    .hle
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .sys_services_handle();
                let Some((image_base, rf)) = sys.rtl_lookup_function_entry(arg0, &env.recorder)
                else {
                    win64_abi_mem::write_u64(arg1, 0);
                    return Ok(0);
                };
                win64_abi_mem::write_u64(arg1, image_base);
                let key = (image_base, rf.begin_rva, rf.end_rva, rf.unwind_info_rva);
                let mut map = env
                    .pinned_pdata
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(existing) = map.get(&key) {
                    return Ok(existing.as_ptr() as usize as u64);
                }
                if map.len() >= MAX_BOUND_IMPORT_SYMBOLS {
                    return Ok(0);
                }
                let boxed = map
                    .entry(key)
                    .or_insert_with(|| Box::pin([rf.begin_rva, rf.end_rva, rf.unwind_info_rva]));
                return Ok(boxed.as_ptr() as usize as u64);
            }
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            {
                return Ok(0);
            }
        }
        "CreateDXGIFactory" | "CreateDXGIFactory1" => {
            #[cfg(all(windows, target_arch = "x86_64"))]
            if win64_abi_mem::is_canonical_user_range(arg1, 8) {
                let factory_ptr = env.d3d12_com.create_dxgi_factory4();
                win64_abi_mem::write_u64(arg1, factory_ptr as usize as u64);
                return Ok(0); // S_OK
            }
            let _ = arg0;
            let outcome = HleDispatchTable::dispatch_shared(
                &env.hle,
                Some(&env.rhi),
                dll_name,
                symbol_name,
                HleCallArgs::None,
                &env.recorder,
            )?;
            return Ok(match outcome.value {
                HleCallValue::DxgiFactory(f) => f.0,
                HleCallValue::U64(v) => v,
                _ => 0,
            });
        }
        "CreateDXGIFactory2" => {
            #[cfg(all(windows, target_arch = "x86_64"))]
            if win64_abi_mem::is_canonical_user_range(arg2, 8) {
                let factory_ptr = env.d3d12_com.create_dxgi_factory4();
                win64_abi_mem::write_u64(arg2, factory_ptr as usize as u64);
                return Ok(0); // S_OK
            }
            let _ = (arg0, arg1);
            let outcome = HleDispatchTable::dispatch_shared(
                &env.hle,
                Some(&env.rhi),
                dll_name,
                symbol_name,
                HleCallArgs::None,
                &env.recorder,
            )?;
            return Ok(match outcome.value {
                HleCallValue::DxgiFactory(f) => f.0,
                HleCallValue::U64(v) => v,
                _ => 0,
            });
        }
        "D3D12SerializeRootSignature" => {
            #[cfg(all(windows, target_arch = "x86_64"))]
            if win64_abi_mem::is_canonical_user_range(arg2, 8) {
                let blob_ptr = env.d3d12_com.serialize_root_signature_blob(arg1 as u32);
                win64_abi_mem::write_u64(arg2, blob_ptr as usize as u64);
                if win64_abi_mem::is_canonical_user_range(arg3, 8) {
                    win64_abi_mem::write_u64(arg3, 0);
                }
                return Ok(0); // S_OK
            }
            let _ = (arg0, arg1, arg3);
            let outcome = HleDispatchTable::dispatch_shared(
                &env.hle,
                Some(&env.rhi),
                dll_name,
                symbol_name,
                HleCallArgs::None,
                &env.recorder,
            )?;
            return Ok(match outcome.value {
                HleCallValue::U64(v) => v,
                _ => 0,
            });
        }
        "D3D12SerializeVersionedRootSignature" => {
            #[cfg(all(windows, target_arch = "x86_64"))]
            if win64_abi_mem::is_canonical_user_range(arg1, 8) {
                let blob_ptr = env.d3d12_com.serialize_root_signature_blob(1);
                win64_abi_mem::write_u64(arg1, blob_ptr as usize as u64);
                if win64_abi_mem::is_canonical_user_range(arg2, 8) {
                    win64_abi_mem::write_u64(arg2, 0);
                }
                return Ok(0); // S_OK
            }
            let _ = (arg0, arg2);
            let outcome = HleDispatchTable::dispatch_shared(
                &env.hle,
                Some(&env.rhi),
                dll_name,
                symbol_name,
                HleCallArgs::None,
                &env.recorder,
            )?;
            return Ok(match outcome.value {
                HleCallValue::U64(v) => v,
                _ => 0,
            });
        }
        "D3D12CreateDevice" | "D3D12CreateDeviceX" | "D3D12XboxCreateDevice" => {
            #[cfg(all(windows, target_arch = "x86_64"))]
            if win64_abi_mem::is_canonical_user_range(arg2, 16)
                && win64_abi_mem::is_canonical_user_range(arg3, 8)
            {
                let dev_ptr = env.d3d12_com.create_d3d12_device();
                win64_abi_mem::write_u64(arg3, dev_ptr as usize as u64);
                return Ok(0); // S_OK
            }
            let mut hle_guard = env
                .hle
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let rhi_guard = env
                .rhi
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let rhi_ref = rhi_guard.as_ref().ok_or_else(|| {
                AlError::invalid_input(
                    "runtime::binder",
                    "D3D12CreateDevice requires attached RHI GraphicsDevice",
                )
            })?;
            let dev = hle_guard
                .d3d12_create_device(rhi_ref as &dyn al_rhi::GraphicsDevice, &env.recorder)?;
            #[cfg(all(windows, target_arch = "x86_64"))]
            if arg3 >= 0x10000 {
                win64_abi_mem::write_u64(arg3, dev.0);
                return Ok(0); // S_OK
            }
            return Ok(dev.0);
        }
        "D3D12CreateCommandQueue" => {
            let dev = al_hle::D3D12DeviceHandle(arg0);
            let queue = HleDispatchTable::dispatch_shared(
                &env.hle,
                Some(&env.rhi),
                dll_name,
                symbol_name,
                HleCallArgs::D3D12CreateQueue {
                    device: dev,
                    kind: al_rhi::CommandQueueKind::Direct,
                    priority: 0,
                    label: "guest-pe64-direct".to_owned(),
                },
                &env.recorder,
            )?;
            let qid = match queue.value {
                HleCallValue::D3D12Queue(q) => q.0,
                _ => 0,
            };
            #[cfg(all(windows, target_arch = "x86_64"))]
            if arg3 >= 0x10000 {
                win64_abi_mem::write_u64(arg3, qid);
                return Ok(0);
            }
            return Ok(qid);
        }
        "D3D12CreateFence" => {
            let dev = al_hle::D3D12DeviceHandle(arg0);
            let fence = HleDispatchTable::dispatch_shared(
                &env.hle,
                Some(&env.rhi),
                dll_name,
                symbol_name,
                HleCallArgs::D3D12CreateFence {
                    device: dev,
                    initial_value: arg1,
                },
                &env.recorder,
            )?;
            let fid = match fence.value {
                HleCallValue::Fence(f) => f.0,
                _ => 0,
            };
            #[cfg(all(windows, target_arch = "x86_64"))]
            if arg3 >= 0x10000 {
                win64_abi_mem::write_u64(arg3, fid);
                return Ok(0);
            }
            return Ok(fid);
        }
        "XAudio2Create" => {
            let ptr_val = env.audio_input_com.alloc_xaudio2_com() as usize as u64;
            #[cfg(all(windows, target_arch = "x86_64"))]
            if win64_abi_mem::is_canonical_user_range(arg0, 8) {
                win64_abi_mem::write_u64(arg0, ptr_val);
                return Ok(0); // S_OK
            }
            return Ok(ptr_val);
        }
        "GameInputCreate" => {
            let ptr_val = env.audio_input_com.alloc_game_input_com() as usize as u64;
            #[cfg(all(windows, target_arch = "x86_64"))]
            if win64_abi_mem::is_canonical_user_range(arg0, 8) {
                win64_abi_mem::write_u64(arg0, ptr_val);
                return Ok(0); // S_OK
            }
            return Ok(ptr_val);
        }
        "GameInputGetCurrentReading" => {
            let outcome = HleDispatchTable::dispatch_shared(
                &env.hle,
                Some(&env.rhi),
                dll_name,
                symbol_name,
                HleCallArgs::XInputSlot {
                    user_index: 0,
                    flags: 0,
                },
                &env.recorder,
            )?;
            if let HleCallValue::GameInputReadingResult(Ok(reading)) = outcome.value {
                #[cfg(all(windows, target_arch = "x86_64"))]
                if arg3 >= 0x10000 {
                    win64_abi_mem::write_u64(arg3, reading.timestamp_us.max(1));
                }
                #[cfg(not(all(windows, target_arch = "x86_64")))]
                let _ = reading.timestamp_us;
                return Ok(0); // S_OK
            }
            return Ok(0x8000_4005u32 as u64);
        }
        "CreateThread" => {
            #[cfg(all(windows, target_arch = "x86_64"))]
            {
                if !win64_abi_mem::is_canonical_user_range(arg2, 1) {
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
                let req_len = (arg2 as usize).min(16 * 1024 * 1024);
                if req_len > 0 && !win64_abi_mem::is_canonical_user_range(arg1, req_len) {
                    return Ok(0);
                }
                let vfs = env
                    .hle
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .vfs_handle();
                return match vfs.read_file(VfsHandle(arg0), req_len, &env.recorder) {
                    Ok(bytes) => {
                        if !bytes.is_empty() && !win64_abi_mem::copy_to_guest(arg1, &bytes) {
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
                if !matches!(size, 1 | 2 | 4 | 8)
                    || !win64_abi_mem::is_canonical_user_range(arg0, size)
                    || !win64_abi_mem::is_canonical_user_range(arg1, size)
                {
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
                        let ptr = addr as usize as *const u8;
                        let aligned = ((addr as usize) & (dst.len() - 1)) == 0;
                        // SAFETY: Win64 guest ABI passes a canonical user-space address of `dst.len()` bytes.
                        // Use typed volatile loads only when naturally aligned; fall back to byte-wise
                        // volatile reads on unaligned guest pointers to avoid alignment UB.
                        unsafe {
                            if aligned {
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
                            } else {
                                for (i, byte) in dst.iter_mut().enumerate() {
                                    *byte = std::ptr::read_volatile(ptr.add(i));
                                }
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
        "VirtualProtect" => {
            // Spec: https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-virtualprotect
            // `lpflOldProtect` (arg3) is required; writes previous protection and returns BOOL.
            #[cfg(all(windows, target_arch = "x86_64"))]
            {
                if !win64_abi_mem::is_canonical_user_range(arg3, 4) {
                    return Ok(0);
                }
                let outcome = HleDispatchTable::dispatch_shared(
                    &env.hle,
                    Some(&env.rhi),
                    dll_name,
                    symbol_name,
                    HleCallArgs::VirtualProtect {
                        addr: arg0,
                        size: arg1,
                        new_protect: arg2 as u32,
                    },
                    &env.recorder,
                );
                return match outcome {
                    Ok(out) => {
                        let old_prot = match out.value {
                            HleCallValue::U32(v) => v,
                            _ => 0,
                        };
                        let _ = win64_abi_mem::copy_to_guest(arg3, &old_prot.to_le_bytes());
                        Ok(1)
                    }
                    Err(_) => Ok(0),
                };
            }
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            {
                let _ = arg3;
                HleCallArgs::VirtualProtect {
                    addr: arg0,
                    size: arg1,
                    new_protect: arg2 as u32,
                }
            }
        }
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
        "SetWaitableTimer" => {
            // Spec: https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-setwaitabletimer
            // `lpDueTime` (arg1) is `const LARGE_INTEGER*`, not a by-value i64.
            #[cfg(all(windows, target_arch = "x86_64"))]
            let due_time_100ns = if win64_abi_mem::is_canonical_user_range(arg1, 8) {
                unsafe { std::ptr::read_unaligned(arg1 as usize as *const i64) }
            } else {
                return Ok(0);
            };
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            let due_time_100ns = arg1 as i64;
            HleCallArgs::SetWaitableTimer {
                handle: arg0,
                due_time_100ns,
                period_ms: arg2 as i32,
            }
        }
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
        "InitOnceInitialize" => HleCallArgs::InitOnce {
            init_once_addr: arg0,
            flags: 0,
            context: 0,
        },
        "InitOnceBeginInitialize" => HleCallArgs::InitOnce {
            init_once_addr: arg0,
            flags: arg1 as u32,
            context: 0,
        },
        "InitOnceComplete" => HleCallArgs::InitOnce {
            init_once_addr: arg0,
            flags: arg1 as u32,
            context: arg2,
        },
        "GetThreadDescription" => HleCallArgs::Handle(arg0),
        "IsDebuggerPresent" => HleCallArgs::None,
        "WakeByAddressSingle" | "WakeByAddressAll" => HleCallArgs::Address(arg0),
        "CreateEventW" => HleCallArgs::CreateEvent {
            manual_reset: arg1 != 0,
            initial_state: arg2 != 0,
        },
        "SetEvent" | "ResetEvent" | "CloseHandle" | "DestroyWindow" => HleCallArgs::Handle(arg0),
        "ShowWindow" => HleCallArgs::ShowWindow {
            hwnd: arg0,
            cmd_show: arg1 as i32,
        },
        "SetLastError" => HleCallArgs::SetError(arg0 as u32),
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
        HleCallValue::IoCompletionPort(p) => p.0,
        HleCallValue::OverlappedRequest(r) => r.0,
        HleCallValue::InitOnceBegin(res) => u64::from(res.succeeded),
        HleCallValue::QueuedCompletionBatch(v) => u64::from(!v.is_empty()),
        HleCallValue::ProcessorNumber(pn) => u64::from(pn.number),
        _ => 0,
    })
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::{emit_iat_thunk_with_target, win64_abi_mem, ExecutableThunkArena, IatSlotContext};
    use al_hle::VfsFindData;
    use std::cell::RefCell;

    #[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
    struct CapturedWin64Call {
        arg0: u64,
        arg1: u64,
        arg2: u64,
        arg3: u64,
        arg4: u64,
        slot_ctx: usize,
    }

    thread_local! {
        static CAPTURED_CALL: RefCell<Option<CapturedWin64Call>> = const { RefCell::new(None) };
    }

    extern "win64" fn capture_trampoline(
        arg0: u64,
        arg1: u64,
        arg2: u64,
        arg3: u64,
        arg4: u64,
        slot_ctx: *const IatSlotContext,
    ) -> u64 {
        CAPTURED_CALL.with(|cell| {
            *cell.borrow_mut() = Some(CapturedWin64Call {
                arg0,
                arg1,
                arg2,
                arg3,
                arg4,
                slot_ctx: slot_ctx as usize,
            });
        });
        0xDEAD_BEEF_CAFE_BABEu64
    }

    #[test]
    fn win64_iat_thunk_preserves_fifth_stack_argument_and_slot_ctx() {
        let mut arena = ExecutableThunkArena::new(4096).expect("allocate thunk arena");
        let dummy: u64 = 0x1234_5678_9ABC_DEF0;
        let expected_ctx = std::ptr::from_ref(&dummy).cast::<IatSlotContext>();
        let thunk_addr = emit_iat_thunk_with_target(
            &mut arena,
            expected_ctx,
            capture_trampoline as *const () as usize as u64,
        )
        .expect("emit Win64 IAT thunk");
        arena.finalize_rx().expect("finalize W^X RX arena");

        let guest_fn: extern "win64" fn(u64, u64, u64, u64, u64) -> u64 = unsafe {
            std::mem::transmute::<usize, extern "win64" fn(u64, u64, u64, u64, u64) -> u64>(
                thunk_addr as usize,
            )
        };
        let ret = guest_fn(
            0x1111_0000_0000_0001,
            0x2222_0000_0000_0002,
            0x3333_0000_0000_0003,
            0x4444_0000_0000_0004,
            0x5555_0000_0000_0005,
        );
        assert_eq!(ret, 0xDEAD_BEEF_CAFE_BABEu64);

        let captured = CAPTURED_CALL.with(|cell| cell.borrow_mut().take()).unwrap();
        assert_eq!(
            captured,
            CapturedWin64Call {
                arg0: 0x1111_0000_0000_0001,
                arg1: 0x2222_0000_0000_0002,
                arg2: 0x3333_0000_0000_0003,
                arg3: 0x4444_0000_0000_0004,
                arg4: 0x5555_0000_0000_0005,
                slot_ctx: expected_ctx as usize,
            }
        );
    }

    #[test]
    fn write_win32_find_data_a_is_320_bytes_and_does_not_overflow() {
        let mut buf = [0xAAu8; 640];
        let data = VfsFindData {
            file_name: "shader.dxil".to_owned(),
            file_size: 0x0000_0001_0000_1234,
            file_attributes: 0x20,
            creation_time_100ns: 100,
            last_write_time_100ns: 200,
        };
        assert!(win64_abi_mem::write_win32_find_data_a(
            buf.as_mut_ptr() as usize as u64,
            &data,
        ));
        assert_eq!(u32::from_le_bytes(buf[0..4].try_into().unwrap()), 0x20);
        assert_eq!(u32::from_le_bytes(buf[28..32].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(buf[32..36].try_into().unwrap()), 0x1234);
        assert_eq!(&buf[44..56], b"shader.dxil\0");
        // Canary bytes past the 320-byte WIN32_FIND_DATAA struct must remain untouched.
        assert!(buf[320..].iter().all(|&b| b == 0xAA));
    }

    #[test]
    fn win64_abi_mem_handles_unaligned_utf16_and_find_data_w_safely() {
        // Use an odd-aligned offset (+1) to verify read/write_utf16_str_nul never trigger alignment UB.
        let mut backing = [0x55u8; 128];
        let odd_addr = (backing.as_mut_ptr() as usize as u64) + 1;
        let written = win64_abi_mem::write_utf16_str_nul(odd_addr, 32, "hello_utf16");
        assert_eq!(written, 11);
        assert_eq!(
            win64_abi_mem::read_utf16_str(odd_addr).as_deref(),
            Some("hello_utf16")
        );

        let mut find_w = [0xBBu8; 640];
        let data = VfsFindData {
            file_name: "wide_test.bin".to_owned(),
            file_size: 0x0000_0002_0000_0040,
            file_attributes: 0x20,
            creation_time_100ns: 10,
            last_write_time_100ns: 20,
        };
        assert!(win64_abi_mem::write_win32_find_data_w(
            find_w.as_mut_ptr() as usize as u64,
            &data,
        ));
        assert_eq!(
            win64_abi_mem::read_utf16_str((find_w.as_ptr() as usize as u64) + 44).as_deref(),
            Some("wide_test.bin")
        );
        assert!(find_w[592..].iter().all(|&b| b == 0xBB));
    }
}
