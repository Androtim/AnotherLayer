//! PE64 image binder: `.reloc` base relocation, static TLS setup, eager `.pdata`
//! AMD-ISA patching, `W^X` protection locking, and live IAT -> `rexs-hle` trampolines.
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format
// Spec: https://learn.microsoft.com/en-us/cpp/build/x64-calling-convention

use crate::mapper::{ExecutableThunkArena, MappedPe64Image};
use rexs_core::{
    ErrorKind, FlightRecorder, HleCallDisposition, RexsError, SubsystemDomain, TelemetryValue,
};
use rexs_hle::{
    classify_import, HleCallArgs, HleCallValue, HleDispatchTable, HleRuntimeConfig,
    HleRuntimeContext, ImportResolution, SimulatedRhiDevice, XSystemDeviceType,
};
use rexs_loader::{
    apply_base_relocations, parse_base_relocations, parse_static_tls,
    rewrite_amd_isa_in_mapped_image, scan_pdata_amd_isa, ImportSymbol, IsaRewritePlan,
    PdataIsaScanReport, Pe64Image, RelocationApplyReport, TlsSlotManager,
};
use rexs_rhi::GraphicsDevice;
use std::collections::BTreeMap;

/// Configuration for binding and preparing a PE64 image for execution.
#[derive(Debug, Clone)]
pub struct RuntimeBindConfig {
    /// Optional explicit RVA inside `.text` where AMD-ISA lowering stubs are written.
    /// If `None`, the binder automatically locates `0xCC`/`0x90` slack in executable sections.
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
                "ReXS Runtime RHI Bridge",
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
    pub amd_isa_rewritten: u64,
    pub native_executed: bool,
    pub entry_return_value: u64,
}

struct RuntimeEnv {
    hle: HleRuntimeContext,
    rhi: Option<SimulatedRhiDevice>,
    recorder: FlightRecorder,
}

struct IatSlotContext {
    dll_name: String,
    symbol_name: String,
    resolution: ImportResolution,
    #[cfg_attr(
        not(all(target_os = "windows", target_arch = "x86_64")),
        allow(dead_code)
    )]
    env_ptr: *mut RuntimeEnv,
}

/// Complete bound & `W^X`-protected PE64 runtime ready for native x86-64 execution (Windows)
/// or IAT dispatch verification (all platforms).
pub struct Pe64Runtime {
    pub pe: Pe64Image,
    pub mapped: MappedPe64Image,
    pub reloc_report: RelocationApplyReport,
    pub tls: Option<BoundTlsState>,
    pub pdata_scan: PdataIsaScanReport,
    pub isa_rewrite_plan: IsaRewritePlan,
    pub bound_iat: Vec<BoundIatEntry>,
    _thunk_arena: ExecutableThunkArena,
    _slot_contexts: Box<[IatSlotContext]>,
    env: Box<RuntimeEnv>,
}

/// Backwards-compatible alias for the bound PE64 runtime state.
pub type BoundPe64Image = Pe64Runtime;

impl Pe64Runtime {
    /// Returns a reference to the attached `FlightRecorder`.
    #[must_use]
    pub fn recorder(&self) -> &FlightRecorder {
        &self.env.recorder
    }

    /// Returns a reference to the stateful `HleRuntimeContext`.
    #[must_use]
    pub fn hle_context(&self) -> &HleRuntimeContext {
        &self.env.hle
    }

    /// Invokes a bound IAT symbol directly through `HleDispatchTable` (useful on non-Windows
    /// CI runners and for unit-testing IAT dispatch without jumping into native x86-64 code).
    pub fn invoke_iat_symbol(
        &mut self,
        symbol_name: &str,
        arg0: u64,
        arg1: u64,
        arg2: u64,
        arg3: u64,
    ) -> Result<u64, RexsError> {
        let entry = self
            .bound_iat
            .iter()
            .find(|e| e.symbol_name == symbol_name)
            .ok_or_else(|| {
                RexsError::invalid_input(
                    "runtime::binder",
                    format!("IAT symbol `{symbol_name}` not found in bound table"),
                )
            })?
            .clone();
        dispatch_iat_call(
            &mut self.env,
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
    /// on Windows `x86_64` (requires `W^X` protections finalized).
    #[cfg(all(windows, target_arch = "x86_64"))]
    pub fn execute_entry_point(&mut self) -> Result<u64, RexsError> {
        if !self.mapped.is_wx_finalized() {
            return Err(RexsError::invalid_input(
                "runtime::runner",
                "W^X protections must be finalized before executing PE64 entry point",
            ));
        }
        let entry_addr = self.mapped.entry_point_addr().ok_or_else(|| {
            RexsError::invalid_input(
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
    /// Win64 execution while keeping all mapping, relocation, TLS, `.pdata`, and IAT binding active.
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    pub fn execute_entry_point(&mut self) -> Result<u64, RexsError> {
        Err(RexsError::new(
            ErrorKind::Unsupported,
            "runtime::runner",
            "native PE64 Win64 entry-point execution requires Windows x86_64 host",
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
            amd_isa_rewritten: self.isa_rewrite_plan.rewritten_inline_or_trampoline,
            native_executed,
            entry_return_value,
        }
    }
}

/// Parses, maps, relocates, initializes static TLS, eagerly patches `.pdata` AMD-ISA sites,
/// binds IAT slots to `rexs-hle` trampolines, and enforces `W^X` page protections.
pub fn bind_and_prepare_pe64(
    pe_bytes: &[u8],
    config: RuntimeBindConfig,
    recorder: FlightRecorder,
) -> Result<Pe64Runtime, RexsError> {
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

    // 2. Initialize static TLS template, zero-fill slot, and collect callback RVAs
    let tls_plan = parse_static_tls(pe_bytes, &pe, Some(&recorder))?;
    let tls = if let Some(plan) = tls_plan {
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
        Some(BoundTlsState {
            tls_index: config.tls_index,
            template_bytes: plan.template_data.clone(),
            zero_fill_bytes: plan.zero_fill_bytes,
            thread_slot_bytes: plan.total_slot_bytes(),
            callback_rvas: plan.callback_rvas,
            callback_vas_rebased,
            initial_thread_slot,
        })
    } else {
        None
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

    // 4. Construct pinned HLE runtime environment & bind IAT slots
    let hle = HleRuntimeContext::new(config.hle_config)?;
    let mut env = Box::new(RuntimeEnv {
        hle,
        rhi: config.rhi_device,
        recorder,
    });
    let env_ptr: *mut RuntimeEnv = &mut *env;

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
                env_ptr,
            });
        }
    }
    let mut slot_contexts = slot_contexts_vec.into_boxed_slice();
    let mut bound_iat = Vec::with_capacity(total_symbols);

    {
        let mapped_slice = mapped.as_mut_slice()?;
        let mut flat_idx = 0usize;
        for desc in &pe.imports {
            if desc.first_thunk_rva == 0 && !desc.symbols.is_empty() {
                return Err(RexsError::parse(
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
                        RexsError::parse(
                            "runtime::binder",
                            format!(
                                "IAT slot RVA 0x{slot_rva:08x} for `{}!{}` out of image bounds",
                                desc.dll_name, slot_contexts[flat_idx].symbol_name
                            ),
                        )
                    })?;

                let ctx_ptr: *mut IatSlotContext = &mut slot_contexts[flat_idx];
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
        env.recorder.emit_event(
            SubsystemDomain::Loader,
            "runtime.bind_complete",
            None,
            format!(
                "Bound PE64 image (IAT slots={}, relocs={}, amd_isa_rewritten={}, W^X=true)",
                bound_iat.len(),
                reloc_report.applied_total,
                isa_rewrite_plan.rewritten_inline_or_trampoline
            ),
            fields,
        );
    }

    Ok(Pe64Runtime {
        pe,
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
    // Look for a contiguous >= 128-byte 0xCC or 0x00 slack tail inside the executable section.
    let slice = &mapped[start..end];
    let mut run = 0usize;
    for (idx, &b) in slice.iter().enumerate() {
        if b == 0xCC || b == 0x00 {
            run += 1;
            if run >= 128 {
                let raw_rva = start + idx + 1 - run;
                let aligned = (raw_rva + 15) & !15;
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
    slot_ctx: *mut IatSlotContext,
    _flat_idx: usize,
) -> Result<u64, RexsError> {
    // Win64 ABI x86-64 trampoline preserving RCX, RDX, R8, R9 and forwarding `slot_ctx`
    // as the 5th stack argument `[rsp + 0x20]` to `rexs_iat_trampoline`:
    //   mov rax, imm64 (slot_ctx)         ; 48 B8 <8B>
    //   sub rsp, 0x38                     ; 48 83 EC 38
    //   mov qword ptr [rsp + 0x20], rax   ; 48 89 44 24 20
    //   mov rax, imm64 (trampoline_fn)    ; 48 B8 <8B>
    //   call rax                          ; FF D0
    //   add rsp, 0x38                     ; 48 83 C4 38
    //   ret                               ; C3
    let fn_addr = rexs_iat_trampoline as *const () as usize as u64;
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
    _slot_ctx: *mut IatSlotContext,
    flat_idx: usize,
) -> Result<u64, RexsError> {
    // Emit a deterministic placeholder marker in the arena and return a synthetic handle.
    let _ = arena.emit_stub(&[0xCC; 16])?;
    Ok(0x7F00_0000_0000_0000 | (flat_idx as u64))
}

#[cfg(all(windows, target_arch = "x86_64"))]
extern "win64" fn rexs_iat_trampoline(
    arg0: u64,
    arg1: u64,
    arg2: u64,
    arg3: u64,
    slot_ctx: *mut IatSlotContext,
) -> u64 {
    if slot_ctx.is_null() {
        return 0;
    }
    unsafe {
        let slot = &*slot_ctx;
        if slot.env_ptr.is_null() {
            return 0;
        }
        let env = &mut *slot.env_ptr;
        dispatch_iat_call(
            env,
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

#[allow(clippy::too_many_arguments)]
fn dispatch_iat_call(
    env: &mut RuntimeEnv,
    dll_name: &str,
    symbol_name: &str,
    resolution: ImportResolution,
    arg0: u64,
    arg1: u64,
    arg2: u64,
    _arg3: u64,
) -> Result<u64, RexsError> {
    let args = match symbol_name {
        "XMemAlloc" | "XMemAllocDefault" | "VirtualAlloc" => HleCallArgs::Alloc {
            size: arg0.max(4096),
            alignment: arg1.max(4096),
            tag: arg2,
        },
        "XMemFree" | "XMemFreeDefault" | "VirtualFree" => HleCallArgs::Free { addr: arg0 },
        _ => HleCallArgs::None,
    };

    let rhi_ref: Option<&mut dyn GraphicsDevice> =
        env.rhi.as_mut().map(|dev| dev as &mut dyn GraphicsDevice);

    let outcome = HleDispatchTable::dispatch(
        &mut env.hle,
        rhi_ref,
        dll_name,
        symbol_name,
        args,
        &env.recorder,
    )?;

    if outcome.disposition == HleCallDisposition::Unhandled
        && resolution == ImportResolution::Unsupported
    {
        return Err(RexsError::new(
            ErrorKind::Unsupported,
            "runtime::binder",
            format!("unhandled IAT call {dll_name}!{symbol_name}"),
        ));
    }

    Ok(match outcome.value {
        HleCallValue::Unit => 0,
        HleCallValue::U32(v) => u64::from(v),
        HleCallValue::U64(v) => v,
        HleCallValue::DeviceType(dt) => device_type_code(dt),
        HleCallValue::TitleMemory(tm) => tm.available_bytes,
        HleCallValue::TaskQueue(q) => q.0,
        HleCallValue::AsyncId(id) => id.0,
        HleCallValue::DxgiFactory(f) => f.0,
        HleCallValue::D3D12Device(d) => d.0,
        HleCallValue::D3D12Queue(q) => q.0,
        HleCallValue::Fence(f) => f.0,
        HleCallValue::DStorageFactory(f) => f.0,
        HleCallValue::DStorageQueue(q) => q.0,
        _ => 0,
    })
}
