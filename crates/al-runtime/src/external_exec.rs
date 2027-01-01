//! External compiled PE64 binary inspector, Hybrid HLE + Audited Win64 binder,
//! and isolated native x86-64 execution runner (`al-run --exec <path.exe>`).
//!
//! Maps real external PE64 executables from disk using `al-loader` with strict `W^X`
//! section protections (never `RWX`), full `.reloc` ASLR relocations, `api-ms-win-*`
//! API-Set forwarding, static `.tls` + `gs:[0x58]` + `.tls` callbacks, `.pdata`
//! `RtlAddFunctionTable` SEH registration, and eager AMD-ISA scan/rewrite.
//!
//! Imports are bound through a **Hybrid HLE + Audited Win64 Binder**:
//! - Compatibility-layer DLLs/symbols (`d3d12.dll`, `dxgi.dll`, `xaudio2_9.dll`,
//!   `gameinput.dll`, `xinput1_4.dll`, `ws2_32.dll`, `bcrypt.dll`, plus loader/module,
//!   command-line, SEH, thread-TLS, and `ExitProcess` hooks in `kernel32.dll` / `msvcrt.dll`)
//!   execute through `AnotherLayer` HLE shims with lossless `FlightRecorder` telemetry.
//! - Remaining standard OS and CRT runtime symbols resolve cleanly via audited host
//!   `LoadLibraryW` + `GetProcAddress` forwarding on Windows (wrapped with lock-free
//!   call counters for functions and direct IAT binding for data/context exports), and
//!   cross-platform inspection/audit mode on non-Windows hosts.

use crate::diagnostics::{
    pe_arch_diagnostic, redact_and_sanitize_diagnostic, GuestFaultDiagnostic, MissingImportSummary,
};
use crate::mapper::PageProtection;
use crate::plugin_loader::PluginRegistry;
use al_core::{
    build_info, sanitize_label, AlError, ErrorKind, FlightRecorder, HostCpuFeatures,
    ProvenanceMetadata, RunKind, TelemetrySnapshot,
};
use al_hle::{audit_imports, classify_import, resolve_ordinal_symbol, ImportResolution};
use al_loader::{
    canonical_module_name, is_api_set_name, parse_base_relocations, parse_static_tls,
    scan_pdata_amd_isa, ImportSymbol, Pe64Image,
};
use al_rhi::{ExecCacheStats, LiveSwapchainMetrics};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Execution configuration for loading and running an external PE64 binary.
#[derive(Debug, Clone)]
pub struct ExternalExecConfig {
    /// Guest CLI arguments passed after the guest executable name.
    pub guest_args: Vec<String>,
    /// Attach live Vulkan 1.4 hardware device (when false, uses `SimulatedRhiDevice`).
    pub live_gpu: bool,
    /// Diagnostic flag: pass `d3d12.dll`/`dxgi.dll` straight to host OS instead of `D3D12ComBridge`.
    pub host_dx_passthrough: bool,
    /// Optional present-frame cap: posts `WM_CLOSE` to a guest Win32 swapchain window after `N`
    /// `IDXGISwapChain::Present` calls so interactive windowed apps exit cleanly.
    pub max_present_frames: Option<u64>,
    /// Optional PNG capture path written from the final presented Vulkan swapchain frame.
    pub capture_present_png: Option<PathBuf>,
}

impl Default for ExternalExecConfig {
    fn default() -> Self {
        Self {
            guest_args: Vec::new(),
            live_gpu: true,
            host_dx_passthrough: false,
            max_present_frames: None,
            capture_present_png: None,
        }
    }
}

/// How an external PE64 symbol is resolved by the Hybrid HLE + Audited Win64 binder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExternalSymbolBindingKind {
    HleIntercepted,
    HostForwardedFunc,
    HostForwardedData,
    PluginProvided,
    HleStubbed,
    Unresolved,
}

impl ExternalSymbolBindingKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HleIntercepted => "hle_intercepted",
            Self::HostForwardedFunc => "host_forwarded_func",
            Self::HostForwardedData => "host_forwarded_data",
            Self::PluginProvided => "plugin_provided",
            Self::HleStubbed => "hle_stubbed",
            Self::Unresolved => "unresolved",
        }
    }
}

/// Binding plan entry for one imported symbol.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalSymbolBinding {
    pub dll_name: String,
    pub canonical_dll: String,
    pub symbol_name: String,
    pub iat_slot_rva: u32,
    pub kind: ExternalSymbolBindingKind,
}

/// Per-DLL breakdown in an external PE64 inspection report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalDllAudit {
    pub dll_name: String,
    pub canonical_dll: String,
    pub is_api_set: bool,
    pub total_symbols: usize,
    pub hle_intercepted: usize,
    pub host_forwarded: usize,
    pub hle_stubbed: usize,
    pub unresolved: usize,
    pub symbols: Vec<ExternalSymbolBinding>,
}

/// Section `W^X` audit summary for an external PE64 binary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalSectionInfo {
    pub name: String,
    pub virtual_address: u32,
    pub virtual_size: u32,
    pub protection: PageProtection,
}

/// Complete cross-platform PE64 compatibility & binding audit (non-executing).
#[derive(Debug, Clone)]
pub struct ExternalPe64Inspection {
    pub binary_name: String,
    pub image_bytes: usize,
    pub preferred_base: u64,
    pub entry_point_rva: u32,
    pub size_of_image: u32,
    pub subsystem: u16,
    pub dll_characteristics: u16,
    pub dynamic_base: bool,
    pub nx_compat: bool,
    pub high_entropy_va: bool,
    pub sections: Vec<ExternalSectionInfo>,
    pub reloc_blocks: usize,
    pub reloc_entries: usize,
    pub tls_template_bytes: usize,
    pub tls_zero_fill_bytes: u32,
    pub tls_callback_count: usize,
    pub pdata_functions: usize,
    pub amd_isa_decoded_insns: u64,
    pub amd_isa_sites: usize,
    pub total_imports: usize,
    pub hle_intercepted_imports: usize,
    pub host_forwarded_imports: usize,
    pub hle_stubbed_imports: usize,
    pub unresolved_imports: usize,
    pub linux_hle_handled_imports: usize,
    pub linux_unresolved_imports: usize,
    pub linux_unresolved_symbols: Vec<String>,
    pub per_dll: Vec<ExternalDllAudit>,
}

impl ExternalPe64Inspection {
    /// Returns a deduplicated, DLL-grouped summary of Linux HLE unresolved imports.
    #[must_use]
    pub fn missing_import_summary(&self) -> MissingImportSummary {
        MissingImportSummary::from_raw_entries(&self.linux_unresolved_symbols)
    }

    /// Formats a clear plain-text report suitable for `al-run --exec ... --inspect-only`.
    #[must_use]
    pub fn format_summary(&self) -> String {
        let mut out = String::with_capacity(2048);
        let _ = writeln!(
            out,
            "AnotherLayer External PE64 Compatibility Audit: {} ({} bytes)",
            self.binary_name, self.image_bytes
        );
        let _ = writeln!(
            out,
            "  Headers: ImageBase=0x{:016x} EntryRVA=0x{:08x} SizeOfImage=0x{:x} Subsystem={} ASLR={} NX={} HighEntropy={}",
            self.preferred_base,
            self.entry_point_rva,
            self.size_of_image,
            self.subsystem,
            self.dynamic_base,
            self.nx_compat,
            self.high_entropy_va
        );
        let _ = writeln!(
            out,
            "  Sections ({}): {}",
            self.sections.len(),
            self.sections
                .iter()
                .map(|s| format!("{}:{}", s.name, s.protection.as_str()))
                .collect::<Vec<_>>()
                .join(" ")
        );
        let _ = writeln!(
            out,
            "  Relocs: {} blocks, {} entries | TLS: {} B template + {} B zero-fill ({} callbacks)",
            self.reloc_blocks,
            self.reloc_entries,
            self.tls_template_bytes,
            self.tls_zero_fill_bytes,
            self.tls_callback_count
        );
        let _ = writeln!(
            out,
            "  .pdata SEH & AMD-ISA: {} functions, {} decoded insns, {} AMD-only rewrite sites",
            self.pdata_functions, self.amd_isa_decoded_insns, self.amd_isa_sites
        );
        let _ = writeln!(
            out,
            "  Imports ({} DLLs, {} symbols): hle_intercepted={} host_forwarded={} hle_stubbed={} unresolved={}",
            self.per_dll.len(),
            self.total_imports,
            self.hle_intercepted_imports,
            self.host_forwarded_imports,
            self.hle_stubbed_imports,
            self.unresolved_imports
        );
        let _ = writeln!(
            out,
            "  Linux HLE Import Coverage: handled={}/{} unresolved={}",
            self.linux_hle_handled_imports, self.total_imports, self.linux_unresolved_imports
        );
        if !self.linux_unresolved_symbols.is_empty() {
            let preview: Vec<&str> = self
                .linux_unresolved_symbols
                .iter()
                .take(12)
                .map(String::as_str)
                .collect();
            let suffix = if self.linux_unresolved_symbols.len() > 12 {
                " ..."
            } else {
                ""
            };
            let _ = writeln!(
                out,
                "    Linux unresolved sample: {}{}",
                preview.join(", "),
                suffix
            );
        }
        for dll in &self.per_dll {
            let api_tag = if dll.is_api_set {
                format!(" -> {}", dll.canonical_dll)
            } else {
                String::new()
            };
            let _ = writeln!(
                out,
                "    {:<34}{} total={:<3} hle={:<2} host={:<3} stub={:<2} unresolved={}",
                dll.dll_name,
                api_tag,
                dll.total_symbols,
                dll.hle_intercepted,
                dll.host_forwarded,
                dll.hle_stubbed,
                dll.unresolved
            );
        }
        out
    }

    /// Serializes a path-sanitized JSON inspection report.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(2048);
        out.push_str("{\n");
        out.push_str("  \"report_kind\": \"anotherlayer_external_pe64_inspection\",\n");
        let _ = writeln!(
            out,
            "  \"binary_name\": \"{}\",",
            escape_json(&self.binary_name)
        );
        let _ = writeln!(out, "  \"image_bytes\": {},", self.image_bytes);
        let _ = writeln!(
            out,
            "  \"preferred_base\": \"0x{:016x}\",",
            self.preferred_base
        );
        let _ = writeln!(
            out,
            "  \"entry_point_rva\": \"0x{:08x}\",",
            self.entry_point_rva
        );
        let _ = writeln!(out, "  \"size_of_image\": {},", self.size_of_image);
        let _ = writeln!(out, "  \"section_count\": {},", self.sections.len());
        let _ = writeln!(out, "  \"reloc_blocks\": {},", self.reloc_blocks);
        let _ = writeln!(out, "  \"reloc_entries\": {},", self.reloc_entries);
        let _ = writeln!(
            out,
            "  \"tls_template_bytes\": {},",
            self.tls_template_bytes
        );
        let _ = writeln!(
            out,
            "  \"tls_zero_fill_bytes\": {},",
            self.tls_zero_fill_bytes
        );
        let _ = writeln!(
            out,
            "  \"tls_callback_count\": {},",
            self.tls_callback_count
        );
        let _ = writeln!(out, "  \"pdata_functions\": {},", self.pdata_functions);
        let _ = writeln!(
            out,
            "  \"amd_isa_decoded_insns\": {},",
            self.amd_isa_decoded_insns
        );
        let _ = writeln!(out, "  \"amd_isa_sites\": {},", self.amd_isa_sites);
        let _ = writeln!(out, "  \"total_imports\": {},", self.total_imports);
        let _ = writeln!(
            out,
            "  \"hle_intercepted_imports\": {},",
            self.hle_intercepted_imports
        );
        let _ = writeln!(
            out,
            "  \"host_forwarded_imports\": {},",
            self.host_forwarded_imports
        );
        let _ = writeln!(
            out,
            "  \"hle_stubbed_imports\": {},",
            self.hle_stubbed_imports
        );
        let _ = writeln!(
            out,
            "  \"unresolved_imports\": {},",
            self.unresolved_imports
        );
        let _ = writeln!(
            out,
            "  \"linux_hle_handled_imports\": {},",
            self.linux_hle_handled_imports
        );
        let _ = writeln!(
            out,
            "  \"linux_unresolved_imports\": {},",
            self.linux_unresolved_imports
        );
        out.push_str("  \"linux_unresolved_symbols\": [");
        for (idx, sym) in self.linux_unresolved_symbols.iter().enumerate() {
            if idx > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "\"{}\"", escape_json(sym));
        }
        out.push_str("],\n");
        out.push_str("  \"per_dll\": [\n");
        for (idx, dll) in self.per_dll.iter().enumerate() {
            let comma = if idx + 1 == self.per_dll.len() {
                ""
            } else {
                ","
            };
            let _ = writeln!(
                out,
                "    {{\"dll\":\"{}\",\"canonical\":\"{}\",\"is_api_set\":{},\"total\":{},\"hle_intercepted\":{},\"host_forwarded\":{},\"hle_stubbed\":{},\"unresolved\":{}}}{comma}",
                escape_json(&dll.dll_name),
                escape_json(&dll.canonical_dll),
                dll.is_api_set,
                dll.total_symbols,
                dll.hle_intercepted,
                dll.host_forwarded,
                dll.hle_stubbed,
                dll.unresolved
            );
        }
        out.push_str("  ]\n");
        out.push_str("}\n");
        out
    }
}

/// Runtime call count entry recorded for a bound or dynamically-resolved symbol.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolCallStat {
    pub dll_name: String,
    pub symbol_name: String,
    pub kind: ExternalSymbolBindingKind,
    pub call_count: u64,
}

/// Complete execution & telemetry output from `execute_external_pe64_*`.
#[derive(Debug, Clone)]
pub struct ExternalExecReport {
    pub inspection: ExternalPe64Inspection,
    pub native_executed: bool,
    pub host_dx_passthrough: bool,
    pub guest_exit_code: u32,
    pub exit_intercepted_via: String,
    pub actual_base: u64,
    pub preferred_base: u64,
    pub reloc_delta: i64,
    pub relocs_applied: u64,
    pub wx_violations: u64,
    pub tls_callbacks_executed: usize,
    pub seh_unwind_entries: usize,
    pub amd_isa_rewritten: u64,
    pub hle_calls_recorded: u64,
    pub host_forwarded_calls_recorded: u64,
    pub plugin_provided_imports: usize,
    pub dynamic_load_library_calls: u64,
    pub dynamic_get_proc_address_calls: u64,
    pub per_dll_call_counts: BTreeMap<String, u64>,
    pub symbol_call_stats: Vec<SymbolCallStat>,
    pub gpu_device_name: String,
    pub vk_api_version: String,
    pub vk_vendor_id: u32,
    pub vk_device_id: u32,
    pub vk_luid_hex: String,
    pub vk_budget_bytes: u64,
    pub d3d12_device_name: Option<String>,
    pub d3d12_luid_hex: Option<String>,
    pub d3d12_shader_model: Option<String>,
    pub d3d12_dxr_tier: Option<u32>,
    pub d3d12_budget_bytes: u64,
    pub d3d12_usage_bytes: u64,
    pub swapchain_metrics: Option<LiveSwapchainMetrics>,
    pub total_com_presents: u64,
    pub live_com_objects_leaked: u64,
    pub captured_png_dimensions: Option<(u32, u32)>,
    pub captured_non_black_pixels: usize,
    pub captured_png_sha256: Option<String>,
    pub dxbc_cache_hits: u64,
    pub dxbc_cache_misses: u64,
    pub exec_cache_stats: Option<ExecCacheStats>,
    pub rows_lost: u64,
    pub wall_time_us: u64,
    pub fault_diagnostic: Option<GuestFaultDiagnostic>,
    pub snapshot: TelemetrySnapshot,
}

impl ExternalExecReport {
    /// Returns a concise, sanitized failure or crash summary when the guest terminated
    /// abnormally (unhandled fault or non-zero exit code).
    #[must_use]
    pub fn format_failure_summary(&self) -> Option<String> {
        if let Some(ref diag) = self.fault_diagnostic {
            return Some(diag.format_text());
        }
        if self.exit_intercepted_via == "SignalFault" {
            return Some(format!(
                "Unhandled guest fault: exit_code=0x{:08x} via SignalFault in {}",
                self.guest_exit_code, self.inspection.binary_name
            ));
        }
        if self.guest_exit_code != 0 {
            return Some(format!(
                "Guest exited with non-zero code {} (0x{:08x}) via {}",
                self.guest_exit_code, self.guest_exit_code, self.exit_intercepted_via
            ));
        }
        None
    }

    /// Serializes a sanitized `#telemetry`-compatible JSON hardware trace.
    #[must_use]
    pub fn to_trace_json(&self) -> String {
        let mut out = self.snapshot.to_summary_json();
        if let Some(pos) = out.rfind('}') {
            out.truncate(pos);
        }
        if let Some(last_non_ws) = out.rfind(|c: char| !c.is_whitespace()) {
            out.truncate(last_non_ws + 1);
            out.push_str(",\n");
        }

        let i = &self.inspection;
        let _ = writeln!(out, "  \"m8_external_pe64_exec\": {{");
        let _ = writeln!(
            out,
            "    \"binary_name\": \"{}\",",
            escape_json(&i.binary_name)
        );
        let _ = writeln!(out, "    \"image_bytes\": {},", i.image_bytes);
        let _ = writeln!(out, "    \"native_executed\": {},", self.native_executed);
        let _ = writeln!(
            out,
            "    \"host_dx_passthrough\": {},",
            self.host_dx_passthrough
        );
        let _ = writeln!(out, "    \"exit_code\": {},", self.guest_exit_code);
        let _ = writeln!(
            out,
            "    \"exit_intercepted_via\": \"{}\",",
            escape_json(&self.exit_intercepted_via)
        );
        let _ = writeln!(
            out,
            "    \"preferred_base\": \"0x{:016x}\",",
            self.preferred_base
        );
        let _ = writeln!(out, "    \"actual_base\": \"0x{:016x}\",", self.actual_base);
        let _ = writeln!(out, "    \"reloc_delta\": {},", self.reloc_delta);
        let _ = writeln!(out, "    \"relocs_applied\": {},", self.relocs_applied);
        let _ = writeln!(out, "    \"section_count\": {},", i.sections.len());
        let _ = writeln!(out, "    \"dll_count\": {},", i.per_dll.len());
        let _ = writeln!(out, "    \"total_imports\": {},", i.total_imports);
        let _ = writeln!(
            out,
            "    \"hle_intercepted_imports\": {},",
            i.hle_intercepted_imports
        );
        let _ = writeln!(
            out,
            "    \"host_forwarded_imports\": {},",
            i.host_forwarded_imports
        );
        let _ = writeln!(out, "    \"unresolved_imports\": {},", i.unresolved_imports);
        let _ = writeln!(
            out,
            "    \"plugin_provided_imports\": {},",
            self.plugin_provided_imports
        );
        if let Some(ref diag) = self.fault_diagnostic {
            let _ = writeln!(out, "    \"fault_diagnostic\": {},", diag.to_json());
        }
        let _ = writeln!(out, "    \"wx_violations\": {},", self.wx_violations);
        let _ = writeln!(
            out,
            "    \"tls_callbacks_executed\": {},",
            self.tls_callbacks_executed
        );
        let _ = writeln!(
            out,
            "    \"seh_unwind_entries\": {},",
            self.seh_unwind_entries
        );
        let _ = writeln!(
            out,
            "    \"amd_isa_rewritten\": {},",
            self.amd_isa_rewritten
        );
        let _ = writeln!(
            out,
            "    \"hle_calls_recorded\": {},",
            self.hle_calls_recorded
        );
        let _ = writeln!(
            out,
            "    \"host_forwarded_calls_recorded\": {},",
            self.host_forwarded_calls_recorded
        );
        let _ = writeln!(
            out,
            "    \"dynamic_load_library_calls\": {},",
            self.dynamic_load_library_calls
        );
        let _ = writeln!(
            out,
            "    \"dynamic_get_proc_address_calls\": {},",
            self.dynamic_get_proc_address_calls
        );
        out.push_str("    \"per_dll_calls\": {\n");
        let dll_entries: Vec<(&String, &u64)> = self.per_dll_call_counts.iter().collect();
        for (idx, (dll, count)) in dll_entries.iter().enumerate() {
            let comma = if idx + 1 == dll_entries.len() {
                ""
            } else {
                ","
            };
            let _ = writeln!(out, "      \"{}\": {}{comma}", escape_json(dll), count);
        }
        out.push_str("    },\n");
        let _ = writeln!(out, "    \"dxbc_cache_hits\": {},", self.dxbc_cache_hits);
        let _ = writeln!(
            out,
            "    \"dxbc_cache_misses\": {},",
            self.dxbc_cache_misses
        );
        if let Some(ref cache) = self.exec_cache_stats {
            out.push_str("    \"exec_cache\": {\n");
            let _ = writeln!(
                out,
                "      \"pipeline_cache_loaded_from_disk\": {},",
                cache.pipeline_cache_loaded_from_disk
            );
            let _ = writeln!(
                out,
                "      \"pipeline_cache_disk_misses\": {},",
                cache.pipeline_cache_disk_misses
            );
            let _ = writeln!(
                out,
                "      \"pipeline_cache_loaded_bytes\": {},",
                cache.pipeline_cache_loaded_bytes
            );
            let _ = writeln!(
                out,
                "      \"pipeline_cache_flushed_bytes\": {},",
                cache.pipeline_cache_flushed_bytes
            );
            let _ = writeln!(
                out,
                "      \"pipelines_compiled\": {},",
                cache.pipelines_compiled
            );
            let _ = writeln!(
                out,
                "      \"spirv_cache_hits\": {},",
                cache.spirv_cache_hits
            );
            let _ = writeln!(
                out,
                "      \"spirv_cache_misses\": {},",
                cache.spirv_cache_misses
            );
            let _ = writeln!(
                out,
                "      \"corrupt_evictions\": {}",
                cache.corrupt_evictions
            );
            out.push_str("    },\n");
        }
        let _ = writeln!(
            out,
            "    \"live_com_objects_leaked\": {},",
            self.live_com_objects_leaked
        );
        let _ = writeln!(out, "    \"rows_lost\": {},", self.rows_lost);
        let _ = writeln!(out, "    \"wall_time_us\": {}", self.wall_time_us);
        out.push_str("  },\n");

        if let Some(ref sc) = self.swapchain_metrics {
            out.push_str("  \"m8_windowed_exec\": {\n");
            let _ = writeln!(out, "    \"wsi_platform\": \"{:?}\",", sc.wsi_platform);
            let _ = writeln!(
                out,
                "    \"is_headless_fallback\": {},",
                sc.is_headless_fallback
            );
            let _ = writeln!(out, "    \"width\": {},", sc.width);
            let _ = writeln!(out, "    \"height\": {},", sc.height);
            let _ = writeln!(
                out,
                "    \"swapchain_format\": \"VK_FORMAT_{}\",",
                sc.swapchain_format
            );
            let _ = writeln!(out, "    \"present_mode\": \"{:?}\",", sc.present_mode);
            let _ = writeln!(
                out,
                "    \"swapchain_image_count\": {},",
                sc.swapchain_image_count
            );
            let _ = writeln!(out, "    \"frames_presented\": {},", sc.frames_presented);
            let _ = writeln!(
                out,
                "    \"total_com_presents\": {},",
                self.total_com_presents
            );
            let _ = writeln!(
                out,
                "    \"swapchain_recreate_count\": {},",
                sc.swapchain_recreate_count
            );
            let _ = writeln!(out, "    \"blit_count\": {},", sc.blit_count);
            let _ = writeln!(
                out,
                "    \"graphics_fallback_count\": {},",
                sc.graphics_fallback_count
            );
            let _ = writeln!(
                out,
                "    \"live_com_objects_leaked\": {},",
                self.live_com_objects_leaked
            );
            let _ = writeln!(
                out,
                "    \"capture_width\": {},",
                self.captured_png_dimensions.map_or(0, |d| d.0)
            );
            let _ = writeln!(
                out,
                "    \"capture_height\": {},",
                self.captured_png_dimensions.map_or(0, |d| d.1)
            );
            let _ = writeln!(
                out,
                "    \"capture_non_black_pixels\": {},",
                self.captured_non_black_pixels
            );
            let _ = writeln!(
                out,
                "    \"capture_sha256\": \"{}\"",
                escape_json(self.captured_png_sha256.as_deref().unwrap_or(""))
            );
            out.push_str("  },\n");
        }

        out.push_str("  \"hardware_probe\": {\n");
        out.push_str("    \"vulkan\": {\n");
        let _ = writeln!(
            out,
            "      \"device_name\": \"{}\",",
            escape_json(&self.gpu_device_name)
        );
        let _ = writeln!(out, "      \"vendor_id\": \"0x{:04x}\",", self.vk_vendor_id);
        let _ = writeln!(out, "      \"device_id\": \"0x{:04x}\",", self.vk_device_id);
        let _ = writeln!(
            out,
            "      \"api_version\": \"{}\",",
            escape_json(&self.vk_api_version)
        );
        let _ = writeln!(
            out,
            "      \"luid_hex\": \"{}\",",
            escape_json(&self.vk_luid_hex)
        );
        let _ = writeln!(
            out,
            "      \"memory_budget_bytes\": {}",
            self.vk_budget_bytes
        );
        out.push_str("    },\n");
        out.push_str("    \"d3d12\": {\n");
        let d3d_name = self
            .d3d12_device_name
            .as_deref()
            .unwrap_or(self.gpu_device_name.as_str());
        let _ = writeln!(out, "      \"device_name\": \"{}\",", escape_json(d3d_name));
        let _ = writeln!(
            out,
            "      \"luid_hex\": \"{}\",",
            escape_json(self.d3d12_luid_hex.as_deref().unwrap_or(&self.vk_luid_hex))
        );
        let _ = writeln!(
            out,
            "      \"shader_model\": \"{}\",",
            escape_json(self.d3d12_shader_model.as_deref().unwrap_or("6.7"))
        );
        let _ = writeln!(
            out,
            "      \"dxr_tier\": {},",
            self.d3d12_dxr_tier.unwrap_or(3)
        );
        let _ = writeln!(
            out,
            "      \"memory_budget_bytes\": {},",
            self.d3d12_budget_bytes
        );
        let _ = writeln!(
            out,
            "      \"memory_used_bytes\": {}",
            self.d3d12_usage_bytes
        );
        out.push_str("    }\n");
        out.push_str("  }\n");
        out.push_str("}\n");
        out
    }
}

/// Enforces strict `W^X` on Win32 `PAGE_*` protection flags by converting `PAGE_EXECUTE_READWRITE`
/// (`0x40`) and `PAGE_EXECUTE_WRITECOPY` (`0x80`) (including when combined with modifier bits
/// such as `PAGE_GUARD`, `PAGE_NOCACHE`, or `PAGE_WRITECOMBINE`) into `PAGE_READWRITE` (`0x04`).
#[must_use]
pub fn sanitize_vmem_protect(protect: u32) -> u32 {
    const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
    let base = protect & 0xFF;
    let mods = protect & !0xFF;
    if base == al_hle::PAGE_EXECUTE_READWRITE || base == PAGE_EXECUTE_WRITECOPY {
        mods | al_hle::PAGE_READWRITE
    } else {
        protect
    }
}

/// Searches the first executable section of a mapped PE64 image for an aligned slack cave
/// (`>= 128` contiguous `0x00` or `0xCC` bytes) suitable for AMD-ISA rewrite trampolines.
#[must_use]
pub fn find_exec_slack_rva(pe: &Pe64Image, mapped: &[u8]) -> Option<u32> {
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
    if end.saturating_sub(start) <= 64 {
        return None;
    }
    let slice = &mapped[start..end];
    let mut run = 0usize;
    for (idx, &b) in slice.iter().enumerate() {
        if b == 0xCC || b == 0x00 {
            run += 1;
            if run >= 128 {
                let raw_rva = start.checked_add(idx + 1)?.checked_sub(run)?;
                let aligned = raw_rva.checked_add(31)? & !15;
                if aligned.checked_add(96).is_some_and(|e| e <= end) {
                    return u32::try_from(aligned).ok();
                }
            }
        } else {
            run = 0;
        }
    }
    None
}

/// Maximum argument tokens parsed by [`parse_guest_args_string`].
const MAX_GUEST_ARGS: usize = 4_096;

/// Splits a shell-style `--guest-args` string into individual argument tokens.
///
/// Strips NUL bytes and caps the output at `MAX_GUEST_ARGS` tokens.
#[must_use]
pub fn parse_guest_args_string(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut has_token = false;
    let mut chars = raw.chars().peekable();

    while let Some(c) = chars.next() {
        if c == '\0' {
            continue;
        }
        match c {
            '"' => {
                in_quotes = !in_quotes;
                has_token = true;
            }
            '\\' if in_quotes && chars.peek() == Some(&'"') => {
                cur.push('"');
                let _ = chars.next();
                has_token = true;
            }
            c if c.is_whitespace() && !in_quotes => {
                if has_token {
                    out.push(std::mem::take(&mut cur));
                    has_token = false;
                    if out.len() >= MAX_GUEST_ARGS {
                        return out;
                    }
                }
            }
            other => {
                cur.push(other);
                has_token = true;
            }
        }
    }
    if has_token && out.len() < MAX_GUEST_ARGS {
        out.push(cur);
    }
    out
}

/// Inspects an external PE64 file on disk without executing any guest instructions.
pub fn inspect_external_pe64_file(
    path: &Path,
    host_dx_passthrough: bool,
) -> Result<ExternalPe64Inspection, AlError> {
    let bytes = fs::read(path).map_err(|err| {
        AlError::new(
            ErrorKind::Io,
            "runtime::external_exec",
            format!("failed reading PE64 binary `{}`: {err}", path.display()),
        )
    })?;
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .map_or_else(|| "external.exe".to_owned(), sanitize_label);
    inspect_external_pe64_bytes(&bytes, &name, host_dx_passthrough)
}

/// Inspects an in-memory PE64 executable buffer without executing any guest instructions.
pub fn inspect_external_pe64_bytes(
    bytes: &[u8],
    binary_name: &str,
    host_dx_passthrough: bool,
) -> Result<ExternalPe64Inspection, AlError> {
    let safe_name = sanitize_label(binary_name);
    if let Some(arch_msg) = pe_arch_diagnostic(bytes) {
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "runtime::external_exec",
            redact_and_sanitize_diagnostic(&arch_msg),
        ));
    }
    let pe = Pe64Image::parse(bytes)?;
    let relocs = parse_base_relocations(bytes, &pe)?;
    let tls_plan = parse_static_tls(bytes, &pe, None)?;
    let pdata_scan = scan_pdata_amd_isa(bytes, &pe, None)?;
    let mut rec = FlightRecorder::new(ProvenanceMetadata::new(
        format!("al-inspect-{safe_name}"),
        "AnotherLayer",
        build_info().crate_version,
        detect_host_cpu_features(),
        false,
        RunKind::LocalBinaryRecon,
    ));
    let _ = audit_imports(&pe, &mut rec);

    let sections: Vec<ExternalSectionInfo> = pe
        .sections
        .iter()
        .map(|s| ExternalSectionInfo {
            name: s.name.clone(),
            virtual_address: s.virtual_address,
            virtual_size: s.virtual_size,
            protection: PageProtection::from_section_characteristics(s.characteristics),
        })
        .collect();

    let dll_cap = pe
        .imports
        .len()
        .checked_add(pe.delay_imports.len())
        .ok_or_else(|| {
            AlError::parse("runtime::external_exec", "import descriptor count overflow")
        })?;
    let mut per_dll = Vec::new();
    per_dll
        .try_reserve_exact(dll_cap)
        .map_err(|_| AlError::parse("runtime::external_exec", "import table allocation failed"))?;
    let mut total_imports = 0usize;
    let mut hle_intercepted_imports = 0usize;
    let mut host_forwarded_imports = 0usize;
    let mut hle_stubbed_imports = 0usize;
    let mut unresolved_imports = 0usize;
    let mut linux_hle_handled_imports = 0usize;
    let mut linux_unresolved_symbols = Vec::new();

    let descriptors = pe
        .imports
        .iter()
        .map(|d| (d.dll_name.as_str(), d.first_thunk_rva, d.symbols.as_slice()))
        .chain(
            pe.delay_imports
                .iter()
                .map(|d| (d.dll_name.as_str(), d.iat_rva, d.symbols.as_slice())),
        );

    for (dll_name, first_thunk_rva, symbols) in descriptors {
        let canonical = canonical_module_name(dll_name);
        let api_set = is_api_set_name(dll_name);
        let mut dll_syms = Vec::new();
        dll_syms.try_reserve_exact(symbols.len()).map_err(|_| {
            AlError::parse(
                "runtime::external_exec",
                "import symbol list allocation failed",
            )
        })?;
        let mut dll_audit = ExternalDllAudit {
            dll_name: dll_name.to_owned(),
            canonical_dll: canonical.clone(),
            is_api_set: api_set,
            total_symbols: symbols.len(),
            hle_intercepted: 0,
            host_forwarded: 0,
            hle_stubbed: 0,
            unresolved: 0,
            symbols: dll_syms,
        };

        for (idx, sym) in symbols.iter().enumerate() {
            let sym_name = match sym {
                ImportSymbol::ByName { name, .. } => name.clone(),
                ImportSymbol::ByOrdinal(ord) => resolve_ordinal_symbol(dll_name, *ord)
                    .map_or_else(|| format!("#{ord}"), str::to_owned),
            };
            let kind = classify_external_binding(dll_name, sym, &sym_name, host_dx_passthrough);
            total_imports += 1;
            match kind {
                ExternalSymbolBindingKind::HleIntercepted
                | ExternalSymbolBindingKind::PluginProvided => {
                    dll_audit.hle_intercepted += 1;
                    hle_intercepted_imports += 1;
                }
                ExternalSymbolBindingKind::HostForwardedFunc
                | ExternalSymbolBindingKind::HostForwardedData => {
                    dll_audit.host_forwarded += 1;
                    host_forwarded_imports += 1;
                }
                ExternalSymbolBindingKind::HleStubbed => {
                    dll_audit.hle_stubbed += 1;
                    hle_stubbed_imports += 1;
                }
                ExternalSymbolBindingKind::Unresolved => {
                    dll_audit.unresolved += 1;
                    unresolved_imports += 1;
                }
            }
            if is_known_crt_data_export(&canonical, &sym_name)
                || is_linux_hle_supported_symbol(&canonical, &sym_name)
            {
                linux_hle_handled_imports += 1;
            } else {
                linux_unresolved_symbols.push(format!("{dll_name}!{sym_name}"));
            }
            let slot_off = u32::try_from(idx)
                .ok()
                .and_then(|i| i.checked_mul(8))
                .and_then(|o| first_thunk_rva.checked_add(o))
                .unwrap_or(u32::MAX);
            dll_audit.symbols.push(ExternalSymbolBinding {
                dll_name: dll_name.to_owned(),
                canonical_dll: canonical.clone(),
                symbol_name: sym_name,
                iat_slot_rva: slot_off,
                kind,
            });
        }
        per_dll.push(dll_audit);
    }

    let linux_unresolved_symbols =
        crate::diagnostics::dedupe_sorted_symbols(&linux_unresolved_symbols);

    Ok(ExternalPe64Inspection {
        binary_name: safe_name,
        image_bytes: bytes.len(),
        preferred_base: pe.optional.image_base,
        entry_point_rva: pe.optional.address_of_entry_point,
        size_of_image: pe.optional.size_of_image,
        subsystem: pe.optional.subsystem,
        dll_characteristics: pe.optional.dll_characteristics,
        dynamic_base: (pe.optional.dll_characteristics & 0x0040) != 0,
        nx_compat: (pe.optional.dll_characteristics & 0x0100) != 0,
        high_entropy_va: (pe.optional.dll_characteristics & 0x0020) != 0,
        sections,
        reloc_blocks: relocs.blocks.len(),
        reloc_entries: relocs.total_entries,
        tls_template_bytes: tls_plan.as_ref().map_or(0, |t| t.template_data.len()),
        tls_zero_fill_bytes: tls_plan.as_ref().map_or(0, |t| t.zero_fill_bytes),
        tls_callback_count: tls_plan.as_ref().map_or(0, |t| t.callback_rvas.len()),
        pdata_functions: pdata_scan.runtime_functions.len(),
        amd_isa_decoded_insns: pdata_scan.instructions_decoded,
        amd_isa_sites: pdata_scan.detected_sites.len(),
        total_imports,
        hle_intercepted_imports,
        host_forwarded_imports,
        hle_stubbed_imports,
        unresolved_imports,
        linux_hle_handled_imports,
        linux_unresolved_imports: linux_unresolved_symbols.len(),
        linux_unresolved_symbols,
        per_dll,
    })
}

fn is_known_crt_data_export(canonical_dll: &str, sym_name: &str) -> bool {
    if !matches!(
        canonical_dll,
        "msvcrt.dll" | "ucrtbase.dll" | "vcruntime140.dll"
    ) {
        return false;
    }
    // Keep in sync with `linux64_exec::symbol_table::hle_crt_data_addr_for`.
    matches!(
        sym_name,
        "__initenv"
            | "__winitenv"
            | "_commode"
            | "_fmode"
            | "_acmdln"
            | "_wcmdln"
            | "_environ"
            | "_wenviron"
            | "__argc"
            | "__argv"
            | "__wargv"
            | "_pgmptr"
            | "_wpgmptr"
            | "_iob"
            | "_daylight"
            | "_dstbias"
            | "_timezone"
            | "_tzname"
            | "__mb_cur_max"
    )
}

/// Returns `true` when AnotherLayer's native Linux `x86_64` PE64 HLE table provides
/// an implementation for `(canonical_dll, sym_name)` (used by cross-platform `--inspect-only`).
#[must_use]
pub fn is_linux_hle_supported_symbol(canonical_dll: &str, sym_name: &str) -> bool {
    if al_hle::win64_os_ext::lookup_win64_os_export(canonical_dll, sym_name).is_some()
        || (canonical_dll == "kernelbase.dll"
            && al_hle::win64_os_ext::lookup_win64_os_export("kernel32.dll", sym_name).is_some())
        || (canonical_dll == "wsock32.dll"
            && al_hle::win64_os_ext::lookup_win64_os_export("ws2_32.dll", sym_name).is_some())
    {
        return true;
    }
    if matches!(canonical_dll, "ucrtbase.dll" | "msvcrt.dll") {
        if let Some(base) = sym_name.strip_prefix("_o_") {
            if !base.is_empty() && !base.starts_with("_o_") {
                return is_linux_hle_supported_symbol(canonical_dll, base);
            }
        }
    }
    match canonical_dll {
        "kernel32.dll" | "kernelbase.dll" => matches!(
            sym_name,
            "___chkstk_ms"
                | "__C_specific_handler"
                | "__chkstk"
                | "_chkstk"
                | "AcquireSRWLockExclusive"
                | "AcquireSRWLockShared"
                | "AddVectoredExceptionHandler"
                | "AllocConsole"
                | "CancelIo"
                | "CancelIoEx"
                | "CancelWaitableTimer"
                | "CheckRemoteDebuggerPresent"
                | "CloseHandle"
                | "ConvertFiberToThread"
                | "ConvertThreadToFiber"
                | "ConvertThreadToFiberEx"
                | "CreateDirectoryA"
                | "CreateDirectoryW"
                | "CreateEventA"
                | "CreateEventW"
                | "CreateFiber"
                | "CreateFiberEx"
                | "CreateFileA"
                | "CreateFileMapping2"
                | "CreateFile2"
                | "CreateFileMappingA"
                | "CreateFileMappingW"
                | "CreateFileW"
                | "CreateIoCompletionPort"
                | "CreateMutexA"
                | "CreateMutexExA"
                | "CreateMutexExW"
                | "CreateMutexW"
                | "CreateNamedPipeW"
                | "CreateSemaphoreA"
                | "CreateSemaphoreExW"
                | "CreateSemaphoreW"
                | "CreateThread"
                | "CreateToolhelp32Snapshot"
                | "CreateWaitableTimerExW"
                | "CreateWaitableTimerW"
                | "DecodePointer"
                | "DecodeSystemPointer"
                | "DeleteCriticalSection"
                | "DeleteFiber"
                | "DeleteFileA"
                | "DeleteFileW"
                | "DuplicateHandle"
                | "EncodePointer"
                | "EncodeSystemPointer"
                | "EnterCriticalSection"
                | "ExitProcess"
                | "ExitThread"
                | "FindClose"
                | "FindFirstFileA"
                | "FindFirstFileExW"
                | "FindFirstFileW"
                | "FindNextFileA"
                | "FindNextFileW"
                | "FlsAlloc"
                | "FlsFree"
                | "FlsGetValue"
                | "FlsSetValue"
                | "FlushFileBuffers"
                | "FlushInstructionCache"
                | "FlushViewOfFile"
                | "FormatMessageA"
                | "FormatMessageW"
                | "FreeConsole"
                | "FreeEnvironmentStringsA"
                | "FreeEnvironmentStringsW"
                | "FreeLibrary"
                | "GetACP"
                | "GetCommandLineA"
                | "GetCommandLineW"
                | "GetConsoleMode"
                | "GetConsoleOutputCP"
                | "GetCPInfo"
                | "GetCurrentDirectoryA"
                | "GetCurrentDirectoryW"
                | "GetCurrentFiber"
                | "GetCurrentProcess"
                | "GetCurrentProcessId"
                | "GetCurrentProcessorNumberEx"
                | "GetCurrentThread"
                | "GetCurrentThreadId"
                | "GetEnvironmentStrings"
                | "GetEnvironmentStringsA"
                | "GetEnvironmentStringsW"
                | "GetEnvironmentVariableA"
                | "GetEnvironmentVariableW"
                | "GetExitCodeThread"
                | "GetFiberData"
                | "GetFileAttributesA"
                | "GetFileAttributesExA"
                | "GetFileAttributesExW"
                | "GetFileAttributesW"
                | "GetFileInformationByHandle"
                | "GetFileInformationByHandleEx"
                | "GetFileSize"
                | "GetFileSizeEx"
                | "GetFileType"
                | "GetFullPathNameA"
                | "GetFullPathNameW"
                | "GetLastError"
                | "GetLogicalProcessorInformationEx"
                | "GetModuleFileNameA"
                | "GetModuleFileNameW"
                | "GetModuleHandleA"
                | "GetModuleHandleExA"
                | "GetModuleHandleExW"
                | "GetModuleHandleW"
                | "GetNativeSystemInfo"
                | "GetHandleInformation"
                | "GetOEMCP"
                | "GetOverlappedResult"
                | "GetProcAddress"
                | "GetProcessAffinityMask"
                | "GetProcessHeap"
                | "GetQueuedCompletionStatus"
                | "GetQueuedCompletionStatusEx"
                | "GetStartupInfoA"
                | "GetStartupInfoW"
                | "GetStdHandle"
                | "GetSystemInfo"
                | "GetSystemTimeAsFileTime"
                | "GetSystemTimePreciseAsFileTime"
                | "GetTempPathA"
                | "GetTempPathW"
                | "GetThreadContext"
                | "GetThreadDescription"
                | "GetThreadId"
                | "GetThreadPriority"
                | "GetTickCount"
                | "GetTickCount64"
                | "GetVersionExA"
                | "GetVersionExW"
                | "GlobalAlloc"
                | "GlobalFree"
                | "GlobalLock"
                | "GlobalReAlloc"
                | "GlobalUnlock"
                | "HeapAlloc"
                | "HeapCreate"
                | "HeapDestroy"
                | "HeapFree"
                | "HeapReAlloc"
                | "HeapSize"
                | "HeapValidate"
                | "InitializeConditionVariable"
                | "InitializeCriticalSection"
                | "InitializeCriticalSectionAndSpinCount"
                | "InitializeCriticalSectionEx"
                | "InitializeSListHead"
                | "InitializeSRWLock"
                | "InitOnceBeginInitialize"
                | "InitOnceComplete"
                | "InitOnceExecuteOnce"
                | "InitOnceInitialize"
                | "InterlockedFlushSList"
                | "InterlockedPopEntrySList"
                | "InterlockedPushEntrySList"
                | "IsDebuggerPresent"
                | "IsProcessorFeaturePresent"
                | "IsThreadAFiber"
                | "IsDBCSLeadByteEx"
                | "IsValidCodePage"
                | "IsValidLocaleName"
                | "LeaveCriticalSection"
                | "LoadLibraryA"
                | "LoadLibraryExA"
                | "LoadLibraryExW"
                | "LoadLibraryW"
                | "LocalAlloc"
                | "LocalFree"
                | "LocalReAlloc"
                | "OpenProcess"
                | "lstrlenA"
                | "lstrlenW"
                | "MapViewOfFile"
                | "MapViewOfFile3"
                | "Module32FirstW"
                | "Module32NextW"
                | "MultiByteToWideChar"
                | "OpenMutexA"
                | "OpenMutexW"
                | "OutputDebugStringA"
                | "OutputDebugStringW"
                | "PostQueuedCompletionStatus"
                | "QueryDepthSList"
                | "QueryPerformanceCounter"
                | "QueryPerformanceFrequency"
                | "QueryThreadCycleTime"
                | "RaiseException"
                | "ReadFile"
                | "ReadFileEx"
                | "ReleaseMutex"
                | "ReleaseSemaphore"
                | "ReleaseSRWLockExclusive"
                | "ReleaseSRWLockShared"
                | "RemoveDirectoryA"
                | "RemoveDirectoryW"
                | "RemoveVectoredExceptionHandler"
                | "ResetEvent"
                | "ResumeThread"
                | "RtlCaptureContext"
                | "RtlDecodePointer"
                | "RtlEncodePointer"
                | "RtlLookupFunctionEntry"
                | "RtlRestoreContext"
                | "RtlUnwind"
                | "RtlUnwindEx"
                | "RtlVirtualUnwind"
                | "SetConsoleMode"
                | "SetCurrentDirectoryA"
                | "SetCurrentDirectoryW"
                | "SetEnvironmentVariableA"
                | "SetEnvironmentVariableW"
                | "SetEvent"
                | "SetFileInformationByHandle"
                | "SetFilePointer"
                | "SetFilePointerEx"
                | "SetFileTime"
                | "SetLastError"
                | "SetProcessAffinityMask"
                | "SetThreadContext"
                | "SetThreadDescription"
                | "SetThreadPriority"
                | "SetThreadStackGuarantee"
                | "SetUnhandledExceptionFilter"
                | "SetWaitableTimer"
                | "SetWaitableTimerEx"
                | "Sleep"
                | "SleepConditionVariableCS"
                | "SleepConditionVariableSRW"
                | "SleepEx"
                | "SuspendThread"
                | "SwitchToFiber"
                | "SwitchToThread"
                | "TerminateProcess"
                | "TlsAlloc"
                | "TlsFree"
                | "TlsGetValue"
                | "TlsSetValue"
                | "TryAcquireSRWLockExclusive"
                | "TryAcquireSRWLockShared"
                | "TryEnterCriticalSection"
                | "UnmapViewOfFile"
                | "UnmapViewOfFile2"
                | "VirtualAlloc"
                | "VirtualAlloc2"
                | "VirtualFree"
                | "VirtualProtect"
                | "VirtualQuery"
                | "WaitForMultipleObjects"
                | "WaitForMultipleObjectsEx"
                | "WaitForSingleObject"
                | "WaitForSingleObjectEx"
                | "WaitOnAddress"
                | "WakeAllConditionVariable"
                | "WakeByAddressAll"
                | "WakeByAddressSingle"
                | "WakeConditionVariable"
                | "WideCharToMultiByte"
                | "WriteConsoleA"
                | "WriteConsoleW"
                | "WriteFile"
        ),
        "ntdll.dll" => matches!(
            sym_name,
            "___chkstk_ms"
                | "__C_specific_handler"
                | "__chkstk"
                | "_chkstk"
                | "DecodePointer"
                | "DecodeSystemPointer"
                | "EncodePointer"
                | "EncodeSystemPointer"
                | "NtReadFile"
                | "NtWriteFile"
                | "RtlAcquireSRWLockExclusive"
                | "RtlAcquireSRWLockShared"
                | "RtlAddVectoredExceptionHandler"
                | "RtlAllocateHeap"
                | "RtlCaptureContext"
                | "RtlDecodePointer"
                | "RtlDeleteCriticalSection"
                | "RtlEncodePointer"
                | "RtlEnterCriticalSection"
                | "RtlFreeHeap"
                | "RtlGetLastWin32Error"
                | "RtlGetVersion"
                | "RtlInitializeConditionVariable"
                | "RtlInitializeCriticalSection"
                | "RtlInitializeCriticalSectionAndSpinCount"
                | "RtlInitializeCriticalSectionEx"
                | "RtlInitializeSListHead"
                | "RtlInitializeSRWLock"
                | "RtlInterlockedFlushSList"
                | "RtlInterlockedPopEntrySList"
                | "RtlInterlockedPushEntrySList"
                | "RtlLeaveCriticalSection"
                | "RtlLookupFunctionEntry"
                | "RtlNtStatusToDosError"
                | "RtlQueryDepthSList"
                | "RtlReAllocateHeap"
                | "RtlReleaseSRWLockExclusive"
                | "RtlReleaseSRWLockShared"
                | "RtlRemoveVectoredExceptionHandler"
                | "RtlRestoreContext"
                | "RtlSetLastWin32Error"
                | "RtlSizeHeap"
                | "RtlSleepConditionVariableSRW"
                | "RtlTryAcquireSRWLockExclusive"
                | "RtlTryAcquireSRWLockShared"
                | "RtlTryEnterCriticalSection"
                | "RtlUnwind"
                | "RtlUnwindEx"
                | "RtlVirtualUnwind"
                | "RtlWakeAllConditionVariable"
                | "RtlWakeConditionVariable"
        ),
        "user32.dll" => matches!(
            sym_name,
            "AdjustWindowRect"
                | "AdjustWindowRectEx"
                | "BeginPaint"
                | "CreateWindowExA"
                | "CreateWindowExW"
                | "DefWindowProcA"
                | "DefWindowProcW"
                | "DestroyWindow"
                | "DispatchMessageA"
                | "DispatchMessageW"
                | "EndPaint"
                | "EnumDisplaySettingsW"
                | "GetAsyncKeyState"
                | "GetClientRect"
                | "GetCursorPos"
                | "GetDC"
                | "GetDpiForWindow"
                | "GetKeyState"
                | "GetMessageA"
                | "GetMessageW"
                | "GetSystemMetrics"
                | "GetWindowLongPtrA"
                | "GetWindowLongPtrW"
                | "GetWindowLongA"
                | "GetWindowLongW"
                | "GetWindowRect"
                | "IsIconic"
                | "IsWindow"
                | "LoadCursorA"
                | "LoadCursorW"
                | "LoadIconA"
                | "LoadIconW"
                | "MessageBoxA"
                | "MessageBoxW"
                | "MoveWindow"
                | "PeekMessageA"
                | "PeekMessageW"
                | "PostMessageA"
                | "PostMessageW"
                | "PostQuitMessage"
                | "RegisterClassA"
                | "RegisterClassExA"
                | "RegisterClassExW"
                | "RegisterClassW"
                | "ReleaseDC"
                | "ScreenToClient"
                | "SendMessageA"
                | "SendMessageW"
                | "SetCursor"
                | "SetProcessDPIAware"
                | "SetProcessDpiAwarenessContext"
                | "SetWindowLongPtrA"
                | "SetWindowLongPtrW"
                | "SetWindowLongA"
                | "SetWindowLongW"
                | "SetWindowPos"
                | "SetWindowTextA"
                | "SetWindowTextW"
                | "ShowCursor"
                | "ShowWindow"
                | "SystemParametersInfoW"
                | "TranslateMessage"
                | "UnregisterClassA"
                | "UnregisterClassW"
                | "UpdateWindow"
        ),
        "gdi32.dll" => matches!(
            sym_name,
            "CreateSolidBrush"
                | "DeleteObject"
                | "GetDeviceCaps"
                | "GetStockObject"
                | "SelectObject"
                | "StretchDIBits"
        ),
        "msvcrt.dll" | "ucrtbase.dll" => matches!(
            sym_name,
            "___chkstk_ms"
                | "___lc_codepage_func"
                | "___mb_cur_max_func"
                | "__acrt_iob_func"
                | "__C_specific_handler"
                | "__chkstk"
                | "__doserrno"
                | "__getmainargs"
                | "__iob_func"
                | "__p___argc"
                | "__p___argv"
                | "__p___wargv"
                | "__p__acmdln"
                | "__p__commode"
                | "__p__fmode"
                | "__p__wcmdln"
                | "__set_app_type"
                | "__setusermatherr"
                | "__wgetmainargs"
                | "_aligned_free"
                | "_aligned_malloc"
                | "_amsg_exit"
                | "_beginthread"
                | "_beginthreadex"
                | "_c_exit"
                | "_cexit"
                | "_chkstk"
                | "_configthreadlocale"
                | "_configure_narrow_argv"
                | "_configure_wide_argv"
                | "_endthreadex"
                | "_crt_at_quick_exit"
                | "_crt_atexit"
                | "_errno"
                | "_execute_onexit_table"
                | "_Exit"
                | "_exit"
                | "_fdopen"
                | "_filelengthi64"
                | "_fileno"
                | "_flushall"
                | "_fpreset"
                | "_fstat64"
                | "_get_initial_narrow_environment"
                | "_get_initial_wide_environment"
                | "_get_fmode"
                | "_get_osfhandle"
                | "_initialize_narrow_environment"
                | "_initialize_onexit_table"
                | "_initialize_wide_environment"
                | "_initterm"
                | "_initterm_e"
                | "_ismbblead"
                | "_lseeki64"
                | "_onexit"
                | "_purecall"
                | "_read"
                | "_register_onexit_function"
                | "_register_thread_local_exe_atexit_callback"
                | "_seh_filter_exe"
                | "_set_app_type"
                | "_set_fmode"
                | "_set_invalid_parameter_handler"
                | "_set_new_mode"
                | "_setjmp"
                | "_strdup"
                | "_stricmp"
                | "_vscprintf"
                | "_vsnprintf"
                | "_vsnwprintf_s"
                | "_wassert"
                | "_wcsnicmp"
                | "_wfopen"
                | "_write"
                | "abort"
                | "atan2"
                | "atan2f"
                | "atexit"
                | "calloc"
                | "_calloc_base"
                | "_free_base"
                | "_malloc_base"
                | "cbrt"
                | "cbrtf"
                | "ceil"
                | "ceilf"
                | "cos"
                | "cosf"
                | "exit"
                | "exp"
                | "exp2"
                | "exp2f"
                | "expf"
                | "fabs"
                | "fabsf"
                | "fclose"
                | "fflush"
                | "fgetc"
                | "fgetpos"
                | "fgetwc"
                | "floor"
                | "floorf"
                | "fmod"
                | "fmodf"
                | "fopen"
                | "fputc"
                | "fputs"
                | "fputwc"
                | "fprintf"
                | "fread"
                | "free"
                | "freopen"
                | "freopen_s"
                | "fsetpos"
                | "fwrite"
                | "getc"
                | "getenv"
                | "getwc"
                | "hypot"
                | "hypotf"
                | "iswctype"
                | "ldexp"
                | "localeconv"
                | "log"
                | "log10"
                | "log10f"
                | "log2"
                | "log2f"
                | "logf"
                | "longjmp"
                | "malloc"
                | "memchr"
                | "memcmp"
                | "memcpy"
                | "memmove"
                | "memset"
                | "pow"
                | "powf"
                | "printf"
                | "putc"
                | "putchar"
                | "puts"
                | "putwc"
                | "rand"
                | "realloc"
                | "rename"
                | "round"
                | "roundf"
                | "setlocale"
                | "setvbuf"
                | "signal"
                | "sin"
                | "sinf"
                | "sqrt"
                | "sqrtf"
                | "srand"
                | "strchr"
                | "strcmp"
                | "strcoll"
                | "strdup"
                | "strerror"
                | "strftime"
                | "stricmp"
                | "strlen"
                | "strncmp"
                | "strnlen"
                | "strtoul"
                | "strxfrm"
                | "tan"
                | "tanf"
                | "tanh"
                | "tanhf"
                | "terminate"
                | "tmpfile"
                | "tmpnam"
                | "towlower"
                | "towupper"
                | "trunc"
                | "truncf"
                | "ungetc"
                | "ungetwc"
                | "vfprintf"
                | "vsnprintf"
                | "vswprintf_s"
                | "wcscmp"
                | "wcscoll"
                | "wcslen"
                | "wcsftime"
                | "wcsnicmp"
                | "wcsrchr"
                | "wcsxfrm"
        ),
        "vcruntime140.dll" | "vcruntime140_1.dll" => matches!(
            sym_name,
            "___chkstk_ms"
                | "__C_specific_handler"
                | "__CxxFrameHandler"
                | "__CxxFrameHandler3"
                | "__CxxFrameHandler4"
                | "__chkstk"
                | "__current_exception"
                | "__current_exception_context"
                | "__intrinsic_setjmp"
                | "__intrinsic_setjmpex"
                | "__std_terminate"
                | "_chkstk"
                | "_CxxThrowException"
                | "_purecall"
                | "_setjmp"
                | "longjmp"
                | "memcmp"
                | "memcpy"
                | "memmove"
                | "memset"
        ),
        "ws2_32.dll" | "wsock32.dll" => matches!(
            sym_name,
            "__WSAFDIsSet"
                | "accept"
                | "bind"
                | "closesocket"
                | "connect"
                | "gethostbyaddr"
                | "gethostbyname"
                | "gethostname"
                | "getpeername"
                | "getsockname"
                | "getsockopt"
                | "htonl"
                | "htons"
                | "inet_addr"
                | "inet_ntoa"
                | "ioctlsocket"
                | "listen"
                | "ntohl"
                | "ntohs"
                | "recv"
                | "recvfrom"
                | "select"
                | "send"
                | "sendto"
                | "setsockopt"
                | "shutdown"
                | "socket"
                | "WSACleanup"
                | "WSAGetLastError"
                | "WSASetLastError"
                | "WSAStartup"
        ),
        "advapi32.dll" => matches!(
            sym_name,
            "AllocateLocallyUniqueId"
                | "RegCloseKey"
                | "RegOpenKeyExA"
                | "RegOpenKeyExW"
                | "RegQueryValueExA"
                | "RegQueryValueExW"
        ),
        "ole32.dll" | "combase.dll" => matches!(
            sym_name,
            "CoCreateInstance"
                | "CoDecrementMTAUsage"
                | "CoIncrementMTAUsage"
                | "CoInitialize"
                | "CoInitializeEx"
                | "CoTaskMemAlloc"
                | "CoTaskMemFree"
                | "CoTaskMemRealloc"
                | "CoUninitialize"
                | "RoGetActivationFactory"
                | "RoInitialize"
                | "RoUninitialize"
        ),
        "shell32.dll" => sym_name == "CommandLineToArgvW",
        "bcrypt.dll" => sym_name == "BCryptGenRandom",
        "bcryptprimitives.dll" => sym_name == "ProcessPrng",
        "xinput1_4.dll" | "xinput1_3.dll" | "xinput9_1_0.dll" => matches!(
            sym_name,
            "XInputGetCapabilities" | "XInputGetState" | "XInputSetState"
        ),
        "dxgi.dll" => matches!(
            sym_name,
            "CreateDXGIFactory"
                | "CreateDXGIFactory1"
                | "CreateDXGIFactory2"
                | "DXGIDeclareAdapterRemovalSupport"
        ),
        "d3d12.dll" | "d3d12_x.dll" | "d3d12_xs.dll" => matches!(
            sym_name,
            "D3D12CreateDevice"
                | "D3D12CreateDeviceX"
                | "D3D12EnableExperimentalFeatures"
                | "D3D12GetDebugInterface"
                | "D3D12SerializeRootSignature"
                | "D3D12SerializeVersionedRootSignature"
                | "D3D12XboxCreateDevice"
        ),
        "d3dcompiler_47.dll" | "d3dcompiler_46.dll" | "d3dcompiler_43.dll" => matches!(
            sym_name,
            "D3DCompile" | "D3DCompile2" | "D3DCompileFromFile" | "D3DCreateBlob" | "D3DReflect"
        ),
        "d3d11.dll" => sym_name == "D3D11On12CreateDevice",
        "d2d1.dll" => sym_name == "D2D1CreateFactory",
        "dwrite.dll" => sym_name == "DWriteCreateFactory",
        "xaudio2_9.dll" | "xaudio2_9redist.dll" => sym_name == "XAudio2Create",
        "gameinput.dll" => sym_name == "GameInputCreate",
        "dstorage.dll" | "dstoragecore.dll" | "dstorage_x.dll" | "dstorage_xs.dll" => matches!(
            sym_name,
            "DStorageCreateCompressionCodec"
                | "DStorageGetFactory"
                | "DStorageSetConfiguration"
                | "DStorageSetConfiguration1"
        ),
        _ => false,
    }
}

fn is_hle_intercepted_symbol(
    canonical_dll: &str,
    sym_name: &str,
    host_dx_passthrough: bool,
) -> bool {
    match canonical_dll {
        "d3d12.dll" | "d3d12_x.dll" | "d3d12_xs.dll" | "dxgi.dll" => !host_dx_passthrough,
        "d3dcompiler_47.dll" | "d3dcompiler_46.dll" | "d3dcompiler_43.dll" => !host_dx_passthrough,
        "d3d11.dll" => !host_dx_passthrough && sym_name == "D3D11On12CreateDevice",
        "d2d1.dll" => !host_dx_passthrough && sym_name == "D2D1CreateFactory",
        "dwrite.dll" => !host_dx_passthrough && sym_name == "DWriteCreateFactory",
        "dstorage.dll" | "dstoragecore.dll" | "dstorage_x.dll" | "dstorage_xs.dll" => matches!(
            sym_name,
            "DStorageGetFactory"
                | "DStorageSetConfiguration"
                | "DStorageSetConfiguration1"
                | "DStorageCreateCompressionCodec"
        ),
        "xaudio2_9.dll" | "xaudio2_9redist.dll" | "gameinput.dll" => true,
        "xinput1_4.dll" | "xinput1_3.dll" | "xinput9_1_0.dll" => matches!(
            sym_name,
            "XInputGetState" | "XInputSetState" | "XInputGetCapabilities"
        ),
        "ws2_32.dll" | "wsock32.dll" => matches!(
            sym_name,
            "WSAStartup"
                | "WSACleanup"
                | "WSAGetLastError"
                | "WSASetLastError"
                | "socket"
                | "closesocket"
                | "bind"
                | "connect"
                | "listen"
                | "accept"
                | "getsockname"
                | "ioctlsocket"
                | "select"
                | "send"
                | "recv"
                | "sendto"
                | "recvfrom"
                | "gethostbyname"
                | "gethostbyaddr"
        ),
        "bcrypt.dll" => sym_name == "BCryptGenRandom",
        "kernel32.dll" | "kernelbase.dll" => matches!(
            sym_name,
            "GetModuleHandleA"
                | "GetModuleHandleW"
                | "GetModuleHandleExA"
                | "GetModuleHandleExW"
                | "GetModuleFileNameA"
                | "GetModuleFileNameW"
                | "LoadLibraryA"
                | "LoadLibraryW"
                | "LoadLibraryExA"
                | "LoadLibraryExW"
                | "FreeLibrary"
                | "GetProcAddress"
                | "GetCommandLineA"
                | "GetCommandLineW"
                | "RtlLookupFunctionEntry"
                | "CreateThread"
                | "ExitThread"
                | "ExitProcess"
                | "TerminateProcess"
                | "AddVectoredExceptionHandler"
                | "RemoveVectoredExceptionHandler"
                | "SetUnhandledExceptionFilter"
                | "FlsAlloc"
                | "FlsFree"
                | "VirtualAlloc2"
                | "CreateFileMapping2"
                | "MapViewOfFile3"
                | "UnmapViewOfFile"
                | "UnmapViewOfFile2"
                | "SetThreadDescription"
                | "GetThreadDescription"
                | "CreateWaitableTimerExW"
                | "SetWaitableTimerEx"
                | "GetLogicalProcessorInformationEx"
                | "SwitchToThread"
                | "GetCurrentProcessorNumberEx"
                | "ConvertThreadToFiber"
                | "ConvertThreadToFiberEx"
                | "ConvertFiberToThread"
                | "CreateFiber"
                | "CreateFiberEx"
                | "SwitchToFiber"
                | "DeleteFiber"
                | "GetCurrentFiber"
                | "GetFiberData"
                | "AllocConsole"
                | "FreeConsole"
        ),
        "ntdll.dll" => sym_name == "RtlLookupFunctionEntry",
        "msvcrt.dll" | "ucrtbase.dll" => matches!(
            sym_name,
            "exit"
                | "_exit"
                | "abort"
                | "__getmainargs"
                | "atexit"
                | "_onexit"
                | "_cexit"
                | "_amsg_exit"
                | "__setusermatherr"
                | "signal"
                | "freopen_s"
                | "fclose"
        ),
        _ => false,
    }
}

fn classify_external_binding(
    dll_name: &str,
    sym: &ImportSymbol,
    sym_name: &str,
    host_dx_passthrough: bool,
) -> ExternalSymbolBindingKind {
    let canonical = canonical_module_name(dll_name);
    if is_hle_intercepted_symbol(&canonical, sym_name, host_dx_passthrough) {
        return ExternalSymbolBindingKind::HleIntercepted;
    }
    if is_known_crt_data_export(&canonical, sym_name) {
        return ExternalSymbolBindingKind::HostForwardedData;
    }
    match classify_import(dll_name, sym) {
        ImportResolution::NativeHostForward | ImportResolution::HleImplemented => {
            ExternalSymbolBindingKind::HostForwardedFunc
        }
        ImportResolution::HleStubbed => ExternalSymbolBindingKind::HleStubbed,
        ImportResolution::Unsupported => ExternalSymbolBindingKind::Unresolved,
    }
}

/// Loads, maps, binds, and executes an external compiled PE64 executable on disk.
pub fn execute_external_pe64_file(
    path: &Path,
    config: &ExternalExecConfig,
) -> Result<ExternalExecReport, AlError> {
    execute_external_pe64_file_with_plugins(path, config, None)
}

/// Loads, maps, binds, and executes an external compiled PE64 executable on disk with an
/// optional live [`PluginRegistry`] (ABI v2 `IMPORT_PROVIDER` and guest lifecycle hooks).
pub fn execute_external_pe64_file_with_plugins(
    path: &Path,
    config: &ExternalExecConfig,
    plugins: Option<Arc<PluginRegistry>>,
) -> Result<ExternalExecReport, AlError> {
    let bytes = fs::read(path).map_err(|err| {
        AlError::new(
            ErrorKind::Io,
            "runtime::external_exec",
            format!("failed reading PE64 binary `{}`: {err}", path.display()),
        )
    })?;
    let abs_path = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let win_path_str = abs_path
        .to_string_lossy()
        .trim_start_matches(r"\\?\")
        .to_owned();
    let binary_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .map_or_else(|| "external.exe".to_owned(), sanitize_label);
    execute_external_pe64_bytes_with_plugins(&bytes, &binary_name, &win_path_str, config, plugins)
}

/// Loads, maps, binds, and executes an external PE64 executable buffer.
pub fn execute_external_pe64_bytes(
    pe_bytes: &[u8],
    binary_name: &str,
    guest_exe_path: &str,
    config: &ExternalExecConfig,
) -> Result<ExternalExecReport, AlError> {
    execute_external_pe64_bytes_with_plugins(pe_bytes, binary_name, guest_exe_path, config, None)
}

/// Loads, maps, binds, and executes an external PE64 executable buffer with an optional live
/// [`PluginRegistry`] (ABI v2 `IMPORT_PROVIDER` and guest lifecycle hooks).
pub fn execute_external_pe64_bytes_with_plugins(
    pe_bytes: &[u8],
    binary_name: &str,
    guest_exe_path: &str,
    config: &ExternalExecConfig,
    plugins: Option<Arc<PluginRegistry>>,
) -> Result<ExternalExecReport, AlError> {
    let inspection =
        inspect_external_pe64_bytes(pe_bytes, binary_name, config.host_dx_passthrough)?;
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        win64_exec::run_native_win64(pe_bytes, inspection, guest_exe_path, config, plugins)
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        linux64_exec::run_native_linux64(pe_bytes, inspection, guest_exe_path, config, plugins)
    }
    #[cfg(not(any(
        all(windows, target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "x86_64")
    )))]
    {
        let _ = (guest_exe_path, plugins);
        Err(AlError::new(
            ErrorKind::Unsupported,
            "runtime::external_exec",
            format!(
                "native PE64 execution of `{}` requires Windows x86_64 or Linux x86_64 host (inspection: {} imports, {} unresolved)",
                inspection.binary_name, inspection.total_imports, inspection.unresolved_imports
            ),
        ))
    }
}

fn detect_host_cpu_features() -> HostCpuFeatures {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let sse4_2 = std::is_x86_feature_detected!("sse4.2");
        let avx = std::is_x86_feature_detected!("avx");
        let avx2 = std::is_x86_feature_detected!("avx2");
        let xsave = std::is_x86_feature_detected!("xsave");
        #[cfg(target_arch = "x86_64")]
        let (sse4a_supported, clzero_supported) = {
            let max_ext = std::arch::x86_64::__cpuid(0x8000_0000).eax;
            let sse4a = if max_ext >= 0x8000_0001 {
                (std::arch::x86_64::__cpuid(0x8000_0001).ecx & (1 << 6)) != 0
            } else {
                false
            };
            let clzero = if max_ext >= 0x8000_0008 {
                (std::arch::x86_64::__cpuid_count(0x8000_0008, 0).ebx & 1) != 0
            } else {
                false
            };
            (sse4a, clzero)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let (sse4a_supported, clzero_supported) = (false, false);

        HostCpuFeatures {
            sse4_2,
            avx,
            avx2,
            xsave,
            sse4a_supported,
            clzero_supported,
        }
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        HostCpuFeatures::default()
    }
}

fn escape_json(s: &str) -> String {
    let clean = redact_and_sanitize_diagnostic(s);
    let mut out = String::with_capacity(clean.len() + 8);
    for ch in clean.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

#[cfg(any(
    all(windows, target_arch = "x86_64"),
    all(target_os = "linux", target_arch = "x86_64")
))]
mod x64_shared {
    use super::*;
    use crate::mapper::ExecutableThunkArena;
    use al_core::sha256_hex;
    #[cfg(windows)]
    pub(super) use al_hle::win64_os_ext::xinput_ext::XINPUT_CAPABILITIES as RawXInputCapabilities;
    use al_hle::D3D12ComBridge;
    use al_rhi::encode_png_rgba8;
    use std::pin::Pin;
    use std::ptr;
    use std::sync::atomic::{AtomicU64, Ordering};

    pub(super) struct CounterSlot {
        pub(super) dll_name: String,
        pub(super) symbol_name: String,
        pub(super) kind: ExternalSymbolBindingKind,
        pub(super) counter: Pin<Box<AtomicU64>>,
    }

    #[cfg(windows)]
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(super) struct RawXInputGamepad {
        pub(super) w_buttons: u16,
        pub(super) b_left_trigger: u8,
        pub(super) b_right_trigger: u8,
        pub(super) s_thumb_lx: i16,
        pub(super) s_thumb_ly: i16,
        pub(super) s_thumb_rx: i16,
        pub(super) s_thumb_ry: i16,
    }

    #[cfg(windows)]
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(super) struct RawXInputState {
        pub(super) dw_packet_number: u32,
        pub(super) gamepad: RawXInputGamepad,
    }

    #[cfg(windows)]
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(super) struct RawXInputVibration {
        pub(super) w_left_motor_speed: u16,
        pub(super) w_right_motor_speed: u16,
    }

    pub(super) fn parse_ordinal_hint(s: &str) -> u16 {
        s.strip_prefix('#')
            .and_then(|rest| rest.trim().parse::<u16>().ok())
            .unwrap_or(0)
    }

    // Spec: https://learn.microsoft.com/en-us/cpp/build/prolog-and-epilog#chkstk
    // Unwind intrinsics and stack-probe helpers (`__chkstk` takes probe size in RAX and must
    // preserve all registers and RFLAGS) must never be wrapped in `emit_counter_tail_jump`.
    pub(super) fn is_direct_unwind_intrinsic(sym_name: &str) -> bool {
        matches!(
            sym_name,
            "RtlCaptureContext"
                | "RtlRestoreContext"
                | "RtlUnwind"
                | "RtlUnwindEx"
                | "RtlVirtualUnwind"
                | "__C_specific_handler"
                | "__CxxFrameHandler3"
                | "__CxxFrameHandler4"
                | "__chkstk"
                | "_chkstk"
                | "___chkstk_ms"
        )
    }

    #[repr(C)]
    pub(super) struct Win64Hostent {
        pub(super) h_name: *const u8,
        pub(super) h_aliases: *const *const u8,
        pub(super) h_addrtype: i16,
        pub(super) h_length: i16,
        pub(super) _pad: u32,
        pub(super) h_addr_list: *const *const u8,
    }

    pub(super) struct LoopbackHostentStorage {
        name: [u8; 10],
        addr: [u8; 4],
        aliases: [*const u8; 1],
        addrs: [*const u8; 2],
        hostent: Win64Hostent,
    }

    impl LoopbackHostentStorage {
        pub(super) fn new() -> Self {
            Self {
                name: *b"localhost\0",
                addr: [127, 0, 0, 1],
                aliases: [ptr::null()],
                addrs: [ptr::null(); 2],
                hostent: Win64Hostent {
                    h_name: ptr::null(),
                    h_aliases: ptr::null(),
                    h_addrtype: 2, // AF_INET
                    h_length: 4,
                    _pad: 0,
                    h_addr_list: ptr::null(),
                },
            }
        }

        pub(super) fn as_hostent_ptr(&mut self) -> *mut Win64Hostent {
            self.hostent.h_name = self.name.as_ptr();
            self.hostent.h_aliases = self.aliases.as_ptr();
            self.addrs[0] = self.addr.as_ptr();
            self.addrs[1] = ptr::null();
            self.hostent.h_addr_list = self.addrs.as_ptr();
            &raw mut self.hostent
        }
    }

    pub(super) fn to_wide_z(s: &str) -> Vec<u16> {
        let mut w: Vec<u16> = s.encode_utf16().collect();
        w.push(0);
        w
    }

    pub(super) unsafe fn read_cstr(ptr_val: *const u8) -> Option<String> {
        if ptr_val.is_null() || (ptr_val as usize) < 0x10000 {
            return None;
        }
        let mut bytes = Vec::new();
        for i in 0..4096usize {
            let b = *ptr_val.add(i);
            if b == 0 {
                return Some(String::from_utf8_lossy(&bytes).into_owned());
            }
            bytes.push(b);
        }
        None
    }

    pub(super) unsafe fn read_wstr(ptr_val: *const u16) -> Option<String> {
        if ptr_val.is_null() || (ptr_val as usize) < 0x10000 {
            return None;
        }
        let mut units = Vec::new();
        for i in 0..2048usize {
            let u = *ptr_val.add(i);
            if u == 0 {
                return Some(String::from_utf16_lossy(&units));
            }
            units.push(u);
        }
        None
    }

    pub(super) unsafe fn write_cstr_buf(dst: *mut u8, cap: usize, value: &str) -> u32 {
        if dst.is_null() || (dst as usize) < 0x10000 || cap == 0 {
            return 0;
        }
        let bytes = value.as_bytes();
        let n = bytes.len().min(cap - 1);
        ptr::copy_nonoverlapping(bytes.as_ptr(), dst, n);
        *dst.add(n) = 0;
        u32::try_from(n).unwrap_or(u32::MAX)
    }

    pub(super) unsafe fn write_wstr_buf(dst: *mut u16, cap: usize, value: &str) -> u32 {
        if dst.is_null() || (dst as usize) < 0x10000 || cap == 0 {
            return 0;
        }
        let units: Vec<u16> = value.encode_utf16().take(cap - 1).collect();
        let n = units.len();
        ptr::copy_nonoverlapping(units.as_ptr(), dst, n);
        *dst.add(n) = 0;
        u32::try_from(n).unwrap_or(u32::MAX)
    }

    pub(super) unsafe fn run_tls_callbacks(callbacks: &[u64], dll_handle: u64, reason: u32) {
        for &va in callbacks {
            if va != 0 {
                let cb: unsafe extern "win64" fn(u64, u32, u64) = std::mem::transmute::<
                    usize,
                    unsafe extern "win64" fn(u64, u32, u64),
                >(va as usize);
                cb(dll_handle, reason, 0);
            }
        }
    }

    pub(super) fn emit_counter_tail_jump(
        arena: &mut ExecutableThunkArena,
        counter_ptr: *const AtomicU64,
        target_addr: u64,
    ) -> Result<u64, AlError> {
        let mut stub = Vec::with_capacity(26);
        // mov rax, imm64_counter
        stub.extend_from_slice(&[0x48, 0xB8]);
        stub.extend_from_slice(&(counter_ptr as usize as u64).to_le_bytes());
        // lock inc qword ptr [rax]
        stub.extend_from_slice(&[0xF0, 0x48, 0xFF, 0x00]);
        // mov rax, imm64_target
        stub.extend_from_slice(&[0x48, 0xB8]);
        stub.extend_from_slice(&target_addr.to_le_bytes());
        // jmp rax
        stub.extend_from_slice(&[0xFF, 0xE0]);
        arena.emit_stub(&stub)
    }

    pub(super) use super::find_exec_slack_rva;
    pub(super) use super::sanitize_vmem_protect;

    // Spec (Win32 argv quoting): https://learn.microsoft.com/en-us/windows/win32/api/shellapi/nf-shellapi-commandlinetoargvw
    // "Backslashes are interpreted literally, unless they immediately precede a double quotation mark.
    //  If an even number of backslashes is followed by a double quotation mark, then one backslash is
    //  placed in argv for every pair of backslashes and the double quotation mark is interpreted as a
    //  string delimiter. If an odd number of backslashes is followed by a double quotation mark, then
    //  one backslash is placed in argv for every pair of backslashes and the double quotation mark is
    //  interpreted as an escape sequence by the remaining backslash, causing a literal double quotation
    //  mark to be placed in argv." Also: arguments are delimited by whitespace (space/tab); an empty
    //  argument is represented as "".
    fn append_win32_quoted_arg(cmd: &mut String, arg: &str) {
        let clean: std::borrow::Cow<'_, str> = if arg.contains('\0') {
            std::borrow::Cow::Owned(arg.replace('\0', ""))
        } else {
            std::borrow::Cow::Borrowed(arg)
        };
        let arg = clean.as_ref();
        let needs_quotes = arg.is_empty() || arg.chars().any(|c| c == ' ' || c == '\t' || c == '"');
        if !needs_quotes {
            cmd.push_str(arg);
            return;
        }

        cmd.push('"');
        let mut backslashes = 0usize;
        for ch in arg.chars() {
            match ch {
                '\\' => backslashes += 1,
                '"' => {
                    // Escape all pending backslashes, then escape the quote.
                    for _ in 0..(backslashes * 2 + 1) {
                        cmd.push('\\');
                    }
                    cmd.push('"');
                    backslashes = 0;
                }
                _ => {
                    for _ in 0..backslashes {
                        cmd.push('\\');
                    }
                    backslashes = 0;
                    cmd.push(ch);
                }
            }
        }
        // Escape trailing backslashes before the closing delimiter quote.
        for _ in 0..(backslashes * 2) {
            cmd.push('\\');
        }
        cmd.push('"');
    }

    pub(super) fn format_guest_cmdline(guest_exe_path: &str, args: &[String]) -> String {
        let mut cmd = String::new();
        append_win32_quoted_arg(&mut cmd, guest_exe_path);
        for arg in args {
            cmd.push(' ');
            append_win32_quoted_arg(&mut cmd, arg);
        }
        cmd
    }

    pub(super) fn collect_counter_stats(
        counters: &[CounterSlot],
    ) -> (BTreeMap<String, u64>, Vec<SymbolCallStat>, u64) {
        let mut per_dll_call_counts: BTreeMap<String, u64> = BTreeMap::new();
        let mut symbol_call_stats = Vec::new();
        let mut host_forwarded_calls_recorded = 0u64;
        for slot in counters {
            let count = slot.counter.load(Ordering::Relaxed);
            if count > 0 {
                *per_dll_call_counts
                    .entry(slot.dll_name.clone())
                    .or_insert(0) += count;
                if matches!(
                    slot.kind,
                    ExternalSymbolBindingKind::HostForwardedFunc
                        | ExternalSymbolBindingKind::HostForwardedData
                ) {
                    host_forwarded_calls_recorded += count;
                }
                symbol_call_stats.push(SymbolCallStat {
                    dll_name: slot.dll_name.clone(),
                    symbol_name: slot.symbol_name.clone(),
                    kind: slot.kind,
                    call_count: count,
                });
            }
        }
        symbol_call_stats.sort_by_key(|a| std::cmp::Reverse(a.call_count));
        (
            per_dll_call_counts,
            symbol_call_stats,
            host_forwarded_calls_recorded,
        )
    }

    pub(super) type CapturedPngMeta = (Option<(u32, u32)>, usize, Option<String>);

    pub(super) fn capture_present_png(
        d3d12_com: &D3D12ComBridge,
        png_path: &Path,
    ) -> Result<CapturedPngMeta, AlError> {
        let Some((mut rgba, cw, ch)) = d3d12_com.take_last_present_rgba8() else {
            return Err(AlError::invalid_input(
                "runtime::external_exec",
                "--capture requested, but the guest never presented a DXGI swapchain frame",
            ));
        };
        let non_black = rgba
            .chunks_exact(4)
            .filter(|px| px[0] > 0 || px[1] > 0 || px[2] > 0)
            .count();
        // Opaque DXGI swapchains ignore destination alpha (e.g., ClearColor/blend alpha = 0);
        // force alpha=255 so saved PNG captures match what appears on screen.
        for px in rgba.chunks_exact_mut(4) {
            px[3] = 255;
        }
        let png_bytes = encode_png_rgba8(&rgba, cw, ch);
        let sha = sha256_hex(&png_bytes);
        if let Some(parent) = png_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|err| {
                    AlError::new(
                        ErrorKind::Io,
                        "runtime::external_exec",
                        format!(
                            "failed creating capture directory `{}`: {err}",
                            parent.display()
                        ),
                    )
                })?;
            }
        }
        fs::write(png_path, &png_bytes).map_err(|err| {
            AlError::new(
                ErrorKind::Io,
                "runtime::external_exec",
                format!("failed writing capture PNG `{}`: {err}", png_path.display()),
            )
        })?;
        Ok((Some((cw, ch)), non_black, Some(sha)))
    }
}

/// Resolves a built-in HLE (or standard host) export pointer for `(dll_name, sym_name)` while
/// strictly bypassing any loaded plugin `IMPORT_OVERRIDE` or `IMPORT_PROVIDER` hooks.
///
/// Backed by the active platform's built-in HLE export table (and standard host system DLLs on
/// Windows) so `IMPORT_OVERRIDE` proxy/wrapper plugins can chain cleanly without recursing.
#[must_use]
pub fn resolve_builtin_import_addr(dll_name: &str, sym_name: &str) -> Option<u64> {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        win64_exec::resolve_builtin_import_addr(dll_name, sym_name)
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        linux64_exec::resolve_builtin_import_addr(dll_name, sym_name)
    }
    #[cfg(not(any(
        all(windows, target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "x86_64")
    )))]
    {
        let _ = (dll_name, sym_name);
        None
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "linux64_exec.rs"]
mod linux64_exec;

#[cfg(all(windows, target_arch = "x86_64"))]
mod win64_exec {
    use super::x64_shared::*;
    use super::*;
    use crate::guest_tls::GuestTlsModule;
    use crate::mapper::{ExecutableThunkArena, MappedPe64Image};
    use crate::seh::{RuntimeFunctionEntry, SehUnwindTable};
    use al_core::{HleCallDisposition, SubsystemDomain, TelemetryValue};
    use al_hle::{
        d3d12_agility::lookup_d3d12_agility_export,
        d3dcompiler::{
            hle_d3d_compile, hle_d3d_compile2, hle_d3d_compile_from_file, hle_d3d_create_blob,
            hle_d3d_reflect, D3dShaderMacro,
        },
        dstorage_get_factory_com, hle_d2d1_create_factory, hle_d3d11on12_create_device,
        hle_dwrite_create_factory, AudioInputComBridge, D3D12ComBridge, DStorageComBridge,
        GuestComObject, InputRuntime, SimulatedRhiDevice, SysServicesRuntime, ThreadingRuntime,
        VfsRouter, Win32XInputPoller,
    };
    use al_loader::{
        apply_base_relocations, parse_static_tls_from_mapped, rewrite_amd_isa_in_mapped_image,
        rewrite_guest_tls_slot0_in_mapped_image, TlsSlotManager, IMAGE_DIRECTORY_ENTRY_TLS,
    };
    use al_rhi::{resolve_cache_root, D3D12Device, GraphicsDevice, VulkanDevice};
    use al_shader::LocalShaderCache;
    use std::collections::BTreeSet;
    use std::ffi::c_void;
    use std::pin::Pin;
    use std::ptr;
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Instant;

    const PAGE_EXECUTE: u32 = 0x10;
    const PAGE_EXECUTE_READ: u32 = 0x20;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;
    const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
    const INFINITE: u32 = 0xFFFF_FFFF;
    const ERROR_MOD_NOT_FOUND: u32 = 126;
    const ERROR_PROC_NOT_FOUND: u32 = 127;
    const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x0000_0004;
    const GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT: u32 = 0x0000_0002;
    const HLE_SYNTHETIC_HMOD_BASE: u64 = 0x0000_7FFE_4000_0000;

    #[repr(C)]
    #[derive(Default)]
    struct MemoryBasicInformation {
        base_address: *mut c_void,
        allocation_base: *mut c_void,
        allocation_protect: u32,
        partition_id: u16,
        region_size: usize,
        state: u32,
        protect: u32,
        type_: u32,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const u8) -> *mut c_void;
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        fn LoadLibraryExA(
            lp_lib_file_name: *const u8,
            h_file: *mut c_void,
            dw_flags: u32,
        ) -> *mut c_void;
        fn LoadLibraryExW(
            lp_lib_file_name: *const u16,
            h_file: *mut c_void,
            dw_flags: u32,
        ) -> *mut c_void;
        fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
        fn GetModuleHandleA(lp_module_name: *const u8) -> *mut c_void;
        fn GetModuleHandleW(lp_module_name: *const u16) -> *mut c_void;
        fn GetModuleHandleExA(
            dw_flags: u32,
            lp_module_name: *const u8,
            ph_module: *mut *mut c_void,
        ) -> i32;
        fn GetModuleHandleExW(
            dw_flags: u32,
            lp_module_name: *const u16,
            ph_module: *mut *mut c_void,
        ) -> i32;
        fn GetModuleFileNameA(h_module: *mut c_void, lp_filename: *mut u8, n_size: u32) -> u32;
        fn GetModuleFileNameW(h_module: *mut c_void, lp_filename: *mut u16, n_size: u32) -> u32;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *const c_void;
        fn SetLastError(dw_err_code: u32);
        fn GetLastError() -> u32;
        fn CreateThread(
            lp_thread_attributes: *mut c_void,
            dw_stack_size: usize,
            lp_start_address: unsafe extern "win64" fn(*mut c_void) -> u32,
            lp_parameter: *mut c_void,
            dw_creation_flags: u32,
            lp_thread_id: *mut u32,
        ) -> *mut c_void;
        fn ExitThread(dw_exit_code: u32) -> !;
        fn WaitForSingleObject(h_handle: *mut c_void, dw_milliseconds: u32) -> u32;
        fn GetExitCodeThread(h_thread: *mut c_void, lp_exit_code: *mut u32) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn TerminateProcess(h_process: *mut c_void, u_exit_code: u32) -> i32;
        fn VirtualProtect(
            lp_address: *mut c_void,
            dw_size: usize,
            fl_new_protect: u32,
            lpfl_old_protect: *mut u32,
        ) -> i32;
        fn VirtualQuery(
            lp_address: *const c_void,
            lp_buffer: *mut MemoryBasicInformation,
            dw_length: usize,
        ) -> usize;
        fn RtlLookupFunctionEntry(
            control_pc: u64,
            image_base: *mut u64,
            history_table: *mut c_void,
        ) -> *const RuntimeFunctionEntry;
        fn AddVectoredExceptionHandler(first: u32, handler: *const c_void) -> *mut c_void;
        fn RemoveVectoredExceptionHandler(handle: *mut c_void) -> u32;
        fn SetUnhandledExceptionFilter(
            lp_top_level_exception_filter: *const c_void,
        ) -> *const c_void;
        fn FlsAlloc(lp_callback: *const c_void) -> u32;
        fn FlsFree(dw_fls_index: u32) -> i32;
    }

    static EXEC_SERIAL_LOCK: Mutex<()> = Mutex::new(());
    static ACTIVE_ENV: Mutex<Option<Arc<ExternalExecEnv>>> = Mutex::new(None);

    #[derive(Default)]
    struct Ws2Procs {
        wsa_startup: Option<unsafe extern "win64" fn(u16, *mut c_void) -> i32>,
        wsa_cleanup: Option<unsafe extern "win64" fn() -> i32>,
        wsa_get_last_error: Option<unsafe extern "win64" fn() -> i32>,
        wsa_set_last_error: Option<unsafe extern "win64" fn(i32)>,
        socket: Option<unsafe extern "win64" fn(i32, i32, i32) -> usize>,
        closesocket: Option<unsafe extern "win64" fn(usize) -> i32>,
        bind: Option<unsafe extern "win64" fn(usize, *const u8, i32) -> i32>,
        connect: Option<unsafe extern "win64" fn(usize, *const u8, i32) -> i32>,
        listen: Option<unsafe extern "win64" fn(usize, i32) -> i32>,
        accept: Option<unsafe extern "win64" fn(usize, *mut u8, *mut i32) -> usize>,
        getsockname: Option<unsafe extern "win64" fn(usize, *mut u8, *mut i32) -> i32>,
        ioctlsocket: Option<unsafe extern "win64" fn(usize, i32, *mut u32) -> i32>,
        select: Option<
            unsafe extern "win64" fn(
                i32,
                *mut c_void,
                *mut c_void,
                *mut c_void,
                *const c_void,
            ) -> i32,
        >,
        send: Option<unsafe extern "win64" fn(usize, *const u8, i32, i32) -> i32>,
        recv: Option<unsafe extern "win64" fn(usize, *mut u8, i32, i32) -> i32>,
        sendto: Option<unsafe extern "win64" fn(usize, *const u8, i32, i32, *const u8, i32) -> i32>,
        recvfrom:
            Option<unsafe extern "win64" fn(usize, *mut u8, i32, i32, *mut u8, *mut i32) -> i32>,
    }

    impl Ws2Procs {
        unsafe fn load() -> Self {
            let h = LoadLibraryA(c"ws2_32.dll".as_ptr().cast::<u8>());
            if h.is_null() {
                return Self::default();
            }
            macro_rules! sym {
                ($name:expr, $ty:ty) => {{
                    let p = GetProcAddress(h, $name.as_ptr().cast::<u8>());
                    if p.is_null() {
                        None
                    } else {
                        Some(std::mem::transmute::<*const c_void, $ty>(p))
                    }
                }};
            }
            Self {
                wsa_startup: sym!(
                    c"WSAStartup",
                    unsafe extern "win64" fn(u16, *mut c_void) -> i32
                ),
                wsa_cleanup: sym!(c"WSACleanup", unsafe extern "win64" fn() -> i32),
                wsa_get_last_error: sym!(c"WSAGetLastError", unsafe extern "win64" fn() -> i32),
                wsa_set_last_error: sym!(c"WSASetLastError", unsafe extern "win64" fn(i32)),
                socket: sym!(c"socket", unsafe extern "win64" fn(i32, i32, i32) -> usize),
                closesocket: sym!(c"closesocket", unsafe extern "win64" fn(usize) -> i32),
                bind: sym!(
                    c"bind",
                    unsafe extern "win64" fn(usize, *const u8, i32) -> i32
                ),
                connect: sym!(
                    c"connect",
                    unsafe extern "win64" fn(usize, *const u8, i32) -> i32
                ),
                listen: sym!(c"listen", unsafe extern "win64" fn(usize, i32) -> i32),
                accept: sym!(
                    c"accept",
                    unsafe extern "win64" fn(usize, *mut u8, *mut i32) -> usize
                ),
                getsockname: sym!(
                    c"getsockname",
                    unsafe extern "win64" fn(usize, *mut u8, *mut i32) -> i32
                ),
                ioctlsocket: sym!(
                    c"ioctlsocket",
                    unsafe extern "win64" fn(usize, i32, *mut u32) -> i32
                ),
                select: sym!(
                    c"select",
                    unsafe extern "win64" fn(
                        i32,
                        *mut c_void,
                        *mut c_void,
                        *mut c_void,
                        *const c_void,
                    ) -> i32
                ),
                send: sym!(
                    c"send",
                    unsafe extern "win64" fn(usize, *const u8, i32, i32) -> i32
                ),
                recv: sym!(
                    c"recv",
                    unsafe extern "win64" fn(usize, *mut u8, i32, i32) -> i32
                ),
                sendto: sym!(
                    c"sendto",
                    unsafe extern "win64" fn(usize, *const u8, i32, i32, *const u8, i32) -> i32
                ),
                recvfrom: sym!(
                    c"recvfrom",
                    unsafe extern "win64" fn(usize, *mut u8, i32, i32, *mut u8, *mut i32) -> i32
                ),
            }
        }
    }

    type FnVirtualAlloc = unsafe extern "win64" fn(*mut c_void, usize, u32, u32) -> *mut c_void;
    type FnVirtualAlloc2 = unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        usize,
        u32,
        u32,
        *mut c_void,
        u32,
    ) -> *mut c_void;
    type FnCreateFileMapping2 = unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        u32,
        u32,
        u32,
        u64,
        *const u16,
        *mut c_void,
        u32,
    ) -> *mut c_void;
    type FnMapViewOfFile3 = unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        *mut c_void,
        u64,
        usize,
        u32,
        u32,
        *mut c_void,
        u32,
    ) -> *mut c_void;
    type FnUnmapViewOfFile = unsafe extern "win64" fn(*const c_void) -> i32;
    type FnUnmapViewOfFile2 = unsafe extern "win64" fn(*mut c_void, *const c_void, u32) -> i32;
    type FnSetThreadDesc = unsafe extern "win64" fn(*mut c_void, *const u16) -> i32;
    type FnGetThreadDesc = unsafe extern "win64" fn(*mut c_void, *mut *mut u16) -> i32;
    type FnCreateWaitableTimerExW =
        unsafe extern "win64" fn(*mut c_void, *const u16, u32, u32) -> *mut c_void;
    type FnSetWaitableTimerEx = unsafe extern "win64" fn(
        *mut c_void,
        *const i64,
        i32,
        *const c_void,
        *mut c_void,
        *mut c_void,
        u32,
    ) -> i32;
    type FnGetLogicalProcInfoEx = unsafe extern "win64" fn(u32, *mut u8, *mut u32) -> i32;
    type FnSwitchToThread = unsafe extern "win64" fn() -> i32;
    type FnGetCurrentProcNumEx = unsafe extern "win64" fn(*mut [u8; 4]);
    type FnConvertThreadToFiber = unsafe extern "win64" fn(*mut c_void) -> *mut c_void;
    type FnConvertThreadToFiberEx = unsafe extern "win64" fn(*mut c_void, u32) -> *mut c_void;
    type FnConvertFiberToThread = unsafe extern "win64" fn() -> i32;
    type FnCreateFiber = unsafe extern "win64" fn(usize, *const c_void, *mut c_void) -> *mut c_void;
    type FnCreateFiberEx =
        unsafe extern "win64" fn(usize, usize, u32, *const c_void, *mut c_void) -> *mut c_void;
    type FnSwitchToFiber = unsafe extern "win64" fn(*mut c_void);
    type FnDeleteFiber = unsafe extern "win64" fn(*mut c_void);
    type FnCreateFileW = unsafe extern "win64" fn(
        *const u16,
        u32,
        u32,
        *mut c_void,
        u32,
        u32,
        *mut c_void,
    ) -> *mut c_void;
    type FnCreateFileA = unsafe extern "win64" fn(
        *const u8,
        u32,
        u32,
        *mut c_void,
        u32,
        u32,
        *mut c_void,
    ) -> *mut c_void;
    type FnGetFileAttributesW = unsafe extern "win64" fn(*const u16) -> u32;
    type FnFindFirstFileW = unsafe extern "win64" fn(*const u16, *mut c_void) -> *mut c_void;
    type FnNtCreateFile = unsafe extern "win64" fn(
        *mut *mut c_void,
        u32,
        *mut Win64ObjectAttributes,
        *mut c_void,
        *mut i64,
        u32,
        u32,
        u32,
        u32,
        *mut c_void,
        u32,
    ) -> i32;
    type FnNtOpenFile = unsafe extern "win64" fn(
        *mut *mut c_void,
        u32,
        *mut Win64ObjectAttributes,
        *mut c_void,
        u32,
        u32,
    ) -> i32;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Win64UnicodeString {
        length: u16,
        maximum_length: u16,
        buffer: *mut u16,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Win64ObjectAttributes {
        length: u32,
        root_directory: *mut c_void,
        object_name: *mut Win64UnicodeString,
        attributes: u32,
        security_descriptor: *mut c_void,
        security_quality_of_service: *mut c_void,
    }

    #[derive(Default)]
    struct Win64KernelProcs {
        virtual_alloc: Option<FnVirtualAlloc>,
        virtual_alloc2: Option<FnVirtualAlloc2>,
        create_file_mapping2: Option<FnCreateFileMapping2>,
        map_view_of_file3: Option<FnMapViewOfFile3>,
        unmap_view_of_file: Option<FnUnmapViewOfFile>,
        unmap_view_of_file2: Option<FnUnmapViewOfFile2>,
        set_thread_description: Option<FnSetThreadDesc>,
        get_thread_description: Option<FnGetThreadDesc>,
        create_waitable_timer_ex_w: Option<FnCreateWaitableTimerExW>,
        set_waitable_timer_ex: Option<FnSetWaitableTimerEx>,
        get_logical_proc_info_ex: Option<FnGetLogicalProcInfoEx>,
        switch_to_thread: Option<FnSwitchToThread>,
        get_current_proc_num_ex: Option<FnGetCurrentProcNumEx>,
        convert_thread_to_fiber: Option<FnConvertThreadToFiber>,
        convert_thread_to_fiber_ex: Option<FnConvertThreadToFiberEx>,
        convert_fiber_to_thread: Option<FnConvertFiberToThread>,
        create_fiber: Option<FnCreateFiber>,
        create_fiber_ex: Option<FnCreateFiberEx>,
        switch_to_fiber: Option<FnSwitchToFiber>,
        delete_fiber: Option<FnDeleteFiber>,
        create_file_w: Option<FnCreateFileW>,
        create_file_a: Option<FnCreateFileA>,
        get_file_attributes_w: Option<FnGetFileAttributesW>,
        find_first_file_w: Option<FnFindFirstFileW>,
        nt_create_file: Option<FnNtCreateFile>,
        nt_open_file: Option<FnNtOpenFile>,
    }

    impl Win64KernelProcs {
        unsafe fn load() -> Self {
            let h_kb = LoadLibraryA(c"kernelbase.dll".as_ptr().cast::<u8>());
            let h_k32 = LoadLibraryA(c"kernel32.dll".as_ptr().cast::<u8>());
            let h_nt = LoadLibraryA(c"ntdll.dll".as_ptr().cast::<u8>());
            macro_rules! ksym {
                ($name:expr, $ty:ty) => {{
                    let mut p = if !h_kb.is_null() {
                        GetProcAddress(h_kb, $name.as_ptr().cast::<u8>())
                    } else {
                        ptr::null()
                    };
                    if p.is_null() && !h_k32.is_null() {
                        p = GetProcAddress(h_k32, $name.as_ptr().cast::<u8>());
                    }
                    if p.is_null() {
                        None
                    } else {
                        Some(std::mem::transmute::<*const c_void, $ty>(p))
                    }
                }};
            }
            macro_rules! ntsym {
                ($name:expr, $ty:ty) => {{
                    let p = if !h_nt.is_null() {
                        GetProcAddress(h_nt, $name.as_ptr().cast::<u8>())
                    } else {
                        ptr::null()
                    };
                    if p.is_null() {
                        None
                    } else {
                        Some(std::mem::transmute::<*const c_void, $ty>(p))
                    }
                }};
            }
            Self {
                virtual_alloc: ksym!(c"VirtualAlloc", FnVirtualAlloc),
                virtual_alloc2: ksym!(c"VirtualAlloc2", FnVirtualAlloc2),
                create_file_mapping2: ksym!(c"CreateFileMapping2", FnCreateFileMapping2),
                map_view_of_file3: ksym!(c"MapViewOfFile3", FnMapViewOfFile3),
                unmap_view_of_file: ksym!(c"UnmapViewOfFile", FnUnmapViewOfFile),
                unmap_view_of_file2: ksym!(c"UnmapViewOfFile2", FnUnmapViewOfFile2),
                set_thread_description: ksym!(c"SetThreadDescription", FnSetThreadDesc),
                get_thread_description: ksym!(c"GetThreadDescription", FnGetThreadDesc),
                create_waitable_timer_ex_w: ksym!(
                    c"CreateWaitableTimerExW",
                    FnCreateWaitableTimerExW
                ),
                set_waitable_timer_ex: ksym!(c"SetWaitableTimerEx", FnSetWaitableTimerEx),
                get_logical_proc_info_ex: ksym!(
                    c"GetLogicalProcessorInformationEx",
                    FnGetLogicalProcInfoEx
                ),
                switch_to_thread: ksym!(c"SwitchToThread", FnSwitchToThread),
                get_current_proc_num_ex: ksym!(
                    c"GetCurrentProcessorNumberEx",
                    FnGetCurrentProcNumEx
                ),
                convert_thread_to_fiber: ksym!(c"ConvertThreadToFiber", FnConvertThreadToFiber),
                convert_thread_to_fiber_ex: ksym!(
                    c"ConvertThreadToFiberEx",
                    FnConvertThreadToFiberEx
                ),
                convert_fiber_to_thread: ksym!(c"ConvertFiberToThread", FnConvertFiberToThread),
                create_fiber: ksym!(c"CreateFiber", FnCreateFiber),
                create_fiber_ex: ksym!(c"CreateFiberEx", FnCreateFiberEx),
                switch_to_fiber: ksym!(c"SwitchToFiber", FnSwitchToFiber),
                delete_fiber: ksym!(c"DeleteFiber", FnDeleteFiber),
                create_file_w: ksym!(c"CreateFileW", FnCreateFileW),
                create_file_a: ksym!(c"CreateFileA", FnCreateFileA),
                get_file_attributes_w: ksym!(c"GetFileAttributesW", FnGetFileAttributesW),
                find_first_file_w: ksym!(c"FindFirstFileW", FnFindFirstFileW),
                nt_create_file: ntsym!(c"NtCreateFile", FnNtCreateFile),
                nt_open_file: ntsym!(c"NtOpenFile", FnNtOpenFile),
            }
        }
    }

    struct ExternalExecEnv {
        recorder: FlightRecorder,
        guest_base: u64,
        guest_size: u64,
        guest_exe_path: String,
        cmdline_a: Pin<Box<[u8]>>,
        cmdline_w: Pin<Box<[u16]>>,
        argv_cstrs: Vec<Pin<Box<[u8]>>>,
        argv_ptrs: Mutex<Pin<Box<[usize]>>>,
        tls_callback_vas: Vec<u64>,
        sys_services: Arc<SysServicesRuntime>,
        threading: Arc<ThreadingRuntime>,
        d3d12_com: Arc<D3D12ComBridge>,
        dstorage_com: Arc<DStorageComBridge>,
        kernel_procs: Win64KernelProcs,
        audio_input_com: Arc<AudioInputComBridge>,
        input_runtime: Arc<InputRuntime>,
        xinput_poller: Mutex<Win32XInputPoller>,
        ws2: Ws2Procs,
        flushall_fn: Option<unsafe extern "win64" fn() -> i32>,
        getmainargs_fn: Option<
            unsafe extern "win64" fn(
                *mut i32,
                *mut *mut *const u8,
                *mut *mut *const u8,
                i32,
                *mut c_void,
            ) -> i32,
        >,
        msvcrt_freopen_s_fn: Option<
            unsafe extern "win64" fn(*mut *mut c_void, *const u8, *const u8, *mut c_void) -> i32,
        >,
        ucrt_freopen_s_fn: Option<
            unsafe extern "win64" fn(*mut *mut c_void, *const u8, *const u8, *mut c_void) -> i32,
        >,
        msvcrt_fclose_fn: Option<unsafe extern "win64" fn(*mut c_void) -> i32>,
        ucrt_fclose_fn: Option<unsafe extern "win64" fn(*mut c_void) -> i32>,
        protected_console_streams: Mutex<Vec<usize>>,
        pinned_pdata: Mutex<BTreeMap<u64, Pin<Box<RuntimeFunctionEntry>>>>,
        hle_thunks: Mutex<BTreeMap<(String, String), u64>>,
        synthetic_hmods: Mutex<BTreeMap<String, u64>>,
        hmod_to_canonical: Mutex<BTreeMap<u64, String>>,
        plugins: Option<Arc<PluginRegistry>>,
        next_plugin_hmod: AtomicU64,
        patched_sidecar_hmods: Mutex<BTreeSet<u64>>,
        patched_sidecar_iat_slots: Mutex<Vec<(usize, u64)>>,
        guest_veh_handles: Mutex<Vec<usize>>,
        orig_unhandled_filter: Mutex<Option<usize>>,
        guest_fls_indices: Mutex<Vec<u32>>,
        guest_onexit_callbacks: Mutex<Vec<usize>>,
        guest_signal_handlers: Mutex<BTreeMap<i32, usize>>,
        counters: Mutex<Vec<CounterSlot>>,
        dynamic_load_library_calls: AtomicU64,
        dynamic_get_proc_address_calls: AtomicU64,
        guest_exited: AtomicBool,
        guest_exit_code: AtomicU32,
        exit_via: Mutex<String>,
    }

    impl ExternalExecEnv {
        fn get_env() -> Option<Arc<Self>> {
            ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .as_ref()
                .map(Arc::clone)
        }

        fn alloc_counter(
            &self,
            dll_name: &str,
            symbol_name: &str,
            kind: ExternalSymbolBindingKind,
        ) -> *const AtomicU64 {
            let mut list = self
                .counters
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let counter = Box::pin(AtomicU64::new(0));
            let ptr: *const AtomicU64 = &*counter;
            list.push(CounterSlot {
                dll_name: dll_name.to_owned(),
                symbol_name: symbol_name.to_owned(),
                kind,
                counter,
            });
            ptr
        }

        fn resolve_plugin_import_override(
            &self,
            dll_name: &str,
            canonical_dll: &str,
            sym_name: Option<&str>,
            ordinal: u16,
        ) -> Option<u64> {
            let reg = self.plugins.as_ref()?;
            if !reg.allow_import_override() {
                return None;
            }
            if let Some((ptr, _)) = reg.resolve_import_override(dll_name, sym_name, ordinal) {
                return Some(ptr as usize as u64);
            }
            if !canonical_dll.eq_ignore_ascii_case(dll_name) {
                if let Some((ptr, _)) =
                    reg.resolve_import_override(canonical_dll, sym_name, ordinal)
                {
                    return Some(ptr as usize as u64);
                }
            }
            None
        }

        fn has_vfs_overlays(&self) -> bool {
            self.plugins
                .as_ref()
                .is_some_and(|reg| reg.has_vfs_overlays())
        }

        fn resolve_plugin_vfs_path(&self, guest_path: &str) -> Option<PathBuf> {
            let reg = self.plugins.as_ref()?;
            if !reg.has_vfs_overlays() {
                return None;
            }
            if let Some((host, _)) = reg.resolve_vfs_path(guest_path) {
                return Some(host);
            }
            let norm = guest_path.replace('\\', "/");
            if norm != guest_path {
                if let Some((host, _)) = reg.resolve_vfs_path(&norm) {
                    return Some(host);
                }
            }
            None
        }

        fn resolve_plugin_import(
            &self,
            dll_name: &str,
            canonical_dll: &str,
            sym_name: Option<&str>,
            ordinal: u16,
        ) -> Option<u64> {
            let reg = self.plugins.as_ref()?;
            if let Some((ptr, _)) = reg.resolve_import(dll_name, sym_name, ordinal) {
                return Some(ptr as usize as u64);
            }
            if !canonical_dll.eq_ignore_ascii_case(dll_name) {
                if let Some((ptr, _)) = reg.resolve_import(canonical_dll, sym_name, ordinal) {
                    return Some(ptr as usize as u64);
                }
            }
            None
        }

        fn ensure_plugin_hmod(&self, canonical_dll: &str) -> u64 {
            let mut syn = self
                .synthetic_hmods
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(&h) = syn.get(canonical_dll) {
                return h;
            }
            let h = self.next_plugin_hmod.fetch_add(0x10000, Ordering::Relaxed);
            syn.insert(canonical_dll.to_owned(), h);
            self.hmod_to_canonical
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(h, canonical_dll.to_owned());
            h
        }

        fn run_guest_onexit_callbacks(&self) {
            loop {
                let next_cb = self
                    .guest_onexit_callbacks
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .pop();
                let Some(cb_addr) = next_cb else {
                    break;
                };
                if cb_addr != 0 {
                    unsafe {
                        let f: unsafe extern "win64" fn() -> i32 = std::mem::transmute(cb_addr);
                        let _ = f();
                    }
                }
            }
        }

        fn cleanup_host_registrations(&self) {
            let patched_slots = std::mem::take(
                &mut *self
                    .patched_sidecar_iat_slots
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
            );
            restore_patched_sidecar_iat_slots(patched_slots);
            if let Some(orig) = self
                .orig_unhandled_filter
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
            {
                unsafe {
                    let _ = SetUnhandledExceptionFilter(orig as *const c_void);
                }
            }
            let vehs = std::mem::take(
                &mut *self
                    .guest_veh_handles
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
            );
            for h in vehs {
                if h != 0 {
                    unsafe {
                        let _ = RemoveVectoredExceptionHandler(h as *mut c_void);
                    }
                }
            }
            let fls = std::mem::take(
                &mut *self
                    .guest_fls_indices
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
            );
            for idx in fls {
                unsafe {
                    let _ = FlsFree(idx);
                }
            }
        }

        fn record_exit_and_clean_env(env: Arc<Self>, code: u32, via: &str) {
            env.guest_exit_code.store(code, Ordering::Release);
            env.guest_exited.store(true, Ordering::Release);
            *env.exit_via
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = via.to_owned();
            env.run_guest_onexit_callbacks();
            let cbs = env.tls_callback_vas.clone();
            let base = env.guest_base;
            let flushall = env.flushall_fn;
            drop(env);
            unsafe {
                run_tls_callbacks(&cbs, base, 0);
                if let Some(flush) = flushall {
                    let _ = flush();
                }
            }
        }

        fn hle_thunk_for(&self, canonical_dll: &str, symbol_name: &str) -> Option<u64> {
            let resolved_sym =
                resolve_ordinal_symbol(canonical_dll, parse_ordinal_hint(symbol_name))
                    .unwrap_or(symbol_name);
            let map = self
                .hle_thunks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(&addr) = map.get(&(canonical_dll.to_owned(), resolved_sym.to_owned())) {
                return Some(addr);
            }
            if canonical_dll == "kernelbase.dll" {
                return map
                    .get(&("kernel32.dll".to_owned(), resolved_sym.to_owned()))
                    .copied();
            }
            if canonical_dll == "wsock32.dll" {
                return map
                    .get(&("ws2_32.dll".to_owned(), resolved_sym.to_owned()))
                    .copied();
            }
            if canonical_dll == "vcruntime140_1.dll" {
                return map
                    .get(&("vcruntime140.dll".to_owned(), resolved_sym.to_owned()))
                    .copied();
            }
            None
        }
    }

    fn is_executable_protect(prot: u32) -> bool {
        (prot
            & (PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY))
            != 0
    }

    // ---- HLE Win64 ABI Hook Implementations ----

    unsafe extern "win64" fn hle_get_module_handle_a(name: *const u8) -> *mut c_void {
        let Some(env) = ExternalExecEnv::get_env() else {
            return GetModuleHandleA(name);
        };
        if name.is_null() {
            SetLastError(0);
            return env.guest_base as usize as *mut c_void;
        }
        if let Some(s) = read_cstr(name) {
            let canonical = canonical_module_name(&s);
            let hmod = env
                .synthetic_hmods
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&canonical)
                .copied();
            if let Some(h) = hmod {
                SetLastError(0);
                return h as usize as *mut c_void;
            }
        }
        GetModuleHandleA(name)
    }

    unsafe extern "win64" fn hle_get_module_handle_w(name: *const u16) -> *mut c_void {
        let Some(env) = ExternalExecEnv::get_env() else {
            return GetModuleHandleW(name);
        };
        if name.is_null() {
            SetLastError(0);
            return env.guest_base as usize as *mut c_void;
        }
        if let Some(s) = read_wstr(name) {
            let canonical = canonical_module_name(&s);
            let hmod = env
                .synthetic_hmods
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&canonical)
                .copied();
            if let Some(h) = hmod {
                SetLastError(0);
                return h as usize as *mut c_void;
            }
        }
        GetModuleHandleW(name)
    }

    unsafe extern "win64" fn hle_get_module_handle_ex_a(
        flags: u32,
        name: *const u8,
        out_mod: *mut *mut c_void,
    ) -> i32 {
        if out_mod.is_null() {
            SetLastError(87);
            return 0;
        }
        let Some(env) = ExternalExecEnv::get_env() else {
            return GetModuleHandleExA(flags, name, out_mod);
        };
        if (flags & GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS) != 0 {
            let addr = name as usize as u64;
            if addr >= env.guest_base && addr < env.guest_base.saturating_add(env.guest_size) {
                *out_mod = env.guest_base as usize as *mut c_void;
                SetLastError(0);
                return 1;
            }
            return GetModuleHandleExA(flags, name, out_mod);
        }
        if name.is_null() {
            *out_mod = env.guest_base as usize as *mut c_void;
            SetLastError(0);
            return 1;
        }
        let _ = GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
        GetModuleHandleExA(flags, name, out_mod)
    }

    unsafe extern "win64" fn hle_get_module_handle_ex_w(
        flags: u32,
        name: *const u16,
        out_mod: *mut *mut c_void,
    ) -> i32 {
        if out_mod.is_null() {
            SetLastError(87);
            return 0;
        }
        let Some(env) = ExternalExecEnv::get_env() else {
            return GetModuleHandleExW(flags, name, out_mod);
        };
        if (flags & GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS) != 0 {
            let addr = name as usize as u64;
            if addr >= env.guest_base && addr < env.guest_base.saturating_add(env.guest_size) {
                *out_mod = env.guest_base as usize as *mut c_void;
                SetLastError(0);
                return 1;
            }
            return GetModuleHandleExW(flags, name, out_mod);
        }
        if name.is_null() {
            *out_mod = env.guest_base as usize as *mut c_void;
            SetLastError(0);
            return 1;
        }
        GetModuleHandleExW(flags, name, out_mod)
    }

    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/libloaderapi/nf-libloaderapi-getmodulefilenamea
    unsafe extern "win64" fn hle_get_module_file_name_a(
        h_module: *mut c_void,
        buf: *mut u8,
        size: u32,
    ) -> u32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            if h_module.is_null() || (h_module as usize as u64) == env.guest_base {
                if size == 0 || buf.is_null() {
                    SetLastError(122); // ERROR_INSUFFICIENT_BUFFER
                    return 0;
                }
                let written = write_cstr_buf(buf, size as usize, &env.guest_exe_path);
                if env.guest_exe_path.len() >= size as usize {
                    SetLastError(122); // ERROR_INSUFFICIENT_BUFFER
                    return size;
                }
                SetLastError(0);
                return written;
            }
        }
        GetModuleFileNameA(h_module, buf, size)
    }

    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/libloaderapi/nf-libloaderapi-getmodulefilenamew
    unsafe extern "win64" fn hle_get_module_file_name_w(
        h_module: *mut c_void,
        buf: *mut u16,
        size: u32,
    ) -> u32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            if h_module.is_null() || (h_module as usize as u64) == env.guest_base {
                if size == 0 || buf.is_null() {
                    SetLastError(122); // ERROR_INSUFFICIENT_BUFFER
                    return 0;
                }
                let needed = env.guest_exe_path.encode_utf16().count();
                let written = write_wstr_buf(buf, size as usize, &env.guest_exe_path);
                if needed >= size as usize {
                    SetLastError(122); // ERROR_INSUFFICIENT_BUFFER
                    return size;
                }
                SetLastError(0);
                return written;
            }
        }
        GetModuleFileNameW(h_module, buf, size)
    }

    pub(super) fn is_system_module_path(path: &str) -> bool {
        let normalized = path
            .trim_start_matches(r"\\?\")
            .replace('/', "\\")
            .to_ascii_lowercase();
        let sys_root = std::env::var_os("SystemRoot")
            .or_else(|| std::env::var_os("WINDIR"))
            .map(|v| {
                let mut s = v
                    .to_string_lossy()
                    .trim_start_matches(r"\\?\")
                    .replace('/', "\\")
                    .to_ascii_lowercase();
                if !s.ends_with('\\') {
                    s.push('\\');
                }
                s
            })
            .unwrap_or_else(|| "c:\\windows\\".to_owned());
        normalized.starts_with(&sys_root) || normalized.contains("\\windows\\system32\\")
    }

    pub(super) fn restore_patched_sidecar_iat_slots(patched_slots: Vec<(usize, u64)>) {
        const MEM_COMMIT: u32 = 0x1000;
        for (slot_addr, orig_val) in patched_slots.into_iter().rev() {
            let mut mbi = MemoryBasicInformation::default();
            if unsafe {
                VirtualQuery(
                    slot_addr as *const c_void,
                    &mut mbi,
                    std::mem::size_of::<MemoryBasicInformation>(),
                )
            } != 0
                && mbi.state == MEM_COMMIT
            {
                let mut old_prot = 0u32;
                if unsafe {
                    VirtualProtect(
                        slot_addr as *mut c_void,
                        8,
                        al_hle::PAGE_READWRITE,
                        &mut old_prot,
                    )
                } != 0
                {
                    unsafe {
                        ptr::write_unaligned(slot_addr as *mut u64, orig_val);
                    }
                    let mut dummy = 0u32;
                    unsafe {
                        let _ = VirtualProtect(slot_addr as *mut c_void, 8, old_prot, &mut dummy);
                    }
                }
            }
        }
    }

    unsafe fn patch_loaded_sidecar_iat(env: &ExternalExecEnv, hmod: *mut c_void) {
        patch_loaded_sidecar_iat_depth(env, hmod, 0);
    }

    unsafe fn patch_loaded_sidecar_iat_depth(
        env: &ExternalExecEnv,
        hmod: *mut c_void,
        depth: usize,
    ) {
        const MAX_SIDECAR_DEPTH: usize = 16;
        const MAX_SIDECAR_IAT_SLOTS: usize = 65_536;
        if depth >= MAX_SIDECAR_DEPTH || hmod.is_null() || ((hmod as usize) & 3) != 0 {
            return;
        }
        let hmod_u64 = hmod as usize as u64;
        let host_exe_hmod = GetModuleHandleW(ptr::null()) as usize as u64;
        if hmod_u64 == env.guest_base || hmod_u64 == host_exe_hmod {
            return;
        }
        let is_syn = env
            .synthetic_hmods
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .any(|&v| v == hmod_u64);
        if is_syn {
            return;
        }
        {
            let mut seen = env
                .patched_sidecar_hmods
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !seen.insert(hmod_u64) {
                return;
            }
        }

        let mut path_buf = [0u16; 512];
        let path_len = (GetModuleFileNameW(hmod, path_buf.as_mut_ptr(), path_buf.len() as u32)
            as usize)
            .min(path_buf.len());
        if path_len == 0 {
            return;
        }
        let full_path = String::from_utf16_lossy(&path_buf[..path_len]);
        if is_system_module_path(&full_path) {
            return;
        }

        let base = hmod as usize;
        let mut mbi = MemoryBasicInformation::default();
        if VirtualQuery(
            base as *const c_void,
            &mut mbi,
            std::mem::size_of::<MemoryBasicInformation>(),
        ) == 0
            || mbi.region_size < 0x100
        {
            return;
        }
        if ptr::read_unaligned(base as *const u16) != 0x5A4D {
            return;
        }
        let e_lfanew = ptr::read_unaligned((base + 0x3C) as *const u32) as usize;
        if !(0x40..0x10000).contains(&e_lfanew)
            || !e_lfanew
                .checked_add(4 + 20 + 128)
                .is_some_and(|need| need <= mbi.region_size)
        {
            return;
        }
        if ptr::read_unaligned((base + e_lfanew) as *const u32) != 0x0000_4550 {
            return;
        }
        let file_hdr = base + e_lfanew + 4;
        let machine = ptr::read_unaligned(file_hdr as *const u16);
        let size_of_opt = ptr::read_unaligned((file_hdr + 16) as *const u16) as usize;
        if machine != 0x8664 || size_of_opt < 128 {
            return;
        }
        let opt_hdr = file_hdr + 20;
        let magic = ptr::read_unaligned(opt_hdr as *const u16);
        if magic != 0x020B {
            return;
        }
        let size_of_image = ptr::read_unaligned((opt_hdr + 56) as *const u32) as usize;
        let num_dirs = ptr::read_unaligned((opt_hdr + 108) as *const u32);
        if num_dirs < 2 || size_of_image < opt_hdr - base + size_of_opt {
            return;
        }
        let import_rva = ptr::read_unaligned((opt_hdr + 120) as *const u32) as usize;
        let import_size = ptr::read_unaligned((opt_hdr + 124) as *const u32) as usize;
        if import_rva == 0 || import_size < 20 || import_rva >= size_of_image {
            return;
        }

        let mut desc_off = import_rva;
        let desc_limit = import_rva.saturating_add(import_size).min(size_of_image);
        while desc_off + 20 <= desc_limit {
            let orig_first_thunk = ptr::read_unaligned((base + desc_off) as *const u32) as usize;
            let name_rva = ptr::read_unaligned((base + desc_off + 12) as *const u32) as usize;
            let first_thunk = ptr::read_unaligned((base + desc_off + 16) as *const u32) as usize;
            desc_off += 20;
            if name_rva == 0 || first_thunk == 0 {
                break;
            }
            if name_rva >= size_of_image || first_thunk >= size_of_image {
                continue;
            }
            let Some(dll_name) = read_cstr((base + name_rva) as *const u8) else {
                continue;
            };
            let canon = canonical_module_name(&dll_name);
            if orig_first_thunk != 0 && orig_first_thunk < size_of_image {
                let mut slot_idx = 0usize;
                while slot_idx < MAX_SIDECAR_IAT_SLOTS {
                    let Some(byte_off) = slot_idx.checked_mul(8) else {
                        break;
                    };
                    let (Some(ilt_rva), Some(iat_rva)) = (
                        orig_first_thunk.checked_add(byte_off),
                        first_thunk.checked_add(byte_off),
                    ) else {
                        break;
                    };
                    if !ilt_rva.checked_add(8).is_some_and(|e| e <= size_of_image)
                        || !iat_rva.checked_add(8).is_some_and(|e| e <= size_of_image)
                    {
                        break;
                    }
                    let ilt_val = ptr::read_unaligned((base + ilt_rva) as *const u64);
                    if ilt_val == 0 {
                        break;
                    }
                    let sym_name = if (ilt_val & (1u64 << 63)) != 0 {
                        let ord = (ilt_val & 0xFFFF) as u16;
                        resolve_ordinal_symbol(&dll_name, ord)
                            .map_or_else(|| format!("#{ord}"), str::to_owned)
                    } else {
                        let hint_rva = (ilt_val & 0xFFFF_FFFF) as usize;
                        if !hint_rva.checked_add(2).is_some_and(|e| e < size_of_image) {
                            slot_idx += 1;
                            continue;
                        }
                        match read_cstr((base + hint_rva + 2) as *const u8) {
                            Some(s) => s,
                            None => {
                                slot_idx += 1;
                                continue;
                            }
                        }
                    };
                    if let Some(hle_addr) = env.hle_thunk_for(&canon, &sym_name) {
                        let slot_ptr = (base + iat_rva) as *mut c_void;
                        let orig_val = ptr::read_unaligned(slot_ptr as *const u64);
                        let mut old_prot = 0u32;
                        if VirtualProtect(slot_ptr, 8, al_hle::PAGE_READWRITE, &mut old_prot) != 0 {
                            ptr::write_unaligned(slot_ptr as *mut u64, hle_addr);
                            let mut dummy = 0u32;
                            let _ = VirtualProtect(slot_ptr, 8, old_prot, &mut dummy);
                            if orig_val != hle_addr {
                                env.patched_sidecar_iat_slots
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                                    .push((slot_ptr as usize, orig_val));
                            }
                        }
                    }
                    slot_idx += 1;
                }
            }
            let child_w = to_wide_z(&dll_name);
            let child_hmod = GetModuleHandleW(child_w.as_ptr());
            if !child_hmod.is_null() {
                patch_loaded_sidecar_iat_depth(env, child_hmod, depth + 1);
            }
        }
    }

    fn load_library_common(
        env: &ExternalExecEnv,
        raw_name: &str,
        wide: bool,
        flags: u32,
    ) -> *mut c_void {
        env.dynamic_load_library_calls
            .fetch_add(1, Ordering::Relaxed);
        let canonical = canonical_module_name(raw_name);
        if let Some(&syn) = env
            .synthetic_hmods
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&canonical)
        {
            env.recorder.record_hle_call(
                "KERNEL32.dll",
                if wide { "LoadLibraryW" } else { "LoadLibraryA" },
                HleCallDisposition::Handled,
            );
            unsafe { SetLastError(0) };
            return syn as usize as *mut c_void;
        }

        // Check whether this module is already mapped before loading so a newly
        // attached host DLL has a brief settle window for DllMain threadpool
        // work (e.g. async InputHost init) before guest code inspects/hooks its IAT.
        const NO_INIT_LOAD_FLAGS: u32 = 0x0000_0063;
        let may_attach_new_dll = (flags & NO_INIT_LOAD_FLAGS) == 0;
        let (real_hmod, was_already_loaded) = unsafe {
            if wide {
                let w = to_wide_z(raw_name);
                let prev = if may_attach_new_dll {
                    !GetModuleHandleW(w.as_ptr()).is_null()
                } else {
                    true
                };
                let h = if flags != 0 {
                    LoadLibraryExW(w.as_ptr(), ptr::null_mut(), flags)
                } else {
                    LoadLibraryW(w.as_ptr())
                };
                (h, prev)
            } else {
                let mut c = raw_name.as_bytes().to_vec();
                c.push(0);
                let prev = if may_attach_new_dll {
                    !GetModuleHandleA(c.as_ptr()).is_null()
                } else {
                    true
                };
                let h = if flags != 0 {
                    LoadLibraryExA(c.as_ptr(), ptr::null_mut(), flags)
                } else {
                    LoadLibraryA(c.as_ptr())
                };
                (h, prev)
            }
        };

        if !real_hmod.is_null() {
            let first_insert = env
                .hmod_to_canonical
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(real_hmod as usize as u64, canonical)
                .is_none();
            if may_attach_new_dll {
                unsafe {
                    patch_loaded_sidecar_iat(env, real_hmod);
                }
            }
            env.recorder.record_hle_call(
                "KERNEL32.dll",
                if wide { "LoadLibraryW" } else { "LoadLibraryA" },
                HleCallDisposition::Handled,
            );
            if may_attach_new_dll && !was_already_loaded && first_insert {
                std::thread::sleep(std::time::Duration::from_millis(3));
            }
            unsafe { SetLastError(0) };
        } else {
            if let Some(ref reg) = env.plugins {
                if reg.resolve_import(raw_name, None, 0).is_some()
                    || (!canonical.eq_ignore_ascii_case(raw_name)
                        && reg.resolve_import(&canonical, None, 0).is_some())
                {
                    let h = env.ensure_plugin_hmod(&canonical);
                    env.recorder.record_hle_call(
                        "KERNEL32.dll",
                        if wide { "LoadLibraryW" } else { "LoadLibraryA" },
                        HleCallDisposition::Handled,
                    );
                    unsafe { SetLastError(0) };
                    return h as usize as *mut c_void;
                }
            }
            let err = unsafe { GetLastError() };
            if err == 0 {
                unsafe { SetLastError(ERROR_MOD_NOT_FOUND) };
            }
        }
        real_hmod
    }

    unsafe extern "win64" fn hle_load_library_a(name: *const u8) -> *mut c_void {
        let Some(env) = ExternalExecEnv::get_env() else {
            return LoadLibraryA(name);
        };
        let Some(s) = read_cstr(name) else {
            SetLastError(ERROR_MOD_NOT_FOUND);
            return ptr::null_mut();
        };
        load_library_common(&env, &s, false, 0)
    }

    unsafe extern "win64" fn hle_load_library_w(name: *const u16) -> *mut c_void {
        let Some(env) = ExternalExecEnv::get_env() else {
            return LoadLibraryW(name);
        };
        let Some(s) = read_wstr(name) else {
            SetLastError(ERROR_MOD_NOT_FOUND);
            return ptr::null_mut();
        };
        load_library_common(&env, &s, true, 0)
    }

    unsafe extern "win64" fn hle_load_library_ex_a(
        name: *const u8,
        h_file: *mut c_void,
        flags: u32,
    ) -> *mut c_void {
        let Some(env) = ExternalExecEnv::get_env() else {
            return LoadLibraryExA(name, h_file, flags);
        };
        let Some(s) = read_cstr(name) else {
            SetLastError(ERROR_MOD_NOT_FOUND);
            return ptr::null_mut();
        };
        load_library_common(&env, &s, false, flags)
    }

    unsafe extern "win64" fn hle_load_library_ex_w(
        name: *const u16,
        h_file: *mut c_void,
        flags: u32,
    ) -> *mut c_void {
        let Some(env) = ExternalExecEnv::get_env() else {
            return LoadLibraryExW(name, h_file, flags);
        };
        let Some(s) = read_wstr(name) else {
            SetLastError(ERROR_MOD_NOT_FOUND);
            return ptr::null_mut();
        };
        load_library_common(&env, &s, true, flags)
    }

    unsafe extern "win64" fn hle_free_library(h_module: *mut c_void) -> i32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            let key = h_module as usize as u64;
            let is_syn = env
                .synthetic_hmods
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .values()
                .any(|&v| v == key);
            if is_syn {
                SetLastError(0);
                return 1;
            }
        }
        FreeLibrary(h_module)
    }

    unsafe fn identify_hmod_canonical(
        env: &ExternalExecEnv,
        h_module: *mut c_void,
    ) -> Option<String> {
        let h = h_module as usize as u64;
        if let Some(found) = env
            .hmod_to_canonical
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&h)
            .cloned()
        {
            return Some(found);
        }
        let mut buf = [0u16; 512];
        let n = (GetModuleFileNameW(h_module, buf.as_mut_ptr(), buf.len() as u32) as usize)
            .min(buf.len());
        if n > 0 {
            let full = String::from_utf16_lossy(&buf[..n]);
            if let Some(file_name) = Path::new(&full).file_name().and_then(|x| x.to_str()) {
                let canon = canonical_module_name(file_name);
                env.hmod_to_canonical
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(h, canon.clone());
                return Some(canon);
            }
        }
        None
    }

    unsafe extern "win64" fn hle_get_proc_address(
        h_module: *mut c_void,
        proc_name: *const u8,
    ) -> *const c_void {
        let Some(env) = ExternalExecEnv::get_env() else {
            return GetProcAddress(h_module, proc_name);
        };
        env.dynamic_get_proc_address_calls
            .fetch_add(1, Ordering::Relaxed);
        if h_module.is_null() || proc_name.is_null() {
            SetLastError(ERROR_PROC_NOT_FOUND);
            return ptr::null();
        }
        let sym_label = if (proc_name as usize) <= 0xFFFF {
            format!("#{}", proc_name as usize)
        } else if let Some(s) = read_cstr(proc_name) {
            s
        } else {
            SetLastError(ERROR_PROC_NOT_FOUND);
            return ptr::null();
        };

        let is_syn = env
            .synthetic_hmods
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .any(|&v| v == (h_module as usize as u64));

        if let Some(canon) = identify_hmod_canonical(&env, h_module) {
            let (plugin_sym, plugin_ord) = if (proc_name as usize) <= 0xFFFF {
                (None, proc_name as usize as u16)
            } else {
                (Some(sym_label.as_str()), 0u16)
            };
            if let Some(plugin_addr) =
                env.resolve_plugin_import_override(&canon, &canon, plugin_sym, plugin_ord)
            {
                env.recorder
                    .record_hle_call(&canon, &sym_label, HleCallDisposition::Handled);
                SetLastError(0);
                return plugin_addr as usize as *const c_void;
            }
            if matches!(
                canon.as_str(),
                "d3d12.dll" | "d3d12_x.dll" | "d3d12_xs.dll" | "d3d12core.dll"
            ) && sym_label == "D3D12SDKVersion"
                && is_syn
            {
                if let Some(data_addr) = lookup_d3d12_agility_export("D3D12SDKVersion") {
                    env.recorder
                        .record_hle_call(&canon, &sym_label, HleCallDisposition::Handled);
                    SetLastError(0);
                    return data_addr as usize as *const c_void;
                }
            }
            if let Some(hle_addr) = env.hle_thunk_for(&canon, &sym_label) {
                env.recorder
                    .record_hle_call(&canon, &sym_label, HleCallDisposition::Handled);
                SetLastError(0);
                return hle_addr as usize as *const c_void;
            }
            if env.has_vfs_overlays() {
                if let Some(vfs_addr) = hle_vfs_overlay_target_addr_for(&canon, &sym_label) {
                    env.recorder
                        .record_hle_call(&canon, &sym_label, HleCallDisposition::Handled);
                    SetLastError(0);
                    return vfs_addr as usize as *const c_void;
                }
            }
            if !is_syn {
                let resolved = GetProcAddress(h_module, proc_name);
                if !resolved.is_null() {
                    SetLastError(0);
                    return resolved;
                }
            }
            if let Some(plugin_addr) =
                env.resolve_plugin_import(&canon, &canon, plugin_sym, plugin_ord)
            {
                env.recorder
                    .record_hle_call(&canon, &sym_label, HleCallDisposition::Handled);
                SetLastError(0);
                return plugin_addr as usize as *const c_void;
            }
            SetLastError(ERROR_PROC_NOT_FOUND);
            return ptr::null();
        } else if is_syn {
            SetLastError(ERROR_PROC_NOT_FOUND);
            return ptr::null();
        }

        let resolved = GetProcAddress(h_module, proc_name);
        if resolved.is_null() {
            SetLastError(ERROR_PROC_NOT_FOUND);
        } else {
            SetLastError(0);
        }
        resolved
    }

    unsafe extern "win64" fn hle_get_command_line_a() -> *const u8 {
        if let Some(env) = ExternalExecEnv::get_env() {
            return env.cmdline_a.as_ptr();
        }
        c"guest.exe".as_ptr().cast::<u8>()
    }

    unsafe extern "win64" fn hle_get_command_line_w() -> *const u16 {
        if let Some(env) = ExternalExecEnv::get_env() {
            return env.cmdline_w.as_ptr();
        }
        ptr::null()
    }

    unsafe extern "win64" fn hle_rtl_lookup_function_entry(
        control_pc: u64,
        image_base: *mut u64,
        history_table: *mut c_void,
    ) -> *const RuntimeFunctionEntry {
        if let Some(env) = ExternalExecEnv::get_env() {
            if control_pc >= env.guest_base
                && control_pc < env.guest_base.saturating_add(env.guest_size)
            {
                if let Some((base, rf)) = env
                    .sys_services
                    .rtl_lookup_function_entry(control_pc, &env.recorder)
                {
                    if !image_base.is_null() {
                        *image_base = base;
                    }
                    let key = base ^ u64::from(rf.begin_rva);
                    let mut map = env
                        .pinned_pdata
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let pinned = map.entry(key).or_insert_with(|| {
                        Box::pin(RuntimeFunctionEntry {
                            begin_address: rf.begin_rva,
                            end_address: rf.end_rva,
                            unwind_info_address: rf.unwind_info_rva,
                        })
                    });
                    return (&**pinned) as *const RuntimeFunctionEntry;
                }
            }
        }
        RtlLookupFunctionEntry(control_pc, image_base, history_table)
    }

    struct WorkerStartPayload {
        env: Arc<ExternalExecEnv>,
        start_addr: unsafe extern "win64" fn(*mut c_void) -> u32,
        param: *mut c_void,
    }

    unsafe extern "win64" fn guest_worker_thread_entry(raw: *mut c_void) -> u32 {
        let (tls_cbs, guest_base, start_addr, param) = {
            let payload = Box::from_raw(raw.cast::<WorkerStartPayload>());
            (
                payload.env.tls_callback_vas.clone(),
                payload.env.guest_base,
                payload.start_addr,
                payload.param,
            )
        };
        run_tls_callbacks(&tls_cbs, guest_base, 2);
        let ret = (start_addr)(param);
        run_tls_callbacks(&tls_cbs, guest_base, 3);
        ret
    }

    unsafe extern "win64" fn hle_create_thread(
        lp_thread_attributes: *mut c_void,
        dw_stack_size: usize,
        lp_start_address: *const c_void,
        lp_parameter: *mut c_void,
        dw_creation_flags: u32,
        lp_thread_id: *mut u32,
    ) -> *mut c_void {
        let Some(start_fn) = (!lp_start_address.is_null()).then(|| {
            std::mem::transmute::<*const c_void, unsafe extern "win64" fn(*mut c_void) -> u32>(
                lp_start_address,
            )
        }) else {
            SetLastError(87);
            return ptr::null_mut();
        };
        let Some(env) = ExternalExecEnv::get_env() else {
            return CreateThread(
                lp_thread_attributes,
                dw_stack_size,
                start_fn,
                lp_parameter,
                dw_creation_flags,
                lp_thread_id,
            );
        };
        env.recorder
            .record_hle_call("KERNEL32.dll", "CreateThread", HleCallDisposition::Handled);
        let payload = Box::into_raw(Box::new(WorkerStartPayload {
            env,
            start_addr: start_fn,
            param: lp_parameter,
        }));
        let h = CreateThread(
            lp_thread_attributes,
            dw_stack_size,
            guest_worker_thread_entry,
            payload.cast::<c_void>(),
            dw_creation_flags,
            lp_thread_id,
        );
        if h.is_null() {
            drop(Box::from_raw(payload));
        }
        h
    }

    unsafe extern "win64" fn hle_exit_thread(exit_code: u32) -> ! {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder
                .record_hle_call("KERNEL32.dll", "ExitThread", HleCallDisposition::Handled);
            let cbs = env.tls_callback_vas.clone();
            let base = env.guest_base;
            drop(env);
            run_tls_callbacks(&cbs, base, 3);
        }
        ExitThread(exit_code)
    }

    unsafe extern "win64" fn hle_exit_process(exit_code: u32) -> ! {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder.record_hle_call(
                "KERNEL32.dll",
                "ExitProcess",
                HleCallDisposition::Handled,
            );
            ExternalExecEnv::record_exit_and_clean_env(env, exit_code, "ExitProcess");
        }
        ExitThread(exit_code)
    }

    unsafe extern "win64" fn hle_terminate_process(h_process: *mut c_void, exit_code: u32) -> i32 {
        if h_process == GetCurrentProcess() {
            if let Some(env) = ExternalExecEnv::get_env() {
                env.recorder.record_hle_call(
                    "KERNEL32.dll",
                    "TerminateProcess",
                    HleCallDisposition::Handled,
                );
                ExternalExecEnv::record_exit_and_clean_env(env, exit_code, "TerminateProcess");
                ExitThread(exit_code);
            }
        }
        TerminateProcess(h_process, exit_code)
    }

    unsafe extern "win64" fn hle_msvcrt_exit(exit_code: i32) -> ! {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder
                .record_hle_call("msvcrt.dll", "exit", HleCallDisposition::Handled);
            ExternalExecEnv::record_exit_and_clean_env(env, exit_code as u32, "msvcrt_exit");
        }
        ExitThread(exit_code as u32)
    }

    unsafe extern "win64" fn hle_msvcrt_underscore_exit(exit_code: i32) -> ! {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder
                .record_hle_call("msvcrt.dll", "_exit", HleCallDisposition::Handled);
            ExternalExecEnv::record_exit_and_clean_env(env, exit_code as u32, "msvcrt_exit");
        }
        ExitThread(exit_code as u32)
    }

    unsafe extern "win64" fn hle_msvcrt_abort() -> ! {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder
                .record_hle_call("msvcrt.dll", "abort", HleCallDisposition::Handled);
            ExternalExecEnv::record_exit_and_clean_env(env, 3, "msvcrt_abort");
        }
        ExitThread(3)
    }

    unsafe extern "win64" fn hle_add_vectored_exception_handler(
        first: u32,
        handler: *const c_void,
    ) -> *mut c_void {
        let h = AddVectoredExceptionHandler(first, handler);
        if !h.is_null() {
            if let Some(env) = ExternalExecEnv::get_env() {
                env.guest_veh_handles
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(h as usize);
            }
        }
        h
    }

    unsafe extern "win64" fn hle_remove_vectored_exception_handler(handle: *mut c_void) -> u32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.guest_veh_handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .retain(|&x| x != (handle as usize));
        }
        RemoveVectoredExceptionHandler(handle)
    }

    unsafe extern "win64" fn hle_set_unhandled_exception_filter(
        filter: *const c_void,
    ) -> *const c_void {
        let prev = SetUnhandledExceptionFilter(filter);
        if let Some(env) = ExternalExecEnv::get_env() {
            let mut slot = env
                .orig_unhandled_filter
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if slot.is_none() {
                *slot = Some(prev as usize);
            }
        }
        prev
    }

    unsafe extern "win64" fn hle_fls_alloc(callback: *const c_void) -> u32 {
        let idx = FlsAlloc(callback);
        if idx != 0xFFFF_FFFF {
            if let Some(env) = ExternalExecEnv::get_env() {
                env.guest_fls_indices
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(idx);
            }
        }
        idx
    }

    unsafe extern "win64" fn hle_fls_free(dw_fls_index: u32) -> i32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.guest_fls_indices
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .retain(|&x| x != dw_fls_index);
        }
        FlsFree(dw_fls_index)
    }

    unsafe extern "win64" fn hle_msvcrt_onexit(func: *const c_void) -> *const c_void {
        if func.is_null() {
            return ptr::null();
        }
        if let Some(env) = ExternalExecEnv::get_env() {
            env.guest_onexit_callbacks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(func as usize);
            return func;
        }
        ptr::null()
    }

    unsafe extern "win64" fn hle_msvcrt_atexit(func: *const c_void) -> i32 {
        if hle_msvcrt_onexit(func).is_null() {
            -1
        } else {
            0
        }
    }

    unsafe extern "win64" fn hle_msvcrt_cexit() {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.run_guest_onexit_callbacks();
            if let Some(flush) = env.flushall_fn {
                let _ = flush();
            }
        }
    }

    unsafe extern "win64" fn hle_msvcrt_amsg_exit(rterrnum: i32) -> ! {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder
                .record_hle_call("msvcrt.dll", "_amsg_exit", HleCallDisposition::Handled);
            ExternalExecEnv::record_exit_and_clean_env(
                env,
                rterrnum.max(1) as u32,
                "msvcrt__amsg_exit",
            );
        }
        ExitThread(rterrnum.max(1) as u32)
    }

    unsafe extern "win64" fn hle_msvcrt_setusermatherr(_handler: *const c_void) {}

    unsafe extern "win64" fn hle_msvcrt_signal(sig: i32, func: *const c_void) -> *const c_void {
        if let Some(env) = ExternalExecEnv::get_env() {
            let mut map = env
                .guest_signal_handlers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let prev = map.insert(sig, func as usize).unwrap_or(0);
            return prev as *const c_void;
        }
        ptr::null()
    }

    unsafe extern "win64" fn hle_alloc_console() -> i32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder.record_hle_call(
                "kernel32.dll",
                "AllocConsole",
                HleCallDisposition::Handled,
            );
        }
        1
    }

    unsafe extern "win64" fn hle_free_console() -> i32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder.record_hle_call(
                "kernel32.dll",
                "FreeConsole",
                HleCallDisposition::Handled,
            );
        }
        1
    }

    unsafe fn is_console_redirect_path(file_name: *const u8) -> bool {
        if file_name.is_null() || (file_name as usize) < 0x10000 {
            return false;
        }
        let mut bytes = Vec::with_capacity(32);
        for i in 0..256usize {
            let b = *file_name.add(i);
            if b == 0 {
                break;
            }
            bytes.push(b);
        }
        let s = String::from_utf8_lossy(&bytes);
        let lower = s.trim().to_ascii_lowercase();
        let trimmed = lower.strip_prefix(r"\\.\").unwrap_or(&lower);
        matches!(trimmed, "con" | "conout$" | "conin$" | "conerr$")
    }

    unsafe fn hle_crt_freopen_s(
        is_ucrt: bool,
        p_file: *mut *mut c_void,
        file_name: *const u8,
        mode: *const u8,
        stream: *mut c_void,
    ) -> i32 {
        let Some(env) = ExternalExecEnv::get_env() else {
            return 22;
        };
        let mod_name = if is_ucrt {
            "ucrtbase.dll"
        } else {
            "msvcrt.dll"
        };
        env.recorder
            .record_hle_call(mod_name, "freopen_s", HleCallDisposition::Handled);
        if !p_file.is_null() {
            *p_file = ptr::null_mut();
        }
        if p_file.is_null() || stream.is_null() || file_name.is_null() || mode.is_null() {
            return 22;
        }
        if is_console_redirect_path(file_name) {
            *p_file = stream;
            let mut protected = env
                .protected_console_streams
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let addr = stream as usize;
            if !protected.contains(&addr) {
                protected.push(addr);
            }
            return 0;
        }
        {
            let mut protected = env
                .protected_console_streams
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            protected.retain(|&x| x != (stream as usize));
        }
        let host_fn = if is_ucrt {
            env.ucrt_freopen_s_fn
        } else {
            env.msvcrt_freopen_s_fn
        };
        if let Some(f) = host_fn {
            f(p_file, file_name, mode, stream)
        } else {
            22
        }
    }

    unsafe extern "win64" fn hle_msvcrt_freopen_s(
        p_file: *mut *mut c_void,
        file_name: *const u8,
        mode: *const u8,
        stream: *mut c_void,
    ) -> i32 {
        hle_crt_freopen_s(false, p_file, file_name, mode, stream)
    }

    unsafe extern "win64" fn hle_ucrt_freopen_s(
        p_file: *mut *mut c_void,
        file_name: *const u8,
        mode: *const u8,
        stream: *mut c_void,
    ) -> i32 {
        hle_crt_freopen_s(true, p_file, file_name, mode, stream)
    }

    unsafe fn hle_crt_fclose(is_ucrt: bool, stream: *mut c_void) -> i32 {
        if stream.is_null() {
            return -1;
        }
        let Some(env) = ExternalExecEnv::get_env() else {
            return -1;
        };
        let mod_name = if is_ucrt {
            "ucrtbase.dll"
        } else {
            "msvcrt.dll"
        };
        env.recorder
            .record_hle_call(mod_name, "fclose", HleCallDisposition::Handled);
        if env
            .protected_console_streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(&(stream as usize))
        {
            return 0;
        }
        let host_fn = if is_ucrt {
            env.ucrt_fclose_fn
        } else {
            env.msvcrt_fclose_fn
        };
        if let Some(f) = host_fn {
            f(stream)
        } else {
            -1
        }
    }

    unsafe extern "win64" fn hle_msvcrt_fclose(stream: *mut c_void) -> i32 {
        hle_crt_fclose(false, stream)
    }

    unsafe extern "win64" fn hle_ucrt_fclose(stream: *mut c_void) -> i32 {
        hle_crt_fclose(true, stream)
    }

    unsafe extern "win64" fn hle_msvcrt_getmainargs(
        argc: *mut i32,
        argv: *mut *mut *const u8,
        envp: *mut *mut *const u8,
        do_wildcard: i32,
        start_info: *mut c_void,
    ) -> i32 {
        let Some(env) = ExternalExecEnv::get_env() else {
            return 0;
        };
        let rc = if let Some(host_fn) = env.getmainargs_fn {
            host_fn(argc, argv, envp, do_wildcard, start_info)
        } else {
            0
        };
        if !argc.is_null() && !argv.is_null() && !env.argv_cstrs.is_empty() {
            *argc = env.argv_cstrs.len() as i32;
            let mut ptrs_guard = env
                .argv_ptrs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *argv = ptrs_guard.as_mut_ptr().cast::<*const u8>();
        }
        rc
    }

    unsafe extern "win64" fn hle_bcrypt_gen_random(
        _h_algorithm: *mut c_void,
        pb_buffer: *mut u8,
        cb_buffer: u32,
        _dw_flags: u32,
    ) -> i32 {
        if cb_buffer == 0 {
            return 0;
        }
        if pb_buffer.is_null() || (pb_buffer as usize) < 0x10000 {
            return 0xC000_000Du32 as i32;
        }
        let Some(env) = ExternalExecEnv::get_env() else {
            return 0xC000_0001u32 as i32;
        };
        let slice = std::slice::from_raw_parts_mut(pb_buffer, cb_buffer as usize);
        match al_hle::bcrypt_gen_random(slice, &env.recorder) {
            Ok(status) => status as i32,
            Err(_) => 0xC000_000Du32 as i32,
        }
    }

    unsafe extern "win64" fn hle_xinput_get_state(
        user_index: u32,
        p_state: *mut RawXInputState,
    ) -> u32 {
        if p_state.is_null() {
            return 87;
        }
        let Some(env) = ExternalExecEnv::get_env() else {
            return al_hle::ERROR_DEVICE_NOT_CONNECTED;
        };
        {
            let poller = env
                .xinput_poller
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let _ = poller.poll_into(&env.input_runtime);
        }
        match env
            .input_runtime
            .xinput_get_state(user_index, &env.recorder)
        {
            Ok(st) => {
                ptr::write_unaligned(
                    p_state,
                    RawXInputState {
                        dw_packet_number: st.packet_number,
                        gamepad: RawXInputGamepad {
                            w_buttons: st.gamepad.buttons,
                            b_left_trigger: st.gamepad.left_trigger,
                            b_right_trigger: st.gamepad.right_trigger,
                            s_thumb_lx: st.gamepad.thumb_lx,
                            s_thumb_ly: st.gamepad.thumb_ly,
                            s_thumb_rx: st.gamepad.thumb_rx,
                            s_thumb_ry: st.gamepad.thumb_ry,
                        },
                    },
                );
                0
            }
            Err(code) => code,
        }
    }

    unsafe extern "win64" fn hle_xinput_set_state(
        user_index: u32,
        p_vibration: *const RawXInputVibration,
    ) -> u32 {
        if p_vibration.is_null() {
            return 87;
        }
        let vib = ptr::read_unaligned(p_vibration);
        let Some(env) = ExternalExecEnv::get_env() else {
            return al_hle::ERROR_DEVICE_NOT_CONNECTED;
        };
        match env.input_runtime.xinput_set_state(
            user_index,
            u32::from(vib.w_left_motor_speed),
            u32::from(vib.w_right_motor_speed),
            &env.recorder,
        ) {
            Ok(_) => {
                let poller = env
                    .xinput_poller
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let _ = poller.forward_rumble(&env.input_runtime, user_index);
                0
            }
            Err(code) => code,
        }
    }

    unsafe extern "win64" fn hle_xinput_get_capabilities(
        user_index: u32,
        flags: u32,
        p_caps: *mut RawXInputCapabilities,
    ) -> u32 {
        if p_caps.is_null() {
            return 87;
        }
        let Some(env) = ExternalExecEnv::get_env() else {
            return al_hle::ERROR_DEVICE_NOT_CONNECTED;
        };
        match env
            .input_runtime
            .xinput_get_capabilities(user_index, flags, &env.recorder)
        {
            Ok(caps) => {
                // Spec: https://learn.microsoft.com/en-us/windows/win32/api/xinput/ns-xinput-xinput_capabilities
                ptr::write_unaligned(p_caps, RawXInputCapabilities::from_input(caps));
                0
            }
            Err(code) => code,
        }
    }

    // ---- D3D12 / DXGI / XAudio2 / GameInput COM Factory Hooks ----

    unsafe extern "win64" fn hle_create_dxgi_factory(
        _riid: *const c_void,
        pp_factory: *mut *mut c_void,
    ) -> i32 {
        if pp_factory.is_null() {
            return al_hle::d3d12_com::E_POINTER;
        }
        let Some(env) = ExternalExecEnv::get_env() else {
            return al_hle::d3d12_com::E_FAIL;
        };
        let ptr = env.d3d12_com.create_dxgi_factory4();
        *pp_factory = ptr.cast::<c_void>();
        0
    }

    unsafe extern "win64" fn hle_create_dxgi_factory2(
        _flags: u32,
        _riid: *const c_void,
        pp_factory: *mut *mut c_void,
    ) -> i32 {
        hle_create_dxgi_factory(_riid, pp_factory)
    }

    unsafe extern "win64" fn hle_dxgi_declare_adapter_removal_support() -> i32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.d3d12_com.recorder().record_hle_call(
                "dxgi.dll",
                "DXGIDeclareAdapterRemovalSupport",
                HleCallDisposition::Handled,
            );
        }
        0
    }

    unsafe extern "win64" fn hle_d3d12_create_device(
        _p_adapter: *mut c_void,
        _minimum_feature_level: u32,
        _riid: *const c_void,
        pp_device: *mut *mut c_void,
    ) -> i32 {
        let Some(env) = ExternalExecEnv::get_env() else {
            return al_hle::d3d12_com::E_FAIL;
        };
        if pp_device.is_null() {
            // Microsoft D3D12CreateDevice docs: when `ppDevice` is NULL and device
            // creation would succeed, return `S_FALSE` (`1`) instead of creating a device.
            return 1;
        }
        let ptr = env.d3d12_com.create_d3d12_device();
        *pp_device = ptr.cast::<c_void>();
        0
    }

    unsafe extern "win64" fn hle_d3d12_xbox_create_device(
        _p_adapter: *mut c_void,
        _p_params: *const c_void,
        _riid: *const c_void,
        pp_device: *mut *mut c_void,
    ) -> i32 {
        if pp_device.is_null() {
            return al_hle::d3d12_com::E_POINTER;
        }
        let Some(env) = ExternalExecEnv::get_env() else {
            return al_hle::d3d12_com::E_FAIL;
        };
        env.recorder.record_hle_call(
            "d3d12_x.dll",
            "D3D12XboxCreateDevice",
            HleCallDisposition::Handled,
        );
        let ptr = env.d3d12_com.xbox_create_device();
        *pp_device = ptr.cast::<c_void>();
        0
    }

    unsafe extern "win64" fn hle_dstorage_get_factory(
        riid: *const al_hle::Guid,
        ppv: *mut *mut c_void,
    ) -> i32 {
        let Some(env) = ExternalExecEnv::get_env() else {
            return al_hle::d3d12_com::E_FAIL;
        };
        dstorage_get_factory_com(&env.dstorage_com, riid, ppv)
    }

    unsafe extern "win64" fn hle_dstorage_set_configuration(_cfg: *const c_void) -> i32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder.record_hle_call(
                "dstorage.dll",
                "DStorageSetConfiguration",
                HleCallDisposition::Handled,
            );
        }
        al_hle::S_OK
    }

    unsafe extern "win64" fn hle_dstorage_create_compression_codec(
        _format: u32,
        _num_threads: u32,
        _riid: *const al_hle::Guid,
        ppv: *mut *mut c_void,
    ) -> i32 {
        if !ppv.is_null() {
            *ppv = ptr::null_mut();
        }
        0x8000_4001u32 as i32
    }

    // ---- Win64 VirtualAlloc2 / Mapping / Thread / Fiber HLE Hooks ----

    unsafe extern "win64" fn hle_virtual_alloc2(
        process: *mut c_void,
        base_addr: *mut c_void,
        size: usize,
        alloc_type: u32,
        protect: u32,
        ext_params: *mut c_void,
        param_count: u32,
    ) -> *mut c_void {
        let clean_prot = sanitize_vmem_protect(protect);
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder.record_hle_call(
                "kernelbase.dll",
                "VirtualAlloc2",
                HleCallDisposition::Handled,
            );
            if let Some(f) = env.kernel_procs.virtual_alloc2 {
                return f(
                    process,
                    base_addr,
                    size,
                    alloc_type,
                    clean_prot,
                    ext_params,
                    param_count,
                );
            }
            if let Some(f) = env.kernel_procs.virtual_alloc {
                return f(base_addr, size, alloc_type, clean_prot);
            }
        }
        ptr::null_mut()
    }

    unsafe extern "win64" fn hle_vfs_create_file_w(
        file_name: *const u16,
        desired_access: u32,
        share_mode: u32,
        sec_attrs: *mut c_void,
        creation_disposition: u32,
        flags_and_attrs: u32,
        template_file: *mut c_void,
    ) -> *mut c_void {
        let Some(env) = ExternalExecEnv::get_env() else {
            return usize::MAX as *mut c_void;
        };
        let Some(f) = env.kernel_procs.create_file_w else {
            return usize::MAX as *mut c_void;
        };
        if let Some(raw) = read_wstr(file_name) {
            if let Some(redirected) = env.resolve_plugin_vfs_path(&raw) {
                let wide = to_wide_z(&redirected.to_string_lossy());
                return f(
                    wide.as_ptr(),
                    desired_access,
                    share_mode,
                    sec_attrs,
                    creation_disposition,
                    flags_and_attrs,
                    template_file,
                );
            }
        }
        f(
            file_name,
            desired_access,
            share_mode,
            sec_attrs,
            creation_disposition,
            flags_and_attrs,
            template_file,
        )
    }

    unsafe extern "win64" fn hle_vfs_create_file_a(
        file_name: *const u8,
        desired_access: u32,
        share_mode: u32,
        sec_attrs: *mut c_void,
        creation_disposition: u32,
        flags_and_attrs: u32,
        template_file: *mut c_void,
    ) -> *mut c_void {
        let Some(env) = ExternalExecEnv::get_env() else {
            return usize::MAX as *mut c_void;
        };
        if let Some(raw) = read_cstr(file_name) {
            if let Some(redirected) = env.resolve_plugin_vfs_path(&raw) {
                if let Some(fw) = env.kernel_procs.create_file_w {
                    let wide = to_wide_z(&redirected.to_string_lossy());
                    return fw(
                        wide.as_ptr(),
                        desired_access,
                        share_mode,
                        sec_attrs,
                        creation_disposition,
                        flags_and_attrs,
                        template_file,
                    );
                }
            }
        }
        let Some(fa) = env.kernel_procs.create_file_a else {
            return usize::MAX as *mut c_void;
        };
        fa(
            file_name,
            desired_access,
            share_mode,
            sec_attrs,
            creation_disposition,
            flags_and_attrs,
            template_file,
        )
    }

    unsafe extern "win64" fn hle_vfs_get_file_attributes_w(file_name: *const u16) -> u32 {
        let Some(env) = ExternalExecEnv::get_env() else {
            return u32::MAX;
        };
        let Some(f) = env.kernel_procs.get_file_attributes_w else {
            return u32::MAX;
        };
        if let Some(raw) = read_wstr(file_name) {
            if let Some(redirected) = env.resolve_plugin_vfs_path(&raw) {
                let wide = to_wide_z(&redirected.to_string_lossy());
                return f(wide.as_ptr());
            }
        }
        f(file_name)
    }

    unsafe extern "win64" fn hle_vfs_find_first_file_w(
        file_name: *const u16,
        find_file_data: *mut c_void,
    ) -> *mut c_void {
        let Some(env) = ExternalExecEnv::get_env() else {
            return usize::MAX as *mut c_void;
        };
        let Some(f) = env.kernel_procs.find_first_file_w else {
            return usize::MAX as *mut c_void;
        };
        if let Some(raw) = read_wstr(file_name) {
            if !raw.contains('*') && !raw.contains('?') {
                if let Some(redirected) = env.resolve_plugin_vfs_path(&raw) {
                    let wide = to_wide_z(&redirected.to_string_lossy());
                    return f(wide.as_ptr(), find_file_data);
                }
            }
        }
        f(file_name, find_file_data)
    }

    unsafe fn redirect_nt_object_attributes(
        env: &ExternalExecEnv,
        obj_attrs: *mut Win64ObjectAttributes,
    ) -> Option<(Vec<u16>, Win64UnicodeString, Win64ObjectAttributes)> {
        if obj_attrs.is_null() {
            return None;
        }
        let orig = *obj_attrs;
        if orig.object_name.is_null() {
            return None;
        }
        let ustr = *orig.object_name;
        if ustr.buffer.is_null() || ustr.length == 0 {
            return None;
        }
        let units = (ustr.length as usize) / 2;
        let slice = std::slice::from_raw_parts(ustr.buffer, units);
        let raw = String::from_utf16_lossy(slice);
        let stripped = raw.strip_prefix(r"\??\").unwrap_or(&raw);
        let redirected = env
            .resolve_plugin_vfs_path(stripped)
            .or_else(|| env.resolve_plugin_vfs_path(&raw))?;
        let nt_str = format!(r"\??\{}", redirected.to_string_lossy().replace('/', "\\"));
        let wide: Vec<u16> = nt_str.encode_utf16().collect();
        let byte_len = u16::try_from(wide.len().saturating_mul(2)).ok()?;
        let new_ustr = Win64UnicodeString {
            length: byte_len,
            maximum_length: byte_len,
            buffer: ptr::null_mut(),
        };
        let mut new_oa = orig;
        new_oa.root_directory = ptr::null_mut();
        Some((wide, new_ustr, new_oa))
    }

    unsafe extern "win64" fn hle_vfs_nt_create_file(
        file_handle: *mut *mut c_void,
        desired_access: u32,
        object_attributes: *mut Win64ObjectAttributes,
        io_status_block: *mut c_void,
        allocation_size: *mut i64,
        file_attributes: u32,
        share_access: u32,
        create_disposition: u32,
        create_options: u32,
        ea_buffer: *mut c_void,
        ea_length: u32,
    ) -> i32 {
        let Some(env) = ExternalExecEnv::get_env() else {
            return -1073741823i32; // STATUS_UNSUCCESSFUL
        };
        let Some(f) = env.kernel_procs.nt_create_file else {
            return -1073741823i32;
        };
        if let Some((mut wide, mut new_ustr, mut new_oa)) =
            redirect_nt_object_attributes(&env, object_attributes)
        {
            new_ustr.buffer = wide.as_mut_ptr();
            new_oa.object_name = &mut new_ustr;
            return f(
                file_handle,
                desired_access,
                &mut new_oa,
                io_status_block,
                allocation_size,
                file_attributes,
                share_access,
                create_disposition,
                create_options,
                ea_buffer,
                ea_length,
            );
        }
        f(
            file_handle,
            desired_access,
            object_attributes,
            io_status_block,
            allocation_size,
            file_attributes,
            share_access,
            create_disposition,
            create_options,
            ea_buffer,
            ea_length,
        )
    }

    unsafe extern "win64" fn hle_vfs_nt_open_file(
        file_handle: *mut *mut c_void,
        desired_access: u32,
        object_attributes: *mut Win64ObjectAttributes,
        io_status_block: *mut c_void,
        share_access: u32,
        open_options: u32,
    ) -> i32 {
        let Some(env) = ExternalExecEnv::get_env() else {
            return -1073741823i32;
        };
        let Some(f) = env.kernel_procs.nt_open_file else {
            return -1073741823i32;
        };
        if let Some((mut wide, mut new_ustr, mut new_oa)) =
            redirect_nt_object_attributes(&env, object_attributes)
        {
            new_ustr.buffer = wide.as_mut_ptr();
            new_oa.object_name = &mut new_ustr;
            return f(
                file_handle,
                desired_access,
                &mut new_oa,
                io_status_block,
                share_access,
                open_options,
            );
        }
        f(
            file_handle,
            desired_access,
            object_attributes,
            io_status_block,
            share_access,
            open_options,
        )
    }

    fn hle_vfs_overlay_target_addr_for(canonical_dll: &str, sym: &str) -> Option<u64> {
        let ptr_usize: usize = match (canonical_dll, sym) {
            ("kernel32.dll" | "kernelbase.dll", "CreateFileW") => {
                hle_vfs_create_file_w as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "CreateFileA") => {
                hle_vfs_create_file_a as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "GetFileAttributesW") => {
                hle_vfs_get_file_attributes_w as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "FindFirstFileW") => {
                hle_vfs_find_first_file_w as *const () as usize
            }
            ("ntdll.dll", "NtCreateFile") => hle_vfs_nt_create_file as *const () as usize,
            ("ntdll.dll", "NtOpenFile") => hle_vfs_nt_open_file as *const () as usize,
            _ => return None,
        };
        Some(ptr_usize as u64)
    }

    unsafe extern "win64" fn hle_create_file_mapping2(
        file: *mut c_void,
        sec_attrs: *mut c_void,
        desired_access: u32,
        protect: u32,
        alloc_attrs: u32,
        max_size: u64,
        name: *const u16,
        ext_params: *mut c_void,
        param_count: u32,
    ) -> *mut c_void {
        let clean_prot = sanitize_vmem_protect(protect);
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder.record_hle_call(
                "kernelbase.dll",
                "CreateFileMapping2",
                HleCallDisposition::Handled,
            );
            if let Some(f) = env.kernel_procs.create_file_mapping2 {
                return f(
                    file,
                    sec_attrs,
                    desired_access,
                    clean_prot,
                    alloc_attrs,
                    max_size,
                    name,
                    ext_params,
                    param_count,
                );
            }
        }
        ptr::null_mut()
    }

    unsafe extern "win64" fn hle_map_view_of_file3(
        mapping: *mut c_void,
        process: *mut c_void,
        base_addr: *mut c_void,
        offset: u64,
        view_size: usize,
        alloc_type: u32,
        protect: u32,
        ext_params: *mut c_void,
        param_count: u32,
    ) -> *mut c_void {
        let clean_prot = sanitize_vmem_protect(protect);
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder.record_hle_call(
                "kernelbase.dll",
                "MapViewOfFile3",
                HleCallDisposition::Handled,
            );
            if let Some(f) = env.kernel_procs.map_view_of_file3 {
                return f(
                    mapping,
                    process,
                    base_addr,
                    offset,
                    view_size,
                    alloc_type,
                    clean_prot,
                    ext_params,
                    param_count,
                );
            }
        }
        ptr::null_mut()
    }

    unsafe extern "win64" fn hle_unmap_view_of_file(base_addr: *const c_void) -> i32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder.record_hle_call(
                "kernel32.dll",
                "UnmapViewOfFile",
                HleCallDisposition::Handled,
            );
            if let Some(f) = env.kernel_procs.unmap_view_of_file {
                return f(base_addr);
            }
        }
        0
    }

    unsafe extern "win64" fn hle_unmap_view_of_file2(
        process: *mut c_void,
        base_addr: *const c_void,
        unmap_flags: u32,
    ) -> i32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder.record_hle_call(
                "kernelbase.dll",
                "UnmapViewOfFile2",
                HleCallDisposition::Handled,
            );
            if let Some(f) = env.kernel_procs.unmap_view_of_file2 {
                return f(process, base_addr, unmap_flags);
            }
            if let Some(f) = env.kernel_procs.unmap_view_of_file {
                return f(base_addr);
            }
        }
        0
    }

    unsafe extern "win64" fn hle_set_thread_description(
        h_thread: *mut c_void,
        desc_w: *const u16,
    ) -> i32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            if !desc_w.is_null() && (desc_w as usize) >= 0x10000 {
                let mut len = 0usize;
                while len < 512 && ptr::read_unaligned(desc_w.add(len)) != 0 {
                    len += 1;
                }
                let words = (0..len)
                    .map(|i| ptr::read_unaligned(desc_w.add(i)))
                    .collect::<Vec<u16>>();
                let desc = String::from_utf16_lossy(&words);
                let tid_key = if h_thread.is_null() {
                    u64::from(env.threading.get_current_thread_id(&env.recorder))
                } else {
                    h_thread as usize as u64
                };
                let _ = env
                    .threading
                    .set_thread_description(tid_key, desc, &env.recorder);
            }
            if let Some(f) = env.kernel_procs.set_thread_description {
                return f(h_thread, desc_w);
            }
            return al_hle::S_OK;
        }
        al_hle::E_FAIL
    }

    unsafe extern "win64" fn hle_get_thread_description(
        h_thread: *mut c_void,
        p_desc_w: *mut *mut u16,
    ) -> i32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder.record_hle_call(
                "kernelbase.dll",
                "GetThreadDescription",
                HleCallDisposition::Handled,
            );
            if let Some(f) = env.kernel_procs.get_thread_description {
                return f(h_thread, p_desc_w);
            }
        }
        al_hle::E_FAIL
    }

    unsafe extern "win64" fn hle_create_waitable_timer_ex_w(
        attrs: *mut c_void,
        name_w: *const u16,
        flags: u32,
        desired_access: u32,
    ) -> *mut c_void {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder.record_hle_call(
                "kernel32.dll",
                "CreateWaitableTimerExW",
                HleCallDisposition::Handled,
            );
            if let Some(f) = env.kernel_procs.create_waitable_timer_ex_w {
                return f(attrs, name_w, flags, desired_access);
            }
        }
        ptr::null_mut()
    }

    unsafe extern "win64" fn hle_set_waitable_timer_ex(
        timer: *mut c_void,
        due_time: *const i64,
        period: i32,
        completion_routine: *const c_void,
        arg: *mut c_void,
        wake_ctx: *mut c_void,
        tolerable_delay: u32,
    ) -> i32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder.record_hle_call(
                "kernel32.dll",
                "SetWaitableTimerEx",
                HleCallDisposition::Handled,
            );
            if let Some(f) = env.kernel_procs.set_waitable_timer_ex {
                return f(
                    timer,
                    due_time,
                    period,
                    completion_routine,
                    arg,
                    wake_ctx,
                    tolerable_delay,
                );
            }
        }
        0
    }

    unsafe extern "win64" fn hle_get_logical_processor_info_ex(
        rel: u32,
        buf: *mut u8,
        ret_len: *mut u32,
    ) -> i32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder.record_hle_call(
                "kernel32.dll",
                "GetLogicalProcessorInformationEx",
                HleCallDisposition::Handled,
            );
            if let Some(f) = env.kernel_procs.get_logical_proc_info_ex {
                return f(rel, buf, ret_len);
            }
            if ret_len.is_null() {
                return 0;
            }
            let relation = match rel {
                0 => al_hle::LogicalProcessorRelation::ProcessorCore,
                1 => al_hle::LogicalProcessorRelation::NumaNode,
                2 => al_hle::LogicalProcessorRelation::Cache,
                3 => al_hle::LogicalProcessorRelation::ProcessorPackage,
                4 => al_hle::LogicalProcessorRelation::Group,
                _ => al_hle::LogicalProcessorRelation::All,
            };
            let raw = env
                .sys_services
                .get_logical_processor_information_ex(relation, &env.recorder)
                .to_win64_bytes();
            let needed = raw.len() as u32;
            let cap = *ret_len;
            *ret_len = needed;
            if buf.is_null() || cap < needed {
                SetLastError(122); // ERROR_INSUFFICIENT_BUFFER
                return 0;
            }
            ptr::copy_nonoverlapping(raw.as_ptr(), buf, raw.len());
            return 1;
        }
        0
    }

    unsafe extern "win64" fn hle_switch_to_thread() -> i32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            let _ = env.threading.switch_to_thread(&env.recorder);
            if let Some(f) = env.kernel_procs.switch_to_thread {
                return f();
            }
        }
        std::thread::yield_now();
        1
    }

    unsafe extern "win64" fn hle_get_current_processor_number_ex(proc_num: *mut [u8; 4]) {
        if proc_num.is_null() {
            return;
        }
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder.record_hle_call(
                "kernel32.dll",
                "GetCurrentProcessorNumberEx",
                HleCallDisposition::Handled,
            );
            if let Some(f) = env.kernel_procs.get_current_proc_num_ex {
                f(proc_num);
                return;
            }
            let pn = env
                .sys_services
                .get_current_processor_number_ex(&env.recorder);
            ptr::write_unaligned(proc_num, pn.to_win64_bytes());
        }
    }

    unsafe extern "win64" fn hle_convert_thread_to_fiber(param: *mut c_void) -> *mut c_void {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder.record_hle_call(
                "kernel32.dll",
                "ConvertThreadToFiber",
                HleCallDisposition::Handled,
            );
            if let Some(f) = env.kernel_procs.convert_thread_to_fiber {
                return f(param);
            }
        }
        ptr::null_mut()
    }

    unsafe extern "win64" fn hle_convert_thread_to_fiber_ex(
        param: *mut c_void,
        flags: u32,
    ) -> *mut c_void {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder.record_hle_call(
                "kernel32.dll",
                "ConvertThreadToFiberEx",
                HleCallDisposition::Handled,
            );
            if let Some(f) = env.kernel_procs.convert_thread_to_fiber_ex {
                return f(param, flags);
            }
        }
        ptr::null_mut()
    }

    unsafe extern "win64" fn hle_convert_fiber_to_thread() -> i32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder.record_hle_call(
                "kernel32.dll",
                "ConvertFiberToThread",
                HleCallDisposition::Handled,
            );
            if let Some(f) = env.kernel_procs.convert_fiber_to_thread {
                return f();
            }
        }
        0
    }

    unsafe extern "win64" fn hle_create_fiber(
        stack_size: usize,
        start_addr: *const c_void,
        param: *mut c_void,
    ) -> *mut c_void {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder.record_hle_call(
                "kernel32.dll",
                "CreateFiber",
                HleCallDisposition::Handled,
            );
            if let Some(f) = env.kernel_procs.create_fiber {
                return f(stack_size, start_addr, param);
            }
        }
        ptr::null_mut()
    }

    unsafe extern "win64" fn hle_create_fiber_ex(
        stack_commit: usize,
        stack_reserve: usize,
        flags: u32,
        start_addr: *const c_void,
        param: *mut c_void,
    ) -> *mut c_void {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder.record_hle_call(
                "kernel32.dll",
                "CreateFiberEx",
                HleCallDisposition::Handled,
            );
            if let Some(f) = env.kernel_procs.create_fiber_ex {
                return f(stack_commit, stack_reserve, flags, start_addr, param);
            }
        }
        ptr::null_mut()
    }

    unsafe extern "win64" fn hle_switch_to_fiber(fiber: *mut c_void) {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder.record_hle_call(
                "kernel32.dll",
                "SwitchToFiber",
                HleCallDisposition::Handled,
            );
            if let Some(f) = env.kernel_procs.switch_to_fiber {
                f(fiber);
            }
        }
    }

    unsafe extern "win64" fn hle_delete_fiber(fiber: *mut c_void) {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder.record_hle_call(
                "kernel32.dll",
                "DeleteFiber",
                HleCallDisposition::Handled,
            );
            if let Some(f) = env.kernel_procs.delete_fiber {
                f(fiber);
            }
        }
    }

    unsafe extern "win64" fn hle_get_current_fiber() -> *mut c_void {
        let mut val: usize = 0;
        std::arch::asm!(
            "mov {}, gs:[0x20]",
            out(reg) val,
            options(pure, readonly, nostack)
        );
        val as *mut c_void
    }

    unsafe extern "win64" fn hle_get_fiber_data() -> *mut c_void {
        let cur = hle_get_current_fiber();
        if cur.is_null() || (cur as usize) < 0x10000 {
            ptr::null_mut()
        } else {
            ptr::read_unaligned(cur.cast::<*mut c_void>())
        }
    }

    unsafe extern "win64" fn hle_d3d12_serialize_root_signature(
        p_desc: *const c_void,
        version: u32,
        pp_blob: *mut *mut c_void,
        pp_error_blob: *mut *mut c_void,
    ) -> i32 {
        if pp_blob.is_null() {
            return al_hle::d3d12_com::E_POINTER;
        }
        if !pp_error_blob.is_null() {
            *pp_error_blob = ptr::null_mut();
        }
        let Some(env) = ExternalExecEnv::get_env() else {
            return al_hle::d3d12_com::E_FAIL;
        };
        let ptr = env
            .d3d12_com
            .serialize_root_signature_from_desc(p_desc, version);
        *pp_blob = ptr.cast::<c_void>();
        0
    }

    unsafe extern "win64" fn hle_d3d12_serialize_versioned_root_signature(
        p_desc: *const c_void,
        pp_blob: *mut *mut c_void,
        pp_error_blob: *mut *mut c_void,
    ) -> i32 {
        if pp_blob.is_null() {
            return al_hle::d3d12_com::E_POINTER;
        }
        if !pp_error_blob.is_null() {
            *pp_error_blob = ptr::null_mut();
        }
        let Some(env) = ExternalExecEnv::get_env() else {
            return al_hle::d3d12_com::E_FAIL;
        };
        let ptr = env
            .d3d12_com
            .serialize_versioned_root_signature_from_desc(p_desc);
        *pp_blob = ptr.cast::<c_void>();
        0
    }

    unsafe extern "win64" fn hle_d3d_compile_abi(
        p_src_data: *const u8,
        src_data_size: usize,
        p_source_name: *const u8,
        p_defines: *const D3dShaderMacro,
        p_include: *const c_void,
        p_entrypoint: *const u8,
        p_target: *const u8,
        flags1: u32,
        flags2: u32,
        pp_code: *mut *mut c_void,
        pp_error_msgs: *mut *mut c_void,
    ) -> i32 {
        let Some(env) = ExternalExecEnv::get_env() else {
            return al_hle::d3d12_com::E_FAIL;
        };
        hle_d3d_compile(
            p_src_data,
            src_data_size,
            p_source_name,
            p_defines,
            p_include,
            p_entrypoint,
            p_target,
            flags1,
            flags2,
            pp_code.cast::<*mut GuestComObject>(),
            pp_error_msgs.cast::<*mut GuestComObject>(),
            &env.d3d12_com,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe extern "win64" fn hle_d3d_compile2_abi(
        p_src_data: *const u8,
        src_data_size: usize,
        p_source_name: *const u8,
        p_defines: *const D3dShaderMacro,
        p_include: *const c_void,
        p_entrypoint: *const u8,
        p_target: *const u8,
        flags1: u32,
        flags2: u32,
        secondary_data_flags: u32,
        p_secondary_data: *const c_void,
        secondary_data_size: usize,
        pp_code: *mut *mut c_void,
        pp_error_msgs: *mut *mut c_void,
    ) -> i32 {
        let Some(env) = ExternalExecEnv::get_env() else {
            return al_hle::d3d12_com::E_FAIL;
        };
        hle_d3d_compile2(
            p_src_data,
            src_data_size,
            p_source_name,
            p_defines,
            p_include,
            p_entrypoint,
            p_target,
            flags1,
            flags2,
            secondary_data_flags,
            p_secondary_data,
            secondary_data_size,
            pp_code.cast::<*mut GuestComObject>(),
            pp_error_msgs.cast::<*mut GuestComObject>(),
            &env.d3d12_com,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe extern "win64" fn hle_d3d_compile_from_file_abi(
        p_file_name: *const u16,
        p_defines: *const D3dShaderMacro,
        p_include: *const c_void,
        p_entrypoint: *const u8,
        p_target: *const u8,
        flags1: u32,
        flags2: u32,
        pp_code: *mut *mut c_void,
        pp_error_msgs: *mut *mut c_void,
    ) -> i32 {
        let Some(env) = ExternalExecEnv::get_env() else {
            return al_hle::d3d12_com::E_FAIL;
        };
        hle_d3d_compile_from_file(
            p_file_name,
            p_defines,
            p_include,
            p_entrypoint,
            p_target,
            flags1,
            flags2,
            pp_code.cast::<*mut GuestComObject>(),
            pp_error_msgs.cast::<*mut GuestComObject>(),
            None,
            Some(&env.guest_exe_path),
            &env.d3d12_com,
        )
    }

    unsafe extern "win64" fn hle_d3d_create_blob_abi(
        size: usize,
        pp_blob: *mut *mut c_void,
    ) -> i32 {
        let Some(env) = ExternalExecEnv::get_env() else {
            return al_hle::d3d12_com::E_FAIL;
        };
        hle_d3d_create_blob(size, pp_blob.cast::<*mut GuestComObject>(), &env.d3d12_com)
    }

    unsafe extern "win64" fn hle_d3d_reflect_abi(
        p_src_data: *const u8,
        src_data_size: usize,
        p_interface: *const c_void,
        pp_reflector: *mut *mut c_void,
    ) -> i32 {
        let Some(env) = ExternalExecEnv::get_env() else {
            return al_hle::d3d12_com::E_FAIL;
        };
        hle_d3d_reflect(
            p_src_data,
            src_data_size,
            p_interface,
            pp_reflector,
            &env.d3d12_com,
        )
    }

    unsafe extern "win64" fn hle_xaudio2_create(
        pp_xa2: *mut *mut c_void,
        _flags: u32,
        _processor: u32,
    ) -> i32 {
        if pp_xa2.is_null() {
            return al_hle::d3d12_com::E_POINTER;
        }
        let Some(env) = ExternalExecEnv::get_env() else {
            return al_hle::d3d12_com::E_FAIL;
        };
        *pp_xa2 = env.audio_input_com.alloc_xaudio2_com().cast::<c_void>();
        0
    }

    unsafe extern "win64" fn hle_gameinput_create(pp_gi: *mut *mut c_void) -> i32 {
        if pp_gi.is_null() {
            return al_hle::d3d12_com::E_POINTER;
        }
        let Some(env) = ExternalExecEnv::get_env() else {
            return al_hle::d3d12_com::E_FAIL;
        };
        *pp_gi = env.audio_input_com.alloc_game_input_com().cast::<c_void>();
        0
    }

    // ---- Winsock2 Loopback-Enforced HLE Wrappers ----

    unsafe fn is_sockaddr_loopback_or_unspecified(addr: *const u8, addrlen: i32) -> bool {
        if addr.is_null() || (addr as usize) < 0x10000 || addrlen < 8 {
            return false;
        }
        let family = u16::from_le_bytes([*addr, *addr.add(1)]);
        if family == 2 && addrlen >= 8 {
            // AF_INET: sin_addr at bytes [4..8]
            let b0 = *addr.add(4);
            let b1 = *addr.add(5);
            let b2 = *addr.add(6);
            let b3 = *addr.add(7);
            return b0 == 127 || (b0 == 0 && b1 == 0 && b2 == 0 && b3 == 0);
        }
        if family == 23 && addrlen >= 24 {
            // AF_INET6: sin6_addr at bytes [8..24]
            let bytes = std::slice::from_raw_parts(addr.add(8), 16);
            let is_v6_loopback = bytes[..15].iter().all(|&x| x == 0) && bytes[15] == 1;
            let is_v6_any = bytes.iter().all(|&x| x == 0);
            return is_v6_loopback || is_v6_any;
        }
        false
    }

    unsafe extern "win64" fn hle_ws2_startup(ver: u16, data: *mut c_void) -> i32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder
                .record_hle_call("ws2_32.dll", "WSAStartup", HleCallDisposition::Handled);
            if let Some(f) = env.ws2.wsa_startup {
                return f(ver, data);
            }
        }
        -1
    }

    unsafe extern "win64" fn hle_ws2_cleanup() -> i32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder
                .record_hle_call("ws2_32.dll", "WSACleanup", HleCallDisposition::Handled);
            if let Some(f) = env.ws2.wsa_cleanup {
                return f();
            }
        }
        -1
    }

    unsafe extern "win64" fn hle_ws2_get_last_error() -> i32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            if let Some(f) = env.ws2.wsa_get_last_error {
                return f();
            }
        }
        0
    }

    unsafe extern "win64" fn hle_ws2_set_last_error(err: i32) {
        if let Some(env) = ExternalExecEnv::get_env() {
            if let Some(f) = env.ws2.wsa_set_last_error {
                f(err);
            }
        }
    }

    unsafe extern "win64" fn hle_ws2_socket(af: i32, ty: i32, proto: i32) -> usize {
        if let Some(env) = ExternalExecEnv::get_env() {
            env.recorder
                .record_hle_call("ws2_32.dll", "socket", HleCallDisposition::Handled);
            if let Some(f) = env.ws2.socket {
                return f(af, ty, proto);
            }
        }
        usize::MAX
    }

    unsafe extern "win64" fn hle_ws2_closesocket(s: usize) -> i32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            if let Some(f) = env.ws2.closesocket {
                return f(s);
            }
        }
        -1
    }

    unsafe extern "win64" fn hle_ws2_bind(s: usize, name: *const u8, namelen: i32) -> i32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            if !is_sockaddr_loopback_or_unspecified(name, namelen) {
                env.recorder.record_hle_call(
                    "ws2_32.dll",
                    "bind_blocked_ext",
                    HleCallDisposition::Handled,
                );
                if let Some(set_err) = env.ws2.wsa_set_last_error {
                    set_err(10065);
                }
                return -1;
            }
            env.recorder
                .record_hle_call("ws2_32.dll", "bind", HleCallDisposition::Handled);
            if let Some(f) = env.ws2.bind {
                return f(s, name, namelen);
            }
        }
        -1
    }

    unsafe extern "win64" fn hle_ws2_connect(s: usize, name: *const u8, namelen: i32) -> i32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            if !is_sockaddr_loopback_or_unspecified(name, namelen) {
                env.recorder.record_hle_call(
                    "ws2_32.dll",
                    "connect_blocked_ext",
                    HleCallDisposition::Handled,
                );
                if let Some(set_err) = env.ws2.wsa_set_last_error {
                    set_err(10065);
                }
                return -1;
            }
            env.recorder
                .record_hle_call("ws2_32.dll", "connect", HleCallDisposition::Handled);
            if let Some(f) = env.ws2.connect {
                return f(s, name, namelen);
            }
        }
        -1
    }

    unsafe extern "win64" fn hle_ws2_listen(s: usize, backlog: i32) -> i32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            if let Some(f) = env.ws2.listen {
                return f(s, backlog);
            }
        }
        -1
    }

    unsafe extern "win64" fn hle_ws2_accept(s: usize, addr: *mut u8, addrlen: *mut i32) -> usize {
        if let Some(env) = ExternalExecEnv::get_env() {
            if let Some(f) = env.ws2.accept {
                return f(s, addr, addrlen);
            }
        }
        usize::MAX
    }

    unsafe extern "win64" fn hle_ws2_getsockname(
        s: usize,
        name: *mut u8,
        namelen: *mut i32,
    ) -> i32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            if let Some(f) = env.ws2.getsockname {
                return f(s, name, namelen);
            }
        }
        -1
    }

    unsafe extern "win64" fn hle_ws2_ioctlsocket(s: usize, cmd: i32, argp: *mut u32) -> i32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            if let Some(f) = env.ws2.ioctlsocket {
                return f(s, cmd, argp);
            }
        }
        -1
    }

    unsafe extern "win64" fn hle_ws2_select(
        nfds: i32,
        readfds: *mut c_void,
        writefds: *mut c_void,
        exceptfds: *mut c_void,
        timeout: *const c_void,
    ) -> i32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            if let Some(f) = env.ws2.select {
                return f(nfds, readfds, writefds, exceptfds, timeout);
            }
        }
        -1
    }

    unsafe extern "win64" fn hle_ws2_send(s: usize, buf: *const u8, len: i32, flags: i32) -> i32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            if let Some(f) = env.ws2.send {
                return f(s, buf, len, flags);
            }
        }
        -1
    }

    unsafe extern "win64" fn hle_ws2_recv(s: usize, buf: *mut u8, len: i32, flags: i32) -> i32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            if let Some(f) = env.ws2.recv {
                return f(s, buf, len, flags);
            }
        }
        -1
    }

    unsafe extern "win64" fn hle_ws2_sendto(
        s: usize,
        buf: *const u8,
        len: i32,
        flags: i32,
        to: *const u8,
        tolen: i32,
    ) -> i32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            if !to.is_null() && !is_sockaddr_loopback_or_unspecified(to, tolen) {
                if let Some(set_err) = env.ws2.wsa_set_last_error {
                    set_err(10065);
                }
                return -1;
            }
            if let Some(f) = env.ws2.sendto {
                return f(s, buf, len, flags, to, tolen);
            }
        }
        -1
    }

    unsafe extern "win64" fn hle_ws2_recvfrom(
        s: usize,
        buf: *mut u8,
        len: i32,
        flags: i32,
        from: *mut u8,
        fromlen: *mut i32,
    ) -> i32 {
        if let Some(env) = ExternalExecEnv::get_env() {
            if let Some(f) = env.ws2.recvfrom {
                return f(s, buf, len, flags, from, fromlen);
            }
        }
        -1
    }

    thread_local! {
        static WIN_LOOPBACK_HOSTENT: std::cell::UnsafeCell<LoopbackHostentStorage> =
            std::cell::UnsafeCell::new(LoopbackHostentStorage::new());
    }

    unsafe extern "win64" fn hle_ws2_gethostbyname(name: *const u8) -> *mut Win64Hostent {
        let host = read_cstr(name).unwrap_or_default();
        let lower = host.trim().to_ascii_lowercase();
        let is_local = lower.is_empty() || lower == "localhost" || lower == "127.0.0.1";
        if let Some(env) = ExternalExecEnv::get_env() {
            if !is_local {
                env.recorder.record_hle_call(
                    "ws2_32.dll",
                    "gethostbyname_blocked_ext",
                    HleCallDisposition::Handled,
                );
                if let Some(set_err) = env.ws2.wsa_set_last_error {
                    set_err(10065);
                }
                return ptr::null_mut();
            }
            env.recorder.record_hle_call(
                "ws2_32.dll",
                "gethostbyname",
                HleCallDisposition::Handled,
            );
        }
        if is_local {
            WIN_LOOPBACK_HOSTENT.with(|cell| (*cell.get()).as_hostent_ptr())
        } else {
            ptr::null_mut()
        }
    }

    unsafe extern "win64" fn hle_ws2_gethostbyaddr(
        addr: *const u8,
        len: i32,
        af: i32,
    ) -> *mut Win64Hostent {
        let is_local = af == 2
            && len == 4
            && !addr.is_null()
            && (addr as usize) >= 0x10000
            && std::slice::from_raw_parts(addr, 4)[0] == 127;
        if let Some(env) = ExternalExecEnv::get_env() {
            if !is_local {
                env.recorder.record_hle_call(
                    "ws2_32.dll",
                    "gethostbyaddr_blocked_ext",
                    HleCallDisposition::Handled,
                );
                if let Some(set_err) = env.ws2.wsa_set_last_error {
                    set_err(10065);
                }
                return ptr::null_mut();
            }
            env.recorder.record_hle_call(
                "ws2_32.dll",
                "gethostbyaddr",
                HleCallDisposition::Handled,
            );
        }
        if is_local {
            WIN_LOOPBACK_HOSTENT.with(|cell| (*cell.get()).as_hostent_ptr())
        } else {
            ptr::null_mut()
        }
    }

    pub(super) fn resolve_builtin_import_addr(dll_name: &str, sym_name: &str) -> Option<u64> {
        if dll_name.is_empty()
            || sym_name.is_empty()
            || dll_name.contains('\0')
            || sym_name.contains('\0')
        {
            return None;
        }
        let canonical = canonical_module_name(dll_name);
        if matches!(canonical.as_str(), "d3d12.dll" | "d3d12core.dll")
            && sym_name == "D3D12SDKVersion"
        {
            if let Some(data_addr) = lookup_d3d12_agility_export("D3D12SDKVersion") {
                return Some(data_addr);
            }
        }
        if let Some(hle_addr) = hle_target_addr_for(&canonical, sym_name, false) {
            return Some(hle_addr);
        }

        // Fall back to standard host system DLL exports (matching static IAT resolution on
        // Windows) without loading arbitrary paths from the working directory.
        if dll_name.contains('\\')
            || dll_name.contains('/')
            || dll_name.contains("..")
            || canonical.contains('\\')
            || canonical.contains('/')
            || canonical.contains("..")
        {
            return None;
        }

        const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;
        let w_raw = to_wide_z(dll_name);
        let mut hmod = unsafe { GetModuleHandleW(w_raw.as_ptr()) };
        if hmod.is_null() && !canonical.eq_ignore_ascii_case(dll_name) {
            let w_canon = to_wide_z(&canonical);
            hmod = unsafe { GetModuleHandleW(w_canon.as_ptr()) };
        }
        if hmod.is_null() {
            let w_canon = to_wide_z(&canonical);
            hmod = unsafe {
                LoadLibraryExW(
                    w_canon.as_ptr(),
                    ptr::null_mut(),
                    LOAD_LIBRARY_SEARCH_SYSTEM32,
                )
            };
        }
        if hmod.is_null() {
            return None;
        }
        let mut sym_c = Vec::with_capacity(sym_name.len() + 1);
        sym_c.extend_from_slice(sym_name.as_bytes());
        sym_c.push(0);
        let ptr = unsafe { GetProcAddress(hmod, sym_c.as_ptr()) };
        if ptr.is_null() {
            None
        } else {
            Some(ptr as usize as u64)
        }
    }

    pub(super) fn hle_target_addr_for(
        canonical_dll: &str,
        sym_name: &str,
        host_dx_passthrough: bool,
    ) -> Option<u64> {
        let addr: usize = match (canonical_dll, sym_name) {
            ("kernel32.dll" | "kernelbase.dll", "GetModuleHandleA") => {
                hle_get_module_handle_a as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "GetModuleHandleW") => {
                hle_get_module_handle_w as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "GetModuleHandleExA") => {
                hle_get_module_handle_ex_a as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "GetModuleHandleExW") => {
                hle_get_module_handle_ex_w as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "GetModuleFileNameA") => {
                hle_get_module_file_name_a as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "GetModuleFileNameW") => {
                hle_get_module_file_name_w as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "LoadLibraryA") => {
                hle_load_library_a as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "LoadLibraryW") => {
                hle_load_library_w as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "LoadLibraryExA") => {
                hle_load_library_ex_a as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "LoadLibraryExW") => {
                hle_load_library_ex_w as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "FreeLibrary") => {
                hle_free_library as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "GetProcAddress") => {
                hle_get_proc_address as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "GetCommandLineA") => {
                hle_get_command_line_a as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "GetCommandLineW") => {
                hle_get_command_line_w as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll" | "ntdll.dll", "RtlLookupFunctionEntry") => {
                hle_rtl_lookup_function_entry as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "CreateThread") => {
                hle_create_thread as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "ExitThread") => {
                hle_exit_thread as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "ExitProcess") => {
                hle_exit_process as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "TerminateProcess") => {
                hle_terminate_process as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "AddVectoredExceptionHandler") => {
                hle_add_vectored_exception_handler as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "RemoveVectoredExceptionHandler") => {
                hle_remove_vectored_exception_handler as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "SetUnhandledExceptionFilter") => {
                hle_set_unhandled_exception_filter as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "FlsAlloc") => hle_fls_alloc as *const () as usize,
            ("kernel32.dll" | "kernelbase.dll", "FlsFree") => hle_fls_free as *const () as usize,
            ("kernel32.dll" | "kernelbase.dll", "VirtualAlloc2") => {
                hle_virtual_alloc2 as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "CreateFileMapping2") => {
                hle_create_file_mapping2 as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "MapViewOfFile3") => {
                hle_map_view_of_file3 as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "UnmapViewOfFile") => {
                hle_unmap_view_of_file as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "UnmapViewOfFile2") => {
                hle_unmap_view_of_file2 as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "SetThreadDescription") => {
                hle_set_thread_description as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "GetThreadDescription") => {
                hle_get_thread_description as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "CreateWaitableTimerExW") => {
                hle_create_waitable_timer_ex_w as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "SetWaitableTimerEx") => {
                hle_set_waitable_timer_ex as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "GetLogicalProcessorInformationEx") => {
                hle_get_logical_processor_info_ex as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "SwitchToThread") => {
                hle_switch_to_thread as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "GetCurrentProcessorNumberEx") => {
                hle_get_current_processor_number_ex as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "ConvertThreadToFiber") => {
                hle_convert_thread_to_fiber as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "ConvertThreadToFiberEx") => {
                hle_convert_thread_to_fiber_ex as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "ConvertFiberToThread") => {
                hle_convert_fiber_to_thread as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "CreateFiber") => {
                hle_create_fiber as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "CreateFiberEx") => {
                hle_create_fiber_ex as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "SwitchToFiber") => {
                hle_switch_to_fiber as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "DeleteFiber") => {
                hle_delete_fiber as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "GetCurrentFiber") => {
                hle_get_current_fiber as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "GetFiberData") => {
                hle_get_fiber_data as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "AllocConsole") => {
                hle_alloc_console as *const () as usize
            }
            ("kernel32.dll" | "kernelbase.dll", "FreeConsole") => {
                hle_free_console as *const () as usize
            }
            ("msvcrt.dll" | "ucrtbase.dll", "exit") => hle_msvcrt_exit as *const () as usize,
            ("msvcrt.dll" | "ucrtbase.dll", "_exit") => {
                hle_msvcrt_underscore_exit as *const () as usize
            }
            ("msvcrt.dll" | "ucrtbase.dll", "abort") => hle_msvcrt_abort as *const () as usize,
            ("msvcrt.dll" | "ucrtbase.dll", "__getmainargs") => {
                hle_msvcrt_getmainargs as *const () as usize
            }
            ("msvcrt.dll" | "ucrtbase.dll", "_onexit") => hle_msvcrt_onexit as *const () as usize,
            ("msvcrt.dll" | "ucrtbase.dll", "atexit") => hle_msvcrt_atexit as *const () as usize,
            ("msvcrt.dll" | "ucrtbase.dll", "_cexit") => hle_msvcrt_cexit as *const () as usize,
            ("msvcrt.dll" | "ucrtbase.dll", "_amsg_exit") => {
                hle_msvcrt_amsg_exit as *const () as usize
            }
            ("msvcrt.dll" | "ucrtbase.dll", "__setusermatherr") => {
                hle_msvcrt_setusermatherr as *const () as usize
            }
            ("msvcrt.dll" | "ucrtbase.dll", "signal") => hle_msvcrt_signal as *const () as usize,
            ("msvcrt.dll", "freopen_s") => hle_msvcrt_freopen_s as *const () as usize,
            ("ucrtbase.dll", "freopen_s") => hle_ucrt_freopen_s as *const () as usize,
            ("msvcrt.dll", "fclose") => hle_msvcrt_fclose as *const () as usize,
            ("ucrtbase.dll", "fclose") => hle_ucrt_fclose as *const () as usize,
            ("bcrypt.dll", "BCryptGenRandom") => hle_bcrypt_gen_random as *const () as usize,
            ("xinput1_4.dll" | "xinput1_3.dll" | "xinput9_1_0.dll", "XInputGetState") => {
                hle_xinput_get_state as *const () as usize
            }
            ("xinput1_4.dll" | "xinput1_3.dll" | "xinput9_1_0.dll", "XInputSetState") => {
                hle_xinput_set_state as *const () as usize
            }
            ("xinput1_4.dll" | "xinput1_3.dll" | "xinput9_1_0.dll", "XInputGetCapabilities") => {
                hle_xinput_get_capabilities as *const () as usize
            }
            ("dxgi.dll", "CreateDXGIFactory" | "CreateDXGIFactory1") if !host_dx_passthrough => {
                hle_create_dxgi_factory as *const () as usize
            }
            ("dxgi.dll", "CreateDXGIFactory2") if !host_dx_passthrough => {
                hle_create_dxgi_factory2 as *const () as usize
            }
            ("dxgi.dll", "DXGIDeclareAdapterRemovalSupport") if !host_dx_passthrough => {
                hle_dxgi_declare_adapter_removal_support as *const () as usize
            }
            ("d3d12.dll" | "d3d12_x.dll" | "d3d12_xs.dll", "D3D12CreateDevice")
                if !host_dx_passthrough =>
            {
                hle_d3d12_create_device as *const () as usize
            }
            ("d3d12.dll" | "d3d12_x.dll" | "d3d12_xs.dll", "D3D12XboxCreateDevice")
                if !host_dx_passthrough =>
            {
                hle_d3d12_xbox_create_device as *const () as usize
            }
            ("d3d12.dll" | "d3d12_x.dll" | "d3d12_xs.dll", "D3D12SerializeRootSignature")
                if !host_dx_passthrough =>
            {
                hle_d3d12_serialize_root_signature as *const () as usize
            }
            (
                "d3d12.dll" | "d3d12_x.dll" | "d3d12_xs.dll" | "d3d12core.dll",
                "D3D12SerializeVersionedRootSignature",
            ) if !host_dx_passthrough => {
                hle_d3d12_serialize_versioned_root_signature as *const () as usize
            }
            (
                "d3d12.dll" | "d3d12_x.dll" | "d3d12_xs.dll" | "d3d12core.dll",
                "D3D12GetInterface"
                | "D3D12GetDebugInterface"
                | "D3D12EnableExperimentalFeatures"
                | "D3D12CreateRootSignatureDeserializer"
                | "D3D12CreateVersionedRootSignatureDeserializer",
            ) if !host_dx_passthrough => lookup_d3d12_agility_export(sym_name)? as usize,
            ("d3dcompiler_47.dll" | "d3dcompiler_46.dll" | "d3dcompiler_43.dll", "D3DCompile")
                if !host_dx_passthrough =>
            {
                hle_d3d_compile_abi as *const () as usize
            }
            ("d3dcompiler_47.dll" | "d3dcompiler_46.dll" | "d3dcompiler_43.dll", "D3DCompile2")
                if !host_dx_passthrough =>
            {
                hle_d3d_compile2_abi as *const () as usize
            }
            (
                "d3dcompiler_47.dll" | "d3dcompiler_46.dll" | "d3dcompiler_43.dll",
                "D3DCompileFromFile",
            ) if !host_dx_passthrough => hle_d3d_compile_from_file_abi as *const () as usize,
            (
                "d3dcompiler_47.dll" | "d3dcompiler_46.dll" | "d3dcompiler_43.dll",
                "D3DCreateBlob",
            ) if !host_dx_passthrough => hle_d3d_create_blob_abi as *const () as usize,
            ("d3dcompiler_47.dll" | "d3dcompiler_46.dll" | "d3dcompiler_43.dll", "D3DReflect")
                if !host_dx_passthrough =>
            {
                hle_d3d_reflect_abi as *const () as usize
            }
            ("d3d11.dll", "D3D11On12CreateDevice") if !host_dx_passthrough => {
                hle_d3d11on12_create_device as *const () as usize
            }
            ("d2d1.dll", "D2D1CreateFactory") if !host_dx_passthrough => {
                hle_d2d1_create_factory as *const () as usize
            }
            ("dwrite.dll", "DWriteCreateFactory") if !host_dx_passthrough => {
                hle_dwrite_create_factory as *const () as usize
            }
            (
                "dstorage.dll" | "dstoragecore.dll" | "dstorage_x.dll" | "dstorage_xs.dll",
                "DStorageGetFactory",
            ) => hle_dstorage_get_factory as *const () as usize,
            (
                "dstorage.dll" | "dstoragecore.dll" | "dstorage_x.dll" | "dstorage_xs.dll",
                "DStorageSetConfiguration" | "DStorageSetConfiguration1",
            ) => hle_dstorage_set_configuration as *const () as usize,
            (
                "dstorage.dll" | "dstoragecore.dll" | "dstorage_x.dll" | "dstorage_xs.dll",
                "DStorageCreateCompressionCodec",
            ) => hle_dstorage_create_compression_codec as *const () as usize,
            ("xaudio2_9.dll" | "xaudio2_9redist.dll", "XAudio2Create") => {
                hle_xaudio2_create as *const () as usize
            }
            ("gameinput.dll", "GameInputCreate") => hle_gameinput_create as *const () as usize,
            ("ws2_32.dll" | "wsock32.dll", "WSAStartup") => hle_ws2_startup as *const () as usize,
            ("ws2_32.dll" | "wsock32.dll", "WSACleanup") => hle_ws2_cleanup as *const () as usize,
            ("ws2_32.dll" | "wsock32.dll", "WSAGetLastError") => {
                hle_ws2_get_last_error as *const () as usize
            }
            ("ws2_32.dll" | "wsock32.dll", "WSASetLastError") => {
                hle_ws2_set_last_error as *const () as usize
            }
            ("ws2_32.dll" | "wsock32.dll", "socket") => hle_ws2_socket as *const () as usize,
            ("ws2_32.dll" | "wsock32.dll", "closesocket") => {
                hle_ws2_closesocket as *const () as usize
            }
            ("ws2_32.dll" | "wsock32.dll", "bind") => hle_ws2_bind as *const () as usize,
            ("ws2_32.dll" | "wsock32.dll", "connect") => hle_ws2_connect as *const () as usize,
            ("ws2_32.dll" | "wsock32.dll", "listen") => hle_ws2_listen as *const () as usize,
            ("ws2_32.dll" | "wsock32.dll", "accept") => hle_ws2_accept as *const () as usize,
            ("ws2_32.dll" | "wsock32.dll", "getsockname") => {
                hle_ws2_getsockname as *const () as usize
            }
            ("ws2_32.dll" | "wsock32.dll", "ioctlsocket") => {
                hle_ws2_ioctlsocket as *const () as usize
            }
            ("ws2_32.dll" | "wsock32.dll", "select") => hle_ws2_select as *const () as usize,
            ("ws2_32.dll" | "wsock32.dll", "send") => hle_ws2_send as *const () as usize,
            ("ws2_32.dll" | "wsock32.dll", "recv") => hle_ws2_recv as *const () as usize,
            ("ws2_32.dll" | "wsock32.dll", "sendto") => hle_ws2_sendto as *const () as usize,
            ("ws2_32.dll" | "wsock32.dll", "recvfrom") => hle_ws2_recvfrom as *const () as usize,
            ("ws2_32.dll" | "wsock32.dll", "gethostbyname") => {
                hle_ws2_gethostbyname as *const () as usize
            }
            ("ws2_32.dll" | "wsock32.dll", "gethostbyaddr") => {
                hle_ws2_gethostbyaddr as *const () as usize
            }
            _ => return None,
        };
        Some(addr as u64)
    }

    const PRE_EMIT_HLE_CATALOG: &[(&str, &str)] = &[
        ("kernel32.dll", "GetModuleHandleA"),
        ("kernel32.dll", "GetModuleHandleW"),
        ("kernel32.dll", "GetModuleHandleExA"),
        ("kernel32.dll", "GetModuleHandleExW"),
        ("kernel32.dll", "GetModuleFileNameA"),
        ("kernel32.dll", "GetModuleFileNameW"),
        ("kernel32.dll", "LoadLibraryA"),
        ("kernel32.dll", "LoadLibraryW"),
        ("kernel32.dll", "LoadLibraryExA"),
        ("kernel32.dll", "LoadLibraryExW"),
        ("kernel32.dll", "FreeLibrary"),
        ("kernel32.dll", "GetProcAddress"),
        ("kernel32.dll", "GetCommandLineA"),
        ("kernel32.dll", "GetCommandLineW"),
        ("kernel32.dll", "RtlLookupFunctionEntry"),
        ("kernel32.dll", "CreateThread"),
        ("kernel32.dll", "ExitThread"),
        ("kernel32.dll", "ExitProcess"),
        ("kernel32.dll", "TerminateProcess"),
        ("kernel32.dll", "FlsAlloc"),
        ("kernel32.dll", "FlsFree"),
        ("kernel32.dll", "VirtualAlloc2"),
        ("kernel32.dll", "CreateFileMapping2"),
        ("kernel32.dll", "MapViewOfFile3"),
        ("kernel32.dll", "UnmapViewOfFile"),
        ("kernel32.dll", "UnmapViewOfFile2"),
        ("kernel32.dll", "SetThreadDescription"),
        ("kernel32.dll", "GetThreadDescription"),
        ("kernel32.dll", "CreateWaitableTimerExW"),
        ("kernel32.dll", "SetWaitableTimerEx"),
        ("kernel32.dll", "GetLogicalProcessorInformationEx"),
        ("kernel32.dll", "SwitchToThread"),
        ("kernel32.dll", "GetCurrentProcessorNumberEx"),
        ("kernel32.dll", "ConvertThreadToFiber"),
        ("kernel32.dll", "ConvertThreadToFiberEx"),
        ("kernel32.dll", "ConvertFiberToThread"),
        ("kernel32.dll", "CreateFiber"),
        ("kernel32.dll", "CreateFiberEx"),
        ("kernel32.dll", "SwitchToFiber"),
        ("kernel32.dll", "DeleteFiber"),
        ("kernel32.dll", "GetCurrentFiber"),
        ("kernel32.dll", "GetFiberData"),
        ("kernel32.dll", "AllocConsole"),
        ("kernel32.dll", "FreeConsole"),
        ("msvcrt.dll", "freopen_s"),
        ("msvcrt.dll", "fclose"),
        ("ucrtbase.dll", "freopen_s"),
        ("ucrtbase.dll", "fclose"),
        ("ntdll.dll", "RtlLookupFunctionEntry"),
        ("bcrypt.dll", "BCryptGenRandom"),
        ("xinput1_4.dll", "XInputGetState"),
        ("xinput1_4.dll", "XInputSetState"),
        ("xinput1_4.dll", "XInputGetCapabilities"),
        ("xinput1_3.dll", "XInputGetState"),
        ("xinput1_3.dll", "XInputSetState"),
        ("xinput9_1_0.dll", "XInputGetState"),
        ("xinput9_1_0.dll", "XInputSetState"),
        ("dxgi.dll", "CreateDXGIFactory"),
        ("dxgi.dll", "CreateDXGIFactory1"),
        ("dxgi.dll", "CreateDXGIFactory2"),
        ("dxgi.dll", "DXGIDeclareAdapterRemovalSupport"),
        ("d3d12.dll", "D3D12CreateDevice"),
        ("d3d12.dll", "D3D12XboxCreateDevice"),
        ("d3d12.dll", "D3D12SerializeRootSignature"),
        ("d3d12.dll", "D3D12SerializeVersionedRootSignature"),
        ("d3d12.dll", "D3D12GetInterface"),
        ("d3d12.dll", "D3D12GetDebugInterface"),
        ("d3d12.dll", "D3D12EnableExperimentalFeatures"),
        ("d3d12.dll", "D3D12CreateRootSignatureDeserializer"),
        ("d3d12.dll", "D3D12CreateVersionedRootSignatureDeserializer"),
        ("d3d12core.dll", "D3D12SerializeVersionedRootSignature"),
        ("d3d12core.dll", "D3D12GetInterface"),
        ("d3d12core.dll", "D3D12GetDebugInterface"),
        ("d3d12core.dll", "D3D12EnableExperimentalFeatures"),
        ("d3d12core.dll", "D3D12CreateRootSignatureDeserializer"),
        (
            "d3d12core.dll",
            "D3D12CreateVersionedRootSignatureDeserializer",
        ),
        ("d3dcompiler_47.dll", "D3DCompile"),
        ("d3dcompiler_47.dll", "D3DCompile2"),
        ("d3dcompiler_47.dll", "D3DCompileFromFile"),
        ("d3dcompiler_47.dll", "D3DCreateBlob"),
        ("d3dcompiler_47.dll", "D3DReflect"),
        ("d3d11.dll", "D3D11On12CreateDevice"),
        ("d2d1.dll", "D2D1CreateFactory"),
        ("dwrite.dll", "DWriteCreateFactory"),
        ("d3d12_x.dll", "D3D12XboxCreateDevice"),
        ("d3d12_xs.dll", "D3D12XboxCreateDevice"),
        ("dstorage.dll", "DStorageGetFactory"),
        ("dstorage.dll", "DStorageSetConfiguration"),
        ("dstorage.dll", "DStorageSetConfiguration1"),
        ("dstoragecore.dll", "DStorageGetFactory"),
        ("dstorage_x.dll", "DStorageGetFactory"),
        ("dstorage_xs.dll", "DStorageGetFactory"),
        ("xaudio2_9.dll", "XAudio2Create"),
        ("xaudio2_9redist.dll", "XAudio2Create"),
        ("gameinput.dll", "GameInputCreate"),
        ("ws2_32.dll", "WSAStartup"),
        ("ws2_32.dll", "WSACleanup"),
        ("ws2_32.dll", "WSAGetLastError"),
        ("ws2_32.dll", "WSASetLastError"),
        ("ws2_32.dll", "socket"),
        ("ws2_32.dll", "closesocket"),
        ("ws2_32.dll", "bind"),
        ("ws2_32.dll", "connect"),
        ("ws2_32.dll", "listen"),
        ("ws2_32.dll", "accept"),
        ("ws2_32.dll", "getsockname"),
        ("ws2_32.dll", "ioctlsocket"),
        ("ws2_32.dll", "select"),
        ("ws2_32.dll", "send"),
        ("ws2_32.dll", "recv"),
        ("ws2_32.dll", "sendto"),
        ("ws2_32.dll", "recvfrom"),
        ("ws2_32.dll", "gethostbyname"),
        ("ws2_32.dll", "gethostbyaddr"),
        ("windowscodecs.dll", "WICCreateImagingFactory_Proxy"),
        ("windowscodecs.dll", "WICConvertBitmapSource"),
    ];

    struct GuestMainThreadArgs {
        env: Arc<ExternalExecEnv>,
        entry_addr: u64,
    }

    unsafe extern "win64" fn guest_main_thread_entry(raw: *mut c_void) -> u32 {
        let (tls_callback_vas, guest_base, entry_addr) = {
            let args = Box::from_raw(raw.cast::<GuestMainThreadArgs>());
            (
                args.env.tls_callback_vas.clone(),
                args.env.guest_base,
                args.entry_addr,
            )
        };
        run_tls_callbacks(&tls_callback_vas, guest_base, 1);

        let entry_fn: unsafe extern "win64" fn() -> u32 =
            std::mem::transmute::<usize, unsafe extern "win64" fn() -> u32>(entry_addr as usize);
        let ret = entry_fn();

        let flushall = if let Some(env) = ExternalExecEnv::get_env() {
            env.guest_exit_code.store(ret, Ordering::Release);
            env.guest_exited.store(true, Ordering::Release);
            *env.exit_via
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = "EntryReturn".to_owned();
            env.run_guest_onexit_callbacks();
            env.flushall_fn
        } else {
            None
        };
        run_tls_callbacks(&tls_callback_vas, guest_base, 0);
        if let Some(flush) = flushall {
            let _ = flush();
        }
        ret
    }

    pub(super) fn run_native_win64(
        pe_bytes: &[u8],
        mut inspection: ExternalPe64Inspection,
        guest_exe_path: &str,
        config: &ExternalExecConfig,
        plugins: Option<Arc<PluginRegistry>>,
    ) -> Result<ExternalExecReport, AlError> {
        let _serial = EXEC_SERIAL_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let wall_start = Instant::now();

        let recorder = FlightRecorder::new(ProvenanceMetadata::new(
            format!("al-run-exec-{}", inspection.binary_name),
            "AnotherLayer",
            build_info().crate_version,
            detect_host_cpu_features(),
            false,
            if config.live_gpu {
                RunKind::LiveHardware
            } else {
                RunKind::SyntheticUnitHarness
            },
        ));

        let mut d3d12_device_name = None;
        let mut d3d12_luid_hex = None;
        let mut d3d12_shader_model = None;
        let mut d3d12_dxr_tier = None;
        let mut d3d12_budget_bytes = 0u64;
        let mut d3d12_usage_bytes = 0u64;

        let (caps, budget, vk_dev, vk_api_version, vk_vendor_id, vk_device_id) = if config.live_gpu
        {
            let dev = VulkanDevice::new_best_hardware_wsi(Some(&recorder))?;
            let info = dev.adapter_info();
            let ver = info.api_version_string();
            let (vid, did) = (info.vendor_id, info.device_id);
            if let Ok(d3d_dev) = D3D12Device::new_best_hardware(Some(&recorder)) {
                let dinfo = d3d_dev.adapter_info();
                let dcaps = d3d_dev.capabilities().d3d12;
                d3d12_device_name = Some(dinfo.description.clone());
                d3d12_luid_hex = Some(
                    dinfo
                        .adapter_luid
                        .iter()
                        .map(|b| format!("{b:02x}"))
                        .collect(),
                );
                d3d12_shader_model =
                    dcaps.map(|c| format!("{}.{}", c.shader_model_major, c.shader_model_minor));
                d3d12_dxr_tier = dcaps.map(|c| u32::from(c.dxr_tier));
                if let Ok(db) = d3d_dev.query_memory_budget() {
                    d3d12_budget_bytes = db.budget_bytes;
                    d3d12_usage_bytes = db.used_bytes;
                }
            }
            let caps = dev.capabilities().clone();
            let budget = dev.query_memory_budget()?;
            (caps, budget, Some(dev), ver, vid, did)
        } else {
            let sim = SimulatedRhiDevice::vulkan_baseline(
                "AnotherLayer Simulated Vulkan 1.4",
                8 * 1024 * 1024 * 1024,
            );
            (
                sim.capabilities().clone(),
                sim.query_memory_budget()?,
                None,
                "1.4.0".to_owned(),
                0x10DE,
                0x0000,
            )
        };

        let gpu_device_name = caps.device_name.clone();
        let vk_luid_hex: String = caps
            .adapter_luid
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let vk_budget_bytes = budget.budget_bytes;

        let next_handle = Arc::new(AtomicU64::new(0x5000_0000));
        let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_handle)));
        let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x6000_0000))));
        if let Some(exe_dir) = Path::new(guest_exe_path).parent() {
            if exe_dir.is_dir() {
                let _ = vfs.mount_root("T:\\", exe_dir);
            }
        }
        if let Some(overlay) = plugins.as_ref().and_then(|reg| reg.vfs_overlay_resolver()) {
            vfs.set_overlay_resolver(Some(overlay));
        }
        let cache_dir = resolve_cache_root().join("alsc");
        let shader_cache = Arc::new(LocalShaderCache::new(&cache_dir)?);
        let d3d12_com = D3D12ComBridge::new(
            caps,
            budget,
            vk_dev,
            Some(Arc::clone(&threading)),
            recorder.clone(),
        )?;
        d3d12_com.attach_shader_cache(shader_cache);
        let dstorage_com = DStorageComBridge::new(
            vfs,
            Some(Arc::clone(&threading)),
            Some(Arc::clone(&d3d12_com)),
            recorder.clone(),
        );
        if config.capture_present_png.is_some() {
            if config.host_dx_passthrough {
                return Err(AlError::invalid_input(
                    "runtime::external_exec",
                    "--capture requires AnotherLayer Vulkan translation (cannot be combined with --host-dx)",
                ));
            }
            let min_p = config.max_present_frames.unwrap_or(1).max(1);
            d3d12_com.set_capture_presents_from(Some(min_p));
        }
        if let Some(max_f) = config.max_present_frames {
            d3d12_com.set_auto_close_after_presents(Some(max_f.max(1)));
        }

        let input_runtime = Arc::new(InputRuntime::new());
        let audio_input_com =
            AudioInputComBridge::new(recorder.clone(), Arc::clone(&input_runtime));
        let xinput_poller = Win32XInputPoller::open_or_stub();
        let _ = xinput_poller.poll_into(&input_runtime);

        // 1. Parse + map PE64 with strict W^X, relocations, static TLS, and AMD-ISA rewrite
        let pe = Pe64Image::parse(pe_bytes)?;
        let has_tls_dir = pe
            .optional
            .data_directories
            .get(IMAGE_DIRECTORY_ENTRY_TLS)
            .is_some_and(|d| d.virtual_address != 0);
        let mut mapped = MappedPe64Image::map_from_pe_with_exec_tail(
            pe_bytes,
            &pe,
            usize::from(has_tls_dir),
            Some(&recorder),
        )?;
        let actual_base = mapped.base_addr();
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

        let tls_plan =
            parse_static_tls_from_mapped(mapped.as_slice(), &pe, actual_base, Some(&recorder))?;
        // Held until the guest has finished: dropping it releases the guest's TLS slot.
        // We always present `_tls_index = 0` to the guest (matching Windows' main-executable ABI)
        // and rewrite guest `mov r64, gs:[0x58]` instructions to return `&teb_tls[os_tls_index]`
        // via shared per-GPR stubs in the W^X-protected trampoline tail, so both `_tls_index`-
        // indexed and hardcoded `local-exec` Slot-0 accesses share the exact same per-thread block
        // without touching the host's `slot[0]`.
        let (_guest_tls, guest_os_tls_index, tls_callback_vas) = if let Some(plan) = tls_plan {
            let guest_tls = GuestTlsModule::load(&plan)?;
            let os_tls_index = guest_tls.index();
            let cb_vas: Vec<u64> = plan
                .callback_rvas
                .iter()
                .map(|&rva| actual_base.wrapping_add(u64::from(rva)))
                .collect();
            TlsSlotManager::new(plan, 0).install_index_in_image(mapped.as_mut_slice()?)?;
            (Some(guest_tls), Some(os_tls_index), cb_vas)
        } else {
            (None, None, Vec::new())
        };

        let pdata_scan = scan_pdata_amd_isa(pe_bytes, &pe, Some(&recorder))?;
        let trampoline_cursor = find_exec_slack_rva(&pe, mapped.as_slice());
        let isa_rewrite_plan = {
            let slice = mapped.as_mut_slice()?;
            rewrite_amd_isa_in_mapped_image(slice, &pdata_scan, trampoline_cursor, Some(&recorder))?
        };
        if let Some(os_tls_index) = guest_os_tls_index {
            if os_tls_index != 0 {
                let tail_rva = mapped.exec_tail_rva().ok_or_else(|| {
                    AlError::new(
                        ErrorKind::BackendFailure,
                        "runtime::external_exec",
                        "missing executable trampoline tail for guest static TLS Slot-0 redirect",
                    )
                })?;
                let slice = mapped.as_mut_slice_with_exec_tail()?;
                let _tls_rewrite = rewrite_guest_tls_slot0_in_mapped_image(
                    slice,
                    &pe,
                    &pdata_scan.runtime_functions,
                    os_tls_index,
                    tail_rva,
                )?;
            }
        }

        // 2. Register .pdata SEH functions in both HLE SysServicesRuntime and Windows OS unwinder
        let sys_services = Arc::new(SysServicesRuntime::new(next_handle, Arc::clone(&threading)));
        sys_services.register_unwind_table(
            actual_base,
            u64::from(pe.optional.size_of_image),
            pdata_scan.runtime_functions.clone(),
        );
        let seh_table =
            SehUnwindTable::register(actual_base, &pdata_scan.runtime_functions, Some(&recorder))?;

        // 3. Build guest command line + argc/argv + host runtime helpers
        let cmdline_str = format_guest_cmdline(guest_exe_path, &config.guest_args);
        let mut cmdline_a_vec = cmdline_str.as_bytes().to_vec();
        cmdline_a_vec.push(0);
        let mut cmdline_w_vec = cmdline_str.encode_utf16().collect::<Vec<u16>>();
        cmdline_w_vec.push(0);

        let mut argv_cstrs = Vec::with_capacity(1 + config.guest_args.len());
        let mut exe_c = guest_exe_path.as_bytes().to_vec();
        exe_c.push(0);
        argv_cstrs.push(Pin::new(exe_c.into_boxed_slice()));
        for a in &config.guest_args {
            let mut v = a.as_bytes().to_vec();
            v.push(0);
            argv_cstrs.push(Pin::new(v.into_boxed_slice()));
        }
        let mut ptrs: Vec<usize> = argv_cstrs.iter().map(|s| s.as_ptr() as usize).collect();
        ptrs.push(0);

        let ws2 = unsafe { Ws2Procs::load() };
        let kernel_procs = unsafe { Win64KernelProcs::load() };
        let (
            flushall_fn,
            getmainargs_fn,
            msvcrt_freopen_s_fn,
            msvcrt_fclose_fn,
            ucrt_freopen_s_fn,
            ucrt_fclose_fn,
        ) = unsafe {
            let h_crt = LoadLibraryA(c"msvcrt.dll".as_ptr().cast::<u8>());
            let h_ucrt = LoadLibraryA(c"ucrtbase.dll".as_ptr().cast::<u8>());
            let (fl, gma, m_fr, m_fc) = if h_crt.is_null() {
                (None, None, None, None)
            } else {
                let p_flush = GetProcAddress(h_crt, c"_flushall".as_ptr().cast::<u8>());
                let p_gma = GetProcAddress(h_crt, c"__getmainargs".as_ptr().cast::<u8>());
                let p_fr = GetProcAddress(h_crt, c"freopen_s".as_ptr().cast::<u8>());
                let p_fc = GetProcAddress(h_crt, c"fclose".as_ptr().cast::<u8>());
                (
                    (!p_flush.is_null()).then(|| {
                        std::mem::transmute::<*const c_void, unsafe extern "win64" fn() -> i32>(
                            p_flush,
                        )
                    }),
                    (!p_gma.is_null()).then(|| {
                        std::mem::transmute::<
                            *const c_void,
                            unsafe extern "win64" fn(
                                *mut i32,
                                *mut *mut *const u8,
                                *mut *mut *const u8,
                                i32,
                                *mut c_void,
                            ) -> i32,
                        >(p_gma)
                    }),
                    (!p_fr.is_null()).then(|| {
                        std::mem::transmute::<
                            *const c_void,
                            unsafe extern "win64" fn(
                                *mut *mut c_void,
                                *const u8,
                                *const u8,
                                *mut c_void,
                            ) -> i32,
                        >(p_fr)
                    }),
                    (!p_fc.is_null()).then(|| {
                        std::mem::transmute::<
                            *const c_void,
                            unsafe extern "win64" fn(*mut c_void) -> i32,
                        >(p_fc)
                    }),
                )
            };
            let (u_fr, u_fc) = if h_ucrt.is_null() {
                (None, None)
            } else {
                let p_fr = GetProcAddress(h_ucrt, c"freopen_s".as_ptr().cast::<u8>());
                let p_fc = GetProcAddress(h_ucrt, c"fclose".as_ptr().cast::<u8>());
                (
                    (!p_fr.is_null()).then(|| {
                        std::mem::transmute::<
                            *const c_void,
                            unsafe extern "win64" fn(
                                *mut *mut c_void,
                                *const u8,
                                *const u8,
                                *mut c_void,
                            ) -> i32,
                        >(p_fr)
                    }),
                    (!p_fc.is_null()).then(|| {
                        std::mem::transmute::<
                            *const c_void,
                            unsafe extern "win64" fn(*mut c_void) -> i32,
                        >(p_fc)
                    }),
                )
            };
            (fl, gma, m_fr, m_fc, u_fr, u_fc)
        };

        let mut synthetic_hmods = BTreeMap::new();
        let mut hmod_to_canonical = BTreeMap::new();
        let mut next_syn = HLE_SYNTHETIC_HMOD_BASE;
        let mut register_syn = |dll: &str| {
            let h = next_syn;
            next_syn += 0x10000;
            synthetic_hmods.insert(dll.to_owned(), h);
            hmod_to_canonical.insert(h, dll.to_owned());
        };
        if !config.host_dx_passthrough {
            register_syn("d3d12.dll");
            register_syn("d3d12core.dll");
            register_syn("d3d12_x.dll");
            register_syn("d3d12_xs.dll");
            register_syn("dxgi.dll");
            register_syn("d3dcompiler_47.dll");
            register_syn("d3dcompiler_46.dll");
            register_syn("d3dcompiler_43.dll");
        }
        register_syn("dstorage.dll");
        register_syn("dstoragecore.dll");
        register_syn("dstorage_x.dll");
        register_syn("dstorage_xs.dll");
        register_syn("xinput1_4.dll");
        register_syn("xinput1_3.dll");
        register_syn("xinput9_1_0.dll");
        register_syn("xaudio2_9.dll");
        register_syn("xaudio2_9redist.dll");
        register_syn("gameinput.dll");
        register_syn("windowscodecs.dll");

        let env = Arc::new(ExternalExecEnv {
            recorder: recorder.clone(),
            guest_base: actual_base,
            guest_size: u64::from(pe.optional.size_of_image),
            guest_exe_path: guest_exe_path.to_owned(),
            cmdline_a: Pin::new(cmdline_a_vec.into_boxed_slice()),
            cmdline_w: Pin::new(cmdline_w_vec.into_boxed_slice()),
            argv_cstrs,
            argv_ptrs: Mutex::new(Pin::new(ptrs.into_boxed_slice())),
            tls_callback_vas,
            sys_services,
            threading,
            d3d12_com,
            dstorage_com,
            kernel_procs,
            audio_input_com,
            input_runtime,
            xinput_poller: Mutex::new(xinput_poller),
            ws2,
            flushall_fn,
            getmainargs_fn,
            msvcrt_freopen_s_fn,
            ucrt_freopen_s_fn,
            msvcrt_fclose_fn,
            ucrt_fclose_fn,
            protected_console_streams: Mutex::new(Vec::new()),
            pinned_pdata: Mutex::new(BTreeMap::new()),
            hle_thunks: Mutex::new(BTreeMap::new()),
            synthetic_hmods: Mutex::new(synthetic_hmods),
            hmod_to_canonical: Mutex::new(hmod_to_canonical),
            plugins,
            next_plugin_hmod: AtomicU64::new(0x0000_7FFE_5000_0000),
            patched_sidecar_hmods: Mutex::new(BTreeSet::new()),
            patched_sidecar_iat_slots: Mutex::new(Vec::new()),
            guest_veh_handles: Mutex::new(Vec::new()),
            orig_unhandled_filter: Mutex::new(None),
            guest_fls_indices: Mutex::new(Vec::new()),
            guest_onexit_callbacks: Mutex::new(Vec::new()),
            guest_signal_handlers: Mutex::new(BTreeMap::new()),
            counters: Mutex::new(Vec::new()),
            dynamic_load_library_calls: AtomicU64::new(0),
            dynamic_get_proc_address_calls: AtomicU64::new(0),
            guest_exited: AtomicBool::new(false),
            guest_exit_code: AtomicU32::new(0),
            exit_via: Mutex::new("EntryReturn".to_owned()),
        });

        // 4. Allocate RX thunk arena, pre-emit HLE catalog thunks, and bind EVERY IAT slot
        let total_iat: usize = pe.imports.iter().map(|d| d.symbols.len()).sum();
        let thunk_bytes = total_iat
            .checked_add(PRE_EMIT_HLE_CATALOG.len())
            .and_then(|n| n.checked_add(16))
            .and_then(|n| n.checked_mul(48))
            .ok_or_else(|| {
                AlError::parse("runtime::external_exec", "IAT thunk arena size overflow")
            })?
            .max(8192);
        let mut thunk_arena = ExecutableThunkArena::new(thunk_bytes)?;

        {
            let mut thunks = env
                .hle_thunks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for &(dll, sym) in PRE_EMIT_HLE_CATALOG {
                if let Some(target) = hle_target_addr_for(dll, sym, config.host_dx_passthrough) {
                    let ctr =
                        env.alloc_counter(dll, sym, ExternalSymbolBindingKind::HleIntercepted);
                    let addr = emit_counter_tail_jump(&mut thunk_arena, ctr, target)?;
                    thunks.insert((dll.to_owned(), sym.to_owned()), addr);
                }
            }
        }

        let mut resolved_total = 0usize;
        let mut plugin_provided_imports = 0usize;
        let mut unresolved_list = Vec::new();
        {
            let mapped_slice = mapped.as_mut_slice()?;
            let mut host_dll_cache: BTreeMap<String, *mut c_void> = BTreeMap::new();

            for (desc_idx, desc) in pe.imports.iter().enumerate() {
                if desc.first_thunk_rva == 0 && !desc.symbols.is_empty() {
                    return Err(AlError::parse(
                        "runtime::external_exec",
                        format!("import `{}` missing FirstThunk (IAT) RVA", desc.dll_name),
                    ));
                }
                let canonical = canonical_module_name(&desc.dll_name);
                let host_hmod = *host_dll_cache
                    .entry(desc.dll_name.clone())
                    .or_insert_with(|| {
                        let w = to_wide_z(&desc.dll_name);
                        let mut h = unsafe { LoadLibraryW(w.as_ptr()) };
                        if h.is_null() {
                            let cw = to_wide_z(&canonical);
                            h = unsafe { LoadLibraryW(cw.as_ptr()) };
                        }
                        if !h.is_null() {
                            env.hmod_to_canonical
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner)
                                .insert(h as usize as u64, canonical.clone());
                        }
                        h
                    });

                for (sym_idx, sym) in desc.symbols.iter().enumerate() {
                    let sym_name = match sym {
                        ImportSymbol::ByName { name, .. } => name.clone(),
                        ImportSymbol::ByOrdinal(ord) => {
                            resolve_ordinal_symbol(&desc.dll_name, *ord)
                                .map_or_else(|| format!("#{ord}"), str::to_owned)
                        }
                    };
                    let slot_rva = u32::try_from(sym_idx)
                        .ok()
                        .and_then(|i| i.checked_mul(8))
                        .and_then(|o| desc.first_thunk_rva.checked_add(o))
                        .ok_or_else(|| {
                            AlError::parse(
                                "runtime::external_exec",
                                format!("IAT slot RVA overflow in `{}`", desc.dll_name),
                            )
                        })?;
                    let slot_off = slot_rva as usize;
                    let slot_end = slot_off.checked_add(8).ok_or_else(|| {
                        AlError::parse(
                            "runtime::external_exec",
                            format!("IAT slot 0x{slot_rva:08x} offset overflow"),
                        )
                    })?;
                    let slot_dst = mapped_slice.get_mut(slot_off..slot_end).ok_or_else(|| {
                        AlError::parse(
                            "runtime::external_exec",
                            format!("IAT slot 0x{slot_rva:08x} out of bounds"),
                        )
                    })?;

                    let (plugin_sym, plugin_ord) = match sym {
                        ImportSymbol::ByName { name, .. } => (Some(name.as_str()), 0u16),
                        ImportSymbol::ByOrdinal(ord) => (None, *ord),
                    };
                    if let Some(plugin_addr) = env.resolve_plugin_import_override(
                        &desc.dll_name,
                        &canonical,
                        plugin_sym,
                        plugin_ord,
                    ) {
                        let ctr = env.alloc_counter(
                            &desc.dll_name,
                            &sym_name,
                            ExternalSymbolBindingKind::PluginProvided,
                        );
                        let addr = emit_counter_tail_jump(&mut thunk_arena, ctr, plugin_addr)?;
                        env.ensure_plugin_hmod(&canonical);
                        if let Some(dll_audit) = inspection.per_dll.get_mut(desc_idx) {
                            if let Some(sb) = dll_audit.symbols.get_mut(sym_idx) {
                                sb.kind = ExternalSymbolBindingKind::PluginProvided;
                            }
                        }
                        slot_dst.copy_from_slice(&addr.to_le_bytes());
                        resolved_total += 1;
                        plugin_provided_imports += 1;
                        continue;
                    }

                    if let Some(hle_addr) = env.hle_thunk_for(&canonical, &sym_name) {
                        slot_dst.copy_from_slice(&hle_addr.to_le_bytes());
                        resolved_total += 1;
                        continue;
                    }
                    if let Some(target) =
                        hle_target_addr_for(&canonical, &sym_name, config.host_dx_passthrough)
                            .or_else(|| {
                                env.has_vfs_overlays()
                                    .then(|| hle_vfs_overlay_target_addr_for(&canonical, &sym_name))
                                    .flatten()
                            })
                    {
                        let ctr = env.alloc_counter(
                            &desc.dll_name,
                            &sym_name,
                            ExternalSymbolBindingKind::HleIntercepted,
                        );
                        let addr = emit_counter_tail_jump(&mut thunk_arena, ctr, target)?;
                        env.hle_thunks
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .insert((canonical.clone(), sym_name.clone()), addr);
                        slot_dst.copy_from_slice(&addr.to_le_bytes());
                        resolved_total += 1;
                        continue;
                    }

                    if host_hmod.is_null() {
                        let (plugin_sym, plugin_ord) = match sym {
                            ImportSymbol::ByName { name, .. } => (Some(name.as_str()), 0u16),
                            ImportSymbol::ByOrdinal(ord) => (None, *ord),
                        };
                        if let Some(plugin_addr) = env.resolve_plugin_import(
                            &desc.dll_name,
                            &canonical,
                            plugin_sym,
                            plugin_ord,
                        ) {
                            let ctr = env.alloc_counter(
                                &desc.dll_name,
                                &sym_name,
                                ExternalSymbolBindingKind::PluginProvided,
                            );
                            let addr = emit_counter_tail_jump(&mut thunk_arena, ctr, plugin_addr)?;
                            env.ensure_plugin_hmod(&canonical);
                            if let Some(dll_audit) = inspection.per_dll.get_mut(desc_idx) {
                                if let Some(sb) = dll_audit.symbols.get_mut(sym_idx) {
                                    sb.kind = ExternalSymbolBindingKind::PluginProvided;
                                }
                            }
                            slot_dst.copy_from_slice(&addr.to_le_bytes());
                            resolved_total += 1;
                            plugin_provided_imports += 1;
                            continue;
                        }
                        unresolved_list.push(format!("{}!{}", desc.dll_name, sym_name));
                        continue;
                    }
                    let host_ptr = unsafe {
                        match sym {
                            ImportSymbol::ByName { name, .. } => {
                                let mut c = name.as_bytes().to_vec();
                                c.push(0);
                                GetProcAddress(host_hmod, c.as_ptr())
                            }
                            ImportSymbol::ByOrdinal(ord) => {
                                GetProcAddress(host_hmod, (*ord as usize) as *const u8)
                            }
                        }
                    };
                    if host_ptr.is_null() {
                        let (plugin_sym, plugin_ord) = match sym {
                            ImportSymbol::ByName { name, .. } => (Some(name.as_str()), 0u16),
                            ImportSymbol::ByOrdinal(ord) => (None, *ord),
                        };
                        if let Some(plugin_addr) = env.resolve_plugin_import(
                            &desc.dll_name,
                            &canonical,
                            plugin_sym,
                            plugin_ord,
                        ) {
                            let ctr = env.alloc_counter(
                                &desc.dll_name,
                                &sym_name,
                                ExternalSymbolBindingKind::PluginProvided,
                            );
                            let addr = emit_counter_tail_jump(&mut thunk_arena, ctr, plugin_addr)?;
                            if let Some(dll_audit) = inspection.per_dll.get_mut(desc_idx) {
                                if let Some(sb) = dll_audit.symbols.get_mut(sym_idx) {
                                    sb.kind = ExternalSymbolBindingKind::PluginProvided;
                                }
                            }
                            slot_dst.copy_from_slice(&addr.to_le_bytes());
                            resolved_total += 1;
                            plugin_provided_imports += 1;
                            continue;
                        }
                        unresolved_list.push(format!("{}!{}", desc.dll_name, sym_name));
                        continue;
                    }

                    let mut mbi = MemoryBasicInformation::default();
                    let q_ok = unsafe {
                        VirtualQuery(
                            host_ptr,
                            &mut mbi,
                            std::mem::size_of::<MemoryBasicInformation>(),
                        )
                    } > 0;
                    let is_exec = q_ok && is_executable_protect(mbi.protect);
                    let host_addr = host_ptr as usize as u64;

                    if !is_exec
                        || is_known_crt_data_export(&canonical, &sym_name)
                        || is_direct_unwind_intrinsic(&sym_name)
                    {
                        let kind = if !is_exec || is_known_crt_data_export(&canonical, &sym_name) {
                            ExternalSymbolBindingKind::HostForwardedData
                        } else {
                            ExternalSymbolBindingKind::HostForwardedFunc
                        };
                        if let Some(dll_audit) = inspection.per_dll.get_mut(desc_idx) {
                            if let Some(sb) = dll_audit.symbols.get_mut(sym_idx) {
                                sb.kind = kind;
                            }
                        }
                        slot_dst.copy_from_slice(&host_addr.to_le_bytes());
                    } else {
                        let ctr = env.alloc_counter(
                            &desc.dll_name,
                            &sym_name,
                            ExternalSymbolBindingKind::HostForwardedFunc,
                        );
                        let addr = emit_counter_tail_jump(&mut thunk_arena, ctr, host_addr)?;
                        slot_dst.copy_from_slice(&addr.to_le_bytes());
                    }
                    resolved_total += 1;
                }
            }
            for &host_hmod in host_dll_cache.values() {
                if !host_hmod.is_null() {
                    unsafe {
                        patch_loaded_sidecar_iat(&env, host_hmod);
                    }
                }
            }
        }

        if !unresolved_list.is_empty() {
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "runtime::external_exec",
                format!(
                    "{} unresolved PE64 imports: {}",
                    unresolved_list.len(),
                    unresolved_list.join(", ")
                ),
            ));
        }

        // 5. Lock W^X on BOTH thunk arena and mapped PE64 sections (never RWX!)
        thunk_arena.finalize_rx()?;
        mapped.finalize_wx_protections(Some(&recorder))?;
        let wx_violations = count_wx_violations(&mapped, &thunk_arena);
        if wx_violations > 0 {
            return Err(AlError::new(
                ErrorKind::PolicyViolation,
                "runtime::external_exec",
                format!("W^X verification failed with {wx_violations} violations"),
            ));
        }

        let entry_addr = mapped.entry_point_addr().ok_or_else(|| {
            AlError::invalid_input(
                "runtime::external_exec",
                "PE64 image has no AddressOfEntryPoint",
            )
        })?;

        if config.host_dx_passthrough {
            unsafe {
                let _ = LoadLibraryA(c"d3dcompiler_47.dll".as_ptr().cast::<u8>());
                let _ = LoadLibraryA(c"dxilconv.dll".as_ptr().cast::<u8>());
            }
        }

        // 6. Install active environment, invoke plugin on_guest_start, and run guest inside controlled OS thread
        {
            let mut active = ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *active = Some(Arc::clone(&env));
        }

        if let Some(ref reg) = env.plugins {
            for (plugin_id, status) in
                reg.dispatch_guest_start(actual_base, u64::from(pe.optional.size_of_image))
            {
                if status != 0 {
                    reg.dispatch_guest_exit(-1);
                    let mut active = ACTIVE_ENV
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    *active = None;
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "runtime::external_exec",
                        format!("plugin `{plugin_id}` on_guest_start failed with status {status}"),
                    ));
                }
            }
        }

        let guest_thread_payload = Box::into_raw(Box::new(GuestMainThreadArgs {
            env: Arc::clone(&env),
            entry_addr,
        }));
        let mut tid = 0u32;
        let thread_handle = unsafe {
            CreateThread(
                ptr::null_mut(),
                0,
                guest_main_thread_entry,
                guest_thread_payload.cast::<c_void>(),
                0,
                &mut tid,
            )
        };
        if thread_handle.is_null() {
            unsafe {
                drop(Box::from_raw(guest_thread_payload));
            }
            if let Some(ref reg) = env.plugins {
                reg.dispatch_guest_exit(-1);
            }
            let mut active = ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *active = None;
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "runtime::external_exec",
                "CreateThread failed launching guest main thread",
            ));
        }

        unsafe {
            let _ = WaitForSingleObject(thread_handle, INFINITE);
        }
        let mut thread_exit_code = 0u32;
        unsafe {
            let _ = GetExitCodeThread(thread_handle, &mut thread_exit_code);
            let _ = CloseHandle(thread_handle);
        }

        {
            let mut active = ACTIVE_ENV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *active = None;
        }

        let guest_exit_code = if env.guest_exited.load(Ordering::Acquire) {
            env.guest_exit_code.load(Ordering::Acquire)
        } else {
            thread_exit_code
        };
        if let Some(ref reg) = env.plugins {
            reg.dispatch_guest_exit(guest_exit_code as i32);
        }
        let exit_intercepted_via = env
            .exit_via
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();

        // 7. Collect per-DLL and per-symbol telemetry before dropping runtime
        let (per_dll_call_counts, symbol_call_stats, host_forwarded_calls_recorded) = {
            let ctrs = env
                .counters
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            collect_counter_stats(&ctrs)
        };

        let mut summary_fields = BTreeMap::new();
        summary_fields.insert(
            "exit_code".to_owned(),
            TelemetryValue::U64(u64::from(guest_exit_code)),
        );
        summary_fields.insert(
            "resolved_imports".to_owned(),
            TelemetryValue::U64(resolved_total as u64),
        );
        summary_fields.insert(
            "host_forwarded_calls".to_owned(),
            TelemetryValue::U64(host_forwarded_calls_recorded),
        );
        recorder.emit_event(
            SubsystemDomain::Loader,
            "runtime.external_exec_complete",
            Some(wall_start.elapsed().as_micros() as u64),
            format!(
                "Executed `{}` (exit_code={} via {}, resolved={}, wx_violations={})",
                inspection.binary_name,
                guest_exit_code,
                exit_intercepted_via,
                resolved_total,
                wx_violations
            ),
            summary_fields,
        );

        let swapchain_metrics = env.d3d12_com.last_swapchain_metrics();
        let total_com_presents = env.d3d12_com.total_present_count();
        let live_com_objects_leaked = env.d3d12_com.leaked_com_object_count();
        let (captured_png_dimensions, captured_non_black_pixels, captured_png_sha256) =
            if let Some(ref png_path) = config.capture_present_png {
                match capture_present_png(&env.d3d12_com, png_path) {
                    Ok(v) => v,
                    Err(err) => {
                        let _ = env.d3d12_com.flush_pipeline_cache();
                        env.cleanup_host_registrations();
                        drop(env);
                        drop(seh_table);
                        drop(mapped);
                        drop(thunk_arena);
                        return Err(err);
                    }
                }
            } else {
                (None, 0usize, None)
            };

        let snap = recorder.snapshot(128);
        let hle_calls_recorded = snap.hle.import_calls_handled + snap.hle.import_calls_stubbed;
        let rows_lost = snap.rows_lost;
        let dyn_ll = env.dynamic_load_library_calls.load(Ordering::Relaxed);
        let dyn_gpa = env.dynamic_get_proc_address_calls.load(Ordering::Relaxed);
        let tls_callbacks_executed = env.tls_callback_vas.len();
        let seh_unwind_entries = seh_table.unwind_entry_count();

        let _ = env.d3d12_com.flush_pipeline_cache();
        let d3d12_stats = env.d3d12_com.stats();
        let exec_cache_stats = env.d3d12_com.cache_stats();
        env.cleanup_host_registrations();
        drop(env);
        drop(seh_table);
        drop(mapped);
        drop(thunk_arena);

        Ok(ExternalExecReport {
            inspection,
            native_executed: true,
            host_dx_passthrough: config.host_dx_passthrough,
            guest_exit_code,
            exit_intercepted_via,
            actual_base,
            preferred_base: pe.optional.image_base,
            reloc_delta: reloc_report.delta,
            relocs_applied: reloc_report.applied_total,
            wx_violations,
            tls_callbacks_executed,
            seh_unwind_entries,
            amd_isa_rewritten: isa_rewrite_plan.rewritten_inline_or_trampoline,
            hle_calls_recorded,
            host_forwarded_calls_recorded,
            plugin_provided_imports,
            dynamic_load_library_calls: dyn_ll,
            dynamic_get_proc_address_calls: dyn_gpa,
            per_dll_call_counts,
            symbol_call_stats,
            gpu_device_name,
            vk_api_version,
            vk_vendor_id,
            vk_device_id,
            vk_luid_hex,
            vk_budget_bytes,
            d3d12_device_name,
            d3d12_luid_hex,
            d3d12_shader_model,
            d3d12_dxr_tier,
            d3d12_budget_bytes,
            d3d12_usage_bytes,
            swapchain_metrics,
            total_com_presents,
            live_com_objects_leaked,
            captured_png_dimensions,
            captured_non_black_pixels,
            captured_png_sha256,
            dxbc_cache_hits: d3d12_stats.dxbc_cache_hits,
            dxbc_cache_misses: d3d12_stats.dxbc_cache_misses,
            exec_cache_stats,
            rows_lost,
            wall_time_us: wall_start.elapsed().as_micros() as u64,
            fault_diagnostic: None,
            snapshot: snap,
        })
    }

    fn count_wx_violations(mapped: &MappedPe64Image, arena: &ExecutableThunkArena) -> u64 {
        let mut violations = 0u64;
        if !mapped.is_wx_finalized() || !arena.is_finalized() {
            violations += 1;
        }
        let check_addr_rwx = |addr: u64| -> bool {
            let mut mbi = MemoryBasicInformation::default();
            let ok = unsafe {
                VirtualQuery(
                    addr as usize as *const c_void,
                    &mut mbi,
                    std::mem::size_of::<MemoryBasicInformation>(),
                )
            };
            ok > 0 && (mbi.protect & (PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY)) != 0
        };
        if check_addr_rwx(mapped.base_addr()) {
            violations += 1;
        }
        for sec in mapped.section_protections() {
            if sec.protection == PageProtection::ExecuteRead && sec.mapped_bytes == 0 {
                violations += 1;
            }
            if sec.mapped_bytes > 0
                && mapped
                    .base_addr()
                    .checked_add(u64::from(sec.rva))
                    .is_some_and(check_addr_rwx)
            {
                violations += 1;
            }
        }
        if check_addr_rwx(arena.base_addr()) {
            violations += 1;
        }
        violations
    }
}

#[cfg(test)]
mod rumble_smoke;

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
mod keystroke_smoke;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pe64_boot::{write_cstr, write_u16, write_u32, write_u64, X64Asm};
    use al_loader::{
        IMAGE_DIRECTORY_ENTRY_BASERELOC, IMAGE_DIRECTORY_ENTRY_EXCEPTION,
        IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_DIRECTORY_ENTRY_TLS,
        IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE, IMAGE_DLLCHARACTERISTICS_NX_COMPAT,
        IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC,
        IMAGE_NT_SIGNATURE,
    };

    const TEST_BASE: u64 = 0x0000_0001_4000_0000;

    /// Builds a valid multi-DLL PE64 executable calling `GetModuleHandleW`, `GetCommandLineW`,
    /// `BCryptGenRandom`, `XInputGetState`, `D3D12CreateDevice`, and `ExitProcess(42)`!
    fn build_synthetic_external_pe64() -> Vec<u8> {
        let mut img = vec![0u8; 0x8000];
        let e_lfanew: u32 = 0x80;
        write_u16(&mut img, 0x00, IMAGE_DOS_SIGNATURE);
        write_u32(&mut img, 0x3C, e_lfanew);

        let nt = e_lfanew as usize;
        write_u32(&mut img, nt, IMAGE_NT_SIGNATURE);
        write_u16(&mut img, nt + 4, IMAGE_FILE_MACHINE_AMD64);
        write_u16(&mut img, nt + 6, 7); // sections
        write_u16(&mut img, nt + 20, 240);
        write_u16(&mut img, nt + 22, 0x0022);

        let opt = nt + 24;
        write_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
        write_u32(&mut img, opt + 4, 0x1000);
        write_u32(&mut img, opt + 16, 0x1000); // EntryPoint
        write_u64(&mut img, opt + 24, TEST_BASE);
        write_u32(&mut img, opt + 32, 0x1000);
        write_u32(&mut img, opt + 36, 0x200);
        write_u32(&mut img, opt + 56, 0x8000); // SizeOfImage
        write_u32(&mut img, opt + 60, 0x400); // SizeOfHeaders
        write_u16(&mut img, opt + 68, 3); // Console
        write_u16(
            &mut img,
            opt + 70,
            IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE | IMAGE_DLLCHARACTERISTICS_NX_COMPAT | 0x0020,
        );
        write_u32(&mut img, opt + 108, 16);

        let dd = opt + 112;
        write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8, 0x4000);
        write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8 + 4, 0x600);
        write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8, 0x5000);
        write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8 + 4, 12);
        write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8, 0x7000);
        write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8 + 4, 12);
        write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_TLS * 8, 0x6000);
        write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_TLS * 8 + 4, 40);

        let sec_defs = [
            (".text", 0x1000u32, 0x1000u32, 0x6000_0020u32),
            (".rdata", 0x2000, 0x1000, 0x4000_0040),
            (".data", 0x3000, 0x1000, 0xC000_0040),
            (".idata", 0x4000, 0x1000, 0x4000_0040),
            (".pdata", 0x5000, 0x1000, 0x4000_0040),
            (".tls", 0x6000, 0x1000, 0xC000_0040),
            (".reloc", 0x7000, 0x1000, 0x4000_0040),
        ];
        for (idx, (name, rva, sz, chars)) in sec_defs.iter().enumerate() {
            let o = opt + 240 + idx * 40;
            img[o..o + name.len()].copy_from_slice(name.as_bytes());
            write_u32(&mut img, o + 8, *sz);
            write_u32(&mut img, o + 12, *rva);
            write_u32(&mut img, o + 16, *sz);
            write_u32(&mut img, o + 20, *rva);
            write_u32(&mut img, o + 36, *chars);
        }

        // Import descriptors across 6 DLLs at 0x4000 (7 * 20 = 140 bytes)
        let dlls: [(&str, &[&str]); 6] = [
            (
                "KERNEL32.dll",
                &[
                    "GetModuleHandleW",
                    "GetCommandLineW",
                    "GetTickCount64",
                    "ExitProcess",
                ],
            ),
            ("msvcrt.dll", &["_commode", "strlen"]),
            ("bcryptprimitives.dll", &["ProcessPrng"]),
            ("api-ms-win-core-synch-l1-2-0.dll", &["WaitOnAddress"]),
            ("bcrypt.dll", &["BCryptGenRandom"]),
            ("xinput1_4.dll", &["XInputGetState"]),
        ];

        let mut oft_cur = 0x4100u32;
        let mut iat_cur = 0x4200u32;
        let mut str_cur = 0x4300u32;
        let mut slot_rvas: BTreeMap<(&str, &str), u32> = BTreeMap::new();

        for (d_idx, (dll, syms)) in dlls.iter().enumerate() {
            let desc_off = 0x4000 + d_idx * 20;
            let dll_rva = str_cur;
            str_cur += write_cstr(&mut img, str_cur as usize, dll) as u32;

            write_u32(&mut img, desc_off, oft_cur);
            write_u32(&mut img, desc_off + 12, dll_rva);
            write_u32(&mut img, desc_off + 16, iat_cur);

            for &sym in *syms {
                let hn_rva = str_cur;
                write_u16(&mut img, hn_rva as usize, 0);
                let written = write_cstr(&mut img, (hn_rva + 2) as usize, sym);
                str_cur += ((2 + written + 1) & !1) as u32;
                write_u64(&mut img, oft_cur as usize, u64::from(hn_rva));
                write_u64(&mut img, iat_cur as usize, u64::from(hn_rva));
                slot_rvas.insert((*dll, sym), iat_cur);
                oft_cur += 8;
                iat_cur += 8;
            }
            write_u64(&mut img, oft_cur as usize, 0);
            write_u64(&mut img, iat_cur as usize, 0);
            oft_cur += 8;
            iat_cur += 8;
        }

        // Static TLS at 0x6000
        write_u64(&mut img, 0x3020, 0x1122_3344_5566_7788);
        write_u64(&mut img, 0x6000, TEST_BASE + 0x3020); // StartAddressOfRawData
        write_u64(&mut img, 0x6008, TEST_BASE + 0x3028); // EndAddressOfRawData
        write_u64(&mut img, 0x6010, TEST_BASE + 0x3010); // AddressOfIndex
        write_u64(&mut img, 0x6018, 0); // No callbacks
        write_u32(&mut img, 0x6020, 8);

        // .reloc block at 0x7000
        write_u64(&mut img, 0x3040, TEST_BASE + 0x2000);
        write_u32(&mut img, 0x7000, 0x3000);
        write_u32(&mut img, 0x7004, 12);
        write_u16(&mut img, 0x7008, (10u16 << 12) | 0x0040);
        write_u16(&mut img, 0x700A, 0);

        // EntryPoint machine code at 0x1000
        let code_len = {
            let mut asm = X64Asm::new(&mut img, 0x1000, 0x1000);
            asm.emit(&[0x48, 0x83, 0xEC, 0x48]); // sub rsp, 0x48
                                                 // GetModuleHandleW(NULL) -> verifies non-null
            asm.emit(&[0x48, 0x31, 0xC9]); // xor rcx, rcx
            asm.emit_rip_disp32(
                &[0xFF, 0x15],
                slot_rvas[&("KERNEL32.dll", "GetModuleHandleW")],
            );
            // GetCommandLineW()
            asm.emit_rip_disp32(
                &[0xFF, 0x15],
                slot_rvas[&("KERNEL32.dll", "GetCommandLineW")],
            );
            // BCryptGenRandom(NULL, rsp+0x20, 16, 2)
            asm.emit(&[0x48, 0x31, 0xC9]); // xor rcx, rcx
            asm.emit(&[0x48, 0x8D, 0x54, 0x24, 0x20]); // lea rdx, [rsp+0x20]
            asm.emit(&[0x41, 0xB8, 0x10, 0x00, 0x00, 0x00]); // mov r8d, 16
            asm.emit(&[0x41, 0xB9, 0x02, 0x00, 0x00, 0x00]); // mov r9d, 2
            asm.emit_rip_disp32(&[0xFF, 0x15], slot_rvas[&("bcrypt.dll", "BCryptGenRandom")]);
            // XInputGetState(0, rsp+0x20)
            asm.emit(&[0x31, 0xC9]); // xor ecx, ecx
            asm.emit(&[0x48, 0x8D, 0x54, 0x24, 0x20]); // lea rdx, [rsp+0x20]
            asm.emit_rip_disp32(
                &[0xFF, 0x15],
                slot_rvas[&("xinput1_4.dll", "XInputGetState")],
            );
            // ExitProcess(42)
            asm.emit(&[0xB9, 42, 0, 0, 0]); // mov ecx, 42
            asm.emit_rip_disp32(&[0xFF, 0x15], slot_rvas[&("KERNEL32.dll", "ExitProcess")]);
            asm.emit(&[0x48, 0x83, 0xC4, 0x48, 0xC3]);
            asm.cursor as u32
        };

        // .pdata + .rdata UNWIND_INFO
        img[0x2010] = 0x01;
        img[0x2011] = 0x04;
        img[0x2012] = 0x01;
        img[0x2013] = 0x00;
        img[0x2014] = 0x04;
        img[0x2015] = 0x82;
        write_u32(&mut img, 0x5000, 0x1000);
        write_u32(&mut img, 0x5004, 0x1000 + code_len);
        write_u32(&mut img, 0x5008, 0x2010);

        img
    }

    #[test]
    fn external_pe64_inspection_audits_hybrid_hle_and_host_bindings_zero_unresolved() {
        let pe = build_synthetic_external_pe64();
        let insp = inspect_external_pe64_bytes(&pe, "synthetic_ext.exe", false)
            .expect("inspection succeeds");
        assert_eq!(insp.unresolved_imports, 0);
        assert_eq!(insp.per_dll.len(), 6);
        assert_eq!(insp.hle_intercepted_imports, 5);
        assert_eq!(insp.host_forwarded_imports, 5);
        assert!(insp.nx_compat && insp.dynamic_base);
        assert!(insp
            .per_dll
            .iter()
            .any(|d| d.is_api_set && d.canonical_dll == "kernel32.dll"));
        let summary = insp.format_summary();
        assert!(summary.contains("unresolved=0"));
        assert_eq!(insp.linux_unresolved_imports, 0);
        assert!(insp.linux_hle_handled_imports == insp.total_imports);
        assert!(insp.to_json().contains("\"unresolved_imports\": 0"));
        assert!(insp.to_json().contains("\"linux_unresolved_imports\": 0"));
    }

    #[test]
    fn entry45_sync_iocp_topology_and_layerbench_linux_hle_catalog_covers_all_imports() {
        let pairs: &[(&str, &[&str])] = &[
            (
                "KERNEL32.dll",
                &[
                    "InitializeSRWLock",
                    "AcquireSRWLockExclusive",
                    "ReleaseSRWLockExclusive",
                    "TryAcquireSRWLockExclusive",
                    "AcquireSRWLockShared",
                    "ReleaseSRWLockShared",
                    "TryAcquireSRWLockShared",
                    "InitializeConditionVariable",
                    "SleepConditionVariableSRW",
                    "SleepConditionVariableCS",
                    "WakeConditionVariable",
                    "WakeAllConditionVariable",
                    "InitOnceInitialize",
                    "InitOnceBeginInitialize",
                    "InitOnceComplete",
                    "InitOnceExecuteOnce",
                    "WaitOnAddress",
                    "WakeByAddressSingle",
                    "WakeByAddressAll",
                    "CreateIoCompletionPort",
                    "PostQueuedCompletionStatus",
                    "GetQueuedCompletionStatus",
                    "GetQueuedCompletionStatusEx",
                    "GetOverlappedResult",
                    "CancelIo",
                    "CancelIoEx",
                    "ReadFileEx",
                    "GetLogicalProcessorInformationEx",
                    "SetThreadDescription",
                    "GetThreadDescription",
                    "GetCurrentProcessorNumberEx",
                    "QueryThreadCycleTime",
                    "GetSystemTimePreciseAsFileTime",
                    "IsDebuggerPresent",
                    "OutputDebugStringA",
                    "OutputDebugStringW",
                    "CreateNamedPipeW",
                    "DuplicateHandle",
                    "GetConsoleOutputCP",
                    "GetFileInformationByHandle",
                    "GetFileInformationByHandleEx",
                    "SetFileInformationByHandle",
                    "SetFileTime",
                    "RemoveDirectoryW",
                    "FormatMessageW",
                    "CreateToolhelp32Snapshot",
                    "Module32FirstW",
                    "Module32NextW",
                    "IsThreadAFiber",
                    "SetThreadStackGuarantee",
                ],
            ),
            (
                "ntdll.dll",
                &["NtReadFile", "NtWriteFile", "RtlNtStatusToDosError"],
            ),
            (
                "msvcrt.dll",
                &[
                    "__iob_func",
                    "_fpreset",
                    "fprintf",
                    "freopen",
                    "vfprintf",
                    "fwrite",
                    "ldexp",
                    "log10",
                    "rename",
                    "tanh",
                    "tmpfile",
                    "tmpnam",
                ],
            ),
            (
                "USER32.dll",
                &["IsIconic", "SystemParametersInfoW", "EnumDisplaySettingsW"],
            ),
            ("GDI32.dll", &["StretchDIBits"]),
            ("ole32.dll", &["CoCreateInstance"]),
            (
                "combase.dll",
                &[
                    "RoGetActivationFactory",
                    "CoTaskMemRealloc",
                    "CoIncrementMTAUsage",
                    "CoDecrementMTAUsage",
                ],
            ),
            (
                "api-ms-win-core-winrt-l1-1-0.dll",
                &["RoInitialize", "RoGetActivationFactory"],
            ),
        ];
        for &(dll, syms) in pairs {
            let canon = canonical_module_name(dll);
            for &sym in syms {
                let imp = ImportSymbol::ByName {
                    hint: 0,
                    name: sym.to_owned(),
                };
                assert_ne!(
                    classify_external_binding(dll, &imp, sym, false),
                    ExternalSymbolBindingKind::Unresolved,
                    "expected resolved on Windows audit for {dll}!{sym}"
                );
                assert!(
                    is_linux_hle_supported_symbol(&canon, sym),
                    "expected Linux HLE support for {dll} ({canon})!{sym}"
                );
            }
        }
        assert!(!is_linux_hle_supported_symbol(
            "unknown_vendor.dll",
            "ProprietaryEntry"
        ));
    }

    #[test]
    fn guest_args_parser_preserves_quoted_paths_and_flags() {
        let parsed = parse_guest_args_string(
            r#"--auto --suite 01_pe64 --out "D:\Out Dir\report.json" --no-gpu"#,
        );
        assert_eq!(
            parsed,
            vec![
                "--auto",
                "--suite",
                "01_pe64",
                "--out",
                r"D:\Out Dir\report.json",
                "--no-gpu",
            ]
        );
    }

    #[test]
    fn format_guest_cmdline_quotes_windows_argv_metacharacters() {
        // Spec (Win32 argv quoting): https://learn.microsoft.com/en-us/windows/win32/api/shellapi/nf-shellapi-commandlinetoargvw
        let cmd = super::x64_shared::format_guest_cmdline(
            r"C:\Program Files\AnotherLayer\synthetic_ext.exe",
            &[
                "--suite".to_owned(),
                "01".to_owned(),
                "-c".to_owned(),
                "SELECT 40 + 2 AS answer".to_owned(),
                r"D:\Out Dir\report.json".to_owned(),
                r"D:\Out Dir\".to_owned(),
                "he said \"hi\"".to_owned(),
                "".to_owned(),
            ],
        );
        assert_eq!(
            cmd,
            r#""C:\Program Files\AnotherLayer\synthetic_ext.exe" --suite 01 -c "SELECT 40 + 2 AS answer" "D:\Out Dir\report.json" "D:\Out Dir\\" "he said \"hi\"" """#
        );
    }

    #[test]
    fn external_pe64_executes_and_isolates_exit_process_cleanly() {
        let pe = build_synthetic_external_pe64();
        let cfg = ExternalExecConfig {
            guest_args: vec!["--suite".to_owned(), "01".to_owned()],
            live_gpu: false,
            host_dx_passthrough: false,
            ..ExternalExecConfig::default()
        };
        let res = execute_external_pe64_bytes(
            &pe,
            "synthetic_ext.exe",
            r"C:\Program Files\AnotherLayer\synthetic_ext.exe",
            &cfg,
        );
        #[cfg(any(
            all(windows, target_arch = "x86_64"),
            all(target_os = "linux", target_arch = "x86_64")
        ))]
        {
            let rep = res.expect("synthetic external PE64 executes cleanly on host");
            assert!(rep.native_executed);
            assert_eq!(rep.guest_exit_code, 42);
            assert_eq!(rep.exit_intercepted_via, "ExitProcess");
            assert_eq!(rep.wx_violations, 0);
            assert_eq!(rep.rows_lost, 0);
            assert!(rep.hle_calls_recorded >= 3);
            let trace = rep.to_trace_json();
            assert!(trace.contains("\"m8_external_pe64_exec\""));
            assert!(trace.contains("\"exit_code\": 42"));
        }
        #[cfg(not(any(
            all(windows, target_arch = "x86_64"),
            all(target_os = "linux", target_arch = "x86_64")
        )))]
        {
            let err = res.expect_err("unsupported host returns clean Unsupported");
            assert_eq!(err.kind(), ErrorKind::Unsupported);
        }
    }

    #[test]
    fn external_pe64_static_tls_via_gs_58_executes_cleanly() {
        let mut pe = build_synthetic_external_pe64();
        let code_len = {
            let mut asm = X64Asm::new(&mut pe, 0x1000, 0x1000);
            asm.emit_rip_disp32(&[0x8B, 0x0D], 0x3010); // mov ecx, [rip -> AddressOfIndex]
            asm.emit(&[0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00]); // mov rax, gs:[0x58]
            asm.emit(&[0x48, 0x8B, 0x0C, 0xC8]); // mov rcx, [rax + rcx*8]
            asm.emit(&[0x48, 0x8B, 0x01]); // mov rax, [rcx]
            asm.emit(&[0x48, 0xBA]); // mov rdx, 0x1122_3344_5566_7788
            asm.emit(&0x1122_3344_5566_7788u64.to_le_bytes());
            asm.emit(&[0x48, 0x39, 0xD0]); // cmp rax, rdx
            asm.emit(&[0x75, 0x06]); // jne fail
            asm.emit(&[0xB8, 77, 0, 0, 0, 0xC3]); // mov eax, 77; ret
            asm.emit(&[0xB8, 1, 0, 0, 0, 0xC3]); // mov eax, 1; ret
            asm.cursor as u32
        };
        write_u32(&mut pe, 0x5004, 0x1000 + code_len);

        let cfg = ExternalExecConfig {
            guest_args: Vec::new(),
            live_gpu: false,
            host_dx_passthrough: false,
            ..ExternalExecConfig::default()
        };
        let res = execute_external_pe64_bytes(
            &pe,
            "synthetic_tls_gs58.exe",
            r"C:\Program Files\AnotherLayer\synthetic_tls_gs58.exe",
            &cfg,
        );
        #[cfg(any(
            all(windows, target_arch = "x86_64"),
            all(target_os = "linux", target_arch = "x86_64")
        ))]
        {
            let rep = res.expect("static TLS gs:[0x58] execution succeeds");
            assert!(rep.native_executed);
            assert_eq!(rep.guest_exit_code, 77);
            assert_eq!(rep.exit_intercepted_via, "EntryReturn");
        }
        #[cfg(not(any(
            all(windows, target_arch = "x86_64"),
            all(target_os = "linux", target_arch = "x86_64")
        )))]
        {
            let err = res.expect_err("unsupported host returns clean Unsupported");
            assert_eq!(err.kind(), ErrorKind::Unsupported);
        }
    }

    /// Each helper loaded here grows the OS loader's TLS table, which makes it replace the
    /// `gs:[0x58]` array of every thread, including a guest thread that is running.
    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn external_pe64_static_tls_survives_concurrent_tls_module_loads() {
        use crate::guest_tls::{tests::plan, GuestTlsModule};

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn LoadLibraryA(name: *const u8) -> *mut std::ffi::c_void;
        }
        // Any DLL that uses static TLS while a thread exits; without one the race rarely shows.
        assert!(!unsafe { LoadLibraryA(c"propsys.dll".as_ptr().cast()) }.is_null());

        let pe = build_synthetic_external_pe64();
        let cfg = ExternalExecConfig {
            live_gpu: false,
            host_dx_passthrough: false,
            ..ExternalExecConfig::default()
        };
        let loader = std::thread::spawn(|| {
            (0..200)
                .map(|_| {
                    let helper = GuestTlsModule::load(&plan(vec![1; 16], 0)).unwrap();
                    // After the load, so that the first growth overlaps the first guest run.
                    std::thread::sleep(std::time::Duration::from_millis(2));
                    helper
                })
                .collect::<Vec<_>>()
        });
        while !loader.is_finished() {
            let rep = execute_external_pe64_bytes(&pe, "tls.exe", "tls.exe", &cfg).unwrap();
            assert_eq!(rep.guest_exit_code, 42);
        }
        loader.join().unwrap();
    }

    #[test]
    fn external_pe64_classifies_build2_win64_fibers_vmem_d3d12x_and_dstorage_as_hle_intercepted() {
        let pairs: [(&str, &str); 14] = [
            ("kernel32.dll", "VirtualAlloc2"),
            ("api-ms-win-core-memory-l1-1-6.dll", "CreateFileMapping2"),
            ("api-ms-win-core-memory-l1-1-6.dll", "MapViewOfFile3"),
            ("kernelbase.dll", "UnmapViewOfFile2"),
            (
                "api-ms-win-core-processthreads-l1-1-3.dll",
                "SetThreadDescription",
            ),
            ("kernelbase.dll", "GetThreadDescription"),
            ("kernel32.dll", "SetWaitableTimerEx"),
            ("kernel32.dll", "GetCurrentProcessorNumberEx"),
            ("kernel32.dll", "ConvertThreadToFiberEx"),
            ("kernel32.dll", "CreateFiberEx"),
            ("kernel32.dll", "SwitchToFiber"),
            ("kernel32.dll", "DeleteFiber"),
            ("d3d12_x.dll", "D3D12XboxCreateDevice"),
            ("dstorage.dll", "DStorageGetFactory"),
        ];
        for (dll, sym) in pairs {
            let imp = ImportSymbol::ByName {
                hint: 0,
                name: sym.to_owned(),
            };
            let kind = classify_external_binding(dll, &imp, sym, false);
            assert_eq!(
                kind,
                ExternalSymbolBindingKind::HleIntercepted,
                "expected HleIntercepted for {dll}!{sym}"
            );
        }
    }

    #[cfg(any(
        all(windows, target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "x86_64")
    ))]
    #[test]
    fn chkstk_and_unwind_intrinsics_bypass_counter_tail_jump() {
        for sym in [
            "__chkstk",
            "_chkstk",
            "___chkstk_ms",
            "RtlRestoreContext",
            "RtlCaptureContext",
            "RtlUnwind",
            "RtlUnwindEx",
            "RtlVirtualUnwind",
            "__C_specific_handler",
        ] {
            assert!(
                x64_shared::is_direct_unwind_intrinsic(sym),
                "{sym} must bypass RAX-clobbering counter tail-jump"
            );
        }
        assert!(!x64_shared::is_direct_unwind_intrinsic("GetTickCount64"));
    }

    #[test]
    fn seh_linux_hle_catalog_covers_unwind_ex_and_c_specific_handler() {
        let (img, _slots) = build_custom_pe64(
            &[
                (
                    "KERNEL32.dll",
                    &[
                        "RtlCaptureContext",
                        "RtlUnwind",
                        "RtlUnwindEx",
                        "__C_specific_handler",
                    ],
                ),
                (
                    "KERNELBASE.dll",
                    &[
                        "RtlCaptureContext",
                        "RtlUnwind",
                        "RtlUnwindEx",
                        "__C_specific_handler",
                    ],
                ),
                (
                    "ntdll.dll",
                    &[
                        "RtlCaptureContext",
                        "RtlUnwind",
                        "RtlUnwindEx",
                        "__C_specific_handler",
                    ],
                ),
                ("VCRUNTIME140.dll", &["__C_specific_handler"]),
                ("msvcrt.dll", &["__C_specific_handler"]),
            ],
            None,
        );
        let inspection = inspect_external_pe64_bytes(&img, "seh_catalog_probe.exe", false)
            .expect("inspect synthetic SEH catalog PE64");
        assert_eq!(inspection.unresolved_imports, 0);
        assert_eq!(
            inspection.linux_unresolved_imports, 0,
            "unexpected Linux unresolved SEH imports: {:?}",
            inspection.linux_unresolved_symbols
        );
        assert_eq!(
            inspection.linux_hle_handled_imports,
            inspection.total_imports
        );
    }

    pub(super) fn build_custom_pe64(
        dlls: &[(&str, &[&str])],
        tls_callback_rva: Option<u32>,
    ) -> (Vec<u8>, BTreeMap<(String, String), u32>) {
        let mut img = vec![0u8; 0x8000];
        let e_lfanew: u32 = 0x80;
        write_u16(&mut img, 0x00, IMAGE_DOS_SIGNATURE);
        write_u32(&mut img, 0x3C, e_lfanew);

        let nt = e_lfanew as usize;
        write_u32(&mut img, nt, IMAGE_NT_SIGNATURE);
        write_u16(&mut img, nt + 4, IMAGE_FILE_MACHINE_AMD64);
        write_u16(&mut img, nt + 6, 7);
        write_u16(&mut img, nt + 20, 240);
        write_u16(&mut img, nt + 22, 0x0022);

        let opt = nt + 24;
        write_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
        write_u32(&mut img, opt + 4, 0x1000);
        write_u32(&mut img, opt + 16, 0x1000);
        write_u64(&mut img, opt + 24, TEST_BASE);
        write_u32(&mut img, opt + 32, 0x1000);
        write_u32(&mut img, opt + 36, 0x200);
        write_u32(&mut img, opt + 56, 0x8000);
        write_u32(&mut img, opt + 60, 0x400);
        write_u16(&mut img, opt + 68, 3);
        write_u16(
            &mut img,
            opt + 70,
            IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE | IMAGE_DLLCHARACTERISTICS_NX_COMPAT | 0x0020,
        );
        write_u32(&mut img, opt + 108, 16);

        let dd = opt + 112;
        write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8, 0x4000);
        write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8 + 4, 0x1000);
        write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8, 0x5000);
        write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8 + 4, 12);
        write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8, 0x7000);
        write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8 + 4, 12);
        write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_TLS * 8, 0x6000);
        write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_TLS * 8 + 4, 40);

        let sec_defs = [
            (".text", 0x1000u32, 0x1000u32, 0x6000_0020u32),
            (".rdata", 0x2000, 0x1000, 0x4000_0040),
            (".data", 0x3000, 0x1000, 0xC000_0040),
            (".idata", 0x4000, 0x1000, 0x4000_0040),
            (".pdata", 0x5000, 0x1000, 0x4000_0040),
            (".tls", 0x6000, 0x1000, 0xC000_0040),
            (".reloc", 0x7000, 0x1000, 0x4000_0040),
        ];
        for (idx, (name, rva, sz, chars)) in sec_defs.iter().enumerate() {
            let o = opt + 240 + idx * 40;
            img[o..o + name.len()].copy_from_slice(name.as_bytes());
            write_u32(&mut img, o + 8, *sz);
            write_u32(&mut img, o + 12, *rva);
            write_u32(&mut img, o + 16, *sz);
            write_u32(&mut img, o + 20, *rva);
            write_u32(&mut img, o + 36, *chars);
        }

        let mut oft_cur = 0x4100u32;
        let mut iat_cur = 0x4400u32;
        let mut str_cur = 0x4700u32;
        let mut slot_rvas = BTreeMap::new();
        assert!((dlls.len() + 1) * 20 <= 0x100);
        for (d_idx, (dll, syms)) in dlls.iter().enumerate() {
            let desc_off = 0x4000 + d_idx * 20;
            let dll_rva = str_cur;
            str_cur += write_cstr(&mut img, str_cur as usize, dll) as u32;
            write_u32(&mut img, desc_off, oft_cur);
            write_u32(&mut img, desc_off + 12, dll_rva);
            write_u32(&mut img, desc_off + 16, iat_cur);
            for &sym in *syms {
                if let Some(ord) = sym.strip_prefix('#').and_then(|s| s.parse::<u16>().ok()) {
                    let val = 0x8000_0000_0000_0000u64 | u64::from(ord);
                    write_u64(&mut img, oft_cur as usize, val);
                    write_u64(&mut img, iat_cur as usize, val);
                } else {
                    let hn_rva = str_cur;
                    write_u16(&mut img, hn_rva as usize, 0);
                    let written = write_cstr(&mut img, (hn_rva + 2) as usize, sym);
                    str_cur += ((2 + written + 1) & !1) as u32;
                    write_u64(&mut img, oft_cur as usize, u64::from(hn_rva));
                    write_u64(&mut img, iat_cur as usize, u64::from(hn_rva));
                }
                slot_rvas.insert(((*dll).to_owned(), sym.to_owned()), iat_cur);
                oft_cur += 8;
                iat_cur += 8;
            }
            write_u64(&mut img, oft_cur as usize, 0);
            write_u64(&mut img, iat_cur as usize, 0);
            oft_cur += 8;
            iat_cur += 8;
        }
        assert!(oft_cur <= 0x4400 && iat_cur <= 0x4700 && str_cur <= 0x5000);

        // Static TLS at 0x6000 (.data template at 0x3020, index at 0x3010)
        write_u64(&mut img, 0x3020, 0x1122_3344_5566_7788);
        write_u64(&mut img, 0x6000, TEST_BASE + 0x3020);
        write_u64(&mut img, 0x6008, TEST_BASE + 0x3028);
        write_u64(&mut img, 0x6010, TEST_BASE + 0x3010);
        if let Some(cb_rva) = tls_callback_rva {
            write_u64(&mut img, 0x3050, TEST_BASE + u64::from(cb_rva));
            write_u64(&mut img, 0x3058, 0);
            write_u64(&mut img, 0x6018, TEST_BASE + 0x3050);
        } else {
            write_u64(&mut img, 0x6018, 0);
        }
        write_u32(&mut img, 0x6020, 8);

        // .reloc block at 0x7000 patching 0x3040 (points to TEST_BASE + 0x2000)
        write_u64(&mut img, 0x3040, TEST_BASE + 0x2000);
        write_u32(&mut img, 0x7000, 0x3000);
        write_u32(&mut img, 0x7004, 12);
        write_u16(&mut img, 0x7008, (10u16 << 12) | 0x0040);
        write_u16(&mut img, 0x700A, 0);

        // Minimal .pdata + UNWIND_INFO
        img[0x2010] = 0x01;
        img[0x2011] = 0x04;
        img[0x2012] = 0x01;
        img[0x2013] = 0x00;
        img[0x2014] = 0x04;
        img[0x2015] = 0x82;
        write_u32(&mut img, 0x5000, 0x1000);
        write_u32(&mut img, 0x5004, 0x1400);
        write_u32(&mut img, 0x5008, 0x2010);

        (img, slot_rvas)
    }

    #[test]
    fn entry47_msvc_ucrt_vcruntime_slist_mutex_and_ws2_ordinals_catalog_covers_all_imports() {
        let (img, _slots) = build_custom_pe64(
            &[
                (
                    "KERNEL32.dll",
                    &[
                        "InitializeSListHead",
                        "InterlockedPushEntrySList",
                        "InterlockedPopEntrySList",
                        "InterlockedFlushSList",
                        "QueryDepthSList",
                        "lstrlenW",
                        "lstrlenA",
                        "CreateMutexA",
                        "CreateMutexW",
                        "OpenMutexA",
                        "OpenMutexW",
                        "ReleaseMutex",
                    ],
                ),
                (
                    "WS2_32.dll",
                    &[
                        "#1", "#2", "#3", "#4", "#5", "#6", "#7", "#8", "#9", "#10", "#11", "#12",
                        "#13", "#14", "#15", "#16", "#17", "#18", "#19", "#20", "#21", "#22",
                        "#23", "#51", "#52", "#57", "#111", "#112", "#115", "#116", "#151",
                    ],
                ),
                (
                    "VCRUNTIME140.dll",
                    &[
                        "__current_exception_context",
                        "__current_exception",
                        "__CxxFrameHandler",
                        "__CxxFrameHandler3",
                        "__CxxFrameHandler4",
                        "__intrinsic_setjmp",
                        "__intrinsic_setjmpex",
                        "__std_terminate",
                        "_CxxThrowException",
                        "_setjmp",
                        "longjmp",
                    ],
                ),
                (
                    "api-ms-win-crt-math-l1-1-0.dll",
                    &[
                        "tanhf", "log2", "log2f", "log10f", "fmod", "round", "fmodf", "roundf",
                        "trunc", "truncf", "tanh", "exp2", "exp2f", "cbrt", "cbrtf", "hypot",
                        "hypotf",
                    ],
                ),
                (
                    "api-ms-win-crt-runtime-l1-1-0.dll",
                    &["_register_thread_local_exe_atexit_callback"],
                ),
                (
                    "api-ms-win-crt-stdio-l1-1-0.dll",
                    &["_set_fmode", "_get_fmode"],
                ),
                ("api-ms-win-crt-locale-l1-1-0.dll", &["_configthreadlocale"]),
            ],
            None,
        );
        let inspection = inspect_external_pe64_bytes(&img, "entry47_msvc_probe.exe", false)
            .expect("inspect synthetic MSVC ordinal PE64");
        assert_eq!(inspection.unresolved_imports, 0);
        assert_eq!(
            inspection.linux_unresolved_imports, 0,
            "remaining Linux unresolved imports: {:?}",
            inspection.linux_unresolved_symbols
        );
        assert_eq!(
            inspection.hle_intercepted_imports + inspection.host_forwarded_imports,
            inspection.total_imports
        );
        assert!(inspection.hle_intercepted_imports >= 19);
        assert_eq!(
            inspection.linux_hle_handled_imports,
            inspection.total_imports
        );
        assert_eq!(inspection.per_dll.len(), 7);
    }

    #[test]
    fn inspects_d3dcompiler_47_46_43_imports_as_hle_handled_without_unresolved() {
        let (img, _slots) = build_custom_pe64(
            &[
                (
                    "d3dcompiler_47.dll",
                    &[
                        "D3DCompile",
                        "D3DCompile2",
                        "D3DCompileFromFile",
                        "D3DCreateBlob",
                        "D3DReflect",
                    ],
                ),
                ("d3dcompiler_46.dll", &["D3DCompile"]),
                ("d3dcompiler_43.dll", &["D3DCompile", "D3DCreateBlob"]),
            ],
            None,
        );
        let hle = inspect_external_pe64_bytes(&img, "d3dcompiler_probe.exe", false)
            .expect("inspect HLE d3dcompiler PE64");
        assert_eq!(hle.unresolved_imports, 0);
        assert_eq!(hle.linux_unresolved_imports, 0);
        assert_eq!(hle.hle_intercepted_imports, hle.total_imports);
        assert_eq!(hle.linux_hle_handled_imports, hle.total_imports);

        let passthrough = inspect_external_pe64_bytes(&img, "d3dcompiler_probe.exe", true)
            .expect("inspect passthrough d3dcompiler PE64");
        assert_eq!(passthrough.hle_intercepted_imports, 0);
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    mod linux_e2e_tests {
        use super::*;

        fn write_utf16_z(buf: &mut [u8], rva: usize, text: &str) {
            let mut cur = rva;
            for u in text.encode_utf16().chain(std::iter::once(0u16)) {
                write_u16(buf, cur, u);
                cur += 2;
            }
        }

        fn emit_prolog(asm: &mut X64Asm<'_>, stack_alloc: u32) {
            // push rbp; mov rbp, rsp; push rbx; push rsi; push rdi; sub rsp, imm32
            // (imm32 avoids the imm8 sign-extension trap when stack_alloc > 127).
            asm.emit(&[0x55, 0x48, 0x89, 0xE5, 0x53, 0x56, 0x57, 0x48, 0x81, 0xEC]);
            asm.emit(&stack_alloc.to_le_bytes());
        }

        fn emit_ret_code(asm: &mut X64Asm<'_>, stack_alloc: u32, code: u32) {
            asm.emit(&[0xB8]);
            asm.emit(&code.to_le_bytes());
            asm.emit(&[0x48, 0x81, 0xC4]);
            asm.emit(&stack_alloc.to_le_bytes());
            asm.emit(&[0x5F, 0x5E, 0x5B, 0x5D, 0xC3]);
        }

        fn emit_fail_blocks(asm: &mut X64Asm<'_>, stack_alloc: u32) {
            let jumps = std::mem::take(&mut asm.fail_jumps);
            for (imm_off, code) in jumps {
                let target_rva = asm.cur_rva();
                asm.patch_rel32(imm_off, target_rva);
                emit_ret_code(asm, stack_alloc, code);
            }
        }

        #[test]
        fn linux_x86_64_pe64_peb_tls_reloc_heap_and_exit_process_e2e() {
            let (mut img, slots) = build_custom_pe64(
                &[(
                    "KERNEL32.dll",
                    &[
                        "GetCurrentThreadId",
                        "GetProcessHeap",
                        "HeapAlloc",
                        "HeapReAlloc",
                        "HeapSize",
                        "HeapFree",
                        "ExitProcess",
                    ],
                )],
                Some(0x1400),
            );
            let iat = |sym: &str| slots[&("KERNEL32.dll".to_owned(), sym.to_owned())];

            // TLS callback at RVA 0x1400: if reason == 1 (edx == 1), write cookie to 0x3080
            {
                let mut tls_asm = X64Asm::new(&mut img, 0x1400, 0x1400);
                tls_asm.emit(&[0x83, 0xFA, 0x01, 0x75, 17]); // cmp edx, 1; jne +17
                tls_asm.emit(&[0x48, 0xB8]); // mov rax, 0xCAFE_BABE_1234_5678
                tls_asm.emit(&0xCAFE_BABE_1234_5678u64.to_le_bytes());
                tls_asm.emit_rip_disp32(&[0x48, 0x89, 0x05], 0x3080);
                tls_asm.emit(&[0xC3]);
            }

            // EntryPoint at RVA 0x1000
            let code_len = {
                let mut asm = X64Asm::new(&mut img, 0x1000, 0x1000);
                let frame = 0x48u32; // 4 pushes (32B) + 8B retaddr + 0x48 = 112B (aligned % 16 == 0)
                emit_prolog(&mut asm, frame);

                // 1. Verify .tls callback executed during attach (0x3080 == 0xCAFE_BABE_1234_5678)
                asm.emit_rip_disp32(&[0x48, 0x8B, 0x05], 0x3080);
                asm.emit(&[0x48, 0xBA]);
                asm.emit(&0xCAFE_BABE_1234_5678u64.to_le_bytes());
                asm.emit(&[0x48, 0x39, 0xD0]);
                asm.jcc_fail(0x85, 10);

                // 2. Verify ASLR .reloc rebase ([0x3040] == actual_base + 0x2000)
                asm.emit_rip_disp32(&[0x48, 0x8B, 0x05], 0x3040);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x2000);
                asm.emit(&[0x48, 0x39, 0xC8]);
                asm.jcc_fail(0x85, 11);

                // 3. Verify 64-bit PEB at gs:[0x60]: ImageBaseAddress & CommandLine
                asm.emit(&[0x65, 0x48, 0x8B, 0x04, 0x25, 0x60, 0x00, 0x00, 0x00]); // mov rax, gs:[0x60]
                asm.emit(&[0x48, 0x85, 0xC0]);
                asm.jcc_fail(0x84, 12);
                asm.emit(&[0x48, 0x8B, 0x48, 0x10]); // mov rcx, [rax+0x10] ImageBaseAddress
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x0000); // lea rdx, [rip -> actual_base]
                asm.emit(&[0x48, 0x39, 0xD1]);
                asm.jcc_fail(0x85, 13);
                asm.emit(&[0x48, 0x8B, 0x40, 0x20]); // mov rax, [rax+0x20] ProcessParameters
                asm.emit(&[0x48, 0x85, 0xC0]);
                asm.jcc_fail(0x84, 14);
                asm.emit(&[0x0F, 0xB7, 0x48, 0x70, 0x85, 0xC9]); // movzx ecx, [rax+0x70]; test ecx, ecx
                asm.jcc_fail(0x84, 15);
                asm.emit(&[0x48, 0x8B, 0x50, 0x78, 0x0F, 0xB7, 0x02, 0x85, 0xC0]); // first UTF-16 char != 0
                asm.jcc_fail(0x84, 15);

                // 4. Verify gs:[0x58] static TLS block
                asm.emit_rip_disp32(&[0x8B, 0x0D], 0x3010);
                asm.emit(&[0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00]);
                asm.emit(&[0x48, 0x8B, 0x0C, 0xC8, 0x48, 0x8B, 0x01]);
                asm.emit(&[0x48, 0xBA]);
                asm.emit(&0x1122_3344_5566_7788u64.to_le_bytes());
                asm.emit(&[0x48, 0x39, 0xD0]);
                asm.jcc_fail(0x85, 16);

                // 5. KERNEL32!GetCurrentThreadId != 0
                asm.emit_rip_disp32(&[0xFF, 0x15], iat("GetCurrentThreadId"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x84, 17);

                // 6. KERNEL32!GetProcessHeap / HeapAlloc / HeapSize / HeapReAlloc / HeapFree
                asm.emit_rip_disp32(&[0xFF, 0x15], iat("GetProcessHeap"));
                asm.emit(&[0x48, 0x89, 0xC3, 0x48, 0x85, 0xDB]); // mov rbx, rax; test rbx, rbx
                asm.jcc_fail(0x84, 18);

                // HeapAlloc(rbx, 8, 64)
                asm.emit(&[0x48, 0x89, 0xD9, 0xBA, 8, 0, 0, 0, 0x41, 0xB8, 64, 0, 0, 0]);
                asm.emit_rip_disp32(&[0xFF, 0x15], iat("HeapAlloc"));
                asm.emit(&[0x48, 0x89, 0xC6, 0x48, 0x85, 0xF6]); // mov rsi, rax; test rsi, rsi
                asm.jcc_fail(0x84, 19);
                asm.emit(&[0x48, 0x83, 0x3E, 0x00]); // cmp qword ptr [rsi], 0
                asm.jcc_fail(0x85, 20);

                // Write cookie + check HeapSize == 64
                asm.emit(&[0x48, 0xB8]);
                asm.emit(&0xDEAD_BEEF_CAFE_CAFEu64.to_le_bytes());
                asm.emit(&[0x48, 0x89, 0x06]); // mov [rsi], rax
                asm.emit(&[0x48, 0x89, 0xD9, 0x31, 0xD2, 0x49, 0x89, 0xF0]); // rcx=rbx, edx=0, r8=rsi
                asm.emit_rip_disp32(&[0xFF, 0x15], iat("HeapSize"));
                asm.emit(&[0x48, 0x83, 0xF8, 64]); // cmp rax, 64
                asm.jcc_fail(0x85, 21);

                // HeapReAlloc(rbx, 8, rsi, 128)
                asm.emit(&[
                    0x48, 0x89, 0xD9, 0xBA, 8, 0, 0, 0, 0x49, 0x89, 0xF0, 0x41, 0xB9, 128, 0, 0, 0,
                ]);
                asm.emit_rip_disp32(&[0xFF, 0x15], iat("HeapReAlloc"));
                asm.emit(&[0x48, 0x89, 0xC6, 0x48, 0x85, 0xF6]);
                asm.jcc_fail(0x84, 22);
                asm.emit(&[0x48, 0x8B, 0x06, 0x48, 0xBA]); // mov rax, [rsi]; mov rdx, imm64
                asm.emit(&0xDEAD_BEEF_CAFE_CAFEu64.to_le_bytes());
                asm.emit(&[0x48, 0x39, 0xD0]);
                asm.jcc_fail(0x85, 23);

                // HeapFree(rbx, 0, rsi)
                asm.emit(&[0x48, 0x89, 0xD9, 0x31, 0xD2, 0x49, 0x89, 0xF0]);
                asm.emit_rip_disp32(&[0xFF, 0x15], iat("HeapFree"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x84, 24);

                // 7. ExitProcess(42)
                asm.emit(&[0xB9, 42, 0, 0, 0]);
                asm.emit_rip_disp32(&[0xFF, 0x15], iat("ExitProcess"));
                emit_ret_code(&mut asm, frame, 99);
                emit_fail_blocks(&mut asm, frame);
                asm.cursor as u32
            };
            write_u32(&mut img, 0x5004, 0x1000 + code_len);

            let cfg = ExternalExecConfig {
                guest_args: vec!["--linux-e2e".to_owned()],
                live_gpu: false,
                host_dx_passthrough: false,
                ..ExternalExecConfig::default()
            };
            let rep = execute_external_pe64_bytes(&img, "linux_e2e.exe", "linux_e2e.exe", &cfg)
                .expect("Linux x86_64 PE64 E2E execution succeeds");
            assert!(rep.native_executed);
            assert_eq!(rep.guest_exit_code, 42);
            assert_eq!(rep.exit_intercepted_via, "ExitProcess");
            assert_ne!(rep.reloc_delta, 0);
            assert!(rep.relocs_applied >= 1);
            assert!(rep.tls_callbacks_executed >= 1);
            assert_eq!(rep.wx_violations, 0);
            assert_eq!(rep.rows_lost, 0);
            assert_eq!(
                crate::linux_abi::count_rwx_mappings_in_proc_maps(&[(rep.actual_base, 0x8000)]),
                Ok(0)
            );
        }

        #[test]
        fn linux_x86_64_pe64_threads_vmem_vfs_and_user32_window_e2e() {
            let io_path = std::env::temp_dir().join(format!(
                "anotherlayer_linux64_io_{}.bin",
                std::process::id()
            ));
            let _ = fs::remove_file(&io_path);
            let io_path_str = io_path.to_string_lossy().into_owned();

            let (mut img, slots) = build_custom_pe64(
                &[
                    (
                        "KERNEL32.dll",
                        &[
                            "GetCurrentThreadId",
                            "CreateEventW",
                            "SetEvent",
                            "WaitForSingleObject",
                            "CreateThread",
                            "GetExitCodeThread",
                            "CloseHandle",
                            "ExitThread",
                            "VirtualAlloc",
                            "VirtualProtect",
                            "VirtualFree",
                            "CreateFileW",
                            "WriteFile",
                            "GetFileSizeEx",
                            "SetFilePointerEx",
                            "ReadFile",
                        ],
                    ),
                    (
                        "USER32.dll",
                        &[
                            "RegisterClassExW",
                            "CreateWindowExW",
                            "ShowWindow",
                            "GetClientRect",
                            "PeekMessageW",
                            "DispatchMessageW",
                            "DefWindowProcW",
                        ],
                    ),
                ],
                None,
            );
            let kiat = |sym: &str| slots[&("KERNEL32.dll".to_owned(), sym.to_owned())];
            let uiat = |sym: &str| slots[&("USER32.dll".to_owned(), sym.to_owned())];

            // .rdata UTF-16 strings
            write_utf16_z(&mut img, 0x2200, "ALTestWindowClass");
            write_utf16_z(&mut img, 0x2260, "AL Linux Window");
            write_utf16_z(&mut img, 0x2300, &io_path_str);
            img[0x2500..0x2504].copy_from_slice(b"AL64");

            const WORKER_RVA: u32 = 0x1800;
            const WNDPROC_RVA: u32 = 0x1A00;

            // WndProc at RVA 0x1A00 -> tail jump to DefWindowProcW
            {
                let mut wp = X64Asm::new(&mut img, WNDPROC_RVA as usize, WNDPROC_RVA);
                wp.emit_rip_disp32(&[0xFF, 0x25], uiat("DefWindowProcW")); // jmp qword ptr [iat]
                assert!(wp.cur_rva() <= 0x2000, "WndProc overflowed .text");
            }

            // Worker thread proc at RVA 0x1800(param = rcx = h_event)
            {
                let mut wa = X64Asm::new(&mut img, WORKER_RVA as usize, WORKER_RVA);
                wa.emit(&[0x55, 0x48, 0x89, 0xE5, 0x53, 0x48, 0x83, 0xEC, 0x28]); // 2 pushes + 8B + 0x28 = 64 (aligned!)
                wa.emit(&[0x48, 0x89, 0xCB]); // mov rbx, rcx (h_event)

                // Check worker's gs:[0x58] static TLS initialized cleanly & mutate worker slot
                wa.emit_rip_disp32(&[0x8B, 0x0D], 0x3010);
                wa.emit(&[0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00]);
                wa.emit(&[0x48, 0x8B, 0x0C, 0xC8, 0x48, 0x8B, 0x01]);
                wa.emit(&[0x48, 0xBA]);
                wa.emit(&0x1122_3344_5566_7788u64.to_le_bytes());
                wa.emit(&[0x48, 0x39, 0xD0, 0x74, 11]); // je ok (skips 5 + 6 = 11 bytes)
                wa.emit(&[0xB9, 91, 0, 0, 0]);
                wa.emit_rip_disp32(&[0xFF, 0x15], kiat("ExitThread"));
                // ok: mutate worker's own TLS slot to 0x9999
                wa.emit(&[0x48, 0xC7, 0x01, 0x99, 0x99, 0x00, 0x00]);

                // Record worker TID into .data 0x3090
                wa.emit_rip_disp32(&[0xFF, 0x15], kiat("GetCurrentThreadId"));
                wa.emit_rip_disp32(&[0x89, 0x05], 0x3090);

                // Signal event + ExitThread(7)
                wa.emit(&[0x48, 0x89, 0xD9]); // mov rcx, rbx
                wa.emit_rip_disp32(&[0xFF, 0x15], kiat("SetEvent"));
                wa.emit(&[0xB9, 7, 0, 0, 0]);
                wa.emit_rip_disp32(&[0xFF, 0x15], kiat("ExitThread"));
                assert!(
                    wa.cur_rva() <= WNDPROC_RVA,
                    "worker proc overflowed into WndProc"
                );
            }

            // Main EntryPoint at RVA 0x1000
            let code_len = {
                let mut asm = X64Asm::new(&mut img, 0x1000, 0x1000);
                let frame = 0xC8u32; // 4 pushes + 8B + 200 = 240 (15*16)
                emit_prolog(&mut asm, frame);

                // Record main TID in [rsp+0xB4]
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("GetCurrentThreadId"));
                asm.emit(&[0x89, 0x84, 0x24, 0xB4, 0x00, 0x00, 0x00]); // mov [rsp+0xB4], eax

                // 1. VirtualAlloc(NULL, 4096, 0x3000, 4) -> VirtualProtect -> VirtualFree
                asm.emit(&[
                    0x31, 0xC9, 0xBA, 0x00, 0x10, 0x00, 0x00, 0x41, 0xB8, 0x00, 0x30, 0x00, 0x00,
                    0x41, 0xB9, 0x04, 0x00, 0x00, 0x00,
                ]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("VirtualAlloc"));
                asm.emit(&[0x48, 0x89, 0xC3, 0x48, 0x85, 0xDB]); // rbx = ptr
                asm.jcc_fail(0x84, 30);
                asm.emit(&[0x48, 0xC7, 0x03, 0x41, 0x4C, 0x36, 0x34]); // mov qword ptr [rbx], "46LA"
                asm.emit(&[
                    0x48, 0x89, 0xD9, 0xBA, 0x00, 0x10, 0x00, 0x00, 0x41, 0xB8, 0x02, 0x00, 0x00,
                    0x00,
                ]);
                asm.emit(&[0x4C, 0x8D, 0x8C, 0x24, 0xB0, 0x00, 0x00, 0x00]); // lea r9, [rsp+0xB0] old_prot
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("VirtualProtect"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x84, 31);
                asm.emit(&[0x83, 0xBC, 0x24, 0xB0, 0x00, 0x00, 0x00, 0x04]); // cmp dword ptr [rsp+0xB0], 4
                asm.jcc_fail(0x85, 32);
                asm.emit(&[
                    0x48, 0x89, 0xD9, 0x31, 0xD2, 0x41, 0xB8, 0x00, 0x80, 0x00, 0x00,
                ]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("VirtualFree"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x84, 33);

                // 2. CreateEventW(NULL, 1, 0, NULL) -> rsi = h_event
                asm.emit(&[
                    0x31, 0xC9, 0xBA, 1, 0, 0, 0, 0x45, 0x31, 0xC0, 0x45, 0x31, 0xC9,
                ]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("CreateEventW"));
                asm.emit(&[0x48, 0x89, 0xC6, 0x48, 0x85, 0xF6]);
                asm.jcc_fail(0x84, 34);

                // 3. CreateThread(NULL, 0, WORKER_RVA, rsi, 0, &worker_tid) -> rbx = h_thread
                asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]); // arg5 = 0
                asm.emit(&[0x48, 0x8D, 0x84, 0x24, 0xB8, 0x00, 0x00, 0x00]); // lea rax, [rsp+0xB8]
                asm.emit(&[0x48, 0x89, 0x44, 0x24, 0x28]); // arg6 = &tid
                asm.emit(&[0x31, 0xC9, 0x31, 0xD2]);
                asm.emit_rip_disp32(&[0x4C, 0x8D, 0x05], WORKER_RVA); // lea r8, [rip->worker]
                asm.emit(&[0x49, 0x89, 0xF1]); // mov r9, rsi (param = h_event)
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("CreateThread"));
                asm.emit(&[0x48, 0x89, 0xC3, 0x48, 0x85, 0xDB]);
                asm.jcc_fail(0x84, 35);

                // Wait for worker + verify event & exit code 7 & distinct TID & unmutated main TLS
                asm.emit(&[0x48, 0x89, 0xF1, 0xBA, 0x88, 0x13, 0x00, 0x00]); // WaitForSingleObject(h_event, 5000)
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("WaitForSingleObject"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x85, 36);

                asm.emit(&[0x48, 0x89, 0xD9, 0xBA, 0x88, 0x13, 0x00, 0x00]); // WaitForSingleObject(h_thread, 5000)
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("WaitForSingleObject"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x85, 37);

                asm.emit(&[
                    0x48, 0x89, 0xD9, 0x48, 0x8D, 0x94, 0x24, 0xB0, 0x00, 0x00, 0x00,
                ]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("GetExitCodeThread"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x84, 38);
                asm.emit(&[0x83, 0xBC, 0x24, 0xB0, 0x00, 0x00, 0x00, 0x07]);
                asm.jcc_fail(0x85, 39);

                // Verify worker TID != main TID & main static TLS still == 0x1122334455667788
                asm.emit_rip_disp32(&[0x8B, 0x05], 0x3090);
                asm.emit(&[0x3B, 0x84, 0x24, 0xB4, 0x00, 0x00, 0x00]);
                asm.jcc_fail(0x84, 40); // je fail (same TID!)
                asm.emit_rip_disp32(&[0x8B, 0x0D], 0x3010);
                asm.emit(&[0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00]);
                asm.emit(&[0x48, 0x8B, 0x0C, 0xC8, 0x48, 0x8B, 0x01]);
                asm.emit(&[0x48, 0xBA]);
                asm.emit(&0x1122_3344_5566_7788u64.to_le_bytes());
                asm.emit(&[0x48, 0x39, 0xD0]);
                asm.jcc_fail(0x85, 41);

                asm.emit(&[0x48, 0x89, 0xD9]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("CloseHandle"));
                asm.emit(&[0x48, 0x89, 0xF1]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("CloseHandle"));

                // 4. File I/O: CreateFileW -> WriteFile "AL64" -> GetFileSizeEx == 4 -> SetFilePointerEx(0) -> ReadFile == "AL64"
                asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 2, 0, 0, 0]); // CREATE_ALWAYS
                asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x28, 0x80u8, 0, 0, 0]); // FILE_ATTRIBUTE_NORMAL
                asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x30, 0, 0, 0, 0]);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x2300); // rcx = io_path_w
                asm.emit(&[0xBA, 0x00, 0x00, 0x00, 0xC0u8]); // rdx = GENERIC_READ | GENERIC_WRITE
                asm.emit(&[0x45, 0x31, 0xC0, 0x45, 0x31, 0xC9]); // share=0, sec=NULL
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("CreateFileW"));
                asm.emit(&[0x48, 0x89, 0xC3, 0x48, 0x83, 0xFB, 0xFFu8]); // cmp rbx, -1
                asm.jcc_fail(0x84, 42);

                asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]); // overlapped=NULL
                asm.emit(&[0x48, 0x89, 0xD9]); // rcx = h_file
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x2500); // rdx = "AL64"
                asm.emit(&[0x41, 0xB8, 4, 0, 0, 0]); // r8d = 4
                asm.emit(&[0x4C, 0x8D, 0x8C, 0x24, 0xB0, 0x00, 0x00, 0x00]); // r9 = &written
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("WriteFile"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x84, 43);

                asm.emit(&[
                    0x48, 0x89, 0xD9, 0x48, 0x8D, 0x94, 0x24, 0x60, 0x00, 0x00, 0x00,
                ]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("GetFileSizeEx"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x84, 44);
                asm.emit(&[0x48, 0x83, 0xBC, 0x24, 0x60, 0x00, 0x00, 0x00, 4]); // size == 4
                asm.jcc_fail(0x85, 45);

                asm.emit(&[
                    0x48, 0x89, 0xD9, 0x31, 0xD2, 0x45, 0x31, 0xC0, 0x45, 0x31, 0xC9,
                ]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("SetFilePointerEx"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x84, 46);

                asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]);
                asm.emit(&[
                    0x48, 0x89, 0xD9, 0x48, 0x8D, 0x94, 0x24, 0x68, 0x00, 0x00, 0x00,
                ]); // buf = [rsp+0x68]
                asm.emit(&[
                    0x41, 0xB8, 4, 0, 0, 0, 0x4C, 0x8D, 0x8C, 0x24, 0xB0, 0x00, 0x00, 0x00,
                ]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("ReadFile"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x84, 47);
                asm.emit(&[
                    0x81, 0xBC, 0x24, 0x68, 0x00, 0x00, 0x00, b'A', b'L', b'6', b'4',
                ]);
                asm.jcc_fail(0x85, 48);

                asm.emit(&[0x48, 0x89, 0xD9]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("CloseHandle"));

                // 5. USER32 WNDCLASSEXW ([rsp+0x60..0xB0]), CreateWindowExW (640x480), ShowWindow, GetClientRect, PeekMessageW
                for off in (0x60usize..0xB0).step_by(8) {
                    asm.emit(&[0x48, 0xC7, 0x84, 0x24]);
                    asm.emit(&(off as u32).to_le_bytes());
                    asm.emit(&0u32.to_le_bytes());
                }
                asm.emit(&[0xC7, 0x44, 0x24, 0x60, 80, 0, 0, 0]); // cbSize = 80
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x05], WNDPROC_RVA); // WndProc
                asm.emit(&[0x48, 0x89, 0x44, 0x24, 0x68]); // lpfnWndProc (+0x08)
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x05], 0x2200); // lpszClassName
                asm.emit(&[0x48, 0x89, 0x84, 0x24, 0xA0, 0x00, 0x00, 0x00]); // +0x40 -> +0xA0

                asm.emit(&[0x48, 0x8D, 0x4C, 0x24, 0x60]);
                asm.emit_rip_disp32(&[0xFF, 0x15], uiat("RegisterClassExW"));
                asm.emit(&[0x66, 0x85, 0xC0]);
                asm.jcc_fail(0x84, 49);

                // CreateWindowExW(0, class_w, title_w, 0x00CF0000, 0, 0, 640, 480, 0, 0, 0, 0)
                asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]); // x = 0
                asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x28, 0, 0, 0, 0]); // y = 0
                asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x30]);
                asm.emit(&640u32.to_le_bytes());
                asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x38]);
                asm.emit(&480u32.to_le_bytes());
                asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x40, 0, 0, 0, 0]); // hParent
                asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x48, 0, 0, 0, 0]); // hMenu
                asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x50, 0, 0, 0, 0]); // hInstance
                asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x58, 0, 0, 0, 0]); // lpParam
                asm.emit(&[0x31, 0xC9]); // exStyle = 0
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x2200); // class_w
                asm.emit_rip_disp32(&[0x4C, 0x8D, 0x05], 0x2260); // title_w
                asm.emit(&[0x41, 0xB9, 0x00, 0x00, 0xCF, 0x00]); // style = WS_OVERLAPPEDWINDOW
                asm.emit_rip_disp32(&[0xFF, 0x15], uiat("CreateWindowExW"));
                asm.emit(&[0x48, 0x89, 0xC3, 0x48, 0x85, 0xDB]); // rbx = hwnd
                asm.jcc_fail(0x84, 50);

                // ShowWindow(rbx, 5)
                asm.emit(&[0x48, 0x89, 0xD9, 0xBA, 5, 0, 0, 0]);
                asm.emit_rip_disp32(&[0xFF, 0x15], uiat("ShowWindow"));

                // GetClientRect(rbx, [rsp+0x60]) -> rect[2]==640 && rect[3]==480
                asm.emit(&[0x48, 0x89, 0xD9, 0x48, 0x8D, 0x54, 0x24, 0x60]);
                asm.emit_rip_disp32(&[0xFF, 0x15], uiat("GetClientRect"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x84, 51);
                asm.emit(&[0x81, 0x7C, 0x24, 0x68]);
                asm.emit(&640u32.to_le_bytes());
                asm.jcc_fail(0x85, 52);
                asm.emit(&[0x81, 0x7C, 0x24, 0x6C]);
                asm.emit(&480u32.to_le_bytes());
                asm.jcc_fail(0x85, 53);

                // PeekMessageW([rsp+0x60], rbx, 0, 0, 1); DispatchMessageW if non-zero
                asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 1, 0, 0, 0]);
                asm.emit(&[
                    0x48, 0x8D, 0x4C, 0x24, 0x60, 0x48, 0x89, 0xDA, 0x45, 0x31, 0xC0, 0x45, 0x31,
                    0xC9,
                ]);
                asm.emit_rip_disp32(&[0xFF, 0x15], uiat("PeekMessageW"));
                asm.emit(&[0x85, 0xC0, 0x74, 11]); // jz +11 (4 + 7 = 11 bytes)
                asm.emit(&[0x48, 0x8D, 0x4C, 0x24, 0x60]); // 5B? wait: 5 + 6 = 11 bytes!
                asm.emit_rip_disp32(&[0xFF, 0x15], uiat("DispatchMessageW"));

                // Return 77 cleanly via EntryReturn
                emit_ret_code(&mut asm, frame, 77);
                emit_fail_blocks(&mut asm, frame);
                assert!(
                    asm.cur_rva() <= WORKER_RVA,
                    "main entry code (0x{:x}) overflowed into worker (0x{:x})",
                    asm.cur_rva(),
                    WORKER_RVA
                );
                asm.cursor as u32
            };
            write_u32(&mut img, 0x5004, 0x1000 + code_len);

            let cfg = ExternalExecConfig {
                live_gpu: false,
                host_dx_passthrough: false,
                ..ExternalExecConfig::default()
            };
            let res = execute_external_pe64_bytes(&img, "linux_win.exe", "linux_win.exe", &cfg);
            let _ = fs::remove_file(&io_path);

            let rep = res.expect("Linux x86_64 threads/vmem/vfs/USER32 PE64 E2E succeeds");
            assert!(rep.native_executed);
            assert_eq!(rep.guest_exit_code, 77);
            assert_eq!(rep.exit_intercepted_via, "EntryReturn");
            assert_eq!(rep.wx_violations, 0);
            assert!(rep.hle_calls_recorded >= 10);
        }

        #[test]
        fn linux_x86_64_pe64_sync_iocp_diagnostics_and_layerbench_crt_e2e() {
            let (mut img, slots) = build_custom_pe64(
                &[
                    (
                        "KERNEL32.dll",
                        &[
                            "InitOnceExecuteOnce",
                            "InitOnceBeginInitialize",
                            "InitOnceComplete",
                            "InitializeSRWLock",
                            "AcquireSRWLockExclusive",
                            "TryAcquireSRWLockExclusive",
                            "ReleaseSRWLockExclusive",
                            "InitializeConditionVariable",
                            "SleepConditionVariableSRW",
                            "WakeAllConditionVariable",
                            "WaitOnAddress",
                            "WakeByAddressAll",
                            "CreateIoCompletionPort",
                            "PostQueuedCompletionStatus",
                            "GetQueuedCompletionStatusEx",
                            "QueryThreadCycleTime",
                            "GetSystemTimePreciseAsFileTime",
                            "IsDebuggerPresent",
                            "OutputDebugStringA",
                            "FormatMessageW",
                            "CloseHandle",
                            "ExitProcess",
                        ],
                    ),
                    ("ntdll.dll", &["RtlNtStatusToDosError"]),
                    ("msvcrt.dll", &["tanh"]),
                    ("USER32.dll", &["IsIconic"]),
                    ("ole32.dll", &["CoCreateInstance"]),
                ],
                None,
            );
            let iat = |dll: &str, sym: &str| slots[&(dll.to_owned(), sym.to_owned())];
            let kiat = |sym: &str| iat("KERNEL32.dll", sym);

            write_cstr(&mut img, 0x2300, "Entry45 Linux E2E");

            // InitOnce callback at RVA 0x1800: increments [0x3108] and stores *ctx = 0x1234_5678
            {
                let mut cb = X64Asm::new(&mut img, 0x1800, 0x1800);
                cb.emit_rip_disp32(&[0xFF, 0x05], 0x3108); // inc dword ptr [rip+0x3108]
                cb.emit(&[0x49, 0xC7, 0x00]); // mov qword ptr [r8], 0x12345678
                cb.emit(&0x1234_5678u32.to_le_bytes());
                cb.emit(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]); // mov eax, 1; ret
            }

            let code_len = {
                let mut asm = X64Asm::new(&mut img, 0x1000, 0x1000);
                let frame = 0x58u32;
                emit_prolog(&mut asm, frame);

                // 1. InitOnceExecuteOnce called twice; callback runs exactly once
                for pass in 0u32..2 {
                    asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x3100); // rcx = &once1
                    asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x1800); // rdx = cb
                    asm.emit(&[0x45, 0x31, 0xC0]); // r8 = NULL
                    asm.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], 0x3110); // r9 = &out_ctx1
                    asm.emit_rip_disp32(&[0xFF, 0x15], kiat("InitOnceExecuteOnce"));
                    asm.emit(&[0x85, 0xC0]);
                    asm.jcc_fail(0x84, 10 + pass);
                }
                asm.emit_rip_disp32(&[0x8B, 0x05], 0x3108);
                asm.emit(&[0x83, 0xF8, 0x01]);
                asm.jcc_fail(0x85, 12);
                asm.emit_rip_disp32(&[0x48, 0x8B, 0x05], 0x3110);
                asm.emit(&[0x3D]);
                asm.emit(&0x1234_5678u32.to_le_bytes());
                asm.jcc_fail(0x85, 13);

                // 2. InitOnceBeginInitialize + InitOnceComplete + INIT_ONCE_CHECK_ONLY
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x3118); // rcx = &once2
                asm.emit(&[0x31, 0xD2]); // flags = 0
                asm.emit_rip_disp32(&[0x4C, 0x8D, 0x05], 0x3120); // r8 = &pending
                asm.emit(&[0x45, 0x31, 0xC9]); // r9 = NULL
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("InitOnceBeginInitialize"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x84, 14);
                asm.emit_rip_disp32(&[0x8B, 0x05], 0x3120);
                asm.emit(&[0x83, 0xF8, 0x01]);
                asm.jcc_fail(0x85, 15);

                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x3118); // &once2
                asm.emit(&[0x31, 0xD2]); // flags = 0
                asm.emit(&[0x49, 0xC7, 0xC0]); // mov r8, 0x1234ABCD
                asm.emit(&0x1234_ABCDu32.to_le_bytes());
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("InitOnceComplete"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x84, 16);

                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x3118);
                asm.emit(&[0xBA, 0x01, 0x00, 0x00, 0x00]); // INIT_ONCE_CHECK_ONLY
                asm.emit_rip_disp32(&[0x4C, 0x8D, 0x05], 0x3120); // &pending
                asm.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], 0x3128); // &out_ctx2
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("InitOnceBeginInitialize"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x84, 17);
                asm.emit_rip_disp32(&[0x8B, 0x05], 0x3120);
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x85, 18); // pending must now be 0
                asm.emit_rip_disp32(&[0x48, 0x8B, 0x05], 0x3128);
                asm.emit(&[0x3D]);
                asm.emit(&0x1234_ABCDu32.to_le_bytes());
                asm.jcc_fail(0x85, 19);

                // 3. SRWLock + ConditionVariable
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x3130);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("InitializeSRWLock"));
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x3130);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("AcquireSRWLockExclusive"));
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x3130);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("TryAcquireSRWLockExclusive"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x85, 20);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x3138);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("InitializeConditionVariable"));
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x3138); // &cv
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x3130); // &srw
                asm.emit(&[0x41, 0xB8, 5, 0, 0, 0, 0x45, 0x31, 0xC9]); // 5ms timeout, flags = 0
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("SleepConditionVariableSRW"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x85, 21); // timed out -> FALSE (lock re-acquired)
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x3130);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("ReleaseSRWLockExclusive"));
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x3138);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("WakeAllConditionVariable"));

                // 4. WaitOnAddress + WakeByAddressAll (value differs -> immediate TRUE)
                asm.emit(&[0xB8]);
                asm.emit(&0x1234_5678u32.to_le_bytes());
                asm.emit_rip_disp32(&[0x89, 0x05], 0x3140);
                asm.emit(&[0xB8, 1, 0, 0, 0]);
                asm.emit_rip_disp32(&[0x89, 0x05], 0x3144);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x3140);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x3144);
                asm.emit(&[0x41, 0xB8, 4, 0, 0, 0, 0x41, 0xB9, 50, 0, 0, 0]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("WaitOnAddress"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x84, 22);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x3140);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("WakeByAddressAll"));

                // 5. IOCP: CreateIoCompletionPort -> PostQueuedCompletionStatus x2 -> GetQueuedCompletionStatusEx
                asm.emit(&[0x48, 0xC7, 0xC1, 0xFF, 0xFF, 0xFF, 0xFF]); // INVALID_HANDLE_VALUE
                asm.emit(&[0x31, 0xD2, 0x45, 0x31, 0xC0, 0x41, 0xB9, 2, 0, 0, 0]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("CreateIoCompletionPort"));
                asm.emit(&[0x48, 0x89, 0xC3, 0x48, 0x85, 0xDB]); // rbx = iocp handle
                asm.jcc_fail(0x84, 23);

                for pass in 0u32..2 {
                    asm.emit(&[0x48, 0x89, 0xD9]); // rcx = rbx
                    asm.emit(&[0xBA]);
                    asm.emit(&4096u32.to_le_bytes()); // bytes = 4096
                    asm.emit(&[0x41, 0xB8]);
                    asm.emit(&0x55AAu32.to_le_bytes()); // completion key = 0x55AA
                    asm.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], 0x3150); // lpOverlapped
                    asm.emit_rip_disp32(&[0xFF, 0x15], kiat("PostQueuedCompletionStatus"));
                    asm.emit(&[0x85, 0xC0]);
                    asm.jcc_fail(0x84, 24 + pass);
                }

                asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 100, 0, 0, 0]); // timeout_ms = 100
                asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x28, 0, 0, 0, 0]); // alertable = 0
                asm.emit(&[0x48, 0x89, 0xD9]);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x3180); // entries
                asm.emit(&[0x41, 0xB8, 4, 0, 0, 0]); // count = 4
                asm.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], 0x31C0); // &removed
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("GetQueuedCompletionStatusEx"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x84, 26);
                asm.emit_rip_disp32(&[0x8B, 0x05], 0x31C0);
                asm.emit(&[0x83, 0xF8, 0x02]);
                asm.jcc_fail(0x85, 27);
                asm.emit_rip_disp32(&[0x48, 0x8B, 0x05], 0x3180); // entry[0].lpCompletionKey
                asm.emit(&[0x3D]);
                asm.emit(&0x55AAu32.to_le_bytes());
                asm.jcc_fail(0x85, 28);
                asm.emit_rip_disp32(&[0x8B, 0x05], 0x3198); // entry[0].dwNumberOfBytesTransferred
                asm.emit(&[0x3D]);
                asm.emit(&4096u32.to_le_bytes());
                asm.jcc_fail(0x85, 29);

                asm.emit(&[0x48, 0x89, 0xD9]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("CloseHandle"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x84, 30);

                // 6. Diagnostics / NTDLL / CRT / USER32 / OLE32
                asm.emit(&[0x48, 0xC7, 0xC1, 0xFE, 0xFF, 0xFF, 0xFF]); // GetCurrentThread() = -2
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x31C8);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("QueryThreadCycleTime"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x84, 31);
                asm.emit_rip_disp32(&[0x48, 0x8B, 0x05], 0x31C8);
                asm.emit(&[0x48, 0x85, 0xC0]);
                asm.jcc_fail(0x84, 32);

                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x31D0);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("GetSystemTimePreciseAsFileTime"));
                asm.emit_rip_disp32(&[0x48, 0x8B, 0x05], 0x31D0);
                asm.emit(&[0x48, 0x85, 0xC0]);
                asm.jcc_fail(0x84, 33);

                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("IsDebuggerPresent"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x85, 34);

                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x2300);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("OutputDebugStringA"));

                // FormatMessageW(FORMAT_MESSAGE_FROM_SYSTEM=0x1000, NULL, 2, 0, &buf, 128, NULL)
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x05], 0x31E0);
                asm.emit(&[0x48, 0x89, 0x44, 0x24, 0x20]); // arg5 = &buf
                asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x28, 128, 0, 0, 0]); // arg6 = 128
                asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x30, 0, 0, 0, 0]); // arg7 = NULL
                asm.emit(&[0xB9]);
                asm.emit(&0x1000u32.to_le_bytes()); // dwFlags
                asm.emit(&[0x31, 0xD2, 0x41, 0xB8, 2, 0, 0, 0, 0x45, 0x31, 0xC9]); // NULL, msg=2, lang=0
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("FormatMessageW"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x84, 35);

                // RtlNtStatusToDosError(STATUS_OBJECT_NAME_NOT_FOUND = 0xC0000034) == 2
                asm.emit(&[0xB9]);
                asm.emit(&0xC000_0034u32.to_le_bytes());
                asm.emit_rip_disp32(&[0xFF, 0x15], iat("ntdll.dll", "RtlNtStatusToDosError"));
                asm.emit(&[0x83, 0xF8, 0x02]);
                asm.jcc_fail(0x85, 36);

                // msvcrt!tanh(0.0) == 0.0
                asm.emit(&[0x66, 0x0F, 0x57, 0xC0]); // xorpd xmm0, xmm0
                asm.emit_rip_disp32(&[0xFF, 0x15], iat("msvcrt.dll", "tanh"));
                asm.emit(&[0xF2, 0x0F, 0x2C, 0xC0, 0x85, 0xC0]); // cvttsd2si eax, xmm0; test eax, eax
                asm.jcc_fail(0x85, 37);

                // user32!IsIconic(NULL) == 0
                asm.emit(&[0x31, 0xC9]);
                asm.emit_rip_disp32(&[0xFF, 0x15], iat("USER32.dll", "IsIconic"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x85, 38);

                // ole32!CoCreateInstance -> REGDB_E_CLASSNOTREG (0x80040154)
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x05], 0x3128);
                asm.emit(&[0x48, 0x89, 0x44, 0x24, 0x20]); // &out
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x32E0);
                asm.emit(&[0x31, 0xD2, 0x41, 0xB8, 1, 0, 0, 0]);
                asm.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], 0x32F0);
                asm.emit_rip_disp32(&[0xFF, 0x15], iat("ole32.dll", "CoCreateInstance"));
                asm.emit(&[0x3D]);
                asm.emit(&0x8004_0154u32.to_le_bytes());
                asm.jcc_fail(0x85, 39);

                // ExitProcess(88)
                asm.emit(&[0xB9, 88, 0, 0, 0]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("ExitProcess"));
                emit_ret_code(&mut asm, frame, 0);
                emit_fail_blocks(&mut asm, frame);
                asm.cursor as u32
            };
            assert!(code_len < 0xE00);

            write_u32(&mut img, 0x5004, 0x1000 + code_len);

            let cfg = ExternalExecConfig {
                live_gpu: false,
                host_dx_passthrough: false,
                ..ExternalExecConfig::default()
            };
            let res = execute_external_pe64_bytes(
                &img,
                "sync_iocp_e2e.exe",
                r"C:\Test\sync_iocp_e2e.exe",
                &cfg,
            );
            let rep = res.expect("Linux x86_64 sync/IOCP/diagnostics/CRT PE64 E2E succeeds");
            assert!(rep.native_executed);
            assert_eq!(rep.guest_exit_code, 88);
            assert_eq!(rep.exit_intercepted_via, "ExitProcess");
            assert_eq!(rep.wx_violations, 0);
            assert_eq!(rep.inspection.linux_unresolved_imports, 0);
            assert!(rep.hle_calls_recorded >= 25);
        }

        #[test]
        fn linux_x86_64_pe64_entry47_msvc_slist_mutex_ws2_ordinals_ucrt_vcrt_e2e() {
            let (mut img, slots) = build_custom_pe64(
                &[
                    (
                        "KERNEL32.dll",
                        &[
                            "InitializeSListHead",
                            "InterlockedPushEntrySList",
                            "InterlockedPopEntrySList",
                            "InterlockedFlushSList",
                            "QueryDepthSList",
                            "lstrlenW",
                            "CreateMutexA",
                            "OpenMutexA",
                            "WaitForSingleObject",
                            "ReleaseMutex",
                            "CloseHandle",
                            "ExitProcess",
                        ],
                    ),
                    (
                        "WS2_32.dll",
                        &[
                            "#1", "#2", "#3", "#4", "#6", "#8", "#9", "#10", "#13", "#16", "#17",
                            "#18", "#19", "#20", "#23", "#111", "#115", "#116",
                        ],
                    ),
                    (
                        "VCRUNTIME140.dll",
                        &[
                            "__current_exception",
                            "__current_exception_context",
                            "__CxxFrameHandler3",
                        ],
                    ),
                    (
                        "api-ms-win-crt-math-l1-1-0.dll",
                        &[
                            "tanhf", "log2", "log10f", "fmod", "round", "fmodf", "roundf",
                        ],
                    ),
                    (
                        "api-ms-win-crt-runtime-l1-1-0.dll",
                        &["_register_thread_local_exe_atexit_callback"],
                    ),
                    ("api-ms-win-crt-stdio-l1-1-0.dll", &["_set_fmode"]),
                    ("api-ms-win-crt-locale-l1-1-0.dll", &["_configthreadlocale"]),
                ],
                None,
            );
            let iat = |dll: &str, sym: &str| slots[&(dll.to_owned(), sym.to_owned())];
            let kiat = |sym: &str| iat("KERNEL32.dll", sym);
            let wiat = |ord: &str| iat("WS2_32.dll", ord);

            // Read-only test strings and IEEE-754 float constants in .rdata (0x2400..0x2490)
            write_cstr(&mut img, 0x2400, "Global\\Entry47E2EMutex");
            write_utf16_z(&mut img, 0x2420, "Hi!");
            img[0x2440..0x2444].copy_from_slice(&0.0_f32.to_le_bytes());
            img[0x2444..0x2448].copy_from_slice(&100.0_f32.to_le_bytes());
            img[0x2448..0x244C].copy_from_slice(&11.0_f32.to_le_bytes());
            img[0x244C..0x2450].copy_from_slice(&4.0_f32.to_le_bytes());
            img[0x2450..0x2454].copy_from_slice(&2.6_f32.to_le_bytes());
            img[0x2458..0x2460].copy_from_slice(&8.0_f64.to_le_bytes());
            img[0x2460..0x2468].copy_from_slice(&11.0_f64.to_le_bytes());
            img[0x2468..0x2470].copy_from_slice(&4.0_f64.to_le_bytes());
            img[0x2470..0x2478].copy_from_slice(&2.6_f64.to_le_bytes());

            // Preload UDP/TCP payload "PING" at 0x3680
            write_u32(&mut img, 0x3680, 0x474E_4950);

            // Thread-local atexit callback stub at 0x1E00: xor eax, eax; ret
            {
                let mut cb = X64Asm::new(&mut img, 0x1E00, 0x1E00);
                cb.emit(&[0x31, 0xC0, 0xC3]);
            }

            let code_len = {
                let mut asm = X64Asm::new(&mut img, 0x1000, 0x1000);
                let frame = 0x68u32;
                emit_prolog(&mut asm, frame);

                // 1. lstrlenW("Hi!") == 3
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x2420);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("lstrlenW"));
                asm.emit(&[0x83, 0xF8, 0x03]);
                asm.jcc_fail(0x85, 10);

                // 2. SList push 2, depth=2, pop, flush, depth=0
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x3100);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("InitializeSListHead"));

                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x3100);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x3120);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("InterlockedPushEntrySList"));
                asm.emit(&[0x48, 0x85, 0xC0]);
                asm.jcc_fail(0x85, 11);

                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x3100);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x3130);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("InterlockedPushEntrySList"));
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x3120);
                asm.emit(&[0x48, 0x39, 0xC8]); // cmp rax, rcx
                asm.jcc_fail(0x85, 12);

                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x3100);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("QueryDepthSList"));
                asm.emit(&[0x66, 0x83, 0xF8, 0x02]);
                asm.jcc_fail(0x85, 13);

                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x3100);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("InterlockedPopEntrySList"));
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x3130);
                asm.emit(&[0x48, 0x39, 0xC8]);
                asm.jcc_fail(0x85, 14);

                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x3100);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("InterlockedFlushSList"));
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x3120);
                asm.emit(&[0x48, 0x39, 0xC8]);
                asm.jcc_fail(0x85, 15);

                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x3100);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("QueryDepthSList"));
                asm.emit(&[0x66, 0x85, 0xC0]);
                asm.jcc_fail(0x85, 16);

                // 3. CreateMutexA + OpenMutexA + reentrant WaitForSingleObject + ReleaseMutex + CloseHandle
                asm.emit(&[0x31, 0xC9, 0x31, 0xD2]);
                asm.emit_rip_disp32(&[0x4C, 0x8D, 0x05], 0x2400);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("CreateMutexA"));
                asm.emit(&[0x48, 0x85, 0xC0]);
                asm.jcc_fail(0x84, 17);
                asm.emit(&[0x48, 0x89, 0xC3]); // rbx = hMutex

                asm.emit(&[0xB9, 0x01, 0x00, 0x1F, 0x00, 0x31, 0xD2]); // SYNCHRONIZE | MUTEX_ALL_ACCESS
                asm.emit_rip_disp32(&[0x4C, 0x8D, 0x05], 0x2400);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("OpenMutexA"));
                asm.emit(&[0x48, 0x85, 0xC0]);
                asm.jcc_fail(0x84, 18);
                asm.emit(&[0x48, 0x89, 0xC6]); // rsi = hOpened

                for step in 0..2u32 {
                    asm.emit(&[0x48, 0x89, 0xD9, 0xBA, 100, 0, 0, 0]);
                    asm.emit_rip_disp32(&[0xFF, 0x15], kiat("WaitForSingleObject"));
                    asm.emit(&[0x85, 0xC0]);
                    asm.jcc_fail(0x85, 19 + step);
                }
                for step in 0..2u32 {
                    asm.emit(&[0x48, 0x89, 0xD9]);
                    asm.emit_rip_disp32(&[0xFF, 0x15], kiat("ReleaseMutex"));
                    asm.emit(&[0x85, 0xC0]);
                    asm.jcc_fail(0x84, 21 + step);
                }
                asm.emit(&[0x48, 0x89, 0xF1]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("CloseHandle"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x84, 23);
                asm.emit(&[0x48, 0x89, 0xD9]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("CloseHandle"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x84, 24);

                // 4. VCRUNTIME140 + UCRT runtime/stdio/locale/math
                asm.emit_rip_disp32(
                    &[0xFF, 0x15],
                    iat("VCRUNTIME140.dll", "__current_exception"),
                );
                asm.emit(&[0x48, 0x85, 0xC0]);
                asm.jcc_fail(0x84, 25);
                asm.emit_rip_disp32(
                    &[0xFF, 0x15],
                    iat("VCRUNTIME140.dll", "__current_exception_context"),
                );
                asm.emit(&[0x48, 0x85, 0xC0]);
                asm.jcc_fail(0x84, 26);
                asm.emit(&[0x31, 0xC9, 0x31, 0xD2, 0x45, 0x31, 0xC0, 0x45, 0x31, 0xC9]);
                asm.emit_rip_disp32(&[0xFF, 0x15], iat("VCRUNTIME140.dll", "__CxxFrameHandler3"));
                asm.emit(&[0x83, 0xF8, 0x01]);
                asm.jcc_fail(0x85, 27);

                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x1E00);
                asm.emit_rip_disp32(
                    &[0xFF, 0x15],
                    iat(
                        "api-ms-win-crt-runtime-l1-1-0.dll",
                        "_register_thread_local_exe_atexit_callback",
                    ),
                );
                asm.emit(&[0xB9, 0x00, 0x80, 0x00, 0x00]); // _O_BINARY
                asm.emit_rip_disp32(
                    &[0xFF, 0x15],
                    iat("api-ms-win-crt-stdio-l1-1-0.dll", "_set_fmode"),
                );
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x85, 28);
                asm.emit(&[0xB9, 0x01, 0x00, 0x00, 0x00]);
                asm.emit_rip_disp32(
                    &[0xFF, 0x15],
                    iat("api-ms-win-crt-locale-l1-1-0.dll", "_configthreadlocale"),
                );
                asm.emit(&[0x83, 0xF8, 0x02]);
                asm.jcc_fail(0x85, 29);

                // UCRT float/double ABI calls: exact outputs verified via xmm0
                asm.emit_rip_disp32(&[0xF3, 0x0F, 0x10, 0x05], 0x2440); // tanhf(0.0f32) == 0.0f32
                asm.emit_rip_disp32(
                    &[0xFF, 0x15],
                    iat("api-ms-win-crt-math-l1-1-0.dll", "tanhf"),
                );
                asm.emit(&[0x66, 0x0F, 0x7E, 0xC0, 0x85, 0xC0]); // movd eax, xmm0; test eax, eax
                asm.jcc_fail(0x85, 30);

                asm.emit_rip_disp32(&[0xF2, 0x0F, 0x10, 0x05], 0x2458); // log2(8.0) == 3.0
                asm.emit_rip_disp32(&[0xFF, 0x15], iat("api-ms-win-crt-math-l1-1-0.dll", "log2"));
                asm.emit(&[0xF2, 0x0F, 0x2C, 0xC0, 0x83, 0xF8, 0x03]);
                asm.jcc_fail(0x85, 31);

                asm.emit_rip_disp32(&[0xF3, 0x0F, 0x10, 0x05], 0x2444); // log10f(100.0) == 2.0
                asm.emit_rip_disp32(
                    &[0xFF, 0x15],
                    iat("api-ms-win-crt-math-l1-1-0.dll", "log10f"),
                );
                asm.emit(&[0xF3, 0x0F, 0x2C, 0xC0, 0x83, 0xF8, 0x02]);
                asm.jcc_fail(0x85, 32);

                asm.emit_rip_disp32(&[0xF2, 0x0F, 0x10, 0x05], 0x2460); // fmod(11.0, 4.0) == 3.0
                asm.emit_rip_disp32(&[0xF2, 0x0F, 0x10, 0x0D], 0x2468);
                asm.emit_rip_disp32(&[0xFF, 0x15], iat("api-ms-win-crt-math-l1-1-0.dll", "fmod"));
                asm.emit(&[0xF2, 0x0F, 0x2C, 0xC0, 0x83, 0xF8, 0x03]);
                asm.jcc_fail(0x85, 33);

                asm.emit_rip_disp32(&[0xF2, 0x0F, 0x10, 0x05], 0x2470); // round(2.6) == 3.0
                asm.emit_rip_disp32(
                    &[0xFF, 0x15],
                    iat("api-ms-win-crt-math-l1-1-0.dll", "round"),
                );
                asm.emit(&[0xF2, 0x0F, 0x2C, 0xC0, 0x83, 0xF8, 0x03]);
                asm.jcc_fail(0x85, 34);

                asm.emit_rip_disp32(&[0xF3, 0x0F, 0x10, 0x05], 0x2448); // fmodf(11.0, 4.0) == 3.0
                asm.emit_rip_disp32(&[0xF3, 0x0F, 0x10, 0x0D], 0x244C);
                asm.emit_rip_disp32(
                    &[0xFF, 0x15],
                    iat("api-ms-win-crt-math-l1-1-0.dll", "fmodf"),
                );
                asm.emit(&[0xF3, 0x0F, 0x2C, 0xC0, 0x83, 0xF8, 0x03]);
                asm.jcc_fail(0x85, 35);

                asm.emit_rip_disp32(&[0xF3, 0x0F, 0x10, 0x05], 0x2450); // roundf(2.6) == 3.0
                asm.emit_rip_disp32(
                    &[0xFF, 0x15],
                    iat("api-ms-win-crt-math-l1-1-0.dll", "roundf"),
                );
                asm.emit(&[0xF3, 0x0F, 0x2C, 0xC0, 0x83, 0xF8, 0x03]);
                asm.jcc_fail(0x85, 36);

                // 5. WS2_32 ordinal imports: WSAStartup(#115), socket(#23), htonl(#8), htons(#9),
                // bind(#2), listen(#13), getsockname(#6), connect(#4), select(#18), accept(#1),
                // ioctlsocket(#10), send(#19), recv(#16), sendto(#20), recvfrom(#17),
                // WSAGetLastError(#111), closesocket(#3), WSACleanup(#116)
                asm.emit(&[0xB9, 0x02, 0x02, 0x00, 0x00]);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x3200);
                asm.emit_rip_disp32(&[0xFF, 0x15], wiat("#115")); // WSAStartup
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x85, 40);

                asm.emit_rip_disp32(&[0xFF, 0x15], wiat("#111")); // WSAGetLastError() == 0
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x85, 41);

                // sockaddr_in 127.0.0.1:0 at 0x3400
                asm.emit(&[0xB9]);
                asm.emit(&0x7F00_0001u32.to_le_bytes());
                asm.emit_rip_disp32(&[0xFF, 0x15], wiat("#8")); // htonl
                asm.emit_rip_disp32(&[0x89, 0x05], 0x3404);
                asm.emit(&[0x31, 0xC9]);
                asm.emit_rip_disp32(&[0xFF, 0x15], wiat("#9")); // htons(0)
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x3400);
                asm.emit(&[0x66, 0xC7, 0x02, 0x02, 0x00, 0x66, 0x89, 0x42, 0x02]);

                // TCP listener in rbx
                asm.emit(&[0xB9, 2, 0, 0, 0, 0xBA, 1, 0, 0, 0, 0x41, 0xB8, 6, 0, 0, 0]);
                asm.emit_rip_disp32(&[0xFF, 0x15], wiat("#23")); // socket
                asm.emit(&[0x48, 0x83, 0xF8, 0xFF]);
                asm.jcc_fail(0x84, 42);
                asm.emit(&[0x48, 0x89, 0xC3]); // rbx = listen_sock

                asm.emit(&[0x48, 0x89, 0xD9]);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x3400);
                asm.emit(&[0x41, 0xB8, 16, 0, 0, 0]);
                asm.emit_rip_disp32(&[0xFF, 0x15], wiat("#2")); // bind
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x85, 43);

                asm.emit(&[0x48, 0x89, 0xD9, 0xBA, 4, 0, 0, 0]);
                asm.emit_rip_disp32(&[0xFF, 0x15], wiat("#13")); // listen
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x85, 44);

                asm.emit_rip_disp32(&[0x4C, 0x8D, 0x05], 0x3410);
                asm.emit(&[0x41, 0xC7, 0x00, 16, 0, 0, 0, 0x48, 0x89, 0xD9]);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x3420);
                asm.emit_rip_disp32(&[0xFF, 0x15], wiat("#6")); // getsockname
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x85, 45);

                // TCP client in rsi
                asm.emit(&[0xB9, 2, 0, 0, 0, 0xBA, 1, 0, 0, 0, 0x41, 0xB8, 6, 0, 0, 0]);
                asm.emit_rip_disp32(&[0xFF, 0x15], wiat("#23")); // socket
                asm.emit(&[0x48, 0x83, 0xF8, 0xFF]);
                asm.jcc_fail(0x84, 46);
                asm.emit(&[0x48, 0x89, 0xC6]); // rsi = client_sock

                asm.emit(&[0x48, 0x89, 0xF1]);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x3420);
                asm.emit(&[0x41, 0xB8, 16, 0, 0, 0]);
                asm.emit_rip_disp32(&[0xFF, 0x15], wiat("#4")); // connect
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x85, 47);

                // select readfds = {listen_sock}
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x3450);
                asm.emit(&[0xC7, 0x02, 1, 0, 0, 0, 0x48, 0x89, 0x5A, 0x08]);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x05], 0x3660);
                asm.emit(&[0xC7, 0x00, 1, 0, 0, 0, 0xC7, 0x40, 0x04, 0, 0, 0, 0]);
                asm.emit(&[0x48, 0x89, 0x44, 0x24, 0x20]); // arg5 = &tv
                asm.emit(&[0x31, 0xC9, 0x45, 0x31, 0xC0, 0x45, 0x31, 0xC9]);
                asm.emit_rip_disp32(&[0xFF, 0x15], wiat("#18")); // select
                asm.emit(&[0x83, 0xF8, 0x01]);
                asm.jcc_fail(0x85, 48);

                asm.emit(&[0x48, 0x89, 0xD9, 0x31, 0xD2, 0x45, 0x31, 0xC0]);
                asm.emit_rip_disp32(&[0xFF, 0x15], wiat("#1")); // accept
                asm.emit(&[0x48, 0x83, 0xF8, 0xFF]);
                asm.jcc_fail(0x84, 49);
                asm.emit(&[0x48, 0x89, 0xC7]); // rdi = accepted_sock

                asm.emit(&[0x48, 0x89, 0xF1]);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x3680);
                asm.emit(&[0x41, 0xB8, 4, 0, 0, 0, 0x45, 0x31, 0xC9]);
                asm.emit_rip_disp32(&[0xFF, 0x15], wiat("#19")); // send
                asm.emit(&[0x83, 0xF8, 0x04]);
                asm.jcc_fail(0x85, 50);

                asm.emit_rip_disp32(&[0x4C, 0x8D, 0x05], 0x3440);
                asm.emit(&[0x41, 0xC7, 0x00, 1, 0, 0, 0, 0x48, 0x89, 0xF9, 0xBA]);
                asm.emit(&0x8004_667Eu32.to_le_bytes()); // FIONBIO
                asm.emit_rip_disp32(&[0xFF, 0x15], wiat("#10")); // ioctlsocket
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x85, 51);

                asm.emit(&[0x48, 0x89, 0xF9]);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x3690);
                asm.emit(&[0x41, 0xB8, 4, 0, 0, 0, 0x45, 0x31, 0xC9]);
                asm.emit_rip_disp32(&[0xFF, 0x15], wiat("#16")); // recv
                asm.emit(&[0x83, 0xF8, 0x04]);
                asm.jcc_fail(0x85, 52);
                asm.emit_rip_disp32(&[0x8B, 0x05], 0x3690);
                asm.emit(&[0x3D]);
                asm.emit(&0x474E_4950u32.to_le_bytes());
                asm.jcc_fail(0x85, 53);

                for (step, reg_mov) in [
                    (54u32, [0x48u8, 0x89, 0xF9]), // rcx = rdi
                    (55, [0x48, 0x89, 0xF1]),      // rcx = rsi
                    (56, [0x48, 0x89, 0xD9]),      // rcx = rbx
                ] {
                    asm.emit(&reg_mov);
                    asm.emit_rip_disp32(&[0xFF, 0x15], wiat("#3")); // closesocket
                    asm.emit(&[0x85, 0xC0]);
                    asm.jcc_fail(0x85, step);
                }

                // UDP loopback via #23 socket, #2 bind, #6 getsockname, #20 sendto, #17 recvfrom, #3 close
                asm.emit(&[0xB9, 2, 0, 0, 0, 0xBA, 2, 0, 0, 0, 0x41, 0xB8, 17, 0, 0, 0]);
                asm.emit_rip_disp32(&[0xFF, 0x15], wiat("#23"));
                asm.emit(&[0x48, 0x83, 0xF8, 0xFF]);
                asm.jcc_fail(0x84, 57);
                asm.emit(&[0x48, 0x89, 0xC3]);

                asm.emit(&[0x48, 0x89, 0xD9]);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x3400);
                asm.emit(&[0x41, 0xB8, 16, 0, 0, 0]);
                asm.emit_rip_disp32(&[0xFF, 0x15], wiat("#2"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x85, 58);

                asm.emit_rip_disp32(&[0x4C, 0x8D, 0x05], 0x3410);
                asm.emit(&[0x41, 0xC7, 0x00, 16, 0, 0, 0, 0x48, 0x89, 0xD9]);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x3420);
                asm.emit_rip_disp32(&[0xFF, 0x15], wiat("#6"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x85, 59);

                asm.emit_rip_disp32(&[0x48, 0x8D, 0x05], 0x3420);
                asm.emit(&[0x48, 0x89, 0x44, 0x24, 0x20]); // arg5 = &bound_sa
                asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x28, 16, 0, 0, 0]); // arg6 = 16
                asm.emit(&[0x48, 0x89, 0xD9]);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x3680);
                asm.emit(&[0x41, 0xB8, 4, 0, 0, 0, 0x45, 0x31, 0xC9]);
                asm.emit_rip_disp32(&[0xFF, 0x15], wiat("#20")); // sendto
                asm.emit(&[0x83, 0xF8, 0x04]);
                asm.jcc_fail(0x85, 60);

                asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]); // arg5 = NULL
                asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x28, 0, 0, 0, 0]); // arg6 = NULL
                asm.emit(&[0x48, 0x89, 0xD9]);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x3698);
                asm.emit(&[0x41, 0xB8, 4, 0, 0, 0, 0x45, 0x31, 0xC9]);
                asm.emit_rip_disp32(&[0xFF, 0x15], wiat("#17")); // recvfrom
                asm.emit(&[0x83, 0xF8, 0x04]);
                asm.jcc_fail(0x85, 61);
                asm.emit_rip_disp32(&[0x8B, 0x05], 0x3698);
                asm.emit(&[0x3D]);
                asm.emit(&0x474E_4950u32.to_le_bytes());
                asm.jcc_fail(0x85, 62);

                asm.emit(&[0x48, 0x89, 0xD9]);
                asm.emit_rip_disp32(&[0xFF, 0x15], wiat("#3")); // closesocket
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x85, 63);

                asm.emit_rip_disp32(&[0xFF, 0x15], wiat("#116")); // WSACleanup
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x85, 64);

                // ExitProcess(77)
                asm.emit(&[0xB9, 77, 0, 0, 0]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("ExitProcess"));
                emit_ret_code(&mut asm, frame, 0);
                emit_fail_blocks(&mut asm, frame);
                asm.cursor as u32
            };
            assert!(code_len < 0xE00);

            write_u32(&mut img, 0x5004, 0x1000 + code_len);

            let cfg = ExternalExecConfig {
                live_gpu: false,
                host_dx_passthrough: false,
                ..ExternalExecConfig::default()
            };
            let rep = execute_external_pe64_bytes(
                &img,
                "entry47_msvc_e2e.exe",
                r"C:\Test\entry47_msvc_e2e.exe",
                &cfg,
            )
            .expect("Linux x86_64 MSVC/UCRT/VCRUNTIME/WS2_32 ordinal PE64 E2E succeeds");
            assert!(rep.native_executed);
            assert_eq!(rep.guest_exit_code, 77);
            assert_eq!(rep.exit_intercepted_via, "ExitProcess");
            assert_eq!(rep.wx_violations, 0);
            assert_eq!(rep.inspection.linux_unresolved_imports, 0);
            let dll_calls = |name: &str| -> u64 {
                rep.per_dll_call_counts
                    .iter()
                    .filter(|(k, _)| k.eq_ignore_ascii_case(name))
                    .map(|(_, v)| *v)
                    .sum()
            };
            assert!(
                rep.hle_calls_recorded >= 15,
                "hle_calls_recorded={}, counts={:?}",
                rep.hle_calls_recorded,
                rep.per_dll_call_counts
            );
            assert!(
                dll_calls("KERNEL32.dll") >= 16,
                "counts={:?}",
                rep.per_dll_call_counts
            );
            assert!(
                dll_calls("WS2_32.dll") >= 20,
                "counts={:?}",
                rep.per_dll_call_counts
            );
            assert!(
                dll_calls("VCRUNTIME140.dll") >= 3,
                "counts={:?}",
                rep.per_dll_call_counts
            );
            assert!(
                dll_calls("api-ms-win-crt-math-l1-1-0.dll") >= 7,
                "counts={:?}",
                rep.per_dll_call_counts
            );
            assert!(
                dll_calls("api-ms-win-crt-runtime-l1-1-0.dll") >= 1,
                "counts={:?}",
                rep.per_dll_call_counts
            );
            assert!(
                dll_calls("api-ms-win-crt-stdio-l1-1-0.dll") >= 1,
                "counts={:?}",
                rep.per_dll_call_counts
            );
            assert!(
                dll_calls("api-ms-win-crt-locale-l1-1-0.dll") >= 1,
                "counts={:?}",
                rep.per_dll_call_counts
            );
        }

        #[test]
        fn linux_x86_64_pe64_d3dcompiler_47_loadlibrary_compile_and_id3dblob_e2e() {
            let (mut img, slots) = build_custom_pe64(
                &[
                    (
                        "KERNEL32.dll",
                        &["LoadLibraryA", "GetProcAddress", "ExitProcess"],
                    ),
                    ("d3dcompiler_47.dll", &["D3DCreateBlob"]),
                ],
                None,
            );
            let iat = |dll: &str, sym: &str| slots[&(dll.to_owned(), sym.to_owned())];
            let kiat = |sym: &str| iat("KERNEL32.dll", sym);
            let dciat = |sym: &str| iat("d3dcompiler_47.dll", sym);

            let hlsl = "float4 PS_E2E(float4 p : SV_Position) : SV_Target { return p; }";
            write_cstr(&mut img, 0x2400, "d3dcompiler_47.dll");
            write_cstr(&mut img, 0x2420, "D3DCompile");
            write_cstr(&mut img, 0x2440, hlsl);
            write_cstr(&mut img, 0x24A0, "PS_E2E");
            write_cstr(&mut img, 0x24C0, "ps_5_0");

            let code_len = {
                let mut asm = X64Asm::new(&mut img, 0x1000, 0x1000);
                let frame = 0x68u32;
                emit_prolog(&mut asm, frame);

                // hmod = LoadLibraryA("d3dcompiler_47.dll")
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x2400);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("LoadLibraryA"));
                asm.emit(&[0x48, 0x85, 0xC0]);
                asm.jcc_fail(0x84, 1);

                // rbx = GetProcAddress(hmod, "D3DCompile")
                asm.emit(&[0x48, 0x89, 0xC1]);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x2420);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("GetProcAddress"));
                asm.emit(&[0x48, 0x85, 0xC0]);
                asm.jcc_fail(0x84, 2);
                asm.emit(&[0x48, 0x89, 0xC3]); // mov rbx, rax

                // D3DCompile(hlsl, len, NULL, NULL, NULL, "PS_E2E", "ps_5_0", 0, 0, &code[0x3300], &err[0x3308])
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x2440); // rcx = hlsl
                asm.emit(&[0xBA]);
                asm.emit(&(hlsl.len() as u32).to_le_bytes()); // edx = len
                asm.emit(&[0x45, 0x31, 0xC0, 0x45, 0x31, 0xC9]); // r8=0, r9=0
                asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]); // [rsp+0x20] = pInclude = 0
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x05], 0x24A0);
                asm.emit(&[0x48, 0x89, 0x44, 0x24, 0x28]); // [rsp+0x28] = "PS_E2E"
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x05], 0x24C0);
                asm.emit(&[0x48, 0x89, 0x44, 0x24, 0x30]); // [rsp+0x30] = "ps_5_0"
                asm.emit(&[0xC7, 0x44, 0x24, 0x38, 0, 0, 0, 0]); // [rsp+0x38] = Flags1 = 0
                asm.emit(&[0xC7, 0x44, 0x24, 0x40, 0, 0, 0, 0]); // [rsp+0x40] = Flags2 = 0
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x05], 0x3300);
                asm.emit(&[0x48, 0x89, 0x44, 0x24, 0x48]); // [rsp+0x48] = &code_blob
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x05], 0x3308);
                asm.emit(&[0x48, 0x89, 0x44, 0x24, 0x50]); // [rsp+0x50] = &err_blob
                asm.emit(&[0xFF, 0xD3]); // call rbx
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x85, 3);

                // rsi = code_blob; verify != NULL and GetBufferPointer() starts with "DXBC" (0x43425844)
                asm.emit_rip_disp32(&[0x48, 0x8B, 0x35], 0x3300);
                asm.emit(&[0x48, 0x85, 0xF6]);
                asm.jcc_fail(0x84, 4);
                asm.emit(&[0x48, 0x89, 0xF1, 0x48, 0x8B, 0x06, 0xFF, 0x50, 0x18]); // rcx=rsi; rax=*rsi; call [rax+24]
                asm.emit(&[0x48, 0x85, 0xC0]);
                asm.jcc_fail(0x84, 5);
                asm.emit(&[0x8B, 0x00, 0x3D]);
                asm.emit(&0x4342_5844u32.to_le_bytes()); // cmp dword ptr [rax], "DXBC"
                asm.jcc_fail(0x85, 6);

                // verify GetBufferSize() >= 32 and Release() == 0
                asm.emit(&[0x48, 0x89, 0xF1, 0x48, 0x8B, 0x06, 0xFF, 0x50, 0x20]); // call [rax+32] GetBufferSize
                asm.emit(&[0x48, 0x83, 0xF8, 32]);
                asm.jcc_fail(0x82, 7); // jb fail 7
                asm.emit(&[0x48, 0x89, 0xF1, 0x48, 0x8B, 0x06, 0xFF, 0x50, 0x10]); // call [rax+16] Release
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x85, 8);

                // Static IAT D3DCreateBlob(48, &blob[0x3310]) and Release() == 0
                asm.emit(&[0xB9, 48, 0, 0, 0]);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x3310);
                asm.emit_rip_disp32(&[0xFF, 0x15], dciat("D3DCreateBlob"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x85, 9);
                asm.emit_rip_disp32(&[0x48, 0x8B, 0x0D], 0x3310);
                asm.emit(&[0x48, 0x8B, 0x01, 0xFF, 0x50, 0x10]); // Release()
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x85, 10);

                // ExitProcess(48)
                asm.emit(&[0xB9, 48, 0, 0, 0]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("ExitProcess"));
                emit_ret_code(&mut asm, frame, 0);
                emit_fail_blocks(&mut asm, frame);
                asm.cursor as u32
            };
            write_u32(&mut img, 0x5004, 0x1000 + code_len);

            let cfg = ExternalExecConfig {
                live_gpu: false,
                host_dx_passthrough: false,
                ..ExternalExecConfig::default()
            };
            let rep = execute_external_pe64_bytes(
                &img,
                "entry48_d3dcompiler_e2e.exe",
                r"C:\Test\entry48_d3dcompiler_e2e.exe",
                &cfg,
            )
            .expect("Linux x86_64 LoadLibraryA(d3dcompiler_47.dll) + D3DCompile PE64 E2E succeeds");
            assert!(rep.native_executed);
            assert_eq!(rep.guest_exit_code, 48);
            assert_eq!(rep.wx_violations, 0);
            assert_eq!(rep.inspection.linux_unresolved_imports, 0);
        }

        #[test]
        fn linux_x86_64_pe64_d3d12_null_probe_window_long_ptr_and_create_file2_e2e() {
            let shader_dir =
                std::env::temp_dir().join(format!("al_e2e_entry49_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&shader_dir);
            std::fs::create_dir_all(&shader_dir).expect("create temp e2e dir");
            let exe_path = shader_dir.join("probe.exe");
            let data_path = shader_dir.join("asset.bin");
            std::fs::write(&data_path, b"AL49").expect("write asset.bin");

            let (mut img, slots) = build_custom_pe64(
                &[
                    (
                        "KERNEL32.dll",
                        &[
                            "CreateFile2",
                            "ReadFile",
                            "CloseHandle",
                            "GetProcAddress",
                            "GetModuleHandleW",
                            "ExitProcess",
                        ],
                    ),
                    (
                        "USER32.dll",
                        &[
                            "RegisterClassExW",
                            "CreateWindowExW",
                            "AdjustWindowRect",
                            "SetWindowLongPtrW",
                            "GetWindowLongPtrW",
                            "DefWindowProcW",
                            "DestroyWindow",
                        ],
                    ),
                    (
                        "d3d12.dll",
                        &["D3D12CreateDevice", "D3D12SerializeRootSignature"],
                    ),
                    ("d3dcompiler_47.dll", &["D3DCompileFromFile"]),
                    ("msvcrt.dll", &["_strdup", "free"]),
                ],
                None,
            );
            let iat = |dll: &str, sym: &str| slots[&(dll.to_owned(), sym.to_owned())];
            let kiat = |sym: &str| iat("KERNEL32.dll", sym);
            let uiat = |sym: &str| iat("USER32.dll", sym);
            let diat = |sym: &str| iat("d3d12.dll", sym);
            let miat = |sym: &str| iat("msvcrt.dll", sym);

            write_utf16_z(&mut img, 0x2200, "ALEntry49Class");
            write_utf16_z(&mut img, 0x2260, "AL Entry49");
            write_utf16_z(&mut img, 0x2300, "T:\\asset.bin");
            write_cstr(&mut img, 0x2340, "AL49_DUP");

            const WNDPROC_RVA: u32 = 0x1A00;
            {
                let mut wp = X64Asm::new(&mut img, WNDPROC_RVA as usize, WNDPROC_RVA);
                wp.emit_rip_disp32(&[0xFF, 0x25], uiat("DefWindowProcW"));
                assert!(wp.cur_rva() <= 0x2000);
            }
            // WNDCLASSEXW at 0x3100 (pointer fields filled dynamically via RIP-relative LEA below)
            write_u32(&mut img, 0x3100, 80);

            let code_len = {
                let mut asm = X64Asm::new(&mut img, 0x1000, 0x1000);
                let frame = 0x88u32;
                emit_prolog(&mut asm, frame);

                // Populate WNDCLASSEXW.lpfnWndProc and .lpszClassName position-independently.
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x05], WNDPROC_RVA);
                asm.emit_rip_disp32(&[0x48, 0x89, 0x05], 0x3108);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x05], 0x2200);
                asm.emit_rip_disp32(&[0x48, 0x89, 0x05], 0x3140);

                // 1. D3D12CreateDevice(NULL, 0xB000, NULL, NULL) == 1 (S_FALSE)
                asm.emit(&[0x31, 0xC9]); // rcx = NULL
                asm.emit(&[0xBA]);
                asm.emit(&0xB000u32.to_le_bytes()); // edx = D3D_FEATURE_LEVEL_11_0
                asm.emit(&[0x45, 0x31, 0xC0, 0x45, 0x31, 0xC9]); // r8=NULL, r9=NULL
                asm.emit_rip_disp32(&[0xFF, 0x15], diat("D3D12CreateDevice"));
                asm.emit(&[0x83, 0xF8, 0x01]);
                asm.jcc_fail(0x85, 1);

                // 2. RegisterClassExW + CreateWindowExW + SetWindowLongPtrW(-21, 0x55AA) + GetWindowLongPtrW(-21)
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x3100);
                asm.emit_rip_disp32(&[0xFF, 0x15], uiat("RegisterClassExW"));
                asm.emit(&[0x66, 0x85, 0xC0]);
                asm.jcc_fail(0x84, 2);

                asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]);
                asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x28, 0, 0, 0, 0]);
                asm.emit(&[0xC7, 0x44, 0x24, 0x30, 64, 0, 0, 0]);
                asm.emit(&[0xC7, 0x44, 0x24, 0x38, 64, 0, 0, 0]);
                for slot_off in [0x40u8, 0x48, 0x50, 0x58] {
                    asm.emit(&[0x48, 0xC7, 0x44, 0x24, slot_off, 0, 0, 0, 0]);
                }
                asm.emit(&[0x31, 0xC9]); // exStyle = 0
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x2200);
                asm.emit_rip_disp32(&[0x4C, 0x8D, 0x05], 0x2260);
                asm.emit(&[0x41, 0xB9, 0x00, 0x00, 0xCF, 0x00]); // WS_OVERLAPPEDWINDOW
                asm.emit_rip_disp32(&[0xFF, 0x15], uiat("CreateWindowExW"));
                asm.emit(&[0x48, 0x89, 0xC3, 0x48, 0x85, 0xDB]); // rbx = hwnd
                asm.jcc_fail(0x84, 3);

                asm.emit(&[0x48, 0x89, 0xD9]);
                asm.emit(&[0xBA]);
                asm.emit(&(-21i32).to_le_bytes()); // edx = GWLP_USERDATA
                asm.emit(&[0x49, 0xB8]);
                asm.emit(&0x1234_5678u64.to_le_bytes());
                asm.emit_rip_disp32(&[0xFF, 0x15], uiat("SetWindowLongPtrW"));

                asm.emit(&[0x48, 0x89, 0xD9]);
                asm.emit(&[0xBA]);
                asm.emit(&(-21i32).to_le_bytes());
                asm.emit_rip_disp32(&[0xFF, 0x15], uiat("GetWindowLongPtrW"));
                asm.emit(&[0x48, 0x3D]);
                asm.emit(&0x1234_5678u32.to_le_bytes());
                asm.jcc_fail(0x85, 4);

                asm.emit(&[0x48, 0x89, 0xD9]);
                asm.emit_rip_disp32(&[0xFF, 0x15], uiat("DestroyWindow"));

                // 3. CreateFile2("T:\\asset.bin", GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING, NULL) + ReadFile
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x2300); // rcx = T:\asset.bin
                asm.emit(&[0xBA, 0x00, 0x00, 0x00, 0x80]); // GENERIC_READ
                asm.emit(&[0x41, 0xB8, 0x01, 0x00, 0x00, 0x00]); // FILE_SHARE_READ
                asm.emit(&[0x41, 0xB9, 0x03, 0x00, 0x00, 0x00]); // OPEN_EXISTING
                asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("CreateFile2"));
                asm.emit(&[0x48, 0x89, 0xC6, 0x48, 0x83, 0xFE, 0xFF]); // cmp rsi, -1
                asm.jcc_fail(0x84, 5);

                asm.emit(&[0x48, 0x89, 0xF1]);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x3400);
                asm.emit(&[0x41, 0xB8, 4, 0, 0, 0]);
                asm.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], 0x3410);
                asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("ReadFile"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x84, 6);

                asm.emit_rip_disp32(&[0x8B, 0x05], 0x3400);
                asm.emit(&[0x3D]);
                asm.emit(&0x3934_4C41u32.to_le_bytes()); // "AL49"
                asm.jcc_fail(0x85, 7);

                asm.emit(&[0x48, 0x89, 0xF1]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("CloseHandle"));

                // 4. msvcrt._strdup("AL49_DUP") + free inside live guest heap
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x2340);
                asm.emit_rip_disp32(&[0xFF, 0x15], miat("_strdup"));
                asm.emit(&[0x48, 0x85, 0xC0]);
                asm.jcc_fail(0x84, 8);
                asm.emit(&[0x80, 0x38, b'A']);
                asm.jcc_fail(0x85, 9);
                asm.emit(&[0x48, 0x89, 0xC1]);
                asm.emit_rip_disp32(&[0xFF, 0x15], miat("free"));

                asm.emit(&[0xB9, 49, 0, 0, 0]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("ExitProcess"));
                emit_ret_code(&mut asm, frame, 0);
                emit_fail_blocks(&mut asm, frame);
                asm.cursor as u32
            };
            write_u32(&mut img, 0x5004, 0x1000 + code_len);

            let cfg = ExternalExecConfig {
                live_gpu: false,
                host_dx_passthrough: false,
                ..ExternalExecConfig::default()
            };
            let exe_str = exe_path.to_string_lossy().to_string();
            let rep = execute_external_pe64_bytes(&img, "probe.exe", &exe_str, &cfg)
                .expect("Linux Entry49 D3D12 probe + WindowLongPtrW + CreateFile2 E2E succeeds");
            assert!(rep.native_executed);
            assert_eq!(rep.guest_exit_code, 49);
            assert_eq!(rep.wx_violations, 0);
            assert_eq!(rep.inspection.linux_unresolved_imports, 0);
            let _ = std::fs::remove_dir_all(&shader_dir);
        }

        #[test]
        fn linux_x86_64_pe64_heap_preserves_lasterror_cwd_temp_appdata_and_winrt_e2e() {
            let (mut img, slots) = build_custom_pe64(
                &[
                    (
                        "KERNEL32.dll",
                        &[
                            "CreateDirectoryW",
                            "GetLastError",
                            "GetProcessHeap",
                            "HeapAlloc",
                            "HeapReAlloc",
                            "HeapFree",
                            "GetCurrentDirectoryW",
                            "GetTempPathW",
                            "GetEnvironmentVariableW",
                            "LoadLibraryW",
                            "GetProcAddress",
                            "ExitProcess",
                        ],
                    ),
                    ("SHELL32.dll", &["SHGetKnownFolderPath"]),
                    ("ole32.dll", &["CoTaskMemFree"]),
                ],
                None,
            );
            let kiat = |sym: &str| slots[&("KERNEL32.dll".to_owned(), sym.to_owned())];
            let siat = |sym: &str| slots[&("SHELL32.dll".to_owned(), sym.to_owned())];
            let oiat = |sym: &str| slots[&("ole32.dll".to_owned(), sym.to_owned())];

            write_utf16_z(&mut img, 0x2200, r"\\?\C:\Users");
            write_utf16_z(&mut img, 0x2240, "APPDATA");
            write_utf16_z(&mut img, 0x2260, "combase.dll");
            write_cstr(&mut img, 0x2280, "CoIncrementMTAUsage");
            write_cstr(&mut img, 0x22A0, "RoGetActivationFactory");
            // FOLDERID_RoamingAppData ({3EB685DB-65F9-4CF6-A03A-E3EF65729F3D})
            let folder_id_roaming: [u8; 16] = [
                0xDB, 0x85, 0xB6, 0x3E, 0xF9, 0x65, 0xF6, 0x4C, 0xA0, 0x3A, 0xE3, 0xEF, 0x65, 0x72,
                0x9F, 0x3D,
            ];
            img[0x22C0..0x22D0].copy_from_slice(&folder_id_roaming);

            let code_len = {
                let mut asm = X64Asm::new(&mut img, 0x1000, 0x1000);
                let frame = 0x48u32;
                emit_prolog(&mut asm, frame);

                // 1. CreateDirectoryW("\\?\C:\Users") fails because pre-seeded -> LastError 183
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x2200);
                asm.emit(&[0x31, 0xD2]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("CreateDirectoryW"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x85, 1);

                // 2. HeapAlloc -> HeapReAlloc -> HeapFree must preserve LastError == 183
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("GetProcessHeap"));
                asm.emit(&[0x48, 0x89, 0xC3, 0x48, 0x85, 0xDB]);
                asm.jcc_fail(0x84, 2);

                asm.emit(&[0x48, 0x89, 0xD9, 0xBA, 8, 0, 0, 0, 0x41, 0xB8, 64, 0, 0, 0]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("HeapAlloc"));
                asm.emit(&[0x48, 0x89, 0xC6, 0x48, 0x85, 0xF6]);
                asm.jcc_fail(0x84, 3);

                asm.emit(&[
                    0x48, 0x89, 0xD9, 0xBA, 8, 0, 0, 0, 0x49, 0x89, 0xF0, 0x41, 0xB9, 128, 0, 0, 0,
                ]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("HeapReAlloc"));
                asm.emit(&[0x48, 0x89, 0xC6, 0x48, 0x85, 0xF6]);
                asm.jcc_fail(0x84, 4);

                asm.emit(&[0x48, 0x89, 0xD9, 0x31, 0xD2, 0x49, 0x89, 0xF0]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("HeapFree"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x84, 5);

                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("GetLastError"));
                asm.emit(&[0x3D, 0xB7, 0, 0, 0]); // ERROR_ALREADY_EXISTS == 183
                asm.jcc_fail(0x85, 6);

                // 3. GetCurrentDirectoryW starts with "<drive>:", not POSIX '/'
                asm.emit(&[0xB9, 0, 1, 0, 0]);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x3100);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("GetCurrentDirectoryW"));
                asm.emit(&[0x83, 0xF8, 3]);
                asm.jcc_fail(0x8C, 7);
                asm.emit_rip_disp32(&[0x0F, 0xB7, 0x05], 0x3100);
                asm.emit(&[0x3D, b'/', 0, 0, 0]);
                asm.jcc_fail(0x84, 8);
                asm.emit_rip_disp32(&[0x0F, 0xB7, 0x05], 0x3102);
                asm.emit(&[0x3D, b':', 0, 0, 0]);
                asm.jcc_fail(0x85, 9);

                // 4. GetTempPathW returns "C:\..."
                asm.emit(&[0xB9, 0, 1, 0, 0]);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x3100);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("GetTempPathW"));
                asm.emit(&[0x83, 0xF8, 4]);
                asm.jcc_fail(0x8C, 10);
                asm.emit_rip_disp32(&[0x0F, 0xB7, 0x05], 0x3100);
                asm.emit(&[0x3D, b'C', 0, 0, 0]);
                asm.jcc_fail(0x85, 11);

                // 5. GetEnvironmentVariableW("APPDATA") returns "C:\Users\AnotherLayer\AppData\Roaming"
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x2240);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x3100);
                asm.emit(&[0x41, 0xB8, 0, 1, 0, 0]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("GetEnvironmentVariableW"));
                asm.emit(&[0x83, 0xF8, 10]);
                asm.jcc_fail(0x8C, 12);
                asm.emit_rip_disp32(&[0x0F, 0xB7, 0x05], 0x3100);
                asm.emit(&[0x3D, b'C', 0, 0, 0]);
                asm.jcc_fail(0x85, 13);

                // 6. LoadLibraryW("combase.dll") + CoIncrementMTAUsage + RoGetActivationFactory
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x2260);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("LoadLibraryW"));
                asm.emit(&[0x48, 0x89, 0xC3, 0x48, 0x85, 0xDB]);
                asm.jcc_fail(0x84, 14);

                asm.emit(&[0x48, 0x89, 0xD9]);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x2280);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("GetProcAddress"));
                asm.emit(&[0x48, 0x85, 0xC0]);
                asm.jcc_fail(0x84, 15);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x3400);
                asm.emit(&[0xFF, 0xD0, 0x85, 0xC0]); // call CoIncrementMTAUsage; cmp 0
                asm.jcc_fail(0x85, 16);
                asm.emit_rip_disp32(&[0x48, 0x8B, 0x05], 0x3400);
                asm.emit(&[0x48, 0x85, 0xC0]);
                asm.jcc_fail(0x84, 17);

                asm.emit(&[0x48, 0x89, 0xD9]);
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], 0x22A0);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("GetProcAddress"));
                asm.emit(&[0x48, 0x85, 0xC0]);
                asm.jcc_fail(0x84, 18);

                // 7. SHGetKnownFolderPath -> CoTaskMemFree
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x22C0);
                asm.emit(&[0x31, 0xD2, 0x45, 0x31, 0xC0]);
                asm.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], 0x3408);
                asm.emit_rip_disp32(&[0xFF, 0x15], siat("SHGetKnownFolderPath"));
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x85, 19);
                asm.emit_rip_disp32(&[0x48, 0x8B, 0x0D], 0x3408);
                asm.emit(&[0x48, 0x85, 0xC9]);
                asm.jcc_fail(0x84, 20);
                asm.emit_rip_disp32(&[0xFF, 0x15], oiat("CoTaskMemFree"));

                asm.emit(&[0xB9, 91, 0, 0, 0]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("ExitProcess"));
                emit_ret_code(&mut asm, frame, 0);
                emit_fail_blocks(&mut asm, frame);
                asm.cursor as u32
            };
            write_u32(&mut img, 0x5004, 0x1000 + code_len);

            let cfg = ExternalExecConfig {
                live_gpu: false,
                host_dx_passthrough: false,
                ..ExternalExecConfig::default()
            };
            let rep =
                execute_external_pe64_bytes(&img, "entry91_probe.exe", "entry91_probe.exe", &cfg)
                    .expect("Linux Entry91 Win32 LastError/CWD/Temp/WinRT/CoTaskMem E2E succeeds");
            assert!(rep.native_executed);
            assert_eq!(rep.guest_exit_code, 91);
            assert_eq!(rep.wx_violations, 0);
            assert_eq!(rep.inspection.linux_unresolved_imports, 0);
        }

        #[test]
        fn linux_x86_64_pe64_seh_capture_unwind_ex_and_c_specific_handler_e2e() {
            let (mut img, slots) = build_custom_pe64(
                &[
                    (
                        "KERNEL32.dll",
                        &[
                            "GetModuleHandleA",
                            "GetProcAddress",
                            "RtlCaptureContext",
                            "ExitProcess",
                        ],
                    ),
                    ("KERNELBASE.dll", &["RtlUnwindEx"]),
                    ("ntdll.dll", &["RtlUnwind"]),
                    ("VCRUNTIME140.dll", &["__C_specific_handler"]),
                    ("msvcrt.dll", &["__C_specific_handler"]),
                ],
                None,
            );
            let kiat = |sym: &str| slots[&("KERNEL32.dll".to_owned(), sym.to_owned())];
            let kbiat = |sym: &str| slots[&("KERNELBASE.dll".to_owned(), sym.to_owned())];
            let niat = |sym: &str| slots[&("ntdll.dll".to_owned(), sym.to_owned())];
            let viat = |sym: &str| slots[&("VCRUNTIME140.dll".to_owned(), sym.to_owned())];
            let miat = |sym: &str| slots[&("msvcrt.dll".to_owned(), sym.to_owned())];

            write_cstr(&mut img, 0x2200, "kernelbase.dll");
            write_cstr(&mut img, 0x2220, "RtlCaptureContext");
            write_cstr(&mut img, 0x2240, "RtlUnwind");
            write_cstr(&mut img, 0x2250, "RtlUnwindEx");
            write_cstr(&mut img, 0x2270, "__C_specific_handler");

            // EntryPoint UNWIND_INFO @ 0x2300: UNW_FLAG_NHANDLER, prolog=13, 6 codes
            let entry_uw: [u8; 16] = [
                1, // Version 1, flags 0
                13, 6, 0, 13, 0x01, 21, 0, // ALLOC_LARGE (21 * 8 = 0xA8)
                7, 0x70, // PUSH_NONVOL RDI
                6, 0x60, // PUSH_NONVOL RSI
                5, 0x30, // PUSH_NONVOL RBX
                1, 0x50, // PUSH_NONVOL RBP
            ];
            img[0x2300..0x2300 + entry_uw.len()].copy_from_slice(&entry_uw);

            // Worker UNWIND_INFO @ 0x2340: UNW_FLAG_UHANDLER, prolog=4, ALLOC_SMALL(8 -> 0x48),
            // handler @ 0x1500, SCOPE_TABLE with __finally [0x1400, 0x1500) -> 0x1520.
            let mut worker_uw = vec![
                1 | (0x02 << 3), // UNW_FLAG_UHANDLER
                4,
                1,
                0,
                4,
                0x82, // UWOP_ALLOC_SMALL (8*8 + 8 = 0x48)
                0,
                0,
            ];
            worker_uw.extend_from_slice(&0x1500u32.to_le_bytes());
            worker_uw.extend_from_slice(&1u32.to_le_bytes()); // SCOPE_TABLE Count = 1
            worker_uw.extend_from_slice(&0x1400u32.to_le_bytes());
            worker_uw.extend_from_slice(&0x1500u32.to_le_bytes());
            worker_uw.extend_from_slice(&0x1520u32.to_le_bytes());
            worker_uw.extend_from_slice(&0u32.to_le_bytes());
            img[0x2340..0x2340 + worker_uw.len()].copy_from_slice(&worker_uw);

            // Handler trampoline @ 0x1500 -> jmp [VCRUNTIME140!__C_specific_handler]
            {
                let mut ha = X64Asm::new(&mut img, 0x1500, 0x1500);
                ha.emit_rip_disp32(&[0xFF, 0x25], viat("__C_specific_handler"));
            }
            // __finally @ 0x1520 -> store (0x600DF1F0 | abnormal) at .data 0x3100
            {
                let mut fa = X64Asm::new(&mut img, 0x1520, 0x1520);
                fa.emit(&[0x0F, 0xB6, 0xC1, 0x0D]); // movzx eax, cl; or eax, imm32
                fa.emit(&0x600D_F1F0u32.to_le_bytes());
                fa.emit_rip_disp32(&[0x89, 0x05], 0x3100);
                fa.emit(&[0xC3]);
            }

            // Worker @ 0x1400..0x1500
            let worker_len = {
                let mut wa = X64Asm::new(&mut img, 0x1400, 0x1400);
                wa.emit(&[0x48, 0x83, 0xEC, 0x48]); // sub rsp, 0x48
                wa.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x3200); // rcx = &ctx
                wa.emit_rip_disp32(&[0xFF, 0x15], kiat("RtlCaptureContext"));

                // rcx = target_frame = ctx.Rsp + 0x50; rdx = target_ip = [0x3110]
                wa.emit_rip_disp32(&[0x48, 0x8B, 0x0D], 0x3298);
                wa.emit(&[0x48, 0x83, 0xC1, 0x50]);
                wa.emit_rip_disp32(&[0x48, 0x8B, 0x15], 0x3110);
                wa.emit_rip_disp32(&[0x4C, 0x8D, 0x05], 0x3700); // r8 = &exc_rec
                wa.emit(&[0x41, 0xB9, 0x37, 0x13, 0x00, 0x00]); // r9d = 0x1337
                wa.emit_rip_disp32(&[0x48, 0x8D, 0x05], 0x3200); // [rsp+0x20] = &ctx
                wa.emit(&[0x48, 0x89, 0x44, 0x24, 0x20]);
                wa.emit_rip_disp32(&[0x48, 0x8D, 0x05], 0x3800); // [rsp+0x28] = &hist
                wa.emit(&[0x48, 0x89, 0x44, 0x24, 0x28]);
                wa.emit_rip_disp32(&[0xFF, 0x15], kbiat("RtlUnwindEx"));
                wa.emit(&[0x48, 0x83, 0xC4, 0x48, 0xC3]);
                wa.cursor as u32
            };
            assert!(worker_len <= 0x100);

            // EntryPoint @ 0x1000
            let entry_len = {
                let mut asm = X64Asm::new(&mut img, 0x1000, 0x1000);
                let frame = 0xA8u32;
                emit_prolog(&mut asm, frame);

                // 1. Dynamic GetProcAddress on kernelbase.dll for all 4 SEH exports
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x0D], 0x2200);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("GetModuleHandleA"));
                asm.emit(&[0x48, 0x89, 0xC3, 0x48, 0x85, 0xDB]);
                asm.jcc_fail(0x84, 1);
                for (step, str_rva) in [0x2220u32, 0x2240, 0x2250, 0x2270].into_iter().enumerate() {
                    asm.emit(&[0x48, 0x89, 0xD9]);
                    asm.emit_rip_disp32(&[0x48, 0x8D, 0x15], str_rva);
                    asm.emit_rip_disp32(&[0xFF, 0x15], kiat("GetProcAddress"));
                    asm.emit(&[0x48, 0x85, 0xC0]);
                    asm.jcc_fail(0x84, 2 + step as u32);
                }

                // 2. Store synthetic target_ip = actual_base + 0x1000 in 0x3110 and call worker
                asm.emit_rip_disp32(&[0x48, 0x8D, 0x05], 0x1000);
                asm.emit_rip_disp32(&[0x48, 0x89, 0x05], 0x3110);
                let call_disp = 0x1400i32 - (asm.cur_rva() as i32 + 5);
                asm.emit(&[0xE8]);
                asm.emit(&call_disp.to_le_bytes());

                // 3. Verify __finally cookie, ContextFlags, Rax==0x1337, Rip==[0x3110], ExceptionFlags, HistoryTable
                asm.emit_rip_disp32(&[0x8B, 0x05], 0x3100);
                asm.emit(&[0x3D]);
                asm.emit(&0x600D_F1F1u32.to_le_bytes());
                asm.jcc_fail(0x85, 10);

                asm.emit_rip_disp32(&[0x8B, 0x05], 0x3230); // ContextFlags
                asm.emit(&[0x3D]);
                asm.emit(&0x0010_000Bu32.to_le_bytes());
                asm.jcc_fail(0x85, 11);

                asm.emit_rip_disp32(&[0x48, 0x8B, 0x05], 0x3278); // ctx.Rax
                asm.emit(&[0x48, 0x3D, 0x37, 0x13, 0x00, 0x00]);
                asm.jcc_fail(0x85, 12);

                asm.emit_rip_disp32(&[0x48, 0x8B, 0x05], 0x32F8); // ctx.Rip
                asm.emit_rip_disp32(&[0x48, 0x3B, 0x05], 0x3110);
                asm.jcc_fail(0x85, 13);

                asm.emit_rip_disp32(&[0x8B, 0x05], 0x3704); // exc_rec.ExceptionFlags
                asm.emit(&[0x83, 0xE0, 0x22, 0x83, 0xF8, 0x22]);
                asm.jcc_fail(0x85, 14);

                asm.emit_rip_disp32(&[0x8B, 0x05], 0x3800); // hist.Count
                asm.emit(&[0x85, 0xC0]);
                asm.jcc_fail(0x84, 15);

                // 4. Exercise ntdll!RtlUnwind and msvcrt!__C_specific_handler null safety
                asm.emit(&[
                    0x31, 0xC9, 0x31, 0xD2, 0x45, 0x31, 0xC0, 0x41, 0xB9, 0x99, 0, 0, 0,
                ]);
                asm.emit_rip_disp32(&[0xFF, 0x15], niat("RtlUnwind"));

                asm.emit(&[0x31, 0xC9, 0x31, 0xD2, 0x45, 0x31, 0xC0, 0x45, 0x31, 0xC9]);
                asm.emit_rip_disp32(&[0xFF, 0x15], miat("__C_specific_handler"));
                asm.emit(&[0x83, 0xF8, 0x01]);
                asm.jcc_fail(0x85, 16);

                asm.emit(&[0xB9, 99, 0, 0, 0]);
                asm.emit_rip_disp32(&[0xFF, 0x15], kiat("ExitProcess"));
                emit_ret_code(&mut asm, frame, 0);
                emit_fail_blocks(&mut asm, frame);
                asm.cursor as u32
            };
            assert!(entry_len <= 0x380);

            // Register 2 RUNTIME_FUNCTION entries in .pdata (size 24)
            write_u32(&mut img, 0x80 + 24 + 112 + 3 * 8 + 4, 24);
            write_u32(&mut img, 0x5000, 0x1000);
            write_u32(&mut img, 0x5004, 0x1000 + entry_len);
            write_u32(&mut img, 0x5008, 0x2300);
            write_u32(&mut img, 0x500C, 0x1400);
            write_u32(&mut img, 0x5010, 0x1400 + worker_len);
            write_u32(&mut img, 0x5014, 0x2340);

            let cfg = ExternalExecConfig {
                live_gpu: false,
                host_dx_passthrough: false,
                ..ExternalExecConfig::default()
            };
            let rep = execute_external_pe64_bytes(
                &img,
                "entry99_seh_e2e.exe",
                "entry99_seh_e2e.exe",
                &cfg,
            )
            .expect("Linux Entry99 SEH E2E execution succeeds");
            assert!(rep.native_executed);
            assert_eq!(rep.guest_exit_code, 99);
            assert_eq!(rep.exit_intercepted_via, "ExitProcess");
            assert_eq!(rep.wx_violations, 0);
            assert_eq!(rep.inspection.linux_unresolved_imports, 0);
            assert!(rep.hle_calls_recorded >= 6);
        }
    }

    #[cfg(windows)]
    #[test]
    fn win64_d3d12_agility_exports_resolve_when_hle_active() {
        for dll in ["d3d12.dll", "d3d12core.dll"] {
            for sym in [
                "D3D12GetInterface",
                "D3D12GetDebugInterface",
                "D3D12EnableExperimentalFeatures",
                "D3D12CreateRootSignatureDeserializer",
                "D3D12CreateVersionedRootSignatureDeserializer",
            ] {
                assert!(
                    win64_exec::hle_target_addr_for(dll, sym, false).is_some(),
                    "{dll}!{sym} must resolve in HLE mode"
                );
                assert!(
                    win64_exec::hle_target_addr_for(dll, sym, true).is_none(),
                    "{dll}!{sym} must bypass HLE in passthrough mode"
                );
            }
        }
        assert!(al_hle::d3d12_agility::lookup_d3d12_agility_export("D3D12SDKVersion").is_some());
    }

    #[cfg(windows)]
    #[test]
    fn win64_is_system_module_path_distinguishes_os_and_sidecar_dlls() {
        assert!(win64_exec::is_system_module_path(
            r"C:\Windows\System32\d3d12.dll"
        ));
        assert!(win64_exec::is_system_module_path(
            r"\\?\c:\windows\WinSxS\amd64_foo\ucrtbase.dll"
        ));
        assert!(!win64_exec::is_system_module_path(
            r"D:\Temp\sidecar_engine\wgpu_native.dll"
        ));
        assert!(!win64_exec::is_system_module_path(r"D:\Apps\Demo\SDL3.dll"));
    }

    #[cfg(windows)]
    #[test]
    fn win64_restore_patched_sidecar_iat_slots_recovers_original_values() {
        let mut slot_a: u64 = 0x1111_2222_3333_4444;
        let mut slot_b: u64 = 0x5555_6666_7777_8888;
        let orig_a = slot_a;
        let orig_b = slot_b;
        slot_a = 0xDEAD_BEEF_0000_0001;
        slot_b = 0xDEAD_BEEF_0000_0002;
        win64_exec::restore_patched_sidecar_iat_slots(vec![
            (&raw mut slot_a as usize, orig_a),
            (&raw mut slot_b as usize, orig_b),
        ]);
        assert_eq!(slot_a, orig_a);
        assert_eq!(slot_b, orig_b);
    }

    #[test]
    fn known_crt_data_exports_match_linux_symbol_table() {
        const MAPPED_CRT_DATA_EXPORTS: &[&str] = &[
            "_commode",
            "_fmode",
            "_acmdln",
            "_wcmdln",
            "__argc",
            "__argv",
            "__wargv",
            "_pgmptr",
            "_wpgmptr",
            "_environ",
            "__initenv",
            "_wenviron",
            "__winitenv",
            "_iob",
            "_daylight",
            "_dstbias",
            "_timezone",
            "_tzname",
            "__mb_cur_max",
        ];

        for dll in ["msvcrt.dll", "ucrtbase.dll", "vcruntime140.dll"] {
            for sym in MAPPED_CRT_DATA_EXPORTS {
                assert!(
                    is_known_crt_data_export(dll, sym),
                    "{dll}!{sym} must be recognized by is_known_crt_data_export"
                );
            }
            for non_data_sym in [
                "malloc",
                "free",
                "printf",
                "exit",
                "__set_app_type",
                "ExitProcess",
                "__unknown_crt_data",
            ] {
                assert!(
                    !is_known_crt_data_export(dll, non_data_sym),
                    "{dll}!{non_data_sym} must not be classified as a CRT data export"
                );
            }
        }

        for non_crt_dll in ["kernel32.dll", "user32.dll", "advapi32.dll", "qpdf30.dll"] {
            assert!(!is_known_crt_data_export(non_crt_dll, "__winitenv"));
            assert!(!is_known_crt_data_export(non_crt_dll, "__initenv"));
            assert!(!is_known_crt_data_export(non_crt_dll, "_commode"));
        }
    }
}
