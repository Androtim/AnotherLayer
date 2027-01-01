//! Built-from-scratch PE64 runtime image mapper, binder, W^X memory protector,
//! IAT trampoline dispatcher, and native x86-64 execution runner (`al-runtime`).
//!
//! Written strictly from public Microsoft PE/COFF, Windows x64 ABI, and AMD64 specifications.
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format
// Spec: https://learn.microsoft.com/en-us/cpp/build/x64-calling-convention

pub mod binder;
pub mod d3d12_com_boot;
pub mod diagnostics;
pub mod dxgi_window_boot;
pub mod e2e_pipeline;
pub mod export_forwarder;
pub mod external_exec;
pub mod frame_pacer;
pub mod full_com_boot;
#[cfg(all(windows, target_arch = "x86_64"))]
mod guest_tls;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod linux_abi;
pub mod m7_full_stack;
pub mod mapper;
pub mod module_lifecycle;
pub mod pe64_boot;
pub mod plugin_host;
pub mod plugin_loader;
pub mod seh;
pub mod seh_dispatch;
pub mod seh_unwind;
pub mod seh_unwind_ex;

pub use al_rhi::{
    benchmark_frame_arena_zero_alloc, build_simulated_draw_command_list,
    translate_guest_commands_into_slot, FrameArena, FrameArenaBenchReport, FRAME_ARENA_SLOTS,
};
pub use binder::{
    bind_and_prepare_pe64, BoundIatEntry, BoundPe64Image, BoundTlsState, Pe64Runtime,
    PerThreadStaticTls, RuntimeBindConfig, RuntimeExecutionReport,
};
pub use d3d12_com_boot::{
    build_d3d12_com_guest_pe64, run_d3d12_com_pipeline, D3d12ComReport, D3d12ComRunOutput,
};
pub use diagnostics::{
    access_kind_label, dedupe_sorted_symbols, linux_signal_name, path_has_parent_traversal,
    pe_arch_diagnostic, redact_and_sanitize_diagnostic, validate_cli_path, validate_plugin_id_arg,
    win64_exception_name, GuestFaultDiagnostic, MissingImportSummary, PdataFunctionRange,
};
pub use dxgi_window_boot::{
    run_dxgi_window_self_test, DxgiWindowSelfTestOutput, DxgiWindowSelfTestReport,
};
pub use external_exec::{
    execute_external_pe64_bytes, execute_external_pe64_bytes_with_plugins,
    execute_external_pe64_file, execute_external_pe64_file_with_plugins,
    inspect_external_pe64_bytes, inspect_external_pe64_file, parse_guest_args_string,
    ExternalDllAudit, ExternalExecConfig, ExternalExecReport, ExternalPe64Inspection,
    ExternalSectionInfo, ExternalSymbolBinding, ExternalSymbolBindingKind, SymbolCallStat,
};
pub use frame_pacer::{FramePaceStats, FramePaceTarget, FramePacer, PacedFrameSample};
pub use full_com_boot::{
    build_full_com_dxbc_guest_pe64, run_full_com_pipeline, FullComReport, FullComRunOutput,
};
pub use m7_full_stack::{
    run_m7_full_stack_torture, M7FullStackReport, M7_FS_AUDIO_FRAMES_PER_VIDEO_FRAME,
    M7_FS_TOTAL_AUDIO_FRAMES,
};
pub use mapper::{ExecutableThunkArena, MappedPe64Image, MappedSectionProtection, PageProtection};
pub use pe64_boot::{
    build_realistic_boot_pe64, run_pe64_boot_pipeline, Pe64BootReport, Pe64BootRunOutput,
};
pub use plugin_host::{
    format_rejection_reason, inspect_prewarm_manifest, PluginHost, PluginHostConfig,
    PluginStartupSummary, PrewarmEntryPreview, PrewarmHost, PrewarmManifestSummary,
    PrewarmStartupReport, RuntimeHostOptions, RuntimeHostSession, RuntimeHostShutdownSummary,
    DEFAULT_PLUGINS_DIR,
};
pub use seh::{RuntimeFunctionEntry, SehUnwindTable};
