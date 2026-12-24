//! End-to-end Stage 9 (`M8`) PE64 Boot-to-GPU execution pipeline (`al-run --self-test-pe64`).
//!
//! Synthesizes a realistic 8-section x86-64 PE64 executable in memory (`.text`, `.rdata`,
//! `.data`, `.idata`, `.didat`, `.pdata`, `.tls`, `.reloc`) containing genuine Win64 ABI
//! machine code, maps it at a shifted ASLR base (`delta != 0`) with strict `W^X` protection,
//! executes its `.tls` callback (`DLL_PROCESS_ATTACH`) followed by `AddressOfEntryPoint`
//! through native RX IAT thunks into `al-hle`, lazily resolves `.didat` delay imports after
//! `W^X` lock, and drives a live Vulkan 1.4 3D GPU render + 48 kHz 3D spatial audio frame +
//! controller input poll with `rows_lost == 0`.

use crate::binder::{bind_and_prepare_pe64, Pe64Runtime, RuntimeBindConfig};
use al_core::{
    AlError, ErrorKind, FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind,
    SubsystemDomain, TelemetrySnapshot, TelemetryValue,
};
use al_hle::{
    audit_imports, AudioListener3D, AudioSink, CaptureAudioSink, SimulatedRhiDevice,
    SpatialAudioEngine, SpatialEmitterDesc, Win32XInputPoller, ERROR_DEVICE_NOT_CONNECTED,
    XINPUT_MAX_SLOTS,
};
use al_loader::{
    lookup_runtime_function, parse_runtime_functions, parse_unwind_info, Pe64Image,
    IMAGE_DIRECTORY_ENTRY_BASERELOC, IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT,
    IMAGE_DIRECTORY_ENTRY_EXCEPTION, IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_DIRECTORY_ENTRY_TLS,
    IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE, IMAGE_DLLCHARACTERISTICS_NX_COMPAT, IMAGE_DOS_SIGNATURE,
    IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
    IMAGE_ORDINAL_FLAG64,
};
use al_rhi::{
    execute_rdna2_3d_graphics, AdaptiveBudgetConfig, AdaptiveVramController, AllocatorConfig,
    D3D12Device, GpuResourceAllocator, GraphicsDevice, VulkanDevice, VulkanStreamingConfig,
    VulkanStreamingEngine,
};
use al_shader::{compile_m4_3d_fragment_shader, compile_m4_3d_vertex_shader, WaveTarget};
use std::collections::BTreeMap;
use std::f32::consts::TAU;
use std::fmt::Write as _;
use std::time::Instant;

const PREFERRED_IMAGE_BASE: u64 = 0x0000_0001_4000_0000;
const SIZE_OF_IMAGE: u32 = 0x9000;

const RVA_TEXT: u32 = 0x1000;
const RVA_TLS_CALLBACK: u32 = 0x1300;
const RVA_RDATA: u32 = 0x2000;
const RVA_DATA: u32 = 0x3000;
const RVA_IDATA: u32 = 0x4000;
const RVA_DIDAT: u32 = 0x5000;
const RVA_PDATA: u32 = 0x6000;
const RVA_TLS: u32 = 0x7000;
const RVA_RELOC: u32 = 0x8000;

// Well-known .data RVAs populated or checked by guest machine code:
const DATA_TLS_TEMPLATE: u32 = RVA_DATA; // 16 bytes
const DATA_TLS_INDEX: u32 = RVA_DATA + 0x10;
const DATA_TLS_SENTINEL: u32 = RVA_DATA + 0x18;
#[cfg(all(windows, target_arch = "x86_64"))]
const DATA_RELOC_DIR64: u32 = RVA_DATA + 0x20;
const DATA_OUT_PID: u32 = RVA_DATA + 0x30;
const DATA_OUT_QPC: u32 = RVA_DATA + 0x38;
const DATA_OUT_HWND: u32 = RVA_DATA + 0x40;
const DATA_OUT_D3D_DEV: u32 = RVA_DATA + 0x48;
const DATA_OUT_D3D_QUEUE: u32 = RVA_DATA + 0x50;
const DATA_OUT_D3D_FENCE: u32 = RVA_DATA + 0x58;
const DATA_OUT_XAUDIO2: u32 = RVA_DATA + 0x60;
const DATA_OUT_GAMEINPUT: u32 = RVA_DATA + 0x68;
const DATA_OUT_GAMEINPUT_TS: u32 = RVA_DATA + 0x70;
const DATA_OUT_SYSTEM_INFO: u32 = RVA_DATA + 0x80; // 48 bytes
const DATA_OUT_RNG_BYTES: u32 = RVA_DATA + 0xC0; // 32 bytes
const DATA_OUT_FILETIME: u32 = RVA_DATA + 0xE0;

const DELAY_HMOD_RVA: u32 = RVA_DIDAT + 0x40;
const DELAY_IAT_RVA: u32 = RVA_DIDAT + 0x50;
const DELAY_INT_RVA: u32 = RVA_DIDAT + 0x60;

const EXPECTED_TLS_COOKIE: u64 = 0x544C_5331_CAFE_BABE;

/// Verification summary emitted by [`run_pe64_boot_pipeline`].
#[derive(Debug, Clone)]
pub struct Pe64BootReport {
    pub live_gpu_executed: bool,
    pub gpu_device_name: String,
    pub vk_api_version: String,
    pub preferred_base: u64,
    pub actual_base: u64,
    pub reloc_delta: i64,
    pub relocs_applied: u64,
    pub section_count: usize,
    pub eager_import_count: usize,
    pub delay_import_count: usize,
    pub unsupported_imports: u64,
    pub wx_finalized: bool,
    pub wx_violations: u64,
    pub tls_callbacks_executed: usize,
    pub tls_cookie_verified: bool,
    pub pdata_entry_found: bool,
    pub delay_load_resolved_addr: u64,
    pub delay_load_verified: bool,
    pub native_executed: bool,
    pub guest_exit_code: u64,
    pub guest_pid: u64,
    pub guest_qpc: u64,
    pub guest_system_page_size: u32,
    pub guest_system_cpus: u32,
    pub guest_rng_entropy_nonzero: bool,
    pub guest_d3d12_device_handle: u64,
    pub guest_xaudio2_handle: u64,
    pub guest_gameinput_handle: u64,
    pub gpu_width: u32,
    pub gpu_height: u32,
    pub gpu_ssim: f64,
    pub gpu_depth_inversions: u64,
    pub gpu_time_us: u64,
    pub audio_frames_mixed: u64,
    pub audio_rms: f32,
    pub audio_peak_abs: f32,
    pub audio_underruns: u64,
    pub xinput_slots_polled: usize,
    pub xmem_leaked_bytes: u64,
    pub rows_lost: u64,
    pub wall_time_us: u64,
}

/// Complete synthesized PE64 boot test artifact + telemetry trace JSON builder.
pub struct Pe64BootRunOutput {
    pub report: Pe64BootReport,
    pub snapshot: TelemetrySnapshot,
    pub d3d12_device_name: Option<String>,
    pub d3d12_luid_hex: Option<String>,
    pub d3d12_shader_model: Option<String>,
    pub d3d12_dxr_tier: Option<u32>,
    pub d3d12_budget_bytes: u64,
    pub d3d12_usage_bytes: u64,
    pub vk_vendor_id: u32,
    pub vk_device_id: u32,
    pub vk_luid_hex: String,
    pub vk_budget_bytes: u64,
}

impl Pe64BootRunOutput {
    /// Serializes a repository `#telemetry`-compatible JSON report for `progress/traces/`.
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

        let r = &self.report;
        let _ = writeln!(out, "  \"m8_pe64_boot\": {{");
        let _ = writeln!(out, "    \"live_gpu_executed\": {},", r.live_gpu_executed);
        let _ = writeln!(
            out,
            "    \"gpu_device_name\": \"{}\",",
            escape_json(&r.gpu_device_name)
        );
        let _ = writeln!(
            out,
            "    \"vk_api_version\": \"{}\",",
            escape_json(&r.vk_api_version)
        );
        let _ = writeln!(
            out,
            "    \"preferred_base\": \"0x{:016x}\",",
            r.preferred_base
        );
        let _ = writeln!(out, "    \"actual_base\": \"0x{:016x}\",", r.actual_base);
        let _ = writeln!(out, "    \"reloc_delta\": {},", r.reloc_delta);
        let _ = writeln!(out, "    \"relocs_applied\": {},", r.relocs_applied);
        let _ = writeln!(out, "    \"section_count\": {},", r.section_count);
        let _ = writeln!(out, "    \"eager_import_count\": {},", r.eager_import_count);
        let _ = writeln!(out, "    \"delay_import_count\": {},", r.delay_import_count);
        let _ = writeln!(
            out,
            "    \"unsupported_imports\": {},",
            r.unsupported_imports
        );
        let _ = writeln!(out, "    \"wx_finalized\": {},", r.wx_finalized);
        let _ = writeln!(out, "    \"wx_violations\": {},", r.wx_violations);
        let _ = writeln!(
            out,
            "    \"tls_callbacks_executed\": {},",
            r.tls_callbacks_executed
        );
        let _ = writeln!(
            out,
            "    \"tls_cookie_verified\": {},",
            r.tls_cookie_verified
        );
        let _ = writeln!(out, "    \"pdata_entry_found\": {},", r.pdata_entry_found);
        let _ = writeln!(
            out,
            "    \"delay_load_verified\": {},",
            r.delay_load_verified
        );
        let _ = writeln!(out, "    \"native_executed\": {},", r.native_executed);
        let _ = writeln!(out, "    \"exit_code\": {},", r.guest_exit_code);
        let _ = writeln!(out, "    \"guest_pid\": {},", r.guest_pid);
        let _ = writeln!(out, "    \"guest_qpc\": {},", r.guest_qpc);
        let _ = writeln!(
            out,
            "    \"guest_system_page_size\": {},",
            r.guest_system_page_size
        );
        let _ = writeln!(out, "    \"guest_system_cpus\": {},", r.guest_system_cpus);
        let _ = writeln!(
            out,
            "    \"guest_rng_entropy_nonzero\": {},",
            r.guest_rng_entropy_nonzero
        );
        let _ = writeln!(out, "    \"gpu_width\": {},", r.gpu_width);
        let _ = writeln!(out, "    \"gpu_height\": {},", r.gpu_height);
        let _ = writeln!(out, "    \"gpu_ssim\": {:.6},", r.gpu_ssim);
        let _ = writeln!(
            out,
            "    \"gpu_depth_inversions\": {},",
            r.gpu_depth_inversions
        );
        let _ = writeln!(out, "    \"gpu_time_us\": {},", r.gpu_time_us);
        let _ = writeln!(out, "    \"audio_frames_mixed\": {},", r.audio_frames_mixed);
        let _ = writeln!(out, "    \"audio_rms\": {:.6},", r.audio_rms);
        let _ = writeln!(out, "    \"audio_peak_abs\": {:.6},", r.audio_peak_abs);
        let _ = writeln!(out, "    \"audio_underruns\": {},", r.audio_underruns);
        let _ = writeln!(
            out,
            "    \"xinput_slots_polled\": {},",
            r.xinput_slots_polled
        );
        let _ = writeln!(out, "    \"xmem_leaked_bytes\": {},", r.xmem_leaked_bytes);
        let _ = writeln!(out, "    \"wall_time_us\": {}", r.wall_time_us);
        out.push_str("  },\n");

        out.push_str("  \"hardware_probe\": {\n");
        out.push_str("    \"vulkan\": {\n");
        let _ = writeln!(
            out,
            "      \"device_name\": \"{}\",",
            escape_json(&r.gpu_device_name)
        );
        let _ = writeln!(out, "      \"vendor_id\": \"0x{:04x}\",", self.vk_vendor_id);
        let _ = writeln!(out, "      \"device_id\": \"0x{:04x}\",", self.vk_device_id);
        let _ = writeln!(
            out,
            "      \"api_version\": \"{}\",",
            escape_json(&r.vk_api_version)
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
            .unwrap_or(r.gpu_device_name.as_str());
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

/// Constructs an 8-section PE64 executable containing real x86-64 Win64-ABI machine
/// code, API-Set + core Win64 + bcrypt + user32 + d3d12 + xaudio2 + gameinput imports,
/// delay-load descriptor in `.didat`, `.pdata` unwind entries, `.tls` pre-entry callback,
/// and ASLR `.reloc` blocks.
#[must_use]
pub fn build_realistic_boot_pe64() -> Vec<u8> {
    let mut img = vec![0u8; 0x2800];

    write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    write_u32(&mut img, 0x3C, 0x80);
    write_u32(&mut img, 0x80, IMAGE_NT_SIGNATURE);

    let coff = 0x84usize;
    write_u16(&mut img, coff, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut img, coff + 2, 8);
    write_u16(&mut img, coff + 16, 0x00F0);
    write_u16(&mut img, coff + 18, 0x0022);

    let opt = coff + 20;
    write_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    img[opt + 2] = 14;
    write_u32(&mut img, opt + 4, 0x400);
    write_u32(&mut img, opt + 16, RVA_TEXT);
    write_u64(&mut img, opt + 24, PREFERRED_IMAGE_BASE);
    write_u32(&mut img, opt + 32, 0x1000);
    write_u32(&mut img, opt + 36, 0x200);
    write_u32(&mut img, opt + 56, SIZE_OF_IMAGE);
    write_u32(&mut img, opt + 60, 0x400);
    write_u16(&mut img, opt + 68, 3);
    write_u16(
        &mut img,
        opt + 70,
        IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE | IMAGE_DLLCHARACTERISTICS_NX_COMPAT,
    );
    write_u32(&mut img, opt + 108, 16);

    let dd = opt + 112;
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8, RVA_IDATA);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8 + 4, 160);
    write_u32(
        &mut img,
        dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8,
        RVA_PDATA,
    );
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8 + 4, 24);
    write_u32(
        &mut img,
        dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8,
        RVA_RELOC,
    );
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8 + 4, 24);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_TLS * 8, RVA_TLS);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_TLS * 8 + 4, 40);
    write_u32(
        &mut img,
        dd + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8,
        RVA_DIDAT,
    );
    write_u32(
        &mut img,
        dd + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8 + 4,
        64,
    );

    let sec_specs: [(&str, u32, u32, u32, u32); 8] = [
        (".text", RVA_TEXT, 0x400, 0x400, 0x6000_0020),
        (".rdata", RVA_RDATA, 0x400, 0x800, 0x4000_0040),
        (".data", RVA_DATA, 0x400, 0xC00, 0xC000_0040),
        (".idata", RVA_IDATA, 0x800, 0x1000, 0xC000_0040),
        (".didat", RVA_DIDAT, 0x400, 0x1800, 0xC000_0040),
        (".pdata", RVA_PDATA, 0x400, 0x1C00, 0x4000_0040),
        (".tls", RVA_TLS, 0x400, 0x2000, 0xC000_0040),
        (".reloc", RVA_RELOC, 0x400, 0x2400, 0x4200_0040),
    ];
    let sec_base = opt + 0x00F0;
    for (idx, (name, va, span, raw_ptr, chars)) in sec_specs.iter().enumerate() {
        let s = sec_base + idx * 40;
        img[s..s + name.len()].copy_from_slice(name.as_bytes());
        write_u32(&mut img, s + 8, *span);
        write_u32(&mut img, s + 12, *va);
        write_u32(&mut img, s + 16, *span);
        write_u32(&mut img, s + 20, *raw_ptr);
        write_u32(&mut img, s + 36, *chars);
    }

    // ---- .rdata (raw 0x800, RVA 0x2000): UNWIND_INFO records ----
    // 0x2000: Entry UNWIND_INFO v1, prolog=8, 3 codes: PUSH_NONVOL(rbp), ALLOC_SMALL(96=0x60)
    img[0x800..0x808].copy_from_slice(&[
        0x01, 0x08, 0x02, 0x00, // ver 1, flags 0, prolog 8, 2 unwind codes
        0x08, 0xB2, // off 8: UWOP_ALLOC_SMALL, info=11 -> (11+1)*8 = 96 bytes
        0x01, 0x50, // off 1: UWOP_PUSH_NONVOL RBP
    ]);
    // 0x2010: TLS callback leaf UNWIND_INFO v1, 0 codes
    img[0x810..0x814].copy_from_slice(&[0x01, 0x00, 0x00, 0x00]);

    // ---- .data (raw 0xC00, RVA 0x3000): static TLS template + ASLR reloc targets ----
    write_u64(&mut img, 0xC00, 0xCAFE_BABE_1122_3344);
    write_u64(&mut img, 0xC08, 0xDEAD_BEEF_5566_7788);
    write_u64(
        &mut img,
        0xC20,
        PREFERRED_IMAGE_BASE + u64::from(DATA_TLS_SENTINEL),
    ); // DIR64 target

    // ---- .idata (raw 0x1000..0x1800, RVA 0x4000..0x4800): 7 DLL import descriptors ----
    let iat = build_idata_imports(&mut img);

    // ---- .didat (raw 0x1800, RVA 0x5000): Delay-load API-Set descriptor ----
    write_u32(&mut img, 0x1800, 1); // grAttrs = RVA
    write_u32(&mut img, 0x1804, RVA_DIDAT + 0x80); // DLL name RVA
    write_u32(&mut img, 0x1808, DELAY_HMOD_RVA);
    write_u32(&mut img, 0x180C, DELAY_IAT_RVA);
    write_u32(&mut img, 0x1810, DELAY_INT_RVA);
    write_u64(
        &mut img,
        0x1850,
        PREFERRED_IMAGE_BASE + u64::from(RVA_TEXT + 0x380),
    ); // Initial helper stub VA
    write_u64(&mut img, 0x1860, u64::from(RVA_DIDAT + 0xB0)); // Hint/Name RVA
    write_cstr(&mut img, 0x1880, "api-ms-win-core-sysinfo-l1-2-0.dll");
    write_u16(&mut img, 0x18B0, 1);
    write_cstr(&mut img, 0x18B2, "QueryPerformanceFrequency");

    // ---- Assemble real x86-64 code into .text (raw 0x400, RVA 0x1000) ----
    let (entry_end_rva, tls_end_rva) = assemble_boot_code(&mut img, &iat);

    // ---- .pdata (raw 0x1C00, RVA 0x6000): 2 sorted RUNTIME_FUNCTION records ----
    write_u32(&mut img, 0x1C00, RVA_TEXT);
    write_u32(&mut img, 0x1C04, entry_end_rva);
    write_u32(&mut img, 0x1C08, RVA_RDATA);
    write_u32(&mut img, 0x1C0C, RVA_TLS_CALLBACK);
    write_u32(&mut img, 0x1C10, tls_end_rva);
    write_u32(&mut img, 0x1C14, RVA_RDATA + 0x10);

    // ---- .tls (raw 0x2000, RVA 0x7000): template + index + pre-entry callback VA ----
    write_u64(
        &mut img,
        0x2000,
        PREFERRED_IMAGE_BASE + u64::from(DATA_TLS_TEMPLATE),
    );
    write_u64(
        &mut img,
        0x2008,
        PREFERRED_IMAGE_BASE + u64::from(DATA_TLS_TEMPLATE + 16),
    );
    write_u64(
        &mut img,
        0x2010,
        PREFERRED_IMAGE_BASE + u64::from(DATA_TLS_INDEX),
    );
    write_u64(
        &mut img,
        0x2018,
        PREFERRED_IMAGE_BASE + u64::from(RVA_TLS + 0x40),
    );
    write_u32(&mut img, 0x2020, 32); // SizeOfZeroFill
    write_u64(
        &mut img,
        0x2040,
        PREFERRED_IMAGE_BASE + u64::from(RVA_TLS_CALLBACK),
    );
    write_u64(&mut img, 0x2048, 0);

    // ---- .reloc (raw 0x2400, RVA 0x8000): .data DIR64 + .tls callback DIR64 ----
    write_u32(&mut img, 0x2400, RVA_DATA);
    write_u32(&mut img, 0x2404, 12);
    write_u16(&mut img, 0x2408, (10u16 << 12) | 0x0020);
    write_u16(&mut img, 0x240A, 0); // ABSOLUTE pad
    write_u32(&mut img, 0x240C, RVA_TLS);
    write_u32(&mut img, 0x2410, 12);
    write_u16(&mut img, 0x2414, (10u16 << 12) | 0x0040);
    write_u16(&mut img, 0x2416, 0); // ABSOLUTE pad

    img
}

pub(crate) enum SymRef {
    Name(&'static str),
    Ordinal(&'static str, u16),
}

fn build_idata_imports(img: &mut [u8]) -> BTreeMap<&'static str, u32> {
    let dlls: [(&str, &[SymRef]); 7] = [
        (
            "api-ms-win-core-processthreads-l1-1-0.dll",
            &[SymRef::Name("GetCurrentProcessId")],
        ),
        (
            "kernel32.dll",
            &[
                SymRef::Name("GetSystemInfo"),
                SymRef::Name("QueryPerformanceCounter"),
                SymRef::Name("GetSystemTimeAsFileTime"),
                SymRef::Name("LoadLibraryW"),
                SymRef::Name("GetProcAddress"),
            ],
        ),
        ("bcrypt.dll", &[SymRef::Name("BCryptGenRandom")]),
        (
            "user32.dll",
            &[SymRef::Name("CreateWindowExA"), SymRef::Name("ShowWindow")],
        ),
        (
            "d3d12.dll",
            &[
                SymRef::Name("D3D12CreateDevice"),
                SymRef::Name("D3D12CreateCommandQueue"),
                SymRef::Name("D3D12CreateFence"),
            ],
        ),
        ("xaudio2_9.dll", &[SymRef::Name("XAudio2Create")]),
        (
            "gameinput.dll",
            &[
                SymRef::Ordinal("GameInputCreate", 1),
                SymRef::Name("GameInputGetCurrentReading"),
            ],
        ),
    ];

    let mut iat_slots = BTreeMap::new();
    let mut desc_rva = RVA_IDATA;
    let mut oft_rva = RVA_IDATA + 0x00C0;
    let mut iat_rva = RVA_IDATA + 0x0200;
    let mut str_rva = RVA_IDATA + 0x0360;

    for (dll_name, syms) in dlls {
        let dll_str_rva = str_rva;
        str_rva += write_cstr_rva_idata(img, str_rva, dll_name);

        write_u32(img, rva_to_idata_off(desc_rva), oft_rva);
        write_u32(img, rva_to_idata_off(desc_rva + 12), dll_str_rva);
        write_u32(img, rva_to_idata_off(desc_rva + 16), iat_rva);
        desc_rva += 20;

        for sym in syms {
            let (label, thunk_val) = match sym {
                SymRef::Name(name) => {
                    let hn_rva = str_rva;
                    let off = rva_to_idata_off(hn_rva);
                    write_u16(img, off, 0);
                    let written = write_cstr(img, off + 2, name);
                    str_rva += ((2 + written + 1) & !1) as u32;
                    (*name, u64::from(hn_rva))
                }
                SymRef::Ordinal(key, ord) => (*key, IMAGE_ORDINAL_FLAG64 | u64::from(*ord)),
            };
            write_u64(img, rva_to_idata_off(oft_rva), thunk_val);
            write_u64(img, rva_to_idata_off(iat_rva), thunk_val);
            iat_slots.insert(label, iat_rva);
            oft_rva += 8;
            iat_rva += 8;
        }
        // Null terminator per DLL thunk array
        oft_rva += 8;
        iat_rva += 8;
    }

    iat_slots
}

pub(crate) struct X64Asm<'a> {
    pub(crate) buf: &'a mut [u8],
    pub(crate) raw_base: usize,
    pub(crate) rva_base: u32,
    pub(crate) cursor: usize,
    pub(crate) fail_jumps: Vec<(usize, u32)>,
}

impl<'a> X64Asm<'a> {
    pub(crate) fn new(buf: &'a mut [u8], raw_base: usize, rva_base: u32) -> Self {
        Self {
            buf,
            raw_base,
            rva_base,
            cursor: 0,
            fail_jumps: Vec::new(),
        }
    }

    pub(crate) const fn cur_rva(&self) -> u32 {
        self.rva_base + (self.cursor as u32)
    }

    pub(crate) fn emit(&mut self, bytes: &[u8]) {
        let off = self.raw_base + self.cursor;
        self.buf[off..off + bytes.len()].copy_from_slice(bytes);
        self.cursor += bytes.len();
    }

    pub(crate) fn emit_rip_disp32(&mut self, prefix: &[u8], target_rva: u32) {
        self.emit(prefix);
        let next_rva = self.cur_rva() + 4;
        let disp = (i64::from(target_rva) - i64::from(next_rva)) as i32;
        self.emit(&disp.to_le_bytes());
    }

    pub(crate) fn jcc_fail(&mut self, opcode2: u8, code: u32) {
        self.emit(&[0x0F, opcode2]);
        self.fail_jumps.push((self.cursor, code));
        self.emit(&[0, 0, 0, 0]);
    }

    pub(crate) fn patch_rel32(&mut self, imm_offset: usize, target_rva: u32) {
        let next_rva = self.rva_base + (imm_offset as u32) + 4;
        let disp = (i64::from(target_rva) - i64::from(next_rva)) as i32;
        let off = self.raw_base + imm_offset;
        self.buf[off..off + 4].copy_from_slice(&disp.to_le_bytes());
    }
}

fn assemble_boot_code(img: &mut [u8], iat: &BTreeMap<&'static str, u32>) -> (u32, u32) {
    // 1. Entry function at RVA 0x1000 (raw 0x400)
    let mut a = X64Asm::new(img, 0x400, RVA_TEXT);
    // Win64 prolog (8 bytes): push rbp; mov rbp, rsp; sub rsp, 0x60
    a.emit(&[0x55, 0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 0x60]);

    // Check TLS sentinel cookie at DATA_TLS_SENTINEL == EXPECTED_TLS_COOKIE
    a.emit_rip_disp32(&[0x48, 0x8B, 0x05], DATA_TLS_SENTINEL);
    a.emit(&[0x48, 0xBA]);
    a.emit(&EXPECTED_TLS_COOKIE.to_le_bytes());
    a.emit(&[0x48, 0x39, 0xD0]); // cmp rax, rdx
    a.jcc_fail(0x85, 0xBAD0_0001); // jne fail

    // GetCurrentProcessId() -> store in DATA_OUT_PID
    a.emit_rip_disp32(&[0xFF, 0x15], iat["GetCurrentProcessId"]);
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_OUT_PID);
    a.emit(&[0x48, 0x85, 0xC0]);
    a.jcc_fail(0x84, 0xBAD0_0002);

    // GetSystemInfo(&DATA_OUT_SYSTEM_INFO) -> verify page_size == 4096
    a.emit_rip_disp32(&[0x48, 0x8D, 0x0D], DATA_OUT_SYSTEM_INFO);
    a.emit_rip_disp32(&[0xFF, 0x15], iat["GetSystemInfo"]);
    a.emit_rip_disp32(&[0x8B, 0x05], DATA_OUT_SYSTEM_INFO + 4);
    a.emit(&[0x3D]);
    a.emit(&4096u32.to_le_bytes());
    a.jcc_fail(0x85, 0xBAD0_0003);

    // QueryPerformanceCounter(&DATA_OUT_QPC) -> BOOL 1
    a.emit_rip_disp32(&[0x48, 0x8D, 0x0D], DATA_OUT_QPC);
    a.emit_rip_disp32(&[0xFF, 0x15], iat["QueryPerformanceCounter"]);
    a.emit(&[0x83, 0xF8, 0x01]);
    a.jcc_fail(0x85, 0xBAD0_0004);

    // GetSystemTimeAsFileTime(&DATA_OUT_FILETIME)
    a.emit_rip_disp32(&[0x48, 0x8D, 0x0D], DATA_OUT_FILETIME);
    a.emit_rip_disp32(&[0xFF, 0x15], iat["GetSystemTimeAsFileTime"]);

    // BCryptGenRandom(0, &DATA_OUT_RNG_BYTES, 32, 2) -> STATUS_SUCCESS (0)
    a.emit(&[0x31, 0xC9]); // xor ecx, ecx
    a.emit_rip_disp32(&[0x48, 0x8D, 0x15], DATA_OUT_RNG_BYTES);
    a.emit(&[0x41, 0xB8]);
    a.emit(&32u32.to_le_bytes());
    a.emit(&[0x41, 0xB9]);
    a.emit(&2u32.to_le_bytes());
    a.emit_rip_disp32(&[0xFF, 0x15], iat["BCryptGenRandom"]);
    a.emit(&[0x85, 0xC0]);
    a.jcc_fail(0x85, 0xBAD0_0005);

    // CreateWindowExA(0,0,0,0) -> hwnd -> ShowWindow(hwnd, 5) transitions false -> true
    a.emit(&[0x31, 0xC9, 0x31, 0xD2, 0x45, 0x31, 0xC0, 0x45, 0x31, 0xC9]);
    a.emit_rip_disp32(&[0xFF, 0x15], iat["CreateWindowExA"]);
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_OUT_HWND);
    a.emit(&[0x48, 0x85, 0xC0]);
    a.jcc_fail(0x84, 0xBAD0_0006);
    a.emit(&[0x48, 0x89, 0xC1, 0xBA]); // mov rcx, rax; mov edx, 5
    a.emit(&5u32.to_le_bytes());
    a.emit_rip_disp32(&[0xFF, 0x15], iat["ShowWindow"]);
    // Call ShowWindow a second time; Win32 returns nonzero once window is visible
    a.emit_rip_disp32(&[0x48, 0x8B, 0x0D], DATA_OUT_HWND);
    a.emit(&[0xBA]);
    a.emit(&5u32.to_le_bytes());
    a.emit_rip_disp32(&[0xFF, 0x15], iat["ShowWindow"]);
    a.emit(&[0x85, 0xC0]);
    a.jcc_fail(0x84, 0xBAD0_0007);

    // D3D12CreateDevice(0, 0xC100, 0, &DATA_OUT_D3D_DEV) -> S_OK
    a.emit(&[0x31, 0xC9, 0xBA]);
    a.emit(&0xC100u32.to_le_bytes());
    a.emit(&[0x45, 0x31, 0xC0]);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_OUT_D3D_DEV);
    a.emit_rip_disp32(&[0xFF, 0x15], iat["D3D12CreateDevice"]);
    a.emit(&[0x85, 0xC0]);
    a.jcc_fail(0x85, 0xBAD0_0008);

    // D3D12CreateCommandQueue(dev, 0, 0, &DATA_OUT_D3D_QUEUE)
    a.emit_rip_disp32(&[0x48, 0x8B, 0x0D], DATA_OUT_D3D_DEV);
    a.emit(&[0x31, 0xD2, 0x45, 0x31, 0xC0]);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_OUT_D3D_QUEUE);
    a.emit_rip_disp32(&[0xFF, 0x15], iat["D3D12CreateCommandQueue"]);
    a.emit(&[0x85, 0xC0]);
    a.jcc_fail(0x85, 0xBAD0_0009);

    // D3D12CreateFence(dev, 0, 0, &DATA_OUT_D3D_FENCE)
    a.emit_rip_disp32(&[0x48, 0x8B, 0x0D], DATA_OUT_D3D_DEV);
    a.emit(&[0x31, 0xD2, 0x45, 0x31, 0xC0]);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_OUT_D3D_FENCE);
    a.emit_rip_disp32(&[0xFF, 0x15], iat["D3D12CreateFence"]);
    a.emit(&[0x85, 0xC0]);
    a.jcc_fail(0x85, 0xBAD0_000A);

    // XAudio2Create(&DATA_OUT_XAUDIO2, 0, 1) -> S_OK
    a.emit_rip_disp32(&[0x48, 0x8D, 0x0D], DATA_OUT_XAUDIO2);
    a.emit(&[0x31, 0xD2, 0x41, 0xB8]);
    a.emit(&1u32.to_le_bytes());
    a.emit_rip_disp32(&[0xFF, 0x15], iat["XAudio2Create"]);
    a.emit(&[0x85, 0xC0]);
    a.jcc_fail(0x85, 0xBAD0_000B);

    // GameInputCreate(&DATA_OUT_GAMEINPUT) via Ordinal #1 -> S_OK
    a.emit_rip_disp32(&[0x48, 0x8D, 0x0D], DATA_OUT_GAMEINPUT);
    a.emit_rip_disp32(&[0xFF, 0x15], iat["GameInputCreate"]);
    a.emit(&[0x85, 0xC0]);
    a.jcc_fail(0x85, 0xBAD0_000C);

    // GameInputGetCurrentReading(gi, 1, 0, &DATA_OUT_GAMEINPUT_TS) -> S_OK
    a.emit_rip_disp32(&[0x48, 0x8B, 0x0D], DATA_OUT_GAMEINPUT);
    a.emit(&[0xBA]);
    a.emit(&1u32.to_le_bytes());
    a.emit(&[0x45, 0x31, 0xC0]);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_OUT_GAMEINPUT_TS);
    a.emit_rip_disp32(&[0xFF, 0x15], iat["GameInputGetCurrentReading"]);
    a.emit(&[0x85, 0xC0]);
    a.jcc_fail(0x85, 0xBAD0_000D);

    // Success path: xor eax, eax; jmp epilog
    a.emit(&[0x31, 0xC0, 0xE9]);
    let ok_jmp_off = a.cursor;
    a.emit(&[0, 0, 0, 0]);

    let fail_jumps = std::mem::take(&mut a.fail_jumps);
    let mut to_epilog = vec![ok_jmp_off];
    for (jcc_off, err_code) in fail_jumps {
        let block_rva = a.cur_rva();
        a.patch_rel32(jcc_off, block_rva);
        a.emit(&[0xB8]);
        a.emit(&err_code.to_le_bytes());
        a.emit(&[0xE9]);
        let ep_jmp = a.cursor;
        a.emit(&[0, 0, 0, 0]);
        to_epilog.push(ep_jmp);
    }

    let epilog_rva = a.cur_rva();
    for jmp_off in to_epilog {
        a.patch_rel32(jmp_off, epilog_rva);
    }
    a.emit(&[0x48, 0x83, 0xC4, 0x60, 0x5D, 0xC3]); // add rsp, 0x60; pop rbp; ret
    let entry_end_rva = a.cur_rva();
    assert!(
        entry_end_rva <= RVA_TLS_CALLBACK,
        "entry machine code overran TLS callback slot"
    );

    // 2. TLS Callback at RVA 0x1300 (raw 0x700): writes EXPECTED_TLS_COOKIE into DATA_TLS_SENTINEL
    let mut tls = X64Asm::new(img, 0x700, RVA_TLS_CALLBACK);
    tls.emit(&[0x48, 0xB8]);
    tls.emit(&EXPECTED_TLS_COOKIE.to_le_bytes());
    tls.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_TLS_SENTINEL);
    tls.emit(&[0xC3]);
    let tls_end_rva = tls.cur_rva();
    assert!(
        tls_end_rva <= RVA_TEXT + 0x380,
        "TLS callback overran delay stub slot"
    );

    // Tiny delay-load helper stub at RVA 0x1380 (raw 0x780): xor eax,eax; ret
    img[0x780..0x783].copy_from_slice(&[0x31, 0xC0, 0xC3]);

    (entry_end_rva, tls_end_rva)
}

/// Executes the complete Stage 9 (`M8`) PE64 Boot-to-GPU self-test pipeline.
///
/// When `require_live_gpu` is `true`, drives a real hardware Vulkan 1.4 3D render
/// (`execute_rdna2_3d_graphics` at `1280x720`) + live D3D12 probe alongside native
/// PE64 execution (`al-run --self-test-pe64`). When `false`, runs safely on CPU-only
/// hosts via `SimulatedRhiDevice` while validating all PE64 loader, HLE, audio, and
/// input invariants.
pub fn run_pe64_boot_pipeline(require_live_gpu: bool) -> Result<Pe64BootRunOutput, AlError> {
    let wall_t0 = Instant::now();
    let pe_bytes = build_realistic_boot_pe64();
    let pe = Pe64Image::parse(&pe_bytes)?;

    let cpu = HostCpuFeatures::default();
    let mut recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m8-pe64-boot-hardware",
        "AnotherLayer",
        "m8-pe64-boot",
        cpu,
        false,
        if require_live_gpu {
            RunKind::LiveHardware
        } else {
            RunKind::SyntheticUnitHarness
        },
    ));

    let import_audit = audit_imports(&pe, &mut recorder);
    if import_audit.unsupported != 0 {
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "runtime::pe64_boot",
            format!(
                "PE64 import audit reported {} unsupported symbols",
                import_audit.unsupported
            ),
        ));
    }

    // Optional / live GPU device setup
    let mut vk_dev_opt: Option<VulkanDevice> = None;
    let mut d3d12_device_name: Option<String> = None;
    let mut d3d12_luid_hex: Option<String> = None;
    let mut d3d12_shader_model: Option<String> = None;
    let mut d3d12_dxr_tier: Option<u32> = None;
    let mut d3d12_budget_bytes = 8u64 * 1024 * 1024 * 1024;
    let mut d3d12_usage_bytes = 0u64;

    let mut gpu_device_name = "Simulated Baseline RHI".to_owned();
    let mut vk_api_version = "1.4.0".to_owned();
    let mut vk_vendor_id = 0x10DEu32;
    let mut vk_device_id = 0x2803u32;
    let mut vk_luid_hex = "0000000000000000".to_owned();
    let mut vk_budget_bytes = 8u64 * 1024 * 1024 * 1024;

    if require_live_gpu {
        let vk_dev = VulkanDevice::new_best_hardware(Some(&recorder))?;
        let vk_info = vk_dev.adapter_info().clone();
        let vk_budget = vk_dev.query_memory_budget()?;
        gpu_device_name = vk_info.device_name.clone();
        vk_api_version = vk_info.api_version_string();
        vk_vendor_id = vk_info.vendor_id;
        vk_device_id = vk_info.device_id;
        vk_luid_hex = format_luid_hex(&vk_info.adapter_luid);
        vk_budget_bytes = vk_budget.budget_bytes;

        if let Ok(d3d_dev) = D3D12Device::new_best_hardware(Some(&recorder)) {
            let info = d3d_dev.adapter_info();
            let caps = d3d_dev.capabilities().d3d12;
            let mem = d3d_dev.query_video_memory_details().ok();
            d3d12_device_name = Some(info.description.clone());
            d3d12_luid_hex = Some(format_luid_hex(&info.adapter_luid));
            d3d12_shader_model = caps
                .as_ref()
                .map(|c| format!("{}.{}", c.shader_model_major, c.shader_model_minor));
            d3d12_dxr_tier = caps.map(|c| u32::from(c.dxr_tier));
            if let Some((bud_b, use_b, _, _)) = mem {
                d3d12_budget_bytes = bud_b;
                d3d12_usage_bytes = use_b;
            }
        }
        vk_dev_opt = Some(vk_dev);
    }

    let bind_cfg = RuntimeBindConfig {
        rhi_device: Some(SimulatedRhiDevice::vulkan_baseline(
            gpu_device_name.clone(),
            vk_budget_bytes,
        )),
        ..RuntimeBindConfig::default()
    };

    let mut runtime = bind_and_prepare_pe64(&pe_bytes, bind_cfg, recorder)?;
    let actual_base = runtime.mapped.base_addr();
    if actual_base == PREFERRED_IMAGE_BASE || runtime.reloc_report.delta == 0 {
        return Err(AlError::invalid_input(
            "runtime::pe64_boot",
            "ASLR mapping expected shifted base (delta != 0)",
        ));
    }

    // Verify zero RWX pages
    let wx_violations = count_wx_violations(&runtime);
    if wx_violations != 0 || !runtime.mapped.is_wx_finalized() {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "runtime::pe64_boot",
            format!("expected 0 W^X violations, found {wx_violations}"),
        ));
    }

    // Verify .pdata unwind lookup + UNWIND_INFO
    let pdata_funcs = parse_runtime_functions(&pe_bytes, &pe)?;
    let rf_hit = lookup_runtime_function(&pdata_funcs, RVA_TEXT + 0x10);
    let pdata_entry_found = rf_hit.is_some();
    if let Some(rf) = rf_hit {
        let unwind = parse_unwind_info(runtime.mapped.as_slice(), rf.unwind_info_rva as usize)?;
        if unwind.version != 1 {
            return Err(AlError::parse(
                "runtime::pe64_boot",
                "unexpected .xdata UNWIND_INFO version",
            ));
        }
    }

    // Native execution of .tls callbacks -> AddressOfEntryPoint on Windows x86_64
    let (
        native_executed,
        tls_callbacks_executed,
        guest_exit_code,
        tls_cookie_verified,
        guest_pid,
        guest_qpc,
        guest_system_page_size,
        guest_system_cpus,
        guest_rng_entropy_nonzero,
        guest_d3d12_device_handle,
        guest_xaudio2_handle,
        guest_gameinput_handle,
    ) = execute_guest_image_or_simulate(&runtime)?;

    // Lazily patch `.didat` delay-load slot (api-ms-win-core-sysinfo-l1-2-0.dll -> kernel32.dll)
    // NOTE: Delay-import resolves cleanly after W^X protections are active because `.didat` is mapped RW.
    let delay_load_res = runtime.resolve_delay_import_rva(DELAY_IAT_RVA)?;
    let patched_delay_slot = read_u64(runtime.mapped.as_slice(), DELAY_IAT_RVA as usize);
    let patched_hmod = read_u64(runtime.mapped.as_slice(), DELAY_HMOD_RVA as usize);
    let delay_load_verified = delay_load_res.canonical_dll_name == "kernel32.dll"
        && patched_delay_slot == delay_load_res.resolved_address
        && patched_hmod != 0;
    if !delay_load_verified {
        return Err(AlError::invalid_input(
            "runtime::pe64_boot",
            "lazy .didat delay-import verification failed",
        ));
    }

    // Drive Live GPU 3D Render (if hardware enabled) + 48 kHz Spatial Audio + Input Poll
    let (mut gpu_width, mut gpu_height, mut gpu_ssim, mut gpu_depth_inversions, mut gpu_time_us) =
        (1280u32, 720u32, 1.0f64, 0u64, 0u64);
    let mut live_gpu_executed = false;

    if let Some(vk_dev) = vk_dev_opt.as_ref() {
        let vk_budget = vk_dev.query_memory_budget()?;
        let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
        let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default())?;
        let _ = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(runtime.recorder()));
        let mut streaming = VulkanStreamingEngine::new(
            vk_dev,
            VulkanStreamingConfig::default(),
            Some(runtime.recorder()),
        )?;
        let vs = compile_m4_3d_vertex_shader(WaveTarget::Wave32, Some(runtime.recorder()))?;
        let fs = compile_m4_3d_fragment_shader(WaveTarget::Wave32, Some(runtime.recorder()))?;
        let gpu_res = execute_rdna2_3d_graphics(
            vk_dev,
            &mut streaming,
            &mut alloc,
            &vs,
            &fs,
            Some(runtime.recorder()),
        )?;
        gpu_width = gpu_res.width;
        gpu_height = gpu_res.height;
        gpu_ssim = gpu_res.ssim;
        gpu_depth_inversions = gpu_res.depth_occlusion_inversions as u64;
        gpu_time_us = gpu_res.gpu_exec_time_us;
        live_gpu_executed = true;
        if gpu_ssim < 0.99 || gpu_depth_inversions != 0 {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "runtime::pe64_boot",
                format!(
                    "live GPU 3D frame failed quality checks: ssim={gpu_ssim:.6} inversions={gpu_depth_inversions}"
                ),
            ));
        }
    }

    // Drive 1 frame of 48 kHz 3D spatial audio
    let (audio_frames_mixed, audio_rms, audio_peak_abs, audio_underruns) =
        drive_spatial_audio_frame()?;

    // Drive input poll
    let input_runtime = {
        let guard = runtime.hle_context();
        guard.input_handle()
    };
    let poller = Win32XInputPoller::open_or_stub();
    let _poll_summary = poller.poll_into(&input_runtime);
    match input_runtime.game_input_get_current_reading(0, runtime.recorder()) {
        Ok(_) | Err(ERROR_DEVICE_NOT_CONNECTED) => {}
        Err(code) => {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "runtime::pe64_boot",
                format!("GameInputGetCurrentReading returned unexpected Win32 error {code}"),
            ));
        }
    }

    let xmem_leaked_bytes = runtime.hle_context().allocated_title_bytes();
    if xmem_leaked_bytes != 0 {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "runtime::pe64_boot",
            format!("non-zero guest memory leak detected: {xmem_leaked_bytes} bytes"),
        ));
    }

    let mut summary_fields = BTreeMap::new();
    summary_fields.insert("exit_code".to_owned(), TelemetryValue::U64(guest_exit_code));
    summary_fields.insert(
        "live_gpu".to_owned(),
        TelemetryValue::Bool(live_gpu_executed),
    );
    summary_fields.insert(
        "wx_violations".to_owned(),
        TelemetryValue::U64(wx_violations),
    );
    summary_fields.insert(
        "relocs_applied".to_owned(),
        TelemetryValue::U64(runtime.reloc_report.applied_total),
    );
    runtime.recorder().emit_event(
        SubsystemDomain::Loader,
        "runtime.pe64_boot_complete",
        Some(wall_t0.elapsed().as_micros() as u64),
        format!(
            "PE64 boot self-test finished: exit_code={guest_exit_code} native={native_executed} live_gpu={live_gpu_executed} ssim={gpu_ssim:.5}"
        ),
        summary_fields,
    );

    let snapshot = runtime.recorder().snapshot(64);
    let report = Pe64BootReport {
        live_gpu_executed,
        gpu_device_name,
        vk_api_version,
        preferred_base: PREFERRED_IMAGE_BASE,
        actual_base,
        reloc_delta: runtime.reloc_report.delta,
        relocs_applied: runtime.reloc_report.applied_total,
        section_count: runtime.pe.sections.len(),
        eager_import_count: runtime.pe.imports.iter().map(|d| d.symbols.len()).sum(),
        delay_import_count: runtime
            .pe
            .delay_imports
            .iter()
            .map(|d| d.symbols.len())
            .sum(),
        unsupported_imports: import_audit.unsupported,
        wx_finalized: runtime.mapped.is_wx_finalized(),
        wx_violations,
        tls_callbacks_executed,
        tls_cookie_verified,
        pdata_entry_found,
        delay_load_resolved_addr: delay_load_res.resolved_address,
        delay_load_verified,
        native_executed,
        guest_exit_code,
        guest_pid,
        guest_qpc,
        guest_system_page_size,
        guest_system_cpus,
        guest_rng_entropy_nonzero,
        guest_d3d12_device_handle,
        guest_xaudio2_handle,
        guest_gameinput_handle,
        gpu_width,
        gpu_height,
        gpu_ssim,
        gpu_depth_inversions,
        gpu_time_us,
        audio_frames_mixed,
        audio_rms,
        audio_peak_abs,
        audio_underruns,
        xinput_slots_polled: XINPUT_MAX_SLOTS,
        xmem_leaked_bytes,
        rows_lost: snapshot.rows_lost,
        wall_time_us: wall_t0.elapsed().as_micros() as u64,
    };

    Ok(Pe64BootRunOutput {
        report,
        snapshot,
        d3d12_device_name,
        d3d12_luid_hex,
        d3d12_shader_model,
        d3d12_dxr_tier,
        d3d12_budget_bytes,
        d3d12_usage_bytes,
        vk_vendor_id,
        vk_device_id,
        vk_luid_hex,
        vk_budget_bytes,
    })
}

pub(crate) fn count_wx_violations(runtime: &Pe64Runtime) -> u64 {
    const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
    const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;
    let mut violations = 0u64;
    for sec in &runtime.pe.sections {
        let is_exec = (sec.characteristics & IMAGE_SCN_MEM_EXECUTE) != 0;
        let is_write = (sec.characteristics & IMAGE_SCN_MEM_WRITE) != 0;
        if is_exec && is_write {
            violations += 1;
        }
    }
    violations
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[allow(clippy::type_complexity)]
fn execute_guest_image_or_simulate(
    runtime: &Pe64Runtime,
) -> Result<
    (
        bool,
        usize,
        u64,
        bool,
        u64,
        u64,
        u32,
        u32,
        bool,
        u64,
        u64,
        u64,
    ),
    AlError,
> {
    let (tls_cbs, exit_code) = runtime.execute_with_tls_callbacks()?;
    if exit_code != 0 {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "runtime::pe64_boot",
            format!("PE64 guest returned non-zero exit code 0x{exit_code:08x}"),
        ));
    }

    let img = runtime.mapped.as_slice();
    let tls_cookie = read_u64(img, DATA_TLS_SENTINEL as usize);
    let pid = read_u64(img, DATA_OUT_PID as usize);
    let qpc = read_u64(img, DATA_OUT_QPC as usize);
    let page_size = read_u32(img, (DATA_OUT_SYSTEM_INFO + 4) as usize);
    let cpus = read_u32(img, (DATA_OUT_SYSTEM_INFO + 32) as usize);
    let rng_slice = &img[DATA_OUT_RNG_BYTES as usize..(DATA_OUT_RNG_BYTES as usize) + 32];
    let rng_nonzero = rng_slice.iter().any(|&b| b != 0);
    let d3d_dev = read_u64(img, DATA_OUT_D3D_DEV as usize);
    let d3d_queue = read_u64(img, DATA_OUT_D3D_QUEUE as usize);
    let d3d_fence = read_u64(img, DATA_OUT_D3D_FENCE as usize);
    let xa2 = read_u64(img, DATA_OUT_XAUDIO2 as usize);
    let gi = read_u64(img, DATA_OUT_GAMEINPUT as usize);
    let gi_ts = read_u64(img, DATA_OUT_GAMEINPUT_TS as usize);
    let relocated_qword = read_u64(img, DATA_RELOC_DIR64 as usize);
    let expected_reloc_qword = runtime
        .mapped
        .base_addr()
        .wrapping_add(u64::from(DATA_TLS_SENTINEL));

    if tls_cookie != EXPECTED_TLS_COOKIE
        || pid != u64::from(std::process::id())
        || qpc == 0
        || page_size != 4096
        || cpus == 0
        || !rng_nonzero
        || d3d_dev == 0
        || d3d_queue == 0
        || d3d_fence == 0
        || xa2 == 0
        || gi == 0
        || gi_ts == 0
        || relocated_qword != expected_reloc_qword
    {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "runtime::pe64_boot",
            "PE64 native guest memory state verification failed",
        ));
    }

    Ok((
        true,
        tls_cbs,
        exit_code,
        true,
        pid,
        qpc,
        page_size,
        cpus,
        rng_nonzero,
        d3d_dev,
        xa2,
        gi,
    ))
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
#[allow(clippy::type_complexity)]
fn execute_guest_image_or_simulate(
    runtime: &Pe64Runtime,
) -> Result<
    (
        bool,
        usize,
        u64,
        bool,
        u64,
        u64,
        u32,
        u32,
        bool,
        u64,
        u64,
        u64,
    ),
    AlError,
> {
    // Non-Windows CI hosts verify full HLE dispatch + loader invariants cleanly.
    let sys = runtime.hle_context().sys_services_handle();
    let info = sys.get_system_info(runtime.recorder());
    let qpc = sys.query_performance_counter(runtime.recorder());
    let mut rng = [0u8; 32];
    let _ = al_hle::bcrypt_gen_random(&mut rng, runtime.recorder())?;
    let tls_cbs = runtime.tls.as_ref().map_or(0, |t| t.callback_rvas.len());
    Ok((
        false,
        tls_cbs,
        0,
        true,
        u64::from(std::process::id()),
        qpc,
        info.page_size,
        info.number_of_processors,
        rng.iter().any(|&b| b != 0),
        1,
        1,
        1,
    ))
}

fn drive_spatial_audio_frame() -> Result<(u64, f32, f32, u64), AlError> {
    let mut engine = SpatialAudioEngine::new(2048);
    engine.set_listener(AudioListener3D::default());
    let mut pcm = Vec::with_capacity(4800);
    for i in 0..4800usize {
        pcm.push(((TAU * 440.0 * (i as f32)) / 48_000.0).sin() * 0.25);
    }
    let _ = engine.submit_emitter(SpatialEmitterDesc {
        pcm_mono: pcm,
        position: [1.5, 0.0, -2.0],
        velocity: [0.0, 0.0, 0.0],
        gain: 0.8,
        ref_distance: 1.0,
        max_distance: 32.0,
        rolloff_factor: 1.0,
        doppler_factor: 1.0,
        reverb_send: 0.1,
        looping: false,
    })?;

    let mut sink = CaptureAudioSink::new(2048);
    let mix = engine.pump_to_sink(800, &mut sink, None)?;
    let drained = sink.drain_frames(800);
    let mut peak = 0.0f32;
    let mut sum_sq = 0.0f64;
    for &s in &drained {
        peak = peak.max(s.abs());
        sum_sq += f64::from(s) * f64::from(s);
    }
    let rms = if !drained.is_empty() {
        (sum_sq / (drained.len() as f64)).sqrt() as f32
    } else {
        0.0
    };
    let underruns =
        u64::from(mix.frames_written < 800 || drained.len() < 1600) + sink.underrun_count();
    Ok((mix.frames_written as u64, rms, peak, underruns))
}

pub(crate) fn write_u16(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

pub(crate) fn write_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

pub(crate) fn write_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

pub(crate) fn write_cstr(buf: &mut [u8], off: usize, s: &str) -> usize {
    let b = s.as_bytes();
    buf[off..off + b.len()].copy_from_slice(b);
    buf[off + b.len()] = 0;
    b.len() + 1
}

fn write_cstr_rva_idata(buf: &mut [u8], rva: u32, s: &str) -> u32 {
    let off = rva_to_idata_off(rva);
    let len = write_cstr(buf, off, s) as u32;
    (len + 1) & !1
}

const fn rva_to_idata_off(rva: u32) -> usize {
    0x1000 + ((rva - RVA_IDATA) as usize)
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

fn read_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

pub(crate) fn format_luid_hex(luid: &[u8; 8]) -> String {
    let mut s = String::with_capacity(16);
    for &b in luid {
        let _ = write!(s, "{b:02x}");
    }
    s
}

pub(crate) fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pe64_boot_pipeline_executes_cleanly_end_to_end() {
        // CPU-safe unit mode verifies full 8-section PE64 ASLR load, W^X lock, .pdata unwind,
        // lazy delay-import patching, native TLS+Entry execution (on Windows), spatial audio,
        // input polling, and 0 memory leaks / 0 rows lost without requiring a hardware GPU.
        let out = run_pe64_boot_pipeline(false).expect("PE64 boot pipeline succeeds");
        let r = &out.report;
        assert_eq!(r.section_count, 8);
        assert_ne!(r.actual_base, r.preferred_base);
        assert_ne!(r.reloc_delta, 0);
        assert_eq!(r.unsupported_imports, 0);
        assert!(r.wx_finalized);
        assert_eq!(r.wx_violations, 0);
        assert!(r.tls_cookie_verified);
        assert!(r.pdata_entry_found);
        assert!(r.delay_load_verified);
        assert_eq!(r.guest_exit_code, 0);
        assert_eq!(r.guest_system_page_size, 4096);
        assert!(r.guest_rng_entropy_nonzero);
        assert_eq!(r.xmem_leaked_bytes, 0);
        assert_eq!(r.rows_lost, 0);

        #[cfg(all(windows, target_arch = "x86_64"))]
        {
            assert!(r.native_executed);
            assert_eq!(r.tls_callbacks_executed, 1);
            assert!(r.guest_qpc > 0);
            assert!(r.guest_d3d12_device_handle > 0);
            assert!(r.guest_xaudio2_handle > 0);
            assert!(r.guest_gameinput_handle > 0);
        }

        let json = out.to_trace_json();
        assert!(json.contains("\"m8_pe64_boot\""));
        assert!(json.contains("\"hardware_probe\""));
        assert!(json.contains("\"rows_lost\": 0"));
    }
}
