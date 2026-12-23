//! Unified Block AD (Entry #37) full Win64 COM boot runner (`--self-test-full-com`):
//!
//! Compiles an ASLR-relocatable 6-section PE64 binary whose x86-64 machine code
//! directly invokes REAL Win64 COM `lpVtbl` interfaces across ALL THREE host bridges
//! in a single guest run:
//! 1. **DXGI 1.4 / D3D12** submitting real `DXBC` Vertex + Pixel Shader containers parsed
//!    and lowered by `al-shader::dxbc` -> SPIR-V 1.5 -> cached in `LocalShaderCache` (`ALSC v2`)
//!    (cold miss + warm hit verified inside the same run) -> live Vulkan 1.4 3D render.
//! 2. **XAudio2 (`xaudio2_9.dll`)** via `IXAudio2` / `IXAudio2MasteringVoice` /
//!    `IXAudio2SourceVoice` COM vtables submitting real 48 kHz sine PCM16 audio into
//!    `AudioMixerEngine` (`0` underruns, non-zero stereo RMS).
//! 3. **GameInput (`gameinput.dll` Ordinal `#1`)** via `IGameInput` / `IGameInputReading`
//!    COM vtables polling normalized `GameInputGamepadState` from `InputRuntime`.
//! 4. Clean `Release()` / `DestroyVoice()` teardown of every allocated COM object (`0` leaks).

use crate::binder::{bind_and_prepare_pe64, Pe64Runtime, RuntimeBindConfig};
use crate::d3d12_com_boot::{
    emit_mov_edx_u32, emit_mov_r8d_u32, emit_mov_r9d_u32, emit_mov_rcx_u32, emit_release_slot,
    emit_require_nonnull, emit_require_s_ok, emit_stack_arg_imm32, emit_stack_arg_lea,
    emit_stack_arg_mem, emit_vcall_from,
};
use crate::pe64_boot::{
    count_wx_violations, write_cstr, write_u16, write_u32, write_u64, SymRef, X64Asm,
};
use al_core::{
    AlError, FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind, TelemetrySnapshot,
};
use al_hle::audio_input_com::{
    AudioInputComBridge, GameInputGamepadState, WaveFormatEx, XAudio2Buffer, XAudio2VoiceState,
    GAMEINPUT_KIND_GAMEPAD,
};
use al_hle::d3d12_com::{
    D3D12ComBridge, D3d12CommandQueueDesc, D3d12DescriptorHeapDesc, D3d12GraphicsPipelineStateDesc,
    D3d12HeapProperties, D3d12Rect, D3d12ResourceBarrier, D3d12ResourceDesc,
    D3d12ResourceTransitionBarrier, D3d12ShaderBytecode, D3d12VertexBufferView, D3d12Viewport,
    DxgiSampleDesc, DxgiSwapChainDesc1, Guid, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_STATE_GENERIC_READ,
    D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET,
    D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN,
    IID_ID3D12_COMMAND_ALLOCATOR, IID_ID3D12_COMMAND_QUEUE, IID_ID3D12_DESCRIPTOR_HEAP,
    IID_ID3D12_DEVICE, IID_ID3D12_FENCE, IID_ID3D12_GRAPHICS_COMMAND_LIST,
    IID_ID3D12_PIPELINE_STATE, IID_ID3D12_RESOURCE, IID_ID3D12_ROOT_SIGNATURE, IID_IDXGI_ADAPTER3,
    IID_IDXGI_FACTORY4,
};
use al_hle::input::{InputRuntime, XInputGamepad, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_START};
use al_hle::SimulatedRhiDevice;
use al_rhi::{
    build_m4_3d_scene_mesh, D3D12Device, GraphicsDevice, MemoryBudgetSnapshot, RhiCapabilities,
    Vertex3d, VulkanDevice,
};
use al_shader::{build_m8_3d_pixel_dxbc, build_m8_3d_vertex_dxbc, LocalShaderCache};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::mem::size_of;
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const _: () = assert!(std::mem::offset_of!(D3d12GraphicsPipelineStateDesc, vs) == 8);
const _: () = assert!(std::mem::offset_of!(D3d12GraphicsPipelineStateDesc, ps) == 24);
const _: () = assert!(std::mem::offset_of!(XAudio2Buffer, p_audio_data) == 8);

const IMAGE_DOS_SIGNATURE: u16 = 0x5A4D;
const IMAGE_NT_SIGNATURE: u32 = 0x0000_4550;
const IMAGE_FILE_MACHINE_AMD64: u16 = 0x8664;
const IMAGE_NT_OPTIONAL_HDR64_MAGIC: u16 = 0x20B;
const IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE: u16 = 0x0040;
const IMAGE_DLLCHARACTERISTICS_NX_COMPAT: u16 = 0x0100;
const IMAGE_ORDINAL_FLAG64: u64 = 0x8000_0000_0000_0000;

const IMAGE_DIRECTORY_ENTRY_IMPORT: usize = 1;
const IMAGE_DIRECTORY_ENTRY_EXCEPTION: usize = 3;
const IMAGE_DIRECTORY_ENTRY_BASERELOC: usize = 5;

const PREFERRED_IMAGE_BASE: u64 = 0x0000_0001_4000_0000;
const SIZE_OF_IMAGE: u32 = 0x7000;
const IMG_SIZE_BYTES: usize = 0x4200;

const RVA_TEXT: u32 = 0x1000;
const RAW_TEXT: usize = 0x0400;
const SIZE_TEXT: u32 = 0x1000;

const RVA_RDATA: u32 = 0x2000;
const RAW_RDATA: usize = 0x1400;
const SIZE_RDATA: u32 = 0x1000;

const RVA_DATA: u32 = 0x3000;
const RAW_DATA: usize = 0x2400;
const SIZE_DATA: u32 = 0x1000;

const RVA_IDATA: u32 = 0x4000;
const RAW_IDATA: usize = 0x3400;
const SIZE_IDATA: u32 = 0x0A00;

const RVA_PDATA: u32 = 0x5000;
const RAW_PDATA: usize = 0x3E00;
const SIZE_PDATA: u32 = 0x0200;

const RVA_RELOC: u32 = 0x6000;
const RAW_RELOC: usize = 0x4000;
const SIZE_RELOC: u32 = 0x0200;

// `.rdata` layout
const RDATA_UNWIND_INFO: u32 = RVA_RDATA;
const RDATA_GUID_FACTORY4: u32 = RVA_RDATA + 0x0020;
const RDATA_GUID_ADAPTER3: u32 = RVA_RDATA + 0x0030;
const RDATA_GUID_DEVICE: u32 = RVA_RDATA + 0x0040;
const RDATA_GUID_QUEUE: u32 = RVA_RDATA + 0x0050;
const RDATA_GUID_SWAPCHAIN1: u32 = RVA_RDATA + 0x0060;
const RDATA_GUID_RESOURCE: u32 = RVA_RDATA + 0x0070;
const RDATA_GUID_DESC_HEAP: u32 = RVA_RDATA + 0x0080;
const RDATA_GUID_CMD_ALLOC: u32 = RVA_RDATA + 0x0090;
const RDATA_GUID_ROOT_SIG: u32 = RVA_RDATA + 0x00A0;
const RDATA_GUID_PSO: u32 = RVA_RDATA + 0x00B0;
const RDATA_GUID_CMD_LIST: u32 = RVA_RDATA + 0x00C0;
const RDATA_GUID_FENCE: u32 = RVA_RDATA + 0x00D0;
const RDATA_CLASS_NAME: u32 = RVA_RDATA + 0x00E0;
const RDATA_WIN_TITLE: u32 = RVA_RDATA + 0x0100;
const RDATA_EMPTY_ROOT_SIG_DESC: u32 = RVA_RDATA + 0x0130;
const RDATA_RELOC_PTR_PROBE: u32 = RVA_RDATA + 0x0150;
const RDATA_WAVEFMT: u32 = RVA_RDATA + 0x0160; // 18 B
const RDATA_PCM_48K: u32 = RVA_RDATA + 0x0180; // 960 B -> ends 0x0540
const RDATA_VS_DXBC: u32 = RVA_RDATA + 0x0560; // 1024 B slot
const RDATA_PS_DXBC: u32 = RVA_RDATA + 0x0980; // 1024 B slot -> ends 0x0D80
const MAX_DXBC_EMBED_BYTES: usize = 1024;
const AUDIO_TEST_FRAMES: usize = 480;

// `.data` layout
const DATA_OUT_PID: u32 = RVA_DATA;
const DATA_OUT_HWND: u32 = RVA_DATA + 0x0008;
const DATA_OUT_FACTORY: u32 = RVA_DATA + 0x0010;
const DATA_OUT_ADAPTER1: u32 = RVA_DATA + 0x0018;
const DATA_OUT_ADAPTER3: u32 = RVA_DATA + 0x0020;
const DATA_OUT_DEVICE: u32 = RVA_DATA + 0x0028;
const DATA_OUT_QUEUE: u32 = RVA_DATA + 0x0030;
const DATA_OUT_SWAPCHAIN: u32 = RVA_DATA + 0x0038;
const DATA_OUT_RT_RES: u32 = RVA_DATA + 0x0040;
const DATA_OUT_RTV_HEAP: u32 = RVA_DATA + 0x0048;
const DATA_OUT_RTV_HANDLE: u32 = RVA_DATA + 0x0050;
const DATA_OUT_CMD_ALLOC: u32 = RVA_DATA + 0x0058;
const DATA_OUT_RS_BLOB: u32 = RVA_DATA + 0x0060;
const DATA_OUT_RS_ERR: u32 = RVA_DATA + 0x0068;
const DATA_OUT_ROOT_SIG: u32 = RVA_DATA + 0x0070;
const DATA_OUT_PSO: u32 = RVA_DATA + 0x0078;
const DATA_OUT_VB_RES: u32 = RVA_DATA + 0x0080;
const DATA_OUT_MAPPED: u32 = RVA_DATA + 0x0088;
const DATA_OUT_VB_GPU_VA: u32 = RVA_DATA + 0x0090;
const DATA_OUT_CMD_LIST: u32 = RVA_DATA + 0x0098;
const DATA_OUT_FENCE: u32 = RVA_DATA + 0x00A0;
const DATA_OUT_EVENT: u32 = RVA_DATA + 0x00A8;
const DATA_OUT_BB_INDEX: u32 = RVA_DATA + 0x00B0;
const DATA_OUT_DESC_INC: u32 = RVA_DATA + 0x00B4;
const DATA_OUT_FENCE_DONE: u32 = RVA_DATA + 0x00B8;
const DATA_OUT_BLOB_PTR: u32 = RVA_DATA + 0x00C0;
const DATA_OUT_BLOB_SIZE: u32 = RVA_DATA + 0x00C8;
const DATA_OUT_PSO2: u32 = RVA_DATA + 0x00D0;
const DATA_OUT_XA2: u32 = RVA_DATA + 0x00D8;
const DATA_OUT_MV: u32 = RVA_DATA + 0x00E0;
const DATA_OUT_SV: u32 = RVA_DATA + 0x00E8;
const DATA_OUT_GI: u32 = RVA_DATA + 0x00F0;
const DATA_OUT_GI_READING: u32 = RVA_DATA + 0x00F8;

const DATA_ADAPTER_DESC1: u32 = RVA_DATA + 0x0100; // 312 B
const DATA_VRAM_INFO: u32 = RVA_DATA + 0x0240; // 32 B
const DATA_QUEUE_DESC: u32 = RVA_DATA + 0x0260; // 16 B
const DATA_SC_DESC1: u32 = RVA_DATA + 0x0270; // 48 B
const DATA_HEAP_DESC_RTV: u32 = RVA_DATA + 0x02A0; // 16 B
const DATA_HEAP_PROPS: u32 = RVA_DATA + 0x02B0; // 20 B
const DATA_VB_RES_DESC: u32 = RVA_DATA + 0x02D0; // 56 B
const DATA_PSO_DESC: u32 = RVA_DATA + 0x0310; // 656 B -> ends 0x05A0
const DATA_BARRIER_PRESENT_RT: u32 = RVA_DATA + 0x05B0; // 32 B
const DATA_BARRIER_RT_PRESENT: u32 = RVA_DATA + 0x05D0; // 32 B
const DATA_VIEWPORT: u32 = RVA_DATA + 0x05F0; // 24 B
const DATA_SCISSOR: u32 = RVA_DATA + 0x0608; // 16 B
const DATA_CLEAR_COLOR: u32 = RVA_DATA + 0x0618; // 16 B
const DATA_VB_VIEW: u32 = RVA_DATA + 0x0628; // 16 B
const DATA_CMD_LIST_ARR: u32 = RVA_DATA + 0x0640; // 8 B
const DATA_VERTEX_BYTES: u32 = RVA_DATA + 0x0660; // 840 B -> ends 0x09A8
const DATA_XA2_BUFFER: u32 = RVA_DATA + 0x09C0; // 44 B -> ends 0x09EC
const DATA_OUT_VOICE_STATE: u32 = RVA_DATA + 0x0A00; // 20 B
const DATA_OUT_CHANNEL_MASK: u32 = RVA_DATA + 0x0A20; // 4 B
const DATA_OUT_GI_TS1: u32 = RVA_DATA + 0x0A28; // 8 B
const DATA_OUT_GI_TS2: u32 = RVA_DATA + 0x0A30; // 8 B
const DATA_OUT_GI_KIND: u32 = RVA_DATA + 0x0A38; // 4 B
const DATA_OUT_GAMEPAD_STATE: u32 = RVA_DATA + 0x0A40; // 28 B -> ends 0x0A5C

/// Summary metrics for `--self-test-full-com` across D3D12/DXBC, XAudio2, and GameInput.
#[derive(Debug, Clone)]
pub struct FullComReport {
    pub live_gpu: bool,
    pub gpu_device_name: String,
    pub guest_abi: String,
    pub exit_code: i32,
    pub preferred_base: u64,
    pub actual_base: u64,
    pub reloc_delta: i64,
    pub relocs_applied: usize,
    pub wx_violations: u64,
    pub d3d12_live_com_objects: u64,
    pub d3d12_total_com_created: u64,
    pub d3d12_total_com_released: u64,
    pub audio_input_live_com_objects: u64,
    pub audio_input_total_com_created: u64,
    pub audio_input_total_com_released: u64,
    pub dxbc_shaders_lowered: u64,
    pub dxbc_cache_misses: u64,
    pub dxbc_cache_hits: u64,
    pub draws_executed: u64,
    pub barriers_translated: u64,
    pub present_count: u64,
    pub width: u32,
    pub height: u32,
    pub ssim: f64,
    pub validation_errors: usize,
    pub depth_inversions: usize,
    pub gpu_time_us: u64,
    pub framebuffer_fnv1a_hex: String,
    pub audio_sample_rate_hz: u32,
    pub audio_samples_played: u64,
    pub audio_underruns: u64,
    pub audio_rms_left: f32,
    pub audio_rms_right: f32,
    pub audio_peak_abs: f32,
    pub gameinput_kind: u32,
    pub gameinput_buttons: u32,
    pub gameinput_right_trigger: f32,
    pub gameinput_right_thumb_y: f32,
    pub gameinput_ordinal_1_resolved: bool,
    pub rows_lost: u64,
    pub wall_time_us: u64,
    pub vk_api_version: String,
    pub vk_vendor_id: u32,
    pub vk_device_id: u32,
    pub vk_luid_hex: String,
    pub shader_wave_mode: String,
    pub host_os: String,
    pub queried_vram_budget_bytes: u64,
    pub d3d12_device_name: Option<String>,
    pub d3d12_luid_hex: Option<String>,
    pub d3d12_shader_model: Option<String>,
    pub d3d12_dxr_tier: Option<u32>,
    pub d3d12_budget_bytes: u64,
    pub d3d12_usage_bytes: u64,
}

/// Result returned by [`run_full_com_pipeline`], including rendered RGBA8 framebuffer.
#[derive(Debug, Clone)]
pub struct FullComRunOutput {
    pub report: FullComReport,
    pub snapshot: TelemetrySnapshot,
    pub framebuffer_rgba8: Vec<u8>,
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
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

fn finite_f64(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

fn finite_f32(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

impl FullComRunOutput {
    /// Writes the rendered framebuffer to a PNG image via `al-rhi::encode_png_rgba8`.
    pub fn write_png(&self, path: &Path) -> Result<(), AlError> {
        let expected_bytes = usize::try_from(self.report.width)
            .ok()
            .and_then(|w| {
                usize::try_from(self.report.height)
                    .ok()
                    .and_then(|h| w.checked_mul(h))
            })
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| {
                AlError::invalid_input("runtime::full_com_boot", "PNG dimensions overflow")
            })?;
        if self.report.width == 0
            || self.report.height == 0
            || self.framebuffer_rgba8.len() != expected_bytes
        {
            return Err(AlError::invalid_input(
                "runtime::full_com_boot",
                format!(
                    "framebuffer length {} does not match {}x{} RGBA8 ({} bytes)",
                    self.framebuffer_rgba8.len(),
                    self.report.width,
                    self.report.height,
                    expected_bytes
                ),
            ));
        }
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let png = al_rhi::encode_png_rgba8(
            &self.framebuffer_rgba8,
            self.report.width,
            self.report.height,
        );
        std::fs::write(path, png)?;
        Ok(())
    }

    /// Serializes the full `TelemetrySnapshot` (`schema_version: 1`) plus `m8_full_com_dxbc`
    /// and `hardware_probe` sections matching repository trace validation rules.
    #[must_use]
    pub fn to_trace_json(&self) -> String {
        let r = &self.report;
        let mut out = self.snapshot.to_summary_json();
        if let Some(pos) = out.rfind('}') {
            out.truncate(pos);
        }
        out.push_str(",\n  \"m8_full_com_dxbc\": {\n");
        let _ = writeln!(out, "    \"guest_abi\": \"{}\",", escape_json(&r.guest_abi));
        let _ = writeln!(out, "    \"live_gpu_backed\": {},", r.live_gpu);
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
            "    \"shader_wave_mode\": \"{}\",",
            escape_json(&r.shader_wave_mode)
        );
        let _ = writeln!(out, "    \"exit_code\": {},", r.exit_code);
        let _ = writeln!(
            out,
            "    \"preferred_base\": \"0x{:016x}\",",
            r.preferred_base
        );
        let _ = writeln!(out, "    \"actual_base\": \"0x{:016x}\",", r.actual_base);
        let _ = writeln!(out, "    \"reloc_delta\": {},", r.reloc_delta);
        let _ = writeln!(out, "    \"relocs_applied\": {},", r.relocs_applied);
        let _ = writeln!(out, "    \"wx_violations\": {},", r.wx_violations);
        let _ = writeln!(
            out,
            "    \"d3d12_live_com_objects\": {},",
            r.d3d12_live_com_objects
        );
        let _ = writeln!(
            out,
            "    \"d3d12_total_com_created\": {},",
            r.d3d12_total_com_created
        );
        let _ = writeln!(
            out,
            "    \"d3d12_total_com_released\": {},",
            r.d3d12_total_com_released
        );
        let _ = writeln!(
            out,
            "    \"audio_input_live_com_objects\": {},",
            r.audio_input_live_com_objects
        );
        let _ = writeln!(
            out,
            "    \"audio_input_total_com_created\": {},",
            r.audio_input_total_com_created
        );
        let _ = writeln!(
            out,
            "    \"audio_input_total_com_released\": {},",
            r.audio_input_total_com_released
        );
        let _ = writeln!(
            out,
            "    \"dxbc_shaders_lowered\": {},",
            r.dxbc_shaders_lowered
        );
        let _ = writeln!(out, "    \"dxbc_cache_misses\": {},", r.dxbc_cache_misses);
        let _ = writeln!(out, "    \"dxbc_cache_hits\": {},", r.dxbc_cache_hits);
        let _ = writeln!(out, "    \"draws_executed\": {},", r.draws_executed);
        let _ = writeln!(
            out,
            "    \"barriers_translated\": {},",
            r.barriers_translated
        );
        let _ = writeln!(out, "    \"present_count\": {},", r.present_count);
        let _ = writeln!(out, "    \"width\": {},", r.width);
        let _ = writeln!(out, "    \"height\": {},", r.height);
        let _ = writeln!(out, "    \"gpu_ssim\": {:.6},", finite_f64(r.ssim));
        let _ = writeln!(out, "    \"validation_errors\": {},", r.validation_errors);
        let _ = writeln!(out, "    \"depth_inversions\": {},", r.depth_inversions);
        let _ = writeln!(out, "    \"gpu_time_us\": {},", r.gpu_time_us);
        let _ = writeln!(
            out,
            "    \"framebuffer_fnv1a_hex\": \"{}\",",
            escape_json(&r.framebuffer_fnv1a_hex)
        );
        let _ = writeln!(
            out,
            "    \"audio_sample_rate_hz\": {},",
            r.audio_sample_rate_hz
        );
        let _ = writeln!(
            out,
            "    \"audio_samples_played\": {},",
            r.audio_samples_played
        );
        let _ = writeln!(out, "    \"audio_underruns\": {},", r.audio_underruns);
        let _ = writeln!(
            out,
            "    \"audio_rms_left\": {:.6},",
            finite_f32(r.audio_rms_left)
        );
        let _ = writeln!(
            out,
            "    \"audio_rms_right\": {:.6},",
            finite_f32(r.audio_rms_right)
        );
        let _ = writeln!(
            out,
            "    \"audio_peak_abs\": {:.6},",
            finite_f32(r.audio_peak_abs)
        );
        let _ = writeln!(out, "    \"gameinput_kind\": {},", r.gameinput_kind);
        let _ = writeln!(out, "    \"gameinput_buttons\": {},", r.gameinput_buttons);
        let _ = writeln!(
            out,
            "    \"gameinput_right_trigger\": {:.4},",
            finite_f32(r.gameinput_right_trigger)
        );
        let _ = writeln!(
            out,
            "    \"gameinput_right_thumb_y\": {:.4},",
            finite_f32(r.gameinput_right_thumb_y)
        );
        let _ = writeln!(
            out,
            "    \"gameinput_ordinal_1_resolved\": {},",
            r.gameinput_ordinal_1_resolved
        );
        let _ = writeln!(out, "    \"wall_time_us\": {}", r.wall_time_us);
        out.push_str("  },\n");
        out.push_str("  \"hardware_probe\": {\n");
        out.push_str("    \"cpu\": {\n");
        let _ = writeln!(out, "      \"host_os\": \"{}\"", escape_json(&r.host_os));
        out.push_str("    },\n");
        out.push_str("    \"vulkan\": {\n");
        let _ = writeln!(
            out,
            "      \"device_name\": \"{}\",",
            escape_json(&r.gpu_device_name)
        );
        let _ = writeln!(out, "      \"vendor_id\": \"0x{:04x}\",", r.vk_vendor_id);
        let _ = writeln!(out, "      \"device_id\": \"0x{:04x}\",", r.vk_device_id);
        let _ = writeln!(
            out,
            "      \"api_version\": \"{}\",",
            escape_json(&r.vk_api_version)
        );
        let _ = writeln!(
            out,
            "      \"luid_hex\": \"{}\",",
            escape_json(&r.vk_luid_hex)
        );
        let _ = writeln!(
            out,
            "      \"memory_budget_bytes\": {}",
            r.queried_vram_budget_bytes
        );
        out.push_str("    },\n");
        out.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            out,
            "      \"device_name\": \"{}\",",
            escape_json(r.d3d12_device_name.as_deref().unwrap_or(&r.gpu_device_name))
        );
        let _ = writeln!(
            out,
            "      \"luid_hex\": \"{}\",",
            escape_json(r.d3d12_luid_hex.as_deref().unwrap_or(&r.vk_luid_hex))
        );
        let _ = writeln!(
            out,
            "      \"shader_model\": \"{}\",",
            escape_json(r.d3d12_shader_model.as_deref().unwrap_or("6.7"))
        );
        let _ = writeln!(
            out,
            "      \"dxr_tier\": {},",
            r.d3d12_dxr_tier.unwrap_or(3)
        );
        let _ = writeln!(
            out,
            "      \"memory_budget_bytes\": {},",
            r.d3d12_budget_bytes
        );
        let _ = writeln!(out, "      \"memory_used_bytes\": {}", r.d3d12_usage_bytes);
        out.push_str("    }\n");
        out.push_str("  }\n");
        out.push_str("}\n");
        out
    }
}

struct PeSectionSpec {
    name: &'static [u8; 8],
    vsize: u32,
    rva: u32,
    raw_sz: u32,
    raw_ptr: u32,
    chars: u32,
}

fn write_section_hdr(buf: &mut [u8], off: usize, s: &PeSectionSpec) {
    buf[off..off + 8].copy_from_slice(s.name);
    write_u32(buf, off + 8, s.vsize);
    write_u32(buf, off + 12, s.rva);
    write_u32(buf, off + 16, s.raw_sz);
    write_u32(buf, off + 20, s.raw_ptr);
    write_u32(buf, off + 36, s.chars);
}

fn write_guid_at(buf: &mut [u8], rva: u32, g: &Guid) {
    let off = RAW_RDATA + (rva - RVA_RDATA) as usize;
    write_u32(buf, off, g.data1);
    write_u16(buf, off + 4, g.data2);
    write_u16(buf, off + 6, g.data3);
    buf[off + 8..off + 16].copy_from_slice(&g.data4);
}

fn write_struct<T>(buf: &mut [u8], off: usize, val: &T) {
    // SAFETY: Caller ensures `T` is plain C-layout data fitting in `buf[off..off+size_of::<T>()]`.
    let bytes =
        unsafe { std::slice::from_raw_parts((val as *const T).cast::<u8>(), size_of::<T>()) };
    buf[off..off + bytes.len()].copy_from_slice(bytes);
}

const fn rva_to_idata_off(rva: u32) -> usize {
    RAW_IDATA + (rva - RVA_IDATA) as usize
}

fn build_full_com_idata(img: &mut [u8]) -> BTreeMap<&'static str, u32> {
    let groups: [(&str, &[SymRef]); 6] = [
        ("dxgi.dll", &[SymRef::Name("CreateDXGIFactory2")]),
        (
            "d3d12.dll",
            &[
                SymRef::Name("D3D12CreateDevice"),
                SymRef::Name("D3D12SerializeRootSignature"),
            ],
        ),
        ("xaudio2_9.dll", &[SymRef::Name("XAudio2Create")]),
        ("gameinput.dll", &[SymRef::Ordinal("GameInputCreate", 1)]),
        ("user32.dll", &[SymRef::Name("CreateWindowExA")]),
        (
            "kernel32.dll",
            &[
                SymRef::Name("GetCurrentProcessId"),
                SymRef::Name("CreateEventW"),
                SymRef::Name("WaitForSingleObject"),
                SymRef::Name("CloseHandle"),
            ],
        ),
    ];

    let mut dll_rva = RVA_IDATA + 0x0100;
    let mut ilt_rva = RVA_IDATA + 0x01C0;
    let mut iat_rva = RVA_IDATA + 0x02C0;
    let mut hn_rva = RVA_IDATA + 0x03C0;
    let mut iat_slots = BTreeMap::new();

    for (g_idx, (dll, syms)) in groups.iter().enumerate() {
        let desc_off = RAW_IDATA + g_idx * 20;
        let this_ilt = ilt_rva;
        let this_iat = iat_rva;
        let this_dll = dll_rva;

        let dlen = write_cstr(img, rva_to_idata_off(dll_rva), dll) as u32;
        dll_rva += (dlen + 1) & !1;

        write_u32(img, desc_off, this_ilt);
        write_u32(img, desc_off + 12, this_dll);
        write_u32(img, desc_off + 16, this_iat);

        for sym in *syms {
            let (label, thunk_val) = match sym {
                SymRef::Name(name) => {
                    let entry_rva = hn_rva;
                    let hn_off = rva_to_idata_off(hn_rva);
                    write_u16(img, hn_off, 1);
                    let slen = write_cstr(img, hn_off + 2, name) as u32;
                    hn_rva += (2 + slen + 1) & !1;
                    (*name, u64::from(entry_rva))
                }
                SymRef::Ordinal(key, ord) => (*key, IMAGE_ORDINAL_FLAG64 | u64::from(*ord)),
            };
            write_u64(img, rva_to_idata_off(ilt_rva), thunk_val);
            write_u64(img, rva_to_idata_off(iat_rva), thunk_val);
            iat_slots.insert(label, iat_rva);
            ilt_rva += 8;
            iat_rva += 8;
        }
        ilt_rva += 8;
        iat_rva += 8;
    }

    iat_slots
}

/// Builds a unified 6-section ASLR-relocatable x86-64 PE64 executable calling real
/// Win64 COM `lpVtbl` interfaces for D3D12/DXGI (with real DXBC VS+PS shaders),
/// XAudio2 (`xaudio2_9.dll`), and GameInput (`gameinput.dll` Ordinal `#1`).
#[must_use]
pub fn build_full_com_dxbc_guest_pe64() -> Vec<u8> {
    let vs_dxbc = build_m8_3d_vertex_dxbc();
    let ps_dxbc = build_m8_3d_pixel_dxbc();
    assert!(vs_dxbc.len() <= MAX_DXBC_EMBED_BYTES);
    assert!(ps_dxbc.len() <= MAX_DXBC_EMBED_BYTES);

    let (base_v, base_i) = build_m4_3d_scene_mesh(1280, 720);
    let expanded_v: Vec<Vertex3d> = base_i.iter().map(|&idx| base_v[idx as usize]).collect();
    let vb_bytes = expanded_v.len() * size_of::<Vertex3d>();

    let mut img = vec![0u8; IMG_SIZE_BYTES];

    // DOS + NT COFF + Optional Header64
    write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    write_u32(&mut img, 0x3C, 0x80);
    write_u32(&mut img, 0x80, IMAGE_NT_SIGNATURE);

    let coff = 0x84usize;
    write_u16(&mut img, coff, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut img, coff + 2, 6);
    write_u16(&mut img, coff + 16, 0x00F0);
    write_u16(&mut img, coff + 18, 0x0022);

    let opt = coff + 20;
    write_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    img[opt + 2] = 14;
    write_u32(&mut img, opt + 4, SIZE_TEXT);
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
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8 + 4, 140);
    write_u32(
        &mut img,
        dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8,
        RVA_PDATA,
    );
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8 + 4, 12);
    write_u32(
        &mut img,
        dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8,
        RVA_RELOC,
    );
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8 + 4, 12);

    let sec = dd + 16 * 8;
    let specs = [
        PeSectionSpec {
            name: b".text\0\0\0",
            vsize: SIZE_TEXT,
            rva: RVA_TEXT,
            raw_sz: SIZE_TEXT,
            raw_ptr: RAW_TEXT as u32,
            chars: 0x6000_0020,
        },
        PeSectionSpec {
            name: b".rdata\0\0",
            vsize: SIZE_RDATA,
            rva: RVA_RDATA,
            raw_sz: SIZE_RDATA,
            raw_ptr: RAW_RDATA as u32,
            chars: 0x4000_0040,
        },
        PeSectionSpec {
            name: b".data\0\0\0",
            vsize: SIZE_DATA,
            rva: RVA_DATA,
            raw_sz: SIZE_DATA,
            raw_ptr: RAW_DATA as u32,
            chars: 0xC000_0040,
        },
        PeSectionSpec {
            name: b".idata\0\0",
            vsize: SIZE_IDATA,
            rva: RVA_IDATA,
            raw_sz: SIZE_IDATA,
            raw_ptr: RAW_IDATA as u32,
            chars: 0xC000_0040,
        },
        PeSectionSpec {
            name: b".pdata\0\0",
            vsize: SIZE_PDATA,
            rva: RVA_PDATA,
            raw_sz: SIZE_PDATA,
            raw_ptr: RAW_PDATA as u32,
            chars: 0x4000_0040,
        },
        PeSectionSpec {
            name: b".reloc\0\0",
            vsize: SIZE_RELOC,
            rva: RVA_RELOC,
            raw_sz: SIZE_RELOC,
            raw_ptr: RAW_RELOC as u32,
            chars: 0x4200_0040,
        },
    ];
    for (idx, spec) in specs.iter().enumerate() {
        write_section_hdr(&mut img, sec + idx * 40, spec);
    }

    // `.rdata` contents
    img[RAW_RDATA] = 0x09;
    img[RAW_RDATA + 1] = 0x04;
    img[RAW_RDATA + 2] = 0x05;
    img[RAW_RDATA + 4..RAW_RDATA + 14]
        .copy_from_slice(&[0x04, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);

    for (rva, g) in [
        (RDATA_GUID_FACTORY4, &IID_IDXGI_FACTORY4),
        (RDATA_GUID_ADAPTER3, &IID_IDXGI_ADAPTER3),
        (RDATA_GUID_DEVICE, &IID_ID3D12_DEVICE),
        (RDATA_GUID_QUEUE, &IID_ID3D12_COMMAND_QUEUE),
        (
            RDATA_GUID_SWAPCHAIN1,
            &al_hle::d3d12_com::IID_IDXGI_SWAP_CHAIN1,
        ),
        (RDATA_GUID_RESOURCE, &IID_ID3D12_RESOURCE),
        (RDATA_GUID_DESC_HEAP, &IID_ID3D12_DESCRIPTOR_HEAP),
        (RDATA_GUID_CMD_ALLOC, &IID_ID3D12_COMMAND_ALLOCATOR),
        (RDATA_GUID_ROOT_SIG, &IID_ID3D12_ROOT_SIGNATURE),
        (RDATA_GUID_PSO, &IID_ID3D12_PIPELINE_STATE),
        (RDATA_GUID_CMD_LIST, &IID_ID3D12_GRAPHICS_COMMAND_LIST),
        (RDATA_GUID_FENCE, &IID_ID3D12_FENCE),
    ] {
        write_guid_at(&mut img, rva, g);
    }

    let rdata_off = |rva: u32| RAW_RDATA + (rva - RVA_RDATA) as usize;
    write_cstr(&mut img, rdata_off(RDATA_CLASS_NAME), "AnotherLayerFullCom");
    write_cstr(
        &mut img,
        rdata_off(RDATA_WIN_TITLE),
        "AnotherLayer M8 Full COM + DXBC",
    );
    write_u64(
        &mut img,
        rdata_off(RDATA_RELOC_PTR_PROBE),
        PREFERRED_IMAGE_BASE + u64::from(RDATA_WIN_TITLE),
    );

    // XAudio2 WaveFormatEx (48 kHz mono 16-bit PCM) & 480 frames of 440 Hz sine wave
    write_struct(
        &mut img,
        rdata_off(RDATA_WAVEFMT),
        &WaveFormatEx {
            format_tag: 1,
            channels: 1,
            samples_per_sec: 48_000,
            avg_bytes_per_sec: 96_000,
            block_align: 2,
            bits_per_sample: 16,
            cb_size: 0,
        },
    );
    for i in 0..AUDIO_TEST_FRAMES {
        let phase = (i as f32) * std::f32::consts::TAU * 440.0 / 48_000.0;
        let sample = (phase.sin() * 16_000.0) as i16;
        let off = rdata_off(RDATA_PCM_48K) + i * 2;
        img[off..off + 2].copy_from_slice(&sample.to_le_bytes());
    }

    // Embedded valid DXBC VS & PS containers
    img[rdata_off(RDATA_VS_DXBC)..rdata_off(RDATA_VS_DXBC) + vs_dxbc.len()]
        .copy_from_slice(&vs_dxbc);
    img[rdata_off(RDATA_PS_DXBC)..rdata_off(RDATA_PS_DXBC) + ps_dxbc.len()]
        .copy_from_slice(&ps_dxbc);

    // `.data` initial descriptors
    let data_off = |rva: u32| RAW_DATA + (rva - RVA_DATA) as usize;
    write_struct(
        &mut img,
        data_off(DATA_QUEUE_DESC),
        &D3d12CommandQueueDesc::default(),
    );
    write_struct(
        &mut img,
        data_off(DATA_SC_DESC1),
        &DxgiSwapChainDesc1 {
            width: 640,
            height: 360,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            stereo: 0,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            buffer_usage: 0x20,
            buffer_count: 2,
            scaling: 0,
            swap_effect: 4,
            alpha_mode: 0,
            flags: 0,
        },
    );
    write_struct(
        &mut img,
        data_off(DATA_HEAP_DESC_RTV),
        &D3d12DescriptorHeapDesc {
            kind: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            num_descriptors: 2,
            flags: 0,
            node_mask: 0,
        },
    );
    write_struct(
        &mut img,
        data_off(DATA_HEAP_PROPS),
        &D3d12HeapProperties {
            kind: 2, // UPLOAD
            ..Default::default()
        },
    );
    write_struct(
        &mut img,
        data_off(DATA_VB_RES_DESC),
        &D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width: vb_bytes as u64,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_UNKNOWN,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            layout: 1,
            flags: 0,
        },
    );

    let mut pso_desc: D3d12GraphicsPipelineStateDesc = unsafe { std::mem::zeroed() };
    pso_desc.vs = D3d12ShaderBytecode {
        p_shader_bytecode: 0, // patched RIP-relative in guest
        bytecode_length: vs_dxbc.len() as u64,
    };
    pso_desc.ps = D3d12ShaderBytecode {
        p_shader_bytecode: 0, // patched RIP-relative in guest
        bytecode_length: ps_dxbc.len() as u64,
    };
    pso_desc.num_render_targets = 1;
    pso_desc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    pso_desc.sample_desc = DxgiSampleDesc {
        count: 1,
        quality: 0,
    };
    write_struct(&mut img, data_off(DATA_PSO_DESC), &pso_desc);

    write_struct(
        &mut img,
        data_off(DATA_BARRIER_PRESENT_RT),
        &D3d12ResourceBarrier {
            kind: 0,
            flags: 0,
            transition: D3d12ResourceTransitionBarrier {
                p_resource: ptr::null_mut(),
                subresource: u32::MAX,
                state_before: D3D12_RESOURCE_STATE_PRESENT,
                state_after: D3D12_RESOURCE_STATE_RENDER_TARGET,
            },
        },
    );
    write_struct(
        &mut img,
        data_off(DATA_BARRIER_RT_PRESENT),
        &D3d12ResourceBarrier {
            kind: 0,
            flags: 0,
            transition: D3d12ResourceTransitionBarrier {
                p_resource: ptr::null_mut(),
                subresource: u32::MAX,
                state_before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                state_after: D3D12_RESOURCE_STATE_PRESENT,
            },
        },
    );
    write_struct(
        &mut img,
        data_off(DATA_VIEWPORT),
        &D3d12Viewport {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: 1280.0,
            height: 720.0,
            min_depth: 0.0,
            max_depth: 1.0,
        },
    );
    write_struct(
        &mut img,
        data_off(DATA_SCISSOR),
        &D3d12Rect {
            left: 0,
            top: 0,
            right: 1280,
            bottom: 720,
        },
    );
    let clear: [f32; 4] = [0.06, 0.08, 0.14, 1.0];
    write_struct(&mut img, data_off(DATA_CLEAR_COLOR), &clear);
    write_struct(
        &mut img,
        data_off(DATA_VB_VIEW),
        &D3d12VertexBufferView {
            buffer_location: 0,
            size_in_bytes: vb_bytes as u32,
            stride_in_bytes: size_of::<Vertex3d>() as u32,
        },
    );
    let v_slice = unsafe { std::slice::from_raw_parts(expanded_v.as_ptr().cast::<u8>(), vb_bytes) };
    img[data_off(DATA_VERTEX_BYTES)..data_off(DATA_VERTEX_BYTES) + vb_bytes]
        .copy_from_slice(v_slice);

    write_struct(
        &mut img,
        data_off(DATA_XA2_BUFFER),
        &XAudio2Buffer {
            flags: 0x0040, // END_OF_STREAM
            audio_bytes: (AUDIO_TEST_FRAMES * 2) as u32,
            p_audio_data: 0, // patched RIP-relative in guest
            play_begin: 0,
            play_length: 0,
            loop_begin: 0,
            loop_length: 0,
            loop_count: 0,
            p_context: 0xCAFE_BEEF,
        },
    );

    let iat = build_full_com_idata(&mut img);
    let entry_end_rva =
        assemble_full_com_code(&mut img, &iat, expanded_v.len() as u32, vb_bytes as u32);

    // `.pdata` & `.reloc`
    write_u32(&mut img, RAW_PDATA, RVA_TEXT);
    write_u32(&mut img, RAW_PDATA + 4, entry_end_rva);
    write_u32(&mut img, RAW_PDATA + 8, RDATA_UNWIND_INFO);

    write_u32(&mut img, RAW_RELOC, RVA_RDATA);
    write_u32(&mut img, RAW_RELOC + 4, 12);
    write_u16(&mut img, RAW_RELOC + 8, (10u16 << 12) | 0x0150);
    write_u16(&mut img, RAW_RELOC + 10, 0);

    img
}

fn emit_mov_xmm1_imm32(a: &mut X64Asm<'_>, bits: u32) {
    a.emit(&[0xB8]);
    a.emit(&bits.to_le_bytes()); // mov eax, imm32
    a.emit(&[0x66, 0x0F, 0x6E, 0xC8]); // movd xmm1, eax
}

fn assemble_full_com_code(
    img: &mut [u8],
    iat: &BTreeMap<&'static str, u32>,
    vertex_count: u32,
    vb_bytes: u32,
) -> u32 {
    let mut a = X64Asm::new(img, RAW_TEXT, RVA_TEXT);

    // Prologue: push rbp/rbx/rsi/rdi + sub rsp, 0x78 (8 + 32 + 120 = 160, aligned mod 16 = 0)
    a.emit(&[0x55, 0x53, 0x56, 0x57, 0x48, 0x83, 0xEC, 0x78]);

    // ---- Phase A: Win64 + DXGI/D3D12 COM + Embedded DXBC VS/PS + ALSC v2 Warm Hit ----
    a.emit_rip_disp32(&[0xFF, 0x15], iat["GetCurrentProcessId"]);
    a.emit_rip_disp32(&[0x89, 0x05], DATA_OUT_PID);

    a.emit(&[0x31, 0xC9]);
    a.emit_rip_disp32(&[0x48, 0x8D, 0x15], RDATA_CLASS_NAME);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], RDATA_WIN_TITLE);
    a.emit(&[0x45, 0x31, 0xC9]);
    a.emit_rip_disp32(&[0xFF, 0x15], iat["CreateWindowExA"]);
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_OUT_HWND);
    a.emit(&[0x48, 0x85, 0xC0]);
    a.jcc_fail(0x84, 0xF001);

    a.emit(&[0x31, 0xC9]);
    a.emit_rip_disp32(&[0x48, 0x8D, 0x15], RDATA_GUID_FACTORY4);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], DATA_OUT_FACTORY);
    a.emit_rip_disp32(&[0xFF, 0x15], iat["CreateDXGIFactory2"]);
    emit_require_s_ok(&mut a, 0xF002);

    a.emit(&[0x31, 0xD2]);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], DATA_OUT_ADAPTER1);
    emit_vcall_from(&mut a, DATA_OUT_FACTORY, 12); // EnumAdapters1
    emit_require_s_ok(&mut a, 0xF003);

    a.emit_rip_disp32(&[0x48, 0x8D, 0x15], RDATA_GUID_ADAPTER3);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], DATA_OUT_ADAPTER3);
    emit_vcall_from(&mut a, DATA_OUT_ADAPTER1, 0); // QueryInterface
    emit_require_s_ok(&mut a, 0xF004);

    a.emit_rip_disp32(&[0x48, 0x8D, 0x15], DATA_ADAPTER_DESC1);
    emit_vcall_from(&mut a, DATA_OUT_ADAPTER3, 10); // GetDesc1
    emit_require_s_ok(&mut a, 0xF005);

    a.emit(&[0x31, 0xD2, 0x45, 0x31, 0xC0]);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_VRAM_INFO);
    emit_vcall_from(&mut a, DATA_OUT_ADAPTER3, 14); // QueryVideoMemoryInfo
    emit_require_s_ok(&mut a, 0xF006);

    a.emit_rip_disp32(&[0x48, 0x8B, 0x0D], DATA_OUT_ADAPTER3);
    emit_mov_edx_u32(&mut a, 0xC100);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], RDATA_GUID_DEVICE);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_OUT_DEVICE);
    a.emit_rip_disp32(&[0xFF, 0x15], iat["D3D12CreateDevice"]);
    emit_require_s_ok(&mut a, 0xF007);

    a.emit_rip_disp32(&[0x48, 0x8D, 0x15], DATA_QUEUE_DESC);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], RDATA_GUID_QUEUE);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_OUT_QUEUE);
    emit_vcall_from(&mut a, DATA_OUT_DEVICE, 8); // CreateCommandQueue
    emit_require_s_ok(&mut a, 0xF008);

    emit_stack_arg_imm32(&mut a, 0x20, 0);
    emit_stack_arg_imm32(&mut a, 0x28, 0);
    emit_stack_arg_lea(&mut a, 0x30, DATA_OUT_SWAPCHAIN);
    a.emit_rip_disp32(&[0x48, 0x8B, 0x15], DATA_OUT_QUEUE);
    a.emit_rip_disp32(&[0x4C, 0x8B, 0x05], DATA_OUT_HWND);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_SC_DESC1);
    emit_vcall_from(&mut a, DATA_OUT_FACTORY, 15); // CreateSwapChainForHwnd
    emit_require_s_ok(&mut a, 0xF009);

    emit_stack_arg_imm32(&mut a, 0x20, DXGI_FORMAT_R8G8B8A8_UNORM);
    emit_stack_arg_imm32(&mut a, 0x28, 0);
    emit_mov_edx_u32(&mut a, 2);
    emit_mov_r8d_u32(&mut a, 1280);
    emit_mov_r9d_u32(&mut a, 720);
    emit_vcall_from(&mut a, DATA_OUT_SWAPCHAIN, 13); // ResizeBuffers
    emit_require_s_ok(&mut a, 0xF00A);

    emit_vcall_from(&mut a, DATA_OUT_SWAPCHAIN, 36); // GetCurrentBackBufferIndex
    a.emit_rip_disp32(&[0x89, 0x05], DATA_OUT_BB_INDEX);

    a.emit_rip_disp32(&[0x8B, 0x15], DATA_OUT_BB_INDEX);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], RDATA_GUID_RESOURCE);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_OUT_RT_RES);
    emit_vcall_from(&mut a, DATA_OUT_SWAPCHAIN, 9); // GetBuffer
    emit_require_s_ok(&mut a, 0xF00B);

    a.emit_rip_disp32(&[0x48, 0x8D, 0x15], DATA_HEAP_DESC_RTV);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], RDATA_GUID_DESC_HEAP);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_OUT_RTV_HEAP);
    emit_vcall_from(&mut a, DATA_OUT_DEVICE, 14); // CreateDescriptorHeap
    emit_require_s_ok(&mut a, 0xF00C);

    emit_mov_edx_u32(&mut a, D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    emit_vcall_from(&mut a, DATA_OUT_DEVICE, 15);
    a.emit_rip_disp32(&[0x89, 0x05], DATA_OUT_DESC_INC);

    a.emit_rip_disp32(&[0x48, 0x8D, 0x15], DATA_OUT_RTV_HANDLE);
    emit_vcall_from(&mut a, DATA_OUT_RTV_HEAP, 9);

    a.emit_rip_disp32(&[0x48, 0x8B, 0x15], DATA_OUT_RT_RES);
    a.emit(&[0x45, 0x31, 0xC0]);
    a.emit_rip_disp32(&[0x4C, 0x8B, 0x0D], DATA_OUT_RTV_HANDLE);
    emit_vcall_from(&mut a, DATA_OUT_DEVICE, 20); // CreateRenderTargetView

    a.emit(&[0x31, 0xD2]);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], RDATA_GUID_CMD_ALLOC);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_OUT_CMD_ALLOC);
    emit_vcall_from(&mut a, DATA_OUT_DEVICE, 9); // CreateCommandAllocator
    emit_require_s_ok(&mut a, 0xF00D);

    a.emit_rip_disp32(&[0x48, 0x8D, 0x0D], RDATA_EMPTY_ROOT_SIG_DESC);
    emit_mov_edx_u32(&mut a, 1);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], DATA_OUT_RS_BLOB);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_OUT_RS_ERR);
    a.emit_rip_disp32(&[0xFF, 0x15], iat["D3D12SerializeRootSignature"]);
    emit_require_s_ok(&mut a, 0xF00E);

    emit_vcall_from(&mut a, DATA_OUT_RS_BLOB, 3);
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_OUT_BLOB_PTR);
    emit_vcall_from(&mut a, DATA_OUT_RS_BLOB, 4);
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_OUT_BLOB_SIZE);

    emit_stack_arg_lea(&mut a, 0x20, RDATA_GUID_ROOT_SIG);
    emit_stack_arg_lea(&mut a, 0x28, DATA_OUT_ROOT_SIG);
    a.emit(&[0x31, 0xD2]);
    a.emit_rip_disp32(&[0x4C, 0x8B, 0x05], DATA_OUT_BLOB_PTR);
    a.emit_rip_disp32(&[0x4C, 0x8B, 0x0D], DATA_OUT_BLOB_SIZE);
    emit_vcall_from(&mut a, DATA_OUT_DEVICE, 16); // CreateRootSignature
    emit_require_s_ok(&mut a, 0xF00F);

    // Patch PSO_DESC.p_root_signature (+0), vs.p_shader_bytecode (+8), ps.p_shader_bytecode (+24)
    a.emit_rip_disp32(&[0x48, 0x8B, 0x05], DATA_OUT_ROOT_SIG);
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_PSO_DESC);
    a.emit_rip_disp32(&[0x48, 0x8D, 0x05], RDATA_VS_DXBC);
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_PSO_DESC + 8);
    a.emit_rip_disp32(&[0x48, 0x8D, 0x05], RDATA_PS_DXBC);
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_PSO_DESC + 24);

    // PSO #1: Cold DXBC -> SPIR-V 1.5 lowering + ALSC v2 cache store
    a.emit_rip_disp32(&[0x48, 0x8D, 0x15], DATA_PSO_DESC);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], RDATA_GUID_PSO);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_OUT_PSO);
    emit_vcall_from(&mut a, DATA_OUT_DEVICE, 10);
    emit_require_s_ok(&mut a, 0xF010);

    // PSO #2: Second identical PSO -> verifies ALSC v2 warm cache hit!
    a.emit_rip_disp32(&[0x48, 0x8D, 0x15], DATA_PSO_DESC);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], RDATA_GUID_PSO);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_OUT_PSO2);
    emit_vcall_from(&mut a, DATA_OUT_DEVICE, 10);
    emit_require_s_ok(&mut a, 0xF011);

    // Vertex Buffer + GPU VA
    emit_stack_arg_imm32(&mut a, 0x20, D3D12_RESOURCE_STATE_GENERIC_READ);
    emit_stack_arg_imm32(&mut a, 0x28, 0);
    emit_stack_arg_lea(&mut a, 0x30, RDATA_GUID_RESOURCE);
    emit_stack_arg_lea(&mut a, 0x38, DATA_OUT_VB_RES);
    a.emit_rip_disp32(&[0x48, 0x8D, 0x15], DATA_HEAP_PROPS);
    a.emit(&[0x45, 0x31, 0xC0]);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_VB_RES_DESC);
    emit_vcall_from(&mut a, DATA_OUT_DEVICE, 27);
    emit_require_s_ok(&mut a, 0xF012);

    a.emit(&[0x31, 0xD2, 0x45, 0x31, 0xC0]);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_OUT_MAPPED);
    emit_vcall_from(&mut a, DATA_OUT_VB_RES, 8);
    emit_require_s_ok(&mut a, 0xF013);
    a.emit_rip_disp32(&[0x48, 0x8D, 0x35], DATA_VERTEX_BYTES);
    a.emit_rip_disp32(&[0x48, 0x8B, 0x3D], DATA_OUT_MAPPED);
    emit_mov_rcx_u32(&mut a, vb_bytes);
    a.emit(&[0xFC, 0xF3, 0xA4]);
    a.emit(&[0x31, 0xD2, 0x45, 0x31, 0xC0]);
    emit_vcall_from(&mut a, DATA_OUT_VB_RES, 9);
    emit_vcall_from(&mut a, DATA_OUT_VB_RES, 11);
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_OUT_VB_GPU_VA);
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_VB_VIEW);

    // Command list record & execute
    emit_stack_arg_mem(&mut a, 0x20, DATA_OUT_PSO);
    emit_stack_arg_lea(&mut a, 0x28, RDATA_GUID_CMD_LIST);
    emit_stack_arg_lea(&mut a, 0x30, DATA_OUT_CMD_LIST);
    a.emit(&[0x31, 0xD2, 0x45, 0x31, 0xC0]);
    a.emit_rip_disp32(&[0x4C, 0x8B, 0x0D], DATA_OUT_CMD_ALLOC);
    emit_vcall_from(&mut a, DATA_OUT_DEVICE, 12);
    emit_require_s_ok(&mut a, 0xF014);

    a.emit_rip_disp32(&[0x48, 0x8B, 0x05], DATA_OUT_RT_RES);
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_BARRIER_PRESENT_RT + 8);
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_BARRIER_RT_PRESENT + 8);

    emit_mov_edx_u32(&mut a, 1);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], DATA_BARRIER_PRESENT_RT);
    emit_vcall_from(&mut a, DATA_OUT_CMD_LIST, 26);

    emit_mov_edx_u32(&mut a, 1);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], DATA_VIEWPORT);
    emit_vcall_from(&mut a, DATA_OUT_CMD_LIST, 21);

    emit_mov_edx_u32(&mut a, 1);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], DATA_SCISSOR);
    emit_vcall_from(&mut a, DATA_OUT_CMD_LIST, 22);

    emit_stack_arg_imm32(&mut a, 0x20, 0);
    emit_mov_edx_u32(&mut a, 1);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], DATA_OUT_RTV_HANDLE);
    a.emit(&[0x45, 0x31, 0xC9]);
    emit_vcall_from(&mut a, DATA_OUT_CMD_LIST, 46);

    emit_stack_arg_imm32(&mut a, 0x20, 0);
    a.emit_rip_disp32(&[0x48, 0x8B, 0x15], DATA_OUT_RTV_HANDLE);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], DATA_CLEAR_COLOR);
    a.emit(&[0x45, 0x31, 0xC9]);
    emit_vcall_from(&mut a, DATA_OUT_CMD_LIST, 48);

    a.emit_rip_disp32(&[0x48, 0x8B, 0x15], DATA_OUT_ROOT_SIG);
    emit_vcall_from(&mut a, DATA_OUT_CMD_LIST, 30);

    a.emit_rip_disp32(&[0x48, 0x8B, 0x15], DATA_OUT_PSO);
    emit_vcall_from(&mut a, DATA_OUT_CMD_LIST, 25);

    emit_mov_edx_u32(&mut a, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    emit_vcall_from(&mut a, DATA_OUT_CMD_LIST, 20);

    a.emit(&[0x31, 0xD2]);
    emit_mov_r8d_u32(&mut a, 1);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_VB_VIEW);
    emit_vcall_from(&mut a, DATA_OUT_CMD_LIST, 44);

    emit_stack_arg_imm32(&mut a, 0x20, 0);
    emit_mov_edx_u32(&mut a, vertex_count);
    emit_mov_r8d_u32(&mut a, 1);
    a.emit(&[0x45, 0x31, 0xC9]);
    emit_vcall_from(&mut a, DATA_OUT_CMD_LIST, 12);

    emit_mov_edx_u32(&mut a, 1);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], DATA_BARRIER_RT_PRESENT);
    emit_vcall_from(&mut a, DATA_OUT_CMD_LIST, 26);

    emit_vcall_from(&mut a, DATA_OUT_CMD_LIST, 9);
    emit_require_s_ok(&mut a, 0xF015);

    a.emit_rip_disp32(&[0x48, 0x8B, 0x05], DATA_OUT_CMD_LIST);
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_CMD_LIST_ARR);
    emit_mov_edx_u32(&mut a, 1);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], DATA_CMD_LIST_ARR);
    emit_vcall_from(&mut a, DATA_OUT_QUEUE, 10);

    emit_stack_arg_lea(&mut a, 0x20, DATA_OUT_FENCE);
    a.emit(&[0x31, 0xD2, 0x45, 0x31, 0xC0]);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], RDATA_GUID_FENCE);
    emit_vcall_from(&mut a, DATA_OUT_DEVICE, 36);
    emit_require_s_ok(&mut a, 0xF016);

    a.emit_rip_disp32(&[0x48, 0x8B, 0x15], DATA_OUT_FENCE);
    emit_mov_r8d_u32(&mut a, 1);
    emit_vcall_from(&mut a, DATA_OUT_QUEUE, 14);
    emit_require_s_ok(&mut a, 0xF017);

    a.emit(&[0x31, 0xC9]);
    emit_mov_edx_u32(&mut a, 1);
    a.emit(&[0x45, 0x31, 0xC0, 0x45, 0x31, 0xC9]);
    a.emit_rip_disp32(&[0xFF, 0x15], iat["CreateEventW"]);
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_OUT_EVENT);

    emit_mov_edx_u32(&mut a, 1);
    a.emit_rip_disp32(&[0x4C, 0x8B, 0x05], DATA_OUT_EVENT);
    emit_vcall_from(&mut a, DATA_OUT_FENCE, 9);
    emit_require_s_ok(&mut a, 0xF019);

    a.emit_rip_disp32(&[0x48, 0x8B, 0x0D], DATA_OUT_EVENT);
    emit_mov_edx_u32(&mut a, 100);
    a.emit_rip_disp32(&[0xFF, 0x15], iat["WaitForSingleObject"]);

    a.emit_rip_disp32(&[0x48, 0x8B, 0x0D], DATA_OUT_EVENT);
    a.emit_rip_disp32(&[0xFF, 0x15], iat["CloseHandle"]);

    emit_vcall_from(&mut a, DATA_OUT_FENCE, 8);
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_OUT_FENCE_DONE);
    a.emit(&[0x48, 0x85, 0xC0]);
    a.jcc_fail(0x84, 0xF018);

    emit_mov_edx_u32(&mut a, 1);
    a.emit(&[0x45, 0x31, 0xC0]);
    emit_vcall_from(&mut a, DATA_OUT_SWAPCHAIN, 8); // Present
    emit_require_s_ok(&mut a, 0xF01A);

    // ---- Phase B: XAudio2 COM VTables (IXAudio2 / MasteringVoice / SourceVoice) ----
    a.emit_rip_disp32(&[0x48, 0x8D, 0x0D], DATA_OUT_XA2); // rcx = &DATA_OUT_XA2
    a.emit(&[0x31, 0xD2]); // edx = 0 (flags)
    emit_mov_r8d_u32(&mut a, 1); // r8d = 1 (processor)
    a.emit_rip_disp32(&[0xFF, 0x15], iat["XAudio2Create"]);
    emit_require_s_ok(&mut a, 0xF020);
    emit_require_nonnull(&mut a, DATA_OUT_XA2, 0xF021);

    // xa2->CreateMasteringVoice(&OUT_MV, 2, 48000, 0, NULL, NULL, 0) [slot 7]
    emit_stack_arg_imm32(&mut a, 0x20, 0);
    emit_stack_arg_imm32(&mut a, 0x28, 0);
    emit_stack_arg_imm32(&mut a, 0x30, 0);
    emit_stack_arg_imm32(&mut a, 0x38, 0);
    a.emit_rip_disp32(&[0x48, 0x8D, 0x15], DATA_OUT_MV);
    emit_mov_r8d_u32(&mut a, 2);
    emit_mov_r9d_u32(&mut a, 48_000);
    emit_vcall_from(&mut a, DATA_OUT_XA2, 7);
    emit_require_s_ok(&mut a, 0xF022);
    emit_require_nonnull(&mut a, DATA_OUT_MV, 0xF023);

    // mv->GetChannelMask(&OUT_CHANNEL_MASK) [slot 19]
    a.emit_rip_disp32(&[0x48, 0x8D, 0x15], DATA_OUT_CHANNEL_MASK);
    emit_vcall_from(&mut a, DATA_OUT_MV, 19);
    emit_require_s_ok(&mut a, 0xF024);

    // xa2->CreateSourceVoice(&OUT_SV, &RDATA_WAVEFMT, 0, 2.0f, NULL, NULL, NULL) [slot 5]
    emit_stack_arg_imm32(&mut a, 0x20, 2.0f32.to_bits());
    emit_stack_arg_imm32(&mut a, 0x28, 0);
    emit_stack_arg_imm32(&mut a, 0x30, 0);
    emit_stack_arg_imm32(&mut a, 0x38, 0);
    a.emit_rip_disp32(&[0x48, 0x8D, 0x15], DATA_OUT_SV);
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x05], RDATA_WAVEFMT);
    a.emit(&[0x45, 0x31, 0xC9]); // r9d = 0 (flags)
    emit_vcall_from(&mut a, DATA_OUT_XA2, 5);
    emit_require_s_ok(&mut a, 0xF025);
    emit_require_nonnull(&mut a, DATA_OUT_SV, 0xF026);

    // xa2->StartEngine() [slot 8]
    emit_vcall_from(&mut a, DATA_OUT_XA2, 8);
    emit_require_s_ok(&mut a, 0xF027);

    // Patch DATA_XA2_BUFFER.p_audio_data (+8) -> LEA [rip + RDATA_PCM_48K]
    a.emit_rip_disp32(&[0x48, 0x8D, 0x05], RDATA_PCM_48K);
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_XA2_BUFFER + 8);

    // sv->SubmitSourceBuffer(&DATA_XA2_BUFFER, NULL) [slot 21]
    a.emit_rip_disp32(&[0x48, 0x8D, 0x15], DATA_XA2_BUFFER);
    a.emit(&[0x45, 0x31, 0xC0]); // r8d = 0
    emit_vcall_from(&mut a, DATA_OUT_SV, 21);
    emit_require_s_ok(&mut a, 0xF028);

    // sv->SetVolume(0.75f, 0) [slot 12]
    emit_mov_xmm1_imm32(&mut a, 0.75f32.to_bits());
    a.emit(&[0x45, 0x31, 0xC0]); // r8d = 0
    emit_vcall_from(&mut a, DATA_OUT_SV, 12);
    emit_require_s_ok(&mut a, 0xF029);

    // sv->SetFrequencyRatio(1.0f, 0) [slot 26]
    emit_mov_xmm1_imm32(&mut a, 1.0f32.to_bits());
    a.emit(&[0x45, 0x31, 0xC0]);
    emit_vcall_from(&mut a, DATA_OUT_SV, 26);
    emit_require_s_ok(&mut a, 0xF02A);

    // sv->Start(0, 0) [slot 19] -> triggers AudioMixerEngine mix!
    a.emit(&[0x31, 0xD2, 0x45, 0x31, 0xC0]);
    emit_vcall_from(&mut a, DATA_OUT_SV, 19);
    emit_require_s_ok(&mut a, 0xF02B);

    // sv->GetState(&OUT_VOICE_STATE, 0) [slot 25]
    a.emit_rip_disp32(&[0x48, 0x8D, 0x15], DATA_OUT_VOICE_STATE);
    a.emit(&[0x45, 0x31, 0xC0]);
    emit_vcall_from(&mut a, DATA_OUT_SV, 25);

    // sv->Stop(0, 0) [slot 20] & xa2->StopEngine() [slot 9]
    a.emit(&[0x31, 0xD2, 0x45, 0x31, 0xC0]);
    emit_vcall_from(&mut a, DATA_OUT_SV, 20);
    emit_require_s_ok(&mut a, 0xF02C);
    emit_vcall_from(&mut a, DATA_OUT_XA2, 9);

    // ---- Phase C: GameInput (Ordinal #1) + IGameInput / IGameInputReading COM VTables ----
    a.emit_rip_disp32(&[0x48, 0x8D, 0x0D], DATA_OUT_GI);
    a.emit_rip_disp32(&[0xFF, 0x15], iat["GameInputCreate"]);
    emit_require_s_ok(&mut a, 0xF030);
    emit_require_nonnull(&mut a, DATA_OUT_GI, 0xF031);

    // gi->GetCurrentTimestamp() [slot 3]
    emit_vcall_from(&mut a, DATA_OUT_GI, 3);
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_OUT_GI_TS1);
    a.emit(&[0x48, 0x85, 0xC0]);
    a.jcc_fail(0x84, 0xF032);

    // gi->GetCurrentReading(GAMEINPUT_KIND_GAMEPAD, NULL, &DATA_OUT_GI_READING) [slot 4]
    emit_mov_edx_u32(&mut a, GAMEINPUT_KIND_GAMEPAD);
    a.emit(&[0x45, 0x31, 0xC0]); // r8d = 0
    a.emit_rip_disp32(&[0x4C, 0x8D, 0x0D], DATA_OUT_GI_READING);
    emit_vcall_from(&mut a, DATA_OUT_GI, 4);
    emit_require_s_ok(&mut a, 0xF033);
    emit_require_nonnull(&mut a, DATA_OUT_GI_READING, 0xF034);

    // reading->GetInputKind() [slot 3]
    emit_vcall_from(&mut a, DATA_OUT_GI_READING, 3);
    a.emit_rip_disp32(&[0x89, 0x05], DATA_OUT_GI_KIND);

    // reading->GetTimestamp() [slot 5]
    emit_vcall_from(&mut a, DATA_OUT_GI_READING, 5);
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], DATA_OUT_GI_TS2);

    // reading->GetGamepadState(&DATA_OUT_GAMEPAD_STATE) [slot 22] -> must return true (1)
    a.emit_rip_disp32(&[0x48, 0x8D, 0x15], DATA_OUT_GAMEPAD_STATE);
    emit_vcall_from(&mut a, DATA_OUT_GI_READING, 22);
    a.emit(&[0x84, 0xC0]); // test al, al
    a.jcc_fail(0x84, 0xF035);

    // ---- Phase D: Teardown EVERY COM pointer -> 0 leaks across ALL bridges! ----
    // Voices destroy via DestroyVoice() [slot 18]
    emit_vcall_from(&mut a, DATA_OUT_SV, 18);
    emit_vcall_from(&mut a, DATA_OUT_MV, 18);

    // Standard IUnknown::Release [slot 2]
    for slot_rva in [
        DATA_OUT_GI_READING,
        DATA_OUT_GI,
        DATA_OUT_XA2,
        DATA_OUT_PSO2,
        DATA_OUT_FENCE,
        DATA_OUT_CMD_LIST,
        DATA_OUT_VB_RES,
        DATA_OUT_PSO,
        DATA_OUT_ROOT_SIG,
        DATA_OUT_RS_BLOB,
        DATA_OUT_CMD_ALLOC,
        DATA_OUT_RTV_HEAP,
        DATA_OUT_RT_RES,
        DATA_OUT_SWAPCHAIN,
        DATA_OUT_QUEUE,
        DATA_OUT_DEVICE,
        DATA_OUT_ADAPTER3,
        DATA_OUT_ADAPTER1,
        DATA_OUT_FACTORY,
    ] {
        emit_release_slot(&mut a, slot_rva);
    }

    // Success exit 0
    a.emit(&[0x31, 0xC0, 0xE9]);
    let ok_jmp = a.cursor;
    a.emit(&[0, 0, 0, 0]);

    let fail_jumps = std::mem::take(&mut a.fail_jumps);
    let mut epilogue_jumps = Vec::with_capacity(fail_jumps.len());
    for (imm_off, code) in fail_jumps {
        let stub_rva = a.cur_rva();
        a.patch_rel32(imm_off, stub_rva);
        a.emit(&[0xB8]);
        a.emit(&code.to_le_bytes());
        a.emit(&[0xE9]);
        epilogue_jumps.push(a.cursor);
        a.emit(&[0, 0, 0, 0]);
    }

    let epilogue_rva = a.cur_rva();
    a.patch_rel32(ok_jmp, epilogue_rva);
    for jmp_off in epilogue_jumps {
        a.patch_rel32(jmp_off, epilogue_rva);
    }
    a.emit(&[0x48, 0x83, 0xC4, 0x78, 0x5F, 0x5E, 0x5B, 0x5D, 0xC3]);

    a.cur_rva()
}

fn execute_full_com_guest_or_simulate(
    runtime: &Pe64Runtime,
) -> Result<(i32, u64, u32, GameInputGamepadState), AlError> {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        let exit_code = runtime.execute_entry_point()? as i32;
        let mapped = runtime.mapped.as_slice();
        let off = |rva: u32| rva as usize;

        let reloc_bytes: [u8; 8] = mapped
            .get(off(RDATA_RELOC_PTR_PROBE)..off(RDATA_RELOC_PTR_PROBE) + 8)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| {
                AlError::new(
                    al_core::ErrorKind::BackendFailure,
                    "runtime::full_com_boot",
                    "mapped image too small for RDATA_RELOC_PTR_PROBE",
                )
            })?;
        let reloc_probe = u64::from_le_bytes(reloc_bytes);
        let expected_probe = runtime.mapped.base_addr() + u64::from(RDATA_WIN_TITLE);
        if reloc_probe != expected_probe {
            return Err(AlError::new(
                al_core::ErrorKind::PolicyViolation,
                "runtime::full_com_boot",
                format!(
                    "ASLR probe mismatch: got 0x{reloc_probe:x}, expected 0x{expected_probe:x}"
                ),
            ));
        }

        let vstate_off = off(DATA_OUT_VOICE_STATE);
        if mapped.len() < vstate_off.saturating_add(size_of::<XAudio2VoiceState>()) {
            return Err(AlError::new(
                al_core::ErrorKind::BackendFailure,
                "runtime::full_com_boot",
                "mapped image too small for DATA_OUT_VOICE_STATE",
            ));
        }
        let vstate: XAudio2VoiceState = unsafe {
            ptr::read_unaligned(mapped.as_ptr().add(vstate_off).cast::<XAudio2VoiceState>())
        };
        let gi_kind_bytes: [u8; 4] = mapped
            .get(off(DATA_OUT_GI_KIND)..off(DATA_OUT_GI_KIND) + 4)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| {
                AlError::new(
                    al_core::ErrorKind::BackendFailure,
                    "runtime::full_com_boot",
                    "mapped image too small for DATA_OUT_GI_KIND",
                )
            })?;
        let gi_kind = u32::from_le_bytes(gi_kind_bytes);
        let gamepad_off = off(DATA_OUT_GAMEPAD_STATE);
        if mapped.len() < gamepad_off.saturating_add(size_of::<GameInputGamepadState>()) {
            return Err(AlError::new(
                al_core::ErrorKind::BackendFailure,
                "runtime::full_com_boot",
                "mapped image too small for DATA_OUT_GAMEPAD_STATE",
            ));
        }
        let gamepad: GameInputGamepadState = unsafe {
            ptr::read_unaligned(
                mapped
                    .as_ptr()
                    .add(gamepad_off)
                    .cast::<GameInputGamepadState>(),
            )
        };
        Ok((exit_code, vstate.samples_played, gi_kind, gamepad))
    }

    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        drive_full_com_sequence_cross_platform(runtime)
    }
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
fn drive_full_com_sequence_cross_platform(
    runtime: &Pe64Runtime,
) -> Result<(i32, u64, u32, GameInputGamepadState), AlError> {
    use al_hle::audio_input_com::AudioInputComKind;
    use al_hle::d3d12_com::{D3d12CpuDescriptorHandle, GuestComObject};
    use std::ffi::c_void;

    let d3d = runtime.d3d12_com_bridge();
    let ai = runtime.audio_input_com_bridge();
    let vs_dxbc = build_m8_3d_vertex_dxbc();
    let ps_dxbc = build_m8_3d_pixel_dxbc();
    let (base_v, base_i) = build_m4_3d_scene_mesh(1280, 720);
    let expanded_v: Vec<Vertex3d> = base_i.iter().map(|&idx| base_v[idx as usize]).collect();
    let vb_bytes = expanded_v.len() * size_of::<Vertex3d>();

    unsafe fn vslot<T: Copy>(obj: *mut GuestComObject, idx: usize) -> T {
        let vtbl = (*obj).lp_vtbl;
        let fp = *vtbl.add(idx);
        std::mem::transmute_copy(&fp)
    }

    // 1. Cross-platform DXBC lowering via LocalShaderCache (cold miss + warm hit) + full COM render + Present
    unsafe {
        type FnEnum =
            unsafe extern "win64" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;
        type FnQi =
            unsafe extern "win64" fn(*mut GuestComObject, *const Guid, *mut *mut c_void) -> i32;
        type FnCq = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12CommandQueueDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        type FnSc = unsafe extern "win64" fn(
            *mut GuestComObject,
            *mut GuestComObject,
            u64,
            *const DxgiSwapChainDesc1,
            *const c_void,
            *mut c_void,
            *mut *mut GuestComObject,
        ) -> i32;
        type FnRz = unsafe extern "win64" fn(*mut GuestComObject, u32, u32, u32, u32, u32) -> i32;
        type FnBb = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
        type FnGb = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        type FnHp = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12DescriptorHeapDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        type FnCs = unsafe extern "win64" fn(*mut GuestComObject, *mut D3d12CpuDescriptorHandle);
        type FnRtv = unsafe extern "win64" fn(
            *mut GuestComObject,
            *mut GuestComObject,
            *const c_void,
            D3d12CpuDescriptorHandle,
        );
        type FnCa = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        type FnBp = unsafe extern "win64" fn(*mut GuestComObject) -> *mut c_void;
        type FnBs = unsafe extern "win64" fn(*mut GuestComObject) -> usize;
        type FnRs = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            *const u8,
            usize,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        type FnPso = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12GraphicsPipelineStateDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        type FnRes = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12HeapProperties,
            u32,
            *const D3d12ResourceDesc,
            u32,
            *const c_void,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        type FnMap = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            *const c_void,
            *mut *mut c_void,
        ) -> i32;
        type FnUmap = unsafe extern "win64" fn(*mut GuestComObject, u32, *const c_void);
        type FnVa = unsafe extern "win64" fn(*mut GuestComObject) -> u64;
        type FnCl = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            u32,
            *mut GuestComObject,
            *mut GuestComObject,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        type FnBar =
            unsafe extern "win64" fn(*mut GuestComObject, u32, *const D3d12ResourceBarrier);
        type FnVp = unsafe extern "win64" fn(*mut GuestComObject, u32, *const D3d12Viewport);
        type FnSr = unsafe extern "win64" fn(*mut GuestComObject, u32, *const D3d12Rect);
        type FnOm = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            *const D3d12CpuDescriptorHandle,
            i32,
            *const c_void,
        );
        type FnClr = unsafe extern "win64" fn(
            *mut GuestComObject,
            D3d12CpuDescriptorHandle,
            *const f32,
            u32,
            *const c_void,
        );
        type FnSet = unsafe extern "win64" fn(*mut GuestComObject, *mut GuestComObject);
        type FnTopo = unsafe extern "win64" fn(*mut GuestComObject, u32);
        type FnVb =
            unsafe extern "win64" fn(*mut GuestComObject, u32, u32, *const D3d12VertexBufferView);
        type FnDraw = unsafe extern "win64" fn(*mut GuestComObject, u32, u32, u32, u32);
        type FnClose = unsafe extern "win64" fn(*mut GuestComObject) -> i32;
        type FnExec =
            unsafe extern "win64" fn(*mut GuestComObject, u32, *const *mut GuestComObject);
        type FnPr = unsafe extern "win64" fn(*mut GuestComObject, u32, u32) -> i32;
        type FnRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;

        let hwnd = runtime.invoke_iat_symbol("CreateWindowExA", 0, 0, 0, 0)?;
        let factory = d3d.create_dxgi_factory4();
        let mut ad1: *mut GuestComObject = ptr::null_mut();
        let f_enum: FnEnum = vslot(factory, 12);
        f_enum(factory, 0, &mut ad1);
        let mut ad3: *mut GuestComObject = ptr::null_mut();
        let f_qi: FnQi = vslot(ad1, 0);
        f_qi(ad1, &IID_IDXGI_ADAPTER3, (&raw mut ad3).cast());
        let dev = d3d.create_d3d12_device();
        let mut q: *mut GuestComObject = ptr::null_mut();
        let f_cq: FnCq = vslot(dev, 8);
        let qd = D3d12CommandQueueDesc::default();
        f_cq(dev, &qd, &IID_ID3D12_COMMAND_QUEUE, &mut q);
        let sc_desc = DxgiSwapChainDesc1 {
            width: 640,
            height: 360,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            stereo: 0,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            buffer_usage: 0x20,
            buffer_count: 2,
            scaling: 0,
            swap_effect: 4,
            alpha_mode: 0,
            flags: 0,
        };
        let mut sc: *mut GuestComObject = ptr::null_mut();
        let f_sc: FnSc = vslot(factory, 15);
        f_sc(
            factory,
            q,
            hwnd,
            &sc_desc,
            ptr::null(),
            ptr::null_mut(),
            &mut sc,
        );
        let f_rz: FnRz = vslot(sc, 13);
        f_rz(sc, 2, 1280, 720, DXGI_FORMAT_R8G8B8A8_UNORM, 0);
        let f_bb: FnBb = vslot(sc, 36);
        let bb = f_bb(sc);
        let mut rt: *mut GuestComObject = ptr::null_mut();
        let f_gb: FnGb = vslot(sc, 9);
        f_gb(sc, bb, &IID_ID3D12_RESOURCE, &mut rt);
        let mut heap: *mut GuestComObject = ptr::null_mut();
        let f_hp: FnHp = vslot(dev, 14);
        let hd = D3d12DescriptorHeapDesc {
            kind: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            num_descriptors: 2,
            flags: 0,
            node_mask: 0,
        };
        f_hp(dev, &hd, &IID_ID3D12_DESCRIPTOR_HEAP, &mut heap);
        let f_cs: FnCs = vslot(heap, 9);
        let mut rtv = D3d12CpuDescriptorHandle::default();
        f_cs(heap, &mut rtv);
        let f_rtv: FnRtv = vslot(dev, 20);
        f_rtv(dev, rt, ptr::null(), rtv);
        let mut ca: *mut GuestComObject = ptr::null_mut();
        let f_ca: FnCa = vslot(dev, 9);
        f_ca(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut ca);
        let blob = d3d.serialize_root_signature_blob(1);
        let f_bp: FnBp = vslot(blob, 3);
        let f_bs: FnBs = vslot(blob, 4);
        let mut rs: *mut GuestComObject = ptr::null_mut();
        let f_rs: FnRs = vslot(dev, 16);
        f_rs(
            dev,
            0,
            f_bp(blob).cast(),
            f_bs(blob),
            &IID_ID3D12_ROOT_SIGNATURE,
            &mut rs,
        );

        let mut pso_desc: D3d12GraphicsPipelineStateDesc = std::mem::zeroed();
        pso_desc.p_root_signature = rs;
        pso_desc.vs = D3d12ShaderBytecode {
            p_shader_bytecode: vs_dxbc.as_ptr() as usize as u64,
            bytecode_length: vs_dxbc.len() as u64,
        };
        pso_desc.ps = D3d12ShaderBytecode {
            p_shader_bytecode: ps_dxbc.as_ptr() as usize as u64,
            bytecode_length: ps_dxbc.len() as u64,
        };
        pso_desc.num_render_targets = 1;
        pso_desc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        pso_desc.sample_desc = DxgiSampleDesc {
            count: 1,
            quality: 0,
        };

        let f_pso: FnPso = vslot(dev, 10);
        let mut pso1: *mut GuestComObject = ptr::null_mut();
        let mut pso2: *mut GuestComObject = ptr::null_mut();
        let hr1 = f_pso(dev, &pso_desc, &IID_ID3D12_PIPELINE_STATE, &mut pso1);
        let hr2 = f_pso(dev, &pso_desc, &IID_ID3D12_PIPELINE_STATE, &mut pso2);
        if hr1 != 0 || hr2 != 0 || pso1.is_null() || pso2.is_null() {
            return Err(AlError::new(
                al_core::ErrorKind::BackendFailure,
                "runtime::full_com_boot",
                format!("CreateGraphicsPipelineState failed (hr1=0x{hr1:08x}, hr2=0x{hr2:08x})"),
            ));
        }

        let hp = D3d12HeapProperties {
            kind: 2,
            ..Default::default()
        };
        let rd = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width: vb_bytes as u64,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_UNKNOWN,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            layout: 1,
            flags: 0,
        };
        let mut vb: *mut GuestComObject = ptr::null_mut();
        let f_res: FnRes = vslot(dev, 27);
        f_res(
            dev,
            &hp,
            0,
            &rd,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            ptr::null(),
            &IID_ID3D12_RESOURCE,
            &mut vb,
        );
        let mut mp: *mut c_void = ptr::null_mut();
        let f_map: FnMap = vslot(vb, 8);
        f_map(vb, 0, ptr::null(), &mut mp);
        std::ptr::copy_nonoverlapping(expanded_v.as_ptr().cast::<u8>(), mp.cast::<u8>(), vb_bytes);
        let f_umap: FnUmap = vslot(vb, 9);
        f_umap(vb, 0, ptr::null());
        let f_va: FnVa = vslot(vb, 11);
        let vbv = D3d12VertexBufferView {
            buffer_location: f_va(vb),
            size_in_bytes: vb_bytes as u32,
            stride_in_bytes: size_of::<Vertex3d>() as u32,
        };

        let mut cl: *mut GuestComObject = ptr::null_mut();
        let f_cl: FnCl = vslot(dev, 12);
        f_cl(
            dev,
            0,
            0,
            ca,
            pso1,
            &IID_ID3D12_GRAPHICS_COMMAND_LIST,
            &mut cl,
        );
        let b1 = D3d12ResourceBarrier {
            kind: 0,
            flags: 0,
            transition: D3d12ResourceTransitionBarrier {
                p_resource: rt,
                subresource: u32::MAX,
                state_before: D3D12_RESOURCE_STATE_PRESENT,
                state_after: D3D12_RESOURCE_STATE_RENDER_TARGET,
            },
        };
        let b2 = D3d12ResourceBarrier {
            kind: 0,
            flags: 0,
            transition: D3d12ResourceTransitionBarrier {
                p_resource: rt,
                subresource: u32::MAX,
                state_before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                state_after: D3D12_RESOURCE_STATE_PRESENT,
            },
        };
        let vp = D3d12Viewport {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: 1280.0,
            height: 720.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let sr = D3d12Rect {
            left: 0,
            top: 0,
            right: 1280,
            bottom: 720,
        };
        let clr = [0.06f32, 0.08, 0.14, 1.0];

        let f_bar: FnBar = vslot(cl, 26);
        let f_vp: FnVp = vslot(cl, 21);
        let f_sr: FnSr = vslot(cl, 22);
        let f_om: FnOm = vslot(cl, 46);
        let f_clr: FnClr = vslot(cl, 48);
        let f_so: FnSet = vslot(cl, 30);
        let f_sp: FnSet = vslot(cl, 25);
        let f_tp: FnTopo = vslot(cl, 20);
        let f_vb: FnVb = vslot(cl, 44);
        let f_dr: FnDraw = vslot(cl, 12);
        let f_close: FnClose = vslot(cl, 9);
        f_bar(cl, 1, &b1);
        f_vp(cl, 1, &vp);
        f_sr(cl, 1, &sr);
        f_om(cl, 1, &rtv, 0, ptr::null());
        f_clr(cl, rtv, clr.as_ptr(), 0, ptr::null());
        f_so(cl, rs);
        f_sp(cl, pso1);
        f_tp(cl, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        f_vb(cl, 0, 1, &vbv);
        f_dr(cl, expanded_v.len() as u32, 1, 0, 0);
        f_bar(cl, 1, &b2);
        f_close(cl);

        let f_exec: FnExec = vslot(q, 10);
        f_exec(q, 1, &cl);
        let f_pr: FnPr = vslot(sc, 8);
        f_pr(sc, 1, 0);

        let f_rel: FnRel = vslot(dev, 2);
        for obj in [
            pso2, cl, vb, pso1, rs, blob, ca, heap, rt, sc, q, dev, ad3, ad1, factory,
        ] {
            f_rel(obj);
        }
    }

    // 2. XAudio2 + GameInput cross-platform COM bridge verification
    let xa2_id = ai.create_xaudio2();
    let mv_id = ai.xaudio2_create_mastering_voice(xa2_id, 2, 48_000);
    let sv_id = ai.xaudio2_create_source_voice(
        xa2_id,
        WaveFormatEx {
            format_tag: 1,
            channels: 1,
            samples_per_sec: 48_000,
            avg_bytes_per_sec: 96_000,
            block_align: 2,
            bits_per_sample: 16,
            cb_size: 0,
        },
    )?;
    let _ = ai.xaudio2_start_engine(xa2_id);
    let mut pcm = Vec::with_capacity(AUDIO_TEST_FRAMES * 2);
    for i in 0..AUDIO_TEST_FRAMES {
        let phase = (i as f32) * std::f32::consts::TAU * 440.0 / 48_000.0;
        let sample = (phase.sin() * 16_000.0) as i16;
        pcm.extend_from_slice(&sample.to_le_bytes());
    }
    ai.source_voice_submit_bytes(sv_id, &pcm, 0xCAFE_BEEF)?;
    let _ = ai.voice_set_volume(AudioInputComKind::XAudio2SourceVoice, sv_id, 0.75);
    let _ = ai.source_voice_set_frequency_ratio(sv_id, 1.0);
    let _ = ai.source_voice_start(sv_id);
    let st: XAudio2VoiceState = ai.source_voice_get_state(sv_id);
    let _ = ai.source_voice_stop(sv_id);
    ai.xaudio2_stop_engine(xa2_id);
    ai.voice_destroy(AudioInputComKind::XAudio2SourceVoice, sv_id);
    ai.voice_destroy(AudioInputComKind::XAudio2MasteringVoice, mv_id);

    let _gi_id = ai.create_game_input();
    let rd_id = ai
        .game_input_get_current_reading_handle(GAMEINPUT_KIND_GAMEPAD)
        .map_err(|e| {
            AlError::new(
                al_core::ErrorKind::BackendFailure,
                "full_com_boot",
                format!("GameInput reading err {e}"),
            )
        })?;
    let kind = ai.reading_get_input_kind(rd_id);
    let gp = ai.reading_get_gamepad_state(rd_id).unwrap_or_default();

    Ok((0, st.samples_played, kind, gp))
}

/// Runs the complete unified Block AD PE64 COM + DXBC/ALSC v2 + XAudio2 + GameInput pipeline.
pub fn run_full_com_pipeline(live_gpu: bool) -> Result<FullComRunOutput, AlError> {
    let t0 = Instant::now();
    let run_id = if live_gpu {
        "m8-full-com-dxbc-hardware"
    } else {
        "m8-full-com-dxbc-sim"
    };
    let provenance = ProvenanceMetadata::new(
        run_id,
        "AnotherLayer",
        env!("CARGO_PKG_VERSION"),
        HostCpuFeatures::default(),
        live_gpu,
        if live_gpu {
            RunKind::LiveHardware
        } else {
            RunKind::SyntheticUnitHarness
        },
    );
    let recorder = FlightRecorder::new(provenance);

    let pe_bytes = build_full_com_dxbc_guest_pe64();

    let mut d3d12_device_name: Option<String> = None;
    let mut d3d12_luid_hex: Option<String> = None;
    let mut d3d12_shader_model: Option<String> = None;
    let mut d3d12_dxr_tier: Option<u32> = None;
    let mut d3d12_budget_bytes = 0u64;
    let mut d3d12_usage_bytes = 0u64;

    let (caps, budget, vk_dev, vk_api_version, vk_vendor_id, vk_device_id): (
        RhiCapabilities,
        MemoryBudgetSnapshot,
        Option<VulkanDevice>,
        String,
        u32,
        u32,
    ) = if live_gpu {
        let dev = VulkanDevice::new_best_hardware(Some(&recorder))?;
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
    let queried_vram_budget_bytes = budget.budget_bytes;
    let shader_wave_mode = if caps
        .vulkan
        .as_ref()
        .is_some_and(al_rhi::VulkanCapabilities::supports_wave64)
    {
        "Wave64".to_owned()
    } else {
        "Wave32".to_owned()
    };

    struct TempCacheDirGuard(std::path::PathBuf);
    impl Drop for TempCacheDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    static CACHE_DIR_SEQ: AtomicU64 = AtomicU64::new(0);
    let uniq = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let seq = CACHE_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let cache_dir = std::env::temp_dir().join(format!(
        "al_full_com_alsc_{}_{}_{}",
        std::process::id(),
        uniq,
        seq
    ));
    let _cache_guard = TempCacheDirGuard(cache_dir.clone());
    let shader_cache = Arc::new(LocalShaderCache::new(&cache_dir)?);

    let d3d_bridge = D3D12ComBridge::new(caps, budget, vk_dev, None, recorder.clone())?;
    d3d_bridge.attach_shader_cache(Arc::clone(&shader_cache));

    let bind_cfg = RuntimeBindConfig {
        trampoline_cursor_rva: None,
        tls_index: 0,
        hle_config: Default::default(),
        rhi_device: None,
        d3d12_com_bridge: Some(Arc::clone(&d3d_bridge)),
        // The simulated run asserts on the synthetic pad below, so it must not read a real one.
        audio_input_com_bridge: (!live_gpu).then(|| {
            AudioInputComBridge::with_hardware_polling(
                recorder.clone(),
                Arc::new(InputRuntime::new()),
                false,
            )
        }),
    };
    let runtime = bind_and_prepare_pe64(&pe_bytes, bind_cfg, recorder.clone())?;

    // Seed controller slot 0 cleanly (overridden dynamically only if real hardware gamepad attached!)
    {
        let ai = runtime.audio_input_com_bridge();
        let input = ai.input_runtime();
        let _ = input.set_connected(0, true);
        let _ = input.push_input(
            0,
            XInputGamepad {
                buttons: XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_START,
                left_trigger: 128,
                right_trigger: 255,
                thumb_lx: 16_384,
                thumb_ly: 0,
                thumb_rx: 0,
                thumb_ry: 32_767,
            },
        );
    }

    let ordinal_1_resolved = runtime.bound_iat.iter().any(|imp| {
        imp.dll_name.eq_ignore_ascii_case("gameinput.dll")
            && al_hle::resolve_import_symbol_name(&imp.dll_name, &imp.symbol_name)
                == "GameInputCreate"
    });
    if !ordinal_1_resolved {
        return Err(AlError::new(
            al_core::ErrorKind::PolicyViolation,
            "runtime::full_com_boot",
            "gameinput.dll Ordinal #1 did not resolve to GameInputCreate",
        ));
    }

    let wx_violations = count_wx_violations(&runtime);
    if wx_violations != 0 || !runtime.mapped.is_wx_finalized() {
        return Err(AlError::new(
            al_core::ErrorKind::PolicyViolation,
            "runtime::full_com_boot",
            format!("expected 0 W^X violations, found {wx_violations}"),
        ));
    }

    let (exit_code, samples_played, gi_kind, gamepad) =
        execute_full_com_guest_or_simulate(&runtime)?;

    if exit_code != 0 {
        return Err(AlError::new(
            al_core::ErrorKind::BackendFailure,
            "runtime::full_com_boot",
            format!("guest full COM execution failed with code 0x{exit_code:08x}"),
        ));
    }

    let d3d_stats = d3d_bridge.stats();
    let frame = d3d_bridge.last_frame().ok_or_else(|| {
        AlError::new(
            al_core::ErrorKind::BackendFailure,
            "runtime::full_com_boot",
            "no frame produced by D3D12 COM Present()",
        )
    })?;
    let ai_bridge = runtime.audio_input_com_bridge();
    let ai_stats = ai_bridge.stats();

    let snap = recorder.snapshot(128);
    let _ = std::fs::remove_dir_all(&cache_dir);

    let actual_base = runtime.mapped.base_addr();
    let report = FullComReport {
        live_gpu,
        gpu_device_name,
        guest_abi: if cfg!(all(windows, target_arch = "x86_64")) {
            "native-win64-x86_64".to_owned()
        } else {
            "cross-platform-com-drive".to_owned()
        },
        exit_code,
        preferred_base: PREFERRED_IMAGE_BASE,
        actual_base,
        reloc_delta: runtime.reloc_report.delta,
        relocs_applied: runtime.reloc_report.applied_total as usize,
        wx_violations,
        d3d12_live_com_objects: d3d_stats.live_com_objects,
        d3d12_total_com_created: d3d_stats.total_com_created,
        d3d12_total_com_released: d3d_stats.total_com_released,
        audio_input_live_com_objects: ai_stats.live_com_objects,
        audio_input_total_com_created: ai_stats.total_com_created,
        audio_input_total_com_released: ai_stats.total_com_released,
        dxbc_shaders_lowered: d3d_stats.dxbc_shaders_lowered,
        dxbc_cache_misses: d3d_stats.dxbc_cache_misses,
        dxbc_cache_hits: d3d_stats.dxbc_cache_hits,
        draws_executed: d3d_stats.draws_executed,
        barriers_translated: d3d_stats.barriers_translated,
        present_count: d3d_stats.present_count,
        width: frame.width,
        height: frame.height,
        ssim: frame.ssim,
        validation_errors: frame.barrier_validation_errors,
        depth_inversions: frame.depth_occlusion_inversions,
        gpu_time_us: frame.gpu_exec_time_us,
        framebuffer_fnv1a_hex: frame.fnv1a_64_hex.clone(),
        audio_sample_rate_hz: ai_stats.mixer_stats.sample_rate_hz,
        audio_samples_played: samples_played,
        audio_underruns: ai_stats.mixer_stats.underrun_count,
        audio_rms_left: ai_stats.latest_mix_rms_left,
        audio_rms_right: ai_stats.latest_mix_rms_right,
        audio_peak_abs: ai_stats.latest_mix_peak_abs,
        gameinput_kind: gi_kind,
        gameinput_buttons: gamepad.buttons,
        gameinput_right_trigger: gamepad.right_trigger,
        gameinput_right_thumb_y: gamepad.right_thumbstick_y,
        gameinput_ordinal_1_resolved: ordinal_1_resolved,
        rows_lost: snap.rows_lost,
        wall_time_us: t0.elapsed().as_micros() as u64,
        vk_api_version,
        vk_vendor_id,
        vk_device_id,
        vk_luid_hex,
        shader_wave_mode,
        host_os: format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
        queried_vram_budget_bytes,
        d3d12_device_name,
        d3d12_luid_hex,
        d3d12_shader_model,
        d3d12_dxr_tier,
        d3d12_budget_bytes,
        d3d12_usage_bytes,
    };

    Ok(FullComRunOutput {
        report,
        snapshot: snap,
        framebuffer_rgba8: frame.framebuffer_rgba8,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_com_dxbc_xaudio2_gameinput_pe64_pipeline_passes_zero_leaks() {
        use al_hle::audio_input_com::{GAMEINPUT_GAMEPAD_A, GAMEINPUT_GAMEPAD_MENU};

        let out = run_full_com_pipeline(false).expect("full COM non-GPU pipeline");
        let r = &out.report;
        assert_eq!(r.exit_code, 0);
        assert!(r.gameinput_ordinal_1_resolved);
        assert_eq!(r.wx_violations, 0);
        assert_eq!(r.d3d12_live_com_objects, 0);
        assert_eq!(r.d3d12_total_com_created, r.d3d12_total_com_released);
        assert_eq!(r.audio_input_live_com_objects, 0);
        assert_eq!(
            r.audio_input_total_com_created,
            r.audio_input_total_com_released
        );
        assert_eq!(r.dxbc_shaders_lowered, 4);
        assert_eq!(r.dxbc_cache_misses, 2);
        assert_eq!(r.dxbc_cache_hits, 2);
        assert_eq!(r.draws_executed, 1);
        assert_eq!(r.present_count, 1);
        assert_eq!(r.validation_errors, 0);
        assert!(r.ssim >= 0.995, "ssim={}", r.ssim);
        assert_eq!(r.audio_sample_rate_hz, 48_000);
        assert_eq!(r.audio_samples_played, AUDIO_TEST_FRAMES as u64);
        assert_eq!(r.audio_underruns, 0);
        assert!(r.audio_rms_left > 0.05);
        assert_eq!(r.gameinput_kind, GAMEINPUT_KIND_GAMEPAD);
        assert_ne!(r.gameinput_buttons & GAMEINPUT_GAMEPAD_A, 0);
        assert_ne!(r.gameinput_buttons & GAMEINPUT_GAMEPAD_MENU, 0);
        assert!((r.gameinput_right_trigger - 1.0).abs() < 1e-3);
        assert!((r.gameinput_right_thumb_y - 1.0).abs() < 1e-3);
        assert_eq!(r.rows_lost, 0);
        let trace = out.to_trace_json();
        assert!(trace.contains("\"m8_full_com_dxbc\""));
        assert!(trace.contains("\"hardware_probe\""));
        assert!(trace.contains("\"provenance\""));
        assert!(trace.contains("\"rows_lost\""));
    }
}
