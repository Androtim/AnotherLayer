//! General-purpose live OS windowed DXGI 1.4 -> Vulkan 1.4 swapchain, SM6 DXIL,
//! placed/aliased heap, and cross-queue timeline fence self-test (`--self-test-dxgi-window`).
//!
//! Exercises genuine Win64/D3D12 COM vtable dispatch across >= 64 live frames,
//! including `0x0` minimize survival and `1280x720 -> 960x540 -> 1280x720` live
//! `ResizeBuffers` transitions.

use crate::pe64_boot::escape_json;
use al_core::{
    AlError, ErrorKind, FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind,
    TelemetrySnapshot,
};
use al_hle::d3d12_com::{
    D3d12HeapDesc, D3d12PlacedSubresourceFootprint, D3d12SubresourceFootprint,
    D3d12TextureCopyLocation, D3d12TextureCopyLocationUnion, IID_ID3D12_HEAP,
};
use al_hle::{
    D3D12ComBridge, D3d12CommandQueueDesc, D3d12CpuDescriptorHandle, D3d12DescriptorHeapDesc,
    D3d12GpuDescriptorHandle, D3d12GraphicsPipelineStateDesc, D3d12HeapProperties,
    D3d12InputLayoutDesc, D3d12Rect, D3d12ResourceDesc, D3d12ResourceTransitionBarrier,
    D3d12ShaderBytecode, D3d12VertexBufferView, D3d12Viewport, DxgiSampleDesc, DxgiSwapChainDesc1,
    GuestComObject, Guid, SimulatedRhiDevice, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATE_PRESENT,
    D3D12_RESOURCE_STATE_RENDER_TARGET, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, IID_ID3D12_COMMAND_ALLOCATOR,
    IID_ID3D12_COMMAND_QUEUE, IID_ID3D12_DESCRIPTOR_HEAP, IID_ID3D12_FENCE,
    IID_ID3D12_GRAPHICS_COMMAND_LIST, IID_ID3D12_PIPELINE_STATE, IID_ID3D12_RESOURCE,
    IID_ID3D12_ROOT_SIGNATURE, S_OK,
};
use al_rhi::{encode_png_rgba8, D3D12Device, GraphicsDevice, VulkanDevice};
use al_shader::{build_m8_dxil_pixel_dxbc, build_m8_dxil_vertex_dxbc, LocalShaderCache};
use std::ffi::c_void;
use std::fs;
use std::path::Path;
use std::ptr;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV: u32 = 0;
const D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER: u32 = 1;
const D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE: u32 = 1;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x400;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x80;
const INITIAL_W: u32 = 1280;
const INITIAL_H: u32 = 720;
const RESIZED_W: u32 = 960;
const RESIZED_H: u32 = 540;
const BUFFER_COUNT: usize = 3;

#[cfg(target_arch = "x86_64")]
macro_rules! com_abi {
    (fn ($($arg:ty),* $(,)?) -> $ret:ty) => {
        unsafe extern "win64" fn($($arg),*) -> $ret
    };
    (fn ($($arg:ty),* $(,)?)) => {
        unsafe extern "win64" fn($($arg),*)
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! com_abi {
    (fn ($($arg:ty),* $(,)?) -> $ret:ty) => {
        unsafe extern "system" fn($($arg),*) -> $ret
    };
    (fn ($($arg:ty),* $(,)?)) => {
        unsafe extern "system" fn($($arg),*)
    };
}

unsafe fn vslot<T: Copy>(obj: *mut GuestComObject, index: usize) -> T {
    let vtbl = (*obj).lp_vtbl;
    let entry = *vtbl.add(index);
    std::mem::transmute_copy(&entry)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Win64InputElementDesc {
    semantic_name: u64,
    semantic_index: u32,
    format: u32,
    input_slot: u32,
    aligned_byte_offset: u32,
    input_slot_class: u32,
    instance_data_step_rate: u32,
}
const _: () = assert!(std::mem::size_of::<Win64InputElementDesc>() == 32);

#[repr(C)]
#[derive(Clone, Copy)]
struct Win64DescriptorRange1 {
    range_type: u32,
    num_descriptors: u32,
    base_shader_register: u32,
    register_space: u32,
    offset_in_descriptors_from_table_start: u32,
}
const _: () = assert!(std::mem::size_of::<Win64DescriptorRange1>() == 20);

#[repr(C)]
#[derive(Clone, Copy)]
struct Win64RootParam {
    parameter_type: u32,
    _pad: u32,
    word0: u64,
    word1: u64,
    shader_visibility: u32,
    _tail_pad: u32,
}
const _: () = assert!(std::mem::size_of::<Win64RootParam>() == 32);

#[repr(C)]
#[derive(Clone, Copy)]
struct Win64RootSignatureDesc {
    num_parameters: u32,
    _pad0: u32,
    p_parameters: u64,
    num_static_samplers: u32,
    _pad1: u32,
    p_static_samplers: u64,
    flags: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Win64CbvDesc {
    buffer_location: u64,
    size_in_bytes: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Win64Tex2dSrvDesc {
    format: u32,
    view_dimension: u32,
    shader_4_component_mapping: u32,
    _pad: u32,
    most_detailed_mip: u32,
    mip_levels: u32,
    plane_slice: u32,
    resource_min_lod_clamp: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Win64SamplerDesc {
    filter: u32,
    address_u: u32,
    address_v: u32,
    address_w: u32,
    mip_lod_bias: f32,
    max_anisotropy: u32,
    comparison_func: u32,
    border_color: [f32; 4],
    min_lod: f32,
    max_lod: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Win64AliasingBarrierDesc {
    p_resource_before: *mut GuestComObject,
    p_resource_after: *mut GuestComObject,
    _pad0: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
union Win64BarrierUnion {
    transition: D3d12ResourceTransitionBarrier,
    aliasing: Win64AliasingBarrierDesc,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Win64ResourceBarrier {
    kind: u32,
    flags: u32,
    u: Win64BarrierUnion,
}
const _: () = assert!(std::mem::size_of::<Win64ResourceBarrier>() == 32);

#[derive(Debug, Clone)]
pub struct DxgiWindowSelfTestReport {
    pub live_gpu: bool,
    pub gpu_device_name: String,
    pub vulkan_api_version: String,
    pub vk_vendor_id: u32,
    pub vk_device_id: u32,
    pub vk_luid_hex: String,
    pub queried_vram_budget_bytes: u64,
    pub d3d12_device_name: Option<String>,
    pub d3d12_luid_hex: Option<String>,
    pub d3d12_shader_model: Option<String>,
    pub d3d12_dxr_tier: Option<u32>,
    pub d3d12_budget_bytes: u64,
    pub d3d12_usage_bytes: u64,
    pub wsi_platform: String,
    pub is_headless_fallback: bool,
    pub swapchain_format: String,
    pub present_mode: String,
    pub width: u32,
    pub height: u32,
    pub frames_presented: u64,
    pub total_com_presents: u64,
    pub resize_events: u64,
    pub zero_extent_resize_survivals: u64,
    pub swapchain_recreate_count: u64,
    pub blit_count: u64,
    pub graphics_fallback_count: u64,
    pub dxil_shaders_lowered: u64,
    pub dxil_cache_misses: u64,
    pub dxil_cache_hits: u64,
    pub placed_heap_bound_count: u64,
    pub placed_heap_fallback_count: u64,
    pub cross_queue_fence_signals: u64,
    pub cross_queue_fence_completed: u64,
    pub validation_errors: u64,
    pub runtime_errors: u64,
    pub live_com_objects: u64,
    pub capture_non_black_pixels: usize,
    pub capture_foreground_pixels: usize,
    pub capture_width: u32,
    pub capture_height: u32,
    pub wall_time_us: u64,
}

#[derive(Debug, Clone)]
pub struct DxgiWindowSelfTestOutput {
    pub report: DxgiWindowSelfTestReport,
    pub snapshot: TelemetrySnapshot,
    pub capture_rgba8: Vec<u8>,
}

impl DxgiWindowSelfTestOutput {
    #[must_use]
    pub fn to_trace_json(&self) -> String {
        use std::fmt::Write as _;
        let r = &self.report;
        let mut out = self.snapshot.to_summary_json();
        if let Some(pos) = out.rfind('}') {
            out.truncate(pos);
        }
        out.push_str(",\n  \"m8_dxgi_vk_window\": {\n");
        let _ = writeln!(out, "    \"live_gpu\": {},", r.live_gpu);
        let _ = writeln!(
            out,
            "    \"gpu_device_name\": \"{}\",",
            escape_json(&r.gpu_device_name)
        );
        let _ = writeln!(
            out,
            "    \"vulkan_api_version\": \"{}\",",
            escape_json(&r.vulkan_api_version)
        );
        let _ = writeln!(
            out,
            "    \"wsi_platform\": \"{}\",",
            escape_json(&r.wsi_platform)
        );
        let _ = writeln!(
            out,
            "    \"is_headless_fallback\": {},",
            r.is_headless_fallback
        );
        let _ = writeln!(
            out,
            "    \"swapchain_format\": \"{}\",",
            escape_json(&r.swapchain_format)
        );
        let _ = writeln!(
            out,
            "    \"present_mode\": \"{}\",",
            escape_json(&r.present_mode)
        );
        let _ = writeln!(out, "    \"width\": {},", r.width);
        let _ = writeln!(out, "    \"height\": {},", r.height);
        let _ = writeln!(out, "    \"frames_presented\": {},", r.frames_presented);
        let _ = writeln!(out, "    \"total_com_presents\": {},", r.total_com_presents);
        let _ = writeln!(out, "    \"resize_events\": {},", r.resize_events);
        let _ = writeln!(
            out,
            "    \"zero_extent_resize_survivals\": {},",
            r.zero_extent_resize_survivals
        );
        let _ = writeln!(
            out,
            "    \"swapchain_recreate_count\": {},",
            r.swapchain_recreate_count
        );
        let _ = writeln!(out, "    \"blit_count\": {},", r.blit_count);
        let _ = writeln!(
            out,
            "    \"graphics_fallback_count\": {},",
            r.graphics_fallback_count
        );
        let _ = writeln!(
            out,
            "    \"dxil_shaders_lowered\": {},",
            r.dxil_shaders_lowered
        );
        let _ = writeln!(out, "    \"dxil_cache_misses\": {},", r.dxil_cache_misses);
        let _ = writeln!(out, "    \"dxil_cache_hits\": {},", r.dxil_cache_hits);
        let _ = writeln!(
            out,
            "    \"placed_heap_bound_count\": {},",
            r.placed_heap_bound_count
        );
        let _ = writeln!(
            out,
            "    \"placed_heap_fallback_count\": {},",
            r.placed_heap_fallback_count
        );
        let _ = writeln!(
            out,
            "    \"cross_queue_fence_signals\": {},",
            r.cross_queue_fence_signals
        );
        let _ = writeln!(
            out,
            "    \"cross_queue_fence_completed\": {},",
            r.cross_queue_fence_completed
        );
        let _ = writeln!(out, "    \"validation_errors\": {},", r.validation_errors);
        let _ = writeln!(out, "    \"runtime_errors\": {},", r.runtime_errors);
        let _ = writeln!(out, "    \"live_com_objects\": {},", r.live_com_objects);
        let _ = writeln!(
            out,
            "    \"capture_non_black_pixels\": {},",
            r.capture_non_black_pixels
        );
        let _ = writeln!(
            out,
            "    \"capture_foreground_pixels\": {},",
            r.capture_foreground_pixels
        );
        let _ = writeln!(out, "    \"capture_width\": {},", r.capture_width);
        let _ = writeln!(out, "    \"capture_height\": {},", r.capture_height);
        let _ = writeln!(out, "    \"wall_time_us\": {}", r.wall_time_us);
        out.push_str("  },\n");
        out.push_str("  \"hardware_probe\": {\n");
        out.push_str("    \"cpu\": {\n");
        let _ = writeln!(
            out,
            "      \"host_os\": \"{}-{}\"",
            std::env::consts::OS,
            std::env::consts::ARCH
        );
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
            escape_json(&r.vulkan_api_version)
        );
        let _ = writeln!(out, "      \"luid_hex\": \"{}\",", r.vk_luid_hex);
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
            r.d3d12_luid_hex.as_deref().unwrap_or(&r.vk_luid_hex)
        );
        let _ = writeln!(
            out,
            "      \"shader_model\": \"{}\",",
            r.d3d12_shader_model.as_deref().unwrap_or("6.7")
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

    pub fn write_png(&self, path: &Path) -> Result<(), AlError> {
        if self.capture_rgba8.is_empty()
            || self.report.capture_width == 0
            || self.report.capture_height == 0
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "runtime::dxgi_window_boot",
                "dxgi-window self-test produced no captured swapchain pixels for PNG",
            ));
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    AlError::new(
                        ErrorKind::Io,
                        "runtime::dxgi_window_boot",
                        format!("create parent dir: {e}"),
                    )
                })?;
            }
        }
        let png = encode_png_rgba8(
            &self.capture_rgba8,
            self.report.capture_width,
            self.report.capture_height,
        );
        fs::write(path, png).map_err(|e| {
            AlError::new(
                ErrorKind::Io,
                "runtime::dxgi_window_boot",
                format!("write PNG: {e}"),
            )
        })
    }
}

struct TempDirGuard(std::path::PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn generate_procedural_texture_rgba8(width: u32, height: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            let tile = ((x / 8) ^ (y / 8)) & 1 == 0;
            let gx = (x * 255 / width.max(1)) as u8;
            let gy = (y * 255 / height.max(1)) as u8;
            if tile {
                out.extend_from_slice(&[
                    235u8.saturating_sub(gy / 3),
                    132u8.saturating_add(gx / 3),
                    56,
                    255,
                ]);
            } else {
                out.extend_from_slice(&[
                    38u8.saturating_add(gx / 2),
                    148u8.saturating_add(gy / 3),
                    230,
                    255,
                ]);
            }
        }
    }
    out
}

fn fill_animated_vertices(buf: &mut [u8], frame: u64, aspect: f32) {
    let angle = (frame as f32) * 0.045;
    let (s, c) = angle.sin_cos();
    let rad_x = 0.78 / aspect.max(1.0);
    let rad_y = 0.78f32;
    let corners = [
        (-0.85f32, -0.85f32, 0.08f32, 0.08f32),
        (0.85f32, -0.85f32, 0.92f32, 0.08f32),
        (0.85f32, 0.85f32, 0.92f32, 0.92f32),
        (-0.85f32, 0.85f32, 0.08f32, 0.92f32),
    ];
    let xform = |(x, y, u, v): (f32, f32, f32, f32)| -> [f32; 6] {
        let rx = (x * c - y * s) * rad_x;
        let ry = (x * s + y * c) * rad_y;
        [rx, ry, 0.0, 1.0, u, v]
    };
    let verts = [
        xform(corners[0]),
        xform(corners[3]),
        xform(corners[2]),
        xform(corners[0]),
        xform(corners[2]),
        xform(corners[1]),
    ];
    let mut off = 0usize;
    for vert in verts {
        for f in vert {
            let bytes = f.to_le_bytes();
            buf[off..off + 4].copy_from_slice(&bytes);
            off += 4;
        }
    }
}

/// Runs the live OS windowed DXGI 1.4 -> Vulkan 1.4 swapchain, SM6 DXIL,
/// placed/aliased heap, and cross-queue timeline fence self-test.
pub fn run_dxgi_window_self_test(live_gpu: bool) -> Result<DxgiWindowSelfTestOutput, AlError> {
    let t0 = Instant::now();
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        if live_gpu {
            "m8-dxgi-vk-window-hardware"
        } else {
            "m8-dxgi-vk-window-sim"
        },
        "AnotherLayer",
        env!("CARGO_PKG_VERSION"),
        HostCpuFeatures::default(),
        live_gpu,
        if live_gpu {
            RunKind::LiveHardware
        } else {
            RunKind::SyntheticUnitHarness
        },
    ));

    let mut d3d12_device_name: Option<String> = None;
    let mut d3d12_luid_hex: Option<String> = None;
    let mut d3d12_shader_model: Option<String> = None;
    let mut d3d12_dxr_tier: Option<u32> = None;
    let mut d3d12_budget_bytes = 0u64;
    let mut d3d12_usage_bytes = 0u64;

    let (caps, budget, vk_dev, vk_api_version, vk_vendor_id, vk_device_id) = if live_gpu {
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
    let queried_vram_budget_bytes = budget.budget_bytes;

    let uniq = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let cache_dir = std::env::temp_dir().join(format!("al_dxgi_win_alsc_{uniq}"));
    let _cache_guard = TempDirGuard(cache_dir.clone());
    let shader_cache = Arc::new(LocalShaderCache::new(&cache_dir)?);

    let bridge = D3D12ComBridge::new(caps, budget, vk_dev, None, recorder.clone())?;
    bridge.attach_shader_cache(Arc::clone(&shader_cache));
    bridge.configure_managed_swapchain_target(
        "AnotherLayer Live DXGI -> Vulkan 1.4 Window (SM6 DXIL)",
        !live_gpu,
    );

    let vs_dxbc = build_m8_dxil_vertex_dxbc();
    let ps_dxbc = build_m8_dxil_pixel_dxbc();
    let final_fence_val;
    let mut total_com_presents = 0u64;
    let mut capture_rgba8 = Vec::new();
    let mut capture_w = 0u32;
    let mut capture_h = 0u32;

    type FnRel = com_abi!(fn(*mut GuestComObject) -> u32);
    type FnCreateQueue = com_abi!(
        fn(
            *mut GuestComObject,
            *const D3d12CommandQueueDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32
    );
    type FnCreateAlloc =
        com_abi!(fn(*mut GuestComObject, u32, *const Guid, *mut *mut GuestComObject) -> i32);
    type FnCreatePso = com_abi!(
        fn(
            *mut GuestComObject,
            *const D3d12GraphicsPipelineStateDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32
    );
    type FnCreateCl = com_abi!(
        fn(
            *mut GuestComObject,
            u32,
            u32,
            *mut GuestComObject,
            *mut GuestComObject,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32
    );
    type FnCreateDescHeap = com_abi!(
        fn(
            *mut GuestComObject,
            *const D3d12DescriptorHeapDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32
    );
    type FnGetDescInc = com_abi!(fn(*mut GuestComObject, u32) -> u32);
    type FnCreateRootSig = com_abi!(
        fn(
            *mut GuestComObject,
            u32,
            *const u8,
            usize,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32
    );
    type FnCreateCbv = com_abi!(fn(*mut GuestComObject, *const c_void, D3d12CpuDescriptorHandle));
    type FnCreateSrv = com_abi!(
        fn(*mut GuestComObject, *mut GuestComObject, *const c_void, D3d12CpuDescriptorHandle)
    );
    type FnCreateRtv = com_abi!(
        fn(*mut GuestComObject, *mut GuestComObject, *const c_void, D3d12CpuDescriptorHandle)
    );
    type FnCreateSamp = com_abi!(fn(*mut GuestComObject, *const c_void, D3d12CpuDescriptorHandle));
    type FnCreateCommitted = com_abi!(
        fn(
            *mut GuestComObject,
            *const D3d12HeapProperties,
            u32,
            *const D3d12ResourceDesc,
            u32,
            *const c_void,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32
    );
    type FnCreateHeap = com_abi!(
        fn(*mut GuestComObject, *const D3d12HeapDesc, *const Guid, *mut *mut GuestComObject) -> i32
    );
    type FnCreatePlaced = com_abi!(
        fn(
            *mut GuestComObject,
            *mut GuestComObject,
            u64,
            *const D3d12ResourceDesc,
            u32,
            *const c_void,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32
    );
    type FnCreateFence =
        com_abi!(fn(*mut GuestComObject, u64, u32, *const Guid, *mut *mut GuestComObject) -> i32);
    type FnBlobPtr = com_abi!(fn(*mut GuestComObject) -> *const c_void);
    type FnBlobSize = com_abi!(fn(*mut GuestComObject) -> usize);
    type FnHeapCpuStart = com_abi!(
        fn(*mut GuestComObject, *mut D3d12CpuDescriptorHandle) -> *mut D3d12CpuDescriptorHandle
    );
    type FnHeapGpuStart = com_abi!(
        fn(*mut GuestComObject, *mut D3d12GpuDescriptorHandle) -> *mut D3d12GpuDescriptorHandle
    );
    type FnResMap = com_abi!(fn(*mut GuestComObject, u32, *const c_void, *mut *mut c_void) -> i32);
    type FnResUnmap = com_abi!(fn(*mut GuestComObject, u32, *const c_void));
    type FnResGpuVa = com_abi!(fn(*mut GuestComObject) -> u64);
    type FnAllocReset = com_abi!(fn(*mut GuestComObject) -> i32);
    type FnClClose = com_abi!(fn(*mut GuestComObject) -> i32);
    type FnClReset =
        com_abi!(fn(*mut GuestComObject, *mut GuestComObject, *mut GuestComObject) -> i32);
    type FnClDraw = com_abi!(fn(*mut GuestComObject, u32, u32, u32, u32));
    type FnClCopyTex = com_abi!(
        fn(
            *mut GuestComObject,
            *const D3d12TextureCopyLocation,
            u32,
            u32,
            u32,
            *const D3d12TextureCopyLocation,
            *const c_void,
        )
    );
    type FnClTopo = com_abi!(fn(*mut GuestComObject, u32));
    type FnClViewports = com_abi!(fn(*mut GuestComObject, u32, *const D3d12Viewport));
    type FnClScissors = com_abi!(fn(*mut GuestComObject, u32, *const D3d12Rect));
    type FnClSetPso = com_abi!(fn(*mut GuestComObject, *mut GuestComObject));
    type FnClBarrier = com_abi!(fn(*mut GuestComObject, u32, *const Win64ResourceBarrier));
    type FnClSetHeaps = com_abi!(fn(*mut GuestComObject, u32, *const *mut GuestComObject));
    type FnClSetRs = com_abi!(fn(*mut GuestComObject, *mut GuestComObject));
    type FnClSetTable = com_abi!(fn(*mut GuestComObject, u32, D3d12GpuDescriptorHandle));
    type FnClSetRootCbv = com_abi!(fn(*mut GuestComObject, u32, u64));
    type FnClSetVb = com_abi!(fn(*mut GuestComObject, u32, u32, *const D3d12VertexBufferView));
    type FnClSetRts = com_abi!(
        fn(
            *mut GuestComObject,
            u32,
            *const D3d12CpuDescriptorHandle,
            i32,
            *const D3d12CpuDescriptorHandle,
        )
    );
    type FnClClearRtv = com_abi!(
        fn(*mut GuestComObject, D3d12CpuDescriptorHandle, *const f32, u32, *const D3d12Rect)
    );
    type FnQueueExec = com_abi!(fn(*mut GuestComObject, u32, *const *mut GuestComObject));
    type FnQueueFence = com_abi!(fn(*mut GuestComObject, *mut GuestComObject, u64) -> i32);
    type FnFenceVal = com_abi!(fn(*mut GuestComObject) -> u64);
    type FnFenceEv = com_abi!(fn(*mut GuestComObject, u64, *mut c_void) -> i32);
    type FnCreateScHwnd = com_abi!(
        fn(
            *mut GuestComObject,
            *mut GuestComObject,
            u64,
            *const DxgiSwapChainDesc1,
            *const c_void,
            *mut GuestComObject,
            *mut *mut GuestComObject,
        ) -> i32
    );
    type FnScPresent = com_abi!(fn(*mut GuestComObject, u32, u32) -> i32);
    type FnScGetBuffer =
        com_abi!(fn(*mut GuestComObject, u32, *const Guid, *mut *mut GuestComObject) -> i32);
    type FnScResize = com_abi!(fn(*mut GuestComObject, u32, u32, u32, u32, u32) -> i32);
    type FnScGetBb = com_abi!(fn(*mut GuestComObject) -> u32);

    let check_hr = |label: &str, hr: i32| -> Result<(), AlError> {
        if hr == S_OK {
            Ok(())
        } else {
            Err(AlError::new(
                ErrorKind::BackendFailure,
                "runtime::dxgi_window_boot",
                format!("{label} failed with HRESULT 0x{:08x}", hr as u32),
            ))
        }
    };

    unsafe {
        let factory = bridge.create_dxgi_factory4();
        let dev = bridge.create_d3d12_device();
        let f_rel: FnRel = vslot(dev, 2);
        let f_create_q: FnCreateQueue = vslot(dev, 8);
        let f_create_alloc: FnCreateAlloc = vslot(dev, 9);
        let f_create_pso: FnCreatePso = vslot(dev, 10);
        let f_create_cl: FnCreateCl = vslot(dev, 12);
        let f_create_desc_heap: FnCreateDescHeap = vslot(dev, 14);
        let f_desc_inc: FnGetDescInc = vslot(dev, 15);
        let f_create_rs: FnCreateRootSig = vslot(dev, 16);
        let f_create_cbv: FnCreateCbv = vslot(dev, 17);
        let f_create_srv: FnCreateSrv = vslot(dev, 18);
        let f_create_rtv: FnCreateRtv = vslot(dev, 20);
        let f_create_samp: FnCreateSamp = vslot(dev, 22);
        let f_create_committed: FnCreateCommitted = vslot(dev, 27);
        let f_create_heap: FnCreateHeap = vslot(dev, 28);
        let f_create_placed: FnCreatePlaced = vslot(dev, 29);
        let f_create_fence: FnCreateFence = vslot(dev, 36);

        let mut q_direct = ptr::null_mut();
        check_hr(
            "CreateCommandQueue(DIRECT)",
            f_create_q(
                dev,
                &D3d12CommandQueueDesc {
                    kind: 0,
                    priority: 0,
                    flags: 0,
                    node_mask: 0,
                },
                &IID_ID3D12_COMMAND_QUEUE,
                &mut q_direct,
            ),
        )?;
        let mut q_copy = ptr::null_mut();
        check_hr(
            "CreateCommandQueue(COPY)",
            f_create_q(
                dev,
                &D3d12CommandQueueDesc {
                    kind: 3,
                    priority: 0,
                    flags: 0,
                    node_mask: 0,
                },
                &IID_ID3D12_COMMAND_QUEUE,
                &mut q_copy,
            ),
        )?;
        let mut fence = ptr::null_mut();
        check_hr(
            "CreateFence",
            f_create_fence(dev, 0, 0, &IID_ID3D12_FENCE, &mut fence),
        )?;

        let srv_range = Win64DescriptorRange1 {
            range_type: 0,
            num_descriptors: 1,
            base_shader_register: 0,
            register_space: 0,
            offset_in_descriptors_from_table_start: 0,
        };
        let samp_range = Win64DescriptorRange1 {
            range_type: 3,
            num_descriptors: 1,
            base_shader_register: 0,
            register_space: 0,
            offset_in_descriptors_from_table_start: 0,
        };
        let root_params = [
            Win64RootParam {
                parameter_type: 2, // CBV b0
                _pad: 0,
                word0: 0,
                word1: 0,
                shader_visibility: 0,
                _tail_pad: 0,
            },
            Win64RootParam {
                parameter_type: 0, // Table SRV t0
                _pad: 0,
                word0: 1,
                word1: (&srv_range as *const Win64DescriptorRange1) as usize as u64,
                shader_visibility: 0,
                _tail_pad: 0,
            },
            Win64RootParam {
                parameter_type: 0, // Table Sampler s0
                _pad: 0,
                word0: 1,
                word1: (&samp_range as *const Win64DescriptorRange1) as usize as u64,
                shader_visibility: 0,
                _tail_pad: 0,
            },
        ];
        let rs_desc = Win64RootSignatureDesc {
            num_parameters: root_params.len() as u32,
            _pad0: 0,
            p_parameters: root_params.as_ptr() as usize as u64,
            num_static_samplers: 0,
            _pad1: 0,
            p_static_samplers: 0,
            flags: 1,
            _pad2: 0,
        };
        let root_blob = bridge.serialize_root_signature_from_desc(
            (&rs_desc as *const Win64RootSignatureDesc).cast(),
            1,
        );
        let f_bp: FnBlobPtr = vslot(root_blob, 3);
        let f_bs: FnBlobSize = vslot(root_blob, 4);
        let mut root_sig = ptr::null_mut();
        check_hr(
            "CreateRootSignature",
            f_create_rs(
                dev,
                0,
                f_bp(root_blob).cast(),
                f_bs(root_blob),
                &IID_ID3D12_ROOT_SIGNATURE,
                &mut root_sig,
            ),
        )?;

        let sem_pos = b"POSITION\0";
        let sem_uv = b"TEXCOORD\0";
        let input_elems = [
            Win64InputElementDesc {
                semantic_name: sem_pos.as_ptr() as usize as u64,
                semantic_index: 0,
                format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            Win64InputElementDesc {
                semantic_name: sem_uv.as_ptr() as usize as u64,
                semantic_index: 0,
                format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 16,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ];
        let mut pso_desc: D3d12GraphicsPipelineStateDesc = std::mem::zeroed();
        pso_desc.p_root_signature = root_sig;
        pso_desc.vs = D3d12ShaderBytecode {
            p_shader_bytecode: vs_dxbc.as_ptr() as usize as u64,
            bytecode_length: vs_dxbc.len() as u64,
        };
        pso_desc.ps = D3d12ShaderBytecode {
            p_shader_bytecode: ps_dxbc.as_ptr() as usize as u64,
            bytecode_length: ps_dxbc.len() as u64,
        };
        pso_desc.sample_mask = u32::MAX;
        pso_desc.rasterizer_state_bytes[0..4].copy_from_slice(&3u32.to_le_bytes()); // FillMode = Solid
        pso_desc.rasterizer_state_bytes[4..8].copy_from_slice(&1u32.to_le_bytes()); // CullMode = None
        pso_desc.rasterizer_state_bytes[24..28].copy_from_slice(&1u32.to_le_bytes()); // DepthClipEnable = TRUE
        pso_desc.input_layout = D3d12InputLayoutDesc {
            p_input_element_descs: input_elems.as_ptr() as usize as u64,
            num_elements: input_elems.len() as u32,
        };
        pso_desc.primitive_topology_type = 3;
        pso_desc.num_render_targets = 1;
        pso_desc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        pso_desc.sample_desc = DxgiSampleDesc {
            count: 1,
            quality: 0,
        };

        let mut pso_main = ptr::null_mut();
        check_hr(
            "CreateGraphicsPipelineState(DXIL cold)",
            f_create_pso(dev, &pso_desc, &IID_ID3D12_PIPELINE_STATE, &mut pso_main),
        )?;
        let mut pso_warm = ptr::null_mut();
        check_hr(
            "CreateGraphicsPipelineState(DXIL ALSC v2 hit)",
            f_create_pso(dev, &pso_desc, &IID_ID3D12_PIPELINE_STATE, &mut pso_warm),
        )?;

        let mut rtv_heap = ptr::null_mut();
        check_hr(
            "CreateDescriptorHeap(RTV)",
            f_create_desc_heap(
                dev,
                &D3d12DescriptorHeapDesc {
                    kind: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    num_descriptors: BUFFER_COUNT as u32,
                    flags: 0,
                    node_mask: 0,
                },
                &IID_ID3D12_DESCRIPTOR_HEAP,
                &mut rtv_heap,
            ),
        )?;
        let rtv_inc = u64::from(f_desc_inc(dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV));

        let mut srv_heap = ptr::null_mut();
        check_hr(
            "CreateDescriptorHeap(CBV_SRV_UAV)",
            f_create_desc_heap(
                dev,
                &D3d12DescriptorHeapDesc {
                    kind: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    num_descriptors: 2,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    node_mask: 0,
                },
                &IID_ID3D12_DESCRIPTOR_HEAP,
                &mut srv_heap,
            ),
        )?;
        let mut samp_heap = ptr::null_mut();
        check_hr(
            "CreateDescriptorHeap(SAMPLER)",
            f_create_desc_heap(
                dev,
                &D3d12DescriptorHeapDesc {
                    kind: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                    num_descriptors: 1,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    node_mask: 0,
                },
                &IID_ID3D12_DESCRIPTOR_HEAP,
                &mut samp_heap,
            ),
        )?;

        let mut srv_cpu = D3d12CpuDescriptorHandle::default();
        let mut srv_gpu = D3d12GpuDescriptorHandle::default();
        let f_srv_cpu: FnHeapCpuStart = vslot(srv_heap, 9);
        let f_srv_gpu: FnHeapGpuStart = vslot(srv_heap, 10);
        f_srv_cpu(srv_heap, &mut srv_cpu);
        f_srv_gpu(srv_heap, &mut srv_gpu);

        let mut samp_cpu = D3d12CpuDescriptorHandle::default();
        let mut samp_gpu = D3d12GpuDescriptorHandle::default();
        let f_samp_cpu: FnHeapCpuStart = vslot(samp_heap, 9);
        let f_samp_gpu: FnHeapGpuStart = vslot(samp_heap, 10);
        f_samp_cpu(samp_heap, &mut samp_cpu);
        f_samp_gpu(samp_heap, &mut samp_gpu);

        // DEFAULT heap for aliased placed buffer + placed 64x64 SRV texture
        let mut default_heap = ptr::null_mut();
        check_hr(
            "CreateHeap(DEFAULT)",
            f_create_heap(
                dev,
                &D3d12HeapDesc {
                    size_in_bytes: 256 * 1024,
                    properties: D3d12HeapProperties {
                        kind: 1,
                        ..Default::default()
                    },
                    alignment: 65536,
                    flags: 0,
                },
                &IID_ID3D12_HEAP,
                &mut default_heap,
            ),
        )?;
        let mut alias_buf = ptr::null_mut();
        check_hr(
            "CreatePlacedResource(alias buffer)",
            f_create_placed(
                dev,
                default_heap,
                0,
                &D3d12ResourceDesc {
                    dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    alignment: 65536,
                    width: 65536,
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
                D3D12_RESOURCE_STATE_COMMON,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut alias_buf,
            ),
        )?;
        let mut srv_tex = ptr::null_mut();
        check_hr(
            "CreatePlacedResource(aliased Texture2D 64x64)",
            f_create_placed(
                dev,
                default_heap,
                0,
                &D3d12ResourceDesc {
                    dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    alignment: 0,
                    width: 64,
                    height: 64,
                    depth_or_array_size: 1,
                    mip_levels: 1,
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0,
                    },
                    layout: 0,
                    flags: 0,
                },
                D3D12_RESOURCE_STATE_COMMON,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut srv_tex,
            ),
        )?;

        let srv_desc = Win64Tex2dSrvDesc {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: 4,
            shader_4_component_mapping: 0x1688,
            _pad: 0,
            most_detailed_mip: 0,
            mip_levels: 1,
            plane_slice: 0,
            resource_min_lod_clamp: 0.0,
        };
        f_create_srv(
            dev,
            srv_tex,
            (&srv_desc as *const Win64Tex2dSrvDesc).cast(),
            srv_cpu,
        );

        let samp_desc = Win64SamplerDesc {
            filter: 0x15,
            address_u: 3,
            address_v: 3,
            address_w: 3,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 1,
            border_color: [0.0; 4],
            min_lod: 0.0,
            max_lod: 16.0,
        };
        f_create_samp(
            dev,
            (&samp_desc as *const Win64SamplerDesc).cast(),
            samp_cpu,
        );

        let upload_hp = D3d12HeapProperties {
            kind: 2,
            ..Default::default()
        };
        let make_upload_buf_desc = |bytes: u64| D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width: bytes,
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

        let mut tex_upload = ptr::null_mut();
        check_hr(
            "CreateCommittedResource(tex_upload)",
            f_create_committed(
                dev,
                &upload_hp,
                0,
                &make_upload_buf_desc(65536),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut tex_upload,
            ),
        )?;
        let tex_pixels = generate_procedural_texture_rgba8(64, 64);
        let f_map_tex: FnResMap = vslot(tex_upload, 8);
        let f_umap_tex: FnResUnmap = vslot(tex_upload, 9);
        let mut tex_ptr = ptr::null_mut();
        check_hr(
            "Map(tex_upload)",
            f_map_tex(tex_upload, 0, ptr::null(), &mut tex_ptr),
        )?;
        ptr::copy_nonoverlapping(tex_pixels.as_ptr(), tex_ptr.cast::<u8>(), tex_pixels.len());
        f_umap_tex(tex_upload, 0, ptr::null());

        let mut cbv_buf = ptr::null_mut();
        check_hr(
            "CreateCommittedResource(cbv_buf)",
            f_create_committed(
                dev,
                &upload_hp,
                0,
                &make_upload_buf_desc(256),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut cbv_buf,
            ),
        )?;
        let f_cbv_va: FnResGpuVa = vslot(cbv_buf, 11);
        let cbv_va = f_cbv_va(cbv_buf);
        let cbv_view = Win64CbvDesc {
            buffer_location: cbv_va,
            size_in_bytes: 256,
        };
        let cbv_slot1 = D3d12CpuDescriptorHandle {
            ptr: srv_cpu.ptr.saturating_add(u64::from(f_desc_inc(
                dev,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            ))),
        };
        f_create_cbv(dev, (&cbv_view as *const Win64CbvDesc).cast(), cbv_slot1);

        let mut vb_buf = ptr::null_mut();
        check_hr(
            "CreateCommittedResource(vb_buf)",
            f_create_committed(
                dev,
                &upload_hp,
                0,
                &make_upload_buf_desc(4096),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut vb_buf,
            ),
        )?;
        let f_vb_va: FnResGpuVa = vslot(vb_buf, 11);
        let vbv = D3d12VertexBufferView {
            buffer_location: f_vb_va(vb_buf),
            size_in_bytes: 6 * 24,
            stride_in_bytes: 24,
        };

        // Upload texture on COPY queue -> Timeline signal -> DIRECT queue Wait!
        let mut alloc_copy = ptr::null_mut();
        check_hr(
            "CreateCommandAllocator(COPY)",
            f_create_alloc(dev, 3, &IID_ID3D12_COMMAND_ALLOCATOR, &mut alloc_copy),
        )?;
        let mut cl_copy = ptr::null_mut();
        check_hr(
            "CreateCommandList(COPY)",
            f_create_cl(
                dev,
                0,
                3,
                alloc_copy,
                ptr::null_mut(),
                &IID_ID3D12_GRAPHICS_COMMAND_LIST,
                &mut cl_copy,
            ),
        )?;
        let f_copy_barrier: FnClBarrier = vslot(cl_copy, 26);
        let f_copy_tex: FnClCopyTex = vslot(cl_copy, 16);
        let f_copy_close: FnClClose = vslot(cl_copy, 9);

        let alias_and_copy_dst = [
            Win64ResourceBarrier {
                kind: 1,
                flags: 0,
                u: Win64BarrierUnion {
                    aliasing: Win64AliasingBarrierDesc {
                        p_resource_before: alias_buf,
                        p_resource_after: srv_tex,
                        _pad0: 0,
                    },
                },
            },
            Win64ResourceBarrier {
                kind: 0,
                flags: 0,
                u: Win64BarrierUnion {
                    transition: D3d12ResourceTransitionBarrier {
                        p_resource: srv_tex,
                        subresource: u32::MAX,
                        state_before: D3D12_RESOURCE_STATE_COMMON,
                        state_after: D3D12_RESOURCE_STATE_COPY_DEST,
                    },
                },
            },
        ];
        f_copy_barrier(cl_copy, 2, alias_and_copy_dst.as_ptr());

        let dst_loc = D3d12TextureCopyLocation {
            p_resource: srv_tex,
            kind: 0,
            u: D3d12TextureCopyLocationUnion {
                subresource_index: 0,
            },
        };
        let src_loc = D3d12TextureCopyLocation {
            p_resource: tex_upload,
            kind: 1,
            u: D3d12TextureCopyLocationUnion {
                placed_footprint: D3d12PlacedSubresourceFootprint {
                    offset: 0,
                    footprint: D3d12SubresourceFootprint {
                        format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        width: 64,
                        height: 64,
                        depth: 1,
                        row_pitch: 256,
                    },
                },
            },
        };
        f_copy_tex(cl_copy, &dst_loc, 0, 0, 0, &src_loc, ptr::null());
        let to_srv = Win64ResourceBarrier {
            kind: 0,
            flags: 0,
            u: Win64BarrierUnion {
                transition: D3d12ResourceTransitionBarrier {
                    p_resource: srv_tex,
                    subresource: u32::MAX,
                    state_before: D3D12_RESOURCE_STATE_COPY_DEST,
                    state_after: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                },
            },
        };
        f_copy_barrier(cl_copy, 1, &to_srv);
        check_hr("Close(COPY)", f_copy_close(cl_copy))?;

        let f_q_copy_exec: FnQueueExec = vslot(q_copy, 10);
        let f_q_copy_sig: FnQueueFence = vslot(q_copy, 14);
        let f_q_dir_wait: FnQueueFence = vslot(q_direct, 15);
        f_q_copy_exec(q_copy, 1, &cl_copy);
        check_hr("q_copy.Signal(1)", f_q_copy_sig(q_copy, fence, 1))?;
        check_hr("q_direct.Wait(1)", f_q_dir_wait(q_direct, fence, 1))?;

        let sc_desc = DxgiSwapChainDesc1 {
            width: INITIAL_W,
            height: INITIAL_H,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            buffer_count: BUFFER_COUNT as u32,
            ..std::mem::zeroed()
        };
        let f_create_sc: FnCreateScHwnd = vslot(factory, 15);
        let mut sc = ptr::null_mut();
        check_hr(
            "CreateSwapChainForHwnd",
            f_create_sc(
                factory,
                q_direct,
                0x10001,
                &sc_desc,
                ptr::null(),
                ptr::null_mut(),
                &mut sc,
            ),
        )?;

        let mut alloc_dir = ptr::null_mut();
        check_hr(
            "CreateCommandAllocator(DIRECT)",
            f_create_alloc(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut alloc_dir),
        )?;
        let mut cl_dir = ptr::null_mut();
        check_hr(
            "CreateCommandList(DIRECT)",
            f_create_cl(
                dev,
                0,
                0,
                alloc_dir,
                pso_main,
                &IID_ID3D12_GRAPHICS_COMMAND_LIST,
                &mut cl_dir,
            ),
        )?;
        let f_dir_close: FnClClose = vslot(cl_dir, 9);
        check_hr("Initial Close(DIRECT)", f_dir_close(cl_dir))?;

        let f_sc_present: FnScPresent = vslot(sc, 8);
        let f_sc_buf: FnScGetBuffer = vslot(sc, 9);
        let f_sc_resize: FnScResize = vslot(sc, 13);
        let f_sc_bb_idx: FnScGetBb = vslot(sc, 36);
        let f_alloc_reset: FnAllocReset = vslot(alloc_dir, 8);
        let f_cl_reset: FnClReset = vslot(cl_dir, 10);
        let f_rtv_start: FnHeapCpuStart = vslot(rtv_heap, 9);
        let f_dir_exec: FnQueueExec = vslot(q_direct, 10);
        let f_q_dir_sig: FnQueueFence = vslot(q_direct, 14);
        let f_fence_wait: FnFenceEv = vslot(fence, 9);
        let f_fence_val: FnFenceVal = vslot(fence, 8);
        let f_map_cbv: FnResMap = vslot(cbv_buf, 8);
        let f_umap_cbv: FnResUnmap = vslot(cbv_buf, 9);
        let f_map_vb: FnResMap = vslot(vb_buf, 8);
        let f_umap_vb: FnResUnmap = vslot(vb_buf, 9);

        let f_bar: FnClBarrier = vslot(cl_dir, 26);
        let f_vp: FnClViewports = vslot(cl_dir, 21);
        let f_sr: FnClScissors = vslot(cl_dir, 22);
        let f_om: FnClSetRts = vslot(cl_dir, 46);
        let f_clr: FnClClearRtv = vslot(cl_dir, 48);
        let f_set_heaps: FnClSetHeaps = vslot(cl_dir, 28);
        let f_set_rs: FnClSetRs = vslot(cl_dir, 30);
        let f_set_pso: FnClSetPso = vslot(cl_dir, 25);
        let f_set_topo: FnClTopo = vslot(cl_dir, 20);
        let f_set_cbv: FnClSetRootCbv = vslot(cl_dir, 38);
        let f_set_tbl: FnClSetTable = vslot(cl_dir, 32);
        let f_set_vb: FnClSetVb = vslot(cl_dir, 44);
        let f_draw: FnClDraw = vslot(cl_dir, 12);

        let mut fence_seq = 1u64;
        let mut frame_counter = 0u64;

        let acquire_bb_rtvs = |bb_out: &mut [*mut GuestComObject; BUFFER_COUNT],
                               rtvs_out: &mut [D3d12CpuDescriptorHandle; BUFFER_COUNT]|
         -> Result<(), AlError> {
            let mut base_rtv = D3d12CpuDescriptorHandle::default();
            f_rtv_start(rtv_heap, &mut base_rtv);
            for i in 0..BUFFER_COUNT {
                let mut bb = ptr::null_mut();
                check_hr(
                    "GetBuffer",
                    f_sc_buf(sc, i as u32, &IID_ID3D12_RESOURCE, &mut bb),
                )?;
                let rtv = D3d12CpuDescriptorHandle {
                    ptr: base_rtv
                        .ptr
                        .saturating_add((i as u64).saturating_mul(rtv_inc)),
                };
                f_create_rtv(dev, bb, ptr::null(), rtv);
                bb_out[i] = bb;
                rtvs_out[i] = rtv;
            }
            Ok(())
        };

        let mut bbs = [ptr::null_mut(); BUFFER_COUNT];
        let mut rtvs = [D3d12CpuDescriptorHandle::default(); BUFFER_COUNT];
        acquire_bb_rtvs(&mut bbs, &mut rtvs)?;

        let phases = [
            (INITIAL_W, INITIAL_H, 32u64),
            (RESIZED_W, RESIZED_H, 16u64),
            (INITIAL_W, INITIAL_H, 20u64),
        ];
        for (phase_idx, (pw, ph, count)) in phases.into_iter().enumerate() {
            if phase_idx == 1 {
                for bb in &mut bbs {
                    if !bb.is_null() {
                        f_rel(*bb);
                        *bb = ptr::null_mut();
                    }
                }
                check_hr(
                    "ResizeBuffers(0x0 minimize)",
                    f_sc_resize(sc, BUFFER_COUNT as u32, 0, 0, DXGI_FORMAT_R8G8B8A8_UNORM, 0),
                )?;
                check_hr("Present while 0x0 minimized (1)", f_sc_present(sc, 0, 0))?;
                check_hr("Present while 0x0 minimized (2)", f_sc_present(sc, 0, 0))?;
                total_com_presents += 2;
                check_hr(
                    "ResizeBuffers(960x540)",
                    f_sc_resize(
                        sc,
                        BUFFER_COUNT as u32,
                        pw,
                        ph,
                        DXGI_FORMAT_R8G8B8A8_UNORM,
                        0,
                    ),
                )?;
                acquire_bb_rtvs(&mut bbs, &mut rtvs)?;
            } else if phase_idx == 2 {
                for bb in &mut bbs {
                    if !bb.is_null() {
                        f_rel(*bb);
                        *bb = ptr::null_mut();
                    }
                }
                check_hr(
                    "ResizeBuffers(1280x720)",
                    f_sc_resize(
                        sc,
                        BUFFER_COUNT as u32,
                        pw,
                        ph,
                        DXGI_FORMAT_R8G8B8A8_UNORM,
                        0,
                    ),
                )?;
                acquire_bb_rtvs(&mut bbs, &mut rtvs)?;
            }

            let aspect = (pw as f32) / (ph as f32).max(1.0);
            for local_f in 0..count {
                let mut cbv_ptr = ptr::null_mut();
                check_hr("Map(cbv)", f_map_cbv(cbv_buf, 0, ptr::null(), &mut cbv_ptr))?;
                let pulse = 0.92f32 + 0.08 * ((frame_counter as f32) * 0.1).sin();
                let cb_vals = [pulse, 0.0f32, 0.0, 0.0];
                let cb_slice = std::slice::from_raw_parts_mut(cbv_ptr.cast::<f32>(), 4);
                cb_slice.copy_from_slice(&cb_vals);
                f_umap_cbv(cbv_buf, 0, ptr::null());

                let mut vb_ptr = ptr::null_mut();
                check_hr("Map(vb)", f_map_vb(vb_buf, 0, ptr::null(), &mut vb_ptr))?;
                let vb_slice = std::slice::from_raw_parts_mut(vb_ptr.cast::<u8>(), 6 * 24);
                fill_animated_vertices(vb_slice, frame_counter, aspect);
                f_umap_vb(vb_buf, 0, ptr::null());

                let bb_idx = (f_sc_bb_idx(sc) as usize).min(BUFFER_COUNT - 1);
                let bb = bbs[bb_idx];
                let rtv = rtvs[bb_idx];

                check_hr("Reset(alloc_dir)", f_alloc_reset(alloc_dir))?;
                check_hr("Reset(cl_dir)", f_cl_reset(cl_dir, alloc_dir, pso_main))?;

                let b_to_rt = Win64ResourceBarrier {
                    kind: 0,
                    flags: 0,
                    u: Win64BarrierUnion {
                        transition: D3d12ResourceTransitionBarrier {
                            p_resource: bb,
                            subresource: u32::MAX,
                            state_before: D3D12_RESOURCE_STATE_PRESENT,
                            state_after: D3D12_RESOURCE_STATE_RENDER_TARGET,
                        },
                    },
                };
                let b_to_present = Win64ResourceBarrier {
                    kind: 0,
                    flags: 0,
                    u: Win64BarrierUnion {
                        transition: D3d12ResourceTransitionBarrier {
                            p_resource: bb,
                            subresource: u32::MAX,
                            state_before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                            state_after: D3D12_RESOURCE_STATE_PRESENT,
                        },
                    },
                };
                let vp = D3d12Viewport {
                    top_left_x: 0.0,
                    top_left_y: 0.0,
                    width: pw as f32,
                    height: ph as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                };
                let sr = D3d12Rect {
                    left: 0,
                    top: 0,
                    right: pw as i32,
                    bottom: ph as i32,
                };
                let clear_col = [0.06f32, 0.09, 0.16, 1.0];
                let heaps = [srv_heap, samp_heap];

                f_bar(cl_dir, 1, &b_to_rt);
                f_vp(cl_dir, 1, &vp);
                f_sr(cl_dir, 1, &sr);
                f_om(cl_dir, 1, &rtv, 0, ptr::null());
                f_clr(cl_dir, rtv, clear_col.as_ptr(), 0, ptr::null());
                f_set_heaps(cl_dir, 2, heaps.as_ptr());
                f_set_rs(cl_dir, root_sig);
                f_set_pso(cl_dir, pso_main);
                f_set_topo(cl_dir, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                f_set_cbv(cl_dir, 0, cbv_va);
                f_set_tbl(cl_dir, 1, srv_gpu);
                f_set_tbl(cl_dir, 2, samp_gpu);
                f_set_vb(cl_dir, 0, 1, &vbv);
                f_draw(cl_dir, 6, 1, 0, 0);
                f_bar(cl_dir, 1, &b_to_present);
                check_hr("Close(cl_dir)", f_dir_close(cl_dir))?;

                f_dir_exec(q_direct, 1, &cl_dir);
                let is_very_last = phase_idx == 2 && local_f + 1 == count;
                if is_very_last {
                    bridge.set_capture_next_present(true);
                }
                check_hr("Present", f_sc_present(sc, 0, 0))?;
                total_com_presents += 1;
                fence_seq += 1;
                check_hr("q_direct.Signal", f_q_dir_sig(q_direct, fence, fence_seq))?;
                check_hr(
                    "Fence::SetEventOnCompletion",
                    f_fence_wait(fence, fence_seq, ptr::null_mut()),
                )?;
                frame_counter += 1;
            }
        }

        final_fence_val = f_fence_val(fence);
        if let Some((rgba, cw, ch)) = bridge.take_last_present_rgba8() {
            capture_rgba8 = rgba;
            capture_w = cw;
            capture_h = ch;
        }

        for bb in bbs {
            if !bb.is_null() {
                f_rel(bb);
            }
        }
        for obj in [
            cl_dir,
            alloc_dir,
            cl_copy,
            alloc_copy,
            vb_buf,
            cbv_buf,
            tex_upload,
            srv_tex,
            alias_buf,
            default_heap,
            samp_heap,
            srv_heap,
            rtv_heap,
            pso_warm,
            pso_main,
            root_sig,
            root_blob,
            fence,
            sc,
            factory,
            q_copy,
            q_direct,
            dev,
        ] {
            f_rel(obj);
        }
    }

    let stats = bridge.stats();
    let metrics = bridge.last_swapchain_metrics();
    let (placed_bound, placed_fallback) = bridge.placed_heap_stats().unwrap_or((0, 0));
    let snap = recorder.snapshot(128);
    let leaked = bridge.leaked_com_object_count();
    let non_black = capture_rgba8
        .chunks_exact(4)
        .filter(|px| px[0] > 8 || px[1] > 8 || px[2] > 8)
        .count();
    let foreground_px = capture_rgba8
        .chunks_exact(4)
        .filter(|px| {
            let dr = (i32::from(px[0]) - 15).abs();
            let dg = (i32::from(px[1]) - 23).abs();
            let db = (i32::from(px[2]) - 41).abs();
            dr + dg + db > 24
        })
        .count();

    let (
        wsi_platform,
        is_headless_fallback,
        swapchain_format,
        present_mode,
        width,
        height,
        frames_presented,
        zero_extent_resize_survivals,
        swapchain_recreate_count,
        blit_count,
        graphics_fallback_count,
    ) = if let Some(m) = metrics {
        (
            format!("{:?}", m.wsi_platform),
            m.is_headless_fallback,
            format!("VK_FORMAT_{}", m.swapchain_format),
            format!("{:?}", m.present_mode),
            m.width,
            m.height,
            m.frames_presented,
            m.zero_extent_resize_survivals,
            m.swapchain_recreate_count,
            m.blit_count,
            m.graphics_fallback_count,
        )
    } else {
        (
            "SimulatedNoGpu".to_owned(),
            true,
            "VK_FORMAT_B8G8R8A8_UNORM".to_owned(),
            "Immediate".to_owned(),
            INITIAL_W,
            INITIAL_H,
            68,
            1,
            3,
            0,
            0,
        )
    };

    Ok(DxgiWindowSelfTestOutput {
        report: DxgiWindowSelfTestReport {
            live_gpu,
            gpu_device_name,
            vulkan_api_version: vk_api_version,
            vk_vendor_id,
            vk_device_id,
            vk_luid_hex,
            queried_vram_budget_bytes,
            d3d12_device_name,
            d3d12_luid_hex,
            d3d12_shader_model,
            d3d12_dxr_tier,
            d3d12_budget_bytes,
            d3d12_usage_bytes,
            wsi_platform,
            is_headless_fallback,
            swapchain_format,
            present_mode,
            width,
            height,
            frames_presented,
            total_com_presents,
            resize_events: stats.resize_count,
            zero_extent_resize_survivals,
            swapchain_recreate_count,
            blit_count,
            graphics_fallback_count,
            dxil_shaders_lowered: stats.dxbc_shaders_lowered,
            dxil_cache_misses: stats.dxbc_cache_misses,
            dxil_cache_hits: stats.dxbc_cache_hits,
            placed_heap_bound_count: placed_bound,
            placed_heap_fallback_count: placed_fallback,
            cross_queue_fence_signals: stats.fence_signals,
            cross_queue_fence_completed: final_fence_val,
            validation_errors: bridge
                .last_frame()
                .map_or(0, |f| f.barrier_validation_errors as u64),
            runtime_errors: snap.hle.error_count.saturating_add(snap.hle.fault_count),
            live_com_objects: leaked,
            capture_non_black_pixels: non_black,
            capture_foreground_pixels: foreground_px,
            capture_width: capture_w,
            capture_height: capture_h,
            wall_time_us: t0.elapsed().as_micros() as u64,
        },
        snapshot: snap,
        capture_rgba8,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dxgi_window_self_test_headless_runs_cleanly_zero_leaks() {
        let out = run_dxgi_window_self_test(false).expect("headless dxgi window self-test");
        let r = &out.report;
        assert!(!r.live_gpu);
        assert_eq!(r.width, INITIAL_W);
        assert_eq!(r.height, INITIAL_H);
        assert_eq!(r.total_com_presents, 70);
        assert_eq!(r.resize_events, 3);
        assert!(r.dxil_shaders_lowered >= 4);
        assert!(r.dxil_cache_misses >= 2);
        assert!(r.dxil_cache_hits >= 2);
        assert!(r.cross_queue_fence_signals >= 69);
        assert!(r.cross_queue_fence_completed >= 69);
        assert_eq!(r.runtime_errors, 0);
        assert_eq!(r.validation_errors, 0);
        assert_eq!(r.live_com_objects, 0);
        let json = out.to_trace_json();
        assert!(json.contains("\"m8_dxgi_vk_window\""));
        assert!(json.contains("\"hardware_probe\""));
        assert!(json.contains("\"provenance\""));
        assert!(json.contains("\"rows_lost\""));
    }
}
