//! Entry #837: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//!
//! 1. **3D Voxel UAV Rasterization, Compute Mip-Downsample & Soft Voxel AO Raymarch
//!    (`entry837_3d_voxel_uav_raster_mip_downsample_and_raymarch_dual_adapter`):**
//!    - Allocates a `32x32x32` 2-mip `R8G8B8A8_UNORM` 3D voxel volume (`Texture3D`), clears mip 0
//!      via compute UAV, then rasterizes a `32x32` pass whose pixel shader writes 3D scene
//!      primitives (floor slab, red box, blue sphere, green pillar) directly into `RWTexture3D`
//!      mip 0.
//!    - Runs a compute 3D mip-downsample pass (`32^3 -> 16^3`) reading mip 0 and writing `2x2x2`
//!      box-filtered RGBA into mip 1, while atomically counting occupied voxels in mip 0 and mip 1
//!      via `InterlockedAdd`.
//!    - Raymarches the 3D voxel volume in a `64x64` graphics pass using exact mip-0 voxel hits
//!      plus hardware 3D trilinear `SampleLevel(..., 1.0)` on the downsampled `16^3` mip 1 for
//!      soft voxel ambient occlusion.
//!    - Verifies exact mip-0/mip-1 voxel occupancy counts and all `4096/4096` raymarched pixels
//!      against the CPU reference oracle plus strict zero-leak teardown.
//!
//! 2. **Reusable Bundle Replay Across 4 Viewports/Scissors, Root Constants & Base-Vertex Draws
//!    (`entry837_bundle_replay_4_viewports_root_constants_and_base_vertex_dual_adapter`):**
//!    - Packs 3 distinct indexed meshes into a single shared vertex buffer and single shared
//!      16-bit index buffer, using local 0-based indices so non-zero `base_vertex_location`
//!      (`vertex_offset`) and `start_index_location` (`first_index`) are strictly exercised.
//!    - Records a reusable D3D12 Bundle (`ExecuteBundle` / secondary command buffer) issuing all
//!      3 indexed draws and replays it 4 times in one frame across 4 inset quadrant viewports and
//!      scissors with distinct per-quadrant root constants (`InlineConstants`: color tint +
//!      NDC scale/offset transform).
//!    - Verifies `draw_calls == 12`, zero scissor/viewport bleed across all margin pixels, all 4
//!      quadrants mutually distinct and matching the CPU oracle (`4096/4096` pixels), and strict
//!      zero-leak teardown.
//!
//! 3. **Occlusion Queries, Hardware `SetPredication` & Monotonic GPU Timestamps
//!    (`entry837_occlusion_query_set_predication_and_gpu_timestamps_dual_adapter`):**
//!    - Renders a depth occluder wall (`z = 0.50`) into a `64x64` color + `D32_FLOAT` target,
//!      runs two `D3D12_QUERY_TYPE_OCCLUSION` queries on a visible proxy quad (`z = 0.25`, in
//!      front of wall) and an occluded proxy quad (`z = 0.75`, behind wall), and resolves both
//!      via `ResolveQueryData` into a device-local predication buffer.
//!    - Drives hardware `SetPredication` (`EQUAL_ZERO`) directly from the resolved query results
//!      so a follow-up green marker executes for the visible object while a follow-up red marker
//!      is skipped for the occluded object.
//!    - Brackets the batch with a GPU timestamp pair (`D3D12_QUERY_TYPE_TIMESTAMP`) confirming
//!      monotonic ordering (`t1 >= t0`), verifies exact resolved occlusion counts (`256` and `0`),
//!      all `4096/4096` pixels against the CPU oracle, and strict zero-leak teardown (including
//!      query heaps).

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, D3D12_QUERY_HEAP_TYPE_OCCLUSION,
    D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE_OCCLUSION, D3D12_QUERY_TYPE_TIMESTAMP,
    PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, ShaderStage,
};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R16_UINT: u32 = 57;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_SRV_DIMENSION_TEXTURE3D: u32 = 8;
const D3D12_UAV_DIMENSION_TEXTURE3D: u32 = 8;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_PREDICATION: u32 = 0x0000_0200;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

const D3D12_PREDICATION_OP_EQUAL_ZERO: u32 = 0;

const IMG_W: u32 = 64;
const IMG_H: u32 = 64;

struct AdapterCaps {
    device_name: String,
    vendor_id: u32,
    device_id: u32,
    conditional_rendering: bool,
}

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let base = if cfg!(windows) && Path::new(r"D:\AnotherLayer-cache\tmp").exists() {
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry837")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry837_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry837 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        vendor_id: info.vendor_id,
        device_id: info.device_id,
        conditional_rendering: vk_dev.supports_conditional_rendering(),
    };
    eprintln!(
        "[entry837] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} conditional_rendering={}",
        caps.device_name, caps.vendor_id, caps.device_id, caps.conditional_rendering,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry837 skip] {label}: executor init failed ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    Some((exec, caps, cache_dir))
}

fn binding_kind_code(kind: DxbcBindingKind) -> u32 {
    match kind {
        DxbcBindingKind::ConstantBuffer => 0,
        DxbcBindingKind::TextureSrv => 1,
        DxbcBindingKind::StructuredSrv => 2,
        DxbcBindingKind::Sampler => 3,
        DxbcBindingKind::StructuredUav => 4,
        DxbcBindingKind::BindlessTextureArray => 5,
        DxbcBindingKind::BindlessStorageBufferArray => 6,
        DxbcBindingKind::BindlessSamplerArray => 7,
        DxbcBindingKind::TextureSrvArray => 8,
        DxbcBindingKind::UavCounter => 9,
        DxbcBindingKind::StorageImage => 10,
        DxbcBindingKind::AccelerationStructure => 11,
        DxbcBindingKind::TexelBufferSrv => 12,
        DxbcBindingKind::TexelBufferUav => 13,
    }
}

fn convert_bindings(bindings: &[DxbcSpirvBinding], offset: u32) -> Vec<D3d12ExecShaderBindingSpec> {
    bindings
        .iter()
        .map(|b| D3d12ExecShaderBindingSpec {
            kind: binding_kind_code(b.kind),
            register: b.register,
            space: b.space,
            spirv_binding: b.spirv_binding.saturating_add(offset),
        })
        .collect()
}

fn merge_bindings(lists: &[&[D3d12ExecShaderBindingSpec]]) -> Vec<D3d12ExecShaderBindingSpec> {
    let mut out = Vec::new();
    for list in lists {
        for &b in *list {
            if !out.iter().any(|e: &D3d12ExecShaderBindingSpec| {
                e.spirv_binding == b.spirv_binding && e.kind == b.kind
            }) {
                out.push(b);
            }
        }
    }
    out
}

fn find_binding(
    bindings: &[D3d12ExecShaderBindingSpec],
    kinds: &[u32],
    register: u32,
) -> D3d12ExecShaderBindingSpec {
    *bindings
        .iter()
        .find(|b| kinds.contains(&b.kind) && b.register == register && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kinds={kinds:?} reg={register} in {bindings:?}"))
}

fn compile_hlsl_stage(
    source_name: &str,
    src: &str,
    entry_point: &str,
    target: &str,
    expected_stage: ShaderStage,
    binding_offset: u32,
) -> (Vec<u32>, Vec<D3d12ExecShaderBindingSpec>) {
    let compiled = compile_hlsl_to_spirv(
        src,
        &HlslCompileOptions {
            source_name,
            entry_point,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("{source_name}: compile_hlsl_to_spirv failed ({target}): {e}"));
    assert_eq!(
        compiled.stage, expected_stage,
        "{source_name}: stage mismatch"
    );
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{source_name}: pre-opt validate_spirv failed: {e}"));
    let (mut opt_words, _stats) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{source_name}: spv_opt failed: {e}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("{source_name}: post-opt validate_spirv failed: {e}"));
    if binding_offset != 0 {
        shift_spirv_bindings(&mut opt_words, binding_offset);
    }
    let exec_bindings = convert_bindings(&compiled.bindings, binding_offset);
    (opt_words, exec_bindings)
}

const fn aligned_pitch(row_bytes: u32) -> u32 {
    let a = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    row_bytes.div_ceil(a) * a
}

fn make_buffer_spec(
    id: u64,
    size_bytes: u64,
    is_upload: bool,
    is_readback: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes,
            is_upload,
            is_readback,
        },
        placed_heap: None,
    }
}

fn make_tex2d_spec(
    id: u64,
    width: u32,
    height: u32,
    mip_levels: u32,
    dxgi_format: u32,
    is_depth: bool,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels,
            dxgi_format,
            is_depth,
            is_rtv,
        },
        placed_heap: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_formats: [u32; 8],
    num_rts: u32,
    dsv_format: u32,
    depth_enable: bool,
    depth_write: bool,
    depth_func: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv,
        bindings,
        vs_inputs,
        input_elements,
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable,
        depth_write,
        depth_func,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: D3d12ExecStencilOpDesc::default(),
        back_stencil: D3d12ExecStencilOpDesc::default(),
        sample_count: 1,
        depth_clamp_enable: false,
        alpha_to_coverage_enable: false,
        blend_enable: [false; 8],
        src_blend: [D3D12_BLEND_ONE; 8],
        dst_blend: [D3D12_BLEND_ZERO; 8],
        blend_op: [D3D12_BLEND_OP_ADD; 8],
        src_blend_alpha: [D3D12_BLEND_ONE; 8],
        dst_blend_alpha: [D3D12_BLEND_ZERO; 8],
        blend_op_alpha: [D3D12_BLEND_OP_ADD; 8],
        write_mask: [D3D12_COLOR_WRITE_ENABLE_ALL; 8],
        num_rts,
        rtv_formats,
        dsv_format,
    }
}

fn barrier_cmd(resource_id: u64, before: u32, after: u32) -> D3d12ExecCommand {
    D3d12ExecCommand::ResourceBarrier {
        resource_id,
        before,
        after,
    }
}

fn tex3d_srv_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    resource_id: u64,
    most_detailed_mip: u32,
    mip_levels: u32,
    dxgi_format: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id,
            most_detailed_mip,
            mip_levels,
            dxgi_format,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE3D,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size: 1,
        },
    }
}

fn tex3d_uav_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    resource_id: u64,
    mip_slice: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageImage {
            resource_id,
            mip_slice,
            first_array_slice: 0,
            array_size: 1,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE3D,
        },
    }
}

fn storage_buf_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    resource_id: u64,
    offset: u64,
    size: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id,
            offset,
            size,
        },
    }
}

fn inline_cbv_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    words: Vec<u32>,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::InlineConstants { words },
    }
}

fn sampler_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    filter: u32,
    address_mode: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter,
            address_u: address_mode,
            address_v: address_mode,
            address_w: address_mode,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: D3D12_COMPARISON_FUNC_NEVER,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 16.0,
        },
    }
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn read_rgba8(bytes: &[u8], pitch: u32, x: u32, y: u32) -> [u8; 4] {
    let off = (y * pitch + x * 4) as usize;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn quantize_unorm8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8
}

fn rgba_f32_to_u8(c: [f32; 4]) -> [u8; 4] {
    [
        quantize_unorm8(c[0]),
        quantize_unorm8(c[1]),
        quantize_unorm8(c[2]),
        quantize_unorm8(c[3]),
    ]
}

fn max_rgba_diff(a: [u8; 4], b: [u8; 4]) -> u8 {
    a[0].abs_diff(b[0])
        .max(a[1].abs_diff(b[1]))
        .max(a[2].abs_diff(b[2]))
        .max(a[3].abs_diff(b[3]))
}

fn cleanup_and_check_leaks(
    exec: &mut D3d12VkExecutor,
    resource_ids: &[u64],
    query_heap_ids: &[u64],
    label: &str,
) {
    for &id in resource_ids {
        exec.destroy_resource(id);
    }
    for &qid in query_heap_ids {
        exec.destroy_query_heap(qid);
    }
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    exec.retire_completed();

    let (standby_before_trim, _) = exec.recycled_slab_stats();
    if standby_before_trim > 0 {
        let tight_snap = MemoryBudgetSnapshot {
            used_bytes: 600 * 1024 * 1024,
            budget_bytes: 512 * 1024 * 1024,
            external_process_bytes: 0,
            timestamp_ns: 0,
        };
        let tight_act = BudgetActuators {
            pressure_level: PressureLevel::Critical,
            smoothed_utilization: 1.17,
            throttle_factor: 1.0,
            transient_aliasing_bias: 1.0,
            idle_pool_retire_aggressiveness: 1.0,
            reported_budget_clamp_ratio: 0.75,
        };
        let _ = exec.trim_pools_under_pressure(&tight_act, &tight_snap);
    }
    let _ = exec.evict_resources(resource_ids);

    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry837 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
    );
    assert_eq!(recycled, (0, 0), "{label}: recycled slab leak");
    assert_eq!(tracked, 0, "{label}: tracked byte leak");
    assert_eq!(ring.active_slab_count, 0, "{label}: active_slab_count leak");
    assert_eq!(
        ring.resident_slab_bytes, 0,
        "{label}: resident_slab_bytes leak"
    );
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: pending_res_destroys leak"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending_slab_retires leak"
    );
}

// ============================================================================
// Test 1: 3D Voxel UAV Rasterizer + Compute Mip-Downsample + Raymarch Soft AO
// ============================================================================

const FULLSCREEN_VS: &str = r#"
struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VSOut VSMain(uint vid : SV_VertexID) {
    float2 p[6] = {
        float2(-1.0, -1.0), float2( 1.0, -1.0), float2( 1.0,  1.0),
        float2(-1.0, -1.0), float2( 1.0,  1.0), float2(-1.0,  1.0),
    };
    float2 u[6] = {
        float2(0.0, 1.0), float2(1.0, 1.0), float2(1.0, 0.0),
        float2(0.0, 1.0), float2(1.0, 0.0), float2(0.0, 0.0),
    };
    VSOut o;
    o.pos = float4(p[vid], 0.0, 1.0);
    o.uv = u[vid];
    return o;
}
"#;

const VOXEL_CLEAR_CS: &str = r#"
RWTexture3D<float4> g_voxel : register(u0);

[numthreads(4, 4, 4)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= 32u || dtid.y >= 32u || dtid.z >= 32u) {
        return;
    }
    g_voxel[dtid] = float4(0.0, 0.0, 0.0, 0.0);
}
"#;

const VOXEL_RASTER_PS: &str = r#"
RWTexture3D<float4> g_voxel : register(u0);

struct PSIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 PSMain(PSIn input) : SV_Target {
    uint vx = (uint)input.pos.x;
    uint vy = (uint)input.pos.y;
    if (vx < 32u && vy < 32u) {
        for (uint vz = 0u; vz < 32u; ++vz) {
            float4 col = float4(0.0, 0.0, 0.0, 0.0);
            if (vy <= 3u) {
                col = float4(0.60, 0.55, 0.50, 1.0);
            }
            if (vx >= 6u && vx <= 13u && vy >= 4u && vy <= 15u && vz >= 10u && vz <= 19u) {
                col = float4(0.90, 0.25, 0.20, 1.0);
            }
            if (vx >= 14u && vx <= 17u && vy >= 4u && vy <= 22u && vz >= 22u && vz <= 25u) {
                col = float4(0.25, 0.85, 0.35, 1.0);
            }
            float dx = ((float)vx + 0.5) - 21.5;
            float dy = ((float)vy + 0.5) - 11.5;
            float dz = ((float)vz + 0.5) - 16.5;
            if ((dx * dx + dy * dy + dz * dz) <= 30.25) {
                col = float4(0.20, 0.55, 0.95, 1.0);
            }
            if (col.a > 0.5) {
                g_voxel[uint3(vx, vy, vz)] = col;
            }
        }
    }
    return float4(0.0, 1.0, 0.0, 1.0);
}
"#;

const VOXEL_MIP_DOWNSAMPLE_CS: &str = r#"
RWTexture3D<float4> g_mip0 : register(u0);
RWTexture3D<float4> g_mip1 : register(u1);
RWStructuredBuffer<uint> g_counts : register(u2);

[numthreads(4, 4, 4)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= 16u || dtid.y >= 16u || dtid.z >= 16u) {
        return;
    }
    uint3 base = dtid * 2u;
    float4 acc = float4(0.0, 0.0, 0.0, 0.0);
    uint local_occ = 0u;
    for (uint dz = 0u; dz < 2u; ++dz) {
        for (uint dy = 0u; dy < 2u; ++dy) {
            for (uint dx = 0u; dx < 2u; ++dx) {
                float4 v = g_mip0[base + uint3(dx, dy, dz)];
                acc += v;
                if (v.a > 0.5) {
                    local_occ += 1u;
                }
            }
        }
    }
    float4 avg = acc * 0.125;
    g_mip1[dtid] = avg;
    if (local_occ > 0u) {
        InterlockedAdd(g_counts[0], local_occ);
        InterlockedAdd(g_counts[1], 1u);
    }
    if (local_occ == 8u) {
        InterlockedAdd(g_counts[2], 1u);
    }
}
"#;

const VOXEL_RAYMARCH_PS: &str = r#"
Texture3D<float4> g_voxel : register(t0);
SamplerState g_samp : register(s0);

struct PSIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 PSMain(PSIn input) : SV_Target {
    uint px = (uint)input.pos.x;
    uint py = (uint)input.pos.y;
    float ndc_x = (((float)px + 0.5) / 64.0) * 2.0 - 1.0;
    float ndc_y = 1.0 - (((float)py + 0.5) / 64.0) * 2.0;

    float3 ro = float3(16.0, 14.0, -4.0);
    float3 rd = normalize(float3(ndc_x * 14.0, ndc_y * 12.0 - 2.0, 22.0));

    float3 sky_bot = float3(0.18, 0.24, 0.34);
    float3 sky_top = float3(0.06, 0.10, 0.20);
    float sky_t = saturate((float)py / 63.0);
    float3 color = lerp(sky_top, sky_bot, sky_t);

    float t = 4.0;
    for (int step = 0; step < 88; ++step) {
        float3 p = ro + rd * t;
        if (p.x >= 0.0 && p.x < 32.0 && p.y >= 0.0 && p.y < 32.0 && p.z >= 0.0 && p.z < 32.0) {
            int3 vi = int3((int)floor(p.x), (int)floor(p.y), (int)floor(p.z));
            float4 v = g_voxel.Load(int4(vi, 0));
            if (v.a > 0.5) {
                float3 uvw = (p + float3(0.0, 1.5, -1.5)) / 32.0;
                float ao_s1 = g_voxel.SampleLevel(g_samp, saturate(uvw), 1.0).a;
                float3 uvw2 = (p + float3(-1.5, 2.0, -1.0)) / 32.0;
                float ao_s2 = g_voxel.SampleLevel(g_samp, saturate(uvw2), 1.0).a;
                float ao = saturate(1.0 - 0.55 * (0.5 * (ao_s1 + ao_s2)));
                float depth_shade = saturate(1.0 - (t - 4.0) / 56.0);
                float light = 0.35 + 0.65 * depth_shade;
                color = saturate(v.rgb * light * ao);
                break;
            }
        }
        t += 0.5;
    }
    return float4(color, 1.0);
}
"#;

fn cpu_voxel_mip0(vx: u32, vy: u32, vz: u32) -> [f32; 4] {
    let mut col = [0.0f32; 4];
    if vy <= 3 {
        col = [0.60, 0.55, 0.50, 1.0];
    }
    if (6..=13).contains(&vx) && (4..=15).contains(&vy) && (10..=19).contains(&vz) {
        col = [0.90, 0.25, 0.20, 1.0];
    }
    if (14..=17).contains(&vx) && (4..=22).contains(&vy) && (22..=25).contains(&vz) {
        col = [0.25, 0.85, 0.35, 1.0];
    }
    let dx = (vx as f32 + 0.5) - 21.5;
    let dy = (vy as f32 + 0.5) - 11.5;
    let dz = (vz as f32 + 0.5) - 16.5;
    if (dx * dx + dy * dy + dz * dz) <= 30.25 {
        col = [0.20, 0.55, 0.95, 1.0];
    }
    // Quantize to R8G8B8A8_UNORM round-trip to match storage image precision.
    let q = rgba_f32_to_u8(col);
    [
        q[0] as f32 / 255.0,
        q[1] as f32 / 255.0,
        q[2] as f32 / 255.0,
        q[3] as f32 / 255.0,
    ]
}

fn cpu_build_voxel_mips() -> (Vec<[f32; 4]>, Vec<[f32; 4]>, [u32; 3]) {
    let mut mip0 = vec![[0.0f32; 4]; 32 * 32 * 32];
    for vz in 0..32u32 {
        for vy in 0..32u32 {
            for vx in 0..32u32 {
                mip0[(vz * 1024 + vy * 32 + vx) as usize] = cpu_voxel_mip0(vx, vy, vz);
            }
        }
    }
    let mut mip1 = vec![[0.0f32; 4]; 16 * 16 * 16];
    let mut counts = [0u32; 3];
    for mz in 0..16u32 {
        for my in 0..16u32 {
            for mx in 0..16u32 {
                let mut acc = [0.0f32; 4];
                let mut local_occ = 0u32;
                for dz in 0..2u32 {
                    for dy in 0..2u32 {
                        for dx in 0..2u32 {
                            let vx = mx * 2 + dx;
                            let vy = my * 2 + dy;
                            let vz = mz * 2 + dz;
                            let v = mip0[(vz * 1024 + vy * 32 + vx) as usize];
                            for c in 0..4 {
                                acc[c] += v[c];
                            }
                            if v[3] > 0.5 {
                                local_occ += 1;
                            }
                        }
                    }
                }
                let q = rgba_f32_to_u8([
                    acc[0] * 0.125,
                    acc[1] * 0.125,
                    acc[2] * 0.125,
                    acc[3] * 0.125,
                ]);
                mip1[(mz * 256 + my * 16 + mx) as usize] = [
                    q[0] as f32 / 255.0,
                    q[1] as f32 / 255.0,
                    q[2] as f32 / 255.0,
                    q[3] as f32 / 255.0,
                ];
                if local_occ > 0 {
                    counts[0] += local_occ;
                    counts[1] += 1;
                }
                if local_occ == 8 {
                    counts[2] += 1;
                }
            }
        }
    }
    (mip0, mip1, counts)
}

fn cpu_sample_mip1_trilinear_alpha(mip1: &[[f32; 4]], uvw: [f32; 3]) -> f32 {
    let u = uvw[0].clamp(0.0, 1.0) * 16.0 - 0.5;
    let v = uvw[1].clamp(0.0, 1.0) * 16.0 - 0.5;
    let w = uvw[2].clamp(0.0, 1.0) * 16.0 - 0.5;
    let x0 = (u.floor() as i32).clamp(0, 15) as u32;
    let y0 = (v.floor() as i32).clamp(0, 15) as u32;
    let z0 = (w.floor() as i32).clamp(0, 15) as u32;
    let x1 = (x0 + 1).min(15);
    let y1 = (y0 + 1).min(15);
    let z1 = (z0 + 1).min(15);
    let fx = (u - u.floor()).clamp(0.0, 1.0);
    let fy = (v - v.floor()).clamp(0.0, 1.0);
    let fz = (w - w.floor()).clamp(0.0, 1.0);

    let at = |x: u32, y: u32, z: u32| mip1[(z * 256 + y * 16 + x) as usize][3];
    let c000 = at(x0, y0, z0);
    let c100 = at(x1, y0, z0);
    let c010 = at(x0, y1, z0);
    let c110 = at(x1, y1, z0);
    let c001 = at(x0, y0, z1);
    let c101 = at(x1, y0, z1);
    let c011 = at(x0, y1, z1);
    let c111 = at(x1, y1, z1);

    let c00 = c000 + (c100 - c000) * fx;
    let c10 = c010 + (c110 - c010) * fx;
    let c01 = c001 + (c101 - c001) * fx;
    let c11 = c011 + (c111 - c011) * fx;
    let c0 = c00 + (c10 - c00) * fy;
    let c1 = c01 + (c11 - c01) * fy;
    c0 + (c1 - c0) * fz
}

fn cpu_raymarch_pixel(mip0: &[[f32; 4]], mip1: &[[f32; 4]], px: u32, py: u32) -> [u8; 4] {
    let ndc_x = ((px as f32 + 0.5) / 64.0) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((py as f32 + 0.5) / 64.0) * 2.0;

    let ro = [16.0f32, 14.0, -4.0];
    let raw = [ndc_x * 14.0, ndc_y * 12.0 - 2.0, 22.0];
    let len = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
    let rd = [raw[0] / len, raw[1] / len, raw[2] / len];

    let sky_bot = [0.18f32, 0.24, 0.34];
    let sky_top = [0.06f32, 0.10, 0.20];
    let sky_t = (py as f32 / 63.0).clamp(0.0, 1.0);
    let mut color = [
        sky_top[0] + (sky_bot[0] - sky_top[0]) * sky_t,
        sky_top[1] + (sky_bot[1] - sky_top[1]) * sky_t,
        sky_top[2] + (sky_bot[2] - sky_top[2]) * sky_t,
    ];

    let mut t = 4.0f32;
    for _ in 0..88 {
        let p = [ro[0] + rd[0] * t, ro[1] + rd[1] * t, ro[2] + rd[2] * t];
        if (0.0..32.0).contains(&p[0]) && (0.0..32.0).contains(&p[1]) && (0.0..32.0).contains(&p[2])
        {
            let vx = p[0].floor() as u32;
            let vy = p[1].floor() as u32;
            let vz = p[2].floor() as u32;
            let v = mip0[(vz * 1024 + vy * 32 + vx) as usize];
            if v[3] > 0.5 {
                let uvw1 = [p[0] / 32.0, (p[1] + 1.5) / 32.0, (p[2] - 1.5) / 32.0];
                let ao_s1 = cpu_sample_mip1_trilinear_alpha(mip1, uvw1);
                let uvw2 = [
                    (p[0] - 1.5) / 32.0,
                    (p[1] + 2.0) / 32.0,
                    (p[2] - 1.0) / 32.0,
                ];
                let ao_s2 = cpu_sample_mip1_trilinear_alpha(mip1, uvw2);
                let ao = (1.0 - 0.55 * (0.5 * (ao_s1 + ao_s2))).clamp(0.0, 1.0);
                let depth_shade = (1.0 - (t - 4.0) / 56.0).clamp(0.0, 1.0);
                let light = 0.35 + 0.65 * depth_shade;
                color = [
                    (v[0] * light * ao).clamp(0.0, 1.0),
                    (v[1] * light * ao).clamp(0.0, 1.0),
                    (v[2] * light * ao).clamp(0.0, 1.0),
                ];
                break;
            }
        }
        t += 0.5;
    }
    rgba_f32_to_u8([color[0], color[1], color[2], 1.0])
}

#[test]
fn entry837_3d_voxel_uav_raster_mip_downsample_and_raymarch_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("voxel3d_raymarch") else {
        return;
    };

    let (fs_vs, fs_vs_b) = compile_hlsl_stage(
        "e837_fs_vs",
        FULLSCREEN_VS,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (clear_cs, clear_cs_b) = compile_hlsl_stage(
        "e837_voxel_clear_cs",
        VOXEL_CLEAR_CS,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (raster_ps, raster_ps_b) = compile_hlsl_stage(
        "e837_voxel_raster_ps",
        VOXEL_RASTER_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (mip_cs, mip_cs_b) = compile_hlsl_stage(
        "e837_voxel_mip_cs",
        VOXEL_MIP_DOWNSAMPLE_CS,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (ray_ps, ray_ps_b) = compile_hlsl_stage(
        "e837_voxel_raymarch_ps",
        VOXEL_RAYMARCH_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const TEX_VOXEL_3D: u64 = 837_1001;
    const TEX_VOXEL_DUMMY_RT: u64 = 837_1002;
    const TEX_RAYMARCH_RT: u64 = 837_1003;
    const BUF_COUNTS_DEV: u64 = 837_1004;
    const BUF_COUNTS_RB: u64 = 837_1005;
    const BUF_RT_RB: u64 = 837_1006;

    const PSO_CLEAR: u64 = 837_1101;
    const PSO_VOXEL_RASTER: u64 = 837_1102;
    const PSO_MIP_DOWN: u64 = 837_1103;
    const PSO_RAYMARCH: u64 = 837_1104;

    let rt_pitch = aligned_pitch(IMG_W * 4);
    let rt_rb_bytes = u64::from(rt_pitch * IMG_H);

    let resources = vec![
        D3d12ExecResourceSpec {
            id: TEX_VOXEL_3D,
            kind: D3d12ExecResourceKind::Texture {
                dimension: 4,
                width: 32,
                height: 32,
                depth_or_array_size: 32,
                mip_levels: 2,
                sample_count: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        make_tex2d_spec(
            TEX_VOXEL_DUMMY_RT,
            32,
            32,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            TEX_RAYMARCH_RT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(BUF_COUNTS_DEV, 64, false, false),
        make_buffer_spec(BUF_COUNTS_RB, 64, false, true),
        make_buffer_spec(BUF_RT_RB, rt_rb_bytes, false, true),
    ];

    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;

    let gfx_psos = vec![
        make_gfx_pso(
            PSO_VOXEL_RASTER,
            fs_vs.clone(),
            Some(raster_ps),
            merge_bindings(&[&fs_vs_b, &raster_ps_b]),
            Vec::new(),
            Vec::new(),
            rtv_formats,
            1,
            0,
            false,
            false,
            D3D12_COMPARISON_FUNC_ALWAYS,
        ),
        make_gfx_pso(
            PSO_RAYMARCH,
            fs_vs,
            Some(ray_ps),
            merge_bindings(&[&fs_vs_b, &ray_ps_b]),
            Vec::new(),
            Vec::new(),
            rtv_formats,
            1,
            0,
            false,
            false,
            D3D12_COMPARISON_FUNC_ALWAYS,
        ),
    ];

    let cmp_psos = vec![
        D3d12ExecComputePsoSpec {
            id: PSO_CLEAR,
            cs_spirv: clear_cs,
            bindings: clear_cs_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_MIP_DOWN,
            cs_spirv: mip_cs,
            bindings: mip_cs_b.clone(),
        },
    ];

    let clear_u0 = find_binding(&clear_cs_b, &[10], 0);
    let raster_u0 = find_binding(&raster_ps_b, &[10], 0);
    let mip_u0 = find_binding(&mip_cs_b, &[10], 0);
    let mip_u1 = find_binding(&mip_cs_b, &[10], 1);
    let mip_u2 = find_binding(&mip_cs_b, &[4], 2);
    let ray_t0 = find_binding(&ray_ps_b, &[1], 0);
    let ray_s0 = find_binding(&ray_ps_b, &[3], 0);

    let cmds = vec![
        // Zero atomic counter buffer before downsample.
        D3d12ExecCommand::FillBuffer {
            dst_id: BUF_COUNTS_DEV,
            dst_offset: 0,
            num_bytes: 64,
            pattern: vec![0, 0, 0, 0],
        },
        barrier_cmd(
            BUF_COUNTS_DEV,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Pass 1: Clear 32x32x32 voxel mip 0 via compute UAV.
        barrier_cmd(
            TEX_VOXEL_3D,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CLEAR,
            bindings: vec![tex3d_uav_slot(
                clear_u0,
                SHADER_STAGE_COMPUTE_BIT,
                TEX_VOXEL_3D,
                0,
            )],
            x: 8,
            y: 8,
            z: 8,
        },
        barrier_cmd(
            TEX_VOXEL_3D,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Pass 2: Rasterize 32x32 pass writing 3D scene primitives into RWTexture3D mip 0.
        barrier_cmd(
            TEX_VOXEL_DUMMY_RT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_VOXEL_DUMMY_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_VOXEL_DUMMY_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 32.0, 32.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 32, 32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_VOXEL_RASTER,
            bindings: vec![tex3d_uav_slot(
                raster_u0,
                SHADER_STAGE_FRAGMENT_BIT,
                TEX_VOXEL_3D,
                0,
            )],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_VOXEL_3D,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Pass 3: Compute 3D mip-downsample (32^3 -> 16^3) + occupancy counters.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_MIP_DOWN,
            bindings: vec![
                tex3d_uav_slot(mip_u0, SHADER_STAGE_COMPUTE_BIT, TEX_VOXEL_3D, 0),
                tex3d_uav_slot(mip_u1, SHADER_STAGE_COMPUTE_BIT, TEX_VOXEL_3D, 1),
                storage_buf_slot(mip_u2, SHADER_STAGE_COMPUTE_BIT, BUF_COUNTS_DEV, 0, 64),
            ],
            x: 4,
            y: 4,
            z: 4,
        },
        barrier_cmd(
            BUF_COUNTS_DEV,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_COUNTS_RB,
            dst_offset: 0,
            src_id: BUF_COUNTS_DEV,
            src_offset: 0,
            num_bytes: 16,
        },
        // Pass 4: Raymarch 3D voxel volume + soft mip-1 voxel AO into 64x64 framebuffer.
        barrier_cmd(
            TEX_VOXEL_3D,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_RAYMARCH_RT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_RAYMARCH_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_RAYMARCH_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_RAYMARCH,
            bindings: vec![
                tex3d_srv_slot(
                    ray_t0,
                    SHADER_STAGE_FRAGMENT_BIT,
                    TEX_VOXEL_3D,
                    0,
                    2,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                ),
                sampler_slot(
                    ray_s0,
                    SHADER_STAGE_FRAGMENT_BIT,
                    D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                    D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                ),
            ],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_RAYMARCH_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RT_RB,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: TEX_RAYMARCH_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let out = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[],
            &[(BUF_COUNTS_RB, 16), (BUF_RT_RB, rt_rb_bytes as usize)],
            &gfx_psos,
            &cmp_psos,
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("entry837 test1 voxel3d batch failed");

    let (cpu_mip0, cpu_mip1, cpu_counts) = cpu_build_voxel_mips();

    let rb_counts = find_rb(&out.readback_buffers, BUF_COUNTS_RB);
    let gpu_mip0_occ = u32::from_le_bytes(rb_counts[0..4].try_into().unwrap());
    let gpu_mip1_occ = u32::from_le_bytes(rb_counts[4..8].try_into().unwrap());
    let gpu_mip1_full = u32::from_le_bytes(rb_counts[8..12].try_into().unwrap());
    assert_eq!(
        [gpu_mip0_occ, gpu_mip1_occ, gpu_mip1_full],
        cpu_counts,
        "3D voxel occupancy/mip counts mismatch: gpu=[{gpu_mip0_occ}, {gpu_mip1_occ}, {gpu_mip1_full}] cpu={cpu_counts:?}"
    );
    assert!(gpu_mip0_occ > 4000 && gpu_mip1_occ > 500 && gpu_mip1_full > 400);

    let rb_rt = find_rb(&out.readback_buffers, BUF_RT_RB);
    let mut max_lsb = 0u8;
    let mut mismatches = 0usize;
    let mut hit_pixels = 0usize;
    let mut sky_pixels = 0usize;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let gpu_px = read_rgba8(rb_rt, rt_pitch, x, y);
            let cpu_px = cpu_raymarch_pixel(&cpu_mip0, &cpu_mip1, x, y);
            let diff = max_rgba_diff(gpu_px, cpu_px);
            max_lsb = max_lsb.max(diff);
            // Allow <= 3 LSB for hardware 8-bit trilinear interpolation differences on mip 1 AO.
            if diff > 3 {
                mismatches += 1;
                if mismatches <= 8 {
                    eprintln!(
                        "  [voxel3d mismatch] ({x},{y}) gpu={gpu_px:?} cpu={cpu_px:?} diff={diff}"
                    );
                }
            }
            if cpu_px[0] > 70 || cpu_px[1] > 80 || cpu_px[2] > 100 {
                hit_pixels += 1;
            } else {
                sky_pixels += 1;
            }
        }
    }
    assert_eq!(
        mismatches, 0,
        "voxel3d raymarch pixel mismatches={mismatches} max_lsb={max_lsb}"
    );
    assert!(
        hit_pixels > 1500 && sky_pixels > 500,
        "expected non-trivial voxel hits and sky: hit={hit_pixels} sky={sky_pixels}"
    );

    eprintln!(
        "[entry837 PASS] voxel3d_raymarch on `{}`: mip0_occ={} mip1_occ={} mip1_full={} hit_px={} sky_px={} pixels=4096/4096 max_lsb={}",
        caps.device_name, gpu_mip0_occ, gpu_mip1_occ, gpu_mip1_full, hit_pixels, sky_pixels, max_lsb
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            TEX_VOXEL_3D,
            TEX_VOXEL_DUMMY_RT,
            TEX_RAYMARCH_RT,
            BUF_COUNTS_DEV,
            BUF_COUNTS_RB,
            BUF_RT_RB,
        ],
        &[],
        "voxel3d_raymarch",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Reusable Bundle Replay Across 4 Viewports + Root Constants + BaseVertex
// ============================================================================

const BUNDLE_MESH_VS: &str = r#"
cbuffer RootParams : register(b0) {
    float4 g_tint;
    float4 g_xform; // xy = scale, zw = offset
};

struct VSIn {
    float2 pos : POSITION;
    float4 col : COLOR;
};

struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR;
};

VSOut VSMain(VSIn input) {
    VSOut o;
    float2 p = input.pos * g_xform.xy + g_xform.zw;
    o.pos = float4(p, 0.0, 1.0);
    o.col = float4(saturate(input.col.rgb * g_tint.rgb + g_tint.a * 0.10), 1.0);
    return o;
}
"#;

const BUNDLE_MESH_PS: &str = r#"
struct PSIn {
    float4 pos : SV_Position;
    float4 col : COLOR;
};

float4 PSMain(PSIn input) : SV_Target {
    return input.col;
}
"#;

#[derive(Clone, Copy)]
struct PackedQuadMesh {
    // Axis-aligned NDC rect [x0, x1] x [y0, y1] (in NDC space where +y is up)
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    color: [f32; 4],
}

#[derive(Clone, Copy)]
struct QuadrantSpec {
    vp: [f32; 6],
    scissor: [i32; 4],
    tint: [f32; 4],
    xform: [f32; 4],
}

fn f32_slice_to_u32_words(vals: &[f32]) -> Vec<u32> {
    vals.iter().map(|v| v.to_bits()).collect()
}

fn cpu_quadrant_oracle(
    px: u32,
    py: u32,
    clear_rgba: [f32; 4],
    meshes: &[PackedQuadMesh],
    quadrants: &[QuadrantSpec; 4],
) -> [u8; 4] {
    let mut color = clear_rgba;
    let fx = px as f32 + 0.5;
    let fy = py as f32 + 0.5;

    for q in quadrants {
        let sx0 = q.scissor[0] as f32;
        let sy0 = q.scissor[1] as f32;
        let sx1 = q.scissor[2] as f32;
        let sy1 = q.scissor[3] as f32;
        if fx < sx0 || fx >= sx1 || fy < sy0 || fy >= sy1 {
            continue;
        }
        let vx = q.vp[0];
        let vy = q.vp[1];
        let vw = q.vp[2];
        let vh = q.vp[3];
        // Convert pixel center (fx, fy) back to viewport NDC (D3D12 +Y up).
        let ndc_x = ((fx - vx) / vw) * 2.0 - 1.0;
        let ndc_y = 1.0 - ((fy - vy) / vh) * 2.0;

        for m in meshes {
            let a_x = m.x0 * q.xform[0] + q.xform[2];
            let b_x = m.x1 * q.xform[0] + q.xform[2];
            let a_y = m.y0 * q.xform[1] + q.xform[3];
            let b_y = m.y1 * q.xform[1] + q.xform[3];
            let min_x = a_x.min(b_x);
            let max_x = a_x.max(b_x);
            let min_y = a_y.min(b_y);
            let max_y = a_y.max(b_y);
            if ndc_x >= min_x && ndc_x <= max_x && ndc_y >= min_y && ndc_y <= max_y {
                color = [
                    (m.color[0] * q.tint[0] + q.tint[3] * 0.10).clamp(0.0, 1.0),
                    (m.color[1] * q.tint[1] + q.tint[3] * 0.10).clamp(0.0, 1.0),
                    (m.color[2] * q.tint[2] + q.tint[3] * 0.10).clamp(0.0, 1.0),
                    1.0,
                ];
            }
        }
    }
    rgba_f32_to_u8(color)
}

#[test]
fn entry837_bundle_replay_4_viewports_root_constants_and_base_vertex_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("bundle_4vp_basevertex") else {
        return;
    };

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e837_bundle_vs",
        BUNDLE_MESH_VS,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e837_bundle_ps",
        BUNDLE_MESH_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const TEX_RT: u64 = 837_2001;
    const BUF_VB: u64 = 837_2002;
    const BUF_IB: u64 = 837_2003;
    const BUF_RB: u64 = 837_2004;
    const PSO_MESH: u64 = 837_2101;

    // 3 distinct axis-aligned meshes packed sequentially into a single VB + single IB.
    // All coordinates chosen so transformed edges fall cleanly between 28x28 pixel centers.
    let meshes = [
        // Mesh 0: backdrop plate (base_vertex = 0, start_index = 0)
        PackedQuadMesh {
            x0: -0.85,
            y0: -0.85,
            x1: 0.85,
            y1: 0.85,
            color: [0.35, 0.38, 0.42, 1.0],
        },
        // Mesh 1: upper-left feature block (base_vertex = 4, start_index = 6)
        PackedQuadMesh {
            x0: -0.65,
            y0: -0.10,
            x1: 0.15,
            y1: 0.65,
            color: [0.95, 0.72, 0.25, 1.0],
        },
        // Mesh 2: lower-right feature block (base_vertex = 8, start_index = 12)
        PackedQuadMesh {
            x0: -0.05,
            y0: -0.65,
            x1: 0.70,
            y1: 0.15,
            color: [0.25, 0.88, 0.80, 1.0],
        },
    ];

    // Pack 12 vertices (4 per mesh), each 24 bytes: float2 pos + float4 col.
    let mut vb_bytes = Vec::<u8>::with_capacity(12 * 24);
    for m in &meshes {
        let corners = [[m.x0, m.y0], [m.x1, m.y0], [m.x1, m.y1], [m.x0, m.y1]];
        for c in corners {
            vb_bytes.extend_from_slice(&c[0].to_le_bytes());
            vb_bytes.extend_from_slice(&c[1].to_le_bytes());
            for ch in m.color {
                vb_bytes.extend_from_slice(&ch.to_le_bytes());
            }
        }
    }

    // Pack 18 u16 indices (6 per mesh), ALL using local indices 0..4 so non-zero
    // base_vertex_location (vertex_offset = 0, 4, 8) and start_index_location (0, 6, 12)
    // must be honored by the hardware.
    let indices: [u16; 18] = [
        0, 1, 2, 0, 2, 3, // Mesh 0 at start_index=0, base_vertex=0
        0, 1, 2, 0, 2, 3, // Mesh 1 at start_index=6, base_vertex=4
        0, 1, 2, 0, 2, 3, // Mesh 2 at start_index=12, base_vertex=8
    ];
    let mut ib_bytes = Vec::<u8>::with_capacity(indices.len() * 2);
    for idx in indices {
        ib_bytes.extend_from_slice(&idx.to_le_bytes());
    }

    let rt_pitch = aligned_pitch(IMG_W * 4);
    let rb_bytes = u64::from(rt_pitch * IMG_H);

    let resources = vec![
        make_tex2d_spec(
            TEX_RT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(BUF_VB, vb_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_IB, ib_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_RB, rb_bytes, false, true),
    ];

    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;

    let vs_inputs = vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)];
    let input_elements = vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "COLOR".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 8,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];

    let gfx_psos = vec![make_gfx_pso(
        PSO_MESH,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        vs_inputs,
        input_elements,
        rtv_formats,
        1,
        0,
        false,
        false,
        D3D12_COMPARISON_FUNC_ALWAYS,
    )];

    let cb0 = find_binding(&vs_b, &[0], 0);
    let clear_rgba = [0.06f32, 0.08, 0.14, 1.0];

    let quadrants = [
        // Top-Left: identity scale, warm tint
        QuadrantSpec {
            vp: [2.0, 2.0, 28.0, 28.0, 0.0, 1.0],
            scissor: [2, 2, 30, 30],
            tint: [1.0, 0.80, 0.60, 0.5],
            xform: [1.0, 1.0, 0.0, 0.0],
        },
        // Top-Right: X-flipped, cool cyan tint
        QuadrantSpec {
            vp: [34.0, 2.0, 28.0, 28.0, 0.0, 1.0],
            scissor: [34, 2, 62, 30],
            tint: [0.55, 0.95, 1.0, 0.8],
            xform: [-1.0, 1.0, 0.0, 0.0],
        },
        // Bottom-Left: Y-flipped, emerald tint
        QuadrantSpec {
            vp: [2.0, 34.0, 28.0, 28.0, 0.0, 1.0],
            scissor: [2, 34, 30, 62],
            tint: [0.65, 1.0, 0.55, 0.3],
            xform: [1.0, -1.0, 0.0, 0.0],
        },
        // Bottom-Right: X+Y flipped & scaled 0.85, magenta tint
        QuadrantSpec {
            vp: [34.0, 34.0, 28.0, 28.0, 0.0, 1.0],
            scissor: [34, 34, 62, 62],
            tint: [1.0, 0.50, 0.95, 1.0],
            xform: [-0.85, -0.85, 0.0, 0.0],
        },
    ];

    // Record a single reusable bundle template drawing all 3 packed meshes with non-zero
    // start_index_location and base_vertex_location.
    let bundle_template = vec![
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_VB, 0, 24)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((BUF_IB, 0, DXGI_FORMAT_R16_UINT))),
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_MESH,
            bindings: Vec::new(),
            index_count: 6,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_MESH,
            bindings: Vec::new(),
            index_count: 6,
            instance_count: 1,
            first_index: 6,
            vertex_offset: 4,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_MESH,
            bindings: Vec::new(),
            index_count: 6,
            instance_count: 1,
            first_index: 12,
            vertex_offset: 8,
            first_instance: 0,
        },
    ];

    let mut cmds = vec![
        barrier_cmd(
            TEX_RT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_rgba,
            rects: Vec::new(),
        },
    ];

    // Replay the reusable bundle across all 4 viewports/scissors with distinct root constants.
    for q in &quadrants {
        let mut root_words = f32_slice_to_u32_words(&q.tint);
        root_words.extend_from_slice(&f32_slice_to_u32_words(&q.xform));
        let root_slot = inline_cbv_slot(cb0, SHADER_STAGE_VERTEX_BIT, root_words);
        let mut replay = bundle_template.clone();
        for c in &mut replay {
            if let D3d12ExecCommand::DrawIndexedInstanced { bindings, .. } = c {
                bindings.push(root_slot.clone());
            }
        }
        cmds.push(D3d12ExecCommand::SetViewports(vec![q.vp]));
        cmds.push(D3d12ExecCommand::SetScissors(vec![q.scissor]));
        cmds.push(D3d12ExecCommand::ExecuteBundle(replay));
    }

    cmds.push(barrier_cmd(
        TEX_RT,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: BUF_RB,
        dst_offset: 0,
        row_pitch: rt_pitch,
        width: IMG_W,
        height: IMG_H,
        src_tex_id: TEX_RT,
        src_mip: 0,
        src_array_slice: 0,
    });

    let uploads: [(u64, &[u8]); 2] = [(BUF_VB, vb_bytes.as_slice()), (BUF_IB, ib_bytes.as_slice())];

    let out = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &uploads,
            &[(BUF_RB, rb_bytes as usize)],
            &gfx_psos,
            &[],
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("entry837 test2 bundle replay batch failed");

    assert_eq!(
        out.draw_calls, 12,
        "expected 3 indexed draws x 4 bundle replays = 12"
    );

    let rb = find_rb(&out.readback_buffers, BUF_RB);
    let clear_u8 = rgba_f32_to_u8(clear_rgba);
    let mut max_lsb = 0u8;
    let mut mismatches = 0usize;
    let mut margin_pixels = 0usize;
    let mut drawn_pixels = 0usize;

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let gpu_px = read_rgba8(rb, rt_pitch, x, y);
            let cpu_px = cpu_quadrant_oracle(x, y, clear_rgba, &meshes, &quadrants);
            let diff = max_rgba_diff(gpu_px, cpu_px);
            max_lsb = max_lsb.max(diff);
            if diff > 1 {
                mismatches += 1;
                if mismatches <= 8 {
                    eprintln!(
                        "  [bundle4vp mismatch] ({x},{y}) gpu={gpu_px:?} cpu={cpu_px:?} diff={diff}"
                    );
                }
            }
            let in_any_scissor = quadrants.iter().any(|q| {
                (x as i32) >= q.scissor[0]
                    && (x as i32) < q.scissor[2]
                    && (y as i32) >= q.scissor[1]
                    && (y as i32) < q.scissor[3]
            });
            if !in_any_scissor {
                assert_eq!(
                    gpu_px, clear_u8,
                    "scissor/viewport bleed detected at margin pixel ({x},{y}): got {gpu_px:?} expected {clear_u8:?}"
                );
                margin_pixels += 1;
            } else if gpu_px != clear_u8 {
                drawn_pixels += 1;
            }
        }
    }
    assert_eq!(
        mismatches, 0,
        "bundle_4vp_basevertex pixel mismatches={mismatches} max_lsb={max_lsb}"
    );

    // Confirm all 4 quadrants produced distinct rendered content.
    let mut quad_hashes = [0u64; 4];
    for (qi, q) in quadrants.iter().enumerate() {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for y in (q.scissor[1] as u32)..(q.scissor[3] as u32) {
            for x in (q.scissor[0] as u32)..(q.scissor[2] as u32) {
                for b in read_rgba8(rb, rt_pitch, x, y) {
                    h ^= u64::from(b);
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
        }
        quad_hashes[qi] = h;
    }
    for i in 0..4 {
        for j in (i + 1)..4 {
            assert_ne!(
                quad_hashes[i], quad_hashes[j],
                "quadrants {i} and {j} unexpectedly identical"
            );
        }
    }

    eprintln!(
        "[entry837 PASS] bundle_4vp_basevertex on `{}`: draws={} margin_px={} drawn_px={} pixels=4096/4096 max_lsb={}",
        caps.device_name, out.draw_calls, margin_pixels, drawn_pixels, max_lsb
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[TEX_RT, BUF_VB, BUF_IB, BUF_RB],
        &[],
        "bundle_4vp_basevertex",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Occlusion Queries + Hardware SetPredication + GPU Timestamps
// ============================================================================

const RECT_DEPTH_VS: &str = r#"
cbuffer RectParams : register(b0) {
    float4 g_rect;  // xy = min NDC, zw = max NDC
    float4 g_color; // rgb = color, a = depth z
};

struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR;
};

VSOut VSMain(uint vid : SV_VertexID) {
    float2 u[6] = {
        float2(0.0, 0.0), float2(1.0, 0.0), float2(1.0, 1.0),
        float2(0.0, 0.0), float2(1.0, 1.0), float2(0.0, 1.0),
    };
    float2 t = u[vid];
    float2 p = lerp(g_rect.xy, g_rect.zw, t);
    VSOut o;
    o.pos = float4(p, g_color.a, 1.0);
    o.col = float4(g_color.rgb, 1.0);
    return o;
}
"#;

const RECT_DEPTH_PS: &str = r#"
struct PSIn {
    float4 pos : SV_Position;
    float4 col : COLOR;
};

float4 PSMain(PSIn input) : SV_Target {
    return input.col;
}
"#;

fn pixel_rect_to_ndc(x0: u32, y0: u32, x1: u32, y1: u32) -> [f32; 4] {
    let nx0 = (x0 as f32 / IMG_W as f32) * 2.0 - 1.0;
    let nx1 = (x1 as f32 / IMG_W as f32) * 2.0 - 1.0;
    let ny_top = 1.0 - (y0 as f32 / IMG_H as f32) * 2.0;
    let ny_bot = 1.0 - (y1 as f32 / IMG_H as f32) * 2.0;
    [nx0, ny_bot, nx1, ny_top]
}

fn rect_constants(
    cb0: D3d12ExecShaderBindingSpec,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    rgb: [f32; 3],
    depth_z: f32,
) -> D3d12ExecBoundSlot {
    let ndc = pixel_rect_to_ndc(x0, y0, x1, y1);
    let mut words = f32_slice_to_u32_words(&ndc);
    words.extend_from_slice(&f32_slice_to_u32_words(&[rgb[0], rgb[1], rgb[2], depth_z]));
    inline_cbv_slot(cb0, SHADER_STAGE_VERTEX_BIT, words)
}

#[test]
fn entry837_occlusion_query_set_predication_and_gpu_timestamps_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("occlusion_predication_ts") else {
        return;
    };

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e837_rect_vs",
        RECT_DEPTH_VS,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e837_rect_ps",
        RECT_DEPTH_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const TEX_RT: u64 = 837_3001;
    const TEX_DS: u64 = 837_3002;
    const BUF_OCC_PRED: u64 = 837_3003;
    const BUF_OCC_RB: u64 = 837_3004;
    const BUF_TS_RB: u64 = 837_3005;
    const BUF_RT_RB: u64 = 837_3006;

    const QH_OCC: u64 = 837_3501;
    const QH_TS: u64 = 837_3502;

    const PSO_WALL: u64 = 837_3101;
    const PSO_OCC_PROXY: u64 = 837_3102;
    const PSO_MARKER: u64 = 837_3103;

    exec.create_query_heap(QH_OCC, D3D12_QUERY_HEAP_TYPE_OCCLUSION, 2)
        .expect("create occlusion query heap");
    exec.create_query_heap(QH_TS, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2)
        .expect("create timestamp query heap");

    let rt_pitch = aligned_pitch(IMG_W * 4);
    let rt_rb_bytes = u64::from(rt_pitch * IMG_H);

    let resources = vec![
        make_tex2d_spec(
            TEX_RT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(TEX_DS, IMG_W, IMG_H, 1, DXGI_FORMAT_D32_FLOAT, true, false),
        make_buffer_spec(BUF_OCC_PRED, 256, false, false),
        make_buffer_spec(BUF_OCC_RB, 256, false, true),
        make_buffer_spec(BUF_TS_RB, 256, false, true),
        make_buffer_spec(BUF_RT_RB, rt_rb_bytes, false, true),
    ];

    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let merged_b = merge_bindings(&[&vs_b, &ps_b]);

    let mut pso_occ_proxy = make_gfx_pso(
        PSO_OCC_PROXY,
        vs_spv.clone(),
        Some(ps_spv.clone()),
        merged_b.clone(),
        Vec::new(),
        Vec::new(),
        rtv_formats,
        1,
        DXGI_FORMAT_D32_FLOAT,
        true,
        false,
        D3D12_COMPARISON_FUNC_LESS,
    );
    // Depth-test-only proxy: disable color writes so the occluder wall stays intact.
    pso_occ_proxy.write_mask[0] = 0;

    let gfx_psos = vec![
        make_gfx_pso(
            PSO_WALL,
            vs_spv.clone(),
            Some(ps_spv.clone()),
            merged_b.clone(),
            Vec::new(),
            Vec::new(),
            rtv_formats,
            1,
            DXGI_FORMAT_D32_FLOAT,
            true,
            true,
            D3D12_COMPARISON_FUNC_LESS,
        ),
        pso_occ_proxy,
        make_gfx_pso(
            PSO_MARKER,
            vs_spv,
            Some(ps_spv),
            merged_b,
            Vec::new(),
            Vec::new(),
            rtv_formats,
            1,
            DXGI_FORMAT_D32_FLOAT,
            false,
            false,
            D3D12_COMPARISON_FUNC_ALWAYS,
        ),
    ];

    let cb0 = find_binding(&vs_b, &[0], 0);
    let clear_rgba = [0.05f32, 0.06, 0.16, 1.0];
    let wall_rgb = [0.45f32, 0.48, 0.52];
    let vis_marker_rgb = [0.15f32, 0.90, 0.30];
    let occ_marker_rgb = [0.95f32, 0.15, 0.15];

    let mut cmds = vec![
        // Start GPU timestamp.
        D3d12ExecCommand::EndQuery {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 0,
        },
        barrier_cmd(
            TEX_RT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_RT, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(TEX_DS, 0)),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_rgba,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: TEX_DS,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        // Step 1: Render depth occluder wall covering [4..60) x [4..32) at z = 0.50.
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_WALL,
            bindings: vec![rect_constants(cb0, 4, 4, 60, 32, wall_rgb, 0.50)],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Step 2: Occlusion query 0 on visible proxy quad [8..24) x [8..24) at z = 0.25 (in front of wall).
        D3d12ExecCommand::BeginQuery {
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_OCC_PROXY,
            bindings: vec![rect_constants(cb0, 8, 8, 24, 24, [1.0, 1.0, 0.0], 0.25)],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 0,
        },
        // Step 3: Occlusion query 1 on occluded proxy quad [40..56) x [8..24) at z = 0.75 (behind wall).
        D3d12ExecCommand::BeginQuery {
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 1,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_OCC_PROXY,
            bindings: vec![rect_constants(cb0, 40, 8, 56, 24, [1.0, 0.0, 1.0], 0.75)],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 1,
        },
        // Step 4: Resolve both occlusion queries into device-local predication buffer.
        D3d12ExecCommand::ResolveQueryData {
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            start_index: 0,
            num_queries: 2,
            dst_res_id: BUF_OCC_PRED,
            aligned_dst_offset: 0,
        },
        barrier_cmd(
            BUF_OCC_PRED,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PREDICATION,
        ),
    ];

    // Step 5: Hardware SetPredication driven directly by resolved occlusion results.
    if caps.conditional_rendering {
        cmds.extend_from_slice(&[
            // Query 0 (offset 0, count = 256 != 0) -> draw EXECUTES (green marker).
            D3d12ExecCommand::SetPredication {
                buffer_res_id: BUF_OCC_PRED,
                offset: 0,
                op: D3D12_PREDICATION_OP_EQUAL_ZERO,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_MARKER,
                bindings: vec![rect_constants(cb0, 8, 36, 24, 56, vis_marker_rgb, 0.20)],
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            // Query 1 (offset 8, count = 0 == 0) -> draw SKIPPED (red marker must NOT appear).
            D3d12ExecCommand::SetPredication {
                buffer_res_id: BUF_OCC_PRED,
                offset: 8,
                op: D3D12_PREDICATION_OP_EQUAL_ZERO,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_MARKER,
                bindings: vec![rect_constants(cb0, 40, 36, 56, 56, occ_marker_rgb, 0.20)],
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            // Disable predication.
            D3d12ExecCommand::SetPredication {
                buffer_res_id: 0,
                offset: 0,
                op: D3D12_PREDICATION_OP_EQUAL_ZERO,
            },
        ]);
    } else {
        // Fallback when adapter does not expose VK_EXT_conditional_rendering: draw only visible marker.
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_MARKER,
            bindings: vec![rect_constants(cb0, 8, 36, 24, 56, vis_marker_rgb, 0.20)],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
    }

    cmds.extend_from_slice(&[
        // End GPU timestamp + resolve timestamps.
        D3d12ExecCommand::EndQuery {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 1,
        },
        D3d12ExecCommand::ResolveQueryData {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            start_index: 0,
            num_queries: 2,
            dst_res_id: BUF_TS_RB,
            aligned_dst_offset: 0,
        },
        // Copy occlusion counts and final framebuffer to readback buffers.
        barrier_cmd(
            BUF_OCC_PRED,
            D3D12_RESOURCE_STATE_PREDICATION,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_OCC_RB,
            dst_offset: 0,
            src_id: BUF_OCC_PRED,
            src_offset: 0,
            num_bytes: 16,
        },
        barrier_cmd(
            TEX_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RT_RB,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: TEX_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let out = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[],
            &[
                (BUF_OCC_RB, 16),
                (BUF_TS_RB, 16),
                (BUF_RT_RB, rt_rb_bytes as usize),
            ],
            &gfx_psos,
            &[],
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("entry837 test3 occlusion+predication+timestamps batch failed");

    // 1. Verify exact resolved occlusion query sample counts.
    let rb_occ = find_rb(&out.readback_buffers, BUF_OCC_RB);
    let occ_visible = u64::from_le_bytes(rb_occ[0..8].try_into().unwrap());
    let occ_occluded = u64::from_le_bytes(rb_occ[8..16].try_into().unwrap());
    assert_eq!(
        occ_visible, 256,
        "expected visible 16x16 proxy quad to pass 256 samples, got {occ_visible}"
    );
    assert_eq!(
        occ_occluded, 0,
        "expected occluded 16x16 proxy quad behind wall to pass 0 samples, got {occ_occluded}"
    );

    // 2. Verify monotonic GPU timestamp pair (handles both GPU-direct 64-bit copy and CPU-resolved fallback).
    let (t0, t1) = if let Some(rq) = out
        .resolved_queries
        .iter()
        .find(|q| q.dst_res_id == BUF_TS_RB && q.timestamps.len() >= 2)
    {
        (rq.timestamps[0], rq.timestamps[1])
    } else {
        let rb_ts = find_rb(&out.readback_buffers, BUF_TS_RB);
        let a = u64::from_le_bytes(rb_ts[0..8].try_into().unwrap());
        let b = u64::from_le_bytes(rb_ts[8..16].try_into().unwrap());
        (a, b)
    };
    let ts_freq = exec.timestamp_frequency(D3d12ExecQueueKind::Direct);
    assert!(ts_freq > 0, "expected non-zero GPU timestamp frequency");
    assert!(
        t1 >= t0,
        "expected monotonic GPU timestamps: t0={t0} t1={t1} freq={ts_freq}"
    );

    // 3. Verify all 4096/4096 pixels against CPU oracle.
    let rb_rt = find_rb(&out.readback_buffers, BUF_RT_RB);
    let clear_u8 = rgba_f32_to_u8(clear_rgba);
    let wall_u8 = rgba_f32_to_u8([wall_rgb[0], wall_rgb[1], wall_rgb[2], 1.0]);
    let vis_u8 = rgba_f32_to_u8([vis_marker_rgb[0], vis_marker_rgb[1], vis_marker_rgb[2], 1.0]);

    let mut max_lsb = 0u8;
    let mut mismatches = 0usize;
    let mut wall_px = 0usize;
    let mut vis_marker_px = 0usize;
    let mut occ_skipped_px = 0usize;

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let gpu_px = read_rgba8(rb_rt, rt_pitch, x, y);
            let cpu_px = if (4..60).contains(&x) && (4..32).contains(&y) {
                wall_px += 1;
                wall_u8
            } else if (8..24).contains(&x) && (36..56).contains(&y) {
                vis_marker_px += 1;
                vis_u8
            } else {
                if (40..56).contains(&x) && (36..56).contains(&y) {
                    occ_skipped_px += 1;
                }
                clear_u8
            };
            let diff = max_rgba_diff(gpu_px, cpu_px);
            max_lsb = max_lsb.max(diff);
            if diff > 1 {
                mismatches += 1;
                if mismatches <= 8 {
                    eprintln!(
                        "  [occ_pred mismatch] ({x},{y}) gpu={gpu_px:?} cpu={cpu_px:?} diff={diff}"
                    );
                }
            }
        }
    }
    assert_eq!(
        mismatches, 0,
        "occlusion_predication_ts pixel mismatches={mismatches} max_lsb={max_lsb}"
    );
    assert_eq!(wall_px, 56 * 28);
    assert_eq!(vis_marker_px, 16 * 20);
    assert_eq!(occ_skipped_px, 16 * 20);

    eprintln!(
        "[entry837 PASS] occlusion_predication_ts on `{}`: conditional_rendering={} occ_vis={} occ_hid={} t0={} t1={} dt={} freq={}Hz wall_px={} vis_marker_px={} occ_skipped_px={} pixels=4096/4096 max_lsb={}",
        caps.device_name,
        caps.conditional_rendering,
        occ_visible,
        occ_occluded,
        t0,
        t1,
        t1.saturating_sub(t0),
        ts_freq,
        wall_px,
        vis_marker_px,
        occ_skipped_px,
        max_lsb
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            TEX_RT,
            TEX_DS,
            BUF_OCC_PRED,
            BUF_OCC_RB,
            BUF_TS_RB,
            BUF_RT_RB,
        ],
        &[QH_OCC, QH_TS],
        "occlusion_predication_ts",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
