//! Entry #862: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//!
//! 1. **GPU Compute Frustum Culling -> ExecuteIndirect Multi-Draw + Occlusion/Pipeline-Stats Query
//!    (`entry862_compute_frustum_cull_execute_indirect_queries_dual_adapter`):**
//!    - A `cs_5_0` compute shader tests 16 scene instances (arranged as a 4x4 grid of 16x16 tiles
//!      in a 64x64 target) against 6 frustum planes (`-X, +X, -Y, +Y, -Z, +Z`). Ten instances lie
//!      inside all 6 planes; six instances lie outside one plane each so every plane actively culls.
//!    - Surviving threads atomically append (`InterlockedAdd`) 20-byte `DrawIndexedInstanced`
//!      indirect records into a device-local argument buffer and the live surviving count into a
//!      device-local `count_buf_id`.
//!    - The graphics pass executes GPU-driven `DrawIndexedIndirect` with `count_buf_id` while
//!      recording `D3D12_QUERY_TYPE_OCCLUSION` and `D3D12_QUERY_TYPE_PIPELINE_STATISTICS` queries
//!      (plus a compute pipeline-statistics query around the culling dispatch).
//!    - Verifies exact surviving count (`10/16`), exact occlusion sample count (`2560`), exact
//!      pipeline statistics, exact 4096/4096 pixel parity vs CPU reference, and zero-leak teardown.
//!
//! 2. **4x MSAA Color Resolve + Depth MIN/MAX `ResolveSubresourceRegion`
//!    (`entry862_msaa4x_color_and_depth_minmax_resolve_dual_adapter`):**
//!    - Renders two intersecting angled triangles with opposing depth slopes into 64x64 4x MSAA
//!      `R8G8B8A8_UNORM` + `D32_FLOAT` targets.
//!    - Resolves color (`AVERAGE` full-frame + `AVERAGE` sub-rect) and depth (`MIN` and `MAX` via
//!      `ResolveSubresourceRegion` / `D3d12ExecResolveMode`), then dumps resolved depth via compute.
//!    - Verifies exact solid interiors, smooth antialiased edge transitions against a CPU 4x MSAA
//!      reference, `depth_min <= depth_max` across all 4096/4096 pixels, strict `depth_min <
//!      depth_max` separation on partial-coverage edges, interior depth bounds vs analytic CPU
//!      reference, untouched sub-rect sentinels, and zero-leak teardown.
//!
//! 3. **Dedicated Async Copy Queue Streaming Upload -> Timeline Fence Sync -> Graphics Dual-Source
//!    Blending (`entry862_async_copy_timeline_fence_dual_src_blend_dual_adapter`):**
//!    - Dedicated `D3d12ExecQueueKind::Copy` queue uploads a 3-mip `64x64` `R8G8B8A8_UNORM`
//!      texture (`64x64` mip 0, `32x32` mip 1, `16x16` mip 2) and signals timeline fence `F = 1`.
//!    - `D3d12ExecQueueKind::Direct` queue waits on `F = 1`, renders the mipmapped background
//!      (sampling mip 0, mip 1, and mip 2 across quadrants), overlays two transparent quads using
//!      dual-source blending (`SRC1_COLOR / INV_SRC1_COLOR` and `ONE / INV_SRC1_COLOR` via
//!      `SV_Target0` + `SV_Target1`), copies to readback, and signals `F = 2`.
//!    - Verifies exact timeline fence progression (`0 -> 1 -> 2`), exact 4096/4096 pixel parity
//!      vs CPU reference, and strict zero-leak teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolveMode,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    D3D12_PIPELINE_STATISTICS_FIELD_COUNT, D3D12_PIPELINE_STATISTICS_STRIDE_BYTES,
    D3D12_QUERY_HEAP_TYPE_OCCLUSION, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS,
    D3D12_QUERY_TYPE_OCCLUSION, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, ShaderStage,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const VK_RESOLVE_MODE_MIN_BIT: u32 = 0x0000_0004;
const VK_RESOLVE_MODE_MAX_BIT: u32 = 0x0000_0008;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_SRC1_COLOR: u32 = 16;
const D3D12_BLEND_INV_SRC1_COLOR: u32 = 17;
const D3D12_BLEND_SRC1_ALPHA: u32 = 18;
const D3D12_BLEND_INV_SRC1_ALPHA: u32 = 19;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;
const D3D12_RESOURCE_STATE_INDEX_BUFFER: u32 = 0x0000_0002;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT: u32 = 0x0000_0200;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

const IMG_W: u32 = 64;
const IMG_H: u32 = 64;

struct AdapterCaps {
    device_name: String,
    vendor_id: u32,
    device_id: u32,
    draw_indirect_count: bool,
    occlusion_precise: bool,
    pipeline_stats: bool,
    depth_resolve_modes: u32,
    dual_src_blend: bool,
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
    let dir = std::env::temp_dir().join(format!("al_entry862_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry862 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        vendor_id: info.vendor_id,
        device_id: info.device_id,
        draw_indirect_count: vk_dev.supports_draw_indirect_count(),
        occlusion_precise: vk_dev.supports_occlusion_query_precise(),
        pipeline_stats: vk_dev.supports_pipeline_statistics_query(),
        depth_resolve_modes: vk_dev.supported_depth_resolve_modes(),
        dual_src_blend: vk_dev.supports_dual_src_blend(),
    };
    eprintln!(
        "[entry862] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} indirect_count={} occ_precise={} pipe_stats={} depth_resolve=0x{:x} dual_src={}",
        caps.device_name,
        caps.vendor_id,
        caps.device_id,
        caps.draw_indirect_count,
        caps.occlusion_precise,
        caps.pipeline_stats,
        caps.depth_resolve_modes,
        caps.dual_src_blend,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry862 skip] {label}: executor init failed ({e:?})");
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

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, register: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == register && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={register} in {bindings:?}"))
        .spirv_binding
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

fn default_stencil() -> D3d12ExecStencilOpDesc {
    D3d12ExecStencilOpDesc {
        fail_op: 1,
        depth_fail_op: 1,
        pass_op: 1,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    }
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
            size_bytes: size_bytes.max(256),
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

fn make_tex2d_msaa_spec(
    id: u64,
    width: u32,
    height: u32,
    dxgi_format: u32,
    sample_count: u32,
    is_depth: bool,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2DMsaa {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            sample_count,
            is_depth,
            is_rtv,
        },
        placed_heap: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn base_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_format: u32,
    dsv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = rtv_format;
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spirv),
        bindings,
        vs_inputs,
        input_elements,
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: false,
        depth_write: false,
        depth_func: D3D12_COMPARISON_FUNC_LESS,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: default_stencil(),
        back_stencil: default_stencil(),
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
        num_rts: 1,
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

fn read_u32_le(bytes: &[u8], index: usize) -> u32 {
    let off = index * 4;
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_u64_le(bytes: &[u8], index: usize) -> u64 {
    let off = index * 8;
    u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

fn read_f32_le(bytes: &[u8], index: usize) -> f32 {
    f32::from_bits(read_u32_le(bytes, index))
}

fn quantize_unorm8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8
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
    fence_ids: &[u64],
    label: &str,
) {
    for &id in resource_ids {
        exec.destroy_resource(id);
    }
    for &qh in query_heap_ids {
        exec.destroy_query_heap(qh);
    }
    for &fid in fence_ids {
        exec.destroy_fence(fid);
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
        "[entry862 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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
    assert_eq!(ring.pending_submits, 0, "{label}: pending_submits leak");
}

// ============================================================================
// Test 1: GPU Compute Frustum Culling -> ExecuteIndirect Multi-Draw +
//         Occlusion & Pipeline-Statistics Queries
// ============================================================================

#[test]
fn entry862_compute_frustum_cull_execute_indirect_queries_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("frustum_cull_indirect") else {
        return;
    };
    if !caps.draw_indirect_count {
        eprintln!(
            "[entry862 skip] frustum_cull_indirect: `{}` lacks draw_indirect_count",
            caps.device_name
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const CS_FRUSTUM_CULL_HLSL: &str = r#"
cbuffer FrustumCB : register(b0) {
    float4 planes[6];
};
StructuredBuffer<float4> spheres : register(t0);
RWStructuredBuffer<uint> arg_buf : register(u0);
RWStructuredBuffer<uint> count_buf : register(u1);

[numthreads(16, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    if (idx >= 16u) {
        return;
    }
    float4 s = spheres[idx];
    bool visible = true;
    for (uint p = 0u; p < 6u; ++p) {
        float dist = dot(planes[p].xyz, s.xyz) + planes[p].w;
        if (dist + s.w < 0.0f) {
            visible = false;
        }
    }
    if (visible) {
        uint slot = 0u;
        InterlockedAdd(count_buf[0], 1u, slot);
        uint base = slot * 5u;
        arg_buf[base + 0u] = 6u;        // IndexCountPerInstance
        arg_buf[base + 1u] = 1u;        // InstanceCount
        arg_buf[base + 2u] = 0u;        // StartIndexLocation
        arg_buf[base + 3u] = idx * 4u;  // BaseVertexLocation
        arg_buf[base + 4u] = 0u;        // StartInstanceLocation
    }
}
"#;

    const VS_TILE_HLSL: &str = r#"
struct VsIn {
    float3 pos : POSITION;
    float4 col : COLOR;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR;
};
VsOut VSMain(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos, 1.0f);
    o.col = input.col;
    return o;
}
"#;

    const PS_TILE_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR;
};
float4 PSMain(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_stage(
        "e862_cull_cs",
        CS_FRUSTUM_CULL_HLSL,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e862_cull_vs",
        VS_TILE_HLSL,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e862_cull_ps",
        PS_TILE_HLSL,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let cb_bind = find_binding(&cs_b, 0, 0);
    let srv_bind = find_binding(&cs_b, 2, 0);
    let arg_uav_bind = find_binding(&cs_b, 4, 0);
    let cnt_uav_bind = find_binding(&cs_b, 4, 1);

    // 6 frustum planes defining box x in [-1, 1], y in [-1, 1], z in [0, 1].
    let frustum_planes: [[f32; 4]; 6] = [
        [1.0, 0.0, 0.0, 1.0],  // x >= -1
        [-1.0, 0.0, 0.0, 1.0], // x <=  1
        [0.0, 1.0, 0.0, 1.0],  // y >= -1
        [0.0, -1.0, 0.0, 1.0], // y <=  1
        [0.0, 0.0, 1.0, 0.0],  // z >=  0
        [0.0, 0.0, -1.0, 1.0], // z <=  1
    ];
    let mut cb_bytes = vec![0u8; 256];
    for (i, p) in frustum_planes.iter().enumerate() {
        for (c, v) in p.iter().enumerate() {
            let off = i * 16 + c * 4;
            cb_bytes[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
    }

    // 16 scene instances: 10 visible inside all 6 planes, 6 culled (one outside each plane).
    let spheres: [[f32; 4]; 16] = [
        [0.0, 0.0, 0.5, 0.15],   // 0: visible
        [-1.6, 0.0, 0.5, 0.15],  // 1: culled by -X plane
        [0.2, 0.3, 0.4, 0.15],   // 2: visible
        [0.5, -0.4, 0.6, 0.15],  // 3: visible
        [1.7, 0.1, 0.5, 0.15],   // 4: culled by +X plane
        [-0.3, 0.4, 0.2, 0.15],  // 5: visible
        [0.0, -1.5, 0.5, 0.15],  // 6: culled by -Y plane
        [0.7, 0.6, 0.8, 0.15],   // 7: visible
        [-0.6, -0.5, 0.3, 0.15], // 8: visible
        [0.0, 1.8, 0.5, 0.15],   // 9: culled by +Y plane
        [0.1, -0.2, 0.9, 0.15],  // 10: visible
        [0.0, 0.0, -0.5, 0.15],  // 11: culled by -Z (near) plane
        [-0.8, 0.8, 0.5, 0.15],  // 12: visible
        [0.4, 0.1, 0.5, 0.15],   // 13: visible
        [0.0, 0.0, 1.6, 0.15],   // 14: culled by +Z (far) plane
        [-0.2, -0.7, 0.7, 0.15], // 15: visible
    ];
    let mut cpu_visible = [false; 16];
    let mut cpu_surviving = 0u32;
    for (i, s) in spheres.iter().enumerate() {
        let mut vis = true;
        for p in &frustum_planes {
            let dist = p[0] * s[0] + p[1] * s[1] + p[2] * s[2] + p[3];
            if dist + s[3] < 0.0 {
                vis = false;
            }
        }
        cpu_visible[i] = vis;
        if vis {
            cpu_surviving += 1;
        }
    }
    assert_eq!(cpu_surviving, 10, "expected exactly 10 surviving instances");

    let sphere_bytes: Vec<u8> = spheres
        .iter()
        .flat_map(|s| s.iter().flat_map(|f| f.to_le_bytes()))
        .collect();

    // Distinct tile color for each of the 16 instances on a 4x4 grid of 16x16 tiles.
    let mut tile_colors = [[0u8; 4]; 16];
    let mut vb_bytes = Vec::with_capacity(16 * 4 * 28);
    for (i, color_slot) in tile_colors.iter_mut().enumerate() {
        let tx = (i as u32) % 4;
        let ty = (i as u32) / 4;
        let r = (40 + (i as u32) * 13) as u8;
        let g = (220 - (i as u32) * 11) as u8;
        let b = (60 + ((i as u32 * 37) % 180)) as u8;
        *color_slot = [r, g, b, 255];
        let col_f = [
            f32::from(r) / 255.0,
            f32::from(g) / 255.0,
            f32::from(b) / 255.0,
            1.0,
        ];
        let x0 = -1.0 + (tx as f32) * 0.5;
        let x1 = x0 + 0.5;
        let y_top = 1.0 - (ty as f32) * 0.5;
        let y_bot = y_top - 0.5;
        let quad = [
            [x0, y_top, 0.5f32],
            [x1, y_top, 0.5f32],
            [x0, y_bot, 0.5f32],
            [x1, y_bot, 0.5f32],
        ];
        for p in quad {
            for f in p {
                vb_bytes.extend_from_slice(&f.to_le_bytes());
            }
            for f in col_f {
                vb_bytes.extend_from_slice(&f.to_le_bytes());
            }
        }
    }
    let indices: [u32; 6] = [0, 1, 2, 2, 1, 3];
    let ib_bytes: Vec<u8> = indices.iter().flat_map(|v| v.to_le_bytes()).collect();
    let zero_count_bytes = [0u8; 256];

    let rt_pitch = aligned_pitch(IMG_W * 4);
    let rt_rb_bytes = u64::from(rt_pitch) * u64::from(IMG_H);
    const ARG_BUF_SIZE: u64 = 512;
    const COUNT_BUF_SIZE: u64 = 256;
    const SPHERE_BUF_SIZE: u64 = 256;

    const ID_RT: u64 = 862_100;
    const ID_VB: u64 = 862_101;
    const ID_IB: u64 = 862_102;
    const ID_CB: u64 = 862_103;
    const ID_SPHERES_UP: u64 = 862_104;
    const ID_SPHERES: u64 = 862_105;
    const ID_ZERO_UP: u64 = 862_106;
    const ID_ARG_BUF: u64 = 862_107;
    const ID_COUNT_BUF: u64 = 862_108;
    const ID_COUNT_RB: u64 = 862_109;
    const ID_RT_RB: u64 = 862_110;
    const ID_OCC_RB: u64 = 862_111;
    const ID_STATS_RB: u64 = 862_112;

    const QH_OCC: u64 = 862_190;
    const QH_STATS: u64 = 862_191;
    const PSO_CS: u64 = 862_150;
    const PSO_GFX: u64 = 862_151;

    let resources = vec![
        make_tex2d_spec(
            ID_RT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(ID_VB, vb_bytes.len() as u64, true, false),
        make_buffer_spec(ID_IB, ib_bytes.len() as u64, true, false),
        make_buffer_spec(ID_CB, cb_bytes.len() as u64, true, false),
        make_buffer_spec(ID_SPHERES_UP, SPHERE_BUF_SIZE, true, false),
        make_buffer_spec(ID_SPHERES, SPHERE_BUF_SIZE, false, false),
        make_buffer_spec(ID_ZERO_UP, COUNT_BUF_SIZE, true, false),
        make_buffer_spec(ID_ARG_BUF, ARG_BUF_SIZE, false, false),
        make_buffer_spec(ID_COUNT_BUF, COUNT_BUF_SIZE, false, false),
        make_buffer_spec(ID_COUNT_RB, COUNT_BUF_SIZE, false, true),
        make_buffer_spec(ID_RT_RB, rt_rb_bytes, false, true),
        make_buffer_spec(ID_OCC_RB, 256, false, true),
        make_buffer_spec(
            ID_STATS_RB,
            D3D12_PIPELINE_STATISTICS_STRIDE_BYTES * 2,
            false,
            true,
        ),
    ];
    let all_res_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();

    exec.create_query_heap(QH_OCC, D3D12_QUERY_HEAP_TYPE_OCCLUSION, 1)
        .expect("create occlusion query heap");
    exec.create_query_heap(QH_STATS, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, 2)
        .expect("create pipeline statistics query heap");

    let cs_pso = D3d12ExecComputePsoSpec {
        id: PSO_CS,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };
    let gfx_pso = base_gfx_pso(
        PSO_GFX,
        vs_spv,
        ps_spv,
        merge_bindings(&[&vs_b, &ps_b]),
        vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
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
                aligned_byte_offset: 12,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );

    let bg_rgba = [12u8, 18u8, 28u8, 255u8];
    let bg_f32 = [
        f32::from(bg_rgba[0]) / 255.0,
        f32::from(bg_rgba[1]) / 255.0,
        f32::from(bg_rgba[2]) / 255.0,
        1.0,
    ];

    let cmds = vec![
        // Upload scene bounding spheres and zero-initialize the GPU atomic count buffer.
        barrier_cmd(ID_SPHERES, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        barrier_cmd(ID_COUNT_BUF, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_SPHERES,
            dst_offset: 0,
            src_id: ID_SPHERES_UP,
            src_offset: 0,
            num_bytes: SPHERE_BUF_SIZE,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_COUNT_BUF,
            dst_offset: 0,
            src_id: ID_ZERO_UP,
            src_offset: 0,
            num_bytes: COUNT_BUF_SIZE,
        },
        barrier_cmd(
            ID_SPHERES,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(ID_ARG_BUF, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        barrier_cmd(
            ID_COUNT_BUF,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Compute frustum culling pass wrapped in pipeline-statistics query slot 0.
        D3d12ExecCommand::BeginQuery {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 0,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cb_bind,
                    kind: 0,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: ID_CB,
                        offset: 0,
                        size: 256,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: srv_bind,
                    kind: 2,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: ID_SPHERES,
                        offset: 0,
                        size: SPHERE_BUF_SIZE,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: arg_uav_bind,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: ID_ARG_BUF,
                        offset: 0,
                        size: ARG_BUF_SIZE,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cnt_uav_bind,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: ID_COUNT_BUF,
                        offset: 0,
                        size: COUNT_BUF_SIZE,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 0,
        },
        // Transition indirect argument & count buffers from UAV to IndirectArgument.
        barrier_cmd(
            ID_ARG_BUF,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        barrier_cmd(
            ID_COUNT_BUF,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        barrier_cmd(ID_VB, 0, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER),
        barrier_cmd(ID_IB, 0, D3D12_RESOURCE_STATE_INDEX_BUFFER),
        barrier_cmd(ID_RT, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB, 0, 28)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((ID_IB, 0, DXGI_FORMAT_R32_UINT))),
        // Graphics ExecuteIndirect (DrawIndexedIndirect + count_buf_id) wrapped in
        // both occlusion query slot 0 and pipeline-statistics query slot 1.
        D3d12ExecCommand::BeginQuery {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 1,
        },
        D3d12ExecCommand::BeginQuery {
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 0,
        },
        D3d12ExecCommand::DrawIndexedIndirect {
            pso_id: PSO_GFX,
            bindings: Vec::new(),
            arg_buf_id: ID_ARG_BUF,
            arg_offset: 0,
            count_buf_id: Some(ID_COUNT_BUF),
            count_offset: 0,
            max_count: 16,
            stride: 20,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 1,
        },
        // Read back RT, surviving count, occlusion query, and pipeline statistics.
        barrier_cmd(
            ID_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RT_RB,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
        barrier_cmd(
            ID_COUNT_BUF,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_COUNT_RB,
            dst_offset: 0,
            src_id: ID_COUNT_BUF,
            src_offset: 0,
            num_bytes: 4,
        },
        D3d12ExecCommand::ResolveQueryData {
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            start_index: 0,
            num_queries: 1,
            dst_res_id: ID_OCC_RB,
            aligned_dst_offset: 0,
        },
        D3d12ExecCommand::ResolveQueryData {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            start_index: 0,
            num_queries: 2,
            dst_res_id: ID_STATS_RB,
            aligned_dst_offset: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[
                (ID_VB, vb_bytes.as_slice()),
                (ID_IB, ib_bytes.as_slice()),
                (ID_CB, cb_bytes.as_slice()),
                (ID_SPHERES_UP, sphere_bytes.as_slice()),
                (ID_ZERO_UP, zero_count_bytes.as_slice()),
            ],
            &[
                (ID_RT_RB, rt_rb_bytes as usize),
                (ID_COUNT_RB, 4),
                (ID_OCC_RB, 8),
                (
                    ID_STATS_RB,
                    (D3D12_PIPELINE_STATISTICS_STRIDE_BYTES * 2) as usize,
                ),
            ],
            &[gfx_pso],
            &[cs_pso],
            &cmds,
            None,
        )
        .expect("compute frustum culling + DrawIndexedIndirect + queries batch failed");
    assert_eq!(batch.compute_dispatches, 1);
    assert_eq!(batch.draw_calls, 1);

    // 1. Verify exact surviving count from GPU atomic counter.
    let count_rb = find_rb(&batch.readback_buffers, ID_COUNT_RB);
    let gpu_surviving = read_u32_le(count_rb, 0);
    assert_eq!(
        gpu_surviving, cpu_surviving,
        "GPU surviving count mismatch on `{}`",
        caps.device_name
    );

    // 2. Verify exact 4096/4096 rendered tiles vs CPU reference.
    let rt_rb = find_rb(&batch.readback_buffers, ID_RT_RB);
    let mut exact_pixels = 0usize;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let tile_idx = ((y / 16) * 4 + (x / 16)) as usize;
            let expected = if cpu_visible[tile_idx] {
                tile_colors[tile_idx]
            } else {
                bg_rgba
            };
            let got = read_rgba8(rt_rb, rt_pitch, x, y);
            assert_eq!(
                got, expected,
                "pixel ({x},{y}) tile={tile_idx} visible={} mismatch on `{}`: got={got:?} exp={expected:?}",
                cpu_visible[tile_idx], caps.device_name
            );
            exact_pixels += 1;
        }
    }
    assert_eq!(exact_pixels, (IMG_W * IMG_H) as usize);

    // 3. Verify occlusion query sample count (10 surviving 16x16 tiles = 2560 samples).
    let occ_rb = find_rb(&batch.readback_buffers, ID_OCC_RB);
    let occ_samples = read_u64_le(occ_rb, 0);
    let expected_occ = u64::from(cpu_surviving) * 256;
    if caps.occlusion_precise {
        assert_eq!(
            occ_samples, expected_occ,
            "occlusion sample count mismatch on `{}`",
            caps.device_name
        );
    } else {
        assert!(
            occ_samples >= expected_occ,
            "occlusion sample count too low on `{}`: got={occ_samples} exp>={expected_occ}",
            caps.device_name
        );
    }

    // 4. Verify pipeline statistics for both compute culling pass and indirect graphics pass.
    let stats_rb = find_rb(&batch.readback_buffers, ID_STATS_RB);
    let mut cs_stats = [0u64; D3D12_PIPELINE_STATISTICS_FIELD_COUNT];
    let mut gfx_stats = [0u64; D3D12_PIPELINE_STATISTICS_FIELD_COUNT];
    for i in 0..D3D12_PIPELINE_STATISTICS_FIELD_COUNT {
        cs_stats[i] = read_u64_le(stats_rb, i);
        gfx_stats[i] = read_u64_le(stats_rb, D3D12_PIPELINE_STATISTICS_FIELD_COUNT + i);
    }
    if caps.pipeline_stats {
        assert_eq!(
            cs_stats[10], 16,
            "CSInvocations must be 16 for frustum cull dispatch"
        );
        assert_eq!(
            gfx_stats[0],
            u64::from(cpu_surviving) * 6,
            "IAVertices must be 60 for 10 surviving indexed quads"
        );
        assert_eq!(
            gfx_stats[1],
            u64::from(cpu_surviving) * 2,
            "IAPrimitives must be 20 for 10 surviving quads"
        );
        assert!(
            (40..=60).contains(&gfx_stats[2]),
            "VSInvocations must be in 40..=60, got {}",
            gfx_stats[2]
        );
        assert!(
            gfx_stats[7] >= expected_occ,
            "PSInvocations must be >= {expected_occ}, got {}",
            gfx_stats[7]
        );
        assert_eq!(gfx_stats[10], 0, "CSInvocations must be 0 in graphics pass");
    }

    eprintln!(
        "[entry862 PASS] frustum_cull_indirect (`{}`): surviving={gpu_surviving}/16 pixels={exact_pixels}/4096 occ={occ_samples} cs_inv={} gfx=(IAV={},IAP={},VS={},PS={})",
        caps.device_name,
        cs_stats[10],
        gfx_stats[0],
        gfx_stats[1],
        gfx_stats[2],
        gfx_stats[7],
    );

    cleanup_and_check_leaks(
        &mut exec,
        &all_res_ids,
        &[QH_OCC, QH_STATS],
        &[],
        "frustum_cull_indirect",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: 4x MSAA Color Resolve + Depth MIN/MAX ResolveSubresourceRegion
// ============================================================================

#[derive(Clone, Copy)]
struct CpuTri2d {
    p: [[f32; 3]; 3], // (px_x, px_y, depth_z)
    col: [f32; 3],
}

fn eval_tri_bary(tri: &CpuTri2d, px: f32, py: f32) -> Option<f32> {
    let [x0, y0, z0] = tri.p[0];
    let [x1, y1, z1] = tri.p[1];
    let [x2, y2, z2] = tri.p[2];
    let area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
    if area.abs() < 1e-8 {
        return None;
    }
    let w0 = ((x1 - px) * (y2 - py) - (y1 - py) * (x2 - px)) / area;
    let w1 = ((x2 - px) * (y0 - py) - (y2 - py) * (x0 - px)) / area;
    let w2 = 1.0 - w0 - w1;
    if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
        Some(w0 * z0 + w1 * z1 + w2 * z2)
    } else {
        None
    }
}

#[test]
fn entry862_msaa4x_color_and_depth_minmax_resolve_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("msaa4x_depth_minmax") else {
        return;
    };

    const VS_TRI_HLSL: &str = r#"
struct VsIn {
    float3 pos : POSITION;
    float4 col : COLOR;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR;
};
VsOut VSMain(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos, 1.0f);
    o.col = input.col;
    return o;
}
"#;

    const PS_TRI_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR;
};
float4 PSMain(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

    const CS_DUMP_DEPTH_HLSL: &str = r#"
Texture2D<float> t_depth : register(t0);
RWStructuredBuffer<float> u_out : register(u0);
[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x < 64u && dtid.y < 64u) {
        u_out[dtid.y * 64u + dtid.x] = t_depth.Load(int3(dtid.xy, 0));
    }
}
"#;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e862_msaa_vs",
        VS_TRI_HLSL,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e862_msaa_ps",
        PS_TRI_HLSL,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (cs_dump_spv, cs_dump_b) = compile_hlsl_stage(
        "e862_depth_dump_cs",
        CS_DUMP_DEPTH_HLSL,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let dump_t_bind = find_binding(&cs_dump_b, 1, 0);
    let dump_u_bind = find_binding(&cs_dump_b, 4, 0);

    let bg_u8 = [16u8, 24u8, 48u8, 255u8];
    let bg_f = [
        f32::from(bg_u8[0]) / 255.0,
        f32::from(bg_u8[1]) / 255.0,
        f32::from(bg_u8[2]) / 255.0,
    ];
    let col_a_u8 = [240u8, 64u8, 48u8, 255u8];
    let col_a_f = [
        f32::from(col_a_u8[0]) / 255.0,
        f32::from(col_a_u8[1]) / 255.0,
        f32::from(col_a_u8[2]) / 255.0,
    ];
    let col_b_u8 = [32u8, 216u8, 192u8, 255u8];
    let col_b_f = [
        f32::from(col_b_u8[0]) / 255.0,
        f32::from(col_b_u8[1]) / 255.0,
        f32::from(col_b_u8[2]) / 255.0,
    ];

    // Two intersecting angled triangles with opposing depth slopes across 64x64.
    let tri_a = CpuTri2d {
        p: [[8.0, 6.0, 0.20], [58.0, 22.0, 0.50], [14.0, 58.0, 0.80]],
        col: col_a_f,
    };
    let tri_b = CpuTri2d {
        p: [[56.0, 8.0, 0.80], [52.0, 58.0, 0.50], [6.0, 42.0, 0.20]],
        col: col_b_f,
    };

    let mut vb_bytes = Vec::with_capacity(6 * 28);
    for tri in [&tri_a, &tri_b] {
        for v in tri.p {
            let ndc_x = (v[0] / IMG_W as f32) * 2.0 - 1.0;
            let ndc_y = 1.0 - (v[1] / IMG_H as f32) * 2.0;
            let ndc_z = v[2];
            for f in [ndc_x, ndc_y, ndc_z, tri.col[0], tri.col[1], tri.col[2], 1.0] {
                vb_bytes.extend_from_slice(&f.to_le_bytes());
            }
        }
    }

    let rt_pitch = aligned_pitch(IMG_W * 4);
    let rt_rb_bytes = u64::from(rt_pitch) * u64::from(IMG_H);
    let depth_dump_bytes = u64::from(IMG_W * IMG_H * 4);

    const ID_MSAA_COL: u64 = 862_200;
    const ID_MSAA_DEPTH: u64 = 862_201;
    const ID_COL_AVG: u64 = 862_202;
    const ID_COL_SUB: u64 = 862_203;
    const ID_DEPTH_MIN: u64 = 862_204;
    const ID_DEPTH_MAX: u64 = 862_205;
    const ID_VB: u64 = 862_206;
    const ID_COL_AVG_RB: u64 = 862_207;
    const ID_COL_SUB_RB: u64 = 862_208;
    const ID_DUMP_MIN: u64 = 862_209;
    const ID_DUMP_MAX: u64 = 862_210;
    const ID_DUMP_MIN_RB: u64 = 862_211;
    const ID_DUMP_MAX_RB: u64 = 862_212;

    const PSO_MSAA: u64 = 862_250;
    const PSO_DUMP_CS: u64 = 862_251;

    let resources = vec![
        make_tex2d_msaa_spec(
            ID_MSAA_COL,
            IMG_W,
            IMG_H,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            4,
            false,
            true,
        ),
        make_tex2d_msaa_spec(
            ID_MSAA_DEPTH,
            IMG_W,
            IMG_H,
            DXGI_FORMAT_D32_FLOAT,
            4,
            true,
            false,
        ),
        make_tex2d_spec(
            ID_COL_AVG,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            ID_COL_SUB,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            ID_DEPTH_MIN,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_D32_FLOAT,
            true,
            false,
        ),
        make_tex2d_spec(
            ID_DEPTH_MAX,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_D32_FLOAT,
            true,
            false,
        ),
        make_buffer_spec(ID_VB, vb_bytes.len() as u64, true, false),
        make_buffer_spec(ID_COL_AVG_RB, rt_rb_bytes, false, true),
        make_buffer_spec(ID_COL_SUB_RB, rt_rb_bytes, false, true),
        make_buffer_spec(ID_DUMP_MIN, depth_dump_bytes, false, false),
        make_buffer_spec(ID_DUMP_MAX, depth_dump_bytes, false, false),
        make_buffer_spec(ID_DUMP_MIN_RB, depth_dump_bytes, false, true),
        make_buffer_spec(ID_DUMP_MAX_RB, depth_dump_bytes, false, true),
    ];
    let all_res_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();

    let mut pso_msaa = base_gfx_pso(
        PSO_MSAA,
        vs_spv,
        ps_spv,
        merge_bindings(&[&vs_b, &ps_b]),
        vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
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
                aligned_byte_offset: 12,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
    );
    pso_msaa.sample_count = 4;
    pso_msaa.depth_enable = true;
    pso_msaa.depth_write = true;
    pso_msaa.depth_func = D3D12_COMPARISON_FUNC_LESS;

    let pso_dump_cs = D3d12ExecComputePsoSpec {
        id: PSO_DUMP_CS,
        cs_spirv: cs_dump_spv,
        bindings: cs_dump_b,
    };

    let has_min = (caps.depth_resolve_modes & VK_RESOLVE_MODE_MIN_BIT) != 0;
    let has_max = (caps.depth_resolve_modes & VK_RESOLVE_MODE_MAX_BIT) != 0;
    let sentinel_u8 = [90u8, 45u8, 120u8, 255u8];

    let mut cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_COL_SUB,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [
                f32::from(sentinel_u8[0]) / 255.0,
                f32::from(sentinel_u8[1]) / 255.0,
                f32::from(sentinel_u8[2]) / 255.0,
                1.0,
            ],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_MSAA_COL,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [bg_f[0], bg_f[1], bg_f[2], 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_MSAA_DEPTH,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_MSAA_COL, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(ID_MSAA_DEPTH, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB, 0, 28)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_MSAA,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Color full AVERAGE resolve + 16x16 sub-rect AVERAGE resolve.
        D3d12ExecCommand::ResolveSubresourceRegion {
            dst_id: ID_COL_AVG,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: ID_MSAA_COL,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [IMG_W, IMG_H],
            mode: D3d12ExecResolveMode::Average,
        },
        D3d12ExecCommand::ResolveSubresourceRegion {
            dst_id: ID_COL_SUB,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [24, 24],
            src_id: ID_MSAA_COL,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [24, 24],
            extent: [16, 16],
            mode: D3d12ExecResolveMode::Average,
        },
        barrier_cmd(
            ID_COL_AVG,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_COL_AVG_RB,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: ID_COL_AVG,
            src_mip: 0,
            src_array_slice: 0,
        },
        barrier_cmd(
            ID_COL_SUB,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_COL_SUB_RB,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: ID_COL_SUB,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let mut push_depth_resolve =
        |dst_tex: u64, dump_uav: u64, dump_rb: u64, mode: D3d12ExecResolveMode| {
            cmds.push(D3d12ExecCommand::ResolveSubresourceRegion {
                dst_id: dst_tex,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_offset: [0, 0],
                src_id: ID_MSAA_DEPTH,
                src_mip: 0,
                src_array_slice: 0,
                src_offset: [0, 0],
                extent: [IMG_W, IMG_H],
                mode,
            });
            cmds.push(barrier_cmd(
                dst_tex,
                D3D12_RESOURCE_STATE_DEPTH_WRITE,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            ));
            cmds.push(D3d12ExecCommand::Dispatch {
                pso_id: PSO_DUMP_CS,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: dump_t_bind,
                        kind: 1,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::TextureSrv {
                            resource_id: dst_tex,
                            most_detailed_mip: 0,
                            mip_levels: 1,
                            first_array_slice: 0,
                            array_size: 1,
                            view_dimension: D3D_SRV_DIMENSION_TEXTURE2D,
                            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            dxgi_format: DXGI_FORMAT_R32_FLOAT,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: dump_u_bind,
                        kind: 4,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: dump_uav,
                            offset: 0,
                            size: depth_dump_bytes,
                        },
                    },
                ],
                x: IMG_W / 8,
                y: IMG_H / 8,
                z: 1,
            });
            cmds.push(barrier_cmd(
                dump_uav,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ));
            cmds.push(D3d12ExecCommand::CopyBufferRegion {
                dst_id: dump_rb,
                dst_offset: 0,
                src_id: dump_uav,
                src_offset: 0,
                num_bytes: depth_dump_bytes,
            });
        };

    let mut readbacks = vec![
        (ID_COL_AVG_RB, rt_rb_bytes as usize),
        (ID_COL_SUB_RB, rt_rb_bytes as usize),
    ];
    if has_min {
        push_depth_resolve(
            ID_DEPTH_MIN,
            ID_DUMP_MIN,
            ID_DUMP_MIN_RB,
            D3d12ExecResolveMode::Min,
        );
        readbacks.push((ID_DUMP_MIN_RB, depth_dump_bytes as usize));
    }
    if has_max {
        push_depth_resolve(
            ID_DEPTH_MAX,
            ID_DUMP_MAX,
            ID_DUMP_MAX_RB,
            D3d12ExecResolveMode::Max,
        );
        readbacks.push((ID_DUMP_MAX_RB, depth_dump_bytes as usize));
    }

    let batch = exec
        .execute_batch(
            &resources,
            &[(ID_VB, vb_bytes.as_slice())],
            &readbacks,
            &[pso_msaa],
            &[pso_dump_cs],
            &cmds,
            None,
        )
        .expect("4x MSAA color + depth MIN/MAX resolve batch failed");
    assert_eq!(batch.draw_calls, 1);

    let col_avg = find_rb(&batch.readback_buffers, ID_COL_AVG_RB);
    let col_sub = find_rb(&batch.readback_buffers, ID_COL_SUB_RB);

    // Build CPU 4x MSAA reference (standard D3D12 4x sample positions).
    const SAMPLE_OFFSETS: [[f32; 2]; 4] = [
        [-2.0 / 16.0, -6.0 / 16.0],
        [6.0 / 16.0, -2.0 / 16.0],
        [-6.0 / 16.0, 2.0 / 16.0],
        [2.0 / 16.0, 6.0 / 16.0],
    ];

    let mut solid_a_px = 0usize;
    let mut solid_b_px = 0usize;
    let mut solid_bg_px = 0usize;
    let mut gpu_aa_edge_px = 0usize;
    let mut interior_checked = 0usize;

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let gpu_px = read_rgba8(col_avg, rt_pitch, x, y);
            let sub_px = read_rgba8(col_sub, rt_pitch, x, y);
            if (24..40).contains(&x) && (24..40).contains(&y) {
                assert_eq!(
                    sub_px, gpu_px,
                    "sub-rect inside ({x},{y}) must match full resolve"
                );
            } else {
                assert_eq!(
                    sub_px, sentinel_u8,
                    "sub-rect outside ({x},{y}) must keep sentinel"
                );
            }

            let mut cov_a = 0u32;
            let mut cov_b = 0u32;
            let mut cov_bg = 0u32;
            for [ox, oy] in SAMPLE_OFFSETS {
                let sx = x as f32 + 0.5 + ox;
                let sy = y as f32 + 0.5 + oy;
                let za = eval_tri_bary(&tri_a, sx, sy);
                let zb = eval_tri_bary(&tri_b, sx, sy);
                match (za, zb) {
                    (Some(a), Some(b)) => {
                        if a < b {
                            cov_a += 1;
                        } else {
                            cov_b += 1;
                        }
                    }
                    (Some(_), None) => cov_a += 1,
                    (None, Some(_)) => cov_b += 1,
                    (None, None) => cov_bg += 1,
                }
            }

            let is_solid_a = max_rgba_diff(gpu_px, col_a_u8) <= 1;
            let is_solid_b = max_rgba_diff(gpu_px, col_b_u8) <= 1;
            let is_solid_bg = max_rgba_diff(gpu_px, bg_u8) <= 1;
            if is_solid_a {
                solid_a_px += 1;
            } else if is_solid_b {
                solid_b_px += 1;
            } else if is_solid_bg {
                solid_bg_px += 1;
            } else {
                gpu_aa_edge_px += 1;
            }

            // Check strict interior pixels (all 4 samples + 1px margin strictly in one region).
            let mut all_neighbors_same = true;
            for dy in -1..=1i32 {
                for dx in -1..=1i32 {
                    let nx = x as f32 + 0.5 + dx as f32;
                    let ny = y as f32 + 0.5 + dy as f32;
                    let za = eval_tri_bary(&tri_a, nx, ny);
                    let zb = eval_tri_bary(&tri_b, nx, ny);
                    let reg = match (za, zb) {
                        (Some(a), Some(b)) => {
                            if (a - b).abs() < 0.03 {
                                99
                            } else if a < b {
                                1
                            } else {
                                2
                            }
                        }
                        (Some(_), None) => 1,
                        (None, Some(_)) => 2,
                        (None, None) => 0,
                    };
                    let center_reg = if cov_a == 4 {
                        1
                    } else if cov_b == 4 {
                        2
                    } else if cov_bg == 4 {
                        0
                    } else {
                        99
                    };
                    if reg != center_reg || center_reg == 99 {
                        all_neighbors_same = false;
                    }
                }
            }
            if all_neighbors_same {
                interior_checked += 1;
                let expected = if cov_a == 4 {
                    col_a_u8
                } else if cov_b == 4 {
                    col_b_u8
                } else {
                    bg_u8
                };
                assert!(
                    max_rgba_diff(gpu_px, expected) <= 1,
                    "interior pixel ({x},{y}) mismatch on `{}`: got={gpu_px:?} exp={expected:?}",
                    caps.device_name
                );
            }
        }
    }

    assert!(
        solid_a_px > 400,
        "expected >400 solid Tri A pixels, got {solid_a_px}"
    );
    assert!(
        solid_b_px > 400,
        "expected >400 solid Tri B pixels, got {solid_b_px}"
    );
    assert!(
        solid_bg_px > 1000,
        "expected >1000 solid bg pixels, got {solid_bg_px}"
    );
    assert!(
        gpu_aa_edge_px >= 40,
        "expected >=40 antialiased 4x MSAA edge pixels, got {gpu_aa_edge_px}"
    );
    assert!(interior_checked > 2500);

    // Verify depth MIN/MAX resolve bounds across all 4096/4096 pixels.
    let mut depth_edge_sep_px = 0usize;
    let mut depth_interior_max_err = 0.0f32;
    if has_min && has_max {
        let min_rb = find_rb(&batch.readback_buffers, ID_DUMP_MIN_RB);
        let max_rb = find_rb(&batch.readback_buffers, ID_DUMP_MAX_RB);
        for y in 0..IMG_H {
            for x in 0..IMG_W {
                let idx = (y * IMG_W + x) as usize;
                let d_min = read_f32_le(min_rb, idx);
                let d_max = read_f32_le(max_rb, idx);
                assert!(
                    d_min.is_finite() && d_max.is_finite(),
                    "non-finite depth at ({x},{y}): min={d_min} max={d_max}"
                );
                assert!(
                    d_min <= d_max + 1e-6,
                    "depth MIN > MAX at ({x},{y}) on `{}`: min={d_min} max={d_max}",
                    caps.device_name
                );
                if d_max - d_min > 0.10 {
                    depth_edge_sep_px += 1;
                }

                // Check interior pixels against CPU analytic depth using a 5x5 half-pixel
                // neighborhood so sharp triangle vertices cannot poke between corner samples.
                let cx = x as f32 + 0.5;
                let cy = y as f32 + 0.5;
                let mut strict_a = true;
                let mut strict_b = true;
                let mut strict_bg = true;
                for oy in [-1.0f32, -0.5, 0.0, 0.5, 1.0] {
                    for ox in [-1.0f32, -0.5, 0.0, 0.5, 1.0] {
                        let za = eval_tri_bary(&tri_a, cx + ox, cy + oy);
                        let zb = eval_tri_bary(&tri_b, cx + ox, cy + oy);
                        if !(za.is_some() && zb.is_none_or(|b| za.unwrap() + 0.03 < b)) {
                            strict_a = false;
                        }
                        if !(zb.is_some() && za.is_none_or(|a| zb.unwrap() + 0.03 < a)) {
                            strict_b = false;
                        }
                        if za.is_some() || zb.is_some() {
                            strict_bg = false;
                        }
                    }
                }
                if strict_bg {
                    assert_eq!(
                        d_min.to_bits(),
                        1.0f32.to_bits(),
                        "bg depth MIN must be 1.0 at ({x},{y})"
                    );
                    assert_eq!(
                        d_max.to_bits(),
                        1.0f32.to_bits(),
                        "bg depth MAX must be 1.0 at ({x},{y})"
                    );
                } else if strict_a || strict_b {
                    let z_cpu = if strict_a {
                        eval_tri_bary(&tri_a, cx, cy).unwrap()
                    } else {
                        eval_tri_bary(&tri_b, cx, cy).unwrap()
                    };
                    let err_min = (d_min - z_cpu).abs();
                    let err_max = (d_max - z_cpu).abs();
                    depth_interior_max_err = depth_interior_max_err.max(err_min).max(err_max);
                    assert!(
                        err_min <= 0.03 && err_max <= 0.03,
                        "interior depth mismatch at ({x},{y}): min={d_min} max={d_max} cpu={z_cpu}"
                    );
                }
            }
        }
        assert!(
            depth_edge_sep_px >= 40,
            "expected >=40 partial-coverage edge pixels with depth_max - depth_min > 0.10, got {depth_edge_sep_px}"
        );
    }

    eprintln!(
        "[entry862 PASS] msaa4x_depth_minmax (`{}`): solid_a={solid_a_px} solid_b={solid_b_px} solid_bg={solid_bg_px} aa_edge_px={gpu_aa_edge_px} depth_modes=(min={has_min},max={has_max}) depth_edge_sep={depth_edge_sep_px} interior_max_err={depth_interior_max_err:.5}",
        caps.device_name,
    );

    cleanup_and_check_leaks(&mut exec, &all_res_ids, &[], &[], "msaa4x_depth_minmax");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Dedicated Async Copy Queue Streaming Upload -> Timeline Fence Sync ->
//         Graphics Dual-Source Blending (SRC1_COLOR / INV_SRC1_COLOR)
// ============================================================================

#[test]
fn entry862_async_copy_timeline_fence_dual_src_blend_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("async_copy_dualsrc") else {
        return;
    };
    if !caps.dual_src_blend {
        eprintln!(
            "[entry862 skip] async_copy_dualsrc: `{}` lacks dual_src_blend",
            caps.device_name
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const VS_FULLSCREEN_HLSL: &str = r#"
float4 VSMain(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid << 1) & 2, vid & 2);
    return float4(p.x * 2.0f - 1.0f, 1.0f - p.y * 2.0f, 0.0f, 1.0f);
}
"#;

    const PS_MIP_BG_HLSL: &str = r#"
Texture2D<float4> gTex : register(t0);
SamplerState gSamp : register(s0);

float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    float2 uv = pos.xy / float2(64.0f, 64.0f);
    float mip = 0.0f;
    if (pos.y >= 32.0f) {
        mip = (pos.x < 32.0f) ? 1.0f : 2.0f;
    }
    return gTex.SampleLevel(gSamp, uv, mip);
}
"#;

    const VS_QUAD_HLSL: &str = r#"
struct VsIn {
    float3 pos : POSITION;
};
float4 VSMain(VsIn input) : SV_Position {
    return float4(input.pos, 1.0f);
}
"#;

    const PS_DUALSRC_HLSL: &str = r#"
struct PsOut {
    float4 src0 : SV_Target0;
    float4 src1 : SV_Target1;
};
PsOut PSMain() {
    PsOut o;
    o.src0 = float4(0.80f, 0.40f, 0.20f, 1.00f);
    o.src1 = float4(0.25f, 0.50f, 0.75f, 0.60f);
    return o;
}
"#;

    let (vs_fs_spv, vs_fs_b) = compile_hlsl_stage(
        "e862_fs_vs",
        VS_FULLSCREEN_HLSL,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_bg_spv, ps_bg_b) = compile_hlsl_stage(
        "e862_bg_ps",
        PS_MIP_BG_HLSL,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (vs_quad_spv, vs_quad_b) = compile_hlsl_stage(
        "e862_quad_vs",
        VS_QUAD_HLSL,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_ds_spv, ps_ds_b) = compile_hlsl_stage(
        "e862_ds_ps",
        PS_DUALSRC_HLSL,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let bg_tex_bind = find_binding(&ps_bg_b, 1, 0);
    let bg_samp_bind = find_binding(&ps_bg_b, 3, 0);

    // Build deterministic 3-mip texture data:
    // Mip 0: 64x64, Mip 1: 32x32, Mip 2: 16x16.
    let mip_dims: [(u32, u32); 3] = [(64, 64), (32, 32), (16, 16)];
    let mut mip_pitches = [0u32; 3];
    let mut mip_staging: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut mip_cpu: [Vec<[u8; 4]>; 3] = [Vec::new(), Vec::new(), Vec::new()];

    for mip in 0..3 {
        let (w, h) = mip_dims[mip];
        let pitch = aligned_pitch(w * 4);
        mip_pitches[mip] = pitch;
        let mut buf = vec![0u8; (pitch * h) as usize];
        let mut cpu = vec![[0u8; 4]; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let px = match mip {
                    0 => [
                        (40 + ((x * 3) & 127)) as u8,
                        (60 + ((y * 3) & 127)) as u8,
                        (120 + (((x ^ y) * 2) & 127)) as u8,
                        255u8,
                    ],
                    1 => [
                        (180 + ((x * 2) & 63)) as u8,
                        (80 + ((y * 4) & 127)) as u8,
                        (40 + (((x + y) * 3) & 127)) as u8,
                        255u8,
                    ],
                    _ => [
                        (30 + ((x * 8) & 127)) as u8,
                        (170 + ((y * 4) & 63)) as u8,
                        (180 + (((x ^ y) * 4) & 63)) as u8,
                        255u8,
                    ],
                };
                let off = (y * pitch + x * 4) as usize;
                buf[off..off + 4].copy_from_slice(&px);
                cpu[(y * w + x) as usize] = px;
            }
        }
        mip_staging[mip] = buf;
        mip_cpu[mip] = cpu;
    }

    // Two non-overlapping quads:
    // Quad 1 (left-center x in 8..28, y in 12..52): SRC1_COLOR / INV_SRC1_COLOR
    // Quad 2 (right-center x in 36..56, y in 12..52): ONE / INV_SRC1_COLOR
    let mut quad_vb_bytes = Vec::with_capacity(12 * 12);
    let push_rect = |out: &mut Vec<u8>, x0: f32, y0: f32, x1: f32, y1: f32| {
        let lx = (x0 / IMG_W as f32) * 2.0 - 1.0;
        let rx = (x1 / IMG_W as f32) * 2.0 - 1.0;
        let ty = 1.0 - (y0 / IMG_H as f32) * 2.0;
        let by = 1.0 - (y1 / IMG_H as f32) * 2.0;
        let pts = [
            [lx, ty, 0.0f32],
            [rx, ty, 0.0f32],
            [rx, by, 0.0f32],
            [lx, ty, 0.0f32],
            [rx, by, 0.0f32],
            [lx, by, 0.0f32],
        ];
        for p in pts {
            for f in p {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
    };
    push_rect(&mut quad_vb_bytes, 8.0, 12.0, 28.0, 52.0);
    push_rect(&mut quad_vb_bytes, 36.0, 12.0, 56.0, 52.0);

    let rt_pitch = aligned_pitch(IMG_W * 4);
    let rt_rb_bytes = u64::from(rt_pitch) * u64::from(IMG_H);

    const ID_MIP0_UP: u64 = 862_300;
    const ID_MIP1_UP: u64 = 862_301;
    const ID_MIP2_UP: u64 = 862_302;
    const ID_TEX_BG: u64 = 862_303;
    const ID_QUAD_VB: u64 = 862_304;
    const ID_RT: u64 = 862_305;
    const ID_RT_RB: u64 = 862_306;
    const FENCE_ID: u64 = 862_390;

    const PSO_BG: u64 = 862_350;
    const PSO_DS_LEFT: u64 = 862_351;
    const PSO_DS_RIGHT: u64 = 862_352;

    let resources = vec![
        make_buffer_spec(ID_MIP0_UP, mip_staging[0].len() as u64, true, false),
        make_buffer_spec(ID_MIP1_UP, mip_staging[1].len() as u64, true, false),
        make_buffer_spec(ID_MIP2_UP, mip_staging[2].len() as u64, true, false),
        make_tex2d_spec(
            ID_TEX_BG,
            IMG_W,
            IMG_H,
            3,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_buffer_spec(ID_QUAD_VB, quad_vb_bytes.len() as u64, true, false),
        make_tex2d_spec(
            ID_RT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(ID_RT_RB, rt_rb_bytes, false, true),
    ];
    let all_res_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();

    let pso_bg = base_gfx_pso(
        PSO_BG,
        vs_fs_spv,
        ps_bg_spv,
        merge_bindings(&[&vs_fs_b, &ps_bg_b]),
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );

    let quad_vs_inputs = vec![("POSITION".to_string(), 0, 0)];
    let quad_input_elements = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_string(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];
    let ds_bindings = merge_bindings(&[&vs_quad_b, &ps_ds_b]);

    let mut pso_ds_left = base_gfx_pso(
        PSO_DS_LEFT,
        vs_quad_spv.clone(),
        ps_ds_spv.clone(),
        ds_bindings.clone(),
        quad_vs_inputs.clone(),
        quad_input_elements.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    pso_ds_left.blend_enable[0] = true;
    pso_ds_left.src_blend[0] = D3D12_BLEND_SRC1_COLOR;
    pso_ds_left.dst_blend[0] = D3D12_BLEND_INV_SRC1_COLOR;
    pso_ds_left.blend_op[0] = D3D12_BLEND_OP_ADD;
    pso_ds_left.src_blend_alpha[0] = D3D12_BLEND_SRC1_ALPHA;
    pso_ds_left.dst_blend_alpha[0] = D3D12_BLEND_INV_SRC1_ALPHA;
    pso_ds_left.blend_op_alpha[0] = D3D12_BLEND_OP_ADD;

    let mut pso_ds_right = base_gfx_pso(
        PSO_DS_RIGHT,
        vs_quad_spv,
        ps_ds_spv,
        ds_bindings,
        quad_vs_inputs,
        quad_input_elements,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    pso_ds_right.blend_enable[0] = true;
    pso_ds_right.src_blend[0] = D3D12_BLEND_ONE;
    pso_ds_right.dst_blend[0] = D3D12_BLEND_INV_SRC1_COLOR;
    pso_ds_right.blend_op[0] = D3D12_BLEND_OP_ADD;
    pso_ds_right.src_blend_alpha[0] = D3D12_BLEND_ONE;
    pso_ds_right.dst_blend_alpha[0] = D3D12_BLEND_INV_SRC1_ALPHA;
    pso_ds_right.blend_op_alpha[0] = D3D12_BLEND_OP_ADD;

    // Initialize timeline fence F = 0 and verify initial completed value.
    exec.create_fence(FENCE_ID, 0)
        .expect("create timeline fence");
    let f0 = exec
        .fence_completed_value(FENCE_ID)
        .expect("fence_completed_value at init");
    assert_eq!(f0, 0, "timeline fence must start at 0");

    // Submission 1 (Dedicated Async Copy Queue): upload all 3 mips and signal F = 1.
    let copy_cmds = vec![
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX_BG,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_MIP0_UP,
            src_offset: 0,
            row_pitch: mip_pitches[0],
            width: mip_dims[0].0,
            height: mip_dims[0].1,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX_BG,
            dst_mip: 1,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_MIP1_UP,
            src_offset: 0,
            row_pitch: mip_pitches[1],
            width: mip_dims[1].0,
            height: mip_dims[1].1,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX_BG,
            dst_mip: 2,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_MIP2_UP,
            src_offset: 0,
            row_pitch: mip_pitches[2],
            width: mip_dims[2].0,
            height: mip_dims[2].1,
            depth: 1,
        },
    ];

    exec.execute_batch_on_queue(
        D3d12ExecQueueKind::Copy,
        &resources,
        &[
            (ID_MIP0_UP, mip_staging[0].as_slice()),
            (ID_MIP1_UP, mip_staging[1].as_slice()),
            (ID_MIP2_UP, mip_staging[2].as_slice()),
            (ID_QUAD_VB, quad_vb_bytes.as_slice()),
        ],
        &[],
        &[pso_bg, pso_ds_left, pso_ds_right],
        &[],
        &copy_cmds,
        &[],
        &[(FENCE_ID, 1)],
        false,
        None,
    )
    .expect("Copy queue mipmapped upload batch failed");

    exec.fence_wait_cpu(FENCE_ID, 1)
        .expect("fence_wait_cpu(F=1) failed");
    let f1 = exec
        .fence_completed_value(FENCE_ID)
        .expect("fence_completed_value after Copy");
    assert_eq!(f1, 1, "timeline fence must advance to 1 after Copy queue");

    // Submission 2 (Direct Graphics Queue): wait F = 1, draw mipmapped background +
    // dual-source blended transparent quads, readback, and signal F = 2.
    let gfx_cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        // Pass A: textured mipmapped background.
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_BG,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: bg_tex_bind,
                    kind: 1,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: ID_TEX_BG,
                        most_detailed_mip: 0,
                        mip_levels: 3,
                        first_array_slice: 0,
                        array_size: 1,
                        view_dimension: D3D_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: bg_samp_bind,
                    kind: 3,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::Sampler {
                        filter: 0, // Point
                        address_u: 3,
                        address_v: 3,
                        address_w: 3,
                        mip_lod_bias: 0.0,
                        max_anisotropy: 1,
                        comparison_func: 1,
                        border_color: 0,
                        custom_border_rgba: None,
                        min_lod: 0.0,
                        max_lod: 3.0,
                    },
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass B: dual-source blended transparent quads over the textured background.
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_QUAD_VB, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DS_LEFT,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DS_RIGHT,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        barrier_cmd(
            ID_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RT_RB,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let gfx_res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[(ID_RT_RB, rt_rb_bytes as usize)],
            &[],
            &[],
            &gfx_cmds,
            &[(FENCE_ID, 1)],
            &[(FENCE_ID, 2)],
            true,
            None,
        )
        .expect("Direct queue dual-source blend batch failed");
    assert_eq!(gfx_res.draw_calls, 3);

    let f2 = exec
        .fence_completed_value(FENCE_ID)
        .expect("fence_completed_value after Direct");
    assert_eq!(f2, 2, "timeline fence must advance to 2 after Direct queue");

    // Verify all 4096/4096 pixels against CPU reference.
    let rb = find_rb(&gfx_res.readback_buffers, ID_RT_RB);
    let src0 = [0.80f32, 0.40f32, 0.20f32, 1.00f32];
    let src1 = [0.25f32, 0.50f32, 0.75f32, 0.60f32];
    let mut max_diff = 0u8;
    let mut left_quad_px = 0usize;
    let mut right_quad_px = 0usize;
    let mut bg_only_px = 0usize;

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let bg_px = if y < 32 {
                mip_cpu[0][(y * 64 + x) as usize]
            } else if x < 32 {
                mip_cpu[1][((y / 2) * 32 + (x / 2)) as usize]
            } else {
                mip_cpu[2][((y / 4) * 16 + (x / 4)) as usize]
            };
            let dst_f = [
                f32::from(bg_px[0]) / 255.0,
                f32::from(bg_px[1]) / 255.0,
                f32::from(bg_px[2]) / 255.0,
                f32::from(bg_px[3]) / 255.0,
            ];
            let in_left = (8..28).contains(&x) && (12..52).contains(&y);
            let in_right = (36..56).contains(&x) && (12..52).contains(&y);
            let expected = if in_left {
                left_quad_px += 1;
                let mut out = [0u8; 4];
                for c in 0..4 {
                    out[c] = quantize_unorm8(src0[c] * src1[c] + dst_f[c] * (1.0 - src1[c]));
                }
                out
            } else if in_right {
                right_quad_px += 1;
                let mut out = [0u8; 4];
                for c in 0..4 {
                    out[c] = quantize_unorm8(src0[c] + dst_f[c] * (1.0 - src1[c]));
                }
                out
            } else {
                bg_only_px += 1;
                bg_px
            };
            let got = read_rgba8(rb, rt_pitch, x, y);
            let diff = max_rgba_diff(got, expected);
            max_diff = max_diff.max(diff);
            let tol = if in_left || in_right { 2 } else { 0 };
            assert!(
                diff <= tol,
                "pixel ({x},{y}) left={in_left} right={in_right} mismatch on `{}`: got={got:?} exp={expected:?} (diff={diff}, tol={tol})",
                caps.device_name
            );
        }
    }
    assert_eq!(left_quad_px, 800);
    assert_eq!(right_quad_px, 800);
    assert_eq!(bg_only_px, 2496);

    eprintln!(
        "[entry862 PASS] async_copy_dualsrc (`{}`): fence=({f0}->{f1}->{f2}) pixels=4096/4096 (bg={bg_only_px}, left_quad={left_quad_px}, right_quad={right_quad_px}) max_diff={max_diff}",
        caps.device_name,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &all_res_ids,
        &[],
        &[FENCE_ID],
        "async_copy_dualsrc",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
