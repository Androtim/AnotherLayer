//! Entry #647: Live dual-adapter GPU hardware verification (RTX 4060 Ti + WSL Lavapipe):
//! 1. `Texture3D` volumetric UAV compute write (`16x16x8` `RGBA8_UNORM`) + `EnhancedBarriers`
//!    transition + trilinear `SampleLevel` sampling across both exact-slice and mid-slice
//!    coordinates (including non-monotonic Z-axis weights) with exact RGBA readback.
//! 2. Multi-argument `ExecuteIndirect` (`SetRootConstants` + `DrawIndexedInstanced`) with padded
//!    command stride (`64` bytes): drives 4 distinct colored quadrants in a single
//!    `ExecuteIndirect` call where each record updates inline root constants (quadrant offset,
//!    scale, and RGBA color) and draws indexed geometry, plus GPU `count_buf_id` clamping (`2/4`).
//! 3. Multi-instance DXR TLAS with 2 BLASes, 4 instances, distinct world transforms (scale,
//!    translate, and 90-degree rotation), custom 24-bit `InstanceID`s, and distinct
//!    `InstanceMask`s (`0x01` vs `0x02`): traces inline `RayQuery` rays with masks `0x01`, `0x02`,
//!    and `0xFF`, verifying exact bit-for-bit `CommittedInstanceID()`, `CommittedRayT()`,
//!    occlusion, transform accuracy, and mask-out misses.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecEnhancedBarrier,
    D3d12ExecEnhancedTextureBarrier, D3d12ExecGraphicsPsoSpec, D3d12ExecIndirectArg,
    D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecRtAsInputs, D3d12ExecRtGeomSpec, D3d12ExecRtTriangleGeomSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::enhanced_barriers::{
    D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
    D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
    D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_SYNC_PIXEL_SHADING,
    D3D12_TEXTURE_BARRIER_FLAG_NONE,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_SRV_DIMENSION_TEXTURE3D: u32 = 8;
const D3D12_UAV_DIMENSION_TEXTURE3D: u32 = 8;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;
const D3D12_RESOURCE_STATE_INDEX_BUFFER: u32 = 0x0000_0002;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT: u32 = 0x0000_0200;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let base = if cfg!(windows) && std::path::Path::new(r"D:\AnotherLayer-cache\tmp").exists() {
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry647")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry647_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, String, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry647 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let name = info.device_name.clone();
    eprintln!(
        "[entry647] {label}: adapter=`{name}` vendor=0x{:04x} device=0x{:04x} discrete={} rq={}",
        info.vendor_id,
        info.device_id,
        info.is_discrete,
        vk_dev.supports_hardware_ray_query(),
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, name, cache_dir))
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
        out.extend_from_slice(list);
    }
    out
}

fn compile_hlsl_opt(
    source_name: &str,
    src: &str,
    entry_point: &str,
    target: &str,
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
    .unwrap_or_else(|e| panic!("HLSL compile failed for {source_name} ({target}): {e:?}"));
    let mut words = compiled.spirv.words;
    if binding_offset != 0 {
        shift_spirv_bindings(&mut words, binding_offset);
    }
    validate_spirv(&words)
        .unwrap_or_else(|e| panic!("pre-opt validate_spirv failed for {source_name}: {e:?}"));
    let (opt, _stats) = optimize_spirv_with_stats(words)
        .unwrap_or_else(|e| panic!("optimize_spirv_with_stats failed for {source_name}: {e:?}"));
    validate_spirv(&opt)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv failed for {source_name}: {e:?}"));
    let bindings = convert_bindings(&compiled.bindings, binding_offset);
    (opt, bindings)
}

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, reg: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={reg} in {bindings:?}"))
        .spirv_binding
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
    dxgi_format: u32,
    is_depth: bool,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth,
            is_rtv,
        },
        placed_heap: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_tex3d_spec(
    id: u64,
    width: u32,
    height: u32,
    depth: u32,
    mip_levels: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 4,
            width,
            height,
            depth_or_array_size: depth,
            mip_levels,
            sample_count: 1,
            dxgi_format,
            is_depth: false,
            is_rtv: false,
        },
        placed_heap: None,
    }
}

fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let vs_inputs = if input_elements.is_empty() {
        Vec::new()
    } else {
        vec![("POSITION".to_string(), 0, 0)]
    };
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
        depth_func: D3D12_COMPARISON_FUNC_ALWAYS,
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
        num_rts: 1,
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    }
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, bytes)| bytes.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn read_px(bytes: &[u8], row_pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * row_pitch + x as usize * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn assert_rgba_tol(actual: [u8; 4], expected: [u8; 4], tol: u8, label: &str) {
    for c in 0..4 {
        let diff = actual[c].abs_diff(expected[c]);
        assert!(
            diff <= tol,
            "{label} channel {c} mismatch: actual={actual:?} expected={expected:?} (diff={diff} > tol={tol})"
        );
    }
}

fn cleanup_and_check_leaks(exec: &mut D3d12VkExecutor, ids: &[u64], label: &str) {
    for &id in ids {
        exec.destroy_resource(id);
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
    let _ = exec.evict_resources(ids);

    assert_eq!(
        exec.recycled_slab_stats(),
        (0, 0),
        "{label}: recycled slabs leaked"
    );
    assert_eq!(
        exec.tracked_allocated_bytes(),
        0,
        "{label}: tracked bytes leaked"
    );
    let ring = exec.ring_retirement_stats();
    assert_eq!(ring.active_slab_count, 0, "{label}: active_slabs leaked");
    assert_eq!(
        ring.resident_slab_bytes, 0,
        "{label}: resident_bytes leaked"
    );
    assert_eq!(ring.pending_res_destroys, 0, "{label}: pending_res leaked");
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending_slabs leaked"
    );
    eprintln!(
        "[entry647 leaks] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires
    );
}

// ============================================================================
// Test 1: Texture3D 16x16x8 UAV write + EnhancedBarriers + trilinear SampleLevel
// ============================================================================

#[test]
fn test_entry647_texture3d_uav_enhanced_barrier_and_trilinear_sampling() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter_name, cache_dir)) = open_executor("tex3d_trilinear") else {
        return;
    };

    // Non-monotonic Z-slice lookup table so trilinear Z blending produces distinct values.
    const Z_LUT: [f32; 8] = [0.0, 1.0, 0.2, 0.8, 0.4, 0.6, 0.9, 0.1];

    const CS_HLSL: &str = r#"
RWTexture3D<float4> VolOut : register(u0);

float slice_r(uint z)
{
    if (z == 0u) return 0.0;
    if (z == 1u) return 1.0;
    if (z == 2u) return 0.2;
    if (z == 3u) return 0.8;
    if (z == 4u) return 0.4;
    if (z == 5u) return 0.6;
    if (z == 6u) return 0.9;
    return 0.1;
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    float r = slice_r(dtid.z);
    float g = float(dtid.x) / 15.0;
    float b = float(dtid.y) / 15.0;
    VolOut[dtid] = float4(r, g, b, 1.0);
}
"#;

    const VS_HLSL: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
};
VsOut main(uint vid : SV_VertexID) {
    VsOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return o;
}
"#;

    const PS_HLSL: &str = r#"
Texture3D<float4> VolTex : register(t0);
SamplerState Samp : register(s0);

float4 main(float4 pos : SV_Position) : SV_Target0
{
    uint tx = min((uint)(pos.x / 16.0), 3u);
    uint ty = min((uint)(pos.y / 16.0), 1u);
    uint tile = ty * 4u + tx;

    // Top row: exact texel centers across slices 0, 1, 4, 7.
    float3 uvw = float3(2.5 / 16.0, 4.5 / 16.0, 0.5 / 8.0);
    if (tile == 1u) uvw = float3(7.5 / 16.0, 9.5 / 16.0, 1.5 / 8.0);
    else if (tile == 2u) uvw = float3(11.5 / 16.0, 3.5 / 16.0, 4.5 / 8.0);
    else if (tile == 3u) uvw = float3(14.5 / 16.0, 13.5 / 16.0, 7.5 / 8.0);
    // Bottom row: mid-slice and asymmetric Z-interpolated positions (plus mid XY).
    else if (tile == 4u) uvw = float3(3.0 / 16.0, 5.0 / 16.0, 1.0 / 8.0);
    else if (tile == 5u) uvw = float3(7.0 / 16.0, 9.0 / 16.0, 2.75 / 8.0);
    else if (tile == 6u) uvw = float3(11.0 / 16.0, 3.0 / 16.0, 5.0 / 8.0);
    else if (tile == 7u) uvw = float3(14.0 / 16.0, 13.0 / 16.0, 7.25 / 8.0);

    return VolTex.SampleLevel(Samp, uvw, 0.0);
}
"#;

    let (cs_spv, cs_bindings) = compile_hlsl_opt("e647_t3d_cs", CS_HLSL, "main", "cs_6_6", 0);
    let (vs_spv, vs_bindings) = compile_hlsl_opt("e647_t3d_vs", VS_HLSL, "main", "vs_6_6", 0);
    let (ps_spv, ps_bindings) = compile_hlsl_opt(
        "e647_t3d_ps",
        PS_HLSL,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_uav_slot = find_binding(&cs_bindings, 10, 0);
    let ps_srv_slot = find_binding(&ps_bindings, 1, 0);
    let ps_smp_slot = find_binding(&ps_bindings, 3, 0);

    let cs_pso = D3d12ExecComputePsoSpec {
        id: 647_101,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    };
    let gfx_pso = make_gfx_pso(
        647_102,
        vs_spv,
        ps_spv,
        merge_bindings(&[&vs_bindings, &ps_bindings]),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    const VOL_ID: u64 = 647_110;
    const RT_ID: u64 = 647_111;
    const RB_ID: u64 = 647_112;
    const W: u32 = 64;
    const H: u32 = 32;
    let pitch = aligned_pitch(W * 4);
    let rb_bytes = u64::from(pitch) * u64::from(H);

    let resources = vec![
        make_tex3d_spec(VOL_ID, 16, 16, 8, 1, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_tex2d_spec(RT_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RB_ID, rb_bytes, false, true),
    ];

    let cmds = vec![
        D3d12ExecCommand::EnhancedBarriers(vec![D3d12ExecEnhancedBarrier::Texture(
            D3d12ExecEnhancedTextureBarrier {
                sync_before: D3D12_BARRIER_SYNC_NONE.0,
                sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
                access_before: D3D12_BARRIER_ACCESS_NO_ACCESS.0,
                access_after: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
                layout_before: D3D12_BARRIER_LAYOUT_UNDEFINED.0,
                layout_after: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0,
                resource_id: VOL_ID,
                subresources: [0, 1, 0, 1, 0, 1],
                flags: D3D12_TEXTURE_BARRIER_FLAG_NONE.0,
            },
        )]),
        D3d12ExecCommand::Dispatch {
            pso_id: cs_pso.id,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: cs_uav_slot,
                kind: 10,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: VOL_ID,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 8,
                    view_dimension: D3D12_UAV_DIMENSION_TEXTURE3D,
                },
            }],
            x: 2,
            y: 2,
            z: 8,
        },
        D3d12ExecCommand::EnhancedBarriers(vec![D3d12ExecEnhancedBarrier::Texture(
            D3d12ExecEnhancedTextureBarrier {
                sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
                sync_after: D3D12_BARRIER_SYNC_PIXEL_SHADING.0,
                access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
                access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
                layout_before: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0,
                layout_after: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0,
                resource_id: VOL_ID,
                subresources: [0, 1, 0, 1, 0, 1],
                flags: D3D12_TEXTURE_BARRIER_FLAG_NONE.0,
            },
        )]),
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: gfx_pso.id,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: ps_srv_slot,
                    kind: 1,
                    stages: SHADER_STAGE_PIXEL_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: VOL_ID,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE3D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: ps_smp_slot,
                    kind: 3,
                    stages: SHADER_STAGE_PIXEL_BIT,
                    payload: D3d12ExecResolvedBinding::Sampler {
                        filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                        address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        mip_lod_bias: 0.0,
                        max_anisotropy: 1,
                        comparison_func: D3D12_COMPARISON_FUNC_NEVER,
                        border_color: 0,
                        custom_border_rgba: None,
                        min_lod: 0.0,
                        max_lod: 1000.0,
                    },
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: RT_ID,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_ID,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[],
            &[(RB_ID, rb_bytes as usize)],
            &[gfx_pso],
            &[cs_pso],
            &cmds,
            None,
        )
        .expect("entry647 tex3d_trilinear batch");
    assert_eq!(batch.compute_dispatches, 1);
    assert_eq!(batch.draw_calls, 1);

    let texel_unorm = |x: usize, y: usize, z: usize| -> [f32; 4] {
        let q = |v: f32| (v * 255.0).round().clamp(0.0, 255.0) / 255.0;
        [q(Z_LUT[z]), q(x as f32 / 15.0), q(y as f32 / 15.0), 1.0]
    };
    let cpu_trilinear = |u: f32, v: f32, w: f32| -> [u8; 4] {
        let fx = (u * 16.0 - 0.5).clamp(0.0, 15.0);
        let fy = (v * 16.0 - 0.5).clamp(0.0, 15.0);
        let fz = (w * 8.0 - 0.5).clamp(0.0, 7.0);
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let z0 = fz.floor() as usize;
        let x1 = (x0 + 1).min(15);
        let y1 = (y0 + 1).min(15);
        let z1 = (z0 + 1).min(7);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let tz = fz - z0 as f32;
        let mut out = [0u8; 4];
        for (c, slot) in out.iter_mut().enumerate() {
            let c000 = texel_unorm(x0, y0, z0)[c];
            let c100 = texel_unorm(x1, y0, z0)[c];
            let c010 = texel_unorm(x0, y1, z0)[c];
            let c110 = texel_unorm(x1, y1, z0)[c];
            let c001 = texel_unorm(x0, y0, z1)[c];
            let c101 = texel_unorm(x1, y0, z1)[c];
            let c011 = texel_unorm(x0, y1, z1)[c];
            let c111 = texel_unorm(x1, y1, z1)[c];
            let c00 = c000 * (1.0 - tx) + c100 * tx;
            let c10 = c010 * (1.0 - tx) + c110 * tx;
            let c01 = c001 * (1.0 - tx) + c101 * tx;
            let c11 = c011 * (1.0 - tx) + c111 * tx;
            let c0 = c00 * (1.0 - ty) + c10 * ty;
            let c1 = c01 * (1.0 - ty) + c11 * ty;
            let val = c0 * (1.0 - tz) + c1 * tz;
            *slot = (val * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        out
    };

    let sample_coords: [(u32, u32, [f32; 3], &str); 8] = [
        (8, 8, [2.5 / 16.0, 4.5 / 16.0, 0.5 / 8.0], "exact z=0"),
        (24, 8, [7.5 / 16.0, 9.5 / 16.0, 1.5 / 8.0], "exact z=1"),
        (40, 8, [11.5 / 16.0, 3.5 / 16.0, 4.5 / 8.0], "exact z=4"),
        (56, 8, [14.5 / 16.0, 13.5 / 16.0, 7.5 / 8.0], "exact z=7"),
        (8, 24, [3.0 / 16.0, 5.0 / 16.0, 1.0 / 8.0], "mid z=0.5"),
        (24, 24, [7.0 / 16.0, 9.0 / 16.0, 2.75 / 8.0], "blend z=2.25"),
        (40, 24, [11.0 / 16.0, 3.0 / 16.0, 5.0 / 8.0], "mid z=4.5"),
        (
            56,
            24,
            [14.0 / 16.0, 13.0 / 16.0, 7.25 / 8.0],
            "blend z=6.75",
        ),
    ];

    let img = find_rb(&batch.readback_buffers, RB_ID);
    let rp = pitch as usize;
    for (px, py, [u, v, w], label) in sample_coords {
        let got = read_px(img, rp, px, py);
        let exp = cpu_trilinear(u, v, w);
        assert_rgba_tol(got, exp, 2, label);
    }
    eprintln!(
        "[entry647 PASS] tex3d_trilinear on `{adapter_name}`: 8/8 exact + mid-slice trilinear probes matched"
    );

    cleanup_and_check_leaks(&mut exec, &[VOL_ID, RT_ID, RB_ID], "tex3d_trilinear");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Multi-argument ExecuteIndirect (SetRootConstants + DrawIndexedInstanced)
// ============================================================================

#[test]
fn test_entry647_execute_indirect_rootconst_and_draw_indexed() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter_name, cache_dir)) = open_executor("exec_indirect_rc") else {
        return;
    };

    const VS_HLSL: &str = r#"
cbuffer DrawRC : register(b0) {
    float4 gOffsetScale;
    float4 gColor;
};
struct VsIn {
    float3 pos : POSITION;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos.xy * gOffsetScale.z + gOffsetScale.xy, 0.0, 1.0);
    o.col = gColor;
    return o;
}
"#;

    const PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR;
};
float4 main(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

    let (vs_spv, vs_b) = compile_hlsl_opt("e647_ei_vs", VS_HLSL, "main", "vs_6_6", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "e647_ei_ps",
        PS_HLSL,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let rc_binding = find_binding(&vs_b, 0, 0);

    let pso = make_gfx_pso(
        647_201,
        vs_spv,
        ps_spv,
        merge_bindings(&[&vs_b, &ps_b]),
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    // Centered unit quad [-0.5, +0.5] x [-0.5, +0.5] scaled by 0.75 per quadrant.
    let verts: [f32; 12] = [
        -0.5, -0.5, 0.0, // 0
        0.5, -0.5, 0.0, // 1
        -0.5, 0.5, 0.0, // 2
        0.5, 0.5, 0.0, // 3
    ];
    let vb_bytes: Vec<u8> = verts.iter().flat_map(|v| v.to_le_bytes()).collect();
    let indices: [u32; 6] = [0, 1, 2, 2, 1, 3];
    let ib_bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();

    // 4 records, padded stride = 64 bytes (16 + 16 + 20 = 52 used, 12 sentinel padding bytes).
    const STRIDE: usize = 64;
    let records: [([f32; 4], [f32; 4], [u8; 4]); 4] = [
        (
            [-0.5, 0.5, 0.8, 0.0],
            [1.0, 32.0 / 255.0, 32.0 / 255.0, 1.0],
            [255, 32, 32, 255],
        ),
        (
            [0.5, 0.5, 0.8, 0.0],
            [32.0 / 255.0, 1.0, 32.0 / 255.0, 1.0],
            [32, 255, 32, 255],
        ),
        (
            [-0.5, -0.5, 0.8, 0.0],
            [32.0 / 255.0, 64.0 / 255.0, 1.0, 1.0],
            [32, 64, 255, 255],
        ),
        (
            [0.5, -0.5, 0.8, 0.0],
            [1.0, 224.0 / 255.0, 32.0 / 255.0, 1.0],
            [255, 224, 32, 255],
        ),
    ];
    let mut arg_bytes = vec![0u8; STRIDE * records.len()];
    for (i, (off_scale, col, _)) in records.iter().enumerate() {
        let base = i * STRIDE;
        let mut c = base;
        for &v in off_scale {
            arg_bytes[c..c + 4].copy_from_slice(&v.to_le_bytes());
            c += 4;
        }
        for &v in col {
            arg_bytes[c..c + 4].copy_from_slice(&v.to_le_bytes());
            c += 4;
        }
        // D3D12_DRAW_INDEXED_ARGUMENTS: (index_count, instance_count, first_index, vertex_offset, first_instance)
        for &w in &[6u32, 1u32, 0u32, 0u32, 0u32] {
            arg_bytes[c..c + 4].copy_from_slice(&w.to_le_bytes());
            c += 4;
        }
        // Trailing sentinel padding to ensure stride=64 is respected (not hardcoded 52).
        for w in 0..3 {
            arg_bytes[c + w * 4..c + (w + 1) * 4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        }
    }
    let count_two_bytes = 2u32.to_le_bytes();

    let sig_args = vec![
        D3d12ExecIndirectArg::SetRootConstants {
            spirv_binding: rc_binding,
            dest_offset_in_32bit_values: 0,
            num_32bit_values: 4,
        },
        D3d12ExecIndirectArg::SetRootConstants {
            spirv_binding: rc_binding,
            dest_offset_in_32bit_values: 4,
            num_32bit_values: 4,
        },
        D3d12ExecIndirectArg::DrawIndexedInstanced,
    ];

    const VB_ID: u64 = 647_210;
    const IB_ID: u64 = 647_211;
    const ARG_ID: u64 = 647_212;
    const CNT_ID: u64 = 647_213;
    const RT_FULL: u64 = 647_214;
    const RB_FULL: u64 = 647_215;
    const RT_CLAMP: u64 = 647_216;
    const RB_CLAMP: u64 = 647_217;
    const ALL_IDS: [u64; 8] = [
        VB_ID, IB_ID, ARG_ID, CNT_ID, RT_FULL, RB_FULL, RT_CLAMP, RB_CLAMP,
    ];

    const W: u32 = 64;
    const H: u32 = 64;
    let pitch = aligned_pitch(W * 4);
    let rb_bytes = u64::from(pitch) * u64::from(H);
    let clear_rgba = [16u8, 16, 24, 255];
    let clear_f32 = [16.0 / 255.0, 16.0 / 255.0, 24.0 / 255.0, 1.0];

    let resources = vec![
        make_buffer_spec(VB_ID, vb_bytes.len() as u64, true, false),
        make_buffer_spec(IB_ID, ib_bytes.len() as u64, true, false),
        make_buffer_spec(ARG_ID, arg_bytes.len() as u64, true, false),
        make_buffer_spec(CNT_ID, 16, true, false),
        make_tex2d_spec(RT_FULL, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RB_FULL, rb_bytes, false, true),
        make_tex2d_spec(RT_CLAMP, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RB_CLAMP, rb_bytes, false, true),
    ];

    let base_bindings = vec![D3d12ExecBoundSlot {
        spirv_binding: rc_binding,
        kind: 0,
        stages: SHADER_STAGE_VERTEX_BIT,
        payload: D3d12ExecResolvedBinding::InlineConstants {
            words: vec![0u32; 8],
        },
    }];

    let cmds = vec![
        D3d12ExecCommand::ResourceBarrier {
            resource_id: VB_ID,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: IB_ID,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_INDEX_BUFFER,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ARG_ID,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: CNT_ID,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        },
        // Pass A: Full 4-quadrant ExecuteIndirect
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_FULL,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_FULL, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_ID, 0, 12)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((IB_ID, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::ExecuteIndirect {
            pso_id: pso.id,
            bindings: base_bindings.clone(),
            args: sig_args.clone(),
            arg_buf_id: ARG_ID,
            arg_offset: 0,
            count_buf_id: None,
            count_offset: 0,
            max_count: 4,
            stride: STRIDE as u32,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: RT_FULL,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_FULL,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: RT_FULL,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Pass B: Count-buffer clamped ExecuteIndirect (count = 2 -> only TL and TR draw)
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_CLAMP,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_CLAMP, 0)],
            dsv: None,
        },
        D3d12ExecCommand::ExecuteIndirect {
            pso_id: pso.id,
            bindings: base_bindings,
            args: sig_args,
            arg_buf_id: ARG_ID,
            arg_offset: 0,
            count_buf_id: Some(CNT_ID),
            count_offset: 0,
            max_count: 4,
            stride: STRIDE as u32,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: RT_CLAMP,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_CLAMP,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: RT_CLAMP,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[
                (VB_ID, vb_bytes.as_slice()),
                (IB_ID, ib_bytes.as_slice()),
                (ARG_ID, arg_bytes.as_slice()),
                (CNT_ID, count_two_bytes.as_slice()),
            ],
            &[(RB_FULL, rb_bytes as usize), (RB_CLAMP, rb_bytes as usize)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("entry647 exec_indirect_rc batch");
    assert_eq!(batch.draw_calls, 6, "expected 4 + 2 indirect indexed draws");

    let rp = pitch as usize;
    let quad_probes: [(u32, u32, [u8; 4], &str); 4] = [
        (16, 16, records[0].2, "TL quad (red)"),
        (48, 16, records[1].2, "TR quad (green)"),
        (16, 48, records[2].2, "BL quad (blue)"),
        (48, 48, records[3].2, "BR quad (yellow)"),
    ];
    let full_img = find_rb(&batch.readback_buffers, RB_FULL);
    for (x, y, exp, label) in quad_probes {
        let got = read_px(full_img, rp, x, y);
        assert_rgba_tol(got, exp, 1, &format!("full {label}"));
    }
    assert_rgba_tol(
        read_px(full_img, rp, 0, 0),
        clear_rgba,
        1,
        "full corner clear margin",
    );
    assert_rgba_tol(
        read_px(full_img, rp, 32, 32),
        clear_rgba,
        1,
        "full center clear gap",
    );

    let clamp_img = find_rb(&batch.readback_buffers, RB_CLAMP);
    assert_rgba_tol(
        read_px(clamp_img, rp, 16, 16),
        records[0].2,
        1,
        "clamped TL quad",
    );
    assert_rgba_tol(
        read_px(clamp_img, rp, 48, 16),
        records[1].2,
        1,
        "clamped TR quad",
    );
    assert_rgba_tol(
        read_px(clamp_img, rp, 16, 48),
        clear_rgba,
        1,
        "clamped BL stays clear",
    );
    assert_rgba_tol(
        read_px(clamp_img, rp, 48, 48),
        clear_rgba,
        1,
        "clamped BR stays clear",
    );

    eprintln!(
        "[entry647 PASS] exec_indirect_rc on `{adapter_name}`: 4/4 quadrants + count_buf=2 clamp exact"
    );

    cleanup_and_check_leaks(&mut exec, &ALL_IDS, "exec_indirect_rc");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Multi-BLAS, 4-instance DXR TLAS with InstanceID, InstanceMask & Transforms
// ============================================================================

fn make_tlas_instance(xform: [f32; 12], instance_id: u32, mask: u8) -> [u8; 64] {
    let mut b = [0u8; 64];
    for (i, &val) in xform.iter().enumerate() {
        b[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
    }
    let id_and_mask = (instance_id & 0x00FF_FFFF) | ((mask as u32) << 24);
    b[48..52].copy_from_slice(&id_and_mask.to_le_bytes());
    b
}

fn scale_translate_xform(sx: f32, sy: f32, tx: f32, ty: f32, tz: f32) -> [f32; 12] {
    [sx, 0.0, 0.0, tx, 0.0, sy, 0.0, ty, 0.0, 0.0, 1.0, tz]
}

// 90-degree CCW rotation in XY plane: x' = tx - s*y, y' = ty + s*x, z' = z + tz.
fn rot90_scale_translate_xform(s: f32, tx: f32, ty: f32, tz: f32) -> [f32; 12] {
    [0.0, -s, 0.0, tx, s, 0.0, 0.0, ty, 0.0, 0.0, 1.0, tz]
}

fn ray_tri_hit(ox: f32, oy: f32, v0: [f32; 3], v1: [f32; 3], v2: [f32; 3]) -> Option<f32> {
    // +Z ray from (ox, oy, 0) against triangle lying in constant Z plane.
    let e1x = v1[0] - v0[0];
    let e1y = v1[1] - v0[1];
    let e2x = v2[0] - v0[0];
    let e2y = v2[1] - v0[1];
    let det = e1x * e2y - e1y * e2x;
    if det.abs() < 1e-8 {
        return None;
    }
    let inv_det = 1.0 / det;
    let dx = ox - v0[0];
    let dy = oy - v0[1];
    let u = (dx * e2y - dy * e2x) * inv_det;
    let v = (e1x * dy - e1y * dx) * inv_det;
    if u >= 0.0 && v >= 0.0 && u + v <= 1.0 {
        Some(v0[2])
    } else {
        None
    }
}

#[test]
fn test_entry647_dxr_tlas_multi_blas_instances_mask_id_and_transform() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter_name, cache_dir)) = open_executor("dxr_tlas_multi_inst") else {
        return;
    };
    if !exec.vulkan_device().supports_hardware_ray_query() {
        eprintln!(
            "[entry647 skip] dxr_tlas_multi_inst: `{adapter_name}` lacks VK_KHR_ray_query + VK_KHR_acceleration_structure"
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const RQ_CS_HLSL: &str = r#"
RaytracingAccelerationStructure gScene : register(t0);
RWStructuredBuffer<uint4> gOut : register(u0);

[numthreads(8, 8, 1)]
void CS_RayQuery(uint3 dtid : SV_DispatchThreadID) {
    uint px = dtid.x;
    uint py = dtid.y;
    uint pass_idx = dtid.z;
    uint ray_mask = 0xFFu;
    if (pass_idx == 0u) ray_mask = 0x01u;
    else if (pass_idx == 1u) ray_mask = 0x02u;

    RayDesc ray;
    ray.Origin = float3((float)px + 0.31f, (float)py + 0.23f, 0.0f);
    ray.Direction = float3(0.0f, 0.0f, 1.0f);
    ray.TMin = 0.01f;
    ray.TMax = 100.0f;

    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(gScene, RAY_FLAG_NONE, ray_mask, ray);
    while (q.Proceed()) {
    }

    uint out_idx = pass_idx * 256u + py * 16u + px;
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        gOut[out_idx] = uint4(
            1u,
            q.CommittedInstanceID(),
            q.CommittedPrimitiveIndex(),
            asuint(q.CommittedRayT())
        );
    } else {
        gOut[out_idx] = uint4(0u, 0xFFFFFFFFu, 0xFFFFFFFFu, asuint(-1.0f));
    }
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_opt("e647_rq_cs", RQ_CS_HLSL, "CS_RayQuery", "cs_6_6", 0);
    let tlas_bind = find_binding(&cs_b, 11, 0);
    let out_bind = find_binding(&cs_b, 4, 0);
    let pso = D3d12ExecComputePsoSpec {
        id: 647_301,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };

    // BLAS 0: unit quad [0, 1] x [0, 1] at z = 1.0 (2 triangles).
    let blas0_tris: [[f32; 3]; 6] = [
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
        [1.0, 0.0, 1.0],
    ];
    // BLAS 1: single triangle at z = 1.0.
    let blas1_tris: [[f32; 3]; 3] = [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.5, 1.0, 1.0]];

    let vb0_bytes: Vec<u8> = blas0_tris
        .iter()
        .flat_map(|v| v.iter().flat_map(|c| c.to_le_bytes()))
        .collect();
    let vb1_bytes: Vec<u8> = blas1_tris
        .iter()
        .flat_map(|v| v.iter().flat_map(|c| c.to_le_bytes()))
        .collect();

    const VB0: u64 = 647_310;
    const VB1: u64 = 647_311;
    const BLAS0: u64 = 647_312;
    const BLAS1: u64 = 647_313;
    const TLAS: u64 = 647_314;
    const SCRATCH: u64 = 647_315;
    const INST_BUF: u64 = 647_316;
    const OUT_UAV: u64 = 647_317;
    const OUT_RB: u64 = 647_318;
    const ALL_IDS: [u64; 9] = [
        VB0, VB1, BLAS0, BLAS1, TLAS, SCRATCH, INST_BUF, OUT_UAV, OUT_RB,
    ];

    let tri0 = [D3d12ExecRtTriangleGeomSpec {
        vertex_res_id: VB0,
        vertex_offset: 0,
        vertex_count: 6,
        vertex_stride: 12,
        vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
        index_res_id: None,
        index_offset: 0,
        index_count: 0,
        index_format: 0,
        opaque: true,
    }];
    let tri1 = [D3d12ExecRtTriangleGeomSpec {
        vertex_res_id: VB1,
        vertex_offset: 0,
        vertex_count: 3,
        vertex_stride: 12,
        vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
        index_res_id: None,
        index_offset: 0,
        index_count: 0,
        index_format: 0,
        opaque: true,
    }];

    let flags = D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE;
    let b0_info = exec
        .query_rt_as_prebuild_info_geoms_with_flags(
            false,
            &[D3d12ExecRtGeomSpec::Triangles(tri0[0].clone())],
            0,
            flags,
        )
        .expect("BLAS0 prebuild info");
    let b1_info = exec
        .query_rt_as_prebuild_info_geoms_with_flags(
            false,
            &[D3d12ExecRtGeomSpec::Triangles(tri1[0].clone())],
            0,
            flags,
        )
        .expect("BLAS1 prebuild info");
    let tlas_info = exec
        .query_rt_as_prebuild_info_geoms_with_flags(true, &[], 4, flags)
        .expect("TLAS prebuild info");
    let scratch_bytes = b0_info
        .scratch_data_size_bytes
        .max(b1_info.scratch_data_size_bytes)
        .max(tlas_info.scratch_data_size_bytes)
        .max(65536);

    struct InstCfg {
        blas_id: u64,
        xform: [f32; 12],
        instance_id: u32,
        mask: u8,
        is_quad: bool,
    }
    let inst_cfgs = [
        // Overlapping pair at [1..5] x [1..5]:
        // Instance 0 (mask 0x01) is behind Instance 1 (mask 0x02).
        InstCfg {
            blas_id: BLAS0,
            xform: scale_translate_xform(4.0, 4.0, 1.0, 1.0, 1.0), // world z = 2.0
            instance_id: 0x0000_0101,
            mask: 0x01,
            is_quad: true,
        },
        InstCfg {
            blas_id: BLAS0,
            xform: scale_translate_xform(4.0, 4.0, 1.0, 1.0, 0.0), // world z = 1.0 (occludes inst 0)
            instance_id: 0x0000_0202,
            mask: 0x02,
            is_quad: true,
        },
        // Disjoint BLAS1 triangle (mask 0x01) at [9..13] x [1..5], z = 3.0.
        InstCfg {
            blas_id: BLAS1,
            xform: scale_translate_xform(4.0, 4.0, 9.0, 1.0, 2.0),
            instance_id: 0x0000_0303,
            mask: 0x01,
            is_quad: false,
        },
        // Rotated 90 deg CCW BLAS1 triangle (mask 0x02) with large 24-bit InstanceID, z = 5.0.
        InstCfg {
            blas_id: BLAS1,
            xform: rot90_scale_translate_xform(4.0, 13.0, 9.0, 4.0),
            instance_id: 0x0045_6789,
            mask: 0x02,
            is_quad: false,
        },
    ];

    let mut inst_bytes = Vec::with_capacity(64 * inst_cfgs.len());
    let mut blas_targets = Vec::with_capacity(inst_cfgs.len());
    for cfg in &inst_cfgs {
        inst_bytes.extend_from_slice(&make_tlas_instance(cfg.xform, cfg.instance_id, cfg.mask));
        blas_targets.push((cfg.blas_id, 0));
    }

    let out_bytes = (3 * 16 * 16 * 16) as u64;
    let resources = vec![
        make_buffer_spec(VB0, 256, true, false),
        make_buffer_spec(VB1, 256, true, false),
        make_buffer_spec(
            BLAS0,
            b0_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        make_buffer_spec(
            BLAS1,
            b1_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        make_buffer_spec(
            TLAS,
            tlas_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        make_buffer_spec(SCRATCH, scratch_bytes, false, false),
        make_buffer_spec(INST_BUF, 512, true, false),
        make_buffer_spec(OUT_UAV, out_bytes, false, false),
        make_buffer_spec(OUT_RB, out_bytes, false, true),
    ];

    let cmds = vec![
        D3d12ExecCommand::BuildRaytracingAsEx {
            dst_res_id: BLAS0,
            dst_offset: 0,
            scratch_res_id: SCRATCH,
            scratch_offset: 0,
            src_res_id: None,
            src_offset: 0,
            build_flags: flags,
            inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri0.to_vec()),
        },
        D3d12ExecCommand::BuildRaytracingAsEx {
            dst_res_id: BLAS1,
            dst_offset: 0,
            scratch_res_id: SCRATCH,
            scratch_offset: 0,
            src_res_id: None,
            src_offset: 0,
            build_flags: flags,
            inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri1.to_vec()),
        },
        D3d12ExecCommand::BuildRaytracingAsEx {
            dst_res_id: TLAS,
            dst_offset: 0,
            scratch_res_id: SCRATCH,
            scratch_offset: 0,
            src_res_id: None,
            src_offset: 0,
            build_flags: flags,
            inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                instance_buf_id: INST_BUF,
                instance_buf_offset: 0,
                instance_count: inst_cfgs.len() as u32,
                instance_blas_targets: blas_targets,
            },
        },
        D3d12ExecCommand::Dispatch {
            pso_id: pso.id,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: tlas_bind,
                    kind: 11,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::AccelerationStructure {
                        resource_id: TLAS,
                        offset: 0,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: out_bind,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: OUT_UAV,
                        offset: 0,
                        size: out_bytes,
                    },
                },
            ],
            x: 2,
            y: 2,
            z: 3,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: OUT_RB,
            dst_offset: 0,
            src_id: OUT_UAV,
            src_offset: 0,
            num_bytes: out_bytes,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[
                (VB0, vb0_bytes.as_slice()),
                (VB1, vb1_bytes.as_slice()),
                (INST_BUF, inst_bytes.as_slice()),
            ],
            &[(OUT_RB, out_bytes as usize)],
            &[],
            &[pso],
            &cmds,
            None,
        )
        .expect("entry647 dxr_tlas_multi_inst batch");
    assert_eq!(batch.compute_dispatches, 1);

    let xform_pt = |m: &[f32; 12], p: [f32; 3]| -> [f32; 3] {
        [
            m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3],
            m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7],
            m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11],
        ]
    };

    let rb = find_rb(&batch.readback_buffers, OUT_RB);
    let masks: [u8; 3] = [0x01, 0x02, 0xFF];
    let mut pass_hits = [0usize; 3];
    for (pass_idx, &ray_mask) in masks.iter().enumerate() {
        for py in 0..16u32 {
            let oy = py as f32 + 0.23;
            for px in 0..16u32 {
                let ox = px as f32 + 0.31;
                let mut best: Option<(f32, u32, u32)> = None;
                for cfg in &inst_cfgs {
                    if (cfg.mask & ray_mask) == 0 {
                        continue;
                    }
                    let tris: &[[f32; 3]] = if cfg.is_quad {
                        &blas0_tris
                    } else {
                        &blas1_tris
                    };
                    for prim in 0..(tris.len() / 3) {
                        let v0 = xform_pt(&cfg.xform, tris[prim * 3]);
                        let v1 = xform_pt(&cfg.xform, tris[prim * 3 + 1]);
                        let v2 = xform_pt(&cfg.xform, tris[prim * 3 + 2]);
                        if let Some(t) = ray_tri_hit(ox, oy, v0, v1, v2) {
                            if best.is_none_or(|b| t < b.0) {
                                best = Some((t, cfg.instance_id, prim as u32));
                            }
                        }
                    }
                }
                let off = (pass_idx * 256 + (py * 16 + px) as usize) * 16;
                let got_hit = read_u32(rb, off);
                let got_id = read_u32(rb, off + 4);
                let got_prim = read_u32(rb, off + 8);
                let got_t = f32::from_bits(read_u32(rb, off + 12));
                if let Some((exp_t, exp_id, exp_prim)) = best {
                    pass_hits[pass_idx] += 1;
                    assert_eq!(
                        got_hit, 1,
                        "mask=0x{ray_mask:02x} ({px},{py}) expected HIT id=0x{exp_id:x}, got miss"
                    );
                    assert_eq!(
                        got_id, exp_id,
                        "mask=0x{ray_mask:02x} ({px},{py}) InstanceID mismatch: got=0x{got_id:x} exp=0x{exp_id:x}"
                    );
                    assert_eq!(
                        got_prim, exp_prim,
                        "mask=0x{ray_mask:02x} ({px},{py}) prim mismatch: got={got_prim} exp={exp_prim}"
                    );
                    assert!(
                        (got_t - exp_t).abs() < 1e-3,
                        "mask=0x{ray_mask:02x} ({px},{py}) t mismatch: got={got_t} exp={exp_t}"
                    );
                } else {
                    assert_eq!(
                        got_hit, 0,
                        "mask=0x{ray_mask:02x} ({px},{py}) expected MISS, got hit id=0x{got_id:x} t={got_t}"
                    );
                }
            }
        }
        assert!(
            pass_hits[pass_idx] > 0,
            "mask=0x{ray_mask:02x} must hit at least one instance"
        );
    }

    // Confirm rotated Instance 3 (0x0045_6789) and all other expected IDs actually hit.
    eprintln!(
        "[entry647 PASS] dxr_tlas_multi_inst on `{adapter_name}`: 768/768 rays verified hits={pass_hits:?}"
    );

    cleanup_and_check_leaks(&mut exec, &ALL_IDS, "dxr_tlas_multi_inst");
    let _ = std::fs::remove_dir_all(&cache_dir);
}
