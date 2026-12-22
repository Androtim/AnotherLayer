//! Entry #564: Live dual-adapter GPU E2E suite (RTX 4060 Ti + WSL Mesa Lavapipe) verifying:
//! 1. `cs_6_6` workgroup (`groupshared`) and storage-buffer (`RWStructuredBuffer`) atomics
//!    (`InterlockedAdd`, `InterlockedMin`, `InterlockedMax`, `InterlockedAnd`, `InterlockedOr`,
//!    `InterlockedXor`, `InterlockedExchange`, `InterlockedCompareExchange`) plus subgroup ops
//!    (`WaveActiveAllTrue`, `WaveActiveAnyTrue`, `WaveActiveSum`, `WaveActiveBitAnd`,
//!    `WaveActiveBitOr`, `WaveActiveBitXor`, `WavePrefixSum`) across 64 lanes.
//! 2. `ps_6_6` mipmap image operands (`SampleLevel`, `SampleGrad`, `SampleBias`, and integer
//!    `ConstOffset` `int2(1, 0)` / `int2(0, 1)`) on a 4-mip `16x16` `RGBA8_UNORM` sentinel texture.
//! 3. 16 distinct graphics/compute PSO variants compiled and executed on a cold executor,
//!    persisted with `save_pipeline_cache_atomic` (via `flush_pipeline_cache`), loaded back into a
//!    fresh warm `D3d12VkExecutor` with bit-exact output parity across all 16 PSOs, and stressed
//!    across 24 create/render/retire cycles verifying zero leaked resources and zero steady-state
//!    VRAM growth.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CULL_MODE_BACK: u32 = 3;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry564")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry564_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor_at_dir(label: &str, cache_dir: &Path) -> Option<(D3d12VkExecutor, String)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry564 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let name = info.device_name.clone();
    eprintln!(
        "[entry564] {label}: adapter=`{name}` vendor=0x{:04x} device=0x{:04x} discrete={}",
        info.vendor_id, info.device_id, info.is_discrete,
    );
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, name))
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, String, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let (exec, name) = open_executor_at_dir(label, &cache_dir)?;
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
    let (opt1, _stats) = optimize_spirv_with_stats(words)
        .unwrap_or_else(|e| panic!("optimize_spirv_with_stats failed for {source_name}: {e:?}"));
    validate_spirv(&opt1)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv failed for {source_name}: {e:?}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone()).unwrap_or_else(|e| {
        panic!("second optimize_spirv_with_stats failed for {source_name}: {e:?}")
    });
    assert_eq!(opt1, opt2, "{source_name}: optimizer must be idempotent");
    let bindings = convert_bindings(&compiled.bindings, binding_offset);
    (opt1, bindings)
}

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, reg: u32, space: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg && b.space == space)
        .unwrap_or_else(|| {
            panic!("missing binding kind={kind} reg={reg} space={space} in {bindings:?}")
        })
        .spirv_binding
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
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels,
            dxgi_format,
            is_depth: false,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn ubo_slot(stages: u32, spirv_binding: u32, resource_id: u64, size: u64) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: binding_kind_code(DxbcBindingKind::ConstantBuffer),
        stages,
        payload: D3d12ExecResolvedBinding::UniformBuffer {
            resource_id,
            offset: 0,
            size,
        },
    }
}

fn srv_tex2d_slot(
    stages: u32,
    spirv_binding: u32,
    resource_id: u64,
    mip_levels: u32,
    dxgi_format: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: binding_kind_code(DxbcBindingKind::TextureSrv),
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id,
            most_detailed_mip: 0,
            mip_levels,
            dxgi_format,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size: 1,
        },
    }
}

fn sampler_mip_slot(stages: u32, spirv_binding: u32, max_lod: f32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: binding_kind_code(DxbcBindingKind::Sampler),
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
            address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: D3D12_COMPARISON_FUNC_ALWAYS,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod,
        },
    }
}

fn storage_buf_slot(stages: u32, spirv_binding: u32, res_id: u64, size: u64) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: binding_kind_code(DxbcBindingKind::StructuredUav),
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: res_id,
            offset: 0,
            size,
        },
    }
}

fn default_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spirv),
        bindings,
        vs_inputs: Vec::new(),
        input_elements: Vec::new(),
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
    &readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
        .1
}

fn bytes_to_u32_vec(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(bytes.len() % 4, 0, "u32 readback length must be 4-aligned");
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn u32_vec_to_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn align_up(v: u32, align: u32) -> u32 {
    (v + align - 1) & !(align - 1)
}

fn pack_rgba8_rows(
    width: u32,
    height: u32,
    pixel_fn: impl Fn(u32, u32) -> [u8; 4],
) -> (Vec<u8>, u32) {
    let row_pitch = align_up(width * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let mut data = vec![0u8; (row_pitch * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let p = pixel_fn(x, y);
            let off = (y * row_pitch + x * 4) as usize;
            data[off..off + 4].copy_from_slice(&p);
        }
    }
    (data, row_pitch)
}

fn assert_zero_leaks(exec: &mut D3d12VkExecutor, ids: &[u64]) {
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

    assert_eq!(exec.recycled_slab_stats(), (0, 0));
    assert_eq!(exec.tracked_allocated_bytes(), 0);
    let ring = exec.ring_retirement_stats();
    assert_eq!(ring.active_slab_count, 0);
    assert_eq!(ring.resident_slab_bytes, 0);
    assert_eq!(ring.pending_res_destroys, 0);
    assert_eq!(ring.pending_slab_retires, 0);
}

const FULLSCREEN_VS_HLSL: &str = r#"
struct VsOut {
    float4 pos : SV_POSITION;
    float2 uv  : TEXCOORD0;
};

VsOut main(uint vid : SV_VertexID) {
    float2 p = float2((vid == 2) ? 3.0 : -1.0, (vid == 1) ? 3.0 : -1.0);
    VsOut o;
    o.pos = float4(p, 0.0, 1.0);
    o.uv = float2((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
    return o;
}
"#;

// ---------------------------------------------------------------------------
// Test 1: Workgroup & storage-buffer atomics + Wave subgroup ops across 64 lanes
// ---------------------------------------------------------------------------

#[test]
fn entry564_workgroup_and_storage_atomics_plus_wave_ops_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter_name, cache_dir)) = open_executor("t1_atomics_wave") else {
        return;
    };

    let atomics_hlsl = r#"
RWStructuredBuffer<uint> g_out : register(u0);
RWStructuredBuffer<uint> g_global : register(u1);

groupshared uint s_add;
groupshared uint s_cnt;
groupshared uint s_min;
groupshared uint s_max;
groupshared uint s_and;
groupshared uint s_or;
groupshared uint s_xor;
groupshared uint s_exch;
groupshared uint s_cmpxchg;
groupshared uint s_cmpxchg_winner;
groupshared uint s_orig_cnt_sum;
groupshared int s_smin;
groupshared int s_smax;

[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint gid = dtid.x;
    if (gid == 0u) {
        s_add = 0u;
        s_cnt = 0u;
        s_min = 0xFFFFFFFFu;
        s_max = 0u;
        s_and = 0xFFFFu;
        s_or = 0u;
        s_xor = 0u;
        s_exch = 0u;
        s_cmpxchg = 0x55u;
        s_cmpxchg_winner = 0u;
        s_orig_cnt_sum = 0u;
        s_smin = 1000;
        s_smax = -1000;
    }
    GroupMemoryBarrierWithGroupSync();

    uint orig = 0u;
    uint orig_cnt = 0u;
    InterlockedAdd(s_add, gid + 1u, orig);
    InterlockedAdd(s_cnt, 1u, orig_cnt);
    InterlockedAdd(s_orig_cnt_sum, orig_cnt);
    InterlockedMin(s_min, 100u + ((gid * 37u) & 63u));
    InterlockedMax(s_max, 10u + gid * 3u);
    InterlockedAnd(s_and, 0xFFFFu ^ (1u << (gid & 7u)));
    InterlockedOr(s_or, 1u << (gid & 15u));
    uint xbit = ((gid == 0u) || (gid == 3u) || (gid == 19u)) ? (1u << (gid & 15u)) : 0u;
    InterlockedXor(s_xor, xbit);
    InterlockedExchange(s_exch, 0xA000u + gid, orig);

    uint prev_cmp = 0u;
    InterlockedCompareExchange(s_cmpxchg, 0x55u, 0x100u + gid, prev_cmp);
    if (prev_cmp == 0x55u) {
        s_cmpxchg_winner = gid + 1u;
    }

    int sv = int(gid) - 32;
    InterlockedMin(s_smin, sv);
    InterlockedMax(s_smax, sv);

    // Storage-buffer (global) atomics across all 64 lanes.
    uint g_orig = 0u;
    uint g_orig_cnt = 0u;
    InterlockedAdd(g_global[0], gid + 1u, g_orig);
    InterlockedAdd(g_global[10], 1u, g_orig_cnt);
    InterlockedAdd(g_global[1], g_orig_cnt);
    InterlockedMin(g_global[2], 100u + ((gid * 37u) & 63u));
    InterlockedMax(g_global[3], 10u + gid * 3u);
    InterlockedAnd(g_global[4], 0xFFFFu ^ (1u << (gid & 7u)));
    InterlockedOr(g_global[5], 1u << (gid & 15u));
    InterlockedXor(g_global[6], xbit);
    InterlockedExchange(g_global[7], 0xB000u + gid, g_orig);
    uint g_prev = 0u;
    InterlockedCompareExchange(g_global[8], 0x77u, 0x200u + gid, g_prev);
    if (g_prev == 0x77u) {
        g_global[9] = gid + 1u;
    }

    GroupMemoryBarrierWithGroupSync();

    if (gid == 0u) {
        g_out[0] = s_add;
        g_out[1] = s_orig_cnt_sum;
        g_out[2] = s_min;
        g_out[3] = s_max;
        g_out[4] = s_and;
        g_out[5] = s_or;
        g_out[6] = s_xor;
        g_out[7] = s_exch;
        g_out[8] = s_cmpxchg;
        g_out[9] = s_cmpxchg_winner;
        g_out[10] = asuint(s_smin);
        g_out[11] = asuint(s_smax);
        g_out[12] = s_cnt;
    }
}
"#;

    let wave_hlsl = r#"
RWStructuredBuffer<uint> g_wave : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint gid = dtid.x;
    uint w_count = WaveGetLaneCount();
    uint lane = WaveGetLaneIndex();

    uint all_t = WaveActiveAllTrue(gid < 64u) ? 1u : 0u;
    uint all_f = WaveActiveAllTrue(lane != 0u) ? 1u : 0u;
    uint any_t = WaveActiveAnyTrue(lane == 0u) ? 1u : 0u;
    uint any_f = WaveActiveAnyTrue(gid >= 100u) ? 1u : 0u;

    uint sum_ones = WaveActiveSum(1u);
    uint sum_idx = WaveActiveSum(lane + 1u);
    uint bit_and = WaveActiveBitAnd(0xFFFFu ^ (1u << (lane & 7u)));
    uint bit_or = WaveActiveBitOr(1u << (lane & 15u));
    uint bit_xor = WaveActiveBitXor((lane == 1u) ? 0x5A5Au : 0u);
    uint pref_ones = WavePrefixSum(1u);
    uint pref_idx = WavePrefixSum(lane + 1u);

    uint base = gid * 12u;
    g_wave[base + 0u] = w_count;
    g_wave[base + 1u] = lane;
    g_wave[base + 2u] = all_t;
    g_wave[base + 3u] = all_f;
    g_wave[base + 4u] = any_t;
    g_wave[base + 5u] = any_f;
    g_wave[base + 6u] = sum_ones;
    g_wave[base + 7u] = sum_idx;
    g_wave[base + 8u] = bit_and;
    g_wave[base + 9u] = bit_or;
    g_wave[base + 10u] = bit_xor;
    g_wave[base + 11u] = (pref_ones << 16u) | (pref_idx & 0xFFFFu);
}
"#;

    let (atom_spv, atom_binds) = compile_hlsl_opt(
        "entry564_atomics.cs.hlsl",
        atomics_hlsl,
        "main",
        "cs_6_6",
        0,
    );
    let (wave_spv, wave_binds) =
        compile_hlsl_opt("entry564_wave.cs.hlsl", wave_hlsl, "main", "cs_6_6", 0);

    let k_sb = binding_kind_code(DxbcBindingKind::StructuredUav);
    let atom_u0 = find_binding(&atom_binds, k_sb, 0, 0);
    let atom_u1 = find_binding(&atom_binds, k_sb, 1, 0);
    let wave_u0 = find_binding(&wave_binds, k_sb, 0, 0);

    let out_bytes = 16u64 * 4;
    let global_bytes = 16u64 * 4;
    let wave_bytes = 64u64 * 12 * 4;

    const ID_OUT: u64 = 564_101;
    const ID_GLOBAL: u64 = 564_102;
    const ID_GLOBAL_INIT: u64 = 564_103;
    const ID_WAVE: u64 = 564_104;
    const ID_OUT_RB: u64 = 564_105;
    const ID_GLOBAL_RB: u64 = 564_106;
    const ID_WAVE_RB: u64 = 564_107;
    let all_ids = [
        ID_OUT,
        ID_GLOBAL,
        ID_GLOBAL_INIT,
        ID_WAVE,
        ID_OUT_RB,
        ID_GLOBAL_RB,
        ID_WAVE_RB,
    ];

    let mut global_init_u32 = vec![0u32; 16];
    global_init_u32[2] = 0xFFFF_FFFF;
    global_init_u32[4] = 0xFFFF;
    global_init_u32[8] = 0x77;
    let global_init_bytes = u32_vec_to_bytes(&global_init_u32);

    let resources = vec![
        make_buffer_spec(ID_OUT, out_bytes, false, false),
        make_buffer_spec(ID_GLOBAL, global_bytes, false, false),
        make_buffer_spec(ID_GLOBAL_INIT, global_bytes, true, false),
        make_buffer_spec(ID_WAVE, wave_bytes, false, false),
        make_buffer_spec(ID_OUT_RB, out_bytes, false, true),
        make_buffer_spec(ID_GLOBAL_RB, global_bytes, false, true),
        make_buffer_spec(ID_WAVE_RB, wave_bytes, false, true),
    ];

    let cmp_psos = vec![
        D3d12ExecComputePsoSpec {
            id: 564_001,
            cs_spirv: atom_spv,
            bindings: atom_binds,
        },
        D3d12ExecComputePsoSpec {
            id: 564_002,
            cs_spirv: wave_spv,
            bindings: wave_binds,
        },
    ];

    let cmds = vec![
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_GLOBAL,
            dst_offset: 0,
            src_id: ID_GLOBAL_INIT,
            src_offset: 0,
            num_bytes: global_bytes,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_GLOBAL,
            before: 0,
            after: 0x0000_0008,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 564_001,
            bindings: vec![
                storage_buf_slot(SHADER_STAGE_COMPUTE_BIT, atom_u0, ID_OUT, out_bytes),
                storage_buf_slot(SHADER_STAGE_COMPUTE_BIT, atom_u1, ID_GLOBAL, global_bytes),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 564_002,
            bindings: vec![storage_buf_slot(
                SHADER_STAGE_COMPUTE_BIT,
                wave_u0,
                ID_WAVE,
                wave_bytes,
            )],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_OUT_RB,
            dst_offset: 0,
            src_id: ID_OUT,
            src_offset: 0,
            num_bytes: out_bytes,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_GLOBAL_RB,
            dst_offset: 0,
            src_id: ID_GLOBAL,
            src_offset: 0,
            num_bytes: global_bytes,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_WAVE_RB,
            dst_offset: 0,
            src_id: ID_WAVE,
            src_offset: 0,
            num_bytes: wave_bytes,
        },
    ];

    let uploads: [(u64, &[u8]); 1] = [(ID_GLOBAL_INIT, &global_init_bytes)];
    let readbacks = vec![
        (ID_OUT_RB, out_bytes as usize),
        (ID_GLOBAL_RB, global_bytes as usize),
        (ID_WAVE_RB, wave_bytes as usize),
    ];

    let res = exec
        .execute_batch(
            &resources,
            &uploads,
            &readbacks,
            &[],
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("execute_batch t1");

    let s = bytes_to_u32_vec(find_rb(&res.readback_buffers, ID_OUT_RB));
    let g = bytes_to_u32_vec(find_rb(&res.readback_buffers, ID_GLOBAL_RB));
    let w = bytes_to_u32_vec(find_rb(&res.readback_buffers, ID_WAVE_RB));

    let expected_xor = (1u32 << 0) ^ (1u32 << 3) ^ (1u32 << 3);
    assert_eq!(s[0], 2080, "groupshared InterlockedAdd sum 1..=64");
    assert_eq!(
        s[1], 2016,
        "groupshared InterlockedAdd returned orig sum 0..=63"
    );
    assert_eq!(s[2], 100, "groupshared InterlockedMin");
    assert_eq!(s[3], 10 + 63 * 3, "groupshared InterlockedMax");
    assert_eq!(s[4], 0xFF00, "groupshared InterlockedAnd");
    assert_eq!(s[5], 0xFFFF, "groupshared InterlockedOr");
    assert_eq!(s[6], expected_xor, "groupshared InterlockedXor");
    assert!(
        (0xA000..=0xA03F).contains(&s[7]),
        "groupshared InterlockedExchange final value out of range: 0x{:x}",
        s[7]
    );
    assert!(
        (1..=64).contains(&s[9]),
        "groupshared InterlockedCompareExchange winner out of range: {}",
        s[9]
    );
    assert_eq!(
        s[8],
        0x100 + (s[9] - 1),
        "groupshared InterlockedCompareExchange final value must match winner"
    );
    assert_eq!(s[10] as i32, -32, "groupshared signed InterlockedMin");
    assert_eq!(s[11] as i32, 31, "groupshared signed InterlockedMax");
    assert_eq!(s[12], 64, "groupshared InterlockedAdd counter");

    assert_eq!(g[0], 2080, "global InterlockedAdd sum 1..=64");
    assert_eq!(g[1], 2016, "global InterlockedAdd returned orig sum 0..=63");
    assert_eq!(g[10], 64, "global InterlockedAdd counter");
    assert_eq!(g[2], 100, "global InterlockedMin");
    assert_eq!(g[3], 10 + 63 * 3, "global InterlockedMax");
    assert_eq!(g[4], 0xFF00, "global InterlockedAnd");
    assert_eq!(g[5], 0xFFFF, "global InterlockedOr");
    assert_eq!(g[6], expected_xor, "global InterlockedXor");
    assert!(
        (0xB000..=0xB03F).contains(&g[7]),
        "global InterlockedExchange final value out of range: 0x{:x}",
        g[7]
    );
    assert!(
        (1..=64).contains(&g[9]),
        "global InterlockedCompareExchange winner out of range: {}",
        g[9]
    );
    assert_eq!(
        g[8],
        0x200 + (g[9] - 1),
        "global InterlockedCompareExchange final value must match winner"
    );

    let wave_lanes = w[0];
    assert!(
        wave_lanes >= 4 && wave_lanes.is_power_of_two() && 64 % wave_lanes == 0,
        "unexpected WaveGetLaneCount={wave_lanes} on `{adapter_name}`"
    );
    let mut expected_wave_and = 0xFFFFu32;
    let mut expected_wave_or = 0u32;
    for l in 0..wave_lanes {
        expected_wave_and &= 0xFFFFu32 ^ (1u32 << (l & 7));
        expected_wave_or |= 1u32 << (l & 15);
    }
    let expected_wave_xor = if wave_lanes > 1 { 0x5A5Au32 } else { 0u32 };
    let expected_sum_idx = wave_lanes * (wave_lanes + 1) / 2;

    for gid in 0..64u32 {
        let base = (gid * 12) as usize;
        let lane = w[base + 1];
        assert_eq!(w[base], wave_lanes, "gid={gid} wave_lanes mismatch");
        assert!(lane < wave_lanes, "gid={gid} lane={lane} >= {wave_lanes}");
        assert_eq!(w[base + 2], 1, "gid={gid} WaveActiveAllTrue(true)");
        assert_eq!(w[base + 3], 0, "gid={gid} WaveActiveAllTrue(mixed)");
        assert_eq!(w[base + 4], 1, "gid={gid} WaveActiveAnyTrue(mixed)");
        assert_eq!(w[base + 5], 0, "gid={gid} WaveActiveAnyTrue(false)");
        assert_eq!(w[base + 6], wave_lanes, "gid={gid} WaveActiveSum(1)");
        assert_eq!(
            w[base + 7],
            expected_sum_idx,
            "gid={gid} WaveActiveSum(lane+1)"
        );
        assert_eq!(w[base + 8], expected_wave_and, "gid={gid} WaveActiveBitAnd");
        assert_eq!(w[base + 9], expected_wave_or, "gid={gid} WaveActiveBitOr");
        assert_eq!(
            w[base + 10],
            expected_wave_xor,
            "gid={gid} WaveActiveBitXor"
        );
        let pref_ones = w[base + 11] >> 16;
        let pref_idx = w[base + 11] & 0xFFFF;
        assert_eq!(pref_ones, lane, "gid={gid} WavePrefixSum(1)");
        assert_eq!(
            pref_idx,
            lane * (lane + 1) / 2,
            "gid={gid} WavePrefixSum(lane+1)"
        );
    }

    eprintln!(
        "[entry564] t1 PASS on `{adapter_name}` (Wave{wave_lanes}): s_add={} g_add={} s_winner={} g_winner={}",
        s[0], g[0], s[9], g[9]
    );
    assert_zero_leaks(&mut exec, &all_ids);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ---------------------------------------------------------------------------
// Test 2: Mipmap image operands (SampleLevel, SampleGrad, SampleBias, ConstOffset)
// ---------------------------------------------------------------------------

#[test]
fn entry564_mipmap_image_operands_grad_bias_offset_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter_name, cache_dir)) = open_executor("t2_mipmap_ops") else {
        return;
    };

    let ps_hlsl = r#"
Texture2D<float4> g_tex : register(t0);
SamplerState g_samp : register(s0);

struct PsIn {
    float4 pos : SV_POSITION;
    float2 uv  : TEXCOORD0;
};

float4 main(PsIn input) : SV_TARGET {
    uint px = uint(input.pos.x);
    float2 base_uv = float2(4.5 / 16.0, 4.5 / 16.0);

    // Evaluate SampleBias in uniform control flow so implicit quad derivatives stay valid.
    float4 bias0 = g_tex.SampleBias(g_samp, input.uv, 0.0);
    float4 bias1 = g_tex.SampleBias(g_samp, input.uv, 1.0);
    float4 bias2 = g_tex.SampleBias(g_samp, input.uv, 2.0);
    float4 bias3 = g_tex.SampleBias(g_samp, input.uv, 3.0);

    if (px == 0u) return g_tex.SampleLevel(g_samp, base_uv, 0.0);
    if (px == 1u) return g_tex.SampleLevel(g_samp, base_uv, 1.0);
    if (px == 2u) return g_tex.SampleLevel(g_samp, base_uv, 2.0);
    if (px == 3u) return g_tex.SampleLevel(g_samp, base_uv, 3.0);

    if (px == 4u) return g_tex.SampleGrad(g_samp, base_uv, float2(1.0 / 16.0, 0.0), float2(0.0, 1.0 / 16.0));
    if (px == 5u) return g_tex.SampleGrad(g_samp, base_uv, float2(2.0 / 16.0, 0.0), float2(0.0, 2.0 / 16.0));
    if (px == 6u) return g_tex.SampleGrad(g_samp, base_uv, float2(4.0 / 16.0, 0.0), float2(0.0, 4.0 / 16.0));
    if (px == 7u) return g_tex.SampleGrad(g_samp, base_uv, float2(8.0 / 16.0, 0.0), float2(0.0, 8.0 / 16.0));

    if (px == 8u) return bias0;
    if (px == 9u) return bias1;
    if (px == 10u) return bias2;
    if (px == 11u) return bias3;

    if (px == 12u) return g_tex.SampleLevel(g_samp, base_uv, 0.0, int2(1, 0));
    if (px == 13u) return g_tex.SampleLevel(g_samp, base_uv, 0.0, int2(0, 1));
    if (px == 14u) return g_tex.SampleLevel(g_samp, base_uv, 0.0, int2(0, 0));
    return g_tex.SampleGrad(g_samp, base_uv, float2(1.0 / 16.0, 0.0), float2(0.0, 1.0 / 16.0), int2(1, 0));
}
"#;

    let (vs_spv, _) = compile_hlsl_opt(
        "entry564_mip.vs.hlsl",
        FULLSCREEN_VS_HLSL,
        "main",
        "vs_6_6",
        0,
    );
    let (ps_spv, ps_binds) = compile_hlsl_opt(
        "entry564_mip.ps.hlsl",
        ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let k_srv = binding_kind_code(DxbcBindingKind::TextureSrv);
    let k_samp = binding_kind_code(DxbcBindingKind::Sampler);
    let t0 = find_binding(&ps_binds, k_srv, 0, 0);
    let s0 = find_binding(&ps_binds, k_samp, 0, 0);

    let mip_colors: [[u8; 4]; 4] = [
        [255, 0, 0, 255],   // mip 0: red
        [0, 255, 0, 255],   // mip 1: green
        [0, 0, 255, 255],   // mip 2: blue
        [255, 255, 0, 255], // mip 3: yellow
    ];
    let cyan = [0u8, 255, 255, 255];
    let magenta = [255u8, 0, 255, 255];

    let mut tex_upload = Vec::new();
    let mut mip_meta = Vec::new();
    for mip in 0..4u32 {
        let dim = 16u32 >> mip;
        let off = tex_upload.len() as u64;
        let (bytes, row_pitch) = pack_rgba8_rows(dim, dim, |x, y| {
            if mip == 0 && x == 5 && y == 4 {
                cyan
            } else if mip == 0 && x == 4 && y == 5 {
                magenta
            } else {
                mip_colors[mip as usize]
            }
        });
        tex_upload.extend_from_slice(&bytes);
        mip_meta.push((mip, off, row_pitch, dim));
    }

    const ID_TEX_UP: u64 = 564_201;
    const ID_TEX: u64 = 564_202;
    const ID_RT: u64 = 564_203;
    const ID_RT_RB: u64 = 564_204;
    let all_ids = [ID_TEX_UP, ID_TEX, ID_RT, ID_RT_RB];

    let rt_row_pitch = align_up(16 * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rt_rb_bytes = u64::from(rt_row_pitch) * 16;

    let resources = vec![
        make_buffer_spec(ID_TEX_UP, tex_upload.len() as u64, true, false),
        make_tex2d_spec(ID_TEX, 16, 16, 4, DXGI_FORMAT_R8G8B8A8_UNORM, false),
        make_tex2d_spec(ID_RT, 16, 16, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        make_buffer_spec(ID_RT_RB, rt_rb_bytes, false, true),
    ];

    let gfx_psos = vec![default_gfx_pso(
        564_210,
        vs_spv,
        ps_spv,
        ps_binds,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    )];

    let mut cmds = Vec::new();
    for (mip, off, row_pitch, dim) in mip_meta {
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX,
            dst_mip: mip,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_TEX_UP,
            src_offset: off,
            row_pitch,
            width: dim,
            height: dim,
            depth: 1,
        });
    }
    cmds.extend([
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 16.0, 16.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 16, 16]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 564_210,
            bindings: vec![
                srv_tex2d_slot(
                    SHADER_STAGE_PIXEL_BIT,
                    t0,
                    ID_TEX,
                    4,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                ),
                sampler_mip_slot(SHADER_STAGE_PIXEL_BIT, s0, 3.0),
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RT_RB,
            dst_offset: 0,
            row_pitch: rt_row_pitch,
            width: 16,
            height: 16,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let uploads: [(u64, &[u8]); 1] = [(ID_TEX_UP, &tex_upload)];
    let readbacks = vec![(ID_RT_RB, rt_rb_bytes as usize)];
    let res = exec
        .execute_batch(
            &resources,
            &uploads,
            &readbacks,
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch t2");
    let pixels = find_rb(&res.readback_buffers, ID_RT_RB);

    let expected: [[u8; 4]; 16] = [
        mip_colors[0], // 0: SampleLevel mip 0
        mip_colors[1], // 1: SampleLevel mip 1
        mip_colors[2], // 2: SampleLevel mip 2
        mip_colors[3], // 3: SampleLevel mip 3
        mip_colors[0], // 4: SampleGrad mip 0
        mip_colors[1], // 5: SampleGrad mip 1
        mip_colors[2], // 6: SampleGrad mip 2
        mip_colors[3], // 7: SampleGrad mip 3
        mip_colors[0], // 8: SampleBias +0
        mip_colors[1], // 9: SampleBias +1
        mip_colors[2], // 10: SampleBias +2
        mip_colors[3], // 11: SampleBias +3
        cyan,          // 12: SampleLevel + ConstOffset(1, 0)
        magenta,       // 13: SampleLevel + ConstOffset(0, 1)
        mip_colors[0], // 14: SampleLevel + ConstOffset(0, 0)
        cyan,          // 15: SampleGrad + ConstOffset(1, 0)
    ];

    for (x, exp) in expected.iter().enumerate() {
        let off = (8 * rt_row_pitch as usize) + x * 4;
        let actual = [
            pixels[off],
            pixels[off + 1],
            pixels[off + 2],
            pixels[off + 3],
        ];
        assert_eq!(
            actual, *exp,
            "t2 pixel x={x} mismatch on `{adapter_name}`: actual={actual:?} expected={exp:?}"
        );
    }

    eprintln!("[entry564] t2 PASS on `{adapter_name}`: all 16 mipmap operand lanes exact");
    assert_zero_leaks(&mut exec, &all_ids);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ---------------------------------------------------------------------------
// Test 3: 16-PSO pipeline cache cold -> warm parity + 24-cycle VRAM stress
// ---------------------------------------------------------------------------

fn build_compute_variant_hlsl(variant: u32) -> String {
    let mul = 3u32 + variant * 2;
    let xor_mask = 0x1357_2468u32 ^ (variant.wrapping_mul(0x0101_0101));
    format!(
        r#"
cbuffer Params : register(b0) {{
    uint4 g_param;
}};
RWStructuredBuffer<uint> g_out : register(u0);

[numthreads(16, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {{
    uint i = dtid.x;
    uint v = (i + g_param.x + {variant}u) * {mul}u;
    v = (v ^ {xor_mask}u) + g_param.y;
    g_out[i] = v;
}}
"#
    )
}

fn build_gfx_variant_ps_hlsl(variant: u32) -> String {
    let r = (31 + variant * 28).min(255) as f32 / 255.0;
    let g = (240 - variant * 22).min(255) as f32 / 255.0;
    let b = (64 + ((variant * 53) & 127)).min(255) as f32 / 255.0;
    format!(
        r#"
cbuffer Params : register(b0) {{
    float4 g_tint;
}};
struct PsIn {{
    float4 pos : SV_POSITION;
    float2 uv  : TEXCOORD0;
}};
float4 main(PsIn input) : SV_TARGET {{
    float3 base = float3({r:.6}, {g:.6}, {b:.6});
    return float4(saturate(base * g_tint.rgb + g_tint.a * 0.05), 1.0);
}}
"#
    )
}

fn build_16_pso_specs(
    cs_variants: &[(Vec<u32>, Vec<D3d12ExecShaderBindingSpec>)],
    vs_spv: &[u32],
    gfx_variants: &[(Vec<u32>, Vec<D3d12ExecShaderBindingSpec>)],
) -> (Vec<D3d12ExecComputePsoSpec>, Vec<D3d12ExecGraphicsPsoSpec>) {
    let mut cmp_psos = Vec::with_capacity(8);
    let mut gfx_psos = Vec::with_capacity(8);
    for (v, (spv, binds)) in cs_variants.iter().enumerate() {
        cmp_psos.push(D3d12ExecComputePsoSpec {
            id: 564_300 + v as u64,
            cs_spirv: spv.clone(),
            bindings: binds.clone(),
        });
    }
    for (v, (ps_spv, binds)) in gfx_variants.iter().enumerate() {
        let mut pso = default_gfx_pso(
            564_400 + v as u64,
            vs_spv.to_vec(),
            ps_spv.clone(),
            binds.clone(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        // Vary raster/blend state across variants so Vulkan builds distinct pipelines.
        if v % 2 == 1 {
            pso.cull_mode = D3D12_CULL_MODE_BACK;
            pso.front_ccw = (v & 2) != 0;
        }
        if v >= 4 {
            pso.blend_enable[0] = true;
            pso.src_blend[0] = D3D12_BLEND_ONE;
            pso.dst_blend[0] = D3D12_BLEND_ZERO;
        }
        gfx_psos.push(pso);
    }
    (cmp_psos, gfx_psos)
}

fn run_16_psos(
    exec: &mut D3d12VkExecutor,
    cs_variants: &[(Vec<u32>, Vec<D3d12ExecShaderBindingSpec>)],
    vs_spv: &[u32],
    gfx_variants: &[(Vec<u32>, Vec<D3d12ExecShaderBindingSpec>)],
    cycle_seed: u32,
) -> (Vec<Vec<u8>>, Vec<u64>) {
    let (cmp_psos, gfx_psos) = build_16_pso_specs(cs_variants, vs_spv, gfx_variants);
    let k_cb = binding_kind_code(DxbcBindingKind::ConstantBuffer);
    let k_sb = binding_kind_code(DxbcBindingKind::StructuredUav);

    let rt_row_pitch = align_up(16 * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rt_rb_bytes = u64::from(rt_row_pitch) * 16;

    let mut resources = Vec::new();
    let mut upload_bufs: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut readbacks = Vec::new();
    let mut cmds = Vec::new();
    let mut all_ids = Vec::new();
    let mut rb_order = Vec::with_capacity(16);

    for (v, (_, binds)) in cs_variants.iter().enumerate() {
        let pso_id = 564_300 + v as u64;
        let b0 = find_binding(binds, k_cb, 0, 0);
        let u0 = find_binding(binds, k_sb, 0, 0);

        let res_cb = 564_3000 + v as u64 * 10;
        let res_out = res_cb + 1;
        let res_rb = res_cb + 2;
        all_ids.extend_from_slice(&[res_cb, res_out, res_rb]);

        let mut cb = vec![0u8; 256];
        let p0 = cycle_seed + v as u32;
        let p1 = 17 + cycle_seed * 3;
        cb[0..4].copy_from_slice(&p0.to_le_bytes());
        cb[4..8].copy_from_slice(&p1.to_le_bytes());

        resources.push(make_buffer_spec(res_cb, 256, true, false));
        resources.push(make_buffer_spec(res_out, 64, false, false));
        resources.push(make_buffer_spec(res_rb, 64, false, true));
        upload_bufs.push((res_cb, cb));
        readbacks.push((res_rb, 64usize));
        rb_order.push((res_rb, false));

        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id,
            bindings: vec![
                ubo_slot(SHADER_STAGE_COMPUTE_BIT, b0, res_cb, 256),
                storage_buf_slot(SHADER_STAGE_COMPUTE_BIT, u0, res_out, 64),
            ],
            x: 1,
            y: 1,
            z: 1,
        });
        cmds.push(D3d12ExecCommand::CopyBufferRegion {
            dst_id: res_rb,
            dst_offset: 0,
            src_id: res_out,
            src_offset: 0,
            num_bytes: 64,
        });
    }

    for (v, (_, binds)) in gfx_variants.iter().enumerate() {
        let pso_id = 564_400 + v as u64;
        let b0 = find_binding(binds, k_cb, 0, 0);

        let res_cb = 564_4000 + v as u64 * 10;
        let res_rt = res_cb + 1;
        let res_rb = res_cb + 2;
        all_ids.extend_from_slice(&[res_cb, res_rt, res_rb]);

        let tint: [f32; 4] = [0.75, 0.85, 0.95, (cycle_seed % 5) as f32];
        let mut cb = vec![0u8; 256];
        for (i, f) in tint.iter().enumerate() {
            cb[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
        }

        resources.push(make_buffer_spec(res_cb, 256, true, false));
        resources.push(make_tex2d_spec(
            res_rt,
            16,
            16,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            true,
        ));
        resources.push(make_buffer_spec(res_rb, rt_rb_bytes, false, true));
        upload_bufs.push((res_cb, cb));
        readbacks.push((res_rb, rt_rb_bytes as usize));
        rb_order.push((res_rb, true));

        cmds.extend([
            D3d12ExecCommand::ClearRtv {
                resource_id: res_rt,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 16.0, 16.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 16, 16]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(res_rt, 0)],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id,
                bindings: vec![ubo_slot(SHADER_STAGE_PIXEL_BIT, b0, res_cb, 256)],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: res_rb,
                dst_offset: 0,
                row_pitch: rt_row_pitch,
                width: 16,
                height: 16,
                src_tex_id: res_rt,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
    }

    let uploads: Vec<(u64, &[u8])> = upload_bufs
        .iter()
        .map(|(id, data)| (*id, data.as_slice()))
        .collect();

    let res = exec
        .execute_batch(
            &resources, &uploads, &readbacks, &gfx_psos, &cmp_psos, &cmds, None,
        )
        .expect("execute_batch 16 PSOs");

    let mut outputs = Vec::with_capacity(16);
    for (rb_id, is_gfx) in rb_order {
        let raw = find_rb(&res.readback_buffers, rb_id);
        if is_gfx {
            let off = 8 * rt_row_pitch as usize + 8 * 4;
            outputs.push(raw[off..off + 4].to_vec());
        } else {
            outputs.push(raw.to_vec());
        }
    }
    (outputs, all_ids)
}

#[test]
fn entry564_16pso_pipeline_cache_cold_warm_and_24cycle_vram_stress_gpu_e2e() {
    let _guard = gpu_test_lock();
    let cache_dir = temp_cache_dir("t3_16pso_cache");

    let (vs_spv, _) = compile_hlsl_opt(
        "entry564_v.vs.hlsl",
        FULLSCREEN_VS_HLSL,
        "main",
        "vs_6_6",
        0,
    );
    let mut cs_variants = Vec::with_capacity(8);
    let mut gfx_variants = Vec::with_capacity(8);
    for v in 0..8u32 {
        let cs_src = build_compute_variant_hlsl(v);
        cs_variants.push(compile_hlsl_opt(
            &format!("entry564_cs_{v}.hlsl"),
            &cs_src,
            "main",
            "cs_6_6",
            0,
        ));
        let ps_src = build_gfx_variant_ps_hlsl(v);
        gfx_variants.push(compile_hlsl_opt(
            &format!("entry564_ps_{v}.hlsl"),
            &ps_src,
            "main",
            "ps_6_6",
            PS_SPIRV_BINDING_OFFSET,
        ));
    }

    // 1. Cold executor: compile & run all 16 PSOs, flush cache atomically.
    let (cold_outputs, adapter_name, flushed_bytes) = {
        let Some((mut cold_exec, name)) = open_executor_at_dir("t3_cold", &cache_dir) else {
            return;
        };
        let (outs, ids) = run_16_psos(&mut cold_exec, &cs_variants, &vs_spv, &gfx_variants, 7);
        let flushed = cold_exec
            .flush_pipeline_cache()
            .expect("flush_pipeline_cache");
        assert!(
            flushed > 0,
            "expected non-empty VkPipelineCache blob on `{name}`"
        );
        let exported = cold_exec
            .export_vk_pipeline_cache_bytes()
            .expect("export_vk_pipeline_cache_bytes");
        assert_eq!(
            exported.len(),
            flushed,
            "exported cache blob size should match flushed size"
        );
        assert_zero_leaks(&mut cold_exec, &ids);
        (outs, name, flushed)
    };

    // Confirm no stray temp files remain from atomic cache save.
    let mut temp_files = 0usize;
    if let Ok(entries) = std::fs::read_dir(&cache_dir) {
        for entry in entries.flatten() {
            let fname = entry.file_name().to_string_lossy().to_string();
            if fname.ends_with(".tmp") {
                temp_files += 1;
            }
        }
    }
    assert_eq!(temp_files, 0, "atomic save left stray .tmp files behind");

    // 2. Warm executor: reload cache, verify disk hit and bit-exact parity for all 16 PSOs.
    let Some((mut warm_exec, _)) = open_executor_at_dir("t3_warm", &cache_dir) else {
        return;
    };
    let stats = warm_exec.cache_stats();
    assert!(
        stats.pipeline_cache_loaded_from_disk,
        "expected warm cache loaded from disk on `{adapter_name}`, got stats={stats:?}"
    );
    let (warm_outputs, warm_ids) =
        run_16_psos(&mut warm_exec, &cs_variants, &vs_spv, &gfx_variants, 7);
    assert_eq!(warm_outputs.len(), 16);
    for i in 0..16 {
        assert_eq!(
            warm_outputs[i], cold_outputs[i],
            "cold/warm output mismatch on PSO variant {i} (`{adapter_name}`)"
        );
    }
    assert_zero_leaks(&mut warm_exec, &warm_ids);

    // 3. 24-cycle create / render / retire stress loop verifying zero steady VRAM growth.
    let (cmp_psos, gfx_psos) = build_16_pso_specs(&cs_variants, &vs_spv, &gfx_variants);
    let k_cb = binding_kind_code(DxbcBindingKind::ConstantBuffer);
    let k_sb = binding_kind_code(DxbcBindingKind::StructuredUav);
    let rt_row_pitch = align_up(64 * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rt_rb_bytes = u64::from(rt_row_pitch) * 64;

    let mut baseline_tracked = 0u64;
    let mut all_stress_ids = Vec::new();

    for cycle in 0..24u32 {
        let v = (cycle % 8) as usize;
        let cs_pso_id = 564_300 + v as u64;
        let gfx_pso_id = 564_400 + v as u64;
        let cs_b0 = find_binding(&cs_variants[v].1, k_cb, 0, 0);
        let cs_u0 = find_binding(&cs_variants[v].1, k_sb, 0, 0);
        let gfx_b0 = find_binding(&gfx_variants[v].1, k_cb, 0, 0);

        let base_id = 564_5000 + u64::from(cycle) * 10;
        let res_cb = base_id;
        let res_cs_out = base_id + 1;
        let res_cs_rb = base_id + 2;
        let res_rt = base_id + 3;
        let res_rt_rb = base_id + 4;
        let res_gfx_cb = base_id + 5;
        let cycle_ids = [res_cb, res_cs_out, res_cs_rb, res_rt, res_rt_rb, res_gfx_cb];
        all_stress_ids.extend_from_slice(&cycle_ids);

        let mut cs_cb = vec![0u8; 256];
        cs_cb[0..4].copy_from_slice(&cycle.to_le_bytes());
        cs_cb[4..8].copy_from_slice(&(cycle * 5 + 3).to_le_bytes());

        let tint: [f32; 4] = [0.8, 0.9, 1.0, (cycle % 4) as f32];
        let mut gfx_cb = vec![0u8; 256];
        for (i, f) in tint.iter().enumerate() {
            gfx_cb[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
        }

        let resources = vec![
            make_buffer_spec(res_cb, 256, true, false),
            make_buffer_spec(res_cs_out, 64, false, false),
            make_buffer_spec(res_cs_rb, 64, false, true),
            make_tex2d_spec(res_rt, 64, 64, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
            make_buffer_spec(res_rt_rb, rt_rb_bytes, false, true),
            make_buffer_spec(res_gfx_cb, 256, true, false),
        ];
        let uploads: [(u64, &[u8]); 2] = [(res_cb, &cs_cb), (res_gfx_cb, &gfx_cb)];
        let readbacks = vec![(res_cs_rb, 64usize), (res_rt_rb, rt_rb_bytes as usize)];
        let cmds = vec![
            D3d12ExecCommand::Dispatch {
                pso_id: cs_pso_id,
                bindings: vec![
                    ubo_slot(SHADER_STAGE_COMPUTE_BIT, cs_b0, res_cb, 256),
                    storage_buf_slot(SHADER_STAGE_COMPUTE_BIT, cs_u0, res_cs_out, 64),
                ],
                x: 1,
                y: 1,
                z: 1,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: res_cs_rb,
                dst_offset: 0,
                src_id: res_cs_out,
                src_offset: 0,
                num_bytes: 64,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: res_rt,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 64, 64]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(res_rt, 0)],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: gfx_pso_id,
                bindings: vec![ubo_slot(SHADER_STAGE_PIXEL_BIT, gfx_b0, res_gfx_cb, 256)],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: res_rt_rb,
                dst_offset: 0,
                row_pitch: rt_row_pitch,
                width: 64,
                height: 64,
                src_tex_id: res_rt,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let res = warm_exec
            .execute_batch(
                &resources,
                &uploads,
                &readbacks,
                &gfx_psos[v..=v],
                &cmp_psos[v..=v],
                &cmds,
                None,
            )
            .expect("execute_batch stress cycle");
        let cs_out = bytes_to_u32_vec(find_rb(&res.readback_buffers, res_cs_rb));
        let mul = 3u32 + (v as u32) * 2;
        let xor_mask = 0x1357_2468u32 ^ ((v as u32).wrapping_mul(0x0101_0101));
        let exp0 = ((cycle + v as u32).wrapping_mul(mul) ^ xor_mask).wrapping_add(cycle * 5 + 3);
        assert_eq!(cs_out[0], exp0, "cycle={cycle} compute output mismatch");

        for id in cycle_ids {
            warm_exec.destroy_resource(id);
        }
        warm_exec.retire_completed();

        let tracked_now = warm_exec.tracked_allocated_bytes();
        if cycle == 4 {
            baseline_tracked = tracked_now;
        } else if cycle == 23 {
            assert!(
                tracked_now <= baseline_tracked,
                "steady VRAM grew across 24 cycles on `{adapter_name}`: cycle4={baseline_tracked} cycle23={tracked_now}"
            );
        }
    }

    assert_zero_leaks(&mut warm_exec, &all_stress_ids);
    eprintln!(
        "[entry564] t3 PASS on `{adapter_name}`: 16 PSOs cold/warm bit-exact (cache={flushed_bytes}B, loaded_bytes={}B), 24 cycles baseline={baseline_tracked}B final=0B",
        stats.pipeline_cache_loaded_bytes
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
