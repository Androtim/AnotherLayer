//! Entry #747: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. Simultaneous Read-Only DSV + Depth SRV (soft-particle / decal pattern):
//!    renders 4 opaque vertical bands at depths `0.20, 0.50, 0.65, 0.90` into an `R32_TYPELESS`
//!    (`D32_FLOAT` DSV) depth buffer and `R8G8B8A8_UNORM` color target, transitions the depth
//!    texture to `DEPTH_READ | PIXEL_SHADER_RESOURCE`, then in a second pass binds the exact same
//!    depth texture as both a read-only DSV (`depth_enable = true`, `depth_write = false`,
//!    `LESS_EQUAL`) and an `R32_FLOAT` depth SRV sampled by the pixel shader. Draws a soft-particle
//!    quad at `fragDepth = 0.40` computing `fade = saturate((sceneDepth - fragDepth) * 2.5)`, and
//!    verifies exact hardware-occluded pixels in band 0, depth-faded pixels in bands 1-3, and
//!    untouched background margins on both adapters.
//! 2. Multi-stream Input Assembler (`InstanceDataStepRate = 1` and `2`, `StartInstanceLocation`,
//!    `StartVertexLocation`, and `BaseVertexLocation`):
//!    binds Per-Vertex Slot 0, Per-Instance Slot 1 (`step_rate = 1`), and Per-Instance Slot 2
//!    (`step_rate = 2`) with poisoned sentinels in skipped leading slots, then executes both
//!    non-indexed `DrawInstanced` (`StartVertexLocation = 6`, `StartInstanceLocation = 2`) and
//!    indexed `DrawIndexedInstanced` (`BaseVertexLocation = 4`, `StartInstanceLocation = 2`) to
//!    render 8-instance 4x2 grids, verifying exact RGBA values across every cell and background
//!    pixel on both adapters.
//! 3. Live GPU SM6.0 Wave/Subgroup & Pixel-Shader 2x2 Quad Intrinsics:
//!    runs a `cs_6_0` compute shader testing `WaveGetLaneCount`, `WaveGetLaneIndex`,
//!    `WaveActiveSum`, `WavePrefixSum`, `WaveActiveBallot`, and `WaveReadLaneFirst` across 64
//!    threads, verifying adapter-independent mathematical invariants on both RTX 4060 Ti (Wave32)
//!    and Lavapipe; plus `ps_6_0` pixel shaders rendering to `R32G32B32A32_FLOAT` targets testing
//!    `ddx`/`ddy` derivatives and 2x2 quad exchange (`QuadReadAcrossX`, `QuadReadAcrossY`,
//!    `QuadReadAcrossDiagonal` when `supports_subgroup_quad()`), verifying exact per-pixel values
//!    across all 1,024 pixels on both adapters.
//! 4. Zero-Leak Teardown: asserts `active_slabs=0`, `resident_bytes=0`, `pending_res=0`,
//!    `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on all 3 tests on both adapters.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_TYPELESS: u32 = 39;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_LESS_EQUAL: u32 = 4;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_DEPTH_READ: u32 = 0x0000_0020;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

struct AdapterCaps {
    name: String,
    vertex_divisor: bool,
    subgroup_size: u32,
    subgroup_arithmetic: bool,
    subgroup_quad: bool,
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry747")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry747_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry747 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        name: info.device_name.clone(),
        vertex_divisor: vk_dev.supports_vertex_attribute_divisor(),
        subgroup_size: vk_dev.subgroup_size(),
        subgroup_arithmetic: vk_dev.supports_subgroup_arithmetic(),
        subgroup_quad: vk_dev.supports_subgroup_quad(),
    };
    eprintln!(
        "[entry747] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} vertex_divisor={} subgroup_size={} subgroup_arith={} subgroup_quad={}",
        caps.name,
        info.vendor_id,
        info.device_id,
        caps.vertex_divisor,
        caps.subgroup_size,
        caps.subgroup_arithmetic,
        caps.subgroup_quad,
    );
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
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

fn find_binding(
    bindings: &[D3d12ExecShaderBindingSpec],
    kind: u32,
    register: u32,
) -> D3d12ExecShaderBindingSpec {
    *bindings
        .iter()
        .find(|b| b.kind == kind && b.register == register && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={register} in {bindings:?}"))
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
    (opt, convert_bindings(&compiled.bindings, binding_offset))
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

fn make_rtv_spec(id: u64, width: u32, height: u32, dxgi_format: u32) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth: false,
            is_rtv: true,
        },
        placed_heap: None,
    }
}

fn make_dsv_spec(id: u64, width: u32, height: u32, dxgi_format: u32) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth: true,
            is_rtv: false,
        },
        placed_heap: None,
    }
}

fn default_stencil() -> D3d12ExecStencilOpDesc {
    D3d12ExecStencilOpDesc {
        fail_op: 1,
        depth_fail_op: 1,
        pass_op: 1,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    }
}

fn make_base_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Option<Vec<u32>>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_format: u32,
    dsv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let num_rts = u32::from(rtv_format != 0);
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv,
        bindings: Vec::new(),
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
        num_rts,
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format,
    }
}

fn tight_pressure_pair() -> (BudgetActuators, MemoryBudgetSnapshot) {
    let snap = MemoryBudgetSnapshot {
        used_bytes: 600 * 1024 * 1024,
        budget_bytes: 512 * 1024 * 1024,
        external_process_bytes: 0,
        timestamp_ns: 0,
    };
    let act = BudgetActuators {
        pressure_level: PressureLevel::Critical,
        smoothed_utilization: 1.17,
        throttle_factor: 1.0,
        transient_aliasing_bias: 1.0,
        idle_pool_retire_aggressiveness: 1.0,
        reported_budget_clamp_ratio: 0.75,
    };
    (act, snap)
}

fn cleanup_and_assert_zero_leaks(exec: &mut D3d12VkExecutor, res_ids: &[u64], label: &str) {
    for &rid in res_ids {
        exec.destroy_resource(rid);
    }
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    exec.retire_completed();

    let (standby_before_trim, _) = exec.recycled_slab_stats();
    if standby_before_trim > 0 {
        let (act, snap) = tight_pressure_pair();
        let _ = exec.trim_pools_under_pressure(&act, &snap);
    }
    if !res_ids.is_empty() {
        let _ = exec.evict_resources(res_ids);
    }

    let (mat_res, mat_heaps) = exec.materialized_ids();
    assert!(
        mat_res.is_empty() && mat_heaps.is_empty(),
        "{label}: expected empty materialized IDs, got res={mat_res:?} heaps={mat_heaps:?}"
    );
    let ring = exec.ring_retirement_stats();
    let tracked = exec.tracked_allocated_bytes();
    let recycled = exec.recycled_slab_stats();
    eprintln!(
        "[entry747 leaks] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
    );
    assert_eq!(ring.active_slab_count, 0, "{label}: leaked active slabs");
    assert_eq!(ring.resident_slab_bytes, 0, "{label}: leaked slab bytes");
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: pending res destroys"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending slab retires"
    );
    assert_eq!(tracked, 0, "{label}: leaked tracked allocated bytes");
    assert_eq!(recycled, (0, 0), "{label}: leaked standby recycled slabs");
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
}

fn read_rgba(buf: &[u8], pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = (y as usize) * pitch + (x as usize) * 4;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

fn read_rgba32f(buf: &[u8], pitch: usize, x: u32, y: u32) -> [f32; 4] {
    let off = (y as usize) * pitch + (x as usize) * 16;
    [
        f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]),
        f32::from_le_bytes([buf[off + 4], buf[off + 5], buf[off + 6], buf[off + 7]]),
        f32::from_le_bytes([buf[off + 8], buf[off + 9], buf[off + 10], buf[off + 11]]),
        f32::from_le_bytes([buf[off + 12], buf[off + 13], buf[off + 14], buf[off + 15]]),
    ]
}

fn push_f32s(out: &mut Vec<u8>, vals: &[f32]) {
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn push_quad_pos3_uv2(out: &mut Vec<u8>, x0: f32, y0: f32, x1: f32, y1: f32, z: f32) {
    let u0 = (x0 + 1.0) * 0.5;
    let u1 = (x1 + 1.0) * 0.5;
    let v0 = (1.0 - y1) * 0.5;
    let v1 = (1.0 - y0) * 0.5;
    let verts = [
        [x0, y0, z, u0, v1],
        [x1, y0, z, u1, v1],
        [x1, y1, z, u1, v0],
        [x0, y0, z, u0, v1],
        [x1, y1, z, u1, v0],
        [x0, y1, z, u0, v0],
    ];
    for v in verts {
        push_f32s(out, &v);
    }
}

// ============================================================================
// Test 1: Simultaneous Read-Only DSV + Depth SRV Soft-Particle Pass
// ============================================================================

#[test]
fn entry747_readonly_dsv_depth_srv_soft_particle_pass() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("readonly_dsv_srv") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const BG: [u8; 4] = [10, 20, 30, 255];
    const OPAQUE_COL: [u8; 4] = [40, 80, 120, 255];
    const BAND_DEPTHS: [f32; 4] = [0.20, 0.50, 0.65, 0.90];
    const PARTICLE_Z: f32 = 0.40;
    const FADE_SCALE: f32 = 2.5;

    let row_pitch = aligned_pitch(W * 4);
    let rb_bytes = (row_pitch * H) as u64;

    const VS_SRC: &str = r#"
struct VSIn {
    float3 pos : POSITION;
    float2 uv  : TEXCOORD0;
};
struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
    float  z   : TEXCOORD1;
};
VSOut main(VSIn v) {
    VSOut o;
    o.pos = float4(v.pos, 1.0);
    o.uv = v.uv;
    o.z = v.pos.z;
    return o;
}
"#;

    const PS_OPAQUE_SRC: &str = r#"
struct PSIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
    float  z   : TEXCOORD1;
};
float4 main(PSIn i) : SV_Target {
    return float4(40.0 / 255.0, 80.0 / 255.0, 120.0 / 255.0, 1.0);
}
"#;

    const PS_SOFT_PARTICLE_SRC: &str = r#"
Texture2D<float> gSceneDepth : register(t0);
SamplerState gPointSamp : register(s0);

struct PSIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
    float  z   : TEXCOORD1;
};
float4 main(PSIn i) : SV_Target {
    float sceneDepth = gSceneDepth.SampleLevel(gPointSamp, i.uv, 0.0);
    float fade = saturate((sceneDepth - i.z) * 2.5);
    return float4(fade, sceneDepth, 1.0 - fade, 1.0);
}
"#;

    let (vs_spv, _) = compile_hlsl_opt("e747_soft_vs.hlsl", VS_SRC, "main", "vs_5_0", 0);
    let (ps_opaque_spv, _) = compile_hlsl_opt(
        "e747_soft_opaque_ps.hlsl",
        PS_OPAQUE_SRC,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_soft_spv, ps_soft_bindings) = compile_hlsl_opt(
        "e747_soft_particle_ps.hlsl",
        PS_SOFT_PARTICLE_SRC,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let depth_srv_bind = find_binding(&ps_soft_bindings, 1, 0);
    let samp_bind = find_binding(&ps_soft_bindings, 3, 0);

    // Build vertex buffer:
    // [0..24]: 4 vertical opaque strips covering y in [8..56) (NDC y in [-0.75, 0.75])
    // [24..30]: 1 soft-particle quad covering x in [0..64), y in [8..56) at z = 0.40
    // [30..36]: 1 verification probe quad at z = 0.45 in band 1 (x in [16..32), y in [56..64) skipped;
    //           instead we verify depth_write=false directly via a second draw in band 1 at z=0.45
    //           covering bottom half y in [32..56) — wait, let's keep all 4 bands clean and also
    //           verify depth_write=false by drawing a small probe strip at z=0.45 in band 1?
    //           Even cleaner: Pass 2 draws at z=0.40, Pass 3 (same read-only DSV) draws a 2nd
    //           soft-particle at z=0.45 over y in [40..56) in band 1 — if Pass 2 had overwritten
    //           depth with 0.40, z=0.45 would be rejected instead of passing against sceneDepth=0.50!)
    let mut vb_bytes = Vec::new();
    let y0 = -0.75f32;
    let y1 = 0.75f32;
    for (b, &z) in BAND_DEPTHS.iter().enumerate() {
        let x0 = -1.0 + (b as f32) * 0.5;
        let x1 = x0 + 0.5;
        push_quad_pos3_uv2(&mut vb_bytes, x0, y0, x1, y1, z);
    }
    // [24..30]: full-width soft-particle quad covering y in [8..56) at z = 0.40
    push_quad_pos3_uv2(&mut vb_bytes, -1.0, y0, 1.0, y1, PARTICLE_Z);
    // [30..36]: depth_write=false probe quad in band 1 (x in [16..32), y in [40..56), NDC y in [-0.75, -0.25]) at z = 0.45
    push_quad_pos3_uv2(&mut vb_bytes, -0.5, -0.75, 0.0, -0.25, 0.45);

    const RT_ID: u64 = 747_100;
    const DEPTH_ID: u64 = 747_101;
    const VB_ID: u64 = 747_102;
    const RB_ID: u64 = 747_103;
    const PSO_OPAQUE: u64 = 747_110;
    const PSO_SOFT: u64 = 747_111;

    let res_ids = [RT_ID, DEPTH_ID, VB_ID, RB_ID];
    let resources = vec![
        make_rtv_spec(RT_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_dsv_spec(DEPTH_ID, W, H, DXGI_FORMAT_R32_TYPELESS),
        make_buffer_spec(VB_ID, vb_bytes.len() as u64, true, false),
        make_buffer_spec(RB_ID, rb_bytes, false, true),
    ];

    let vs_inputs = vec![
        ("POSITION".to_string(), 0, 0),
        ("TEXCOORD".to_string(), 0, 1),
    ];
    let input_elements = vec![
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
            semantic_name: "TEXCOORD".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 12,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];

    let mut pso_opaque = make_base_gfx_pso(
        PSO_OPAQUE,
        vs_spv.clone(),
        Some(ps_opaque_spv),
        vs_inputs.clone(),
        input_elements.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
    );
    pso_opaque.depth_enable = true;
    pso_opaque.depth_write = true;
    pso_opaque.depth_func = D3D12_COMPARISON_FUNC_LESS_EQUAL;

    let mut pso_soft = make_base_gfx_pso(
        PSO_SOFT,
        vs_spv,
        Some(ps_soft_spv),
        vs_inputs,
        input_elements,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
    );
    pso_soft.bindings = ps_soft_bindings;
    pso_soft.depth_enable = true;
    pso_soft.depth_write = false;
    pso_soft.depth_func = D3D12_COMPARISON_FUNC_LESS_EQUAL;

    let soft_bindings = vec![
        D3d12ExecBoundSlot {
            spirv_binding: depth_srv_bind.spirv_binding,
            kind: depth_srv_bind.kind,
            stages: SHADER_STAGE_PIXEL_BIT,
            payload: D3d12ExecResolvedBinding::TextureSrv {
                resource_id: DEPTH_ID,
                most_detailed_mip: 0,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R32_FLOAT,
                view_dimension: D3D_SRV_DIMENSION_TEXTURE2D,
                shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                first_array_slice: 0,
                array_size: 1,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: samp_bind.spirv_binding,
            kind: samp_bind.kind,
            stages: SHADER_STAGE_PIXEL_BIT,
            payload: D3d12ExecResolvedBinding::Sampler {
                filter: 0, // MIN_MAG_MIP_POINT
                address_u: 3,
                address_v: 3,
                address_w: 3,
                mip_lod_bias: 0.0,
                max_anisotropy: 1,
                comparison_func: 1,
                border_color: 0,
                custom_border_rgba: None,
                min_lod: 0.0,
                max_lod: 0.0,
            },
        },
    ];

    let cmds = vec![
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_ID, 0, 20)],
        },
        // Pass 1: Render 4 opaque depth bands into R32_TYPELESS / D32_FLOAT DSV
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [
                BG[0] as f32 / 255.0,
                BG[1] as f32 / 255.0,
                BG[2] as f32 / 255.0,
                1.0,
            ],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: DEPTH_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(DEPTH_ID, 0)),
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_OPAQUE,
            bindings: Vec::new(),
            vertex_count: 24,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Transition depth buffer from DEPTH_WRITE to DEPTH_READ | PIXEL_SHADER_RESOURCE
        D3d12ExecCommand::ResourceBarrier {
            resource_id: DEPTH_ID,
            before: D3D12_RESOURCE_STATE_DEPTH_WRITE,
            after: D3D12_RESOURCE_STATE_DEPTH_READ | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        },
        // Pass 2: Bind the EXACT SAME depth texture as read-only DSV AND depth SRV
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(DEPTH_ID, 0)),
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SOFT,
            bindings: soft_bindings.clone(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 24,
            first_instance: 0,
        },
        // Second draw in band 1 at z=0.45 (y in [40..56)) proves Pass 2 did not overwrite depth=0.50
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SOFT,
            bindings: soft_bindings,
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 30,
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
            row_pitch,
            width: W,
            height: H,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let result = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[(VB_ID, vb_bytes.as_slice())],
            &[(RB_ID, rb_bytes as usize)],
            &[pso_opaque, pso_soft],
            &[],
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("execute_batch readonly_dsv_srv");

    let rb = find_rb(&result.readback_buffers, RB_ID);
    let pitch = row_pitch as usize;

    let mut bg_pixels = 0u32;
    let mut occluded_pixels = 0u32;
    let mut faded_pixels = 0u32;
    let mut probe_pixels = 0u32;

    for y in 0..H {
        for x in 0..W {
            let got = read_rgba(rb, pitch, x, y);
            if !(8..56).contains(&y) {
                assert_eq!(
                    got, BG,
                    "{}: background margin mismatch at ({x},{y})",
                    caps.name
                );
                bg_pixels += 1;
                continue;
            }
            let band = (x / 16) as usize;
            if band == 0 {
                // sceneDepth = 0.20 < fragDepth = 0.40 -> hardware read-only DSV must occlude!
                assert_eq!(
                    got, OPAQUE_COL,
                    "{}: band 0 should be occluded by read-only DSV at ({x},{y})",
                    caps.name
                );
                occluded_pixels += 1;
            } else {
                let scene_z = BAND_DEPTHS[band];
                let frag_z = if band == 1 && (40..56).contains(&y) {
                    probe_pixels += 1;
                    0.45
                } else {
                    faded_pixels += 1;
                    PARTICLE_Z
                };
                let fade = ((scene_z - frag_z) * FADE_SCALE).clamp(0.0, 1.0);
                let exp = [
                    (fade * 255.0).round() as u8,
                    (scene_z * 255.0).round() as u8,
                    ((1.0 - fade) * 255.0).round() as u8,
                    255u8,
                ];
                for c in 0..4 {
                    let diff = got[c].abs_diff(exp[c]);
                    assert!(
                        diff <= 1,
                        "{}: soft-particle mismatch at ({x},{y}) band={band} frag_z={frag_z}: got={got:?} exp={exp:?}",
                        caps.name
                    );
                }
            }
        }
    }

    assert_eq!(bg_pixels, 1024);
    assert_eq!(occluded_pixels, 768);
    assert_eq!(faded_pixels, 2048);
    assert_eq!(probe_pixels, 256);

    eprintln!(
        "[entry747 ok] readonly_dsv_srv ({}): bg={bg_pixels} occluded={occluded_pixels} faded={faded_pixels} depth_write_off_probe={probe_pixels}",
        caps.name
    );

    cleanup_and_assert_zero_leaks(&mut exec, &res_ids, "readonly_dsv_srv");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Multi-stream Instancing (Slot 0 Vertex + Slot 1 Step 1 + Slot 2 Step 2)
//         with StartInstanceLocation + StartVertexLocation + BaseVertexLocation
// ============================================================================

#[test]
fn entry747_multistream_instancing_step_rate_and_offsets() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("multistream_instancing") else {
        return;
    };

    if !caps.vertex_divisor {
        eprintln!(
            "[entry747 skip] multistream_instancing: adapter `{}` lacks VK_EXT_vertex_attribute_divisor",
            caps.name
        );
        cleanup_and_assert_zero_leaks(&mut exec, &[], "multistream_instancing_skip");
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const W: u32 = 64;
    const H: u32 = 64;
    const BG: [u8; 4] = [14, 22, 34, 255];
    const CELL_W: u32 = 12;
    const CELL_H: u32 = 20;
    const START_VERTEX: u32 = 6;
    const BASE_VERTEX: i32 = 4;
    const START_INSTANCE: u32 = 2;

    let row_pitch = aligned_pitch(W * 4);
    let rb_bytes = (row_pitch * H) as u64;

    const VS_SRC: &str = r#"
struct VSIn {
    float2 local_pos : POSITION;
    float4 inst_xform : TEXCOORD0; // (x0_ndc, y0_ndc, scale_x, scale_y) from Slot 1 (step_rate=1)
    float2 inst_rg    : COLOR0;    // (r, g) from Slot 1 (step_rate=1)
    float2 pair_ba    : COLOR1;    // (b, a_tag) from Slot 2 (step_rate=2)
    uint   iid        : SV_InstanceID;
};
struct VSOut {
    float4 pos   : SV_Position;
    float4 color : COLOR0;
};
VSOut main(VSIn v) {
    VSOut o;
    float2 ndc = v.inst_xform.xy + v.local_pos * v.inst_xform.zw;
    o.pos = float4(ndc, 0.5, 1.0);
    // Fold SV_InstanceID into R so an un-subtracted gl_InstanceIndex immediately fails.
    float r = v.inst_rg.x + float(v.iid) * (8.0 / 255.0);
    o.color = float4(r, v.inst_rg.y, v.pair_ba.x, v.pair_ba.y);
    return o;
}
"#;

    const PS_SRC: &str = r#"
struct PSIn {
    float4 pos   : SV_Position;
    float4 color : COLOR0;
};
float4 main(PSIn i) : SV_Target {
    return i.color;
}
"#;

    let (vs_spv, _) = compile_hlsl_opt("e747_inst_vs.hlsl", VS_SRC, "main", "vs_5_0", 0);
    let (ps_spv, _) = compile_hlsl_opt(
        "e747_inst_ps.hlsl",
        PS_SRC,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    // Slot 0 (non-indexed VB): 6 poisoned sentinel vertices + 6 valid unit-quad triangle vertices
    let mut vb0_nonidx = Vec::new();
    for _ in 0..START_VERTEX {
        push_f32s(&mut vb0_nonidx, &[-9.0, -9.0]);
    }
    let tri_quad = [
        [0.0f32, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
    ];
    for v in tri_quad {
        push_f32s(&mut vb0_nonidx, &v);
    }

    // Slot 0 (indexed VB): 4 poisoned sentinel vertices + 4 unique unit-quad corners
    let mut vb0_idx = Vec::new();
    for _ in 0..BASE_VERTEX {
        push_f32s(&mut vb0_idx, &[-9.0, -9.0]);
    }
    let idx_corners = [[0.0f32, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    for v in idx_corners {
        push_f32s(&mut vb0_idx, &v);
    }
    let indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
    let mut ib_bytes = Vec::new();
    for &idx in &indices {
        ib_bytes.extend_from_slice(&idx.to_le_bytes());
    }

    // Slot 1 (step_rate = 1): 2 poisoned sentinels + 8 valid instances (4 columns x 2 rows)
    let mut vb1_bytes = Vec::new();
    for _ in 0..START_INSTANCE {
        push_f32s(&mut vb1_bytes, &[-5.0, -5.0, 0.1, 0.1, 1.0, 0.0]);
    }
    let mut expected_cells: Vec<(u32, u32, [u8; 4])> = Vec::new();
    let pair_ba_u8: [[u8; 2]; 4] = [[48, 220], [112, 230], [176, 240], [240, 250]];
    let scale_x = (CELL_W as f32 / W as f32) * 2.0;
    let scale_y = (CELL_H as f32 / H as f32) * 2.0;

    for iid in 0..8u32 {
        let col = iid % 4;
        let row = iid / 4;
        let px0 = 4 + col * 15;
        let py0 = 8 + row * 28;
        let x0_ndc = (px0 as f32 / W as f32) * 2.0 - 1.0;
        let y0_ndc = 1.0 - ((py0 + CELL_H) as f32 / H as f32) * 2.0;
        let r_base = 30u8 + (iid as u8) * 16;
        let g_val = 40u8 + (col as u8) * 50 + (row as u8) * 25;
        push_f32s(
            &mut vb1_bytes,
            &[
                x0_ndc,
                y0_ndc,
                scale_x,
                scale_y,
                r_base as f32 / 255.0,
                g_val as f32 / 255.0,
            ],
        );
        let pair_idx = (iid / 2) as usize;
        let r_final = r_base + (iid as u8) * 8;
        expected_cells.push((
            px0,
            py0,
            [
                r_final,
                g_val,
                pair_ba_u8[pair_idx][0],
                pair_ba_u8[pair_idx][1],
            ],
        ));
    }

    // Slot 2 (step_rate = 2): 2 poisoned sentinels (StartInstanceLocation = 2) + 4 pair entries
    let mut vb2_bytes = Vec::new();
    for _ in 0..START_INSTANCE {
        push_f32s(&mut vb2_bytes, &[0.0, 0.0]);
    }
    for ba in pair_ba_u8 {
        push_f32s(
            &mut vb2_bytes,
            &[ba[0] as f32 / 255.0, ba[1] as f32 / 255.0],
        );
    }

    const RT_NONIDX_ID: u64 = 747_200;
    const RT_IDX_ID: u64 = 747_201;
    const VB0_NONIDX_ID: u64 = 747_202;
    const VB0_IDX_ID: u64 = 747_203;
    const IB_ID: u64 = 747_204;
    const VB1_ID: u64 = 747_205;
    const VB2_ID: u64 = 747_206;
    const RB_NONIDX_ID: u64 = 747_207;
    const RB_IDX_ID: u64 = 747_208;
    const PSO_ID: u64 = 747_210;

    let res_ids = [
        RT_NONIDX_ID,
        RT_IDX_ID,
        VB0_NONIDX_ID,
        VB0_IDX_ID,
        IB_ID,
        VB1_ID,
        VB2_ID,
        RB_NONIDX_ID,
        RB_IDX_ID,
    ];

    let resources = vec![
        make_rtv_spec(RT_NONIDX_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_rtv_spec(RT_IDX_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_buffer_spec(VB0_NONIDX_ID, vb0_nonidx.len() as u64, true, false),
        make_buffer_spec(VB0_IDX_ID, vb0_idx.len() as u64, true, false),
        make_buffer_spec(IB_ID, ib_bytes.len() as u64, true, false),
        make_buffer_spec(VB1_ID, vb1_bytes.len() as u64, true, false),
        make_buffer_spec(VB2_ID, vb2_bytes.len() as u64, true, false),
        make_buffer_spec(RB_NONIDX_ID, rb_bytes, false, true),
        make_buffer_spec(RB_IDX_ID, rb_bytes, false, true),
    ];

    let vs_inputs = vec![
        ("POSITION".to_string(), 0, 0),
        ("TEXCOORD".to_string(), 0, 1),
        ("COLOR".to_string(), 0, 2),
        ("COLOR".to_string(), 1, 3),
    ];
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
            semantic_name: "TEXCOORD".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 1,
            aligned_byte_offset: 0,
            input_slot_class: 1,
            instance_data_step_rate: 1,
        },
        D3d12ExecInputElement {
            semantic_name: "COLOR".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 1,
            aligned_byte_offset: 16,
            input_slot_class: 1,
            instance_data_step_rate: 1,
        },
        D3d12ExecInputElement {
            semantic_name: "COLOR".to_string(),
            semantic_index: 1,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 2,
            aligned_byte_offset: 0,
            input_slot_class: 1,
            instance_data_step_rate: 2,
        },
    ];

    let pso = make_base_gfx_pso(
        PSO_ID,
        vs_spv,
        Some(ps_spv),
        vs_inputs,
        input_elements,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );

    let bg_f32 = [
        BG[0] as f32 / 255.0,
        BG[1] as f32 / 255.0,
        BG[2] as f32 / 255.0,
        1.0,
    ];

    let cmds = vec![
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        // Pass A: Non-indexed DrawInstanced with StartVertexLocation=6, StartInstanceLocation=2
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB0_NONIDX_ID, 0, 8), (VB1_ID, 0, 24), (VB2_ID, 0, 8)],
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_NONIDX_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_NONIDX_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_ID,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 8,
            first_vertex: START_VERTEX,
            first_instance: START_INSTANCE,
        },
        // Pass B: Indexed DrawIndexedInstanced with BaseVertexLocation=4, StartInstanceLocation=2
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB0_IDX_ID, 0, 8), (VB1_ID, 0, 24), (VB2_ID, 0, 8)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((IB_ID, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_IDX_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_IDX_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_ID,
            bindings: Vec::new(),
            index_count: 6,
            instance_count: 8,
            first_index: 0,
            vertex_offset: BASE_VERTEX,
            first_instance: START_INSTANCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: RT_NONIDX_ID,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: RT_IDX_ID,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_NONIDX_ID,
            dst_offset: 0,
            row_pitch,
            width: W,
            height: H,
            src_tex_id: RT_NONIDX_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_IDX_ID,
            dst_offset: 0,
            row_pitch,
            width: W,
            height: H,
            src_tex_id: RT_IDX_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let result = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[
                (VB0_NONIDX_ID, vb0_nonidx.as_slice()),
                (VB0_IDX_ID, vb0_idx.as_slice()),
                (IB_ID, ib_bytes.as_slice()),
                (VB1_ID, vb1_bytes.as_slice()),
                (VB2_ID, vb2_bytes.as_slice()),
            ],
            &[
                (RB_NONIDX_ID, rb_bytes as usize),
                (RB_IDX_ID, rb_bytes as usize),
            ],
            &[pso],
            &[],
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("execute_batch multistream_instancing");

    let pitch = row_pitch as usize;
    for (pass_name, rb_id) in [
        ("DrawInstanced", RB_NONIDX_ID),
        ("DrawIndexedInstanced", RB_IDX_ID),
    ] {
        let rb = find_rb(&result.readback_buffers, rb_id);
        let mut hit_pixels = 0u32;
        let mut bg_pixels = 0u32;
        for y in 0..H {
            for x in 0..W {
                let got = read_rgba(rb, pitch, x, y);
                let mut exp = BG;
                let mut in_cell = false;
                for &(cx, cy, col) in &expected_cells {
                    if x >= cx && x < cx + CELL_W && y >= cy && y < cy + CELL_H {
                        exp = col;
                        in_cell = true;
                        break;
                    }
                }
                assert_eq!(
                    got, exp,
                    "{} ({pass_name}): pixel mismatch at ({x},{y}): got={got:?} exp={exp:?}",
                    caps.name
                );
                if in_cell {
                    hit_pixels += 1;
                } else {
                    bg_pixels += 1;
                }
            }
        }
        assert_eq!(hit_pixels, 8 * CELL_W * CELL_H);
        assert_eq!(bg_pixels, W * H - hit_pixels);
    }

    eprintln!(
        "[entry747 ok] multistream_instancing ({}): DrawInstanced=4096/4096 exact, DrawIndexedInstanced=4096/4096 exact (step_rate=1 & 2, StartInstance=2, StartVertex=6, BaseVertex=4)",
        caps.name
    );

    cleanup_and_assert_zero_leaks(&mut exec, &res_ids, "multistream_instancing");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Live GPU SM6.0 Wave/Subgroup (CS) + 2x2 Quad Intrinsics (PS)
// ============================================================================

#[test]
fn entry747_gpu_wave_subgroup_and_ps_quad_intrinsics() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("wave_quad_intrinsics") else {
        return;
    };

    // Part A: Compute Shader SM6.0 Wave Intrinsics
    let run_wave_cs = caps.subgroup_size >= 4 && caps.subgroup_arithmetic;
    if !run_wave_cs {
        eprintln!(
            "[entry747 skip] wave_cs: adapter `{}` lacks subgroup arithmetic (size={}, arith={})",
            caps.name, caps.subgroup_size, caps.subgroup_arithmetic
        );
    }

    const THREAD_COUNT: usize = 64;
    const RECORD_WORDS: usize = 9;
    const CANARY: u32 = 0xCAFE_0747;
    const OUT_BUF_BYTES: u64 = (THREAD_COUNT * RECORD_WORDS * 4) as u64;

    const CS_WAVE_SRC: &str = r#"
RWStructuredBuffer<uint> gOut : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint tid = dtid.x;
    uint val = tid + 1u;
    uint lane_count = WaveGetLaneCount();
    uint lane_idx = WaveGetLaneIndex();
    uint active_sum = WaveActiveSum(val);
    uint prefix_sum = WavePrefixSum(val);
    uint4 ballot = WaveActiveBallot((tid & 1u) == 0u);
    uint first_tag = WaveReadLaneFirst(tid * 100u + 7u);

    uint base = tid * 9u;
    gOut[base + 0u] = tid;
    gOut[base + 1u] = lane_count;
    gOut[base + 2u] = lane_idx;
    gOut[base + 3u] = active_sum;
    gOut[base + 4u] = prefix_sum;
    gOut[base + 5u] = ballot.x;
    gOut[base + 6u] = ballot.y;
    gOut[base + 7u] = first_tag;
    gOut[base + 8u] = 0xCAFE0747u;
}
"#;

    // Part B: Pixel Shader 2x2 Quad Derivatives (ddx/ddy) + QuadReadAcrossX/Y/Diagonal
    const QW: u32 = 32;
    const QH: u32 = 32;
    let quad_pitch = aligned_pitch(QW * 16);
    let quad_rb_bytes = (quad_pitch * QH) as u64;

    const VS_QUAD_SRC: &str = r#"
struct VSOut {
    float4 pos : SV_Position;
    float2 px  : TEXCOORD0;
};
VSOut main(uint vid : SV_VertexID) {
    float2 uv = float2((vid == 1u) ? 2.0 : 0.0, (vid == 2u) ? 2.0 : 0.0);
    VSOut o;
    o.pos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.5, 1.0);
    o.px = uv * 32.0;
    return o;
}
"#;

    const PS_DERIV_SRC: &str = r#"
struct PSIn {
    float4 pos : SV_Position;
    float2 px  : TEXCOORD0;
};
float4 main(PSIn i) : SV_Target {
    float f = 3.0 * i.px.x + 5.0 * i.px.y;
    return float4(ddx(f), ddy(f), ddx(i.px.x), ddy(i.px.y));
}
"#;

    const PS_QUAD_EXCHANGE_SRC: &str = r#"
struct PSIn {
    float4 pos : SV_Position;
    float2 px  : TEXCOORD0;
};
float4 main(PSIn i) : SV_Target {
    float x = floor(i.pos.x);
    float y = floor(i.pos.y);
    float tag = x + y * 64.0;
    float qx = QuadReadAcrossX(tag);
    float qy = QuadReadAcrossY(tag);
    float qd = QuadReadAcrossDiagonal(tag);
    return float4(tag, qx, qy, qd);
}
"#;

    let (vs_quad_spv, _) = compile_hlsl_opt("e747_quad_vs.hlsl", VS_QUAD_SRC, "main", "vs_6_0", 0);
    let (ps_deriv_spv, _) = compile_hlsl_opt(
        "e747_quad_deriv_ps.hlsl",
        PS_DERIV_SRC,
        "main",
        "ps_6_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    const UAV_BUF_ID: u64 = 747_300;
    const RB_WAVE_ID: u64 = 747_301;
    const RT_DERIV_ID: u64 = 747_302;
    const RB_DERIV_ID: u64 = 747_303;
    const RT_QUAD_ID: u64 = 747_304;
    const RB_QUAD_ID: u64 = 747_305;
    const CS_PSO_ID: u64 = 747_310;
    const PSO_DERIV_ID: u64 = 747_311;
    const PSO_QUAD_ID: u64 = 747_312;

    let mut res_ids = vec![RT_DERIV_ID, RB_DERIV_ID];
    let mut resources = vec![
        make_rtv_spec(RT_DERIV_ID, QW, QH, DXGI_FORMAT_R32G32B32A32_FLOAT),
        make_buffer_spec(RB_DERIV_ID, quad_rb_bytes, false, true),
    ];
    let mut readback_reqs = vec![(RB_DERIV_ID, quad_rb_bytes as usize)];
    let mut gfx_psos = vec![make_base_gfx_pso(
        PSO_DERIV_ID,
        vs_quad_spv.clone(),
        Some(ps_deriv_spv),
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R32G32B32A32_FLOAT,
        0,
    )];
    let mut cs_psos = Vec::new();
    let mut cmds = Vec::new();

    if run_wave_cs {
        let (cs_spv, cs_bindings) =
            compile_hlsl_opt("e747_wave_cs.hlsl", CS_WAVE_SRC, "main", "cs_6_0", 0);
        let uav_bind = find_binding(&cs_bindings, 4, 0);
        res_ids.extend([UAV_BUF_ID, RB_WAVE_ID]);
        resources.extend([
            make_buffer_spec(UAV_BUF_ID, OUT_BUF_BYTES, false, false),
            make_buffer_spec(RB_WAVE_ID, OUT_BUF_BYTES, false, true),
        ]);
        readback_reqs.push((RB_WAVE_ID, OUT_BUF_BYTES as usize));
        cs_psos.push(D3d12ExecComputePsoSpec {
            id: CS_PSO_ID,
            cs_spirv: cs_spv,
            bindings: cs_bindings,
        });
        cmds.extend([
            D3d12ExecCommand::Dispatch {
                pso_id: CS_PSO_ID,
                bindings: vec![D3d12ExecBoundSlot {
                    spirv_binding: uav_bind.spirv_binding,
                    kind: uav_bind.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: UAV_BUF_ID,
                        offset: 0,
                        size: OUT_BUF_BYTES,
                    },
                }],
                x: 1,
                y: 1,
                z: 1,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: UAV_BUF_ID,
                before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: RB_WAVE_ID,
                dst_offset: 0,
                src_id: UAV_BUF_ID,
                src_offset: 0,
                num_bytes: OUT_BUF_BYTES,
            },
        ]);
    }

    cmds.extend([
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, QW as f32, QH as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, QW as i32, QH as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_DERIV_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_DERIV_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DERIV_ID,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: RT_DERIV_ID,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_DERIV_ID,
            dst_offset: 0,
            row_pitch: quad_pitch,
            width: QW,
            height: QH,
            src_tex_id: RT_DERIV_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    if caps.subgroup_quad {
        let (ps_quad_spv, _) = compile_hlsl_opt(
            "e747_quad_exchange_ps.hlsl",
            PS_QUAD_EXCHANGE_SRC,
            "main",
            "ps_6_0",
            PS_SPIRV_BINDING_OFFSET,
        );
        res_ids.extend([RT_QUAD_ID, RB_QUAD_ID]);
        resources.extend([
            make_rtv_spec(RT_QUAD_ID, QW, QH, DXGI_FORMAT_R32G32B32A32_FLOAT),
            make_buffer_spec(RB_QUAD_ID, quad_rb_bytes, false, true),
        ]);
        readback_reqs.push((RB_QUAD_ID, quad_rb_bytes as usize));
        gfx_psos.push(make_base_gfx_pso(
            PSO_QUAD_ID,
            vs_quad_spv,
            Some(ps_quad_spv),
            Vec::new(),
            Vec::new(),
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            0,
        ));
        cmds.extend([
            D3d12ExecCommand::ClearRtv {
                resource_id: RT_QUAD_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 0.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(RT_QUAD_ID, 0)],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_QUAD_ID,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: RT_QUAD_ID,
                before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_QUAD_ID,
                dst_offset: 0,
                row_pitch: quad_pitch,
                width: QW,
                height: QH,
                src_tex_id: RT_QUAD_ID,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
    } else {
        eprintln!(
            "[entry747 skip] ps_quad_exchange: adapter `{}` lacks VK_SUBGROUP_FEATURE_QUAD_BIT",
            caps.name
        );
    }

    let result = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[],
            &readback_reqs,
            &gfx_psos,
            &cs_psos,
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("execute_batch wave_quad_intrinsics");

    // Verify Part A: Compute Wave/Subgroup Intrinsics
    let mut observed_lane_count = 0u32;
    let mut observed_wave_count = 0usize;
    if run_wave_cs {
        let wave_rb = find_rb(&result.readback_buffers, RB_WAVE_ID);
        let words: Vec<u32> = wave_rb
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(words.len(), THREAD_COUNT * RECORD_WORDS);

        // Group threads by wave using WaveReadLaneFirst(tid * 100 + 7)
        let mut waves: BTreeMap<u32, Vec<[u32; RECORD_WORDS]>> = BTreeMap::new();
        for tid in 0..THREAD_COUNT {
            let mut rec = [0u32; RECORD_WORDS];
            rec.copy_from_slice(&words[tid * RECORD_WORDS..(tid + 1) * RECORD_WORDS]);
            assert_eq!(rec[0], tid as u32, "{}: tid mismatch", caps.name);
            assert_eq!(
                rec[8], CANARY,
                "{}: canary mismatch at tid={tid}",
                caps.name
            );
            let lc = rec[1];
            if observed_lane_count == 0 {
                observed_lane_count = lc;
            }
            assert_eq!(
                lc, observed_lane_count,
                "{}: inconsistent WaveGetLaneCount across threads",
                caps.name
            );
            assert!(
                lc.is_power_of_two() && (4..=64).contains(&lc),
                "{}: unexpected lane_count={lc}",
                caps.name
            );
            assert!(
                rec[2] < lc,
                "{}: lane_idx={} >= lane_count={lc}",
                caps.name,
                rec[2]
            );
            waves.entry(rec[7]).or_default().push(rec);
        }

        observed_wave_count = waves.len();
        assert_eq!(
            observed_wave_count * (observed_lane_count as usize),
            THREAD_COUNT,
            "{}: wave count ({observed_wave_count}) * lane_count ({observed_lane_count}) != {THREAD_COUNT}",
            caps.name
        );

        for (first_tag, members) in &waves {
            assert_eq!(
                members.len(),
                observed_lane_count as usize,
                "{}: wave first_tag={first_tag} has {} members, expected {observed_lane_count}",
                caps.name,
                members.len()
            );
            let mut lane_map: BTreeMap<u32, u32> = BTreeMap::new();
            let mut seen_lanes: BTreeSet<u32> = BTreeSet::new();
            for rec in members {
                assert!(
                    seen_lanes.insert(rec[2]),
                    "{}: duplicate lane_idx {} in wave {first_tag}",
                    caps.name,
                    rec[2]
                );
                lane_map.insert(rec[2], rec[0]);
            }
            let lane0_tid = *lane_map.get(&0).expect("wave must contain lane 0");
            assert_eq!(
                *first_tag,
                lane0_tid * 100 + 7,
                "{}: WaveReadLaneFirst mismatch",
                caps.name
            );

            let exp_active_sum: u32 = lane_map.values().map(|&t| t + 1).sum();
            let mut exp_ballot: u64 = 0;
            for (&lane_idx, &tid) in &lane_map {
                if (tid & 1) == 0 {
                    exp_ballot |= 1u64 << lane_idx;
                }
            }
            let exp_ballot_x = (exp_ballot & 0xFFFF_FFFF) as u32;
            let exp_ballot_y = ((exp_ballot >> 32) & 0xFFFF_FFFF) as u32;

            let mut running_prefix = 0u32;
            let mut exp_prefix_by_lane: BTreeMap<u32, u32> = BTreeMap::new();
            for (&lane_idx, &tid) in &lane_map {
                exp_prefix_by_lane.insert(lane_idx, running_prefix);
                running_prefix += tid + 1;
            }

            for rec in members {
                let tid = rec[0];
                let lane_idx = rec[2];
                assert_eq!(
                    rec[3], exp_active_sum,
                    "{}: WaveActiveSum mismatch at tid={tid} lane={lane_idx}",
                    caps.name
                );
                assert_eq!(
                    rec[4], exp_prefix_by_lane[&lane_idx],
                    "{}: WavePrefixSum mismatch at tid={tid} lane={lane_idx}",
                    caps.name
                );
                assert_eq!(
                    rec[5], exp_ballot_x,
                    "{}: WaveActiveBallot.x mismatch at tid={tid} lane={lane_idx}",
                    caps.name
                );
                assert_eq!(
                    rec[6], exp_ballot_y,
                    "{}: WaveActiveBallot.y mismatch at tid={tid} lane={lane_idx}",
                    caps.name
                );
            }
        }
    }

    // Verify Part B1: Pixel Shader ddx / ddy
    let deriv_rb = find_rb(&result.readback_buffers, RB_DERIV_ID);
    let pitch = quad_pitch as usize;
    for y in 0..QH {
        for x in 0..QW {
            let got = read_rgba32f(deriv_rb, pitch, x, y);
            let exp = [3.0f32, 5.0, 1.0, 1.0];
            for c in 0..4 {
                assert!(
                    (got[c] - exp[c]).abs() <= 1e-4,
                    "{}: PS ddx/ddy mismatch at ({x},{y}) ch={c}: got={got:?} exp={exp:?}",
                    caps.name
                );
            }
        }
    }

    // Verify Part B2: Pixel Shader QuadReadAcrossX / Y / Diagonal
    let mut quad_pixels_verified = 0u32;
    if caps.subgroup_quad {
        let quad_rb = find_rb(&result.readback_buffers, RB_QUAD_ID);
        for y in 0..QH {
            for x in 0..QW {
                let got = read_rgba32f(quad_rb, pitch, x, y);
                let exp = [
                    (x + y * 64) as f32,
                    ((x ^ 1) + y * 64) as f32,
                    (x + (y ^ 1) * 64) as f32,
                    ((x ^ 1) + (y ^ 1) * 64) as f32,
                ];
                for c in 0..4 {
                    assert!(
                        (got[c] - exp[c]).abs() <= 1e-4,
                        "{}: PS QuadReadAcross mismatch at ({x},{y}) ch={c}: got={got:?} exp={exp:?}",
                        caps.name
                    );
                }
                quad_pixels_verified += 1;
            }
        }
        assert_eq!(quad_pixels_verified, QW * QH);
    }

    eprintln!(
        "[entry747 ok] wave_quad_intrinsics ({}): cs_waves={observed_wave_count}x{observed_lane_count} (64/64 threads exact), ps_ddx_ddy=1024/1024 exact, ps_quad_exchange={quad_pixels_verified}/1024 exact",
        caps.name
    );

    cleanup_and_assert_zero_leaks(&mut exec, &res_ids, "wave_quad_intrinsics");
    let _ = std::fs::remove_dir_all(&cache_dir);
}
