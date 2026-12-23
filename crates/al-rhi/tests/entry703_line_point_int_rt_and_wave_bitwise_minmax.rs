//! Entry #703: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. Non-Triangle Topologies (`LINESTRIP`, `LINELIST`, and `POINTLIST`):
//!    clears a `64x64` `R8G8B8A8_UNORM` render target to `[10, 20, 30, 255]`, draws an
//!    axis-aligned rectangle outline spanning pixel centers `x in [8.5, 55.5]`, `y in [8.5, 55.5]`
//!    via `LINESTRIP` (5 vertices closing the loop, green), an interior horizontal and vertical
//!    crosshair (`y=32.5` and `x=32.5` from `16.5..47.5`) via `LINELIST` (4 vertices, red), and
//!    4 corner points `(4.5, 4.5)`, `(59.5, 4.5)`, `(4.5, 59.5)`, `(59.5, 59.5)` via `POINTLIST`
//!    (yellow). Verifies exact lit pixel hits on every border side, crosshair arm, and all 4
//!    corner points plus untouched interior and exterior background (`max_diff = 0`).
//! 2. Integer Texture `Load()` (`R32G32B32A32_UINT` + `R16G16_SINT`) -> Integer Render Target
//!    (`R32G32B32A32_SINT`) Bit-Exact Arithmetic: uploads a `16x16` `R32G32B32A32_UINT` texture
//!    and a `16x16` `R16G16_SINT` texture containing deterministic positive and negative signed
//!    16-bit values (including `-12345`, `-32768`, `32767`). Draws a centered quad onto a `32x32`
//!    `R32G32B32A32_SINT` render target cleared to `[-999, 777, -555, 333]`, loads texels via
//!    `.Load()` and outputs exact integer arithmetic with no float round-trip, and verifies
//!    100% bit-exact `[i32; 4]` readback across all interior and untouched cleared border pixels.
//! 3. SM6.0 Compute Wave Intrinsics (`WaveReadLaneFirst`, `WaveReadLaneAt`, `WaveActiveBitAnd`,
//!    `WaveActiveBitOr`, `WaveActiveBitXor`, `WaveActiveMin`, `WaveActiveMax`): dispatches a
//!    64-thread `cs_6_0` compute shader (`[numthreads(64, 1, 1)]`) that adapts dynamically to
//!    `WaveGetLaneCount()` (Wave32 on RTX 4060 Ti, Wave8 on Lavapipe) and writes 9-word records
//!    per thread into an `RWStructuredBuffer`, then verifies 100% bit-exact equality against the
//!    CPU per-wave reference on both adapters.
//! 4. Zero-Leak Teardown: asserts `active_slabs=0`, `resident_bytes=0`, `pending_res=0`,
//!    `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on all 3 tests on both adapters.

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
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_UINT: u32 = 3;
const DXGI_FORMAT_R32G32B32A32_SINT: u32 = 4;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R16G16_SINT: u32 = 38;

const D3D_PRIMITIVE_TOPOLOGY_POINTLIST: u32 = 1;
const D3D_PRIMITIVE_TOPOLOGY_LINELIST: u32 = 2;
const D3D_PRIMITIVE_TOPOLOGY_LINESTRIP: u32 = 3;
const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

struct AdapterCaps {
    name: String,
    wave_ops: bool,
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry703")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry703_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry703 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        name: info.device_name.clone(),
        wave_ops: vk_dev.subgroup_size() >= 4,
    };
    eprintln!(
        "[entry703] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} subgroup_size={}",
        caps.name,
        info.vendor_id,
        info.device_id,
        vk_dev.subgroup_size(),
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

fn base_gfx_pso(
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
        num_rts: u32::from(rtv_format != 0),
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    }
}

fn srv_slot(
    spirv_binding: u32,
    stages: u32,
    resource_id: u64,
    dxgi_format: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 1,
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id,
            most_detailed_mip: 0,
            mip_levels: 1,
            dxgi_format,
            view_dimension: D3D_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size: 1,
        },
    }
}

fn uav_buf_slot(
    spirv_binding: u32,
    stages: u32,
    resource_id: u64,
    size: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 4,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id,
            offset: 0,
            size,
        },
    }
}

fn barrier_cmd(id: u64, before: u32, after: u32) -> D3d12ExecCommand {
    D3d12ExecCommand::ResourceBarrier {
        resource_id: id,
        before,
        after,
    }
}

fn find_readback(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn sample_rgba8(buf: &[u8], pitch: u32, x: u32, y: u32) -> [u8; 4] {
    let off = (y * pitch + x * 4) as usize;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_i32(buf: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn max_channel_diff(a: [u8; 4], b: [u8; 4]) -> u8 {
    let mut max_d = 0u8;
    for c in 0..4 {
        max_d = max_d.max(a[c].abs_diff(b[c]));
    }
    max_d
}

fn cleanup_and_check_leaks(exec: &mut D3d12VkExecutor, ids: &[u64], label: &str) {
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    let _ = exec.evict_resources(ids);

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

    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry703 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={:?}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
        recycled,
    );
    assert_eq!(
        ring.active_slab_count, 0,
        "{label}: active slab leak remains"
    );
    assert_eq!(
        ring.resident_slab_bytes, 0,
        "{label}: resident slab byte leak remains"
    );
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: pending resource destroys remain"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending slab retires remain"
    );
    assert_eq!(tracked, 0, "{label}: tracked byte leak");
    assert_eq!(recycled, (0, 0), "{label}: recycled slab leak");
}

// ============================================================================
// Test 1: Non-Triangle Topologies (LINESTRIP, LINELIST, POINTLIST)
// ============================================================================

#[test]
fn test_entry703_non_triangle_topologies_linestrip_linelist_pointlist() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("line_point_topologies") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const ROW_PITCH: u32 = aligned_pitch(W * 4);
    const RB_BYTES: u64 = (ROW_PITCH * H) as u64;

    let bg: [u8; 4] = [10, 20, 30, 255];
    let bg_f = [
        f32::from(bg[0]) / 255.0,
        f32::from(bg[1]) / 255.0,
        f32::from(bg[2]) / 255.0,
        1.0,
    ];
    let green: [u8; 4] = [0, 255, 0, 255];
    let red: [u8; 4] = [255, 0, 0, 255];
    let yellow: [u8; 4] = [255, 255, 0, 255];

    const VS_RECT_HLSL: &str = r#"
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut main(uint vid : SV_VertexID) {
    float2 pts[5] = {
        float2( 8.5,  8.5),
        float2(55.5,  8.5),
        float2(55.5, 55.5),
        float2( 8.5, 55.5),
        float2( 8.5,  8.5),
    };
    float2 p = pts[vid];
    VSOut o;
    o.pos = float4((p.x / 64.0) * 2.0 - 1.0, 1.0 - (p.y / 64.0) * 2.0, 0.0, 1.0);
    o.col = float4(0.0, 1.0, 0.0, 1.0);
    return o;
}
"#;

    const VS_CROSS_HLSL: &str = r#"
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut main(uint vid : SV_VertexID) {
    float2 pts[4] = {
        float2(16.5, 32.5),
        float2(47.5, 32.5),
        float2(32.5, 16.5),
        float2(32.5, 47.5),
    };
    float2 p = pts[vid];
    VSOut o;
    o.pos = float4((p.x / 64.0) * 2.0 - 1.0, 1.0 - (p.y / 64.0) * 2.0, 0.0, 1.0);
    o.col = float4(1.0, 0.0, 0.0, 1.0);
    return o;
}
"#;

    const VS_POINTS_HLSL: &str = r#"
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut main(uint vid : SV_VertexID) {
    float2 pts[4] = {
        float2( 4.5,  4.5),
        float2(59.5,  4.5),
        float2( 4.5, 59.5),
        float2(59.5, 59.5),
    };
    float2 p = pts[vid];
    VSOut o;
    o.pos = float4((p.x / 64.0) * 2.0 - 1.0, 1.0 - (p.y / 64.0) * 2.0, 0.0, 1.0);
    o.col = float4(1.0, 1.0, 0.0, 1.0);
    return o;
}
"#;

    const PS_HLSL: &str = r#"
struct PSIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 main(PSIn inp) : SV_Target0 {
    return inp.col;
}
"#;

    let (vs_rect, b_vs_rect) = compile_hlsl_opt("e703_rect_vs", VS_RECT_HLSL, "main", "vs_5_0", 0);
    let (vs_cross, b_vs_cross) =
        compile_hlsl_opt("e703_cross_vs", VS_CROSS_HLSL, "main", "vs_5_0", 0);
    let (vs_pts, b_vs_pts) = compile_hlsl_opt("e703_pts_vs", VS_POINTS_HLSL, "main", "vs_5_0", 0);
    let (ps_spv, b_ps) = compile_hlsl_opt(
        "e703_solid_ps",
        PS_HLSL,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    const ID_RT: u64 = 703_101;
    const ID_RB: u64 = 703_102;
    const ID_PSO_RECT: u64 = 703_110;
    const ID_PSO_CROSS: u64 = 703_111;
    const ID_PSO_PTS: u64 = 703_112;

    let resources = vec![
        make_tex2d_spec(ID_RT, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(ID_RB, RB_BYTES, false, true),
    ];

    let mut binds_rect = b_vs_rect;
    binds_rect.extend(b_ps.iter().copied());
    let mut binds_cross = b_vs_cross;
    binds_cross.extend(b_ps.iter().copied());
    let mut binds_pts = b_vs_pts;
    binds_pts.extend(b_ps);

    let psos = vec![
        base_gfx_pso(
            ID_PSO_RECT,
            vs_rect,
            ps_spv.clone(),
            binds_rect,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        base_gfx_pso(
            ID_PSO_CROSS,
            vs_cross,
            ps_spv.clone(),
            binds_cross,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        base_gfx_pso(
            ID_PSO_PTS,
            vs_pts,
            ps_spv,
            binds_pts,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
    ];

    let cmds = vec![
        barrier_cmd(ID_RT, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_LINESTRIP),
        D3d12ExecCommand::DrawInstanced {
            pso_id: ID_PSO_RECT,
            bindings: Vec::new(),
            vertex_count: 5,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_LINELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: ID_PSO_CROSS,
            bindings: Vec::new(),
            vertex_count: 4,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: ID_PSO_PTS,
            bindings: Vec::new(),
            vertex_count: 4,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            ID_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[],
            &[(ID_RB, RB_BYTES as usize)],
            &psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute line_point_topologies");
    assert_eq!(batch.draw_calls, 3);

    let pixels = find_readback(&batch.readback_buffers, ID_RB);

    // Count all lit pixels by color and enforce exact pixel expectations.
    let mut max_diff = 0u8;
    let mut green_hits = 0u32;
    let mut red_hits = 0u32;
    let mut yellow_hits = 0u32;
    let mut bg_hits = 0u32;

    let corners = [(4u32, 4u32), (59, 4), (4, 59), (59, 59)];

    for y in 0..H {
        for x in 0..W {
            let px = sample_rgba8(pixels, ROW_PITCH, x, y);
            // Both RTX 4060 Ti and Lavapipe follow half-open diamond-exit rasterization on exact
            // pixel-center axis-aligned segments: [8.5, 55.5] lights [8..=54] along each edge
            // (so (8,8), (55,8), and (8,55) are lit while (55,55) remains background: 187 px),
            // and crosshair segments [16.5, 47.5] light [16..=46] on both arms (61 px).
            let on_rect = ((y == 8 || y == 55) && (8..=54).contains(&x))
                || ((x == 8 || x == 55) && (8..=54).contains(&y));
            let on_cross =
                (y == 32 && (16..=46).contains(&x)) || (x == 32 && (16..=46).contains(&y));
            let on_corner = corners.contains(&(x, y));

            if on_corner {
                let d = max_channel_diff(px, yellow);
                max_diff = max_diff.max(d);
                assert_eq!(
                    d, 0,
                    "POINTLIST corner ({x},{y}) mismatch: actual={px:?} expected={yellow:?}"
                );
                yellow_hits += 1;
            } else if on_rect {
                let d = max_channel_diff(px, green);
                max_diff = max_diff.max(d);
                assert_eq!(
                    d, 0,
                    "LINESTRIP border ({x},{y}) mismatch: actual={px:?} expected={green:?}"
                );
                green_hits += 1;
            } else if on_cross {
                let d = max_channel_diff(px, red);
                max_diff = max_diff.max(d);
                assert_eq!(
                    d, 0,
                    "LINELIST crosshair ({x},{y}) mismatch: actual={px:?} expected={red:?}"
                );
                red_hits += 1;
            } else {
                let d = max_channel_diff(px, bg);
                max_diff = max_diff.max(d);
                assert_eq!(
                    d, 0,
                    "background pixel ({x},{y}) unexpectedly modified: actual={px:?} expected={bg:?}"
                );
                bg_hits += 1;
            }
        }
    }

    assert_eq!(
        green_hits, 187,
        "LINESTRIP must light exact half-open union (187 border pixels)"
    );
    assert_eq!(
        red_hits, 61,
        "LINELIST crosshair must light exact half-open union (61 pixels)"
    );
    assert_eq!(yellow_hits, 4, "POINTLIST must light all 4 corner points");
    assert_eq!(bg_hits, 3844, "untouched background pixel count mismatch");
    assert_eq!(green_hits + red_hits + yellow_hits + bg_hits, W * H);

    eprintln!(
        "[entry703 PASS] line_point_topologies on `{}`: green={} red={} yellow={} bg={} max_diff={max_diff}",
        caps.name, green_hits, red_hits, yellow_hits, bg_hits
    );

    cleanup_and_check_leaks(&mut exec, &[ID_RT, ID_RB], "line_point_topologies");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Integer Texture Load (R32G32B32A32_UINT + R16G16_SINT) -> R32G32B32A32_SINT RT
// ============================================================================

fn expected_u32_texel(x: u32, y: u32) -> [u32; 4] {
    let idx = y * 16 + x;
    let r = 0x8000_0000u32.wrapping_add(idx.wrapping_mul(0x0101_0037));
    let g = 0x0001_2345u32
        .wrapping_add(x.wrapping_mul(1009))
        .wrapping_add(y.wrapping_mul(2027));
    let b = 0xDEAD_BEEFu32 ^ idx.wrapping_mul(0x0004_0103);
    let a = ((x * 17 + y * 31) & 0xFFFF) | ((idx.wrapping_mul(257) & 0x7FFF) << 16);
    [r, g, b, a]
}

fn expected_s16_texel(x: u32, y: u32) -> [i16; 2] {
    match (x, y) {
        (0, 0) => [-12345, -32768],
        (1, 0) => [32767, -12345],
        (2, 0) => [-32768, 32767],
        (15, 15) => [-1, 0],
        _ => {
            let sx = ((x as i32 * 2131 - y as i32 * 1973) - 16000) as i16;
            let sy = ((y as i32 * 2801 - x as i32 * 1451) + 5000) as i16;
            [sx, sy]
        }
    }
}

fn expected_int_rt_pixel(u: [u32; 4], s: [i16; 2]) -> [i32; 4] {
    let sx = i32::from(s[0]);
    let sy = i32::from(s[1]);
    let out_x = (u[0] as i32).wrapping_add(sx);
    let out_y = (u[1] as i32).wrapping_sub(sy.wrapping_mul(3));
    let out_z = ((u[2] ^ (sx as u32)) as i32).wrapping_sub((u[3] & 0xFFFF) as i32);
    let out_w = sx
        .wrapping_mul(7)
        .wrapping_sub(sy.wrapping_mul(5))
        .wrapping_add((u[3] >> 16) as i32);
    [out_x, out_y, out_z, out_w]
}

#[test]
fn test_entry703_integer_tex_load_to_sint_render_target() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("int_tex_load_sint_rt") else {
        return;
    };

    const TEX_W: u32 = 16;
    const TEX_H: u32 = 16;
    const RT_W: u32 = 32;
    const RT_H: u32 = 32;

    const U32_PITCH: u32 = aligned_pitch(TEX_W * 16);
    const S16_PITCH: u32 = aligned_pitch(TEX_W * 4);
    const RT_PITCH: u32 = aligned_pitch(RT_W * 16);
    const RB_BYTES: u64 = (RT_PITCH * RT_H) as u64;

    let mut u32_bytes = vec![0u8; (U32_PITCH * TEX_H) as usize];
    let mut s16_bytes = vec![0u8; (S16_PITCH * TEX_H) as usize];
    for y in 0..TEX_H {
        for x in 0..TEX_W {
            let u = expected_u32_texel(x, y);
            let uoff = (y * U32_PITCH + x * 16) as usize;
            for c in 0..4 {
                u32_bytes[uoff + c * 4..uoff + c * 4 + 4].copy_from_slice(&u[c].to_le_bytes());
            }
            let s = expected_s16_texel(x, y);
            let soff = (y * S16_PITCH + x * 4) as usize;
            s16_bytes[soff..soff + 2].copy_from_slice(&s[0].to_le_bytes());
            s16_bytes[soff + 2..soff + 4].copy_from_slice(&s[1].to_le_bytes());
        }
    }

    let clear_i32: [i32; 4] = [-999, 777, -555, 333];
    let clear_f32: [f32; 4] = [
        clear_i32[0] as f32,
        clear_i32[1] as f32,
        clear_i32[2] as f32,
        clear_i32[3] as f32,
    ];

    const VS_HLSL: &str = r#"
struct VSOut {
    float4 pos : SV_Position;
};
VSOut main(uint vid : SV_VertexID) {
    // Centered quad spanning pixel coordinates [8..24) x [8..24) inside 32x32 target.
    float2 corners[6] = {
        float2( 8.0,  8.0),
        float2(24.0,  8.0),
        float2( 8.0, 24.0),
        float2( 8.0, 24.0),
        float2(24.0,  8.0),
        float2(24.0, 24.0),
    };
    float2 p = corners[vid];
    VSOut o;
    o.pos = float4((p.x / 32.0) * 2.0 - 1.0, 1.0 - (p.y / 32.0) * 2.0, 0.0, 1.0);
    return o;
}
"#;

    const PS_HLSL: &str = r#"
Texture2D<uint4> g_u32_tex : register(t0);
Texture2D<int2> g_s16_tex : register(t1);

int4 main(float4 pos : SV_Position) : SV_Target0 {
    int2 tc = int2(floor(pos.xy)) - int2(8, 8);
    uint4 u = g_u32_tex.Load(int3(tc, 0));
    int2 s = g_s16_tex.Load(int3(tc, 0));
    int out_x = asint(u.x + asuint(s.x));
    int out_y = asint(u.y - asuint(s.y * 3));
    int out_z = asint((u.z ^ asuint(s.x)) - (u.w & 0xFFFFu));
    int out_w = (s.x * 7) - (s.y * 5) + int(u.w >> 16);
    return int4(out_x, out_y, out_z, out_w);
}
"#;

    let (vs_spv, vs_b) = compile_hlsl_opt("e703_int_vs", VS_HLSL, "main", "vs_5_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "e703_int_ps",
        PS_HLSL,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let b_u32 = find_binding(&ps_b, 1, 0).spirv_binding;
    let b_s16 = find_binding(&ps_b, 1, 1).spirv_binding;

    let mut all_binds = vs_b;
    all_binds.extend(ps_b);

    const ID_UP_U32: u64 = 703_201;
    const ID_UP_S16: u64 = 703_202;
    const ID_TEX_U32: u64 = 703_203;
    const ID_TEX_S16: u64 = 703_204;
    const ID_RT: u64 = 703_205;
    const ID_RB: u64 = 703_206;
    const ID_PSO: u64 = 703_210;

    let resources = vec![
        make_buffer_spec(ID_UP_U32, u32_bytes.len() as u64, true, false),
        make_buffer_spec(ID_UP_S16, s16_bytes.len() as u64, true, false),
        make_tex2d_spec(
            ID_TEX_U32,
            TEX_W,
            TEX_H,
            DXGI_FORMAT_R32G32B32A32_UINT,
            false,
            false,
        ),
        make_tex2d_spec(
            ID_TEX_S16,
            TEX_W,
            TEX_H,
            DXGI_FORMAT_R16G16_SINT,
            false,
            false,
        ),
        make_tex2d_spec(
            ID_RT,
            RT_W,
            RT_H,
            DXGI_FORMAT_R32G32B32A32_SINT,
            false,
            true,
        ),
        make_buffer_spec(ID_RB, RB_BYTES, false, true),
    ];

    let pso = base_gfx_pso(
        ID_PSO,
        vs_spv,
        ps_spv,
        all_binds,
        DXGI_FORMAT_R32G32B32A32_SINT,
    );

    let cmds = vec![
        barrier_cmd(ID_TEX_U32, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        barrier_cmd(ID_TEX_S16, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX_U32,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_UP_U32,
            src_offset: 0,
            row_pitch: U32_PITCH,
            width: TEX_W,
            height: TEX_H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX_S16,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_UP_S16,
            src_offset: 0,
            row_pitch: S16_PITCH,
            width: TEX_W,
            height: TEX_H,
            depth: 1,
        },
        barrier_cmd(
            ID_TEX_U32,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_TEX_S16,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(ID_RT, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: ID_PSO,
            bindings: vec![
                srv_slot(
                    b_u32,
                    SHADER_STAGE_PIXEL_BIT,
                    ID_TEX_U32,
                    DXGI_FORMAT_R32G32B32A32_UINT,
                ),
                srv_slot(
                    b_s16,
                    SHADER_STAGE_PIXEL_BIT,
                    ID_TEX_S16,
                    DXGI_FORMAT_R16G16_SINT,
                ),
            ],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            ID_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB,
            dst_offset: 0,
            row_pitch: RT_PITCH,
            width: RT_W,
            height: RT_H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let uploads = vec![
        (ID_UP_U32, u32_bytes.as_slice()),
        (ID_UP_S16, s16_bytes.as_slice()),
    ];
    let batch = exec
        .execute_batch(
            &resources,
            &uploads,
            &[(ID_RB, RB_BYTES as usize)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute int_tex_load_sint_rt");
    assert_eq!(batch.draw_calls, 1);

    let data = find_readback(&batch.readback_buffers, ID_RB);
    let mut interior_matched = 0u32;
    let mut border_matched = 0u32;

    for y in 0..RT_H {
        for x in 0..RT_W {
            let off = (y * RT_PITCH + x * 16) as usize;
            let actual = [
                read_i32(data, off),
                read_i32(data, off + 4),
                read_i32(data, off + 8),
                read_i32(data, off + 12),
            ];
            if (8..24).contains(&x) && (8..24).contains(&y) {
                let u = expected_u32_texel(x - 8, y - 8);
                let s = expected_s16_texel(x - 8, y - 8);
                let exp = expected_int_rt_pixel(u, s);
                assert_eq!(
                    actual, exp,
                    "interior ({x},{y}) bit-exact mismatch: actual={actual:?} expected={exp:?} u={u:?} s={s:?}"
                );
                interior_matched += 1;
            } else {
                assert_eq!(
                    actual, clear_i32,
                    "cleared border ({x},{y}) mismatch: actual={actual:?} expected={clear_i32:?}"
                );
                border_matched += 1;
            }
        }
    }

    assert_eq!(interior_matched, 256);
    assert_eq!(border_matched, 768);

    eprintln!(
        "[entry703 PASS] int_tex_load_sint_rt on `{}`: interior={interior_matched}/256 border={border_matched}/768 bit-exact",
        caps.name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[ID_UP_U32, ID_UP_S16, ID_TEX_U32, ID_TEX_S16, ID_RT, ID_RB],
        "int_tex_load_sint_rt",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: SM6.0 Compute Wave Intrinsics (ReadLaneFirst/At, BitAnd/Or/Xor, Min/Max)
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct WaveRecord {
    wave_size: u32,
    lane_idx: u32,
    read_first: u32,
    read_at_last: u32,
    bit_and: u32,
    bit_or: u32,
    bit_xor: u32,
    min_val: u32,
    max_val: u32,
}

fn cpu_wave_val(tid: u32, lane: u32, wsize: u32) -> u32 {
    let wave_id = tid / wsize;
    let wave_tag = 0xA500_0000u32 | ((wave_id & 0xFF) << 16);
    wave_tag | 0x0000_8100u32 | (((tid.wrapping_mul(37).wrapping_add(13)) & 0x7F) << 1) | (lane & 1)
}

fn cpu_wave_mm_val(tid: u32, lane: u32, wsize: u32) -> u32 {
    let wave_id = tid / wsize;
    0x1000u32 + wave_id * 1000 + ((lane * 29 + 7 + wave_id * 13) % 97)
}

#[test]
fn test_entry703_sm60_compute_wave_bitwise_minmax_and_lane_reads() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("wave_bitwise_minmax") else {
        return;
    };

    if !caps.wave_ops {
        eprintln!(
            "[entry703 skip] wave_bitwise_minmax: adapter `{}` lacks subgroup ops",
            caps.name
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const THREAD_COUNT: u32 = 64;
    const RECORD_WORDS: usize = 9;
    const RECORD_BYTES: usize = RECORD_WORDS * 4;
    const BUF_BYTES: u64 = (THREAD_COUNT as usize * RECORD_BYTES) as u64;

    const CS_HLSL: &str = r#"
struct WaveRec {
    uint wave_size;
    uint lane_idx;
    uint read_first;
    uint read_at_last;
    uint bit_and;
    uint bit_or;
    uint bit_xor;
    uint min_val;
    uint max_val;
};

RWStructuredBuffer<WaveRec> OutRecs : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint tid = dtid.x;
    uint lane = WaveGetLaneIndex();
    uint wsize = WaveGetLaneCount();
    uint wave_id = tid / wsize;
    uint wave_tag = 0xA5000000u | ((wave_id & 0xFFu) << 16);
    uint val = wave_tag | 0x00008100u | (((tid * 37u + 13u) & 0x7Fu) << 1) | (lane & 1u);
    uint mm_val = 0x1000u + wave_id * 1000u + ((lane * 29u + 7u + wave_id * 13u) % 97u);

    WaveRec r;
    r.wave_size = wsize;
    r.lane_idx = lane;
    r.read_first = WaveReadLaneFirst(val);
    r.read_at_last = WaveReadLaneAt(val, wsize - 1u);
    r.bit_and = WaveActiveBitAnd(val);
    r.bit_or = WaveActiveBitOr(val);
    r.bit_xor = WaveActiveBitXor(val);
    r.min_val = WaveActiveMin(mm_val);
    r.max_val = WaveActiveMax(mm_val);
    OutRecs[tid] = r;
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_opt("e703_wave_cs", CS_HLSL, "main", "cs_6_0", 0);
    let b_uav = find_binding(&cs_b, 4, 0).spirv_binding;

    const ID_UAV: u64 = 703_301;
    const ID_RB: u64 = 703_302;
    const ID_CS_PSO: u64 = 703_310;

    let resources = vec![
        make_buffer_spec(ID_UAV, BUF_BYTES, false, false),
        make_buffer_spec(ID_RB, BUF_BYTES, false, true),
    ];

    let cs_pso = D3d12ExecComputePsoSpec {
        id: ID_CS_PSO,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };

    let cmds = vec![
        barrier_cmd(ID_UAV, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        D3d12ExecCommand::Dispatch {
            pso_id: ID_CS_PSO,
            bindings: vec![uav_buf_slot(
                b_uav,
                SHADER_STAGE_COMPUTE_BIT,
                ID_UAV,
                BUF_BYTES,
            )],
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            ID_UAV,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_RB,
            dst_offset: 0,
            src_id: ID_UAV,
            src_offset: 0,
            num_bytes: BUF_BYTES,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[],
            &[(ID_RB, BUF_BYTES as usize)],
            &[],
            &[cs_pso],
            &cmds,
            None,
        )
        .expect("execute wave_bitwise_minmax");
    assert_eq!(batch.compute_dispatches, 1);

    let data = find_readback(&batch.readback_buffers, ID_RB);
    let mut records = Vec::with_capacity(THREAD_COUNT as usize);
    for tid in 0..THREAD_COUNT {
        let base = tid as usize * RECORD_BYTES;
        records.push(WaveRecord {
            wave_size: read_u32(data, base),
            lane_idx: read_u32(data, base + 4),
            read_first: read_u32(data, base + 8),
            read_at_last: read_u32(data, base + 12),
            bit_and: read_u32(data, base + 16),
            bit_or: read_u32(data, base + 20),
            bit_xor: read_u32(data, base + 24),
            min_val: read_u32(data, base + 28),
            max_val: read_u32(data, base + 32),
        });
    }

    let reported_wsize = records[0].wave_size;
    assert!(
        reported_wsize >= 4 && reported_wsize.is_power_of_two() && reported_wsize <= 128,
        "unexpected WaveGetLaneCount: {reported_wsize}"
    );

    // Group threads into waves by their WaveReadLaneFirst value (unique per wave).
    let mut waves: BTreeMap<u32, Vec<(u32, WaveRecord)>> = BTreeMap::new();
    for (tid, rec) in records.iter().copied().enumerate() {
        assert_eq!(
            rec.wave_size, reported_wsize,
            "tid={tid} inconsistent wave_size: {} vs {reported_wsize}",
            rec.wave_size
        );
        assert!(
            rec.lane_idx < reported_wsize,
            "tid={tid} lane_idx out of range: {} >= {reported_wsize}",
            rec.lane_idx
        );
        waves
            .entry(rec.read_first)
            .or_default()
            .push((tid as u32, rec));
    }

    let mut total_verified = 0u32;
    for (first_val, members) in &waves {
        let mut seen_lanes = BTreeSet::new();
        let mut exp_and = u32::MAX;
        let mut exp_or = 0u32;
        let mut exp_xor = 0u32;
        let mut exp_min = u32::MAX;
        let mut exp_max = 0u32;
        let mut exp_last = None;
        let mut exp_first = None;

        for &(tid, rec) in members {
            assert!(
                seen_lanes.insert(rec.lane_idx),
                "duplicate lane {} in wave read_first=0x{first_val:08x}",
                rec.lane_idx
            );
            let val = cpu_wave_val(tid, rec.lane_idx, rec.wave_size);
            let mm = cpu_wave_mm_val(tid, rec.lane_idx, rec.wave_size);
            exp_and &= val;
            exp_or |= val;
            exp_xor ^= val;
            exp_min = exp_min.min(mm);
            exp_max = exp_max.max(mm);
            if rec.lane_idx == rec.wave_size - 1 {
                exp_last = Some(val);
            }
            if val == *first_val {
                exp_first = Some(val);
            }
        }

        assert_eq!(
            members.len(),
            reported_wsize as usize,
            "full 64-thread group must form complete waves of size {reported_wsize}"
        );
        let exp_first = exp_first.expect("read_first value must match a member lane");
        let exp_last = exp_last.expect("wave must contain lane (wave_size - 1)");
        assert_ne!(exp_and, 0, "WaveActiveBitAnd should remain non-zero");
        assert_ne!(
            exp_and, exp_or,
            "WaveActiveBitAnd must differ from WaveActiveBitOr"
        );
        assert_ne!(
            exp_min, exp_max,
            "WaveActiveMin must differ from WaveActiveMax"
        );

        for &(tid, rec) in members {
            assert_eq!(rec.read_first, exp_first, "tid={tid} WaveReadLaneFirst");
            assert_eq!(rec.read_at_last, exp_last, "tid={tid} WaveReadLaneAt(last)");
            assert_eq!(rec.bit_and, exp_and, "tid={tid} WaveActiveBitAnd");
            assert_eq!(rec.bit_or, exp_or, "tid={tid} WaveActiveBitOr");
            assert_eq!(rec.bit_xor, exp_xor, "tid={tid} WaveActiveBitXor");
            assert_eq!(rec.min_val, exp_min, "tid={tid} WaveActiveMin");
            assert_eq!(rec.max_val, exp_max, "tid={tid} WaveActiveMax");
            total_verified += 1;
        }
    }

    assert_eq!(total_verified, THREAD_COUNT);
    eprintln!(
        "[entry703 PASS] wave_bitwise_minmax on `{}`: wave_size={reported_wsize} waves={} verified={total_verified}/64 bit-exact",
        caps.name,
        waves.len()
    );

    cleanup_and_check_leaks(&mut exec, &[ID_UAV, ID_RB], "wave_bitwise_minmax");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
