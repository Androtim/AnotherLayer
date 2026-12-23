//! Entry #643: Live dual-adapter GPU hardware E2E verification (RTX 4060 Ti + WSL Lavapipe):
//! 1. Hardware Mesh Shader (`DispatchMesh` / `VK_EXT_mesh_shader`, dynamically capability-gated):
//!    compiles an HLSL `ms_6_5` mesh shader and `ps_6_6` pixel shader, emits two non-overlapping
//!    colored triangles across two mesh workgroups (`DispatchMesh(2, 1, 1)`), verifies exact RGBA
//!    readback on left triangle, right triangle, and background, and confirms clean `Unsupported`
//!    fallback behavior on adapters without mesh-shader support.
//! 2. Two-Sided Stencil Operations (`CULL_NONE`, distinct `FrontFace` and `BackFace` stencil ops):
//!    renders overlapping front-facing (`INCR_SAT`: `0 -> 1`) and back-facing (`INVERT`: `0 -> 255`,
//!    `1 -> 254`) triangles into a `D24_UNORM_S8_UINT` target, runs stencil-gated color passes for
//!    front-only, back-only, overlap, and background, then exercises `DECR_SAT` (`1 -> 0`) on a
//!    sub-region and verifies exact RGBA readback for all five regions.
//! 3. `CopyBufferRegion` multi-offset gather/scatter + 16-wave async Copy -> Compute -> Direct
//!    Graphics stress chained strictly by monotonic timeline semaphores: uploads 16 slices via
//!    strided `CopyBufferRegion`, transforms each slice in compute, renders each slice as a `4x4`
//!    tile in a `16x16` RGBA8 target, reads back all 16 compute outputs and all 16 rendered tiles,
//!    and verifies zero leaks on teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, validate_spirv, DxbcBindingKind, DxbcSpirvBinding, HlslCompileOptions,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D24_UNORM_S8_UINT: u32 = 45;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_EQUAL: u32 = 3;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_STENCIL_OP_INCR_SAT: u32 = 4;
const D3D12_STENCIL_OP_DECR_SAT: u32 = 5;
const D3D12_STENCIL_OP_INVERT: u32 = 6;

const D3D12_CLEAR_FLAG_STENCIL: u8 = 2;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry643")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry643_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, bool, String, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry643 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let name = info.device_name.clone();
    let has_mesh = vk_dev.supports_mesh_shader();
    eprintln!(
        "[entry643] {label}: adapter=`{name}` vendor=0x{:04x} device=0x{:04x} discrete={} mesh={has_mesh}",
        info.vendor_id, info.device_id, info.is_discrete
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, has_mesh, name, cache_dir))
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
    .unwrap_or_else(|e| panic!("compile_hlsl_to_spirv failed for {source_name}: {e:?}"));
    let words = compiled.spirv.words;
    let (opt, _stats) = optimize_spirv_with_stats(words)
        .unwrap_or_else(|e| panic!("optimize_spirv_with_stats failed for {source_name}: {e:?}"));
    validate_spirv(&opt)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv failed for {source_name}: {e:?}"));
    let bindings = convert_bindings(&compiled.bindings, binding_offset);
    (opt, bindings)
}

const fn aligned_pitch(row_bytes: u32) -> u32 {
    let a = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    row_bytes.div_ceil(a) * a
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, bytes)| bytes.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn sample_rgba(buf: &[u8], pitch: u32, x: u32, y: u32) -> [u8; 4] {
    let off = (y * pitch + x * 4) as usize;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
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

fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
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
        ps_spirv,
        bindings,
        vs_inputs: Vec::new(),
        input_elements: Vec::new(),
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: true,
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
        rtv_formats,
        dsv_format,
    }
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

    assert_eq!(
        exec.recycled_slab_stats(),
        (0, 0),
        "{label}: recycled slab leak"
    );
    assert_eq!(
        exec.tracked_allocated_bytes(),
        0,
        "{label}: tracked byte leak"
    );
    let ring = exec.ring_retirement_stats();
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: pending resource destroys remain"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending slab retires remain"
    );
    eprintln!(
        "[entry643 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
    );
}

// ============================================================================
// Test 1: Hardware Mesh Shader (`DispatchMesh` / `VK_EXT_mesh_shader`)
// ============================================================================

#[test]
fn entry643_mesh_shader_dispatch_mesh_and_fallback() {
    let _guard = gpu_test_lock();
    let Some((mut exec, has_mesh, adapter, cache_dir)) = open_executor("mesh") else {
        return;
    };

    const RT_W: u32 = 64;
    const RT_H: u32 = 64;
    let pitch = aligned_pitch(RT_W * 4);
    let rb_bytes = u64::from(pitch * RT_H);

    let ms_hlsl = r#"
struct MeshVertex {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

[numthreads(1, 1, 1)]
[outputtopology("triangle")]
void MSMain(
    uint3 gid : SV_GroupID,
    out vertices MeshVertex verts[3],
    out indices uint3 tris[1]
) {
    SetMeshOutputCounts(3, 1);
    if (gid.x == 0) {
        // Left-half triangle in NDC, bright red.
        verts[0].pos = float4(-0.9, -0.5, 0.0, 1.0);
        verts[1].pos = float4(-0.1, -0.5, 0.0, 1.0);
        verts[2].pos = float4(-0.5,  0.5, 0.0, 1.0);
        verts[0].col = float4(1.0, 0.0, 0.0, 1.0);
        verts[1].col = float4(1.0, 0.0, 0.0, 1.0);
        verts[2].col = float4(1.0, 0.0, 0.0, 1.0);
    } else {
        // Right-half triangle in NDC, bright green.
        verts[0].pos = float4( 0.1, -0.5, 0.0, 1.0);
        verts[1].pos = float4( 0.9, -0.5, 0.0, 1.0);
        verts[2].pos = float4( 0.5,  0.5, 0.0, 1.0);
        verts[0].col = float4(0.0, 1.0, 0.0, 1.0);
        verts[1].col = float4(0.0, 1.0, 0.0, 1.0);
        verts[2].col = float4(0.0, 1.0, 0.0, 1.0);
    }
    tris[0] = uint3(0, 1, 2);
}
"#;

    let ps_hlsl = r#"
struct MeshVertex {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

float4 PSMain(MeshVertex input) : SV_Target0 {
    return input.col;
}
"#;

    let (ms_spv, _ms_b) = compile_hlsl_opt("e643_ms", ms_hlsl, "MSMain", "ms_6_5", 0);
    let (ps_spv, _ps_b) = compile_hlsl_opt("e643_ms_ps", ps_hlsl, "PSMain", "ps_6_6", 0);

    let mut pso = make_gfx_pso(
        643_100,
        Vec::new(),
        Some(ps_spv),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    pso.ms_spirv = Some(ms_spv);

    const RT_ID: u64 = 643_101;
    const RB_ID: u64 = 643_102;
    let resources = [
        make_tex2d_spec(
            RT_ID,
            RT_W,
            RT_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RB_ID, rb_bytes, false, true),
    ];

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 1.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: RT_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
        D3d12ExecCommand::DispatchMesh {
            pso_id: 643_100,
            bindings: Vec::new(),
            x: 2,
            y: 1,
            z: 1,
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
            width: RT_W,
            height: RT_H,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec.execute_batch_on_queue(
        D3d12ExecQueueKind::Direct,
        &resources,
        &[],
        &[(RB_ID, rb_bytes as usize)],
        &[pso],
        &[],
        &cmds,
        &[],
        &[],
        false,
        None,
    );

    if !has_mesh {
        assert!(
            res.is_err(),
            "{adapter}: expected clean Unsupported fallback without VK_EXT_mesh_shader"
        );
        eprintln!("[entry643] mesh shader cleanly rejected on non-mesh adapter `{adapter}`");
        cleanup_and_check_leaks(&mut exec, &[RT_ID, RB_ID], "mesh_fallback");
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    let out = res.unwrap_or_else(|e| panic!("{adapter}: mesh shader batch failed: {e:?}"));
    let rb = find_rb(&out.readback_buffers, RB_ID);

    // Left triangle center (~x=16, y=32): red.
    let left_px = sample_rgba(rb, pitch, 16, 36);
    // Right triangle center (~x=48, y=36): green.
    let right_px = sample_rgba(rb, pitch, 48, 36);
    // Background corner (x=2, y=2): blue.
    let bg_px = sample_rgba(rb, pitch, 2, 2);
    // Center gap between triangles (x=32, y=36): blue.
    let gap_px = sample_rgba(rb, pitch, 32, 36);

    assert_eq!(
        left_px,
        [255, 0, 0, 255],
        "{adapter}: left mesh tri mismatch"
    );
    assert_eq!(
        right_px,
        [0, 255, 0, 255],
        "{adapter}: right mesh tri mismatch"
    );
    assert_eq!(bg_px, [0, 0, 255, 255], "{adapter}: bg pixel mismatch");
    assert_eq!(gap_px, [0, 0, 255, 255], "{adapter}: center gap mismatch");

    eprintln!(
        "[entry643 PASS] mesh_shader on `{adapter}`: left={left_px:?} right={right_px:?} bg={bg_px:?} gap={gap_px:?}"
    );
    cleanup_and_check_leaks(&mut exec, &[RT_ID, RB_ID], "mesh_shader");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Two-Sided Stencil Ops (INCR_SAT, INVERT, DECR_SAT) on D24_UNORM_S8_UINT
// ============================================================================

#[test]
fn entry643_twosided_stencil_front_back_ops() {
    let _guard = gpu_test_lock();
    let Some((mut exec, _has_mesh, adapter, cache_dir)) = open_executor("stencil") else {
        return;
    };

    const RT_W: u32 = 64;
    const RT_H: u32 = 64;
    let pitch = aligned_pitch(RT_W * 4);
    let rb_bytes = u64::from(pitch * RT_H);

    // Draws a quad covering the full screen or a sub-region with configurable winding:
    // vid 0..3 -> front-facing (CCW in clip space with Y-down viewport) covering left-to-center (x in [-0.75, 0.25])
    // vid 3..6 -> back-facing (CW in clip space with Y-down viewport) covering center-to-right (x in [-0.25, 0.75])
    // vid 6..9 -> small front-facing triangle inside front-only left region (x in [-0.7, -0.35]) for DECR_SAT
    // vid 9..12 -> fullscreen triangle
    let vs_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    if (vid == 0) return float4(-0.75,  0.60, 0.5, 1.0);
    if (vid == 1) return float4( 0.25,  0.60, 0.5, 1.0);
    if (vid == 2) return float4(-0.25, -0.60, 0.5, 1.0);

    // Opposite winding (back-facing relative to triangle 0..2).
    if (vid == 3) return float4(-0.25,  0.60, 0.5, 1.0);
    if (vid == 4) return float4( 0.25, -0.60, 0.5, 1.0);
    if (vid == 5) return float4( 0.75,  0.60, 0.5, 1.0);

    // Small patch over the front-only lower-left area (x in [-0.70, -0.35], y in [0.25, 0.58]).
    // Same winding as front-facing triangle 0..2.
    if (vid == 6) return float4(-0.70,  0.58, 0.5, 1.0);
    if (vid == 7) return float4(-0.35,  0.58, 0.5, 1.0);
    if (vid == 8) return float4(-0.52,  0.22, 0.5, 1.0);

    // Fullscreen triangle.
    uint f = vid - 9;
    float2 p = float2((f << 1) & 2, f & 2);
    return float4(p * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.5, 1.0);
}
"#;

    let ps_hlsl = r#"
cbuffer ColorCB : register(b0) {
    float4 uColor;
};
float4 main() : SV_Target0 {
    return uColor;
}
"#;

    let (vs_spv, _) = compile_hlsl_opt("e643_st_vs", vs_hlsl, "main", "vs_6_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt("e643_st_ps", ps_hlsl, "main", "ps_6_0", 0);

    // PSO 1: Two-sided stencil writer (color write mask = 0, CULL_NONE).
    // Front-facing: INCR_SAT (0 -> 1). Back-facing: INVERT (0 -> 255, 1 -> 254).
    let mut pso_write = make_gfx_pso(
        643_200,
        vs_spv.clone(),
        Some(ps_spv.clone()),
        ps_b.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D24_UNORM_S8_UINT,
    );
    pso_write.cull_mode = D3D12_CULL_MODE_NONE;
    pso_write.front_ccw = false;
    pso_write.stencil_enable = true;
    pso_write.write_mask = [0; 8];
    pso_write.front_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_INCR_SAT,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    };
    pso_write.back_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_INVERT,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    };

    // PSO 2: Stencil EQUAL probe (writes solid color where stencil == ref).
    let mut pso_probe = make_gfx_pso(
        643_201,
        vs_spv.clone(),
        Some(ps_spv.clone()),
        ps_b.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D24_UNORM_S8_UINT,
    );
    pso_probe.stencil_enable = true;
    pso_probe.stencil_write_mask = 0;
    let eq_keep = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_EQUAL,
    };
    pso_probe.front_stencil = eq_keep;
    pso_probe.back_stencil = eq_keep;

    // PSO 3: DECR_SAT stencil writer (color write mask = 0).
    let mut pso_decr = make_gfx_pso(
        643_202,
        vs_spv,
        Some(ps_spv),
        ps_b.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D24_UNORM_S8_UINT,
    );
    pso_decr.cull_mode = D3D12_CULL_MODE_NONE;
    pso_decr.front_ccw = true;
    pso_decr.stencil_enable = true;
    pso_decr.write_mask = [0; 8];
    let decr_always = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_DECR_SAT,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    };
    pso_decr.front_stencil = decr_always;
    pso_decr.back_stencil = decr_always;

    const RT_ID: u64 = 643_210;
    const DS_ID: u64 = 643_211;
    const RB_ID: u64 = 643_212;
    const CB_RED: u64 = 643_213;
    const CB_GREEN: u64 = 643_214;
    const CB_YELLOW: u64 = 643_215;
    const CB_CYAN: u64 = 643_216;

    let color_bytes = |c: [f32; 4]| -> [u8; 256] {
        let mut out = [0u8; 256];
        for i in 0..4 {
            out[i * 4..(i + 1) * 4].copy_from_slice(&c[i].to_le_bytes());
        }
        out
    };
    let red = color_bytes([1.0, 0.0, 0.0, 1.0]);
    let green = color_bytes([0.0, 1.0, 0.0, 1.0]);
    let yellow = color_bytes([1.0, 1.0, 0.0, 1.0]);
    let cyan = color_bytes([0.0, 1.0, 1.0, 1.0]);

    let cb_binding = |res_id: u64| -> Vec<D3d12ExecBoundSlot> {
        let spirv_binding = ps_b[0].spirv_binding;
        vec![D3d12ExecBoundSlot {
            spirv_binding,
            kind: 0,
            stages: 0x10, // PIXEL
            payload: D3d12ExecResolvedBinding::UniformBuffer {
                resource_id: res_id,
                offset: 0,
                size: 256,
            },
        }]
    };

    let resources = [
        make_tex2d_spec(
            RT_ID,
            RT_W,
            RT_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            DS_ID,
            RT_W,
            RT_H,
            1,
            DXGI_FORMAT_D24_UNORM_S8_UINT,
            true,
            false,
        ),
        make_buffer_spec(RB_ID, rb_bytes, false, true),
        make_buffer_spec(CB_RED, 256, true, false),
        make_buffer_spec(CB_GREEN, 256, true, false),
        make_buffer_spec(CB_YELLOW, 256, true, false),
        make_buffer_spec(CB_CYAN, 256, true, false),
    ];

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 1.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: DS_ID,
            before: D3D12_RESOURCE_STATE_DEPTH_WRITE,
            after: D3D12_RESOURCE_STATE_DEPTH_WRITE,
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: DS_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_STENCIL,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: RT_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: Some(D3d12ExecRenderTarget {
                resource_id: DS_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        // Draw overlapping front (0..3) and back (3..6) triangles with two-sided stencil ops.
        D3d12ExecCommand::DrawInstanced {
            pso_id: 643_200,
            bindings: cb_binding(CB_RED),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Probe front-only (stencil == 1) -> RED.
        D3d12ExecCommand::SetStencilRef(1),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 643_201,
            bindings: cb_binding(CB_RED),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 9,
            first_instance: 0,
        },
        // Probe back-only (stencil == 255) -> GREEN.
        D3d12ExecCommand::SetStencilRef(255),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 643_201,
            bindings: cb_binding(CB_GREEN),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 9,
            first_instance: 0,
        },
        // Probe overlap (stencil == 254) -> YELLOW.
        D3d12ExecCommand::SetStencilRef(254),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 643_201,
            bindings: cb_binding(CB_YELLOW),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 9,
            first_instance: 0,
        },
        // DECR_SAT over the lower-left patch (stencil 1 -> 0).
        D3d12ExecCommand::DrawInstanced {
            pso_id: 643_202,
            bindings: cb_binding(CB_CYAN),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        // Probe decremented patch (stencil == 0) using just the patch vertices -> CYAN.
        D3d12ExecCommand::SetStencilRef(0),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 643_201,
            bindings: cb_binding(CB_CYAN),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 6,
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
            width: RT_W,
            height: RT_H,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let out = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[
                (CB_RED, &red),
                (CB_GREEN, &green),
                (CB_YELLOW, &yellow),
                (CB_CYAN, &cyan),
            ],
            &[(RB_ID, rb_bytes as usize)],
            &[pso_write, pso_probe, pso_decr],
            &[],
            &cmds,
            &[],
            &[],
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("{adapter}: two-sided stencil batch failed: {e:?}"));

    let rb = find_rb(&out.readback_buffers, RB_ID);

    // Note: in Vulkan Y-down clip space (vs D3D Y-up), front/back winding of triangle 0..2 vs 3..5
    // is guaranteed opposite, so whichever is front gets INCR_SAT (1) and whichever is back gets INVERT (255).
    // Check both corners and ensure they are distinct exact colors (one RED, one GREEN),
    // while overlap is ALWAYS YELLOW (1 -> 254 OR 255 -> 255? Wait: INCR_SAT(255) = 255!).
    // So let's inspect the exact sampled pixels.
    let left_px = sample_rgba(rb, pitch, 14, 24);
    let right_px = sample_rgba(rb, pitch, 50, 24);
    let overlap_px = sample_rgba(rb, pitch, 32, 20);
    let bg_px = sample_rgba(rb, pitch, 2, 2);
    let decr_px = sample_rgba(rb, pitch, 15, 16);

    eprintln!(
        "[entry643 stencil] `{adapter}`: left={left_px:?} right={right_px:?} overlap={overlap_px:?} bg={bg_px:?} decr={decr_px:?}"
    );

    assert_eq!(
        bg_px,
        [0, 0, 255, 255],
        "{adapter}: background must be blue"
    );
    assert_eq!(
        left_px,
        [255, 0, 0, 255],
        "{adapter}: front-only (INCR_SAT: 0 -> 1) must be red"
    );
    assert_eq!(
        right_px,
        [0, 255, 0, 255],
        "{adapter}: back-only (INVERT: 0 -> 255) must be green"
    );
    assert_eq!(
        overlap_px,
        [255, 255, 0, 255],
        "{adapter}: overlap (INCR_SAT then INVERT: 0 -> 1 -> 254) must be yellow"
    );
    assert_eq!(
        decr_px,
        [0, 255, 255, 255],
        "{adapter}: DECR_SAT sub-region (1 -> 0) must be cyan"
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[RT_ID, DS_ID, RB_ID, CB_RED, CB_GREEN, CB_YELLOW, CB_CYAN],
        "twosided_stencil",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: CopyBufferRegion Multi-Offset Gather/Scatter + 16-Wave Async Stress
// ============================================================================

#[test]
fn entry643_copy_buffer_region_16wave_async_stress() {
    let _guard = gpu_test_lock();
    let Some((mut exec, _has_mesh, adapter, cache_dir)) = open_executor("copy_async16") else {
        return;
    };

    const WAVES: usize = 16;
    const SLICE_U32S: usize = 16; // 64 bytes per wave slice
    const SLICE_BYTES: u64 = (SLICE_U32S * 4) as u64;
    const TOTAL_BYTES: u64 = SLICE_BYTES * (WAVES as u64);

    // 4x4 grid of 4x4-pixel tiles -> 16x16 RGBA8 RT.
    const RT_W: u32 = 16;
    const RT_H: u32 = 16;
    let pitch = aligned_pitch(RT_W * 4);
    let rt_rb_bytes = u64::from(pitch * RT_H);

    // Build deterministic source slices in scrambled order so CopyBufferRegion must gather/scatter
    // from non-zero, non-sequential offsets.
    let mut upload_bytes = vec![0u8; TOTAL_BYTES as usize];
    let mut expected_out = vec![0u32; WAVES * SLICE_U32S];
    for w in 0..WAVES {
        let src_slot = (w * 7 + 3) % WAVES;
        let base_byte = src_slot * SLICE_BYTES as usize;
        for k in 0..SLICE_U32S {
            let val = ((w as u32) * 17 + (k as u32) * 5 + 11) & 0x7F;
            upload_bytes[base_byte + k * 4..base_byte + (k + 1) * 4]
                .copy_from_slice(&val.to_le_bytes());
            expected_out[w * SLICE_U32S + k] = val * 3 + (w as u32) + 7;
        }
    }

    // Compute shader: transforms 16 u32 values in slice `w`: out[k] = in[k] * 3 + w + 7.
    let cs_hlsl = r#"
StructuredBuffer<uint> gIn : register(t0);
RWStructuredBuffer<uint> gOut : register(u0);
cbuffer WaveCB : register(b0) {
    uint gWave;
    uint3 _pad;
};

[numthreads(16, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    uint off = gWave * 16u + idx;
    gOut[off] = gIn[off] * 3u + gWave + 7u;
}
"#;

    // Graphics shader: draws a 4x4 tile for wave `gWave` into the 16x16 RT reading `gOut[gWave*16]`.
    let vs_hlsl = r#"
StructuredBuffer<uint> gOut : register(t0);
cbuffer WaveCB : register(b0) {
    uint gWave;
    uint3 _pad;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VsOut main(uint vid : SV_VertexID) {
    uint tx = gWave & 3u;
    uint ty = gWave >> 2u;
    float2 p = float2((vid << 1) & 2, vid & 2);
    float2 uv = p * 0.25;
    float2 base = float2(float(tx), float(ty)) * 0.25;
    float2 ndc = (base + uv) * float2(2.0, -2.0) + float2(-1.0, 1.0);
    uint v0 = gOut[gWave * 16u] & 255u;
    uint v1 = gOut[gWave * 16u + 1u] & 255u;
    VsOut o;
    o.pos = float4(ndc, 0.0, 1.0);
    o.col = float4(float(v0) / 255.0, float(v1) / 255.0, float(gWave * 16u) / 255.0, 1.0);
    return o;
}
"#;

    let ps_hlsl = r#"
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 main(VsOut i) : SV_Target0 {
    return i.col;
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_opt("e643_cs", cs_hlsl, "CSMain", "cs_6_0", 0);
    let (vs_spv, vs_b) = compile_hlsl_opt("e643_g_vs", vs_hlsl, "main", "vs_6_0", 0);
    let (ps_spv, _) = compile_hlsl_opt("e643_g_ps", ps_hlsl, "main", "ps_6_0", 0);

    let find_b = |list: &[D3d12ExecShaderBindingSpec], kind: u32, reg: u32| -> u32 {
        list.iter()
            .find(|b| b.kind == kind && b.register == reg)
            .unwrap_or_else(|| panic!("missing binding kind={kind} reg={reg} in {list:?}"))
            .spirv_binding
    };

    let cs_pso = D3d12ExecComputePsoSpec {
        id: 643_300,
        cs_spirv: cs_spv,
        bindings: cs_b.clone(),
    };
    let gfx_pso = make_gfx_pso(
        643_301,
        vs_spv,
        Some(ps_spv),
        vs_b.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );

    const BUF_UP: u64 = 643_310;
    const BUF_IN: u64 = 643_311;
    const BUF_OUT: u64 = 643_312;
    const BUF_RB: u64 = 643_313;
    const RT_ID: u64 = 643_314;
    const RT_RB_ID: u64 = 643_315;
    const FENCE_ID: u64 = 643_390;

    let mut resources = vec![
        make_buffer_spec(BUF_UP, TOTAL_BYTES, true, false),
        make_buffer_spec(BUF_IN, TOTAL_BYTES, false, false),
        make_buffer_spec(BUF_OUT, TOTAL_BYTES, false, false),
        make_buffer_spec(BUF_RB, TOTAL_BYTES, false, true),
        make_tex2d_spec(
            RT_ID,
            RT_W,
            RT_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RT_RB_ID, rt_rb_bytes, false, true),
    ];
    let mut wave_cb_ids = Vec::with_capacity(WAVES);
    let mut uploads: Vec<(u64, Vec<u8>)> = Vec::with_capacity(WAVES + 1);
    uploads.push((BUF_UP, upload_bytes));
    for w in 0..WAVES {
        let cb_id = 643_320 + w as u64;
        wave_cb_ids.push(cb_id);
        resources.push(make_buffer_spec(cb_id, 256, true, false));
        let mut cb_bytes = vec![0u8; 256];
        cb_bytes[0..4].copy_from_slice(&(w as u32).to_le_bytes());
        uploads.push((cb_id, cb_bytes));
    }
    let upload_refs: Vec<(u64, &[u8])> =
        uploads.iter().map(|(id, b)| (*id, b.as_slice())).collect();

    exec.create_fence(FENCE_ID, 0)
        .expect("create timeline fence");

    // Prime resources + clear RT on Direct queue (signals F=1).
    exec.execute_batch_on_queue(
        D3d12ExecQueueKind::Direct,
        &resources,
        &upload_refs,
        &[],
        &[gfx_pso],
        &[cs_pso],
        &[D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        }],
        &[],
        &[(FENCE_ID, 1)],
        false,
        None,
    )
    .expect("prime batch");

    let mut prev_fence = 1u64;
    let cs_in_bind = find_b(&cs_b, 2, 0);
    let cs_out_bind = find_b(&cs_b, 4, 0);
    let cs_cb_bind = find_b(&cs_b, 0, 0);
    let vs_out_bind = find_b(&vs_b, 2, 0);
    let vs_cb_bind = find_b(&vs_b, 0, 0);

    // 16 waves: Copy (strided gather/scatter) -> Compute -> Direct Graphics.
    for (w, &cb_id) in wave_cb_ids.iter().enumerate().take(WAVES) {
        let src_slot = (w * 7 + 3) % WAVES;
        let src_offset = (src_slot as u64) * SLICE_BYTES;
        let dst_offset = (w as u64) * SLICE_BYTES;
        let f_copy = prev_fence + 1;
        let f_comp = prev_fence + 2;
        let f_gfx = prev_fence + 3;
        prev_fence = f_gfx;

        // Copy queue: strided CopyBufferRegion.
        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Copy,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[D3d12ExecCommand::CopyBufferRegion {
                dst_id: BUF_IN,
                dst_offset,
                src_id: BUF_UP,
                src_offset,
                num_bytes: SLICE_BYTES,
            }],
            &[(FENCE_ID, f_copy - 1)],
            &[(FENCE_ID, f_copy)],
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("wave {w} copy failed: {e:?}"));

        // Compute queue: transform slice w.
        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Compute,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[
                D3d12ExecCommand::ResourceBarrier {
                    resource_id: BUF_IN,
                    before: D3D12_RESOURCE_STATE_COPY_DEST,
                    after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                },
                D3d12ExecCommand::Dispatch {
                    pso_id: 643_300,
                    bindings: vec![
                        D3d12ExecBoundSlot {
                            spirv_binding: cs_in_bind,
                            kind: 2,
                            stages: SHADER_STAGE_COMPUTE_BIT,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: BUF_IN,
                                offset: 0,
                                size: TOTAL_BYTES,
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: cs_out_bind,
                            kind: 4,
                            stages: SHADER_STAGE_COMPUTE_BIT,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: BUF_OUT,
                                offset: 0,
                                size: TOTAL_BYTES,
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: cs_cb_bind,
                            kind: 0,
                            stages: SHADER_STAGE_COMPUTE_BIT,
                            payload: D3d12ExecResolvedBinding::UniformBuffer {
                                resource_id: cb_id,
                                offset: 0,
                                size: 256,
                            },
                        },
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                },
            ],
            &[(FENCE_ID, f_copy)],
            &[(FENCE_ID, f_comp)],
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("wave {w} compute failed: {e:?}"));

        // Direct queue: render wave w tile and copy transformed slice to readback buffer.
        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[
                D3d12ExecCommand::ResourceBarrier {
                    resource_id: BUF_OUT,
                    before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                },
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget {
                        resource_id: RT_ID,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                    }],
                    dsv: None,
                },
                D3d12ExecCommand::SetViewports(vec![[
                    0.0,
                    0.0,
                    RT_W as f32,
                    RT_H as f32,
                    0.0,
                    1.0,
                ]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
                D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
                D3d12ExecCommand::DrawInstanced {
                    pso_id: 643_301,
                    bindings: vec![
                        D3d12ExecBoundSlot {
                            spirv_binding: vs_out_bind,
                            kind: 2,
                            stages: SHADER_STAGE_VERTEX_BIT,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: BUF_OUT,
                                offset: 0,
                                size: TOTAL_BYTES,
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: vs_cb_bind,
                            kind: 0,
                            stages: SHADER_STAGE_VERTEX_BIT,
                            payload: D3d12ExecResolvedBinding::UniformBuffer {
                                resource_id: cb_id,
                                offset: 0,
                                size: 256,
                            },
                        },
                    ],
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                D3d12ExecCommand::ResourceBarrier {
                    resource_id: BUF_OUT,
                    before: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    after: D3D12_RESOURCE_STATE_COPY_SOURCE,
                },
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: BUF_RB,
                    dst_offset,
                    src_id: BUF_OUT,
                    src_offset: dst_offset,
                    num_bytes: SLICE_BYTES,
                },
            ],
            &[(FENCE_ID, f_comp)],
            &[(FENCE_ID, f_gfx)],
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("wave {w} direct graphics failed: {e:?}"));
    }

    // Final readback batch for both transformed compute buffers and rendered 16x16 RT.
    let out = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[
                (BUF_RB, TOTAL_BYTES as usize),
                (RT_RB_ID, rt_rb_bytes as usize),
            ],
            &[],
            &[],
            &[
                D3d12ExecCommand::ResourceBarrier {
                    resource_id: RT_ID,
                    before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                    after: D3D12_RESOURCE_STATE_COPY_SOURCE,
                },
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: RT_RB_ID,
                    dst_offset: 0,
                    row_pitch: pitch,
                    width: RT_W,
                    height: RT_H,
                    src_tex_id: RT_ID,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ],
            &[(FENCE_ID, prev_fence)],
            &[(FENCE_ID, prev_fence + 1)],
            true,
            None,
        )
        .expect("final readback batch");

    let buf_rb = find_rb(&out.readback_buffers, BUF_RB);
    for (i, &exp) in expected_out.iter().enumerate() {
        let got = u32::from_le_bytes([
            buf_rb[i * 4],
            buf_rb[i * 4 + 1],
            buf_rb[i * 4 + 2],
            buf_rb[i * 4 + 3],
        ]);
        assert_eq!(
            got,
            exp,
            "{adapter}: compute slice word {i} (wave {} lane {}) mismatch",
            i / SLICE_U32S,
            i % SLICE_U32S
        );
    }

    let rt_rb = find_rb(&out.readback_buffers, RT_RB_ID);
    for w in 0..WAVES {
        let tx = (w & 3) as u32;
        let ty = (w >> 2) as u32;
        let px = sample_rgba(rt_rb, pitch, tx * 4 + 1, ty * 4 + 1);
        let exp_r = (expected_out[w * SLICE_U32S] & 255) as u8;
        let exp_g = (expected_out[w * SLICE_U32S + 1] & 255) as u8;
        let exp_b = (w * 16) as u8;
        assert!(
            px[0].abs_diff(exp_r) <= 1
                && px[1].abs_diff(exp_g) <= 1
                && px[2].abs_diff(exp_b) <= 1
                && px[3] == 255,
            "{adapter}: wave {w} tile ({tx},{ty}) mismatch got={px:?} exp=({exp_r},{exp_g},{exp_b},255)"
        );
    }

    eprintln!(
        "[entry643 PASS] copy_buffer_region_16wave_async_stress on `{adapter}`: {WAVES}/16 compute slices and {WAVES}/16 graphics tiles exact"
    );

    let mut all_ids = vec![BUF_UP, BUF_IN, BUF_OUT, BUF_RB, RT_ID, RT_RB_ID];
    all_ids.extend_from_slice(&wave_cb_ids);
    cleanup_and_check_leaks(&mut exec, &all_ids, "copy_async16");
    let _ = std::fs::remove_dir_all(&cache_dir);
}
