//! Entry #614: Live dual-adapter GPU hardware-feature E2E verification (RTX 4060 Ti + WSL Lavapipe):
//! 1. Hardware Tessellation (`HullShader` + `DomainShader` + `3_CONTROL_POINT_PATCHLIST`) with an
//!    active `PipelineStatistics` query proving the GPU subdivided a single coarse triangle patch
//!    (`hs_invocations > 0`, `ds_invocations > 3`, `c_invocations > 1`, plus exact colored RGBA pixel
//!    readback).
//! 2. Indirect Compute Dispatch (`DispatchIndirectCounted` / `ExecuteIndirect` with `Dispatch`
//!    command signature and a GPU `CountBuffer`): populates 3 dispatch commands (`[1,1,1]`,
//!    `[2,1,1]`, `[4,1,1]`) with `CountBuffer = 2` (verifying only the first 2 run and the 3rd is
//!    skipped), plus `CountBuffer = 0` and `CountBuffer = 3` checks using atomic UAV counters.
//! 3. Ray Tracing BLAS + 2-instance TLAS build, refit/update (`PERFORM_UPDATE`), and inline
//!    `RayQuery` hit verification, capability-gated dynamically on adapter RT support (full hardware
//!    build/refit/trace on RTX 4060 Ti, clean capability/fallback path on adapters lacking RT).

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecRtAsInputs, D3d12ExecRtGeomSpec, D3d12ExecRtTriangleGeomSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    D3D12_PIPELINE_STATISTICS_FIELD_COUNT, D3D12_PIPELINE_STATISTICS_STRIDE_BYTES,
    D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
    D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE, D3D12_RT_AS_BUILD_FLAG_PERFORM_UPDATE,
    D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE, DS_SPIRV_BINDING_OFFSET, HS_SPIRV_BINDING_OFFSET,
    PS_SPIRV_BINDING_OFFSET,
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

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST: u32 = 35;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry614")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry614_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct AdapterCaps {
    device_name: String,
    tessellation: bool,
    pipeline_stats: bool,
    hardware_ray_query: bool,
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry614 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        tessellation: vk_dev.supports_tessellation_shader(),
        pipeline_stats: vk_dev.supports_pipeline_statistics_query(),
        hardware_ray_query: vk_dev.supports_hardware_ray_query(),
    };
    eprintln!(
        "[entry614] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} discrete={} tess={} pipeline_stats={} hw_ray_query={}",
        info.device_name,
        info.vendor_id,
        info.device_id,
        info.is_discrete,
        caps.tessellation,
        caps.pipeline_stats,
        caps.hardware_ray_query,
    );
    let cache_dir = temp_cache_dir(label);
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
    let (opt1, _stats) = optimize_spirv_with_stats(words)
        .unwrap_or_else(|e| panic!("optimize_spirv_with_stats failed for {source_name}: {e:?}"));
    validate_spirv(&opt1)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv failed for {source_name}: {e:?}"));
    let bindings = convert_bindings(&compiled.bindings, binding_offset);
    (opt1, bindings)
}

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, reg: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={reg} in {bindings:?}"))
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

fn default_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv,
        bindings,
        vs_inputs: vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)],
        input_elements: vec![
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

fn storage_slot(
    stages: u32,
    spirv_binding: u32,
    kind: u32,
    res_id: u64,
    size: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: res_id,
            offset: 0,
            size,
        },
    }
}

fn align_up_u32(val: u32, align: u32) -> u32 {
    (val + align - 1) & !(align - 1)
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn read_f32(bytes: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn read_rgba8_px(bytes: &[u8], row_pitch: u32, x: u32, y: u32) -> [u8; 4] {
    let off = (y * row_pitch + x * 4) as usize;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn assert_rgba_near(actual: [u8; 4], expected: [u8; 4], tol: u8, ctx: &str) {
    for c in 0..4 {
        let diff = actual[c].abs_diff(expected[c]);
        assert!(
            diff <= tol,
            "{ctx}: channel {c} mismatch: actual={actual:?} expected={expected:?} (tol={tol})"
        );
    }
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

    assert_eq!(exec.recycled_slab_stats(), (0, 0), "recycled slab leak");
    assert_eq!(exec.tracked_allocated_bytes(), 0, "tracked byte leak");
    let ring = exec.ring_retirement_stats();
    assert_eq!(ring.active_slab_count, 0, "active_slab_count leak");
    assert_eq!(ring.resident_slab_bytes, 0, "resident_slab_bytes leak");
    assert_eq!(ring.pending_res_destroys, 0, "pending_res_destroys leak");
    assert_eq!(ring.pending_slab_retires, 0, "pending_slab_retires leak");
}

fn make_scale_translate(sx: f32, sy: f32, tx: f32, ty: f32, tz: f32) -> [f32; 12] {
    [sx, 0.0, 0.0, tx, 0.0, sy, 0.0, ty, 0.0, 0.0, 1.0, tz]
}

fn make_tlas_instance(xform: [f32; 12], instance_id: u32, mask: u8) -> [u8; 64] {
    let mut b = [0u8; 64];
    for (i, &val) in xform.iter().enumerate() {
        b[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
    }
    let id_and_mask = (instance_id & 0x00FF_FFFF) | ((mask as u32) << 24);
    b[48..52].copy_from_slice(&id_and_mask.to_le_bytes());
    b
}

// =========================================================================
// Test 1: Hardware Tessellation (HS + DS + 3_CONTROL_POINT_PATCHLIST)
//         with PipelineStatistics query verification + RGBA readback
// =========================================================================

#[test]
fn entry614_hardware_tessellation_pipeline_stats_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("tess_pipeline_stats") else {
        return;
    };
    if !caps.tessellation || !caps.pipeline_stats {
        eprintln!(
            "[entry614 skip] tess_pipeline_stats: `{}` tess={} pipeline_stats={}",
            caps.device_name, caps.tessellation, caps.pipeline_stats
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    let vs_hlsl = r#"
struct VsIn {
    float3 pos : POSITION;
    float4 col : COLOR;
};
struct VsOut {
    float3 pos : POSITION;
    float4 col : COLOR;
};
VsOut VSMain(VsIn input) {
    VsOut o;
    o.pos = input.pos;
    o.col = input.col;
    return o;
}
"#;

    let hs_hlsl = r#"
struct VsOut {
    float3 pos : POSITION;
    float4 col : COLOR;
};
struct HsPatchConst {
    float edges[3] : SV_TessFactor;
    float inside   : SV_InsideTessFactor;
};
HsPatchConst HSConst(InputPatch<VsOut, 3> patch, uint pid : SV_PrimitiveID) {
    HsPatchConst o;
    o.edges[0] = 4.0f;
    o.edges[1] = 4.0f;
    o.edges[2] = 4.0f;
    o.inside   = 4.0f;
    return o;
}
[domain("tri")]
[partitioning("integer")]
[outputtopology("triangle_cw")]
[outputcontrolpoints(3)]
[patchconstantfunc("HSConst")]
VsOut HSMain(InputPatch<VsOut, 3> patch, uint i : SV_OutputControlPointID) {
    return patch[i];
}
"#;

    let ds_hlsl = r#"
struct VsOut {
    float3 pos : POSITION;
    float4 col : COLOR;
};
struct HsPatchConst {
    float edges[3] : SV_TessFactor;
    float inside   : SV_InsideTessFactor;
};
struct DsOut {
    float4 pos : SV_Position;
    float4 col : COLOR;
};
[domain("tri")]
DsOut DSMain(HsPatchConst pc, float3 bary : SV_DomainLocation, const OutputPatch<VsOut, 3> patch) {
    DsOut o;
    float3 p = patch[0].pos * bary.x + patch[1].pos * bary.y + patch[2].pos * bary.z;
    float4 c = patch[0].col * bary.x + patch[1].col * bary.y + patch[2].col * bary.z;
    o.pos = float4(p, 1.0f);
    o.col = c;
    return o;
}
"#;

    let ps_hlsl = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR;
};
float4 PSMain(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

    let (vs_spv, vs_b) = compile_hlsl_opt("e614_tess_vs", vs_hlsl, "VSMain", "vs_5_0", 0);
    let (hs_spv, hs_b) = compile_hlsl_opt(
        "e614_tess_hs",
        hs_hlsl,
        "HSMain",
        "hs_5_0",
        HS_SPIRV_BINDING_OFFSET,
    );
    let (ds_spv, ds_b) = compile_hlsl_opt(
        "e614_tess_ds",
        ds_hlsl,
        "DSMain",
        "ds_5_0",
        DS_SPIRV_BINDING_OFFSET,
    );
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "e614_tess_ps",
        ps_hlsl,
        "PSMain",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let bindings = merge_bindings(&[&vs_b, &hs_b, &ds_b, &ps_b]);

    const RT_W: u32 = 128;
    const RT_H: u32 = 128;
    let row_pitch = align_up_u32(RT_W * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rt_rb_bytes = u64::from(row_pitch) * u64::from(RT_H);
    let stats_bytes = D3D12_PIPELINE_STATISTICS_STRIDE_BYTES;

    const RT: u64 = 614_100;
    const VB: u64 = 614_101;
    const RB_IMG: u64 = 614_102;
    const RB_STATS: u64 = 614_103;
    const QH_STATS: u64 = 614_190;
    const PSO: u64 = 614_150;

    // Single coarse triangle patch spanning the viewport with RGB corner colors.
    let verts: [f32; 21] = [
        -0.8, -0.8, 0.0, 1.0, 0.0, 0.0, 1.0, // v0: bottom-left (red)
        0.8, -0.8, 0.0, 0.0, 1.0, 0.0, 1.0, // v1: bottom-right (green)
        0.0, 0.8, 0.0, 0.0, 0.0, 1.0, 1.0, // v2: top-center (blue)
    ];
    let vb_data: Vec<u8> = verts.iter().flat_map(|v| v.to_le_bytes()).collect();

    let resources = vec![
        make_tex2d_spec(RT, RT_W, RT_H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(VB, vb_data.len() as u64, true, false),
        make_buffer_spec(RB_IMG, rt_rb_bytes, false, true),
        make_buffer_spec(RB_STATS, stats_bytes, false, true),
    ];

    let pso = default_gfx_pso(
        PSO,
        vs_spv,
        Some(ps_spv),
        bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    exec.set_graphics_pso_tessellation(PSO, hs_spv, ds_spv, 3);

    exec.create_query_heap(QH_STATS, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, 1)
        .expect("create pipeline statistics query heap");

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB, 0, 28)],
        },
        D3d12ExecCommand::BeginQuery {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 0,
        },
        D3d12ExecCommand::ResolveQueryData {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            start_index: 0,
            num_queries: 1,
            dst_res_id: RB_STATS,
            aligned_dst_offset: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_IMG,
            dst_offset: 0,
            row_pitch,
            width: RT_W,
            height: RT_H,
            src_tex_id: RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[(VB, vb_data.as_slice())],
            &[
                (RB_IMG, rt_rb_bytes as usize),
                (RB_STATS, stats_bytes as usize),
            ],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch tess_pipeline_stats");

    let sb = find_rb(&out.readback_buffers, RB_STATS);
    assert_eq!(sb.len(), stats_bytes as usize);
    let mut stats = [0u64; D3D12_PIPELINE_STATISTICS_FIELD_COUNT];
    for (i, slot) in stats.iter_mut().enumerate() {
        *slot = u64::from_le_bytes(sb[i * 8..i * 8 + 8].try_into().unwrap());
    }
    let ia_vertices = stats[0];
    let ia_primitives = stats[1];
    let vs_invocations = stats[2];
    let c_invocations = stats[5];
    let c_primitives = stats[6];
    let ps_invocations = stats[7];
    let hs_invocations = stats[8];
    let ds_invocations = stats[9];

    eprintln!(
        "[entry614] tess_pipeline_stats on `{}`: IAV={ia_vertices} IAP={ia_primitives} VS={vs_invocations} HS={hs_invocations} DS={ds_invocations} CInv={c_invocations} CPrim={c_primitives} PS={ps_invocations}",
        caps.device_name
    );

    assert_eq!(ia_vertices, 3, "IAVertices must be 3 for 1 3-CP patch");
    assert_eq!(ia_primitives, 1, "IAPrimitives must be 1 for 1 patch");
    assert_eq!(vs_invocations, 3, "VSInvocations must be 3");
    assert!(
        hs_invocations > 0,
        "HSInvocations (TCS patches) must be > 0, got {hs_invocations}"
    );
    assert!(
        ds_invocations > 3,
        "DSInvocations (TES invocations) must be > 3 for tess factor 4.0, got {ds_invocations}"
    );
    assert!(
        c_invocations > 1,
        "CInvocations must be > 1 proving hardware subdivision, got {c_invocations}"
    );
    assert!(
        ps_invocations > 0,
        "PSInvocations must be > 0, got {ps_invocations}"
    );

    // Check RGBA pixel readback: interior is blended RGB, corners are outside -> black.
    let img = find_rb(&out.readback_buffers, RB_IMG);
    assert_rgba_near(
        read_rgba8_px(img, row_pitch, 4, 4),
        [0, 0, 0, 255],
        1,
        "tess outside top-left",
    );
    assert_rgba_near(
        read_rgba8_px(img, row_pitch, 124, 4),
        [0, 0, 0, 255],
        1,
        "tess outside top-right",
    );
    // Centroid near (64, 80) in Y-down framebuffer coordinates should have all 3 channels lit.
    let center = read_rgba8_px(img, row_pitch, 64, 80);
    assert!(
        center[0] > 40 && center[1] > 40 && center[2] > 40 && center[3] == 255,
        "tess interior pixel should be blended RGB, got {center:?}"
    );
    // Near bottom-left vertex (-0.8, -0.8) -> pixel (~18, ~108) is strongly red.
    let red_corner = read_rgba8_px(img, row_pitch, 20, 108);
    assert!(
        red_corner[0] > 180 && red_corner[1] < 40 && red_corner[2] < 40 && red_corner[3] == 255,
        "tess bottom-left corner should be red, got {red_corner:?}"
    );
    // Near bottom-right vertex (0.8, -0.8) -> pixel (~108, ~108) is strongly green.
    let green_corner = read_rgba8_px(img, row_pitch, 108, 108);
    assert!(
        green_corner[1] > 180
            && green_corner[0] < 40
            && green_corner[2] < 40
            && green_corner[3] == 255,
        "tess bottom-right corner should be green, got {green_corner:?}"
    );
    // Near top vertex (0.0, 0.8) -> pixel (~64, ~20) is strongly blue.
    let blue_corner = read_rgba8_px(img, row_pitch, 64, 20);
    assert!(
        blue_corner[2] > 180 && blue_corner[0] < 40 && blue_corner[1] < 40 && blue_corner[3] == 255,
        "tess top corner should be blue, got {blue_corner:?}"
    );

    exec.destroy_query_heap(QH_STATS);
    assert_zero_leaks(&mut exec, &[RT, VB, RB_IMG, RB_STATS]);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// =========================================================================
// Test 2: Indirect Compute Dispatch with GPU CountBuffer
//         ([1,1,1], [2,1,1], [4,1,1] with count=2 -> 12 threads, NOT 28)
// =========================================================================

#[test]
fn entry614_indirect_compute_dispatch_count_buffer_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("indirect_dispatch_count") else {
        return;
    };

    // Each thread atomically increments gStats[0] (total thread count) and updates gStats[1]
    // with the maximum SV_DispatchThreadID.x observed.
    let cs_hlsl = r#"
RWStructuredBuffer<uint> gStats : register(u0);

[numthreads(4, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    InterlockedAdd(gStats[0], 1u);
    InterlockedMax(gStats[1], dtid.x);
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_opt("e614_ind_cs", cs_hlsl, "CSMain", "cs_6_0", 0);
    let uav_bind = find_binding(&cs_b, 4, 0);
    let pso = D3d12ExecComputePsoSpec {
        id: 614_250,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };

    // 3 indirect dispatch argument structs (stride = 12 bytes each):
    //   [0]: (1, 1, 1) -> 4 threads (dtid.x in 0..=3)
    //   [1]: (2, 1, 1) -> 8 threads (dtid.x in 0..=7)
    //   [2]: (4, 1, 1) -> 16 threads (dtid.x in 0..=15)
    let args: [u32; 9] = [1, 1, 1, 2, 1, 1, 4, 1, 1];
    let args_bytes: Vec<u8> = args.iter().flat_map(|v| v.to_le_bytes()).collect();
    let zero_stats = [0u8; 16];

    const ARG_BUF: u64 = 614_200;
    const CNT_BUF_2: u64 = 614_201;
    const CNT_BUF_0: u64 = 614_202;
    const CNT_BUF_3: u64 = 614_203;
    const ZERO_BUF: u64 = 614_204;
    const STATS_A: u64 = 614_210;
    const STATS_B: u64 = 614_211;
    const STATS_C: u64 = 614_212;
    const RB_A: u64 = 614_220;
    const RB_B: u64 = 614_221;
    const RB_C: u64 = 614_222;
    const ALL_IDS: [u64; 11] = [
        ARG_BUF, CNT_BUF_2, CNT_BUF_0, CNT_BUF_3, ZERO_BUF, STATS_A, STATS_B, STATS_C, RB_A, RB_B,
        RB_C,
    ];

    let resources = vec![
        make_buffer_spec(ARG_BUF, args_bytes.len() as u64, true, false),
        make_buffer_spec(CNT_BUF_2, 16, true, false),
        make_buffer_spec(CNT_BUF_0, 16, true, false),
        make_buffer_spec(CNT_BUF_3, 16, true, false),
        make_buffer_spec(ZERO_BUF, 16, true, false),
        make_buffer_spec(STATS_A, 16, false, false),
        make_buffer_spec(STATS_B, 16, false, false),
        make_buffer_spec(STATS_C, 16, false, false),
        make_buffer_spec(RB_A, 8, false, true),
        make_buffer_spec(RB_B, 8, false, true),
        make_buffer_spec(RB_C, 8, false, true),
    ];

    let cnt2_bytes = 2u32.to_le_bytes();
    let cnt0_bytes = 0u32.to_le_bytes();
    let cnt3_bytes = 3u32.to_le_bytes();

    let cmds = vec![
        // Zero all 3 stats buffers on GPU.
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: STATS_A,
            dst_offset: 0,
            src_id: ZERO_BUF,
            src_offset: 0,
            num_bytes: 16,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: STATS_B,
            dst_offset: 0,
            src_id: ZERO_BUF,
            src_offset: 0,
            num_bytes: 16,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: STATS_C,
            dst_offset: 0,
            src_id: ZERO_BUF,
            src_offset: 0,
            num_bytes: 16,
        },
        // Case A: CountBuffer = 2 -> only [1,1,1] + [2,1,1] execute (12 threads, max dtid.x = 7).
        D3d12ExecCommand::DispatchIndirectCounted {
            pso_id: pso.id,
            bindings: vec![storage_slot(
                SHADER_STAGE_COMPUTE_BIT,
                uav_bind,
                4,
                STATS_A,
                16,
            )],
            arg_buf_id: ARG_BUF,
            arg_offset: 0,
            count_buf_id: Some(CNT_BUF_2),
            count_offset: 0,
            max_count: 3,
            stride: 12,
        },
        // Case B: CountBuffer = 0 -> 0 dispatches execute (0 threads, max dtid.x = 0).
        D3d12ExecCommand::DispatchIndirectCounted {
            pso_id: pso.id,
            bindings: vec![storage_slot(
                SHADER_STAGE_COMPUTE_BIT,
                uav_bind,
                4,
                STATS_B,
                16,
            )],
            arg_buf_id: ARG_BUF,
            arg_offset: 0,
            count_buf_id: Some(CNT_BUF_0),
            count_offset: 0,
            max_count: 3,
            stride: 12,
        },
        // Case C: CountBuffer = 3 -> all 3 execute (4 + 8 + 16 = 28 threads, max dtid.x = 15).
        D3d12ExecCommand::DispatchIndirectCounted {
            pso_id: pso.id,
            bindings: vec![storage_slot(
                SHADER_STAGE_COMPUTE_BIT,
                uav_bind,
                4,
                STATS_C,
                16,
            )],
            arg_buf_id: ARG_BUF,
            arg_offset: 0,
            count_buf_id: Some(CNT_BUF_3),
            count_offset: 0,
            max_count: 3,
            stride: 12,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_A,
            dst_offset: 0,
            src_id: STATS_A,
            src_offset: 0,
            num_bytes: 8,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_B,
            dst_offset: 0,
            src_id: STATS_B,
            src_offset: 0,
            num_bytes: 8,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_C,
            dst_offset: 0,
            src_id: STATS_C,
            src_offset: 0,
            num_bytes: 8,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[
                (ARG_BUF, args_bytes.as_slice()),
                (CNT_BUF_2, &cnt2_bytes),
                (CNT_BUF_0, &cnt0_bytes),
                (CNT_BUF_3, &cnt3_bytes),
                (ZERO_BUF, &zero_stats),
            ],
            &[(RB_A, 8), (RB_B, 8), (RB_C, 8)],
            &[],
            &[pso],
            &cmds,
            None,
        )
        .expect("execute_batch indirect_dispatch_count");

    let a = find_rb(&out.readback_buffers, RB_A);
    let b = find_rb(&out.readback_buffers, RB_B);
    let c = find_rb(&out.readback_buffers, RB_C);
    let (a_cnt, a_max) = (read_u32(a, 0), read_u32(a, 4));
    let (b_cnt, b_max) = (read_u32(b, 0), read_u32(b, 4));
    let (c_cnt, c_max) = (read_u32(c, 0), read_u32(c, 4));

    eprintln!(
        "[entry614] indirect_dispatch_count on `{}`: count=2 -> (threads={a_cnt}, maxX={a_max}) count=0 -> (threads={b_cnt}, maxX={b_max}) count=3 -> (threads={c_cnt}, maxX={c_max})",
        caps.device_name
    );

    assert_eq!(
        a_cnt, 12,
        "count=2 must run 4+8=12 threads (skip 3rd dispatch)"
    );
    assert_eq!(a_max, 7, "count=2 max SV_DispatchThreadID.x must be 7");
    assert_eq!(b_cnt, 0, "count=0 must run 0 threads");
    assert_eq!(b_max, 0, "count=0 max SV_DispatchThreadID.x must be 0");
    assert_eq!(c_cnt, 28, "count=3 must run 4+8+16=28 threads");
    assert_eq!(c_max, 15, "count=3 max SV_DispatchThreadID.x must be 15");

    assert_zero_leaks(&mut exec, &ALL_IDS);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// =========================================================================
// Test 3: Ray Tracing BLAS + 2-instance TLAS build, refit/update, & RayQuery
//         (capability-gated on adapter RT support)
// =========================================================================

#[test]
fn entry614_rt_blas_tlas_refit_and_rayquery_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("rt_blas_tlas_refit") else {
        return;
    };

    if !caps.hardware_ray_query {
        // Clean capability query / fallback check on adapters without RT support.
        assert!(!exec.vulkan_device().supports_hardware_ray_query());
        let prebuild = exec.query_rt_as_prebuild_info_geoms_with_flags(
            true,
            &[],
            2,
            D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE | D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE,
        );
        eprintln!(
            "[entry614] rt_blas_tlas_refit fallback on `{}`: hw_ray_query=false prebuild_ok={}",
            caps.device_name,
            prebuild.is_ok()
        );
        assert_zero_leaks(&mut exec, &[]);
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    let rq_cs_hlsl = r#"
RaytracingAccelerationStructure gScene : register(t0);
RWStructuredBuffer<float4> gOut : register(u0);

[numthreads(6, 6, 1)]
void CS_RayQuery(uint3 dtid : SV_DispatchThreadID) {
    uint px = dtid.x;
    uint py = dtid.y;
    uint idx = py * 12u + px;

    RayDesc ray;
    ray.Origin = float3((float)px + 0.35f, (float)py + 0.27f, 0.0f);
    ray.Direction = float3(0.0f, 0.0f, 1.0f);
    ray.TMin = 0.01f;
    ray.TMax = 100.0f;

    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(gScene, RAY_FLAG_NONE, 0xFFu, ray);
    while (q.Proceed()) {
    }

    uint base = idx * 2u;
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        gOut[base] = float4(1.0f, q.CommittedRayT(), (float)q.CommittedInstanceID(), 1.0f);
        gOut[base + 1u] = float4(q.CommittedTriangleBarycentrics(), (float)q.CommittedPrimitiveIndex(), 1.0f);
    } else {
        gOut[base] = float4(0.0f, -1.0f, -1.0f, 0.0f);
        gOut[base + 1u] = float4(0.0f, 0.0f, -1.0f, 0.0f);
    }
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_opt("e614_rq_cs", rq_cs_hlsl, "CS_RayQuery", "cs_6_6", 0);
    let tlas_bind = find_binding(&cs_b, 11, 0);
    let out_bind = find_binding(&cs_b, 4, 0);
    let pso = D3d12ExecComputePsoSpec {
        id: 614_350,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };

    // Unit quad [0, 1] x [0, 1] at local z = 2.0 (2 triangles).
    let verts: [f32; 18] = [
        0.0, 0.0, 2.0, 1.0, 0.0, 2.0, 0.0, 1.0, 2.0, // prim 0
        1.0, 1.0, 2.0, 0.0, 1.0, 2.0, 1.0, 0.0, 2.0, // prim 1
    ];
    let vb_bytes: Vec<u8> = verts.iter().flat_map(|v| v.to_le_bytes()).collect();

    const VB: u64 = 614_310;
    const BLAS: u64 = 614_311;
    const TLAS: u64 = 614_312;
    const SCRATCH: u64 = 614_313;
    const INST_BUF: u64 = 614_314;
    const OUT_UAV: u64 = 614_315;
    const OUT_RB: u64 = 614_316;
    const ALL_IDS: [u64; 7] = [VB, BLAS, TLAS, SCRATCH, INST_BUF, OUT_UAV, OUT_RB];

    let tri_spec = [D3d12ExecRtTriangleGeomSpec {
        vertex_res_id: VB,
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
    let geom_spec = [D3d12ExecRtGeomSpec::Triangles(tri_spec[0].clone())];
    let allow_flags =
        D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE | D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE;
    let update_flags = allow_flags | D3D12_RT_AS_BUILD_FLAG_PERFORM_UPDATE;

    let blas_info = exec
        .query_rt_as_prebuild_info_geoms_with_flags(false, &geom_spec, 0, allow_flags)
        .expect("BLAS prebuild info");
    let tlas_info = exec
        .query_rt_as_prebuild_info_geoms_with_flags(true, &[], 2, allow_flags)
        .expect("TLAS prebuild info");
    let scratch_bytes = blas_info
        .scratch_data_size_bytes
        .max(tlas_info.scratch_data_size_bytes)
        .max(tlas_info.update_scratch_data_size_bytes)
        .max(65536);

    let out_bytes = (12 * 12 * 2 * 16) as u64;
    let resources = vec![
        make_buffer_spec(VB, 256, true, false),
        make_buffer_spec(
            BLAS,
            blas_info.result_data_max_size_bytes.max(4096),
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
        make_buffer_spec(INST_BUF, 256, true, false),
        make_buffer_spec(OUT_UAV, out_bytes, false, false),
        make_buffer_spec(OUT_RB, out_bytes, false, true),
    ];

    let quad_scale = 3.0f32;
    let frame_cfgs: [[(f32, f32, f32, u32); 2]; 2] = [
        [(1.0, 1.0, 0.0, 101), (8.0, 8.0, 2.0, 202)], // Frame 0: initial build
        [(8.0, 8.0, 1.0, 103), (1.0, 1.0, 3.0, 204)], // Frame 1: TLAS refit/update
    ];

    for (frame, cfg) in frame_cfgs.iter().enumerate() {
        let mut inst_bytes = Vec::with_capacity(128);
        for &(tx, ty, tz, id) in cfg {
            inst_bytes.extend_from_slice(&make_tlas_instance(
                make_scale_translate(quad_scale, quad_scale, tx, ty, tz),
                id,
                0xFF,
            ));
        }

        let mut cmds = Vec::new();
        if frame == 0 {
            cmds.push(D3d12ExecCommand::BuildRaytracingAsEx {
                dst_res_id: BLAS,
                dst_offset: 0,
                scratch_res_id: SCRATCH,
                scratch_offset: 0,
                src_res_id: None,
                src_offset: 0,
                build_flags: allow_flags,
                inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri_spec.to_vec()),
            });
            cmds.push(D3d12ExecCommand::BuildRaytracingAsEx {
                dst_res_id: TLAS,
                dst_offset: 0,
                scratch_res_id: SCRATCH,
                scratch_offset: 0,
                src_res_id: None,
                src_offset: 0,
                build_flags: allow_flags,
                inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                    instance_buf_id: INST_BUF,
                    instance_buf_offset: 0,
                    instance_count: 2,
                    instance_blas_targets: vec![(BLAS, 0); 2],
                },
            });
        } else {
            cmds.push(D3d12ExecCommand::BuildRaytracingAsEx {
                dst_res_id: TLAS,
                dst_offset: 0,
                scratch_res_id: SCRATCH,
                scratch_offset: 0,
                src_res_id: Some(TLAS),
                src_offset: 0,
                build_flags: update_flags,
                inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                    instance_buf_id: INST_BUF,
                    instance_buf_offset: 0,
                    instance_count: 2,
                    instance_blas_targets: vec![(BLAS, 0); 2],
                },
            });
        }
        cmds.push(D3d12ExecCommand::Dispatch {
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
                storage_slot(SHADER_STAGE_COMPUTE_BIT, out_bind, 4, OUT_UAV, out_bytes),
            ],
            x: 2,
            y: 2,
            z: 1,
        });
        cmds.push(D3d12ExecCommand::CopyBufferRegion {
            dst_id: OUT_RB,
            dst_offset: 0,
            src_id: OUT_UAV,
            src_offset: 0,
            num_bytes: out_bytes,
        });

        let uploads = if frame == 0 {
            vec![(VB, vb_bytes.as_slice()), (INST_BUF, inst_bytes.as_slice())]
        } else {
            vec![(INST_BUF, inst_bytes.as_slice())]
        };

        let out = exec
            .execute_batch(
                &resources,
                &uploads,
                &[(OUT_RB, out_bytes as usize)],
                &[],
                std::slice::from_ref(&pso),
                &cmds,
                None,
            )
            .unwrap_or_else(|e| panic!("execute_batch rt frame {frame} failed: {e:?}"));

        let rb = find_rb(&out.readback_buffers, OUT_RB);
        let mut hits = 0usize;
        for py in 0..12u32 {
            for px in 0..12u32 {
                let rx = px as f32 + 0.35;
                let ry = py as f32 + 0.27;
                let mut expected: Option<(f32, u32)> = None;
                for &(tx, ty, tz, id) in cfg {
                    if rx >= tx && rx <= tx + quad_scale && ry >= ty && ry <= ty + quad_scale {
                        let t = tz + 2.0;
                        if expected.is_none_or(|(best_t, _)| t < best_t) {
                            expected = Some((t, id));
                        }
                    }
                }
                let base = ((py * 12 + px) * 2 * 16) as usize;
                let hit_flag = read_f32(rb, base);
                let ray_t = read_f32(rb, base + 4);
                let inst_id = read_f32(rb, base + 8);
                if let Some((exp_t, exp_id)) = expected {
                    hits += 1;
                    assert!(
                        (hit_flag - 1.0).abs() < 1e-3,
                        "frame {frame} ({px},{py}): expected hit, got flag={hit_flag}"
                    );
                    assert!(
                        (ray_t - exp_t).abs() < 1e-2,
                        "frame {frame} ({px},{py}): ray_t={ray_t} != expected {exp_t}"
                    );
                    assert_eq!(
                        inst_id.round() as u32,
                        exp_id,
                        "frame {frame} ({px},{py}): inst_id={inst_id} != expected {exp_id}"
                    );
                } else {
                    assert!(
                        hit_flag.abs() < 1e-3,
                        "frame {frame} ({px},{py}): expected miss, got flag={hit_flag} t={ray_t} id={inst_id}"
                    );
                }
            }
        }
        assert_eq!(
            hits, 18,
            "frame {frame}: two non-overlapping 3x3 quads must hit exactly 18 rays"
        );
        eprintln!(
            "[entry614] rt_blas_tlas_refit frame {frame} on `{}`: {hits}/144 rays hit with exact InstanceID & T",
            caps.device_name
        );
    }

    assert_zero_leaks(&mut exec, &ALL_IDS);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
