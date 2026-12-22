//! Entry #608: Live dual-adapter GPU hardware-feature E2E verification (RTX 4060 Ti + WSL Lavapipe):
//! 1. Pipeline statistics query (`BeginQuery`/`EndQuery`/`ResolveQueryData` on
//!    `D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS`) verifying exact vertex/primitive counters and
//!    non-zero fragment invocations for a known 2-triangle quad.
//! 2. Depth-bounds testing (`OMSetDepthBounds` / `depth_bounds_test_enable`) with a pre-filled depth
//!    buffer (`z=0.25` left half, `z=0.75` right half) restricted to `[0.1, 0.5]`.
//! 3. Count-buffer `ExecuteIndirect` (`DrawIndirect` and `DrawIndexedIndirect` with 4 commands and
//!    a GPU count buffer containing `2`), verifying only the left two quadrants are shaded and zero
//!    resources, slabs, or bytes leak on teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecCommand, D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement, D3d12ExecRenderTarget,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, D3D12_PIPELINE_STATISTICS_FIELD_COUNT,
    D3D12_PIPELINE_STATISTICS_STRIDE_BYTES, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS,
    D3D12_QUERY_TYPE_PIPELINE_STATISTICS, PS_SPIRV_BINDING_OFFSET,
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
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const HLSL_POS3_COL_VS: &str = r#"
struct VsIn {
    float3 pos : POSITION;
    float4 col : COLOR;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos, 1.0);
    o.col = input.col;
    return o;
}
"#;

const HLSL_COL_PS: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR;
};
float4 main(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry608")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry608_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct AdapterCaps {
    device_name: String,
    pipeline_stats: bool,
    depth_bounds: bool,
    draw_indirect_count: bool,
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry608 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        pipeline_stats: vk_dev.supports_pipeline_statistics_query(),
        depth_bounds: vk_dev.supports_depth_bounds(),
        draw_indirect_count: vk_dev.supports_draw_indirect_count(),
    };
    eprintln!(
        "[entry608] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} discrete={} pipeline_stats={} depth_bounds={} indirect_count={}",
        info.device_name,
        info.vendor_id,
        info.device_id,
        info.is_discrete,
        caps.pipeline_stats,
        caps.depth_bounds,
        caps.draw_indirect_count,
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
    dsv_format: u32,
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
        dsv_format,
    }
}

fn full_rtv(resource_id: u64) -> D3d12ExecRenderTarget {
    D3d12ExecRenderTarget {
        resource_id,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    }
}

fn align_up_u32(val: u32, align: u32) -> u32 {
    debug_assert!(align.is_power_of_two());
    (val + align - 1) & !(align - 1)
}

fn push_f32s(out: &mut Vec<u8>, vals: &[f32]) {
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn push_u32s(out: &mut Vec<u8>, vals: &[u32]) {
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn push_quad_pos3_col(
    out: &mut Vec<u8>,
    rect_px: [f32; 4],
    rt_size: [f32; 2],
    z: f32,
    col: [f32; 4],
) {
    let [x0, y0, x1, y1] = rect_px;
    let [w, h] = rt_size;
    let l = (x0 / w) * 2.0 - 1.0;
    let r = (x1 / w) * 2.0 - 1.0;
    let t = 1.0 - (y0 / h) * 2.0;
    let b = 1.0 - (y1 / h) * 2.0;
    let verts = [
        [l, t, z],
        [r, t, z],
        [r, b, z],
        [l, t, z],
        [r, b, z],
        [l, b, z],
    ];
    for p in verts {
        push_f32s(out, &[p[0], p[1], p[2], col[0], col[1], col[2], col[3]]);
    }
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, b)| b.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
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

#[test]
fn entry608_pipeline_statistics_query_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("pipeline_stats") else {
        return;
    };
    if !caps.pipeline_stats {
        eprintln!(
            "[entry608 skip] pipeline_stats: `{}` lacks pipelineStatisticsQuery",
            caps.device_name
        );
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    let (vs_spv, mut bindings) =
        compile_hlsl_opt("e608_ps_vs", HLSL_POS3_COL_VS, "main", "vs_5_0", 0);
    let (ps_spv, ps_bindings) = compile_hlsl_opt(
        "e608_ps_ps",
        HLSL_COL_PS,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    bindings.extend(ps_bindings);

    const RT_W: u32 = 128;
    const RT_H: u32 = 128;
    let row_pitch = align_up_u32(RT_W * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rt_rb_bytes = u64::from(row_pitch) * u64::from(RT_H);
    let stats_bytes = D3D12_PIPELINE_STATISTICS_STRIDE_BYTES;

    const RT: u64 = 608_100;
    const VB: u64 = 608_101;
    const RB_IMG: u64 = 608_102;
    const RB_STATS: u64 = 608_103;
    const QH_STATS: u64 = 608_190;
    const PSO: u64 = 608_150;

    let mut vb_data = Vec::new();
    // Single 64x64 quad: 2 triangles, 6 vertices, covering [32,96) x [32,96).
    push_quad_pos3_col(
        &mut vb_data,
        [32.0, 32.0, 96.0, 96.0],
        [RT_W as f32, RT_H as f32],
        0.5,
        [0.0, 1.0, 0.0, 1.0],
    );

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
        0,
    );

    exec.create_query_heap(QH_STATS, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, 1)
        .expect("create pipeline statistics query heap");

    let cmds = vec![
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(RT)],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
        D3d12ExecCommand::BeginQuery {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 0,
        },
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB, 0, 28)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO,
            bindings: Vec::new(),
            vertex_count: 6,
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
        .expect("execute_batch pipeline_stats");

    let img = find_rb(&out.readback_buffers, RB_IMG);
    assert_rgba_near(
        read_rgba8_px(img, row_pitch, 64, 64),
        [0, 255, 0, 255],
        1,
        "pipeline_stats center",
    );
    assert_rgba_near(
        read_rgba8_px(img, row_pitch, 8, 8),
        [0, 0, 0, 255],
        1,
        "pipeline_stats outside",
    );

    let sb = find_rb(&out.readback_buffers, RB_STATS);
    assert_eq!(sb.len(), stats_bytes as usize);
    let mut stats = [0u64; D3D12_PIPELINE_STATISTICS_FIELD_COUNT];
    for (i, slot) in stats.iter_mut().enumerate() {
        let base = i * 8;
        *slot = u64::from_le_bytes(sb[base..base + 8].try_into().unwrap());
    }
    let ia_vertices = stats[0];
    let ia_primitives = stats[1];
    let vs_invocations = stats[2];
    let c_invocations = stats[5];
    let c_primitives = stats[6];
    let ps_invocations = stats[7];

    eprintln!(
        "[entry608] pipeline_stats on `{}`: IAVertices={ia_vertices} IAPrimitives={ia_primitives} VS={vs_invocations} CInv={c_invocations} CPrim={c_primitives} PS={ps_invocations}",
        caps.device_name
    );

    assert_eq!(ia_vertices, 6, "IAVertices must be 6 for 2 triangles");
    assert_eq!(ia_primitives, 2, "IAPrimitives must be 2 for 2 triangles");
    assert_eq!(vs_invocations, 6, "VSInvocations must be 6 for 6 vertices");
    assert!(
        c_invocations >= 2,
        "CInvocations must be >= 2, got {c_invocations}"
    );
    if !caps.device_name.to_ascii_lowercase().contains("llvmpipe") {
        assert!(
            c_primitives >= 2,
            "CPrimitives must be >= 2 on hardware adapter `{}`, got {c_primitives}",
            caps.device_name
        );
    }
    assert!(
        ps_invocations >= 64 * 64,
        "PSInvocations must cover 64x64 quad (>= 4096), got {ps_invocations}"
    );

    exec.destroy_query_heap(QH_STATS);
    assert_zero_leaks(&mut exec, &[RT, VB, RB_IMG, RB_STATS]);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry608_depth_bounds_test_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("depth_bounds") else {
        return;
    };
    if !caps.depth_bounds {
        eprintln!(
            "[entry608 skip] depth_bounds: `{}` lacks depthBounds",
            caps.device_name
        );
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    let (vs_spv, mut bindings) =
        compile_hlsl_opt("e608_db_vs", HLSL_POS3_COL_VS, "main", "vs_5_0", 0);
    let (ps_spv, ps_bindings) = compile_hlsl_opt(
        "e608_db_ps",
        HLSL_COL_PS,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    bindings.extend(ps_bindings);

    const RT_W: u32 = 128;
    const RT_H: u32 = 64;
    let row_pitch = align_up_u32(RT_W * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rt_rb_bytes = u64::from(row_pitch) * u64::from(RT_H);

    const RT: u64 = 608_200;
    const DSV: u64 = 608_201;
    const VB: u64 = 608_202;
    const RB_IMG: u64 = 608_203;
    const PSO_PREFILL: u64 = 608_250;
    const PSO_DB: u64 = 608_251;

    let mut vb_data = Vec::new();
    // Quad 0 (verts 0..6): left half [0,64)x[0,64) at z=0.25 (inside [0.1, 0.5]).
    push_quad_pos3_col(
        &mut vb_data,
        [0.0, 0.0, 64.0, 64.0],
        [RT_W as f32, RT_H as f32],
        0.25,
        [1.0, 1.0, 1.0, 1.0],
    );
    // Quad 1 (verts 6..12): right half [64,128)x[0,64) at z=0.75 (outside [0.1, 0.5]).
    push_quad_pos3_col(
        &mut vb_data,
        [64.0, 0.0, 128.0, 64.0],
        [RT_W as f32, RT_H as f32],
        0.75,
        [1.0, 1.0, 1.0, 1.0],
    );
    // Quad 2 (verts 12..18): fullscreen amber [0,128)x[0,64).
    push_quad_pos3_col(
        &mut vb_data,
        [0.0, 0.0, 128.0, 64.0],
        [RT_W as f32, RT_H as f32],
        0.5,
        [1.0, 190.0 / 255.0, 0.0, 1.0],
    );

    let resources = vec![
        make_tex2d_spec(RT, RT_W, RT_H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(DSV, RT_W, RT_H, DXGI_FORMAT_D32_FLOAT, true, false),
        make_buffer_spec(VB, vb_data.len() as u64, true, false),
        make_buffer_spec(RB_IMG, rt_rb_bytes, false, true),
    ];

    let mut pso_prefill = default_gfx_pso(
        PSO_PREFILL,
        vs_spv.clone(),
        Some(ps_spv.clone()),
        bindings.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
    );
    pso_prefill.depth_enable = true;
    pso_prefill.depth_write = true;
    pso_prefill.depth_func = D3D12_COMPARISON_FUNC_ALWAYS;
    pso_prefill.write_mask = [0; 8];

    let pso_db = default_gfx_pso(
        PSO_DB,
        vs_spv,
        Some(ps_spv),
        bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
    )
    .with_depth_bounds_test(true);

    let cmds = vec![
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(RT)],
            dsv: Some(full_rtv(DSV)),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 40.0 / 255.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB, 0, 28)],
        },
        // Pre-fill depth: left half z=0.25, right half z=0.75 (color writes masked).
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_PREFILL,
            bindings: Vec::new(),
            vertex_count: 12,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Restricted depth-bounds pass: only z in [0.1, 0.5] may shade.
        D3d12ExecCommand::SetDepthBounds { min: 0.1, max: 0.5 },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DB,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 12,
            first_instance: 0,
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
            &[(RB_IMG, rt_rb_bytes as usize)],
            &[pso_prefill, pso_db],
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch depth_bounds");

    let img = find_rb(&out.readback_buffers, RB_IMG);
    let left_px = read_rgba8_px(img, row_pitch, 32, 32);
    let right_px = read_rgba8_px(img, row_pitch, 96, 32);
    eprintln!(
        "[entry608] depth_bounds on `{}`: left(z=0.25)={left_px:?} right(z=0.75)={right_px:?}",
        caps.device_name
    );

    assert_rgba_near(left_px, [255, 190, 0, 255], 1, "depth_bounds left z=0.25");
    assert_rgba_near(right_px, [0, 0, 40, 255], 1, "depth_bounds right z=0.75");

    assert_zero_leaks(&mut exec, &[RT, DSV, VB, RB_IMG]);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry608_indirect_count_draw_and_indexed_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("indirect_count") else {
        return;
    };
    if !caps.draw_indirect_count {
        eprintln!(
            "[entry608 skip] indirect_count: `{}` lacks drawIndirectCount",
            caps.device_name
        );
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    let (vs_spv, mut bindings) =
        compile_hlsl_opt("e608_ic_vs", HLSL_POS3_COL_VS, "main", "vs_5_0", 0);
    let (ps_spv, ps_bindings) = compile_hlsl_opt(
        "e608_ic_ps",
        HLSL_COL_PS,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    bindings.extend(ps_bindings);

    const RT_W: u32 = 128;
    const RT_H: u32 = 128;
    let row_pitch = align_up_u32(RT_W * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rt_rb_bytes = u64::from(row_pitch) * u64::from(RT_H);

    const RT_DRAW: u64 = 608_300;
    const RT_IDX: u64 = 608_301;
    const VB: u64 = 608_302;
    const IB: u64 = 608_303;
    const ARG_DRAW: u64 = 608_304;
    const ARG_IDX: u64 = 608_305;
    const CNT_BUF: u64 = 608_306;
    const RB_DRAW: u64 = 608_307;
    const RB_IDX: u64 = 608_308;
    const PSO: u64 = 608_350;

    let mut vb_data = Vec::new();
    let quads: [([f32; 4], [f32; 4]); 4] = [
        ([0.0, 0.0, 64.0, 64.0], [1.0, 0.0, 0.0, 1.0]), // Q0 top-left red
        ([0.0, 64.0, 64.0, 128.0], [0.0, 1.0, 0.0, 1.0]), // Q1 bottom-left green
        ([64.0, 0.0, 128.0, 64.0], [0.0, 0.0, 1.0, 1.0]), // Q2 top-right blue (skipped)
        ([64.0, 64.0, 128.0, 128.0], [1.0, 1.0, 0.0, 1.0]), // Q3 bottom-right yellow (skipped)
    ];
    for (rect, col) in quads {
        push_quad_pos3_col(&mut vb_data, rect, [RT_W as f32, RT_H as f32], 0.5, col);
    }

    let mut ib_data = Vec::new();
    for i in 0..24u32 {
        push_u32s(&mut ib_data, &[i]);
    }

    let mut arg_draw_data = Vec::new();
    let mut arg_idx_data = Vec::new();
    for i in 0..4u32 {
        // VkDrawIndirectCommand: vertexCount, instanceCount, firstVertex, firstInstance
        push_u32s(&mut arg_draw_data, &[6, 1, i * 6, 0]);
        // VkDrawIndexedIndirectCommand: indexCount, instanceCount, firstIndex, vertexOffset, firstInstance
        push_u32s(&mut arg_idx_data, &[6, 1, i * 6, 0, 0]);
    }

    let cnt_data = 2u32.to_le_bytes();

    let resources = vec![
        make_tex2d_spec(RT_DRAW, RT_W, RT_H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(RT_IDX, RT_W, RT_H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(VB, vb_data.len() as u64, true, false),
        make_buffer_spec(IB, ib_data.len() as u64, true, false),
        make_buffer_spec(ARG_DRAW, arg_draw_data.len() as u64, true, false),
        make_buffer_spec(ARG_IDX, arg_idx_data.len() as u64, true, false),
        make_buffer_spec(CNT_BUF, cnt_data.len() as u64, true, false),
        make_buffer_spec(RB_DRAW, rt_rb_bytes, false, true),
        make_buffer_spec(RB_IDX, rt_rb_bytes, false, true),
    ];

    let pso = default_gfx_pso(
        PSO,
        vs_spv,
        Some(ps_spv),
        bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );

    let cmds = vec![
        // Pass 1: DrawIndirect with count=2 / max_count=4.
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(RT_DRAW)],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_DRAW,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB, 0, 28)],
        },
        D3d12ExecCommand::DrawIndirect {
            pso_id: PSO,
            bindings: Vec::new(),
            arg_buf_id: ARG_DRAW,
            arg_offset: 0,
            count_buf_id: Some(CNT_BUF),
            count_offset: 0,
            max_count: 4,
            stride: 16,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_DRAW,
            dst_offset: 0,
            row_pitch,
            width: RT_W,
            height: RT_H,
            src_tex_id: RT_DRAW,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Pass 2: DrawIndexedIndirect with count=2 / max_count=4.
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(RT_IDX)],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_IDX,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetIndexBuffer(Some((IB, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::DrawIndexedIndirect {
            pso_id: PSO,
            bindings: Vec::new(),
            arg_buf_id: ARG_IDX,
            arg_offset: 0,
            count_buf_id: Some(CNT_BUF),
            count_offset: 0,
            max_count: 4,
            stride: 20,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_IDX,
            dst_offset: 0,
            row_pitch,
            width: RT_W,
            height: RT_H,
            src_tex_id: RT_IDX,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[
                (VB, vb_data.as_slice()),
                (IB, ib_data.as_slice()),
                (ARG_DRAW, arg_draw_data.as_slice()),
                (ARG_IDX, arg_idx_data.as_slice()),
                (CNT_BUF, cnt_data.as_slice()),
            ],
            &[
                (RB_DRAW, rt_rb_bytes as usize),
                (RB_IDX, rt_rb_bytes as usize),
            ],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch indirect_count");

    for (label, rb_id) in [("DrawIndirect", RB_DRAW), ("DrawIndexedIndirect", RB_IDX)] {
        let img = find_rb(&out.readback_buffers, rb_id);
        let q0 = read_rgba8_px(img, row_pitch, 32, 32);
        let q1 = read_rgba8_px(img, row_pitch, 32, 96);
        let q2 = read_rgba8_px(img, row_pitch, 96, 32);
        let q3 = read_rgba8_px(img, row_pitch, 96, 96);
        eprintln!(
            "[entry608] {label}(count=2/4) on `{}`: Q0={q0:?} Q1={q1:?} Q2={q2:?} Q3={q3:?}",
            caps.device_name
        );
        assert_rgba_near(q0, [255, 0, 0, 255], 1, &format!("{label} Q0 top-left"));
        assert_rgba_near(q1, [0, 255, 0, 255], 1, &format!("{label} Q1 bottom-left"));
        assert_rgba_near(
            q2,
            [0, 0, 0, 255],
            1,
            &format!("{label} Q2 top-right untouched"),
        );
        assert_rgba_near(
            q3,
            [0, 0, 0, 255],
            1,
            &format!("{label} Q3 bottom-right untouched"),
        );
    }

    assert_zero_leaks(
        &mut exec,
        &[
            RT_DRAW, RT_IDX, VB, IB, ARG_DRAW, ARG_IDX, CNT_BUF, RB_DRAW, RB_IDX,
        ],
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
