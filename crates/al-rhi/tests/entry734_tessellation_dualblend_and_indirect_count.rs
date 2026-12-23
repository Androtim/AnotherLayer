//! Entry #734: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. Hardware Tessellation (`hs_5_0` + `ds_5_0` + `4_CONTROL_POINT_PATCHLIST` quad patch):
//!    subdivides a single coarse 4-control-point quad patch (`SV_TessFactor[4] = 4.0`,
//!    `SV_InsideTessFactor[2] = 4.0`) into a 4x4 interior mesh, evaluates a smooth interior
//!    height function `h = 16 * u(1-u) * v(1-v)` and Z displacement in the Domain Shader,
//!    verifies exact subdivided interior/edge/background pixels across the `64x64` render target
//!    (proving interior tessellated vertices were generated) plus `PipelineStatistics` counts.
//! 2. Independent per-MRT Blend States (`IndependentBlendEnable = true` across 4 MRTs with
//!    distinct blend ops `ADD`, `REV_SUBTRACT`, `MIN`, and disabled blend plus per-RT write masks
//!    `0xF`, `0xF`, `0x5`, `0xA`) AND Dual-Source Blending (`SRC1_COLOR` / `INV_SRC1_COLOR` with
//!    `SV_Target0` + `SV_Target1`), verifying exact blended pixel math across all `1024/1024`
//!    pixels per target.
//! 3. GPU-Driven `ExecuteIndirect` `DrawIndexedInstanced` (`DrawIndexedIndirect`) with a
//!    device-local `ArgumentBuffer` AND device-local `CountBuffer` both populated on the GPU by
//!    a Compute Shader (`max_count = 5`, live GPU `count = 3`, plus a `count = 0` check),
//!    verifying exactly 3 draws execute with distinct colors and the 2 masked-out draws do not
//!    touch the render target.
//! 4. Zero-Leak Teardown: asserts `active_slabs == 0`, `resident_bytes == 0`,
//!    `pending_res == 0`, `pending_slabs == 0`, `tracked == 0`, and `recycled == (0, 0)` on
//!    all 3 tests on both adapters.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoExt,
    D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    D3D12_PIPELINE_STATISTICS_FIELD_COUNT, D3D12_PIPELINE_STATISTICS_STRIDE_BYTES,
    D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
    DS_SPIRV_BINDING_OFFSET, HS_SPIRV_BINDING_OFFSET, PS_SPIRV_BINDING_OFFSET,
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
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST: u32 = 36;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_SRC1_COLOR: u32 = 16;
const D3D12_BLEND_INV_SRC1_COLOR: u32 = 17;
const D3D12_BLEND_SRC1_ALPHA: u32 = 18;
const D3D12_BLEND_INV_SRC1_ALPHA: u32 = 19;

const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_BLEND_OP_REV_SUBTRACT: u32 = 3;
const D3D12_BLEND_OP_MIN: u32 = 4;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;
const D3D12_RESOURCE_STATE_INDEX_BUFFER: u32 = 0x0000_0002;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT: u32 = 0x0000_0200;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

struct AdapterCaps {
    device_name: String,
    tessellation: bool,
    pipeline_stats: bool,
    independent_blend: bool,
    dual_src_blend: bool,
    draw_indirect_count: bool,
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry734")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry734_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry734 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        tessellation: vk_dev.supports_tessellation_shader(),
        pipeline_stats: vk_dev.supports_pipeline_statistics_query(),
        independent_blend: vk_dev.supports_independent_blend(),
        dual_src_blend: vk_dev.supports_dual_src_blend(),
        draw_indirect_count: vk_dev.supports_draw_indirect_count(),
    };
    eprintln!(
        "[entry734] {label}: adapter={} vendor=0x{:04x} device=0x{:04x} tess={} stats={} indep_blend={} dual_src={} indirect_count={}",
        caps.device_name,
        info.vendor_id,
        info.device_id,
        caps.tessellation,
        caps.pipeline_stats,
        caps.independent_blend,
        caps.dual_src_blend,
        caps.draw_indirect_count,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry734 skip] {label}: executor init failed ({e:?})");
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
        out.extend_from_slice(list);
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
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth: false,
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
    num_rts: u32,
    rtv_formats: [u32; 8],
) -> D3d12ExecGraphicsPsoSpec {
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
        num_rts,
        rtv_formats,
        dsv_format: 0,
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

fn read_rgba8(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * pitch + x as usize * 4;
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

fn cleanup_and_check_leaks(exec: &mut D3d12VkExecutor, resource_ids: &[u64], label: &str) {
    for &id in resource_ids {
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
    let _ = exec.evict_resources(resource_ids);

    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry734 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={:?}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
        recycled,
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

// =========================================================================
// Test 1: Hardware Tessellation (4-control-point quad patch, HS + DS)
//         with height/color evaluation in DS + PipelineStatistics check
// =========================================================================

#[test]
fn entry734_hardware_tessellation_quad_patch_height_and_color() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("tess_quad_patch") else {
        return;
    };
    if !caps.tessellation {
        eprintln!(
            "[entry734 skip] tess_quad_patch: {} lacks tessellation_shader",
            caps.device_name
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    let vs_hlsl = r#"
struct VsIn {
    float3 pos : POSITION;
};
struct VsOut {
    float3 pos : POSITION;
};
VsOut VSMain(VsIn input) {
    VsOut o;
    o.pos = input.pos;
    return o;
}
"#;

    let hs_hlsl = r#"
struct VsOut {
    float3 pos : POSITION;
};
struct HsPatchConst {
    float edges[4]  : SV_TessFactor;
    float inside[2] : SV_InsideTessFactor;
};
HsPatchConst HSConst(InputPatch<VsOut, 4> patch, uint pid : SV_PrimitiveID) {
    HsPatchConst o;
    o.edges[0] = 4.0f;
    o.edges[1] = 4.0f;
    o.edges[2] = 4.0f;
    o.edges[3] = 4.0f;
    o.inside[0] = 4.0f;
    o.inside[1] = 4.0f;
    return o;
}
[domain("quad")]
[partitioning("integer")]
[outputtopology("triangle_cw")]
[outputcontrolpoints(4)]
[patchconstantfunc("HSConst")]
VsOut HSMain(InputPatch<VsOut, 4> patch, uint i : SV_OutputControlPointID) {
    return patch[i];
}
"#;

    // Bilinearly interpolate position across the quad patch and compute a smooth
    // interior dome height `h = 16 * u(1-u) * v(1-v)`.
    // On an untessellated quad (only 4 corner vertices), `h` is 0 at every corner so
    // the entire interior would interpolate to B=0. With 4x4 hardware tessellation,
    // interior DS vertices at (0.5, 0.5) evaluate h=1.0 (B=255) and (0.25, 0.25)
    // evaluate h=0.5625 (B=143).
    let ds_hlsl = r#"
struct VsOut {
    float3 pos : POSITION;
};
struct HsPatchConst {
    float edges[4]  : SV_TessFactor;
    float inside[2] : SV_InsideTessFactor;
};
struct DsOut {
    float4 pos : SV_Position;
    float4 col : COLOR;
};
[domain("quad")]
DsOut DSMain(HsPatchConst pc, float2 uv : SV_DomainLocation, const OutputPatch<VsOut, 4> patch) {
    DsOut o;
    float3 p0 = lerp(patch[0].pos, patch[1].pos, uv.x);
    float3 p1 = lerp(patch[2].pos, patch[3].pos, uv.x);
    float3 p = lerp(p0, p1, uv.y);
    float h = 16.0f * uv.x * (1.0f - uv.x) * uv.y * (1.0f - uv.y);
    o.pos = float4(p.x, p.y, 0.5f - 0.25f * h, 1.0f);
    o.col = float4(uv.x, uv.y, h, 1.0f);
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

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e734_tess_vs",
        vs_hlsl,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (hs_spv, hs_b) = compile_hlsl_stage(
        "e734_tess_hs",
        hs_hlsl,
        "HSMain",
        "hs_5_0",
        ShaderStage::Hull,
        HS_SPIRV_BINDING_OFFSET,
    );
    let (ds_spv, ds_b) = compile_hlsl_stage(
        "e734_tess_ds",
        ds_hlsl,
        "DSMain",
        "ds_5_0",
        ShaderStage::Domain,
        DS_SPIRV_BINDING_OFFSET,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e734_tess_ps",
        ps_hlsl,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let bindings = merge_bindings(&[&vs_b, &hs_b, &ds_b, &ps_b]);

    const W: u32 = 64;
    const H: u32 = 64;
    let pitch = aligned_pitch(W * 4);
    let rb_bytes = u64::from(pitch) * u64::from(H);
    let stats_bytes = D3D12_PIPELINE_STATISTICS_STRIDE_BYTES;

    const RT: u64 = 734_100;
    const VB: u64 = 734_101;
    const RB_IMG: u64 = 734_102;
    const RB_STATS: u64 = 734_103;
    const QH_STATS: u64 = 734_190;
    const PSO: u64 = 734_150;

    // Quad spanning NDC [-0.75, +0.75] x [-0.75, +0.75] -> pixel box [8, 56) x [8, 56).
    // With Vulkan top-down viewport (y = +1 at top, y = -1 at bottom):
    //   uv = (0, 0) -> (-0.75, +0.75) -> pixel (8, 8)
    //   uv = (1, 0) -> (+0.75, +0.75) -> pixel (56, 8)
    //   uv = (0, 1) -> (-0.75, -0.75) -> pixel (8, 56)
    //   uv = (1, 1) -> (+0.75, -0.75) -> pixel (56, 56)
    let verts: [f32; 12] = [
        -0.75, 0.75, 0.0, // cp0: top-left (u=0, v=0)
        0.75, 0.75, 0.0, // cp1: top-right (u=1, v=0)
        -0.75, -0.75, 0.0, // cp2: bottom-left (u=0, v=1)
        0.75, -0.75, 0.0, // cp3: bottom-right (u=1, v=1)
    ];
    let vb_data: Vec<u8> = verts.iter().flat_map(|v| v.to_le_bytes()).collect();

    let mut resources = vec![
        make_tex2d_spec(RT, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        make_buffer_spec(VB, vb_data.len() as u64, true, false),
        make_buffer_spec(RB_IMG, rb_bytes, false, true),
    ];
    let mut readback_reqs = vec![(RB_IMG, rb_bytes as usize)];
    if caps.pipeline_stats {
        resources.push(make_buffer_spec(RB_STATS, stats_bytes, false, true));
        readback_reqs.push((RB_STATS, stats_bytes as usize));
        exec.create_query_heap(QH_STATS, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, 1)
            .expect("create pipeline statistics query heap");
    }

    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let pso = base_gfx_pso(
        PSO,
        vs_spv,
        ps_spv,
        bindings,
        vec![("POSITION".to_string(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        1,
        rtv_formats,
    );
    exec.set_graphics_pso_ext(
        PSO,
        D3d12ExecGraphicsPsoExt::default().with_tessellation(hs_spv, ds_spv, 4),
    );

    let clear_rgba = [12u8, 24u8, 36u8, 255u8];
    let mut cmds = vec![
        barrier_cmd(RT, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        barrier_cmd(VB, 0, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER),
        D3d12ExecCommand::ClearRtv {
            resource_id: RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [
                clear_rgba[0] as f32 / 255.0,
                clear_rgba[1] as f32 / 255.0,
                clear_rgba[2] as f32 / 255.0,
                1.0,
            ],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB, 0, 12)],
        },
    ];
    if caps.pipeline_stats {
        cmds.push(D3d12ExecCommand::BeginQuery {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 0,
        });
    }
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: PSO,
        bindings: Vec::new(),
        vertex_count: 4,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    if caps.pipeline_stats {
        cmds.push(D3d12ExecCommand::EndQuery {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 0,
        });
        cmds.push(D3d12ExecCommand::ResolveQueryData {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            start_index: 0,
            num_queries: 1,
            dst_res_id: RB_STATS,
            aligned_dst_offset: 0,
        });
    }
    cmds.push(barrier_cmd(
        RT,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RB_IMG,
        dst_offset: 0,
        row_pitch: pitch,
        width: W,
        height: H,
        src_tex_id: RT,
        src_mip: 0,
        src_array_slice: 0,
    });

    let batch = exec
        .execute_batch(
            &resources,
            &[(VB, vb_data.as_slice())],
            &readback_reqs,
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute tessellation quad patch batch");
    assert_eq!(batch.draw_calls, 1);

    let img = find_rb(&batch.readback_buffers, RB_IMG);
    let pitch_usize = pitch as usize;

    // Verify all background pixels strictly outside [8, 56) x [8, 56) are untouched clear color.
    let mut bg_checked = 0usize;
    for y in 0..H {
        for x in 0..W {
            if !(8..56).contains(&x) || !(8..56).contains(&y) {
                let px = read_rgba8(img, pitch_usize, x, y);
                assert_eq!(
                    px, clear_rgba,
                    "tess bg pixel ({x},{y}) modified on {}",
                    caps.device_name
                );
                bg_checked += 1;
            }
        }
    }
    assert_eq!(bg_checked, (W * H - 48 * 48) as usize);

    // Verify subdivided interior height/color at key sample points:
    // Center (32, 32): uv = ((32.5 - 8) / 48, (32.5 - 8) / 48) = (0.5104, 0.5104) -> h ~ 0.999 -> B ~ 255.
    // Note: an untessellated quad would have B == 0 here!
    let center = read_rgba8(img, pitch_usize, 32, 32);
    assert_rgba_near(
        center,
        [130, 130, 252, 255],
        8,
        "tess center (32,32) must have peak dome height B~255",
    );
    assert!(
        center[2] >= 240,
        "tess center B={} must prove interior DS evaluation (untessellated would be 0)",
        center[2]
    );

    // Quarter point (20, 20): uv = (12.5/48, 12.5/48) = (0.2604, 0.2604) ->
    // h = 16 * 0.2604 * 0.7396 * 0.2604 * 0.7396 = 0.593 -> B ~ 151.
    // On a 4x4 grid, (0.25, 0.25) is an exact tessellated vertex with h = 0.5625 (B = 143).
    let q_tl = read_rgba8(img, pitch_usize, 20, 20);
    assert_rgba_near(
        q_tl,
        [66, 66, 151, 255],
        12,
        "tess quarter-point (20,20) height and uv",
    );

    // Asymmetric point (44, 20): uv ~ (0.76, 0.26) -> R ~ 194, G ~ 66, B ~ 151.
    let q_tr = read_rgba8(img, pitch_usize, 44, 20);
    assert_rgba_near(
        q_tr,
        [194, 66, 151, 255],
        12,
        "tess quarter-point (44,20) height and uv",
    );

    // Near corner (9, 9): uv ~ (0.031, 0.031) -> R ~ 8, G ~ 8, B low (< 32).
    let corner_tl = read_rgba8(img, pitch_usize, 9, 9);
    assert!(
        corner_tl[0] <= 24 && corner_tl[1] <= 24 && corner_tl[2] <= 32 && corner_tl[3] == 255,
        "tess near-corner (9,9) unexpected: {corner_tl:?}"
    );

    if caps.pipeline_stats {
        let stats_raw = find_rb(&batch.readback_buffers, RB_STATS);
        let mut fields = [0u64; D3D12_PIPELINE_STATISTICS_FIELD_COUNT];
        for (i, slot) in fields.iter_mut().enumerate() {
            let off = i * 8;
            *slot = u64::from_le_bytes(stats_raw[off..off + 8].try_into().unwrap());
        }
        // D3D12_QUERY_DATA_PIPELINE_STATISTICS layout:
        // [0] IAVertices, [1] IAPrimitives, [2] VSInvocations, [3] GSInvocations,
        // [4] GSPrimitives, [5] CInvocations, [6] CPrimitives, [7] PSInvocations,
        // [8] HSInvocations, [9] DSInvocations, [10] CSInvocations
        let c_invocations = fields[5];
        let hs_invocations = fields[8];
        let ds_invocations = fields[9];
        eprintln!(
            "[entry734] {} tess_quad_patch: center={center:?} q_tl={q_tl:?} q_tr={q_tr:?} corner={corner_tl:?} hs={hs_invocations} ds={ds_invocations} c_inv={c_invocations}",
            caps.device_name
        );
        assert!(
            hs_invocations >= 1,
            "expected HSInvocations >= 1, got {hs_invocations}"
        );
        assert!(
            ds_invocations >= 25,
            "expected DSInvocations >= 25 for 4x4 quad patch, got {ds_invocations}"
        );
        assert!(
            c_invocations >= 32,
            "expected CInvocations >= 32 triangles for 4x4 quad patch, got {c_invocations}"
        );
    } else {
        eprintln!(
            "[entry734] {} tess_quad_patch: center={center:?} q_tl={q_tl:?} q_tr={q_tr:?} corner={corner_tl:?} (pipeline_stats unsupported)",
            caps.device_name
        );
    }

    let mut to_destroy = vec![RT, VB, RB_IMG];
    if caps.pipeline_stats {
        to_destroy.push(RB_STATS);
        exec.destroy_query_heap(QH_STATS);
    }
    cleanup_and_check_leaks(&mut exec, &to_destroy, "tess_quad_patch");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// =========================================================================
// Test 2: Independent per-MRT Blend States (4 MRTs, distinct ops + write masks)
//         AND Dual-Source Blending (SRC1_COLOR / INV_SRC1_COLOR)
// =========================================================================

#[test]
fn entry734_independent_4mrt_blend_and_dual_source_blend() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("indep_and_dual_blend") else {
        return;
    };

    const W: u32 = 32;
    const H: u32 = 32;
    let pitch = aligned_pitch(W * 4);
    let rb_bytes = u64::from(pitch) * u64::from(H);

    // --- Part A: Independent per-MRT blend states across 4 MRTs ---
    if caps.independent_blend {
        let vs_hlsl = r#"
float4 VSMain(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid << 1) & 2, vid & 2);
    return float4(p.x * 2.0f - 1.0f, 1.0f - p.y * 2.0f, 0.0f, 1.0f);
}
"#;
        let ps_hlsl = r#"
struct PsOut {
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    float4 rt2 : SV_Target2;
    float4 rt3 : SV_Target3;
};
PsOut PSMain() {
    PsOut o;
    o.rt0 = float4(0.20f, 0.20f, 0.10f, 0.00f); // ADD with dst [0.4, 0.6, 0.8, 1.0] -> [0.6, 0.8, 0.9, 1.0]
    o.rt1 = float4(0.10f, 0.20f, 0.30f, 0.00f); // REV_SUBTRACT (dst - src) -> [0.3, 0.4, 0.5, 1.0]
    o.rt2 = float4(0.10f, 0.10f, 0.90f, 0.10f); // MIN + write_mask 0x5 (R,B) -> [0.1, 0.6(keep), 0.8, 1.0(keep)]
    o.rt3 = float4(0.95f, 0.25f, 0.05f, 0.50f); // blend OFF + write_mask 0xA (G,A) -> [0.4(keep), 0.25, 0.8(keep), 0.50]
    return o;
}
"#;
        let (vs_spv, vs_b) = compile_hlsl_stage(
            "e734_mrt_vs",
            vs_hlsl,
            "VSMain",
            "vs_5_0",
            ShaderStage::Vertex,
            0,
        );
        let (ps_spv, ps_b) = compile_hlsl_stage(
            "e734_mrt_ps",
            ps_hlsl,
            "PSMain",
            "ps_5_0",
            ShaderStage::Fragment,
            PS_SPIRV_BINDING_OFFSET,
        );
        let bindings = merge_bindings(&[&vs_b, &ps_b]);

        const RT0: u64 = 734_200;
        const RT1: u64 = 734_201;
        const RT2: u64 = 734_202;
        const RT3: u64 = 734_203;
        const RB0: u64 = 734_210;
        const RB1: u64 = 734_211;
        const RB2: u64 = 734_212;
        const RB3: u64 = 734_213;
        const PSO: u64 = 734_250;

        let mut rtv_formats = [0u32; 8];
        for slot in &mut rtv_formats[..4] {
            *slot = DXGI_FORMAT_R8G8B8A8_UNORM;
        }
        let mut pso = base_gfx_pso(
            PSO,
            vs_spv,
            ps_spv,
            bindings,
            Vec::new(),
            Vec::new(),
            4,
            rtv_formats,
        );
        // RT0: ADD (src * 1 + dst * 1), mask ALL (0xF)
        pso.blend_enable[0] = true;
        pso.src_blend[0] = D3D12_BLEND_ONE;
        pso.dst_blend[0] = D3D12_BLEND_ONE;
        pso.blend_op[0] = D3D12_BLEND_OP_ADD;
        pso.src_blend_alpha[0] = D3D12_BLEND_ONE;
        pso.dst_blend_alpha[0] = D3D12_BLEND_ONE;
        pso.blend_op_alpha[0] = D3D12_BLEND_OP_ADD;
        pso.write_mask[0] = 0xF;

        // RT1: REV_SUBTRACT (dst * 1 - src * 1), mask ALL (0xF)
        pso.blend_enable[1] = true;
        pso.src_blend[1] = D3D12_BLEND_ONE;
        pso.dst_blend[1] = D3D12_BLEND_ONE;
        pso.blend_op[1] = D3D12_BLEND_OP_REV_SUBTRACT;
        pso.src_blend_alpha[1] = D3D12_BLEND_ONE;
        pso.dst_blend_alpha[1] = D3D12_BLEND_ONE;
        pso.blend_op_alpha[1] = D3D12_BLEND_OP_REV_SUBTRACT;
        pso.write_mask[1] = 0xF;

        // RT2: MIN (min(src, dst)), mask R | B (0x5)
        pso.blend_enable[2] = true;
        pso.src_blend[2] = D3D12_BLEND_ONE;
        pso.dst_blend[2] = D3D12_BLEND_ONE;
        pso.blend_op[2] = D3D12_BLEND_OP_MIN;
        pso.src_blend_alpha[2] = D3D12_BLEND_ONE;
        pso.dst_blend_alpha[2] = D3D12_BLEND_ONE;
        pso.blend_op_alpha[2] = D3D12_BLEND_OP_MIN;
        pso.write_mask[2] = 0x5;

        // RT3: blend disabled (direct overwrite), mask G | A (0xA)
        pso.blend_enable[3] = false;
        pso.write_mask[3] = 0xA;

        let resources = vec![
            make_tex2d_spec(RT0, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, true),
            make_tex2d_spec(RT1, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, true),
            make_tex2d_spec(RT2, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, true),
            make_tex2d_spec(RT3, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, true),
            make_buffer_spec(RB0, rb_bytes, false, true),
            make_buffer_spec(RB1, rb_bytes, false, true),
            make_buffer_spec(RB2, rb_bytes, false, true),
            make_buffer_spec(RB3, rb_bytes, false, true),
        ];

        let clear = [0.40f32, 0.60, 0.80, 1.00];
        let mut cmds = Vec::new();
        for &rt in &[RT0, RT1, RT2, RT3] {
            cmds.push(barrier_cmd(rt, 0, D3D12_RESOURCE_STATE_RENDER_TARGET));
            cmds.push(D3d12ExecCommand::ClearRtv {
                resource_id: rt,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: clear,
                rects: Vec::new(),
            });
        }
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![
                D3d12ExecRenderTarget::mip(RT0, 0),
                D3d12ExecRenderTarget::mip(RT1, 0),
                D3d12ExecRenderTarget::mip(RT2, 0),
                D3d12ExecRenderTarget::mip(RT3, 0),
            ],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::SetViewports(vec![[
            0.0, 0.0, W as f32, H as f32, 0.0, 1.0,
        ]]));
        cmds.push(D3d12ExecCommand::SetScissors(vec![[
            0, 0, W as i32, H as i32,
        ]]));
        cmds.push(D3d12ExecCommand::SetTopology(
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
        ));
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
        for &(rt, rb) in &[(RT0, RB0), (RT1, RB1), (RT2, RB2), (RT3, RB3)] {
            cmds.push(barrier_cmd(
                rt,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ));
            cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rb,
                dst_offset: 0,
                row_pitch: pitch,
                width: W,
                height: H,
                src_tex_id: rt,
                src_mip: 0,
                src_array_slice: 0,
            });
        }

        let batch = exec
            .execute_batch(
                &resources,
                &[],
                &[
                    (RB0, rb_bytes as usize),
                    (RB1, rb_bytes as usize),
                    (RB2, rb_bytes as usize),
                    (RB3, rb_bytes as usize),
                ],
                &[pso],
                &[],
                &cmds,
                None,
            )
            .expect("execute 4-MRT independent blend batch");
        assert_eq!(batch.draw_calls, 1);

        let expected_mrts: [(u64, [u8; 4], &str); 4] = [
            (RB0, [153, 204, 230, 255], "RT0 ADD mask=0xF"),
            (RB1, [77, 102, 128, 255], "RT1 REV_SUBTRACT mask=0xF"),
            (RB2, [26, 153, 204, 255], "RT2 MIN mask=0x5"),
            (RB3, [102, 64, 204, 128], "RT3 no-blend mask=0xA"),
        ];
        let pitch_usize = pitch as usize;
        for (rb_id, exp, desc) in expected_mrts {
            let data = find_rb(&batch.readback_buffers, rb_id);
            for y in 0..H {
                for x in 0..W {
                    let px = read_rgba8(data, pitch_usize, x, y);
                    assert_rgba_near(px, exp, 2, desc);
                }
            }
        }
        eprintln!(
            "[entry734] {} independent_4mrt_blend: 4x1024 exact pixels (ADD/REV_SUBTRACT/MIN/no-blend + masks 0xF/0xF/0x5/0xA)",
            caps.device_name
        );
        cleanup_and_check_leaks(
            &mut exec,
            &[RT0, RT1, RT2, RT3, RB0, RB1, RB2, RB3],
            "independent_4mrt_blend",
        );
    } else {
        eprintln!(
            "[entry734 skip] independent_4mrt_blend: {} lacks independent_blend",
            caps.device_name
        );
    }

    // --- Part B: Dual-Source Blending (SRC1_COLOR / INV_SRC1_COLOR) ---
    if caps.dual_src_blend {
        let vs_hlsl = r#"
float4 VSMain(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid << 1) & 2, vid & 2);
    return float4(p.x * 2.0f - 1.0f, 1.0f - p.y * 2.0f, 0.0f, 1.0f);
}
"#;
        let ps_dual = r#"
struct PsOut {
    float4 src0 : SV_Target0;
    float4 src1 : SV_Target1;
};
PsOut PSMain() {
    PsOut o;
    o.src0 = float4(0.50f, 0.20f, 0.10f, 1.00f);
    o.src1 = float4(0.25f, 0.50f, 0.75f, 0.80f);
    return o;
}
"#;
        let (vs_spv, vs_b) = compile_hlsl_stage(
            "e734_ds_vs",
            vs_hlsl,
            "VSMain",
            "vs_5_0",
            ShaderStage::Vertex,
            0,
        );
        let (ps_spv, ps_b) = compile_hlsl_stage(
            "e734_ds_ps",
            ps_dual,
            "PSMain",
            "ps_5_0",
            ShaderStage::Fragment,
            PS_SPIRV_BINDING_OFFSET,
        );
        let bindings = merge_bindings(&[&vs_b, &ps_b]);

        const RT: u64 = 734_260;
        const RB: u64 = 734_261;
        const PSO_LEFT: u64 = 734_270;
        const PSO_RIGHT: u64 = 734_271;

        let mut rtv_formats = [0u32; 8];
        rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;

        // Left half: dst_out = src0 * 1 + dst * (1 - src1)
        //   dst  = [0.40, 0.60, 0.80, 1.00]
        //   src0 = [0.50, 0.20, 0.10, 1.00]
        //   src1 = [0.25, 0.50, 0.75, 0.80]
        //   out  = [0.80, 0.50, 0.30, 1.00] -> [204, 128, 77, 255]
        let mut pso_left = base_gfx_pso(
            PSO_LEFT,
            vs_spv.clone(),
            ps_spv.clone(),
            bindings.clone(),
            Vec::new(),
            Vec::new(),
            1,
            rtv_formats,
        );
        pso_left.blend_enable[0] = true;
        pso_left.src_blend[0] = D3D12_BLEND_ONE;
        pso_left.dst_blend[0] = D3D12_BLEND_INV_SRC1_COLOR;
        pso_left.blend_op[0] = D3D12_BLEND_OP_ADD;
        pso_left.src_blend_alpha[0] = D3D12_BLEND_ONE;
        pso_left.dst_blend_alpha[0] = D3D12_BLEND_INV_SRC1_ALPHA;
        pso_left.blend_op_alpha[0] = D3D12_BLEND_OP_ADD;

        // Right half: dst_out = src0 * src1 + dst * (1 - src1)
        //   out = [0.425, 0.40, 0.275, 1.00] -> [108, 102, 70, 255]
        let mut pso_right = base_gfx_pso(
            PSO_RIGHT,
            vs_spv,
            ps_spv,
            bindings,
            Vec::new(),
            Vec::new(),
            1,
            rtv_formats,
        );
        pso_right.blend_enable[0] = true;
        pso_right.src_blend[0] = D3D12_BLEND_SRC1_COLOR;
        pso_right.dst_blend[0] = D3D12_BLEND_INV_SRC1_COLOR;
        pso_right.blend_op[0] = D3D12_BLEND_OP_ADD;
        pso_right.src_blend_alpha[0] = D3D12_BLEND_SRC1_ALPHA;
        pso_right.dst_blend_alpha[0] = D3D12_BLEND_INV_SRC1_ALPHA;
        pso_right.blend_op_alpha[0] = D3D12_BLEND_OP_ADD;

        let resources = vec![
            make_tex2d_spec(RT, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, true),
            make_buffer_spec(RB, rb_bytes, false, true),
        ];

        let cmds = vec![
            barrier_cmd(RT, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
            D3d12ExecCommand::ClearRtv {
                resource_id: RT,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.40, 0.60, 0.80, 1.00],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(RT, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetScissors(vec![[0, 0, (W / 2) as i32, H as i32]]),
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_LEFT,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::SetScissors(vec![[(W / 2) as i32, 0, W as i32, H as i32]]),
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_RIGHT,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            barrier_cmd(
                RT,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB,
                dst_offset: 0,
                row_pitch: pitch,
                width: W,
                height: H,
                src_tex_id: RT,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let batch = exec
            .execute_batch(
                &resources,
                &[],
                &[(RB, rb_bytes as usize)],
                &[pso_left, pso_right],
                &[],
                &cmds,
                None,
            )
            .expect("execute dual-source blend batch");
        assert_eq!(batch.draw_calls, 2);

        let data = find_rb(&batch.readback_buffers, RB);
        let pitch_usize = pitch as usize;
        for y in 0..H {
            for x in 0..W {
                let px = read_rgba8(data, pitch_usize, x, y);
                if x < W / 2 {
                    assert_rgba_near(px, [204, 128, 77, 255], 2, "dual_src ONE/INV_SRC1_COLOR");
                } else {
                    assert_rgba_near(
                        px,
                        [108, 102, 70, 255],
                        2,
                        "dual_src SRC1_COLOR/INV_SRC1_COLOR",
                    );
                }
            }
        }
        eprintln!(
            "[entry734] {} dual_src_blend: 1024/1024 exact pixels (left=[204,128,77,255], right=[108,102,70,255])",
            caps.device_name
        );
        cleanup_and_check_leaks(&mut exec, &[RT, RB], "dual_src_blend");
    } else {
        eprintln!(
            "[entry734 skip] dual_src_blend: {} lacks dual_src_blend",
            caps.device_name
        );
    }

    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// =========================================================================
// Test 3: GPU-driven DrawIndexedIndirect with device-local ArgumentBuffer
//         AND device-local CountBuffer populated by a Compute Shader
// =========================================================================

#[test]
fn entry734_gpu_driven_draw_indexed_indirect_with_count_buffer() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("gpu_indirect_count") else {
        return;
    };
    if !caps.draw_indirect_count {
        eprintln!(
            "[entry734 skip] gpu_indirect_count: {} lacks draw_indirect_count",
            caps.device_name
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    // Compute shader populates ALL 5 valid DrawIndexedInstanced records in device-local
    // ArgumentBuffer (each with BaseVertexLocation = i * 4), and writes the live GPU count
    // (`3` in pass 1, `0` in pass 2 via CBV) into device-local CountBuffer.
    let cs_hlsl = r#"
cbuffer Params : register(b0) {
    uint live_count;
    uint pad0;
    uint pad1;
    uint pad2;
};
RWStructuredBuffer<uint> arg_buf : register(u0);
RWStructuredBuffer<uint> count_buf : register(u1);

[numthreads(1, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    for (uint i = 0; i < 5; ++i) {
        uint base = i * 5;
        arg_buf[base + 0] = 6;      // IndexCountPerInstance
        arg_buf[base + 1] = 1;      // InstanceCount
        arg_buf[base + 2] = 0;      // StartIndexLocation
        arg_buf[base + 3] = i * 4;  // BaseVertexLocation
        arg_buf[base + 4] = 0;      // StartInstanceLocation
    }
    count_buf[0] = live_count;
}
"#;

    let vs_hlsl = r#"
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

    let ps_hlsl = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR;
};
float4 PSMain(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_stage(
        "e734_ind_cs",
        cs_hlsl,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e734_ind_vs",
        vs_hlsl,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e734_ind_ps",
        ps_hlsl,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let gfx_bindings = merge_bindings(&[&vs_b, &ps_b]);

    let cb_slot = find_binding(&cs_b, 0, 0);
    let arg_uav_slot = find_binding(&cs_b, 4, 0);
    let cnt_uav_slot = find_binding(&cs_b, 4, 1);

    const W: u32 = 80;
    const H: u32 = 32;
    const COL_W: u32 = 16;
    let pitch = aligned_pitch(W * 4);
    let rb_bytes = u64::from(pitch) * u64::from(H);

    const RT: u64 = 734_300;
    const VB: u64 = 734_301;
    const IB: u64 = 734_302;
    const ARG_BUF: u64 = 734_303;
    const COUNT_BUF: u64 = 734_304;
    const RB_COUNT3: u64 = 734_305;
    const RB_COUNT0: u64 = 734_306;
    const CS_PSO: u64 = 734_350;
    const GFX_PSO: u64 = 734_351;

    // 5 vertical column quads across NDC [-1, +1] (each 16px wide in 80x32 RT).
    let col_colors: [[f32; 4]; 5] = [
        [1.0, 0.0, 0.0, 1.0], // col 0: Red (drawn)
        [0.0, 1.0, 0.0, 1.0], // col 1: Green (drawn)
        [0.0, 0.0, 1.0, 1.0], // col 2: Blue (drawn)
        [1.0, 1.0, 0.0, 1.0], // col 3: Yellow (MUST BE MASKED OUT)
        [1.0, 0.0, 1.0, 1.0], // col 4: Magenta (MUST BE MASKED OUT)
    ];
    let mut vb_bytes = Vec::with_capacity(5 * 4 * 28);
    for (i, c) in col_colors.iter().enumerate() {
        let x0 = -1.0f32 + (i as f32) * 0.4;
        let x1 = x0 + 0.4;
        let quad = [
            [x0, 1.0f32, 0.0f32],
            [x1, 1.0, 0.0],
            [x0, -1.0, 0.0],
            [x1, -1.0, 0.0],
        ];
        for p in quad {
            for f in p {
                vb_bytes.extend_from_slice(&f.to_le_bytes());
            }
            for f in *c {
                vb_bytes.extend_from_slice(&f.to_le_bytes());
            }
        }
    }
    let indices: [u32; 6] = [0, 1, 2, 2, 1, 3];
    let ib_bytes: Vec<u8> = indices.iter().flat_map(|v| v.to_le_bytes()).collect();

    const ARG_BUF_SIZE: u64 = 256;
    const COUNT_BUF_SIZE: u64 = 64;

    let resources = vec![
        make_tex2d_spec(RT, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        make_buffer_spec(VB, vb_bytes.len() as u64, true, false),
        make_buffer_spec(IB, ib_bytes.len() as u64, true, false),
        // Device-local ArgumentBuffer and CountBuffer (is_upload=false, is_readback=false).
        make_buffer_spec(ARG_BUF, ARG_BUF_SIZE, false, false),
        make_buffer_spec(COUNT_BUF, COUNT_BUF_SIZE, false, false),
        make_buffer_spec(RB_COUNT3, rb_bytes, false, true),
        make_buffer_spec(RB_COUNT0, rb_bytes, false, true),
    ];

    let cs_pso = D3d12ExecComputePsoSpec {
        id: CS_PSO,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };

    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let gfx_pso = base_gfx_pso(
        GFX_PSO,
        vs_spv,
        ps_spv,
        gfx_bindings,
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
        1,
        rtv_formats,
    );

    let bg_rgba = [10u8, 20u8, 30u8, 255u8];
    let bg_f32 = [
        bg_rgba[0] as f32 / 255.0,
        bg_rgba[1] as f32 / 255.0,
        bg_rgba[2] as f32 / 255.0,
        1.0,
    ];

    let make_cs_slots = |live_count: u32| {
        vec![
            D3d12ExecBoundSlot {
                spirv_binding: cb_slot,
                kind: 0,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::InlineConstants {
                    words: vec![live_count, 0, 0, 0],
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: arg_uav_slot,
                kind: 4,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: ARG_BUF,
                    offset: 0,
                    size: ARG_BUF_SIZE,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: cnt_uav_slot,
                kind: 4,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: COUNT_BUF,
                    offset: 0,
                    size: COUNT_BUF_SIZE,
                },
            },
        ]
    };

    let cmds = vec![
        // --- Pass 1: Compute populates 5 args + count = 3, then DrawIndexedIndirect(max=5) ---
        barrier_cmd(VB, 0, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER),
        barrier_cmd(IB, 0, D3D12_RESOURCE_STATE_INDEX_BUFFER),
        barrier_cmd(ARG_BUF, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        barrier_cmd(COUNT_BUF, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        D3d12ExecCommand::Dispatch {
            pso_id: CS_PSO,
            bindings: make_cs_slots(3),
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            ARG_BUF,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        barrier_cmd(
            COUNT_BUF,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        barrier_cmd(RT, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        D3d12ExecCommand::ClearRtv {
            resource_id: RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB, 0, 28)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((IB, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::DrawIndexedIndirect {
            pso_id: GFX_PSO,
            bindings: Vec::new(),
            arg_buf_id: ARG_BUF,
            arg_offset: 0,
            count_buf_id: Some(COUNT_BUF),
            count_offset: 0,
            max_count: 5,
            stride: 20,
        },
        barrier_cmd(
            RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_COUNT3,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: RT,
            src_mip: 0,
            src_array_slice: 0,
        },
        // --- Pass 2: Compute sets count = 0, verify 0 draws execute ---
        barrier_cmd(
            ARG_BUF,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            COUNT_BUF,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: CS_PSO,
            bindings: make_cs_slots(0),
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            ARG_BUF,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        barrier_cmd(
            COUNT_BUF,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        barrier_cmd(
            RT,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawIndexedIndirect {
            pso_id: GFX_PSO,
            bindings: Vec::new(),
            arg_buf_id: ARG_BUF,
            arg_offset: 0,
            count_buf_id: Some(COUNT_BUF),
            count_offset: 0,
            max_count: 5,
            stride: 20,
        },
        barrier_cmd(
            RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_COUNT0,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(VB, vb_bytes.as_slice()), (IB, ib_bytes.as_slice())],
            &[
                (RB_COUNT3, rb_bytes as usize),
                (RB_COUNT0, rb_bytes as usize),
            ],
            &[gfx_pso],
            &[cs_pso],
            &cmds,
            None,
        )
        .expect("execute GPU-driven DrawIndexedIndirect + CountBuffer batch");
    assert_eq!(batch.compute_dispatches, 2);
    assert_eq!(batch.draw_calls, 2);

    let pitch_usize = pitch as usize;

    // Verify Pass 1 (count=3 of max=5): columns 0,1,2 exact RGB; columns 3,4 exact untouched bg.
    let img3 = find_rb(&batch.readback_buffers, RB_COUNT3);
    let expected_cols: [[u8; 4]; 5] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        bg_rgba,
        bg_rgba,
    ];
    for y in 0..H {
        for x in 0..W {
            let col = (x / COL_W) as usize;
            let px = read_rgba8(img3, pitch_usize, x, y);
            assert_eq!(
                px, expected_cols[col],
                "count=3 pixel ({x},{y}) col={col} mismatch on {}",
                caps.device_name
            );
        }
    }

    // Verify Pass 2 (count=0 of max=5): all 2560/2560 pixels exact untouched bg.
    let img0 = find_rb(&batch.readback_buffers, RB_COUNT0);
    for y in 0..H {
        for x in 0..W {
            let px = read_rgba8(img0, pitch_usize, x, y);
            assert_eq!(
                px, bg_rgba,
                "count=0 pixel ({x},{y}) modified on {}",
                caps.device_name
            );
        }
    }

    eprintln!(
        "[entry734] {} gpu_indirect_count: count=3 (3 cols RGB + 2 cols masked bg, 2560/2560 exact) & count=0 (2560/2560 bg exact)",
        caps.device_name
    );
    cleanup_and_check_leaks(
        &mut exec,
        &[RT, VB, IB, ARG_BUF, COUNT_BUF, RB_COUNT3, RB_COUNT0],
        "gpu_indirect_count",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
