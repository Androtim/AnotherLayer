//! Entry #616: Live dual-adapter GPU hardware-feature E2E verification (RTX 4060 Ti + WSL Lavapipe):
//! 1. Geometry Shader (`gs_5_0`) point-to-quad expansion + `PipelineStatistics` query:
//!    feeds 2 input points (`POINTLIST`), expands each into a distinct colored 2-triangle quad
//!    (`TriangleStream`, 4 vertices each), verifies exact RGBA readback pixels for both quads and
//!    background, and asserts `gs_invocations >= 2`, `gs_primitives >= 4`, with 0 teardown leaks.
//! 2. 6-face `TextureCube` (`ArraySize = 6`, 2 mip levels) render-to-face + `SampleLevel`:
//!    renders 6 unique solid colors into faces `0..6` (`+X`, `-X`, `+Y`, `-Y`, `+Z`, `-Z`) at
//!    mip 0 (and half-intensity colors at mip 1), transitions to `PIXEL_SHADER_RESOURCE`, samples
//!    all 6 faces via `TextureCube::SampleLevel` with cardinal direction vectors, verifies exact
//!    RGB values for all 6 faces, with 0 teardown leaks.
//! 3. Depth shadow map + `SamplerComparisonState` (`SampleCmpLevelZero` PCF) + `MaxAnisotropy = 16`
//!    anisotropic sampler: renders a left-half depth occluder (`z = 0.25`) into a `D32_FLOAT`
//!    shadow map cleared to `1.0`, transitions to `PIXEL_SHADER_RESOURCE` (`R32_FLOAT` SRV),
//!    samples with `SampleCmpLevelZero` at `compare_z = 0.5`, verifies occluded left half outputs
//!    `0` (shadowed) and unoccluded right half outputs `255` (lit), and verifies `MaxAnisotropy = 16`
//!    sampler binding executes cleanly with 0 teardown leaks.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement,
    D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    D3D12_PIPELINE_STATISTICS_FIELD_COUNT, D3D12_PIPELINE_STATISTICS_STRIDE_BYTES,
    D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
    GS_SPIRV_BINDING_OFFSET, PS_SPIRV_BINDING_OFFSET,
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
const DXGI_FORMAT_R32_FLOAT: u32 = 41;

const D3D_PRIMITIVE_TOPOLOGY_POINTLIST: u32 = 1;
const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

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

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_FILTER_ANISOTROPIC: u32 = 0x55;
const D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR: u32 = 0x95;

const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURECUBE: u32 = 9;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;

const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry616")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry616_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct AdapterCaps {
    device_name: String,
    geometry_shader: bool,
    pipeline_stats: bool,
    sampler_anisotropy: bool,
    max_sampler_anisotropy: f32,
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry616 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        geometry_shader: vk_dev.supports_geometry_shader(),
        pipeline_stats: vk_dev.supports_pipeline_statistics_query(),
        sampler_anisotropy: vk_dev.supports_sampler_anisotropy(),
        max_sampler_anisotropy: vk_dev.max_sampler_anisotropy(),
    };
    eprintln!(
        "[entry616] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} discrete={} gs={} pipeline_stats={} aniso={} (max={:.1})",
        info.device_name,
        info.vendor_id,
        info.device_id,
        info.is_discrete,
        caps.geometry_shader,
        caps.pipeline_stats,
        caps.sampler_anisotropy,
        caps.max_sampler_anisotropy,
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
        .find(|b| b.kind == kind && b.register == reg)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={reg} in {bindings:?}"))
        .spirv_binding
}

fn aligned_pitch(row_bytes: u32) -> u32 {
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
fn make_tex_spec(
    id: u64,
    dimension: u32,
    width: u32,
    height: u32,
    depth_or_array_size: u32,
    mip_levels: u32,
    dxgi_format: u32,
    is_depth: bool,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension,
            width,
            height,
            depth_or_array_size,
            mip_levels,
            sample_count: 1,
            dxgi_format,
            is_depth,
            is_rtv,
        },
        placed_heap: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn default_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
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
        vs_inputs,
        input_elements,
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: dsv_format != 0,
        depth_write: dsv_format != 0,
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

fn tex_srv_slot(
    stages: u32,
    spirv_binding: u32,
    res_id: u64,
    format: u32,
    view_dimension: u32,
    mip_levels: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 1,
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id: res_id,
            most_detailed_mip: 0,
            mip_levels,
            dxgi_format: format,
            view_dimension,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size: if view_dimension == D3D12_SRV_DIMENSION_TEXTURECUBE {
                6
            } else {
                1
            },
        },
    }
}

fn sampler_slot(
    stages: u32,
    spirv_binding: u32,
    filter: u32,
    address: u32,
    max_anisotropy: u32,
    comparison_func: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 3,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter,
            address_u: address,
            address_v: address,
            address_w: address,
            mip_lod_bias: 0.0,
            max_anisotropy,
            comparison_func,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 1000.0,
        },
    }
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, bytes)| bytes.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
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
        "{label}: recycled slab leak"
    );
    assert_eq!(
        exec.tracked_allocated_bytes(),
        0,
        "{label}: tracked byte leak"
    );
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry616 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires
    );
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

fn read_px(img: &[u8], rp: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * rp + x as usize * 4;
    [img[off], img[off + 1], img[off + 2], img[off + 3]]
}

fn assert_px_near(actual: [u8; 4], expected: [u8; 4], tol: u8, ctx: &str) {
    for c in 0..4 {
        let diff = actual[c].abs_diff(expected[c]);
        assert!(
            diff <= tol,
            "{ctx}: channel {c} mismatch: actual={actual:?} expected={expected:?} (tol={tol})"
        );
    }
}

// ============================================================================
// Test 1: Geometry Shader (gs_5_0) Point-to-Quad Expansion + PipelineStatistics
// ============================================================================

#[test]
fn entry616_gs_point_to_quad_expansion_and_pipeline_stats_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("gs_pipeline_stats") else {
        return;
    };

    if !caps.geometry_shader {
        eprintln!(
            "[entry616 skip] gs_pipeline_stats: adapter `{}` lacks geometryShader",
            caps.device_name
        );
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }
    if !caps.pipeline_stats {
        eprintln!(
            "[entry616 skip] gs_pipeline_stats: adapter `{}` lacks pipelineStatisticsQuery",
            caps.device_name
        );
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    let vs_hlsl = r#"
struct VsIn {
    float4 pos : POSITION;
    float4 col : COLOR0;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VsOut VSMain(VsIn input) {
    VsOut o;
    o.pos = input.pos;
    o.col = input.col;
    return o;
}
"#;

    let gs_hlsl = r#"
struct GsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
struct GsOut {
    float4 pos : SV_Position;
    nointerpolation float4 col : COLOR0;
};

[maxvertexcount(4)]
void GSMain(point GsIn inp[1], inout TriangleStream<GsOut> outStream) {
    float2 center = inp[0].pos.xy;
    float half_s = inp[0].pos.z;
    GsOut v;
    v.col = inp[0].col;

    v.pos = float4(center.x - half_s, center.y - half_s, 0.0, 1.0);
    outStream.Append(v);

    v.pos = float4(center.x + half_s, center.y - half_s, 0.0, 1.0);
    outStream.Append(v);

    v.pos = float4(center.x - half_s, center.y + half_s, 0.0, 1.0);
    outStream.Append(v);

    v.pos = float4(center.x + half_s, center.y + half_s, 0.0, 1.0);
    outStream.Append(v);

    outStream.RestartStrip();
}
"#;

    let ps_hlsl = r#"
struct PsIn {
    float4 pos : SV_Position;
    nointerpolation float4 col : COLOR0;
};
float4 PSMain(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

    let (vs_spv, vs_b) = compile_hlsl_opt("e616_gs_vs.hlsl", vs_hlsl, "VSMain", "vs_5_0", 0);
    let (gs_spv, gs_b) = compile_hlsl_opt(
        "e616_gs_gs.hlsl",
        gs_hlsl,
        "GSMain",
        "gs_5_0",
        GS_SPIRV_BINDING_OFFSET,
    );
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "e616_gs_ps.hlsl",
        ps_hlsl,
        "PSMain",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let gfx_b = merge_bindings(&[&vs_b, &gs_b, &ps_b]);

    let col_left: [u8; 4] = [240, 40, 60, 255];
    let col_right: [u8; 4] = [40, 220, 80, 255];
    let bg: [u8; 4] = [16, 24, 32, 255];

    // 2 points -> 2 non-overlapping quads in 64x64 RT.
    // Left point at NDC (-0.5, 0.0), half=0.25 -> x=[8..24], y=[24..40]
    // Right point at NDC (+0.5, 0.0), half=0.25 -> x=[40..56], y=[24..40]
    let points: [[f32; 8]; 2] = [
        [
            -0.5,
            0.0,
            0.25,
            0.0,
            f32::from(col_left[0]) / 255.0,
            f32::from(col_left[1]) / 255.0,
            f32::from(col_left[2]) / 255.0,
            1.0,
        ],
        [
            0.5,
            0.0,
            0.25,
            0.0,
            f32::from(col_right[0]) / 255.0,
            f32::from(col_right[1]) / 255.0,
            f32::from(col_right[2]) / 255.0,
            1.0,
        ],
    ];
    let vb_bytes: Vec<u8> = points
        .iter()
        .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
        .collect();

    const W: u32 = 64;
    const H: u32 = 64;
    let row_pitch = aligned_pitch(W * 4);
    let rb_img_bytes = u64::from(row_pitch) * u64::from(H);
    let stats_bytes = D3D12_PIPELINE_STATISTICS_STRIDE_BYTES;

    const VB_ID: u64 = 616_100;
    const RT_ID: u64 = 616_101;
    const RB_IMG_ID: u64 = 616_102;
    const RB_STATS_ID: u64 = 616_103;
    const QH_STATS_ID: u64 = 616_104;
    const PSO_ID: u64 = 616_100;

    let resources = vec![
        make_buffer_spec(VB_ID, vb_bytes.len() as u64, true, false),
        make_tex2d_spec(RT_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RB_IMG_ID, rb_img_bytes, false, true),
        make_buffer_spec(RB_STATS_ID, stats_bytes, false, true),
    ];

    let mut pso = default_gfx_pso(
        PSO_ID,
        vs_spv,
        Some(ps_spv),
        gfx_b,
        vec![("POSITION".to_owned(), 0, 0), ("COLOR".to_owned(), 0, 1)],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_owned(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "COLOR".to_owned(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 16,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    pso.gs_spirv = Some(gs_spv);

    exec.create_query_heap(QH_STATS_ID, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, 1)
        .expect("create pipeline statistics query heap");

    let cmds = vec![
        D3d12ExecCommand::ResourceBarrier {
            resource_id: VB_ID,
            before: 0,
            after: D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [
                f32::from(bg[0]) / 255.0,
                f32::from(bg[1]) / 255.0,
                f32::from(bg[2]) / 255.0,
                1.0,
            ],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_ID, 0, 32)],
        },
        D3d12ExecCommand::BeginQuery {
            query_heap_id: QH_STATS_ID,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_ID,
            bindings: Vec::new(),
            vertex_count: 2,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: QH_STATS_ID,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 0,
        },
        D3d12ExecCommand::ResolveQueryData {
            query_heap_id: QH_STATS_ID,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            start_index: 0,
            num_queries: 1,
            dst_res_id: RB_STATS_ID,
            aligned_dst_offset: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_IMG_ID,
            dst_offset: 0,
            row_pitch,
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
            &[(VB_ID, vb_bytes.as_slice())],
            &[
                (RB_IMG_ID, rb_img_bytes as usize),
                (RB_STATS_ID, stats_bytes as usize),
            ],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("entry616 GS + PipelineStatistics batch");
    assert_eq!(batch.draw_calls, 1);

    let img = find_rb(&batch.readback_buffers, RB_IMG_ID);
    let rp = row_pitch as usize;

    // Verify centers of both expanded quads and untouched background center.
    let px_left = read_px(img, rp, 16, 32);
    let px_right = read_px(img, rp, 48, 32);
    let px_bg = read_px(img, rp, 32, 32);
    assert_px_near(px_left, col_left, 1, "GS left quad center");
    assert_px_near(px_right, col_right, 1, "GS right quad center");
    assert_px_near(px_bg, bg, 1, "GS background center");

    // Verify PipelineStatistics counters.
    let sb = find_rb(&batch.readback_buffers, RB_STATS_ID);
    assert_eq!(sb.len(), stats_bytes as usize);
    let mut stats = [0u64; D3D12_PIPELINE_STATISTICS_FIELD_COUNT];
    for (i, slot) in stats.iter_mut().enumerate() {
        let base = i * 8;
        *slot = u64::from_le_bytes(sb[base..base + 8].try_into().unwrap());
    }
    let ia_vertices = stats[0];
    let ia_primitives = stats[1];
    let vs_invocations = stats[2];
    let gs_invocations = stats[3];
    let gs_primitives = stats[4];
    let ps_invocations = stats[7];

    eprintln!(
        "[entry616 PASS] gs_pipeline_stats on `{}`: IAV={ia_vertices} IAP={ia_primitives} VS={vs_invocations} GSI={gs_invocations} GSP={gs_primitives} PS={ps_invocations}",
        caps.device_name
    );

    assert_eq!(ia_vertices, 2, "IAVertices must be 2 for 2 input points");
    assert_eq!(
        ia_primitives, 2,
        "IAPrimitives must be 2 for 2 input points"
    );
    assert_eq!(vs_invocations, 2, "VSInvocations must be 2");
    assert!(
        gs_invocations >= 2,
        "GSInvocations must be >= 2, got {gs_invocations}"
    );
    assert!(
        gs_primitives >= 4,
        "GSPrimitives must be >= 4 (2 triangles per quad x 2 points), got {gs_primitives}"
    );
    assert!(
        ps_invocations > 0,
        "PSInvocations must be > 0, got {ps_invocations}"
    );

    exec.destroy_query_heap(QH_STATS_ID);
    cleanup_and_check_leaks(
        &mut exec,
        &[VB_ID, RT_ID, RB_IMG_ID, RB_STATS_ID],
        "gs_pipeline_stats",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: 6-Face TextureCube (2 mips) Render-to-Face + SampleLevel Readback
// ============================================================================

#[test]
fn entry616_cubemap_6face_render_and_sample_level_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("cubemap_6face") else {
        return;
    };

    let solid_vs = r#"
struct VsIn {
    float3 pos : POSITION;
    float4 col : COLOR0;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VsOut VSMain(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos, 1.0);
    o.col = input.col;
    return o;
}
"#;

    let solid_ps = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 PSMain(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

    let sample_vs = r#"
struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VsOut VSMain(uint vid : SV_VertexID) {
    VsOut o;
    float2 pos = (vid == 0) ? float2(-1.0, -1.0)
               : (vid == 1) ? float2(-1.0,  3.0)
                            : float2( 3.0, -1.0);
    o.pos = float4(pos, 0.0, 1.0);
    o.uv = pos * 0.5 + 0.5;
    return o;
}
"#;

    let sample_ps = r#"
TextureCube<float4> cubeTex : register(t0);
SamplerState samp0 : register(s0);
struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 PSMain(PsIn input) : SV_Target0 {
    int face = int(floor(input.pos.x));
    int mip  = int(floor(input.pos.y));
    float3 dir = float3(1.0, 0.0, 0.0);
    if (face == 0)      dir = float3( 1.0,  0.0,  0.0); // +X
    else if (face == 1) dir = float3(-1.0,  0.0,  0.0); // -X
    else if (face == 2) dir = float3( 0.0,  1.0,  0.0); // +Y
    else if (face == 3) dir = float3( 0.0, -1.0,  0.0); // -Y
    else if (face == 4) dir = float3( 0.0,  0.0,  1.0); // +Z
    else                dir = float3( 0.0,  0.0, -1.0); // -Z
    float lod = (mip == 0) ? 0.0 : 1.0;
    return cubeTex.SampleLevel(samp0, dir, lod);
}
"#;

    let (solid_vs_spv, solid_vs_b) =
        compile_hlsl_opt("e616_cube_solid_vs.hlsl", solid_vs, "VSMain", "vs_5_0", 0);
    let (solid_ps_spv, solid_ps_b) = compile_hlsl_opt(
        "e616_cube_solid_ps.hlsl",
        solid_ps,
        "PSMain",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (sample_vs_spv, sample_vs_b) =
        compile_hlsl_opt("e616_cube_sample_vs.hlsl", sample_vs, "VSMain", "vs_5_0", 0);
    let (sample_ps_spv, sample_ps_b) = compile_hlsl_opt(
        "e616_cube_sample_ps.hlsl",
        sample_ps,
        "PSMain",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let cube_t0 = find_binding(&sample_ps_b, 1, 0);
    let cube_s0 = find_binding(&sample_ps_b, 3, 0);

    let mip0_colors: [[u8; 4]; 6] = [
        [240, 32, 32, 255],  // +X
        [32, 240, 32, 255],  // -X
        [32, 32, 240, 255],  // +Y
        [240, 240, 32, 255], // -Y
        [32, 240, 240, 255], // +Z
        [240, 32, 240, 255], // -Z
    ];
    let mip1_colors: [[u8; 4]; 6] = [
        [120, 16, 16, 255],  // +X mip1
        [16, 120, 16, 255],  // -X mip1
        [16, 16, 120, 255],  // +Y mip1
        [120, 120, 16, 255], // -Y mip1
        [16, 120, 120, 255], // +Z mip1
        [120, 16, 120, 255], // -Z mip1
    ];

    // 6 fullscreen triangles (3 vertices each) x 2 mips = 36 vertices, stride 28 bytes (pos3 + col4).
    let fs_pos: [[f32; 3]; 3] = [[-1.0, -1.0, 0.0], [-1.0, 3.0, 0.0], [3.0, -1.0, 0.0]];
    let mut vb_bytes = Vec::with_capacity(6 * 2 * 3 * 28);
    for colors in [&mip0_colors, &mip1_colors] {
        for c in colors {
            let cf = [
                f32::from(c[0]) / 255.0,
                f32::from(c[1]) / 255.0,
                f32::from(c[2]) / 255.0,
                1.0f32,
            ];
            for p in &fs_pos {
                for f in p.iter().chain(cf.iter()) {
                    vb_bytes.extend_from_slice(&f.to_le_bytes());
                }
            }
        }
    }

    const CUBE_SZ: u32 = 16;
    const OUT_W: u32 = 6;
    const OUT_H: u32 = 2;
    let out_pitch = aligned_pitch(OUT_W * 4);
    let out_rb_bytes = u64::from(out_pitch) * u64::from(OUT_H);

    const VB_ID: u64 = 616_200;
    const CUBE_ID: u64 = 616_201;
    const OUT_RT_ID: u64 = 616_202;
    const RB_ID: u64 = 616_203;
    const PSO_SOLID: u64 = 616_200;
    const PSO_SAMPLE: u64 = 616_201;

    let resources = vec![
        make_buffer_spec(VB_ID, vb_bytes.len() as u64, true, false),
        make_tex_spec(
            CUBE_ID,
            3,
            CUBE_SZ,
            CUBE_SZ,
            6,
            2,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            OUT_RT_ID,
            OUT_W,
            OUT_H,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RB_ID, out_rb_bytes, false, true),
    ];

    let pso_solid = default_gfx_pso(
        PSO_SOLID,
        solid_vs_spv,
        Some(solid_ps_spv),
        merge_bindings(&[&solid_vs_b, &solid_ps_b]),
        vec![("POSITION".to_owned(), 0, 0), ("COLOR".to_owned(), 0, 1)],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_owned(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "COLOR".to_owned(),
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

    let pso_sample = default_gfx_pso(
        PSO_SAMPLE,
        sample_vs_spv,
        Some(sample_ps_spv),
        merge_bindings(&[&sample_vs_b, &sample_ps_b]),
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );

    let mut cmds = vec![
        D3d12ExecCommand::ResourceBarrier {
            resource_id: VB_ID,
            before: 0,
            after: D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        },
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_ID, 0, 28)],
        },
    ];

    // Render all 6 faces at mip 0 (16x16) and mip 1 (8x8).
    for mip in 0u32..2 {
        let sz = (CUBE_SZ >> mip) as f32;
        cmds.push(D3d12ExecCommand::SetViewports(vec![[
            0.0, 0.0, sz, sz, 0.0, 1.0,
        ]]));
        cmds.push(D3d12ExecCommand::SetScissors(vec![[
            0, 0, sz as i32, sz as i32,
        ]]));
        for face in 0u32..6 {
            cmds.push(D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget {
                    resource_id: CUBE_ID,
                    mip_slice: mip,
                    first_array_slice: face,
                    array_size: 1,
                }],
                dsv: None,
            });
            cmds.push(D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_SOLID,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: (mip * 6 + face) * 3,
                first_instance: 0,
            });
        }
    }

    // Transition cubemap from RTV to SRV and sample all 6 cardinal directions at mip 0 and mip 1.
    cmds.push(D3d12ExecCommand::ResourceBarrier {
        resource_id: CUBE_ID,
        before: D3D12_RESOURCE_STATE_RENDER_TARGET,
        after: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    });
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(OUT_RT_ID, 0)],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0,
        0.0,
        OUT_W as f32,
        OUT_H as f32,
        0.0,
        1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0,
        0,
        OUT_W as i32,
        OUT_H as i32,
    ]]));
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: PSO_SAMPLE,
        bindings: vec![
            tex_srv_slot(
                SHADER_STAGE_PIXEL_BIT,
                cube_t0,
                CUBE_ID,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                D3D12_SRV_DIMENSION_TEXTURECUBE,
                2,
            ),
            sampler_slot(
                SHADER_STAGE_PIXEL_BIT,
                cube_s0,
                D3D12_FILTER_MIN_MAG_MIP_POINT,
                D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                1,
                D3D12_COMPARISON_FUNC_NEVER,
            ),
        ],
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    cmds.push(D3d12ExecCommand::ResourceBarrier {
        resource_id: OUT_RT_ID,
        before: D3D12_RESOURCE_STATE_RENDER_TARGET,
        after: D3D12_RESOURCE_STATE_COPY_SOURCE,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RB_ID,
        dst_offset: 0,
        row_pitch: out_pitch,
        width: OUT_W,
        height: OUT_H,
        src_tex_id: OUT_RT_ID,
        src_mip: 0,
        src_array_slice: 0,
    });

    let batch = exec
        .execute_batch(
            &resources,
            &[(VB_ID, vb_bytes.as_slice())],
            &[(RB_ID, out_rb_bytes as usize)],
            &[pso_solid, pso_sample],
            &[],
            &cmds,
            None,
        )
        .expect("entry616 cubemap 6-face render+sample batch");
    assert_eq!(batch.draw_calls, 13);

    let img = find_rb(&batch.readback_buffers, RB_ID);
    let rp = out_pitch as usize;
    let face_names = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"];
    for (face, name) in face_names.iter().enumerate() {
        let p0 = read_px(img, rp, face as u32, 0);
        let p1 = read_px(img, rp, face as u32, 1);
        assert_px_near(p0, mip0_colors[face], 1, &format!("cube {name} mip0"));
        assert_px_near(p1, mip1_colors[face], 1, &format!("cube {name} mip1"));
    }

    eprintln!(
        "[entry616 PASS] cubemap_6face on `{}`: all 6 faces (+X/-X/+Y/-Y/+Z/-Z) mip0 & mip1 matched exact RGBA",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[VB_ID, CUBE_ID, OUT_RT_ID, RB_ID],
        "cubemap_6face",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: D32_FLOAT Shadow Map + SampleCmpLevelZero PCF + MaxAnisotropy = 16
// ============================================================================

#[test]
fn entry616_depth_shadow_pcf_and_aniso16_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("shadow_pcf_aniso16") else {
        return;
    };

    let depth_vs = r#"
struct VsIn {
    float3 pos : POSITION;
};
float4 VSMain(VsIn input) : SV_Position {
    return float4(input.pos, 1.0);
}
"#;

    let sample_vs = r#"
struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VsOut VSMain(uint vid : SV_VertexID) {
    VsOut o;
    float2 pos = (vid == 0) ? float2(-1.0, -1.0)
               : (vid == 1) ? float2(-1.0,  3.0)
                            : float2( 3.0, -1.0);
    o.pos = float4(pos, 0.0, 1.0);
    // Flip V so uv.y=0 maps to top row in D3D12 clip space.
    o.uv = float2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
    return o;
}
"#;

    let sample_ps = r#"
Texture2D<float> shadowMap : register(t0);
Texture2D<float4> anisoTex : register(t1);
SamplerComparisonState shadowSamp : register(s0);
SamplerState anisoSamp : register(s1);
struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 PSMain(PsIn input) : SV_Target0 {
    float lit = shadowMap.SampleCmpLevelZero(shadowSamp, input.uv, 0.5);
    float4 aniso = anisoTex.SampleLevel(anisoSamp, input.uv, 0.0);
    return float4(lit, aniso.g, 0.0, 1.0);
}
"#;

    let (depth_vs_spv, depth_vs_b) =
        compile_hlsl_opt("e616_shadow_depth_vs.hlsl", depth_vs, "VSMain", "vs_5_0", 0);
    let (sample_vs_spv, sample_vs_b) = compile_hlsl_opt(
        "e616_shadow_sample_vs.hlsl",
        sample_vs,
        "VSMain",
        "vs_5_0",
        0,
    );
    let (sample_ps_spv, sample_ps_b) = compile_hlsl_opt(
        "e616_shadow_sample_ps.hlsl",
        sample_ps,
        "PSMain",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let sh_t0 = find_binding(&sample_ps_b, 1, 0);
    let aniso_t1 = find_binding(&sample_ps_b, 1, 1);
    let sh_s0 = find_binding(&sample_ps_b, 3, 0);
    let aniso_s1 = find_binding(&sample_ps_b, 3, 1);

    // Left-half occluder quad in NDC x=[-1.0, 0.0], y=[-1.0, 1.0], z=0.25.
    let occ_verts: [[f32; 3]; 6] = [
        [-1.0, -1.0, 0.25],
        [0.0, -1.0, 0.25],
        [0.0, 1.0, 0.25],
        [-1.0, -1.0, 0.25],
        [0.0, 1.0, 0.25],
        [-1.0, 1.0, 0.25],
    ];
    let vb_bytes: Vec<u8> = occ_verts
        .iter()
        .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
        .collect();

    const SZ: u32 = 32;
    let out_pitch = aligned_pitch(SZ * 4);
    let out_rb_bytes = u64::from(out_pitch) * u64::from(SZ);

    const ANISO_SZ: u32 = 8;
    let aniso_pitch = aligned_pitch(ANISO_SZ * 4);
    let mut aniso_upload = vec![0u8; (aniso_pitch * ANISO_SZ) as usize];
    for y in 0..ANISO_SZ {
        for x in 0..ANISO_SZ {
            let off = (y * aniso_pitch + x * 4) as usize;
            // Solid green=200 so anisotropic sampling check is deterministic on both adapters.
            aniso_upload[off] = 0;
            aniso_upload[off + 1] = 200;
            aniso_upload[off + 2] = 0;
            aniso_upload[off + 3] = 255;
        }
    }

    const VB_ID: u64 = 616_300;
    const SHADOW_TEX_ID: u64 = 616_301;
    const ANISO_TEX_ID: u64 = 616_302;
    const ANISO_UP_ID: u64 = 616_303;
    const OUT_RT_ID: u64 = 616_304;
    const RB_ID: u64 = 616_305;
    const PSO_DEPTH: u64 = 616_300;
    const PSO_SAMPLE: u64 = 616_301;

    let resources = vec![
        make_buffer_spec(VB_ID, vb_bytes.len() as u64, true, false),
        make_tex2d_spec(SHADOW_TEX_ID, SZ, SZ, DXGI_FORMAT_D32_FLOAT, true, false),
        make_tex2d_spec(
            ANISO_TEX_ID,
            ANISO_SZ,
            ANISO_SZ,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_buffer_spec(ANISO_UP_ID, aniso_upload.len() as u64, true, false),
        make_tex2d_spec(OUT_RT_ID, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RB_ID, out_rb_bytes, false, true),
    ];

    let pso_depth = default_gfx_pso(
        PSO_DEPTH,
        depth_vs_spv,
        None,
        depth_vs_b,
        vec![("POSITION".to_owned(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        0,
        DXGI_FORMAT_D32_FLOAT,
    );

    let pso_sample = default_gfx_pso(
        PSO_SAMPLE,
        sample_vs_spv,
        Some(sample_ps_spv),
        merge_bindings(&[&sample_vs_b, &sample_ps_b]),
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );

    let aniso_filter = if caps.sampler_anisotropy {
        D3D12_FILTER_ANISOTROPIC
    } else {
        D3D12_FILTER_MIN_MAG_MIP_POINT
    };

    let cmds = vec![
        D3d12ExecCommand::ResourceBarrier {
            resource_id: VB_ID,
            before: 0,
            after: D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        },
        // Upload green texture for anisotropic sampler check.
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ANISO_TEX_ID,
            before: 0,
            after: D3D12_RESOURCE_STATE_COPY_DEST,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ANISO_TEX_ID,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ANISO_UP_ID,
            src_offset: 0,
            row_pitch: aniso_pitch,
            width: ANISO_SZ,
            height: ANISO_SZ,
            depth: 1,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ANISO_TEX_ID,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        },
        // Pass 1: Clear D32_FLOAT shadow map to 1.0 and render left-half occluder at z=0.25.
        D3d12ExecCommand::ClearDsv {
            resource_id: SHADOW_TEX_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: Vec::new(),
            dsv: Some(D3d12ExecRenderTarget::mip(SHADOW_TEX_ID, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, SZ as f32, SZ as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, SZ as i32, SZ as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_ID, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DEPTH,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Transition depth shadow map to PIXEL_SHADER_RESOURCE for R32_FLOAT SRV sampling.
        D3d12ExecCommand::ResourceBarrier {
            resource_id: SHADOW_TEX_ID,
            before: D3D12_RESOURCE_STATE_DEPTH_WRITE,
            after: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        },
        // Pass 2: Sample shadow map with SampleCmpLevelZero(compare_z = 0.5) and aniso16 sampler.
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(OUT_RT_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SAMPLE,
            bindings: vec![
                tex_srv_slot(
                    SHADER_STAGE_PIXEL_BIT,
                    sh_t0,
                    SHADOW_TEX_ID,
                    DXGI_FORMAT_R32_FLOAT,
                    D3D12_SRV_DIMENSION_TEXTURE2D,
                    1,
                ),
                tex_srv_slot(
                    SHADER_STAGE_PIXEL_BIT,
                    aniso_t1,
                    ANISO_TEX_ID,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    D3D12_SRV_DIMENSION_TEXTURE2D,
                    1,
                ),
                sampler_slot(
                    SHADER_STAGE_PIXEL_BIT,
                    sh_s0,
                    D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR,
                    D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    1,
                    D3D12_COMPARISON_FUNC_LESS,
                ),
                sampler_slot(
                    SHADER_STAGE_PIXEL_BIT,
                    aniso_s1,
                    aniso_filter,
                    D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    16,
                    D3D12_COMPARISON_FUNC_ALWAYS,
                ),
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: OUT_RT_ID,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_ID,
            dst_offset: 0,
            row_pitch: out_pitch,
            width: SZ,
            height: SZ,
            src_tex_id: OUT_RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[
                (VB_ID, vb_bytes.as_slice()),
                (ANISO_UP_ID, aniso_upload.as_slice()),
            ],
            &[(RB_ID, out_rb_bytes as usize)],
            &[pso_depth, pso_sample],
            &[],
            &cmds,
            None,
        )
        .expect("entry616 shadow PCF + aniso16 batch");
    assert_eq!(batch.draw_calls, 2);

    let img = find_rb(&batch.readback_buffers, RB_ID);
    let rp = out_pitch as usize;

    // Occluded left half (compare_z=0.5 < shadow_z=0.25 is false -> shadowed 0).
    for y in [4u32, 16, 28] {
        for x in [2u32, 6, 10] {
            let px = read_px(img, rp, x, y);
            assert_eq!(
                px[0], 0,
                "shadowed left pixel ({x},{y}) expected R=0, got {px:?}"
            );
            assert_eq!(
                px[1], 200,
                "aniso16 left pixel ({x},{y}) expected G=200, got {px:?}"
            );
        }
    }

    // Unoccluded right half (compare_z=0.5 < shadow_z=1.0 is true -> lit 255).
    for y in [4u32, 16, 28] {
        for x in [20u32, 24, 29] {
            let px = read_px(img, rp, x, y);
            assert_eq!(
                px[0], 255,
                "lit right pixel ({x},{y}) expected R=255, got {px:?}"
            );
            assert_eq!(
                px[1], 200,
                "aniso16 right pixel ({x},{y}) expected G=200, got {px:?}"
            );
        }
    }

    eprintln!(
        "[entry616 PASS] shadow_pcf_aniso16 on `{}`: left=0 (shadowed), right=255 (lit), aniso16 G=200 verified",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            VB_ID,
            SHADOW_TEX_ID,
            ANISO_TEX_ID,
            ANISO_UP_ID,
            OUT_RT_ID,
            RB_ID,
        ],
        "shadow_pcf_aniso16",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
