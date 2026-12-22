//! Entry #611: Live dual-adapter GPU hardware-feature E2E verification (RTX 4060 Ti + WSL Lavapipe):
//! 1. Dynamic BlendFactor (`OMSetBlendFactor`) + Dynamic StencilRef (`OMSetStencilRef`) across
//!    consecutive draws sharing ONE PSO, verifying exact blended RGBA values and stencil-gated
//!    regions (`[0.25, 0.5, 0.75, 1.0]` / ref `1` on the left half, `[0.75, 0.25, 0.5, 1.0]` / ref
//!    `2` on the right half).
//! 2. Layered rendering to a 2D texture array (`ArraySize = 3`): both per-slice RTV rendering and
//!    single-pass `SV_RenderTargetArrayIndex` rendering (when the adapter supports
//!    `shaderOutputLayer`), reading back all 3 slices and checking exact RGBA values per slice.
//! 3. Variable Rate Shading (`RSSetShadingRate` `1x1` vs `2x2`) and Conservative Rasterization
//!    (`D3d12ExecConservativeRasterMode::On` vs `Off`) driven by live adapter capabilities, with
//!    clean fallback when an extension is absent and zero leaked resources, slabs, or bytes on
//!    teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecCommand, D3d12ExecConservativeRasterMode, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    D3D12_PIPELINE_STATISTICS_FIELD_COUNT, D3D12_PIPELINE_STATISTICS_STRIDE_BYTES,
    D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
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
const DXGI_FORMAT_D24_UNORM_S8_UINT: u32 = 45;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_BLEND_FACTOR: u32 = 14;
const D3D12_BLEND_INV_BLEND_FACTOR: u32 = 15;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_EQUAL: u32 = 3;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_STENCIL_OP_REPLACE: u32 = 3;
const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;
const D3D12_CLEAR_FLAG_STENCIL: u8 = 2;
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

const HLSL_LAYERED_VS: &str = r#"
struct VsIn {
    float3 pos : POSITION;
    float4 col : COLOR;
    uint slice : TEXCOORD0;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR;
    uint rt_index : SV_RenderTargetArrayIndex;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos, 1.0);
    o.col = input.col;
    o.rt_index = input.slice;
    return o;
}
"#;

const DXGI_FORMAT_R32_UINT: u32 = 42;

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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry611")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry611_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct AdapterCaps {
    device_name: String,
    fragment_shading_rate: bool,
    conservative_raster: bool,
    pipeline_stats: bool,
    shader_output_layer: bool,
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry611 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        fragment_shading_rate: vk_dev.supports_fragment_shading_rate(),
        conservative_raster: vk_dev.supports_conservative_rasterization(),
        pipeline_stats: vk_dev.supports_pipeline_statistics_query(),
        shader_output_layer: vk_dev.supports_shader_output_layer(),
    };
    eprintln!(
        "[entry611] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} discrete={} fsr={} conservative={} pipeline_stats={} shader_output_layer={}",
        info.device_name,
        info.vendor_id,
        info.device_id,
        info.is_discrete,
        caps.fragment_shading_rate,
        caps.conservative_raster,
        caps.pipeline_stats,
        caps.shader_output_layer,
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

fn make_tex2d_array_spec(
    id: u64,
    width: u32,
    height: u32,
    array_size: u32,
    dxgi_format: u32,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 3, // TEX2D
            width,
            height,
            depth_or_array_size: array_size,
            mip_levels: 1,
            sample_count: 1,
            dxgi_format,
            is_depth: false,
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

fn slice_rtv(resource_id: u64, first_array_slice: u32, array_size: u32) -> D3d12ExecRenderTarget {
    D3d12ExecRenderTarget {
        resource_id,
        mip_slice: 0,
        first_array_slice,
        array_size,
    }
}

fn full_rtv(resource_id: u64) -> D3d12ExecRenderTarget {
    slice_rtv(resource_id, 0, 1)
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

fn push_layered_quad(out: &mut Vec<u8>, col: [f32; 4], slice: u32) {
    let verts = [
        [-1.0_f32, 1.0, 0.5],
        [1.0, 1.0, 0.5],
        [1.0, -1.0, 0.5],
        [-1.0, 1.0, 0.5],
        [1.0, -1.0, 0.5],
        [-1.0, -1.0, 0.5],
    ];
    for p in verts {
        push_f32s(out, &[p[0], p[1], p[2], col[0], col[1], col[2], col[3]]);
        out.extend_from_slice(&slice.to_le_bytes());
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

fn count_lit_red_pixels(bytes: &[u8], row_pitch: u32, width: u32, height: u32) -> u32 {
    let mut lit = 0u32;
    for y in 0..height {
        for x in 0..width {
            let px = read_rgba8_px(bytes, row_pitch, x, y);
            if px[0] > 128 {
                lit += 1;
            }
        }
    }
    lit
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
fn entry611_dynamic_blend_factor_and_stencil_ref_single_pso_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("dynamic_blend_stencil") else {
        return;
    };

    let (vs_spv, mut bindings) =
        compile_hlsl_opt("e611_ds_vs", HLSL_POS3_COL_VS, "main", "vs_5_0", 0);
    let (ps_spv, ps_bindings) = compile_hlsl_opt(
        "e611_ds_ps",
        HLSL_COL_PS,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    bindings.extend(ps_bindings);

    const RT_W: u32 = 128;
    const RT_H: u32 = 128;
    let row_pitch = align_up_u32(RT_W * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rb_bytes = u64::from(row_pitch) * u64::from(RT_H);

    const RT: u64 = 10;
    const DSV: u64 = 11;
    const VB: u64 = 12;
    const RB: u64 = 13;
    const PSO_STENCIL_WRITE: u64 = 100;
    const PSO_DYNAMIC: u64 = 101;

    let mut pso_write = default_gfx_pso(
        PSO_STENCIL_WRITE,
        vs_spv.clone(),
        Some(ps_spv.clone()),
        bindings.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D24_UNORM_S8_UINT,
    );
    pso_write.stencil_enable = true;
    pso_write.write_mask = [0; 8];
    let replace_op = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_REPLACE,
        depth_fail_op: D3D12_STENCIL_OP_REPLACE,
        pass_op: D3D12_STENCIL_OP_REPLACE,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    };
    pso_write.front_stencil = replace_op;
    pso_write.back_stencil = replace_op;

    // ONE PSO reused across both draws with different dynamic BlendFactor and StencilRef.
    let mut pso_dyn = default_gfx_pso(
        PSO_DYNAMIC,
        vs_spv,
        Some(ps_spv),
        bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D24_UNORM_S8_UINT,
    );
    pso_dyn.stencil_enable = true;
    pso_dyn.stencil_write_mask = 0x00;
    let eq_op = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_EQUAL,
    };
    pso_dyn.front_stencil = eq_op;
    pso_dyn.back_stencil = eq_op;
    pso_dyn.blend_enable[0] = true;
    pso_dyn.src_blend[0] = D3D12_BLEND_BLEND_FACTOR;
    pso_dyn.dst_blend[0] = D3D12_BLEND_INV_BLEND_FACTOR;
    pso_dyn.blend_op[0] = D3D12_BLEND_OP_ADD;
    pso_dyn.src_blend_alpha[0] = D3D12_BLEND_ONE;
    pso_dyn.dst_blend_alpha[0] = D3D12_BLEND_ZERO;
    pso_dyn.blend_op_alpha[0] = D3D12_BLEND_OP_ADD;

    let mut vb_data = Vec::new();
    // 0..6: left half
    push_quad_pos3_col(
        &mut vb_data,
        [0.0, 0.0, 64.0, RT_H as f32],
        [RT_W as f32, RT_H as f32],
        0.5,
        [1.0, 1.0, 1.0, 1.0],
    );
    // 6..12: right half
    push_quad_pos3_col(
        &mut vb_data,
        [64.0, 0.0, RT_W as f32, RT_H as f32],
        [RT_W as f32, RT_H as f32],
        0.5,
        [1.0, 1.0, 1.0, 1.0],
    );
    // 12..18: fullscreen white quad
    push_quad_pos3_col(
        &mut vb_data,
        [0.0, 0.0, RT_W as f32, RT_H as f32],
        [RT_W as f32, RT_H as f32],
        0.5,
        [1.0, 1.0, 1.0, 1.0],
    );

    let resources = [
        make_tex2d_spec(RT, RT_W, RT_H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(DSV, RT_W, RT_H, DXGI_FORMAT_D24_UNORM_S8_UINT, true, false),
        make_buffer_spec(VB, vb_data.len() as u64, true, false),
        make_buffer_spec(RB, rb_bytes, false, true),
    ];

    let cmds = [
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(RT)],
            dsv: Some(full_rtv(DSV)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
        D3d12ExecCommand::ClearRtv {
            resource_id: RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB, 0, 28)],
        },
        // Populate stencil: left=1, right=2.
        D3d12ExecCommand::SetStencilRef(1),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_STENCIL_WRITE,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::SetStencilRef(2),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_STENCIL_WRITE,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        // Consecutive draws sharing ONE PSO (PSO_DYNAMIC):
        // Draw 1: left half (stencil==1) gets [0.25, 0.5, 0.75, 1.0]
        D3d12ExecCommand::SetStencilRef(1),
        D3d12ExecCommand::SetBlendFactor([0.25, 0.5, 0.75, 1.0]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DYNAMIC,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 12,
            first_instance: 0,
        },
        // Draw 2: right half (stencil==2) gets [0.75, 0.25, 0.5, 1.0]
        D3d12ExecCommand::SetStencilRef(2),
        D3d12ExecCommand::SetBlendFactor([0.75, 0.25, 0.5, 1.0]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DYNAMIC,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 12,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB,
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
            &[(RB, rb_bytes as usize)],
            &[pso_write, pso_dyn],
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch dynamic_blend_stencil");

    let img = find_rb(&out.readback_buffers, RB);
    let left_px = read_rgba8_px(img, row_pitch, 32, 64);
    let right_px = read_rgba8_px(img, row_pitch, 96, 64);
    eprintln!(
        "[entry611] dynamic blend+stencil on `{}`: left={left_px:?} right={right_px:?}",
        caps.device_name
    );

    // 0.25 -> 64, 0.5 -> 128, 0.75 -> 191
    assert_rgba_near(
        left_px,
        [64, 128, 191, 255],
        1,
        "left half (StencilRef=1, BlendFactor=[0.25, 0.5, 0.75, 1.0])",
    );
    assert_rgba_near(
        right_px,
        [191, 64, 128, 255],
        1,
        "right half (StencilRef=2, BlendFactor=[0.75, 0.25, 0.5, 1.0])",
    );

    assert_zero_leaks(&mut exec, &[RT, DSV, VB, RB]);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry611_layered_tex2d_array_render_and_readback_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("layered_array") else {
        return;
    };

    const RT_W: u32 = 64;
    const RT_H: u32 = 64;
    const ARRAY_SIZE: u32 = 3;
    let row_pitch = align_up_u32(RT_W * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rb_bytes = u64::from(row_pitch) * u64::from(RT_H);

    let (vs_spv, mut bindings) =
        compile_hlsl_opt("e611_arr_vs", HLSL_POS3_COL_VS, "main", "vs_5_0", 0);
    let (ps_spv, ps_bindings) = compile_hlsl_opt(
        "e611_arr_ps",
        HLSL_COL_PS,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    bindings.extend(ps_bindings);

    let slice_colors: [[f32; 4]; 3] = [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
    ];
    let slice_expected: [[u8; 4]; 3] = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]];

    // Sub-test A: per-slice RTV rendering into ArraySize=3 Texture2DArray.
    const ARR_A: u64 = 20;
    const VB_A: u64 = 21;
    const RB_A0: u64 = 22;
    const RB_A1: u64 = 23;
    const RB_A2: u64 = 24;
    const PSO_A: u64 = 200;

    let pso_a = default_gfx_pso(
        PSO_A,
        vs_spv,
        Some(ps_spv.clone()),
        bindings.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );

    let mut vb_a = Vec::new();
    for col in slice_colors {
        push_quad_pos3_col(
            &mut vb_a,
            [0.0, 0.0, RT_W as f32, RT_H as f32],
            [RT_W as f32, RT_H as f32],
            0.5,
            col,
        );
    }

    let mut resources = vec![
        make_tex2d_array_spec(
            ARR_A,
            RT_W,
            RT_H,
            ARRAY_SIZE,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            true,
        ),
        make_buffer_spec(VB_A, vb_a.len() as u64, true, false),
        make_buffer_spec(RB_A0, rb_bytes, false, true),
        make_buffer_spec(RB_A1, rb_bytes, false, true),
        make_buffer_spec(RB_A2, rb_bytes, false, true),
    ];
    let mut cmds = vec![
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_A, 0, 28)],
        },
    ];
    for slice in 0..ARRAY_SIZE {
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![slice_rtv(ARR_A, slice, 1)],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: ARR_A,
            mip_slice: 0,
            first_array_slice: slice,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        });
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_A,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: slice * 6,
            first_instance: 0,
        });
    }
    for (slice, rb_id) in [(0, RB_A0), (1, RB_A1), (2, RB_A2)] {
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch,
            width: RT_W,
            height: RT_H,
            src_tex_id: ARR_A,
            src_mip: 0,
            src_array_slice: slice,
        });
    }

    let mut uploads = vec![(VB_A, vb_a.as_slice())];
    let mut readbacks = vec![
        (RB_A0, rb_bytes as usize),
        (RB_A1, rb_bytes as usize),
        (RB_A2, rb_bytes as usize),
    ];
    let mut psos = vec![pso_a];
    let mut all_ids = vec![ARR_A, VB_A, RB_A0, RB_A1, RB_A2];

    // Sub-test B: single-pass SV_RenderTargetArrayIndex from VS (when supported).
    const ARR_B: u64 = 30;
    const VB_B: u64 = 31;
    const RB_B0: u64 = 32;
    const RB_B1: u64 = 33;
    const RB_B2: u64 = 34;
    const PSO_B: u64 = 201;
    let mut vb_b = Vec::new();
    let run_sv_rt_array = caps.shader_output_layer;
    if run_sv_rt_array {
        let (vs_lay_spv, mut lay_bindings) =
            compile_hlsl_opt("e611_lay_vs", HLSL_LAYERED_VS, "main", "vs_5_1", 0);
        lay_bindings.extend(
            bindings
                .into_iter()
                .filter(|b| b.spirv_binding >= PS_SPIRV_BINDING_OFFSET),
        );
        let mut pso_b = default_gfx_pso(
            PSO_B,
            vs_lay_spv,
            Some(ps_spv),
            lay_bindings,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
        );
        pso_b.vs_inputs.push(("TEXCOORD".to_string(), 0, 2));
        pso_b.input_elements.push(D3d12ExecInputElement {
            semantic_name: "TEXCOORD".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32_UINT,
            input_slot: 0,
            aligned_byte_offset: 28,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        });
        for (slice, col) in slice_colors.iter().enumerate() {
            push_layered_quad(&mut vb_b, *col, slice as u32);
        }
        resources.extend([
            make_tex2d_array_spec(
                ARR_B,
                RT_W,
                RT_H,
                ARRAY_SIZE,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                true,
            ),
            make_buffer_spec(VB_B, vb_b.len() as u64, true, false),
            make_buffer_spec(RB_B0, rb_bytes, false, true),
            make_buffer_spec(RB_B1, rb_bytes, false, true),
            make_buffer_spec(RB_B2, rb_bytes, false, true),
        ]);
        uploads.push((VB_B, vb_b.as_slice()));
        readbacks.extend([
            (RB_B0, rb_bytes as usize),
            (RB_B1, rb_bytes as usize),
            (RB_B2, rb_bytes as usize),
        ]);
        psos.push(pso_b);
        all_ids.extend([ARR_B, VB_B, RB_B0, RB_B1, RB_B2]);

        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![slice_rtv(ARR_B, 0, ARRAY_SIZE)],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: ARR_B,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: ARRAY_SIZE,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        });
        cmds.push(D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_B, 0, 32)],
        });
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_B,
            bindings: Vec::new(),
            vertex_count: ARRAY_SIZE * 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
        for (slice, rb_id) in [(0, RB_B0), (1, RB_B1), (2, RB_B2)] {
            cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rb_id,
                dst_offset: 0,
                row_pitch,
                width: RT_W,
                height: RT_H,
                src_tex_id: ARR_B,
                src_mip: 0,
                src_array_slice: slice,
            });
        }
    }

    let out = exec
        .execute_batch(&resources, &uploads, &readbacks, &psos, &[], &cmds, None)
        .expect("execute_batch layered_array");

    for (slice, rb_id) in [(0, RB_A0), (1, RB_A1), (2, RB_A2)] {
        let img = find_rb(&out.readback_buffers, rb_id);
        let px = read_rgba8_px(img, row_pitch, 32, 32);
        eprintln!(
            "[entry611] per-slice RTV slice {slice} on `{}`: {px:?}",
            caps.device_name
        );
        assert_rgba_near(
            px,
            slice_expected[slice],
            1,
            &format!("per-slice RTV slice {slice}"),
        );
    }

    if run_sv_rt_array {
        for (slice, rb_id) in [(0, RB_B0), (1, RB_B1), (2, RB_B2)] {
            let img = find_rb(&out.readback_buffers, rb_id);
            let px = read_rgba8_px(img, row_pitch, 32, 32);
            eprintln!(
                "[entry611] SV_RenderTargetArrayIndex slice {slice} on `{}`: {px:?}",
                caps.device_name
            );
            assert_rgba_near(
                px,
                slice_expected[slice],
                1,
                &format!("SV_RenderTargetArrayIndex slice {slice}"),
            );
        }
    } else {
        eprintln!(
            "[entry611] SV_RenderTargetArrayIndex skipped on `{}` (shaderOutputLayer=false)",
            caps.device_name
        );
    }

    assert_zero_leaks(&mut exec, &all_ids);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry611_vrs_and_conservative_raster_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("vrs_conservative") else {
        return;
    };

    const RT_W: u32 = 128;
    const RT_H: u32 = 128;
    let row_pitch = align_up_u32(RT_W * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rb_bytes = u64::from(row_pitch) * u64::from(RT_H);

    let (vs_spv, mut bindings) =
        compile_hlsl_opt("e611_vc_vs", HLSL_POS3_COL_VS, "main", "vs_5_0", 0);
    let (ps_spv, ps_bindings) = compile_hlsl_opt(
        "e611_vc_ps",
        HLSL_COL_PS,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    bindings.extend(ps_bindings);

    const RT_VRS_1X1: u64 = 40;
    const RT_VRS_2X2: u64 = 41;
    const RT_CONS_OFF: u64 = 42;
    const RT_CONS_ON: u64 = 43;
    const VB: u64 = 44;
    const RB_VRS_1X1: u64 = 45;
    const RB_VRS_2X2: u64 = 46;
    const RB_CONS_OFF: u64 = 47;
    const RB_CONS_ON: u64 = 48;
    const RB_QSTATS: u64 = 49;
    const QHEAP: u64 = 900;

    const PSO_STD: u64 = 300;
    const PSO_CONS: u64 = 301;

    let pso_std = default_gfx_pso(
        PSO_STD,
        vs_spv.clone(),
        Some(ps_spv.clone()),
        bindings.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    let pso_cons = default_gfx_pso(
        PSO_CONS,
        vs_spv,
        Some(ps_spv),
        bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    exec.set_graphics_pso_conservative_raster(PSO_CONS, D3d12ExecConservativeRasterMode::On);

    let mut vb_data = Vec::new();
    // 0..6: fullscreen green quad for VRS 1x1 vs 2x2.
    push_quad_pos3_col(
        &mut vb_data,
        [0.0, 0.0, RT_W as f32, RT_H as f32],
        [RT_W as f32, RT_H as f32],
        0.5,
        [0.25, 0.75, 0.5, 1.0],
    );
    // 6..9: sub-pixel thin horizontal red triangle between pixel centers y=63.5 and y=64.5.
    // Its height is 0.2 pixels (y in [63.70, 63.90]), missing every pixel center.
    let y0 = 1.0 - (63.70_f32 / RT_H as f32) * 2.0;
    let y1 = 1.0 - (63.90_f32 / RT_H as f32) * 2.0;
    let x0 = (20.0_f32 / RT_W as f32) * 2.0 - 1.0;
    let x1 = (108.0_f32 / RT_W as f32) * 2.0 - 1.0;
    let thin_verts = [[x0, y0, 0.5], [x1, y0, 0.5], [x1, y1, 0.5]];
    for p in thin_verts {
        push_f32s(&mut vb_data, &[p[0], p[1], p[2], 1.0, 0.0, 0.0, 1.0]);
    }

    let qstats_bytes = D3D12_PIPELINE_STATISTICS_STRIDE_BYTES * 2;
    let mut resources = vec![
        make_tex2d_spec(
            RT_VRS_1X1,
            RT_W,
            RT_H,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            RT_VRS_2X2,
            RT_W,
            RT_H,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            RT_CONS_OFF,
            RT_W,
            RT_H,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            RT_CONS_ON,
            RT_W,
            RT_H,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(VB, vb_data.len() as u64, true, false),
        make_buffer_spec(RB_VRS_1X1, rb_bytes, false, true),
        make_buffer_spec(RB_VRS_2X2, rb_bytes, false, true),
        make_buffer_spec(RB_CONS_OFF, rb_bytes, false, true),
        make_buffer_spec(RB_CONS_ON, rb_bytes, false, true),
    ];
    let mut readbacks = vec![
        (RB_VRS_1X1, rb_bytes as usize),
        (RB_VRS_2X2, rb_bytes as usize),
        (RB_CONS_OFF, rb_bytes as usize),
        (RB_CONS_ON, rb_bytes as usize),
    ];
    let mut all_ids = vec![
        RT_VRS_1X1,
        RT_VRS_2X2,
        RT_CONS_OFF,
        RT_CONS_ON,
        VB,
        RB_VRS_1X1,
        RB_VRS_2X2,
        RB_CONS_OFF,
        RB_CONS_ON,
    ];

    let use_qstats = caps.pipeline_stats;
    if use_qstats {
        resources.push(make_buffer_spec(RB_QSTATS, qstats_bytes, false, true));
        readbacks.push((RB_QSTATS, qstats_bytes as usize));
        all_ids.push(RB_QSTATS);
        exec.create_query_heap(QHEAP, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, 2)
            .expect("create_query_heap");
    }

    let mut cmds = vec![
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB, 0, 28)],
        },
        // Pass 1: VRS 1x1
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(RT_VRS_1X1)],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_VRS_1X1,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetShadingRate {
            width: 1,
            height: 1,
            combiners: [0, 0],
        },
    ];
    if use_qstats {
        cmds.push(D3d12ExecCommand::BeginQuery {
            query_heap_id: QHEAP,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 0,
        });
    }
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: PSO_STD,
        bindings: Vec::new(),
        vertex_count: 6,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    if use_qstats {
        cmds.push(D3d12ExecCommand::EndQuery {
            query_heap_id: QHEAP,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 0,
        });
    }

    // Pass 2: VRS 2x2
    cmds.extend([
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(RT_VRS_2X2)],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_VRS_2X2,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetShadingRate {
            width: 2,
            height: 2,
            combiners: [0, 0],
        },
    ]);
    if use_qstats {
        cmds.push(D3d12ExecCommand::BeginQuery {
            query_heap_id: QHEAP,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 1,
        });
    }
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: PSO_STD,
        bindings: Vec::new(),
        vertex_count: 6,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    if use_qstats {
        cmds.push(D3d12ExecCommand::EndQuery {
            query_heap_id: QHEAP,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 1,
        });
        cmds.push(D3d12ExecCommand::ResolveQueryData {
            query_heap_id: QHEAP,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            start_index: 0,
            num_queries: 2,
            dst_res_id: RB_QSTATS,
            aligned_dst_offset: 0,
        });
    }

    // Restore 1x1 shading rate before conservative rasterization passes.
    cmds.extend([
        D3d12ExecCommand::SetShadingRate {
            width: 1,
            height: 1,
            combiners: [0, 0],
        },
        // Pass 3: conservative raster OFF
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(RT_CONS_OFF)],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_CONS_OFF,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_STD,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        // Pass 4: conservative raster ON (graceful fallback if extension absent)
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(RT_CONS_ON)],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_CONS_ON,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_CONS,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_VRS_1X1,
            dst_offset: 0,
            row_pitch,
            width: RT_W,
            height: RT_H,
            src_tex_id: RT_VRS_1X1,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_VRS_2X2,
            dst_offset: 0,
            row_pitch,
            width: RT_W,
            height: RT_H,
            src_tex_id: RT_VRS_2X2,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_CONS_OFF,
            dst_offset: 0,
            row_pitch,
            width: RT_W,
            height: RT_H,
            src_tex_id: RT_CONS_OFF,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_CONS_ON,
            dst_offset: 0,
            row_pitch,
            width: RT_W,
            height: RT_H,
            src_tex_id: RT_CONS_ON,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let out = exec
        .execute_batch(
            &resources,
            &[(VB, vb_data.as_slice())],
            &readbacks,
            &[pso_std, pso_cons],
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch vrs_conservative");

    let expected_vrs = [64, 191, 128, 255];
    let px_1x1 = read_rgba8_px(
        find_rb(&out.readback_buffers, RB_VRS_1X1),
        row_pitch,
        64,
        64,
    );
    let px_2x2 = read_rgba8_px(
        find_rb(&out.readback_buffers, RB_VRS_2X2),
        row_pitch,
        64,
        64,
    );
    assert_rgba_near(px_1x1, expected_vrs, 1, "VRS 1x1 center pixel");
    assert_rgba_near(px_2x2, expected_vrs, 1, "VRS 2x2 center pixel");

    if use_qstats {
        let qraw = find_rb(&out.readback_buffers, RB_QSTATS);
        let read_ps_invocations = |idx: usize| -> u64 {
            let base = idx * (D3D12_PIPELINE_STATISTICS_STRIDE_BYTES as usize);
            // Field 7 in D3D12_QUERY_DATA_PIPELINE_STATISTICS is PSInvocations.
            let mut vals = [0u64; D3D12_PIPELINE_STATISTICS_FIELD_COUNT];
            for (i, v) in vals.iter_mut().enumerate() {
                let off = base + i * 8;
                *v = u64::from_le_bytes(qraw[off..off + 8].try_into().unwrap());
            }
            vals[7]
        };
        let ps_1x1 = read_ps_invocations(0);
        let ps_2x2 = read_ps_invocations(1);
        eprintln!(
            "[entry611] VRS on `{}` (fsr={}): px_1x1={px_1x1:?} px_2x2={px_2x2:?} ps_1x1={ps_1x1} ps_2x2={ps_2x2}",
            caps.device_name, caps.fragment_shading_rate
        );
        assert!(ps_1x1 > 0, "expected non-zero PS invocations at 1x1");
        assert!(ps_2x2 > 0, "expected non-zero PS invocations at 2x2");
    } else {
        eprintln!(
            "[entry611] VRS on `{}` (fsr={}): px_1x1={px_1x1:?} px_2x2={px_2x2:?}",
            caps.device_name, caps.fragment_shading_rate
        );
    }

    let lit_off = count_lit_red_pixels(
        find_rb(&out.readback_buffers, RB_CONS_OFF),
        row_pitch,
        RT_W,
        RT_H,
    );
    let lit_on = count_lit_red_pixels(
        find_rb(&out.readback_buffers, RB_CONS_ON),
        row_pitch,
        RT_W,
        RT_H,
    );
    eprintln!(
        "[entry611] conservative raster on `{}` (supported={}): std_lit={lit_off} cons_lit={lit_on}",
        caps.device_name, caps.conservative_raster
    );
    if caps.conservative_raster {
        assert_eq!(
            lit_off, 0,
            "sub-pixel triangle should miss all pixel centers under standard raster"
        );
        assert!(
            lit_on > lit_off,
            "conservative rasterization should cover sub-pixel thin triangle (lit_on={lit_on}, lit_off={lit_off})"
        );
    } else {
        assert_eq!(
            lit_off, 0,
            "sub-pixel triangle should miss all pixel centers under fallback"
        );
        assert_eq!(lit_on, 0, "graceful fallback without VK_EXT_conservative_rasterization should match standard raster");
    }

    if use_qstats {
        exec.destroy_query_heap(QHEAP);
    }
    assert_zero_leaks(&mut exec, &all_ids);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
