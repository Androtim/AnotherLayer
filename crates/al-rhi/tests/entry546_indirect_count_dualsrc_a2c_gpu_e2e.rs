//! Entry #546: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E verification for:
//! 1. Compute-written device-local indirect draw count buffers with `DrawIndirect` and
//!    `DrawIndexedIndirect` (`count = 3` out of `max_count = 6`, plus a second pass reusing the
//!    same count buffer updated to `count = 0` to verify zero draws execute and barriers hold).
//! 2. Dual-source color blending (`ONE` / `INV_SRC1_COLOR`, `ONE` / `INV_SRC1_ALPHA` with
//!    `SV_Target0` source color and `SV_Target1` per-channel RGB coverage `[0.25, 0.50, 0.75, 1.0]`)
//!    and 4x MSAA `alpha_to_coverage_enable` across 5 alpha bands (`0.0, 0.25, 0.50, 0.75, 1.0`)
//!    resolved via `ResolveSubresource`.
//! 3. Dynamic `SetBlendFactor` (`BLEND_FACTOR` / `INV_BLEND_FACTOR` updated twice in one command
//!    buffer without recreating the PSO) and dynamic `SetDepthBounds` (`OMSetDepthBounds`)
//!    rejecting closer and farther depth bands while passing geometry inside `[min, max]`, with
//!    strict zero-leak verification on teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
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
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_BLEND_FACTOR: u32 = 14;
const D3D12_BLEND_INV_BLEND_FACTOR: u32 = 15;
const D3D12_BLEND_INV_SRC1_COLOR: u32 = 17;
const D3D12_BLEND_INV_SRC1_ALPHA: u32 = 19;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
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
    let base = if cfg!(windows) && std::path::Path::new(r"D:\AnotherLayer-cache\tmp").exists() {
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry546")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry546_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct AdapterCaps {
    device_name: String,
    draw_indirect_count: bool,
    dual_src_blend: bool,
    depth_bounds: bool,
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry546 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        draw_indirect_count: vk_dev.supports_draw_indirect_count(),
        dual_src_blend: vk_dev.supports_dual_src_blend(),
        depth_bounds: vk_dev.supports_depth_bounds(),
    };
    eprintln!(
        "[entry546] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} discrete={} indirect_count={} dual_src={} depth_bounds={}",
        info.device_name,
        info.vendor_id,
        info.device_id,
        info.is_discrete,
        caps.draw_indirect_count,
        caps.dual_src_blend,
        caps.depth_bounds,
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

fn make_tex2d_msaa_spec(
    id: u64,
    width: u32,
    height: u32,
    sample_count: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2DMsaa {
            width,
            height,
            mip_levels: 1,
            sample_count,
            dxgi_format,
            is_depth: false,
            is_rtv: true,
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
    debug_assert!(align.is_power_of_two());
    (val + (align - 1)) & !(align - 1)
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    &readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
        .1
}

fn read_rgba8_px(bytes: &[u8], row_pitch: u32, x: u32, y: u32) -> [u8; 4] {
    let off = (y * row_pitch + x * 4) as usize;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn assert_rgba_near(actual: [u8; 4], expected: [u8; 4], tol: u8, ctx: &str) {
    for ch in 0..4 {
        let diff = actual[ch].abs_diff(expected[ch]);
        assert!(
            diff <= tol,
            "{ctx}: channel {ch} mismatch actual={actual:?} expected={expected:?} (diff={diff} > tol={tol})"
        );
    }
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

fn push_band_quad_verts(out: &mut Vec<u8>, rect_px: [f32; 4], rt_size: [f32; 2], col: [f32; 4]) {
    let x0 = (rect_px[0] / rt_size[0]) * 2.0 - 1.0;
    let x1 = (rect_px[1] / rt_size[0]) * 2.0 - 1.0;
    let y0 = 1.0 - (rect_px[2] / rt_size[1]) * 2.0;
    let y1 = 1.0 - (rect_px[3] / rt_size[1]) * 2.0;
    let pts = [[x0, y0], [x1, y0], [x1, y1], [x0, y0], [x1, y1], [x0, y1]];
    for p in pts {
        push_f32s(out, &[p[0], p[1], col[0], col[1], col[2], col[3]]);
    }
}

fn push_band_quad_verts_indexed(
    vb: &mut Vec<u8>,
    ib: &mut Vec<u8>,
    base_vert: u32,
    rect_px: [f32; 4],
    rt_size: [f32; 2],
    col: [f32; 4],
) {
    let x0 = (rect_px[0] / rt_size[0]) * 2.0 - 1.0;
    let x1 = (rect_px[1] / rt_size[0]) * 2.0 - 1.0;
    let y0 = 1.0 - (rect_px[2] / rt_size[1]) * 2.0;
    let y1 = 1.0 - (rect_px[3] / rt_size[1]) * 2.0;
    for p in [[x0, y0], [x1, y0], [x1, y1], [x0, y1]] {
        push_f32s(vb, &[p[0], p[1], col[0], col[1], col[2], col[3]]);
    }
    push_u32s(
        ib,
        &[
            base_vert,
            base_vert + 1,
            base_vert + 2,
            base_vert,
            base_vert + 2,
            base_vert + 3,
        ],
    );
}

fn pos_col_elements() -> Vec<D3d12ExecInputElement> {
    vec![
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
            semantic_name: "COLOR".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 8,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ]
}

fn pos_col_vs_inputs() -> Vec<(String, u32, u32)> {
    vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)]
}

fn full_rtv(res_id: u64) -> D3d12ExecRenderTarget {
    D3d12ExecRenderTarget {
        resource_id: res_id,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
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

    assert_eq!(exec.recycled_slab_stats(), (0, 0));
    assert_eq!(exec.tracked_allocated_bytes(), 0);
    let ring = exec.ring_retirement_stats();
    assert_eq!(ring.active_slab_count, 0);
    assert_eq!(ring.resident_slab_bytes, 0);
    assert_eq!(ring.pending_res_destroys, 0);
    assert_eq!(ring.pending_slab_retires, 0);
}

#[test]
fn entry546_draw_indirect_count_and_zero_count_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("indirect_count") else {
        return;
    };
    if !caps.draw_indirect_count {
        eprintln!(
            "[entry546 skip] indirect_count: `{}` lacks drawIndirectCount",
            caps.device_name
        );
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const RT_W: u32 = 96;
    const RT_H: u32 = 32;
    const BAND_W: u32 = 16;
    const MAX_COUNT: u32 = 6;
    let row_pitch = align_up_u32(RT_W * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rb_size = (row_pitch * RT_H) as usize;

    const RT_OUT: u64 = 546_100;
    const VB_NONIDX: u64 = 546_101;
    const VB_IDX: u64 = 546_102;
    const IB_IDX: u64 = 546_103;
    const ARG_DRAW: u64 = 546_104;
    const ARG_DRAW_IDX: u64 = 546_105;
    const CNT_BUF: u64 = 546_106;
    const CFG_THREE: u64 = 546_107;
    const CFG_ZERO: u64 = 546_108;
    const RB_DRAW_3: u64 = 546_110;
    const RB_DRAW_0: u64 = 546_111;
    const RB_IDX_3: u64 = 546_112;
    const RB_IDX_0: u64 = 546_113;

    const PSO_CS_WRITE: u64 = 546_120;
    const PSO_GFX: u64 = 546_121;

    let bg_u8: [u8; 4] = [13, 27, 41, 255];
    let bg_f32: [f32; 4] = bg_u8.map(|c| c as f32 / 255.0);
    let band_colors: [[u8; 4]; 6] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
        [255, 0, 255, 255],
        [0, 255, 255, 255],
    ];

    let mut vb_nonidx = Vec::new();
    let mut vb_idx = Vec::new();
    let mut ib_idx = Vec::new();
    for (i, col_u8) in band_colors.iter().enumerate() {
        let x0 = (i as u32 * BAND_W) as f32;
        let x1 = ((i as u32 + 1) * BAND_W) as f32;
        let col = col_u8.map(|c| c as f32 / 255.0);
        push_band_quad_verts(
            &mut vb_nonidx,
            [x0, x1, 0.0, RT_H as f32],
            [RT_W as f32, RT_H as f32],
            col,
        );
        push_band_quad_verts_indexed(
            &mut vb_idx,
            &mut ib_idx,
            (i * 4) as u32,
            [x0, x1, 0.0, RT_H as f32],
            [RT_W as f32, RT_H as f32],
            col,
        );
    }

    let mut cfg_three = Vec::new();
    push_u32s(&mut cfg_three, &[3u32, 0, 0, 0]);
    let mut cfg_zero = Vec::new();
    push_u32s(&mut cfg_zero, &[0u32, 0, 0, 0]);

    // Compute shader populates both indirect argument buffers (6 valid records each)
    // and writes the active draw count into the device-local count buffer.
    let cs_src = r#"
StructuredBuffer<uint> gCfg : register(t0);
RWStructuredBuffer<uint> gDrawArgs : register(u0);
RWStructuredBuffer<uint> gIdxArgs : register(u1);
RWStructuredBuffer<uint> gCount : register(u2);

[numthreads(1, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint count = gCfg[0];
    gCount[0] = count;
    for (uint i = 0u; i < 6u; ++i) {
        uint dBase = i * 4u;
        gDrawArgs[dBase + 0u] = 6u;        // vertex_count
        gDrawArgs[dBase + 1u] = 1u;        // instance_count
        gDrawArgs[dBase + 2u] = i * 6u;    // first_vertex
        gDrawArgs[dBase + 3u] = 0u;        // first_instance

        uint xBase = i * 5u;
        gIdxArgs[xBase + 0u] = 6u;         // index_count
        gIdxArgs[xBase + 1u] = 1u;         // instance_count
        gIdxArgs[xBase + 2u] = i * 6u;     // first_index
        gIdxArgs[xBase + 3u] = 0u;         // vertex_offset
        gIdxArgs[xBase + 4u] = 0u;         // first_instance
    }
}
"#;
    let vs_src = r#"
struct VSIn {
    float2 pos : POSITION;
    float4 col : COLOR0;
};
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut main(VSIn i) {
    VSOut o;
    o.pos = float4(i.pos, 0.5, 1.0);
    o.col = i.col;
    return o;
}
"#;
    let ps_src = r#"
float4 main(float4 pos : SV_Position, float4 col : COLOR0) : SV_Target {
    return col;
}
"#;

    let (cs_spv, cs_bindings) = compile_hlsl_opt("e546_cs_icount", cs_src, "main", "cs_6_6", 0);
    let (vs_spv, _) = compile_hlsl_opt("e546_vs_icount", vs_src, "main", "vs_6_6", 0);
    let (ps_spv, _) = compile_hlsl_opt(
        "e546_ps_icount",
        ps_src,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_cfg = find_binding(&cs_bindings, 2, 0, 0);
    let b_draw_args = find_binding(&cs_bindings, 4, 0, 0);
    let b_idx_args = find_binding(&cs_bindings, 4, 1, 0);
    let b_cnt = find_binding(&cs_bindings, 4, 2, 0);

    let draw_args_bytes = (MAX_COUNT * 16) as u64;
    let idx_args_bytes = (MAX_COUNT * 20) as u64;
    let cnt_bytes = 16u64;

    let resources = vec![
        make_tex2d_spec(
            RT_OUT,
            RT_W,
            RT_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(VB_NONIDX, vb_nonidx.len() as u64, true, false),
        make_buffer_spec(VB_IDX, vb_idx.len() as u64, true, false),
        make_buffer_spec(IB_IDX, ib_idx.len() as u64, true, false),
        make_buffer_spec(ARG_DRAW, draw_args_bytes, false, false),
        make_buffer_spec(ARG_DRAW_IDX, idx_args_bytes, false, false),
        make_buffer_spec(CNT_BUF, cnt_bytes, false, false),
        make_buffer_spec(CFG_THREE, cfg_three.len() as u64, true, false),
        make_buffer_spec(CFG_ZERO, cfg_zero.len() as u64, true, false),
        make_buffer_spec(RB_DRAW_3, rb_size as u64, false, true),
        make_buffer_spec(RB_DRAW_0, rb_size as u64, false, true),
        make_buffer_spec(RB_IDX_3, rb_size as u64, false, true),
        make_buffer_spec(RB_IDX_0, rb_size as u64, false, true),
    ];

    let gfx_pso = default_gfx_pso(
        PSO_GFX,
        vs_spv,
        Some(ps_spv),
        Vec::new(),
        pos_col_vs_inputs(),
        pos_col_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    let cs_pso = D3d12ExecComputePsoSpec {
        id: PSO_CS_WRITE,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    };

    let bindings_three = vec![
        storage_slot(SHADER_STAGE_COMPUTE_BIT, b_cfg, 2, CFG_THREE, 16),
        storage_slot(
            SHADER_STAGE_COMPUTE_BIT,
            b_draw_args,
            4,
            ARG_DRAW,
            draw_args_bytes,
        ),
        storage_slot(
            SHADER_STAGE_COMPUTE_BIT,
            b_idx_args,
            4,
            ARG_DRAW_IDX,
            idx_args_bytes,
        ),
        storage_slot(SHADER_STAGE_COMPUTE_BIT, b_cnt, 4, CNT_BUF, cnt_bytes),
    ];
    let bindings_zero = vec![
        storage_slot(SHADER_STAGE_COMPUTE_BIT, b_cfg, 2, CFG_ZERO, 16),
        storage_slot(
            SHADER_STAGE_COMPUTE_BIT,
            b_draw_args,
            4,
            ARG_DRAW,
            draw_args_bytes,
        ),
        storage_slot(
            SHADER_STAGE_COMPUTE_BIT,
            b_idx_args,
            4,
            ARG_DRAW_IDX,
            idx_args_bytes,
        ),
        storage_slot(SHADER_STAGE_COMPUTE_BIT, b_cnt, 4, CNT_BUF, cnt_bytes),
    ];

    let vp = vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]];
    let sc = vec![[0, 0, RT_W as i32, RT_H as i32]];

    let cmds = vec![
        // Phase 1: compute writes 6 valid records and count = 3 into device-local CNT_BUF.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_WRITE,
            bindings: bindings_three,
            x: 1,
            y: 1,
            z: 1,
        },
        // Pass 1A: DrawIndirect with count = 3 / max_count = 6.
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_OUT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(RT_OUT)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vp.clone()),
        D3d12ExecCommand::SetScissors(sc.clone()),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_NONIDX, 0, 24)],
        },
        D3d12ExecCommand::DrawIndirect {
            pso_id: PSO_GFX,
            bindings: Vec::new(),
            arg_buf_id: ARG_DRAW,
            arg_offset: 0,
            count_buf_id: Some(CNT_BUF),
            count_offset: 0,
            max_count: MAX_COUNT,
            stride: 16,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_DRAW_3,
            dst_offset: 0,
            row_pitch,
            width: RT_W,
            height: RT_H,
            src_tex_id: RT_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Pass 1B: DrawIndexedIndirect with count = 3 / max_count = 6.
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_OUT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(RT_OUT)],
            dsv: None,
        },
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_IDX, 0, 24)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((IB_IDX, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::DrawIndexedIndirect {
            pso_id: PSO_GFX,
            bindings: Vec::new(),
            arg_buf_id: ARG_DRAW_IDX,
            arg_offset: 0,
            count_buf_id: Some(CNT_BUF),
            count_offset: 0,
            max_count: MAX_COUNT,
            stride: 20,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_IDX_3,
            dst_offset: 0,
            row_pitch,
            width: RT_W,
            height: RT_H,
            src_tex_id: RT_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Phase 2: compute overwrites the same CNT_BUF with count = 0 (all 6 args remain valid).
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_WRITE,
            bindings: bindings_zero,
            x: 1,
            y: 1,
            z: 1,
        },
        // Pass 2A: DrawIndirect with count = 0.
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_OUT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(RT_OUT)],
            dsv: None,
        },
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_NONIDX, 0, 24)],
        },
        D3d12ExecCommand::DrawIndirect {
            pso_id: PSO_GFX,
            bindings: Vec::new(),
            arg_buf_id: ARG_DRAW,
            arg_offset: 0,
            count_buf_id: Some(CNT_BUF),
            count_offset: 0,
            max_count: MAX_COUNT,
            stride: 16,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_DRAW_0,
            dst_offset: 0,
            row_pitch,
            width: RT_W,
            height: RT_H,
            src_tex_id: RT_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Pass 2B: DrawIndexedIndirect with count = 0.
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_OUT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(RT_OUT)],
            dsv: None,
        },
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_IDX, 0, 24)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((IB_IDX, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::DrawIndexedIndirect {
            pso_id: PSO_GFX,
            bindings: Vec::new(),
            arg_buf_id: ARG_DRAW_IDX,
            arg_offset: 0,
            count_buf_id: Some(CNT_BUF),
            count_offset: 0,
            max_count: MAX_COUNT,
            stride: 20,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_IDX_0,
            dst_offset: 0,
            row_pitch,
            width: RT_W,
            height: RT_H,
            src_tex_id: RT_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let uploads: Vec<(u64, &[u8])> = vec![
        (VB_NONIDX, &vb_nonidx),
        (VB_IDX, &vb_idx),
        (IB_IDX, &ib_idx),
        (CFG_THREE, &cfg_three),
        (CFG_ZERO, &cfg_zero),
    ];
    let readback_targets = vec![
        (RB_DRAW_3, rb_size),
        (RB_DRAW_0, rb_size),
        (RB_IDX_3, rb_size),
        (RB_IDX_0, rb_size),
    ];

    let out = exec
        .execute_batch(
            &resources,
            &uploads,
            &readback_targets,
            &[gfx_pso],
            &[cs_pso],
            &cmds,
            None,
        )
        .expect("execute_batch indirect_count");

    let draw3 = find_rb(&out.readback_buffers, RB_DRAW_3);
    let idx3 = find_rb(&out.readback_buffers, RB_IDX_3);
    let draw0 = find_rb(&out.readback_buffers, RB_DRAW_0);
    let idx0 = find_rb(&out.readback_buffers, RB_IDX_0);

    for (pass_name, buf) in [
        ("DrawIndirect(count=3)", draw3),
        ("DrawIndexedIndirect(count=3)", idx3),
    ] {
        for (i, &col) in band_colors.iter().enumerate() {
            let expected = if i < 3 { col } else { bg_u8 };
            for x in [
                i as u32 * BAND_W + 2,
                i as u32 * BAND_W + 8,
                i as u32 * BAND_W + 13,
            ] {
                for y in [4u32, 16, 27] {
                    let px = read_rgba8_px(buf, row_pitch, x, y);
                    assert_rgba_near(px, expected, 1, &format!("{pass_name} band={i} ({x},{y})"));
                }
            }
        }
    }

    for (pass_name, buf) in [
        ("DrawIndirect(count=0)", draw0),
        ("DrawIndexedIndirect(count=0)", idx0),
    ] {
        for y in 0..RT_H {
            for x in 0..RT_W {
                let px = read_rgba8_px(buf, row_pitch, x, y);
                assert_rgba_near(px, bg_u8, 1, &format!("{pass_name} ({x},{y})"));
            }
        }
    }

    eprintln!(
        "[entry546] indirect_count OK on `{}`: draw3=3/6 idx3=3/6 draw0=0/6 idx0=0/6",
        caps.device_name
    );

    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    assert_zero_leaks(&mut exec, &all_ids);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry546_dual_source_blend_and_msaa4x_alpha_to_coverage_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("dualsrc_a2c") else {
        return;
    };

    let mut resources = Vec::new();
    let mut gfx_psos = Vec::new();
    let mut uploads_owned: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut cmds = Vec::new();
    let mut readback_targets = Vec::new();

    // --- Subtest A: Dual-Source Blending ---
    const DS_W: u32 = 32;
    const DS_H: u32 = 32;
    let ds_pitch = align_up_u32(DS_W * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let ds_rb_size = (ds_pitch * DS_H) as usize;
    const RT_DS: u64 = 546_200;
    const RB_DS: u64 = 546_201;
    const PSO_DS: u64 = 546_210;

    let ds_bg_u8: [u8; 4] = [100, 160, 220, 255];
    let ds_bg_f32: [f32; 4] = ds_bg_u8.map(|c| c as f32 / 255.0);
    let ds_src0: [f32; 4] = [0.20, 0.40, 0.15, 0.50];
    let ds_src1: [f32; 4] = [0.25, 0.50, 0.75, 1.00];

    let vs_fs_src = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);
    return float4(p, 0.5, 1.0);
}
"#;
    let (vs_fs_spv, _) = compile_hlsl_opt("e546_vs_fs", vs_fs_src, "main", "vs_6_6", 0);

    if caps.dual_src_blend {
        let ps_ds_src = r#"
struct PSOut {
    float4 col0 : SV_Target0;
    float4 col1 : SV_Target1;
};
PSOut main(float4 pos : SV_Position) {
    PSOut o;
    o.col0 = float4(0.20, 0.40, 0.15, 0.50);
    o.col1 = float4(0.25, 0.50, 0.75, 1.00);
    return o;
}
"#;
        let (ps_ds_spv, _) = compile_hlsl_opt(
            "e546_ps_dualsrc",
            ps_ds_src,
            "main",
            "ps_6_6",
            PS_SPIRV_BINDING_OFFSET,
        );
        let mut pso_ds = default_gfx_pso(
            PSO_DS,
            vs_fs_spv.clone(),
            Some(ps_ds_spv),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
        );
        pso_ds.blend_enable[0] = true;
        pso_ds.src_blend[0] = D3D12_BLEND_ONE;
        pso_ds.dst_blend[0] = D3D12_BLEND_INV_SRC1_COLOR;
        pso_ds.blend_op[0] = D3D12_BLEND_OP_ADD;
        pso_ds.src_blend_alpha[0] = D3D12_BLEND_ONE;
        pso_ds.dst_blend_alpha[0] = D3D12_BLEND_INV_SRC1_ALPHA;
        pso_ds.blend_op_alpha[0] = D3D12_BLEND_OP_ADD;
        gfx_psos.push(pso_ds);

        resources.push(make_tex2d_spec(
            RT_DS,
            DS_W,
            DS_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ));
        resources.push(make_buffer_spec(RB_DS, ds_rb_size as u64, false, true));
        readback_targets.push((RB_DS, ds_rb_size));

        cmds.extend([
            D3d12ExecCommand::ClearRtv {
                resource_id: RT_DS,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: ds_bg_f32,
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![full_rtv(RT_DS)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, DS_W as f32, DS_H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, DS_W as i32, DS_H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_DS,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_DS,
                dst_offset: 0,
                row_pitch: ds_pitch,
                width: DS_W,
                height: DS_H,
                src_tex_id: RT_DS,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
    } else {
        eprintln!(
            "[entry546 skip] dual_src subtest: `{}` lacks dualSrcBlend",
            caps.device_name
        );
    }

    // --- Subtest B: 4x MSAA Alpha-to-Coverage ---
    const A2C_W: u32 = 80;
    const A2C_H: u32 = 32;
    const A2C_BAND_W: u32 = 16;
    let a2c_pitch = align_up_u32(A2C_W * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let a2c_rb_size = (a2c_pitch * A2C_H) as usize;
    const RT_A2C_MS: u64 = 546_220;
    const RT_A2C_RES: u64 = 546_221;
    const VB_A2C: u64 = 546_222;
    const RB_A2C: u64 = 546_223;
    const PSO_A2C: u64 = 546_230;

    let a2c_bg_u8: [u8; 4] = [20, 40, 200, 255];
    let a2c_bg_f32: [f32; 4] = a2c_bg_u8.map(|c| c as f32 / 255.0);
    let a2c_fg_rgb_u8: [u8; 3] = [220, 200, 40];
    let a2c_fg_rgb_f32: [f32; 3] = a2c_fg_rgb_u8.map(|c| c as f32 / 255.0);
    let alphas: [f32; 5] = [0.0, 0.25, 0.50, 0.75, 1.0];

    let mut vb_a2c = Vec::new();
    for (i, &alpha) in alphas.iter().enumerate() {
        let x0 = (i as u32 * A2C_BAND_W) as f32;
        let x1 = ((i as u32 + 1) * A2C_BAND_W) as f32;
        push_band_quad_verts(
            &mut vb_a2c,
            [x0, x1, 0.0, A2C_H as f32],
            [A2C_W as f32, A2C_H as f32],
            [
                a2c_fg_rgb_f32[0],
                a2c_fg_rgb_f32[1],
                a2c_fg_rgb_f32[2],
                alpha,
            ],
        );
    }

    let vs_a2c_src = r#"
struct VSIn {
    float2 pos : POSITION;
    float4 col : COLOR0;
};
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut main(VSIn i) {
    VSOut o;
    o.pos = float4(i.pos, 0.5, 1.0);
    o.col = i.col;
    return o;
}
"#;
    let ps_a2c_src = r#"
float4 main(float4 pos : SV_Position, float4 col : COLOR0) : SV_Target {
    return col;
}
"#;
    let (vs_a2c_spv, _) = compile_hlsl_opt("e546_vs_a2c", vs_a2c_src, "main", "vs_6_6", 0);
    let (ps_a2c_spv, _) = compile_hlsl_opt(
        "e546_ps_a2c",
        ps_a2c_src,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let mut pso_a2c = default_gfx_pso(
        PSO_A2C,
        vs_a2c_spv,
        Some(ps_a2c_spv),
        Vec::new(),
        pos_col_vs_inputs(),
        pos_col_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    )
    .with_alpha_to_coverage(true);
    pso_a2c.sample_count = 4;
    gfx_psos.push(pso_a2c);

    resources.push(make_tex2d_msaa_spec(
        RT_A2C_MS,
        A2C_W,
        A2C_H,
        4,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    ));
    resources.push(make_tex2d_spec(
        RT_A2C_RES,
        A2C_W,
        A2C_H,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
        true,
    ));
    resources.push(make_buffer_spec(VB_A2C, vb_a2c.len() as u64, true, false));
    resources.push(make_buffer_spec(RB_A2C, a2c_rb_size as u64, false, true));
    uploads_owned.push((VB_A2C, vb_a2c));
    readback_targets.push((RB_A2C, a2c_rb_size));

    cmds.extend([
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_A2C_MS,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: a2c_bg_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(RT_A2C_MS)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, A2C_W as f32, A2C_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, A2C_W as i32, A2C_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_A2C, 0, 24)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_A2C,
            bindings: Vec::new(),
            vertex_count: (alphas.len() * 6) as u32,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResolveSubresource {
            dst_id: RT_A2C_RES,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: RT_A2C_MS,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [A2C_W, A2C_H],
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_A2C,
            dst_offset: 0,
            row_pitch: a2c_pitch,
            width: A2C_W,
            height: A2C_H,
            src_tex_id: RT_A2C_RES,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let uploads: Vec<(u64, &[u8])> = uploads_owned
        .iter()
        .map(|(id, b)| (*id, b.as_slice()))
        .collect();

    let out = exec
        .execute_batch(
            &resources,
            &uploads,
            &readback_targets,
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch dualsrc_a2c");

    if caps.dual_src_blend {
        let ds_buf = find_rb(&out.readback_buffers, RB_DS);
        let expected_ds: [u8; 4] = [0, 1, 2, 3].map(|ch| {
            let v = (ds_src0[ch] + ds_bg_f32[ch] * (1.0 - ds_src1[ch])).clamp(0.0, 1.0);
            (v * 255.0).round() as u8
        });
        for y in [4u32, 16, 27] {
            for x in [4u32, 16, 27] {
                let px = read_rgba8_px(ds_buf, ds_pitch, x, y);
                assert_rgba_near(px, expected_ds, 2, &format!("dual_src ({x},{y})"));
            }
        }
        eprintln!(
            "[entry546] dual_src OK on `{}`: expected={expected_ds:?} sample={:?}",
            caps.device_name,
            read_rgba8_px(ds_buf, ds_pitch, 16, 16)
        );
    }

    let a2c_buf = find_rb(&out.readback_buffers, RB_A2C);
    let bg_r = a2c_bg_u8[0] as f32;
    let fg_r = a2c_fg_rgb_u8[0] as f32;
    let mut avg_cov = [0.0f32; 5];
    for (i, cov_slot) in avg_cov.iter_mut().enumerate() {
        let x_start = i as u32 * A2C_BAND_W + 4;
        let x_end = i as u32 * A2C_BAND_W + 12;
        let mut sum = 0.0f32;
        let mut count = 0u32;
        for y in 8..24 {
            for x in x_start..x_end {
                let px = read_rgba8_px(a2c_buf, a2c_pitch, x, y);
                if i == 0 {
                    assert_rgba_near(px, a2c_bg_u8, 1, &format!("a2c band0 ({x},{y})"));
                } else if i == 4 {
                    assert_rgba_near(
                        px,
                        [a2c_fg_rgb_u8[0], a2c_fg_rgb_u8[1], a2c_fg_rgb_u8[2], 255],
                        1,
                        &format!("a2c band4 ({x},{y})"),
                    );
                }
                sum += ((px[0] as f32 - bg_r) / (fg_r - bg_r)).clamp(0.0, 1.0);
                count += 1;
            }
        }
        *cov_slot = sum / count as f32;
    }

    assert!(
        avg_cov[0] <= 0.01,
        "a2c alpha=0.0 must be 0% coverage: {avg_cov:?}"
    );
    assert!(
        avg_cov[4] >= 0.99,
        "a2c alpha=1.0 must be 100% coverage: {avg_cov:?}"
    );
    for i in 0..4 {
        assert!(
            avg_cov[i] <= avg_cov[i + 1] + 1e-4,
            "a2c coverage must be monotonically non-decreasing: band {i} ({}) > band {} ({}): {avg_cov:?}",
            avg_cov[i],
            i + 1,
            avg_cov[i + 1]
        );
    }
    assert!(
        avg_cov[2] > 0.15 && avg_cov[2] < 0.85,
        "a2c alpha=0.50 should have partial coverage: {avg_cov:?}"
    );
    eprintln!(
        "[entry546] msaa4x_a2c OK on `{}`: cov={avg_cov:?}",
        caps.device_name
    );

    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    assert_zero_leaks(&mut exec, &all_ids);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry546_depth_bounds_test_and_blend_factor_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("depth_bounds_blend_factor") else {
        return;
    };

    let mut resources = Vec::new();
    let mut gfx_psos = Vec::new();
    let mut uploads_owned: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut cmds = Vec::new();
    let mut readback_targets = Vec::new();

    // --- Subtest A: Dynamic SetBlendFactor without PSO recreation ---
    const BF_W: u32 = 64;
    const BF_H: u32 = 32;
    let bf_pitch = align_up_u32(BF_W * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let bf_rb_size = (bf_pitch * BF_H) as usize;
    const RT_BF: u64 = 546_300;
    const RB_BF: u64 = 546_301;
    const PSO_BF: u64 = 546_310;

    let bf_bg_u8: [u8; 4] = [220, 60, 40, 255];
    let bf_bg_f32: [f32; 4] = bf_bg_u8.map(|c| c as f32 / 255.0);
    let bf_src_u8: [u8; 4] = [20, 240, 200, 255];
    let bf_src_f32: [f32; 4] = bf_src_u8.map(|c| c as f32 / 255.0);
    let bf_f1: [f32; 4] = [0.25, 0.50, 0.75, 1.0];
    let bf_f2: [f32; 4] = [0.80, 0.20, 0.10, 1.0];

    let vs_fs_src = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);
    return float4(p, 0.5, 1.0);
}
"#;
    let ps_bf_src = format!(
        r#"
float4 main(float4 pos : SV_Position) : SV_Target {{
    return float4({:.8}, {:.8}, {:.8}, {:.8});
}}
"#,
        bf_src_f32[0], bf_src_f32[1], bf_src_f32[2], bf_src_f32[3]
    );
    let (vs_fs_spv, _) = compile_hlsl_opt("e546_vs_fs_bf", vs_fs_src, "main", "vs_6_6", 0);
    let (ps_bf_spv, _) = compile_hlsl_opt(
        "e546_ps_bf",
        &ps_bf_src,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let mut pso_bf = default_gfx_pso(
        PSO_BF,
        vs_fs_spv,
        Some(ps_bf_spv),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    pso_bf.blend_enable[0] = true;
    pso_bf.src_blend[0] = D3D12_BLEND_BLEND_FACTOR;
    pso_bf.dst_blend[0] = D3D12_BLEND_INV_BLEND_FACTOR;
    pso_bf.blend_op[0] = D3D12_BLEND_OP_ADD;
    pso_bf.src_blend_alpha[0] = D3D12_BLEND_BLEND_FACTOR;
    pso_bf.dst_blend_alpha[0] = D3D12_BLEND_INV_BLEND_FACTOR;
    pso_bf.blend_op_alpha[0] = D3D12_BLEND_OP_ADD;
    gfx_psos.push(pso_bf);

    resources.push(make_tex2d_spec(
        RT_BF,
        BF_W,
        BF_H,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
        true,
    ));
    resources.push(make_buffer_spec(RB_BF, bf_rb_size as u64, false, true));
    readback_targets.push((RB_BF, bf_rb_size));

    cmds.extend([
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_BF,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bf_bg_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(RT_BF)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, BF_W as f32, BF_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        // First dynamic blend factor on left half.
        D3d12ExecCommand::SetBlendFactor(bf_f1),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 32, BF_H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_BF,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Second dynamic blend factor on right half (same PSO, same render pass).
        D3d12ExecCommand::SetBlendFactor(bf_f2),
        D3d12ExecCommand::SetScissors(vec![[32, 0, BF_W as i32, BF_H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_BF,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_BF,
            dst_offset: 0,
            row_pitch: bf_pitch,
            width: BF_W,
            height: BF_H,
            src_tex_id: RT_BF,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    // --- Subtest B: Dynamic SetDepthBounds ---
    const DB_W: u32 = 96;
    const DB_H: u32 = 32;
    let db_pitch = align_up_u32(DB_W * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let db_rb_size = (db_pitch * DB_H) as usize;
    const RT_DB: u64 = 546_320;
    const DS_DB: u64 = 546_321;
    const VB_DB: u64 = 546_322;
    const RB_DB: u64 = 546_323;
    const PSO_DB_SEED: u64 = 546_330;
    const PSO_DB_TEST: u64 = 546_331;

    if caps.depth_bounds {
        let mut vb_db = Vec::new();
        let depth_bands: [(f32, f32, f32); 3] =
            [(0.0, 32.0, 0.20), (32.0, 64.0, 0.50), (64.0, 96.0, 0.80)];
        for &(x0, x1, z) in &depth_bands {
            let nx0 = (x0 / DB_W as f32) * 2.0 - 1.0;
            let nx1 = (x1 / DB_W as f32) * 2.0 - 1.0;
            for p in [
                [nx0, -1.0],
                [nx1, -1.0],
                [nx1, 1.0],
                [nx0, -1.0],
                [nx1, 1.0],
                [nx0, 1.0],
            ] {
                push_f32s(&mut vb_db, &[p[0], p[1], z, 1.0, 1.0, 1.0]);
            }
        }
        // Fullscreen colored quads appended right after the 18 depth-seed vertices:
        // vert 18..24 = green, 24..30 = blue, 30..36 = red.
        for col in [
            [0.0f32, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [1.0, 0.0, 0.0, 1.0],
        ] {
            for p in [
                [-1.0f32, -1.0],
                [1.0, -1.0],
                [1.0, 1.0],
                [-1.0, -1.0],
                [1.0, 1.0],
                [-1.0, 1.0],
            ] {
                push_f32s(&mut vb_db, &[p[0], p[1], col[0], col[1], col[2], col[3]]);
            }
        }

        let vs_seed_src = r#"
struct VSIn {
    float2 pos : POSITION;
    float4 col : COLOR0;
};
float4 main(VSIn i) : SV_Position {
    return float4(i.pos, i.col.r, 1.0);
}
"#;
        let vs_col_src = r#"
struct VSIn {
    float2 pos : POSITION;
    float4 col : COLOR0;
};
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut main(VSIn i) {
    VSOut o;
    o.pos = float4(i.pos, 0.5, 1.0);
    o.col = i.col;
    return o;
}
"#;
        let ps_col_src = r#"
float4 main(float4 pos : SV_Position, float4 col : COLOR0) : SV_Target {
    return col;
}
"#;
        let (vs_seed_spv, _) =
            compile_hlsl_opt("e546_vs_db_seed", vs_seed_src, "main", "vs_6_6", 0);
        let (vs_col_spv, _) = compile_hlsl_opt("e546_vs_db_col", vs_col_src, "main", "vs_6_6", 0);
        let (ps_col_spv, _) = compile_hlsl_opt(
            "e546_ps_db_col",
            ps_col_src,
            "main",
            "ps_6_6",
            PS_SPIRV_BINDING_OFFSET,
        );

        let mut pso_seed = default_gfx_pso(
            PSO_DB_SEED,
            vs_seed_spv,
            Some(ps_col_spv.clone()),
            Vec::new(),
            pos_col_vs_inputs(),
            pos_col_elements(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_D32_FLOAT,
        );
        pso_seed.depth_enable = true;
        pso_seed.depth_write = true;
        pso_seed.depth_func = D3D12_COMPARISON_FUNC_ALWAYS;
        pso_seed.write_mask[0] = 0;

        let mut pso_test = default_gfx_pso(
            PSO_DB_TEST,
            vs_col_spv,
            Some(ps_col_spv),
            Vec::new(),
            pos_col_vs_inputs(),
            pos_col_elements(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_D32_FLOAT,
        )
        .with_depth_bounds_test(true);
        pso_test.depth_enable = true;
        pso_test.depth_write = false;
        pso_test.depth_func = D3D12_COMPARISON_FUNC_ALWAYS;

        gfx_psos.push(pso_seed);
        gfx_psos.push(pso_test);

        resources.push(make_tex2d_spec(
            RT_DB,
            DB_W,
            DB_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ));
        resources.push(make_tex2d_spec(
            DS_DB,
            DB_W,
            DB_H,
            1,
            DXGI_FORMAT_D32_FLOAT,
            true,
            false,
        ));
        resources.push(make_buffer_spec(VB_DB, vb_db.len() as u64, true, false));
        resources.push(make_buffer_spec(RB_DB, db_rb_size as u64, false, true));
        uploads_owned.push((VB_DB, vb_db));
        readback_targets.push((RB_DB, db_rb_size));

        cmds.extend([
            D3d12ExecCommand::ClearRtv {
                resource_id: RT_DB,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::ClearDsv {
                resource_id: DS_DB,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: D3D12_CLEAR_FLAG_DEPTH,
                depth: 1.0,
                stencil: 0,
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![full_rtv(RT_DB)],
                dsv: Some(full_rtv(DS_DB)),
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, DB_W as f32, DB_H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, DB_W as i32, DB_H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(VB_DB, 0, 24)],
            },
            // Seed depth bands: z = 0.20, 0.50, 0.80.
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_DB_SEED,
                bindings: Vec::new(),
                vertex_count: 18,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            // Window [0.40, 0.60]: only middle band (z = 0.50) receives green.
            D3d12ExecCommand::SetDepthBounds {
                min: 0.40,
                max: 0.60,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_DB_TEST,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 18,
                first_instance: 0,
            },
            // Window [0.70, 0.90]: only right band (z = 0.80) receives blue.
            D3d12ExecCommand::SetDepthBounds {
                min: 0.70,
                max: 0.90,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_DB_TEST,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 24,
                first_instance: 0,
            },
            // Window [0.10, 0.30] on top half only: only left-top (z = 0.20) receives red.
            D3d12ExecCommand::SetDepthBounds {
                min: 0.10,
                max: 0.30,
            },
            D3d12ExecCommand::SetScissors(vec![[0, 0, DB_W as i32, (DB_H / 2) as i32]]),
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_DB_TEST,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 30,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_DB,
                dst_offset: 0,
                row_pitch: db_pitch,
                width: DB_W,
                height: DB_H,
                src_tex_id: RT_DB,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
    } else {
        eprintln!(
            "[entry546 skip] depth_bounds subtest: `{}` lacks depthBounds",
            caps.device_name
        );
    }

    let uploads: Vec<(u64, &[u8])> = uploads_owned
        .iter()
        .map(|(id, b)| (*id, b.as_slice()))
        .collect();

    let out = exec
        .execute_batch(
            &resources,
            &uploads,
            &readback_targets,
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch depth_bounds_blend_factor");

    // Verify dynamic SetBlendFactor.
    let bf_buf = find_rb(&out.readback_buffers, RB_BF);
    let expected_f1: [u8; 4] = [0, 1, 2, 3].map(|ch| {
        let v = (bf_src_f32[ch] * bf_f1[ch] + bf_bg_f32[ch] * (1.0 - bf_f1[ch])).clamp(0.0, 1.0);
        (v * 255.0).round() as u8
    });
    let expected_f2: [u8; 4] = [0, 1, 2, 3].map(|ch| {
        let v = (bf_src_f32[ch] * bf_f2[ch] + bf_bg_f32[ch] * (1.0 - bf_f2[ch])).clamp(0.0, 1.0);
        (v * 255.0).round() as u8
    });
    for y in [4u32, 16, 27] {
        for x in [4u32, 16, 27] {
            assert_rgba_near(
                read_rgba8_px(bf_buf, bf_pitch, x, y),
                expected_f1,
                2,
                &format!("blend_factor f1 ({x},{y})"),
            );
        }
        for x in [36u32, 48, 59] {
            assert_rgba_near(
                read_rgba8_px(bf_buf, bf_pitch, x, y),
                expected_f2,
                2,
                &format!("blend_factor f2 ({x},{y})"),
            );
        }
    }
    eprintln!(
        "[entry546] blend_factor OK on `{}`: f1={expected_f1:?} f2={expected_f2:?}",
        caps.device_name
    );

    if caps.depth_bounds {
        let db_buf = find_rb(&out.readback_buffers, RB_DB);
        let black = [0u8, 0, 0, 255];
        let red = [255u8, 0, 0, 255];
        let green = [0u8, 255, 0, 255];
        let blue = [0u8, 0, 255, 255];
        let cases = [
            ("left-top", 16u32, 8u32, red),
            ("left-bot", 16, 24, black),
            ("mid-top", 48, 8, green),
            ("mid-bot", 48, 24, green),
            ("right-top", 80, 8, blue),
            ("right-bot", 80, 24, blue),
        ];
        for (name, x, y, expected) in cases {
            let px = read_rgba8_px(db_buf, db_pitch, x, y);
            assert_rgba_near(px, expected, 1, &format!("depth_bounds {name} ({x},{y})"));
        }
        eprintln!("[entry546] depth_bounds OK on `{}`", caps.device_name);
    }

    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    assert_zero_leaks(&mut exec, &all_ids);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
