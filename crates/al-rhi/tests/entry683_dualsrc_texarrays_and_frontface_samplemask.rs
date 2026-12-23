//! Entry #683: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. Dual-source subpixel blending (`SrcBlend = ONE`, `DestBlend = INV_SRC1_COLOR`,
//!    `BlendOp = ADD` with `SV_Target0` pre-multiplied color and `SV_Target1` per-channel
//!    coverage mask) on a non-black cleared `64x64` `R8G8B8A8_UNORM` target across two
//!    non-overlapping quads, verifying exact per-channel blended RGBA (`max_diff <= 1`) and
//!    untouched cleared background pixels.
//! 2. `Texture2DArray` (4 slices, `16x16`) + `Texture1DArray` (2 slices, `16` wide) + typed
//!    `Buffer<float4>` SRV (`R32G32B32A32_FLOAT`, 16 elements) + typed `RWBuffer<uint>` UAV
//!    (`R32_UINT`): compute pass exercises `SampleLevel`, `GatherRed`, and `Load` across every
//!    slice and asserts word-for-word equality against a CPU reference (plus untouched sentinels).
//! 3. `SV_IsFrontFace` front/back winding (CW + CCW triangles in a single `CULL_NONE` draw)
//!    with exact green/magenta outputs (`max_diff = 0`), plus 4x MSAA `SampleMask = 0x5` partial
//!    coverage resolved to a single-sample target (`[120, 120, 120, 255]`, `max_diff <= 1`) with
//!    untouched border pixels.
//! 4. Asserts `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0
//!    recycled=(0, 0)` on teardown for all 3 tests on both adapters.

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
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D12_SRV_DIMENSION_TEXTURE1DARRAY: u32 = 3;
const D3D12_SRV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_INV_SRC1_COLOR: u32 = 17;
const D3D12_BLEND_INV_SRC1_ALPHA: u32 = 19;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x8;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x800;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

struct AdapterCaps {
    name: String,
    dual_src_blend: bool,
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry683")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry683_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry683 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        name: info.device_name.clone(),
        dual_src_blend: vk_dev.supports_dual_src_blend(),
    };
    eprintln!(
        "[entry683] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} dual_src={}",
        caps.name, info.vendor_id, info.device_id, caps.dual_src_blend,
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

fn make_rtv_msaa_spec(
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

fn make_tex_array_spec(
    id: u64,
    dimension: u32,
    width: u32,
    height: u32,
    array_size: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension,
            width,
            height,
            depth_or_array_size: array_size,
            mip_levels: 1,
            sample_count: 1,
            dxgi_format,
            is_depth: false,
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
        dsv_format: 0,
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
        "[entry683 leaks] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
        .1
        .as_slice()
}

fn read_rgba(buf: &[u8], row_pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * row_pitch + x as usize * 4;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

fn assert_rgba_near(actual: [u8; 4], expected: [u8; 4], tol: u8, ctx: &str) {
    for c in 0..4 {
        let diff = actual[c].abs_diff(expected[c]);
        assert!(
            diff <= tol,
            "{ctx}: channel {c} mismatch actual={actual:?} expected={expected:?} diff={diff} tol={tol}"
        );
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

fn push_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_px_quad_pos_col01(
    out: &mut Vec<u8>,
    rect: [f32; 4],
    w: f32,
    h: f32,
    col0: [f32; 4],
    col1: [f32; 4],
) {
    let [x0, y0, x1, y1] = rect;
    let nx0 = (x0 / w) * 2.0 - 1.0;
    let nx1 = (x1 / w) * 2.0 - 1.0;
    let ny0 = 1.0 - (y0 / h) * 2.0;
    let ny1 = 1.0 - (y1 / h) * 2.0;
    let verts = [
        [nx0, ny0],
        [nx1, ny0],
        [nx0, ny1],
        [nx1, ny0],
        [nx1, ny1],
        [nx0, ny1],
    ];
    for [vx, vy] in verts {
        push_f32(out, vx);
        push_f32(out, vy);
        for c in col0 {
            push_f32(out, c);
        }
        for c in col1 {
            push_f32(out, c);
        }
    }
}

fn push_px_quad_pos2(out: &mut Vec<u8>, rect: [f32; 4], w: f32, h: f32) {
    let [x0, y0, x1, y1] = rect;
    let nx0 = (x0 / w) * 2.0 - 1.0;
    let nx1 = (x1 / w) * 2.0 - 1.0;
    let ny0 = 1.0 - (y0 / h) * 2.0;
    let ny1 = 1.0 - (y1 / h) * 2.0;
    let verts = [
        [nx0, ny0],
        [nx1, ny0],
        [nx0, ny1],
        [nx1, ny0],
        [nx1, ny1],
        [nx0, ny1],
    ];
    for [vx, vy] in verts {
        push_f32(out, vx);
        push_f32(out, vy);
    }
}

fn push_px_pos2(out: &mut Vec<u8>, x: f32, y: f32, w: f32, h: f32) {
    let nx = (x / w) * 2.0 - 1.0;
    let ny = 1.0 - (y / h) * 2.0;
    push_f32(out, nx);
    push_f32(out, ny);
}

#[test]
fn entry683_dualsrc_subpixel_blend_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("dualsrc") else {
        return;
    };
    assert!(
        caps.dual_src_blend,
        "adapter `{}` must advertise dualSrcBlend",
        caps.name
    );

    const W: u32 = 64;
    const H: u32 = 64;
    let row_pitch = aligned_pitch(W * 4);
    let rb_bytes = (row_pitch * H) as usize;

    const BG: [f32; 4] = [0.80, 0.60, 0.40, 1.00];
    let bg_u8: [u8; 4] = BG.map(|c| (c * 255.0).round() as u8);

    const Q1_RECT: [f32; 4] = [6.0, 12.0, 26.0, 52.0];
    const Q1_SRC0: [f32; 4] = [0.10, 0.35, 0.55, 0.40];
    const Q1_SRC1: [f32; 4] = [0.25, 0.50, 0.75, 1.00];

    const Q2_RECT: [f32; 4] = [38.0, 12.0, 58.0, 52.0];
    const Q2_SRC0: [f32; 4] = [0.70, 0.08, 0.50, 0.30];
    const Q2_SRC1: [f32; 4] = [0.80, 0.20, 0.50, 0.60];

    let blend_expected = |src0: [f32; 4], src1: [f32; 4]| -> [u8; 4] {
        let mut out = [0u8; 4];
        for c in 0..4 {
            let v = (src0[c] + (1.0 - src1[c]) * BG[c]).clamp(0.0, 1.0);
            out[c] = (v * 255.0).round() as u8;
        }
        out
    };
    let q1_exp = blend_expected(Q1_SRC0, Q1_SRC1);
    let q2_exp = blend_expected(Q2_SRC0, Q2_SRC1);

    let vs_hlsl = r#"
struct VSIn {
    float2 pos  : POSITION;
    float4 col0 : COLOR0;
    float4 col1 : COLOR1;
};
struct VSOut {
    float4 pos  : SV_Position;
    float4 col0 : COLOR0;
    float4 col1 : COLOR1;
};
VSOut main(VSIn v) {
    VSOut o;
    o.pos = float4(v.pos, 0.5, 1.0);
    o.col0 = v.col0;
    o.col1 = v.col1;
    return o;
}
"#;
    let ps_hlsl = r#"
struct PSIn {
    float4 pos  : SV_Position;
    float4 col0 : COLOR0;
    float4 col1 : COLOR1;
};
struct PSOut {
    float4 col0 : SV_Target0;
    float4 col1 : SV_Target1;
};
PSOut main(PSIn p) {
    PSOut o;
    o.col0 = p.col0;
    o.col1 = p.col1;
    return o;
}
"#;

    let (vs_spv, _) = compile_hlsl_opt("e683_ds_vs.hlsl", vs_hlsl, "main", "vs_6_6", 0);
    let (ps_spv, _) = compile_hlsl_opt(
        "e683_ds_ps.hlsl",
        ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let vs_inputs = vec![
        ("POSITION".to_owned(), 0, 0),
        ("COLOR".to_owned(), 0, 1),
        ("COLOR".to_owned(), 1, 2),
    ];
    let input_elements = vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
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
            aligned_byte_offset: 8,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "COLOR".to_owned(),
            semantic_index: 1,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 24,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];

    const PSO_DS: u64 = 683_100;
    let mut pso = make_base_gfx_pso(
        PSO_DS,
        vs_spv,
        Some(ps_spv),
        vs_inputs,
        input_elements,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    pso.blend_enable[0] = true;
    pso.src_blend[0] = D3D12_BLEND_ONE;
    pso.dst_blend[0] = D3D12_BLEND_INV_SRC1_COLOR;
    pso.blend_op[0] = D3D12_BLEND_OP_ADD;
    pso.src_blend_alpha[0] = D3D12_BLEND_ONE;
    pso.dst_blend_alpha[0] = D3D12_BLEND_INV_SRC1_ALPHA;
    pso.blend_op_alpha[0] = D3D12_BLEND_OP_ADD;

    let mut vb_data = Vec::with_capacity(12 * 40);
    push_px_quad_pos_col01(&mut vb_data, Q1_RECT, W as f32, H as f32, Q1_SRC0, Q1_SRC1);
    push_px_quad_pos_col01(&mut vb_data, Q2_RECT, W as f32, H as f32, Q2_SRC0, Q2_SRC1);

    const ID_VB: u64 = 683_1001;
    const ID_RT: u64 = 683_1002;
    const ID_RB: u64 = 683_1003;

    let resources = vec![
        make_buffer_spec(ID_VB, vb_data.len() as u64, true, false),
        make_rtv_spec(ID_RT, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_buffer_spec(ID_RB, rb_bytes as u64, false, true),
    ];

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: BG,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(ID_RT)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB, 0, 40)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DS,
            bindings: Vec::new(),
            vertex_count: 12,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB,
            dst_offset: 0,
            row_pitch,
            width: W,
            height: H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[(ID_VB, &vb_data)],
            &[(ID_RB, rb_bytes)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch dualsrc");

    let rb = find_rb(&out.readback_buffers, ID_RB);
    let mut checked_q1 = 0u32;
    let mut checked_q2 = 0u32;
    let mut checked_bg = 0u32;
    let mut max_diff = 0u8;

    for y in 0..H {
        for x in 0..W {
            let px = read_rgba(rb, row_pitch as usize, x, y);
            let in_q1 = (7..25).contains(&x) && (13..51).contains(&y);
            let in_q2 = (39..57).contains(&x) && (13..51).contains(&y);
            let near_q1 = (5..27).contains(&x) && (11..53).contains(&y);
            let near_q2 = (37..59).contains(&x) && (11..53).contains(&y);
            if in_q1 {
                for c in 0..4 {
                    max_diff = max_diff.max(px[c].abs_diff(q1_exp[c]));
                }
                assert_rgba_near(px, q1_exp, 1, &format!("dualsrc q1 ({x},{y})"));
                checked_q1 += 1;
            } else if in_q2 {
                for c in 0..4 {
                    max_diff = max_diff.max(px[c].abs_diff(q2_exp[c]));
                }
                assert_rgba_near(px, q2_exp, 1, &format!("dualsrc q2 ({x},{y})"));
                checked_q2 += 1;
            } else if !near_q1 && !near_q2 {
                for c in 0..4 {
                    max_diff = max_diff.max(px[c].abs_diff(bg_u8[c]));
                }
                assert_rgba_near(px, bg_u8, 1, &format!("dualsrc bg ({x},{y})"));
                checked_bg += 1;
            }
        }
    }

    assert!(checked_q1 == 18 * 38 && checked_q2 == 18 * 38 && checked_bg > 2000);
    eprintln!(
        "[entry683] dualsrc OK on `{}`: q1={q1_exp:?}({checked_q1}px) q2={q2_exp:?}({checked_q2}px) bg={bg_u8:?}({checked_bg}px) max_diff={max_diff}",
        caps.name
    );

    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    cleanup_and_assert_zero_leaks(&mut exec, &all_ids, "dualsrc");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry683_tex2d_array_tex1d_array_and_typed_buffers_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("texarrays_typedbuf") else {
        return;
    };

    const TEX2D_W: u32 = 16;
    const TEX2D_H: u32 = 16;
    const TEX2D_SLICES: u32 = 4;
    const TEX1D_W: u32 = 16;
    const TEX1D_SLICES: u32 = 2;
    const NUM_THREADS: u32 = 16;
    const WORDS_PER_THREAD: usize = 5;
    const SENTINEL_WORDS: usize = 4;
    const SENTINEL_VAL: u32 = 0xDEAD_BEEF;

    let pitch2d = aligned_pitch(TEX2D_W * 4);
    let pitch1d = aligned_pitch(TEX1D_W * 4);

    // Deterministic unique RGBA8 texels per (slice, x, y) for Texture2DArray.
    let tex2d_pixel = |slice: u32, x: u32, y: u32| -> [u8; 4] {
        let quad = ((y / 8) * 2 + (x / 8)) & 3;
        let r = ((slice * 48 + quad * 12 + (x & 7) * 2 + (y & 7)) & 0xFF) as u8;
        let g = ((slice * 32 + x * 11 + y * 5 + 17) & 0xFF) as u8;
        let b = ((slice * 64 + y * 13 + x * 3 + 29) & 0xFF) as u8;
        let a = 255u8;
        [r, g, b, a]
    };

    let mut tex2d_uploads: Vec<Vec<u8>> = Vec::with_capacity(TEX2D_SLICES as usize);
    for slice in 0..TEX2D_SLICES {
        let mut buf = vec![0u8; (pitch2d * TEX2D_H) as usize];
        for y in 0..TEX2D_H {
            for x in 0..TEX2D_W {
                let px = tex2d_pixel(slice, x, y);
                let off = (y * pitch2d + x * 4) as usize;
                buf[off..off + 4].copy_from_slice(&px);
            }
        }
        tex2d_uploads.push(buf);
    }

    // Deterministic unique RGBA8 texels per (slice, x) for Texture1DArray.
    let tex1d_pixel = |slice: u32, x: u32| -> [u8; 4] {
        let r = ((slice * 100 + x * 9 + 7) & 0xFF) as u8;
        let g = ((slice * 55 + x * 13 + 41) & 0xFF) as u8;
        let b = ((slice * 80 + x * 7 + 19) & 0xFF) as u8;
        let a = ((200 + slice * 20 + x * 2) & 0xFF) as u8;
        [r, g, b, a]
    };

    let mut tex1d_uploads: Vec<Vec<u8>> = Vec::with_capacity(TEX1D_SLICES as usize);
    for slice in 0..TEX1D_SLICES {
        let mut buf = vec![0u8; pitch1d as usize];
        for x in 0..TEX1D_W {
            let px = tex1d_pixel(slice, x);
            let off = (x * 4) as usize;
            buf[off..off + 4].copy_from_slice(&px);
        }
        tex1d_uploads.push(buf);
    }

    // Typed Buffer<float4> SRV (16 elements of exact integers encoded as f32).
    let srv_f4: Vec<[f32; 4]> = (0..NUM_THREADS)
        .map(|i| {
            [
                (i * 3 + 1) as f32,
                (i * 5 + 2) as f32,
                (i * 7 + 3) as f32,
                (i * 11 + 4) as f32,
            ]
        })
        .collect();
    let mut srv_bytes = Vec::with_capacity(srv_f4.len() * 16);
    for v in &srv_f4 {
        for c in v {
            push_f32(&mut srv_bytes, *c);
        }
    }

    let uav_words = NUM_THREADS as usize * WORDS_PER_THREAD + SENTINEL_WORDS;
    let uav_bytes_len = uav_words * 4;
    let mut uav_init = vec![0u8; uav_bytes_len];
    for s in 0..SENTINEL_WORDS {
        let off = (NUM_THREADS as usize * WORDS_PER_THREAD + s) * 4;
        uav_init[off..off + 4].copy_from_slice(&SENTINEL_VAL.to_le_bytes());
    }

    let pack_rgba_u32 = |px: [u8; 4]| -> u32 {
        u32::from(px[0])
            | (u32::from(px[1]) << 8)
            | (u32::from(px[2]) << 16)
            | (u32::from(px[3]) << 24)
    };

    let mut expected_words = vec![SENTINEL_VAL; uav_words];
    for i in 0..NUM_THREADS {
        let base = i as usize * WORDS_PER_THREAD;
        // 0: Texture2DArray.SampleLevel across all 4 slices.
        let s2 = i & 3u32;
        let sx = (i * 5 + 3) & 15u32;
        let sy = (i * 3 + 2) & 15u32;
        expected_words[base] = pack_rgba_u32(tex2d_pixel(s2, sx, sy));

        // 1: Texture2DArray.GatherRed across all 4 slices at exact boundary (gx+1)/16, (gy+1)/16.
        // HLSL GatherRed order: x=(0,1), y=(1,1), z=(1,0), w=(0,0).
        let gs = (i + 1u32) & 3u32;
        let gx = (i * 3 + 1) % 14u32;
        let gy = (i * 5 + 2) % 14u32;
        let g01 = tex2d_pixel(gs, gx, gy + 1)[0];
        let g11 = tex2d_pixel(gs, gx + 1, gy + 1)[0];
        let g10 = tex2d_pixel(gs, gx + 1, gy)[0];
        let g00 = tex2d_pixel(gs, gx, gy)[0];
        expected_words[base + 1] = pack_rgba_u32([g01, g11, g10, g00]);

        // 2: Texture1DArray.SampleLevel across both slices.
        let s1_samp = i & 1u32;
        let x1_samp = (i * 3 + 5) & 15u32;
        expected_words[base + 2] = pack_rgba_u32(tex1d_pixel(s1_samp, x1_samp));

        // 3: Texture1DArray.Load across both slices (alternating slice order from SampleLevel).
        let s1_load = (i >> 1) & 1u32;
        let x1_load = (15u32 - i) & 15u32;
        expected_words[base + 3] = pack_rgba_u32(tex1d_pixel(s1_load, x1_load));

        // 4: Typed Buffer<float4> SRV read.
        let v = srv_f4[i as usize];
        expected_words[base + 4] = (v[0].round() as u32)
            | ((v[1].round() as u32) << 8)
            | ((v[2].round() as u32) << 16)
            | ((v[3].round() as u32) << 24);
    }

    let cs_hlsl = r#"
Texture2DArray<float4> gTex2D : register(t0);
Texture1DArray<float4> gTex1D : register(t1);
Buffer<float4>         gBuf   : register(t2);
RWBuffer<uint>         gOut   : register(u0);
SamplerState           gSamp  : register(s0);

uint pack_unorm4(float4 v) {
    uint4 u = (uint4)round(saturate(v) * 255.0);
    return u.x | (u.y << 8) | (u.z << 16) | (u.w << 24);
}

[numthreads(16, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint i = dtid.x;
    uint base = i * 5u;

    uint s2 = i & 3u;
    uint sx = (i * 5u + 3u) & 15u;
    uint sy = (i * 3u + 2u) & 15u;
    float2 uv2 = float2((float(sx) + 0.5) / 16.0, (float(sy) + 0.5) / 16.0);
    float4 c2 = gTex2D.SampleLevel(gSamp, float3(uv2, float(s2)), 0.0);
    gOut[base + 0u] = pack_unorm4(c2);

    uint gs = (i + 1u) & 3u;
    uint gx = (i * 3u + 1u) % 14u;
    uint gy = (i * 5u + 2u) % 14u;
    float2 guv = float2(float(gx + 1u) / 16.0, float(gy + 1u) / 16.0);
    float4 gr = gTex2D.GatherRed(gSamp, float3(guv, float(gs)));
    gOut[base + 1u] = pack_unorm4(gr);

    uint s1_samp = i & 1u;
    uint x1_samp = (i * 3u + 5u) & 15u;
    float u1 = (float(x1_samp) + 0.5) / 16.0;
    float4 c1s = gTex1D.SampleLevel(gSamp, float2(u1, float(s1_samp)), 0.0);
    gOut[base + 2u] = pack_unorm4(c1s);

    uint s1_load = (i >> 1u) & 1u;
    uint x1_load = (15u - i) & 15u;
    float4 c1l = gTex1D.Load(int3(int(x1_load), int(s1_load), 0));
    gOut[base + 3u] = pack_unorm4(c1l);

    float4 bf = gBuf.Load(int(i));
    uint4 bu = (uint4)round(bf);
    gOut[base + 4u] = bu.x | (bu.y << 8) | (bu.z << 16) | (bu.w << 24);
}
"#;

    let (cs_spv, cs_bindings) = compile_hlsl_opt("e683_arr_cs.hlsl", cs_hlsl, "main", "cs_6_6", 0);
    let b_t2d = find_binding(&cs_bindings, 1, 0);
    let b_t1d = find_binding(&cs_bindings, 1, 1);
    let b_srv = find_binding(&cs_bindings, 12, 2);
    let b_uav = find_binding(&cs_bindings, 13, 0);
    let b_samp = find_binding(&cs_bindings, 3, 0);

    const PSO_CS: u64 = 683_200;
    let cs_pso = D3d12ExecComputePsoSpec {
        id: PSO_CS,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    };

    const ID_TEX2D: u64 = 683_2001;
    const ID_TEX1D: u64 = 683_2002;
    const ID_BUF_SRV: u64 = 683_2003;
    const ID_BUF_UAV: u64 = 683_2004;
    const ID_BUF_UAV_INIT: u64 = 683_2005;
    const ID_RB: u64 = 683_2006;
    const ID_UP2D_BASE: u64 = 683_2010;
    const ID_UP1D_BASE: u64 = 683_2020;

    let mut resources = vec![
        make_tex_array_spec(
            ID_TEX2D,
            3,
            TEX2D_W,
            TEX2D_H,
            TEX2D_SLICES,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        make_tex_array_spec(
            ID_TEX1D,
            2,
            TEX1D_W,
            1,
            TEX1D_SLICES,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        make_buffer_spec(ID_BUF_SRV, srv_bytes.len() as u64, true, false),
        make_buffer_spec(ID_BUF_UAV, uav_bytes_len as u64, false, false),
        make_buffer_spec(ID_BUF_UAV_INIT, uav_bytes_len as u64, true, false),
        make_buffer_spec(ID_RB, uav_bytes_len as u64, false, true),
    ];
    let mut uploads: Vec<(u64, &[u8])> =
        vec![(ID_BUF_SRV, &srv_bytes), (ID_BUF_UAV_INIT, &uav_init)];
    let mut cmds = Vec::new();

    for (s, data) in tex2d_uploads.iter().enumerate() {
        let up_id = ID_UP2D_BASE + s as u64;
        resources.push(make_buffer_spec(up_id, data.len() as u64, true, false));
        uploads.push((up_id, data.as_slice()));
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX2D,
            dst_mip: 0,
            dst_array_slice: s as u32,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: up_id,
            src_offset: 0,
            row_pitch: pitch2d,
            width: TEX2D_W,
            height: TEX2D_H,
            depth: 1,
        });
    }

    for (s, data) in tex1d_uploads.iter().enumerate() {
        let up_id = ID_UP1D_BASE + s as u64;
        resources.push(make_buffer_spec(up_id, data.len() as u64, true, false));
        uploads.push((up_id, data.as_slice()));
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX1D,
            dst_mip: 0,
            dst_array_slice: s as u32,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: up_id,
            src_offset: 0,
            row_pitch: pitch1d,
            width: TEX1D_W,
            height: 1,
            depth: 1,
        });
    }

    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: ID_BUF_UAV,
        dst_offset: 0,
        src_id: ID_BUF_UAV_INIT,
        src_offset: 0,
        num_bytes: uav_bytes_len as u64,
    });
    cmds.push(D3d12ExecCommand::ResourceBarrier {
        resource_id: ID_BUF_UAV,
        before: D3D12_RESOURCE_STATE_COPY_DEST,
        after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    });

    let dispatch_bindings = vec![
        D3d12ExecBoundSlot {
            spirv_binding: b_t2d.spirv_binding,
            kind: b_t2d.kind,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::TextureSrv {
                resource_id: ID_TEX2D,
                most_detailed_mip: 0,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                first_array_slice: 0,
                array_size: TEX2D_SLICES,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: b_t1d.spirv_binding,
            kind: b_t1d.kind,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::TextureSrv {
                resource_id: ID_TEX1D,
                most_detailed_mip: 0,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                view_dimension: D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
                shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                first_array_slice: 0,
                array_size: TEX1D_SLICES,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: b_srv.spirv_binding,
            kind: b_srv.kind,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::TexelBuffer {
                resource_id: ID_BUF_SRV,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                offset: 0,
                size: srv_bytes.len() as u64,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: b_uav.spirv_binding,
            kind: b_uav.kind,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::TexelBuffer {
                resource_id: ID_BUF_UAV,
                dxgi_format: DXGI_FORMAT_R32_UINT,
                offset: 0,
                size: uav_bytes_len as u64,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: b_samp.spirv_binding,
            kind: b_samp.kind,
            stages: SHADER_STAGE_COMPUTE_BIT,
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
                max_lod: 0.0,
            },
        },
    ];

    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: PSO_CS,
        bindings: dispatch_bindings,
        x: 1,
        y: 1,
        z: 1,
    });
    cmds.push(D3d12ExecCommand::ResourceBarrier {
        resource_id: ID_BUF_UAV,
        before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        after: D3D12_RESOURCE_STATE_COPY_SOURCE,
    });
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: ID_RB,
        dst_offset: 0,
        src_id: ID_BUF_UAV,
        src_offset: 0,
        num_bytes: uav_bytes_len as u64,
    });

    let out = exec
        .execute_batch(
            &resources,
            &uploads,
            &[(ID_RB, uav_bytes_len)],
            &[],
            &[cs_pso],
            &cmds,
            None,
        )
        .expect("execute_batch texarrays_typedbuf");

    let rb = find_rb(&out.readback_buffers, ID_RB);
    let actual_words: Vec<u32> = rb
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(actual_words.len(), expected_words.len());
    for (idx, (&act, &exp)) in actual_words.iter().zip(expected_words.iter()).enumerate() {
        assert_eq!(
            act,
            exp,
            "word[{idx}] (thread={}, field={}) mismatch: actual=0x{act:08x} expected=0x{exp:08x}",
            idx / WORDS_PER_THREAD,
            idx % WORDS_PER_THREAD
        );
    }

    eprintln!(
        "[entry683] texarrays_typedbuf OK on `{}`: tex2d_slices={TEX2D_SLICES} tex1d_slices={TEX1D_SLICES} srv_elems={NUM_THREADS} uav_words_exact={}/{} sentinels={SENTINEL_WORDS}",
        caps.name,
        actual_words.len() - SENTINEL_WORDS,
        NUM_THREADS as usize * WORDS_PER_THREAD
    );

    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    cleanup_and_assert_zero_leaks(&mut exec, &all_ids, "texarrays_typedbuf");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry683_is_front_face_and_msaa4x_sample_mask_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("frontface_samplemask") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    let row_pitch = aligned_pitch(W * 4);
    let rb_bytes = (row_pitch * H) as usize;

    // --- Part A: SV_IsFrontFace with CW and CCW triangles in a single CULL_NONE draw ---
    const FF_BG_U8: [u8; 4] = [16, 32, 64, 255];
    let ff_bg_f32: [f32; 4] = FF_BG_U8.map(|c| f32::from(c) / 255.0);
    const FF_FRONT_U8: [u8; 4] = [0, 255, 0, 255];
    const FF_BACK_U8: [u8; 4] = [255, 0, 255, 255];

    let vs_pos_hlsl = r#"
struct VSIn {
    float2 pos : POSITION;
};
float4 main(VSIn v) : SV_Position {
    return float4(v.pos, 0.5, 1.0);
}
"#;
    let ps_ff_hlsl = r#"
float4 main(float4 pos : SV_Position, bool is_front : SV_IsFrontFace) : SV_Target {
    return is_front ? float4(0.0, 1.0, 0.0, 1.0) : float4(1.0, 0.0, 1.0, 1.0);
}
"#;
    let ps_mask_hlsl = r#"
float4 main(float4 pos : SV_Position) : SV_Target {
    return float4(220.0 / 255.0, 200.0 / 255.0, 40.0 / 255.0, 1.0);
}
"#;

    let (vs_spv, _) = compile_hlsl_opt("e683_pos_vs.hlsl", vs_pos_hlsl, "main", "vs_6_6", 0);
    let (ps_ff_spv, _) = compile_hlsl_opt(
        "e683_ff_ps.hlsl",
        ps_ff_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_mask_spv, _) = compile_hlsl_opt(
        "e683_mask_ps.hlsl",
        ps_mask_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let pos_inputs = vec![("POSITION".to_owned(), 0, 0)];
    let pos_elems = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_owned(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];

    const PSO_FF: u64 = 683_300;
    const PSO_MASK: u64 = 683_301;

    let mut pso_ff = make_base_gfx_pso(
        PSO_FF,
        vs_spv.clone(),
        Some(ps_ff_spv),
        pos_inputs.clone(),
        pos_elems.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    pso_ff.cull_mode = D3D12_CULL_MODE_NONE;
    pso_ff.front_ccw = false;

    let mut pso_mask = make_base_gfx_pso(
        PSO_MASK,
        vs_spv,
        Some(ps_mask_spv),
        pos_inputs,
        pos_elems,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    pso_mask.sample_count = 4;
    exec.set_graphics_pso_sample_mask(PSO_MASK, Some(0x5));

    // Screen-space (+Y down):
    //   CW  triangle (front when front_ccw=false): (6,10) -> (28,10) -> (6,54)
    //   CCW triangle (back  when front_ccw=false): (36,10) -> (36,54) -> (58,10)
    let mut vb_ff = Vec::with_capacity(6 * 8);
    push_px_pos2(&mut vb_ff, 6.0, 10.0, W as f32, H as f32);
    push_px_pos2(&mut vb_ff, 28.0, 10.0, W as f32, H as f32);
    push_px_pos2(&mut vb_ff, 6.0, 54.0, W as f32, H as f32);
    push_px_pos2(&mut vb_ff, 36.0, 10.0, W as f32, H as f32);
    push_px_pos2(&mut vb_ff, 36.0, 54.0, W as f32, H as f32);
    push_px_pos2(&mut vb_ff, 58.0, 10.0, W as f32, H as f32);

    // --- Part B: 4x MSAA SampleMask = 0x5 ---
    const MS_BG_U8: [u8; 4] = [20, 40, 200, 255];
    let ms_bg_f32: [f32; 4] = MS_BG_U8.map(|c| f32::from(c) / 255.0);
    const MS_EXP_U8: [u8; 4] = [120, 120, 120, 255];
    let mut vb_mask = Vec::with_capacity(6 * 8);
    push_px_quad_pos2(&mut vb_mask, [16.0, 16.0, 48.0, 48.0], W as f32, H as f32);

    const ID_VB_FF: u64 = 683_3001;
    const ID_RT_FF: u64 = 683_3002;
    const ID_RB_FF: u64 = 683_3003;
    const ID_VB_MASK: u64 = 683_3004;
    const ID_RT_MS: u64 = 683_3005;
    const ID_RT_RES: u64 = 683_3006;
    const ID_RB_MASK: u64 = 683_3007;

    let resources = vec![
        make_buffer_spec(ID_VB_FF, vb_ff.len() as u64, true, false),
        make_rtv_spec(ID_RT_FF, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_buffer_spec(ID_RB_FF, rb_bytes as u64, false, true),
        make_buffer_spec(ID_VB_MASK, vb_mask.len() as u64, true, false),
        make_rtv_msaa_spec(ID_RT_MS, W, H, 4, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_rtv_spec(ID_RT_RES, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_buffer_spec(ID_RB_MASK, rb_bytes as u64, false, true),
    ];

    let cmds = vec![
        // Part A commands
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT_FF,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: ff_bg_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(ID_RT_FF)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB_FF, 0, 8)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_FF,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_FF,
            dst_offset: 0,
            row_pitch,
            width: W,
            height: H,
            src_tex_id: ID_RT_FF,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Part B commands
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT_MS,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: ms_bg_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(ID_RT_MS)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB_MASK, 0, 8)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_MASK,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResolveSubresource {
            dst_id: ID_RT_RES,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: ID_RT_MS,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_MASK,
            dst_offset: 0,
            row_pitch,
            width: W,
            height: H,
            src_tex_id: ID_RT_RES,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[(ID_VB_FF, &vb_ff), (ID_VB_MASK, &vb_mask)],
            &[(ID_RB_FF, rb_bytes), (ID_RB_MASK, rb_bytes)],
            &[pso_ff, pso_mask],
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch frontface_samplemask");

    // Verify Part A: exact front/back/background (max_diff = 0).
    let rb_ff = find_rb(&out.readback_buffers, ID_RB_FF);
    let mut front_px = 0u32;
    let mut back_px = 0u32;
    let mut ff_bg_px = 0u32;

    for y in 0..H {
        for x in 0..W {
            let px = read_rgba(rb_ff, row_pitch as usize, x, y);
            let pxf = x as f32 + 0.5;
            let pyf = y as f32 + 0.5;
            let in_left_tri = pxf > 8.0 && pyf > 12.0 && (pxf - 6.0) * 2.0 + (pyf - 10.0) < 40.0;
            let in_right_tri =
                pxf < 56.0 && pyf > 12.0 && (pxf - 36.0) * 2.0 + (pyf - 10.0) < 40.0 && pxf > 38.0;
            let in_left_box = (5..30).contains(&x) && (9..56).contains(&y);
            let in_right_box = (35..60).contains(&x) && (9..56).contains(&y);
            if in_left_tri {
                assert_rgba_near(px, FF_FRONT_U8, 0, &format!("frontface CW ({x},{y})"));
                front_px += 1;
            } else if in_right_tri {
                assert_rgba_near(px, FF_BACK_U8, 0, &format!("frontface CCW ({x},{y})"));
                back_px += 1;
            } else if !in_left_box && !in_right_box {
                assert_rgba_near(px, FF_BG_U8, 0, &format!("frontface bg ({x},{y})"));
                ff_bg_px += 1;
            }
        }
    }
    assert!(front_px > 250 && back_px > 250 && ff_bg_px > 1500);

    // Verify Part B: 4x MSAA SampleMask=0x5 resolved to exact 50/50 average.
    let rb_mask = find_rb(&out.readback_buffers, ID_RB_MASK);
    let mut mask_interior_px = 0u32;
    let mut mask_border_px = 0u32;
    let mut mask_max_diff = 0u8;

    for y in 0..H {
        for x in 0..W {
            let px = read_rgba(rb_mask, row_pitch as usize, x, y);
            let in_quad = (18..46).contains(&x) && (18..46).contains(&y);
            let near_quad = (14..50).contains(&x) && (14..50).contains(&y);
            if in_quad {
                for c in 0..4 {
                    mask_max_diff = mask_max_diff.max(px[c].abs_diff(MS_EXP_U8[c]));
                }
                assert_rgba_near(px, MS_EXP_U8, 1, &format!("samplemask interior ({x},{y})"));
                mask_interior_px += 1;
            } else if !near_quad {
                assert_rgba_near(px, MS_BG_U8, 0, &format!("samplemask border ({x},{y})"));
                mask_border_px += 1;
            }
        }
    }
    assert!(mask_interior_px == 28 * 28 && mask_border_px == 64 * 64 - 36 * 36);

    eprintln!(
        "[entry683] frontface_samplemask OK on `{}`: front_px={front_px} back_px={back_px} ff_bg_px={ff_bg_px} mask_interior_px={mask_interior_px} mask_border_px={mask_border_px} mask_max_diff={mask_max_diff}",
        caps.name
    );

    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    cleanup_and_assert_zero_leaks(&mut exec, &all_ids, "frontface_samplemask");
    let _ = std::fs::remove_dir_all(&cache_dir);
}
