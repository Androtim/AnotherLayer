//! Entry #623: Live dual-adapter GPU hardware verification (RTX 4060 Ti + WSL Lavapipe):
//! 1. HDR FP16 (`R16G16B16A16_FLOAT`) 4x MSAA Render + `ResolveSubresource` + Readback:
//!    Renders a diagonal triangle with >1.0 HDR radiance (`[2.5, 0.5, 0.25, 1.0]`) onto a
//!    `64x64` 4x MSAA FP16 target cleared to `[0.0, 0.0, 0.0, 1.0]`, resolves to a single-sample
//!    FP16 texture, decodes IEEE-754 half-floats, and confirms interior pixels keep ~2.5 (no
//!    clamping to 1.0) while diagonal edge pixels contain intermediate anti-aliased values.
//! 2. Instanced Vertex Buffer Step-Rates (`step_rate=1` and `step_rate=2`) + 256B CBV Ring:
//!    Draws 8 instances in one call with per-vertex geometry (`slot 0`), per-instance position
//!    and base color (`slot 1`, `step_rate=1`), and pair-shared accent (`slot 2`, `step_rate=2`).
//!    Then issues 4 consecutive draws bound to distinct 256-byte offsets in one shared CBV
//!    upload ring and checks exact distinct RGBA readback for each quadrant.
//! 3. Conditional Rendering (`SetPredication` with `EQUAL_ZERO` and `NOT_EQUAL_ZERO`):
//!    Tests both skip and draw cases for zero and non-zero predicate values, verifies clearing
//!    predication restores unconditional drawing, and confirms zero teardown leaks.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement,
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
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;

const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;
const D3D12_RESOURCE_STATE_RESOLVE_DEST: u32 = 0x0000_1000;
const D3D12_RESOURCE_STATE_RESOLVE_SOURCE: u32 = 0x0000_2000;
const D3D12_RESOURCE_STATE_PREDICATION: u32 = 0x0000_0200;

const D3D12_PREDICATION_OP_EQUAL_ZERO: u32 = 0;
const D3D12_PREDICATION_OP_NOT_EQUAL_ZERO: u32 = 1;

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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry623")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry623_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct AdapterCaps {
    device_name: String,
    conditional_rendering: bool,
    vertex_divisor: bool,
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry623 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        conditional_rendering: vk_dev.supports_conditional_rendering(),
        vertex_divisor: vk_dev.supports_vertex_attribute_divisor(),
    };
    eprintln!(
        "[entry623] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} discrete={} cond_render={} vtx_divisor={}",
        info.device_name,
        info.vendor_id,
        info.device_id,
        info.is_discrete,
        caps.conditional_rendering,
        caps.vertex_divisor,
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

fn make_tex2d_msaa_spec(
    id: u64,
    width: u32,
    height: u32,
    sample_count: u32,
    dxgi_format: u32,
    is_rtv: bool,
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
    sample_count: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv,
        bindings,
        vs_inputs: vec![("POSITION".to_string(), 0, 0)],
        input_elements: vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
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
        sample_count,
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

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x3FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3FF;
        let exp32 = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | exp32 | (m << 13));
    }
    if exp == 0x1F {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let exp32 = (exp + 112) << 23;
    f32::from_bits(sign | exp32 | (mant << 13))
}

fn read_f16_rgba(bytes: &[u8], row_pitch: usize, x: u32, y: u32) -> [f32; 4] {
    let off = y as usize * row_pitch + x as usize * 8;
    let mut out = [0.0f32; 4];
    for (i, slot) in out.iter_mut().enumerate() {
        let bits = u16::from_le_bytes([bytes[off + i * 2], bytes[off + i * 2 + 1]]);
        *slot = f16_to_f32(bits);
    }
    out
}

fn read_px(bytes: &[u8], row_pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * row_pitch + x as usize * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, bytes)| bytes.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn verts_to_bytes(verts: &[[f32; 3]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(verts.len() * 12);
    for v in verts {
        for c in v {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    out
}

fn vec4_to_bytes(vals: &[[f32; 4]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 16);
    for v in vals {
        for c in v {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    out
}

fn quad_verts(x0: f32, y0: f32, x1: f32, y1: f32) -> Vec<[f32; 3]> {
    vec![
        [x0, y0, 0.0],
        [x1, y0, 0.0],
        [x1, y1, 0.0],
        [x0, y0, 0.0],
        [x1, y1, 0.0],
        [x0, y1, 0.0],
    ]
}

fn assert_rgba_tol(actual: [u8; 4], expected: [u8; 4], tol: u8, label: &str) {
    for c in 0..4 {
        let diff = actual[c].abs_diff(expected[c]);
        assert!(
            diff <= tol,
            "{label}: channel {c} mismatch actual={actual:?} expected={expected:?} (tol={tol})"
        );
    }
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
        "[entry623 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={}",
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

#[test]
fn entry623_fp16_msaa_resolve_and_hdr_readback() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("fp16_msaa_resolve") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const VB_ID: u64 = 1;
    const MSAA_RT_ID: u64 = 2;
    const RESOLVE_ID: u64 = 3;
    const RB_ID: u64 = 4;
    const PSO_ID: u64 = 10;

    let vs_hlsl = r#"
struct VSIn { float3 pos : POSITION; };
struct PSIn { float4 pos : SV_POSITION; };
PSIn main(VSIn v) {
    PSIn o;
    o.pos = float4(v.pos, 1.0);
    return o;
}
"#;
    let ps_hlsl = r#"
float4 main() : SV_TARGET {
    return float4(2.5, 0.5, 0.25, 1.0);
}
"#;
    let (vs_spv, _vs_b) = compile_hlsl_opt("e623_msaa_vs.hlsl", vs_hlsl, "main", "vs_5_0", 0);
    let (ps_spv, _ps_b) = compile_hlsl_opt(
        "e623_msaa_ps.hlsl",
        ps_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let pso = default_gfx_pso(
        PSO_ID,
        vs_spv,
        Some(ps_spv),
        vec![],
        DXGI_FORMAT_R16G16B16A16_FLOAT,
        4,
    );

    // Diagonal triangle covering lower-left half (with diagonal edge across pixel centers).
    let tri = verts_to_bytes(&[[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, 1.0, 0.0]]);
    let pitch = aligned_pitch(W * 8);
    let rb_bytes = u64::from(pitch) * u64::from(H);

    let resources = [
        make_buffer_spec(VB_ID, tri.len() as u64, true, false),
        make_tex2d_msaa_spec(MSAA_RT_ID, W, H, 4, DXGI_FORMAT_R16G16B16A16_FLOAT, true),
        make_tex2d_spec(
            RESOLVE_ID,
            W,
            H,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_buffer_spec(RB_ID, rb_bytes, false, true),
    ];

    let cmds = [
        D3d12ExecCommand::ResourceBarrier {
            resource_id: MSAA_RT_ID,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_RENDER_TARGET,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: MSAA_RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: MSAA_RT_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_ID, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_ID,
            bindings: vec![],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: MSAA_RT_ID,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_RESOLVE_SOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: RESOLVE_ID,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_RESOLVE_DEST,
        },
        D3d12ExecCommand::ResolveSubresource {
            dst_id: RESOLVE_ID,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: MSAA_RT_ID,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: RESOLVE_ID,
            before: D3D12_RESOURCE_STATE_RESOLVE_DEST,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_ID,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: RESOLVE_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(VB_ID, tri.as_slice())],
            &[(RB_ID, rb_bytes as usize)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("entry623 fp16_msaa_resolve batch");
    assert_eq!(batch.draw_calls, 1);

    let img = find_rb(&batch.readback_buffers, RB_ID);
    let rp = pitch as usize;

    // Scan entire resolved image for HDR interior, cleared background, and anti-aliased edge pixels.
    let mut interior_count = 0u32;
    let mut background_count = 0u32;
    let mut aa_edge_count = 0u32;
    let mut sample_aa_r = Vec::new();

    for y in 0..H {
        for x in 0..W {
            let px = read_f16_rgba(img, rp, x, y);
            let r = px[0];
            if (r - 2.5).abs() < 0.05 {
                assert!(
                    (px[1] - 0.5).abs() < 0.05,
                    "interior G mismatch at ({x},{y}): {px:?}"
                );
                assert!(
                    (px[2] - 0.25).abs() < 0.05,
                    "interior B mismatch at ({x},{y}): {px:?}"
                );
                assert!(
                    (px[3] - 1.0).abs() < 0.05,
                    "interior A mismatch at ({x},{y}): {px:?}"
                );
                interior_count += 1;
            } else if r.abs() < 0.02 {
                assert!(px[1].abs() < 0.02, "bg G mismatch at ({x},{y}): {px:?}");
                assert!(px[2].abs() < 0.02, "bg B mismatch at ({x},{y}): {px:?}");
                assert!(
                    (px[3] - 1.0).abs() < 0.05,
                    "bg A mismatch at ({x},{y}): {px:?}"
                );
                background_count += 1;
            } else if r > 0.05 && r < 2.45 {
                aa_edge_count += 1;
                if sample_aa_r.len() < 8 {
                    sample_aa_r.push((x, y, r));
                }
            } else {
                panic!("unexpected resolved HDR pixel at ({x},{y}): {px:?}");
            }
        }
    }

    assert!(
        interior_count > 1000,
        "expected >1000 HDR interior pixels (~2.5), got {interior_count}"
    );
    assert!(
        background_count > 1000,
        "expected >1000 cleared background pixels (0.0), got {background_count}"
    );
    assert!(
        aa_edge_count > 0,
        "expected intermediate anti-aliased diagonal edge pixels between 0.0 and 2.5, got 0"
    );

    eprintln!(
        "[entry623 PASS] fp16_msaa_resolve on `{}`: interior={interior_count} bg={background_count} aa_edge={aa_edge_count} sample_aa={sample_aa_r:?}",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[VB_ID, MSAA_RT_ID, RESOLVE_ID, RB_ID],
        "fp16_msaa_resolve",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry623_instanced_step_rate_and_cbv_ring() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("instanced_cbv_ring") else {
        return;
    };
    if !caps.vertex_divisor {
        eprintln!(
            "[entry623 skip] instanced_cbv_ring: `{}` lacks VK_EXT_vertex_attribute_divisor",
            caps.device_name
        );
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const W: u32 = 64;
    const H: u32 = 64;
    const VB_GEOM_ID: u64 = 1;
    const VB_INST1_ID: u64 = 2;
    const VB_INST2_ID: u64 = 3;
    const VB_QUAD_ID: u64 = 4;
    const CBV_RING_ID: u64 = 5;
    const RT_INST_ID: u64 = 6;
    const RB_INST_ID: u64 = 7;
    const RT_CBV_ID: u64 = 8;
    const RB_CBV_ID: u64 = 9;
    const PSO_INST_ID: u64 = 20;
    const PSO_CBV_ID: u64 = 21;

    // Pass A: 8 instances in 1 draw with step_rate=1 (slot 1) and step_rate=2 (slot 2).
    let inst_vs = r#"
struct VSIn {
    float3 pos    : POSITION;
    float4 inst   : TEXCOORD0; // x = ndc_x_offset, yzw = base_rgb
    float4 accent : TEXCOORD1; // xyz = pair accent_rgb
};
struct PSIn {
    float4 pos : SV_POSITION;
    float4 col : COLOR0;
};
PSIn main(VSIn v) {
    PSIn o;
    o.pos = float4(v.pos.x + v.inst.x, v.pos.y, v.pos.z, 1.0);
    o.col = float4(v.inst.yzw + v.accent.xyz, 1.0);
    return o;
}
"#;
    let inst_ps = r#"
struct PSIn {
    float4 pos : SV_POSITION;
    float4 col : COLOR0;
};
float4 main(PSIn p) : SV_TARGET {
    return p.col;
}
"#;
    let (inst_vs_spv, _) = compile_hlsl_opt("e623_inst_vs.hlsl", inst_vs, "main", "vs_5_0", 0);
    let (inst_ps_spv, _) = compile_hlsl_opt(
        "e623_inst_ps.hlsl",
        inst_ps,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let inst_pso = D3d12ExecGraphicsPsoSpec {
        id: PSO_INST_ID,
        vs_spirv: inst_vs_spv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(inst_ps_spv),
        bindings: vec![],
        vs_inputs: vec![
            ("POSITION".to_string(), 0, 0),
            ("TEXCOORD".to_string(), 0, 1),
            ("TEXCOORD".to_string(), 1, 2),
        ],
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
                semantic_name: "TEXCOORD".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 1,
                aligned_byte_offset: 0,
                input_slot_class: 1,
                instance_data_step_rate: 1,
            },
            D3d12ExecInputElement {
                semantic_name: "TEXCOORD".to_string(),
                semantic_index: 1,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 2,
                aligned_byte_offset: 0,
                input_slot_class: 1,
                instance_data_step_rate: 2,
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
        num_rts: 1,
        rtv_formats: [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    };

    // Each column is 0.25 NDC wide (8px in a 64px RT).
    let geom_bytes = verts_to_bytes(&quad_verts(-1.0, -1.0, -0.75, 1.0));
    let inst1_vals: [[f32; 4]; 8] = [
        [0.00, 0.1, 0.0, 0.0],
        [0.25, 0.2, 0.0, 0.0],
        [0.50, 0.3, 0.0, 0.0],
        [0.75, 0.4, 0.0, 0.0],
        [1.00, 0.5, 0.0, 0.0],
        [1.25, 0.6, 0.0, 0.0],
        [1.50, 0.7, 0.0, 0.0],
        [1.75, 0.8, 0.0, 0.0],
    ];
    // step_rate=2: pairs (0,1), (2,3), (4,5), (6,7) share accent color.
    let inst2_vals: [[f32; 4]; 4] = [
        [0.0, 0.0, 0.2, 0.0],
        [0.0, 0.0, 0.8, 0.0],
        [0.0, 0.6, 0.0, 0.0],
        [0.0, 0.6, 0.8, 0.0],
    ];
    let inst1_bytes = vec4_to_bytes(&inst1_vals);
    let inst2_bytes = vec4_to_bytes(&inst2_vals);

    // Pass B: 4 consecutive draws bound to distinct 256-byte offsets in one shared CBV ring.
    let cbv_vs = r#"
struct VSIn { float3 pos : POSITION; };
struct PSIn { float4 pos : SV_POSITION; };
PSIn main(VSIn v) {
    PSIn o;
    o.pos = float4(v.pos, 1.0);
    return o;
}
"#;
    let cbv_ps = r#"
cbuffer RingCb : register(b0) {
    float4 u_color;
};
float4 main() : SV_TARGET {
    return u_color;
}
"#;
    let (cbv_vs_spv, _) = compile_hlsl_opt("e623_cbv_vs.hlsl", cbv_vs, "main", "vs_5_0", 0);
    let (cbv_ps_spv, cbv_ps_bindings) = compile_hlsl_opt(
        "e623_cbv_ps.hlsl",
        cbv_ps,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let cbv_spv_binding = find_binding(&cbv_ps_bindings, 0, 0);
    let cbv_pso = default_gfx_pso(
        PSO_CBV_ID,
        cbv_vs_spv,
        Some(cbv_ps_spv),
        cbv_ps_bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1,
    );

    let mut quad_all = Vec::new();
    quad_all.extend(quad_verts(-1.0, 0.0, 0.0, 1.0)); // Q0 top-left
    quad_all.extend(quad_verts(0.0, 0.0, 1.0, 1.0)); // Q1 top-right
    quad_all.extend(quad_verts(-1.0, -1.0, 0.0, 0.0)); // Q2 bottom-left
    quad_all.extend(quad_verts(0.0, -1.0, 1.0, 0.0)); // Q3 bottom-right
    let quad_bytes = verts_to_bytes(&quad_all);

    let cbv_colors: [[f32; 4]; 4] = [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
    ];
    let mut cbv_ring_bytes = vec![0u8; 4 * 256];
    for (i, col) in cbv_colors.iter().enumerate() {
        let base = i * 256;
        for (c, val) in col.iter().enumerate() {
            cbv_ring_bytes[base + c * 4..base + c * 4 + 4].copy_from_slice(&val.to_le_bytes());
        }
    }

    let pitch = aligned_pitch(W * 4);
    let rb_bytes = u64::from(pitch) * u64::from(H);

    let resources = [
        make_buffer_spec(VB_GEOM_ID, geom_bytes.len() as u64, true, false),
        make_buffer_spec(VB_INST1_ID, inst1_bytes.len() as u64, true, false),
        make_buffer_spec(VB_INST2_ID, inst2_bytes.len() as u64, true, false),
        make_buffer_spec(VB_QUAD_ID, quad_bytes.len() as u64, true, false),
        make_buffer_spec(CBV_RING_ID, cbv_ring_bytes.len() as u64, true, false),
        make_tex2d_spec(RT_INST_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RB_INST_ID, rb_bytes, false, true),
        make_tex2d_spec(RT_CBV_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RB_CBV_ID, rb_bytes, false, true),
    ];

    let mut cmds = vec![
        D3d12ExecCommand::ResourceBarrier {
            resource_id: RT_INST_ID,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_RENDER_TARGET,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_INST_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: RT_INST_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![
                (VB_GEOM_ID, 0, 12),
                (VB_INST1_ID, 0, 16),
                (VB_INST2_ID, 0, 16),
            ],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_INST_ID,
            bindings: vec![],
            vertex_count: 6,
            instance_count: 8,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: RT_INST_ID,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_INST_ID,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: RT_INST_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Pass B: CBV ring
        D3d12ExecCommand::ResourceBarrier {
            resource_id: RT_CBV_ID,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_RENDER_TARGET,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_CBV_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: RT_CBV_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        },
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_QUAD_ID, 0, 12)],
        },
    ];
    for q in 0..4u64 {
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_CBV_ID,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: cbv_spv_binding,
                kind: 0,
                stages: SHADER_STAGE_PIXEL_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: CBV_RING_ID,
                    offset: q * 256,
                    size: 256,
                },
            }],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: (q * 6) as u32,
            first_instance: 0,
        });
    }
    cmds.push(D3d12ExecCommand::ResourceBarrier {
        resource_id: RT_CBV_ID,
        before: D3D12_RESOURCE_STATE_RENDER_TARGET,
        after: D3D12_RESOURCE_STATE_COPY_SOURCE,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RB_CBV_ID,
        dst_offset: 0,
        row_pitch: pitch,
        width: W,
        height: H,
        src_tex_id: RT_CBV_ID,
        src_mip: 0,
        src_array_slice: 0,
    });

    let batch = exec
        .execute_batch(
            &resources,
            &[
                (VB_GEOM_ID, geom_bytes.as_slice()),
                (VB_INST1_ID, inst1_bytes.as_slice()),
                (VB_INST2_ID, inst2_bytes.as_slice()),
                (VB_QUAD_ID, quad_bytes.as_slice()),
                (CBV_RING_ID, cbv_ring_bytes.as_slice()),
            ],
            &[
                (RB_INST_ID, rb_bytes as usize),
                (RB_CBV_ID, rb_bytes as usize),
            ],
            &[inst_pso, cbv_pso],
            &[],
            &cmds,
            None,
        )
        .expect("entry623 instanced_cbv_ring batch");
    assert_eq!(batch.draw_calls, 5);

    let inst_img = find_rb(&batch.readback_buffers, RB_INST_ID);
    let cbv_img = find_rb(&batch.readback_buffers, RB_CBV_ID);
    let rp = pitch as usize;

    // Verify all 8 instanced columns with step_rate=1 and pair-shared step_rate=2.
    for i in 0..8usize {
        let x = 4 + (i as u32) * 8;
        let y = 32;
        let px = read_px(inst_img, rp, x, y);
        let base = inst1_vals[i];
        let acc = inst2_vals[i / 2];
        let exp = [
            ((base[1] + acc[0]).clamp(0.0, 1.0) * 255.0).round() as u8,
            ((base[2] + acc[1]).clamp(0.0, 1.0) * 255.0).round() as u8,
            ((base[3] + acc[2]).clamp(0.0, 1.0) * 255.0).round() as u8,
            255,
        ];
        assert_rgba_tol(px, exp, 2, &format!("instance {i} (pair {})", i / 2));
    }

    // Verify all 4 256B CBV ring offsets produced exact distinct colors.
    let cbv_cases: [(u32, u32, [u8; 4], &str); 4] = [
        (16, 16, [255, 0, 0, 255], "cbv offset 0 (red)"),
        (48, 16, [0, 255, 0, 255], "cbv offset 256 (green)"),
        (16, 48, [0, 0, 255, 255], "cbv offset 512 (blue)"),
        (48, 48, [255, 255, 0, 255], "cbv offset 768 (yellow)"),
    ];
    for (x, y, exp, label) in cbv_cases {
        assert_rgba_tol(read_px(cbv_img, rp, x, y), exp, 1, label);
    }

    eprintln!(
        "[entry623 PASS] instanced_cbv_ring on `{}`: 8 instances (step_rate 1 & 2) + 4x 256B CBV ring offsets matched",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            VB_GEOM_ID,
            VB_INST1_ID,
            VB_INST2_ID,
            VB_QUAD_ID,
            CBV_RING_ID,
            RT_INST_ID,
            RB_INST_ID,
            RT_CBV_ID,
            RB_CBV_ID,
        ],
        "instanced_cbv_ring",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry623_set_predication_equal_and_not_equal_zero() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("set_predication") else {
        return;
    };
    if !caps.conditional_rendering {
        eprintln!(
            "[entry623 skip] set_predication: `{}` lacks VK_EXT_conditional_rendering",
            caps.device_name
        );
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const W: u32 = 64;
    const H: u32 = 64;
    const VB_ID: u64 = 1;
    const PRED_BUF_ID: u64 = 2;
    const CBV_ID: u64 = 3;
    const RT_ID: u64 = 4;
    const RB_ID: u64 = 5;
    const PSO_ID: u64 = 30;

    let vs_hlsl = r#"
struct VSIn { float3 pos : POSITION; };
struct PSIn { float4 pos : SV_POSITION; };
PSIn main(VSIn v) {
    PSIn o;
    o.pos = float4(v.pos, 1.0);
    return o;
}
"#;
    let ps_hlsl = r#"
cbuffer ColCb : register(b0) {
    float4 u_color;
};
float4 main() : SV_TARGET {
    return u_color;
}
"#;
    let (vs_spv, _) = compile_hlsl_opt("e623_pred_vs.hlsl", vs_hlsl, "main", "vs_5_0", 0);
    let (ps_spv, ps_bindings) = compile_hlsl_opt(
        "e623_pred_ps.hlsl",
        ps_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let cbv_spv_binding = find_binding(&ps_bindings, 0, 0);
    let pso = default_gfx_pso(
        PSO_ID,
        vs_spv,
        Some(ps_spv),
        ps_bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1,
    );

    let mut verts = Vec::new();
    verts.extend(quad_verts(-1.0, 0.0, 0.0, 1.0)); // Q0 top-left
    verts.extend(quad_verts(0.0, 0.0, 1.0, 1.0)); // Q1 top-right
    verts.extend(quad_verts(-1.0, -1.0, 0.0, 0.0)); // Q2 bottom-left
    verts.extend(quad_verts(0.0, -1.0, 1.0, 0.0)); // Q3 bottom-right
    verts.extend(quad_verts(-0.25, -0.25, 0.25, 0.25)); // Center patch (unconditional)
    let vb_bytes = verts_to_bytes(&verts);

    let mut pred_bytes = Vec::with_capacity(32);
    for w in [0u32, 0, 1, 0, 0, 0, 1, 0] {
        pred_bytes.extend_from_slice(&w.to_le_bytes());
    }

    let colors: [[f32; 4]; 5] = [
        [1.0, 0.0, 0.0, 1.0], // Q0 red (skipped: EQUAL_ZERO, val=0)
        [0.0, 1.0, 0.0, 1.0], // Q1 green (drawn: EQUAL_ZERO, val=1)
        [0.0, 0.0, 1.0, 1.0], // Q2 blue (drawn: NOT_EQUAL_ZERO, val=0)
        [1.0, 1.0, 0.0, 1.0], // Q3 yellow (skipped: NOT_EQUAL_ZERO, val=1)
        [1.0, 1.0, 1.0, 1.0], // Center white (drawn: predication cleared)
    ];
    let mut cbv_bytes = vec![0u8; 5 * 256];
    for (i, col) in colors.iter().enumerate() {
        let base = i * 256;
        for (c, val) in col.iter().enumerate() {
            cbv_bytes[base + c * 4..base + c * 4 + 4].copy_from_slice(&val.to_le_bytes());
        }
    }

    let pitch = aligned_pitch(W * 4);
    let rb_bytes = u64::from(pitch) * u64::from(H);

    let resources = [
        make_buffer_spec(VB_ID, vb_bytes.len() as u64, true, false),
        make_buffer_spec(PRED_BUF_ID, pred_bytes.len() as u64, true, false),
        make_buffer_spec(CBV_ID, cbv_bytes.len() as u64, true, false),
        make_tex2d_spec(RT_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RB_ID, rb_bytes, false, true),
    ];

    let pred_cases = [
        (0u64, D3D12_PREDICATION_OP_EQUAL_ZERO),
        (8u64, D3D12_PREDICATION_OP_EQUAL_ZERO),
        (16u64, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO),
        (24u64, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO),
    ];

    let mut cmds = vec![
        D3d12ExecCommand::ResourceBarrier {
            resource_id: PRED_BUF_ID,
            before: D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
            after: D3D12_RESOURCE_STATE_PREDICATION,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: RT_ID,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_RENDER_TARGET,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: vec![],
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
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_ID, 0, 12)],
        },
    ];

    for (q, (pred_off, pred_op)) in pred_cases.into_iter().enumerate() {
        cmds.push(D3d12ExecCommand::SetPredication {
            buffer_res_id: PRED_BUF_ID,
            offset: pred_off,
            op: pred_op,
        });
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_ID,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: cbv_spv_binding,
                kind: 0,
                stages: SHADER_STAGE_PIXEL_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: CBV_ID,
                    offset: (q as u64) * 256,
                    size: 256,
                },
            }],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: (q * 6) as u32,
            first_instance: 0,
        });
    }

    // Clear predication and draw center white patch unconditionally.
    cmds.push(D3d12ExecCommand::SetPredication {
        buffer_res_id: 0,
        offset: 0,
        op: 0,
    });
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: PSO_ID,
        bindings: vec![D3d12ExecBoundSlot {
            spirv_binding: cbv_spv_binding,
            kind: 0,
            stages: SHADER_STAGE_PIXEL_BIT,
            payload: D3d12ExecResolvedBinding::UniformBuffer {
                resource_id: CBV_ID,
                offset: 4 * 256,
                size: 256,
            },
        }],
        vertex_count: 6,
        instance_count: 1,
        first_vertex: 24,
        first_instance: 0,
    });

    cmds.push(D3d12ExecCommand::ResourceBarrier {
        resource_id: RT_ID,
        before: D3D12_RESOURCE_STATE_RENDER_TARGET,
        after: D3D12_RESOURCE_STATE_COPY_SOURCE,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RB_ID,
        dst_offset: 0,
        row_pitch: pitch,
        width: W,
        height: H,
        src_tex_id: RT_ID,
        src_mip: 0,
        src_array_slice: 0,
    });

    let batch = exec
        .execute_batch(
            &resources,
            &[
                (VB_ID, vb_bytes.as_slice()),
                (PRED_BUF_ID, pred_bytes.as_slice()),
                (CBV_ID, cbv_bytes.as_slice()),
            ],
            &[(RB_ID, rb_bytes as usize)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("entry623 set_predication batch");
    assert_eq!(batch.draw_calls, 5);

    let img = find_rb(&batch.readback_buffers, RB_ID);
    let rp = pitch as usize;

    let checks: [(u32, u32, [u8; 4], &str); 5] = [
        (10, 10, [0, 0, 0, 255], "Q0 EQUAL_ZERO val=0 (skipped)"),
        (54, 10, [0, 255, 0, 255], "Q1 EQUAL_ZERO val=1 (drawn)"),
        (10, 54, [0, 0, 255, 255], "Q2 NOT_EQUAL_ZERO val=0 (drawn)"),
        (54, 54, [0, 0, 0, 255], "Q3 NOT_EQUAL_ZERO val=1 (skipped)"),
        (32, 32, [255, 255, 255, 255], "center predication cleared"),
    ];
    for (x, y, exp, label) in checks {
        assert_rgba_tol(read_px(img, rp, x, y), exp, 1, label);
    }

    eprintln!(
        "[entry623 PASS] set_predication on `{}`: EQUAL_ZERO, NOT_EQUAL_ZERO, and clear matched",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[VB_ID, PRED_BUF_ID, CBV_ID, RT_ID, RB_ID],
        "set_predication",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
