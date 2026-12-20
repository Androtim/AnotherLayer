//! Entry #397: Live RTX 4060 Ti + WSL Lavapipe GPU E2E stress suite for real-world DirectX 12
//! deferred/engine rendering pipelines:
//! 1. Mixed-format 4-MRT G-Buffer pass (`R8G8B8A8_UNORM` + `R16G16B16A16_FLOAT` + `R32_UINT` +
//!    `R10G10B10A2_UNORM`) with `IndependentBlendEnable` (RT0 alpha blend, RT1 additive float blend,
//!    RT2 integer no-blend with integer blend-enable sanitization, RT3 selective `ColorWriteMask`)
//!    and exact readback of all 4 render targets.
//! 2. Conservative Rasterization (`VK_EXT_conservative_rasterization` overestimate mode) on a
//!    sub-pixel micro-triangle missing the pixel center, plus dynamic Depth-Bounds Testing
//!    (`OMSetDepthBounds` min/max pass vs reject across two depth bands).
//! 3. Secondary Command Bundles (`ExecuteBundle` -> `VK_COMMAND_BUFFER_LEVEL_SECONDARY`) recorded
//!    once and replayed across multiple render passes with dynamic `RSSetViewports`,
//!    `RSSetScissorRects`, `OMSetStencilRef`, and `OMSetBlendFactor`, verifying exact per-quadrant
//!    and sub-scissor pixel readbacks.
//!
//! Every test skips gracefully only when an adapter genuinely lacks Vulkan or an optional feature.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecCommand, D3d12ExecConservativeRasterMode, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
};
use al_rhi::VulkanDevice;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_dxbc_to_spirv, compile_hlsl_to_dxbc, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, WaveTarget,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R10G10B10A2_UNORM: u32 = 24;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_D24_UNORM_S8_UINT: u32 = 45;

const D3D_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D_BLEND_ZERO: u32 = 1;
const D3D_BLEND_ONE: u32 = 2;
const D3D_BLEND_SRC_ALPHA: u32 = 5;
const D3D_BLEND_INV_SRC_ALPHA: u32 = 6;
const D3D_BLEND_BLEND_FACTOR: u32 = 14;
const D3D_BLEND_OP_ADD: u32 = 1;

const D3D_CMP_EQUAL: u32 = 3;
const D3D_CMP_ALWAYS: u32 = 8;

const D3D_STENCIL_OP_KEEP: u32 = 1;
const D3D_STENCIL_OP_REPLACE: u32 = 3;

const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_FILL_MODE_SOLID: u32 = 3;

const D3D12_STATE_COMMON: u32 = 0;
const D3D12_STATE_RENDER_TARGET: u32 = 0x4;
const D3D12_STATE_DEPTH_WRITE: u32 = 0x10;
const D3D12_STATE_COPY_DEST: u32 = 0x400;
const D3D12_STATE_COPY_SOURCE: u32 = 0x800;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry397_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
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

fn to_exec_bindings(bindings: &[DxbcSpirvBinding]) -> Vec<D3d12ExecShaderBindingSpec> {
    bindings
        .iter()
        .map(|b| D3d12ExecShaderBindingSpec {
            kind: binding_kind_code(b.kind),
            register: b.register,
            space: b.space,
            spirv_binding: b.spirv_binding,
        })
        .collect()
}

struct CompiledStage {
    spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
}

fn compile_hlsl_stage(label: &str, hlsl: &str, entry: &str, target: &str) -> CompiledStage {
    let dxbc = compile_hlsl_to_dxbc(
        hlsl,
        &HlslCompileOptions {
            source_name: &format!("{label}.hlsl"),
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("HLSL compile failed ({label} {entry} {target}): {e}\n---\n{hlsl}"));
    let (compiled, _) =
        compile_dxbc_to_spirv(&dxbc, label, WaveTarget::Wave32, None, (0, 0, 0), None)
            .unwrap_or_else(|e| panic!("DXBC->SPIR-V failed ({label}): {e:?}\n---\n{hlsl}"));
    let raw = compiled.spirv.words;
    validate_spirv(&raw).unwrap_or_else(|e| panic!("validate_spirv(raw) failed ({label}): {e:?}"));
    let (opt, _) = optimize_spirv_with_stats(raw)
        .unwrap_or_else(|e| panic!("spv_opt failed ({label}): {e:?}"));
    validate_spirv(&opt).unwrap_or_else(|e| panic!("validate_spirv(opt) failed ({label}): {e:?}"));
    let vs_inputs = compiled
        .input_signature
        .iter()
        .map(|s| (s.semantic_name.clone(), s.semantic_index, s.register))
        .collect();
    CompiledStage {
        spirv: opt,
        bindings: to_exec_bindings(&compiled.bindings),
        vs_inputs,
    }
}

fn try_create_executor(label: &str) -> Option<(D3d12VkExecutor, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry397 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    eprintln!(
        "[entry397] {label}: adapter=`{}` vendor=0x{:04x} indep_blend={} conserv_rast={} depth_bounds={}",
        info.device_name,
        info.vendor_id,
        vk_dev.supports_independent_blend(),
        vk_dev.supports_conservative_rasterization(),
        vk_dev.supports_depth_bounds(),
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, cache_dir))
}

const fn align_up_u32(val: u32, align: u32) -> u32 {
    (val + align - 1) & !(align - 1)
}

fn find_readback(readbacks: &[(u64, Vec<u8>)], target_id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(id, _)| *id == target_id)
        .map(|(_, bytes)| bytes.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer {target_id}"))
}

fn pos_input_elements() -> Vec<D3d12ExecInputElement> {
    vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_owned(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }]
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
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth,
            is_rtv: !is_depth,
        },
        placed_heap: None,
    }
}

fn fullscreen_quad_vb_bytes(z: f32) -> Vec<u8> {
    let verts: [[f32; 4]; 6] = [
        [-1.0, -1.0, z, 1.0],
        [-1.0, 1.0, z, 1.0],
        [1.0, -1.0, z, 1.0],
        [1.0, -1.0, z, 1.0],
        [-1.0, 1.0, z, 1.0],
        [1.0, 1.0, z, 1.0],
    ];
    let mut out = Vec::with_capacity(6 * 16);
    for v in verts {
        for c in v {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    out
}

fn rect_vb_bytes(x0: f32, y0: f32, x1: f32, y1: f32, z: f32) -> Vec<u8> {
    let verts: [[f32; 4]; 6] = [
        [x0, y0, z, 1.0],
        [x0, y1, z, 1.0],
        [x1, y0, z, 1.0],
        [x1, y0, z, 1.0],
        [x0, y1, z, 1.0],
        [x1, y1, z, 1.0],
    ];
    let mut out = Vec::with_capacity(6 * 16);
    for v in verts {
        for c in v {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    out
}

fn tri_vb_bytes(a: [f32; 4], b: [f32; 4], c: [f32; 4]) -> Vec<u8> {
    let mut out = Vec::with_capacity(3 * 16);
    for v in [a, b, c] {
        for comp in v {
            out.extend_from_slice(&comp.to_le_bytes());
        }
    }
    out
}

fn base_gfx_pso(
    id: u64,
    vs: &CompiledStage,
    ps: &CompiledStage,
    rt_formats: &[u32],
    dsv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_formats = [0u32; 8];
    for (i, &fmt) in rt_formats.iter().enumerate().take(8) {
        rtv_formats[i] = fmt;
    }
    let keep = D3d12ExecStencilOpDesc {
        fail_op: D3D_STENCIL_OP_KEEP,
        depth_fail_op: D3D_STENCIL_OP_KEEP,
        pass_op: D3D_STENCIL_OP_KEEP,
        func: D3D_CMP_ALWAYS,
    };
    let mut bindings = vs.bindings.clone();
    for b in &ps.bindings {
        if !bindings
            .iter()
            .any(|x| x.kind == b.kind && x.register == b.register && x.space == b.space)
        {
            bindings.push(*b);
        }
    }
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv: vs.spirv.clone(),
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps.spirv.clone()),
        bindings,
        vs_inputs: vs.vs_inputs.clone(),
        input_elements: pos_input_elements(),
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: false,
        depth_write: false,
        depth_func: D3D_CMP_ALWAYS,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: keep,
        back_stencil: keep,
        sample_count: 1,
        depth_clamp_enable: false,
        alpha_to_coverage_enable: false,
        blend_enable: [false; 8],
        src_blend: [D3D_BLEND_ONE; 8],
        dst_blend: [D3D_BLEND_ZERO; 8],
        blend_op: [D3D_BLEND_OP_ADD; 8],
        src_blend_alpha: [D3D_BLEND_ONE; 8],
        dst_blend_alpha: [D3D_BLEND_ZERO; 8],
        blend_op_alpha: [D3D_BLEND_OP_ADD; 8],
        write_mask: [0xF; 8],
        num_rts: rt_formats.len() as u32,
        rtv_formats,
        dsv_format,
    }
}

fn rtv_desc(resource_id: u64) -> D3d12ExecRenderTarget {
    D3d12ExecRenderTarget {
        resource_id,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut e = -14i32;
        let mut m = frac;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }
    f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (frac << 13))
}

fn unpack_a2b10g10r10_unorm(packed: u32) -> [f32; 4] {
    let r = (packed & 0x3FF) as f32 / 1023.0;
    let g = ((packed >> 10) & 0x3FF) as f32 / 1023.0;
    let b = ((packed >> 20) & 0x3FF) as f32 / 1023.0;
    let a = ((packed >> 30) & 0x3) as f32 / 3.0;
    [r, g, b, a]
}

fn assert_near_f32(label: &str, got: f32, expected: f32, tol: f32) {
    assert!(
        (got - expected).abs() <= tol,
        "{label}: got {got}, expected {expected} (tol {tol})"
    );
}

#[test]
fn entry397_mixed_format_4mrt_independent_blend_and_write_mask_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("4mrt_mixed_formats") else {
        return;
    };
    if !exec.vk_device().supports_independent_blend() {
        eprintln!("[entry397 skip] adapter lacks independentBlend");
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const W: u32 = 16;
    const H: u32 = 16;
    const PITCH_4B: u32 = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    const PITCH_8B: u32 = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    const BUF_SIZE_4B: u64 = (PITCH_4B * H) as u64;
    const BUF_SIZE_8B: u64 = (PITCH_8B * H) as u64;

    let vs_hlsl = r#"
float4 main(float4 pos : POSITION) : SV_Position {
    return pos;
}
"#;
    let ps_pass1_hlsl = r#"
struct GBufferOut {
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    uint   rt2 : SV_Target2;
    float4 rt3 : SV_Target3;
};
GBufferOut main(float4 pos : SV_Position) {
    GBufferOut o;
    o.rt0 = float4(1.0, 0.0, 0.0, 0.5);
    o.rt1 = float4(2.5, -0.5, 3.0, 0.5);
    o.rt2 = 0xCAFEBABEu;
    o.rt3 = float4(1.0, 0.0, 0.0, 0.0);
    return o;
}
"#;
    let ps_pass2_hlsl = r#"
struct GBufferOut {
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    uint   rt2 : SV_Target2;
    float4 rt3 : SV_Target3;
};
GBufferOut main(float4 pos : SV_Position) {
    GBufferOut o;
    o.rt0 = float4(0.0, 1.0, 0.0, 0.5);
    o.rt1 = float4(0.5, 1.5, -1.0, 0.25);
    o.rt2 = 0xA5C35A3Cu;
    o.rt3 = float4(0.5, 0.9, 1.0, 0.0);
    return o;
}
"#;

    let vs = compile_hlsl_stage("entry397_mrt_vs", vs_hlsl, "main", "vs_5_0");
    let ps1 = compile_hlsl_stage("entry397_mrt_ps1", ps_pass1_hlsl, "main", "ps_5_0");
    let ps2 = compile_hlsl_stage("entry397_mrt_ps2", ps_pass2_hlsl, "main", "ps_5_0");

    let rt_formats = [
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_R16G16B16A16_FLOAT,
        DXGI_FORMAT_R32_UINT,
        DXGI_FORMAT_R10G10B10A2_UNORM,
    ];

    let configure_mrt_blend = |mut pso: D3d12ExecGraphicsPsoSpec, force_uint_blend_flag: bool| {
        // RT0: standard alpha blend (SRC_ALPHA, INV_SRC_ALPHA, ADD)
        pso.blend_enable[0] = true;
        pso.src_blend[0] = D3D_BLEND_SRC_ALPHA;
        pso.dst_blend[0] = D3D_BLEND_INV_SRC_ALPHA;
        pso.blend_op[0] = D3D_BLEND_OP_ADD;
        pso.src_blend_alpha[0] = D3D_BLEND_ONE;
        pso.dst_blend_alpha[0] = D3D_BLEND_ZERO;
        pso.blend_op_alpha[0] = D3D_BLEND_OP_ADD;
        pso.write_mask[0] = 0xF;

        // RT1: additive HDR float blend (ONE, ONE, ADD)
        pso.blend_enable[1] = true;
        pso.src_blend[1] = D3D_BLEND_ONE;
        pso.dst_blend[1] = D3D_BLEND_ONE;
        pso.blend_op[1] = D3D_BLEND_OP_ADD;
        pso.src_blend_alpha[1] = D3D_BLEND_ONE;
        pso.dst_blend_alpha[1] = D3D_BLEND_ONE;
        pso.blend_op_alpha[1] = D3D_BLEND_OP_ADD;
        pso.write_mask[1] = 0xF;

        // RT2: integer R32_UINT target (no-blend; pass2 intentionally sets true to test
        // al-rhi integer blend-enable sanitization).
        pso.blend_enable[2] = force_uint_blend_flag;
        pso.write_mask[2] = 0xF;

        // RT3: R10G10B10A2_UNORM with selective ColorWriteMask = R | B (0x5)
        pso.blend_enable[3] = false;
        pso.write_mask[3] = 0x5;
        pso
    };

    let pso1 = configure_mrt_blend(base_gfx_pso(397_100, &vs, &ps1, &rt_formats, 0), false);
    let pso2 = configure_mrt_blend(base_gfx_pso(397_101, &vs, &ps2, &rt_formats, 0), true);
    let vb_bytes = fullscreen_quad_vb_bytes(0.5);

    let vb_id = 397_001;
    let rt0_id = 397_010;
    let rt1_id = 397_011;
    let rt2_id = 397_012;
    let rt3_id = 397_013;
    let rb0_id = 397_020;
    let rb1_id = 397_021;
    let rb2_id = 397_022;
    let rb3_id = 397_023;

    let resources = vec![
        make_buffer_spec(vb_id, vb_bytes.len() as u64, true, false),
        make_tex2d_spec(rt0_id, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false),
        make_tex2d_spec(rt1_id, W, H, DXGI_FORMAT_R16G16B16A16_FLOAT, false),
        make_tex2d_spec(rt2_id, W, H, DXGI_FORMAT_R32_UINT, false),
        make_tex2d_spec(rt3_id, W, H, DXGI_FORMAT_R10G10B10A2_UNORM, false),
        make_buffer_spec(rb0_id, BUF_SIZE_4B, false, true),
        make_buffer_spec(rb1_id, BUF_SIZE_8B, false, true),
        make_buffer_spec(rb2_id, BUF_SIZE_4B, false, true),
        make_buffer_spec(rb3_id, BUF_SIZE_4B, false, true),
    ];

    let cmds = vec![
        D3d12ExecCommand::ResourceBarrier {
            resource_id: rt0_id,
            before: D3D12_STATE_COMMON,
            after: D3D12_STATE_RENDER_TARGET,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: rt1_id,
            before: D3D12_STATE_COMMON,
            after: D3D12_STATE_RENDER_TARGET,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: rt2_id,
            before: D3D12_STATE_COMMON,
            after: D3D12_STATE_RENDER_TARGET,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: rt3_id,
            before: D3D12_STATE_COMMON,
            after: D3D12_STATE_RENDER_TARGET,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: rt0_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.2, 0.4, 0.6, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: rt1_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [1.5, 2.0, -0.5, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: rt2_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [f32::from_bits(0x1122_3344), 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: rt3_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.25, 0.5, 0.75, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![
                rtv_desc(rt0_id),
                rtv_desc(rt1_id),
                rtv_desc(rt2_id),
                rtv_desc(rt3_id),
            ],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(vb_id, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 397_100,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 397_101,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: rt0_id,
            before: D3D12_STATE_RENDER_TARGET,
            after: D3D12_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: rt1_id,
            before: D3D12_STATE_RENDER_TARGET,
            after: D3D12_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: rt2_id,
            before: D3D12_STATE_RENDER_TARGET,
            after: D3D12_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: rt3_id,
            before: D3D12_STATE_RENDER_TARGET,
            after: D3D12_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb0_id,
            dst_offset: 0,
            row_pitch: PITCH_4B,
            width: W,
            height: H,
            src_tex_id: rt0_id,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb1_id,
            dst_offset: 0,
            row_pitch: PITCH_8B,
            width: W,
            height: H,
            src_tex_id: rt1_id,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb2_id,
            dst_offset: 0,
            row_pitch: PITCH_4B,
            width: W,
            height: H,
            src_tex_id: rt2_id,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb3_id,
            dst_offset: 0,
            row_pitch: PITCH_4B,
            width: W,
            height: H,
            src_tex_id: rt3_id,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: rb0_id,
            before: D3D12_STATE_COPY_DEST,
            after: D3D12_STATE_COMMON,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[(vb_id, vb_bytes.as_slice())],
            &[
                (rb0_id, BUF_SIZE_4B as usize),
                (rb1_id, BUF_SIZE_8B as usize),
                (rb2_id, BUF_SIZE_4B as usize),
                (rb3_id, BUF_SIZE_4B as usize),
            ],
            &[pso1, pso2],
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch 4-MRT mixed formats");

    let rt0_bytes = find_readback(&res.readback_buffers, rb0_id);
    let rt1_bytes = find_readback(&res.readback_buffers, rb1_id);
    let rt2_bytes = find_readback(&res.readback_buffers, rb2_id);
    let rt3_bytes = find_readback(&res.readback_buffers, rb3_id);

    for y in 0..H {
        for x in 0..W {
            // RT0: R8G8B8A8_UNORM alpha blend:
            // clear (0.2, 0.4, 0.6, 1.0)
            // after pass1 (1.0, 0.0, 0.0, 0.5) => (0.6, 0.2, 0.3, 0.5)
            // after pass2 (0.0, 1.0, 0.0, 0.5) => (0.3, 0.6, 0.15, 0.5)
            let off0 = (y * PITCH_4B + x * 4) as usize;
            let px0 = &rt0_bytes[off0..off0 + 4];
            assert_near_f32(&format!("rt0({x},{y}).r"), px0[0] as f32 / 255.0, 0.3, 0.02);
            assert_near_f32(&format!("rt0({x},{y}).g"), px0[1] as f32 / 255.0, 0.6, 0.02);
            assert_near_f32(
                &format!("rt0({x},{y}).b"),
                px0[2] as f32 / 255.0,
                0.15,
                0.02,
            );
            assert_near_f32(&format!("rt0({x},{y}).a"), px0[3] as f32 / 255.0, 0.5, 0.01);

            // RT1: R16G16B16A16_FLOAT additive blend:
            // (1.5, 2.0, -0.5, 1.0) + (2.5, -0.5, 3.0, 0.5) + (0.5, 1.5, -1.0, 0.25)
            // = (4.5, 3.0, 1.5, 1.75)
            let off1 = (y * PITCH_8B + x * 8) as usize;
            let r1 = f16_to_f32(u16::from_le_bytes([rt1_bytes[off1], rt1_bytes[off1 + 1]]));
            let g1 = f16_to_f32(u16::from_le_bytes([
                rt1_bytes[off1 + 2],
                rt1_bytes[off1 + 3],
            ]));
            let b1 = f16_to_f32(u16::from_le_bytes([
                rt1_bytes[off1 + 4],
                rt1_bytes[off1 + 5],
            ]));
            let a1 = f16_to_f32(u16::from_le_bytes([
                rt1_bytes[off1 + 6],
                rt1_bytes[off1 + 7],
            ]));
            assert_near_f32(&format!("rt1({x},{y}).r"), r1, 4.5, 0.02);
            assert_near_f32(&format!("rt1({x},{y}).g"), g1, 3.0, 0.02);
            assert_near_f32(&format!("rt1({x},{y}).b"), b1, 1.5, 0.02);
            assert_near_f32(&format!("rt1({x},{y}).a"), a1, 1.75, 0.02);

            // RT2: R32_UINT exact integer write (no blend)
            let off2 = (y * PITCH_4B + x * 4) as usize;
            let val2 = u32::from_le_bytes([
                rt2_bytes[off2],
                rt2_bytes[off2 + 1],
                rt2_bytes[off2 + 2],
                rt2_bytes[off2 + 3],
            ]);
            assert_eq!(val2, 0xA5C3_5A3C, "rt2({x},{y}) expected exact uint ID");

            // RT3: R10G10B10A2_UNORM with write_mask = R | B (0x5):
            // clear (0.25, 0.5, 0.75, 1.0) -> pass2 R=0.5, B=1.0, G preserved=0.5, A preserved=1.0
            let off3 = (y * PITCH_4B + x * 4) as usize;
            let packed3 = u32::from_le_bytes([
                rt3_bytes[off3],
                rt3_bytes[off3 + 1],
                rt3_bytes[off3 + 2],
                rt3_bytes[off3 + 3],
            ]);
            let [r3, g3, b3, a3] = unpack_a2b10g10r10_unorm(packed3);
            assert_near_f32(&format!("rt3({x},{y}).r"), r3, 0.5, 0.01);
            assert_near_f32(&format!("rt3({x},{y}).g"), g3, 0.5, 0.01);
            assert_near_f32(&format!("rt3({x},{y}).b"), b3, 1.0, 0.01);
            assert_near_f32(&format!("rt3({x},{y}).a"), a3, 1.0, 0.01);
        }
    }

    eprintln!(
        "[entry397 PASS] 4-MRT mixed formats verified on all {} pixels (RT0 rgba8, RT1 rgba16f, RT2 r32u, RT3 rgb10a2 mask=R|B)",
        W * H
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry397_conservative_raster_overestimate_and_depth_bounds_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("conserv_rast_depth_bounds") else {
        return;
    };
    let has_conserv = exec.vk_device().supports_conservative_rasterization();
    let has_depth_bounds = exec.vk_device().supports_depth_bounds();
    if !has_conserv && !has_depth_bounds {
        eprintln!(
            "[entry397 skip] adapter lacks both VK_EXT_conservative_rasterization and depthBounds"
        );
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const W: u32 = 16;
    const H: u32 = 16;
    const PITCH: u32 = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    const BUF_SIZE: u64 = (PITCH * H) as u64;

    let vs_hlsl = r#"
float4 main(float4 pos : POSITION) : SV_Position {
    return pos;
}
"#;
    let ps_green_hlsl = r#"
float4 main(float4 pos : SV_Position) : SV_Target0 {
    return float4(0.0, 1.0, 0.0, 1.0);
}
"#;
    let ps_red_hlsl = r#"
float4 main(float4 pos : SV_Position) : SV_Target0 {
    return float4(1.0, 0.0, 0.0, 1.0);
}
"#;
    let ps_blue_hlsl = r#"
float4 main(float4 pos : SV_Position) : SV_Target0 {
    return float4(0.0, 0.0, 1.0, 1.0);
}
"#;

    let vs = compile_hlsl_stage("entry397_cr_vs", vs_hlsl, "main", "vs_5_0");
    let ps_green = compile_hlsl_stage("entry397_cr_ps_g", ps_green_hlsl, "main", "ps_5_0");
    let ps_red = compile_hlsl_stage("entry397_cr_ps_r", ps_red_hlsl, "main", "ps_5_0");
    let ps_blue = compile_hlsl_stage("entry397_cr_ps_b", ps_blue_hlsl, "main", "ps_5_0");

    if has_conserv {
        // Sub-pixel micro-triangle strictly inside pixel (8, 8) missing center (8.5, 8.5):
        // pixel space [8.08, 8.30] x [8.08, 8.30].
        let px_to_ndc_x = |px: f32| (px / W as f32) * 2.0 - 1.0;
        let px_to_ndc_y = |py: f32| 1.0 - (py / H as f32) * 2.0;
        let micro_tri = tri_vb_bytes(
            [px_to_ndc_x(8.08), px_to_ndc_y(8.08), 0.5, 1.0],
            [px_to_ndc_x(8.30), px_to_ndc_y(8.08), 0.5, 1.0],
            [px_to_ndc_x(8.08), px_to_ndc_y(8.30), 0.5, 1.0],
        );

        let rt_off = 397_210;
        let rt_on = 397_211;
        let rt_off_after = 397_212;
        let rb_off = 397_220;
        let rb_on = 397_221;
        let rb_off_after = 397_222;
        let vb_micro = 397_201;

        let pso_off = base_gfx_pso(397_250, &vs, &ps_green, &[DXGI_FORMAT_R8G8B8A8_UNORM], 0);
        let pso_on = base_gfx_pso(397_251, &vs, &ps_green, &[DXGI_FORMAT_R8G8B8A8_UNORM], 0);
        let pso_off_after = base_gfx_pso(397_252, &vs, &ps_red, &[DXGI_FORMAT_R8G8B8A8_UNORM], 0);

        exec.set_graphics_pso_conservative_raster(397_250, D3d12ExecConservativeRasterMode::Off);
        exec.set_graphics_pso_conservative_raster(397_251, D3d12ExecConservativeRasterMode::On);
        exec.set_graphics_pso_conservative_raster(397_252, D3d12ExecConservativeRasterMode::Off);

        let resources = vec![
            make_buffer_spec(vb_micro, micro_tri.len() as u64, true, false),
            make_tex2d_spec(rt_off, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false),
            make_tex2d_spec(rt_on, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false),
            make_tex2d_spec(rt_off_after, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false),
            make_buffer_spec(rb_off, BUF_SIZE, false, true),
            make_buffer_spec(rb_on, BUF_SIZE, false, true),
            make_buffer_spec(rb_off_after, BUF_SIZE, false, true),
        ];

        let cmds = vec![
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(vb_micro, 0, 16)],
            },
            // Pass A: conservative raster OFF -> micro-triangle misses pixel center.
            D3d12ExecCommand::ResourceBarrier {
                resource_id: rt_off,
                before: D3D12_STATE_COMMON,
                after: D3D12_STATE_RENDER_TARGET,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: rt_off,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![rtv_desc(rt_off)],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 397_250,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            // Pass B: conservative raster ON -> micro-triangle lights pixel (8, 8).
            D3d12ExecCommand::ResourceBarrier {
                resource_id: rt_on,
                before: D3D12_STATE_COMMON,
                after: D3D12_STATE_RENDER_TARGET,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: rt_on,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![rtv_desc(rt_on)],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 397_251,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            // Pass C: conservative raster OFF again -> must not leak ON state.
            D3d12ExecCommand::ResourceBarrier {
                resource_id: rt_off_after,
                before: D3D12_STATE_COMMON,
                after: D3D12_STATE_RENDER_TARGET,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: rt_off_after,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![rtv_desc(rt_off_after)],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 397_252,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: rt_off,
                before: D3D12_STATE_RENDER_TARGET,
                after: D3D12_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: rt_on,
                before: D3D12_STATE_RENDER_TARGET,
                after: D3D12_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: rt_off_after,
                before: D3D12_STATE_RENDER_TARGET,
                after: D3D12_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rb_off,
                dst_offset: 0,
                row_pitch: PITCH,
                width: W,
                height: H,
                src_tex_id: rt_off,
                src_mip: 0,
                src_array_slice: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rb_on,
                dst_offset: 0,
                row_pitch: PITCH,
                width: W,
                height: H,
                src_tex_id: rt_on,
                src_mip: 0,
                src_array_slice: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rb_off_after,
                dst_offset: 0,
                row_pitch: PITCH,
                width: W,
                height: H,
                src_tex_id: rt_off_after,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let res = exec
            .execute_batch(
                &resources,
                &[(vb_micro, micro_tri.as_slice())],
                &[
                    (rb_off, BUF_SIZE as usize),
                    (rb_on, BUF_SIZE as usize),
                    (rb_off_after, BUF_SIZE as usize),
                ],
                &[pso_off, pso_on, pso_off_after],
                &[],
                &cmds,
                None,
            )
            .expect("execute_batch conservative raster");

        let off_bytes = find_readback(&res.readback_buffers, rb_off);
        let on_bytes = find_readback(&res.readback_buffers, rb_on);
        let off_after_bytes = find_readback(&res.readback_buffers, rb_off_after);

        let count_lit = |buf: &[u8]| -> usize {
            let mut count = 0usize;
            for y in 0..H {
                for x in 0..W {
                    let o = (y * PITCH + x * 4) as usize;
                    if buf[o] > 128 || buf[o + 1] > 128 {
                        count += 1;
                    }
                }
            }
            count
        };

        let off_lit = count_lit(off_bytes);
        let on_lit = count_lit(on_bytes);
        let off_after_lit = count_lit(off_after_bytes);
        let px88 = (8 * PITCH + 8 * 4) as usize;

        assert_eq!(
            off_lit, 0,
            "conservative raster OFF must miss sub-pixel micro-triangle"
        );
        assert_eq!(
            &on_bytes[px88..px88 + 4],
            &[0, 255, 0, 255],
            "conservative raster ON must light pixel (8, 8)"
        );
        assert!(
            on_lit >= 1,
            "conservative raster ON must light at least pixel (8, 8)"
        );
        assert_eq!(
            off_after_lit, 0,
            "conservative raster OFF after ON must not leak overestimate state"
        );
        eprintln!(
            "[entry397 PASS] conservative raster: OFF={off_lit} lit, ON={on_lit} lit (pixel 8,8 green), OFF_after={off_after_lit} lit"
        );
    } else {
        eprintln!("[entry397 skip] adapter lacks VK_EXT_conservative_rasterization");
    }

    if has_depth_bounds {
        let rt_db = 397_310;
        let dsv_db = 397_311;
        let rb_db = 397_320;
        let vb_left = 397_301;
        let vb_right = 397_302;
        let vb_full = 397_303;

        let mut pso_seed = base_gfx_pso(
            397_350,
            &vs,
            &ps_blue,
            &[DXGI_FORMAT_R8G8B8A8_UNORM],
            DXGI_FORMAT_D32_FLOAT,
        );
        pso_seed.depth_enable = true;
        pso_seed.depth_write = true;
        pso_seed.depth_func = D3D_CMP_ALWAYS;

        let pso_db_green = base_gfx_pso(
            397_351,
            &vs,
            &ps_green,
            &[DXGI_FORMAT_R8G8B8A8_UNORM],
            DXGI_FORMAT_D32_FLOAT,
        )
        .with_depth_bounds_test(true);

        let pso_db_red = base_gfx_pso(
            397_352,
            &vs,
            &ps_red,
            &[DXGI_FORMAT_R8G8B8A8_UNORM],
            DXGI_FORMAT_D32_FLOAT,
        )
        .with_depth_bounds_test(true);

        let left_bytes = rect_vb_bytes(-1.0, -1.0, 0.0, 1.0, 0.5);
        let right_bytes = rect_vb_bytes(0.0, -1.0, 1.0, 1.0, 0.8);
        let full_bytes = fullscreen_quad_vb_bytes(0.1);

        let resources = vec![
            make_buffer_spec(vb_left, left_bytes.len() as u64, true, false),
            make_buffer_spec(vb_right, right_bytes.len() as u64, true, false),
            make_buffer_spec(vb_full, full_bytes.len() as u64, true, false),
            make_tex2d_spec(rt_db, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false),
            make_tex2d_spec(dsv_db, W, H, DXGI_FORMAT_D32_FLOAT, true),
            make_buffer_spec(rb_db, BUF_SIZE, false, true),
        ];

        let cmds = vec![
            D3d12ExecCommand::ResourceBarrier {
                resource_id: rt_db,
                before: D3D12_STATE_COMMON,
                after: D3D12_STATE_RENDER_TARGET,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: dsv_db,
                before: D3D12_STATE_COMMON,
                after: D3D12_STATE_DEPTH_WRITE,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: rt_db,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 1.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::ClearDsv {
                resource_id: dsv_db,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 1,
                depth: 1.0,
                stencil: 0,
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![rtv_desc(rt_db)],
                dsv: Some(rtv_desc(dsv_db)),
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
            // Seed left half z=0.5, right half z=0.8.
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(vb_left, 0, 16)],
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 397_350,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(vb_right, 0, 16)],
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 397_350,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            // Band [0.4, 0.6]: passes left half (0.5) -> green, rejects right half (0.8).
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(vb_full, 0, 16)],
            },
            D3d12ExecCommand::SetDepthBounds { min: 0.4, max: 0.6 },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 397_351,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            // Band [0.7, 0.9]: rejects left half (0.5), passes right half (0.8) -> red.
            D3d12ExecCommand::SetDepthBounds { min: 0.7, max: 0.9 },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 397_352,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: rt_db,
                before: D3D12_STATE_RENDER_TARGET,
                after: D3D12_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rb_db,
                dst_offset: 0,
                row_pitch: PITCH,
                width: W,
                height: H,
                src_tex_id: rt_db,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let res = exec
            .execute_batch(
                &resources,
                &[
                    (vb_left, left_bytes.as_slice()),
                    (vb_right, right_bytes.as_slice()),
                    (vb_full, full_bytes.as_slice()),
                ],
                &[(rb_db, BUF_SIZE as usize)],
                &[pso_seed, pso_db_green, pso_db_red],
                &[],
                &cmds,
                None,
            )
            .expect("execute_batch depth bounds");
        let db_bytes = find_readback(&res.readback_buffers, rb_db);
        for y in 0..H {
            for x in 0..W {
                let o = (y * PITCH + x * 4) as usize;
                let expected = if x < W / 2 {
                    [0, 255, 0, 255]
                } else {
                    [255, 0, 0, 255]
                };
                assert_eq!(
                    &db_bytes[o..o + 4],
                    &expected,
                    "depth bounds pixel ({x},{y}) mismatch"
                );
            }
        }
        eprintln!(
            "[entry397 PASS] depth bounds: left half [0.4,0.6] passed (green), right half [0.7,0.9] passed (red)"
        );
    } else {
        eprintln!("[entry397 skip] adapter lacks depthBounds");
    }

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry397_secondary_bundle_replay_dynamic_state_quadrants_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("bundle_dynamic_state") else {
        return;
    };

    const W: u32 = 32;
    const H: u32 = 32;
    const Q: u32 = 16;
    const PITCH: u32 = align_up_u32(W * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    const BUF_SIZE: u64 = (PITCH * H) as u64;

    let dsv_format = DXGI_FORMAT_D24_UNORM_S8_UINT;

    let vs_hlsl = r#"
float4 main(float4 pos : POSITION) : SV_Position {
    return pos;
}
"#;
    let ps_white_hlsl = r#"
float4 main(float4 pos : SV_Position) : SV_Target0 {
    return float4(1.0, 1.0, 1.0, 1.0);
}
"#;
    let vs = compile_hlsl_stage("entry397_bnd_vs", vs_hlsl, "main", "vs_5_0");
    let ps = compile_hlsl_stage("entry397_bnd_ps", ps_white_hlsl, "main", "ps_5_0");

    // PSO for seeding stencil values per quadrant (color write mask = 0).
    let mut pso_seed = base_gfx_pso(397_450, &vs, &ps, &[DXGI_FORMAT_R8G8B8A8_UNORM], dsv_format);
    pso_seed.stencil_enable = true;
    pso_seed.front_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D_STENCIL_OP_REPLACE,
        depth_fail_op: D3D_STENCIL_OP_REPLACE,
        pass_op: D3D_STENCIL_OP_REPLACE,
        func: D3D_CMP_ALWAYS,
    };
    pso_seed.back_stencil = pso_seed.front_stencil;
    pso_seed.write_mask[0] = 0x0;

    // Reusable bundle PSO: stencil EQUAL dynamic ref, blend color = BLEND_FACTOR * (1,1,1,1).
    let mut pso_bundle = base_gfx_pso(397_451, &vs, &ps, &[DXGI_FORMAT_R8G8B8A8_UNORM], dsv_format);
    pso_bundle.stencil_enable = true;
    pso_bundle.front_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D_STENCIL_OP_KEEP,
        depth_fail_op: D3D_STENCIL_OP_KEEP,
        pass_op: D3D_STENCIL_OP_KEEP,
        func: D3D_CMP_EQUAL,
    };
    pso_bundle.back_stencil = pso_bundle.front_stencil;
    pso_bundle.blend_enable[0] = true;
    pso_bundle.src_blend[0] = D3D_BLEND_BLEND_FACTOR;
    pso_bundle.dst_blend[0] = D3D_BLEND_ZERO;
    pso_bundle.blend_op[0] = D3D_BLEND_OP_ADD;
    pso_bundle.src_blend_alpha[0] = D3D_BLEND_BLEND_FACTOR;
    pso_bundle.dst_blend_alpha[0] = D3D_BLEND_ZERO;
    pso_bundle.blend_op_alpha[0] = D3D_BLEND_OP_ADD;

    let vb_id = 397_401;
    let rt_id = 397_410;
    let dsv_id = 397_411;
    let rb_id = 397_420;
    let vb_bytes = fullscreen_quad_vb_bytes(0.5);
    let resources = vec![
        make_buffer_spec(vb_id, vb_bytes.len() as u64, true, false),
        make_tex2d_spec(rt_id, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false),
        make_tex2d_spec(dsv_id, W, H, dsv_format, true),
        make_buffer_spec(rb_id, BUF_SIZE, false, true),
    ];

    // Record the secondary bundle ONCE and replay it across 6 ExecuteBundle invocations.
    let reusable_bundle = vec![D3d12ExecCommand::DrawInstanced {
        pso_id: 397_451,
        bindings: Vec::new(),
        vertex_count: 6,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    }];

    let cmds = vec![
        D3d12ExecCommand::ResourceBarrier {
            resource_id: rt_id,
            before: D3D12_STATE_COMMON,
            after: D3D12_STATE_RENDER_TARGET,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: dsv_id,
            before: D3D12_STATE_COMMON,
            after: D3D12_STATE_DEPTH_WRITE,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: dsv_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 3,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![rtv_desc(rt_id)],
            dsv: Some(rtv_desc(dsv_id)),
        },
        D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(vb_id, 0, 16)],
        },
        // Seed stencil quadrant IDs: Q0=1, Q1=2, Q2=3, Q3=4.
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, Q as i32, Q as i32]]),
        D3d12ExecCommand::SetStencilRef(1),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 397_450,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::SetScissors(vec![[Q as i32, 0, W as i32, Q as i32]]),
        D3d12ExecCommand::SetStencilRef(2),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 397_450,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::SetScissors(vec![[0, Q as i32, Q as i32, H as i32]]),
        D3d12ExecCommand::SetStencilRef(3),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 397_450,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::SetScissors(vec![[Q as i32, Q as i32, W as i32, H as i32]]),
        D3d12ExecCommand::SetStencilRef(4),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 397_450,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Replay 1: Q0 red (stencil 1)
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, Q as f32, Q as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, Q as i32, Q as i32]]),
        D3d12ExecCommand::SetStencilRef(1),
        D3d12ExecCommand::SetBlendFactor([1.0, 0.0, 0.0, 1.0]),
        D3d12ExecCommand::ExecuteBundle(reusable_bundle.clone()),
        // Replay 2 (negative stencil test): Q0 yellow with wrong stencil ref 9 -> must reject!
        D3d12ExecCommand::SetStencilRef(9),
        D3d12ExecCommand::SetBlendFactor([1.0, 1.0, 0.0, 1.0]),
        D3d12ExecCommand::ExecuteBundle(reusable_bundle.clone()),
        // Replay 3: Q1 green (stencil 2)
        D3d12ExecCommand::SetViewports(vec![[Q as f32, 0.0, Q as f32, Q as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[Q as i32, 0, W as i32, Q as i32]]),
        D3d12ExecCommand::SetStencilRef(2),
        D3d12ExecCommand::SetBlendFactor([0.0, 1.0, 0.0, 1.0]),
        D3d12ExecCommand::ExecuteBundle(reusable_bundle.clone()),
        // Replay 4: Q2 blue (stencil 3)
        D3d12ExecCommand::SetViewports(vec![[0.0, Q as f32, Q as f32, Q as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, Q as i32, Q as i32, H as i32]]),
        D3d12ExecCommand::SetStencilRef(3),
        D3d12ExecCommand::SetBlendFactor([0.0, 0.0, 1.0, 1.0]),
        D3d12ExecCommand::ExecuteBundle(reusable_bundle.clone()),
        // Replay 5: Q3 orange (stencil 4)
        D3d12ExecCommand::SetViewports(vec![[Q as f32, Q as f32, Q as f32, Q as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[Q as i32, Q as i32, W as i32, H as i32]]),
        D3d12ExecCommand::SetStencilRef(4),
        D3d12ExecCommand::SetBlendFactor([1.0, 0.5, 0.0, 1.0]),
        D3d12ExecCommand::ExecuteBundle(reusable_bundle.clone()),
        // Replay 6: Q3 sub-scissor [16..24, 16..24] white (stencil 4)
        D3d12ExecCommand::SetScissors(vec![[16, 16, 24, 24]]),
        D3d12ExecCommand::SetBlendFactor([1.0, 1.0, 1.0, 1.0]),
        D3d12ExecCommand::ExecuteBundle(reusable_bundle),
        D3d12ExecCommand::ResourceBarrier {
            resource_id: rt_id,
            before: D3D12_STATE_RENDER_TARGET,
            after: D3D12_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: rt_id,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[(vb_id, vb_bytes.as_slice())],
            &[(rb_id, BUF_SIZE as usize)],
            &[pso_seed, pso_bundle],
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch secondary bundle replay");
    let pixels = find_readback(&res.readback_buffers, rb_id);

    for y in 0..H {
        for x in 0..W {
            let o = (y * PITCH + x * 4) as usize;
            let got = &pixels[o..o + 4];
            let (label, expected) = if x < Q && y < Q {
                ("Q0", [255u8, 0, 0, 255])
            } else if x >= Q && y < Q {
                ("Q1", [0u8, 255, 0, 255])
            } else if x < Q && y >= Q {
                ("Q2", [0u8, 0, 255, 255])
            } else if x < 24 && y < 24 {
                ("Q3_sub", [255u8, 255, 255, 255])
            } else {
                ("Q3_outer", [255u8, 128, 0, 255])
            };
            for ch in 0..4 {
                assert!(
                    got[ch].abs_diff(expected[ch]) <= 2,
                    "{label} pixel ({x},{y}) ch{ch}: got {got:?}, expected {expected:?}"
                );
            }
        }
    }

    eprintln!(
        "[entry397 PASS] secondary bundle replayed 6x across dynamic viewports, scissors, stencil refs (incl. negative reject), and blend factors on all {} pixels",
        W * H
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
