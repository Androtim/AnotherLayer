//! Entry #352: Live Vulkan GPU E2E verification for:
//! 1. HLSL -> SM5 -> SPIR-V (`spv_opt` ON) fragment interpolation modes (`nointerpolation` vs
//!    `noperspective` vs perspective `linear`) plus `EvaluateAttributeAtCentroid` and
//!    `EvaluateAttributeSnapped`.
//! 2. HLSL -> SM5 -> SPIR-V (`spv_opt` ON) MSAA 4x `SV_SampleIndex` + `SV_Coverage` input/output
//!    mask (`oMask` / `SampleMask`) resolved to exact fractional per-sample RGB values on GPU.
//! 3. HLSL -> SM5 -> SPIR-V (`spv_opt` ON) `SV_Barycentrics` (`BaryCoordKHR`, gated by
//!    `VK_KHR_fragment_shader_barycentric`) + `SV_DepthGreaterEqual` + `SV_StencilRef`
//!    (`FragStencilRefEXT`, gated by `VK_EXT_shader_stencil_export`), verifying exact barycentric
//!    RGB gradients, conservative depth updates, and shader-exported stencil values on GPU.
//!
//! All live GPU tests skip gracefully on headless CI runners lacking a Vulkan adapter, and Test 3
//! skips only the sub-assertion(s) for any optional Vulkan extension not advertised by the adapter.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecCommand, D3d12ExecGraphicsPsoExt, D3d12ExecGraphicsPsoSpec, D3d12ExecQueueKind,
    D3d12ExecRenderTarget, D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecStencilOpDesc,
    D3d12VkExecutor,
};
use al_rhi::vulkan::VulkanDevice;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_dxbc_to_spirv, compile_hlsl_to_dxbc, validate_spirv, HlslCompileOptions, WaveTarget,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT_S8X24_UINT: u32 = 20;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_EQUAL: u32 = 3;
const D3D12_COMPARISON_FUNC_GREATER: u32 = 5;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_STENCIL_OP_REPLACE: u32 = 3;

const D3D12_TOPOLOGY_TRIANGLELIST: u32 = 4;

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry352_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn default_gfx_pso(id: u64, vs_spirv: Vec<u32>, ps_spirv: Vec<u32>) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spirv),
        bindings: Vec::new(),
        vs_inputs: Vec::new(),
        input_elements: Vec::new(),
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: true,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: false,
        depth_write: false,
        depth_func: D3D12_COMPARISON_FUNC_LESS,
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
        src_blend: [2; 8],
        dst_blend: [1; 8],
        blend_op: [1; 8],
        src_blend_alpha: [2; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [1; 8],
        write_mask: [0xF; 8],
        num_rts: 1,
        rtv_formats: [DXGI_FORMAT_R8G8B8A8_UNORM; 8],
        dsv_format: 0,
    }
}

fn compile_hlsl_stage_opt(label: &str, hlsl: &str, target: &str) -> Vec<u32> {
    let dxbc = compile_hlsl_to_dxbc(
        hlsl,
        &HlslCompileOptions {
            source_name: &format!("{label}.hlsl"),
            entry_point: "main",
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("HLSL compile failed ({label} {target}): {e}\n---\n{hlsl}"));

    let (compiled, _) =
        compile_dxbc_to_spirv(&dxbc, label, WaveTarget::Wave32, None, (0, 0, 0), None)
            .unwrap_or_else(|e| panic!("DXBC->SPIR-V failed ({label}): {e:?}\n---\n{hlsl}"));

    let raw = compiled.spirv.words;
    validate_spirv(&raw).unwrap_or_else(|e| panic!("validate_spirv(raw) failed ({label}): {e:?}"));

    let (opt, _) = optimize_spirv_with_stats(raw)
        .unwrap_or_else(|e| panic!("spv_opt failed ({label}): {e:?}"));
    validate_spirv(&opt).unwrap_or_else(|e| panic!("validate_spirv(opt) failed ({label}): {e:?}"));
    opt
}

fn compile_hlsl_pair_opt(label: &str, vs_hlsl: &str, ps_hlsl: &str) -> (Vec<u32>, Vec<u32>) {
    let vs = compile_hlsl_stage_opt(&format!("{label}_vs"), vs_hlsl, "vs_5_0");
    let ps = compile_hlsl_stage_opt(&format!("{label}_ps"), ps_hlsl, "ps_5_0");
    (vs, ps)
}

fn rtv_spec(id: u64, width: u32, height: u32, sample_count: u32) -> D3d12ExecResourceSpec {
    let kind = if sample_count > 1 {
        D3d12ExecResourceKind::Texture2DMsaa {
            width,
            height,
            mip_levels: 1,
            sample_count,
            dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
            is_depth: false,
            is_rtv: true,
        }
    } else {
        D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
            is_depth: false,
            is_rtv: true,
        }
    };
    D3d12ExecResourceSpec {
        id,
        kind,
        placed_heap: None,
    }
}

fn dsv_spec(id: u64, width: u32, height: u32, dxgi_format: u32) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth: true,
            is_rtv: false,
        },
        placed_heap: None,
    }
}

fn readback_buf_spec(id: u64, size_bytes: u32) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: size_bytes as u64,
            is_upload: false,
            is_readback: true,
        },
        placed_heap: None,
    }
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(bid, _)| *bid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
}

fn read_rgba(bytes: &[u8], row_pitch: usize, x: usize, y: usize) -> [u8; 4] {
    let off = y * row_pitch + x * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn full_rtv(id: u64) -> D3d12ExecRenderTarget {
    D3d12ExecRenderTarget {
        resource_id: id,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    }
}

fn try_create_executor(label: &str) -> Option<(VulkanDevice, D3d12VkExecutor, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware_wsi(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry352::{label}] SKIP: no Vulkan adapter ({e})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    eprintln!(
        "[entry352::{label}] adapter='{}' barycentric={} stencilExport={} sampleRateShading={} independentBlend={} logicOp={} storageImgMsaa={}",
        info.device_name,
        vk_dev.supports_fragment_shader_barycentric(),
        vk_dev.supports_shader_stencil_export(),
        vk_dev.supports_sample_rate_shading(),
        vk_dev.supports_independent_blend(),
        vk_dev.supports_logic_op(),
        vk_dev.supports_shader_storage_image_multisample(),
    );
    let probe = VulkanDevice::new_best_hardware_wsi(None).ok()?;
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir).expect("create executor");
    Some((probe, exec, cache_dir))
}

#[test]
fn hlsl_interp_modes_and_evaluate_attribute_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((_probe, mut exec, cache_dir)) = try_create_executor("interp_eval") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const ROW_PITCH: u32 = 256;
    const BUF_BYTES: u32 = ROW_PITCH * H;

    // Subtest 1a: One giant triangle covering the entire [0..64]x[0..64] screen,
    // with strong perspective foreshortening along X (left clip w = 1.0, right clip w = 9.0).
    // At screen center (x_ndc = 0.0, t = 0.25 along triangle edge from -1 to +3):
    //   linear (perspective): (0.75 * 0/1 + 0.25 * 2/17) / (0.75/1 + 0.25/17) = 2/52 (~10/255)
    //   noperspective:        0.75 * 0.0 + 0.25 * 2.0 = 0.50 (~128/255)
    //   nointerpolation:      constant across all pixels (one of the three vertex tags: 0.2/0.6/0.9)
    let vs_interp = r#"
struct VsOut {
    float4 pos : SV_Position;
    float persp_v : TEXCOORD0;
    noperspective float nopersp_v : TEXCOORD1;
    nointerpolation float flat_v : TEXCOORD2;
};
VsOut main(uint vid : SV_VertexID) {
    float2 ndc[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0),
    };
    float u[3] = { 0.0, 2.0, 0.0 };
    float w[3] = { 1.0, 17.0, 1.0 };
    float flat_tags[3] = { 0.2, 0.6, 0.9 };
    VsOut o;
    float cw = w[vid];
    o.pos = float4(ndc[vid] * cw, 0.5 * cw, cw);
    o.persp_v = u[vid];
    o.nopersp_v = u[vid];
    o.flat_v = flat_tags[vid];
    return o;
}
"#;
    let ps_interp = r#"
struct PsIn {
    float4 pos : SV_Position;
    float persp_v : TEXCOORD0;
    noperspective float nopersp_v : TEXCOORD1;
    nointerpolation float flat_v : TEXCOORD2;
};
float4 main(PsIn input) : SV_Target0 {
    return float4(saturate(input.persp_v), saturate(input.nopersp_v), input.flat_v, 1.0);
}
"#;

    // Subtest 1b: EvaluateAttributeAtCentroid + EvaluateAttributeSnapped.
    // On a fullscreen quad, uv = ((x / 64), (y / 64)).
    // EvaluateAttributeSnapped(uv, int2(-8, 0)) shifts by -8/16 = -0.5 px in X.
    // EvaluateAttributeSnapped(uv, int2( 7, 0)) shifts by +7/16 = +0.4375 px in X.
    // Scaling deltas by 64.0 produces exact bright channels:
    //   R = (centroid.x - snap_neg.x) * 64.0 = 0.5000 (~128)
    //   G = (snap_pos.x - centroid.x) * 64.0 = 0.4375 (~112)
    //   B = (snap_pos.x - snap_neg.x) * 64.0 = 0.9375 (~239)
    let vs_eval = r#"
struct VsOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};
VsOut main(uint vid : SV_VertexID) {
    float2 p[6] = {
        float2(-1.0, -1.0), float2( 1.0, -1.0), float2( 1.0,  1.0),
        float2(-1.0, -1.0), float2( 1.0,  1.0), float2(-1.0,  1.0),
    };
    VsOut o;
    o.pos = float4(p[vid], 0.5, 1.0);
    o.uv = float2(p[vid].x * 0.5 + 0.5, p[vid].y * 0.5 + 0.5);
    return o;
}
"#;
    let ps_eval = r#"
struct PsIn {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};
float4 main(PsIn input) : SV_Target0 {
    float2 c = EvaluateAttributeAtCentroid(input.uv);
    float2 s_neg = EvaluateAttributeSnapped(input.uv, int2(-8, 0));
    float2 s_pos = EvaluateAttributeSnapped(input.uv, int2(7, 0));
    float dx_neg = saturate((c.x - s_neg.x) * 64.0);
    float dx_pos = saturate((s_pos.x - c.x) * 64.0);
    float span = saturate((s_pos.x - s_neg.x) * 64.0);
    return float4(dx_neg, dx_pos, span, 1.0);
}
"#;

    let (vs_interp_spv, ps_interp_spv) =
        compile_hlsl_pair_opt("entry352_interp", vs_interp, ps_interp);
    let (vs_eval_spv, ps_eval_spv) = compile_hlsl_pair_opt("entry352_eval", vs_eval, ps_eval);

    let gfx_psos = vec![
        default_gfx_pso(101, vs_interp_spv, ps_interp_spv),
        default_gfx_pso(102, vs_eval_spv, ps_eval_spv),
    ];
    let resources = vec![
        rtv_spec(1001, W, H, 1),
        rtv_spec(1002, W, H, 1),
        readback_buf_spec(1003, BUF_BYTES),
        readback_buf_spec(1004, BUF_BYTES),
    ];
    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: 1001,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: 1002,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(1001)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 101,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(1002)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 102,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 1003,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 1001,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 1004,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 1002,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[],
            &[(1003, BUF_BYTES as usize), (1004, BUF_BYTES as usize)],
            &gfx_psos,
            &[],
            &cmds,
            &[],
            &[],
            false,
            None,
        )
        .expect("execute interp+eval batch");

    let interp = find_rb(&batch.readback_buffers, 1003);
    let left = read_rgba(interp, ROW_PITCH as usize, 8, 32);
    let mid = read_rgba(interp, ROW_PITCH as usize, 32, 32);
    let right = read_rgba(interp, ROW_PITCH as usize, 56, 32);

    // nointerpolation: constant across the entire triangle, matching one of the vertex tags.
    assert_eq!(
        left[2], mid[2],
        "nointerpolation must be constant (left vs mid)"
    );
    assert_eq!(
        mid[2], right[2],
        "nointerpolation must be constant (mid vs right)"
    );
    let valid_tags = [51u8, 153u8, 230u8];
    assert!(
        valid_tags.iter().any(|&t| mid[2].abs_diff(t) <= 3),
        "flat tag {} must match one of {valid_tags:?}",
        mid[2]
    );

    // noperspective vs perspective linear: both increase monotonically along X,
    // and at center (x=32, t=0.5) noperspective is ~128 while perspective is ~25.
    assert!(
        left[0] < mid[0] && mid[0] < right[0],
        "perspective linear must increase along X: left={left:?} mid={mid:?} right={right:?}"
    );
    assert!(
        left[1] < mid[1] && mid[1] < right[1],
        "noperspective must increase along X: left={left:?} mid={mid:?} right={right:?}"
    );
    assert!(
        mid[1].abs_diff(128) <= 8,
        "noperspective at center must be ~128, got {mid:?}"
    );
    assert!(
        mid[0].abs_diff(10) <= 4,
        "perspective linear at center must be ~10 (2/52), got {mid:?}"
    );
    assert!(
        mid[1].saturating_sub(mid[0]) >= 75,
        "noperspective and perspective must diverge sharply at center: {mid:?}"
    );

    // EvaluateAttributeAtCentroid / EvaluateAttributeSnapped:
    let eval = find_rb(&batch.readback_buffers, 1004);
    let ep = read_rgba(eval, ROW_PITCH as usize, 32, 32);
    assert!(
        ep[0].abs_diff(128) <= 8,
        "EvaluateAttributeSnapped(-8/16) delta must be ~128, got {ep:?}"
    );
    assert!(
        ep[1].abs_diff(112) <= 8,
        "EvaluateAttributeSnapped(+7/16) delta must be ~112, got {ep:?}"
    );
    assert!(
        ep[2].abs_diff(239) <= 10,
        "EvaluateAttributeSnapped span (+7/16 - -8/16) must be ~239, got {ep:?}"
    );
    eprintln!(
        "[entry352::interp_eval] PASS: left={left:?} mid={mid:?} right={right:?} eval={ep:?}"
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn hlsl_msaa4x_sample_index_and_coverage_mask_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((probe, mut exec, cache_dir)) = try_create_executor("msaa_cov") else {
        return;
    };
    if !probe.supports_sample_rate_shading() {
        eprintln!("[entry352::msaa_cov] SKIP: sampleRateShading unsupported");
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const W: u32 = 128;
    const H: u32 = 32;
    const ROW_PITCH: u32 = 512;
    const BUF_BYTES: u32 = ROW_PITCH * H;

    let vs = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p[6] = {
        float2(-1.0, -1.0), float2( 1.0, -1.0), float2( 1.0,  1.0),
        float2(-1.0, -1.0), float2( 1.0,  1.0), float2(-1.0,  1.0),
    };
    return float4(p[vid], 0.5, 1.0);
}
"#;
    // Per-sample colors keyed by SV_SampleIndex:
    //   sample 0 -> (1, 0, 0)
    //   sample 1 -> (0, 1, 0)
    //   sample 2 -> (0, 0, 1)
    //   sample 3 -> (1, 1, 0)
    // Coverage mask keyed by X band (ANDed with SV_Coverage input):
    //   x in [0, 24)   -> 0x0 -> resolve (  0,   0,  0)
    //   x in [24, 48)  -> 0x1 -> resolve ( 64,   0,  0)
    //   x in [48, 72)  -> 0x5 -> resolve ( 64,   0, 64)
    //   x in [72, 96)  -> 0x7 -> resolve ( 64,  64, 64)
    //   x in [96, 128) -> 0xF -> resolve (128, 128, 64)
    let ps = r#"
struct PsIn {
    float4 pos : SV_Position;
    uint sid : SV_SampleIndex;
    uint cov_in : SV_Coverage;
};
struct PsOut {
    float4 col : SV_Target0;
    uint cov : SV_Coverage;
};
PsOut main(PsIn input) {
    PsOut o;
    uint s = input.sid & 3u;
    float3 c = float3(1.0, 0.0, 0.0);
    if (s == 1u) {
        c = float3(0.0, 1.0, 0.0);
    } else if (s == 2u) {
        c = float3(0.0, 0.0, 1.0);
    } else if (s == 3u) {
        c = float3(1.0, 1.0, 0.0);
    }
    uint mask = 0xFu;
    if (input.pos.x < 24.0) {
        mask = 0x0u;
    } else if (input.pos.x < 48.0) {
        mask = 0x1u;
    } else if (input.pos.x < 72.0) {
        mask = 0x5u;
    } else if (input.pos.x < 96.0) {
        mask = 0x7u;
    }
    o.col = float4(c, 1.0);
    o.cov = input.cov_in & mask;
    return o;
}
"#;

    let (vs_spv, ps_spv) = compile_hlsl_pair_opt("entry352_msaa_cov", vs, ps);
    let mut pso = default_gfx_pso(201, vs_spv, ps_spv);
    pso.sample_count = 4;
    exec.set_graphics_pso_ext(
        201,
        D3d12ExecGraphicsPsoExt::default().with_sample_shading(true, 1.0),
    );

    let resources = vec![
        rtv_spec(2001, W, H, 4),
        rtv_spec(2002, W, H, 1),
        readback_buf_spec(2003, BUF_BYTES),
    ];
    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: 2001,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(2001)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 201,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResolveSubresource {
            dst_id: 2002,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: 2001,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 2003,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 2002,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[],
            &[(2003, BUF_BYTES as usize)],
            &[pso],
            &[],
            &cmds,
            &[],
            &[],
            false,
            None,
        )
        .expect("execute msaa4x coverage batch");

    let img = find_rb(&batch.readback_buffers, 2003);
    let cases: &[(usize, [u8; 3], &str)] = &[
        (12, [0, 0, 0], "0x0 (0/4)"),
        (36, [64, 0, 0], "0x1 (sample 0)"),
        (60, [64, 0, 64], "0x5 (samples 0,2)"),
        (84, [64, 64, 64], "0x7 (samples 0,1,2)"),
        (112, [128, 128, 64], "0xF (samples 0,1,2,3)"),
    ];
    for &(x, exp, label) in cases {
        let got = read_rgba(img, ROW_PITCH as usize, x, 16);
        assert!(
            got[0].abs_diff(exp[0]) <= 4
                && got[1].abs_diff(exp[1]) <= 4
                && got[2].abs_diff(exp[2]) <= 4,
            "MSAA band {label} at x={x}: expected ~{exp:?}, got {got:?}"
        );
    }
    eprintln!(
        "[entry352::msaa_cov] PASS: b0={:?} b1={:?} b2={:?} b3={:?} b4={:?}",
        read_rgba(img, ROW_PITCH as usize, 12, 16),
        read_rgba(img, ROW_PITCH as usize, 36, 16),
        read_rgba(img, ROW_PITCH as usize, 60, 16),
        read_rgba(img, ROW_PITCH as usize, 84, 16),
        read_rgba(img, ROW_PITCH as usize, 112, 16),
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn hlsl_barycentrics_depth_ge_and_stencil_ref_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((probe, mut exec, cache_dir)) = try_create_executor("bary_depth_stencil") else {
        return;
    };
    let has_bary = probe.supports_fragment_shader_barycentric();
    let has_stencil_export = probe.supports_shader_stencil_export();

    const W: u32 = 64;
    const H: u32 = 64;
    const ROW_PITCH: u32 = 256;
    const BUF_BYTES: u32 = ROW_PITCH * H;

    let vs_quad = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p[6] = {
        float2(-1.0, -1.0), float2( 1.0, -1.0), float2( 1.0,  1.0),
        float2(-1.0, -1.0), float2( 1.0,  1.0), float2(-1.0,  1.0),
    };
    return float4(p[vid], 0.25, 1.0);
}
"#;
    let vs_quad_z50 = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p[6] = {
        float2(-1.0, -1.0), float2( 1.0, -1.0), float2( 1.0,  1.0),
        float2(-1.0, -1.0), float2( 1.0,  1.0), float2(-1.0,  1.0),
    };
    return float4(p[vid], 0.5, 1.0);
}
"#;
    let ps_solid_red = r#"float4 main() : SV_Target0 { return float4(1.0, 0.0, 0.0, 1.0); }"#;
    let ps_solid_green = r#"float4 main() : SV_Target0 { return float4(0.0, 1.0, 0.0, 1.0); }"#;
    let ps_solid_blue = r#"float4 main() : SV_Target0 { return float4(0.0, 0.0, 1.0, 1.0); }"#;

    let mut gfx_psos = Vec::new();
    let mut resources = vec![
        rtv_spec(3002, W, H, 1), // depth probe RTV
        dsv_spec(3003, W, H, DXGI_FORMAT_D32_FLOAT_S8X24_UINT),
        readback_buf_spec(3012, BUF_BYTES),
    ];
    let mut readbacks = vec![(3012, BUF_BYTES as usize)];
    let mut cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: 3002,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: 3003,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 3, // depth + stencil
            depth: 0.2,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
    ];

    // Always test SV_DepthGreaterEqual (core SPIR-V DepthGreater).
    // Clear depth is 0.2; draw writes SV_DepthGreaterEqual = 0.65 with GREATER test -> passes and writes 0.65.
    // Then draw z = 0.50 with LESS test and green color -> only passes if depth was raised to 0.65.
    let ps_depth_ge = r#"
struct PsOut {
    float4 col : SV_Target0;
    float depth : SV_DepthGreaterEqual;
};
PsOut main(float4 pos : SV_Position) {
    PsOut o;
    o.col = float4(1.0, 0.0, 0.0, 1.0);
    o.depth = (pos.x < 32.0) ? 0.65 : 0.30;
    return o;
}
"#;
    let (vs_q_spv, ps_dge_spv) = compile_hlsl_pair_opt("entry352_dge", vs_quad, ps_depth_ge);
    let (vs_q50_spv, ps_g_spv) =
        compile_hlsl_pair_opt("entry352_q50_g", vs_quad_z50, ps_solid_green);
    let mut pso_dge = default_gfx_pso(301, vs_q_spv.clone(), ps_dge_spv);
    pso_dge.depth_enable = true;
    pso_dge.depth_write = true;
    pso_dge.depth_func = D3D12_COMPARISON_FUNC_GREATER;
    pso_dge.dsv_format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
    let mut pso_probe_depth = default_gfx_pso(302, vs_q50_spv, ps_g_spv.clone());
    pso_probe_depth.depth_enable = true;
    pso_probe_depth.depth_write = false;
    pso_probe_depth.depth_func = D3D12_COMPARISON_FUNC_LESS;
    pso_probe_depth.dsv_format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
    gfx_psos.push(pso_dge);
    gfx_psos.push(pso_probe_depth);

    cmds.extend([
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(3002)],
            dsv: Some(full_rtv(3003)),
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 301,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 302,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 3012,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 3002,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    // Subtest 3a: SV_Barycentrics (gated on VK_KHR_fragment_shader_barycentric).
    if has_bary {
        let vs_tri = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p[3] = {
        float2(-1.0, -1.0),
        float2( 1.0, -1.0),
        float2(-1.0,  1.0),
    };
    return float4(p[vid], 0.5, 1.0);
}
"#;
        let ps_bary = r#"
float4 main(noperspective float3 bary : SV_Barycentrics) : SV_Target0 {
    return float4(bary.x, bary.y, bary.z, 1.0);
}
"#;
        let (vs_b_spv, ps_b_spv) = compile_hlsl_pair_opt("entry352_bary", vs_tri, ps_bary);
        gfx_psos.push(default_gfx_pso(303, vs_b_spv, ps_b_spv));
        resources.push(rtv_spec(3001, W, H, 1));
        resources.push(readback_buf_spec(3011, BUF_BYTES));
        readbacks.push((3011, BUF_BYTES as usize));
        cmds.extend([
            D3d12ExecCommand::ClearRtv {
                resource_id: 3001,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![full_rtv(3001)],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 303,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 3011,
                dst_offset: 0,
                row_pitch: ROW_PITCH,
                width: W,
                height: H,
                src_tex_id: 3001,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
    } else {
        eprintln!("[entry352::bary_depth_stencil] SKIP SV_Barycentrics: VK_KHR_fragment_shader_barycentric unsupported");
    }

    // Subtest 3b: SV_StencilRef (gated on VK_EXT_shader_stencil_export).
    if has_stencil_export {
        let ps_sref = r#"
struct PsOut {
    float4 col : SV_Target0;
    uint stencil_ref : SV_StencilRef;
};
PsOut main(float4 pos : SV_Position) {
    PsOut o;
    o.col = float4(1.0, 1.0, 1.0, 1.0);
    o.stencil_ref = (pos.x < 20.0) ? 11u : ((pos.x < 44.0) ? 42u : 99u);
    return o;
}
"#;
        let ps_sref_spv = compile_hlsl_stage_opt("entry352_sref_ps", ps_sref, "ps_5_0");
        let ps_r_spv = compile_hlsl_stage_opt("entry352_r_ps", ps_solid_red, "ps_5_0");
        let ps_b_spv = compile_hlsl_stage_opt("entry352_b_ps", ps_solid_blue, "ps_5_0");

        let replace_op = D3d12ExecStencilOpDesc {
            fail_op: D3D12_STENCIL_OP_REPLACE,
            depth_fail_op: D3D12_STENCIL_OP_REPLACE,
            pass_op: D3D12_STENCIL_OP_REPLACE,
            func: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        let eq_keep_op = D3d12ExecStencilOpDesc {
            fail_op: D3D12_STENCIL_OP_KEEP,
            depth_fail_op: D3D12_STENCIL_OP_KEEP,
            pass_op: D3D12_STENCIL_OP_KEEP,
            func: D3D12_COMPARISON_FUNC_EQUAL,
        };

        let mut pso_sref = default_gfx_pso(304, vs_q_spv.clone(), ps_sref_spv);
        pso_sref.stencil_enable = true;
        pso_sref.front_stencil = replace_op;
        pso_sref.back_stencil = replace_op;
        pso_sref.dsv_format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;

        let make_probe_pso = |id: u64, ps: Vec<u32>| {
            let mut p = default_gfx_pso(id, vs_q_spv.clone(), ps);
            p.stencil_enable = true;
            p.front_stencil = eq_keep_op;
            p.back_stencil = eq_keep_op;
            p.dsv_format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
            p
        };

        gfx_psos.push(pso_sref);
        gfx_psos.push(make_probe_pso(305, ps_r_spv));
        gfx_psos.push(make_probe_pso(306, ps_g_spv));
        gfx_psos.push(make_probe_pso(307, ps_b_spv));

        resources.push(rtv_spec(3004, W, H, 1));
        resources.push(rtv_spec(3005, W, H, 1));
        resources.push(dsv_spec(3006, W, H, DXGI_FORMAT_D32_FLOAT_S8X24_UINT));
        resources.push(readback_buf_spec(3014, BUF_BYTES));
        readbacks.push((3014, BUF_BYTES as usize));

        cmds.extend([
            D3d12ExecCommand::ClearRtv {
                resource_id: 3004,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: 3005,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::ClearDsv {
                resource_id: 3006,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 3,
                depth: 1.0,
                stencil: 0,
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![full_rtv(3004)],
                dsv: Some(full_rtv(3006)),
            },
            // Fixed-function stencil ref is 77, so only shader-exported 11/42/99 pass probe.
            D3d12ExecCommand::SetStencilRef(77),
            D3d12ExecCommand::DrawInstanced {
                pso_id: 304,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![full_rtv(3005)],
                dsv: Some(full_rtv(3006)),
            },
            D3d12ExecCommand::SetStencilRef(11),
            D3d12ExecCommand::DrawInstanced {
                pso_id: 305,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::SetStencilRef(42),
            D3d12ExecCommand::DrawInstanced {
                pso_id: 306,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::SetStencilRef(99),
            D3d12ExecCommand::DrawInstanced {
                pso_id: 307,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 3014,
                dst_offset: 0,
                row_pitch: ROW_PITCH,
                width: W,
                height: H,
                src_tex_id: 3005,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
    } else {
        eprintln!("[entry352::bary_depth_stencil] SKIP SV_StencilRef: VK_EXT_shader_stencil_export unsupported");
    }

    let batch = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[],
            &readbacks,
            &gfx_psos,
            &[],
            &cmds,
            &[],
            &[],
            false,
            None,
        )
        .expect("execute bary+depth+stencil batch");

    // Verify SV_DepthGreaterEqual: left half wrote 0.65 (> 0.50 -> green), right half wrote 0.30 (< 0.50 -> stays red).
    let dge_img = find_rb(&batch.readback_buffers, 3012);
    let dge_left = read_rgba(dge_img, ROW_PITCH as usize, 12, 32);
    let dge_right = read_rgba(dge_img, ROW_PITCH as usize, 52, 32);
    assert_eq!(
        dge_left,
        [0, 255, 0, 255],
        "SV_DepthGreaterEqual=0.65 must allow z=0.50 LESS probe (green)"
    );
    assert_eq!(
        dge_right,
        [255, 0, 0, 255],
        "SV_DepthGreaterEqual=0.30 must reject z=0.50 LESS probe (stay red)"
    );

    if has_bary {
        let bimg = find_rb(&batch.readback_buffers, 3011);
        // D3D12 Y-up viewport flip maps NDC (-1,-1) -> bottom-left, (1,-1) -> bottom-right,
        // (-1,1) -> top-left.
        let c0 = read_rgba(bimg, ROW_PITCH as usize, 4, 59);
        let c1 = read_rgba(bimg, ROW_PITCH as usize, 55, 59);
        let c2 = read_rgba(bimg, ROW_PITCH as usize, 4, 8);
        let inner = read_rgba(bimg, ROW_PITCH as usize, 18, 46);

        let sum_inner = u16::from(inner[0]) + u16::from(inner[1]) + u16::from(inner[2]);
        assert!(
            (248..=262).contains(&sum_inner),
            "barycentric RGB sum must be ~255 at interior, got {inner:?} (sum={sum_inner})"
        );
        assert!(
            inner[0] >= 35 && inner[1] >= 35 && inner[2] >= 35,
            "interior pixel must have all three barycentric weights > 0, got {inner:?}"
        );
        let dom = |p: [u8; 4]| {
            if p[0] > p[1] && p[0] > p[2] {
                0
            } else if p[1] > p[0] && p[1] > p[2] {
                1
            } else {
                2
            }
        };
        assert_ne!(
            dom(c0),
            dom(c1),
            "corners c0/c1 must differ: {c0:?} vs {c1:?}"
        );
        assert_ne!(
            dom(c1),
            dom(c2),
            "corners c1/c2 must differ: {c1:?} vs {c2:?}"
        );
        assert_ne!(
            dom(c0),
            dom(c2),
            "corners c0/c2 must differ: {c0:?} vs {c2:?}"
        );
        for p in [c0, c1, c2] {
            let max_c = p[0].max(p[1]).max(p[2]);
            assert!(
                max_c >= 200,
                "corner barycentric must peak near 255, got {p:?}"
            );
        }
        eprintln!("[entry352::bary] PASS: c0={c0:?} c1={c1:?} c2={c2:?} inner={inner:?}");
    }

    if has_stencil_export {
        let simg = find_rb(&batch.readback_buffers, 3014);
        let s0 = read_rgba(simg, ROW_PITCH as usize, 10, 32);
        let s1 = read_rgba(simg, ROW_PITCH as usize, 32, 32);
        let s2 = read_rgba(simg, ROW_PITCH as usize, 54, 32);
        assert_eq!(
            s0,
            [255, 0, 0, 255],
            "shader stencil_ref=11 must match red band"
        );
        assert_eq!(
            s1,
            [0, 255, 0, 255],
            "shader stencil_ref=42 must match green band"
        );
        assert_eq!(
            s2,
            [0, 0, 255, 255],
            "shader stencil_ref=99 must match blue band"
        );
        eprintln!("[entry352::stencil_export] PASS: s0={s0:?} s1={s1:?} s2={s2:?}");
    }

    eprintln!("[entry352::depth_ge] PASS: left={dge_left:?} right={dge_right:?}");
    let _ = std::fs::remove_dir_all(&cache_dir);
}
