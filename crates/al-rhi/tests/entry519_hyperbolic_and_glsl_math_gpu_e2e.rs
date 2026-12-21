//! Entry #519: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E verification for Entry #518
//! hyperbolic/angle math intrinsics (`radians`, `degrees`, `sinh`, `cosh`, `tanh`) alongside
//! core `GLSL.std.450` math intrinsics (`sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`,
//! `exp`, `exp2`, `log`, `log2`, `pow`, `sqrt`, `rsqrt`, `fma`, `frac`, `floor`, `ceil`,
//! `round`, `trunc`, `step`, `lerp`, `clamp`) in both `cs_6_6` and `ps_6_6`.
//!
//! Verifies exact CPU reference values within `1e-4`, zero leaks, and
//! `tracked_allocated_bytes() == 0` after teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const D3D12_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_ALL_GFX: u32 = SHADER_STAGE_VERTEX_BIT | SHADER_STAGE_FRAGMENT_BIT;

const FULLSCREEN_TRI_VS: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VsOut main(uint vid : SV_VertexID) {
    VsOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.uv = uv;
    o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return o;
}
"#;

const SHARED_MATH_CB: &str = r#"
cbuffer MathInputs : register(b0) {
    float4 gA; // (0.37, -0.82, 1.25, 2.75)
    float4 gB; // (45.0, 180.0, -1.5, 0.65)
    float4 gC; // (2.0, 3.0, 9.0, 0.25)
    float4 gD; // (-2.7, 1.4, 2.35, -0.4)
};
"#;

// 10 float4 slots covering all 28 requested intrinsics across dynamic CB inputs
// (avoiding constant folding so live GPU instructions execute every intrinsic).
const SHARED_MATH_HELPERS: &str = r#"
float4 eval_math_case(uint slot) {
    float a = gA.x; // 0.37
    float b = gA.y; // -0.82
    float c = gA.z; // 1.25
    float d = gA.w; // 2.75
    float deg0 = gB.x; // 45.0
    float deg1 = gB.y; // 180.0
    float neg = gB.z; // -1.5
    float u = gB.w; // 0.65
    float p_base = gC.x; // 2.0
    float p_exp = gC.y; // 3.0
    float sq_in = gC.z; // 9.0
    float frac_in = gC.w; // 0.25
    float r0 = gD.x; // -2.7
    float r1 = gD.y; // 1.4
    float r2 = gD.z; // 2.35
    float s_in = gD.w; // -0.4

    if (slot == 0u) {
        return float4(radians(deg0), radians(deg1), degrees(a), degrees(c));
    } else if (slot == 1u) {
        return float4(sinh(a), cosh(a), tanh(a), sinh(b));
    } else if (slot == 2u) {
        return float4(cosh(b), tanh(neg), sin(a), cos(a));
    } else if (slot == 3u) {
        return float4(tan(a), asin(a), acos(a), atan(a));
    } else if (slot == 4u) {
        return float4(atan2(a, c), atan2(b, neg), exp(a), exp2(c));
    } else if (slot == 5u) {
        return float4(log(c), log2(d), pow(p_base, p_exp), pow(c, p_base));
    } else if (slot == 6u) {
        return float4(sqrt(sq_in), rsqrt(sq_in), fma(a, c, d), fma(b, u, neg));
    } else if (slot == 7u) {
        return float4(frac(d), frac(r0), floor(r0), ceil(r0));
    } else if (slot == 8u) {
        return float4(round(r0), round(r1), trunc(r0), trunc(r2));
    } else if (slot == 9u) {
        return float4(
            step(u, c),
            step(c, u),
            lerp(neg, d, u),
            clamp(r0, s_in, c)
        );
    }
    return float4(clamp(d, s_in, c), clamp(frac_in, s_in, c), 0.0, 0.0);
}
"#;

const CASE_COUNT: usize = 11;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let base = if cfg!(windows) && std::path::Path::new(r"D:\AnotherLayer-cache\tmp").exists() {
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry519")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry519_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry519 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    eprintln!(
        "[entry519] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        info.device_name, info.vendor_id, info.device_id
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, cache_dir))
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
        .find(|b| b.kind == kind && b.register == reg && b.space == 0)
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

fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rt_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spirv),
        bindings,
        vs_inputs: Vec::new(),
        input_elements: Vec::new(),
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: false,
        depth_write: false,
        depth_func: D3D12_CMP_ALWAYS,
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
        rtv_formats: [rt_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    }
}

fn build_cb_bytes() -> [u8; 256] {
    let vals: [f32; 16] = [
        0.37, -0.82, 1.25, 2.75, // gA
        45.0, 180.0, -1.5, 0.65, // gB
        2.0, 3.0, 9.0, 0.25, // gC
        -2.7, 1.4, 2.35, -0.4, // gD
    ];
    let mut out = [0u8; 256];
    for (i, v) in vals.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    out
}

fn expected_math_cases() -> [[f32; 4]; CASE_COUNT] {
    let a = 0.37f32;
    let b = -0.82f32;
    let c = 1.25f32;
    let d = 2.75f32;
    let deg0 = 45.0f32;
    let deg1 = 180.0f32;
    let neg = -1.5f32;
    let u = 0.65f32;
    let p_base = 2.0f32;
    let p_exp = 3.0f32;
    let sq_in = 9.0f32;
    let frac_in = 0.25f32;
    let r0 = -2.7f32;
    let r1 = 1.4f32;
    let r2 = 2.35f32;
    let s_in = -0.4f32;

    let hlsl_frac = |x: f32| x - x.floor();
    let hlsl_step = |edge: f32, x: f32| if x >= edge { 1.0 } else { 0.0 };
    let hlsl_lerp = |x: f32, y: f32, t: f32| x + t * (y - x);

    [
        [
            deg0.to_radians(),
            deg1.to_radians(),
            a.to_degrees(),
            c.to_degrees(),
        ],
        [a.sinh(), a.cosh(), a.tanh(), b.sinh()],
        [b.cosh(), neg.tanh(), a.sin(), a.cos()],
        [a.tan(), a.asin(), a.acos(), a.atan()],
        [a.atan2(c), b.atan2(neg), a.exp(), c.exp2()],
        [c.ln(), d.log2(), p_base.powf(p_exp), c.powf(p_base)],
        [
            sq_in.sqrt(),
            1.0 / sq_in.sqrt(),
            a.mul_add(c, d),
            b.mul_add(u, neg),
        ],
        [hlsl_frac(d), hlsl_frac(r0), r0.floor(), r0.ceil()],
        [
            r0.round_ties_even(),
            r1.round_ties_even(),
            r0.trunc(),
            r2.trunc(),
        ],
        [
            hlsl_step(u, c),
            hlsl_step(c, u),
            hlsl_lerp(neg, d, u),
            r0.clamp(s_in, c),
        ],
        [d.clamp(s_in, c), frac_in.clamp(s_in, c), 0.0, 0.0],
    ]
}

fn assert_vec4_close(label: &str, got: [f32; 4], exp: [f32; 4], tol: f32) {
    for c in 0..4 {
        let diff = (got[c] - exp[c]).abs();
        assert!(
            diff <= tol && got[c].is_finite(),
            "{label} lane {c}: got={} exp={} diff={} (tol={tol})",
            got[c],
            exp[c],
            diff
        );
    }
}

#[test]
fn entry519_cs66_hyperbolic_and_glsl_math_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = open_executor("cs66_hyperbolic_math") else {
        return;
    };

    let cs_src = format!(
        r#"
{SHARED_MATH_CB}
RWStructuredBuffer<float4> gOut : register(u0);
{SHARED_MATH_HELPERS}
[numthreads({CASE_COUNT}, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {{
    gOut[dtid.x] = eval_math_case(dtid.x);
}}
"#
    );

    let (cs_spv, cs_bindings) =
        compile_hlsl_opt("entry519_cs.hlsl", &cs_src, "CSMain", "cs_6_6", 0);
    let cb_binding = find_binding(&cs_bindings, 0, 0);
    let uav_binding = find_binding(&cs_bindings, 4, 0);

    let cb_bytes = build_cb_bytes();
    let out_bytes = CASE_COUNT * 16;

    let resources = vec![
        make_buffer_spec(51901, 256, true, false),
        make_buffer_spec(51902, out_bytes as u64, false, false),
        make_buffer_spec(51903, out_bytes as u64, false, true),
    ];
    let pso = D3d12ExecComputePsoSpec {
        id: 51910,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    };
    let cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: 51910,
            x: 1,
            y: 1,
            z: 1,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cb_binding,
                    kind: 0,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: 51901,
                        offset: 0,
                        size: 256,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: uav_binding,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 51902,
                        offset: 0,
                        size: out_bytes as u64,
                    },
                },
            ],
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 51903,
            dst_offset: 0,
            src_id: 51902,
            src_offset: 0,
            num_bytes: out_bytes as u64,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[(51901, &cb_bytes)],
            &[(51903, out_bytes)],
            &[],
            &[pso],
            &cmds,
            None,
        )
        .expect("cs_6_6 execute_batch");
    assert_eq!(res.compute_dispatches, 1);
    let rb = &res.readback_buffers[0].1;

    let expected = expected_math_cases();
    for (slot, exp) in expected.iter().enumerate() {
        let base = slot * 16;
        let got = [
            f32::from_le_bytes(rb[base..base + 4].try_into().unwrap()),
            f32::from_le_bytes(rb[base + 4..base + 8].try_into().unwrap()),
            f32::from_le_bytes(rb[base + 8..base + 12].try_into().unwrap()),
            f32::from_le_bytes(rb[base + 12..base + 16].try_into().unwrap()),
        ];
        assert_vec4_close(&format!("cs_6_6_slot_{slot}"), got, *exp, 1e-4);
    }

    for rid in [51901u64, 51902, 51903] {
        exec.destroy_resource(rid);
    }
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    exec.retire_completed();
    let _ = exec.evict_resources(&[51901, 51902, 51903]);
    assert_eq!(exec.tracked_allocated_bytes(), 0);
    let ring = exec.ring_retirement_stats();
    assert_eq!(ring.active_slab_count, 0);
    assert_eq!(ring.pending_res_destroys, 0);
    assert_eq!(ring.pending_slab_retires, 0);

    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry519_ps66_hyperbolic_and_glsl_math_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = open_executor("ps66_hyperbolic_math") else {
        return;
    };

    let (vs_spv, _) = compile_hlsl_opt("entry519_vs.hlsl", FULLSCREEN_TRI_VS, "main", "vs_6_6", 0);
    let ps_src = format!(
        r#"
{SHARED_MATH_CB}
{SHARED_MATH_HELPERS}
float4 PSMain(float4 pos : SV_Position) : SV_Target0 {{
    uint x = (uint)pos.x;
    uint y = (uint)pos.y;
    uint slot = y * 4u + x;
    return eval_math_case(slot);
}}
"#
    );
    let (ps_spv, ps_bindings) = compile_hlsl_opt(
        "entry519_ps.hlsl",
        &ps_src,
        "PSMain",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let cb_binding = find_binding(&ps_bindings, 0, 0);
    let cb_bytes = build_cb_bytes();

    // 4x3 RGBA32F render target = 12 pixels covering all 11 math slots.
    let w = 4u32;
    let h = 3u32;
    let row_pitch = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    let rb_size = (row_pitch * h) as usize;
    let resources = vec![
        make_buffer_spec(51921, 256, true, false),
        make_tex2d_spec(51922, w, h, DXGI_FORMAT_R32G32B32A32_FLOAT, true),
        make_buffer_spec(51923, rb_size as u64, false, true),
    ];
    let pso = make_gfx_pso(
        51930,
        vs_spv,
        ps_spv,
        ps_bindings,
        DXGI_FORMAT_R32G32B32A32_FLOAT,
    );
    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: 51922,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(51922, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 51930,
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: cb_binding,
                kind: 0,
                stages: SHADER_STAGE_ALL_GFX,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: 51921,
                    offset: 0,
                    size: 256,
                },
            }],
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 51923,
            dst_offset: 0,
            row_pitch,
            width: w,
            height: h,
            src_tex_id: 51922,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[(51921, &cb_bytes)],
            &[(51923, rb_size)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("ps_6_6 execute_batch");
    assert_eq!(res.draw_calls, 1);
    let rb = &res.readback_buffers[0].1;

    let expected = expected_math_cases();
    for (slot, exp) in expected.iter().enumerate() {
        let x = slot % (w as usize);
        let y = slot / (w as usize);
        let base = y * (row_pitch as usize) + x * 16;
        let got = [
            f32::from_le_bytes(rb[base..base + 4].try_into().unwrap()),
            f32::from_le_bytes(rb[base + 4..base + 8].try_into().unwrap()),
            f32::from_le_bytes(rb[base + 8..base + 12].try_into().unwrap()),
            f32::from_le_bytes(rb[base + 12..base + 16].try_into().unwrap()),
        ];
        assert_vec4_close(&format!("ps_6_6_slot_{slot}"), got, *exp, 1e-4);
    }

    for rid in [51921u64, 51922, 51923] {
        exec.destroy_resource(rid);
    }
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    exec.retire_completed();
    let _ = exec.evict_resources(&[51921, 51922, 51923]);
    assert_eq!(exec.tracked_allocated_bytes(), 0);
    let ring = exec.ring_retirement_stats();
    assert_eq!(ring.active_slab_count, 0);
    assert_eq!(ring.pending_res_destroys, 0);
    assert_eq!(ring.pending_slab_retires, 0);

    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
