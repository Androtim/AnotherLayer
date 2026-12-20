//! Entry #364: Live Vulkan GPU E2E verification for Entry #362 HLSL compiler additions
//! through the pure-Rust HLSL -> DXBC -> SPIR-V -> `spv_opt` -> `D3d12VkExecutor` pipeline:
//! 1. SM 5.1/6.0 `ConstantBuffer<StructType>` with multi-space register bindings
//!    (`register(b0, space0)` + `register(b0, space1)` + `ConstantBuffer<T>[3]` at
//!    `register(b1, space2)` + multi-space UAVs `register(u0, space0)` / `register(u0, space1)`),
//!    verified via exact numeric readback across `cs_5_1` and `cs_6_0`.
//! 2. Nested struct arrays and explicit/implicit `row_major` vs `column_major`
//!    `float3x4`, `float4x3`, and `float4x4` matrix cbuffer packing (including dynamic
//!    nested struct array indexing, dynamic matrix row indexing, and `transpose(...)`)
//!    verified via exact numeric readback against a Rust reference evaluator.
//! 3. Complex HLSL control flow: `switch`/`case` multi-label cases, intentional
//!    fallthrough, `default` in the middle, nested loop `break` vs `switch` `break`,
//!    nested `switch`, empty `switch`, high-bit `uint` hex case literal, `switch` nested
//!    inside `do-while` with `continue` (header `first_iter` guard), and nested `do-while`
//!    loops with `continue`/`break`, verified via exact integer readback.
//! 4. User-defined overloaded helper functions (by arity, scalar/vector type, and struct
//!    type, with unused overload reachability pruning) and `out`/`inout` struct, vector,
//!    swizzle, and dynamically indexed local array parameters, verified via exact numeric
//!    readback.
//! 5. `static const` lookup tables (`float4` palette LUT, unsized `float4[]` LUT, and
//!    `int2` kernel offsets indexed dynamically per pixel/thread) drawn live to an
//!    `RGBA8_UNORM` render target (with multi-space VS/PS `ConstantBuffer<T>` bindings)
//!    plus `cs_6_0` exact IEEE-754 bit-level readback.
//!
//! All live GPU tests skip gracefully on headless CI runners lacking a Vulkan adapter.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor,
};
use al_rhi::vulkan::VulkanDevice;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_dxbc_to_spirv, compile_hlsl_to_dxbc, parse_dxbc_container, validate_spirv,
    DxbcBindingKind, DxbcSpirvBinding, HlslCompileOptions, WaveTarget,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3DCOMPILE_PACK_MATRIX_ROW_MAJOR: u32 = 0x0000_0008;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry364_{label}_{nanos}"));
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

fn merge_bindings(lists: &[&[D3d12ExecShaderBindingSpec]]) -> Vec<D3d12ExecShaderBindingSpec> {
    let mut out = Vec::new();
    for list in lists {
        for b in *list {
            if !out.iter().any(|existing: &D3d12ExecShaderBindingSpec| {
                existing.spirv_binding == b.spirv_binding
            }) {
                out.push(*b);
            }
        }
    }
    out
}

fn find_binding_space(
    bindings: &[D3d12ExecShaderBindingSpec],
    kind: u32,
    register: u32,
    space: u32,
) -> D3d12ExecShaderBindingSpec {
    *bindings
        .iter()
        .find(|b| b.kind == kind && b.register == register && b.space == space)
        .unwrap_or_else(|| {
            panic!("missing binding kind={kind} reg={register} space={space} in {bindings:?}")
        })
}

fn try_create_executor(label: &str) -> Option<(D3d12VkExecutor, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry364 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    eprintln!(
        "[entry364] {label}: adapter=`{}` vendor=0x{:04x} desc_idx={} partial={} uab={} rt_arr={}",
        info.device_name,
        info.vendor_id,
        info.capabilities.descriptor_indexing,
        info.capabilities.partially_bound,
        info.capabilities.update_after_bind,
        info.capabilities.runtime_descriptor_array,
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, cache_dir))
}

struct CompiledStage {
    spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
    cb_sizes: Vec<(String, u32)>,
}

fn compile_hlsl_stage_opt_flags(
    label: &str,
    hlsl: &str,
    entry: &str,
    target: &str,
    flags: u32,
) -> CompiledStage {
    let dxbc = compile_hlsl_to_dxbc(
        hlsl,
        &HlslCompileOptions {
            source_name: &format!("{label}.hlsl"),
            entry_point: entry,
            target,
            defines: &[],
            flags,
        },
    )
    .unwrap_or_else(|e| panic!("HLSL compile failed ({label} {entry} {target}): {e}\n---\n{hlsl}"));

    let container = parse_dxbc_container(&dxbc)
        .unwrap_or_else(|e| panic!("parse_dxbc_container failed ({label}): {e:?}"));
    let cb_sizes = container
        .constant_buffers
        .iter()
        .map(|cb| (cb.name.clone(), cb.size_bytes))
        .collect();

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
        cb_sizes,
    }
}

fn compile_hlsl_stage_opt(label: &str, hlsl: &str, entry: &str, target: &str) -> CompiledStage {
    compile_hlsl_stage_opt_flags(label, hlsl, entry, target, 0)
}

#[allow(clippy::too_many_arguments)]
fn run_batch(
    exec: &mut D3d12VkExecutor,
    resources: &[D3d12ExecResourceSpec],
    uploads: &[(u64, &[u8])],
    readback_targets: &[(u64, usize)],
    gfx_psos: &[D3d12ExecGraphicsPsoSpec],
    cmp_psos: &[D3d12ExecComputePsoSpec],
    cmds: &[D3d12ExecCommand],
    label: &str,
) -> Vec<(u64, Vec<u8>)> {
    exec.execute_batch_on_queue(
        D3d12ExecQueueKind::Direct,
        resources,
        uploads,
        readback_targets,
        gfx_psos,
        cmp_psos,
        cmds,
        &[],
        &[],
        true,
        None,
    )
    .unwrap_or_else(|e| panic!("{label} failed: {e:?}"))
    .readback_buffers
}

fn default_gfx_pso(
    id: u64,
    vs: CompiledStage,
    ps: CompiledStage,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv: vs.spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps.spirv),
        bindings,
        vs_inputs: vs.vs_inputs,
        input_elements,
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
        rtv_formats: [rtv_format; 8],
        dsv_format: 0,
    }
}

fn buffer_spec(
    id: u64,
    size_bytes: usize,
    is_upload: bool,
    is_readback: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: size_bytes as u64,
            is_upload,
            is_readback,
        },
        placed_heap: None,
    }
}

fn tex2d_spec(
    id: u64,
    width: u32,
    height: u32,
    mip_levels: u32,
    dxgi_format: u32,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels,
            dxgi_format,
            is_depth: false,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, b)| b.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
}

fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn i32s_to_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bytes_to_f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn bytes_to_i32s(bytes: &[u8]) -> Vec<i32> {
    bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn bytes_to_u32s(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn pad_to_256(bytes: Vec<u8>) -> Vec<u8> {
    let mut out = bytes;
    let aligned = out.len().div_ceil(256) * 256;
    out.resize(aligned.max(256), 0);
    out
}

fn pad_rows_to_256(src: &[u8], width: usize, height: usize, bpp: usize) -> (Vec<u8>, u32) {
    let unpadded = width * bpp;
    let pitch = unpadded.div_ceil(256) * 256;
    let mut out = vec![0u8; pitch * height];
    for y in 0..height {
        let src_off = y * unpadded;
        let dst_off = y * pitch;
        out[dst_off..dst_off + unpadded].copy_from_slice(&src[src_off..src_off + unpadded]);
    }
    (out, pitch as u32)
}

fn read_rgba(buf: &[u8], row_pitch: usize, x: usize, y: usize) -> [u8; 4] {
    let off = y * row_pitch + x * 4;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

fn assert_rgba_near(actual: [u8; 4], expected: [u8; 4], tol: u8, label: &str) {
    for c in 0..4 {
        let diff = actual[c].abs_diff(expected[c]);
        assert!(
            diff <= tol,
            "{label}: channel {c} expected {expected:?}, got {actual:?} (diff={diff} > tol={tol})"
        );
    }
}

fn assert_f32_near(actual: f32, expected: f32, tol: f32, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: expected {expected} (0x{:08x}), got {actual} (0x{:08x}), diff={diff} > tol={tol}",
        expected.to_bits(),
        actual.to_bits()
    );
}

fn assert_f32x4_near(actual: [f32; 4], expected: [f32; 4], tol: f32, label: &str) {
    for c in 0..4 {
        assert_f32_near(actual[c], expected[c], tol, &format!("{label}[{c}]"));
    }
}

fn fullscreen_quad_vb() -> Vec<u8> {
    #[rustfmt::skip]
    let verts: [f32; 24] = [
        -1.0, -1.0, 0.0, 1.0,
         1.0, -1.0, 1.0, 1.0,
         1.0,  1.0, 1.0, 0.0,
        -1.0, -1.0, 0.0, 1.0,
         1.0,  1.0, 1.0, 0.0,
        -1.0,  1.0, 0.0, 0.0,
    ];
    f32s_to_bytes(&verts)
}

fn quad_input_elements() -> Vec<D3d12ExecInputElement> {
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
            semantic_name: "TEXCOORD".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 8,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn dot4(a: [f32; 4], b: [f32; 4]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

#[test]
fn entry364_cbuffer_struct_multi_space_compute_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("cbuffer_multi_space") else {
        return;
    };

    let cs_hlsl = r#"
        struct FrameParams {
            row_major float4x4 xform;
            float4 bias;
        };
        struct MaterialParams {
            float4 tint;
            float4 params;
        };
        struct LightParams {
            float4 pos_radius;
            float4 color;
        };

        ConstantBuffer<FrameParams> cb_frame : register(b0, space0);
        ConstantBuffer<MaterialParams> cb_mat : register(b0, space1);
        ConstantBuffer<LightParams> cb_lights[3] : register(b1, space2);

        RWStructuredBuffer<float4> out_a : register(u0, space0);
        RWStructuredBuffer<float4> out_b : register(u0, space1);

        [numthreads(8, 1, 1)]
        void CSMain(uint3 tid : SV_DispatchThreadID) {
            float f = float(tid.x);
            float4 v = float4(f + 1.0f, f * 0.5f - 2.0f, 3.0f - f * 0.25f, 1.0f);
            float4 p = mul(cb_frame.xform, v) + cb_frame.bias;
            float4 lights_sum = cb_lights[0].color * 1.0f
                              + cb_lights[1].color * 2.0f
                              + cb_lights[2].color * 4.0f;
            out_a[tid.x] = p * cb_mat.tint + lights_sum;
            out_b[tid.x] = float4(
                cb_lights[0].pos_radius.w + cb_mat.params.x,
                cb_lights[1].pos_radius.w + cb_mat.params.y,
                cb_lights[2].pos_radius.w + cb_mat.params.z,
                cb_mat.params.w + cb_frame.bias.w
            );
        }
    "#;

    // Distinct row-major 4x4 matrix so any transpose or space-aliasing bug stands out.
    let xform_rows: [[f32; 4]; 4] = [
        [2.0, -1.0, 0.5, 3.0],
        [0.25, 3.0, -2.0, -1.5],
        [-0.5, 1.5, 4.0, 0.75],
        [0.0, 0.5, -0.25, 2.0],
    ];
    let bias: [f32; 4] = [10.0, -20.0, 30.0, 4.5];
    let tint: [f32; 4] = [1.5, -2.0, 0.75, 1.25];
    let params: [f32; 4] = [11.0, 22.0, 33.0, 44.0];
    let lights_pos: [[f32; 4]; 3] = [
        [1.0, 2.0, 3.0, 101.0],
        [4.0, 5.0, 6.0, 202.0],
        [7.0, 8.0, 9.0, 303.0],
    ];
    let lights_col: [[f32; 4]; 3] = [
        [0.5, 1.0, 1.5, 2.0],
        [2.5, 3.0, 3.5, 4.0],
        [4.5, 5.0, 5.5, 6.0],
    ];

    let mut cb_frame_f = Vec::with_capacity(20);
    for r in &xform_rows {
        cb_frame_f.extend_from_slice(r);
    }
    cb_frame_f.extend_from_slice(&bias);
    let cb_frame_bytes = pad_to_256(f32s_to_bytes(&cb_frame_f));

    let mut cb_mat_f = Vec::with_capacity(8);
    cb_mat_f.extend_from_slice(&tint);
    cb_mat_f.extend_from_slice(&params);
    let cb_mat_bytes = pad_to_256(f32s_to_bytes(&cb_mat_f));

    let mut cb_light_bytes = Vec::new();
    for i in 0..3 {
        let mut lf = Vec::with_capacity(8);
        lf.extend_from_slice(&lights_pos[i]);
        lf.extend_from_slice(&lights_col[i]);
        cb_light_bytes.push(pad_to_256(f32s_to_bytes(&lf)));
    }

    const COUNT: usize = 8;
    const OUT_BYTES: usize = COUNT * 16;

    for (idx, target) in ["cs_5_1", "cs_6_0"].iter().enumerate() {
        let cs = compile_hlsl_stage_opt(
            &format!("entry364_cb_spaces_{target}"),
            cs_hlsl,
            "CSMain",
            target,
        );
        eprintln!("[entry364] {target} bindings: {:?}", cs.bindings);

        let b_frame = find_binding_space(&cs.bindings, 0, 0, 0);
        let b_mat = find_binding_space(&cs.bindings, 0, 0, 1);
        let b_uav_a = find_binding_space(&cs.bindings, 4, 0, 0);
        let b_uav_b = find_binding_space(&cs.bindings, 4, 0, 1);

        assert_ne!(
            b_frame.spirv_binding, b_mat.spirv_binding,
            "{target}: b0 space0 and b0 space1 must have distinct spirv_binding"
        );
        assert_ne!(
            b_uav_a.spirv_binding, b_uav_b.spirv_binding,
            "{target}: u0 space0 and u0 space1 must have distinct spirv_binding"
        );

        let id_base = (idx as u64) * 20;
        let mut dispatch_bindings = vec![
            D3d12ExecBoundSlot {
                spirv_binding: b_frame.spirv_binding,
                kind: b_frame.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: id_base + 1,
                    offset: 0,
                    size: 256,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: b_mat.spirv_binding,
                kind: b_mat.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: id_base + 2,
                    offset: 0,
                    size: 256,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: b_uav_a.spirv_binding,
                kind: b_uav_a.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: id_base + 10,
                    offset: 0,
                    size: OUT_BYTES as u64,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: b_uav_b.spirv_binding,
                kind: b_uav_b.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: id_base + 11,
                    offset: 0,
                    size: OUT_BYTES as u64,
                },
            },
        ];

        // Support either per-element ConstantBuffer slots (b1..b3, space2) or a single array binding.
        let light_bindings: Vec<_> = cs
            .bindings
            .iter()
            .filter(|b| b.kind == 0 && b.space == 2 && b.register >= 1)
            .copied()
            .collect();
        assert!(
            !light_bindings.is_empty(),
            "{target}: expected ConstantBuffer bindings for cb_lights[3] in space2, got {:?}",
            cs.bindings
        );
        if light_bindings.len() == 3 {
            for i in 0..3u32 {
                let b_l = find_binding_space(&cs.bindings, 0, 1 + i, 2);
                dispatch_bindings.push(D3d12ExecBoundSlot {
                    spirv_binding: b_l.spirv_binding,
                    kind: b_l.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: id_base + 3 + u64::from(i),
                        offset: 0,
                        size: 256,
                    },
                });
            }
        } else {
            let b_l = find_binding_space(&cs.bindings, 0, 1, 2);
            dispatch_bindings.push(D3d12ExecBoundSlot {
                spirv_binding: b_l.spirv_binding,
                kind: b_l.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::DescriptorArray(
                    (0..3u32)
                        .map(|i| {
                            (
                                i,
                                D3d12ExecResolvedBinding::UniformBuffer {
                                    resource_id: id_base + 3 + u64::from(i),
                                    offset: 0,
                                    size: 256,
                                },
                            )
                        })
                        .collect(),
                ),
            });
        }

        let id_base = (idx as u64) * 20;
        let resources = vec![
            buffer_spec(id_base + 1, cb_frame_bytes.len(), true, false),
            buffer_spec(id_base + 2, cb_mat_bytes.len(), true, false),
            buffer_spec(id_base + 3, cb_light_bytes[0].len(), true, false),
            buffer_spec(id_base + 4, cb_light_bytes[1].len(), true, false),
            buffer_spec(id_base + 5, cb_light_bytes[2].len(), true, false),
            buffer_spec(id_base + 10, OUT_BYTES, false, true),
            buffer_spec(id_base + 11, OUT_BYTES, false, true),
        ];
        let uploads: Vec<(u64, &[u8])> = vec![
            (id_base + 1, &cb_frame_bytes),
            (id_base + 2, &cb_mat_bytes),
            (id_base + 3, &cb_light_bytes[0]),
            (id_base + 4, &cb_light_bytes[1]),
            (id_base + 5, &cb_light_bytes[2]),
        ];
        let pso_id = 364_001 + idx as u64;
        let cmp_pso = D3d12ExecComputePsoSpec {
            id: pso_id,
            cs_spirv: cs.spirv,
            bindings: cs.bindings,
        };
        let cmds = vec![D3d12ExecCommand::Dispatch {
            pso_id,
            bindings: dispatch_bindings,
            x: 1,
            y: 1,
            z: 1,
        }];
        let rbs = run_batch(
            &mut exec,
            &resources,
            &uploads,
            &[(id_base + 10, OUT_BYTES), (id_base + 11, OUT_BYTES)],
            &[],
            &[cmp_pso],
            &cmds,
            &format!("entry364_cb_spaces_{target}"),
        );

        let out_a = bytes_to_f32s(find_rb(&rbs, id_base + 10));
        let out_b = bytes_to_f32s(find_rb(&rbs, id_base + 11));
        for tid in 0..COUNT {
            let f = tid as f32;
            let v = [f + 1.0, f * 0.5 - 2.0, 3.0 - f * 0.25, 1.0];
            let mut exp_a = [0.0f32; 4];
            for c in 0..4 {
                let p_c = dot4(xform_rows[c], v) + bias[c];
                let ls_c = lights_col[0][c] * 1.0 + lights_col[1][c] * 2.0 + lights_col[2][c] * 4.0;
                exp_a[c] = p_c * tint[c] + ls_c;
            }
            let exp_b = [
                lights_pos[0][3] + params[0],
                lights_pos[1][3] + params[1],
                lights_pos[2][3] + params[2],
                params[3] + bias[3],
            ];
            let act_a = [
                out_a[tid * 4],
                out_a[tid * 4 + 1],
                out_a[tid * 4 + 2],
                out_a[tid * 4 + 3],
            ];
            let act_b = [
                out_b[tid * 4],
                out_b[tid * 4 + 1],
                out_b[tid * 4 + 2],
                out_b[tid * 4 + 3],
            ];
            assert_f32x4_near(act_a, exp_a, 1e-4, &format!("{target} out_a[{tid}]"));
            assert_f32x4_near(act_b, exp_b, 1e-4, &format!("{target} out_b[{tid}]"));
        }
    }

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry364_nested_struct_arrays_and_matrix_packing_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("nested_struct_matrix_packing") else {
        return;
    };

    // Part A: Explicit nested struct arrays + column_major float4x3/float4x4 + row_major float3x4
    // + dynamic struct array indexing + dynamic matrix row indexing + transpose.
    let cs_hlsl = r#"
        struct Inner {
            float a;
            float4 b;
            float c;
        };
        struct Nested {
            float s0;
            column_major float4x3 col_m;
            row_major float3x4 row_m;
            float3 tail;
        };
        struct Outer {
            float hdr;
            Inner inners[2];
            Nested mats[2];
            column_major float4x4 vp;
            row_major float3x4 skin;
            float end_s;
        };

        ConstantBuffer<Outer> g_cb : register(b0, space1);
        RWStructuredBuffer<float4> out_buf : register(u0, space0);

        [numthreads(8, 1, 1)]
        void CSMain(uint3 tid : SV_DispatchThreadID) {
            uint idx = tid.x;
            uint i = idx & 1u;
            uint r3 = idx % 3u;
            uint r4 = idx & 3u;
            float4 pos = float4(float(idx) + 1.0f, float(idx) * 0.5f - 1.5f, 2.25f, 1.0f);

            Inner inn = g_cb.inners[i];
            Nested nm = g_cb.mats[i];

            float3 p3 = mul(pos, nm.col_m);
            float4 p4 = mul(float4(p3, 1.0f), g_cb.vp);
            float3 r_vec = mul(nm.row_m, p4) + mul(g_cb.skin, pos);
            float4 dyn_vp_row = g_cb.vp[r4];
            float4 dyn_skin_row = g_cb.skin[r3];
            float4x3 tr = transpose(nm.row_m);
            float3 tp = mul(tr, r_vec).xyz;

            out_buf[idx * 3u + 0u] = p4;
            out_buf[idx * 3u + 1u] = float4(tp, g_cb.hdr + inn.a + inn.c + g_cb.end_s + nm.s0);
            out_buf[idx * 3u + 2u] = dyn_vp_row + dyn_skin_row + inn.b + float4(nm.tail, 0.0f);
        }
    "#;

    let cs = compile_hlsl_stage_opt("entry364_nested_cb", cs_hlsl, "CSMain", "cs_6_0");
    let cb_size = cs
        .cb_sizes
        .iter()
        .find(|(n, _)| n == "g_cb")
        .map(|(_, s)| *s)
        .expect("missing g_cb in RDEF");
    assert_eq!(cb_size, 31 * 16, "g_cb must pack to 31 vec4s (496 bytes)");

    // Build exact 31-vec4 HLSL cbuffer layout with non-symmetric deterministic values.
    let hdr = 1.25f32;
    let inners: [(f32, [f32; 4], f32); 2] = [
        (2.0, [0.5, -1.0, 1.5, -2.0], 3.5),
        (-4.0, [2.5, 3.0, -3.5, 4.0], 5.25),
    ];
    // col_m is float4x3 stored as 3 columns (each column is a 4-float vec4 in column_major).
    // row_m is float3x4 stored as 3 rows (each row is a 4-float vec4 in row_major).
    type MatEntry = (f32, [[f32; 4]; 3], [[f32; 4]; 3], [f32; 3]);
    let mats: [MatEntry; 2] = [
        (
            7.0,
            [
                [1.0, 0.25, -0.5, 2.0],
                [-0.5, 1.5, 0.25, -1.0],
                [0.75, -0.25, 2.0, 0.5],
            ],
            [
                [1.25, -0.5, 0.25, 1.0],
                [0.5, 0.75, -1.25, 2.0],
                [-0.25, 1.0, 0.5, -1.5],
            ],
            [10.0, 20.0, 30.0],
        ),
        (
            -9.0,
            [
                [0.5, 1.25, 0.75, -0.5],
                [1.0, -0.75, 0.5, 1.5],
                [-0.25, 0.5, -1.5, 2.25],
            ],
            [
                [0.25, 1.0, -0.75, 0.5],
                [-1.5, 0.25, 0.5, 1.25],
                [0.75, -0.5, 1.5, -0.25],
            ],
            [40.0, 50.0, 60.0],
        ),
    ];
    // vp is column_major float4x4: vp_cols[c][r].
    let vp_cols: [[f32; 4]; 4] = [
        [0.5, -0.25, 0.125, 0.0],
        [0.125, 0.75, -0.5, 0.25],
        [-0.25, 0.5, 0.625, -0.125],
        [1.0, -2.0, 3.0, 1.0],
    ];
    // skin is row_major float3x4: skin_rows[r][c].
    let skin_rows: [[f32; 4]; 3] = [
        [0.5, 1.0, -0.5, 2.0],
        [-1.0, 0.25, 1.5, -3.0],
        [0.75, -0.5, 0.25, 4.0],
    ];
    let end_s = 17.75f32;

    let mut cb_vec4s: Vec<[f32; 4]> = Vec::with_capacity(31);
    cb_vec4s.push([hdr, 0.0, 0.0, 0.0]);
    for &(a, b, c) in &inners {
        cb_vec4s.push([a, 0.0, 0.0, 0.0]);
        cb_vec4s.push(b);
        cb_vec4s.push([c, 0.0, 0.0, 0.0]);
    }
    for &(s0, col_m, row_m, tail) in &mats {
        cb_vec4s.push([s0, 0.0, 0.0, 0.0]);
        cb_vec4s.extend_from_slice(&col_m);
        cb_vec4s.extend_from_slice(&row_m);
        cb_vec4s.push([tail[0], tail[1], tail[2], 0.0]);
    }
    cb_vec4s.extend_from_slice(&vp_cols);
    cb_vec4s.extend_from_slice(&skin_rows);
    cb_vec4s.push([end_s, 0.0, 0.0, 0.0]);
    assert_eq!(cb_vec4s.len(), 31);

    let mut cb_floats = Vec::with_capacity(31 * 4);
    for v in &cb_vec4s {
        cb_floats.extend_from_slice(v);
    }
    let cb_bytes = pad_to_256(f32s_to_bytes(&cb_floats));

    const COUNT: usize = 8;
    const OUT_BYTES: usize = COUNT * 3 * 16;

    let b_cb = find_binding_space(&cs.bindings, 0, 0, 1);
    let b_out = find_binding_space(&cs.bindings, 4, 0, 0);

    let rbs = run_batch(
        &mut exec,
        &[
            buffer_spec(1, cb_bytes.len(), true, false),
            buffer_spec(2, OUT_BYTES, false, true),
        ],
        &[(1, &cb_bytes)],
        &[(2, OUT_BYTES)],
        &[],
        &[D3d12ExecComputePsoSpec {
            id: 364_010,
            cs_spirv: cs.spirv,
            bindings: cs.bindings,
        }],
        &[D3d12ExecCommand::Dispatch {
            pso_id: 364_010,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_cb.spirv_binding,
                    kind: b_cb.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: 1,
                        offset: 0,
                        size: cb_bytes.len() as u64,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_out.spirv_binding,
                    kind: b_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 2,
                        offset: 0,
                        size: OUT_BYTES as u64,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        }],
        "entry364_nested_struct_matrix_packing",
    );

    let out_f = bytes_to_f32s(find_rb(&rbs, 2));
    for idx in 0..COUNT {
        let i = idx & 1;
        let r3 = idx % 3;
        let r4 = idx & 3;
        let pos = [idx as f32 + 1.0, idx as f32 * 0.5 - 1.5, 2.25, 1.0];
        let (inn_a, inn_b, inn_c) = inners[i];
        let (nm_s0, col_m, row_m, nm_tail) = mats[i];

        // mul(pos, nm.col_m): row-vector * 4x3 = dot(pos, col_k)
        let p3 = [
            dot4(pos, col_m[0]),
            dot4(pos, col_m[1]),
            dot4(pos, col_m[2]),
        ];
        let p3_4 = [p3[0], p3[1], p3[2], 1.0];
        // mul(float4(p3, 1.0), g_cb.vp): row-vector * 4x4 = dot(p3_4, vp_col_k)
        let p4 = [
            dot4(p3_4, vp_cols[0]),
            dot4(p3_4, vp_cols[1]),
            dot4(p3_4, vp_cols[2]),
            dot4(p3_4, vp_cols[3]),
        ];
        // mul(nm.row_m, p4) + mul(g_cb.skin, pos)
        let r_vec = [
            dot4(row_m[0], p4) + dot4(skin_rows[0], pos),
            dot4(row_m[1], p4) + dot4(skin_rows[1], pos),
            dot4(row_m[2], p4) + dot4(skin_rows[2], pos),
        ];
        // g_cb.vp[r4] returns logical row r4 of column_major vp:
        let dyn_vp_row = [
            vp_cols[0][r4],
            vp_cols[1][r4],
            vp_cols[2][r4],
            vp_cols[3][r4],
        ];
        // g_cb.skin[r3] returns logical row r3 of row_major skin:
        let dyn_skin_row = skin_rows[r3];
        // transpose(nm.row_m) is 4x3 with row k = [row_m[0][k], row_m[1][k], row_m[2][k]]
        let tp = [
            dot3([row_m[0][0], row_m[1][0], row_m[2][0]], r_vec),
            dot3([row_m[0][1], row_m[1][1], row_m[2][1]], r_vec),
            dot3([row_m[0][2], row_m[1][2], row_m[2][2]], r_vec),
        ];

        let exp0 = p4;
        let exp1 = [tp[0], tp[1], tp[2], hdr + inn_a + inn_c + end_s + nm_s0];
        let exp2 = [
            dyn_vp_row[0] + dyn_skin_row[0] + inn_b[0] + nm_tail[0],
            dyn_vp_row[1] + dyn_skin_row[1] + inn_b[1] + nm_tail[1],
            dyn_vp_row[2] + dyn_skin_row[2] + inn_b[2] + nm_tail[2],
            dyn_vp_row[3] + dyn_skin_row[3] + inn_b[3],
        ];
        let base = idx * 12;
        assert_f32x4_near(
            [
                out_f[base],
                out_f[base + 1],
                out_f[base + 2],
                out_f[base + 3],
            ],
            exp0,
            1e-3,
            &format!("nested[{idx}].out0"),
        );
        assert_f32x4_near(
            [
                out_f[base + 4],
                out_f[base + 5],
                out_f[base + 6],
                out_f[base + 7],
            ],
            exp1,
            1e-3,
            &format!("nested[{idx}].out1"),
        );
        assert_f32x4_near(
            [
                out_f[base + 8],
                out_f[base + 9],
                out_f[base + 10],
                out_f[base + 11],
            ],
            exp2,
            1e-3,
            &format!("nested[{idx}].out2"),
        );
    }

    // Part B: Implicit packing flip with D3DCOMPILE_PACK_MATRIX_ROW_MAJOR (0x8) vs default column_major.
    let asym_hlsl = r#"
        struct Asym {
            float lead;
            float3x4 m34;
            float trail;
        };
        ConstantBuffer<Asym> u_a : register(b0, space0);
        RWStructuredBuffer<float4> out_buf : register(u0, space0);
        [numthreads(1, 1, 1)]
        void CSMain() {
            float4 p = float4(1.0f, 2.0f, 3.0f, 4.0f);
            float3 r = mul(u_a.m34, p);
            out_buf[0] = float4(r, u_a.lead + u_a.trail);
        }
    "#;
    let lead = 3.5f32;
    let trail = -1.25f32;
    // Logical 3x4 matrix M[r][c]
    let m34: [[f32; 4]; 3] = [
        [1.0, 2.0, 3.0, 4.0],
        [-1.0, 0.5, 2.0, -0.5],
        [0.25, -2.0, 1.5, 3.0],
    ];
    let p = [1.0f32, 2.0, 3.0, 4.0];
    let exp_asym = [
        dot4(m34[0], p),
        dot4(m34[1], p),
        dot4(m34[2], p),
        lead + trail,
    ];

    // Column-major packing: 1 + 4 + 1 = 6 vec4s
    let mut col_vec4s = vec![[lead, 0.0, 0.0, 0.0]];
    col_vec4s.extend((0..4).map(|c| [m34[0][c], m34[1][c], m34[2][c], 0.0]));
    col_vec4s.push([trail, 0.0, 0.0, 0.0]);
    let mut col_f = Vec::new();
    for v in &col_vec4s {
        col_f.extend_from_slice(v);
    }
    let col_bytes = pad_to_256(f32s_to_bytes(&col_f));

    // Row-major packing: 1 + 3 + 1 = 5 vec4s
    let mut row_vec4s = vec![[lead, 0.0, 0.0, 0.0]];
    row_vec4s.extend_from_slice(&m34);
    row_vec4s.push([trail, 0.0, 0.0, 0.0]);
    let mut row_f = Vec::new();
    for v in &row_vec4s {
        row_f.extend_from_slice(v);
    }
    let row_bytes = pad_to_256(f32s_to_bytes(&row_f));

    for (tag, flags, expected_cb_size, cb_bytes, pso_id, res_base) in [
        ("asym_col", 0u32, 6 * 16u32, col_bytes, 364_011u64, 100u64),
        (
            "asym_row",
            D3DCOMPILE_PACK_MATRIX_ROW_MAJOR,
            5 * 16u32,
            row_bytes,
            364_012u64,
            110u64,
        ),
    ] {
        let stage = compile_hlsl_stage_opt_flags(tag, asym_hlsl, "CSMain", "cs_5_1", flags);
        let sz = stage
            .cb_sizes
            .iter()
            .find(|(n, _)| n == "u_a")
            .map(|(_, s)| *s)
            .expect("missing u_a in RDEF");
        assert_eq!(sz, expected_cb_size, "{tag} RDEF size mismatch");
        let b_ua = find_binding_space(&stage.bindings, 0, 0, 0);
        let b_ob = find_binding_space(&stage.bindings, 4, 0, 0);
        let rbs = run_batch(
            &mut exec,
            &[
                buffer_spec(res_base + 1, cb_bytes.len(), true, false),
                buffer_spec(res_base + 2, 16, false, true),
            ],
            &[(res_base + 1, &cb_bytes)],
            &[(res_base + 2, 16)],
            &[],
            &[D3d12ExecComputePsoSpec {
                id: pso_id,
                cs_spirv: stage.spirv,
                bindings: stage.bindings,
            }],
            &[D3d12ExecCommand::Dispatch {
                pso_id,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: b_ua.spirv_binding,
                        kind: b_ua.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::UniformBuffer {
                            resource_id: res_base + 1,
                            offset: 0,
                            size: cb_bytes.len() as u64,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: b_ob.spirv_binding,
                        kind: b_ob.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: res_base + 2,
                            offset: 0,
                            size: 16,
                        },
                    },
                ],
                x: 1,
                y: 1,
                z: 1,
            }],
            tag,
        );
        let out_v = bytes_to_f32s(find_rb(&rbs, res_base + 2));
        assert_f32x4_near(
            [out_v[0], out_v[1], out_v[2], out_v[3]],
            exp_asym,
            1e-4,
            tag,
        );
    }

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry364_switch_fallthrough_dowhile_control_flow_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("switch_dowhile_cf") else {
        return;
    };

    let cs_hlsl = r#"
        static const int kModeA = 4;
        StructuredBuffer<int> in_modes : register(t0, space0);
        RWStructuredBuffer<int> out_buf : register(u0, space0);

        int EvalSwitch(int mode, int sub) {
            int acc = 0;
            switch (mode) {
                case -1:
                case 0:
                    acc += 1;
                    break;
                case 1:
                case 2:
                    acc += 2;
                    // intentional fallthrough into default!
                default:
                    acc += 10;
                    for (int i = 0; i < 6; ++i) {
                        if (i == mode) {
                            break; // breaks the for-loop, NOT the switch
                        }
                        acc += i;
                    }
                    // intentional fallthrough into case 3!
                case 3:
                    acc += 30;
                    break;
                case kModeA: {
                    switch (sub & 3) {
                        default:
                            acc += 100;
                            break;
                        case 1:
                            acc += 200;
                            break;
                        case 2:
                    }
                    break;
                }
                case 5:
            }

            // Empty switch
            switch (mode) {}

            // Uint switch with high-bit hex literal
            uint u = (mode == 9) ? 0x80000000u : uint(mode);
            switch (u) {
                case 0x80000000u:
                    acc += 7;
                    break;
                default:
                    acc += 1;
                    break;
            }
            return acc;
        }

        int RunDoWhile(int start, int limit) {
            int i = start;
            int sum = 0;
            do {
                switch (i & 3) {
                    case 0:
                        // continue inside switch inside do-while must re-evaluate `++i < limit`
                        // and exit the loop cleanly when `++i >= limit`.
                        continue;
                    case 1:
                        sum += 1;
                        break;
                    case 2:
                        sum += 2;
                        // intentional fallthrough into default
                    default:
                        sum += 4;
                        break;
                }
                sum += 100;
            } while (++i < limit);
            return sum;
        }

        [numthreads(16, 1, 1)]
        void CSMain(uint3 tid : SV_DispatchThreadID) {
            int mode = in_modes[tid.x * 2u + 0u];
            int sub  = in_modes[tid.x * 2u + 1u];

            int sw = EvalSwitch(mode, sub);
            int dw = RunDoWhile(int(tid.x), int(tid.x) + (sub & 7) + 1);

            // Nested do-while with continue and break in inner and outer loops
            int nested = 0;
            int a = 0;
            do {
                int b = 0;
                do {
                    b += 1;
                    if (b == 2) continue;
                    if (b == 4) break;
                    nested += a * 10 + b;
                } while (b < 5);
                a += 1;
                if (a == 2) continue;
                nested += 1000;
            } while (a < 4);

            out_buf[tid.x * 3u + 0u] = sw;
            out_buf[tid.x * 3u + 1u] = dw;
            out_buf[tid.x * 3u + 2u] = nested;
        }
    "#;

    let cs = compile_hlsl_stage_opt("entry364_switch_dw", cs_hlsl, "CSMain", "cs_6_0");

    fn ref_eval_switch(mode: i32, sub: i32) -> i32 {
        let mut acc = 0i32;
        match mode {
            -1 | 0 => acc += 1,
            1 | 2 => {
                acc += 2;
                acc += 10;
                for i in 0..6 {
                    if i == mode {
                        break;
                    }
                    acc += i;
                }
                acc += 30;
            }
            3 => acc += 30,
            4 => match sub & 3 {
                1 => acc += 200,
                2 => {}
                _ => acc += 100,
            },
            5 => {}
            _ => {
                acc += 10;
                for i in 0..6 {
                    if i == mode {
                        break;
                    }
                    acc += i;
                }
                acc += 30;
            }
        }
        let u = if mode == 9 {
            0x8000_0000u32
        } else {
            mode as u32
        };
        if u == 0x8000_0000u32 {
            acc += 7;
        } else {
            acc += 1;
        }
        acc
    }

    fn ref_run_do_while(start: i32, limit: i32) -> i32 {
        let mut i = start;
        let mut sum = 0i32;
        loop {
            let mut did_continue = false;
            match i & 3 {
                0 => did_continue = true,
                1 => sum += 1,
                2 => {
                    sum += 2;
                    sum += 4;
                }
                _ => sum += 4,
            }
            if !did_continue {
                sum += 100;
            }
            i += 1;
            if i >= limit {
                break;
            }
        }
        sum
    }

    let ref_nested = {
        let mut nested = 0i32;
        let mut a = 0i32;
        loop {
            let mut b = 0i32;
            loop {
                b += 1;
                if b == 2 {
                    if b < 5 {
                        continue;
                    } else {
                        break;
                    }
                }
                if b == 4 {
                    break;
                }
                nested += a * 10 + b;
                if b >= 5 {
                    break;
                }
            }
            a += 1;
            if a != 2 {
                nested += 1000;
            }
            if a >= 4 {
                break;
            }
        }
        nested
    };

    const COUNT: usize = 16;
    let modes_list: [i32; COUNT] = [-2, -1, 0, 1, 2, 3, 4, 4, 4, 4, 5, 6, 7, 8, 9, 10];
    let subs_list: [i32; COUNT] = [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 7, 6, 5, 4, 3, 2];
    let mut in_data = Vec::with_capacity(COUNT * 2);
    for i in 0..COUNT {
        in_data.push(modes_list[i]);
        in_data.push(subs_list[i]);
    }
    let in_bytes = i32s_to_bytes(&in_data);
    const OUT_BYTES: usize = COUNT * 3 * 4;

    let b_in = find_binding_space(&cs.bindings, 2, 0, 0);
    let b_out = find_binding_space(&cs.bindings, 4, 0, 0);

    let rbs = run_batch(
        &mut exec,
        &[
            buffer_spec(1, in_bytes.len(), true, false),
            buffer_spec(2, OUT_BYTES, false, true),
        ],
        &[(1, &in_bytes)],
        &[(2, OUT_BYTES)],
        &[],
        &[D3d12ExecComputePsoSpec {
            id: 364_020,
            cs_spirv: cs.spirv,
            bindings: cs.bindings,
        }],
        &[D3d12ExecCommand::Dispatch {
            pso_id: 364_020,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_in.spirv_binding,
                    kind: b_in.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 1,
                        offset: 0,
                        size: in_bytes.len() as u64,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_out.spirv_binding,
                    kind: b_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 2,
                        offset: 0,
                        size: OUT_BYTES as u64,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        }],
        "entry364_switch_dowhile_cf",
    );

    let out_i = bytes_to_i32s(find_rb(&rbs, 2));
    for tid in 0..COUNT {
        let mode = modes_list[tid];
        let sub = subs_list[tid];
        let exp_sw = ref_eval_switch(mode, sub);
        let exp_dw = ref_run_do_while(tid as i32, tid as i32 + (sub & 7) + 1);
        assert_eq!(
            out_i[tid * 3],
            exp_sw,
            "tid={tid} mode={mode} sub={sub}: switch mismatch"
        );
        assert_eq!(
            out_i[tid * 3 + 1],
            exp_dw,
            "tid={tid} mode={mode} sub={sub}: do-while mismatch"
        );
        assert_eq!(
            out_i[tid * 3 + 2],
            ref_nested,
            "tid={tid}: nested do-while mismatch"
        );
    }

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry364_overloaded_functions_and_out_inout_params_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("overloads_out_inout") else {
        return;
    };

    let cs_hlsl = r#"
        struct Lambert {
            float3 albedo;
            float ndl;
        };
        struct Pbr {
            float3 base_color;
            float roughness;
            float ndl;
        };
        struct HitInfo {
            float3 pos;
            float3 nrm;
            float2 uv;
            float t;
        };

        // Unused overload referencing t1/s1 must be pruned by arity-aware reachability.
        Texture2D<float4> tex_unused : register(t1);
        SamplerState samp_unused : register(s1);
        float4 Shade(float2 uv, float lod) {
            return tex_unused.SampleLevel(samp_unused, uv, lod);
        }

        // Overloads by arity
        float Shade(float x) { return x * 2.0f; }
        float Shade(float x, float y, float z) { return x + y + z; }

        // Overloads by scalar / vector type
        float3 Lift(float x) { return float3(x, x, x); }
        float3 Lift(int i) { return float3(float(i), 0.0f, 0.0f); }
        float3 Lift(uint u) { return float3(0.0f, float(u), 0.0f); }
        float3 Lift(float2 v) { return float3(v, 1.0f); }
        float3 Lift(float3 v) { return v * 1.5f; }

        // Overloads by struct type
        float EvalMat(Lambert m) { return dot(m.albedo, float3(0.25f, 0.5f, 0.25f)) * m.ndl; }
        float EvalMat(Pbr m) { return dot(m.base_color, float3(0.2f, 0.7f, 0.1f)) * (1.0f - m.roughness) * m.ndl; }

        // Overloaded inout vector helpers
        void Tweak(inout float2 v) { v = v * 2.0f + float2(0.25f, 0.5f); }
        void Tweak(inout float4 v) { v = v * 0.5f + float4(0.125f, 0.25f, 0.375f, 0.5f); }

        bool FillHit(float d, out HitInfo h) {
            if (d < 0.0f) {
                h.pos = float3(0.0f, 0.0f, 0.0f);
                h.nrm = float3(0.0f, 1.0f, 0.0f);
                h.uv = float2(0.0f, 0.0f);
                h.t = -1.0f;
                return false;
            }
            h.pos = float3(d, d * 2.0f, 0.0f);
            h.nrm = float3(0.0f, 0.0f, 1.0f);
            h.uv = float2(d, 1.0f - d);
            h.t = d;
            return true;
        }

        void RefineHit(inout HitInfo h, float3 delta) {
            h.pos += delta;
            Tweak(h.uv);
            Tweak(h.nrm.xy);
        }

        StructuredBuffer<float4> in_buf : register(t0);
        RWStructuredBuffer<float4> out_buf : register(u0);

        [numthreads(8, 1, 1)]
        void CSMain(uint3 tid : SV_DispatchThreadID) {
            float4 inp = in_buf[tid.x];
            float a = Shade(inp.x);
            float b = Shade(inp.x, inp.y, inp.z);

            float3 l0 = Lift(a);
            float3 l1 = Lift(int(tid.x) - 2);
            float3 l2 = Lift(tid.x + 3u);
            float3 l3 = Lift(inp.xy);
            float3 l4 = Lift(l0 + l1);

            Lambert lam = { l2, inp.w };
            Pbr pbr = { l3, 0.25f, inp.y };
            float m = EvalMat(lam) + EvalMat(pbr);

            HitInfo h;
            bool ok = FillHit(inp.x - 0.5f, h);
            RefineHit(h, l4 * 0.25f);

            float4 c = float4(h.pos * m, b + (ok ? 1.0f : 0.0f));
            Tweak(c);
            Tweak(c.rg);

            float2 arr[2] = { inp.xy, h.uv };
            int idx = int(tid.x) & 1;
            Tweak(arr[idx]);

            out_buf[tid.x * 2u + 0u] = c;
            out_buf[tid.x * 2u + 1u] = float4(arr[idx], h.nrm.xy);
        }
    "#;

    let cs = compile_hlsl_stage_opt("entry364_overloads", cs_hlsl, "CSMain", "cs_6_0");
    assert!(
        !cs.bindings.iter().any(|b| b.kind == 1 && b.register == 1),
        "unused 2-arg Shade overload must not pull in t1"
    );
    assert!(
        !cs.bindings.iter().any(|b| b.kind == 3 && b.register == 1),
        "unused 2-arg Shade overload must not pull in s1"
    );

    const COUNT: usize = 8;
    let inputs: [[f32; 4]; COUNT] = [
        [0.0, 0.5, 1.0, 2.0],
        [0.25, 1.5, -0.5, 1.0],
        [0.5, 0.25, 2.0, 0.5],
        [1.0, 1.0, 1.0, 1.0],
        [1.5, -0.5, 0.5, 3.0],
        [-0.25, 2.0, 0.25, 0.75],
        [2.0, 0.75, -1.0, 1.5],
        [0.75, 1.25, 0.5, 2.5],
    ];
    let mut in_floats = Vec::with_capacity(COUNT * 4);
    for v in &inputs {
        in_floats.extend_from_slice(v);
    }
    let in_bytes = f32s_to_bytes(&in_floats);
    const OUT_BYTES: usize = COUNT * 2 * 16;

    let b_in = find_binding_space(&cs.bindings, 2, 0, 0);
    let b_out = find_binding_space(&cs.bindings, 4, 0, 0);

    let rbs = run_batch(
        &mut exec,
        &[
            buffer_spec(1, in_bytes.len(), true, false),
            buffer_spec(2, OUT_BYTES, false, true),
        ],
        &[(1, &in_bytes)],
        &[(2, OUT_BYTES)],
        &[],
        &[D3d12ExecComputePsoSpec {
            id: 364_030,
            cs_spirv: cs.spirv,
            bindings: cs.bindings,
        }],
        &[D3d12ExecCommand::Dispatch {
            pso_id: 364_030,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_in.spirv_binding,
                    kind: b_in.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 1,
                        offset: 0,
                        size: in_bytes.len() as u64,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_out.spirv_binding,
                    kind: b_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 2,
                        offset: 0,
                        size: OUT_BYTES as u64,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        }],
        "entry364_overloads_out_inout",
    );

    let out_f = bytes_to_f32s(find_rb(&rbs, 2));
    for (tid, inp) in inputs.iter().enumerate() {
        let a = inp[0] * 2.0;
        let b = inp[0] + inp[1] + inp[2];
        let l0 = [a, a, a];
        let l1 = [(tid as i32 - 2) as f32, 0.0, 0.0];
        let l2 = [0.0, (tid as u32 + 3) as f32, 0.0];
        let l3 = [inp[0], inp[1], 1.0];
        let l4 = [
            (l0[0] + l1[0]) * 1.5,
            (l0[1] + l1[1]) * 1.5,
            (l0[2] + l1[2]) * 1.5,
        ];
        let eval_lam = dot3(l2, [0.25, 0.5, 0.25]) * inp[3];
        let eval_pbr = dot3(l3, [0.2, 0.7, 0.1]) * (1.0 - 0.25) * inp[1];
        let m = eval_lam + eval_pbr;

        let d = inp[0] - 0.5;
        let (mut h_pos, mut h_nrm_xy, mut h_uv, ok) = if d < 0.0 {
            ([0.0, 0.0, 0.0], [0.0, 1.0], [0.0, 0.0], false)
        } else {
            ([d, d * 2.0, 0.0], [0.0, 0.0], [d, 1.0 - d], true)
        };
        for c in 0..3 {
            h_pos[c] += l4[c] * 0.25;
        }
        let tweak2 = |v: [f32; 2]| [v[0] * 2.0 + 0.25, v[1] * 2.0 + 0.5];
        h_uv = tweak2(h_uv);
        h_nrm_xy = tweak2(h_nrm_xy);

        let mut c = [
            h_pos[0] * m,
            h_pos[1] * m,
            h_pos[2] * m,
            b + if ok { 1.0 } else { 0.0 },
        ];
        c = [
            c[0] * 0.5 + 0.125,
            c[1] * 0.5 + 0.25,
            c[2] * 0.5 + 0.375,
            c[3] * 0.5 + 0.5,
        ];
        let crg = tweak2([c[0], c[1]]);
        c[0] = crg[0];
        c[1] = crg[1];

        let chosen = if (tid & 1) == 0 {
            [inp[0], inp[1]]
        } else {
            h_uv
        };
        let chosen = tweak2(chosen);
        let exp1 = [chosen[0], chosen[1], h_nrm_xy[0], h_nrm_xy[1]];

        let base = tid * 8;
        assert_f32x4_near(
            [
                out_f[base],
                out_f[base + 1],
                out_f[base + 2],
                out_f[base + 3],
            ],
            c,
            1e-4,
            &format!("overload[{tid}].c"),
        );
        assert_f32x4_near(
            [
                out_f[base + 4],
                out_f[base + 5],
                out_f[base + 6],
                out_f[base + 7],
            ],
            exp1,
            1e-4,
            &format!("overload[{tid}].arr_nrm"),
        );
    }

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry364_static_const_luts_graphics_rt_and_compute_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("static_const_luts") else {
        return;
    };

    // Part A: Graphics VS/PS with multi-space ConstantBuffer<T> + dynamic static const
    // float4 palette LUT and int2 kernel offset LUT drawn live to RGBA8_UNORM render target.
    let vs_hlsl = r#"
        struct VsSpace0 {
            float4 scale_bias;
        };
        ConstantBuffer<VsSpace0> cb_vs : register(b0, space0);

        struct VSIn {
            float2 pos : POSITION;
            float2 uv  : TEXCOORD0;
        };
        struct VSOut {
            float4 pos : SV_Position;
            float2 uv  : TEXCOORD0;
        };
        VSOut VSMain(VSIn input) {
            VSOut o;
            o.pos = float4(input.pos * cb_vs.scale_bias.xy + cb_vs.scale_bias.zw, 0.0f, 1.0f);
            o.uv = input.uv;
            return o;
        }
    "#;

    let ps_hlsl = r#"
        struct PsSpace1 {
            float4 mix_weight;
        };
        ConstantBuffer<PsSpace1> cb_ps : register(b0, space1);
        Texture2D<float4> src_tex : register(t0, space0);

        static const float4 kPalette[8] = {
            float4(1.0f, 0.0f, 0.0f, 1.0f),
            float4(0.0f, 1.0f, 0.0f, 1.0f),
            float4(0.0f, 0.0f, 1.0f, 1.0f),
            { 1.0f, 1.0f, 0.0f, 1.0f },
            float4(1.0f, 0.0f, 1.0f, 1.0f),
            float4(0.0f, 1.0f, 1.0f, 1.0f),
            { 0.5f, 0.25f, 0.75f, 1.0f },
            float4(0.75f, 0.5f, 0.25f, 1.0f)
        };
        static const int2 kOffsets[8] = {
            int2(-1, -1), int2(0, -1), int2(1, -1),
            int2(-1,  0),              int2(1,  0),
            int2(-1,  1), int2(0,  1), int2(1,  1)
        };

        struct PSIn {
            float4 pos : SV_Position;
            float2 uv  : TEXCOORD0;
        };

        float4 PSMain(PSIn input) : SV_Target {
            uint cell_x = min((uint)(input.pos.x / 8.0f), 7u);
            uint row_y = (input.pos.y >= 16.0f) ? 1u : 0u;
            if (row_y == 0u) {
                // Top half: dynamically indexed float4 palette LUT modulated by space1 cbuffer.
                return kPalette[cell_x] * cb_ps.mix_weight;
            }
            // Bottom half: dynamically indexed int2 kernel offset LUT sampling around center (2, 2).
            int2 coord = int2(2, 2) + kOffsets[cell_x];
            return src_tex.Load(int3(coord, 0));
        }
    "#;

    let vs = compile_hlsl_stage_opt("entry364_lut_vs", vs_hlsl, "VSMain", "vs_5_1");
    let ps = compile_hlsl_stage_opt("entry364_lut_ps", ps_hlsl, "PSMain", "ps_5_1");
    let merged = merge_bindings(&[&vs.bindings, &ps.bindings]);

    const W: u32 = 64;
    const H: u32 = 32;
    const ROW_PITCH: u32 = 256;
    const RB_BYTES: usize = (ROW_PITCH * H) as usize;

    // 5x5 RGBA8 texture with unique colors at every coordinate so any wrong offset fails!
    let mut src_tex_bytes = vec![0u8; 5 * 5 * 4];
    for y in 0..5usize {
        for x in 0..5usize {
            let off = (y * 5 + x) * 4;
            src_tex_bytes[off] = (x * 50 + 20) as u8;
            src_tex_bytes[off + 1] = (y * 50 + 30) as u8;
            src_tex_bytes[off + 2] = ((x + y) * 28 + 15) as u8;
            src_tex_bytes[off + 3] = 255;
        }
    }
    let (padded_tex, tex_pitch) = pad_rows_to_256(&src_tex_bytes, 5, 5, 4);
    let vb = fullscreen_quad_vb();
    let cb_vs_bytes = pad_to_256(f32s_to_bytes(&[1.0, 1.0, 0.0, 0.0]));
    let cb_ps_bytes = pad_to_256(f32s_to_bytes(&[0.8, 0.6, 1.0, 1.0]));

    let b_vs = find_binding_space(&vs.bindings, 0, 0, 0);
    let b_ps = find_binding_space(&ps.bindings, 0, 0, 1);
    let b_tex = find_binding_space(&ps.bindings, 1, 0, 0);
    assert_ne!(
        b_vs.spirv_binding, b_ps.spirv_binding,
        "VS b0 space0 and PS b0 space1 must have distinct spirv_binding"
    );

    let pso = default_gfx_pso(
        364_040,
        vs,
        ps,
        merged,
        quad_input_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    let draw_bindings = vec![
        D3d12ExecBoundSlot {
            spirv_binding: b_vs.spirv_binding,
            kind: b_vs.kind,
            stages: SHADER_STAGE_VERTEX_BIT,
            payload: D3d12ExecResolvedBinding::UniformBuffer {
                resource_id: 2,
                offset: 0,
                size: 256,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: b_ps.spirv_binding,
            kind: b_ps.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::UniformBuffer {
                resource_id: 3,
                offset: 0,
                size: 256,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: b_tex.spirv_binding,
            kind: b_tex.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::texture_srv_2d(10, 0, 1),
        },
    ];

    let rbs = run_batch(
        &mut exec,
        &[
            buffer_spec(1, vb.len(), true, false),
            buffer_spec(2, cb_vs_bytes.len(), true, false),
            buffer_spec(3, cb_ps_bytes.len(), true, false),
            buffer_spec(4, padded_tex.len(), true, false),
            tex2d_spec(10, 5, 5, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false),
            tex2d_spec(20, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
            buffer_spec(30, RB_BYTES, false, true),
        ],
        &[
            (1, &vb),
            (2, &cb_vs_bytes),
            (3, &cb_ps_bytes),
            (4, &padded_tex),
        ],
        &[(30, RB_BYTES)],
        &[pso],
        &[],
        &[
            D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: 10,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: 4,
                src_offset: 0,
                row_pitch: tex_pitch,
                width: 5,
                height: 5,
                depth: 1,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: 20,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 0.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(20, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(1, 0, 16)],
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 364_040,
                bindings: draw_bindings,
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 30,
                dst_offset: 0,
                row_pitch: ROW_PITCH,
                width: W,
                height: H,
                src_tex_id: 20,
                src_mip: 0,
                src_array_slice: 0,
            },
        ],
        "entry364_lut_graphics_rt",
    );

    let palette: [[f32; 4]; 8] = [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
        [1.0, 0.0, 1.0, 1.0],
        [0.0, 1.0, 1.0, 1.0],
        [0.5, 0.25, 0.75, 1.0],
        [0.75, 0.5, 0.25, 1.0],
    ];
    let offsets: [(i32, i32); 8] = [
        (-1, -1),
        (0, -1),
        (1, -1),
        (-1, 0),
        (1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
    ];
    let mix = [0.8f32, 0.6, 1.0, 1.0];
    let rb = find_rb(&rbs, 30);
    for cell in 0..8usize {
        let px_top = read_rgba(rb, ROW_PITCH as usize, cell * 8 + 4, 8);
        let exp_top = [
            (palette[cell][0] * mix[0] * 255.0).round() as u8,
            (palette[cell][1] * mix[1] * 255.0).round() as u8,
            (palette[cell][2] * mix[2] * 255.0).round() as u8,
            (palette[cell][3] * mix[3] * 255.0).round() as u8,
        ];
        assert_rgba_near(px_top, exp_top, 2, &format!("lut_palette[{cell}]"));

        let px_bot = read_rgba(rb, ROW_PITCH as usize, cell * 8 + 4, 24);
        let sx = (2 + offsets[cell].0) as usize;
        let sy = (2 + offsets[cell].1) as usize;
        let off = (sy * 5 + sx) * 4;
        let exp_bot = [
            src_tex_bytes[off],
            src_tex_bytes[off + 1],
            src_tex_bytes[off + 2],
            src_tex_bytes[off + 3],
        ];
        assert_rgba_near(px_bot, exp_bot, 0, &format!("lut_offset[{cell}]"));
    }

    // Part B: Compute cs_6_0 exact IEEE-754 bit-level verification of static const LUTs
    // (including unsized array and negative / high-magnitude / tiny constants).
    let cs_hlsl = r#"
        static const float4 kPrec[4] = {
            float4(0.12345679f, -3.1415927f, 1.0e-6f, 65504.0f),
            float4(2.7182817f, -0.33333334f, 0.5f, 1.0f),
            { -2.0f, 4.0f, -8.0f, 16.0f },
            float4(0.0625f, 0.125f, 0.25f, 0.75f)
        };
        static const float4 kUnsized[] = {
            float4(1.25f, 2.5f, 3.75f, 5.0f),
            float4(-1.25f, -2.5f, -3.75f, -5.0f)
        };
        static const int2 kOffsets[8] = {
            int2(-1, -1), int2(0, -1), int2(1, -1),
            int2(-1,  0),              int2(1,  0),
            int2(-1,  1), int2(0,  1), int2(1,  1)
        };

        RWStructuredBuffer<uint4> out_bits : register(u0, space0);

        [numthreads(8, 1, 1)]
        void CSMain(uint3 tid : SV_DispatchThreadID) {
            uint i = tid.x & 3u;
            uint j = tid.x & 1u;
            float4 p = kPrec[i];
            float4 u = kUnsized[j];
            int2 o = kOffsets[tid.x & 7u];
            out_bits[tid.x * 3u + 0u] = uint4(asuint(p.x), asuint(p.y), asuint(p.z), asuint(p.w));
            out_bits[tid.x * 3u + 1u] = uint4(asuint(u.x), asuint(u.y), asuint(u.z), asuint(u.w));
            out_bits[tid.x * 3u + 2u] = uint4(asuint(o.x), asuint(o.y), 0u, 0u);
        }
    "#;

    let cs = compile_hlsl_stage_opt("entry364_lut_cs", cs_hlsl, "CSMain", "cs_6_0");
    let b_out = find_binding_space(&cs.bindings, 4, 0, 0);
    const OUT_BYTES: usize = 8 * 3 * 16;

    let rbs_cs = run_batch(
        &mut exec,
        &[buffer_spec(40, OUT_BYTES, false, true)],
        &[],
        &[(40, OUT_BYTES)],
        &[],
        &[D3d12ExecComputePsoSpec {
            id: 364_041,
            cs_spirv: cs.spirv,
            bindings: cs.bindings,
        }],
        &[D3d12ExecCommand::Dispatch {
            pso_id: 364_041,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_out.spirv_binding,
                kind: b_out.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 40,
                    offset: 0,
                    size: OUT_BYTES as u64,
                },
            }],
            x: 1,
            y: 1,
            z: 1,
        }],
        "entry364_lut_compute_bits",
    );

    let exp_prec: [[f32; 4]; 4] = [
        [0.12345679f32, -std::f32::consts::PI, 1.0e-6f32, 65504.0f32],
        [2.7182817f32, -0.33333334f32, 0.5f32, 1.0f32],
        [-2.0f32, 4.0f32, -8.0f32, 16.0f32],
        [0.0625f32, 0.125f32, 0.25f32, 0.75f32],
    ];
    let exp_unsized: [[f32; 4]; 2] = [[1.25, 2.5, 3.75, 5.0], [-1.25, -2.5, -3.75, -5.0]];
    let out_u = bytes_to_u32s(find_rb(&rbs_cs, 40));
    for tid in 0..8usize {
        let base = tid * 12;
        let ep = exp_prec[tid & 3];
        let eu = exp_unsized[tid & 1];
        let eo = offsets[tid & 7];
        for c in 0..4 {
            assert_eq!(
                out_u[base + c],
                ep[c].to_bits(),
                "tid={tid} kPrec[{c}] bit mismatch: got 0x{:08x}, exp 0x{:08x}",
                out_u[base + c],
                ep[c].to_bits()
            );
            assert_eq!(
                out_u[base + 4 + c],
                eu[c].to_bits(),
                "tid={tid} kUnsized[{c}] bit mismatch: got 0x{:08x}, exp 0x{:08x}",
                out_u[base + 4 + c],
                eu[c].to_bits()
            );
        }
        assert_eq!(
            out_u[base + 8] as i32,
            eo.0,
            "tid={tid} kOffsets.x mismatch"
        );
        assert_eq!(
            out_u[base + 9] as i32,
            eo.1,
            "tid={tid} kOffsets.y mismatch"
        );
    }

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry364_multi_space_graphics_tex_sampler_cb_array_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("multi_space_gfx_all_types") else {
        return;
    };

    let vs_hlsl = r#"
        struct VSIn {
            float2 pos : POSITION;
            float2 uv  : TEXCOORD0;
        };
        struct VSOut {
            float4 pos : SV_Position;
            float2 uv  : TEXCOORD0;
        };
        VSOut VSMain(VSIn input) {
            VSOut o;
            o.pos = float4(input.pos, 0.0f, 1.0f);
            o.uv = input.uv;
            return o;
        }
    "#;

    // Mirrors Entry #362 PS_Main multi-space pattern: same registers across space0, space2, space3.
    let ps_hlsl = r#"
        struct FrameData {
            row_major float4x4 vp;
            float4 time_params;
        };
        struct MaterialData {
            float4 albedo;
            float4 extra;
        };
        struct LightData {
            float4 pos_radius;
            float4 color;
        };

        ConstantBuffer<FrameData> cb_frame : register(b0, space0);
        ConstantBuffer<MaterialData> cb_mat : register(b0, space2);
        ConstantBuffer<LightData> cb_lights[3] : register(b1, space3);

        Texture2D<float4> tex_a : register(t0, space0);
        Texture2D<float4> tex_b : register(t0, space2);
        SamplerState samp_a : register(s0, space0);
        SamplerState samp_b : register(s0, space2);

        struct PSIn {
            float4 pos : SV_Position;
            float2 uv  : TEXCOORD0;
        };

        float4 PSMain(PSIn input) : SV_Target {
            uint col = min((uint)(input.pos.x / 16.0f), 3u);
            float2 sample_uv = float2(0.5f, 0.5f);
            float4 ta = tex_a.SampleLevel(samp_a, sample_uv, 0.0f);
            float4 tb = tex_b.SampleLevel(samp_b, sample_uv, 0.0f);
            float4 vp_p = mul(cb_frame.vp, float4(1.0f, 0.0f, 0.0f, 1.0f));
            if (col == 0u) {
                return ta * cb_mat.albedo;
            } else if (col == 1u) {
                return tb * cb_mat.extra;
            } else if (col == 2u) {
                return cb_lights[0].color + cb_lights[1].color + cb_lights[2].color;
            }
            return saturate(vp_p);
        }
    "#;

    let vs = compile_hlsl_stage_opt("entry364_ms_gfx_vs", vs_hlsl, "VSMain", "vs_5_1");
    let ps = compile_hlsl_stage_opt("entry364_ms_gfx_ps", ps_hlsl, "PSMain", "ps_5_1");
    eprintln!("[entry364] multi-space PS bindings: {:?}", ps.bindings);
    let merged = merge_bindings(&[&vs.bindings, &ps.bindings]);

    let b_frame = find_binding_space(&ps.bindings, 0, 0, 0);
    let b_mat = find_binding_space(&ps.bindings, 0, 0, 2);
    let b_tex_a = find_binding_space(&ps.bindings, 1, 0, 0);
    let b_tex_b = find_binding_space(&ps.bindings, 1, 0, 2);
    let b_samp_a = find_binding_space(&ps.bindings, 3, 0, 0);
    let b_samp_b = find_binding_space(&ps.bindings, 3, 0, 2);
    assert_ne!(b_frame.spirv_binding, b_mat.spirv_binding);
    assert_ne!(b_tex_a.spirv_binding, b_tex_b.spirv_binding);
    assert_ne!(b_samp_a.spirv_binding, b_samp_b.spirv_binding);

    let mut frame_f = vec![
        0.2f32, 0.0, 0.0, 0.0, // row 0 -> mul(vp, (1,0,0,1)).x = 0.2
        0.4, 0.0, 0.0, 0.0, // row 1 -> 0.4
        0.6, 0.0, 0.0, 0.0, // row 2 -> 0.6
        0.8, 0.0, 0.0, 0.0, // row 3 -> 0.8
    ];
    frame_f.extend_from_slice(&[0.0, 0.0, 0.0, 1.0]);
    let cb_frame_bytes = pad_to_256(f32s_to_bytes(&frame_f));
    let cb_mat_bytes = pad_to_256(f32s_to_bytes(&[
        1.0, 0.5, 0.5, 1.0, // albedo
        0.5, 1.0, 0.5, 1.0, // extra
    ]));
    let cb_l0 = pad_to_256(f32s_to_bytes(&[0.0, 0.0, 0.0, 1.0, 0.1, 0.2, 0.3, 0.4]));
    let cb_l1 = pad_to_256(f32s_to_bytes(&[0.0, 0.0, 0.0, 1.0, 0.2, 0.3, 0.1, 0.3]));
    let cb_l2 = pad_to_256(f32s_to_bytes(&[0.0, 0.0, 0.0, 1.0, 0.3, 0.1, 0.4, 0.3]));

    // 2x2 split textures so POINT (samp_a) vs LINEAR (samp_b) produce distinct values!
    let make_split = |cl: [u8; 4], cr: [u8; 4]| -> Vec<u8> {
        let mut out = Vec::with_capacity(16);
        for _ in 0..2 {
            out.extend_from_slice(&cl);
            out.extend_from_slice(&cr);
        }
        out
    };
    let (tex_a_bytes, tex_a_pitch) =
        pad_rows_to_256(&make_split([255, 0, 0, 255], [0, 0, 255, 255]), 2, 2, 4);
    let (tex_b_bytes, tex_b_pitch) =
        pad_rows_to_256(&make_split([0, 255, 0, 255], [255, 255, 0, 255]), 2, 2, 4);

    let sampler = |filter: u32| D3d12ExecResolvedBinding::Sampler {
        filter,
        address_u: 3, // CLAMP
        address_v: 3,
        address_w: 3,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: 1, // NEVER
        border_color: 2,
        custom_border_rgba: None,
        min_lod: 0.0,
        max_lod: 0.0,
    };

    let mut draw_bindings = vec![
        D3d12ExecBoundSlot {
            spirv_binding: b_frame.spirv_binding,
            kind: b_frame.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::UniformBuffer {
                resource_id: 2,
                offset: 0,
                size: 256,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: b_mat.spirv_binding,
            kind: b_mat.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::UniformBuffer {
                resource_id: 3,
                offset: 0,
                size: 256,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: b_tex_a.spirv_binding,
            kind: b_tex_a.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::texture_srv_2d(10, 0, 1),
        },
        D3d12ExecBoundSlot {
            spirv_binding: b_tex_b.spirv_binding,
            kind: b_tex_b.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::texture_srv_2d(11, 0, 1),
        },
        D3d12ExecBoundSlot {
            spirv_binding: b_samp_a.spirv_binding,
            kind: b_samp_a.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: sampler(0x00), // POINT
        },
        D3d12ExecBoundSlot {
            spirv_binding: b_samp_b.spirv_binding,
            kind: b_samp_b.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: sampler(0x15), // LINEAR
        },
    ];
    for i in 0..3u32 {
        let bl = find_binding_space(&ps.bindings, 0, 1 + i, 3);
        draw_bindings.push(D3d12ExecBoundSlot {
            spirv_binding: bl.spirv_binding,
            kind: bl.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::UniformBuffer {
                resource_id: 4 + u64::from(i),
                offset: 0,
                size: 256,
            },
        });
    }

    const W: u32 = 64;
    const H: u32 = 16;
    const ROW_PITCH: u32 = 256;
    const RB_BYTES: usize = (ROW_PITCH * H) as usize;
    let vb = fullscreen_quad_vb();
    let pso = default_gfx_pso(
        364_050,
        vs,
        ps,
        merged,
        quad_input_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let rbs = run_batch(
        &mut exec,
        &[
            buffer_spec(1, vb.len(), true, false),
            buffer_spec(2, 256, true, false),
            buffer_spec(3, 256, true, false),
            buffer_spec(4, 256, true, false),
            buffer_spec(5, 256, true, false),
            buffer_spec(6, 256, true, false),
            buffer_spec(7, tex_a_bytes.len(), true, false),
            buffer_spec(8, tex_b_bytes.len(), true, false),
            tex2d_spec(10, 2, 2, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false),
            tex2d_spec(11, 2, 2, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false),
            tex2d_spec(20, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
            buffer_spec(30, RB_BYTES, false, true),
        ],
        &[
            (1, &vb),
            (2, &cb_frame_bytes),
            (3, &cb_mat_bytes),
            (4, &cb_l0),
            (5, &cb_l1),
            (6, &cb_l2),
            (7, &tex_a_bytes),
            (8, &tex_b_bytes),
        ],
        &[(30, RB_BYTES)],
        &[pso],
        &[],
        &[
            D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: 10,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: 7,
                src_offset: 0,
                row_pitch: tex_a_pitch,
                width: 2,
                height: 2,
                depth: 1,
            },
            D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: 11,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: 8,
                src_offset: 0,
                row_pitch: tex_b_pitch,
                width: 2,
                height: 2,
                depth: 1,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: 20,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 0.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(20, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(1, 0, 16)],
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 364_050,
                bindings: draw_bindings,
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 30,
                dst_offset: 0,
                row_pitch: ROW_PITCH,
                width: W,
                height: H,
                src_tex_id: 20,
                src_mip: 0,
                src_array_slice: 0,
            },
        ],
        "entry364_multi_space_gfx_all_types",
    );

    let rb = find_rb(&rbs, 30);
    // col 0: point sample of (red|blue) * (1.0, 0.5, 0.5, 1.0) -> either (255,0,0,255) or (0,0,128,255)
    let p0 = read_rgba(rb, ROW_PITCH as usize, 8, 8);
    let p0_l = (0..4).all(|c| p0[c].abs_diff([255, 0, 0, 255][c]) <= 2);
    let p0_r = (0..4).all(|c| p0[c].abs_diff([0, 0, 128, 255][c]) <= 2);
    assert!(p0_l || p0_r, "col0 unexpected pixel {p0:?}");
    // col 1: linear midpoint of (green|yellow) = (128,255,0,255) * (0.5,1.0,0.5,1.0) = (64,255,0,255)
    let p1 = read_rgba(rb, ROW_PITCH as usize, 24, 8);
    assert_rgba_near(p1, [64, 255, 0, 255], 4, "col1 tex_b linear * cb_mat.extra");
    // col 2: sum of cb_lights[0..3].color = (0.6, 0.6, 0.8, 1.0)
    let p2 = read_rgba(rb, ROW_PITCH as usize, 40, 8);
    assert_rgba_near(p2, [153, 153, 204, 255], 2, "col2 cb_lights[0..3] sum");
    // col 3: mul(cb_frame.vp, (1,0,0,1)) = (0.2, 0.4, 0.6, 0.8)
    let p3 = read_rgba(rb, ROW_PITCH as usize, 56, 8);
    assert_rgba_near(p3, [51, 102, 153, 204], 2, "col3 cb_frame.vp mul");

    let _ = std::fs::remove_dir_all(&cache_dir);
}
