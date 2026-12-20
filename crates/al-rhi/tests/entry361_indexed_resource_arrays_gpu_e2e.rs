//! Entry #361: Live Vulkan GPU E2E verification for Entry #359 HLSL indexed resource arrays
//! and `NonUniformResourceIndex(...)` through the pure-Rust
//! HLSL -> DXBC -> SPIR-V -> `spv_opt` -> `D3d12VkExecutor` pipeline:
//! 1. CactusViewer PSMain-style `Texture2D<float4> textures[4] : register(t1)` and
//!    `SamplerState samplers[2] : register(s0)` with constant indices (`textures[0]`, `textures[2]`,
//!    etc.) and dynamic `NonUniformResourceIndex(idx)` per-quad pixel readback verifying all 4
//!    distinct texture colors and both sampler modes (point vs linear).
//! 2. Compute shader with `StructuredBuffer<uint> src_bufs[3] : register(t0)` and
//!    `RWStructuredBuffer<uint> dst_bufs[2] : register(u0)` using both constant and dynamic
//!    `NonUniformResourceIndex(tid)` indexing plus readback verification.
//! 3. Compute shader with `RWTexture2D<float4> uav_imgs[2] : register(u0)` using constant and
//!    dynamic `NonUniformResourceIndex` indexed writes plus readback verification across both
//!    target textures.
//! 4. Cross-pass compute `RWTexture2D` array write -> graphics `Texture2D` array sample with
//!    `NonUniformResourceIndex`, verifying UAV-to-SRV layout transitions across descriptor arrays.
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
    compile_dxbc_to_spirv, compile_hlsl_to_dxbc, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, WaveTarget,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;

const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;

const D3D12_TOPOLOGY_TRIANGLELIST: u32 = 4;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK: u32 = 2;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry361_{label}_{nanos}"));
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

fn try_create_executor(label: &str) -> Option<(D3d12VkExecutor, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry361 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    eprintln!(
        "[entry361] {label}: adapter=`{}` vendor=0x{:04x} desc_idx={} partial={} uab={} rt_arr={}",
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
}

fn compile_hlsl_stage_opt(label: &str, hlsl: &str, entry: &str, target: &str) -> CompiledStage {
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

fn sampler_desc(filter: u32) -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
        filter,
        address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: D3D12_COMPARISON_FUNC_NEVER,
        border_color: VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK,
        custom_border_rgba: None,
        min_lod: 0.0,
        max_lod: 0.0,
    }
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, b)| b.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
}

fn bytes_to_u32s(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn u32s_to_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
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

/// Builds a 2x2 RGBA8_UNORM texture split horizontally: left column = `c_left`, right column = `c_right`.
/// With CLAMP addressing:
/// - Sampling at UV `(0.5, 0.5)` with POINT returns a crisp corner (`c_left` or `c_right`, never ~50% blend).
/// - Sampling at UV `(0.5, 0.5)` with LINEAR returns the exact 50/50 blend of `c_left` and `c_right`.
fn make_2x2_split_tex(c_left: [u8; 4], c_right: [u8; 4]) -> Vec<u8> {
    let mut out = Vec::with_capacity(16);
    for _y in 0..2 {
        out.extend_from_slice(&c_left);
        out.extend_from_slice(&c_right);
    }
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

/// Builds a fullscreen quad vertex buffer: each vertex is `[pos.x, pos.y, uv.x, uv.y]`.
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

const VS_QUAD: &str = r#"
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
    o.pos = float4(input.pos, 0.0, 1.0);
    o.uv = input.uv;
    return o;
}
"#;

const TEX_COLORS: [([u8; 4], [u8; 4]); 4] = [
    ([255, 0, 0, 255], [0, 0, 255, 255]),     // tex[0]: red | blue
    ([0, 255, 0, 255], [255, 255, 0, 255]),   // tex[1]: green | yellow
    ([255, 0, 255, 255], [0, 255, 255, 255]), // tex[2]: magenta | cyan
    ([255, 128, 0, 255], [0, 128, 255, 255]), // tex[3]: orange | sky
];

fn expected_midpoint(a: [u8; 4], b: [u8; 4]) -> [u8; 4] {
    [
        ((u16::from(a[0]) + u16::from(b[0])) / 2) as u8,
        ((u16::from(a[1]) + u16::from(b[1])) / 2) as u8,
        ((u16::from(a[2]) + u16::from(b[2])) / 2) as u8,
        255,
    ]
}

fn check_point_vs_linear(point_px: [u8; 4], linear_px: [u8; 4], tex_idx: usize, label: &str) {
    let (left, right) = TEX_COLORS[tex_idx];
    let mid = expected_midpoint(left, right);
    let matches_left = (0..4).all(|c| point_px[c].abs_diff(left[c]) <= 2);
    let matches_right = (0..4).all(|c| point_px[c].abs_diff(right[c]) <= 2);
    assert!(
        matches_left || matches_right,
        "{label} tex[{tex_idx}] point expected {left:?} or {right:?}, got {point_px:?}"
    );
    assert_rgba_near(linear_px, mid, 4, &format!("{label} tex[{tex_idx}] linear"));
    assert_ne!(
        point_px, linear_px,
        "{label} tex[{tex_idx}] point and linear samples must differ"
    );
}

#[test]
fn entry361_cactusviewer_psmain_const_tex_sampler_arrays_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("const_tex_sampler_arrays") else {
        return;
    };

    // CactusViewer v2.3.0 PSMain-style resource array declarations with constant indexing across
    // all 4 textures (explicitly exercising textures[0] and textures[2] as well as 1 and 3) and
    // both samplers[0] (point) and samplers[1] (linear).
    let ps_hlsl = r#"
        Texture2D<float4> textures[4] : register(t1);
        SamplerState samplers[2] : register(s0);
        struct PSIn {
            float4 pos : SV_Position;
            float2 uv  : TEXCOORD0;
        };
        float4 PSMain(PSIn input) : SV_Target {
            uint row = (input.pos.y >= 16.0) ? 1u : 0u;
            uint col = min((uint)(input.pos.x / 16.0), 3u);
            float2 sample_uv = float2(0.5, 0.5);
            if (col == 0u) {
                return (row == 0u) ? textures[0].Sample(samplers[0], sample_uv)
                                   : textures[0].Sample(samplers[1], sample_uv);
            } else if (col == 1u) {
                return (row == 0u) ? textures[1].Sample(samplers[0], sample_uv)
                                   : textures[1].Sample(samplers[1], sample_uv);
            } else if (col == 2u) {
                return (row == 0u) ? textures[2].Sample(samplers[0], sample_uv)
                                   : textures[2].Sample(samplers[1], sample_uv);
            }
            return (row == 0u) ? textures[3].Sample(samplers[0], sample_uv)
                               : textures[3].Sample(samplers[1], sample_uv);
        }
    "#;

    let vs = compile_hlsl_stage_opt("entry361_const_vs", VS_QUAD, "VSMain", "vs_5_0");
    let ps = compile_hlsl_stage_opt("entry361_const_ps", ps_hlsl, "PSMain", "ps_5_0");
    eprintln!("[entry361] const PS bindings: {:?}", ps.bindings);
    let merged = merge_bindings(&[&vs.bindings, &ps.bindings]);

    let vb = fullscreen_quad_vb();
    const W: u32 = 64;
    const H: u32 = 32;
    const ROW_PITCH: u32 = 256;
    const RB_BYTES: usize = (ROW_PITCH * H) as usize;

    let mut resources = vec![
        buffer_spec(1, vb.len(), true, false),
        tex2d_spec(20, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        buffer_spec(30, RB_BYTES, false, true),
    ];
    let mut uploads: Vec<(u64, Vec<u8>)> = vec![(1, vb)];
    let mut cmds = Vec::new();
    for (i, &(cl, cr)) in TEX_COLORS.iter().enumerate() {
        let tex_id = 10 + i as u64;
        let up_id = 100 + i as u64;
        let (padded, pitch) = pad_rows_to_256(&make_2x2_split_tex(cl, cr), 2, 2, 4);
        resources.push(tex2d_spec(
            tex_id,
            2,
            2,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
        ));
        resources.push(buffer_spec(up_id, padded.len(), true, false));
        uploads.push((up_id, padded));
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: tex_id,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: up_id,
            src_offset: 0,
            row_pitch: pitch,
            width: 2,
            height: 2,
            depth: 1,
        });
    }

    let mut draw_bindings = Vec::new();
    for i in 0..4u32 {
        if let Some(b) = ps
            .bindings
            .iter()
            .find(|b| b.kind == 1 && b.register == 1 + i)
        {
            draw_bindings.push(D3d12ExecBoundSlot {
                spirv_binding: b.spirv_binding,
                kind: b.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::texture_srv_2d(10 + u64::from(i), 0, 1),
            });
        }
    }
    let samp_arr_b = ps
        .bindings
        .iter()
        .find(|b| b.kind == 7)
        .copied()
        .unwrap_or_else(|| {
            panic!(
                "expected BindlessSamplerArray (kind=7) in {:?}",
                ps.bindings
            )
        });
    draw_bindings.push(D3d12ExecBoundSlot {
        spirv_binding: samp_arr_b.spirv_binding,
        kind: samp_arr_b.kind,
        stages: SHADER_STAGE_FRAGMENT_BIT,
        payload: D3d12ExecResolvedBinding::DescriptorArray(vec![
            (0, sampler_desc(D3D12_FILTER_MIN_MAG_MIP_POINT)),
            (1, sampler_desc(D3D12_FILTER_MIN_MAG_MIP_LINEAR)),
        ]),
    });

    let pso = default_gfx_pso(
        361_001,
        vs,
        ps,
        merged,
        quad_input_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    cmds.extend([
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
            pso_id: 361_001,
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
    ]);

    let upload_refs: Vec<(u64, &[u8])> =
        uploads.iter().map(|(id, v)| (*id, v.as_slice())).collect();
    let rbs = run_batch(
        &mut exec,
        &resources,
        &upload_refs,
        &[(30, RB_BYTES)],
        &[pso],
        &[],
        &cmds,
        "entry361_const_tex_sampler_arrays",
    );
    let rb = find_rb(&rbs, 30);
    for col in 0..4usize {
        let px_pt = read_rgba(rb, ROW_PITCH as usize, col * 16 + 8, 8);
        let px_lin = read_rgba(rb, ROW_PITCH as usize, col * 16 + 8, 24);
        check_point_vs_linear(px_pt, px_lin, col, "const_ps");
    }
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry361_dynamic_nonuniform_tex_sampler_arrays_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("nonuniform_tex_sampler_arrays") else {
        return;
    };

    // Exercises both constant indices (textures[0], textures[2]) and dynamic
    // NonUniformResourceIndex(idx) across all 4 textures and both samplers (point vs linear).
    let ps_hlsl = r#"
        Texture2D<float4> textures[4] : register(t1);
        SamplerState samplers[2] : register(s0);
        struct PSIn {
            float4 pos : SV_Position;
            float2 uv  : TEXCOORD0;
        };
        float4 PSMain(PSIn input) : SV_Target {
            uint col = min((uint)(input.pos.x / 16.0), 3u);
            uint row = min((uint)(input.pos.y / 16.0), 3u);
            float2 sample_uv = float2(0.5, 0.5);
            if (row == 2u) {
                // Constant-index row verifying textures[0] and textures[2] alongside dynamic array.
                if (col < 2u) {
                    return textures[0].Sample(samplers[col & 1u], sample_uv);
                }
                return textures[2].Sample(samplers[col & 1u], sample_uv);
            }
            uint sidx = row & 1u;
            return textures[NonUniformResourceIndex(col)].Sample(samplers[NonUniformResourceIndex(sidx)], sample_uv);
        }
    "#;

    let vs = compile_hlsl_stage_opt("entry361_dyn_vs", VS_QUAD, "VSMain", "vs_5_0");
    let ps = compile_hlsl_stage_opt("entry361_dyn_ps", ps_hlsl, "PSMain", "ps_5_0");
    eprintln!("[entry361] dyn PS bindings: {:?}", ps.bindings);
    let merged = merge_bindings(&[&vs.bindings, &ps.bindings]);

    let vb = fullscreen_quad_vb();
    const W: u32 = 64;
    const H: u32 = 48;
    const ROW_PITCH: u32 = 256;
    const RB_BYTES: usize = (ROW_PITCH * H) as usize;

    let mut resources = vec![
        buffer_spec(1, vb.len(), true, false),
        tex2d_spec(20, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        buffer_spec(30, RB_BYTES, false, true),
    ];
    let mut uploads: Vec<(u64, Vec<u8>)> = vec![(1, vb)];
    let mut cmds = Vec::new();
    for (i, &(cl, cr)) in TEX_COLORS.iter().enumerate() {
        let tex_id = 10 + i as u64;
        let up_id = 100 + i as u64;
        let (padded, pitch) = pad_rows_to_256(&make_2x2_split_tex(cl, cr), 2, 2, 4);
        resources.push(tex2d_spec(
            tex_id,
            2,
            2,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
        ));
        resources.push(buffer_spec(up_id, padded.len(), true, false));
        uploads.push((up_id, padded));
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: tex_id,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: up_id,
            src_offset: 0,
            row_pitch: pitch,
            width: 2,
            height: 2,
            depth: 1,
        });
    }

    let tex_arr_b = find_binding(&ps.bindings, 8, 1);
    let samp_arr_b = ps
        .bindings
        .iter()
        .find(|b| b.kind == 7)
        .copied()
        .unwrap_or_else(|| {
            panic!(
                "expected BindlessSamplerArray (kind=7) in {:?}",
                ps.bindings
            )
        });
    let draw_bindings = vec![
        D3d12ExecBoundSlot {
            spirv_binding: tex_arr_b.spirv_binding,
            kind: tex_arr_b.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::DescriptorArray(
                (0..4u32)
                    .map(|i| {
                        (
                            i,
                            D3d12ExecResolvedBinding::texture_srv_2d(10 + u64::from(i), 0, 1),
                        )
                    })
                    .collect(),
            ),
        },
        D3d12ExecBoundSlot {
            spirv_binding: samp_arr_b.spirv_binding,
            kind: samp_arr_b.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::DescriptorArray(vec![
                (0, sampler_desc(D3D12_FILTER_MIN_MAG_MIP_POINT)),
                (1, sampler_desc(D3D12_FILTER_MIN_MAG_MIP_LINEAR)),
            ]),
        },
    ];

    let pso = default_gfx_pso(
        361_002,
        vs,
        ps,
        merged,
        quad_input_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    cmds.extend([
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
            pso_id: 361_002,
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
    ]);

    let upload_refs: Vec<(u64, &[u8])> =
        uploads.iter().map(|(id, v)| (*id, v.as_slice())).collect();
    let rbs = run_batch(
        &mut exec,
        &resources,
        &upload_refs,
        &[(30, RB_BYTES)],
        &[pso],
        &[],
        &cmds,
        "entry361_nonuniform_tex_sampler_arrays",
    );
    let rb = find_rb(&rbs, 30);
    // Rows 0 (point) and 1 (linear): dynamic NonUniformResourceIndex across all 4 textures.
    for col in 0..4usize {
        let px_pt = read_rgba(rb, ROW_PITCH as usize, col * 16 + 8, 8);
        let px_lin = read_rgba(rb, ROW_PITCH as usize, col * 16 + 8, 24);
        check_point_vs_linear(px_pt, px_lin, col, "nonuniform_ps");
    }
    // Row 2: constant textures[0] (cols 0-1) and textures[2] (cols 2-3) with point/linear.
    check_point_vs_linear(
        read_rgba(rb, ROW_PITCH as usize, 8, 40),
        read_rgba(rb, ROW_PITCH as usize, 24, 40),
        0,
        "mixed_const_tex0",
    );
    check_point_vs_linear(
        read_rgba(rb, ROW_PITCH as usize, 40, 40),
        read_rgba(rb, ROW_PITCH as usize, 56, 40),
        2,
        "mixed_const_tex2",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry361_compute_structured_buffer_arrays_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("compute_structured_buf_arrays") else {
        return;
    };

    const COUNT: usize = 32;
    const BUF_BYTES: usize = COUNT * 4;

    // Constant + dynamic NonUniformResourceIndex across StructuredBuffer[3] and RWStructuredBuffer[2].
    let cs_hlsl = r#"
        StructuredBuffer<uint> src_bufs[3] : register(t0);
        RWStructuredBuffer<uint> dst_bufs[2] : register(u0);

        [numthreads(32, 1, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            uint tid = dtid.x;
            uint s_idx = NonUniformResourceIndex(tid % 3u);
            uint d_idx = NonUniformResourceIndex(tid & 1u);
            uint c0 = src_bufs[0][tid];
            uint c2 = src_bufs[2][tid];
            uint dyn_val = src_bufs[s_idx][tid];
            // Combine constant and dynamic reads, and write to both dynamic and constant destinations.
            dst_bufs[d_idx][tid] = dyn_val + c0;
            if (tid < 8u) {
                dst_bufs[1 - d_idx][tid] = c2 ^ 0xA5A5u;
            }
        }
    "#;

    let cs = compile_hlsl_stage_opt("entry361_sbuf_cs", cs_hlsl, "CSMain", "cs_5_0");
    eprintln!("[entry361] sbuf CS bindings: {:?}", cs.bindings);

    let src0: Vec<u32> = (0..COUNT as u32).map(|i| 1000 + i).collect();
    let src1: Vec<u32> = (0..COUNT as u32).map(|i| 2000 + i * 3).collect();
    let src2: Vec<u32> = (0..COUNT as u32).map(|i| 3000 + i * 7).collect();
    let zeros = vec![0u32; COUNT];

    let resources = vec![
        buffer_spec(1, BUF_BYTES, true, false),
        buffer_spec(2, BUF_BYTES, true, false),
        buffer_spec(3, BUF_BYTES, true, false),
        buffer_spec(10, BUF_BYTES, false, true),
        buffer_spec(11, BUF_BYTES, false, true),
    ];
    let b0 = u32s_to_bytes(&src0);
    let b1 = u32s_to_bytes(&src1);
    let b2 = u32s_to_bytes(&src2);
    let bz = u32s_to_bytes(&zeros);
    let uploads = vec![
        (1, b0.as_slice()),
        (2, b1.as_slice()),
        (3, b2.as_slice()),
        (10, bz.as_slice()),
        (11, bz.as_slice()),
    ];

    let src_arr_b = find_binding(&cs.bindings, 2, 0);
    let dst_arr_b = find_binding(&cs.bindings, 4, 0);
    let pso = D3d12ExecComputePsoSpec {
        id: 361_010,
        cs_spirv: cs.spirv,
        bindings: cs.bindings.clone(),
    };
    let dispatch_bindings = vec![
        D3d12ExecBoundSlot {
            spirv_binding: src_arr_b.spirv_binding,
            kind: src_arr_b.kind,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::DescriptorArray(vec![
                (
                    0,
                    D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 1,
                        offset: 0,
                        size: BUF_BYTES as u64,
                    },
                ),
                (
                    1,
                    D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 2,
                        offset: 0,
                        size: BUF_BYTES as u64,
                    },
                ),
                (
                    2,
                    D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 3,
                        offset: 0,
                        size: BUF_BYTES as u64,
                    },
                ),
            ]),
        },
        D3d12ExecBoundSlot {
            spirv_binding: dst_arr_b.spirv_binding,
            kind: dst_arr_b.kind,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::DescriptorArray(vec![
                (
                    0,
                    D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 10,
                        offset: 0,
                        size: BUF_BYTES as u64,
                    },
                ),
                (
                    1,
                    D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 11,
                        offset: 0,
                        size: BUF_BYTES as u64,
                    },
                ),
            ]),
        },
    ];
    let cmds = vec![D3d12ExecCommand::Dispatch {
        pso_id: 361_010,
        bindings: dispatch_bindings,
        x: 1,
        y: 1,
        z: 1,
    }];

    let rbs = run_batch(
        &mut exec,
        &resources,
        &uploads,
        &[(10, BUF_BYTES), (11, BUF_BYTES)],
        &[],
        &[pso],
        &cmds,
        "entry361_compute_structured_buf_arrays",
    );
    let out0 = bytes_to_u32s(find_rb(&rbs, 10));
    let out1 = bytes_to_u32s(find_rb(&rbs, 11));
    let srcs = [&src0, &src1, &src2];
    for tid in 0..COUNT {
        let s_idx = tid % 3;
        let d_idx = tid & 1;
        let expected_dyn = srcs[s_idx][tid] + src0[tid];
        let actual_dyn = if d_idx == 0 { out0[tid] } else { out1[tid] };
        assert_eq!(
            actual_dyn, expected_dyn,
            "sbuf dyn mismatch tid={tid} s_idx={s_idx} d_idx={d_idx}"
        );
        let actual_other = if d_idx == 0 { out1[tid] } else { out0[tid] };
        let expected_other = if tid < 8 { src2[tid] ^ 0xA5A5u32 } else { 0 };
        assert_eq!(
            actual_other, expected_other,
            "sbuf secondary mismatch tid={tid} d_idx={d_idx}"
        );
    }
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry361_compute_rwtexture2d_array_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("compute_rwtexture2d_array") else {
        return;
    };

    const W: u32 = 8;
    const H: u32 = 8;
    const ROW_PITCH: u32 = 256;
    const RB_BYTES: usize = (ROW_PITCH * H) as usize;

    let cs_hlsl = r#"
        RWTexture2D<float4> uav_imgs[2] : register(u0);

        [numthreads(8, 8, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            uint idx = NonUniformResourceIndex((dtid.x + dtid.y) & 1u);
            float rx = (float)dtid.x / 7.0;
            float gy = (float)dtid.y / 7.0;
            // Write primary checkerboard pixel into selected UAV image and sentinel into the other.
            uav_imgs[idx][dtid.xy] = float4(rx, gy, (idx == 0u) ? 0.25 : 0.75, 1.0);
            uav_imgs[1u - idx][dtid.xy] = float4((idx == 0u) ? 0.1 : 0.9, 0.5, 0.0, 1.0);
        }
    "#;

    let cs = compile_hlsl_stage_opt("entry361_uav_img_cs", cs_hlsl, "CSMain", "cs_5_0");
    eprintln!("[entry361] uav_img CS bindings: {:?}", cs.bindings);

    let resources = vec![
        tex2d_spec(10, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false),
        tex2d_spec(11, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false),
        buffer_spec(20, RB_BYTES, false, true),
        buffer_spec(21, RB_BYTES, false, true),
    ];

    let uav_arr_b = find_binding(&cs.bindings, 10, 0);
    let pso = D3d12ExecComputePsoSpec {
        id: 361_020,
        cs_spirv: cs.spirv,
        bindings: cs.bindings.clone(),
    };
    let dispatch_bindings = vec![D3d12ExecBoundSlot {
        spirv_binding: uav_arr_b.spirv_binding,
        kind: uav_arr_b.kind,
        stages: SHADER_STAGE_COMPUTE_BIT,
        payload: D3d12ExecResolvedBinding::DescriptorArray(vec![
            (
                0,
                D3d12ExecResolvedBinding::StorageImage {
                    resource_id: 10,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    view_dimension: 4,
                },
            ),
            (
                1,
                D3d12ExecResolvedBinding::StorageImage {
                    resource_id: 11,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    view_dimension: 4,
                },
            ),
        ]),
    }];
    let cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: 361_020,
            bindings: dispatch_bindings,
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 20,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 10,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 21,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 11,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let rbs = run_batch(
        &mut exec,
        &resources,
        &[],
        &[(20, RB_BYTES), (21, RB_BYTES)],
        &[],
        &[pso],
        &cmds,
        "entry361_compute_rwtexture2d_array",
    );
    let rb0 = find_rb(&rbs, 20);
    let rb1 = find_rb(&rbs, 21);
    for y in 0..H as usize {
        for x in 0..W as usize {
            let idx = (x + y) & 1;
            let r = ((x as f32 / 7.0) * 255.0).round() as u8;
            let g = ((y as f32 / 7.0) * 255.0).round() as u8;
            let exp_primary = [r, g, if idx == 0 { 64 } else { 191 }, 255];
            let exp_other = [if idx == 0 { 26 } else { 230 }, 128, 0, 255];
            let (act0, act1) = (
                read_rgba(rb0, ROW_PITCH as usize, x, y),
                read_rgba(rb1, ROW_PITCH as usize, x, y),
            );
            if idx == 0 {
                assert_rgba_near(act0, exp_primary, 2, &format!("uav0 ({x},{y})"));
                assert_rgba_near(act1, exp_other, 2, &format!("uav1 ({x},{y})"));
            } else {
                assert_rgba_near(act1, exp_primary, 2, &format!("uav1 ({x},{y})"));
                assert_rgba_near(act0, exp_other, 2, &format!("uav0 ({x},{y})"));
            }
        }
    }
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry361_cross_pass_uav_array_to_srv_array_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("cross_pass_uav_to_srv_array") else {
        return;
    };

    const TEX_DIM: u32 = 4;
    const W: u32 = 64;
    const H: u32 = 16;
    const ROW_PITCH: u32 = 256;
    const RB_BYTES: usize = (ROW_PITCH * H) as usize;

    let cs_hlsl = r#"
        RWTexture2D<float4> uav_imgs[2] : register(u0);
        [numthreads(4, 4, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            uav_imgs[0][dtid.xy] = float4(1.0, 0.25, 0.0, 1.0);
            uav_imgs[1][dtid.xy] = float4(0.0, 0.75, 1.0, 1.0);
            uint dyn_i = NonUniformResourceIndex(dtid.x & 1u);
            if (dtid.x >= 2u) {
                uav_imgs[dyn_i][dtid.xy] = (dyn_i == 0u)
                    ? float4(0.5, 0.0, 1.0, 1.0)
                    : float4(0.25, 1.0, 0.25, 1.0);
            }
        }
    "#;
    let ps_hlsl = r#"
        Texture2D<float4> textures[4] : register(t1);
        SamplerState samplers[2] : register(s0);
        struct PSIn {
            float4 pos : SV_Position;
            float2 uv  : TEXCOORD0;
        };
        float4 PSMain(PSIn input) : SV_Target {
            uint col = min((uint)(input.pos.x / 16.0), 3u);
            return textures[NonUniformResourceIndex(col)].Sample(samplers[0], float2(0.125, 0.5));
        }
    "#;

    let cs = compile_hlsl_stage_opt("entry361_xpass_cs", cs_hlsl, "CSMain", "cs_5_0");
    let vs = compile_hlsl_stage_opt("entry361_xpass_vs", VS_QUAD, "VSMain", "vs_5_0");
    let ps = compile_hlsl_stage_opt("entry361_xpass_ps", ps_hlsl, "PSMain", "ps_5_0");
    let merged = merge_bindings(&[&vs.bindings, &ps.bindings]);

    let vb = fullscreen_quad_vb();
    let (up2_data, up2_pitch) = pad_rows_to_256(
        &make_2x2_split_tex([255, 0, 255, 255], [255, 0, 255, 255]),
        2,
        2,
        4,
    );
    let (up3_data, up3_pitch) = pad_rows_to_256(
        &make_2x2_split_tex([255, 255, 0, 255], [255, 255, 0, 255]),
        2,
        2,
        4,
    );

    let resources = vec![
        buffer_spec(1, vb.len(), true, false),
        tex2d_spec(10, TEX_DIM, TEX_DIM, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false),
        tex2d_spec(11, TEX_DIM, TEX_DIM, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false),
        tex2d_spec(12, 2, 2, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false),
        tex2d_spec(13, 2, 2, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false),
        buffer_spec(102, up2_data.len(), true, false),
        buffer_spec(103, up3_data.len(), true, false),
        tex2d_spec(20, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        buffer_spec(30, RB_BYTES, false, true),
    ];
    let uploads = vec![
        (1, vb.as_slice()),
        (102, up2_data.as_slice()),
        (103, up3_data.as_slice()),
    ];

    let uav_b = find_binding(&cs.bindings, 10, 0);
    let tex_b = find_binding(&ps.bindings, 8, 1);
    let samp_b = ps
        .bindings
        .iter()
        .find(|b| b.kind == 7)
        .copied()
        .unwrap_or_else(|| {
            panic!(
                "expected BindlessSamplerArray (kind=7) in {:?}",
                ps.bindings
            )
        });

    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 361_030,
        cs_spirv: cs.spirv,
        bindings: cs.bindings.clone(),
    };
    let gfx_pso = default_gfx_pso(
        361_031,
        vs,
        ps,
        merged,
        quad_input_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let cmds = vec![
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 12,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: 102,
            src_offset: 0,
            row_pitch: up2_pitch,
            width: 2,
            height: 2,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 13,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: 103,
            src_offset: 0,
            row_pitch: up3_pitch,
            width: 2,
            height: 2,
            depth: 1,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 361_030,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: uav_b.spirv_binding,
                kind: uav_b.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::DescriptorArray(vec![
                    (
                        0,
                        D3d12ExecResolvedBinding::StorageImage {
                            resource_id: 10,
                            mip_slice: 0,
                            first_array_slice: 0,
                            array_size: 1,
                            view_dimension: 4,
                        },
                    ),
                    (
                        1,
                        D3d12ExecResolvedBinding::StorageImage {
                            resource_id: 11,
                            mip_slice: 0,
                            first_array_slice: 0,
                            array_size: 1,
                            view_dimension: 4,
                        },
                    ),
                ]),
            }],
            x: 1,
            y: 1,
            z: 1,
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
            pso_id: 361_031,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: tex_b.spirv_binding,
                    kind: tex_b.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::DescriptorArray(
                        (0..4u32)
                            .map(|i| {
                                (
                                    i,
                                    D3d12ExecResolvedBinding::texture_srv_2d(
                                        10 + u64::from(i),
                                        0,
                                        1,
                                    ),
                                )
                            })
                            .collect(),
                    ),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: samp_b.spirv_binding,
                    kind: samp_b.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::DescriptorArray(vec![
                        (0, sampler_desc(D3D12_FILTER_MIN_MAG_MIP_POINT)),
                        (1, sampler_desc(D3D12_FILTER_MIN_MAG_MIP_LINEAR)),
                    ]),
                },
            ],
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
    ];

    let rbs = run_batch(
        &mut exec,
        &resources,
        &uploads,
        &[(30, RB_BYTES)],
        &[gfx_pso],
        &[cmp_pso],
        &cmds,
        "entry361_cross_pass_uav_to_srv_array",
    );
    let rb = find_rb(&rbs, 30);
    assert_rgba_near(
        read_rgba(rb, ROW_PITCH as usize, 8, 8),
        [255, 64, 0, 255],
        2,
        "xpass col0",
    );
    assert_rgba_near(
        read_rgba(rb, ROW_PITCH as usize, 24, 8),
        [0, 191, 255, 255],
        2,
        "xpass col1",
    );
    assert_rgba_near(
        read_rgba(rb, ROW_PITCH as usize, 40, 8),
        [255, 0, 255, 255],
        2,
        "xpass col2",
    );
    assert_rgba_near(
        read_rgba(rb, ROW_PITCH as usize, 56, 8),
        [255, 255, 0, 255],
        2,
        "xpass col3",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
