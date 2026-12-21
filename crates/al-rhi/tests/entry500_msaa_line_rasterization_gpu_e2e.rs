//! Entry #500: Live RTX 4060 Ti + WSL Mesa Lavapipe E2E verification for MSAA 4x
//! line rasterization, perspective near-plane-clipped `LINE_LIST` grids (modeled on
//! Entry #497's `sgl-lines-sapp_d3d11.exe` finding), `LINE_STRIP` polylines, dynamic
//! topology switching on a shared graphics PSO, wireframe `polygonMode = LINE`,
//! `cull_mode` invariance for lines, `SetLineWidth` sanitization, and `depth_clamp_enable`.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecCommand, D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement, D3d12ExecRenderTarget,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
};
use al_rhi::vulkan::VulkanDevice;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, HlslCompileOptions};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;

const D3D12_TOPOLOGY_LINELIST: u32 = 2;
const D3D12_TOPOLOGY_LINESTRIP: u32 = 3;
const D3D12_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_FILL_MODE_WIREFRAME: u32 = 2;
const D3D12_FILL_MODE_SOLID: u32 = 3;

const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CULL_MODE_FRONT: u32 = 2;
const D3D12_CULL_MODE_BACK: u32 = 3;

const D3D12_CMP_LESS_EQUAL: u32 = 4;
const D3D12_CMP_ALWAYS: u32 = 8;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const LINE_VS: &str = r#"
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

const PERSPECTIVE_LINE_VS: &str = r#"
cbuffer Params : register(b0) {
    float4x4 mvp;
};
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
    o.pos = mul(mvp, float4(input.pos, 1.0));
    o.col = input.col;
    return o;
}
"#;

const LINE_PS: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR;
};
float4 main(PsIn input) : SV_Target {
    return input.col;
}
"#;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry500_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, PathBuf, bool, String)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry500 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let name = info.device_name.clone();
    let is_llvmpipe = name.to_ascii_lowercase().contains("llvmpipe");
    eprintln!(
        "[entry500] {label}: adapter=`{name}` vendor=0x{:04x} device=0x{:04x} llvmpipe={is_llvmpipe}",
        info.vendor_id, info.device_id
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, cache_dir, is_llvmpipe, name))
}

fn compile_hlsl_opt(
    source_name: &str,
    src: &str,
    entry_point: &str,
    target: &str,
    binding_offset: u32,
) -> (
    Vec<u32>,
    Vec<al_rhi::d3d12_vk_exec::D3d12ExecShaderBindingSpec>,
) {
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
    let bindings = compiled
        .bindings
        .iter()
        .map(|b| al_rhi::d3d12_vk_exec::D3d12ExecShaderBindingSpec {
            kind: match b.kind {
                al_shader::DxbcBindingKind::ConstantBuffer => 0,
                al_shader::DxbcBindingKind::TextureSrv => 1,
                al_shader::DxbcBindingKind::StructuredSrv => 2,
                al_shader::DxbcBindingKind::Sampler => 3,
                al_shader::DxbcBindingKind::StructuredUav => 4,
                al_shader::DxbcBindingKind::BindlessTextureArray => 5,
                al_shader::DxbcBindingKind::BindlessStorageBufferArray => 6,
                al_shader::DxbcBindingKind::BindlessSamplerArray => 7,
                al_shader::DxbcBindingKind::TextureSrvArray => 8,
                al_shader::DxbcBindingKind::UavCounter => 9,
                al_shader::DxbcBindingKind::StorageImage => 10,
                al_shader::DxbcBindingKind::AccelerationStructure => 11,
                al_shader::DxbcBindingKind::TexelBufferSrv => 12,
                al_shader::DxbcBindingKind::TexelBufferUav => 13,
            },
            register: b.register,
            space: b.space,
            spirv_binding: b.spirv_binding.saturating_add(binding_offset),
        })
        .collect();
    (opt, bindings)
}

fn align_up(v: u32, a: u32) -> u32 {
    (v + a - 1) & !(a - 1)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Vertex {
    pos: [f32; 3],
    col: [f32; 4],
}

fn vertices_to_bytes(verts: &[Vertex]) -> Vec<u8> {
    let mut out = Vec::with_capacity(verts.len() * 28);
    for v in verts {
        for f in v.pos {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for f in v.col {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
    out
}

fn mat4_mul_cols(a: [f32; 16], b: [f32; 16]) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for c in 0..4 {
        for r in 0..4 {
            let mut sum = 0.0f32;
            for k in 0..4 {
                sum += a[k * 4 + r] * b[c * 4 + k];
            }
            out[c * 4 + r] = sum;
        }
    }
    out
}

/// Column-major right-handed perspective projection matching sgl_perspective (Z in [0, 1]).
fn perspective_rh_zo(fovy_rad: f32, aspect: f32, near: f32, far: f32) -> [f32; 16] {
    let f = 1.0 / (fovy_rad * 0.5).tan();
    let nf = 1.0 / (near - far);
    [
        f / aspect,
        0.0,
        0.0,
        0.0,
        0.0,
        f,
        0.0,
        0.0,
        0.0,
        0.0,
        far * nf,
        -1.0,
        0.0,
        0.0,
        (far * near) * nf,
        0.0,
    ]
}

fn translate_cols(tx: f32, ty: f32, tz: f32) -> [f32; 16] {
    [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, tx, ty, tz, 1.0,
    ]
}

fn mat4_to_bytes_hlsl(m: [f32; 16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(256);
    for f in m {
        out.extend_from_slice(&f.to_le_bytes());
    }
    out.resize(256, 0);
    out
}

fn pos_col_elements() -> Vec<D3d12ExecInputElement> {
    vec![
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
    ]
}

fn pos_col_vs_inputs() -> Vec<(String, u32, u32)> {
    vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)]
}

#[allow(clippy::too_many_arguments)]
fn make_line_pso(
    id: u64,
    vs: Vec<u32>,
    ps: Vec<u32>,
    bindings: Vec<al_rhi::d3d12_vk_exec::D3d12ExecShaderBindingSpec>,
    fill_mode: u32,
    cull_mode: u32,
    depth_enable: bool,
    depth_clamp_enable: bool,
    sample_count: u32,
    dsv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv: vs,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps),
        bindings,
        vs_inputs: pos_col_vs_inputs(),
        input_elements: pos_col_elements(),
        fill_mode,
        cull_mode,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable,
        depth_write: depth_enable,
        depth_func: if depth_enable {
            D3D12_CMP_LESS_EQUAL
        } else {
            D3D12_CMP_ALWAYS
        },
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: D3d12ExecStencilOpDesc::default(),
        back_stencil: D3d12ExecStencilOpDesc::default(),
        sample_count,
        depth_clamp_enable,
        alpha_to_coverage_enable: false,
        blend_enable: [false; 8],
        src_blend: [1; 8],
        dst_blend: [0; 8],
        blend_op: [1; 8],
        src_blend_alpha: [1; 8],
        dst_blend_alpha: [0; 8],
        blend_op_alpha: [1; 8],
        write_mask: [0xF; 8],
        num_rts: 1,
        rtv_formats: [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
        dsv_format,
    }
}

fn buf_spec(id: u64, size_bytes: u64, is_upload: bool, is_readback: bool) -> D3d12ExecResourceSpec {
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

fn tex_spec(
    id: u64,
    width: u32,
    height: u32,
    sample_count: u32,
    dxgi_format: u32,
    is_depth: bool,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 3, // TEXTURE2D
            width,
            height,
            depth_or_array_size: 1,
            mip_levels: 1,
            sample_count,
            dxgi_format,
            is_depth,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(bid, _)| *bid == id)
        .map(|(_, bytes)| bytes.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn px_rgba(bytes: &[u8], pitch: u32, x: u32, y: u32) -> [u8; 4] {
    let off = (y * pitch + x * 4) as usize;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn maybe_dump_ppm(name: &str, bytes: &[u8], pitch: u32, width: u32, height: u32) {
    let Ok(dir) = std::env::var("AL_ENTRY500_DUMP_PPM_DIR") else {
        return;
    };
    let path = Path::new(&dir).join(format!("{name}.ppm"));
    let _ = std::fs::create_dir_all(&dir);
    let mut out = format!("P6\n{width} {height}\n255\n").into_bytes();
    out.reserve((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            let p = px_rgba(bytes, pitch, x, y);
            out.push(p[0]);
            out.push(p[1]);
            out.push(p[2]);
        }
    }
    let _ = std::fs::write(&path, out);
    eprintln!("[entry500] dumped {}", path.display());
}

fn build_sgl_grid_vertices() -> Vec<Vertex> {
    let mut verts = Vec::new();
    let mag = [1.0, 0.0, 1.0, 1.0];
    let num = 64i32;
    let dist = 4.0f32;
    let z_offset = (dist / 8.0) * 7.0; // frame 31 & 7
    for &y in &[-7.0f32, 7.0f32] {
        for i in 0..num {
            let x = i as f32 * dist - num as f32 * dist * 0.5;
            verts.push(Vertex {
                pos: [x, y, -(num as f32) * dist],
                col: mag,
            });
            verts.push(Vertex {
                pos: [x, y, 0.0],
                col: mag,
            });
        }
        for i in 0..num {
            let z = z_offset + i as f32 * dist - num as f32 * dist;
            verts.push(Vertex {
                pos: [-(num as f32) * dist * 0.5, y, z],
                col: mag,
            });
            verts.push(Vertex {
                pos: [num as f32 * dist * 0.5, y, z],
                col: mag,
            });
        }
    }
    verts
}

fn measure_grid_metrics(bytes: &[u8], pitch: u32, width: u32, height: u32) -> (usize, u32) {
    let mut non_black = 0usize;
    let mut max_off_horizon_vrun = 0u32;
    for y in 0..height {
        for x in 0..width {
            let p = px_rgba(bytes, pitch, x, y);
            if p[0] > 8 || p[1] > 8 || p[2] > 8 {
                non_black += 1;
            }
        }
    }
    // Check vertical thickness in off-horizon regions (crisp 1px horizontal grid lines
    // have vertical run 1..2 px; tile-boundary clipping blocks produce tall 20..64 px runs).
    for x in 0..width {
        for &(y0, y1) in &[(0u32, 200u32), (312u32, height)] {
            let mut vrun = 0u32;
            for y in y0..y1 {
                let p = px_rgba(bytes, pitch, x, y);
                let is_mag = p[0] > 180 && p[1] < 40 && p[2] > 180;
                if is_mag {
                    vrun += 1;
                    if vrun > max_off_horizon_vrun {
                        max_off_horizon_vrun = vrun;
                    }
                } else {
                    vrun = 0;
                }
            }
        }
    }
    (non_black, max_off_horizon_vrun)
}

#[test]
fn entry500_msaa4_perspective_grid_and_depth_clamp() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir, is_llvmpipe, adapter)) = open_executor("grid_msaa4") else {
        return;
    };

    const W: u32 = 512;
    const H: u32 = 512;
    let pitch = align_up(W * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rb_bytes = (pitch * H) as u64;

    let (vs, vs_binds) = compile_hlsl_opt(
        "e500_persp_vs.hlsl",
        PERSPECTIVE_LINE_VS,
        "main",
        "vs_5_0",
        0,
    );
    let (ps, _) = compile_hlsl_opt("e500_line_ps.hlsl", LINE_PS, "main", "ps_5_0", 0);

    let b0 = vs_binds
        .iter()
        .find(|b| b.kind == 0 && b.register == 0)
        .copied()
        .expect("b0 CBV binding");

    // Replicate frame 31 transform from sgl-lines-sapp.c.
    let frame = 31.0f32;
    let proj = perspective_rh_zo(45.0f32.to_radians(), 1.0, 0.1, 1000.0);
    let mv = translate_cols((frame * 0.02).sin() * 16.0, (frame * 0.01).sin() * 4.0, 0.0);
    let mvp = mat4_mul_cols(proj, mv);
    let cb_data = mat4_to_bytes_hlsl(mvp);

    let grid_verts = build_sgl_grid_vertices();
    let vb_data = vertices_to_bytes(&grid_verts);
    let vb_count = grid_verts.len() as u32;

    let id_cb = 500_001;
    let id_vb = 500_002;
    let id_msaa_s4 = 500_010;
    let id_dsv_s4 = 500_011;
    let id_res_s4 = 500_012;
    let id_rb_s4 = 500_013;
    let id_rt_s1 = 500_020;
    let id_dsv_s1 = 500_021;
    let id_rb_s1 = 500_022;
    let id_msaa_clamp = 500_030;
    let id_dsv_clamp = 500_031;
    let id_res_clamp = 500_032;
    let id_rb_clamp = 500_033;

    let resources = vec![
        buf_spec(id_cb, 256, true, false),
        buf_spec(id_vb, vb_data.len() as u64, true, false),
        tex_spec(id_msaa_s4, W, H, 4, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        tex_spec(id_dsv_s4, W, H, 4, DXGI_FORMAT_D32_FLOAT, true, false),
        tex_spec(id_res_s4, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        buf_spec(id_rb_s4, rb_bytes, false, true),
        tex_spec(id_rt_s1, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        tex_spec(id_dsv_s1, W, H, 1, DXGI_FORMAT_D32_FLOAT, true, false),
        buf_spec(id_rb_s1, rb_bytes, false, true),
        tex_spec(
            id_msaa_clamp,
            W,
            H,
            4,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        tex_spec(id_dsv_clamp, W, H, 4, DXGI_FORMAT_D32_FLOAT, true, false),
        tex_spec(
            id_res_clamp,
            W,
            H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        buf_spec(id_rb_clamp, rb_bytes, false, true),
    ];

    let gfx_psos = vec![
        make_line_pso(
            500_101,
            vs.clone(),
            ps.clone(),
            vs_binds.clone(),
            D3D12_FILL_MODE_SOLID,
            D3D12_CULL_MODE_NONE,
            true,
            false,
            4,
            DXGI_FORMAT_D32_FLOAT,
        ),
        make_line_pso(
            500_102,
            vs.clone(),
            ps.clone(),
            vs_binds.clone(),
            D3D12_FILL_MODE_SOLID,
            D3D12_CULL_MODE_NONE,
            true,
            false,
            1,
            DXGI_FORMAT_D32_FLOAT,
        ),
        make_line_pso(
            500_103,
            vs,
            ps,
            vs_binds,
            D3D12_FILL_MODE_SOLID,
            D3D12_CULL_MODE_NONE,
            true,
            true,
            4,
            DXGI_FORMAT_D32_FLOAT,
        ),
    ];

    let cb_binding = vec![al_rhi::d3d12_vk_exec::D3d12ExecBoundSlot {
        spirv_binding: b0.spirv_binding,
        kind: b0.kind,
        stages: 0x01,
        payload: al_rhi::d3d12_vk_exec::D3d12ExecResolvedBinding::UniformBuffer {
            resource_id: id_cb,
            offset: 0,
            size: 256,
        },
    }];

    let uploads = [(id_cb, cb_data.as_slice()), (id_vb, vb_data.as_slice())];

    let cmds = vec![
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_LINELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(id_vb, 0, 28)],
        },
        D3d12ExecCommand::SetLineWidth(1.0),
        // Pass 1: 4x MSAA, depth_clamp=false
        D3d12ExecCommand::ClearRtv {
            resource_id: id_msaa_s4,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: id_dsv_s4,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_msaa_s4, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(id_dsv_s4, 0)),
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 500_101,
            bindings: cb_binding.clone(),
            vertex_count: vb_count,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResolveSubresource {
            dst_id: id_res_s4,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: id_msaa_s4,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb_s4,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: id_res_s4,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Pass 2: 1x baseline, depth_clamp=false
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rt_s1,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: id_dsv_s1,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_rt_s1, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(id_dsv_s1, 0)),
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 500_102,
            bindings: cb_binding.clone(),
            vertex_count: vb_count,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb_s1,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: id_rt_s1,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Pass 3: 4x MSAA, depth_clamp=true
        D3d12ExecCommand::ClearRtv {
            resource_id: id_msaa_clamp,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: id_dsv_clamp,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_msaa_clamp, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(id_dsv_clamp, 0)),
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 500_103,
            bindings: cb_binding,
            vertex_count: vb_count,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResolveSubresource {
            dst_id: id_res_clamp,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: id_msaa_clamp,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb_clamp,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: id_res_clamp,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &uploads,
            &[
                (id_rb_s4, rb_bytes as usize),
                (id_rb_s1, rb_bytes as usize),
                (id_rb_clamp, rb_bytes as usize),
            ],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute grid msaa4");
    let rb_s4 = find_rb(&res.readback_buffers, id_rb_s4);
    let rb_s1 = find_rb(&res.readback_buffers, id_rb_s1);
    let rb_clamp = find_rb(&res.readback_buffers, id_rb_clamp);

    maybe_dump_ppm("e500_grid_s4", rb_s4, pitch, W, H);
    maybe_dump_ppm("e500_grid_s1", rb_s1, pitch, W, H);
    maybe_dump_ppm("e500_grid_s4_clamp", rb_clamp, pitch, W, H);

    let (nb_s4, run_s4) = measure_grid_metrics(rb_s4, pitch, W, H);
    let (nb_s1, run_s1) = measure_grid_metrics(rb_s1, pitch, W, H);
    let (nb_clamp, run_clamp) = measure_grid_metrics(rb_clamp, pitch, W, H);

    eprintln!(
        "[entry500 grid] adapter={adapter} s4(non_black={nb_s4}, max_off_horizon_vrun={run_s4}) \
         s1(non_black={nb_s1}, max_off_horizon_vrun={run_s1}) \
         s4_clamp(non_black={nb_clamp}, max_off_horizon_vrun={run_clamp})"
    );

    assert!(nb_s1 > 10_000, "1x baseline grid missing pixels: {nb_s1}");
    assert!(nb_s4 > 10_000, "4x MSAA grid missing pixels: {nb_s4}");
    assert!(
        nb_clamp > 10_000,
        "4x MSAA depth_clamp grid missing pixels: {nb_clamp}"
    );
    if !is_llvmpipe {
        // Steep perspective radial lines near the horizon band have vertical runs up to ~8 px;
        // tile-boundary clipping blocks produce 20..64 px tall solid runs.
        assert!(
            run_s4 <= 12,
            "unexpected tall magenta block on hardware GPU s4: {run_s4}"
        );
        assert!(
            run_clamp <= 12,
            "unexpected tall magenta block on hardware GPU s4_clamp: {run_clamp}"
        );
        assert!(
            nb_s4.abs_diff(nb_clamp) <= 64,
            "s4 vs s4_clamp divergence on hardware GPU: {nb_s4} vs {nb_clamp}"
        );
    }

    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry500_dynamic_topology_wireframe_cull_and_line_width_msaa4() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir, _is_llvmpipe, adapter)) = open_executor("dyn_topo_msaa4") else {
        return;
    };

    const W: u32 = 128;
    const H: u32 = 128;
    let pitch = align_up(W * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rb_bytes = (pitch * H) as u64;

    let (vs, _) = compile_hlsl_opt("e500_line_vs.hlsl", LINE_VS, "main", "vs_5_0", 0);
    let (ps, _) = compile_hlsl_opt("e500_line_ps.hlsl", LINE_PS, "main", "ps_5_0", 0);

    let red = [1.0, 0.0, 0.0, 1.0];
    let green = [0.0, 1.0, 0.0, 1.0];
    let blue = [0.0, 0.0, 1.0, 1.0];
    let cyan = [0.0, 1.0, 1.0, 1.0];

    let verts = vec![
        // 0..3: TRIANGLE_LIST in top-left quadrant (red)
        Vertex {
            pos: [-0.9, 0.9, 0.0],
            col: red,
        },
        Vertex {
            pos: [-0.2, 0.9, 0.0],
            col: red,
        },
        Vertex {
            pos: [-0.55, 0.2, 0.0],
            col: red,
        },
        // 3..5: LINE_LIST horizontal bar in top-right quadrant (green)
        Vertex {
            pos: [0.15, 0.55, 0.0],
            col: green,
        },
        Vertex {
            pos: [0.85, 0.55, 0.0],
            col: green,
        },
        // 5..8: LINE_STRIP diagonal V-polyline in bottom half (blue)
        Vertex {
            pos: [-0.8, -0.75, 0.0],
            col: blue,
        },
        Vertex {
            pos: [0.0, -0.35, 0.0],
            col: blue,
        },
        Vertex {
            pos: [0.8, -0.75, 0.0],
            col: blue,
        },
        // 8..11: Wireframe triangle in center (cyan)
        Vertex {
            pos: [-0.35, -0.15, 0.0],
            col: cyan,
        },
        Vertex {
            pos: [0.35, -0.15, 0.0],
            col: cyan,
        },
        Vertex {
            pos: [0.0, 0.2, 0.0],
            col: cyan,
        },
    ];
    let vb_data = vertices_to_bytes(&verts);

    let id_vb = 500_201;
    let id_msaa = 500_202;
    let id_res = 500_203;
    let id_rb = 500_204;

    let resources = vec![
        buf_spec(id_vb, vb_data.len() as u64, true, false),
        tex_spec(id_msaa, W, H, 4, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        tex_spec(id_res, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        buf_spec(id_rb, rb_bytes, false, true),
    ];

    // Shared PSO used dynamically across TRIANGLE_LIST, LINE_LIST, and LINE_STRIP.
    // Set cull_mode = BACK to prove line primitives are not culled.
    // Wireframe PSO with cull_mode = FRONT to test non-solid polygonMode = LINE.
    let gfx_psos = vec![
        make_line_pso(
            500_301,
            vs.clone(),
            ps.clone(),
            Vec::new(),
            D3D12_FILL_MODE_SOLID,
            D3D12_CULL_MODE_BACK,
            false,
            false,
            4,
            0,
        ),
        make_line_pso(
            500_302,
            vs,
            ps,
            Vec::new(),
            D3D12_FILL_MODE_WIREFRAME,
            D3D12_CULL_MODE_FRONT,
            false,
            false,
            4,
            0,
        ),
    ];

    let uploads = [(id_vb, vb_data.as_slice())];

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: id_msaa,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_msaa, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(id_vb, 0, 28)],
        },
        // Exercise invalid/wide SetLineWidth sanitization paths cleanly.
        D3d12ExecCommand::SetLineWidth(f32::NAN),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 500_301,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::SetLineWidth(1.0),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_LINELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 500_301,
            bindings: Vec::new(),
            vertex_count: 2,
            instance_count: 1,
            first_vertex: 3,
            first_instance: 0,
        },
        D3d12ExecCommand::SetLineWidth(-5.0),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_LINESTRIP),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 500_301,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 5,
            first_instance: 0,
        },
        D3d12ExecCommand::SetLineWidth(1.0),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 500_302,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 8,
            first_instance: 0,
        },
        D3d12ExecCommand::ResolveSubresource {
            dst_id: id_res,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: id_msaa,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: id_res,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &uploads,
            &[(id_rb, rb_bytes as usize)],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute dyn topo msaa4");
    let rb = find_rb(&res.readback_buffers, id_rb);

    let mut red_px = 0usize;
    let mut green_px = 0usize;
    let mut blue_px = 0usize;
    let mut cyan_px = 0usize;
    for y in 0..H {
        for x in 0..W {
            let p = px_rgba(rb, pitch, x, y);
            // Allow 1/4-sample MSAA resolve intensities (>= 48) for 1px lines.
            if p[0] > 180 && p[1] < 40 && p[2] < 40 {
                red_px += 1;
            } else if p[0] < 40 && p[1] > 48 && p[2] < 40 {
                green_px += 1;
            } else if p[0] < 40 && p[1] < 40 && p[2] > 48 {
                blue_px += 1;
            } else if p[0] < 40 && p[1] > 48 && p[2] > 48 {
                cyan_px += 1;
            }
        }
    }

    eprintln!(
        "[entry500 dyn_topo] adapter={adapter} red={red_px} green={green_px} blue={blue_px} cyan={cyan_px}"
    );
    assert!(red_px > 200, "TRIANGLE_LIST missing on MSAA4: {red_px}");
    assert!(
        green_px >= 20,
        "LINE_LIST missing or culled on MSAA4: {green_px}"
    );
    assert!(
        blue_px >= 40,
        "LINE_STRIP missing or culled on MSAA4: {blue_px}"
    );
    assert!(
        cyan_px >= 20,
        "wireframe polygonMode=LINE missing on MSAA4: {cyan_px}"
    );

    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
