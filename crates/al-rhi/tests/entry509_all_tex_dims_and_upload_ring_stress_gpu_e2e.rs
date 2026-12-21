//! Entry #509: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E verification for Entry #505
//! texture dimensions (SRV + UAV) and Entry #506 persistent upload ring slicing stress.
//!
//! Covers:
//! 1. `cs_6_6` live execution verifying exact CPU reference values across:
//!    - SRVs: `Texture1D`, `Texture1DArray`, `Texture2D`, `Texture2DArray`, `Texture3D`,
//!      `TextureCube`, `TextureCubeArray`, and typed `Buffer<float4>`.
//!    - UAVs (read + write + CPU readback): `RWTexture1D`, `RWTexture2D`, `RWTexture2DArray`,
//!      `RWTexture3D`, and `RWBuffer<float4>`.
//! 2. `ps_6_6` live execution verifying `Sample`, `SampleLevel`, and `Load` across all 8 SRV
//!    dimensions into a `16x1` `R32G32B32A32_FLOAT` render target with exact CPU readback.
//! 3. Entry #506 `execute_batch_on_queue_slices` stress test across 32 rapid streaming ring
//!    wraps with adjacent and overlapping slices, preserved sentinel bytes, buffer-to-texture
//!    uploads, and indirect draw argument slices, asserting zero leaks and
//!    `tracked_allocated_bytes() == 0` after teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12ExecUploadSlice, D3d12VkExecutor,
    PS_SPIRV_BINDING_OFFSET,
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
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_ALL_GFX: u32 = SHADER_STAGE_VERTEX_BIT | SHADER_STAGE_FRAGMENT_BIT;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_RESOURCE_DIM_TEX1D: u32 = 2;
const D3D12_RESOURCE_DIM_TEX2D: u32 = 3;
const D3D12_RESOURCE_DIM_TEX3D: u32 = 4;

const D3D12_SRV_DIMENSION_TEXTURE1D: u32 = 2;
const D3D12_SRV_DIMENSION_TEXTURE1DARRAY: u32 = 3;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
const D3D12_SRV_DIMENSION_TEXTURE3D: u32 = 8;
const D3D12_SRV_DIMENSION_TEXTURECUBE: u32 = 9;
const D3D12_SRV_DIMENSION_TEXTURECUBEARRAY: u32 = 10;

const D3D12_UAV_DIMENSION_TEXTURE1D: u32 = 2;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
const D3D12_UAV_DIMENSION_TEXTURE3D: u32 = 8;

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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry509")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry509_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry509 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    eprintln!(
        "[entry509] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        info.device_name, info.vendor_id, info.device_id
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, cache_dir))
}

fn align_up(v: u32, align: u32) -> u32 {
    (v + align - 1) & !(align - 1)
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

fn to_exec_bindings(
    bindings: &[DxbcSpirvBinding],
    binding_offset: u32,
) -> Vec<D3d12ExecShaderBindingSpec> {
    bindings
        .iter()
        .map(|b| D3d12ExecShaderBindingSpec {
            kind: binding_kind_code(b.kind),
            register: b.register,
            space: b.space,
            spirv_binding: b.spirv_binding + binding_offset,
        })
        .collect()
}

fn merge_bindings(lists: &[&[D3d12ExecShaderBindingSpec]]) -> Vec<D3d12ExecShaderBindingSpec> {
    let mut out = Vec::new();
    for list in lists {
        for &b in *list {
            if !out
                .iter()
                .any(|e: &D3d12ExecShaderBindingSpec| e.spirv_binding == b.spirv_binding)
            {
                out.push(b);
            }
        }
    }
    out
}

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, register: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == register)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={register} in {bindings:?}"))
        .spirv_binding
}

fn compile_and_check_hlsl(
    src: &str,
    entry: &str,
    target: &str,
    binding_offset: u32,
) -> (Vec<u32>, Vec<D3d12ExecShaderBindingSpec>) {
    let source_name = format!("entry509_{target}.hlsl");
    let compiled = compile_hlsl_to_spirv(
        src,
        &HlslCompileOptions {
            source_name: &source_name,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("compile {target} failed: {e:?}"));
    let mut words = compiled.spirv.words;
    if binding_offset > 0 {
        shift_spirv_bindings(&mut words, binding_offset);
    }
    validate_spirv(&words).unwrap_or_else(|e| panic!("pre-opt validate {target} failed: {e:?}"));
    let (opt1, _) =
        optimize_spirv_with_stats(words).unwrap_or_else(|e| panic!("opt1 {target} failed: {e:?}"));
    validate_spirv(&opt1).unwrap_or_else(|e| panic!("post-opt validate {target} failed: {e:?}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("opt2 {target} failed: {e:?}"));
    assert_eq!(opt1, opt2, "{target}: optimizer must be idempotent");
    let specs = to_exec_bindings(&compiled.bindings, binding_offset);
    (opt1, specs)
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
    dimension: u32,
    width: u32,
    height: u32,
    depth_or_array_size: u32,
    dxgi_format: u32,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension,
            width,
            height,
            depth_or_array_size,
            mip_levels: 1,
            sample_count: 1,
            dxgi_format,
            is_depth: false,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn point_clamp_sampler() -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
        filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        address_u: 3, // CLAMP
        address_v: 3,
        address_w: 3,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: D3D12_CMP_ALWAYS,
        border_color: 0,
        custom_border_rgba: None,
        min_lod: 0.0,
        max_lod: 0.0,
    }
}

fn srv_slot(
    binding: u32,
    stages: u32,
    res_id: u64,
    view_dim: u32,
    array_size: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 1,
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id: res_id,
            most_detailed_mip: 0,
            mip_levels: 1,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            view_dimension: view_dim,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size,
        },
    }
}

fn uav_tex_slot(
    binding: u32,
    stages: u32,
    res_id: u64,
    view_dim: u32,
    array_size: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 10,
        stages,
        payload: D3d12ExecResolvedBinding::StorageImage {
            resource_id: res_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size,
            view_dimension: view_dim,
        },
    }
}

fn texel_buf_slot(
    binding: u32,
    kind: u32,
    stages: u32,
    res_id: u64,
    size: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind,
        stages,
        payload: D3d12ExecResolvedBinding::TexelBuffer {
            resource_id: res_id,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            offset: 0,
            size,
        },
    }
}

fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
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
        front_stencil: default_stencil(),
        back_stencil: default_stencil(),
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
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    }
}

fn default_stencil() -> D3d12ExecStencilOpDesc {
    D3d12ExecStencilOpDesc {
        fail_op: 1,
        depth_fail_op: 1,
        pass_op: 1,
        func: D3D12_CMP_ALWAYS,
    }
}

fn pack_f4_slice(texels: &[[f32; 4]], width: u32, height: u32, row_pitch: u32) -> Vec<u8> {
    assert_eq!(texels.len(), (width * height) as usize);
    let mut out = vec![0u8; (row_pitch * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let v = texels[(y * width + x) as usize];
            let base = (y * row_pitch + x * 16) as usize;
            for c in 0..4 {
                out[base + c * 4..base + (c + 1) * 4].copy_from_slice(&v[c].to_le_bytes());
            }
        }
    }
    out
}

fn unpack_f4_slice(bytes: &[u8], width: u32, height: u32, row_pitch: u32) -> Vec<[f32; 4]> {
    let mut out = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            let base = (y * row_pitch + x * 16) as usize;
            let mut v = [0.0f32; 4];
            for (c, dst) in v.iter_mut().enumerate() {
                let raw = &bytes[base + c * 4..base + (c + 1) * 4];
                *dst = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
            }
            out.push(v);
        }
    }
    out
}

fn assert_f4_close(label: &str, got: [f32; 4], expected: [f32; 4], tol: f32) {
    for c in 0..4 {
        let diff = (got[c] - expected[c]).abs();
        assert!(
            diff <= tol && got[c].is_finite(),
            "{label} lane {c}: got={got:?} expected={expected:?} (diff={diff} > {tol})"
        );
    }
}

struct TexDimFixtures {
    t1d_vals: Vec<[f32; 4]>,
    t1da_vals: Vec<Vec<[f32; 4]>>,
    t2d_vals: Vec<[f32; 4]>,
    t2da_vals: Vec<Vec<[f32; 4]>>,
    t3d_vals: Vec<Vec<[f32; 4]>>,
    tcube_faces: [[f32; 4]; 6],
    tcubearr_faces: [[f32; 4]; 12],
    tbuf_vals: Vec<[f32; 4]>,
}

fn build_fixtures() -> TexDimFixtures {
    let t1d_vals: Vec<[f32; 4]> = (0..8)
        .map(|x| [1.0 + x as f32 * 0.25, 2.0, 0.5, 1.0])
        .collect();
    let t1da_vals: Vec<Vec<[f32; 4]>> = (0..3)
        .map(|l| {
            (0..8)
                .map(|x| [10.0 + l as f32, x as f32 * 0.5, 0.25 * (l + 1) as f32, 1.0])
                .collect()
        })
        .collect();
    let t2d_vals: Vec<[f32; 4]> = (0..16)
        .map(|i| {
            let x = (i % 4) as f32;
            let y = (i / 4) as f32;
            [20.0 + x, 30.0 + y, x + y * 0.5, 1.0]
        })
        .collect();
    let t2da_vals: Vec<Vec<[f32; 4]>> = (0..3)
        .map(|l| {
            (0..16)
                .map(|i| {
                    let x = (i % 4) as f32;
                    let y = (i / 4) as f32;
                    [40.0 + l as f32 * 10.0, x, y, 1.0]
                })
                .collect()
        })
        .collect();
    let t3d_vals: Vec<Vec<[f32; 4]>> = (0..4)
        .map(|z| {
            (0..16)
                .map(|i| {
                    let x = (i % 4) as f32;
                    let y = (i / 4) as f32;
                    [70.0 + z as f32, x * 2.0, y * 3.0, 1.0]
                })
                .collect()
        })
        .collect();
    let tcube_faces = [
        [101.0, 1.0, 0.0, 1.0],
        [102.0, 2.0, 0.0, 1.0],
        [103.0, 3.0, 0.0, 1.0],
        [104.0, 4.0, 0.0, 1.0],
        [105.0, 5.0, 0.0, 1.0],
        [106.0, 6.0, 0.0, 1.0],
    ];
    let mut tcubearr_faces = [[0.0f32; 4]; 12];
    for (f, dst) in tcubearr_faces.iter_mut().enumerate() {
        *dst = [200.0 + f as f32, (f / 6) as f32, (f % 6) as f32, 1.0];
    }
    let tbuf_vals: Vec<[f32; 4]> = (0..8)
        .map(|i| [300.0 + i as f32 * 1.5, -(i as f32), 4.0, 1.0])
        .collect();
    TexDimFixtures {
        t1d_vals,
        t1da_vals,
        t2d_vals,
        t2da_vals,
        t3d_vals,
        tcube_faces,
        tcubearr_faces,
        tbuf_vals,
    }
}

fn push_srv_uploads(
    fx: &TexDimFixtures,
    base_up_id: u64,
    tex_ids: [u64; 8],
    resources: &mut Vec<D3d12ExecResourceSpec>,
    upload_data: &mut Vec<(u64, Vec<u8>)>,
    cmds: &mut Vec<D3d12ExecCommand>,
) {
    let [id_t1d, id_t1da, id_t2d, id_t2da, id_t3d, id_cube, id_cubearr, id_tbuf] = tex_ids;
    let mut next_up = base_up_id;

    let mut add_tex_upload =
        |tex_id: u64, mip: u32, slice: u32, w: u32, h: u32, d: u32, pitch: u32, bytes: Vec<u8>| {
            let uid = next_up;
            next_up += 1;
            resources.push(buf_spec(uid, bytes.len() as u64, true, false));
            upload_data.push((uid, bytes));
            cmds.push(D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: tex_id,
                dst_mip: mip,
                dst_array_slice: slice,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: uid,
                src_offset: 0,
                row_pitch: pitch,
                width: w,
                height: h,
                depth: d,
            });
        };

    let p1 = align_up(8 * 16, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    add_tex_upload(
        id_t1d,
        0,
        0,
        8,
        1,
        1,
        p1,
        pack_f4_slice(&fx.t1d_vals, 8, 1, p1),
    );
    for (l, slice) in fx.t1da_vals.iter().enumerate() {
        add_tex_upload(
            id_t1da,
            0,
            l as u32,
            8,
            1,
            1,
            p1,
            pack_f4_slice(slice, 8, 1, p1),
        );
    }

    let p2 = align_up(4 * 16, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    add_tex_upload(
        id_t2d,
        0,
        0,
        4,
        4,
        1,
        p2,
        pack_f4_slice(&fx.t2d_vals, 4, 4, p2),
    );
    for (l, slice) in fx.t2da_vals.iter().enumerate() {
        add_tex_upload(
            id_t2da,
            0,
            l as u32,
            4,
            4,
            1,
            p2,
            pack_f4_slice(slice, 4, 4, p2),
        );
    }

    let mut t3d_bytes = Vec::with_capacity((p2 * 4 * 4) as usize);
    for zslice in &fx.t3d_vals {
        t3d_bytes.extend_from_slice(&pack_f4_slice(zslice, 4, 4, p2));
    }
    add_tex_upload(id_t3d, 0, 0, 4, 4, 4, p2, t3d_bytes);

    let pc = align_up(2 * 16, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    for (f, &color) in fx.tcube_faces.iter().enumerate() {
        let face_texels = [color; 4];
        add_tex_upload(
            id_cube,
            0,
            f as u32,
            2,
            2,
            1,
            pc,
            pack_f4_slice(&face_texels, 2, 2, pc),
        );
    }
    for (f, &color) in fx.tcubearr_faces.iter().enumerate() {
        let face_texels = [color; 4];
        add_tex_upload(
            id_cubearr,
            0,
            f as u32,
            2,
            2,
            1,
            pc,
            pack_f4_slice(&face_texels, 2, 2, pc),
        );
    }

    let mut tbuf_bytes = Vec::with_capacity(fx.tbuf_vals.len() * 16);
    for v in &fx.tbuf_vals {
        for c in v {
            tbuf_bytes.extend_from_slice(&c.to_le_bytes());
        }
    }
    let tbuf_up = next_up;
    resources.push(buf_spec(tbuf_up, tbuf_bytes.len() as u64, true, false));
    upload_data.push((tbuf_up, tbuf_bytes));
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: id_tbuf,
        dst_offset: 0,
        src_id: tbuf_up,
        src_offset: 0,
        num_bytes: (fx.tbuf_vals.len() * 16) as u64,
    });
}

#[test]
fn entry509_cs66_all_tex_dims_and_rwtex_readwrite_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = open_executor("cs66_all_tex_dims") else {
        return;
    };

    const CS_SRC: &str = r#"
Texture1D<float4>        gT1D      : register(t0);
Texture1DArray<float4>   gT1DA     : register(t1);
Texture2D<float4>        gT2D      : register(t2);
Texture2DArray<float4>   gT2DA     : register(t3);
Texture3D<float4>        gT3D      : register(t4);
TextureCube<float4>      gTCube    : register(t5);
TextureCubeArray<float4> gTCubeArr : register(t6);
Buffer<float4>           gTBuf     : register(t7);
SamplerState             gSamp     : register(s0);

RWStructuredBuffer<float4> gOut      : register(u0);
RWTexture1D<float4>        gRW1D     : register(u1);
RWTexture2D<float4>        gRW2D     : register(u2);
RWTexture2DArray<float4>   gRW2DA    : register(u3);
RWTexture3D<float4>        gRW3D     : register(u4);
RWBuffer<float4>           gRWBuf    : register(u5);

[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    // 0..1: Texture1D SampleLevel + Load
    gOut[0]  = gT1D.SampleLevel(gSamp, 3.5 / 8.0, 0.0);
    gOut[1]  = gT1D.Load(int2(6, 0));
    // 2..3: Texture1DArray SampleLevel + Load
    gOut[2]  = gT1DA.SampleLevel(gSamp, float2(5.5 / 8.0, 2.0), 0.0);
    gOut[3]  = gT1DA.Load(int3(2, 1, 0));
    // 4..5: Texture2D SampleLevel + Load
    gOut[4]  = gT2D.SampleLevel(gSamp, float2(2.5 / 4.0, 1.5 / 4.0), 0.0);
    gOut[5]  = gT2D.Load(int3(1, 3, 0));
    // 6..7: Texture2DArray SampleLevel + Load
    gOut[6]  = gT2DA.SampleLevel(gSamp, float3(3.5 / 4.0, 2.5 / 4.0, 2.0), 0.0);
    gOut[7]  = gT2DA.Load(int4(0, 1, 1, 0));
    // 8..9: Texture3D SampleLevel + Load
    gOut[8]  = gT3D.SampleLevel(gSamp, float3(2.5 / 4.0, 3.5 / 4.0, 2.5 / 4.0), 0.0);
    gOut[9]  = gT3D.Load(int4(1, 2, 3, 0));
    // 10..11: TextureCube SampleLevel (+Y and -Z)
    gOut[10] = gTCube.SampleLevel(gSamp, float3(0.0, 1.0, 0.0), 0.0);
    gOut[11] = gTCube.SampleLevel(gSamp, float3(0.0, 0.0, -1.0), 0.0);
    // 12..13: TextureCubeArray SampleLevel (cube 0 +X and cube 1 -Z)
    gOut[12] = gTCubeArr.SampleLevel(gSamp, float4(1.0, 0.0, 0.0, 0.0), 0.0);
    gOut[13] = gTCubeArr.SampleLevel(gSamp, float4(0.0, 0.0, -1.0, 1.0), 0.0);
    // 14..15: typed Buffer<float4> Load
    gOut[14] = gTBuf.Load(2);
    gOut[15] = gTBuf.Load(7);

    // UAV read-modify-write across all 5 RW dimensions
    gRW1D[3] = gRW1D[3] + float4(1.0, 2.0, 3.0, 4.0);
    gRW2D[uint2(2, 1)] = gRW2D[uint2(2, 1)] * 2.0 + float4(0.5, 0.25, 0.0, 1.0);
    gRW2DA[uint3(1, 3, 2)] = gRW2DA[uint3(1, 3, 2)] + float4(5.0, 6.0, 7.0, 8.0);
    gRW3D[uint3(3, 2, 1)] = gRW3D[uint3(3, 2, 1)] + float4(9.0, 10.0, 11.0, 12.0);
    gRWBuf[5] = gRWBuf[5] + float4(13.0, 14.0, 15.0, 16.0);
}
"#;

    let (cs_spv, cs_bindings) = compile_and_check_hlsl(CS_SRC, "main", "cs_6_6", 0);
    let fx = build_fixtures();

    let id_t1d = 1u64;
    let id_t1da = 2u64;
    let id_t2d = 3u64;
    let id_t2da = 4u64;
    let id_t3d = 5u64;
    let id_cube = 6u64;
    let id_cubearr = 7u64;
    let id_tbuf = 8u64;

    let id_out = 20u64;
    let id_rw1d = 21u64;
    let id_rw2d = 22u64;
    let id_rw2da = 23u64;
    let id_rw3d = 24u64;
    let id_rwbuf = 25u64;

    let id_rb_rw1d = 31u64;
    let id_rb_rw2d = 32u64;
    let id_rb_rw2da = 33u64;
    let id_rb_rw3d = 34u64;
    let id_rb_rwbuf = 35u64;

    let p1 = align_up(8 * 16, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let p2 = align_up(4 * 16, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);

    let mut resources = vec![
        tex_spec(
            id_t1d,
            D3D12_RESOURCE_DIM_TEX1D,
            8,
            1,
            1,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
        ),
        tex_spec(
            id_t1da,
            D3D12_RESOURCE_DIM_TEX1D,
            8,
            1,
            3,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
        ),
        tex_spec(
            id_t2d,
            D3D12_RESOURCE_DIM_TEX2D,
            4,
            4,
            1,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
        ),
        tex_spec(
            id_t2da,
            D3D12_RESOURCE_DIM_TEX2D,
            4,
            4,
            3,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
        ),
        tex_spec(
            id_t3d,
            D3D12_RESOURCE_DIM_TEX3D,
            4,
            4,
            4,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
        ),
        tex_spec(
            id_cube,
            D3D12_RESOURCE_DIM_TEX2D,
            2,
            2,
            6,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
        ),
        tex_spec(
            id_cubearr,
            D3D12_RESOURCE_DIM_TEX2D,
            2,
            2,
            12,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
        ),
        buf_spec(id_tbuf, (fx.tbuf_vals.len() * 16) as u64, false, false),
        buf_spec(id_out, 16 * 16, false, true),
        tex_spec(
            id_rw1d,
            D3D12_RESOURCE_DIM_TEX1D,
            8,
            1,
            1,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
        ),
        tex_spec(
            id_rw2d,
            D3D12_RESOURCE_DIM_TEX2D,
            4,
            4,
            1,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
        ),
        tex_spec(
            id_rw2da,
            D3D12_RESOURCE_DIM_TEX2D,
            4,
            4,
            3,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
        ),
        tex_spec(
            id_rw3d,
            D3D12_RESOURCE_DIM_TEX3D,
            4,
            4,
            4,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
        ),
        buf_spec(id_rwbuf, 8 * 16, false, false),
        buf_spec(id_rb_rw1d, p1 as u64, false, true),
        buf_spec(id_rb_rw2d, (p2 * 4) as u64, false, true),
        buf_spec(id_rb_rw2da, (p2 * 4) as u64, false, true),
        buf_spec(id_rb_rw3d, (p2 * 4) as u64, false, true),
        buf_spec(id_rb_rwbuf, 8 * 16, false, true),
    ];

    let mut upload_data: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut cmds: Vec<D3d12ExecCommand> = Vec::new();
    push_srv_uploads(
        &fx,
        100,
        [
            id_t1d, id_t1da, id_t2d, id_t2da, id_t3d, id_cube, id_cubearr, id_tbuf,
        ],
        &mut resources,
        &mut upload_data,
        &mut cmds,
    );

    // Seed UAVs with known values before compute read-modify-write.
    let rw1d_seed = [[0.5f32, 1.0, 1.5, 2.0]; 8];
    let rw2d_seed = [[3.0f32, 4.0, 5.0, 6.0]; 16];
    let rw2da_seed = [[7.0f32, 8.0, 9.0, 10.0]; 16];
    let rw3d_seed = [[11.0f32, 12.0, 13.0, 14.0]; 16];
    let rwbuf_seed = [[15.0f32, 16.0, 17.0, 18.0]; 8];

    let mut seed_tex =
        |tex_id: u64, uid: u64, slice: u32, w: u32, h: u32, d: u32, pitch: u32, data: Vec<u8>| {
            resources.push(buf_spec(uid, data.len() as u64, true, false));
            upload_data.push((uid, data));
            cmds.push(D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: tex_id,
                dst_mip: 0,
                dst_array_slice: slice,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: uid,
                src_offset: 0,
                row_pitch: pitch,
                width: w,
                height: h,
                depth: d,
            });
        };
    seed_tex(
        id_rw1d,
        200,
        0,
        8,
        1,
        1,
        p1,
        pack_f4_slice(&rw1d_seed, 8, 1, p1),
    );
    seed_tex(
        id_rw2d,
        201,
        0,
        4,
        4,
        1,
        p2,
        pack_f4_slice(&rw2d_seed, 4, 4, p2),
    );
    seed_tex(
        id_rw2da,
        202,
        2,
        4,
        4,
        1,
        p2,
        pack_f4_slice(&rw2da_seed, 4, 4, p2),
    );
    let mut rw3d_bytes = Vec::with_capacity((p2 * 4 * 4) as usize);
    for _z in 0..4 {
        rw3d_bytes.extend_from_slice(&pack_f4_slice(&rw3d_seed, 4, 4, p2));
    }
    seed_tex(id_rw3d, 203, 0, 4, 4, 4, p2, rw3d_bytes);

    let mut rwbuf_bytes = Vec::with_capacity(8 * 16);
    for v in &rwbuf_seed {
        for c in v {
            rwbuf_bytes.extend_from_slice(&c.to_le_bytes());
        }
    }
    resources.push(buf_spec(204, rwbuf_bytes.len() as u64, true, false));
    upload_data.push((204, rwbuf_bytes));
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: id_rwbuf,
        dst_offset: 0,
        src_id: 204,
        src_offset: 0,
        num_bytes: 8 * 16,
    });

    let b_t1d = find_binding(&cs_bindings, 1, 0);
    let b_t1da = find_binding(&cs_bindings, 1, 1);
    let b_t2d = find_binding(&cs_bindings, 1, 2);
    let b_t2da = find_binding(&cs_bindings, 1, 3);
    let b_t3d = find_binding(&cs_bindings, 1, 4);
    let b_cube = find_binding(&cs_bindings, 1, 5);
    let b_cubearr = find_binding(&cs_bindings, 1, 6);
    let b_tbuf = find_binding(&cs_bindings, 12, 7);
    let b_s0 = find_binding(&cs_bindings, 3, 0);
    let b_out = find_binding(&cs_bindings, 4, 0);
    let b_rw1d = find_binding(&cs_bindings, 10, 1);
    let b_rw2d = find_binding(&cs_bindings, 10, 2);
    let b_rw2da = find_binding(&cs_bindings, 10, 3);
    let b_rw3d = find_binding(&cs_bindings, 10, 4);
    let b_rwbuf = find_binding(&cs_bindings, 13, 5);

    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: 5091,
        bindings: vec![
            srv_slot(
                b_t1d,
                SHADER_STAGE_COMPUTE_BIT,
                id_t1d,
                D3D12_SRV_DIMENSION_TEXTURE1D,
                1,
            ),
            srv_slot(
                b_t1da,
                SHADER_STAGE_COMPUTE_BIT,
                id_t1da,
                D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
                3,
            ),
            srv_slot(
                b_t2d,
                SHADER_STAGE_COMPUTE_BIT,
                id_t2d,
                D3D12_SRV_DIMENSION_TEXTURE2D,
                1,
            ),
            srv_slot(
                b_t2da,
                SHADER_STAGE_COMPUTE_BIT,
                id_t2da,
                D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                3,
            ),
            srv_slot(
                b_t3d,
                SHADER_STAGE_COMPUTE_BIT,
                id_t3d,
                D3D12_SRV_DIMENSION_TEXTURE3D,
                1,
            ),
            srv_slot(
                b_cube,
                SHADER_STAGE_COMPUTE_BIT,
                id_cube,
                D3D12_SRV_DIMENSION_TEXTURECUBE,
                6,
            ),
            srv_slot(
                b_cubearr,
                SHADER_STAGE_COMPUTE_BIT,
                id_cubearr,
                D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
                12,
            ),
            texel_buf_slot(
                b_tbuf,
                12,
                SHADER_STAGE_COMPUTE_BIT,
                id_tbuf,
                (fx.tbuf_vals.len() * 16) as u64,
            ),
            D3d12ExecBoundSlot {
                spirv_binding: b_s0,
                kind: 3,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: point_clamp_sampler(),
            },
            D3d12ExecBoundSlot {
                spirv_binding: b_out,
                kind: 4,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: id_out,
                    offset: 0,
                    size: 16 * 16,
                },
            },
            uav_tex_slot(
                b_rw1d,
                SHADER_STAGE_COMPUTE_BIT,
                id_rw1d,
                D3D12_UAV_DIMENSION_TEXTURE1D,
                1,
            ),
            uav_tex_slot(
                b_rw2d,
                SHADER_STAGE_COMPUTE_BIT,
                id_rw2d,
                D3D12_UAV_DIMENSION_TEXTURE2D,
                1,
            ),
            uav_tex_slot(
                b_rw2da,
                SHADER_STAGE_COMPUTE_BIT,
                id_rw2da,
                D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                3,
            ),
            uav_tex_slot(
                b_rw3d,
                SHADER_STAGE_COMPUTE_BIT,
                id_rw3d,
                D3D12_UAV_DIMENSION_TEXTURE3D,
                1,
            ),
            texel_buf_slot(b_rwbuf, 13, SHADER_STAGE_COMPUTE_BIT, id_rwbuf, 8 * 16),
        ],
        x: 1,
        y: 1,
        z: 1,
    });

    cmds.extend([
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb_rw1d,
            dst_offset: 0,
            row_pitch: p1,
            width: 8,
            height: 1,
            src_tex_id: id_rw1d,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb_rw2d,
            dst_offset: 0,
            row_pitch: p2,
            width: 4,
            height: 4,
            src_tex_id: id_rw2d,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb_rw2da,
            dst_offset: 0,
            row_pitch: p2,
            width: 4,
            height: 4,
            src_tex_id: id_rw2da,
            src_mip: 0,
            src_array_slice: 2,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb_rw3d,
            dst_offset: 0,
            row_pitch: p2,
            width: 4,
            height: 4,
            src_tex_id: id_rw3d,
            src_mip: 0,
            src_array_slice: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: id_rb_rwbuf,
            dst_offset: 0,
            src_id: id_rwbuf,
            src_offset: 0,
            num_bytes: 8 * 16,
        },
    ]);

    let upload_refs: Vec<(u64, &[u8])> = upload_data
        .iter()
        .map(|(id, bytes)| (*id, bytes.as_slice()))
        .collect();

    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 5091,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    };

    let res = exec
        .execute_batch(
            &resources,
            &upload_refs,
            &[
                (id_out, 16 * 16),
                (id_rb_rw1d, p1 as usize),
                (id_rb_rw2d, (p2 * 4) as usize),
                (id_rb_rw2da, (p2 * 4) as usize),
                (id_rb_rw3d, (p2 * 4) as usize),
                (id_rb_rwbuf, 8 * 16),
            ],
            &[],
            &[cmp_pso],
            &cmds,
            None,
        )
        .expect("cs_6_6 execute_batch");

    let by_id = |id: u64| {
        res.readback_buffers
            .iter()
            .find(|(rid, _)| *rid == id)
            .expect("readback present")
            .1
            .as_slice()
    };

    let out = unpack_f4_slice(by_id(id_out), 16, 1, 16 * 16);
    let expected_srv = [
        ("t1d_sample", fx.t1d_vals[3]),
        ("t1d_load", fx.t1d_vals[6]),
        ("t1da_sample", fx.t1da_vals[2][5]),
        ("t1da_load", fx.t1da_vals[1][2]),
        ("t2d_sample", fx.t2d_vals[4 + 2]),
        ("t2d_load", fx.t2d_vals[3 * 4 + 1]),
        ("t2da_sample", fx.t2da_vals[2][2 * 4 + 3]),
        ("t2da_load", fx.t2da_vals[1][4]),
        ("t3d_sample", fx.t3d_vals[2][3 * 4 + 2]),
        ("t3d_load", fx.t3d_vals[3][2 * 4 + 1]),
        ("tcube_pos_y", fx.tcube_faces[2]),
        ("tcube_neg_z", fx.tcube_faces[5]),
        ("tcubearr_c0_pos_x", fx.tcubearr_faces[0]),
        ("tcubearr_c1_neg_z", fx.tcubearr_faces[11]),
        ("tbuf_2", fx.tbuf_vals[2]),
        ("tbuf_7", fx.tbuf_vals[7]),
    ];
    for (i, (label, exp)) in expected_srv.iter().enumerate() {
        assert_f4_close(label, out[i], *exp, 1e-4);
    }

    let got_rw1d = unpack_f4_slice(by_id(id_rb_rw1d), 8, 1, p1);
    assert_f4_close("rw1d[3]", got_rw1d[3], [1.5, 3.0, 4.5, 6.0], 1e-4);
    assert_f4_close("rw1d[0]_untouched", got_rw1d[0], rw1d_seed[0], 1e-4);

    let got_rw2d = unpack_f4_slice(by_id(id_rb_rw2d), 4, 4, p2);
    assert_f4_close("rw2d[2,1]", got_rw2d[4 + 2], [6.5, 8.25, 10.0, 13.0], 1e-4);
    assert_f4_close("rw2d[0,0]_untouched", got_rw2d[0], rw2d_seed[0], 1e-4);

    let got_rw2da = unpack_f4_slice(by_id(id_rb_rw2da), 4, 4, p2);
    assert_f4_close(
        "rw2da[1,3,2]",
        got_rw2da[3 * 4 + 1],
        [12.0, 14.0, 16.0, 18.0],
        1e-4,
    );
    assert_f4_close("rw2da[0,0,2]_untouched", got_rw2da[0], rw2da_seed[0], 1e-4);

    let got_rw3d = unpack_f4_slice(by_id(id_rb_rw3d), 4, 4, p2);
    assert_f4_close(
        "rw3d[3,2,1]",
        got_rw3d[2 * 4 + 3],
        [20.0, 22.0, 24.0, 26.0],
        1e-4,
    );
    assert_f4_close("rw3d[0,0,1]_untouched", got_rw3d[0], rw3d_seed[0], 1e-4);

    let got_rwbuf = unpack_f4_slice(by_id(id_rb_rwbuf), 8, 1, 8 * 16);
    assert_f4_close("rwbuf[5]", got_rwbuf[5], [28.0, 30.0, 32.0, 34.0], 1e-4);
    assert_f4_close("rwbuf[0]_untouched", got_rwbuf[0], rwbuf_seed[0], 1e-4);

    for r in &resources {
        exec.destroy_resource(r.id);
    }
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    assert!(exec.materialized_ids().0.is_empty());
    assert_eq!(exec.tracked_allocated_bytes(), 0);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry509_ps66_all_tex_dims_sample_and_load_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = open_executor("ps66_all_tex_dims") else {
        return;
    };

    const PS_SRC: &str = r#"
Texture1D<float4>        gT1D      : register(t0);
Texture1DArray<float4>   gT1DA     : register(t1);
Texture2D<float4>        gT2D      : register(t2);
Texture2DArray<float4>   gT2DA     : register(t3);
Texture3D<float4>        gT3D      : register(t4);
TextureCube<float4>      gTCube    : register(t5);
TextureCubeArray<float4> gTCubeArr : register(t6);
Buffer<float4>           gTBuf     : register(t7);
SamplerState             gSamp     : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 main(PsIn i) : SV_Target0 {
    uint px = (uint)i.pos.x;
    if (px == 0)  return gT1D.Sample(gSamp, 2.5 / 8.0);
    if (px == 1)  return gT1D.Load(int2(5, 0));
    if (px == 2)  return gT1DA.Sample(gSamp, float2(4.5 / 8.0, 1.0));
    if (px == 3)  return gT1DA.Load(int3(7, 2, 0));
    if (px == 4)  return gT2D.Sample(gSamp, float2(1.5 / 4.0, 2.5 / 4.0));
    if (px == 5)  return gT2D.Load(int3(3, 0, 0));
    if (px == 6)  return gT2DA.Sample(gSamp, float3(0.5 / 4.0, 3.5 / 4.0, 1.0));
    if (px == 7)  return gT2DA.Load(int4(2, 2, 2, 0));
    if (px == 8)  return gT3D.Sample(gSamp, float3(3.5 / 4.0, 1.5 / 4.0, 0.5 / 4.0));
    if (px == 9)  return gT3D.Load(int4(0, 3, 2, 0));
    if (px == 10) return gTCube.Sample(gSamp, float3(-1.0, 0.0, 0.0));
    if (px == 11) return gTCube.SampleLevel(gSamp, float3(0.0, 0.0, 1.0), 0.0);
    if (px == 12) return gTCubeArr.Sample(gSamp, float4(0.0, 1.0, 0.0, 0.0));
    if (px == 13) return gTCubeArr.SampleLevel(gSamp, float4(0.0, -1.0, 0.0, 1.0), 0.0);
    if (px == 14) return gTBuf.Load(1);
    return gTBuf.Load(6);
}
"#;

    let (vs_spv, vs_bindings) = compile_and_check_hlsl(FULLSCREEN_TRI_VS, "main", "vs_6_6", 0);
    let (ps_spv, ps_bindings) =
        compile_and_check_hlsl(PS_SRC, "main", "ps_6_6", PS_SPIRV_BINDING_OFFSET);
    let merged = merge_bindings(&[&vs_bindings, &ps_bindings]);

    let fx = build_fixtures();
    let id_t1d = 1001u64;
    let id_t1da = 1002u64;
    let id_t2d = 1003u64;
    let id_t2da = 1004u64;
    let id_t3d = 1005u64;
    let id_cube = 1006u64;
    let id_cubearr = 1007u64;
    let id_tbuf = 1008u64;
    let id_rt = 1020u64;
    let id_rb = 1021u64;
    let rt_pitch = align_up(16 * 16, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);

    let mut resources = vec![
        tex_spec(
            id_t1d,
            D3D12_RESOURCE_DIM_TEX1D,
            8,
            1,
            1,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
        ),
        tex_spec(
            id_t1da,
            D3D12_RESOURCE_DIM_TEX1D,
            8,
            1,
            3,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
        ),
        tex_spec(
            id_t2d,
            D3D12_RESOURCE_DIM_TEX2D,
            4,
            4,
            1,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
        ),
        tex_spec(
            id_t2da,
            D3D12_RESOURCE_DIM_TEX2D,
            4,
            4,
            3,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
        ),
        tex_spec(
            id_t3d,
            D3D12_RESOURCE_DIM_TEX3D,
            4,
            4,
            4,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
        ),
        tex_spec(
            id_cube,
            D3D12_RESOURCE_DIM_TEX2D,
            2,
            2,
            6,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
        ),
        tex_spec(
            id_cubearr,
            D3D12_RESOURCE_DIM_TEX2D,
            2,
            2,
            12,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
        ),
        buf_spec(id_tbuf, (fx.tbuf_vals.len() * 16) as u64, false, false),
        tex_spec(
            id_rt,
            D3D12_RESOURCE_DIM_TEX2D,
            16,
            1,
            1,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            true,
        ),
        buf_spec(id_rb, rt_pitch as u64, false, true),
    ];

    let mut upload_data: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut cmds: Vec<D3d12ExecCommand> = Vec::new();
    push_srv_uploads(
        &fx,
        1100,
        [
            id_t1d, id_t1da, id_t2d, id_t2da, id_t3d, id_cube, id_cubearr, id_tbuf,
        ],
        &mut resources,
        &mut upload_data,
        &mut cmds,
    );

    let b_t1d = find_binding(&ps_bindings, 1, 0);
    let b_t1da = find_binding(&ps_bindings, 1, 1);
    let b_t2d = find_binding(&ps_bindings, 1, 2);
    let b_t2da = find_binding(&ps_bindings, 1, 3);
    let b_t3d = find_binding(&ps_bindings, 1, 4);
    let b_cube = find_binding(&ps_bindings, 1, 5);
    let b_cubearr = find_binding(&ps_bindings, 1, 6);
    let b_tbuf = find_binding(&ps_bindings, 12, 7);
    let b_s0 = find_binding(&ps_bindings, 3, 0);

    cmds.extend([
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rt,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0; 4],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_rt, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 16.0, 1.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 16, 1]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 5092,
            bindings: vec![
                srv_slot(
                    b_t1d,
                    SHADER_STAGE_ALL_GFX,
                    id_t1d,
                    D3D12_SRV_DIMENSION_TEXTURE1D,
                    1,
                ),
                srv_slot(
                    b_t1da,
                    SHADER_STAGE_ALL_GFX,
                    id_t1da,
                    D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
                    3,
                ),
                srv_slot(
                    b_t2d,
                    SHADER_STAGE_ALL_GFX,
                    id_t2d,
                    D3D12_SRV_DIMENSION_TEXTURE2D,
                    1,
                ),
                srv_slot(
                    b_t2da,
                    SHADER_STAGE_ALL_GFX,
                    id_t2da,
                    D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                    3,
                ),
                srv_slot(
                    b_t3d,
                    SHADER_STAGE_ALL_GFX,
                    id_t3d,
                    D3D12_SRV_DIMENSION_TEXTURE3D,
                    1,
                ),
                srv_slot(
                    b_cube,
                    SHADER_STAGE_ALL_GFX,
                    id_cube,
                    D3D12_SRV_DIMENSION_TEXTURECUBE,
                    6,
                ),
                srv_slot(
                    b_cubearr,
                    SHADER_STAGE_ALL_GFX,
                    id_cubearr,
                    D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
                    12,
                ),
                texel_buf_slot(
                    b_tbuf,
                    12,
                    SHADER_STAGE_ALL_GFX,
                    id_tbuf,
                    (fx.tbuf_vals.len() * 16) as u64,
                ),
                D3d12ExecBoundSlot {
                    spirv_binding: b_s0,
                    kind: 3,
                    stages: SHADER_STAGE_ALL_GFX,
                    payload: point_clamp_sampler(),
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: 16,
            height: 1,
            src_tex_id: id_rt,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let gfx_pso = make_gfx_pso(5092, vs_spv, ps_spv, merged, DXGI_FORMAT_R32G32B32A32_FLOAT);

    let upload_refs: Vec<(u64, &[u8])> = upload_data
        .iter()
        .map(|(id, bytes)| (*id, bytes.as_slice()))
        .collect();

    let res = exec
        .execute_batch(
            &resources,
            &upload_refs,
            &[(id_rb, rt_pitch as usize)],
            &[gfx_pso],
            &[],
            &cmds,
            None,
        )
        .expect("ps_6_6 execute_batch");

    let pixels = unpack_f4_slice(&res.readback_buffers[0].1, 16, 1, rt_pitch);
    let expected = [
        ("ps_t1d_sample", fx.t1d_vals[2]),
        ("ps_t1d_load", fx.t1d_vals[5]),
        ("ps_t1da_sample", fx.t1da_vals[1][4]),
        ("ps_t1da_load", fx.t1da_vals[2][7]),
        ("ps_t2d_sample", fx.t2d_vals[2 * 4 + 1]),
        ("ps_t2d_load", fx.t2d_vals[3]),
        ("ps_t2da_sample", fx.t2da_vals[1][3 * 4]),
        ("ps_t2da_load", fx.t2da_vals[2][2 * 4 + 2]),
        ("ps_t3d_sample", fx.t3d_vals[0][4 + 3]),
        ("ps_t3d_load", fx.t3d_vals[2][3 * 4]),
        ("ps_tcube_neg_x", fx.tcube_faces[1]),
        ("ps_tcube_pos_z", fx.tcube_faces[4]),
        ("ps_tcubearr_c0_pos_y", fx.tcubearr_faces[2]),
        ("ps_tcubearr_c1_neg_y", fx.tcubearr_faces[9]),
        ("ps_tbuf_1", fx.tbuf_vals[1]),
        ("ps_tbuf_6", fx.tbuf_vals[6]),
    ];
    for (i, (label, exp)) in expected.iter().enumerate() {
        assert_f4_close(label, pixels[i], *exp, 1e-4);
    }

    for r in &resources {
        exec.destroy_resource(r.id);
    }
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    assert!(exec.materialized_ids().0.is_empty());
    assert_eq!(exec.tracked_allocated_bytes(), 0);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry509_upload_ring_32_wraps_stress_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = open_executor("upload_ring_32_wraps") else {
        return;
    };

    const PS_COLOR_SRC: &str = r#"
cbuffer WrapParams : register(b0) {
    float4 gColor;
};
struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 main(PsIn i) : SV_Target0 {
    return gColor;
}
"#;

    let (vs_spv, vs_bindings) = compile_and_check_hlsl(FULLSCREEN_TRI_VS, "main", "vs_6_6", 0);
    let (ps_spv, ps_bindings) =
        compile_and_check_hlsl(PS_COLOR_SRC, "main", "ps_6_6", PS_SPIRV_BINDING_OFFSET);
    let merged = merge_bindings(&[&vs_bindings, &ps_bindings]);
    let b_cb0 = find_binding(&ps_bindings, 0, 0);

    // 64 KiB persistent upload ring; first 1 KiB holds a long-lived sentinel region.
    const RING_ID: u64 = 2001;
    const RING_SIZE: u64 = 64 * 1024;
    const SENTINEL_OFF: u64 = 0;
    const SENTINEL_LEN: usize = 256;
    const WRAP_BASE: u64 = 1024;
    const WRAP_REGION: u64 = RING_SIZE - WRAP_BASE;

    const TEX_UPLOAD_ID: u64 = 2002;
    const TEX_W: u32 = 16;
    const TEX_H: u32 = 16;
    const TEX_PITCH: u32 = 256; // 16 * 4 = 64 -> aligned to 256

    const RT_ID: u64 = 2003;
    const RT_W: u32 = 4;
    const RT_H: u32 = 4;
    const RT_PITCH: u32 = 256;

    const RB_SENTINEL_ID: u64 = 2004;
    const RB_ADJ_ID: u64 = 2005;
    const RB_TEX_ID: u64 = 2006;
    const RB_RT_ID: u64 = 2007;

    let resources = [
        buf_spec(RING_ID, RING_SIZE, true, false),
        tex_spec(
            TEX_UPLOAD_ID,
            D3D12_RESOURCE_DIM_TEX2D,
            TEX_W,
            TEX_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
        ),
        tex_spec(
            RT_ID,
            D3D12_RESOURCE_DIM_TEX2D,
            RT_W,
            RT_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            true,
        ),
        buf_spec(RB_SENTINEL_ID, SENTINEL_LEN as u64, false, true),
        buf_spec(RB_ADJ_ID, 256, false, true),
        buf_spec(RB_TEX_ID, (TEX_PITCH * TEX_H) as u64, false, true),
        buf_spec(RB_RT_ID, (RT_PITCH * RT_H) as u64, false, true),
    ];

    let gfx_pso = make_gfx_pso(5093, vs_spv, ps_spv, merged, DXGI_FORMAT_R8G8B8A8_UNORM);

    let sentinel: Vec<u8> = (0..SENTINEL_LEN)
        .map(|i| (i.wrapping_mul(11) ^ 0x3C) as u8)
        .collect();

    // Seed sentinel bytes once at offset 0.
    exec.execute_batch_on_queue_slices(
        al_rhi::d3d12_vk_exec::D3d12ExecQueueKind::Direct,
        &resources,
        &[D3d12ExecUploadSlice::new(RING_ID, SENTINEL_OFF, &sentinel)],
        &[],
        &[gfx_pso],
        &[],
        &[],
        &[],
        &[],
        true,
        None,
    )
    .expect("seed sentinel");

    // 32 rapid wraps advancing cursor by 0x2400 bytes per wrap (> 64 KiB wrapped multiple times).
    let mut cursor = 0u64;
    for wrap in 0u32..32u32 {
        // Reserve 8 KiB slot aligned to 256 bytes inside [WRAP_BASE, RING_SIZE).
        const SLOT_STRIDE: u64 = 8 * 1024;
        if cursor + SLOT_STRIDE > WRAP_REGION {
            cursor = 0;
        }
        let slot_base = WRAP_BASE + cursor;
        cursor += SLOT_STRIDE - 2048; // Forces frequent ring wrap across 32 iterations.

        // Adjacent slices: [0..128) and [128..256), plus overlapping overwrite [96..160).
        let adj_lo = vec![(wrap.wrapping_mul(5) + 1) as u8; 128];
        let adj_hi = vec![(wrap.wrapping_mul(7) + 9) as u8; 128];
        let overlap = vec![(wrap.wrapping_mul(13) ^ 0x55) as u8; 64];
        let mut expected_adj = Vec::with_capacity(256);
        expected_adj.extend_from_slice(&adj_lo);
        expected_adj.extend_from_slice(&adj_hi);
        expected_adj[96..160].copy_from_slice(&overlap);

        // Buffer-to-texture payload at slot_base + 512.
        let tex_off = slot_base + 512;
        let tex_r = (wrap * 8) as u8;
        let tex_g = (255 - wrap * 7) as u8;
        let tex_b = ((wrap * 29) & 0xFF) as u8;
        let mut tex_bytes = vec![0u8; (TEX_PITCH * TEX_H) as usize];
        for y in 0..TEX_H {
            for x in 0..TEX_W {
                let b = (y * TEX_PITCH + x * 4) as usize;
                tex_bytes[b] = tex_r;
                tex_bytes[b + 1] = tex_g;
                tex_bytes[b + 2] = tex_b;
                tex_bytes[b + 3] = 255;
            }
        }

        // Indirect draw args (DrawIndirect: vertex_count=3, instance_count=1, first_vertex=0, first_instance=0).
        let ind_off = slot_base + 4864;
        let mut ind_bytes = [0u8; 16];
        ind_bytes[0..4].copy_from_slice(&3u32.to_le_bytes());
        ind_bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
        ind_bytes[8..12].copy_from_slice(&0u32.to_le_bytes());
        ind_bytes[12..16].copy_from_slice(&0u32.to_le_bytes());

        // Constant buffer color slice (256-byte aligned).
        let cb_off = slot_base + 5120;
        let cr_u8 = (16 + wrap * 7) as u8;
        let cg_u8 = (240 - wrap * 6) as u8;
        let cb_u8 = (40 + wrap * 5) as u8;
        let mut cb_bytes = [0u8; 256];
        let color_f32 = [
            f32::from(cr_u8) / 255.0,
            f32::from(cg_u8) / 255.0,
            f32::from(cb_u8) / 255.0,
            1.0f32,
        ];
        for (c, v) in color_f32.iter().enumerate() {
            cb_bytes[c * 4..(c + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }

        let slices = [
            D3d12ExecUploadSlice::new(RING_ID, slot_base, &adj_lo),
            D3d12ExecUploadSlice::new(RING_ID, slot_base + 128, &adj_hi),
            D3d12ExecUploadSlice::new(RING_ID, slot_base + 96, &overlap),
            D3d12ExecUploadSlice::new(RING_ID, tex_off, &tex_bytes),
            D3d12ExecUploadSlice::new(RING_ID, ind_off, &ind_bytes),
            D3d12ExecUploadSlice::new(RING_ID, cb_off, &cb_bytes),
        ];

        let mut cmds = vec![
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: RB_ADJ_ID,
                dst_offset: 0,
                src_id: RING_ID,
                src_offset: slot_base,
                num_bytes: 256,
            },
            D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: TEX_UPLOAD_ID,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: RING_ID,
                src_offset: tex_off,
                row_pitch: TEX_PITCH,
                width: TEX_W,
                height: TEX_H,
                depth: 1,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_TEX_ID,
                dst_offset: 0,
                row_pitch: TEX_PITCH,
                width: TEX_W,
                height: TEX_H,
                src_tex_id: TEX_UPLOAD_ID,
                src_mip: 0,
                src_array_slice: 0,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: RT_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0; 4],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
            D3d12ExecCommand::DrawIndirect {
                pso_id: 5093,
                bindings: vec![D3d12ExecBoundSlot {
                    spirv_binding: b_cb0,
                    kind: 0,
                    stages: SHADER_STAGE_ALL_GFX,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: RING_ID,
                        offset: cb_off,
                        size: 256,
                    },
                }],
                arg_buf_id: RING_ID,
                arg_offset: ind_off,
                count_buf_id: None,
                count_offset: 0,
                max_count: 1,
                stride: 16,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_RT_ID,
                dst_offset: 0,
                row_pitch: RT_PITCH,
                width: RT_W,
                height: RT_H,
                src_tex_id: RT_ID,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let check_sentinel = wrap % 4 == 3;
        let mut readbacks = vec![
            (RB_ADJ_ID, 256usize),
            (RB_TEX_ID, (TEX_PITCH * TEX_H) as usize),
            (RB_RT_ID, (RT_PITCH * RT_H) as usize),
        ];
        if check_sentinel {
            cmds.push(D3d12ExecCommand::CopyBufferRegion {
                dst_id: RB_SENTINEL_ID,
                dst_offset: 0,
                src_id: RING_ID,
                src_offset: SENTINEL_OFF,
                num_bytes: SENTINEL_LEN as u64,
            });
            readbacks.push((RB_SENTINEL_ID, SENTINEL_LEN));
        }

        let res = exec
            .execute_batch_on_queue_slices(
                al_rhi::d3d12_vk_exec::D3d12ExecQueueKind::Direct,
                &resources,
                &slices,
                &readbacks,
                &[],
                &[],
                &cmds,
                &[],
                &[],
                true,
                None,
            )
            .unwrap_or_else(|e| panic!("wrap {wrap} failed: {e:?}"));

        let by_id = |id: u64| {
            res.readback_buffers
                .iter()
                .find(|(rid, _)| *rid == id)
                .expect("readback present")
                .1
                .as_slice()
        };

        assert_eq!(
            by_id(RB_ADJ_ID),
            expected_adj.as_slice(),
            "wrap {wrap} adj+overlap mismatch"
        );
        let got_tex = by_id(RB_TEX_ID);
        for y in 0..TEX_H {
            for x in 0..TEX_W {
                let b = (y * TEX_PITCH + x * 4) as usize;
                assert_eq!(
                    &got_tex[b..b + 4],
                    &[tex_r, tex_g, tex_b, 255],
                    "wrap {wrap} tex upload mismatch at ({x},{y})"
                );
            }
        }
        let got_rt = by_id(RB_RT_ID);
        for y in 0..RT_H {
            for x in 0..RT_W {
                let b = (y * RT_PITCH + x * 4) as usize;
                let dr = (got_rt[b] as i32 - cr_u8 as i32).abs();
                let dg = (got_rt[b + 1] as i32 - cg_u8 as i32).abs();
                let db = (got_rt[b + 2] as i32 - cb_u8 as i32).abs();
                assert!(
                    dr <= 1 && dg <= 1 && db <= 1 && got_rt[b + 3] == 255,
                    "wrap {wrap} indirect draw mismatch at ({x},{y}): got={:?} expected=[{cr_u8},{cg_u8},{cb_u8},255]",
                    &got_rt[b..b + 4]
                );
            }
        }
        if check_sentinel {
            assert_eq!(
                by_id(RB_SENTINEL_ID),
                sentinel.as_slice(),
                "wrap {wrap} sentinel clobbered"
            );
        }
    }

    for r in &resources {
        exec.destroy_resource(r.id);
    }
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    assert!(exec.materialized_ids().0.is_empty());
    assert_eq!(exec.tracked_allocated_bytes(), 0);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
