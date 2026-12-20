//! Entry #405: Live RTX 4060 Ti + WSL Lavapipe GPU E2E verification for Entry #402
//! `al-shader` features:
//! 1. `Texture1DArray` (`Sample`, `SampleLevel`, `Load`, `GetDimensions`) and
//!    `TextureCubeArray.SampleCmpLevelZero` shadow comparison across cube faces
//!    and array layers.
//! 2. `RWTexture1D`, `RWTexture1DArray`, `RWTexture2DArray`, and `RWTexture3D`
//!    integer `InterlockedAdd` / `Min` / `Max` / `CompareExchange` atomics for
//!    both `R32_UINT` and `R32_SINT`.
//! 3. Mesh Shader (`ms_6_5`) `PerPrimitiveEXT` `SV_RenderTargetArrayIndex` and
//!    `SV_ViewportArrayIndex` rendering into a 4-slice 2D array in a single
//!    `DispatchMesh`.
//! 4. MSAA 4x pixel shader taking `uint covIn : SV_Coverage` and outputting
//!    `out uint covOut : SV_Coverage` combined with `clip()` inside nested
//!    `if`/`for` loops.
//!
//! Each test skips gracefully only when an adapter genuinely lacks Vulkan or an
//! optional hardware feature.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, CompiledHlslSpirv,
    DxbcBindingKind, DxbcSpirvBinding, HlslCompileOptions, ShaderStage,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_R32_SINT: u32 = 43;

const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CMP_LESS_EQUAL: u32 = 4;
const D3D12_CMP_GREATER: u32 = 5;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT: u32 = 0x80;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_SRV_DIMENSION_TEXTURE1DARRAY: u32 = 3;
const D3D12_SRV_DIMENSION_TEXTURE2DMS: u32 = 6;
const D3D12_SRV_DIMENSION_TEXTURECUBEARRAY: u32 = 10;

const D3D12_UAV_DIMENSION_TEXTURE1D: u32 = 2;
const D3D12_UAV_DIMENSION_TEXTURE1DARRAY: u32 = 3;
const D3D12_UAV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
const D3D12_UAV_DIMENSION_TEXTURE3D: u32 = 8;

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

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry405_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    info: VulkanAdapterInfo,
    supports_mesh: bool,
    supports_multi_viewport: bool,
    supports_output_layer: bool,
    supports_output_vp_idx: bool,
}

fn try_create_executor(label: &str) -> Option<TestEnv> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry405 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_mesh = vk_dev.supports_mesh_shader();
    let supports_multi_viewport = vk_dev.supports_multi_viewport();
    let supports_output_layer = vk_dev.supports_shader_output_layer();
    let supports_output_vp_idx = vk_dev.supports_shader_output_viewport_index();
    eprintln!(
        "[entry405] {label}: adapter=`{}` vendor=0x{:04x} mesh={} mv={} out_layer={} out_vp={}",
        info.device_name,
        info.vendor_id,
        supports_mesh,
        supports_multi_viewport,
        supports_output_layer,
        supports_output_vp_idx,
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some(TestEnv {
        exec,
        cache_dir,
        info,
        supports_mesh,
        supports_multi_viewport,
        supports_output_layer,
        supports_output_vp_idx,
    })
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

fn find_binding(bindings: &[DxbcSpirvBinding], kind: DxbcBindingKind, reg: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg)
        .map(|b| b.spirv_binding)
        .unwrap_or_else(|| panic!("missing binding kind={kind:?} reg={reg} in {bindings:?}"))
}

fn compile_hlsl(label: &str, src: &str, target: &str) -> (Vec<u32>, Vec<DxbcSpirvBinding>) {
    let CompiledHlslSpirv {
        spirv, bindings, ..
    } = compile_hlsl_to_spirv(
        src,
        &HlslCompileOptions {
            source_name: label,
            entry_point: "main",
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("{label} ({target}) compile failed: {e}"));
    validate_spirv(&spirv.words).unwrap_or_else(|e| panic!("{label} pre-opt invalid: {e}"));
    let (opt, _) = optimize_spirv_with_stats(spirv.words)
        .unwrap_or_else(|e| panic!("{label} spv_opt failed: {e}"));
    validate_spirv(&opt).unwrap_or_else(|e| panic!("{label} post-opt invalid: {e}"));
    (opt, bindings)
}

fn compile_hlsl_stage(
    label: &str,
    src: &str,
    entry: &str,
    target: &str,
    expected_stage: ShaderStage,
    binding_offset: u32,
) -> (Vec<u32>, Vec<D3d12ExecShaderBindingSpec>) {
    let compiled = compile_hlsl_to_spirv(
        src,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("{label} ({entry}, {target}) compile failed: {e}"));
    assert_eq!(compiled.stage, expected_stage, "{label}: unexpected stage");
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label} pre-opt invalid: {e}"));
    let (mut opt, _) = optimize_spirv_with_stats(compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label} spv_opt failed: {e}"));
    validate_spirv(&opt).unwrap_or_else(|e| panic!("{label} post-opt invalid: {e}"));
    if binding_offset != 0 {
        shift_spirv_bindings(&mut opt, binding_offset);
    }
    let exec_binds = to_exec_bindings(&compiled.bindings, binding_offset);
    (opt, exec_binds)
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

#[allow(clippy::too_many_arguments)]
fn tex_spec(
    id: u64,
    dimension: u32,
    width: u32,
    height: u32,
    depth_or_array_size: u32,
    mip_levels: u32,
    sample_count: u32,
    dxgi_format: u32,
    is_depth: bool,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension,
            width,
            height,
            depth_or_array_size,
            mip_levels,
            sample_count,
            dxgi_format,
            is_depth,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn base_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    sample_count: u32,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv,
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
        sample_count,
        depth_clamp_enable: false,
        alpha_to_coverage_enable: false,
        blend_enable: [false; 8],
        src_blend: [1; 8],
        dst_blend: [1; 8],
        blend_op: [1; 8],
        src_blend_alpha: [1; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [1; 8],
        write_mask: [0xF; 8],
        num_rts: 1,
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    }
}

fn make_mesh_pso_spec(
    id: u64,
    ms_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut spec = base_gfx_pso(id, Vec::new(), Some(ps_spirv), bindings, 1, rtv_format);
    spec.ms_spirv = Some(ms_spirv);
    spec
}

fn point_clamp_sampler() -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
        filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        address_u: 3,
        address_v: 3,
        address_w: 3,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: 1,
        border_color: 0,
        custom_border_rgba: None,
        min_lod: 0.0,
        max_lod: 16.0,
    }
}

fn cmp_point_clamp_sampler(comparison_func: u32) -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
        filter: D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT,
        address_u: 3,
        address_v: 3,
        address_w: 3,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func,
        border_color: 0,
        custom_border_rgba: None,
        min_lod: 0.0,
        max_lod: 16.0,
    }
}

fn aligned_pitch(row_bytes: u32) -> u32 {
    row_bytes.div_ceil(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT) * D3D12_TEXTURE_DATA_PITCH_ALIGNMENT
}

fn read_rgba8_pixel(bytes: &[u8], pitch: u32, x: u32, y: u32) -> [u8; 4] {
    let off = (y * pitch + x * 4) as usize;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn find_rb(buffers: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    buffers
        .iter()
        .find(|(bid, _)| *bid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn assert_rgba_near(label: &str, got: [u8; 4], exp: [u8; 4], tol: u8) {
    for c in 0..4 {
        let diff = got[c].abs_diff(exp[c]);
        assert!(
            diff <= tol,
            "{label}: channel {c} mismatch got={got:?} exp={exp:?} (diff={diff} > tol={tol})"
        );
    }
}

fn pack_f32_slice(val: f32, width: u32, height: u32, pitch: u32) -> Vec<u8> {
    let mut out = vec![0u8; (pitch * height) as usize];
    let vb = val.to_le_bytes();
    for y in 0..height {
        for x in 0..width {
            let off = (y * pitch + x * 4) as usize;
            out[off..off + 4].copy_from_slice(&vb);
        }
    }
    out
}

fn read_u32_le(bytes: &[u8], byte_off: usize) -> u32 {
    u32::from_le_bytes(bytes[byte_off..byte_off + 4].try_into().unwrap())
}

fn read_i32_le(bytes: &[u8], byte_off: usize) -> i32 {
    i32::from_le_bytes(bytes[byte_off..byte_off + 4].try_into().unwrap())
}

// ============================================================================
// 1. Texture1DArray (Sample, SampleLevel, Load, GetDimensions) +
//    TextureCubeArray.SampleCmpLevelZero
// ============================================================================

#[test]
fn entry405_tex1darr_and_cubearr_sample_cmp_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("tex1darr_cubearr_cmp") else {
        return;
    };

    let t1d_arr_ps = r#"
Texture1DArray<float4> tex1a : register(t0);
SamplerState samp0 : register(s0);
struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 main(PsIn input) : SV_Target {
    int ix = int(floor(input.pos.x));
    int iy = int(floor(input.pos.y));
    int slice = ix / 16;
    int col = ix - slice * 16;
    int mode = iy / 4;
    float u = (float(col) + 0.5) / 16.0;
    float fs = float(slice);
    if (mode == 0) {
        return tex1a.SampleLevel(samp0, float2(u, fs), 0.0);
    } else if (mode == 1) {
        return tex1a.Sample(samp0, float2(u, fs));
    } else if (mode == 2) {
        return tex1a.Load(int3(col, slice, 0));
    } else {
        uint w = 0;
        uint elems = 0;
        tex1a.GetDimensions(w, elems);
        uint mw = 0;
        uint melems = 0;
        uint levels = 0;
        tex1a.GetDimensions(0, mw, melems, levels);
        return float4(float(w) / 16.0, float(elems) / 4.0, float(mw == w && melems == elems && levels == 1), 1.0);
    }
}
"#;

    let cube_arr_ps = r#"
TextureCubeArray<float> shadowCubeArr : register(t0);
SamplerComparisonState cmpLe : register(s0);
SamplerComparisonState cmpGt : register(s1);
struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 main(PsIn input) : SV_Target {
    int ix = int(floor(input.pos.x));
    int iy = int(floor(input.pos.y));
    int cube = ix / 6;
    int face = ix - cube * 6;
    float3 dir = float3(1.0, 0.0, 0.0);
    if (face == 0) dir = float3( 1.0,  0.0,  0.0);
    else if (face == 1) dir = float3(-1.0,  0.0,  0.0);
    else if (face == 2) dir = float3( 0.0,  1.0,  0.0);
    else if (face == 3) dir = float3( 0.0, -1.0,  0.0);
    else if (face == 4) dir = float3( 0.0,  0.0,  1.0);
    else dir = float3( 0.0,  0.0, -1.0);
    float d = float(ix + 1) / 16.0;
    float refBelow = d - 0.03;
    float refAbove = d + 0.03;
    float v = 0.0;
    float4 coord = float4(dir, float(cube));
    if (iy == 0) {
        v = shadowCubeArr.SampleCmpLevelZero(cmpLe, coord, refBelow);
    } else if (iy == 1) {
        v = shadowCubeArr.SampleCmpLevelZero(cmpLe, coord, refAbove);
    } else if (iy == 2) {
        v = shadowCubeArr.SampleCmpLevelZero(cmpGt, coord, refBelow);
    } else {
        v = shadowCubeArr.SampleCmpLevelZero(cmpGt, coord, refAbove);
    }
    return float4(v, v, v, 1.0);
}
"#;

    let (vs_spv, _) = compile_hlsl("entry405_fs_vs.hlsl", FULLSCREEN_TRI_VS, "vs_5_0");
    let (t1a_ps_spv, t1a_binds) = compile_hlsl("entry405_t1a_ps.hlsl", t1d_arr_ps, "ps_5_0");
    let (ca_ps_spv, ca_binds) = compile_hlsl("entry405_ca_ps.hlsl", cube_arr_ps, "ps_5_0");

    let t1a_t0 = find_binding(&t1a_binds, DxbcBindingKind::TextureSrv, 0);
    let t1a_s0 = find_binding(&t1a_binds, DxbcBindingKind::Sampler, 0);
    let ca_t0 = find_binding(&ca_binds, DxbcBindingKind::TextureSrv, 0);
    let ca_s0 = find_binding(&ca_binds, DxbcBindingKind::Sampler, 0);
    let ca_s1 = find_binding(&ca_binds, DxbcBindingKind::Sampler, 1);

    const T1A_W: u32 = 16;
    const T1A_LAYERS: u32 = 4;
    let t1a_pitch = aligned_pitch(T1A_W * 4);
    let mut t1a_uploads = Vec::with_capacity(T1A_LAYERS as usize);
    let mut t1a_expected = [[0u8; 4]; (T1A_W * T1A_LAYERS) as usize];
    for s in 0..T1A_LAYERS {
        let mut row = vec![0u8; t1a_pitch as usize];
        for x in 0..T1A_W {
            let p = [
                (x * 13 + s * 40 + 7) as u8,
                235u32.saturating_sub(x * 10 + s * 16) as u8,
                (x * 9 + s * 55 + 15) as u8,
                255,
            ];
            t1a_expected[(s * T1A_W + x) as usize] = p;
            let off = (x * 4) as usize;
            row[off..off + 4].copy_from_slice(&p);
        }
        t1a_uploads.push(row);
    }

    const RT1_W: u32 = 64;
    const RT1_H: u32 = 16;
    let rt1_pitch = aligned_pitch(RT1_W * 4);

    const CUBE_SZ: u32 = 8;
    const CUBE_LAYERS: u32 = 12; // 2 cubes x 6 faces
    let cube_pitch = aligned_pitch(CUBE_SZ * 4);
    let cube_slice_bytes = u64::from(cube_pitch * CUBE_SZ);
    let mut cube_uploads = Vec::with_capacity(CUBE_LAYERS as usize);
    for layer in 0..CUBE_LAYERS {
        let d = (layer + 1) as f32 / 16.0;
        cube_uploads.push(pack_f32_slice(d, CUBE_SZ, CUBE_SZ, cube_pitch));
    }

    const RTC_W: u32 = 12;
    const RTC_H: u32 = 4;
    let rtc_pitch = aligned_pitch(RTC_W * 4);

    let id_t1a = 405_1001;
    let id_rt1 = 405_1002;
    let id_rb1 = 405_1003;
    let id_cube = 405_1004;
    let id_rtc = 405_1005;
    let id_rbc = 405_1006;
    let id_up_t1a_base = 405_1100;
    let id_up_cube_base = 405_1200;

    let mut resources = vec![
        tex_spec(
            id_t1a,
            2,
            T1A_W,
            1,
            T1A_LAYERS,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        tex_spec(
            id_rt1,
            3,
            RT1_W,
            RT1_H,
            1,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        buf_spec(id_rb1, u64::from(rt1_pitch * RT1_H), false, true),
        tex_spec(
            id_cube,
            3,
            CUBE_SZ,
            CUBE_SZ,
            CUBE_LAYERS,
            1,
            1,
            DXGI_FORMAT_D32_FLOAT,
            true,
            false,
        ),
        tex_spec(
            id_rtc,
            3,
            RTC_W,
            RTC_H,
            1,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        buf_spec(id_rbc, u64::from(rtc_pitch * RTC_H), false, true),
    ];

    let mut uploads: Vec<(u64, &[u8])> = Vec::new();
    let mut cmds = Vec::new();
    for (s, data) in t1a_uploads.iter().enumerate() {
        let up_id = id_up_t1a_base + s as u64;
        resources.push(buf_spec(up_id, data.len() as u64, true, false));
        uploads.push((up_id, data.as_slice()));
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            src_buf_id: up_id,
            src_offset: 0,
            row_pitch: t1a_pitch,
            dst_tex_id: id_t1a,
            dst_mip: 0,
            dst_array_slice: s as u32,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            width: T1A_W,
            height: 1,
            depth: 1,
        });
    }
    for (layer, data) in cube_uploads.iter().enumerate() {
        let up_id = id_up_cube_base + layer as u64;
        resources.push(buf_spec(up_id, cube_slice_bytes, true, false));
        uploads.push((up_id, data.as_slice()));
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            src_buf_id: up_id,
            src_offset: 0,
            row_pitch: cube_pitch,
            dst_tex_id: id_cube,
            dst_mip: 0,
            dst_array_slice: layer as u32,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            width: CUBE_SZ,
            height: CUBE_SZ,
            depth: 1,
        });
    }

    cmds.extend([
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rt1,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_rt1, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT1_W as f32, RT1_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT1_W as i32, RT1_H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 101,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: t1a_t0,
                    kind: 1,
                    stages: SHADER_STAGE_ALL_GFX,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: id_t1a,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: T1A_LAYERS,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: t1a_s0,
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
            dst_buf_id: id_rb1,
            dst_offset: 0,
            row_pitch: rt1_pitch,
            width: RT1_W,
            height: RT1_H,
            src_tex_id: id_rt1,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rtc,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_rtc, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RTC_W as f32, RTC_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RTC_W as i32, RTC_H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 102,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: ca_t0,
                    kind: 1,
                    stages: SHADER_STAGE_ALL_GFX,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: id_cube,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_D32_FLOAT,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: CUBE_LAYERS,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: ca_s0,
                    kind: 3,
                    stages: SHADER_STAGE_ALL_GFX,
                    payload: cmp_point_clamp_sampler(D3D12_CMP_LESS_EQUAL),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: ca_s1,
                    kind: 3,
                    stages: SHADER_STAGE_ALL_GFX,
                    payload: cmp_point_clamp_sampler(D3D12_CMP_GREATER),
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rbc,
            dst_offset: 0,
            row_pitch: rtc_pitch,
            width: RTC_W,
            height: RTC_H,
            src_tex_id: id_rtc,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let gfx_psos = [
        base_gfx_pso(
            101,
            vs_spv.clone(),
            Some(t1a_ps_spv),
            to_exec_bindings(&t1a_binds, 0),
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        base_gfx_pso(
            102,
            vs_spv,
            Some(ca_ps_spv),
            to_exec_bindings(&ca_binds, 0),
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
    ];

    let readbacks = [
        (id_rb1, (rt1_pitch * RT1_H) as usize),
        (id_rbc, (rtc_pitch * RTC_H) as usize),
    ];

    let out = env
        .exec
        .execute_batch(
            &resources,
            &uploads,
            &readbacks,
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch tex1darr_cubearr_cmp");

    let rb1 = find_rb(&out.readback_buffers, id_rb1);
    for s in 0..T1A_LAYERS {
        for x in 0..T1A_W {
            let exp = t1a_expected[(s * T1A_W + x) as usize];
            let gx = s * T1A_W + x;
            for mode in 0..3u32 {
                let y = mode * 4 + 1;
                let got = read_rgba8_pixel(rb1, rt1_pitch, gx, y);
                assert_rgba_near(
                    &format!("tex1darr mode={mode} slice={s} x={x}"),
                    got,
                    exp,
                    1,
                );
            }
            let gd = read_rgba8_pixel(rb1, rt1_pitch, gx, 13);
            assert_rgba_near(
                &format!("tex1darr GetDimensions slice={s} x={x}"),
                gd,
                [255, 255, 255, 255],
                1,
            );
        }
    }

    let rbc = find_rb(&out.readback_buffers, id_rbc);
    for ix in 0..RTC_W {
        let cube = ix / 6;
        let face = ix % 6;
        let rows: [(u32, u8, &str); 4] = [
            (0, 255, "LE_below"),
            (1, 0, "LE_above"),
            (2, 0, "GT_below"),
            (3, 255, "GT_above"),
        ];
        for (y, exp_v, tag) in rows {
            let got = read_rgba8_pixel(rbc, rtc_pitch, ix, y);
            assert_rgba_near(
                &format!("cubearr cmp {tag} cube={cube} face={face}"),
                got,
                [exp_v, exp_v, exp_v, 255],
                0,
            );
        }
    }

    eprintln!(
        "[entry405 PASS] tex1darr_cubearr_cmp on `{}` (4x16x4 modes + 12 faces x 4 cmp checks exact)",
        env.info.device_name
    );
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// 2. RWTexture1D, RWTexture1DArray, RWTexture2DArray, RWTexture3D
//    integer InterlockedAdd/Min/Max/CompareExchange (R32_UINT & R32_SINT)
// ============================================================================

fn build_rwtex_atomic_case(
    label: &str,
    uav_decl: &str,
    coord_expr_init: &str,
    coord_expr_op: &str,
    is_sint: bool,
) -> (
    Vec<u32>,
    Vec<D3d12ExecShaderBindingSpec>,
    Vec<u32>,
    Vec<D3d12ExecShaderBindingSpec>,
) {
    let elem = if is_sint { "int" } else { "uint" };
    let add_sentinel = if is_sint { "0" } else { "0u" };
    let min_sentinel = if is_sint { "2147483647" } else { "0xFFFFFFFFu" };
    let max_sentinel = if is_sint { "-1000" } else { "0u" };
    let cx_sentinel = if is_sint { "-777" } else { "777u" };
    let add_val = if is_sint {
        "-3 * int(tid + 1)"
    } else {
        "tid + 1"
    };
    let mm_val = if is_sint {
        "int(tid) - 25"
    } else {
        "100u + ((tid * 7u) % 32u)"
    };
    let cx_val = if is_sint {
        "int(tid + 50)"
    } else {
        "tid + 50u"
    };

    let init_cs = format!(
        r#"
{uav_decl} : register(u0);
[numthreads(8, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {{
    uint slot = dtid.x;
    if (slot == 0u)      u_tex[{coord_expr_init}] = {add_sentinel};
    else if (slot == 1u) u_tex[{coord_expr_init}] = {min_sentinel};
    else if (slot == 2u) u_tex[{coord_expr_init}] = {max_sentinel};
    else if (slot == 3u) u_tex[{coord_expr_init}] = {cx_sentinel};
}}
"#
    );

    let atomic_cs = format!(
        r#"
{uav_decl} : register(u0);
RWStructuredBuffer<uint> u_wins : register(u1);
[numthreads(8, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {{
    uint tid = dtid.x;
    uint slice = dtid.y;
    {elem} orig = 0;
    uint slot = 0u;
    InterlockedAdd(u_tex[{coord_expr_op}], {add_val}, orig);
    slot = 1u;
    InterlockedMin(u_tex[{coord_expr_op}], {mm_val}, orig);
    slot = 2u;
    InterlockedMax(u_tex[{coord_expr_op}], {mm_val}, orig);
    slot = 3u;
    InterlockedCompareExchange(u_tex[{coord_expr_op}], {cx_sentinel}, {cx_val}, orig);
    if (orig == {cx_sentinel}) {{
        uint prev = 0u;
        InterlockedAdd(u_wins[slice], 1u, prev);
    }}
}}
"#
    );

    let (init_spv, init_binds) = compile_hlsl(&format!("{label}_init.hlsl"), &init_cs, "cs_5_0");
    let (atom_spv, atom_binds) = compile_hlsl(&format!("{label}_atom.hlsl"), &atomic_cs, "cs_5_0");
    (
        init_spv,
        to_exec_bindings(&init_binds, 0),
        atom_spv,
        to_exec_bindings(&atom_binds, 0),
    )
}

#[test]
fn entry405_rwtex_1d_1darr_2darr_3d_int_atomics_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("rwtex_atomics") else {
        return;
    };

    const SLICES: u32 = 4;
    const W: u32 = 4;
    const H: u32 = 2; // used for 2DArray / 3D (row 0 holds slots 0..4)
    let pitch = aligned_pitch(W * 4);
    let slice_bytes = u64::from(pitch * H);
    let win_bytes = u64::from(SLICES * 4);

    struct RwAtomicCase {
        label: &'static str,
        dim: u32,
        h: u32,
        uav_dim: u32,
        dxgi_fmt: u32,
        depth_or_layers: u32,
        c_init: &'static str,
        c_op: &'static str,
        is_sint: bool,
    }
    let cases: [RwAtomicCase; 8] = [
        RwAtomicCase {
            label: "rw1d_u32",
            dim: 2,
            h: 1,
            uav_dim: D3D12_UAV_DIMENSION_TEXTURE1D,
            dxgi_fmt: DXGI_FORMAT_R32_UINT,
            depth_or_layers: 1,
            c_init: "slot",
            c_op: "slot",
            is_sint: false,
        },
        RwAtomicCase {
            label: "rw1d_i32",
            dim: 2,
            h: 1,
            uav_dim: D3D12_UAV_DIMENSION_TEXTURE1D,
            dxgi_fmt: DXGI_FORMAT_R32_SINT,
            depth_or_layers: 1,
            c_init: "slot",
            c_op: "slot",
            is_sint: true,
        },
        RwAtomicCase {
            label: "rw1da_u32",
            dim: 2,
            h: 1,
            uav_dim: D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
            dxgi_fmt: DXGI_FORMAT_R32_UINT,
            depth_or_layers: SLICES,
            c_init: "uint2(slot, dtid.y)",
            c_op: "uint2(slot, slice)",
            is_sint: false,
        },
        RwAtomicCase {
            label: "rw1da_i32",
            dim: 2,
            h: 1,
            uav_dim: D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
            dxgi_fmt: DXGI_FORMAT_R32_SINT,
            depth_or_layers: SLICES,
            c_init: "uint2(slot, dtid.y)",
            c_op: "uint2(slot, slice)",
            is_sint: true,
        },
        RwAtomicCase {
            label: "rw2da_u32",
            dim: 3,
            h: H,
            uav_dim: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
            dxgi_fmt: DXGI_FORMAT_R32_UINT,
            depth_or_layers: SLICES,
            c_init: "uint3(slot, 0u, dtid.y)",
            c_op: "uint3(slot, 0u, slice)",
            is_sint: false,
        },
        RwAtomicCase {
            label: "rw2da_i32",
            dim: 3,
            h: H,
            uav_dim: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
            dxgi_fmt: DXGI_FORMAT_R32_SINT,
            depth_or_layers: SLICES,
            c_init: "uint3(slot, 0u, dtid.y)",
            c_op: "uint3(slot, 0u, slice)",
            is_sint: true,
        },
        RwAtomicCase {
            label: "rw3d_u32",
            dim: 4,
            h: H,
            uav_dim: D3D12_UAV_DIMENSION_TEXTURE3D,
            dxgi_fmt: DXGI_FORMAT_R32_UINT,
            depth_or_layers: SLICES,
            c_init: "uint3(slot, 0u, dtid.y)",
            c_op: "uint3(slot, 0u, slice)",
            is_sint: false,
        },
        RwAtomicCase {
            label: "rw3d_i32",
            dim: 4,
            h: H,
            uav_dim: D3D12_UAV_DIMENSION_TEXTURE3D,
            dxgi_fmt: DXGI_FORMAT_R32_SINT,
            depth_or_layers: SLICES,
            c_init: "uint3(slot, 0u, dtid.y)",
            c_op: "uint3(slot, 0u, slice)",
            is_sint: true,
        },
    ];

    let mut resources = Vec::new();
    let mut cmp_psos = Vec::new();
    let mut cmds = Vec::new();
    let mut readbacks = Vec::new();
    let mut uploads: Vec<(u64, Vec<u8>)> = Vec::new();
    let zero_wins = vec![0u8; win_bytes as usize];

    for (idx, c) in cases.iter().enumerate() {
        let label = c.label;
        let dim = c.dim;
        let h = c.h;
        let uav_dim = c.uav_dim;
        let dxgi_fmt = c.dxgi_fmt;
        let depth_or_layers = c.depth_or_layers;
        let c_init = c.c_init;
        let c_op = c.c_op;
        let is_sint = c.is_sint;
        let uav_decl = match (uav_dim, is_sint) {
            (D3D12_UAV_DIMENSION_TEXTURE1D, false) => "RWTexture1D<uint> u_tex",
            (D3D12_UAV_DIMENSION_TEXTURE1D, true) => "RWTexture1D<int> u_tex",
            (D3D12_UAV_DIMENSION_TEXTURE1DARRAY, false) => "RWTexture1DArray<uint> u_tex",
            (D3D12_UAV_DIMENSION_TEXTURE1DARRAY, true) => "RWTexture1DArray<int> u_tex",
            (D3D12_UAV_DIMENSION_TEXTURE2DARRAY, false) => "RWTexture2DArray<uint> u_tex",
            (D3D12_UAV_DIMENSION_TEXTURE2DARRAY, true) => "RWTexture2DArray<int> u_tex",
            (D3D12_UAV_DIMENSION_TEXTURE3D, false) => "RWTexture3D<uint> u_tex",
            (D3D12_UAV_DIMENSION_TEXTURE3D, true) => "RWTexture3D<int> u_tex",
            _ => unreachable!(),
        };
        let (init_spv, init_binds, atom_spv, atom_binds) =
            build_rwtex_atomic_case(label, uav_decl, c_init, c_op, is_sint);

        let base = 405_2000 + (idx as u64) * 100;
        let id_tex = base + 1;
        let id_wins_up = base + 2;
        let id_wins = base + 3;
        let id_wins_rb = base + 4;
        let id_tex_rb = base + 5;
        let init_pso_id = base + 10;
        let atom_pso_id = base + 11;

        let uav_b0 = init_binds
            .iter()
            .find(|b| b.kind == 10 && b.register == 0)
            .unwrap()
            .spirv_binding;
        let atom_uav_b0 = atom_binds
            .iter()
            .find(|b| b.kind == 10 && b.register == 0)
            .unwrap()
            .spirv_binding;
        let atom_buf_b1 = atom_binds
            .iter()
            .find(|b| b.kind == 4 && b.register == 1)
            .unwrap()
            .spirv_binding;

        resources.push(tex_spec(
            id_tex,
            dim,
            W,
            h,
            depth_or_layers,
            1,
            1,
            dxgi_fmt,
            false,
            false,
        ));
        resources.push(buf_spec(id_wins_up, win_bytes, true, false));
        resources.push(buf_spec(id_wins, win_bytes, false, false));
        resources.push(buf_spec(id_wins_rb, win_bytes, false, true));
        resources.push(buf_spec(
            id_tex_rb,
            slice_bytes * u64::from(depth_or_layers),
            false,
            true,
        ));
        uploads.push((id_wins_up, zero_wins.clone()));

        cmp_psos.push(D3d12ExecComputePsoSpec {
            id: init_pso_id,
            cs_spirv: init_spv,
            bindings: init_binds,
        });
        cmp_psos.push(D3d12ExecComputePsoSpec {
            id: atom_pso_id,
            cs_spirv: atom_spv,
            bindings: atom_binds,
        });

        cmds.push(D3d12ExecCommand::CopyBufferRegion {
            dst_id: id_wins,
            dst_offset: 0,
            src_id: id_wins_up,
            src_offset: 0,
            num_bytes: win_bytes,
        });
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: init_pso_id,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: uav_b0,
                kind: 10,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: id_tex,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: depth_or_layers,
                    view_dimension: uav_dim,
                },
            }],
            x: 1,
            y: depth_or_layers,
            z: 1,
        });
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: atom_pso_id,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: atom_uav_b0,
                    kind: 10,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: id_tex,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: depth_or_layers,
                        view_dimension: uav_dim,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: atom_buf_b1,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: id_wins,
                        offset: 0,
                        size: win_bytes,
                    },
                },
            ],
            // 4 groups x 8 threads = 32 threads per slice!
            x: 4,
            y: depth_or_layers,
            z: 1,
        });
        for s in 0..depth_or_layers {
            cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: id_tex_rb,
                dst_offset: u64::from(s) * slice_bytes,
                row_pitch: pitch,
                width: W,
                height: 1,
                src_tex_id: id_tex,
                src_mip: 0,
                src_array_slice: s,
            });
        }
        cmds.push(D3d12ExecCommand::CopyBufferRegion {
            dst_id: id_wins_rb,
            dst_offset: 0,
            src_id: id_wins,
            src_offset: 0,
            num_bytes: win_bytes,
        });
        readbacks.push((
            id_tex_rb,
            (slice_bytes * u64::from(depth_or_layers)) as usize,
        ));
        readbacks.push((id_wins_rb, win_bytes as usize));
    }

    let upload_refs: Vec<(u64, &[u8])> =
        uploads.iter().map(|(id, d)| (*id, d.as_slice())).collect();
    let out = env
        .exec
        .execute_batch(
            &resources,
            &upload_refs,
            &readbacks,
            &[],
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("execute_batch rwtex_atomics");

    // 32 threads: tid in 0..32 -> sum(tid + 1) = 528.
    for (idx, c) in cases.iter().enumerate() {
        let label = c.label;
        let depth_or_layers = c.depth_or_layers;
        let is_sint = c.is_sint;
        let base = 405_2000 + (idx as u64) * 100;
        let tex_rb = find_rb(&out.readback_buffers, base + 5);
        let wins_rb = find_rb(&out.readback_buffers, base + 4);
        for s in 0..depth_or_layers {
            let off = (u64::from(s) * slice_bytes) as usize;
            let wins = read_u32_le(wins_rb, (s * 4) as usize);
            assert_eq!(
                wins, 1,
                "{label} slice={s}: CompareExchange must have exactly 1 winner, got {wins}"
            );
            if is_sint {
                let add_v = read_i32_le(tex_rb, off);
                let min_v = read_i32_le(tex_rb, off + 4);
                let max_v = read_i32_le(tex_rb, off + 8);
                let cx_v = read_i32_le(tex_rb, off + 12);
                assert_eq!(add_v, -1584, "{label} slice={s}: InterlockedAdd mismatch");
                assert_eq!(min_v, -25, "{label} slice={s}: InterlockedMin mismatch");
                assert_eq!(max_v, 6, "{label} slice={s}: InterlockedMax mismatch");
                assert!(
                    (50..82).contains(&cx_v),
                    "{label} slice={s}: InterlockedCompareExchange winner value out of range: {cx_v}"
                );
            } else {
                let add_v = read_u32_le(tex_rb, off);
                let min_v = read_u32_le(tex_rb, off + 4);
                let max_v = read_u32_le(tex_rb, off + 8);
                let cx_v = read_u32_le(tex_rb, off + 12);
                assert_eq!(add_v, 528, "{label} slice={s}: InterlockedAdd mismatch");
                assert_eq!(min_v, 100, "{label} slice={s}: InterlockedMin mismatch");
                assert_eq!(max_v, 131, "{label} slice={s}: InterlockedMax mismatch");
                assert!(
                    (50..82).contains(&cx_v),
                    "{label} slice={s}: InterlockedCompareExchange winner value out of range: {cx_v}"
                );
            }
        }
    }

    eprintln!(
        "[entry405 PASS] rwtex_atomics on `{}` (RWTexture1D/1DArray/2DArray/3D x R32_UINT/R32_SINT exact)",
        env.info.device_name
    );
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// 3. Mesh Shader (ms_6_5) PerPrimitiveEXT SV_RenderTargetArrayIndex +
//    SV_ViewportArrayIndex rendering into a 4-slice 2D array in 1 DispatchMesh
// ============================================================================

#[test]
fn entry405_mesh_per_primitive_layer_and_viewport_single_dispatch_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("mesh_layer_vp") else {
        return;
    };
    if !env.supports_mesh {
        eprintln!(
            "[entry405 skip] mesh_layer_vp: `{}` lacks VK_EXT_mesh_shader",
            env.info.device_name
        );
        let _ = std::fs::remove_dir_all(&env.cache_dir);
        return;
    }
    if !env.supports_output_layer {
        eprintln!(
            "[entry405 skip] mesh_layer_vp: `{}` lacks shaderOutputLayer",
            env.info.device_name
        );
        let _ = std::fs::remove_dir_all(&env.cache_dir);
        return;
    }

    let test_vp = env.supports_output_vp_idx && env.supports_multi_viewport;

    let ms_layer_only = r#"
struct MeshVert {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
struct MeshPrim {
    uint layer : SV_RenderTargetArrayIndex;
};
[outputtopology("triangle")]
[numthreads(4, 1, 1)]
void MS_Main(
    uint tid : SV_GroupThreadID,
    out vertices MeshVert verts[12],
    out indices uint3 tris[4],
    out primitives MeshPrim prims[4]
) {
    SetMeshOutputCounts(12, 4);
    float4 col = float4(1.0, 0.0, 0.0, 1.0);
    if (tid == 1u) col = float4(0.0, 1.0, 0.0, 1.0);
    else if (tid == 2u) col = float4(0.0, 0.0, 1.0, 1.0);
    else if (tid == 3u) col = float4(1.0, 1.0, 0.0, 1.0);

    uint base = tid * 3u;
    verts[base + 0u].pos = float4(-1.0, -1.0, 0.0, 1.0);
    verts[base + 0u].col = col;
    verts[base + 1u].pos = float4( 3.0, -1.0, 0.0, 1.0);
    verts[base + 1u].col = col;
    verts[base + 2u].pos = float4(-1.0,  3.0, 0.0, 1.0);
    verts[base + 2u].col = col;
    tris[tid] = uint3(base + 0u, base + 1u, base + 2u);
    prims[tid].layer = tid;
}
"#;

    let ms_layer_vp = r#"
struct MeshVert {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
struct MeshPrim {
    uint layer : SV_RenderTargetArrayIndex;
    uint vpIdx : SV_ViewportArrayIndex;
};
[outputtopology("triangle")]
[numthreads(4, 1, 1)]
void MS_Main(
    uint tid : SV_GroupThreadID,
    out vertices MeshVert verts[12],
    out indices uint3 tris[4],
    out primitives MeshPrim prims[4]
) {
    SetMeshOutputCounts(12, 4);
    float4 col = float4(1.0, 0.0, 1.0, 1.0);
    if (tid == 1u) col = float4(0.0, 1.0, 1.0, 1.0);
    else if (tid == 2u) col = float4(1.0, 0.5, 0.0, 1.0);
    else if (tid == 3u) col = float4(0.5, 1.0, 0.5, 1.0);

    uint base = tid * 3u;
    verts[base + 0u].pos = float4(-1.0, -1.0, 0.0, 1.0);
    verts[base + 0u].col = col;
    verts[base + 1u].pos = float4( 3.0, -1.0, 0.0, 1.0);
    verts[base + 1u].col = col;
    verts[base + 2u].pos = float4(-1.0,  3.0, 0.0, 1.0);
    verts[base + 2u].col = col;
    tris[tid] = uint3(base + 0u, base + 1u, base + 2u);
    prims[tid].layer = tid;
    prims[tid].vpIdx = tid;
}
"#;

    let ps_hlsl = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 PS_Main(PsIn i) : SV_Target0 {
    return i.col;
}
"#;

    let (ms1_spv, ms1_binds) = compile_hlsl_stage(
        "entry405_ms_layer.hlsl",
        ms_layer_only,
        "MS_Main",
        "ms_6_5",
        ShaderStage::Mesh,
        0,
    );
    let (ps_spv, ps_binds) = compile_hlsl_stage(
        "entry405_ms_ps.hlsl",
        ps_hlsl,
        "PS_Main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const SZ: u32 = 8;
    const SLICES: u32 = 4;
    let pitch = aligned_pitch(SZ * 4);
    let slice_bytes = u64::from(pitch * SZ);

    let id_arr1 = 405_3001;
    let id_rb1 = 405_3002;
    let id_arr2 = 405_3003;
    let id_rb2 = 405_3004;

    let mut resources = vec![
        tex_spec(
            id_arr1,
            3,
            SZ,
            SZ,
            SLICES,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        buf_spec(id_rb1, slice_bytes * u64::from(SLICES), false, true),
    ];
    let mut gfx_psos = vec![make_mesh_pso_spec(
        301,
        ms1_spv,
        ps_spv.clone(),
        merge_bindings(&[&ms1_binds, &ps_binds]),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    )];
    let mut readbacks = vec![(id_rb1, (slice_bytes * u64::from(SLICES)) as usize)];
    let mut cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: id_arr1,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: SLICES,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: id_arr1,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: SLICES,
            }],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, SZ as f32, SZ as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, SZ as i32, SZ as i32]]),
        D3d12ExecCommand::DispatchMesh {
            pso_id: 301,
            bindings: Vec::new(),
            x: 1,
            y: 1,
            z: 1,
        },
    ];
    for s in 0..SLICES {
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb1,
            dst_offset: u64::from(s) * slice_bytes,
            row_pitch: pitch,
            width: SZ,
            height: SZ,
            src_tex_id: id_arr1,
            src_mip: 0,
            src_array_slice: s,
        });
    }

    if test_vp {
        let (ms2_spv, ms2_binds) = compile_hlsl_stage(
            "entry405_ms_layer_vp.hlsl",
            ms_layer_vp,
            "MS_Main",
            "ms_6_5",
            ShaderStage::Mesh,
            0,
        );
        resources.push(tex_spec(
            id_arr2,
            3,
            SZ,
            SZ,
            SLICES,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ));
        resources.push(buf_spec(
            id_rb2,
            slice_bytes * u64::from(SLICES),
            false,
            true,
        ));
        gfx_psos.push(make_mesh_pso_spec(
            302,
            ms2_spv,
            ps_spv,
            merge_bindings(&[&ms2_binds, &ps_binds]),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ));
        readbacks.push((id_rb2, (slice_bytes * u64::from(SLICES)) as usize));
        cmds.extend([
            D3d12ExecCommand::ClearRtv {
                resource_id: id_arr2,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: SLICES,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget {
                    resource_id: id_arr2,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: SLICES,
                }],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![
                [0.0, 0.0, 4.0, 4.0, 0.0, 1.0],
                [4.0, 0.0, 4.0, 4.0, 0.0, 1.0],
                [0.0, 4.0, 4.0, 4.0, 0.0, 1.0],
                [4.0, 4.0, 4.0, 4.0, 0.0, 1.0],
            ]),
            D3d12ExecCommand::SetScissors(vec![
                [0, 0, SZ as i32, SZ as i32],
                [0, 0, SZ as i32, SZ as i32],
                [0, 0, SZ as i32, SZ as i32],
                [0, 0, SZ as i32, SZ as i32],
            ]),
            D3d12ExecCommand::DispatchMesh {
                pso_id: 302,
                bindings: Vec::new(),
                x: 1,
                y: 1,
                z: 1,
            },
        ]);
        for s in 0..SLICES {
            cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: id_rb2,
                dst_offset: u64::from(s) * slice_bytes,
                row_pitch: pitch,
                width: SZ,
                height: SZ,
                src_tex_id: id_arr2,
                src_mip: 0,
                src_array_slice: s,
            });
        }
    }

    let out = env
        .exec
        .execute_batch(&resources, &[], &readbacks, &gfx_psos, &[], &cmds, None)
        .expect("execute_batch mesh_layer_vp");

    let rb1 = find_rb(&out.readback_buffers, id_rb1);
    let exp_colors1: [[u8; 4]; 4] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
    ];
    for s in 0..SLICES {
        let base = (u64::from(s) * slice_bytes) as usize;
        let slice_data = &rb1[base..base + slice_bytes as usize];
        for y in 0..SZ {
            for x in 0..SZ {
                let got = read_rgba8_pixel(slice_data, pitch, x, y);
                assert_rgba_near(
                    &format!("mesh_layer slice={s} ({x},{y})"),
                    got,
                    exp_colors1[s as usize],
                    1,
                );
            }
        }
    }

    if test_vp {
        let rb2 = find_rb(&out.readback_buffers, id_rb2);
        let exp_colors2: [[u8; 4]; 4] = [
            [255, 0, 255, 255],
            [0, 255, 255, 255],
            [255, 128, 0, 255],
            [128, 255, 128, 255],
        ];
        for s in 0..SLICES {
            let base = (u64::from(s) * slice_bytes) as usize;
            let slice_data = &rb2[base..base + slice_bytes as usize];
            let qx = (s & 1) * 4;
            let qy = ((s >> 1) & 1) * 4;
            for y in 0..SZ {
                for x in 0..SZ {
                    let in_quad = x >= qx && x < qx + 4 && y >= qy && y < qy + 4;
                    let exp = if in_quad {
                        exp_colors2[s as usize]
                    } else {
                        [0, 0, 0, 255]
                    };
                    let got = read_rgba8_pixel(slice_data, pitch, x, y);
                    assert_rgba_near(
                        &format!("mesh_layer_vp slice={s} ({x},{y}) in_quad={in_quad}"),
                        got,
                        exp,
                        1,
                    );
                }
            }
        }
    }

    eprintln!(
        "[entry405 PASS] mesh_layer_vp on `{}` (4-slice single DispatchMesh layer=exact, vp_test={test_vp})",
        env.info.device_name
    );
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// 4. MSAA 4x PS taking SV_Coverage input AND writing SV_Coverage output
//    + clip() inside nested if/for loops
// ============================================================================

#[test]
fn entry405_msaa4x_sv_coverage_inout_and_nested_clip_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("msaa_cov_inout_clip") else {
        return;
    };

    let cov_ps = r#"
struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
struct PsOut {
    float4 col : SV_Target0;
    uint cov : SV_Coverage;
};
PsOut main(PsIn input, uint covIn : SV_Coverage) {
    PsOut o;
    int ix = int(floor(input.pos.x));
    int iy = int(floor(input.pos.y));
    float acc = 1.0;
    if (iy == 2 || iy == 5) {
        for (int i = 0; i < 4; ++i) {
            if ((ix & 1) == 0 && i == 2) {
                acc = -1.0;
                clip(acc);
            }
            acc = acc + 0.1;
        }
    }
    uint mask = 0xFu;
    if (ix == 0) mask = 0x1u;
    else if (ix == 1) mask = 0x2u;
    else if (ix == 2) mask = 0x4u;
    else if (ix == 3) mask = 0x8u;
    else if (ix == 4) mask = 0x3u;
    else if (ix == 5) mask = 0x6u;
    else if (ix == 6) mask = 0xAu;
    else mask = 0xFu;
    o.cov = covIn & mask;
    o.col = float4(float(ix) / 7.0, 1.0, float(covIn & 0xFu) / 15.0, 1.0);
    return o;
}
"#;

    let dump_ms_cs = r#"
Texture2DMS<float4, 4> srcMs : register(t0);
RWStructuredBuffer<uint> dst : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint base = (dtid.y * 8 + dtid.x) * 4;
    [unroll]
    for (uint s = 0; s < 4; ++s) {
        float4 c = srcMs.Load(int2(dtid.x, dtid.y), s);
        uint r = uint(c.r * 255.0 + 0.5);
        uint g = uint(c.g * 255.0 + 0.5);
        uint b = uint(c.b * 255.0 + 0.5);
        uint a = uint(c.a * 255.0 + 0.5);
        dst[base + s] = r | (g << 8) | (b << 16) | (a << 24);
    }
}
"#;

    let (vs_spv, _) = compile_hlsl("entry405_cov_vs.hlsl", FULLSCREEN_TRI_VS, "vs_5_0");
    let (ps_spv, _) = compile_hlsl("entry405_cov_ps.hlsl", cov_ps, "ps_5_0");
    let (cs_spv, cs_binds) = compile_hlsl("entry405_dump_ms.hlsl", dump_ms_cs, "cs_5_0");
    let ms_t0 = find_binding(&cs_binds, DxbcBindingKind::TextureSrv, 0);
    let ms_u0 = find_binding(&cs_binds, DxbcBindingKind::StructuredUav, 0);

    const W: u32 = 8;
    const H: u32 = 8;
    let dump_bytes = u64::from(W * H * 4 * 4);

    let id_ms4 = 405_4001;
    let id_uav = 405_4002;
    let id_rb = 405_4003;

    let resources = [
        tex_spec(
            id_ms4,
            3,
            W,
            H,
            1,
            1,
            4,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        buf_spec(id_uav, dump_bytes, false, false),
        buf_spec(id_rb, dump_bytes, false, true),
    ];

    let gfx_pso = base_gfx_pso(
        401,
        vs_spv,
        Some(ps_spv),
        Vec::new(),
        4,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 402,
        cs_spirv: cs_spv,
        bindings: to_exec_bindings(&cs_binds, 0),
    };

    let cmds = [
        D3d12ExecCommand::ClearRtv {
            resource_id: id_ms4,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_ms4, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 401,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 402,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: ms_t0,
                    kind: 1,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: id_ms4,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DMS,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: ms_u0,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: id_uav,
                        offset: 0,
                        size: dump_bytes,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: id_rb,
            dst_offset: 0,
            src_id: id_uav,
            src_offset: 0,
            num_bytes: dump_bytes,
        },
    ];

    let out = env
        .exec
        .execute_batch(
            &resources,
            &[],
            &[(id_rb, dump_bytes as usize)],
            &[gfx_pso],
            &[cmp_pso],
            &cmds,
            None,
        )
        .expect("execute_batch msaa_cov_inout_clip");

    let rb = find_rb(&out.readback_buffers, id_rb);
    let masks: [u32; 8] = [0x1, 0x2, 0x4, 0x8, 0x3, 0x6, 0xA, 0xF];
    let mut full_cov_samples = 0u32;
    let mut split_cov_samples = 0u32;
    let mut failures = Vec::new();
    for y in 0..H {
        for x in 0..W {
            let clipped = (y == 2 || y == 5) && ((x & 1) == 0);
            let mask = masks[x as usize];
            let exp_r = ((x as f32 / 7.0) * 255.0 + 0.5) as u8;
            for s in 0..4u32 {
                let off = ((y * W + x) * 4 + s) as usize * 4;
                let got = [rb[off], rb[off + 1], rb[off + 2], rb[off + 3]];
                if clipped || (mask & (1u32 << s)) == 0 {
                    let exp = [0, 0, 0, 255];
                    if (0..4).any(|c| got[c].abs_diff(exp[c]) > 1) {
                        failures.push(format!(
                            "({x},{y}) s={s} clip={clipped} mask=0x{mask:x} got={got:?} exp={exp:?}"
                        ));
                    }
                } else {
                    // Decode live SV_Coverage input mask reported by the rasterizer.
                    // Some software rasterizers (e.g., llvmpipe along x==y) split a pixel
                    // into multiple fragment invocations whose SampleMask subsets union to 0xF.
                    let decoded_cov = ((u32::from(got[2]) * 15 + 127) / 255) & 0xF;
                    let cov_bit_ok = (decoded_cov & (1u32 << s)) != 0;
                    if decoded_cov == 0xF {
                        full_cov_samples += 1;
                    } else {
                        split_cov_samples += 1;
                    }
                    let strict_full = env.info.vendor_id != 0x10005 && decoded_cov != 0xF;
                    if got[0].abs_diff(exp_r) > 1
                        || got[1].abs_diff(255) > 1
                        || got[3].abs_diff(255) > 1
                        || !cov_bit_ok
                        || strict_full
                    {
                        failures.push(format!(
                            "({x},{y}) s={s} clip={clipped} mask=0x{mask:x} got={got:?} decoded_cov=0x{decoded_cov:x} exp_r={exp_r}"
                        ));
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "msaa4x failures ({}):\n{}",
        failures.len(),
        failures
            .iter()
            .take(24)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert!(
        full_cov_samples > 0,
        "expected at least some full 0xF coverage samples"
    );

    eprintln!(
        "[entry405 PASS] msaa_cov_inout_clip on `{}` (8x8x4=256 samples exact; full_cov={full_cov_samples}, split_cov={split_cov_samples})",
        env.info.device_name
    );
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}
