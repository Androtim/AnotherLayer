//! Entry #411: Live RTX 4060 Ti + WSL Lavapipe GPU E2E verification for:
//! 1. Entry #407 pure-Rust HLSL entry-point `out`/`inout` parameters live on GPU:
//!    MSAA 4x pixel shader `void PSMain(float4 pos : SV_Position, uint covIn : SV_Coverage,
//!    out float4 rt1 : SV_Target1, out float4 rt0 : SV_Target0, out uint covOut : SV_Coverage,
//!    out float depth : SV_Depth)` with reversed MRT order and early `return;` branches,
//!    plus `inout uint cov : SV_Coverage`, verifying exact per-sample coverage, depth buffer
//!    values, and both render targets.
//! 2. Entry #407 non-square HLSL matrices (`float2x3`, `float3x2`, `float2x4`, `float4x2`,
//!    `float3x4`, `float4x3`), `mul`, `transpose`, `row_major`/`column_major` cbuffer layouts
//!    (default and `D3DCOMPILE_PACK_MATRIX_ROW_MAJOR`), and `min16float`/`half` vector math
//!    verified exact against CPU references.
//! 3. Entry #407 legacy projective sampling (`tex2Dproj`, `tex3Dproj`, `texCUBEproj`) with
//!    non-unit `.w` (`w = 2.0`, `w = 4.0`) verified exact on GPU.
//! 4. Vulkan 1.1 multiview (`VkPhysicalDeviceVulkan11Features::multiview` + dynamic rendering
//!    `viewMask`) live GPU E2E rendering distinct per-view colors and shifted quads into
//!    2-layer and 4-layer 2D array targets (plus sparse `0b0101`, multiview/single-view pass
//!    switching, secondary bundle inheritance, and undersized-layer error check) in a single
//!    draw call via `BuiltIn ViewIndex`.

use al_core::ErrorKind;
use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoExt,
    D3d12ExecGraphicsPsoSpec, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;

const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE2DMS: u32 = 6;
const D3D12_SRV_DIMENSION_TEXTURE3D: u32 = 8;
const D3D12_SRV_DIMENSION_TEXTURECUBE: u32 = 9;

const D3DCOMPILE_PACK_MATRIX_ROW_MAJOR: u32 = 0x0000_0008;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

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
    let dir = std::env::temp_dir().join(format!("al_entry411_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    info: VulkanAdapterInfo,
    supports_multiview: bool,
}

fn try_create_executor(label: &str) -> Option<TestEnv> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry411 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_multiview = vk_dev.supports_multiview();
    eprintln!(
        "[entry411] {label}: adapter=`{}` vendor=0x{:04x} multiview={} mv_gs={} mv_tess={} mv_mesh={}",
        info.device_name,
        info.vendor_id,
        supports_multiview,
        vk_dev.supports_multiview_geometry_shader(),
        vk_dev.supports_multiview_tessellation_shader(),
        vk_dev.supports_multiview_mesh_shader(),
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some(TestEnv {
        exec,
        cache_dir,
        info,
        supports_multiview,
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

fn find_binding(bindings: &[DxbcSpirvBinding], kind: DxbcBindingKind, reg: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg)
        .map(|b| b.spirv_binding)
        .unwrap_or_else(|| panic!("missing binding kind={kind:?} reg={reg} in {bindings:?}"))
}

fn compile_hlsl_ex(
    name: &str,
    src: &str,
    entry: &str,
    target: &str,
    flags: u32,
) -> (Vec<u32>, Vec<DxbcSpirvBinding>) {
    let opts = HlslCompileOptions {
        entry_point: entry,
        target,
        source_name: name,
        flags,
        defines: &[],
    };
    let compiled = compile_hlsl_to_spirv(src, &opts)
        .unwrap_or_else(|e| panic!("{name}: compile_hlsl_to_spirv failed: {e:?}"));
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{name}: pre-opt validate_spirv failed: {e:?}"));
    let (opt, _) = optimize_spirv_with_stats(compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{name}: optimize_spirv failed: {e:?}"));
    validate_spirv(&opt)
        .unwrap_or_else(|e| panic!("{name}: post-opt validate_spirv failed: {e:?}"));
    (opt, compiled.bindings)
}

fn compile_hlsl(name: &str, src: &str, target: &str) -> (Vec<u32>, Vec<DxbcSpirvBinding>) {
    compile_hlsl_ex(name, src, "main", target, 0)
}

fn align_up(v: u32, align: u32) -> u32 {
    v.div_ceil(align) * align
}

fn buf_spec(id: u64, size_bytes: u64, is_upload: bool) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes,
            is_upload,
            is_readback: !is_upload && size_bytes > 0,
        },
        placed_heap: None,
    }
}

fn uav_buf_spec(id: u64, size_bytes: u64) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes,
            is_upload: false,
            is_readback: false,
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

#[allow(clippy::too_many_arguments)]
fn basic_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_formats: &[u32],
    dsv_format: u32,
    sample_count: u32,
    depth_enable: bool,
    depth_write: bool,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_arr = [0u32; 8];
    for (i, &f) in rtv_formats.iter().enumerate() {
        rtv_arr[i] = f;
    }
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
        depth_enable,
        depth_write,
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
        dst_blend: [0; 8],
        blend_op: [1; 8],
        src_blend_alpha: [1; 8],
        dst_blend_alpha: [0; 8],
        blend_op_alpha: [1; 8],
        write_mask: [0x0F; 8],
        num_rts: rtv_formats.len() as u32,
        rtv_formats: rtv_arr,
        dsv_format,
    }
}

fn slot_cbv(binding: u32, stages: u32, resource_id: u64, size: u64) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 0,
        stages,
        payload: D3d12ExecResolvedBinding::UniformBuffer {
            resource_id,
            offset: 0,
            size,
        },
    }
}

fn slot_uav_buf(binding: u32, stages: u32, resource_id: u64, size: u64) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 4,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id,
            offset: 0,
            size,
        },
    }
}

fn slot_tex_srv(
    binding: u32,
    stages: u32,
    resource_id: u64,
    dxgi_format: u32,
    view_dimension: u32,
    mip_levels: u32,
    array_size: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 1,
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id,
            most_detailed_mip: 0,
            mip_levels,
            dxgi_format,
            view_dimension,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size,
        },
    }
}

fn slot_sampler(binding: u32, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 3,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
            address_u: 3, // CLAMP
            address_v: 3,
            address_w: 3,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 1,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 16.0,
        },
    }
}

fn find_rb(buffers: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    buffers
        .iter()
        .find(|(bid, _)| *bid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
}

fn read_u32_le(data: &[u8], idx: usize) -> u32 {
    let off = idx * 4;
    u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}

fn read_f32_le(data: &[u8], idx: usize) -> f32 {
    f32::from_bits(read_u32_le(data, idx))
}

fn unpack_rgba8(word: u32) -> [u8; 4] {
    [
        (word & 0xFF) as u8,
        ((word >> 8) & 0xFF) as u8,
        ((word >> 16) & 0xFF) as u8,
        ((word >> 24) & 0xFF) as u8,
    ]
}

fn read_rgba8_pixel(data: &[u8], pitch: u32, x: u32, y: u32) -> [u8; 4] {
    let off = (y * pitch + x * 4) as usize;
    [data[off], data[off + 1], data[off + 2], data[off + 3]]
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

fn assert_f32_near(label: &str, got: f32, exp: f32, tol: f32) {
    let diff = (got - exp).abs();
    assert!(
        diff <= tol,
        "{label}: got={got:.6} exp={exp:.6} (diff={diff:.6} > tol={tol:.6})"
    );
}

fn make_rgba8_upload(
    width: u32,
    height: u32,
    pitch: u32,
    pixel: impl Fn(u32, u32) -> [u8; 4],
) -> Vec<u8> {
    let mut out = vec![0u8; (pitch * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let p = pixel(x, y);
            let off = (y * pitch + x * 4) as usize;
            out[off..off + 4].copy_from_slice(&p);
        }
    }
    out
}

fn spv_emit(buf: &mut Vec<u32>, op: u16, ops: &[u32]) {
    buf.push((((ops.len() + 1) as u32) << 16) | u32::from(op));
    buf.extend_from_slice(ops);
}

fn spv_emit_str(buf: &mut Vec<u32>, op: u16, prefix: &[u32], s: &str, suffix: &[u32]) {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut ops = Vec::with_capacity(prefix.len() + words.len() + suffix.len());
    ops.extend_from_slice(prefix);
    ops.extend_from_slice(&words);
    ops.extend_from_slice(suffix);
    spv_emit(buf, op, &ops);
}

// ============================================================================
// 1. Entry #407 entry-point out/inout params live on GPU:
//    MSAA 4x PS with reversed MRT order (rt1 before rt0), covIn/covOut,
//    SV_Depth, and early return; branches + inout SV_Coverage PS.
// ============================================================================

#[test]
fn entry411_msaa4x_entry_out_params_reversed_mrt_early_return_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("msaa_entry_out_params") else {
        return;
    };

    let ps_rev_src = r#"
void PSMain(
    float4 pos : SV_Position,
    uint covIn : SV_Coverage,
    out float4 rt1 : SV_Target1,
    out float4 rt0 : SV_Target0,
    out uint covOut : SV_Coverage,
    out float depth : SV_Depth)
{
    int ix = int(floor(pos.x));
    int iy = int(floor(pos.y));
    if (iy < 2) {
        rt0 = float4(0.25, 0.75, 1.0, 1.0);
        rt1 = float4(1.0, 0.5, 0.0, 1.0);
        covOut = covIn & 0x5u;
        depth = 0.25;
        return;
    }
    if (iy >= 6) {
        rt0 = float4(0.5, 0.0, 0.5, 1.0);
        rt1 = float4(0.0, 1.0, 0.5, 1.0);
        covOut = covIn & 0xAu;
        depth = 0.75;
        return;
    }
    uint mask = ((ix & 1) == 0) ? 0x3u : 0xCu;
    if (ix == 7) {
        mask = 0xFu;
    }
    covOut = covIn & mask;
    rt0 = float4(float(ix) / 7.0, float(iy) / 7.0, 0.2, 1.0);
    rt1 = float4(1.0 - float(ix) / 7.0, float(covIn & 0xFu) / 15.0, 0.8, 1.0);
    depth = 0.1 + 0.1 * float(ix);
}
"#;

    let ps_inout_src = r#"
void PSInout(
    float4 pos : SV_Position,
    inout uint cov : SV_Coverage,
    out float4 col : SV_Target0)
{
    int ix = int(floor(pos.x));
    cov = cov & ((ix < 4) ? 0x6u : 0x9u);
    col = float4(0.0, 1.0, float(ix) / 7.0, 1.0);
}
"#;

    let dump_color_cs = r#"
Texture2DMS<float4, 4> srcMs : register(t0);
RWStructuredBuffer<uint> dst : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint base = (dtid.y * 8 + dtid.x) * 4;
    [unroll]
    for (uint s = 0; s < 4; ++s) {
        float4 c = srcMs.Load(int2(dtid.x, dtid.y), s);
        uint r = uint(saturate(c.r) * 255.0 + 0.5);
        uint g = uint(saturate(c.g) * 255.0 + 0.5);
        uint b = uint(saturate(c.b) * 255.0 + 0.5);
        uint a = uint(saturate(c.a) * 255.0 + 0.5);
        dst[base + s] = r | (g << 8) | (b << 16) | (a << 24);
    }
}
"#;

    let dump_depth_cs = r#"
Texture2DMS<float, 4> srcDepth : register(t0);
RWStructuredBuffer<float> dst : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint base = (dtid.y * 8 + dtid.x) * 4;
    [unroll]
    for (uint s = 0; s < 4; ++s) {
        dst[base + s] = srcDepth.Load(int2(dtid.x, dtid.y), s);
    }
}
"#;

    let (vs_spv, _) = compile_hlsl("entry411_out_vs.hlsl", FULLSCREEN_TRI_VS, "vs_5_0");
    let (ps_rev_spv, _) = compile_hlsl_ex(
        "entry411_out_ps_rev.hlsl",
        ps_rev_src,
        "PSMain",
        "ps_5_0",
        0,
    );
    let (ps_inout_spv, _) = compile_hlsl_ex(
        "entry411_out_ps_inout.hlsl",
        ps_inout_src,
        "PSInout",
        "ps_5_0",
        0,
    );
    let (dump_col_spv, dump_col_binds) =
        compile_hlsl("entry411_dump_col.hlsl", dump_color_cs, "cs_5_0");
    let (dump_dep_spv, dump_dep_binds) =
        compile_hlsl("entry411_dump_dep.hlsl", dump_depth_cs, "cs_5_0");

    let col_t0 = find_binding(&dump_col_binds, DxbcBindingKind::TextureSrv, 0);
    let col_u0 = find_binding(&dump_col_binds, DxbcBindingKind::StructuredUav, 0);
    let dep_t0 = find_binding(&dump_dep_binds, DxbcBindingKind::TextureSrv, 0);
    let dep_u0 = find_binding(&dump_dep_binds, DxbcBindingKind::StructuredUav, 0);

    const W: u32 = 8;
    const H: u32 = 8;
    let dump_bytes = u64::from(W * H * 4 * 4);

    let id_rt0 = 411_1001;
    let id_rt1 = 411_1002;
    let id_dsv = 411_1003;
    let id_rt2 = 411_1004;
    let id_uav_rt0 = 411_1010;
    let id_uav_rt1 = 411_1011;
    let id_uav_dsv = 411_1012;
    let id_uav_rt2 = 411_1013;
    let id_rb_rt0 = 411_1020;
    let id_rb_rt1 = 411_1021;
    let id_rb_dsv = 411_1022;
    let id_rb_rt2 = 411_1023;

    let resources = [
        tex_spec(
            id_rt0,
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
        tex_spec(
            id_rt1,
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
        tex_spec(id_dsv, 3, W, H, 1, 1, 4, DXGI_FORMAT_D32_FLOAT, true, false),
        tex_spec(
            id_rt2,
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
        uav_buf_spec(id_uav_rt0, dump_bytes),
        uav_buf_spec(id_uav_rt1, dump_bytes),
        uav_buf_spec(id_uav_dsv, dump_bytes),
        uav_buf_spec(id_uav_rt2, dump_bytes),
        buf_spec(id_rb_rt0, dump_bytes, false),
        buf_spec(id_rb_rt1, dump_bytes, false),
        buf_spec(id_rb_dsv, dump_bytes, false),
        buf_spec(id_rb_rt2, dump_bytes, false),
    ];

    let gfx_psos = [
        basic_gfx_pso(
            101,
            vs_spv.clone(),
            Some(ps_rev_spv),
            Vec::new(),
            &[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM],
            DXGI_FORMAT_D32_FLOAT,
            4,
            true,
            true,
        ),
        basic_gfx_pso(
            102,
            vs_spv,
            Some(ps_inout_spv),
            Vec::new(),
            &[DXGI_FORMAT_R8G8B8A8_UNORM],
            0,
            4,
            false,
            false,
        ),
    ];

    let cmp_psos = [
        D3d12ExecComputePsoSpec {
            id: 201,
            cs_spirv: dump_col_spv,
            bindings: to_exec_bindings(&dump_col_binds, 0),
        },
        D3d12ExecComputePsoSpec {
            id: 202,
            cs_spirv: dump_dep_spv,
            bindings: to_exec_bindings(&dump_dep_binds, 0),
        },
    ];

    let cmds = vec![
        // Pass 1: reversed MRT + covIn/covOut + SV_Depth + early return
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rt0,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rt1,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: id_dsv,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 0.9,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![
                D3d12ExecRenderTarget::mip(id_rt0, 0),
                D3d12ExecRenderTarget::mip(id_rt1, 0),
            ],
            dsv: Some(D3d12ExecRenderTarget::mip(id_dsv, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(4),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 101,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 2: inout SV_Coverage
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rt2,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_rt2, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 102,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Dump rt0, rt1, dsv, rt2 per sample via compute
        D3d12ExecCommand::Dispatch {
            pso_id: 201,
            bindings: vec![
                slot_tex_srv(
                    col_t0,
                    SHADER_STAGE_COMPUTE_BIT,
                    id_rt0,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    D3D12_SRV_DIMENSION_TEXTURE2DMS,
                    1,
                    1,
                ),
                slot_uav_buf(col_u0, SHADER_STAGE_COMPUTE_BIT, id_uav_rt0, dump_bytes),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 201,
            bindings: vec![
                slot_tex_srv(
                    col_t0,
                    SHADER_STAGE_COMPUTE_BIT,
                    id_rt1,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    D3D12_SRV_DIMENSION_TEXTURE2DMS,
                    1,
                    1,
                ),
                slot_uav_buf(col_u0, SHADER_STAGE_COMPUTE_BIT, id_uav_rt1, dump_bytes),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 202,
            bindings: vec![
                slot_tex_srv(
                    dep_t0,
                    SHADER_STAGE_COMPUTE_BIT,
                    id_dsv,
                    DXGI_FORMAT_R32_FLOAT,
                    D3D12_SRV_DIMENSION_TEXTURE2DMS,
                    1,
                    1,
                ),
                slot_uav_buf(dep_u0, SHADER_STAGE_COMPUTE_BIT, id_uav_dsv, dump_bytes),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 201,
            bindings: vec![
                slot_tex_srv(
                    col_t0,
                    SHADER_STAGE_COMPUTE_BIT,
                    id_rt2,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    D3D12_SRV_DIMENSION_TEXTURE2DMS,
                    1,
                    1,
                ),
                slot_uav_buf(col_u0, SHADER_STAGE_COMPUTE_BIT, id_uav_rt2, dump_bytes),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: id_rb_rt0,
            dst_offset: 0,
            src_id: id_uav_rt0,
            src_offset: 0,
            num_bytes: dump_bytes,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: id_rb_rt1,
            dst_offset: 0,
            src_id: id_uav_rt1,
            src_offset: 0,
            num_bytes: dump_bytes,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: id_rb_dsv,
            dst_offset: 0,
            src_id: id_uav_dsv,
            src_offset: 0,
            num_bytes: dump_bytes,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: id_rb_rt2,
            dst_offset: 0,
            src_id: id_uav_rt2,
            src_offset: 0,
            num_bytes: dump_bytes,
        },
    ];

    let readbacks = [
        (id_rb_rt0, dump_bytes as usize),
        (id_rb_rt1, dump_bytes as usize),
        (id_rb_dsv, dump_bytes as usize),
        (id_rb_rt2, dump_bytes as usize),
    ];

    let out = env
        .exec
        .execute_batch(
            &resources,
            &[],
            &readbacks,
            &gfx_psos,
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("execute_batch msaa_entry_out_params");

    let rb_rt0 = find_rb(&out.readback_buffers, id_rb_rt0);
    let rb_rt1 = find_rb(&out.readback_buffers, id_rb_rt1);
    let rb_dsv = find_rb(&out.readback_buffers, id_rb_dsv);
    let rb_rt2 = find_rb(&out.readback_buffers, id_rb_rt2);

    let to_u8 = |v: f32| -> u8 { (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8 };

    for y in 0..H {
        for x in 0..W {
            let (exp_mask, exp_rt0, exp_rt1, exp_depth) = if y < 2 {
                (0x5u32, [64, 191, 255, 255], [255, 128, 0, 255], 0.25f32)
            } else if y >= 6 {
                (0xAu32, [128, 0, 128, 255], [0, 255, 128, 255], 0.75f32)
            } else {
                let mask = if x == 7 {
                    0xFu32
                } else if (x & 1) == 0 {
                    0x3u32
                } else {
                    0xCu32
                };
                let fx = x as f32 / 7.0;
                let fy = y as f32 / 7.0;
                (
                    mask,
                    [to_u8(fx), to_u8(fy), to_u8(0.2), 255],
                    [to_u8(1.0 - fx), 255, to_u8(0.8), 255],
                    0.1 + 0.1 * (x as f32),
                )
            };
            let exp_inout_mask = if x < 4 { 0x6u32 } else { 0x9u32 };
            let exp_rt2 = [0, 255, to_u8(x as f32 / 7.0), 255];

            for s in 0..4u32 {
                let idx = ((y * W + x) * 4 + s) as usize;
                let covered = (exp_mask & (1u32 << s)) != 0;
                let got0 = unpack_rgba8(read_u32_le(rb_rt0, idx));
                let got1 = unpack_rgba8(read_u32_le(rb_rt1, idx));
                let got_d = read_f32_le(rb_dsv, idx);
                assert_rgba_near(
                    &format!("rt0 ({x},{y}) s={s} cov={covered}"),
                    got0,
                    if covered { exp_rt0 } else { [0, 0, 0, 0] },
                    1,
                );
                if covered && (2..6).contains(&y) {
                    // On software rasterizers (e.g., llvmpipe along x==y), a pixel can be split
                    // into multiple fragment invocations whose SampleMask subsets union to 0xF.
                    let decoded_cov = ((u32::from(got1[1]) * 15 + 127) / 255) & 0xF;
                    assert!(
                        (decoded_cov & (1u32 << s)) != 0,
                        "rt1 ({x},{y}) s={s}: decoded covIn=0x{decoded_cov:x} missing sample bit"
                    );
                    if env.info.vendor_id != 0x10005 {
                        assert_eq!(
                            decoded_cov, 0xF,
                            "rt1 ({x},{y}) s={s}: expected full 0xF covIn on hardware"
                        );
                    }
                    let mut exp_rt1_adj = exp_rt1;
                    exp_rt1_adj[1] = got1[1];
                    assert_rgba_near(
                        &format!("rt1 ({x},{y}) s={s} cov={covered}"),
                        got1,
                        exp_rt1_adj,
                        1,
                    );
                } else {
                    assert_rgba_near(
                        &format!("rt1 ({x},{y}) s={s} cov={covered}"),
                        got1,
                        if covered { exp_rt1 } else { [0, 0, 0, 0] },
                        1,
                    );
                }
                assert_f32_near(
                    &format!("dsv ({x},{y}) s={s} cov={covered}"),
                    got_d,
                    if covered { exp_depth } else { 0.9 },
                    1e-4,
                );

                let covered2 = (exp_inout_mask & (1u32 << s)) != 0;
                let got2 = unpack_rgba8(read_u32_le(rb_rt2, idx));
                assert_rgba_near(
                    &format!("rt2_inout ({x},{y}) s={s} cov={covered2}"),
                    got2,
                    if covered2 { exp_rt2 } else { [0, 0, 0, 0] },
                    1,
                );
            }
        }
    }

    eprintln!(
        "[entry411 PASS] msaa4x_entry_out_params on `{}` (reversed MRT, covIn/covOut, SV_Depth, early return, inout SV_Coverage)",
        env.info.device_name
    );
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// 2. Non-square matrices (2x3, 3x2, 2x4, 4x2, 3x4, 4x3) mul + transpose +
//    row_major/column_major cbuffer + min16float/half compute E2E
// ============================================================================

#[test]
fn entry411_nonsquare_matrices_layout_transpose_half_compute_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("nonsquare_mat_half") else {
        return;
    };

    let cs_src = r#"
cbuffer MatCb : register(b0) {
    row_major float2x3 m23_rm;
    column_major float3x2 m32_cm;
    row_major float2x4 m24_rm;
    column_major float4x2 m42_cm;
    row_major float3x4 m34_rm;
    column_major float4x3 m43_cm;
    float4 v4;
    float4 v3_pad;
    float4 v2_pad;
};
RWStructuredBuffer<float4> outBuf : register(u0);

[numthreads(1, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    float3 v3 = v3_pad.xyz;
    float2 v2 = v2_pad.xy;

    // 1. row_major & column_major mul(mat, vec) and mul(vec, mat)
    float2 r_m23_v3 = mul(m23_rm, v3);
    float2 r_v3_m32 = mul(v3, m32_cm);
    outBuf[0] = float4(r_m23_v3, r_v3_m32);

    float2 r_m24_v4 = mul(m24_rm, v4);
    float2 r_v4_m42 = mul(v4, m42_cm);
    outBuf[1] = float4(r_m24_v4, r_v4_m42);

    float3 r_m34_v4 = mul(m34_rm, v4);
    outBuf[2] = float4(r_m34_v4, 0.0);

    float4 r_m43_v3 = mul(m43_cm, v3);
    outBuf[3] = r_m43_v3;

    // 2. Non-square matrix * matrix and transpose
    float2x4 m24_prod = mul(m23_rm, m34_rm);
    float2 r_p24_v4 = mul(m24_prod, v4);
    float3x2 t_m23 = transpose(m23_rm);
    float2 r_tm23_v3 = mul(v3, t_m23);
    outBuf[4] = float4(r_p24_v4, r_tm23_v3);

    float3x3 m33_prod = mul(m34_rm, m43_cm);
    float3 r_p33_v3 = mul(m33_prod, v3);
    outBuf[5] = float4(r_p33_v3, 0.0);

    float2x2 m22_prod = mul(m24_rm, m42_cm);
    float2 r_p22_v2 = mul(m22_prod, v2);
    float3x4 t_m43 = transpose(m43_cm);
    float2 r_tm43_x = mul(t_m43, v4).xy;
    outBuf[6] = float4(r_p22_v2, r_tm43_x);

    float2x4 t_m42 = transpose(m42_cm);
    float4 r_tm42_v2 = mul(v2, t_m42);
    outBuf[7] = r_tm42_v2;

    // 3. min16float / half vector math & casts
    min16float hs = (min16float)1.5h;
    half2 h2 = half2(v2) * hs + (half2)0.25h;
    min16float3 h3 = min16float3(h2, 1.0h);
    half4 hv = lerp((half4)float4(h3, 0.5), (half4)v4, (half)0.5h);
    uint packed = f32tof16((float)hv.x);
    float unpacked = f16tof32(packed);
    outBuf[8] = float4((float)hv.x, (float)hv.y, (float)hv.z, (float)hv.w);
    outBuf[9] = float4((float)dot(h3, min16float3(1.0h, 2.0h, 3.0h)), unpacked, (float)h2.x, (float)h2.y);
}
"#;

    let (cs_def_spv, cs_def_binds) = compile_hlsl("entry411_ns_def.hlsl", cs_src, "cs_5_0");
    let (cs_rm_spv, cs_rm_binds) = compile_hlsl_ex(
        "entry411_ns_rm.hlsl",
        cs_src,
        "main",
        "cs_5_0",
        D3DCOMPILE_PACK_MATRIX_ROW_MAJOR,
    );

    let b0_def = find_binding(&cs_def_binds, DxbcBindingKind::ConstantBuffer, 0);
    let u0_def = find_binding(&cs_def_binds, DxbcBindingKind::StructuredUav, 0);
    let b0_rm = find_binding(&cs_rm_binds, DxbcBindingKind::ConstantBuffer, 0);
    let u0_rm = find_binding(&cs_rm_binds, DxbcBindingKind::StructuredUav, 0);

    // Logical matrices (row-major [r][c] in Rust):
    let m23: [[f32; 3]; 2] = [[1.0, 2.0, 3.0], [4.0, -1.0, 0.5]];
    let m32: [[f32; 2]; 3] = [[2.0, -1.0], [0.5, 3.0], [1.5, 2.5]];
    let m24: [[f32; 4]; 2] = [[1.0, -0.5, 2.0, 0.25], [3.0, 1.0, -1.0, 0.5]];
    let m42: [[f32; 2]; 4] = [[1.0, 2.0], [-1.0, 0.5], [0.25, 3.0], [2.0, -1.5]];
    let m34: [[f32; 4]; 3] = [
        [1.0, 0.5, -1.0, 2.0],
        [0.25, 3.0, 1.5, -0.5],
        [-2.0, 1.0, 0.5, 4.0],
    ];
    let m43: [[f32; 3]; 4] = [
        [1.0, -1.0, 0.5],
        [2.0, 0.25, -0.5],
        [-0.5, 1.5, 2.0],
        [3.0, -2.0, 1.0],
    ];
    let v4 = [1.5f32, -2.0, 0.5, 3.0];
    let v3 = [2.0f32, -1.0, 4.0];
    let v2 = [1.25f32, -0.75];

    // Pack cbuffer according to explicit row_major/column_major (HLSL cbuffer 16-byte register rules):
    let mut cb = Vec::<f32>::new();
    let push_vec4 = |buf: &mut Vec<f32>, a: f32, b: f32, c: f32, d: f32| {
        buf.extend_from_slice(&[a, b, c, d]);
    };
    // row_major float2x3 -> 2 registers (row 0, row 1)
    for row in &m23 {
        push_vec4(&mut cb, row[0], row[1], row[2], 0.0);
    }
    // column_major float3x2 -> 2 registers (col 0, col 1)
    #[allow(clippy::needless_range_loop)]
    for c in 0..2 {
        push_vec4(&mut cb, m32[0][c], m32[1][c], m32[2][c], 0.0);
    }
    // row_major float2x4 -> 2 registers
    for row in &m24 {
        push_vec4(&mut cb, row[0], row[1], row[2], row[3]);
    }
    // column_major float4x2 -> 2 registers
    #[allow(clippy::needless_range_loop)]
    for c in 0..2 {
        push_vec4(&mut cb, m42[0][c], m42[1][c], m42[2][c], m42[3][c]);
    }
    // row_major float3x4 -> 3 registers
    for row in &m34 {
        push_vec4(&mut cb, row[0], row[1], row[2], row[3]);
    }
    // column_major float4x3 -> 3 registers
    #[allow(clippy::needless_range_loop)]
    for c in 0..3 {
        push_vec4(&mut cb, m43[0][c], m43[1][c], m43[2][c], m43[3][c]);
    }
    push_vec4(&mut cb, v4[0], v4[1], v4[2], v4[3]);
    push_vec4(&mut cb, v3[0], v3[1], v3[2], 0.0);
    push_vec4(&mut cb, v2[0], v2[1], 0.0, 0.0);

    let mut cb_bytes = Vec::with_capacity(cb.len() * 4);
    for x in cb {
        cb_bytes.extend_from_slice(&x.to_le_bytes());
    }
    let cb_size = align_up(cb_bytes.len() as u32, 256) as u64;
    cb_bytes.resize(cb_size as usize, 0);

    // CPU reference
    let mul_2x3_v3 = |m: [[f32; 3]; 2], v: [f32; 3]| -> [f32; 2] {
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        ]
    };
    let mul_v3_3x2 = |v: [f32; 3], m: [[f32; 2]; 3]| -> [f32; 2] {
        [
            v[0] * m[0][0] + v[1] * m[1][0] + v[2] * m[2][0],
            v[0] * m[0][1] + v[1] * m[1][1] + v[2] * m[2][1],
        ]
    };
    let mul_2x4_v4 = |m: [[f32; 4]; 2], v: [f32; 4]| -> [f32; 2] {
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2] + m[0][3] * v[3],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2] + m[1][3] * v[3],
        ]
    };
    let mul_v4_4x2 = |v: [f32; 4], m: [[f32; 2]; 4]| -> [f32; 2] {
        [
            v[0] * m[0][0] + v[1] * m[1][0] + v[2] * m[2][0] + v[3] * m[3][0],
            v[0] * m[0][1] + v[1] * m[1][1] + v[2] * m[2][1] + v[3] * m[3][1],
        ]
    };
    let mul_3x4_v4 = |m: [[f32; 4]; 3], v: [f32; 4]| -> [f32; 3] {
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2] + m[0][3] * v[3],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2] + m[1][3] * v[3],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2] + m[2][3] * v[3],
        ]
    };
    let mul_4x3_v3 = |m: [[f32; 3]; 4], v: [f32; 3]| -> [f32; 4] {
        let mut r = [0.0; 4];
        for i in 0..4 {
            r[i] = m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2];
        }
        r
    };
    let mut m24_prod = [[0.0f32; 4]; 2];
    for r in 0..2 {
        for c in 0..4 {
            for k in 0..3 {
                m24_prod[r][c] += m23[r][k] * m34[k][c];
            }
        }
    }
    let mut t_m23 = [[0.0f32; 2]; 3];
    for r in 0..2 {
        for c in 0..3 {
            t_m23[c][r] = m23[r][c];
        }
    }
    let mut m33_prod = [[0.0f32; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            for k in 0..4 {
                m33_prod[r][c] += m34[r][k] * m43[k][c];
            }
        }
    }
    let mut m22_prod = [[0.0f32; 2]; 2];
    for r in 0..2 {
        for c in 0..2 {
            for k in 0..4 {
                m22_prod[r][c] += m24[r][k] * m42[k][c];
            }
        }
    }
    let mut t_m43 = [[0.0f32; 4]; 3];
    for r in 0..4 {
        for c in 0..3 {
            t_m43[c][r] = m43[r][c];
        }
    }
    let mut t_m42 = [[0.0f32; 4]; 2];
    for r in 0..4 {
        for c in 0..2 {
            t_m42[c][r] = m42[r][c];
        }
    }

    let r0 = mul_2x3_v3(m23, v3);
    let r1 = mul_v3_3x2(v3, m32);
    let r2 = mul_2x4_v4(m24, v4);
    let r3 = mul_v4_4x2(v4, m42);
    let r4 = mul_3x4_v4(m34, v4);
    let r5 = mul_4x3_v3(m43, v3);
    let r_p24 = mul_2x4_v4(m24_prod, v4);
    let r_tm23 = mul_v3_3x2(v3, t_m23);
    let r_p33 = [
        m33_prod[0][0] * v3[0] + m33_prod[0][1] * v3[1] + m33_prod[0][2] * v3[2],
        m33_prod[1][0] * v3[0] + m33_prod[1][1] * v3[1] + m33_prod[1][2] * v3[2],
        m33_prod[2][0] * v3[0] + m33_prod[2][1] * v3[1] + m33_prod[2][2] * v3[2],
    ];
    let r_p22 = [
        m22_prod[0][0] * v2[0] + m22_prod[0][1] * v2[1],
        m22_prod[1][0] * v2[0] + m22_prod[1][1] * v2[1],
    ];
    let r_tm43 = mul_3x4_v4(t_m43, v4);
    let r_tm42 = [
        v2[0] * t_m42[0][0] + v2[1] * t_m42[1][0],
        v2[0] * t_m42[0][1] + v2[1] * t_m42[1][1],
        v2[0] * t_m42[0][2] + v2[1] * t_m42[1][2],
        v2[0] * t_m42[0][3] + v2[1] * t_m42[1][3],
    ];
    let h2 = [v2[0] * 1.5 + 0.25, v2[1] * 1.5 + 0.25];
    let h3 = [h2[0], h2[1], 1.0];
    let hv = [
        0.5 * h3[0] + 0.5 * v4[0],
        0.5 * h3[1] + 0.5 * v4[1],
        0.5 * h3[2] + 0.5 * v4[2],
        0.5 * 0.5 + 0.5 * v4[3],
    ];
    let hdot = h3[0] * 1.0 + h3[1] * 2.0 + h3[2] * 3.0;

    let expected: [[f32; 4]; 10] = [
        [r0[0], r0[1], r1[0], r1[1]],
        [r2[0], r2[1], r3[0], r3[1]],
        [r4[0], r4[1], r4[2], 0.0],
        r5,
        [r_p24[0], r_p24[1], r_tm23[0], r_tm23[1]],
        [r_p33[0], r_p33[1], r_p33[2], 0.0],
        [r_p22[0], r_p22[1], r_tm43[0], r_tm43[1]],
        r_tm42,
        hv,
        [hdot, hv[0], h2[0], h2[1]],
    ];

    let out_bytes = (10 * 16) as u64;
    let id_cb = 411_2001;
    let id_uav_def = 411_2002;
    let id_uav_rm = 411_2003;
    let id_rb_def = 411_2004;
    let id_rb_rm = 411_2005;

    let resources = [
        buf_spec(id_cb, cb_size, true),
        uav_buf_spec(id_uav_def, out_bytes),
        uav_buf_spec(id_uav_rm, out_bytes),
        buf_spec(id_rb_def, out_bytes, false),
        buf_spec(id_rb_rm, out_bytes, false),
    ];

    let cmp_psos = [
        D3d12ExecComputePsoSpec {
            id: 211,
            cs_spirv: cs_def_spv,
            bindings: to_exec_bindings(&cs_def_binds, 0),
        },
        D3d12ExecComputePsoSpec {
            id: 212,
            cs_spirv: cs_rm_spv,
            bindings: to_exec_bindings(&cs_rm_binds, 0),
        },
    ];

    let cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: 211,
            bindings: vec![
                slot_cbv(b0_def, SHADER_STAGE_COMPUTE_BIT, id_cb, cb_size),
                slot_uav_buf(u0_def, SHADER_STAGE_COMPUTE_BIT, id_uav_def, out_bytes),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 212,
            bindings: vec![
                slot_cbv(b0_rm, SHADER_STAGE_COMPUTE_BIT, id_cb, cb_size),
                slot_uav_buf(u0_rm, SHADER_STAGE_COMPUTE_BIT, id_uav_rm, out_bytes),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: id_rb_def,
            dst_offset: 0,
            src_id: id_uav_def,
            src_offset: 0,
            num_bytes: out_bytes,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: id_rb_rm,
            dst_offset: 0,
            src_id: id_uav_rm,
            src_offset: 0,
            num_bytes: out_bytes,
        },
    ];

    let out = env
        .exec
        .execute_batch(
            &resources,
            &[(id_cb, &cb_bytes)],
            &[
                (id_rb_def, out_bytes as usize),
                (id_rb_rm, out_bytes as usize),
            ],
            &[],
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("execute_batch nonsquare_mat_half");

    for (tag, rb_id) in [
        ("default_col_major", id_rb_def),
        ("pack_row_major", id_rb_rm),
    ] {
        let rb = find_rb(&out.readback_buffers, rb_id);
        for (row, exp) in expected.iter().enumerate() {
            let tol = if row >= 8 { 2e-3 } else { 1e-4 };
            for (c, &exp_val) in exp.iter().enumerate() {
                let got = read_f32_le(rb, row * 4 + c);
                assert_f32_near(&format!("{tag} row={row} c={c}"), got, exp_val, tol);
            }
        }
    }

    eprintln!(
        "[entry411 PASS] nonsquare_mat_half on `{}` (2x3,3x2,2x4,4x2,3x4,4x3 mul+transpose+row/col+half exact)",
        env.info.device_name
    );
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// 3. Projective sampling (tex2Dproj, tex3Dproj, texCUBEproj) with non-unit .w
// ============================================================================

#[test]
fn entry411_projective_tex_sample_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("projective_tex_sample") else {
        return;
    };

    let ps_src = r#"
sampler2D s2 : register(s0);
sampler3D s3 : register(s1);
samplerCUBE sc : register(s2);

float4 main(float4 pos : SV_Position) : SV_Target0 {
    int ix = int(floor(pos.x));
    int iy = int(floor(pos.y));
    if (iy == 0) {
        // tex2Dproj with w = 2.0
        float u = (float(ix) + 0.5) / 4.0;
        float v = 0.375; // row 1 of 4
        return tex2Dproj(s2, float4(u * 2.0, v * 2.0, 0.0, 2.0));
    }
    if (iy == 1) {
        // tex2Dproj with w = 4.0
        float u = (float(ix) + 0.5) / 4.0;
        float v = 0.875; // row 3 of 4
        return tex2Dproj(s2, float4(u * 4.0, v * 4.0, 0.0, 4.0));
    }
    if (iy == 2) {
        // tex3Dproj with w = 2.0 and w = 4.0
        float w = (ix < 2) ? 2.0 : 4.0;
        float z = (float(ix) + 0.5) / 4.0;
        return tex3Dproj(s3, float4(0.125 * w, 0.625 * w, z * w, w));
    }
    // iy == 3: texCUBEproj with non-unit w = 2.0 / 4.0 hitting +X, -X, +Y, -Y faces
    float3 dir = float3(1.0, 0.0, 0.0);
    float w = 2.0;
    if (ix == 1) { dir = float3(-1.0, 0.0, 0.0); w = 4.0; }
    else if (ix == 2) { dir = float3(0.0, 1.0, 0.0); w = 2.0; }
    else if (ix == 3) { dir = float3(0.0, -1.0, 0.0); w = 4.0; }
    return texCUBEproj(sc, float4(dir * w, w));
}
"#;

    let (vs_spv, _) = compile_hlsl("entry411_proj_vs.hlsl", FULLSCREEN_TRI_VS, "vs_5_0");
    let (mut ps_spv, ps_binds) = compile_hlsl("entry411_proj_ps.hlsl", ps_src, "ps_5_0");
    shift_spirv_bindings(&mut ps_spv, PS_SPIRV_BINDING_OFFSET);
    let ps_exec_binds = to_exec_bindings(&ps_binds, PS_SPIRV_BINDING_OFFSET);

    let t2_bind = find_binding(&ps_binds, DxbcBindingKind::TextureSrv, 0) + PS_SPIRV_BINDING_OFFSET;
    let t3_bind = find_binding(&ps_binds, DxbcBindingKind::TextureSrv, 1) + PS_SPIRV_BINDING_OFFSET;
    let tc_bind = find_binding(&ps_binds, DxbcBindingKind::TextureSrv, 2) + PS_SPIRV_BINDING_OFFSET;
    let s0_bind = find_binding(&ps_binds, DxbcBindingKind::Sampler, 0) + PS_SPIRV_BINDING_OFFSET;
    let s1_bind = find_binding(&ps_binds, DxbcBindingKind::Sampler, 1) + PS_SPIRV_BINDING_OFFSET;
    let s2_bind = find_binding(&ps_binds, DxbcBindingKind::Sampler, 2) + PS_SPIRV_BINDING_OFFSET;

    let pitch = align_up(4 * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let slice_2d_bytes = u64::from(pitch * 4);
    let vol_bytes = slice_2d_bytes * 4;
    let cube_face_bytes = u64::from(pitch);
    let cube_total_bytes = cube_face_bytes * 6;

    let tex2d_data = make_rgba8_upload(4, 4, pitch, |x, y| {
        [
            (x * 60 + 15) as u8,
            (y * 60 + 25) as u8,
            ((x + y) * 30) as u8,
            255,
        ]
    });
    let mut tex3d_data = vec![0u8; vol_bytes as usize];
    for z in 0..4u32 {
        let face = make_rgba8_upload(4, 4, pitch, |x, y| {
            [
                (z * 70 + 20) as u8,
                (y * 40 + 10) as u8,
                (x * 50 + 30) as u8,
                255,
            ]
        });
        let off = (z * pitch * 4) as usize;
        tex3d_data[off..off + face.len()].copy_from_slice(&face);
    }
    let cube_face_colors: [[u8; 4]; 6] = [
        [255, 0, 0, 255],   // +X
        [0, 255, 0, 255],   // -X
        [0, 0, 255, 255],   // +Y
        [255, 255, 0, 255], // -Y
        [255, 0, 255, 255], // +Z
        [0, 255, 255, 255], // -Z
    ];
    let mut cube_data = vec![0u8; cube_total_bytes as usize];
    for (f, col) in cube_face_colors.iter().enumerate() {
        let off = f * pitch as usize;
        cube_data[off..off + 4].copy_from_slice(col);
    }

    let id_t2 = 411_3001;
    let id_t3 = 411_3002;
    let id_tc = 411_3003;
    let id_up_t2 = 411_3004;
    let id_up_t3 = 411_3005;
    let id_up_tc = 411_3006;
    let id_rt = 411_3007;
    let id_rb = 411_3008;

    let resources = [
        tex_spec(
            id_t2,
            3,
            4,
            4,
            1,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        tex_spec(
            id_t3,
            4,
            4,
            4,
            4,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        tex_spec(
            id_tc,
            3,
            1,
            1,
            6,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        buf_spec(id_up_t2, slice_2d_bytes, true),
        buf_spec(id_up_t3, vol_bytes, true),
        buf_spec(id_up_tc, cube_total_bytes, true),
        tex_spec(
            id_rt,
            3,
            4,
            4,
            1,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        buf_spec(id_rb, slice_2d_bytes, false),
    ];

    let gfx_psos = [basic_gfx_pso(
        301,
        vs_spv,
        Some(ps_spv),
        ps_exec_binds,
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
        1,
        false,
        false,
    )];

    let mut cmds = vec![
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: id_t2,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: id_up_t2,
            src_offset: 0,
            row_pitch: pitch,
            width: 4,
            height: 4,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: id_t3,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: id_up_t3,
            src_offset: 0,
            row_pitch: pitch,
            width: 4,
            height: 4,
            depth: 4,
        },
    ];
    for f in 0..6u32 {
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: id_tc,
            dst_mip: 0,
            dst_array_slice: f,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: id_up_tc,
            src_offset: u64::from(f) * cube_face_bytes,
            row_pitch: pitch,
            width: 1,
            height: 1,
            depth: 1,
        });
    }
    cmds.extend([
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rt,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_rt, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
        D3d12ExecCommand::SetTopology(4),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 301,
            bindings: vec![
                slot_tex_srv(
                    t2_bind,
                    SHADER_STAGE_FRAGMENT_BIT,
                    id_t2,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    D3D12_SRV_DIMENSION_TEXTURE2D,
                    1,
                    1,
                ),
                slot_tex_srv(
                    t3_bind,
                    SHADER_STAGE_FRAGMENT_BIT,
                    id_t3,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    D3D12_SRV_DIMENSION_TEXTURE3D,
                    1,
                    1,
                ),
                slot_tex_srv(
                    tc_bind,
                    SHADER_STAGE_FRAGMENT_BIT,
                    id_tc,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    D3D12_SRV_DIMENSION_TEXTURECUBE,
                    1,
                    6,
                ),
                slot_sampler(s0_bind, SHADER_STAGE_FRAGMENT_BIT),
                slot_sampler(s1_bind, SHADER_STAGE_FRAGMENT_BIT),
                slot_sampler(s2_bind, SHADER_STAGE_FRAGMENT_BIT),
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb,
            dst_offset: 0,
            row_pitch: pitch,
            width: 4,
            height: 4,
            src_tex_id: id_rt,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let out = env
        .exec
        .execute_batch(
            &resources,
            &[
                (id_up_t2, &tex2d_data),
                (id_up_t3, &tex3d_data),
                (id_up_tc, &cube_data),
            ],
            &[(id_rb, slice_2d_bytes as usize)],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch projective_tex_sample");

    let rb = find_rb(&out.readback_buffers, id_rb);
    for x in 0..4u32 {
        // y=0: tex2Dproj w=2.0, row 1
        assert_rgba_near(
            &format!("tex2Dproj w=2 ({x},0)"),
            read_rgba8_pixel(rb, pitch, x, 0),
            [(x * 60 + 15) as u8, 85, ((x + 1) * 30) as u8, 255],
            1,
        );
        // y=1: tex2Dproj w=4.0, row 3
        assert_rgba_near(
            &format!("tex2Dproj w=4 ({x},1)"),
            read_rgba8_pixel(rb, pitch, x, 1),
            [(x * 60 + 15) as u8, 205, ((x + 3) * 30) as u8, 255],
            1,
        );
        // y=2: tex3Dproj x=0, y=2, z=x
        assert_rgba_near(
            &format!("tex3Dproj ({x},2)"),
            read_rgba8_pixel(rb, pitch, x, 2),
            [(x * 70 + 20) as u8, 90, 30, 255],
            1,
        );
        // y=3: texCUBEproj faces 0..4
        assert_rgba_near(
            &format!("texCUBEproj ({x},3)"),
            read_rgba8_pixel(rb, pitch, x, 3),
            cube_face_colors[x as usize],
            1,
        );
    }

    eprintln!(
        "[entry411 PASS] projective_tex_sample on `{}` (tex2Dproj/tex3Dproj/texCUBEproj w=2,4 exact)",
        env.info.device_name
    );
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// 4. Multiview (VK_KHR_multiview / Vulkan 1.1 multiview + dynamic rendering
//    viewMask) single draw into 4-layer & 2-layer 2D array targets
// ============================================================================

/// Minimal validated SPIR-V 1.5 vertex shader using `OpCapability MultiView`
/// and `BuiltIn ViewIndex`. Emits a distinct shifted quad (2 triangles = 6 verts)
/// and a distinct RGB color for each view index `0..4`.
fn build_multiview_vs_spirv() -> Vec<u32> {
    let mut body = Vec::new();
    // OpCapability Shader(1), MultiView(4439)
    spv_emit(&mut body, 17, &[1]);
    spv_emit(&mut body, 17, &[4439]);
    // OpMemoryModel Logical GLSL450
    spv_emit(&mut body, 14, &[0, 1]);
    // OpEntryPoint Vertex %main(1) "main" %vid(20) %vidx(21) %out_pos(22) %out_col(23)
    spv_emit_str(&mut body, 15, &[0, 1], "main", &[20, 21, 22, 23]);

    // Decorations
    spv_emit(&mut body, 71, &[20, 11, 42]); // BuiltIn VertexIndex
    spv_emit(&mut body, 71, &[21, 11, 4440]); // BuiltIn ViewIndex
    spv_emit(&mut body, 71, &[21, 14]); // Flat
    spv_emit(&mut body, 71, &[22, 11, 0]); // BuiltIn Position
    spv_emit(&mut body, 71, &[23, 30, 0]); // Location 0

    // Types
    spv_emit(&mut body, 19, &[2]); // void
    spv_emit(&mut body, 21, &[3, 32, 1]); // i32
    spv_emit(&mut body, 21, &[4, 32, 0]); // u32
    spv_emit(&mut body, 22, &[5, 32]); // f32
    spv_emit(&mut body, 23, &[6, 5, 2]); // vec2
    spv_emit(&mut body, 23, &[7, 5, 4]); // vec4
    spv_emit(&mut body, 32, &[8, 1, 3]); // ptr Input i32
    spv_emit(&mut body, 32, &[9, 3, 7]); // ptr Output vec4
    spv_emit(&mut body, 33, &[10, 2]); // fn() -> void
    spv_emit(&mut body, 43, &[4, 11, 4]); // u32 const 4
    spv_emit(&mut body, 28, &[12, 7, 11]); // vec4[4]
    spv_emit(&mut body, 43, &[4, 13, 6]); // u32 const 6
    spv_emit(&mut body, 28, &[14, 6, 13]); // vec2[6]
    spv_emit(&mut body, 32, &[15, 7, 7]); // ptr Function vec4
    spv_emit(&mut body, 32, &[16, 7, 6]); // ptr Function vec2
    spv_emit(&mut body, 32, &[17, 7, 12]); // ptr Function vec4[4]
    spv_emit(&mut body, 32, &[18, 7, 14]); // ptr Function vec2[6]

    // Interface variables
    spv_emit(&mut body, 59, &[8, 20, 1]); // VertexIndex
    spv_emit(&mut body, 59, &[8, 21, 1]); // ViewIndex
    spv_emit(&mut body, 59, &[9, 22, 3]); // Position
    spv_emit(&mut body, 59, &[9, 23, 3]); // Location 0 color

    // Float constants
    let f = |v: f32| v.to_bits();
    spv_emit(&mut body, 43, &[5, 30, f(0.0)]);
    spv_emit(&mut body, 43, &[5, 31, f(1.0)]);
    spv_emit(&mut body, 43, &[5, 32, f(-1.0)]);

    // Per-view colors:
    // view 0: red   (1, 0, 0, 1)
    // view 1: green (0, 1, 0, 1)
    // view 2: blue  (0, 0, 1, 1)
    // view 3: yellow(1, 1, 0, 1)
    spv_emit(&mut body, 44, &[7, 40, 31, 30, 30, 31]);
    spv_emit(&mut body, 44, &[7, 41, 30, 31, 30, 31]);
    spv_emit(&mut body, 44, &[7, 42, 30, 30, 31, 31]);
    spv_emit(&mut body, 44, &[7, 43, 31, 31, 30, 31]);
    spv_emit(&mut body, 44, &[12, 44, 40, 41, 42, 43]);

    // Per-view NDC quad origins (D3D12 clip-space +Y up via negative viewport height):
    // view 0 -> top-left     x in [-1, 0], y in [ 0, 1]
    // view 1 -> top-right    x in [ 0, 1], y in [ 0, 1]
    // view 2 -> bottom-left  x in [-1, 0], y in [-1, 0]
    // view 3 -> bottom-right x in [ 0, 1], y in [-1, 0]
    spv_emit(&mut body, 44, &[6, 50, 32, 30]); // (-1,  0)
    spv_emit(&mut body, 44, &[6, 51, 30, 30]); // ( 0,  0)
    spv_emit(&mut body, 44, &[6, 52, 32, 32]); // (-1, -1)
    spv_emit(&mut body, 44, &[6, 53, 30, 32]); // ( 0, -1)
    spv_emit(&mut body, 28, &[19, 6, 11]); // vec2[4]
    spv_emit(&mut body, 32, &[24, 7, 19]); // ptr Function vec2[4]
    spv_emit(&mut body, 44, &[19, 54, 50, 51, 52, 53]);

    // Unit quad triangle list corners (2 triangles = 6 verts) in [0, 1]^2
    spv_emit(&mut body, 44, &[6, 60, 30, 30]); // (0, 0)
    spv_emit(&mut body, 44, &[6, 61, 31, 30]); // (1, 0)
    spv_emit(&mut body, 44, &[6, 62, 30, 31]); // (0, 1)
    spv_emit(&mut body, 44, &[6, 63, 31, 31]); // (1, 1)
    spv_emit(&mut body, 44, &[14, 64, 60, 61, 62, 62, 61, 63]);

    // Function body
    spv_emit(&mut body, 54, &[2, 1, 0, 10]); // OpFunction
    spv_emit(&mut body, 248, &[70]); // OpLabel
    spv_emit(&mut body, 59, &[17, 71, 7]); // var colors
    spv_emit(&mut body, 59, &[24, 72, 7]); // var origins
    spv_emit(&mut body, 59, &[18, 73, 7]); // var corners
    spv_emit(&mut body, 62, &[71, 44]); // store colors
    spv_emit(&mut body, 62, &[72, 54]); // store origins
    spv_emit(&mut body, 62, &[73, 64]); // store corners

    spv_emit(&mut body, 61, &[3, 80, 20]); // vid
    spv_emit(&mut body, 61, &[3, 81, 21]); // vidx
    spv_emit(&mut body, 65, &[15, 82, 71, 81]); // &colors[vidx]
    spv_emit(&mut body, 61, &[7, 83, 82]); // col
    spv_emit(&mut body, 62, &[23, 83]); // store out_col

    spv_emit(&mut body, 65, &[16, 84, 72, 81]); // &origins[vidx]
    spv_emit(&mut body, 61, &[6, 85, 84]); // origin
    spv_emit(&mut body, 65, &[16, 86, 73, 80]); // &corners[vid]
    spv_emit(&mut body, 61, &[6, 87, 86]); // corner
    spv_emit(&mut body, 129, &[6, 88, 85, 87]); // pos_xy = origin + corner
    spv_emit(&mut body, 81, &[5, 89, 88, 0]); // px
    spv_emit(&mut body, 81, &[5, 90, 88, 1]); // py
    spv_emit(&mut body, 80, &[7, 91, 89, 90, 30, 31]); // vec4(px, py, 0, 1)
    spv_emit(&mut body, 62, &[22, 91]); // store out_pos

    spv_emit(&mut body, 253, &[]); // OpReturn
    spv_emit(&mut body, 56, &[]); // OpFunctionEnd

    let mut words = Vec::with_capacity(5 + body.len());
    words.extend_from_slice(&[0x0723_0203u32, 0x0001_0500, 0, 128, 0]);
    words.extend_from_slice(&body);
    validate_spirv(&words).expect("validate multiview VS SPIR-V");
    words
}

fn build_multiview_ps_spirv() -> Vec<u32> {
    let mut body = Vec::new();
    spv_emit(&mut body, 17, &[1]); // Capability Shader
    spv_emit(&mut body, 14, &[0, 1]); // Logical GLSL450
    spv_emit_str(&mut body, 15, &[4, 1], "main", &[20, 21]); // Fragment
    spv_emit(&mut body, 16, &[1, 7]); // OriginUpperLeft

    spv_emit(&mut body, 71, &[20, 30, 0]); // Location 0 input
    spv_emit(&mut body, 71, &[20, 14]); // Flat
    spv_emit(&mut body, 71, &[21, 30, 0]); // Location 0 output

    spv_emit(&mut body, 19, &[2]); // void
    spv_emit(&mut body, 22, &[5, 32]); // f32
    spv_emit(&mut body, 23, &[7, 5, 4]); // vec4
    spv_emit(&mut body, 32, &[8, 1, 7]); // ptr Input vec4
    spv_emit(&mut body, 32, &[9, 3, 7]); // ptr Output vec4
    spv_emit(&mut body, 33, &[10, 2]); // fn() -> void

    spv_emit(&mut body, 59, &[8, 20, 1]); // in_col
    spv_emit(&mut body, 59, &[9, 21, 3]); // out_col

    spv_emit(&mut body, 54, &[2, 1, 0, 10]);
    spv_emit(&mut body, 248, &[30]);
    spv_emit(&mut body, 61, &[7, 31, 20]);
    spv_emit(&mut body, 62, &[21, 31]);
    spv_emit(&mut body, 253, &[]);
    spv_emit(&mut body, 56, &[]);

    let mut words = Vec::with_capacity(5 + body.len());
    words.extend_from_slice(&[0x0723_0203u32, 0x0001_0500, 0, 64, 0]);
    words.extend_from_slice(&body);
    validate_spirv(&words).expect("validate multiview PS SPIR-V");
    words
}

#[test]
fn entry411_multiview_2layer_4layer_sparse_and_bundle_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("multiview") else {
        return;
    };
    if !env.supports_multiview {
        eprintln!(
            "[entry411 skip] multiview: adapter `{}` lacks Vulkan 1.1 multiview",
            env.info.device_name
        );
        return;
    }

    let mv_vs = build_multiview_vs_spirv();
    let mv_ps = build_multiview_ps_spirv();
    let (sv_vs, _) = compile_hlsl("entry411_sv_vs.hlsl", FULLSCREEN_TRI_VS, "vs_5_0");
    let (sv_ps, _) = compile_hlsl(
        "entry411_sv_ps.hlsl",
        "float4 main(float4 p : SV_Position) : SV_Target0 { return float4(0.5, 0.5, 1.0, 1.0); }",
        "ps_5_0",
    );

    const SZ: u32 = 8;
    let pitch = align_up(SZ * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let slice_bytes = u64::from(pitch * SZ);

    let id_arr4 = 411_4001;
    let id_arr2 = 411_4002;
    let id_sparse = 411_4003;
    let id_bundle = 411_4004;
    let id_sv = 411_4005;
    let id_rb4 = 411_4010;
    let id_rb2 = 411_4011;
    let id_rb_sparse = 411_4012;
    let id_rb_bundle = 411_4013;
    let id_rb_sv = 411_4014;

    let resources = [
        tex_spec(
            id_arr4,
            3,
            SZ,
            SZ,
            4,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        tex_spec(
            id_arr2,
            3,
            SZ,
            SZ,
            2,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        tex_spec(
            id_sparse,
            3,
            SZ,
            SZ,
            4,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        tex_spec(
            id_bundle,
            3,
            SZ,
            SZ,
            4,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        tex_spec(
            id_sv,
            3,
            SZ,
            SZ,
            1,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        buf_spec(id_rb4, slice_bytes * 4, false),
        buf_spec(id_rb2, slice_bytes * 2, false),
        buf_spec(id_rb_sparse, slice_bytes * 4, false),
        buf_spec(id_rb_bundle, slice_bytes * 4, false),
        buf_spec(id_rb_sv, slice_bytes, false),
    ];

    env.exec.set_graphics_pso_ext(
        401,
        D3d12ExecGraphicsPsoExt::default().with_view_mask(0b1111),
    );
    env.exec.set_graphics_pso_view_mask(402, 0b0011);
    env.exec.set_graphics_pso_view_mask(403, 0b0101);

    let gfx_psos = [
        basic_gfx_pso(
            401,
            mv_vs.clone(),
            Some(mv_ps.clone()),
            Vec::new(),
            &[DXGI_FORMAT_R8G8B8A8_UNORM],
            0,
            1,
            false,
            false,
        ),
        basic_gfx_pso(
            402,
            mv_vs.clone(),
            Some(mv_ps.clone()),
            Vec::new(),
            &[DXGI_FORMAT_R8G8B8A8_UNORM],
            0,
            1,
            false,
            false,
        ),
        basic_gfx_pso(
            403,
            mv_vs,
            Some(mv_ps),
            Vec::new(),
            &[DXGI_FORMAT_R8G8B8A8_UNORM],
            0,
            1,
            false,
            false,
        ),
        basic_gfx_pso(
            404,
            sv_vs,
            Some(sv_ps),
            Vec::new(),
            &[DXGI_FORMAT_R8G8B8A8_UNORM],
            0,
            1,
            false,
            false,
        ),
    ];

    let full_arr4 = D3d12ExecRenderTarget {
        resource_id: id_arr4,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 4,
    };
    let full_arr2 = D3d12ExecRenderTarget {
        resource_id: id_arr2,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 2,
    };
    let full_sparse = D3d12ExecRenderTarget {
        resource_id: id_sparse,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 4,
    };
    let full_bundle = D3d12ExecRenderTarget {
        resource_id: id_bundle,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 4,
    };
    let sentinel = [42.0 / 255.0, 42.0 / 255.0, 42.0 / 255.0, 1.0];

    let mut cmds = vec![
        // A. 4-layer multiview single draw (view_mask = 0b1111)
        D3d12ExecCommand::ClearRtv {
            resource_id: id_arr4,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 4,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_arr4],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, SZ as f32, SZ as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, SZ as i32, SZ as i32]]),
        D3d12ExecCommand::SetTopology(4),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 401,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // B. 2-layer multiview single draw (view_mask = 0b0011)
        D3d12ExecCommand::ClearRtv {
            resource_id: id_arr2,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 2,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_arr2],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 402,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Switch immediately to single-view PSO (view_mask = 0) in the same batch
        D3d12ExecCommand::ClearRtv {
            resource_id: id_sv,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_sv, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 404,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // C. Sparse multiview (view_mask = 0b0101) preserves cleared sentinel on slices 1 & 3
        D3d12ExecCommand::ClearRtv {
            resource_id: id_sparse,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 4,
            color: sentinel,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_sparse],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 403,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // D. Secondary bundle with multiview view_mask = 0b1111
        D3d12ExecCommand::ClearRtv {
            resource_id: id_bundle,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 4,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_bundle],
            dsv: None,
        },
        D3d12ExecCommand::ExecuteBundle(vec![D3d12ExecCommand::DrawInstanced {
            pso_id: 401,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        }]),
    ];

    for s in 0..4u32 {
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb4,
            dst_offset: u64::from(s) * slice_bytes,
            row_pitch: pitch,
            width: SZ,
            height: SZ,
            src_tex_id: id_arr4,
            src_mip: 0,
            src_array_slice: s,
        });
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb_sparse,
            dst_offset: u64::from(s) * slice_bytes,
            row_pitch: pitch,
            width: SZ,
            height: SZ,
            src_tex_id: id_sparse,
            src_mip: 0,
            src_array_slice: s,
        });
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb_bundle,
            dst_offset: u64::from(s) * slice_bytes,
            row_pitch: pitch,
            width: SZ,
            height: SZ,
            src_tex_id: id_bundle,
            src_mip: 0,
            src_array_slice: s,
        });
    }
    for s in 0..2u32 {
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
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: id_rb_sv,
        dst_offset: 0,
        row_pitch: pitch,
        width: SZ,
        height: SZ,
        src_tex_id: id_sv,
        src_mip: 0,
        src_array_slice: 0,
    });

    let readbacks = [
        (id_rb4, (slice_bytes * 4) as usize),
        (id_rb2, (slice_bytes * 2) as usize),
        (id_rb_sparse, (slice_bytes * 4) as usize),
        (id_rb_bundle, (slice_bytes * 4) as usize),
        (id_rb_sv, slice_bytes as usize),
    ];

    let out = env
        .exec
        .execute_batch(&resources, &[], &readbacks, &gfx_psos, &[], &cmds, None)
        .expect("execute_batch multiview");

    let view_colors: [[u8; 4]; 4] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
    ];
    let check_quad_slice = |tag: &str, rb: &[u8], s: u32, clear_col: [u8; 4], active: bool| {
        let base = (u64::from(s) * slice_bytes) as usize;
        let slice_data = &rb[base..base + slice_bytes as usize];
        let qx = (s & 1) * 4;
        let qy = ((s >> 1) & 1) * 4;
        for y in 0..SZ {
            for x in 0..SZ {
                let in_quad = active && x >= qx && x < qx + 4 && y >= qy && y < qy + 4;
                let exp = if in_quad {
                    view_colors[s as usize]
                } else {
                    clear_col
                };
                assert_rgba_near(
                    &format!("{tag} slice={s} ({x},{y}) in_quad={in_quad}"),
                    read_rgba8_pixel(slice_data, pitch, x, y),
                    exp,
                    1,
                );
            }
        }
    };

    let rb4 = find_rb(&out.readback_buffers, id_rb4);
    let rb2 = find_rb(&out.readback_buffers, id_rb2);
    let rb_sparse = find_rb(&out.readback_buffers, id_rb_sparse);
    let rb_bundle = find_rb(&out.readback_buffers, id_rb_bundle);
    let rb_sv = find_rb(&out.readback_buffers, id_rb_sv);

    for s in 0..4u32 {
        check_quad_slice("mv_4layer", rb4, s, [0, 0, 0, 255], true);
        check_quad_slice(
            "mv_sparse_0101",
            rb_sparse,
            s,
            [42, 42, 42, 255],
            (0b0101 & (1 << s)) != 0,
        );
        check_quad_slice("mv_bundle_4layer", rb_bundle, s, [0, 0, 0, 255], true);
    }
    for s in 0..2u32 {
        check_quad_slice("mv_2layer", rb2, s, [0, 0, 0, 255], true);
    }
    for y in 0..SZ {
        for x in 0..SZ {
            assert_rgba_near(
                &format!("sv_after_mv ({x},{y})"),
                read_rgba8_pixel(rb_sv, pitch, x, y),
                [128, 128, 255, 255],
                1,
            );
        }
    }

    // E. Negative validation: 4-view mask on 2-layer attachment must return InvalidInput.
    let bad_cmds = vec![
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_arr2],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, SZ as f32, SZ as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, SZ as i32, SZ as i32]]),
        D3d12ExecCommand::SetTopology(4),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 401,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    ];
    let err = env
        .exec
        .execute_batch(&[], &[], &[], &gfx_psos, &[], &bad_cmds, None)
        .expect_err("view_mask=0b1111 on 2-layer attachment must fail");
    assert_eq!(err.kind(), ErrorKind::InvalidInput);

    eprintln!(
        "[entry411 PASS] multiview on `{}` (4-layer 0b1111, 2-layer 0b0011, sparse 0b0101, bundle inheritance, mv<->sv switch, negative check)",
        env.info.device_name
    );
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}
