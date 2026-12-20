//! Entry #403: Live RTX 4060 Ti + WSL Lavapipe GPU E2E verification for:
//! 1. Entry #399 native HLSL legacy sampler support:
//!    - Exact unmodified official Dear ImGui v1.91.9 DX11 vertex (`vs_4_0`) and
//!      pixel (`ps_4_0`) shaders rendering a textured, vertex-tinted quad.
//!    - Legacy `sampler2D` (`tex2D` / `tex2Dlod`), `samplerCUBE` (`texCUBE`),
//!      and `sampler3D` (`tex3D`) compiled natively via `al-shader` with exact
//!      pixel readback.
//! 2. Layered rendering (`SV_RenderTargetArrayIndex` + `SV_ViewportArrayIndex`)
//!    from a single Geometry Shader draw call into a 4-slice 2D texture array
//!    and a 6-face cubemap (plus direct VS `SV_RenderTargetArrayIndex` gated on
//!    Vulkan 1.2 `shaderOutputLayer`), reading back every slice and face.
//! 3. `SV_IsFrontFace` two-sided CW vs CCW triangle shading (both `front_ccw = false`
//!    and `front_ccw = true`) and `SV_Coverage` MSAA 4x sample-mask output verified
//!    per-sample via `Texture2DMS<float4, 4>.Load(xy, s)`.
//! 4. `RWTexture2DArray` & `RWTexture3D` typed UAV compute read/write round-trip
//!    plus `Texture1D` (`SampleLevel` + legacy `tex1D`) sampling with exact
//!    texel/voxel readback.
//!
//! Each test skips gracefully only when an adapter genuinely lacks Vulkan or an
//! optional hardware feature.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::dxbc::{DxbcBindingKind, DxbcSpirvBinding};
use al_shader::hlsl::{compile_hlsl_to_spirv, CompiledHlslSpirv, HlslCompileOptions};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::validate_spirv;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D_TOPOLOGY_POINTLIST: u32 = 1;
const D3D_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_SRV_DIMENSION_TEXTURE1D: u32 = 2;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE2DMS: u32 = 6;
const D3D12_SRV_DIMENSION_TEXTURE3D: u32 = 8;
const D3D12_SRV_DIMENSION_TEXTURECUBE: u32 = 9;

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

/// Exact unmodified official Dear ImGui v1.91.9 `backends/imgui_impl_dx11.cpp` vertex shader.
const IMGUI_DX11_VS: &str = r#"
cbuffer vertexBuffer : register(b0)
{
  float4x4 ProjectionMatrix;
};
struct VS_INPUT
{
  float2 pos : POSITION;
  float4 col : COLOR0;
  float2 uv  : TEXCOORD0;
};

struct PS_INPUT
{
  float4 pos : SV_POSITION;
  float4 col : COLOR0;
  float2 uv  : TEXCOORD0;
};

PS_INPUT main(VS_INPUT input)
{
  PS_INPUT output;
  output.pos = mul( ProjectionMatrix, float4(input.pos.xy, 0.f, 1.f));
  output.col = input.col;
  output.uv  = input.uv;
  return output;
}
"#;

/// Exact unmodified official Dear ImGui v1.91.9 `backends/imgui_impl_dx11.cpp` pixel shader.
const IMGUI_DX11_PS: &str = r#"
struct PS_INPUT
{
  float4 pos : SV_POSITION;
  float4 col : COLOR0;
  float2 uv  : TEXCOORD0;
};
sampler sampler0;
Texture2D texture0;

float4 main(PS_INPUT input) : SV_Target
{
  float4 out_col = input.col * texture0.Sample(sampler0, input.uv);
  return out_col;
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
    let dir = std::env::temp_dir().join(format!("al_entry403_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    info: VulkanAdapterInfo,
    supports_gs: bool,
    supports_multi_viewport: bool,
    supports_output_layer: bool,
    supports_output_vp_idx: bool,
}

fn try_create_executor(label: &str) -> Option<TestEnv> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry403 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_gs = vk_dev.supports_geometry_shader();
    let supports_multi_viewport = vk_dev.supports_multi_viewport();
    let supports_output_layer = vk_dev.supports_shader_output_layer();
    let supports_output_vp_idx = vk_dev.supports_shader_output_viewport_index();
    let supports_sample_rate_shading = vk_dev.supports_sample_rate_shading();
    eprintln!(
        "[entry403] {label}: adapter=`{}` vendor=0x{:04x} gs={} mv={} out_layer={} out_vp={} srs={}",
        info.device_name,
        info.vendor_id,
        supports_gs,
        supports_multi_viewport,
        supports_output_layer,
        supports_output_vp_idx,
        supports_sample_rate_shading,
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some(TestEnv {
        exec,
        cache_dir,
        info,
        supports_gs,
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
            is_depth: false,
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

fn point_clamp_sampler() -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
        filter: 0, // MIN_MAG_MIP_POINT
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

fn aligned_pitch(row_bytes: u32) -> u32 {
    row_bytes.div_ceil(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT) * D3D12_TEXTURE_DATA_PITCH_ALIGNMENT
}

fn pack_rgba8_rows(pixels: &[[u8; 4]], width: u32, height: u32, pitch: u32) -> Vec<u8> {
    let mut out = vec![0u8; (pitch * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let p = pixels[(y * width + x) as usize];
            let off = (y * pitch + x * 4) as usize;
            out[off..off + 4].copy_from_slice(&p);
        }
    }
    out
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

fn make_spv_header_and_emitters() -> (Vec<u32>, Vec<u32>) {
    (vec![0x0723_0203u32, 0x0001_0500, 0, 192, 0], Vec::new())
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

/// Handcrafted SPIR-V 1.5 compute shader writing distinct RGBA8 values to an
/// `RWTexture2DArray` (`Dim=2D, Arrayed=1, Sampled=2, Format=Rgba8`).
fn build_rw_tex2d_array_write_spirv() -> Vec<u32> {
    let (mut header, mut body) = make_spv_header_and_emitters();
    spv_emit(&mut body, 17, &[1]); // Capability Shader
    spv_emit(&mut body, 14, &[0, 1]); // Logical, GLSL450
    spv_emit_str(&mut body, 15, &[5, 1], "main", &[20, 21]); // GLCompute
    spv_emit(&mut body, 16, &[1, 17, 8, 8, 1]); // LocalSize 8x8x1

    spv_emit(&mut body, 71, &[20, 11, 28]); // BuiltIn GlobalInvocationId
    spv_emit(&mut body, 71, &[21, 34, 0]); // DescriptorSet 0
    spv_emit(&mut body, 71, &[21, 33, 0]); // Binding 0

    spv_emit(&mut body, 19, &[2]); // void
    spv_emit(&mut body, 21, &[4, 32, 0]); // u32
    spv_emit(&mut body, 22, &[5, 32]); // f32
    spv_emit(&mut body, 23, &[6, 4, 3]); // uvec3
    spv_emit(&mut body, 23, &[7, 5, 4]); // vec4
                                         // OpTypeImage: f32, Dim=2D(1), Depth=0, Arrayed=1, MS=0, Sampled=2, Format=Rgba8(4)
    spv_emit(&mut body, 25, &[8, 5, 1, 0, 1, 0, 2, 4]);
    spv_emit(&mut body, 32, &[9, 1, 6]); // ptr Input uvec3
    spv_emit(&mut body, 32, &[10, 0, 8]); // ptr UniformConstant image2DArray
    spv_emit(&mut body, 33, &[15, 2]); // fn() -> void

    spv_emit(&mut body, 59, &[9, 20, 1]); // GlobalInvocationId
    spv_emit(&mut body, 59, &[10, 21, 0]); // dst_arr

    spv_emit(&mut body, 43, &[4, 30, 23]); // 23u
    spv_emit(&mut body, 43, &[4, 31, 13]); // 13u
    spv_emit(&mut body, 43, &[4, 32, 37]); // 37u
    spv_emit(&mut body, 43, &[4, 33, 17]); // 17u
    spv_emit(&mut body, 43, &[4, 34, 150]); // 150u
    spv_emit(&mut body, 43, &[4, 35, 25]); // 25u
    spv_emit(&mut body, 43, &[5, 36, (1.0f32 / 255.0f32).to_bits()]);

    spv_emit(&mut body, 54, &[2, 1, 0, 15]);
    spv_emit(&mut body, 248, &[50]);
    spv_emit(&mut body, 61, &[6, 51, 20]); // dtid
    spv_emit(&mut body, 81, &[4, 52, 51, 0]); // x
    spv_emit(&mut body, 81, &[4, 53, 51, 1]); // y
    spv_emit(&mut body, 81, &[4, 54, 51, 2]); // slice

    // r = (x * 23 + slice * 17) / 255
    spv_emit(&mut body, 132, &[4, 60, 52, 30]);
    spv_emit(&mut body, 132, &[4, 61, 54, 33]);
    spv_emit(&mut body, 128, &[4, 62, 60, 61]);
    spv_emit(&mut body, 112, &[5, 63, 62]);
    spv_emit(&mut body, 133, &[5, 64, 63, 36]);
    // g = (y * 19 + slice * 57) / 255
    spv_emit(&mut body, 132, &[4, 65, 53, 31]);
    spv_emit(&mut body, 132, &[4, 66, 54, 32]);
    spv_emit(&mut body, 128, &[4, 67, 65, 66]);
    spv_emit(&mut body, 112, &[5, 68, 67]);
    spv_emit(&mut body, 133, &[5, 69, 68, 36]);
    // b = (slice * 57 + 17) / 255
    spv_emit(&mut body, 128, &[4, 70, 66, 33]);
    spv_emit(&mut body, 112, &[5, 71, 70]);
    spv_emit(&mut body, 133, &[5, 72, 71, 36]);
    // a = (150 + slice * 25) / 255
    spv_emit(&mut body, 132, &[4, 73, 54, 35]);
    spv_emit(&mut body, 128, &[4, 74, 34, 73]);
    spv_emit(&mut body, 112, &[5, 75, 74]);
    spv_emit(&mut body, 133, &[5, 76, 75, 36]);

    spv_emit(&mut body, 80, &[7, 77, 64, 69, 72, 76]); // vec4
    spv_emit(&mut body, 61, &[8, 78, 21]); // OpLoad image2DArray
    spv_emit(&mut body, 99, &[78, 51, 77]); // OpImageWrite
    spv_emit(&mut body, 253, &[]);
    spv_emit(&mut body, 56, &[]);

    header.extend_from_slice(&body);
    validate_spirv(&header).expect("RWTexture2DArray write SPIR-V valid");
    header
}

/// Handcrafted SPIR-V 1.5 compute shader reading back an `RWTexture2DArray`
/// (`OpImageRead`) and packing each RGBA8 texel into a `u32` storage buffer.
fn build_rw_tex2d_array_read_spirv() -> Vec<u32> {
    let (mut header, mut body) = make_spv_header_and_emitters();
    spv_emit(&mut body, 17, &[1]); // Capability Shader
    spv_emit(&mut body, 14, &[0, 1]); // Logical, GLSL450
    spv_emit_str(&mut body, 15, &[5, 1], "main", &[20, 21, 22]); // GLCompute
    spv_emit(&mut body, 16, &[1, 17, 8, 8, 1]); // LocalSize 8x8x1

    spv_emit(&mut body, 71, &[20, 11, 28]); // BuiltIn GlobalInvocationId
    spv_emit(&mut body, 71, &[21, 34, 0]);
    spv_emit(&mut body, 71, &[21, 33, 0]); // Binding 0: RWTexture2DArray
    spv_emit(&mut body, 71, &[22, 34, 0]);
    spv_emit(&mut body, 71, &[22, 33, 1]); // Binding 1: StorageBuffer
    spv_emit(&mut body, 71, &[12, 6, 4]); // ArrayStride 4
    spv_emit(&mut body, 71, &[13, 2]); // Block
    spv_emit(&mut body, 72, &[13, 0, 35, 0]); // Offset 0

    spv_emit(&mut body, 19, &[2]); // void
    spv_emit(&mut body, 21, &[4, 32, 0]); // u32
    spv_emit(&mut body, 22, &[5, 32]); // f32
    spv_emit(&mut body, 23, &[6, 4, 3]); // uvec3
    spv_emit(&mut body, 23, &[7, 5, 4]); // vec4
    spv_emit(&mut body, 25, &[8, 5, 1, 0, 1, 0, 2, 4]); // image2DArray Rgba8
    spv_emit(&mut body, 32, &[9, 1, 6]); // ptr Input uvec3
    spv_emit(&mut body, 32, &[10, 0, 8]); // ptr UniformConstant image2DArray
    spv_emit(&mut body, 29, &[12, 4]); // RuntimeArray u32
    spv_emit(&mut body, 30, &[13, 12]); // struct { u32[] }
    spv_emit(&mut body, 32, &[14, 12, 13]); // ptr StorageBuffer struct
    spv_emit(&mut body, 32, &[16, 12, 4]); // ptr StorageBuffer u32
    spv_emit(&mut body, 33, &[15, 2]); // fn() -> void

    spv_emit(&mut body, 59, &[9, 20, 1]);
    spv_emit(&mut body, 59, &[10, 21, 0]);
    spv_emit(&mut body, 59, &[14, 22, 12]); // StorageBuffer

    spv_emit(&mut body, 43, &[4, 30, 0]); // 0u
    spv_emit(&mut body, 43, &[4, 31, 8]); // 8u (width/shift)
    spv_emit(&mut body, 43, &[4, 32, 16]); // 16u
    spv_emit(&mut body, 43, &[4, 33, 24]); // 24u
    spv_emit(&mut body, 43, &[4, 34, 64]); // 64u (slice stride)
    spv_emit(&mut body, 43, &[5, 35, 255.0f32.to_bits()]);
    spv_emit(&mut body, 43, &[5, 36, 0.5f32.to_bits()]);

    spv_emit(&mut body, 54, &[2, 1, 0, 15]);
    spv_emit(&mut body, 248, &[50]);
    spv_emit(&mut body, 61, &[6, 51, 20]); // dtid
    spv_emit(&mut body, 81, &[4, 52, 51, 0]); // x
    spv_emit(&mut body, 81, &[4, 53, 51, 1]); // y
    spv_emit(&mut body, 81, &[4, 54, 51, 2]); // slice
    spv_emit(&mut body, 61, &[8, 55, 21]); // img
    spv_emit(&mut body, 98, &[7, 56, 55, 51]); // OpImageRead vec4

    let mut chan_ids = [0u32; 4];
    for c in 0..4u32 {
        let base = 60 + c * 4;
        spv_emit(&mut body, 81, &[5, base, 56, c]);
        spv_emit(&mut body, 133, &[5, base + 1, base, 35]);
        spv_emit(&mut body, 129, &[5, base + 2, base + 1, 36]);
        spv_emit(&mut body, 109, &[4, base + 3, base + 2]);
        chan_ids[c as usize] = base + 3;
    }
    spv_emit(&mut body, 196, &[4, 80, chan_ids[1], 31]); // g << 8
    spv_emit(&mut body, 196, &[4, 81, chan_ids[2], 32]); // b << 16
    spv_emit(&mut body, 196, &[4, 82, chan_ids[3], 33]); // a << 24
    spv_emit(&mut body, 197, &[4, 83, chan_ids[0], 80]); // r | g
    spv_emit(&mut body, 197, &[4, 84, 83, 81]); // | b
    spv_emit(&mut body, 197, &[4, 85, 84, 82]); // | a

    // idx = slice * 64 + y * 8 + x
    spv_emit(&mut body, 132, &[4, 90, 54, 34]);
    spv_emit(&mut body, 132, &[4, 91, 53, 31]);
    spv_emit(&mut body, 128, &[4, 92, 90, 91]);
    spv_emit(&mut body, 128, &[4, 93, 92, 52]);
    spv_emit(&mut body, 65, &[16, 94, 22, 30, 93]);
    spv_emit(&mut body, 62, &[94, 85]);
    spv_emit(&mut body, 253, &[]);
    spv_emit(&mut body, 56, &[]);

    header.extend_from_slice(&body);
    validate_spirv(&header).expect("RWTexture2DArray read SPIR-V valid");
    header
}

/// Handcrafted SPIR-V 1.5 compute shader writing distinct RGBA8 voxels into an
/// `RWTexture3D` (`Dim=3D, Arrayed=0, Sampled=2, Format=Rgba8`).
fn build_rw_tex3d_write_spirv() -> Vec<u32> {
    let (mut header, mut body) = make_spv_header_and_emitters();
    spv_emit(&mut body, 17, &[1]); // Capability Shader
    spv_emit(&mut body, 14, &[0, 1]); // Logical, GLSL450
    spv_emit_str(&mut body, 15, &[5, 1], "main", &[20, 21]); // GLCompute
    spv_emit(&mut body, 16, &[1, 17, 4, 4, 4]); // LocalSize 4x4x4

    spv_emit(&mut body, 71, &[20, 11, 28]); // BuiltIn GlobalInvocationId
    spv_emit(&mut body, 71, &[21, 34, 0]);
    spv_emit(&mut body, 71, &[21, 33, 0]); // Binding 0

    spv_emit(&mut body, 19, &[2]); // void
    spv_emit(&mut body, 21, &[4, 32, 0]); // u32
    spv_emit(&mut body, 22, &[5, 32]); // f32
    spv_emit(&mut body, 23, &[6, 4, 3]); // uvec3
    spv_emit(&mut body, 23, &[7, 5, 4]); // vec4
                                         // OpTypeImage: f32, Dim=3D(2), Depth=0, Arrayed=0, MS=0, Sampled=2, Format=Rgba8(4)
    spv_emit(&mut body, 25, &[8, 5, 2, 0, 0, 0, 2, 4]);
    spv_emit(&mut body, 32, &[9, 1, 6]);
    spv_emit(&mut body, 32, &[10, 0, 8]);
    spv_emit(&mut body, 33, &[15, 2]);

    spv_emit(&mut body, 59, &[9, 20, 1]);
    spv_emit(&mut body, 59, &[10, 21, 0]);

    spv_emit(&mut body, 43, &[4, 30, 51]); // 51u
    spv_emit(&mut body, 43, &[4, 31, 47]); // 47u
    spv_emit(&mut body, 43, &[4, 32, 61]); // 61u
    spv_emit(&mut body, 43, &[4, 33, 13]); // 13u
    spv_emit(&mut body, 43, &[4, 34, 29]); // 29u
    spv_emit(&mut body, 43, &[4, 35, 190]); // 190u
    spv_emit(&mut body, 43, &[4, 36, 15]); // 15u
    spv_emit(&mut body, 43, &[5, 37, (1.0f32 / 255.0f32).to_bits()]);

    spv_emit(&mut body, 54, &[2, 1, 0, 15]);
    spv_emit(&mut body, 248, &[50]);
    spv_emit(&mut body, 61, &[6, 51, 20]);
    spv_emit(&mut body, 81, &[4, 52, 51, 0]); // x
    spv_emit(&mut body, 81, &[4, 53, 51, 1]); // y
    spv_emit(&mut body, 81, &[4, 54, 51, 2]); // z

    // r = (x * 51 + z * 13) / 255
    spv_emit(&mut body, 132, &[4, 60, 52, 30]);
    spv_emit(&mut body, 132, &[4, 61, 54, 33]);
    spv_emit(&mut body, 128, &[4, 62, 60, 61]);
    spv_emit(&mut body, 112, &[5, 63, 62]);
    spv_emit(&mut body, 133, &[5, 64, 63, 37]);
    // g = (y * 47 + 29) / 255
    spv_emit(&mut body, 132, &[4, 65, 53, 31]);
    spv_emit(&mut body, 128, &[4, 66, 65, 34]);
    spv_emit(&mut body, 112, &[5, 67, 66]);
    spv_emit(&mut body, 133, &[5, 68, 67, 37]);
    // b = (z * 61 + 13) / 255
    spv_emit(&mut body, 132, &[4, 69, 54, 32]);
    spv_emit(&mut body, 128, &[4, 70, 69, 33]);
    spv_emit(&mut body, 112, &[5, 71, 70]);
    spv_emit(&mut body, 133, &[5, 72, 71, 37]);
    // a = (190 + z * 15) / 255
    spv_emit(&mut body, 132, &[4, 73, 54, 36]);
    spv_emit(&mut body, 128, &[4, 74, 35, 73]);
    spv_emit(&mut body, 112, &[5, 75, 74]);
    spv_emit(&mut body, 133, &[5, 76, 75, 37]);

    spv_emit(&mut body, 80, &[7, 77, 64, 68, 72, 76]);
    spv_emit(&mut body, 61, &[8, 78, 21]);
    spv_emit(&mut body, 99, &[78, 51, 77]);
    spv_emit(&mut body, 253, &[]);
    spv_emit(&mut body, 56, &[]);

    header.extend_from_slice(&body);
    validate_spirv(&header).expect("RWTexture3D write SPIR-V valid");
    header
}

/// Handcrafted SPIR-V 1.5 compute shader reading back an `RWTexture3D` (4x4x4)
/// via `OpImageRead` and packing each voxel into a `u32` storage buffer.
fn build_rw_tex3d_read_spirv() -> Vec<u32> {
    let (mut header, mut body) = make_spv_header_and_emitters();
    spv_emit(&mut body, 17, &[1]); // Capability Shader
    spv_emit(&mut body, 14, &[0, 1]); // Logical, GLSL450
    spv_emit_str(&mut body, 15, &[5, 1], "main", &[20, 21, 22]); // GLCompute
    spv_emit(&mut body, 16, &[1, 17, 4, 4, 4]); // LocalSize 4x4x4

    spv_emit(&mut body, 71, &[20, 11, 28]);
    spv_emit(&mut body, 71, &[21, 34, 0]);
    spv_emit(&mut body, 71, &[21, 33, 0]);
    spv_emit(&mut body, 71, &[22, 34, 0]);
    spv_emit(&mut body, 71, &[22, 33, 1]);
    spv_emit(&mut body, 71, &[12, 6, 4]);
    spv_emit(&mut body, 71, &[13, 2]);
    spv_emit(&mut body, 72, &[13, 0, 35, 0]);

    spv_emit(&mut body, 19, &[2]);
    spv_emit(&mut body, 21, &[4, 32, 0]);
    spv_emit(&mut body, 22, &[5, 32]);
    spv_emit(&mut body, 23, &[6, 4, 3]);
    spv_emit(&mut body, 23, &[7, 5, 4]);
    spv_emit(&mut body, 25, &[8, 5, 2, 0, 0, 0, 2, 4]); // image3D Rgba8
    spv_emit(&mut body, 32, &[9, 1, 6]);
    spv_emit(&mut body, 32, &[10, 0, 8]);
    spv_emit(&mut body, 29, &[12, 4]);
    spv_emit(&mut body, 30, &[13, 12]);
    spv_emit(&mut body, 32, &[14, 12, 13]);
    spv_emit(&mut body, 32, &[16, 12, 4]);
    spv_emit(&mut body, 33, &[15, 2]);

    spv_emit(&mut body, 59, &[9, 20, 1]);
    spv_emit(&mut body, 59, &[10, 21, 0]);
    spv_emit(&mut body, 59, &[14, 22, 12]);

    spv_emit(&mut body, 43, &[4, 30, 0]);
    spv_emit(&mut body, 43, &[4, 31, 8]);
    spv_emit(&mut body, 43, &[4, 32, 16]);
    spv_emit(&mut body, 43, &[4, 33, 24]);
    spv_emit(&mut body, 43, &[4, 34, 4]); // row stride
    spv_emit(&mut body, 43, &[5, 35, 255.0f32.to_bits()]);
    spv_emit(&mut body, 43, &[5, 36, 0.5f32.to_bits()]);

    spv_emit(&mut body, 54, &[2, 1, 0, 15]);
    spv_emit(&mut body, 248, &[50]);
    spv_emit(&mut body, 61, &[6, 51, 20]);
    spv_emit(&mut body, 81, &[4, 52, 51, 0]); // x
    spv_emit(&mut body, 81, &[4, 53, 51, 1]); // y
    spv_emit(&mut body, 81, &[4, 54, 51, 2]); // z
    spv_emit(&mut body, 61, &[8, 55, 21]);
    spv_emit(&mut body, 98, &[7, 56, 55, 51]); // OpImageRead

    let mut chan_ids = [0u32; 4];
    for c in 0..4u32 {
        let base = 60 + c * 4;
        spv_emit(&mut body, 81, &[5, base, 56, c]);
        spv_emit(&mut body, 133, &[5, base + 1, base, 35]);
        spv_emit(&mut body, 129, &[5, base + 2, base + 1, 36]);
        spv_emit(&mut body, 109, &[4, base + 3, base + 2]);
        chan_ids[c as usize] = base + 3;
    }
    spv_emit(&mut body, 196, &[4, 80, chan_ids[1], 31]);
    spv_emit(&mut body, 196, &[4, 81, chan_ids[2], 32]);
    spv_emit(&mut body, 196, &[4, 82, chan_ids[3], 33]);
    spv_emit(&mut body, 197, &[4, 83, chan_ids[0], 80]);
    spv_emit(&mut body, 197, &[4, 84, 83, 81]);
    spv_emit(&mut body, 197, &[4, 85, 84, 82]);

    // idx = z * 16 + y * 4 + x
    spv_emit(&mut body, 132, &[4, 90, 54, 32]);
    spv_emit(&mut body, 132, &[4, 91, 53, 34]);
    spv_emit(&mut body, 128, &[4, 92, 90, 91]);
    spv_emit(&mut body, 128, &[4, 93, 92, 52]);
    spv_emit(&mut body, 65, &[16, 94, 22, 30, 93]);
    spv_emit(&mut body, 62, &[94, 85]);
    spv_emit(&mut body, 253, &[]);
    spv_emit(&mut body, 56, &[]);

    header.extend_from_slice(&body);
    validate_spirv(&header).expect("RWTexture3D read SPIR-V valid");
    header
}

/// Handcrafted SPIR-V 1.5 vertex shader emitting `BuiltIn Layer` (`SV_RenderTargetArrayIndex`)
/// directly from VS (no Geometry Shader), exercising Vulkan 1.2 `shaderOutputLayer`.
fn build_vs_direct_layered_spirv() -> Vec<u32> {
    let (mut header, mut body) = make_spv_header_and_emitters();
    spv_emit(&mut body, 17, &[1]); // Capability Shader
    spv_emit(&mut body, 17, &[69]); // Capability ShaderLayer
    spv_emit(&mut body, 14, &[0, 1]); // Logical, GLSL450
                                      // EntryPoint Vertex %1 "main" %20 %21 %22 %23 %24
    spv_emit_str(&mut body, 15, &[0, 1], "main", &[20, 21, 22, 23, 24]);

    spv_emit(&mut body, 71, &[20, 11, 42]); // BuiltIn VertexIndex
    spv_emit(&mut body, 71, &[21, 11, 43]); // BuiltIn InstanceIndex
    spv_emit(&mut body, 71, &[22, 11, 0]); // BuiltIn Position
    spv_emit(&mut body, 71, &[23, 11, 9]); // BuiltIn Layer
    spv_emit(&mut body, 71, &[24, 30, 0]); // Location 0 (color)
    spv_emit(&mut body, 71, &[24, 14]); // Flat

    spv_emit(&mut body, 19, &[2]); // void
    spv_emit(&mut body, 21, &[4, 32, 1]); // i32
    spv_emit(&mut body, 22, &[5, 32]); // f32
    spv_emit(&mut body, 23, &[6, 5, 4]); // vec4
    spv_emit(&mut body, 32, &[7, 1, 4]); // ptr Input i32
    spv_emit(&mut body, 32, &[8, 3, 6]); // ptr Output vec4
    spv_emit(&mut body, 32, &[9, 3, 4]); // ptr Output i32
    spv_emit(&mut body, 33, &[10, 2]); // fn() -> void

    spv_emit(&mut body, 59, &[7, 20, 1]); // VertexIndex
    spv_emit(&mut body, 59, &[7, 21, 1]); // InstanceIndex
    spv_emit(&mut body, 59, &[8, 22, 3]); // Position
    spv_emit(&mut body, 59, &[9, 23, 3]); // Layer
    spv_emit(&mut body, 59, &[8, 24, 3]); // out_col

    spv_emit(&mut body, 43, &[4, 30, 0]); // 0i
    spv_emit(&mut body, 43, &[4, 31, 1]); // 1i
    spv_emit(&mut body, 43, &[4, 32, 2]); // 2i
    spv_emit(&mut body, 43, &[5, 33, 0.0f32.to_bits()]);
    spv_emit(&mut body, 43, &[5, 34, 1.0f32.to_bits()]);
    spv_emit(&mut body, 43, &[5, 35, 2.0f32.to_bits()]);
    spv_emit(&mut body, 43, &[5, 37, 0.25f32.to_bits()]);
    spv_emit(&mut body, 43, &[5, 38, 0.20f32.to_bits()]);
    spv_emit(&mut body, 43, &[5, 39, 0.15f32.to_bits()]);

    spv_emit(&mut body, 54, &[2, 1, 0, 10]);
    spv_emit(&mut body, 248, &[50]);
    spv_emit(&mut body, 61, &[4, 51, 20]); // vid
    spv_emit(&mut body, 61, &[4, 52, 21]); // iid
                                           // u = ((vid << 1) & 2) * 2.0 - 1.0
    spv_emit(&mut body, 196, &[4, 53, 51, 31]);
    spv_emit(&mut body, 199, &[4, 54, 53, 32]);
    spv_emit(&mut body, 111, &[5, 55, 54]);
    spv_emit(&mut body, 133, &[5, 56, 55, 35]);
    spv_emit(&mut body, 131, &[5, 57, 56, 34]);
    // v = (vid & 2) * 2.0 - 1.0
    spv_emit(&mut body, 199, &[4, 58, 51, 32]);
    spv_emit(&mut body, 111, &[5, 59, 58]);
    spv_emit(&mut body, 133, &[5, 60, 59, 35]);
    spv_emit(&mut body, 131, &[5, 61, 60, 34]);
    spv_emit(&mut body, 80, &[6, 62, 57, 61, 33, 34]);
    spv_emit(&mut body, 62, &[22, 62]);
    spv_emit(&mut body, 62, &[23, 52]); // Layer = iid

    // col = vec4(0.15 + iid*0.20, 1.0 - iid*0.20, iid*0.25, 1.0)
    spv_emit(&mut body, 111, &[5, 70, 52]);
    spv_emit(&mut body, 133, &[5, 71, 70, 38]);
    spv_emit(&mut body, 129, &[5, 72, 39, 71]);
    spv_emit(&mut body, 131, &[5, 73, 34, 71]);
    spv_emit(&mut body, 133, &[5, 74, 70, 37]);
    spv_emit(&mut body, 80, &[6, 75, 72, 73, 74, 34]);
    spv_emit(&mut body, 62, &[24, 75]);
    spv_emit(&mut body, 253, &[]);
    spv_emit(&mut body, 56, &[]);

    header.extend_from_slice(&body);
    validate_spirv(&header).expect("VS direct ShaderLayer SPIR-V valid");
    header
}

fn build_flat_color_ps_spirv() -> Vec<u32> {
    let (mut header, mut body) = make_spv_header_and_emitters();
    spv_emit(&mut body, 17, &[1]); // Capability Shader
    spv_emit(&mut body, 14, &[0, 1]); // Logical, GLSL450
    spv_emit_str(&mut body, 15, &[4, 1], "main", &[20, 21]); // Fragment
    spv_emit(&mut body, 16, &[1, 7]); // OriginUpperLeft

    spv_emit(&mut body, 71, &[20, 30, 0]);
    spv_emit(&mut body, 71, &[20, 14]); // Flat
    spv_emit(&mut body, 71, &[21, 30, 0]);

    spv_emit(&mut body, 19, &[2]);
    spv_emit(&mut body, 22, &[5, 32]);
    spv_emit(&mut body, 23, &[6, 5, 4]);
    spv_emit(&mut body, 32, &[7, 1, 6]);
    spv_emit(&mut body, 32, &[8, 3, 6]);
    spv_emit(&mut body, 33, &[10, 2]);

    spv_emit(&mut body, 59, &[7, 20, 1]);
    spv_emit(&mut body, 59, &[8, 21, 3]);

    spv_emit(&mut body, 54, &[2, 1, 0, 10]);
    spv_emit(&mut body, 248, &[50]);
    spv_emit(&mut body, 61, &[6, 51, 20]);
    spv_emit(&mut body, 62, &[21, 51]);
    spv_emit(&mut body, 253, &[]);
    spv_emit(&mut body, 56, &[]);

    header.extend_from_slice(&body);
    validate_spirv(&header).expect("flat color PS SPIR-V valid");
    header
}

#[test]
fn entry403_unmodified_dear_imgui_v1919_dx11_textured_quad_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("imgui_dx11") else {
        return;
    };

    let (vs_spv, vs_binds) = compile_hlsl("imgui_dx11_vs.hlsl", IMGUI_DX11_VS, "vs_4_0");
    let (ps_spv, ps_binds) = compile_hlsl("imgui_dx11_ps.hlsl", IMGUI_DX11_PS, "ps_4_0");

    let b0_slot = find_binding(&vs_binds, DxbcBindingKind::ConstantBuffer, 0);
    let t0_slot = find_binding(&ps_binds, DxbcBindingKind::TextureSrv, 0);
    let s0_slot = find_binding(&ps_binds, DxbcBindingKind::Sampler, 0);

    let vs_exec = to_exec_bindings(&vs_binds);
    let ps_exec = to_exec_bindings(&ps_binds);
    let merged = merge_bindings(&[&vs_exec, &ps_exec]);

    const W: u32 = 16;
    const H: u32 = 16;
    const TW: u32 = 4;
    const TH: u32 = 4;
    let tex_pitch = aligned_pitch(TW * 4);
    let rt_pitch = aligned_pitch(W * 4);

    // 4x4 texture with 4 distinct 2x2 quadrants.
    let q00 = [255u8, 64, 64, 255]; // top-left
    let q10 = [64u8, 255, 64, 255]; // top-right
    let q01 = [64u8, 64, 255, 255]; // bottom-left
    let q11 = [255u8, 255, 64, 255]; // bottom-right
    let mut tex_px = Vec::with_capacity((TW * TH) as usize);
    for y in 0..TH {
        for x in 0..TW {
            tex_px.push(match (x >= 2, y >= 2) {
                (false, false) => q00,
                (true, false) => q10,
                (false, true) => q01,
                (true, true) => q11,
            });
        }
    }
    let tex_bytes = pack_rgba8_rows(&tex_px, TW, TH, tex_pitch);

    // ImGui ortho projection mapping (0..16, 0..16) -> NDC (-1..1, +1..-1).
    let l = 0.0f32;
    let r = W as f32;
    let t = 0.0f32;
    let b = H as f32;
    // Column-major HLSL mul(ProjectionMatrix, v) expects columns sequentially.
    let ortho: [f32; 16] = [
        2.0 / (r - l),
        0.0,
        0.0,
        0.0,
        0.0,
        2.0 / (t - b),
        0.0,
        0.0,
        0.0,
        0.0,
        0.5,
        0.0,
        (r + l) / (l - r),
        (t + b) / (b - t),
        0.5,
        1.0,
    ];
    let mut cb_bytes = vec![0u8; 256];
    for (i, &val) in ortho.iter().enumerate() {
        cb_bytes[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
    }

    // ImGui vertex layout: float2 pos (0), float4 col (8), float2 uv (24), stride 32.
    let tint = [0.5f32, 1.0f32, 0.5f32, 1.0f32];
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ImGuiVtx {
        pos: [f32; 2],
        col: [f32; 4],
        uv: [f32; 2],
    }
    let verts = [
        ImGuiVtx {
            pos: [0.0, 0.0],
            col: tint,
            uv: [0.0, 0.0],
        },
        ImGuiVtx {
            pos: [W as f32, 0.0],
            col: tint,
            uv: [1.0, 0.0],
        },
        ImGuiVtx {
            pos: [W as f32, H as f32],
            col: tint,
            uv: [1.0, 1.0],
        },
        ImGuiVtx {
            pos: [0.0, H as f32],
            col: tint,
            uv: [0.0, 1.0],
        },
    ];
    let mut vb_bytes = Vec::with_capacity(std::mem::size_of_val(&verts));
    for v in &verts {
        for elem in v.pos.iter().chain(&v.col).chain(&v.uv) {
            vb_bytes.extend_from_slice(&elem.to_le_bytes());
        }
    }
    let indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
    let mut ib_bytes = Vec::with_capacity(24);
    for idx in indices {
        ib_bytes.extend_from_slice(&idx.to_le_bytes());
    }

    let id_tex = 403_1001;
    let id_rtv = 403_1002;
    let id_upload = 403_1003;
    let id_cb = 403_1004;
    let id_vb = 403_1005;
    let id_ib = 403_1006;
    let id_rb = 403_1007;

    let resources = [
        tex_spec(
            id_tex,
            3,
            TW,
            TH,
            1,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
        ),
        tex_spec(id_rtv, 3, W, H, 1, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        buf_spec(id_upload, tex_bytes.len() as u64, true, false),
        buf_spec(id_cb, 256, true, false),
        buf_spec(id_vb, vb_bytes.len() as u64, true, false),
        buf_spec(id_ib, ib_bytes.len() as u64, true, false),
        buf_spec(id_rb, u64::from(rt_pitch * H), false, true),
    ];

    let mut pso = base_gfx_pso(
        101,
        vs_spv,
        Some(ps_spv),
        merged,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    pso.vs_inputs = vec![
        ("POSITION".to_owned(), 0, 0),
        ("COLOR".to_owned(), 0, 1),
        ("TEXCOORD".to_owned(), 0, 2),
    ];
    pso.input_elements = vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "COLOR".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 8,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "TEXCOORD".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 24,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];

    let cmds = [
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: id_tex,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: id_upload,
            src_offset: 0,
            row_pitch: tex_pitch,
            width: TW,
            height: TH,
            depth: 1,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rtv,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_rtv, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(id_vb, 0, 32)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((id_ib, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: 101,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b0_slot,
                    kind: 0,
                    stages: SHADER_STAGE_ALL_GFX,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: id_cb,
                        offset: 0,
                        size: 256,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: t0_slot,
                    kind: 1,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: id_tex,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: s0_slot,
                    kind: 3,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: point_clamp_sampler(),
                },
            ],
            index_count: 6,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: W,
            height: H,
            src_tex_id: id_rtv,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = env
        .exec
        .execute_batch(
            &resources,
            &[
                (id_upload, &tex_bytes),
                (id_cb, &cb_bytes),
                (id_vb, &vb_bytes),
                (id_ib, &ib_bytes),
            ],
            &[(id_rb, (rt_pitch * H) as usize)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute imgui quad");

    let out = find_rb(&res.readback_buffers, id_rb);
    let tint_fn = |p: [u8; 4]| -> [u8; 4] {
        [
            u16::from(p[0]).div_ceil(2) as u8,
            p[1],
            u16::from(p[2]).div_ceil(2) as u8,
            p[3],
        ]
    };
    let checks = [
        ("q00", 3, 3, tint_fn(q00)),
        ("q10", 12, 3, tint_fn(q10)),
        ("q01", 3, 12, tint_fn(q01)),
        ("q11", 12, 12, tint_fn(q11)),
    ];
    for (name, x, y, exp) in checks {
        let got = read_rgba8_pixel(out, rt_pitch, x, y);
        assert_rgba_near(&format!("imgui {name}"), got, exp, 2);
    }
    eprintln!(
        "[entry403 PASS] unmodified Dear ImGui v1.91.9 DX11 VS/PS on `{}`",
        env.info.device_name
    );
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

#[test]
fn entry403_legacy_sampler_2d_cube_3d_tex_intrinsics_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("legacy_tex") else {
        return;
    };

    let ps_hlsl = r#"
sampler2D   s2d   : register(s0);
samplerCUBE sCube : register(s1);
sampler3D   s3d   : register(s2);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 main(PsIn input) : SV_Target {
    int x = int(input.pos.x);
    if (x < 4) {
        return tex2D(s2d, float2(0.25, 0.25));
    } else if (x < 8) {
        return tex2Dlod(s2d, float4(0.5, 0.5, 0.0, 1.0));
    } else if (x < 12) {
        int y = int(input.pos.y);
        float3 dir = (y < 2) ? float3(1.0, 0.0, 0.0) :
                     (y < 4) ? float3(-1.0, 0.0, 0.0) :
                               float3(0.0, 1.0, 0.0);
        return texCUBE(sCube, dir);
    } else {
        int y = int(input.pos.y);
        float z = (y < 2) ? 0.125 : (y < 4) ? 0.375 : 0.625;
        return tex3D(s3d, float3(0.5, 0.5, z));
    }
}
"#;
    let (vs_spv, vs_binds) = compile_hlsl("legacy_tex_vs.hlsl", FULLSCREEN_TRI_VS, "vs_5_0");
    let (ps_spv, ps_binds) = compile_hlsl("legacy_tex_ps.hlsl", ps_hlsl, "ps_5_0");
    eprintln!("[entry403] legacy_tex ps bindings = {ps_binds:?}");

    let t_s2d = find_binding(&ps_binds, DxbcBindingKind::TextureSrv, 0);
    let t_cube = find_binding(&ps_binds, DxbcBindingKind::TextureSrv, 1);
    let t_3d = find_binding(&ps_binds, DxbcBindingKind::TextureSrv, 2);
    let s_s2d = find_binding(&ps_binds, DxbcBindingKind::Sampler, 0);
    let s_cube = find_binding(&ps_binds, DxbcBindingKind::Sampler, 1);
    let s_3d = find_binding(&ps_binds, DxbcBindingKind::Sampler, 2);

    let vs_exec = to_exec_bindings(&vs_binds);
    let ps_exec = to_exec_bindings(&ps_binds);
    let merged = merge_bindings(&[&vs_exec, &ps_exec]);

    const W: u32 = 16;
    const H: u32 = 6;
    let rt_pitch = aligned_pitch(W * 4);
    let pitch_2d = aligned_pitch(4 * 4);

    let c_2d_m0 = [20u8, 220, 40, 255];
    let c_2d_m1 = [240u8, 120, 10, 255];
    let m0_bytes = pack_rgba8_rows(&[c_2d_m0; 16], 4, 4, pitch_2d);
    let m1_bytes = pack_rgba8_rows(&[c_2d_m1; 4], 2, 2, pitch_2d);

    let cube_faces: [[u8; 4]; 6] = [
        [255, 16, 16, 255],  // +X
        [16, 255, 16, 255],  // -X
        [16, 16, 255, 255],  // +Y
        [255, 255, 16, 255], // -Y
        [255, 16, 255, 255], // +Z
        [16, 255, 255, 255], // -Z
    ];
    let mut cube_bytes = Vec::new();
    for face in cube_faces {
        cube_bytes.extend_from_slice(&pack_rgba8_rows(&[face; 4], 2, 2, pitch_2d));
    }
    let cube_face_stride = u64::from(pitch_2d * 2);

    let vol_slices: [[u8; 4]; 4] = [
        [100, 20, 200, 255],
        [40, 180, 120, 255],
        [220, 160, 30, 255],
        [80, 80, 80, 255],
    ];
    let mut vol_bytes = Vec::new();
    for slice in vol_slices {
        vol_bytes.extend_from_slice(&pack_rgba8_rows(&[slice; 4], 2, 2, pitch_2d));
    }
    let vol_slice_stride = u64::from(pitch_2d * 2);

    let id_t2d = 403_2001;
    let id_tcube = 403_2002;
    let id_t3d = 403_2003;
    let id_rtv = 403_2004;
    let id_up2d_m0 = 403_2005;
    let id_up2d_m1 = 403_2006;
    let id_up_cube = 403_2007;
    let id_up_vol = 403_2008;
    let id_rb = 403_2009;

    let resources = [
        tex_spec(id_t2d, 3, 4, 4, 1, 2, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false),
        tex_spec(
            id_tcube,
            3,
            2,
            2,
            6,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
        ),
        tex_spec(id_t3d, 4, 2, 2, 4, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false),
        tex_spec(id_rtv, 3, W, H, 1, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        buf_spec(id_up2d_m0, m0_bytes.len() as u64, true, false),
        buf_spec(id_up2d_m1, m1_bytes.len() as u64, true, false),
        buf_spec(id_up_cube, cube_bytes.len() as u64, true, false),
        buf_spec(id_up_vol, vol_bytes.len() as u64, true, false),
        buf_spec(id_rb, u64::from(rt_pitch * H), false, true),
    ];

    let pso = base_gfx_pso(
        201,
        vs_spv,
        Some(ps_spv),
        merged,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let mut cmds = vec![
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: id_t2d,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: id_up2d_m0,
            src_offset: 0,
            row_pitch: pitch_2d,
            width: 4,
            height: 4,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: id_t2d,
            dst_mip: 1,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: id_up2d_m1,
            src_offset: 0,
            row_pitch: pitch_2d,
            width: 2,
            height: 2,
            depth: 1,
        },
    ];
    for f in 0..6u32 {
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: id_tcube,
            dst_mip: 0,
            dst_array_slice: f,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: id_up_cube,
            src_offset: u64::from(f) * cube_face_stride,
            row_pitch: pitch_2d,
            width: 2,
            height: 2,
            depth: 1,
        });
    }
    for z in 0..4u32 {
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: id_t3d,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: z,
            src_buf_id: id_up_vol,
            src_offset: u64::from(z) * vol_slice_stride,
            row_pitch: pitch_2d,
            width: 2,
            height: 2,
            depth: 1,
        });
    }
    cmds.extend([
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rtv,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_rtv, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 201,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: t_s2d,
                    kind: 1,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: id_t2d,
                        most_detailed_mip: 0,
                        mip_levels: 2,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: t_cube,
                    kind: 1,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: id_tcube,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 6,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: t_3d,
                    kind: 1,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: id_t3d,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE3D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: s_s2d,
                    kind: 3,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: point_clamp_sampler(),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: s_cube,
                    kind: 3,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: point_clamp_sampler(),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: s_3d,
                    kind: 3,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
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
            width: W,
            height: H,
            src_tex_id: id_rtv,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let res = env
        .exec
        .execute_batch(
            &resources,
            &[
                (id_up2d_m0, &m0_bytes),
                (id_up2d_m1, &m1_bytes),
                (id_up_cube, &cube_bytes),
                (id_up_vol, &vol_bytes),
            ],
            &[(id_rb, (rt_pitch * H) as usize)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute legacy_tex");

    let out = find_rb(&res.readback_buffers, id_rb);
    assert_rgba_near(
        "tex2D mip0",
        read_rgba8_pixel(out, rt_pitch, 1, 2),
        c_2d_m0,
        1,
    );
    assert_rgba_near(
        "tex2Dlod mip1",
        read_rgba8_pixel(out, rt_pitch, 5, 2),
        c_2d_m1,
        1,
    );
    assert_rgba_near(
        "texCUBE +X",
        read_rgba8_pixel(out, rt_pitch, 9, 0),
        cube_faces[0],
        1,
    );
    assert_rgba_near(
        "texCUBE -X",
        read_rgba8_pixel(out, rt_pitch, 9, 2),
        cube_faces[1],
        1,
    );
    assert_rgba_near(
        "texCUBE +Y",
        read_rgba8_pixel(out, rt_pitch, 9, 4),
        cube_faces[2],
        1,
    );
    assert_rgba_near(
        "tex3D z=0",
        read_rgba8_pixel(out, rt_pitch, 13, 0),
        vol_slices[0],
        1,
    );
    assert_rgba_near(
        "tex3D z=1",
        read_rgba8_pixel(out, rt_pitch, 13, 2),
        vol_slices[1],
        1,
    );
    assert_rgba_near(
        "tex3D z=2",
        read_rgba8_pixel(out, rt_pitch, 13, 4),
        vol_slices[2],
        1,
    );

    eprintln!(
        "[entry403 PASS] legacy sampler2D/tex2D/tex2Dlod + samplerCUBE/texCUBE + sampler3D/tex3D on `{}`",
        env.info.device_name
    );
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

#[test]
fn entry403_layered_rt_array4_and_cubemap6_single_draw_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("layered_rt") else {
        return;
    };
    if !env.supports_gs {
        eprintln!("[entry403 skip] layered_rt: adapter lacks geometryShader");
        let _ = std::fs::remove_dir_all(&env.cache_dir);
        return;
    }

    let pt_vs = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    return float4(0.0, 0.0, 0.0, 1.0);
}
"#;
    let gs_array4 = r#"
struct GsIn {
    float4 pos : SV_Position;
};
struct GsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
    uint rt_idx : SV_RenderTargetArrayIndex;
};
[maxvertexcount(12)]
void main(point GsIn inp[1], inout TriangleStream<GsOut> stream) {
    float4 cols[4];
    cols[0] = float4(1.0, 0.1, 0.1, 1.0);
    cols[1] = float4(0.1, 1.0, 0.1, 1.0);
    cols[2] = float4(0.1, 0.2, 1.0, 1.0);
    cols[3] = float4(1.0, 0.9, 0.1, 1.0);
    [unroll]
    for (uint slice = 0; slice < 4; ++slice) {
        GsOut o;
        o.col = cols[slice];
        o.rt_idx = slice;
        o.pos = float4(-1.0, -1.0, 0.0, 1.0); stream.Append(o);
        o.pos = float4( 3.0, -1.0, 0.0, 1.0); stream.Append(o);
        o.pos = float4(-1.0,  3.0, 0.0, 1.0); stream.Append(o);
        stream.RestartStrip();
    }
}
"#;
    let gs_cube6 = r#"
struct GsIn {
    float4 pos : SV_Position;
};
struct GsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
    uint rt_idx : SV_RenderTargetArrayIndex;
};
[maxvertexcount(18)]
void main(point GsIn inp[1], inout TriangleStream<GsOut> stream) {
    float4 cols[6];
    cols[0] = float4(1.0, 0.0, 0.0, 1.0);
    cols[1] = float4(0.0, 1.0, 0.0, 1.0);
    cols[2] = float4(0.0, 0.0, 1.0, 1.0);
    cols[3] = float4(1.0, 1.0, 0.0, 1.0);
    cols[4] = float4(1.0, 0.0, 1.0, 1.0);
    cols[5] = float4(0.0, 1.0, 1.0, 1.0);
    [unroll]
    for (uint face = 0; face < 6; ++face) {
        GsOut o;
        o.col = cols[face];
        o.rt_idx = face;
        o.pos = float4(-1.0, -1.0, 0.0, 1.0); stream.Append(o);
        o.pos = float4( 3.0, -1.0, 0.0, 1.0); stream.Append(o);
        o.pos = float4(-1.0,  3.0, 0.0, 1.0); stream.Append(o);
        stream.RestartStrip();
    }
}
"#;
    let gs_vp4 = r#"
struct GsIn {
    float4 pos : SV_Position;
};
struct GsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
    uint vp_idx : SV_ViewportArrayIndex;
};
[maxvertexcount(12)]
void main(point GsIn inp[1], inout TriangleStream<GsOut> stream) {
    float4 cols[4];
    cols[0] = float4(0.9, 0.2, 0.2, 1.0);
    cols[1] = float4(0.2, 0.9, 0.2, 1.0);
    cols[2] = float4(0.2, 0.2, 0.9, 1.0);
    cols[3] = float4(0.9, 0.9, 0.2, 1.0);
    [unroll]
    for (uint v = 0; v < 4; ++v) {
        GsOut o;
        o.col = cols[v];
        o.vp_idx = v;
        o.pos = float4(-1.0, -1.0, 0.0, 1.0); stream.Append(o);
        o.pos = float4( 3.0, -1.0, 0.0, 1.0); stream.Append(o);
        o.pos = float4(-1.0,  3.0, 0.0, 1.0); stream.Append(o);
        stream.RestartStrip();
    }
}
"#;
    let color_ps = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 main(PsIn input) : SV_Target {
    return input.col;
}
"#;

    let (vs_spv, _) = compile_hlsl("layered_pt_vs.hlsl", pt_vs, "vs_5_0");
    let (gs4_spv, _) = compile_hlsl("layered_gs4.hlsl", gs_array4, "gs_5_0");
    let (gs6_spv, _) = compile_hlsl("layered_gs6.hlsl", gs_cube6, "gs_5_0");
    let (ps_spv, _) = compile_hlsl("layered_ps.hlsl", color_ps, "ps_5_0");

    const SZ: u32 = 8;
    let pitch = aligned_pitch(SZ * 4);
    let slice_bytes = u64::from(pitch * SZ);

    let id_arr4 = 403_3001;
    let id_cube6 = 403_3002;
    let id_vp_rtv = 403_3003;
    let id_vs_arr4 = 403_3004;
    let id_rb_arr4 = 403_3005;
    let id_rb_cube6 = 403_3006;
    let id_rb_vp = 403_3007;
    let id_rb_vs4 = 403_3008;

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
            true,
        ),
        tex_spec(
            id_cube6,
            3,
            SZ,
            SZ,
            6,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            true,
        ),
        tex_spec(
            id_vp_rtv,
            3,
            SZ,
            SZ,
            1,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            true,
        ),
        tex_spec(
            id_vs_arr4,
            3,
            SZ,
            SZ,
            4,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            true,
        ),
        buf_spec(id_rb_arr4, slice_bytes * 4, false, true),
        buf_spec(id_rb_cube6, slice_bytes * 6, false, true),
        buf_spec(id_rb_vp, slice_bytes, false, true),
        buf_spec(id_rb_vs4, slice_bytes * 4, false, true),
    ];

    let mut pso4 = base_gfx_pso(
        301,
        vs_spv.clone(),
        Some(ps_spv.clone()),
        Vec::new(),
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    pso4.gs_spirv = Some(gs4_spv);

    let mut pso6 = base_gfx_pso(
        302,
        vs_spv.clone(),
        Some(ps_spv.clone()),
        Vec::new(),
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    pso6.gs_spirv = Some(gs6_spv);

    let mut gfx_psos = vec![pso4, pso6];
    let mut readbacks = vec![
        (id_rb_arr4, (slice_bytes * 4) as usize),
        (id_rb_cube6, (slice_bytes * 6) as usize),
    ];

    let mut cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: id_arr4,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 4,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: id_arr4,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 4,
            }],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, SZ as f32, SZ as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, SZ as i32, SZ as i32]]),
        D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_POINTLIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 301,
            bindings: Vec::new(),
            vertex_count: 1,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: id_cube6,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 6,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: id_cube6,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 6,
            }],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 302,
            bindings: Vec::new(),
            vertex_count: 1,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    ];
    for s in 0..4u32 {
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb_arr4,
            dst_offset: u64::from(s) * slice_bytes,
            row_pitch: pitch,
            width: SZ,
            height: SZ,
            src_tex_id: id_arr4,
            src_mip: 0,
            src_array_slice: s,
        });
    }
    for f in 0..6u32 {
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb_cube6,
            dst_offset: u64::from(f) * slice_bytes,
            row_pitch: pitch,
            width: SZ,
            height: SZ,
            src_tex_id: id_cube6,
            src_mip: 0,
            src_array_slice: f,
        });
    }

    if env.supports_multi_viewport {
        let (gs_vp_spv, _) = compile_hlsl("layered_gsvp4.hlsl", gs_vp4, "gs_5_0");
        let mut pso_vp = base_gfx_pso(
            303,
            vs_spv,
            Some(ps_spv),
            Vec::new(),
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        pso_vp.gs_spirv = Some(gs_vp_spv);
        gfx_psos.push(pso_vp);
        readbacks.push((id_rb_vp, slice_bytes as usize));

        cmds.extend([
            D3d12ExecCommand::ClearRtv {
                resource_id: id_vp_rtv,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(id_vp_rtv, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![
                [0.0, 0.0, 4.0, 4.0, 0.0, 1.0],
                [4.0, 0.0, 4.0, 4.0, 0.0, 1.0],
                [0.0, 4.0, 4.0, 4.0, 0.0, 1.0],
                [4.0, 4.0, 4.0, 4.0, 0.0, 1.0],
            ]),
            D3d12ExecCommand::SetScissors(vec![
                [0, 0, 4, 4],
                [4, 0, 8, 4],
                [0, 4, 4, 8],
                [4, 4, 8, 8],
            ]),
            D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_POINTLIST),
            D3d12ExecCommand::DrawInstanced {
                pso_id: 303,
                bindings: Vec::new(),
                vertex_count: 1,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: id_rb_vp,
                dst_offset: 0,
                row_pitch: pitch,
                width: SZ,
                height: SZ,
                src_tex_id: id_vp_rtv,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
    }

    if env.supports_output_layer {
        gfx_psos.push(base_gfx_pso(
            304,
            build_vs_direct_layered_spirv(),
            Some(build_flat_color_ps_spirv()),
            Vec::new(),
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ));
        readbacks.push((id_rb_vs4, (slice_bytes * 4) as usize));
        cmds.extend([
            D3d12ExecCommand::ClearRtv {
                resource_id: id_vs_arr4,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 4,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget {
                    resource_id: id_vs_arr4,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 4,
                }],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, SZ as f32, SZ as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, SZ as i32, SZ as i32]]),
            D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::DrawInstanced {
                pso_id: 304,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 4,
                first_vertex: 0,
                first_instance: 0,
            },
        ]);
        for s in 0..4u32 {
            cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: id_rb_vs4,
                dst_offset: u64::from(s) * slice_bytes,
                row_pitch: pitch,
                width: SZ,
                height: SZ,
                src_tex_id: id_vs_arr4,
                src_mip: 0,
                src_array_slice: s,
            });
        }
    }

    let res = env
        .exec
        .execute_batch(&resources, &[], &readbacks, &gfx_psos, &[], &cmds, None)
        .expect("execute layered_rt");

    let exp_arr4: [[u8; 4]; 4] = [
        [255, 26, 26, 255],
        [26, 255, 26, 255],
        [26, 51, 255, 255],
        [255, 230, 26, 255],
    ];
    let out_arr4 = find_rb(&res.readback_buffers, id_rb_arr4);
    for (s, &exp) in exp_arr4.iter().enumerate() {
        let base = s * slice_bytes as usize;
        for y in 0..SZ {
            for x in 0..SZ {
                let got = read_rgba8_pixel(&out_arr4[base..], pitch, x, y);
                assert_rgba_near(&format!("arr4 slice={s} ({x},{y})"), got, exp, 2);
            }
        }
    }

    let exp_cube6: [[u8; 4]; 6] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
        [255, 0, 255, 255],
        [0, 255, 255, 255],
    ];
    let out_cube6 = find_rb(&res.readback_buffers, id_rb_cube6);
    for (f, &exp) in exp_cube6.iter().enumerate() {
        let base = f * slice_bytes as usize;
        let got = read_rgba8_pixel(&out_cube6[base..], pitch, 4, 4);
        assert_rgba_near(&format!("cube6 face={f}"), got, exp, 2);
    }

    if env.supports_multi_viewport {
        let out_vp = find_rb(&res.readback_buffers, id_rb_vp);
        let vp_checks = [
            ("vp0", 2, 2, [230u8, 51, 51, 255]),
            ("vp1", 6, 2, [51u8, 230, 51, 255]),
            ("vp2", 2, 6, [51u8, 51, 230, 255]),
            ("vp3", 6, 6, [230u8, 230, 51, 255]),
        ];
        for (name, x, y, exp) in vp_checks {
            assert_rgba_near(name, read_rgba8_pixel(out_vp, pitch, x, y), exp, 2);
        }
    }

    if env.supports_output_layer {
        let out_vs4 = find_rb(&res.readback_buffers, id_rb_vs4);
        for s in 0..4usize {
            let fi = s as f32;
            let exp = [
                ((0.15 + fi * 0.20) * 255.0).round() as u8,
                ((1.0 - fi * 0.20) * 255.0).round() as u8,
                ((fi * 0.25) * 255.0).round() as u8,
                255,
            ];
            let base = s * slice_bytes as usize;
            let got = read_rgba8_pixel(&out_vs4[base..], pitch, 4, 4);
            assert_rgba_near(&format!("vs_shader_layer slice={s}"), got, exp, 2);
        }
    }

    eprintln!(
        "[entry403 PASS] layered RT array4 + cubemap6 + vp_idx={} + vs_shader_layer={} (out_vp={}) on `{}`",
        env.supports_multi_viewport,
        env.supports_output_layer,
        env.supports_output_vp_idx,
        env.info.device_name
    );
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

#[test]
fn entry403_sv_isfrontface_and_sv_coverage_msaa4x_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("frontface_cov") else {
        return;
    };

    // Part A: SV_IsFrontFace with two triangles (left = CW, right = CCW in NDC).
    let ff_vs = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p;
    if (vid == 0)      p = float2(-0.9, -0.8);
    else if (vid == 1) p = float2(-0.5,  0.8);
    else if (vid == 2) p = float2(-0.1, -0.8);
    else if (vid == 3) p = float2( 0.1, -0.8);
    else if (vid == 4) p = float2( 0.9, -0.8);
    else               p = float2( 0.5,  0.8);
    return float4(p, 0.0, 1.0);
}
"#;
    let ff_ps = r#"
struct PsIn {
    float4 pos : SV_Position;
    bool is_front : SV_IsFrontFace;
};
float4 main(PsIn input) : SV_Target {
    return input.is_front ? float4(0.1, 0.95, 0.2, 1.0) : float4(0.95, 0.15, 0.1, 1.0);
}
"#;
    let (ff_vs_spv, _) = compile_hlsl("ff_vs.hlsl", ff_vs, "vs_5_0");
    let (ff_ps_spv, _) = compile_hlsl("ff_ps.hlsl", ff_ps, "ps_5_0");

    // Part B: SV_Coverage MSAA 4x output verified per-sample via Texture2DMS.Load.
    let cov_ps = r#"
struct PsOut {
    float4 col : SV_Target0;
    uint cov : SV_Coverage;
};
PsOut main(float4 pos : SV_Position) {
    PsOut o;
    int y = int(pos.y);
    uint mask = (y < 4) ? 0x1u :
                (y < 8) ? 0x3u :
                (y < 12) ? 0x6u :
                           0xFu;
    o.col = float4(0.9, 0.5, 0.1, 1.0);
    o.cov = mask;
    return o;
}
"#;
    let dump_ms_cs = r#"
Texture2DMS<float4, 4> srcMs : register(t0);
RWStructuredBuffer<uint> dst : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint base = (dtid.y * 16 + dtid.x) * 4;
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
    let (fs_vs_spv, _) = compile_hlsl("cov_vs.hlsl", FULLSCREEN_TRI_VS, "vs_5_0");
    let (cov_ps_spv, _) = compile_hlsl("cov_ps.hlsl", cov_ps, "ps_5_0");
    let (dump_cs_spv, dump_cs_binds) = compile_hlsl("dump_ms_cs.hlsl", dump_ms_cs, "cs_5_0");
    let ms_t0 = find_binding(&dump_cs_binds, DxbcBindingKind::TextureSrv, 0);
    let ms_u0 = find_binding(&dump_cs_binds, DxbcBindingKind::StructuredUav, 0);

    const W: u32 = 16;
    const H: u32 = 16;
    let pitch = aligned_pitch(W * 4);
    let ms_dump_bytes = u64::from(W * H * 4 * 4);

    let id_ff_cw = 403_4001;
    let id_ff_ccw = 403_4002;
    let id_ms4 = 403_4003;
    let id_rb_cw = 403_4004;
    let id_rb_ccw = 403_4005;
    let id_ms_uav = 403_4006;
    let id_ms_rb = 403_4007;

    let resources = [
        tex_spec(id_ff_cw, 3, W, H, 1, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        tex_spec(
            id_ff_ccw,
            3,
            W,
            H,
            1,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            true,
        ),
        tex_spec(id_ms4, 3, W, H, 1, 1, 4, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        buf_spec(id_rb_cw, u64::from(pitch * H), false, true),
        buf_spec(id_rb_ccw, u64::from(pitch * H), false, true),
        buf_spec(id_ms_uav, ms_dump_bytes, false, false),
        buf_spec(id_ms_rb, ms_dump_bytes, false, true),
    ];

    let mut pso_cw = base_gfx_pso(
        401,
        ff_vs_spv.clone(),
        Some(ff_ps_spv.clone()),
        Vec::new(),
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    pso_cw.front_ccw = false;

    let mut pso_ccw = base_gfx_pso(
        402,
        ff_vs_spv,
        Some(ff_ps_spv),
        Vec::new(),
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    pso_ccw.front_ccw = true;

    let pso_cov = base_gfx_pso(
        403,
        fs_vs_spv,
        Some(cov_ps_spv),
        Vec::new(),
        4,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 404,
        cs_spirv: dump_cs_spv,
        bindings: to_exec_bindings(&dump_cs_binds),
    };

    let cmds = [
        D3d12ExecCommand::ClearRtv {
            resource_id: id_ff_cw,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_ff_cw, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 401,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb_cw,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: id_ff_cw,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: id_ff_ccw,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_ff_ccw, 0)],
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
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb_ccw,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: id_ff_ccw,
            src_mip: 0,
            src_array_slice: 0,
        },
        // MSAA 4x SV_Coverage pass
        D3d12ExecCommand::ClearRtv {
            resource_id: id_ms4,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 1.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_ms4, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 403,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 404,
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
                        resource_id: id_ms_uav,
                        offset: 0,
                        size: ms_dump_bytes,
                    },
                },
            ],
            x: 2,
            y: 2,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: id_ms_rb,
            dst_offset: 0,
            src_id: id_ms_uav,
            src_offset: 0,
            num_bytes: ms_dump_bytes,
        },
    ];

    let res = env
        .exec
        .execute_batch(
            &resources,
            &[],
            &[
                (id_rb_cw, (pitch * H) as usize),
                (id_rb_ccw, (pitch * H) as usize),
                (id_ms_rb, ms_dump_bytes as usize),
            ],
            &[pso_cw, pso_ccw, pso_cov],
            &[cmp_pso],
            &cmds,
            None,
        )
        .expect("execute ff+cov");

    let front_col = [26u8, 242, 51, 255];
    let back_col = [242u8, 38, 26, 255];
    let out_cw = find_rb(&res.readback_buffers, id_rb_cw);
    let out_ccw = find_rb(&res.readback_buffers, id_rb_ccw);
    // D3D12 default front_ccw = false: left CW triangle is front, right CCW triangle is back.
    assert_rgba_near(
        "ff cw_mode left(CW)",
        read_rgba8_pixel(out_cw, pitch, 4, 10),
        front_col,
        2,
    );
    assert_rgba_near(
        "ff cw_mode right(CCW)",
        read_rgba8_pixel(out_cw, pitch, 12, 10),
        back_col,
        2,
    );
    // front_ccw = true flips front/back classification.
    assert_rgba_near(
        "ff ccw_mode left(CW)",
        read_rgba8_pixel(out_ccw, pitch, 4, 10),
        back_col,
        2,
    );
    assert_rgba_near(
        "ff ccw_mode right(CCW)",
        read_rgba8_pixel(out_ccw, pitch, 12, 10),
        front_col,
        2,
    );

    let ms_raw = find_rb(&res.readback_buffers, id_ms_rb);
    let hit_col = [230u8, 128, 26, 255];
    let clr_col = [0u8, 0, 255, 255];
    for y in 0..H {
        let exp_mask: u32 = if y < 4 {
            0x1
        } else if y < 8 {
            0x3
        } else if y < 12 {
            0x6
        } else {
            0xF
        };
        for x in 0..W {
            for s in 0..4u32 {
                let idx = ((y * W + x) * 4 + s) as usize;
                let word = u32::from_le_bytes([
                    ms_raw[idx * 4],
                    ms_raw[idx * 4 + 1],
                    ms_raw[idx * 4 + 2],
                    ms_raw[idx * 4 + 3],
                ]);
                let got = word.to_le_bytes();
                let exp = if (exp_mask & (1 << s)) != 0 {
                    hit_col
                } else {
                    clr_col
                };
                assert_rgba_near(
                    &format!("cov ({x},{y}) s={s} mask=0x{exp_mask:x}"),
                    got,
                    exp,
                    2,
                );
            }
        }
    }

    eprintln!(
        "[entry403 PASS] SV_IsFrontFace (CW+CCW) + SV_Coverage MSAA4x on `{}`",
        env.info.device_name
    );
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

#[test]
fn entry403_rwtex2darray_rwtex3d_uav_and_texture1d_srv_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("uav_tex1d") else {
        return;
    };

    // Texture1D HLSL sampling (both modern SampleLevel and legacy tex1D).
    let t1d_ps = r#"
Texture1D<float4> tex1 : register(t0);
SamplerState samp1 : register(s0);
sampler1D leg1 : register(s1);
struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 main(PsIn input) : SV_Target {
    int y = int(input.pos.y);
    float u = (floor(input.pos.x) + 0.5) / 16.0;
    if (y < 2) {
        return tex1.SampleLevel(samp1, u, 0.0);
    } else {
        return tex1D(leg1, u);
    }
}
"#;
    let (fs_vs_spv, _) = compile_hlsl("t1d_vs.hlsl", FULLSCREEN_TRI_VS, "vs_5_0");
    let (t1d_ps_spv, t1d_ps_binds) = compile_hlsl("t1d_ps.hlsl", t1d_ps, "ps_5_0");
    let t1d_t0 = find_binding(&t1d_ps_binds, DxbcBindingKind::TextureSrv, 0);
    let t1d_t1 = find_binding(&t1d_ps_binds, DxbcBindingKind::TextureSrv, 1);
    let t1d_s0 = find_binding(&t1d_ps_binds, DxbcBindingKind::Sampler, 0);
    let t1d_s1 = find_binding(&t1d_ps_binds, DxbcBindingKind::Sampler, 1);

    let uav_bindings = vec![D3d12ExecShaderBindingSpec {
        kind: 10, // StorageImage
        register: 0,
        space: 0,
        spirv_binding: 0,
    }];
    let uav_rd_bindings = vec![
        D3d12ExecShaderBindingSpec {
            kind: 10,
            register: 0,
            space: 0,
            spirv_binding: 0,
        },
        D3d12ExecShaderBindingSpec {
            kind: 4, // StructuredUav
            register: 1,
            space: 0,
            spirv_binding: 1,
        },
    ];

    const AW: u32 = 8;
    const AH: u32 = 8;
    const ASLICES: u32 = 4;
    let arr_pitch = aligned_pitch(AW * 4);
    let arr_slice_bytes = u64::from(arr_pitch * AH);
    let arr_rd_bytes = u64::from(AW * AH * ASLICES * 4);

    const VW: u32 = 4;
    const VH: u32 = 4;
    const VD: u32 = 4;
    let vol_pitch = aligned_pitch(VW * 4);
    let vol_slice_bytes = u64::from(vol_pitch * VH);
    let vol_rd_bytes = u64::from(VW * VH * VD * 4);

    const T1W: u32 = 16;
    const T1H: u32 = 4;
    let t1_pitch = aligned_pitch(T1W * 4);
    let t1_pixels: Vec<[u8; 4]> = (0..T1W)
        .map(|x| {
            [
                (x * 15 + 10) as u8,
                (240 - x * 12) as u8,
                (x * 9 + 40) as u8,
                255,
            ]
        })
        .collect();
    let t1_bytes = pack_rgba8_rows(&t1_pixels, T1W, 1, t1_pitch);

    let id_arr_uav = 403_5001;
    let id_vol_uav = 403_5002;
    let id_t1d = 403_5003;
    let id_t1d_rtv = 403_5004;
    let id_up_t1d = 403_5005;
    let id_rb_arr_copy = 403_5006;
    let id_arr_cs_uav = 403_5007;
    let id_rb_arr_cs = 403_5008;
    let id_rb_vol_copy = 403_5009;
    let id_vol_cs_uav = 403_5010;
    let id_rb_vol_cs = 403_5011;
    let id_rb_t1d = 403_5012;

    let resources = [
        tex_spec(
            id_arr_uav,
            3,
            AW,
            AH,
            ASLICES,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
        ),
        tex_spec(
            id_vol_uav,
            4,
            VW,
            VH,
            VD,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
        ),
        tex_spec(
            id_t1d,
            2,
            T1W,
            1,
            1,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
        ),
        tex_spec(
            id_t1d_rtv,
            3,
            T1W,
            T1H,
            1,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            true,
        ),
        buf_spec(id_up_t1d, t1_bytes.len() as u64, true, false),
        buf_spec(
            id_rb_arr_copy,
            arr_slice_bytes * u64::from(ASLICES),
            false,
            true,
        ),
        buf_spec(id_arr_cs_uav, arr_rd_bytes, false, false),
        buf_spec(id_rb_arr_cs, arr_rd_bytes, false, true),
        buf_spec(id_rb_vol_copy, vol_slice_bytes * u64::from(VD), false, true),
        buf_spec(id_vol_cs_uav, vol_rd_bytes, false, false),
        buf_spec(id_rb_vol_cs, vol_rd_bytes, false, true),
        buf_spec(id_rb_t1d, u64::from(t1_pitch * T1H), false, true),
    ];

    let cmp_psos = [
        D3d12ExecComputePsoSpec {
            id: 501,
            cs_spirv: build_rw_tex2d_array_write_spirv(),
            bindings: uav_bindings.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: 502,
            cs_spirv: build_rw_tex2d_array_read_spirv(),
            bindings: uav_rd_bindings.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: 503,
            cs_spirv: build_rw_tex3d_write_spirv(),
            bindings: uav_bindings,
        },
        D3d12ExecComputePsoSpec {
            id: 504,
            cs_spirv: build_rw_tex3d_read_spirv(),
            bindings: uav_rd_bindings,
        },
    ];
    let gfx_pso = base_gfx_pso(
        505,
        fs_vs_spv,
        Some(t1d_ps_spv),
        to_exec_bindings(&t1d_ps_binds),
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let mut cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: 501,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: 0,
                kind: 10,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: id_arr_uav,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: ASLICES,
                    view_dimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                },
            }],
            x: 1,
            y: 1,
            z: ASLICES,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 502,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: 0,
                    kind: 10,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: id_arr_uav,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: ASLICES,
                        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: 1,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: id_arr_cs_uav,
                        offset: 0,
                        size: arr_rd_bytes,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: ASLICES,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: id_rb_arr_cs,
            dst_offset: 0,
            src_id: id_arr_cs_uav,
            src_offset: 0,
            num_bytes: arr_rd_bytes,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 503,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: 0,
                kind: 10,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: id_vol_uav,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: VD,
                    view_dimension: D3D12_UAV_DIMENSION_TEXTURE3D,
                },
            }],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 504,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: 0,
                    kind: 10,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: id_vol_uav,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: VD,
                        view_dimension: D3D12_UAV_DIMENSION_TEXTURE3D,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: 1,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: id_vol_cs_uav,
                        offset: 0,
                        size: vol_rd_bytes,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: id_rb_vol_cs,
            dst_offset: 0,
            src_id: id_vol_cs_uav,
            src_offset: 0,
            num_bytes: vol_rd_bytes,
        },
    ];
    for s in 0..ASLICES {
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb_arr_copy,
            dst_offset: u64::from(s) * arr_slice_bytes,
            row_pitch: arr_pitch,
            width: AW,
            height: AH,
            src_tex_id: id_arr_uav,
            src_mip: 0,
            src_array_slice: s,
        });
    }
    for z in 0..VD {
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb_vol_copy,
            dst_offset: u64::from(z) * vol_slice_bytes,
            row_pitch: vol_pitch,
            width: VW,
            height: VH,
            src_tex_id: id_vol_uav,
            src_mip: 0,
            src_array_slice: z,
        });
    }
    cmds.extend([
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: id_t1d,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: id_up_t1d,
            src_offset: 0,
            row_pitch: t1_pitch,
            width: T1W,
            height: 1,
            depth: 1,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: id_t1d_rtv,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_t1d_rtv, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, T1W as f32, T1H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, T1W as i32, T1H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 505,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: t1d_t0,
                    kind: 1,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: id_t1d,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE1D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: t1d_t1,
                    kind: 1,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: id_t1d,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE1D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: t1d_s0,
                    kind: 3,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: point_clamp_sampler(),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: t1d_s1,
                    kind: 3,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: point_clamp_sampler(),
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb_t1d,
            dst_offset: 0,
            row_pitch: t1_pitch,
            width: T1W,
            height: T1H,
            src_tex_id: id_t1d_rtv,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let res = env
        .exec
        .execute_batch(
            &resources,
            &[(id_up_t1d, &t1_bytes)],
            &[
                (
                    id_rb_arr_copy,
                    (arr_slice_bytes * u64::from(ASLICES)) as usize,
                ),
                (id_rb_arr_cs, arr_rd_bytes as usize),
                (id_rb_vol_copy, (vol_slice_bytes * u64::from(VD)) as usize),
                (id_rb_vol_cs, vol_rd_bytes as usize),
                (id_rb_t1d, (t1_pitch * T1H) as usize),
            ],
            &[gfx_pso],
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("execute uav_tex1d");

    let arr_copy_raw = find_rb(&res.readback_buffers, id_rb_arr_copy);
    let arr_cs_raw = find_rb(&res.readback_buffers, id_rb_arr_cs);
    for s in 0..ASLICES {
        let base = (u64::from(s) * arr_slice_bytes) as usize;
        for y in 0..AH {
            for x in 0..AW {
                let exp = [
                    (x * 23 + s * 17) as u8,
                    (y * 13 + s * 37) as u8,
                    (s * 37 + 17) as u8,
                    (150 + s * 25) as u8,
                ];
                let got_copy = read_rgba8_pixel(&arr_copy_raw[base..], arr_pitch, x, y);
                assert_rgba_near(&format!("rw2darr copy s={s} ({x},{y})"), got_copy, exp, 1);
                let ci = ((s * AW * AH + y * AW + x) * 4) as usize;
                let got_cs = [
                    arr_cs_raw[ci],
                    arr_cs_raw[ci + 1],
                    arr_cs_raw[ci + 2],
                    arr_cs_raw[ci + 3],
                ];
                assert_rgba_near(&format!("rw2darr cs_read s={s} ({x},{y})"), got_cs, exp, 1);
            }
        }
    }

    let vol_copy_raw = find_rb(&res.readback_buffers, id_rb_vol_copy);
    let vol_cs_raw = find_rb(&res.readback_buffers, id_rb_vol_cs);
    for z in 0..VD {
        let base = (u64::from(z) * vol_slice_bytes) as usize;
        for y in 0..VH {
            for x in 0..VW {
                let exp = [
                    (x * 51 + z * 13) as u8,
                    (y * 47 + 29) as u8,
                    (z * 61 + 13) as u8,
                    (190 + z * 15) as u8,
                ];
                let got_copy = read_rgba8_pixel(&vol_copy_raw[base..], vol_pitch, x, y);
                assert_rgba_near(&format!("rw3d copy z={z} ({x},{y})"), got_copy, exp, 1);
                let ci = ((z * VW * VH + y * VW + x) * 4) as usize;
                let got_cs = [
                    vol_cs_raw[ci],
                    vol_cs_raw[ci + 1],
                    vol_cs_raw[ci + 2],
                    vol_cs_raw[ci + 3],
                ];
                assert_rgba_near(&format!("rw3d cs_read z={z} ({x},{y})"), got_cs, exp, 1);
            }
        }
    }

    let t1_out = find_rb(&res.readback_buffers, id_rb_t1d);
    for x in 0..T1W {
        let exp = t1_pixels[x as usize];
        assert_rgba_near(
            &format!("tex1d SampleLevel x={x}"),
            read_rgba8_pixel(t1_out, t1_pitch, x, 0),
            exp,
            1,
        );
        assert_rgba_near(
            &format!("tex1d legacy tex1D x={x}"),
            read_rgba8_pixel(t1_out, t1_pitch, x, 3),
            exp,
            1,
        );
    }

    eprintln!(
        "[entry403 PASS] RWTexture2DArray + RWTexture3D (write+read+copy) + Texture1D (SampleLevel+tex1D) on `{}`",
        env.info.device_name
    );
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}
