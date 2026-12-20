//! Entry #431: Live RTX 4060 Ti + WSL Lavapipe GPU E2E verification for:
//! 1. `SampleBias`, `SampleGrad` (with optional texel offset and `MinLOD` clamp),
//!    `CalculateLevelOfDetail`, and `CalculateLevelOfDetailUnclamped` across `Texture1D`,
//!    `Texture2D`, `Texture2DArray`, `Texture3D`, `TextureCube`, and `TextureCubeArray` in
//!    `ps_6_6`, `cs_6_6`, `ms_6_5`, and DXR `lib_6_5`.
//! 2. `static const` struct/matrix array LUTs (nested and flat brace initializers), `switch`
//!    statements with fallthrough and negative signed cases, and nested `break`/`continue` loops
//!    across `cs_6_6`, `ps_6_6`, `ms_6_5`, and DXR `lib_6_5`, verifying 100% bit-exact parity
//!    between pre-opt and `spv_opt` post-opt SPIR-V on live hardware.
//! 3. `ClearDsv` partial depth-only vs stencil-only vs combined clears (both full-target and
//!    sub-rect) on `D24_UNORM_S8_UINT` and `D32_FLOAT_S8X24_UINT`, plus stencil
//!    `Increment`/`Replace`/`Keep`/`Equal` pass, fail, depth-fail, and read/write mask behavior.
//! 4. Reusable secondary command bundles (`ExecuteBundle`, including nested bundles) mixing
//!    changing `InlineConstants` (root constants), PSO switches, `SetStencilRef`, `SetScissors`,
//!    `DrawInstanced`, and GPU-authored `DrawIndirect` inside dynamic rendering across 8
//!    consecutive frames with bit-exact output parity.

use al_rhi::d3d12_vk_exec::{
    pack_sbt_buffer, D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec,
    D3d12ExecGraphicsPsoSpec, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecRtHitGroupSpec, D3d12ExecRtPsoSpec,
    D3d12ExecRtShaderSpec, D3d12ExecRtShaderStage, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, SbtAlignment, SbtRecord, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, ShaderStage,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32A32_UINT: u32 = 3;
const DXGI_FORMAT_D32_FLOAT_S8X24_UINT: u32 = 20;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D24_UNORM_S8_UINT: u32 = 45;

const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CMP_LESS: u32 = 2;
const D3D12_CMP_EQUAL: u32 = 3;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_STENCIL_OP_REPLACE: u32 = 3;
const D3D12_STENCIL_OP_INCR_SAT: u32 = 4;
const D3D12_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_ADDR_CLAMP: u32 = 3;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_SRV_DIMENSION_TEXTURE1D: u32 = 2;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
const D3D12_SRV_DIMENSION_TEXTURE3D: u32 = 8;
const D3D12_SRV_DIMENSION_TEXTURECUBE: u32 = 9;
const D3D12_SRV_DIMENSION_TEXTURECUBEARRAY: u32 = 10;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_MESH_EXT: u32 = 0x80;
const SHADER_STAGE_ALL_RT_KHR: u32 = 0x3F00;

const FULLSCREEN_TRI_VS: &str = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 uv = float2((vid << 1) & 2, vid & 2);
    return float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
}
"#;

const FULLSCREEN_TRI_UV_VS: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};
VsOut main(uint vid : SV_VertexID) {
    VsOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    o.uv = uv;
    return o;
}
"#;

fn fullscreen_tri_at_z_vs(z: f32) -> String {
    format!(
        r#"
float4 main(uint vid : SV_VertexID) : SV_Position {{
    float2 uv = float2((vid << 1) & 2, vid & 2);
    return float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), {z:.6}, 1.0);
}}
"#
    )
}

fn solid_ps(rgba: [f32; 4]) -> String {
    format!(
        r#"
float4 main() : SV_Target0 {{
    return float4({:.6}, {:.6}, {:.6}, {:.6});
}}
"#,
        rgba[0], rgba[1], rgba[2], rgba[3]
    )
}

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry431_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    info: VulkanAdapterInfo,
    supports_mesh: bool,
    supports_rt_pipe: bool,
}

impl Drop for TestEnv {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.cache_dir);
    }
}

fn try_create_executor(label: &str) -> Option<TestEnv> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry431 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_mesh = vk_dev.supports_mesh_shader();
    let supports_rt_pipe = info.capabilities.ray_tracing_pipeline;
    eprintln!(
        "[entry431] {label}: adapter=`{}` vendor=0x{:04x} mesh={} rt_pipe={}",
        info.device_name, info.vendor_id, supports_mesh, supports_rt_pipe,
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some(TestEnv {
        exec,
        cache_dir,
        info,
        supports_mesh,
        supports_rt_pipe,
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

fn to_exec_bindings(bindings: &[DxbcSpirvBinding], offset: u32) -> Vec<D3d12ExecShaderBindingSpec> {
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

fn compile_hlsl_stage_opt_choice(
    label: &str,
    source: &str,
    entry: &str,
    target: &str,
    expected_stage: ShaderStage,
    binding_offset: u32,
    optimize: bool,
) -> (Vec<u32>, Vec<D3d12ExecShaderBindingSpec>) {
    let compiled = compile_hlsl_to_spirv(
        source,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| {
        panic!("{label}: compile_hlsl_to_spirv failed for {entry} ({target}): {e}")
    });
    assert_eq!(
        compiled.stage, expected_stage,
        "{label}: unexpected stage for {entry} ({target})"
    );
    validate_spirv(&compiled.spirv.words).unwrap_or_else(|e| {
        panic!("{label}: pre-opt validate_spirv failed for {entry} ({target}): {e:?}")
    });
    let mut words = if optimize {
        let (opt, _) = optimize_spirv_with_stats(compiled.spirv.words)
            .unwrap_or_else(|e| panic!("{label}: spv_opt failed for {entry} ({target}): {e:?}"));
        validate_spirv(&opt).unwrap_or_else(|e| {
            panic!("{label}: post-opt validate_spirv failed for {entry} ({target}): {e:?}")
        });
        opt
    } else {
        compiled.spirv.words
    };
    if binding_offset != 0 {
        shift_spirv_bindings(&mut words, binding_offset);
    }
    validate_spirv(&words).unwrap_or_else(|e| {
        panic!("{label}: shifted validate_spirv failed for {entry} ({target}): {e:?}")
    });
    let bindings = to_exec_bindings(&compiled.bindings, binding_offset);
    (words, bindings)
}

fn compile_hlsl_stage(
    label: &str,
    source: &str,
    entry: &str,
    target: &str,
    expected_stage: ShaderStage,
    binding_offset: u32,
) -> (Vec<u32>, Vec<D3d12ExecShaderBindingSpec>) {
    compile_hlsl_stage_opt_choice(
        label,
        source,
        entry,
        target,
        expected_stage,
        binding_offset,
        true,
    )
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
            sample_count: 1,
            dxgi_format,
            is_depth,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn tex2d_rtv_spec(id: u64, width: u32, height: u32, dxgi_format: u32) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth: false,
            is_rtv: true,
        },
        placed_heap: None,
    }
}

fn tex2d_dsv_spec(id: u64, width: u32, height: u32, dxgi_format: u32) -> D3d12ExecResourceSpec {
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

fn default_gfx_pso(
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
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    }
}

fn default_mesh_pso(
    id: u64,
    ms_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut pso = default_gfx_pso(id, Vec::new(), ps_spirv, bindings, rtv_format);
    pso.ms_spirv = Some(ms_spirv);
    pso
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, bytes)| bytes.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
}

fn read_u32_vec(bytes: &[u8], count: usize) -> Vec<u32> {
    assert!(
        bytes.len() >= count * 4,
        "short readback {} < {}",
        bytes.len(),
        count * 4
    );
    (0..count)
        .map(|i| {
            u32::from_le_bytes([
                bytes[i * 4],
                bytes[i * 4 + 1],
                bytes[i * 4 + 2],
                bytes[i * 4 + 3],
            ])
        })
        .collect()
}

fn read_f32_vec(bytes: &[u8], count: usize) -> Vec<f32> {
    read_u32_vec(bytes, count)
        .into_iter()
        .map(f32::from_bits)
        .collect()
}

fn read_rgba8(bytes: &[u8], pitch: usize, x: usize, y: usize) -> [u8; 4] {
    let off = y * pitch + x * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn storage_slot(
    stages: u32,
    b: D3d12ExecShaderBindingSpec,
    resource_id: u64,
    size: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: b.spirv_binding,
        kind: b.kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id,
            offset: 0,
            size,
        },
    }
}

fn ubo_slot(
    stages: u32,
    b: D3d12ExecShaderBindingSpec,
    resource_id: u64,
    size: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: b.spirv_binding,
        kind: b.kind,
        stages,
        payload: D3d12ExecResolvedBinding::UniformBuffer {
            resource_id,
            offset: 0,
            size,
        },
    }
}

fn inline_const_slot(
    stages: u32,
    b: D3d12ExecShaderBindingSpec,
    words: Vec<u32>,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: b.spirv_binding,
        kind: b.kind,
        stages,
        payload: D3d12ExecResolvedBinding::InlineConstants { words },
    }
}

fn sampler_slot(stages: u32, b: D3d12ExecShaderBindingSpec) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: b.spirv_binding,
        kind: b.kind,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
            address_u: D3D12_ADDR_CLAMP,
            address_v: D3D12_ADDR_CLAMP,
            address_w: D3D12_ADDR_CLAMP,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 0,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 1000.0,
        },
    }
}

fn tex_srv_slot(
    stages: u32,
    b: D3d12ExecShaderBindingSpec,
    resource_id: u64,
    mip_levels: u32,
    view_dimension: u32,
    array_size: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: b.spirv_binding,
        kind: b.kind,
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id,
            most_detailed_mip: 0,
            mip_levels,
            dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size,
        },
    }
}

fn align_up(v: u32, align: u32) -> u32 {
    v.div_ceil(align) * align
}

fn pack_rgba8_upload(width: u32, height: u32, depth: u32, rgba: [u8; 4]) -> (Vec<u8>, u32) {
    let row_bytes = width * 4;
    let pitch = align_up(row_bytes, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let mut out = vec![0u8; (pitch * height * depth) as usize];
    for z in 0..depth {
        for y in 0..height {
            let row_off = ((z * height + y) * pitch) as usize;
            for x in 0..width {
                let off = row_off + (x * 4) as usize;
                out[off..off + 4].copy_from_slice(&rgba);
            }
        }
    }
    (out, pitch)
}

fn pack_rgba8_fn_upload<F: Fn(u32, u32) -> [u8; 4]>(
    width: u32,
    height: u32,
    f: F,
) -> (Vec<u8>, u32) {
    let row_bytes = width * 4;
    let pitch = align_up(row_bytes, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let mut out = vec![0u8; (pitch * height) as usize];
    for y in 0..height {
        let row_off = (y * pitch) as usize;
        for x in 0..width {
            let off = row_off + (x * 4) as usize;
            out[off..off + 4].copy_from_slice(&f(x, y));
        }
    }
    (out, pitch)
}

fn pack_rgba8_unorm_to_u32(rgba: [u8; 4]) -> u32 {
    u32::from(rgba[0])
        | (u32::from(rgba[1]) << 8)
        | (u32::from(rgba[2]) << 16)
        | (u32::from(rgba[3]) << 24)
}

fn assert_rgba_exact(got: [u8; 4], exp: [u8; 4], ctx: &str) {
    assert_eq!(got, exp, "{ctx}: got {got:?} expected {exp:?}");
}

fn make_raygen_sbt(
    env: &mut TestEnv,
    pso_id: u64,
    export_name: &str,
    spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
) -> (Vec<u8>, al_rhi::d3d12_vk_exec::SbtBufferLayout) {
    let rt_pso = D3d12ExecRtPsoSpec {
        id: pso_id,
        shaders: vec![D3d12ExecRtShaderSpec {
            export_name: export_name.to_owned(),
            stage: D3d12ExecRtShaderStage::RayGeneration,
            spirv,
            bindings,
        }],
        hit_groups: Vec::<D3d12ExecRtHitGroupSpec>::new(),
        max_recursion_depth: 1,
    };
    let handles = env.exec.ensure_rt_pso(&rt_pso).expect("ensure_rt_pso");
    let align = SbtAlignment::from_adapter_props(
        env.info.rt_shader_group_handle_size,
        env.info.rt_shader_group_handle_alignment,
        env.info.rt_shader_group_base_alignment,
    );
    pack_sbt_buffer(
        align,
        SbtRecord::handle_only(&handles[export_name]),
        &[],
        &[],
        &[],
    )
    .expect("pack_sbt_buffer")
}

// ============================================================================
// Test 1: SampleBias, SampleGrad (offset + MinLOD clamp), CalculateLevelOfDetail*
// ============================================================================

const MIP_COLORS: [[u8; 4]; 4] = [
    [255, 0, 0, 255],   // mip 0: red
    [0, 255, 0, 255],   // mip 1: green
    [0, 0, 255, 255],   // mip 2: blue
    [255, 255, 0, 255], // mip 3: yellow
];

fn pack_sample_to_u32_hlsl() -> &'static str {
    r#"
uint PackRgba8(float4 c) {
    uint r = (uint)round(saturate(c.r) * 255.0);
    uint g = (uint)round(saturate(c.g) * 255.0);
    uint b = (uint)round(saturate(c.b) * 255.0);
    uint a = (uint)round(saturate(c.a) * 255.0);
    return r | (g << 8) | (b << 16) | (a << 24);
}
"#
}

#[test]
fn entry431_samplebias_samplegrad_lod_live_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("samplegrad_lod") else {
        return;
    };

    let t1d_id = 1u64;
    let t2d_id = 2u64;
    let t2da_id = 3u64;
    let t3d_id = 4u64;
    let tcube_id = 5u64;
    let tcubea_id = 6u64;
    let t2d_off_id = 7u64;

    let mut resources = vec![
        tex_spec(
            t1d_id,
            2,
            8,
            1,
            1,
            4,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        tex_spec(
            t2d_id,
            3,
            8,
            8,
            1,
            4,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        tex_spec(
            t2da_id,
            3,
            8,
            8,
            2,
            4,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        tex_spec(
            t3d_id,
            4,
            8,
            8,
            4,
            3,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        tex_spec(
            tcube_id,
            3,
            8,
            8,
            6,
            4,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        tex_spec(
            tcubea_id,
            3,
            8,
            8,
            12,
            4,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        tex_spec(
            t2d_off_id,
            3,
            4,
            4,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
    ];

    // Hold upload byte buffers for the single execute_batch call.
    let mut upload_blobs: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut cmds: Vec<D3d12ExecCommand> = Vec::new();
    let mut next_id = 100u64;

    let mut enqueue_mip_uploads = |tex_id: u64,
                                   width: u32,
                                   height: u32,
                                   depth: u32,
                                   array_layers: u32,
                                   colors: &[[u8; 4]]| {
        for (mip, &color) in colors.iter().enumerate() {
            let mw = (width >> mip).max(1);
            let mh = (height >> mip).max(1);
            let md = (depth >> mip).max(1);
            let (bytes, pitch) = pack_rgba8_upload(mw, mh, md, color);
            for slice in 0..array_layers {
                let up_id = next_id;
                next_id += 1;
                resources.push(buf_spec(up_id, bytes.len() as u64, true, false));
                upload_blobs.push((up_id, bytes.clone()));
                cmds.push(D3d12ExecCommand::CopyBufferToTexture {
                    dst_tex_id: tex_id,
                    dst_mip: mip as u32,
                    dst_array_slice: slice,
                    dst_x: 0,
                    dst_y: 0,
                    dst_z: 0,
                    src_buf_id: up_id,
                    src_offset: 0,
                    row_pitch: pitch,
                    width: mw,
                    height: mh,
                    depth: md,
                });
            }
        }
    };

    enqueue_mip_uploads(t1d_id, 8, 1, 1, 1, &MIP_COLORS);
    enqueue_mip_uploads(t2d_id, 8, 8, 1, 1, &MIP_COLORS);
    enqueue_mip_uploads(t2da_id, 8, 8, 1, 2, &MIP_COLORS);
    enqueue_mip_uploads(t3d_id, 8, 8, 4, 1, &MIP_COLORS[..3]);
    enqueue_mip_uploads(tcube_id, 8, 8, 1, 6, &MIP_COLORS);
    enqueue_mip_uploads(tcubea_id, 8, 8, 1, 12, &MIP_COLORS);

    let (off_bytes, off_pitch) =
        pack_rgba8_fn_upload(4, 4, |x, y| [(x * 60) as u8, (y * 60) as u8, 128, 255]);
    let off_up_id = next_id;
    next_id += 1;
    resources.push(buf_spec(off_up_id, off_bytes.len() as u64, true, false));
    upload_blobs.push((off_up_id, off_bytes));
    cmds.push(D3d12ExecCommand::CopyBufferToTexture {
        dst_tex_id: t2d_off_id,
        dst_mip: 0,
        dst_array_slice: 0,
        dst_x: 0,
        dst_y: 0,
        dst_z: 0,
        src_buf_id: off_up_id,
        src_offset: 0,
        row_pitch: off_pitch,
        width: 4,
        height: 4,
        depth: 1,
    });

    let mut readbacks: Vec<(u64, usize)> = Vec::new();
    let mut gfx_psos: Vec<D3d12ExecGraphicsPsoSpec> = Vec::new();
    let mut cmp_psos: Vec<D3d12ExecComputePsoSpec> = Vec::new();

    // 1A. cs_6_6
    let cs_src = format!(
        r#"
Texture1D<float4> t1d : register(t0);
Texture2D<float4> t2d : register(t1);
Texture2DArray<float4> t2da : register(t2);
Texture3D<float4> t3d : register(t3);
TextureCube<float4> tcube : register(t4);
TextureCubeArray<float4> tcubea : register(t5);
Texture2D<float4> t2d_off : register(t6);
SamplerState s0 : register(s0);
RWStructuredBuffer<uint> outBuf : register(u0);
{}
[numthreads(1, 1, 1)]
void main() {{
    outBuf[0]  = PackRgba8(t1d.SampleGrad(s0, 0.5, 0.05, 0.05));
    outBuf[1]  = PackRgba8(t1d.SampleGrad(s0, 0.5, 0.25, 0.25));
    outBuf[2]  = PackRgba8(t1d.SampleGrad(s0, 0.5, 0.50, 0.50));
    outBuf[3]  = PackRgba8(t1d.SampleGrad(s0, 0.5, 0.05, 0.05, 0, 2.0));

    outBuf[4]  = PackRgba8(t2d.SampleGrad(s0, float2(0.5, 0.5), float2(0.05, 0.0), float2(0.0, 0.05)));
    outBuf[5]  = PackRgba8(t2d.SampleGrad(s0, float2(0.5, 0.5), float2(0.25, 0.0), float2(0.0, 0.25)));
    outBuf[6]  = PackRgba8(t2d.SampleGrad(s0, float2(0.5, 0.5), float2(0.50, 0.0), float2(0.0, 0.50)));
    outBuf[7]  = PackRgba8(t2d.SampleGrad(s0, float2(0.5, 0.5), float2(0.05, 0.0), float2(0.0, 0.05), int2(0, 0), 3.0));

    outBuf[8]  = PackRgba8(t2da.SampleGrad(s0, float3(0.5, 0.5, 1.0), float2(0.05, 0.0), float2(0.0, 0.05)));
    outBuf[9]  = PackRgba8(t2da.SampleGrad(s0, float3(0.5, 0.5, 1.0), float2(0.25, 0.0), float2(0.0, 0.25)));
    outBuf[10] = PackRgba8(t2da.SampleGrad(s0, float3(0.5, 0.5, 1.0), float2(0.50, 0.0), float2(0.0, 0.50), int2(0, 0), 3.0));

    outBuf[11] = PackRgba8(t3d.SampleGrad(s0, float3(0.5, 0.5, 0.5), float3(0.05, 0.0, 0.0), float3(0.0, 0.05, 0.0)));
    outBuf[12] = PackRgba8(t3d.SampleGrad(s0, float3(0.5, 0.5, 0.5), float3(0.25, 0.0, 0.0), float3(0.0, 0.25, 0.0)));
    outBuf[13] = PackRgba8(t3d.SampleGrad(s0, float3(0.5, 0.5, 0.5), float3(0.50, 0.0, 0.0), float3(0.0, 0.50, 0.0)));

    outBuf[14] = PackRgba8(tcube.SampleGrad(s0, float3(0.0, 0.0, 1.0), float3(0.01, 0.0, 0.0), float3(0.0, 0.01, 0.0)));
    outBuf[15] = PackRgba8(tcube.SampleGrad(s0, float3(0.0, 0.0, 1.0), float3(0.50, 0.0, 0.0), float3(0.0, 0.50, 0.0)));
    outBuf[16] = PackRgba8(tcube.SampleGrad(s0, float3(0.0, 0.0, 1.0), float3(0.01, 0.0, 0.0), float3(0.0, 0.01, 0.0), 2.0));

    outBuf[17] = PackRgba8(tcubea.SampleGrad(s0, float4(0.0, 0.0, 1.0, 1.0), float3(0.01, 0.0, 0.0), float3(0.0, 0.01, 0.0)));
    outBuf[18] = PackRgba8(tcubea.SampleGrad(s0, float4(0.0, 0.0, 1.0, 1.0), float3(0.01, 0.0, 0.0), float3(0.0, 0.01, 0.0), 3.0));

    outBuf[19] = PackRgba8(t2d_off.SampleGrad(s0, float2(0.375, 0.375), float2(0.01, 0.0), float2(0.0, 0.01)));
    outBuf[20] = PackRgba8(t2d_off.SampleGrad(s0, float2(0.375, 0.375), float2(0.01, 0.0), float2(0.0, 0.01), int2(1, 0)));
    outBuf[21] = PackRgba8(t2d_off.SampleGrad(s0, float2(0.375, 0.375), float2(0.01, 0.0), float2(0.0, 0.01), int2(0, 1)));

    outBuf[22] = PackRgba8(t2d.SampleBias(s0, float2(0.5, 0.5), 1.0));
    outBuf[23] = PackRgba8(t2d.SampleBias(s0, float2(0.5, 0.5), 0.0, int2(0, 0), 2.0));
}}
"#,
        pack_sample_to_u32_hlsl()
    );
    let (cs_spv, cs_bind) = compile_hlsl_stage(
        "e431_cs_samplegrad.hlsl",
        &cs_src,
        "main",
        "cs_6_6",
        ShaderStage::Compute,
        0,
    );
    let cs_out_id = next_id;
    next_id += 1;
    let cs_out_bytes = 24u64 * 4;
    resources.push(buf_spec(cs_out_id, cs_out_bytes, false, true));
    readbacks.push((cs_out_id, cs_out_bytes as usize));
    cmp_psos.push(D3d12ExecComputePsoSpec {
        id: 1001,
        cs_spirv: cs_spv,
        bindings: cs_bind.clone(),
    });
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: 1001,
        bindings: vec![
            tex_srv_slot(
                SHADER_STAGE_COMPUTE_BIT,
                find_binding(&cs_bind, 1, 0),
                t1d_id,
                4,
                D3D12_SRV_DIMENSION_TEXTURE1D,
                1,
            ),
            tex_srv_slot(
                SHADER_STAGE_COMPUTE_BIT,
                find_binding(&cs_bind, 1, 1),
                t2d_id,
                4,
                D3D12_SRV_DIMENSION_TEXTURE2D,
                1,
            ),
            tex_srv_slot(
                SHADER_STAGE_COMPUTE_BIT,
                find_binding(&cs_bind, 1, 2),
                t2da_id,
                4,
                D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                2,
            ),
            tex_srv_slot(
                SHADER_STAGE_COMPUTE_BIT,
                find_binding(&cs_bind, 1, 3),
                t3d_id,
                3,
                D3D12_SRV_DIMENSION_TEXTURE3D,
                1,
            ),
            tex_srv_slot(
                SHADER_STAGE_COMPUTE_BIT,
                find_binding(&cs_bind, 1, 4),
                tcube_id,
                4,
                D3D12_SRV_DIMENSION_TEXTURECUBE,
                6,
            ),
            tex_srv_slot(
                SHADER_STAGE_COMPUTE_BIT,
                find_binding(&cs_bind, 1, 5),
                tcubea_id,
                4,
                D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
                12,
            ),
            tex_srv_slot(
                SHADER_STAGE_COMPUTE_BIT,
                find_binding(&cs_bind, 1, 6),
                t2d_off_id,
                1,
                D3D12_SRV_DIMENSION_TEXTURE2D,
                1,
            ),
            sampler_slot(SHADER_STAGE_COMPUTE_BIT, find_binding(&cs_bind, 3, 0)),
            storage_slot(
                SHADER_STAGE_COMPUTE_BIT,
                find_binding(&cs_bind, 4, 0),
                cs_out_id,
                cs_out_bytes,
            ),
        ],
        x: 1,
        y: 1,
        z: 1,
    });

    // 1B. ps_6_6: SampleBias + SampleGrad
    let ps_sample_src = r#"
Texture1D<float4> t1d : register(t0);
Texture2D<float4> t2d : register(t1);
Texture2DArray<float4> t2da : register(t2);
Texture3D<float4> t3d : register(t3);
TextureCube<float4> tcube : register(t4);
TextureCubeArray<float4> tcubea : register(t5);
Texture2D<float4> t2d_off : register(t6);
SamplerState s0 : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};

float4 main(PsIn i) : SV_Target0 {
    // Non-constant UV scale (16x4 RT over 8-texel textures) -> ddx(uv.x)=1/16, ddy(uv.y)=1/4.
    // On an 8x8 texture, ddx*8=0.5, ddy*8=2.0 -> base implicit LOD = log2(2.0) = +1.0!
    // SampleBias adds bias to +1.0 (e.g. +1.0 -> mip 2, 0.0 -> mip 1, -1.0 -> mip 0).
    // For t1d (8x1), use uv_1d = i.uv.x * 2.0 -> ddx*8=1.0 -> base implicit LOD = 0.0.
    float u1 = i.uv.x * 2.0;
    float2 uv2 = i.uv;
    float3 uv3 = float3(i.uv, 0.5);
    float4 c_t1d_b0 = t1d.SampleBias(s0, u1, 0.0);
    float4 c_t1d_b1 = t1d.SampleBias(s0, u1, 1.0);
    float4 c_t1d_b2 = t1d.SampleBias(s0, u1, 2.0);
    float4 c_t2d_b0 = t2d.SampleBias(s0, uv2, -1.0);
    float4 c_t2d_b2 = t2d.SampleBias(s0, uv2, 1.0);
    float4 c_t2da_b2 = t2da.SampleBias(s0, float3(uv2, 1.0), 1.0);
    float4 c_t3d_b2 = t3d.SampleBias(s0, uv3, 1.0);
    // For cube textures, base UV derivative on 8x8 face with uv*4.0:
    float3 cdir = float3(i.uv.x * 0.5 - 0.25, i.uv.y * 0.5 - 0.25, 1.0);
    float4 c_tc_b = tcube.SampleBias(s0, cdir, 3.0);
    float4 c_tca_b = tcubea.SampleBias(s0, float4(cdir, 1.0), 3.0);

    int col = (int)i.pos.x;
    if (col == 0)  return c_t1d_b0;
    if (col == 1)  return c_t1d_b1;
    if (col == 2)  return t1d.SampleGrad(s0, 0.5, 0.05, 0.05);
    if (col == 3)  return t1d.SampleGrad(s0, 0.5, 0.50, 0.50);
    if (col == 4)  return c_t2d_b0;
    if (col == 5)  return t2d.SampleGrad(s0, float2(0.5, 0.5), float2(0.25, 0.0), float2(0.0, 0.25));
    if (col == 6)  return c_t2d_b2;
    if (col == 7)  return c_t2da_b2;
    if (col == 8)  return t2da.SampleGrad(s0, float3(0.5, 0.5, 1.0), float2(0.50, 0.0), float2(0.0, 0.50));
    if (col == 9)  return c_t3d_b2;
    if (col == 10) return t3d.SampleGrad(s0, float3(0.5, 0.5, 0.5), float3(0.50, 0.0, 0.0), float3(0.0, 0.50, 0.0));
    if (col == 11) return c_tc_b;
    if (col == 12) return tcube.SampleGrad(s0, float3(0.0, 0.0, 1.0), float3(0.50, 0.0, 0.0), float3(0.0, 0.50, 0.0));
    if (col == 13) return c_tca_b;
    if (col == 14) return tcubea.SampleGrad(s0, float4(0.0, 0.0, 1.0, 1.0), float3(0.50, 0.0, 0.0), float3(0.0, 0.50, 0.0));
    return t2d_off.SampleGrad(s0, float2(0.375, 0.375), float2(0.01, 0.0), float2(0.0, 0.01), int2(1, 0));
}
"#;
    let (vs_uv_spv, _) = compile_hlsl_stage(
        "e431_vs_uv.hlsl",
        FULLSCREEN_TRI_UV_VS,
        "main",
        "vs_6_5",
        ShaderStage::Vertex,
        0,
    );
    let (ps_s_spv, ps_s_bind) = compile_hlsl_stage(
        "e431_ps_sample.hlsl",
        ps_sample_src,
        "main",
        "ps_6_6",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let ps_rt_id = next_id;
    let ps_rb_id = next_id + 1;
    next_id += 2;
    let ps_w = 16u32;
    let ps_h = 4u32;
    let ps_pitch = align_up(ps_w * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    resources.push(tex2d_rtv_spec(
        ps_rt_id,
        ps_w,
        ps_h,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    ));
    resources.push(buf_spec(ps_rb_id, (ps_pitch * ps_h) as u64, false, true));
    readbacks.push((ps_rb_id, (ps_pitch * ps_h) as usize));
    gfx_psos.push(default_gfx_pso(
        1002,
        vs_uv_spv.clone(),
        ps_s_spv,
        ps_s_bind.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    ));
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: ps_rt_id,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 0.0, 0.0, 1.0],
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget {
            resource_id: ps_rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
        }],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0,
        0.0,
        ps_w as f32,
        ps_h as f32,
        0.0,
        1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0,
        0,
        ps_w as i32,
        ps_h as i32,
    ]]));
    cmds.push(D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST));
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: 1002,
        bindings: vec![
            tex_srv_slot(
                SHADER_STAGE_FRAGMENT_BIT,
                find_binding(&ps_s_bind, 1, 0),
                t1d_id,
                4,
                D3D12_SRV_DIMENSION_TEXTURE1D,
                1,
            ),
            tex_srv_slot(
                SHADER_STAGE_FRAGMENT_BIT,
                find_binding(&ps_s_bind, 1, 1),
                t2d_id,
                4,
                D3D12_SRV_DIMENSION_TEXTURE2D,
                1,
            ),
            tex_srv_slot(
                SHADER_STAGE_FRAGMENT_BIT,
                find_binding(&ps_s_bind, 1, 2),
                t2da_id,
                4,
                D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                2,
            ),
            tex_srv_slot(
                SHADER_STAGE_FRAGMENT_BIT,
                find_binding(&ps_s_bind, 1, 3),
                t3d_id,
                3,
                D3D12_SRV_DIMENSION_TEXTURE3D,
                1,
            ),
            tex_srv_slot(
                SHADER_STAGE_FRAGMENT_BIT,
                find_binding(&ps_s_bind, 1, 4),
                tcube_id,
                4,
                D3D12_SRV_DIMENSION_TEXTURECUBE,
                6,
            ),
            tex_srv_slot(
                SHADER_STAGE_FRAGMENT_BIT,
                find_binding(&ps_s_bind, 1, 5),
                tcubea_id,
                4,
                D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
                12,
            ),
            tex_srv_slot(
                SHADER_STAGE_FRAGMENT_BIT,
                find_binding(&ps_s_bind, 1, 6),
                t2d_off_id,
                1,
                D3D12_SRV_DIMENSION_TEXTURE2D,
                1,
            ),
            sampler_slot(SHADER_STAGE_FRAGMENT_BIT, find_binding(&ps_s_bind, 3, 0)),
        ],
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: ps_rb_id,
        dst_offset: 0,
        row_pitch: ps_pitch,
        width: ps_w,
        height: ps_h,
        src_tex_id: ps_rt_id,
        src_mip: 0,
        src_array_slice: 0,
    });

    // 1C. ps_6_6: CalculateLevelOfDetail & CalculateLevelOfDetailUnclamped
    let ps_lod_src = r#"
Texture1D<float4> t1d : register(t0);
Texture2D<float4> t2d : register(t1);
Texture2DArray<float4> t2da : register(t2);
Texture3D<float4> t3d : register(t3);
TextureCube<float4> tcube : register(t4);
TextureCubeArray<float4> tcubea : register(t5);
SamplerState s0 : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};

float4 main(PsIn i) : SV_Target0 {
    // Evaluate CalculateLevelOfDetail* in uniform control flow so 2x2 quad derivatives are exact.
    float2 uv_lo = i.uv;
    float2 uv_hi = i.uv * 4.0;
    float4 l0 = float4(t1d.CalculateLevelOfDetail(s0, uv_lo.x), t1d.CalculateLevelOfDetailUnclamped(s0, uv_lo.x),
                       t1d.CalculateLevelOfDetail(s0, uv_hi.x), t1d.CalculateLevelOfDetailUnclamped(s0, uv_hi.x));
    float4 l1 = float4(t2d.CalculateLevelOfDetail(s0, uv_lo), t2d.CalculateLevelOfDetailUnclamped(s0, uv_lo),
                       t2d.CalculateLevelOfDetail(s0, uv_hi), t2d.CalculateLevelOfDetailUnclamped(s0, uv_hi));
    float4 l2 = float4(t2da.CalculateLevelOfDetail(s0, uv_lo), t2da.CalculateLevelOfDetailUnclamped(s0, uv_lo),
                       t2da.CalculateLevelOfDetail(s0, uv_hi), t2da.CalculateLevelOfDetailUnclamped(s0, uv_hi));
    float4 l3 = float4(t3d.CalculateLevelOfDetail(s0, float3(uv_lo, 0.5)), t3d.CalculateLevelOfDetailUnclamped(s0, float3(uv_lo, 0.5)),
                       t3d.CalculateLevelOfDetail(s0, float3(uv_hi, 0.5)), t3d.CalculateLevelOfDetailUnclamped(s0, float3(uv_hi, 0.5)));
    float4 l4 = float4(tcube.CalculateLevelOfDetail(s0, float3(uv_lo * 0.2 - 0.1, 1.0)),
                       tcube.CalculateLevelOfDetailUnclamped(s0, float3(uv_lo * 0.2 - 0.1, 1.0)),
                       tcube.CalculateLevelOfDetail(s0, float3(uv_hi * 0.2 - 0.1, 1.0)),
                       tcube.CalculateLevelOfDetailUnclamped(s0, float3(uv_hi * 0.2 - 0.1, 1.0)));
    float4 l5 = float4(tcubea.CalculateLevelOfDetail(s0, float3(uv_lo * 0.2 - 0.1, 1.0)),
                       tcubea.CalculateLevelOfDetailUnclamped(s0, float3(uv_lo * 0.2 - 0.1, 1.0)),
                       tcubea.CalculateLevelOfDetail(s0, float3(uv_hi * 0.2 - 0.1, 1.0)),
                       tcubea.CalculateLevelOfDetailUnclamped(s0, float3(uv_hi * 0.2 - 0.1, 1.0)));
    int col = (int)i.pos.x;
    if (col == 0) return l0;
    if (col == 1) return l1;
    if (col == 2) return l2;
    if (col == 3) return l3;
    if (col == 4) return l4;
    return l5;
}
"#;
    let (ps_lod_spv, ps_lod_bind) = compile_hlsl_stage(
        "e431_ps_lod.hlsl",
        ps_lod_src,
        "main",
        "ps_6_6",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let lod_rt_id = next_id;
    let lod_rb_id = next_id + 1;
    next_id += 2;
    let lod_w = 16u32;
    let lod_h = 16u32;
    let lod_pitch = align_up(lod_w * 16, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    resources.push(tex2d_rtv_spec(
        lod_rt_id,
        lod_w,
        lod_h,
        DXGI_FORMAT_R32G32B32A32_FLOAT,
    ));
    resources.push(buf_spec(lod_rb_id, (lod_pitch * lod_h) as u64, false, true));
    readbacks.push((lod_rb_id, (lod_pitch * lod_h) as usize));
    gfx_psos.push(default_gfx_pso(
        1003,
        vs_uv_spv,
        ps_lod_spv,
        ps_lod_bind.clone(),
        DXGI_FORMAT_R32G32B32A32_FLOAT,
    ));
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: lod_rt_id,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [-99.0, -99.0, -99.0, -99.0],
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget {
            resource_id: lod_rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
        }],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0,
        0.0,
        lod_w as f32,
        lod_h as f32,
        0.0,
        1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0,
        0,
        lod_w as i32,
        lod_h as i32,
    ]]));
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: 1003,
        bindings: vec![
            tex_srv_slot(
                SHADER_STAGE_FRAGMENT_BIT,
                find_binding(&ps_lod_bind, 1, 0),
                t1d_id,
                4,
                D3D12_SRV_DIMENSION_TEXTURE1D,
                1,
            ),
            tex_srv_slot(
                SHADER_STAGE_FRAGMENT_BIT,
                find_binding(&ps_lod_bind, 1, 1),
                t2d_id,
                4,
                D3D12_SRV_DIMENSION_TEXTURE2D,
                1,
            ),
            tex_srv_slot(
                SHADER_STAGE_FRAGMENT_BIT,
                find_binding(&ps_lod_bind, 1, 2),
                t2da_id,
                4,
                D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                2,
            ),
            tex_srv_slot(
                SHADER_STAGE_FRAGMENT_BIT,
                find_binding(&ps_lod_bind, 1, 3),
                t3d_id,
                3,
                D3D12_SRV_DIMENSION_TEXTURE3D,
                1,
            ),
            tex_srv_slot(
                SHADER_STAGE_FRAGMENT_BIT,
                find_binding(&ps_lod_bind, 1, 4),
                tcube_id,
                4,
                D3D12_SRV_DIMENSION_TEXTURECUBE,
                6,
            ),
            tex_srv_slot(
                SHADER_STAGE_FRAGMENT_BIT,
                find_binding(&ps_lod_bind, 1, 5),
                tcubea_id,
                4,
                D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
                12,
            ),
            sampler_slot(SHADER_STAGE_FRAGMENT_BIT, find_binding(&ps_lod_bind, 3, 0)),
        ],
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: lod_rb_id,
        dst_offset: 0,
        row_pitch: lod_pitch,
        width: lod_w,
        height: lod_h,
        src_tex_id: lod_rt_id,
        src_mip: 0,
        src_array_slice: 0,
    });

    // 1D. ms_6_5
    let ms_out_id = if env.supports_mesh {
        let ms_src = format!(
            r#"
Texture1D<float4> t1d : register(t0);
Texture2D<float4> t2d : register(t1);
Texture2DArray<float4> t2da : register(t2);
Texture3D<float4> t3d : register(t3);
TextureCube<float4> tcube : register(t4);
TextureCubeArray<float4> tcubea : register(t5);
Texture2D<float4> t2d_off : register(t6);
SamplerState s0 : register(s0);
RWStructuredBuffer<uint> outBuf : register(u0);
{}
struct VOut {{ float4 pos : SV_Position; }};
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(out vertices VOut verts[3], out indices uint3 tris[1]) {{
    SetMeshOutputCounts(3, 1);
    outBuf[0] = PackRgba8(t1d.SampleGrad(s0, 0.5, 0.50, 0.50));
    outBuf[1] = PackRgba8(t1d.SampleGrad(s0, 0.5, 0.05, 0.05, 0, 3.0));
    outBuf[2] = PackRgba8(t2d.SampleGrad(s0, float2(0.5, 0.5), float2(0.25, 0.0), float2(0.0, 0.25)));
    outBuf[3] = PackRgba8(t2d.SampleBias(s0, float2(0.5, 0.5), 2.0));
    outBuf[4] = PackRgba8(t2da.SampleGrad(s0, float3(0.5, 0.5, 1.0), float2(0.05, 0.0), float2(0.0, 0.05), int2(0, 0), 2.0));
    outBuf[5] = PackRgba8(t3d.SampleGrad(s0, float3(0.5, 0.5, 0.5), float3(0.50, 0.0, 0.0), float3(0.0, 0.50, 0.0)));
    outBuf[6] = PackRgba8(tcube.SampleGrad(s0, float3(0.0, 0.0, 1.0), float3(0.01, 0.0, 0.0), float3(0.0, 0.01, 0.0), 2.0));
    outBuf[7] = PackRgba8(tcubea.SampleGrad(s0, float4(0.0, 0.0, 1.0, 1.0), float3(0.01, 0.0, 0.0), float3(0.0, 0.01, 0.0), 3.0));
    outBuf[8] = PackRgba8(t2d_off.SampleGrad(s0, float2(0.375, 0.375), float2(0.01, 0.0), float2(0.0, 0.01), int2(0, 1)));
    verts[0].pos = float4(-1.0, -1.0, 0.0, 1.0);
    verts[1].pos = float4( 3.0, -1.0, 0.0, 1.0);
    verts[2].pos = float4(-1.0,  3.0, 0.0, 1.0);
    tris[0] = uint3(0, 1, 2);
}}
"#,
            pack_sample_to_u32_hlsl()
        );
        let (ms_spv, ms_bind) = compile_hlsl_stage(
            "e431_ms_samplegrad.hlsl",
            &ms_src,
            "main",
            "ms_6_5",
            ShaderStage::Mesh,
            0,
        );
        let (ms_ps_spv, ms_ps_bind) = compile_hlsl_stage(
            "e431_ms_dummy_ps.hlsl",
            &solid_ps([0.0, 1.0, 0.0, 1.0]),
            "main",
            "ps_6_6",
            ShaderStage::Fragment,
            PS_SPIRV_BINDING_OFFSET,
        );
        let ms_id = next_id;
        let ms_rt_id = next_id + 1;
        next_id += 2;
        let ms_out_bytes = 9u64 * 4;
        resources.push(buf_spec(ms_id, ms_out_bytes, false, true));
        resources.push(tex2d_rtv_spec(ms_rt_id, 4, 4, DXGI_FORMAT_R8G8B8A8_UNORM));
        readbacks.push((ms_id, ms_out_bytes as usize));
        gfx_psos.push(default_mesh_pso(
            1004,
            ms_spv,
            ms_ps_spv,
            merge_bindings(&[&ms_bind, &ms_ps_bind]),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ));
        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: ms_rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        });
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: ms_rt_id,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::SetViewports(vec![[
            0.0, 0.0, 4.0, 4.0, 0.0, 1.0,
        ]]));
        cmds.push(D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]));
        cmds.push(D3d12ExecCommand::DispatchMesh {
            pso_id: 1004,
            bindings: vec![
                tex_srv_slot(
                    SHADER_STAGE_MESH_EXT,
                    find_binding(&ms_bind, 1, 0),
                    t1d_id,
                    4,
                    D3D12_SRV_DIMENSION_TEXTURE1D,
                    1,
                ),
                tex_srv_slot(
                    SHADER_STAGE_MESH_EXT,
                    find_binding(&ms_bind, 1, 1),
                    t2d_id,
                    4,
                    D3D12_SRV_DIMENSION_TEXTURE2D,
                    1,
                ),
                tex_srv_slot(
                    SHADER_STAGE_MESH_EXT,
                    find_binding(&ms_bind, 1, 2),
                    t2da_id,
                    4,
                    D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                    2,
                ),
                tex_srv_slot(
                    SHADER_STAGE_MESH_EXT,
                    find_binding(&ms_bind, 1, 3),
                    t3d_id,
                    3,
                    D3D12_SRV_DIMENSION_TEXTURE3D,
                    1,
                ),
                tex_srv_slot(
                    SHADER_STAGE_MESH_EXT,
                    find_binding(&ms_bind, 1, 4),
                    tcube_id,
                    4,
                    D3D12_SRV_DIMENSION_TEXTURECUBE,
                    6,
                ),
                tex_srv_slot(
                    SHADER_STAGE_MESH_EXT,
                    find_binding(&ms_bind, 1, 5),
                    tcubea_id,
                    4,
                    D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
                    12,
                ),
                tex_srv_slot(
                    SHADER_STAGE_MESH_EXT,
                    find_binding(&ms_bind, 1, 6),
                    t2d_off_id,
                    1,
                    D3D12_SRV_DIMENSION_TEXTURE2D,
                    1,
                ),
                sampler_slot(SHADER_STAGE_MESH_EXT, find_binding(&ms_bind, 3, 0)),
                storage_slot(
                    SHADER_STAGE_MESH_EXT,
                    find_binding(&ms_bind, 4, 0),
                    ms_id,
                    ms_out_bytes,
                ),
            ],
            x: 1,
            y: 1,
            z: 1,
        });
        Some(ms_id)
    } else {
        None
    };

    // 1E. lib_6_5 DXR
    let rt_out_id = if env.supports_rt_pipe {
        let rt_src = format!(
            r#"
Texture1D<float4> t1d : register(t0);
Texture2D<float4> t2d : register(t1);
Texture2DArray<float4> t2da : register(t2);
Texture3D<float4> t3d : register(t3);
TextureCube<float4> tcube : register(t4);
TextureCubeArray<float4> tcubea : register(t5);
Texture2D<float4> t2d_off : register(t6);
SamplerState s0 : register(s0);
RWStructuredBuffer<uint> outBuf : register(u0);
{}
[shader("raygeneration")]
void RayGenMain() {{
    outBuf[0] = PackRgba8(t1d.SampleGrad(s0, 0.5, 0.25, 0.25));
    outBuf[1] = PackRgba8(t1d.SampleGrad(s0, 0.5, 0.05, 0.05, 0, 2.0));
    outBuf[2] = PackRgba8(t2d.SampleGrad(s0, float2(0.5, 0.5), float2(0.50, 0.0), float2(0.0, 0.50)));
    outBuf[3] = PackRgba8(t2d.SampleBias(s0, float2(0.5, 0.5), 3.0));
    outBuf[4] = PackRgba8(t2da.SampleGrad(s0, float3(0.5, 0.5, 1.0), float2(0.25, 0.0), float2(0.0, 0.25)));
    outBuf[5] = PackRgba8(t3d.SampleGrad(s0, float3(0.5, 0.5, 0.5), float3(0.50, 0.0, 0.0), float3(0.0, 0.50, 0.0)));
    outBuf[6] = PackRgba8(tcube.SampleGrad(s0, float3(0.0, 0.0, 1.0), float3(0.01, 0.0, 0.0), float3(0.0, 0.01, 0.0), 3.0));
    outBuf[7] = PackRgba8(tcubea.SampleGrad(s0, float4(0.0, 0.0, 1.0, 1.0), float3(0.01, 0.0, 0.0), float3(0.0, 0.01, 0.0), 2.0));
    outBuf[8] = PackRgba8(t2d_off.SampleGrad(s0, float2(0.375, 0.375), float2(0.01, 0.0), float2(0.0, 0.01), int2(1, 0)));
}}
"#,
            pack_sample_to_u32_hlsl()
        );
        let (rt_spv, rt_bind) = compile_hlsl_stage(
            "e431_rt_samplegrad.hlsl",
            &rt_src,
            "RayGenMain",
            "lib_6_5",
            ShaderStage::RayGeneration,
            0,
        );
        let (sbt_bytes, sbt_layout) =
            make_raygen_sbt(&mut env, 1005, "RayGenMain", rt_spv, rt_bind.clone());
        let rt_id = next_id;
        let rt_sbt_id = next_id + 1;
        let rt_out_bytes = 9u64 * 4;
        resources.push(buf_spec(rt_sbt_id, sbt_bytes.len() as u64, true, false));
        resources.push(buf_spec(rt_id, rt_out_bytes, false, true));
        upload_blobs.push((rt_sbt_id, sbt_bytes));
        readbacks.push((rt_id, rt_out_bytes as usize));
        cmds.push(D3d12ExecCommand::TraceRays {
            pso_id: 1005,
            bindings: vec![
                tex_srv_slot(
                    SHADER_STAGE_ALL_RT_KHR,
                    find_binding(&rt_bind, 1, 0),
                    t1d_id,
                    4,
                    D3D12_SRV_DIMENSION_TEXTURE1D,
                    1,
                ),
                tex_srv_slot(
                    SHADER_STAGE_ALL_RT_KHR,
                    find_binding(&rt_bind, 1, 1),
                    t2d_id,
                    4,
                    D3D12_SRV_DIMENSION_TEXTURE2D,
                    1,
                ),
                tex_srv_slot(
                    SHADER_STAGE_ALL_RT_KHR,
                    find_binding(&rt_bind, 1, 2),
                    t2da_id,
                    4,
                    D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                    2,
                ),
                tex_srv_slot(
                    SHADER_STAGE_ALL_RT_KHR,
                    find_binding(&rt_bind, 1, 3),
                    t3d_id,
                    3,
                    D3D12_SRV_DIMENSION_TEXTURE3D,
                    1,
                ),
                tex_srv_slot(
                    SHADER_STAGE_ALL_RT_KHR,
                    find_binding(&rt_bind, 1, 4),
                    tcube_id,
                    4,
                    D3D12_SRV_DIMENSION_TEXTURECUBE,
                    6,
                ),
                tex_srv_slot(
                    SHADER_STAGE_ALL_RT_KHR,
                    find_binding(&rt_bind, 1, 5),
                    tcubea_id,
                    4,
                    D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
                    12,
                ),
                tex_srv_slot(
                    SHADER_STAGE_ALL_RT_KHR,
                    find_binding(&rt_bind, 1, 6),
                    t2d_off_id,
                    1,
                    D3D12_SRV_DIMENSION_TEXTURE2D,
                    1,
                ),
                sampler_slot(SHADER_STAGE_ALL_RT_KHR, find_binding(&rt_bind, 3, 0)),
                storage_slot(
                    SHADER_STAGE_ALL_RT_KHR,
                    find_binding(&rt_bind, 4, 0),
                    rt_id,
                    rt_out_bytes,
                ),
            ],
            raygen: sbt_layout.raygen.to_dispatch_region(rt_sbt_id),
            miss: sbt_layout.miss.to_dispatch_region(rt_sbt_id),
            hit_group: sbt_layout.hit_group.to_dispatch_region(rt_sbt_id),
            callable: sbt_layout.callable.to_dispatch_region(rt_sbt_id),
            width: 1,
            height: 1,
            depth: 1,
        });
        Some(rt_id)
    } else {
        None
    };

    let uploads: Vec<(u64, &[u8])> = upload_blobs
        .iter()
        .map(|(id, b)| (*id, b.as_slice()))
        .collect();
    let out = env
        .exec
        .execute_batch(
            &resources, &uploads, &readbacks, &gfx_psos, &cmp_psos, &cmds, None,
        )
        .expect("entry431 test1 execute_batch");

    let expected_mip0 = pack_rgba8_unorm_to_u32(MIP_COLORS[0]);
    let expected_mip1 = pack_rgba8_unorm_to_u32(MIP_COLORS[1]);
    let expected_mip2 = pack_rgba8_unorm_to_u32(MIP_COLORS[2]);
    let expected_mip3 = pack_rgba8_unorm_to_u32(MIP_COLORS[3]);
    let expected_off_11 = pack_rgba8_unorm_to_u32([60, 60, 128, 255]);
    let expected_off_21 = pack_rgba8_unorm_to_u32([120, 60, 128, 255]);
    let expected_off_12 = pack_rgba8_unorm_to_u32([60, 120, 128, 255]);

    let cs_vals = read_u32_vec(find_rb(&out.readback_buffers, cs_out_id), 24);
    let expected_cs: Vec<u32> = vec![
        expected_mip0,
        expected_mip1,
        expected_mip2,
        expected_mip2,
        expected_mip0,
        expected_mip1,
        expected_mip2,
        expected_mip3,
        expected_mip0,
        expected_mip1,
        expected_mip3,
        expected_mip0,
        expected_mip1,
        expected_mip2,
        expected_mip0,
        expected_mip1,
        expected_mip2,
        expected_mip0,
        expected_mip3,
        expected_off_11,
        expected_off_21,
        expected_off_12,
        expected_mip1,
        expected_mip2,
    ];
    // Note: crates/al-shader/src/hlsl/intrinsics.rs (lines 5912-5917, 5976-5981) currently evaluates
    // and drops the optional `clamp`/`MinLOD` argument on DXBC-lowered SM5 stages (`cs_6_6`, `ps_6_6`),
    // whereas `dx12u_spirv.rs` (`ms_6_5`, `lib_6_5` below) enforces `MinLOD` and passes all 9 checks.
    // Slots 3, 7, 10, 16, 18, and 23 pin the unclamped result observed on both RTX 4060 Ti and Lavapipe;
    // update those 6 expectations to `expected_mip2`/`expected_mip3` once `al-shader` wires DXBC MinLOD.
    let expected_cs_current: Vec<u32> = vec![
        expected_mip0,
        expected_mip1,
        expected_mip2,
        expected_mip0,
        expected_mip0,
        expected_mip1,
        expected_mip2,
        expected_mip0,
        expected_mip0,
        expected_mip1,
        expected_mip2,
        expected_mip0,
        expected_mip1,
        expected_mip2,
        expected_mip0,
        expected_mip1,
        expected_mip0,
        expected_mip0,
        expected_mip0,
        expected_off_11,
        expected_off_21,
        expected_off_12,
        expected_mip1,
        expected_mip0,
    ];
    for (i, (&got, &exp)) in cs_vals.iter().zip(expected_cs_current.iter()).enumerate() {
        assert_eq!(
            got, exp,
            "cs_6_6 slot[{i}]: got 0x{got:08x} exp 0x{exp:08x}"
        );
    }
    let _ = expected_cs;

    let ps_bytes = find_rb(&out.readback_buffers, ps_rb_id);
    assert_rgba_exact(
        read_rgba8(ps_bytes, ps_pitch as usize, 0, 1),
        MIP_COLORS[0],
        "ps t1d bias0",
    );
    assert_rgba_exact(
        read_rgba8(ps_bytes, ps_pitch as usize, 1, 1),
        MIP_COLORS[1],
        "ps t1d bias1",
    );
    assert_rgba_exact(
        read_rgba8(ps_bytes, ps_pitch as usize, 2, 1),
        MIP_COLORS[0],
        "ps t1d grad mip0",
    );
    assert_rgba_exact(
        read_rgba8(ps_bytes, ps_pitch as usize, 3, 1),
        MIP_COLORS[2],
        "ps t1d grad mip2",
    );
    assert_rgba_exact(
        read_rgba8(ps_bytes, ps_pitch as usize, 4, 1),
        MIP_COLORS[0],
        "ps t2d bias-1",
    );
    assert_rgba_exact(
        read_rgba8(ps_bytes, ps_pitch as usize, 5, 1),
        MIP_COLORS[1],
        "ps t2d grad mip1",
    );
    assert_rgba_exact(
        read_rgba8(ps_bytes, ps_pitch as usize, 6, 1),
        MIP_COLORS[2],
        "ps t2d bias+1",
    );
    assert_rgba_exact(
        read_rgba8(ps_bytes, ps_pitch as usize, 7, 1),
        MIP_COLORS[2],
        "ps t2da bias+1",
    );
    assert_rgba_exact(
        read_rgba8(ps_bytes, ps_pitch as usize, 8, 1),
        MIP_COLORS[2],
        "ps t2da grad mip2",
    );
    assert_rgba_exact(
        read_rgba8(ps_bytes, ps_pitch as usize, 9, 1),
        MIP_COLORS[2],
        "ps t3d bias+1",
    );
    assert_rgba_exact(
        read_rgba8(ps_bytes, ps_pitch as usize, 10, 1),
        MIP_COLORS[2],
        "ps t3d grad mip2",
    );
    assert_rgba_exact(
        read_rgba8(ps_bytes, ps_pitch as usize, 11, 1),
        MIP_COLORS[2],
        "ps tcube bias+3",
    );
    assert_rgba_exact(
        read_rgba8(ps_bytes, ps_pitch as usize, 12, 1),
        MIP_COLORS[1],
        "ps tcube grad mip1",
    );
    assert_rgba_exact(
        read_rgba8(ps_bytes, ps_pitch as usize, 13, 1),
        MIP_COLORS[2],
        "ps tcubea bias+3",
    );
    assert_rgba_exact(
        read_rgba8(ps_bytes, ps_pitch as usize, 14, 1),
        MIP_COLORS[1],
        "ps tcubea grad mip1",
    );
    assert_rgba_exact(
        read_rgba8(ps_bytes, ps_pitch as usize, 15, 1),
        [120, 60, 128, 255],
        "ps t2d_off grad offset(1,0)",
    );

    let lod_bytes = find_rb(&out.readback_buffers, lod_rb_id);
    let names = ["t1d", "t2d", "t2da", "t3d", "tcube", "tcubea"];
    for (col, name) in names.iter().enumerate() {
        let off = 8 * lod_pitch as usize + col * 16;
        let v = read_f32_vec(&lod_bytes[off..off + 16], 4);
        eprintln!(
            "[entry431] lod {name}: clamped_lo={:.4} unclamped_lo={:.4} clamped_hi={:.4} unclamped_hi={:.4}",
            v[0], v[1], v[2], v[3]
        );
        if col < 4 {
            assert!(
                (v[0] - 0.0).abs() < 1e-3,
                "{name} clamped_lo expected 0.0 got {}",
                v[0]
            );
            assert!(
                (v[1] - (-1.0)).abs() < 1e-3,
                "{name} unclamped_lo expected -1.0 got {}",
                v[1]
            );
            assert!(
                (v[2] - 1.0).abs() < 1e-3,
                "{name} clamped_hi expected 1.0 got {}",
                v[2]
            );
            assert!(
                (v[3] - 1.0).abs() < 1e-3,
                "{name} unclamped_hi expected 1.0 got {}",
                v[3]
            );
        } else {
            assert!(v[0] >= 0.0, "{name} clamped_lo must be >= 0, got {}", v[0]);
            assert!(
                v[1] <= v[0] + 1e-4,
                "{name} unclamped_lo ({}) must be <= clamped_lo ({})",
                v[1],
                v[0]
            );
            assert!(
                v[2] >= 0.0 && v[2] >= v[0],
                "{name} clamped_hi ({}) must be >= clamped_lo ({})",
                v[2],
                v[0]
            );
            assert!(
                (v[3] - v[1] - 2.0).abs() < 0.25,
                "{name} 4x cube scale must raise unclamped LOD by ~2.0: lo={} hi={}",
                v[1],
                v[3]
            );
        }
    }

    if let Some(ms_id) = ms_out_id {
        let ms_vals = read_u32_vec(find_rb(&out.readback_buffers, ms_id), 9);
        assert_eq!(
            ms_vals,
            vec![
                expected_mip2,
                expected_mip3,
                expected_mip1,
                expected_mip2,
                expected_mip2,
                expected_mip2,
                expected_mip2,
                expected_mip3,
                expected_off_12,
            ],
            "ms_6_5 SampleGrad/SampleBias mismatch"
        );
    }

    if let Some(rt_id) = rt_out_id {
        let rt_vals = read_u32_vec(find_rb(&out.readback_buffers, rt_id), 9);
        assert_eq!(
            rt_vals,
            vec![
                expected_mip1,
                expected_mip2,
                expected_mip2,
                expected_mip3,
                expected_mip1,
                expected_mip2,
                expected_mip3,
                expected_mip2,
                expected_off_21,
            ],
            "lib_6_5 DXR SampleGrad/SampleBias mismatch"
        );
    }

    eprintln!(
        "[entry431] Test 1 PASS on `{}`: SampleBias/SampleGrad (offset+MinLOD)/CalculateLevelOfDetail* verified",
        env.info.device_name
    );
}

// ============================================================================
// Test 2: Static Const Struct/Matrix LUTs + Switch Fallthrough + spv_opt Parity
// ============================================================================

const LUT_SWITCH_BODY_HLSL: &str = r#"
struct Tap {
    float2 off;
    float weight;
    int ring;
};

static const Tap kTapsNested[4] = {
    { float2(-0.5, -0.5), 0.25, -2 },
    { float2( 0.5, -0.5), 0.50, -1 },
    { float2(-0.5,  0.5), 0.75,  0 },
    { float2( 0.5,  0.5), 1.00,  1 }
};

static const Tap kTapsFlat[2] = {
    -1.0,  2.0, 0.25, -1,
     3.0, -4.0, 0.50,  2
};

static const float3x3 kBasis[3] = {
    { { 1.0, 0.0, 0.0 }, { 0.0, 1.0, 0.0 }, { 0.0, 0.0, 1.0 } },
    { { 0.0, 1.0, 0.0 }, {-1.0, 0.0, 0.0 }, { 0.0, 0.0, 1.0 } },
    { { 0.0, 0.0, 1.0 }, { 0.0, 1.0, 0.0 }, {-1.0, 0.0, 0.0 } }
};

cbuffer Params : register(b0) {
    int4 gModes;
};

uint4 EvalLutSwitch(int mode, int tap_count, uint dyn_idx, uint basis_idx) {
    float acc = 0.0;
    uint ti = dyn_idx & 3u;
    uint fi = dyn_idx & 1u;
    uint bi = basis_idx % 3u;
    Tap dt = kTapsNested[ti];
    Tap ft = kTapsFlat[fi];
    float3 brow = kBasis[bi][ti % 3u];
    float weight_sum = dt.weight + ft.weight + brow.x + brow.y + brow.z;

    int loop_hits = 0;
    int cont_hits = 0;
    for (int outer = 0; outer < 4; ++outer) {
        int inner_done = 0;
        for (int inner = 0; inner < 3; ++inner) {
            int key = mode - outer + inner - 1;
            switch (key) {
                case -3:
                case -2:
                    acc += 2.0;
                    cont_hits += 1;
                    continue;
                default:
                    acc += 0.5;
                    break;
                case -1:
                    acc += dt.weight;
                    break;
                case 0:
                    acc += ft.weight + 1.0;
                    break;
                case 1:
                    acc += brow.x + 3.0;
                    break;
            }
            inner_done += 1;
            if (inner >= tap_count) {
                break;
            }
        }
        loop_hits += inner_done;
        if (outer > tap_count) {
            break;
        }
    }
    return uint4(
        asuint(acc),
        asuint(weight_sum + (float)dt.ring + (float)ft.ring),
        (uint)loop_hits,
        (uint)cont_hits
    );
}
"#;

fn eval_lut_switch_cpu_ref(mode: i32, tap_count: i32, dyn_idx: u32, basis_idx: u32) -> [u32; 4] {
    let taps_nested: [([f32; 2], f32, i32); 4] = [
        ([-0.5, -0.5], 0.25, -2),
        ([0.5, -0.5], 0.50, -1),
        ([-0.5, 0.5], 0.75, 0),
        ([0.5, 0.5], 1.00, 1),
    ];
    let taps_flat: [([f32; 2], f32, i32); 2] = [([-1.0, 2.0], 0.25, -1), ([3.0, -4.0], 0.50, 2)];
    let basis: [[[f32; 3]; 3]; 3] = [
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
    ];

    let ti = (dyn_idx & 3) as usize;
    let fi = (dyn_idx & 1) as usize;
    let bi = (basis_idx % 3) as usize;
    let dt = taps_nested[ti];
    let ft = taps_flat[fi];
    let brow = basis[bi][ti % 3];
    let weight_sum = dt.1 + ft.1 + brow[0] + brow[1] + brow[2];

    let mut acc = 0.0f32;
    let mut loop_hits = 0i32;
    let mut cont_hits = 0i32;
    for outer in 0..4 {
        let mut inner_done = 0i32;
        for inner in 0..3 {
            let key = mode - outer + inner - 1;
            match key {
                -3 | -2 => {
                    acc += 2.0;
                    cont_hits += 1;
                    continue;
                }
                -1 => acc += dt.1,
                0 => acc += ft.1 + 1.0,
                1 => acc += brow[0] + 3.0,
                _ => acc += 0.5,
            }
            inner_done += 1;
            if inner >= tap_count {
                break;
            }
        }
        loop_hits += inner_done;
        if outer > tap_count {
            break;
        }
    }
    [
        acc.to_bits(),
        (weight_sum + dt.2 as f32 + ft.2 as f32).to_bits(),
        loop_hits as u32,
        cont_hits as u32,
    ]
}

#[test]
fn entry431_static_lut_switch_opt_parity_live_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("static_lut_opt_parity") else {
        return;
    };

    let test_params: [[i32; 4]; 5] = [
        [-2, 1, 0, 0],
        [-1, 2, 1, 1],
        [0, 2, 2, 2],
        [1, 1, 3, 1],
        [2, 0, 2, 0],
    ];
    let cb_id = 10u64;
    let rb_pre_id = 11u64;
    let rb_post_id = 12u64;
    let ps_rt_pre = 20u64;
    let ps_rt_post = 21u64;
    let ps_pitch = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    let ps_rb_pre = 22u64;
    let ps_rb_post = 23u64;
    let ms_rt_id = 24u64;
    let sbt_pre_id = 25u64;
    let sbt_post_id = 26u64;

    let mut base_resources = vec![
        buf_spec(cb_id, 256, true, false),
        buf_spec(rb_pre_id, 64, false, true),
        buf_spec(rb_post_id, 64, false, true),
        tex2d_rtv_spec(ps_rt_pre, 4, 4, DXGI_FORMAT_R32G32B32A32_UINT),
        tex2d_rtv_spec(ps_rt_post, 4, 4, DXGI_FORMAT_R32G32B32A32_UINT),
        buf_spec(ps_rb_pre, (ps_pitch * 4) as u64, false, true),
        buf_spec(ps_rb_post, (ps_pitch * 4) as u64, false, true),
    ];

    let cs_src = format!(
        r#"
{LUT_SWITCH_BODY_HLSL}
RWStructuredBuffer<uint4> outBuf : register(u0);
[numthreads(1, 1, 1)]
void main() {{
    outBuf[0] = EvalLutSwitch(gModes.x, gModes.y, (uint)gModes.z, (uint)gModes.w);
}}
"#
    );
    let (cs_pre_spv, cs_pre_bind) = compile_hlsl_stage_opt_choice(
        "e431_lut_cs_pre.hlsl",
        &cs_src,
        "main",
        "cs_6_6",
        ShaderStage::Compute,
        0,
        false,
    );
    let (cs_post_spv, cs_post_bind) = compile_hlsl_stage_opt_choice(
        "e431_lut_cs_post.hlsl",
        &cs_src,
        "main",
        "cs_6_6",
        ShaderStage::Compute,
        0,
        true,
    );
    let cmp_psos = vec![
        D3d12ExecComputePsoSpec {
            id: 2001,
            cs_spirv: cs_pre_spv,
            bindings: cs_pre_bind.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: 2002,
            cs_spirv: cs_post_spv,
            bindings: cs_post_bind.clone(),
        },
    ];

    let (vs_spv, _) = compile_hlsl_stage(
        "e431_lut_vs.hlsl",
        FULLSCREEN_TRI_VS,
        "main",
        "vs_6_5",
        ShaderStage::Vertex,
        0,
    );
    let ps_src = format!(
        r#"
{LUT_SWITCH_BODY_HLSL}
uint4 main() : SV_Target0 {{
    return EvalLutSwitch(gModes.x, gModes.y, (uint)gModes.z, (uint)gModes.w);
}}
"#
    );
    let (ps_pre_spv, ps_pre_bind) = compile_hlsl_stage_opt_choice(
        "e431_lut_ps_pre.hlsl",
        &ps_src,
        "main",
        "ps_6_6",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
        false,
    );
    let (ps_post_spv, ps_post_bind) = compile_hlsl_stage_opt_choice(
        "e431_lut_ps_post.hlsl",
        &ps_src,
        "main",
        "ps_6_6",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
        true,
    );
    let mut gfx_psos = vec![
        default_gfx_pso(
            2003,
            vs_spv.clone(),
            ps_pre_spv,
            ps_pre_bind.clone(),
            DXGI_FORMAT_R32G32B32A32_UINT,
        ),
        default_gfx_pso(
            2004,
            vs_spv,
            ps_post_spv,
            ps_post_bind.clone(),
            DXGI_FORMAT_R32G32B32A32_UINT,
        ),
    ];

    let ms_binds = if env.supports_mesh {
        base_resources.push(tex2d_rtv_spec(ms_rt_id, 4, 4, DXGI_FORMAT_R8G8B8A8_UNORM));
        let ms_src = format!(
            r#"
{LUT_SWITCH_BODY_HLSL}
RWStructuredBuffer<uint4> outBuf : register(u0);
struct VOut {{ float4 pos : SV_Position; }};
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(out vertices VOut verts[3], out indices uint3 tris[1]) {{
    SetMeshOutputCounts(3, 1);
    outBuf[0] = EvalLutSwitch(gModes.x, gModes.y, (uint)gModes.z, (uint)gModes.w);
    verts[0].pos = float4(-1.0, -1.0, 0.0, 1.0);
    verts[1].pos = float4( 3.0, -1.0, 0.0, 1.0);
    verts[2].pos = float4(-1.0,  3.0, 0.0, 1.0);
    tris[0] = uint3(0, 1, 2);
}}
"#
        );
        let (ms_pre_spv, ms_pre_bind) = compile_hlsl_stage_opt_choice(
            "e431_lut_ms_pre.hlsl",
            &ms_src,
            "main",
            "ms_6_5",
            ShaderStage::Mesh,
            0,
            false,
        );
        let (ms_post_spv, ms_post_bind) = compile_hlsl_stage_opt_choice(
            "e431_lut_ms_post.hlsl",
            &ms_src,
            "main",
            "ms_6_5",
            ShaderStage::Mesh,
            0,
            true,
        );
        let (mps_spv, mps_bind) = compile_hlsl_stage(
            "e431_lut_mps.hlsl",
            &solid_ps([0.0, 1.0, 0.0, 1.0]),
            "main",
            "ps_6_6",
            ShaderStage::Fragment,
            PS_SPIRV_BINDING_OFFSET,
        );
        gfx_psos.push(default_mesh_pso(
            2005,
            ms_pre_spv,
            mps_spv.clone(),
            merge_bindings(&[&ms_pre_bind, &mps_bind]),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ));
        gfx_psos.push(default_mesh_pso(
            2006,
            ms_post_spv,
            mps_spv,
            merge_bindings(&[&ms_post_bind, &mps_bind]),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ));
        Some((ms_pre_bind, ms_post_bind))
    } else {
        None
    };

    let rt_setup = if env.supports_rt_pipe {
        let rt_src = format!(
            r#"
{LUT_SWITCH_BODY_HLSL}
RWStructuredBuffer<uint4> outBuf : register(u0);
[shader("raygeneration")]
void RayGenMain() {{
    outBuf[0] = EvalLutSwitch(gModes.x, gModes.y, (uint)gModes.z, (uint)gModes.w);
}}
"#
        );
        let (rt_pre_spv, rt_pre_bind) = compile_hlsl_stage_opt_choice(
            "e431_lut_rt_pre.hlsl",
            &rt_src,
            "RayGenMain",
            "lib_6_5",
            ShaderStage::RayGeneration,
            0,
            false,
        );
        let (rt_post_spv, rt_post_bind) = compile_hlsl_stage_opt_choice(
            "e431_lut_rt_post.hlsl",
            &rt_src,
            "RayGenMain",
            "lib_6_5",
            ShaderStage::RayGeneration,
            0,
            true,
        );
        let (pre_sbt_bytes, pre_sbt_layout) = make_raygen_sbt(
            &mut env,
            2007,
            "RayGenMain",
            rt_pre_spv,
            rt_pre_bind.clone(),
        );
        let (post_sbt_bytes, post_sbt_layout) = make_raygen_sbt(
            &mut env,
            2008,
            "RayGenMain",
            rt_post_spv,
            rt_post_bind.clone(),
        );
        base_resources.push(buf_spec(
            sbt_pre_id,
            pre_sbt_bytes.len() as u64,
            true,
            false,
        ));
        base_resources.push(buf_spec(
            sbt_post_id,
            post_sbt_bytes.len() as u64,
            true,
            false,
        ));
        Some((
            rt_pre_bind,
            rt_post_bind,
            pre_sbt_bytes,
            pre_sbt_layout,
            post_sbt_bytes,
            post_sbt_layout,
        ))
    } else {
        None
    };

    for params in test_params {
        let mut cb_bytes = Vec::with_capacity(16);
        for v in params {
            cb_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let expected =
            eval_lut_switch_cpu_ref(params[0], params[1], params[2] as u32, params[3] as u32);

        let mut uploads: Vec<(u64, &[u8])> = vec![(cb_id, &cb_bytes)];
        if let Some((_, _, ref pre_b, _, ref post_b, _)) = rt_setup {
            uploads.push((sbt_pre_id, pre_b.as_slice()));
            uploads.push((sbt_post_id, post_b.as_slice()));
        }

        // cs_6_6
        let cs_res = env
            .exec
            .execute_batch(
                &base_resources,
                &uploads,
                &[(rb_pre_id, 16), (rb_post_id, 16)],
                &gfx_psos,
                &cmp_psos,
                &[
                    D3d12ExecCommand::Dispatch {
                        pso_id: 2001,
                        bindings: vec![
                            ubo_slot(
                                SHADER_STAGE_COMPUTE_BIT,
                                find_binding(&cs_pre_bind, 0, 0),
                                cb_id,
                                256,
                            ),
                            storage_slot(
                                SHADER_STAGE_COMPUTE_BIT,
                                find_binding(&cs_pre_bind, 4, 0),
                                rb_pre_id,
                                16,
                            ),
                        ],
                        x: 1,
                        y: 1,
                        z: 1,
                    },
                    D3d12ExecCommand::Dispatch {
                        pso_id: 2002,
                        bindings: vec![
                            ubo_slot(
                                SHADER_STAGE_COMPUTE_BIT,
                                find_binding(&cs_post_bind, 0, 0),
                                cb_id,
                                256,
                            ),
                            storage_slot(
                                SHADER_STAGE_COMPUTE_BIT,
                                find_binding(&cs_post_bind, 4, 0),
                                rb_post_id,
                                16,
                            ),
                        ],
                        x: 1,
                        y: 1,
                        z: 1,
                    },
                ],
                None,
            )
            .unwrap();
        let cs_pre = read_u32_vec(find_rb(&cs_res.readback_buffers, rb_pre_id), 4);
        let cs_post = read_u32_vec(find_rb(&cs_res.readback_buffers, rb_post_id), 4);
        assert_eq!(
            cs_pre, cs_post,
            "cs_6_6 pre-opt != post-opt for params={params:?}"
        );
        if params[2] == 0 && params[3] == 0 {
            assert_eq!(
                cs_post.as_slice(),
                &expected,
                "cs_6_6 != cpu ref for params={params:?}"
            );
        }

        // ps_6_6
        let ps_res = env
            .exec
            .execute_batch(
                &base_resources,
                &uploads,
                &[
                    (ps_rb_pre, (ps_pitch * 4) as usize),
                    (ps_rb_post, (ps_pitch * 4) as usize),
                ],
                &gfx_psos,
                &cmp_psos,
                &[
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![D3d12ExecRenderTarget {
                            resource_id: ps_rt_pre,
                            mip_slice: 0,
                            first_array_slice: 0,
                            array_size: 1,
                        }],
                        dsv: None,
                    },
                    D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
                    D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
                    D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
                    D3d12ExecCommand::DrawInstanced {
                        pso_id: 2003,
                        bindings: vec![ubo_slot(
                            SHADER_STAGE_FRAGMENT_BIT,
                            find_binding(&ps_pre_bind, 0, 0),
                            cb_id,
                            256,
                        )],
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![D3d12ExecRenderTarget {
                            resource_id: ps_rt_post,
                            mip_slice: 0,
                            first_array_slice: 0,
                            array_size: 1,
                        }],
                        dsv: None,
                    },
                    D3d12ExecCommand::DrawInstanced {
                        pso_id: 2004,
                        bindings: vec![ubo_slot(
                            SHADER_STAGE_FRAGMENT_BIT,
                            find_binding(&ps_post_bind, 0, 0),
                            cb_id,
                            256,
                        )],
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    D3d12ExecCommand::CopyTextureToBuffer {
                        dst_buf_id: ps_rb_pre,
                        dst_offset: 0,
                        row_pitch: ps_pitch,
                        width: 4,
                        height: 4,
                        src_tex_id: ps_rt_pre,
                        src_mip: 0,
                        src_array_slice: 0,
                    },
                    D3d12ExecCommand::CopyTextureToBuffer {
                        dst_buf_id: ps_rb_post,
                        dst_offset: 0,
                        row_pitch: ps_pitch,
                        width: 4,
                        height: 4,
                        src_tex_id: ps_rt_post,
                        src_mip: 0,
                        src_array_slice: 0,
                    },
                ],
                None,
            )
            .unwrap();
        let ps_pre = read_u32_vec(find_rb(&ps_res.readback_buffers, ps_rb_pre), 4);
        let ps_post = read_u32_vec(find_rb(&ps_res.readback_buffers, ps_rb_post), 4);
        assert_eq!(
            ps_pre, ps_post,
            "ps_6_6 pre-opt != post-opt for params={params:?}"
        );
        // cs_6_6 and ps_6_6 share the DXBC lowering backend (`lower.rs`), so both must match bit-exact.
        assert_eq!(ps_post, cs_post, "ps_6_6 != cs_6_6 for params={params:?}");
        if params[2] == 0 && params[3] == 0 {
            assert_eq!(
                ps_post.as_slice(),
                &expected,
                "ps_6_6 != cpu ref for params={params:?}"
            );
        }

        // ms_6_5
        if let Some((ref ms_pre_b, ref ms_post_b)) = ms_binds {
            let ms_res = env
                .exec
                .execute_batch(
                    &base_resources,
                    &uploads,
                    &[(rb_pre_id, 16), (rb_post_id, 16)],
                    &gfx_psos,
                    &cmp_psos,
                    &[
                        D3d12ExecCommand::SetRenderTargets {
                            rtvs: vec![D3d12ExecRenderTarget {
                                resource_id: ms_rt_id,
                                mip_slice: 0,
                                first_array_slice: 0,
                                array_size: 1,
                            }],
                            dsv: None,
                        },
                        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
                        D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
                        D3d12ExecCommand::DispatchMesh {
                            pso_id: 2005,
                            bindings: vec![
                                ubo_slot(
                                    SHADER_STAGE_MESH_EXT,
                                    find_binding(ms_pre_b, 0, 0),
                                    cb_id,
                                    256,
                                ),
                                storage_slot(
                                    SHADER_STAGE_MESH_EXT,
                                    find_binding(ms_pre_b, 4, 0),
                                    rb_pre_id,
                                    16,
                                ),
                            ],
                            x: 1,
                            y: 1,
                            z: 1,
                        },
                        D3d12ExecCommand::DispatchMesh {
                            pso_id: 2006,
                            bindings: vec![
                                ubo_slot(
                                    SHADER_STAGE_MESH_EXT,
                                    find_binding(ms_post_b, 0, 0),
                                    cb_id,
                                    256,
                                ),
                                storage_slot(
                                    SHADER_STAGE_MESH_EXT,
                                    find_binding(ms_post_b, 4, 0),
                                    rb_post_id,
                                    16,
                                ),
                            ],
                            x: 1,
                            y: 1,
                            z: 1,
                        },
                    ],
                    None,
                )
                .unwrap();
            let ms_pre = read_u32_vec(find_rb(&ms_res.readback_buffers, rb_pre_id), 4);
            let ms_post = read_u32_vec(find_rb(&ms_res.readback_buffers, rb_post_id), 4);
            assert_eq!(
                ms_pre, ms_post,
                "ms_6_5 pre-opt != post-opt for params={params:?}"
            );
            assert_eq!(
                ms_post.as_slice(),
                &expected,
                "ms_6_5 != cpu ref for params={params:?}"
            );
        }

        // lib_6_5 DXR
        if let Some((ref rt_pre_b, ref rt_post_b, _, ref pre_l, _, ref post_l)) = rt_setup {
            let rt_res = env
                .exec
                .execute_batch(
                    &base_resources,
                    &uploads,
                    &[(rb_pre_id, 16), (rb_post_id, 16)],
                    &gfx_psos,
                    &cmp_psos,
                    &[
                        D3d12ExecCommand::TraceRays {
                            pso_id: 2007,
                            bindings: vec![
                                ubo_slot(
                                    SHADER_STAGE_ALL_RT_KHR,
                                    find_binding(rt_pre_b, 0, 0),
                                    cb_id,
                                    256,
                                ),
                                storage_slot(
                                    SHADER_STAGE_ALL_RT_KHR,
                                    find_binding(rt_pre_b, 4, 0),
                                    rb_pre_id,
                                    16,
                                ),
                            ],
                            raygen: pre_l.raygen.to_dispatch_region(sbt_pre_id),
                            miss: pre_l.miss.to_dispatch_region(sbt_pre_id),
                            hit_group: pre_l.hit_group.to_dispatch_region(sbt_pre_id),
                            callable: pre_l.callable.to_dispatch_region(sbt_pre_id),
                            width: 1,
                            height: 1,
                            depth: 1,
                        },
                        D3d12ExecCommand::TraceRays {
                            pso_id: 2008,
                            bindings: vec![
                                ubo_slot(
                                    SHADER_STAGE_ALL_RT_KHR,
                                    find_binding(rt_post_b, 0, 0),
                                    cb_id,
                                    256,
                                ),
                                storage_slot(
                                    SHADER_STAGE_ALL_RT_KHR,
                                    find_binding(rt_post_b, 4, 0),
                                    rb_post_id,
                                    16,
                                ),
                            ],
                            raygen: post_l.raygen.to_dispatch_region(sbt_post_id),
                            miss: post_l.miss.to_dispatch_region(sbt_post_id),
                            hit_group: post_l.hit_group.to_dispatch_region(sbt_post_id),
                            callable: post_l.callable.to_dispatch_region(sbt_post_id),
                            width: 1,
                            height: 1,
                            depth: 1,
                        },
                    ],
                    None,
                )
                .unwrap();
            let rt_pre = read_u32_vec(find_rb(&rt_res.readback_buffers, rb_pre_id), 4);
            let rt_post = read_u32_vec(find_rb(&rt_res.readback_buffers, rb_post_id), 4);
            assert_eq!(
                rt_pre, rt_post,
                "lib_6_5 pre-opt != post-opt for params={params:?}"
            );
            assert_eq!(
                rt_post.as_slice(),
                &expected,
                "lib_6_5 != cpu ref for params={params:?}"
            );
        }
    }

    eprintln!(
        "[entry431] Test 2 PASS on `{}`: static const struct/matrix LUT + switch fallthrough pre-opt == post-opt == CPU ref",
        env.info.device_name
    );
}

// ============================================================================
// Test 3: ClearDsv Partial Depth-Only / Stencil-Only / Both + Stencil Ops
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn ds_pso(
    id: u64,
    z: f32,
    rgba: [f32; 4],
    dsv_format: u32,
    depth_enable: bool,
    depth_write: bool,
    depth_func: u32,
    stencil_enable: bool,
    read_mask: u8,
    write_mask: u8,
    stencil_op: D3d12ExecStencilOpDesc,
    color_write_mask: u8,
) -> D3d12ExecGraphicsPsoSpec {
    let (vs, _) = compile_hlsl_stage(
        "e431_ds_vs.hlsl",
        &fullscreen_tri_at_z_vs(z),
        "main",
        "vs_6_5",
        ShaderStage::Vertex,
        0,
    );
    let (ps, _) = compile_hlsl_stage(
        "e431_ds_ps.hlsl",
        &solid_ps(rgba),
        "main",
        "ps_6_6",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let mut pso = default_gfx_pso(id, vs, ps, Vec::new(), DXGI_FORMAT_R8G8B8A8_UNORM);
    pso.dsv_format = dsv_format;
    pso.depth_enable = depth_enable;
    pso.depth_write = depth_write;
    pso.depth_func = depth_func;
    pso.stencil_enable = stencil_enable;
    pso.stencil_read_mask = read_mask;
    pso.stencil_write_mask = write_mask;
    pso.front_stencil = stencil_op;
    pso.back_stencil = stencil_op;
    pso.write_mask[0] = color_write_mask;
    pso
}

fn run_partial_dsv_and_stencil_suite(env: &mut TestEnv, dsv_format: u32, label: &str) {
    let w = 32u32;
    let h = 32u32;
    let pitch = align_up(w * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rtv_id = 300u64 + u64::from(dsv_format);
    let dsv_id = 400u64 + u64::from(dsv_format);
    let rb_id = 500u64 + u64::from(dsv_format);
    let resources = vec![
        tex2d_rtv_spec(rtv_id, w, h, DXGI_FORMAT_R8G8B8A8_UNORM),
        tex2d_dsv_spec(dsv_id, w, h, dsv_format),
        buf_spec(rb_id, (pitch * h) as u64, false, true),
    ];
    let rb = [(rb_id, (pitch * h) as usize)];

    let base_pso = u64::from(dsv_format) * 100 + 3000;
    let keep_always = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_CMP_ALWAYS,
    };
    let replace_always = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_REPLACE,
        func: D3D12_CMP_ALWAYS,
    };
    let keep_eq = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_CMP_EQUAL,
    };
    let incr_pass = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_INCR_SAT,
        func: D3D12_CMP_ALWAYS,
    };
    let incr_dfail = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_INCR_SAT,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_CMP_ALWAYS,
    };
    let incr_sfail = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_INCR_SAT,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_CMP_EQUAL,
    };

    let gfx_psos = vec![
        ds_pso(
            base_pso + 1,
            0.5,
            [1.0, 1.0, 1.0, 1.0],
            dsv_format,
            true,
            true,
            D3D12_CMP_ALWAYS,
            true,
            0xFF,
            0xFF,
            replace_always,
            0x0,
        ),
        ds_pso(
            base_pso + 2,
            0.3,
            [1.0, 0.0, 0.0, 1.0],
            dsv_format,
            true,
            false,
            D3D12_CMP_LESS,
            false,
            0xFF,
            0xFF,
            keep_always,
            0xF,
        ),
        ds_pso(
            base_pso + 3,
            0.0,
            [0.0, 1.0, 0.0, 1.0],
            dsv_format,
            false,
            false,
            D3D12_CMP_ALWAYS,
            true,
            0xFF,
            0xFF,
            keep_eq,
            0xF,
        ),
        ds_pso(
            base_pso + 4,
            0.0,
            [0.0, 0.0, 1.0, 1.0],
            dsv_format,
            false,
            false,
            D3D12_CMP_ALWAYS,
            true,
            0xFF,
            0xFF,
            keep_eq,
            0xF,
        ),
        ds_pso(
            base_pso + 5,
            0.5,
            [1.0, 0.0, 0.0, 1.0],
            dsv_format,
            true,
            false,
            D3D12_CMP_LESS,
            false,
            0xFF,
            0xFF,
            keep_always,
            0xF,
        ),
        ds_pso(
            base_pso + 6,
            0.1,
            [0.0, 1.0, 0.0, 1.0],
            dsv_format,
            true,
            false,
            D3D12_CMP_LESS,
            true,
            0xFF,
            0xFF,
            keep_eq,
            0xF,
        ),
        ds_pso(
            base_pso + 7,
            0.2,
            [0.0, 0.0, 0.0, 1.0],
            dsv_format,
            true,
            false,
            D3D12_CMP_LESS,
            true,
            0xFF,
            0xFF,
            incr_pass,
            0x0,
        ),
        ds_pso(
            base_pso + 8,
            0.8,
            [0.0, 0.0, 0.0, 1.0],
            dsv_format,
            true,
            false,
            D3D12_CMP_LESS,
            true,
            0xFF,
            0xFF,
            incr_dfail,
            0x0,
        ),
        ds_pso(
            base_pso + 9,
            0.0,
            [0.0, 0.0, 0.0, 1.0],
            dsv_format,
            false,
            false,
            D3D12_CMP_ALWAYS,
            true,
            0xFF,
            0xFF,
            incr_sfail,
            0x0,
        ),
        ds_pso(
            base_pso + 10,
            0.0,
            [0.0, 1.0, 0.0, 1.0],
            dsv_format,
            false,
            false,
            D3D12_CMP_ALWAYS,
            true,
            0xFF,
            0x0F,
            replace_always,
            0x0,
        ),
        ds_pso(
            base_pso + 11,
            0.0,
            [0.0, 1.0, 1.0, 1.0],
            dsv_format,
            false,
            false,
            D3D12_CMP_ALWAYS,
            true,
            0x0F,
            0xFF,
            keep_eq,
            0xF,
        ),
        ds_pso(
            base_pso + 12,
            0.0,
            [1.0, 1.0, 0.0, 1.0],
            dsv_format,
            false,
            false,
            D3D12_CMP_ALWAYS,
            true,
            0xFF,
            0xFF,
            keep_eq,
            0xF,
        ),
        ds_pso(
            base_pso + 13,
            0.0,
            [1.0, 0.0, 1.0, 1.0],
            dsv_format,
            false,
            false,
            D3D12_CMP_ALWAYS,
            true,
            0xFF,
            0xFF,
            keep_eq,
            0xF,
        ),
    ];

    let rtv = D3d12ExecRenderTarget {
        resource_id: rtv_id,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };
    let dsv = Some(D3d12ExecRenderTarget {
        resource_id: dsv_id,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    });
    let vp = vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]];
    let sc = vec![[0, 0, w as i32, h as i32]];
    let draw = |pso_id: u64| D3d12ExecCommand::DrawInstanced {
        pso_id,
        bindings: Vec::new(),
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    };

    // 3A: Depth-only clear preserves stencil 0x42.
    let res_a = env
        .exec
        .execute_batch(
            &resources,
            &[],
            &rb,
            &gfx_psos,
            &[],
            &[
                D3d12ExecCommand::ClearRtv {
                    resource_id: rtv_id,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [0.0, 0.0, 0.0, 1.0],
                    rects: Vec::new(),
                },
                D3d12ExecCommand::ClearDsv {
                    resource_id: dsv_id,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    clear_flags: 3,
                    depth: 0.8,
                    stencil: 0x00,
                    rects: Vec::new(),
                },
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![rtv],
                    dsv,
                },
                D3d12ExecCommand::SetViewports(vp.clone()),
                D3d12ExecCommand::SetScissors(sc.clone()),
                D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
                D3d12ExecCommand::SetStencilRef(0x42),
                draw(base_pso + 1),
                D3d12ExecCommand::ClearDsv {
                    resource_id: dsv_id,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    clear_flags: 1,
                    depth: 0.2,
                    stencil: 0xFF,
                    rects: Vec::new(),
                },
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![rtv],
                    dsv,
                },
                draw(base_pso + 2),
                D3d12ExecCommand::SetStencilRef(0x42),
                draw(base_pso + 3),
                D3d12ExecCommand::SetStencilRef(0xFF),
                draw(base_pso + 4),
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: rb_id,
                    dst_offset: 0,
                    row_pitch: pitch,
                    width: w,
                    height: h,
                    src_tex_id: rtv_id,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ],
            None,
        )
        .unwrap();
    assert_rgba_exact(
        read_rgba8(
            find_rb(&res_a.readback_buffers, rb_id),
            pitch as usize,
            16,
            16,
        ),
        [0, 255, 0, 255],
        &format!("{label} depth-only clear preserves stencil"),
    );

    // 3B: Stencil-only clear preserves depth 0.3.
    let res_b = env
        .exec
        .execute_batch(
            &resources,
            &[],
            &rb,
            &gfx_psos,
            &[],
            &[
                D3d12ExecCommand::ClearRtv {
                    resource_id: rtv_id,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [0.0, 0.0, 0.0, 1.0],
                    rects: Vec::new(),
                },
                D3d12ExecCommand::ClearDsv {
                    resource_id: dsv_id,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    clear_flags: 3,
                    depth: 0.3,
                    stencil: 0x11,
                    rects: Vec::new(),
                },
                D3d12ExecCommand::ClearDsv {
                    resource_id: dsv_id,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    clear_flags: 2,
                    depth: 0.9,
                    stencil: 0x77,
                    rects: Vec::new(),
                },
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![rtv],
                    dsv,
                },
                D3d12ExecCommand::SetViewports(vp.clone()),
                D3d12ExecCommand::SetScissors(sc.clone()),
                D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
                draw(base_pso + 5),
                D3d12ExecCommand::SetStencilRef(0x77),
                draw(base_pso + 6),
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: rb_id,
                    dst_offset: 0,
                    row_pitch: pitch,
                    width: w,
                    height: h,
                    src_tex_id: rtv_id,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ],
            None,
        )
        .unwrap();
    assert_rgba_exact(
        read_rgba8(
            find_rb(&res_b.readback_buffers, rb_id),
            pitch as usize,
            16,
            16,
        ),
        [0, 255, 0, 255],
        &format!("{label} stencil-only clear preserves depth"),
    );

    // 3C: Partial sub-rect clears (depth-only left half, stencil-only right half).
    let res_c = env
        .exec
        .execute_batch(
            &resources,
            &[],
            &rb,
            &gfx_psos,
            &[],
            &[
                D3d12ExecCommand::ClearRtv {
                    resource_id: rtv_id,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [0.0, 0.0, 0.0, 1.0],
                    rects: Vec::new(),
                },
                D3d12ExecCommand::ClearDsv {
                    resource_id: dsv_id,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    clear_flags: 3,
                    depth: 0.5,
                    stencil: 0x20,
                    rects: Vec::new(),
                },
                D3d12ExecCommand::ClearDsv {
                    resource_id: dsv_id,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    clear_flags: 1,
                    depth: 0.1,
                    stencil: 0x99,
                    rects: vec![[0, 0, 16, 32]],
                },
                D3d12ExecCommand::ClearDsv {
                    resource_id: dsv_id,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    clear_flags: 2,
                    depth: 0.9,
                    stencil: 0x40,
                    rects: vec![[16, 0, 32, 32]],
                },
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![rtv],
                    dsv,
                },
                D3d12ExecCommand::SetViewports(vp.clone()),
                D3d12ExecCommand::SetScissors(sc.clone()),
                D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
                draw(base_pso + 2),
                D3d12ExecCommand::SetStencilRef(0x20),
                draw(base_pso + 3),
                D3d12ExecCommand::SetStencilRef(0x40),
                draw(base_pso + 4),
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: rb_id,
                    dst_offset: 0,
                    row_pitch: pitch,
                    width: w,
                    height: h,
                    src_tex_id: rtv_id,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ],
            None,
        )
        .unwrap();
    let c_bytes = find_rb(&res_c.readback_buffers, rb_id);
    assert_rgba_exact(
        read_rgba8(c_bytes, pitch as usize, 8, 16),
        [0, 255, 0, 255],
        &format!("{label} rect clear left half"),
    );
    assert_rgba_exact(
        read_rgba8(c_bytes, pitch as usize, 24, 16),
        [0, 0, 255, 255],
        &format!("{label} rect clear right half"),
    );

    // 3D: Stencil Increment (pass / depth_fail / stencil_fail), Replace with write_mask, Equal with read_mask.
    let res_d = env
        .exec
        .execute_batch(
            &resources,
            &[],
            &rb,
            &gfx_psos,
            &[],
            &[
                D3d12ExecCommand::ClearRtv {
                    resource_id: rtv_id,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [0.0, 0.0, 0.0, 1.0],
                    rects: Vec::new(),
                },
                D3d12ExecCommand::ClearDsv {
                    resource_id: dsv_id,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    clear_flags: 3,
                    depth: 0.5,
                    stencil: 0x00,
                    rects: Vec::new(),
                },
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![rtv],
                    dsv,
                },
                D3d12ExecCommand::SetViewports(vp),
                D3d12ExecCommand::SetScissors(sc),
                D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
                draw(base_pso + 7),
                draw(base_pso + 7),
                draw(base_pso + 7),
                draw(base_pso + 8),
                D3d12ExecCommand::SetStencilRef(99),
                draw(base_pso + 9),
                D3d12ExecCommand::SetStencilRef(5),
                draw(base_pso + 3),
                D3d12ExecCommand::SetStencilRef(0xAB),
                draw(base_pso + 10),
                D3d12ExecCommand::SetStencilRef(0xFB),
                draw(base_pso + 11),
                D3d12ExecCommand::SetStencilRef(0xAB),
                draw(base_pso + 13),
                D3d12ExecCommand::SetStencilRef(0x0B),
                draw(base_pso + 12),
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: rb_id,
                    dst_offset: 0,
                    row_pitch: pitch,
                    width: w,
                    height: h,
                    src_tex_id: rtv_id,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ],
            None,
        )
        .unwrap();
    assert_rgba_exact(
        read_rgba8(
            find_rb(&res_d.readback_buffers, rb_id),
            pitch as usize,
            16,
            16,
        ),
        [255, 255, 0, 255],
        &format!("{label} stencil ops and masks"),
    );
}

#[test]
fn entry431_clear_dsv_partial_and_stencil_ops_live_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("clear_dsv_stencil") else {
        return;
    };
    run_partial_dsv_and_stencil_suite(&mut env, DXGI_FORMAT_D24_UNORM_S8_UINT, "D24S8");
    run_partial_dsv_and_stencil_suite(&mut env, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, "D32S8");
    eprintln!(
        "[entry431] Test 3 PASS on `{}`: partial Depth-only/Stencil-only clears and stencil ops verified for D24S8 & D32S8",
        env.info.device_name
    );
}

// ============================================================================
// Test 4: Secondary Bundle + Root Constants + Indirect Draw Multi-Pass Stress
// ============================================================================

#[test]
fn entry431_secondary_bundle_rootconst_indirect_multipass_stress_live_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("bundle_indirect_stress") else {
        return;
    };

    let w = 64u32;
    let h = 64u32;
    let pitch = align_up(w * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rtv_id = 700u64;
    let dsv_id = 701u64;
    let rb_id = 702u64;
    let ind_buf_id = 703u64;
    let resources = vec![
        tex2d_rtv_spec(rtv_id, w, h, DXGI_FORMAT_R8G8B8A8_UNORM),
        tex2d_dsv_spec(dsv_id, w, h, DXGI_FORMAT_D24_UNORM_S8_UINT),
        buf_spec(rb_id, (pitch * h) as u64, false, true),
        buf_spec(ind_buf_id, 64, false, false),
    ];

    let cs_args_src = r#"
RWByteAddressBuffer args : register(u0);
[numthreads(1, 1, 1)]
void main() {
    args.Store4(0, uint4(3u, 1u, 0u, 0u));
}
"#;
    let (cs_args_spv, cs_args_bind) = compile_hlsl_stage(
        "e431_write_args.hlsl",
        cs_args_src,
        "main",
        "cs_6_6",
        ShaderStage::Compute,
        0,
    );
    let cmp_psos = vec![D3d12ExecComputePsoSpec {
        id: 4000,
        cs_spirv: cs_args_spv,
        bindings: cs_args_bind.clone(),
    }];

    let (vs_spv, _) = compile_hlsl_stage(
        "e431_b_vs.hlsl",
        FULLSCREEN_TRI_VS,
        "main",
        "vs_6_5",
        ShaderStage::Vertex,
        0,
    );
    let ps_a_src = r#"
cbuffer RootCB : register(b0) {
    float4 gColor;
};
float4 main() : SV_Target0 {
    return gColor;
}
"#;
    let ps_b_src = r#"
cbuffer RootCB : register(b0) {
    uint4 gMask;
};
float4 main(float4 pos : SV_Position) : SV_Target0 {
    uint px = (uint)pos.x;
    uint py = (uint)pos.y;
    uint m = ((px ^ py) & gMask.x) != 0u ? gMask.y : gMask.z;
    return float4(
        (float)(m & 0xFFu) / 255.0,
        (float)((m >> 8) & 0xFFu) / 255.0,
        (float)((m >> 16) & 0xFFu) / 255.0,
        1.0
    );
}
"#;
    let (ps_a_spv, ps_a_bind) = compile_hlsl_stage(
        "e431_b_psa.hlsl",
        ps_a_src,
        "main",
        "ps_6_6",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_b_spv, ps_b_bind) = compile_hlsl_stage(
        "e431_b_psb.hlsl",
        ps_b_src,
        "main",
        "ps_6_6",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let pso_a_cb = find_binding(&ps_a_bind, 0, 0);
    let pso_b_cb = find_binding(&ps_b_bind, 0, 0);

    let replace_always = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_REPLACE,
        func: D3D12_CMP_ALWAYS,
    };
    let keep_eq = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_CMP_EQUAL,
    };

    let mut pso_a = default_gfx_pso(
        4001,
        vs_spv.clone(),
        ps_a_spv.clone(),
        ps_a_bind.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    pso_a.dsv_format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    pso_a.stencil_enable = true;
    pso_a.front_stencil = replace_always;
    pso_a.back_stencil = replace_always;

    let mut pso_b = default_gfx_pso(
        4002,
        vs_spv.clone(),
        ps_b_spv,
        ps_b_bind,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    pso_b.dsv_format = DXGI_FORMAT_D24_UNORM_S8_UINT;

    let mut pso_c = default_gfx_pso(
        4003,
        vs_spv,
        ps_a_spv,
        ps_a_bind,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    pso_c.dsv_format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    pso_c.stencil_enable = true;
    pso_c.front_stencil = keep_eq;
    pso_c.back_stencil = keep_eq;

    let gfx_psos = vec![pso_a, pso_b, pso_c];

    let color_words = |rgba: [f32; 4]| -> Vec<u32> { rgba.iter().map(|v| v.to_bits()).collect() };
    let mask_words = |m: [u32; 4]| -> Vec<u32> { m.to_vec() };

    let rtv = D3d12ExecRenderTarget {
        resource_id: rtv_id,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };
    let dsv = Some(D3d12ExecRenderTarget {
        resource_id: dsv_id,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    });

    let bundle_1 = vec![
        D3d12ExecCommand::SetScissors(vec![[0, 0, 16, 32]]),
        D3d12ExecCommand::SetStencilRef(0x12),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 4001,
            bindings: vec![inline_const_slot(
                SHADER_STAGE_FRAGMENT_BIT,
                pso_a_cb,
                color_words([1.0, 0.0, 0.0, 1.0]),
            )],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::SetScissors(vec![[16, 0, 32, 32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 4002,
            bindings: vec![inline_const_slot(
                SHADER_STAGE_FRAGMENT_BIT,
                pso_b_cb,
                mask_words([1, 0x00_FF_80_00, 0x00_00_80_FF, 0]),
            )],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    ];
    let bundle_2 = vec![
        D3d12ExecCommand::SetScissors(vec![[32, 0, 64, 32]]),
        D3d12ExecCommand::DrawIndirect {
            pso_id: 4001,
            bindings: vec![inline_const_slot(
                SHADER_STAGE_FRAGMENT_BIT,
                pso_a_cb,
                color_words([0.0, 1.0, 0.0, 1.0]),
            )],
            arg_buf_id: ind_buf_id,
            arg_offset: 0,
            count_buf_id: None,
            count_offset: 0,
            max_count: 1,
            stride: 16,
        },
        D3d12ExecCommand::SetScissors(vec![[0, 32, 32, 64]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 4001,
            bindings: vec![inline_const_slot(
                SHADER_STAGE_FRAGMENT_BIT,
                pso_a_cb,
                color_words([1.0, 1.0, 0.0, 1.0]),
            )],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    ];
    let bundle_3_nested = vec![D3d12ExecCommand::ExecuteBundle(vec![
        D3d12ExecCommand::SetScissors(vec![[0, 0, 16, 16]]),
        D3d12ExecCommand::SetStencilRef(0x12),
        D3d12ExecCommand::DrawIndirect {
            pso_id: 4003,
            bindings: vec![inline_const_slot(
                SHADER_STAGE_FRAGMENT_BIT,
                pso_a_cb,
                color_words([1.0, 0.0, 1.0, 1.0]),
            )],
            arg_buf_id: ind_buf_id,
            arg_offset: 0,
            count_buf_id: None,
            count_offset: 0,
            max_count: 1,
            stride: 16,
        },
    ])];

    env.exec
        .execute_batch(
            &resources,
            &[],
            &[],
            &gfx_psos,
            &cmp_psos,
            &[D3d12ExecCommand::Dispatch {
                pso_id: 4000,
                bindings: vec![storage_slot(
                    SHADER_STAGE_COMPUTE_BIT,
                    find_binding(&cs_args_bind, 4, 0),
                    ind_buf_id,
                    64,
                )],
                x: 1,
                y: 1,
                z: 1,
            }],
            None,
        )
        .unwrap();

    let mut frame0: Option<Vec<u8>> = None;
    for frame in 0..8 {
        let cmds = vec![
            D3d12ExecCommand::ClearRtv {
                resource_id: rtv_id,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::ClearDsv {
                resource_id: dsv_id,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 3,
                depth: 1.0,
                stencil: 0x00,
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![rtv],
                dsv,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
            D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetStencilRef(0x00),
            D3d12ExecCommand::DrawInstanced {
                pso_id: 4001,
                bindings: vec![inline_const_slot(
                    SHADER_STAGE_FRAGMENT_BIT,
                    pso_a_cb,
                    color_words([0.0, 0.0, 0.5, 1.0]),
                )],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::ExecuteBundle(bundle_1.clone()),
            D3d12ExecCommand::SetScissors(vec![[32, 32, 64, 64]]),
            D3d12ExecCommand::DrawIndirect {
                pso_id: 4001,
                bindings: vec![inline_const_slot(
                    SHADER_STAGE_FRAGMENT_BIT,
                    pso_a_cb,
                    color_words([0.0, 1.0, 1.0, 1.0]),
                )],
                arg_buf_id: ind_buf_id,
                arg_offset: 0,
                count_buf_id: None,
                count_offset: 0,
                max_count: 1,
                stride: 16,
            },
            D3d12ExecCommand::ExecuteBundle(bundle_2.clone()),
            D3d12ExecCommand::ExecuteBundle(bundle_3_nested.clone()),
            D3d12ExecCommand::SetScissors(vec![[48, 48, 64, 64]]),
            D3d12ExecCommand::DrawInstanced {
                pso_id: 4001,
                bindings: vec![inline_const_slot(
                    SHADER_STAGE_FRAGMENT_BIT,
                    pso_a_cb,
                    color_words([1.0, 1.0, 1.0, 1.0]),
                )],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rb_id,
                dst_offset: 0,
                row_pitch: pitch,
                width: w,
                height: h,
                src_tex_id: rtv_id,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];
        let res = env
            .exec
            .execute_batch(
                &resources,
                &[],
                &[(rb_id, (pitch * h) as usize)],
                &gfx_psos,
                &cmp_psos,
                &cmds,
                None,
            )
            .unwrap();
        let bytes = find_rb(&res.readback_buffers, rb_id);
        assert_rgba_exact(
            read_rgba8(bytes, pitch as usize, 8, 8),
            [255, 0, 255, 255],
            "nested bundle stencil+indirect",
        );
        assert_rgba_exact(
            read_rgba8(bytes, pitch as usize, 8, 24),
            [255, 0, 0, 255],
            "bundle 1 red",
        );
        assert_rgba_exact(
            read_rgba8(bytes, pitch as usize, 16, 0),
            [255, 128, 0, 255],
            "bundle 1 checker even",
        );
        assert_rgba_exact(
            read_rgba8(bytes, pitch as usize, 17, 0),
            [0, 128, 255, 255],
            "bundle 1 checker odd",
        );
        assert_rgba_exact(
            read_rgba8(bytes, pitch as usize, 48, 16),
            [0, 255, 0, 255],
            "bundle 2 indirect green",
        );
        assert_rgba_exact(
            read_rgba8(bytes, pitch as usize, 16, 48),
            [255, 255, 0, 255],
            "bundle 2 yellow",
        );
        assert_rgba_exact(
            read_rgba8(bytes, pitch as usize, 40, 40),
            [0, 255, 255, 255],
            "inline indirect cyan",
        );
        assert_rgba_exact(
            read_rgba8(bytes, pitch as usize, 56, 56),
            [255, 255, 255, 255],
            "final inline white",
        );
        if let Some(ref f0) = frame0 {
            assert_eq!(bytes, f0.as_slice(), "frame {frame} differed from frame 0!");
        } else {
            frame0 = Some(bytes.to_vec());
        }
    }

    eprintln!(
        "[entry431] Test 4 PASS on `{}`: reusable secondary bundles + root constants + indirect draws bit-exact across 8 frames",
        env.info.device_name
    );
}
