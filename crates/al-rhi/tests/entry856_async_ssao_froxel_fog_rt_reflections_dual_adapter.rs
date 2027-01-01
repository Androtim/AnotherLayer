//! Entry #856: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//!
//! 1. **Async Compute HBAO + 5x5 Depth/Normal-Aware Cross-Bilateral Blur + Timeline Semaphore
//!    Graphics Composite (`entry856_async_compute_hbao_cross_bilateral_blur_timeline_composite_dual_adapter`):**
//!    - Direct queue renders a 3D crevice scene (open backdrop wall at `z = 0.80` flanked by two
//!      foreground blocks at `z = 0.40` forming a narrow canyon/crevice, with distinct normals)
//!      into `R32_TYPELESS` depth (`D32_FLOAT` DSV / `R32_FLOAT` SRV), `R16G16B16A16_FLOAT`
//!      view-space normal, and `R16G16B16A16_FLOAT` lit color, then signals timeline fence `F = 1`.
//!    - Compute queue waits for `F = 1`, runs an 8-direction x 4-step Horizon-Based Ambient
//!      Occlusion (HBAO) compute pass into an `R32_FLOAT` UAV, issues a UAV barrier, runs a 5x5
//!      depth-aware and normal-aware cross-bilateral blur into a second `R32_FLOAT` UAV, and
//!      signals timeline fence `F = 2`.
//!    - Direct queue waits for `F = 2`, composites blurred AO onto `64x64` `R8G8B8A8_UNORM`,
//!      reads back final color plus blurred AO, and signals timeline fence `F = 3`.
//!    - Verifies monotonic timeline fence progression (`>= 3`), crevice darkening vs open wall,
//!      bilateral edge preservation across the foreground depth discontinuity (zero dark bleed),
//!      all `4096/4096` pixels against the CPU reference (`max_lsb <= 1`), and strict zero-leak
//!      teardown.
//!
//! 2. **3D Froxel Volumetric Fog Injection + Ray-March Prefix Accumulation + Scene Lookup
//!    Composite (`entry856_froxel_volumetric_fog_injection_prefix_raymarch_composite_dual_adapter`):**
//!    - Compute Pass A (`cs_5_0`) injects analytic height-dependent ground mist plus a localized
//!      volumetric spotlight cone (scattering RGB + extinction A) into a `32x32x16` `Texture3D`
//!      (`R16G16B16A16_FLOAT`) UAV (`RWTexture3D<float4>`).
//!    - Compute Pass B (`cs_5_0`) integrates Beer-Lambert transmittance and in-scattering
//!      front-to-back across all 16 depth slices into a second `32x32x16` `Texture3D`
//!      (`R16G16B16A16_FLOAT`) UAV, and records a 16-slice transmittance trace for verification.
//!    - Graphics Pass C (`vs_5_0` + `ps_5_0`) renders near, mid, and far 3D geometry with
//!      `D32_FLOAT` depth testing, samples the integrated 3D froxel volume via `SampleLevel`
//!      by `(screen_uv.x, screen_uv.y, linear_depth)`, and composites aerial perspective into
//!      `64x64` `R8G8B8A8_UNORM`.
//!    - Verifies strict monotonic Beer-Lambert transmittance decay across all 16 slices, near vs
//!      mid vs far aerial perspective, all `4096/4096` pixels against the CPU reference
//!      (`max_lsb <= 1`), and strict zero-leak teardown.
//!
//! 3. **Prefiltered Cubemap IBL PBR Specular Reflections
//!    (`entry856_prefiltered_cubemap_ibl_pbr_specular_reflections_dual_adapter`):**
//!    - Uploads a 4-mip `TextureCube` (`16x16`, `8x8`, `4x4`, `2x2` x 6 faces = 24 subresources)
//!      with distinct per-face colors at mip 0 and progressively roughness-prefiltered mips 1..3.
//!    - Graphics pass (`vs_5_0` + `ps_5_0`) renders a 2x2 grid of PBR spheres spanning smooth
//!      dielectric (`roughness = 0.0`, `F0 = 0.04`), mirror gold (`roughness = 0.0`), brushed
//!      chrome (`roughness = 0.5`, midpoint `lod = 1.5` testing hardware mip interpolation), and
//!      rough aluminum (`roughness = 1.0`, `lod = 3.0`), sampling `TextureCube` via
//!      `SampleLevel(samp, R, roughness * 3.0)` with Schlick Fresnel reflectance.
//!    - Verifies all 6 cubemap faces are sampled, Fresnel rim brightening on the dielectric
//!      sphere, smooth-to-rough mip selection and midpoint mip interpolation, all `4096/4096`
//!      pixels against the CPU reference (`max_lsb <= 1`), and strict zero-leak teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, ShaderStage,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_TYPELESS: u32 = 39;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE3D: u32 = 8;
const D3D12_SRV_DIMENSION_TEXTURECUBE: u32 = 9;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE3D: u32 = 8;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILTER_MIN_MAG_POINT_MIP_LINEAR: u32 = 0x01;
const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;

const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

const IMG_W: u32 = 64;
const IMG_H: u32 = 64;

struct AdapterCaps {
    device_name: String,
    vendor_id: u32,
    device_id: u32,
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
    let dir = std::env::temp_dir().join(format!("al_entry856_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry856 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        vendor_id: info.vendor_id,
        device_id: info.device_id,
    };
    eprintln!(
        "[entry856] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry856 skip] {label}: executor init failed ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    Some((exec, caps, cache_dir))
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

fn merge_bindings(lists: &[&[D3d12ExecShaderBindingSpec]]) -> Vec<D3d12ExecShaderBindingSpec> {
    let mut out = Vec::new();
    for list in lists {
        for &b in *list {
            if !out.iter().any(|e: &D3d12ExecShaderBindingSpec| {
                e.spirv_binding == b.spirv_binding && e.kind == b.kind
            }) {
                out.push(b);
            }
        }
    }
    out
}

fn find_binding(
    bindings: &[D3d12ExecShaderBindingSpec],
    kinds: &[u32],
    register: u32,
) -> D3d12ExecShaderBindingSpec {
    *bindings
        .iter()
        .find(|b| kinds.contains(&b.kind) && b.register == register && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kinds={kinds:?} reg={register} in {bindings:?}"))
}

fn compile_hlsl_stage(
    source_name: &str,
    src: &str,
    entry_point: &str,
    target: &str,
    expected_stage: ShaderStage,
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
    .unwrap_or_else(|e| panic!("{source_name}: compile_hlsl_to_spirv failed ({target}): {e}"));
    assert_eq!(
        compiled.stage, expected_stage,
        "{source_name}: stage mismatch"
    );
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{source_name}: pre-opt validate_spirv failed: {e}"));
    let (mut opt_words, _stats) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{source_name}: spv_opt failed: {e}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("{source_name}: post-opt validate_spirv failed: {e}"));
    if binding_offset != 0 {
        shift_spirv_bindings(&mut opt_words, binding_offset);
    }
    let exec_bindings = convert_bindings(&compiled.bindings, binding_offset);
    (opt_words, exec_bindings)
}

const fn aligned_pitch(row_bytes: u32) -> u32 {
    let a = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    row_bytes.div_ceil(a) * a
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
    mip_levels: u32,
    dxgi_format: u32,
    is_depth: bool,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels,
            dxgi_format,
            is_depth,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn make_tex3d_spec(
    id: u64,
    width: u32,
    height: u32,
    depth: u32,
    mip_levels: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 4, // D3D12_RESOURCE_DIMENSION_TEXTURE3D
            width,
            height,
            depth_or_array_size: depth,
            mip_levels,
            sample_count: 1,
            dxgi_format,
            is_depth: false,
            is_rtv: false,
        },
        placed_heap: None,
    }
}

fn make_texcube_spec(
    id: u64,
    size: u32,
    mip_levels: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 3, // D3D12_RESOURCE_DIMENSION_TEXTURE2D
            width: size,
            height: size,
            depth_or_array_size: 6,
            mip_levels,
            sample_count: 1,
            dxgi_format,
            is_depth: false,
            is_rtv: false,
        },
        placed_heap: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_formats: [u32; 8],
    num_rts: u32,
    dsv_format: u32,
    depth_enable: bool,
    depth_write: bool,
    depth_func: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv,
        bindings,
        vs_inputs,
        input_elements,
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable,
        depth_write,
        depth_func,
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
        src_blend: [D3D12_BLEND_ONE; 8],
        dst_blend: [D3D12_BLEND_ZERO; 8],
        blend_op: [D3D12_BLEND_OP_ADD; 8],
        src_blend_alpha: [D3D12_BLEND_ONE; 8],
        dst_blend_alpha: [D3D12_BLEND_ZERO; 8],
        blend_op_alpha: [D3D12_BLEND_OP_ADD; 8],
        write_mask: [D3D12_COLOR_WRITE_ENABLE_ALL; 8],
        num_rts,
        rtv_formats,
        dsv_format,
    }
}

fn barrier_cmd(resource_id: u64, before: u32, after: u32) -> D3d12ExecCommand {
    D3d12ExecCommand::ResourceBarrier {
        resource_id,
        before,
        after,
    }
}

fn uav_barrier_cmd(resource_id: u64) -> D3d12ExecCommand {
    barrier_cmd(
        resource_id,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    )
}

fn storage_buf_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    resource_id: u64,
    offset: u64,
    size: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id,
            offset,
            size,
        },
    }
}

fn tex2d_srv_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    resource_id: u64,
    dxgi_format: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id,
            most_detailed_mip: 0,
            mip_levels: 1,
            dxgi_format,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size: 1,
        },
    }
}

fn tex2d_uav_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    resource_id: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageImage {
            resource_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        },
    }
}

fn tex3d_srv_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    resource_id: u64,
    dxgi_format: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id,
            most_detailed_mip: 0,
            mip_levels: 1,
            dxgi_format,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE3D,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size: 1,
        },
    }
}

fn tex3d_uav_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    resource_id: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageImage {
            resource_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE3D,
        },
    }
}

fn texcube_srv_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    resource_id: u64,
    mip_levels: u32,
    dxgi_format: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id,
            most_detailed_mip: 0,
            mip_levels,
            dxgi_format,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size: 6,
        },
    }
}

fn sampler_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    filter: u32,
    address_mode: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter,
            address_u: address_mode,
            address_v: address_mode,
            address_w: address_mode,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: D3D12_COMPARISON_FUNC_NEVER,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 16.0,
        },
    }
}

fn push_f32s(buf: &mut Vec<u8>, vals: &[f32]) {
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn read_rgba8(bytes: &[u8], pitch: u32, x: u32, y: u32) -> [u8; 4] {
    let off = (y * pitch + x * 4) as usize;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn read_f32_tex(bytes: &[u8], pitch: u32, x: u32, y: u32) -> f32 {
    let off = (y * pitch + x * 4) as usize;
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_f32_buf(bytes: &[u8], index: usize) -> f32 {
    let off = index * 4;
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn quantize_unorm8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8
}

fn rgba_f32_to_u8(c: [f32; 4]) -> [u8; 4] {
    [
        quantize_unorm8(c[0]),
        quantize_unorm8(c[1]),
        quantize_unorm8(c[2]),
        quantize_unorm8(c[3]),
    ]
}

fn max_rgba_diff(a: [u8; 4], b: [u8; 4]) -> u8 {
    a[0].abs_diff(b[0])
        .max(a[1].abs_diff(b[1]))
        .max(a[2].abs_diff(b[2]))
        .max(a[3].abs_diff(b[3]))
}

/// Round an IEEE-754 f32 to IEEE-754 binary16 (round-to-nearest-even) and back to f32,
/// matching `DXGI_FORMAT_R16G16B16A16_FLOAT` storage quantization on the GPU.
fn round_f32_via_f16(v: f32) -> f32 {
    let bits = v.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    let h: u16 = if exp == 0xFF {
        if mant != 0 {
            (sign | 0x7E00) as u16
        } else {
            (sign | 0x7C00) as u16
        }
    } else {
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            (sign | 0x7C00) as u16
        } else if new_exp <= 0 {
            if new_exp < -10 {
                sign as u16
            } else {
                let m = (mant | 0x0080_0000) >> (1 - new_exp);
                let round_bit = 1u32 << 12;
                let rounded = (m + round_bit - 1 + ((m >> 13) & 1)) >> 13;
                (sign | rounded) as u16
            }
        } else {
            let round_bit = 1u32 << 12;
            let rounded = mant + round_bit - 1 + ((mant >> 13) & 1);
            if rounded >= 0x0080_0000 {
                let e = new_exp + 1;
                if e >= 31 {
                    (sign | 0x7C00) as u16
                } else {
                    (sign | ((e as u32) << 10)) as u16
                }
            } else {
                (sign | ((new_exp as u32) << 10) | (rounded >> 13)) as u16
            }
        }
    };

    let s = u32::from(h & 0x8000) << 16;
    let e = u32::from((h >> 10) & 0x1F);
    let m = u32::from(h & 0x03FF);
    let f_bits = if e == 0 {
        if m == 0 {
            s
        } else {
            let mut mm = m;
            let mut ee = 127 - 14;
            while (mm & 0x0400) == 0 {
                mm <<= 1;
                ee -= 1;
            }
            mm &= 0x03FF;
            s | (ee << 23) | (mm << 13)
        }
    } else if e == 31 {
        s | 0x7F80_0000 | (m << 13)
    } else {
        s | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(f_bits)
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-8 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cleanup_and_check_leaks(exec: &mut D3d12VkExecutor, resource_ids: &[u64], label: &str) {
    for &id in resource_ids {
        exec.destroy_resource(id);
    }
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    exec.retire_completed();

    let (standby_before_trim, _) = exec.recycled_slab_stats();
    if standby_before_trim > 0 {
        let tight_snap = MemoryBudgetSnapshot {
            used_bytes: 600 * 1024 * 1024,
            budget_bytes: 512 * 1024 * 1024,
            external_process_bytes: 0,
            timestamp_ns: 0,
        };
        let tight_act = BudgetActuators {
            pressure_level: PressureLevel::Critical,
            smoothed_utilization: 1.17,
            throttle_factor: 1.0,
            transient_aliasing_bias: 1.0,
            idle_pool_retire_aggressiveness: 1.0,
            reported_budget_clamp_ratio: 0.75,
        };
        let _ = exec.trim_pools_under_pressure(&tight_act, &tight_snap);
    }
    let _ = exec.evict_resources(resource_ids);

    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry856 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
    );
    assert_eq!(recycled, (0, 0), "{label}: recycled slab leak");
    assert_eq!(tracked, 0, "{label}: tracked byte leak");
    assert_eq!(ring.active_slab_count, 0, "{label}: active_slab_count leak");
    assert_eq!(
        ring.resident_slab_bytes, 0,
        "{label}: resident_slab_bytes leak"
    );
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: pending_res_destroys leak"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending_slab_retires leak"
    );
}

// =============================================================================
// Test 1: Async Compute HBAO + 5x5 Depth/Normal-Aware Cross-Bilateral Blur +
//         Timeline Semaphore Graphics Composite
// =============================================================================

#[test]
fn entry856_async_compute_hbao_cross_bilateral_blur_timeline_composite_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("async_hbao_bilateral_timeline") else {
        return;
    };

    struct ScenePanel {
        x0: u32,
        y0: u32,
        x1: u32,
        y1: u32,
        depth_z: f32,
        normal: [f32; 3],
        lit_color: [f32; 3],
    }

    // Scene geometry:
    // - Open backdrop wall at z = 0.80 across the whole 64x64 viewport.
    // - Left foreground wall at z = 0.40 (x: 10..27, y: 12..52).
    // - Right foreground angled wall at z = 0.40 (x: 33..50, y: 12..52) with tilted normal.
    // The 6-pixel canyon at x: 27..33, y: 12..52 sits at z = 0.80 between the two z = 0.40 walls,
    // creating strong horizon occlusion in the crevice while the open wall at (4, 4) remains
    // unoccluded and the foreground wall edge at (26, 32) is protected by the bilateral filter.
    let panels = [
        ScenePanel {
            x0: 0,
            y0: 0,
            x1: 64,
            y1: 64,
            depth_z: 0.80,
            normal: [0.0, 0.0, 1.0],
            lit_color: [0.75, 0.78, 0.82],
        },
        ScenePanel {
            x0: 10,
            y0: 12,
            x1: 27,
            y1: 52,
            depth_z: 0.40,
            normal: [0.0, 0.0, 1.0],
            lit_color: [0.80, 0.62, 0.42],
        },
        ScenePanel {
            x0: 33,
            y0: 12,
            x1: 50,
            y1: 52,
            depth_z: 0.40,
            normal: normalize3([-0.35, 0.15, 0.92]),
            lit_color: [0.42, 0.68, 0.80],
        },
    ];

    let mut vb_bytes = Vec::new();
    let mut vertex_count = 0u32;
    for p in &panels {
        let ndc_x0 = (p.x0 as f32 / IMG_W as f32) * 2.0 - 1.0;
        let ndc_x1 = (p.x1 as f32 / IMG_W as f32) * 2.0 - 1.0;
        let ndc_y0 = 1.0 - (p.y0 as f32 / IMG_H as f32) * 2.0;
        let ndc_y1 = 1.0 - (p.y1 as f32 / IMG_H as f32) * 2.0;
        let corners = [
            [ndc_x0, ndc_y0, p.depth_z],
            [ndc_x1, ndc_y0, p.depth_z],
            [ndc_x1, ndc_y1, p.depth_z],
            [ndc_x0, ndc_y0, p.depth_z],
            [ndc_x1, ndc_y1, p.depth_z],
            [ndc_x0, ndc_y1, p.depth_z],
        ];
        for pos in corners {
            push_f32s(&mut vb_bytes, &pos);
            push_f32s(&mut vb_bytes, &p.normal);
            push_f32s(&mut vb_bytes, &p.lit_color);
            vertex_count += 1;
        }
    }

    const GBUF_HLSL: &str = r#"
struct VSIn {
    float3 pos : POSITION;
    float3 norm : NORMAL;
    float3 lit : COLOR0;
};
struct VSOut {
    float4 pos : SV_Position;
    float3 norm : NORMAL;
    float3 lit : COLOR0;
};
VSOut VSMain(VSIn i) {
    VSOut o;
    o.pos = float4(i.pos, 1.0);
    o.norm = i.norm;
    o.lit = i.lit;
    return o;
}
struct PSOut {
    float4 rt_norm : SV_Target0;
    float4 rt_lit  : SV_Target1;
};
PSOut PSMain(VSOut i) {
    PSOut o;
    o.rt_norm = float4(i.norm, 1.0);
    o.rt_lit = float4(i.lit, 1.0);
    return o;
}
"#;

    const HBAO_CS_HLSL: &str = r#"
Texture2D<float> gDepth : register(t0);
Texture2D<float4> gNormal : register(t1);
RWTexture2D<float> gRawAo : register(u0);

float3 reconstruct_pos(int2 px, float z) {
    float u = (float(px.x) + 0.5) / 64.0;
    float v = (float(px.y) + 0.5) / 64.0;
    return float3(u * 2.0 - 1.0, 1.0 - v * 2.0, -z);
}

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= 64u || dtid.y >= 64u) return;
    int2 p = int2(dtid.xy);
    float z0 = gDepth.Load(int3(p, 0));
    float3 n0 = normalize(gNormal.Load(int3(p, 0)).xyz);
    float3 pos0 = reconstruct_pos(p, z0);

    int2 dirs[8];
    dirs[0] = int2(1, 0);
    dirs[1] = int2(-1, 0);
    dirs[2] = int2(0, 1);
    dirs[3] = int2(0, -1);
    dirs[4] = int2(1, 1);
    dirs[5] = int2(-1, 1);
    dirs[6] = int2(1, -1);
    dirs[7] = int2(-1, -1);

    float occ_sum = 0.0;
    for (int d = 0; d < 8; d++) {
        float max_sin_h = 0.0;
        for (int step = 1; step <= 4; step++) {
            int2 q = clamp(p + dirs[d] * step, int2(0, 0), int2(63, 63));
            float zq = gDepth.Load(int3(q, 0));
            float3 posq = reconstruct_pos(q, zq);
            float3 diff = posq - pos0;
            float dist2 = dot(diff, diff);
            if (dist2 > 1e-6) {
                float dist = sqrt(dist2);
                float elev = dot(diff, n0) / dist;
                float bias = 0.05;
                float falloff = saturate(1.0 - dist / 0.85);
                float contrib = saturate((elev - bias) / (1.0 - bias)) * falloff;
                if (contrib > max_sin_h) {
                    max_sin_h = contrib;
                }
            }
        }
        occ_sum += max_sin_h;
    }

    float ao = saturate(1.0 - (occ_sum / 8.0) * 1.15);
    gRawAo[dtid.xy] = ao;
}
"#;

    const BLUR_CS_HLSL: &str = r#"
Texture2D<float> gRawAo : register(t0);
Texture2D<float> gDepth : register(t1);
Texture2D<float4> gNormal : register(t2);
RWTexture2D<float> gBlurAo : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= 64u || dtid.y >= 64u) return;
    int2 p = int2(dtid.xy);
    float z0 = gDepth.Load(int3(p, 0));
    float3 n0 = normalize(gNormal.Load(int3(p, 0)).xyz);

    float accum = 0.0;
    float wsum = 0.0;
    for (int dy = -2; dy <= 2; dy++) {
        for (int dx = -2; dx <= 2; dx++) {
            int2 q = clamp(p + int2(dx, dy), int2(0, 0), int2(63, 63));
            float ao_q = gRawAo.Load(int3(q, 0));
            float z_q = gDepth.Load(int3(q, 0));
            float3 n_q = normalize(gNormal.Load(int3(q, 0)).xyz);

            float r2 = float(dx * dx + dy * dy);
            float w_spatial = exp(-r2 * 0.18);
            float w_depth = exp(-abs(z_q - z0) * 40.0);
            float ndot = max(dot(n0, n_q), 0.0);
            float w_norm = ndot * ndot * ndot * ndot;
            float w = w_spatial * w_depth * w_norm;
            accum += ao_q * w;
            wsum += w;
        }
    }
    gBlurAo[dtid.xy] = accum / max(wsum, 1e-6);
}
"#;

    const COMPOSITE_HLSL: &str = r#"
Texture2D<float4> gLit : register(t0);
Texture2D<float> gBlurAo : register(t1);

struct VSOut {
    float4 pos : SV_Position;
};
VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? -3.0 : 1.0);
    o.pos = float4(p, 0.0, 1.0);
    return o;
}
float4 PSMain(VSOut i) : SV_Target0 {
    int2 px = int2(i.pos.xy);
    float3 lit = gLit.Load(int3(px, 0)).rgb;
    float ao = gBlurAo.Load(int3(px, 0));
    return float4(saturate(lit * ao), 1.0);
}
"#;

    let (gbuf_vs_spv, gbuf_vs_b) = compile_hlsl_stage(
        "e856_t1_gbuf_vs",
        GBUF_HLSL,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (gbuf_ps_spv, gbuf_ps_b) = compile_hlsl_stage(
        "e856_t1_gbuf_ps",
        GBUF_HLSL,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (hbao_cs_spv, hbao_cs_b) = compile_hlsl_stage(
        "e856_t1_hbao_cs",
        HBAO_CS_HLSL,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (blur_cs_spv, blur_cs_b) = compile_hlsl_stage(
        "e856_t1_blur_cs",
        BLUR_CS_HLSL,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (comp_vs_spv, comp_vs_b) = compile_hlsl_stage(
        "e856_t1_comp_vs",
        COMPOSITE_HLSL,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (comp_ps_spv, comp_ps_b) = compile_hlsl_stage(
        "e856_t1_comp_ps",
        COMPOSITE_HLSL,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const ID_VB: u64 = 856_101;
    const ID_DEPTH: u64 = 856_102;
    const ID_NORM: u64 = 856_103;
    const ID_LIT: u64 = 856_104;
    const ID_RAW_AO: u64 = 856_105;
    const ID_BLUR_AO: u64 = 856_106;
    const ID_FINAL_RT: u64 = 856_107;
    const ID_RB_COLOR: u64 = 856_108;
    const ID_RB_AO: u64 = 856_109;
    const FENCE_ID: u64 = 856_150;

    let color_pitch = aligned_pitch(IMG_W * 4);
    let color_rb_bytes = u64::from(color_pitch * IMG_H);
    let ao_pitch = aligned_pitch(IMG_W * 4);
    let ao_rb_bytes = u64::from(ao_pitch * IMG_H);

    let resources = vec![
        make_buffer_spec(ID_VB, vb_bytes.len() as u64, true, false),
        make_tex2d_spec(
            ID_DEPTH,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R32_TYPELESS,
            true,
            false,
        ),
        make_tex2d_spec(
            ID_NORM,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            true,
        ),
        make_tex2d_spec(
            ID_LIT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            true,
        ),
        make_tex2d_spec(
            ID_RAW_AO,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R32_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            ID_BLUR_AO,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R32_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            ID_FINAL_RT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(ID_RB_COLOR, color_rb_bytes, false, true),
        make_buffer_spec(ID_RB_AO, ao_rb_bytes, false, true),
    ];

    let gbuf_pso = make_gfx_pso(
        856_110,
        gbuf_vs_spv,
        Some(gbuf_ps_spv),
        merge_bindings(&[&gbuf_vs_b, &gbuf_ps_b]),
        vec![
            ("POSITION".into(), 0, 0),
            ("NORMAL".into(), 0, 1),
            ("COLOR".into(), 0, 2),
        ],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".into(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "NORMAL".into(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 12,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "COLOR".into(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 24,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        [
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            0,
            0,
            0,
            0,
            0,
            0,
        ],
        2,
        DXGI_FORMAT_D32_FLOAT,
        true,
        true,
        D3D12_COMPARISON_FUNC_LESS,
    );

    let comp_pso = make_gfx_pso(
        856_111,
        comp_vs_spv,
        Some(comp_ps_spv),
        merge_bindings(&[&comp_vs_b, &comp_ps_b]),
        Vec::new(),
        Vec::new(),
        [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
        1,
        0,
        false,
        false,
        D3D12_COMPARISON_FUNC_NEVER,
    );

    let hbao_pso = D3d12ExecComputePsoSpec {
        id: 856_112,
        cs_spirv: hbao_cs_spv,
        bindings: hbao_cs_b.clone(),
    };
    let blur_pso = D3d12ExecComputePsoSpec {
        id: 856_113,
        cs_spirv: blur_cs_spv,
        bindings: blur_cs_b.clone(),
    };

    let b_hbao_depth = find_binding(&hbao_cs_b, &[1], 0);
    let b_hbao_norm = find_binding(&hbao_cs_b, &[1], 1);
    let b_hbao_out = find_binding(&hbao_cs_b, &[10], 0);

    let b_blur_raw = find_binding(&blur_cs_b, &[1], 0);
    let b_blur_depth = find_binding(&blur_cs_b, &[1], 1);
    let b_blur_norm = find_binding(&blur_cs_b, &[1], 2);
    let b_blur_out = find_binding(&blur_cs_b, &[10], 0);

    let b_comp_lit = find_binding(&comp_ps_b, &[1], 0);
    let b_comp_ao = find_binding(&comp_ps_b, &[1], 1);

    exec.create_fence(FENCE_ID, 0)
        .expect("create timeline fence");
    assert_eq!(
        exec.fence_completed_value(FENCE_ID).expect("initial fence"),
        0,
        "initial timeline fence must be 0"
    );

    // Batch 1 (Direct Queue): Render depth + normal + lit color, signal F = 1.
    let direct_gbuf_cmds = vec![
        barrier_cmd(
            ID_VB,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_NORM,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 1.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_LIT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_DEPTH,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![
                D3d12ExecRenderTarget {
                    resource_id: ID_NORM,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                },
                D3d12ExecRenderTarget {
                    resource_id: ID_LIT,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                },
            ],
            dsv: Some(D3d12ExecRenderTarget {
                resource_id: ID_DEPTH,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB, 0, 36)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: gbuf_pso.id,
            bindings: Vec::new(),
            vertex_count,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            ID_DEPTH,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_NORM,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_LIT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
    ];

    exec.execute_batch_on_queue(
        D3d12ExecQueueKind::Direct,
        &resources,
        &[(ID_VB, vb_bytes.as_slice())],
        &[],
        std::slice::from_ref(&gbuf_pso),
        &[],
        &direct_gbuf_cmds,
        &[],
        &[(FENCE_ID, 1)],
        false,
        None,
    )
    .expect("direct queue G-buffer submit failed");

    // Batch 2 (Async Compute Queue): Wait F = 1, run HBAO + 5x5 Cross-Bilateral Blur, signal F = 2.
    let compute_ao_cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: hbao_pso.id,
            bindings: vec![
                tex2d_srv_slot(
                    b_hbao_depth,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_DEPTH,
                    DXGI_FORMAT_R32_FLOAT,
                ),
                tex2d_srv_slot(
                    b_hbao_norm,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_NORM,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                ),
                tex2d_uav_slot(b_hbao_out, SHADER_STAGE_COMPUTE_BIT, ID_RAW_AO),
            ],
            x: IMG_W / 8,
            y: IMG_H / 8,
            z: 1,
        },
        uav_barrier_cmd(ID_RAW_AO),
        barrier_cmd(
            ID_RAW_AO,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: blur_pso.id,
            bindings: vec![
                tex2d_srv_slot(
                    b_blur_raw,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_RAW_AO,
                    DXGI_FORMAT_R32_FLOAT,
                ),
                tex2d_srv_slot(
                    b_blur_depth,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_DEPTH,
                    DXGI_FORMAT_R32_FLOAT,
                ),
                tex2d_srv_slot(
                    b_blur_norm,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_NORM,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                ),
                tex2d_uav_slot(b_blur_out, SHADER_STAGE_COMPUTE_BIT, ID_BLUR_AO),
            ],
            x: IMG_W / 8,
            y: IMG_H / 8,
            z: 1,
        },
        uav_barrier_cmd(ID_BLUR_AO),
    ];

    exec.execute_batch_on_queue(
        D3d12ExecQueueKind::Compute,
        &[],
        &[],
        &[],
        &[],
        &[hbao_pso, blur_pso],
        &compute_ao_cmds,
        &[(FENCE_ID, 1)],
        &[(FENCE_ID, 2)],
        false,
        None,
    )
    .expect("compute queue HBAO + bilateral blur submit failed");

    // Batch 3 (Direct Queue): Wait F = 2, composite AO onto 64x64 RGBA8_UNORM, read back, signal F = 3.
    let direct_comp_cmds = vec![
        barrier_cmd(
            ID_BLUR_AO,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_FINAL_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: ID_FINAL_RT,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: comp_pso.id,
            bindings: vec![
                tex2d_srv_slot(
                    b_comp_lit,
                    SHADER_STAGE_FRAGMENT_BIT,
                    ID_LIT,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                ),
                tex2d_srv_slot(
                    b_comp_ao,
                    SHADER_STAGE_FRAGMENT_BIT,
                    ID_BLUR_AO,
                    DXGI_FORMAT_R32_FLOAT,
                ),
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            ID_FINAL_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            ID_BLUR_AO,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_COLOR,
            dst_offset: 0,
            row_pitch: color_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: ID_FINAL_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_AO,
            dst_offset: 0,
            row_pitch: ao_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: ID_BLUR_AO,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch_out = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[
                (ID_RB_COLOR, color_rb_bytes as usize),
                (ID_RB_AO, ao_rb_bytes as usize),
            ],
            std::slice::from_ref(&comp_pso),
            &[],
            &direct_comp_cmds,
            &[(FENCE_ID, 2)],
            &[(FENCE_ID, 3)],
            true,
            None,
        )
        .expect("direct queue composite submit failed");

    let fence_done = exec
        .fence_completed_value(FENCE_ID)
        .expect("final fence value");
    assert!(
        fence_done >= 3,
        "timeline fence progression failed: expected >= 3, got {fence_done}"
    );

    // CPU reference simulation
    let mut depth_buf = vec![1.0f32; (IMG_W * IMG_H) as usize];
    let mut norm_buf = vec![[0.0f32, 0.0, 1.0]; (IMG_W * IMG_H) as usize];
    let mut lit_buf = vec![[0.0f32; 3]; (IMG_W * IMG_H) as usize];

    for p in &panels {
        for y in p.y0..p.y1 {
            for x in p.x0..p.x1 {
                let idx = (y * IMG_W + x) as usize;
                if p.depth_z < depth_buf[idx] {
                    depth_buf[idx] = p.depth_z;
                    norm_buf[idx] = [
                        round_f32_via_f16(p.normal[0]),
                        round_f32_via_f16(p.normal[1]),
                        round_f32_via_f16(p.normal[2]),
                    ];
                    lit_buf[idx] = [
                        round_f32_via_f16(p.lit_color[0]),
                        round_f32_via_f16(p.lit_color[1]),
                        round_f32_via_f16(p.lit_color[2]),
                    ];
                }
            }
        }
    }

    let reconstruct_pos = |x: i32, y: i32, z: f32| -> [f32; 3] {
        let u = (x as f32 + 0.5) / 64.0;
        let v = (y as f32 + 0.5) / 64.0;
        [u * 2.0 - 1.0, 1.0 - v * 2.0, -z]
    };

    let dirs: [(i32, i32); 8] = [
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
        (1, 1),
        (-1, 1),
        (1, -1),
        (-1, -1),
    ];

    let mut raw_ao = vec![0.0f32; (IMG_W * IMG_H) as usize];
    for y in 0..IMG_H as i32 {
        for x in 0..IMG_W as i32 {
            let idx = (y as u32 * IMG_W + x as u32) as usize;
            let z0 = depth_buf[idx];
            let n0 = normalize3(norm_buf[idx]);
            let pos0 = reconstruct_pos(x, y, z0);

            let mut occ_sum = 0.0f32;
            for &(dx, dy) in &dirs {
                let mut max_sin_h = 0.0f32;
                for step in 1..=4 {
                    let qx = (x + dx * step).clamp(0, 63);
                    let qy = (y + dy * step).clamp(0, 63);
                    let qidx = (qy as u32 * IMG_W + qx as u32) as usize;
                    let zq = depth_buf[qidx];
                    let posq = reconstruct_pos(qx, qy, zq);
                    let diff = [posq[0] - pos0[0], posq[1] - pos0[1], posq[2] - pos0[2]];
                    let dist2 = dot3(diff, diff);
                    if dist2 > 1e-6 {
                        let dist = dist2.sqrt();
                        let elev = dot3(diff, n0) / dist;
                        let bias = 0.05f32;
                        let falloff = (1.0 - dist / 0.85).clamp(0.0, 1.0);
                        let contrib = ((elev - bias) / (1.0 - bias)).clamp(0.0, 1.0) * falloff;
                        if contrib > max_sin_h {
                            max_sin_h = contrib;
                        }
                    }
                }
                occ_sum += max_sin_h;
            }
            raw_ao[idx] = (1.0 - (occ_sum / 8.0) * 1.15).clamp(0.0, 1.0);
        }
    }

    let mut blur_ao_ref = vec![0.0f32; (IMG_W * IMG_H) as usize];
    for y in 0..IMG_H as i32 {
        for x in 0..IMG_W as i32 {
            let idx = (y as u32 * IMG_W + x as u32) as usize;
            let z0 = depth_buf[idx];
            let n0 = normalize3(norm_buf[idx]);
            let mut accum = 0.0f32;
            let mut wsum = 0.0f32;
            for dy in -2..=2 {
                for dx in -2..=2 {
                    let qx = (x + dx).clamp(0, 63);
                    let qy = (y + dy).clamp(0, 63);
                    let qidx = (qy as u32 * IMG_W + qx as u32) as usize;
                    let ao_q = raw_ao[qidx];
                    let z_q = depth_buf[qidx];
                    let n_q = normalize3(norm_buf[qidx]);
                    let r2 = (dx * dx + dy * dy) as f32;
                    let w_spatial = (-r2 * 0.18).exp();
                    let w_depth = (-(z_q - z0).abs() * 40.0).exp();
                    let ndot = dot3(n0, n_q).max(0.0);
                    let w_norm = ndot * ndot * ndot * ndot;
                    let w = w_spatial * w_depth * w_norm;
                    accum += ao_q * w;
                    wsum += w;
                }
            }
            blur_ao_ref[idx] = accum / wsum.max(1e-6);
        }
    }

    let rb_color = find_rb(&batch_out.readback_buffers, ID_RB_COLOR);
    let rb_ao = find_rb(&batch_out.readback_buffers, ID_RB_AO);

    let open_wall_ao = read_f32_tex(rb_ao, ao_pitch, 4, 4);
    let crevice_ao = read_f32_tex(rb_ao, ao_pitch, 30, 32);
    let fg_edge_ao = read_f32_tex(rb_ao, ao_pitch, 26, 32);
    assert!(
        open_wall_ao > 0.98,
        "open wall AO should be ~1.0, got {open_wall_ao}"
    );
    assert!(
        crevice_ao < 0.70,
        "crevice AO should show strong darkening (<0.70), got {crevice_ao}"
    );
    assert!(
        fg_edge_ao > 0.98,
        "bilateral blur leaked crevice darkness onto foreground edge: got {fg_edge_ao}"
    );

    let mut max_ao_err = 0.0f32;
    let mut max_lsb = 0u8;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let idx = (y * IMG_W + x) as usize;
            let gpu_ao = read_f32_tex(rb_ao, ao_pitch, x, y);
            let ao_err = (gpu_ao - blur_ao_ref[idx]).abs();
            max_ao_err = max_ao_err.max(ao_err);
            assert!(
                ao_err <= 1e-3,
                "AO mismatch at ({x}, {y}): gpu={gpu_ao} ref={} err={ao_err}",
                blur_ao_ref[idx]
            );

            let lit = lit_buf[idx];
            let ao = blur_ao_ref[idx];
            let expected = rgba_f32_to_u8([lit[0] * ao, lit[1] * ao, lit[2] * ao, 1.0]);
            let actual = read_rgba8(rb_color, color_pitch, x, y);
            let diff = max_rgba_diff(actual, expected);
            max_lsb = max_lsb.max(diff);
            assert!(
                diff <= 1,
                "pixel mismatch at ({x}, {y}): actual={actual:?} expected={expected:?} diff={diff}"
            );
        }
    }

    eprintln!(
        "[entry856 PASS] async_hbao_bilateral_timeline on `{}`: fence={fence_done} open_wall_ao={open_wall_ao:.4} crevice_ao={crevice_ao:.4} fg_edge_ao={fg_edge_ao:.4} max_ao_err={max_ao_err:.6} pixels=4096/4096 max_lsb={max_lsb}",
        caps.device_name
    );

    exec.destroy_fence(FENCE_ID);
    let all_ids = [
        ID_VB,
        ID_DEPTH,
        ID_NORM,
        ID_LIT,
        ID_RAW_AO,
        ID_BLUR_AO,
        ID_FINAL_RT,
        ID_RB_COLOR,
        ID_RB_AO,
    ];
    cleanup_and_check_leaks(&mut exec, &all_ids, "async_hbao_bilateral_timeline");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// =============================================================================
// Test 2: 3D Froxel Volumetric Fog Injection + Ray-March Prefix Accumulation +
//         Scene Lookup Composite
// =============================================================================

#[test]
fn entry856_froxel_volumetric_fog_injection_prefix_raymarch_composite_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("froxel_volumetric_fog") else {
        return;
    };

    const FROXEL_W: u32 = 32;
    const FROXEL_H: u32 = 32;
    const FROXEL_D: u32 = 16;

    // 3 scene planes at distinct depths (near, mid, far) matching exact froxel slice centers
    // w = (slice + 0.5) / 16.0: far = slice 14 (0.90625), mid = slice 7 (0.46875), near = slice 1 (0.09375).
    struct FogPlane {
        x0: u32,
        y0: u32,
        x1: u32,
        y1: u32,
        linear_depth: f32,
        color: [f32; 3],
    }

    let planes = [
        FogPlane {
            x0: 0,
            y0: 0,
            x1: 64,
            y1: 64,
            linear_depth: 14.5 / 16.0,
            color: [0.18, 0.24, 0.36],
        },
        FogPlane {
            x0: 8,
            y0: 14,
            x1: 32,
            y1: 54,
            linear_depth: 7.5 / 16.0,
            color: [0.74, 0.36, 0.22],
        },
        FogPlane {
            x0: 36,
            y0: 18,
            x1: 58,
            y1: 54,
            linear_depth: 1.5 / 16.0,
            color: [0.22, 0.72, 0.44],
        },
    ];

    let mut vb_bytes = Vec::new();
    let mut vertex_count = 0u32;
    for p in &planes {
        let ndc_x0 = (p.x0 as f32 / IMG_W as f32) * 2.0 - 1.0;
        let ndc_x1 = (p.x1 as f32 / IMG_W as f32) * 2.0 - 1.0;
        let ndc_y0 = 1.0 - (p.y0 as f32 / IMG_H as f32) * 2.0;
        let ndc_y1 = 1.0 - (p.y1 as f32 / IMG_H as f32) * 2.0;
        let corners = [
            [ndc_x0, ndc_y0, p.linear_depth],
            [ndc_x1, ndc_y0, p.linear_depth],
            [ndc_x1, ndc_y1, p.linear_depth],
            [ndc_x0, ndc_y0, p.linear_depth],
            [ndc_x1, ndc_y1, p.linear_depth],
            [ndc_x0, ndc_y1, p.linear_depth],
        ];
        for pos in corners {
            push_f32s(&mut vb_bytes, &pos);
            push_f32s(&mut vb_bytes, &p.color);
            vertex_count += 1;
        }
    }

    const INJECT_CS_HLSL: &str = r#"
RWTexture3D<float4> gInjectVol : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= 32u || dtid.y >= 32u || dtid.z >= 16u) return;
    float u = (float(dtid.x) + 0.5) / 32.0;
    float v = (float(dtid.y) + 0.5) / 32.0;
    float w = (float(dtid.z) + 0.5) / 16.0;

    // Height-dependent exponential ground mist (denser toward bottom v -> 1)
    float base_density = 0.08 + 0.28 * v * v;
    float3 ambient_col = float3(0.42, 0.56, 0.78);

    // Localized warm volumetric spotlight cloud around (u=0.35, v=0.55, w=0.45)
    float3 delta = float3((u - 0.35) * 3.0, (v - 0.55) * 3.0, (w - 0.45) * 2.5);
    float spot = exp(-dot(delta, delta));
    float spot_density = 0.45 * spot;
    float3 spot_col = float3(1.0, 0.76, 0.38);

    float sigma_t = base_density + spot_density;
    float3 scattering = base_density * ambient_col + spot_density * spot_col;
    gInjectVol[dtid] = float4(scattering, sigma_t);
}
"#;

    const INTEGRATE_CS_HLSL: &str = r#"
Texture3D<float4> gInjectVol : register(t0);
RWTexture3D<float4> gIntegVol : register(u0);
RWStructuredBuffer<float> gTraceTrans : register(u1);

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= 32u || dtid.y >= 32u) return;
    float3 accum_inscatter = float3(0.0, 0.0, 0.0);
    float accum_trans = 1.0;
    float slice_dt = 0.25;

    for (uint z = 0u; z < 16u; z++) {
        float4 v = gInjectVol.Load(int4(int(dtid.x), int(dtid.y), int(z), 0));
        float3 scat = v.rgb;
        float sigma = max(v.a, 1e-5);
        float slice_trans = exp(-sigma * slice_dt);
        float3 slice_inscatter = scat * ((1.0 - slice_trans) / sigma);

        accum_inscatter += accum_trans * slice_inscatter;
        accum_trans *= slice_trans;

        gIntegVol[uint3(dtid.x, dtid.y, z)] = float4(accum_inscatter, accum_trans);
        if (dtid.x == 11u && dtid.y == 18u) {
            gTraceTrans[z] = accum_trans;
        }
    }
}
"#;

    const SCENE_FOG_HLSL: &str = r#"
Texture3D<float4> gIntegVol : register(t0);
SamplerState gLinSamp : register(s0);

struct VSIn {
    float3 pos : POSITION;
    float3 col : COLOR0;
};
struct VSOut {
    float4 pos : SV_Position;
    float3 col : COLOR0;
    float lin_depth : TEXCOORD0;
};
VSOut VSMain(VSIn i) {
    VSOut o;
    o.pos = float4(i.pos, 1.0);
    o.col = i.col;
    o.lin_depth = i.pos.z;
    return o;
}
float4 PSMain(VSOut i) : SV_Target0 {
    float2 uv = i.pos.xy / 64.0;
    float4 fog = gIntegVol.SampleLevel(gLinSamp, float3(uv.x, uv.y, i.lin_depth), 0.0);
    float3 final_rgb = saturate(i.col * fog.a + fog.rgb);
    return float4(final_rgb, 1.0);
}
"#;

    let (inject_spv, inject_b) = compile_hlsl_stage(
        "e856_t2_inject_cs",
        INJECT_CS_HLSL,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (integ_spv, integ_b) = compile_hlsl_stage(
        "e856_t2_integ_cs",
        INTEGRATE_CS_HLSL,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (scene_vs_spv, scene_vs_b) = compile_hlsl_stage(
        "e856_t2_scene_vs",
        SCENE_FOG_HLSL,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (scene_ps_spv, scene_ps_b) = compile_hlsl_stage(
        "e856_t2_scene_ps",
        SCENE_FOG_HLSL,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const ID_VB: u64 = 856_201;
    const ID_INJECT_VOL: u64 = 856_202;
    const ID_INTEG_VOL: u64 = 856_203;
    const ID_TRACE_BUF: u64 = 856_204;
    const ID_DEPTH: u64 = 856_205;
    const ID_FINAL_RT: u64 = 856_206;
    const ID_RB_COLOR: u64 = 856_207;
    const ID_RB_TRACE: u64 = 856_208;

    let color_pitch = aligned_pitch(IMG_W * 4);
    let color_rb_bytes = u64::from(color_pitch * IMG_H);
    let trace_bytes = (FROXEL_D * 4) as u64;

    let resources = vec![
        make_buffer_spec(ID_VB, vb_bytes.len() as u64, true, false),
        make_tex3d_spec(
            ID_INJECT_VOL,
            FROXEL_W,
            FROXEL_H,
            FROXEL_D,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
        ),
        make_tex3d_spec(
            ID_INTEG_VOL,
            FROXEL_W,
            FROXEL_H,
            FROXEL_D,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
        ),
        make_buffer_spec(ID_TRACE_BUF, trace_bytes, false, false),
        make_tex2d_spec(
            ID_DEPTH,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_D32_FLOAT,
            true,
            false,
        ),
        make_tex2d_spec(
            ID_FINAL_RT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(ID_RB_COLOR, color_rb_bytes, false, true),
        make_buffer_spec(ID_RB_TRACE, trace_bytes, false, true),
    ];

    let inject_pso = D3d12ExecComputePsoSpec {
        id: 856_210,
        cs_spirv: inject_spv,
        bindings: inject_b.clone(),
    };
    let integ_pso = D3d12ExecComputePsoSpec {
        id: 856_211,
        cs_spirv: integ_spv,
        bindings: integ_b.clone(),
    };
    let scene_pso = make_gfx_pso(
        856_212,
        scene_vs_spv,
        Some(scene_ps_spv),
        merge_bindings(&[&scene_vs_b, &scene_ps_b]),
        vec![("POSITION".into(), 0, 0), ("COLOR".into(), 0, 1)],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".into(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "COLOR".into(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 12,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
        1,
        DXGI_FORMAT_D32_FLOAT,
        true,
        true,
        D3D12_COMPARISON_FUNC_LESS,
    );

    let b_inj_u0 = find_binding(&inject_b, &[10], 0);
    let b_int_t0 = find_binding(&integ_b, &[1], 0);
    let b_int_u0 = find_binding(&integ_b, &[10], 0);
    let b_int_u1 = find_binding(&integ_b, &[4], 1);
    let b_sc_t0 = find_binding(&scene_ps_b, &[1], 0);
    let b_sc_s0 = find_binding(&scene_ps_b, &[3], 0);

    let cmds = vec![
        barrier_cmd(
            ID_VB,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        ),
        // Pass A: Inject analytic volumetric density/scattering into 32x32x16 Texture3D UAV
        D3d12ExecCommand::Dispatch {
            pso_id: inject_pso.id,
            bindings: vec![tex3d_uav_slot(
                b_inj_u0,
                SHADER_STAGE_COMPUTE_BIT,
                ID_INJECT_VOL,
            )],
            x: FROXEL_W / 8,
            y: FROXEL_H / 8,
            z: FROXEL_D,
        },
        uav_barrier_cmd(ID_INJECT_VOL),
        barrier_cmd(
            ID_INJECT_VOL,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        // Pass B: Front-to-back prefix ray-march accumulation into integrated 32x32x16 Texture3D UAV
        D3d12ExecCommand::Dispatch {
            pso_id: integ_pso.id,
            bindings: vec![
                tex3d_srv_slot(
                    b_int_t0,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_INJECT_VOL,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                ),
                tex3d_uav_slot(b_int_u0, SHADER_STAGE_COMPUTE_BIT, ID_INTEG_VOL),
                storage_buf_slot(
                    b_int_u1,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_TRACE_BUF,
                    0,
                    trace_bytes,
                ),
            ],
            x: FROXEL_W / 8,
            y: FROXEL_H / 8,
            z: 1,
        },
        uav_barrier_cmd(ID_INTEG_VOL),
        uav_barrier_cmd(ID_TRACE_BUF),
        barrier_cmd(
            ID_INTEG_VOL,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_TRACE_BUF,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        // Pass C: Graphics scene lookup + aerial perspective composite
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_FINAL_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_DEPTH,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: ID_FINAL_RT,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: Some(D3d12ExecRenderTarget {
                resource_id: ID_DEPTH,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB, 0, 24)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: scene_pso.id,
            bindings: vec![
                tex3d_srv_slot(
                    b_sc_t0,
                    SHADER_STAGE_FRAGMENT_BIT,
                    ID_INTEG_VOL,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                ),
                sampler_slot(
                    b_sc_s0,
                    SHADER_STAGE_FRAGMENT_BIT,
                    D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                    D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                ),
            ],
            vertex_count,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            ID_FINAL_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_COLOR,
            dst_offset: 0,
            row_pitch: color_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: ID_FINAL_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_RB_TRACE,
            dst_offset: 0,
            src_id: ID_TRACE_BUF,
            src_offset: 0,
            num_bytes: trace_bytes,
        },
    ];

    let batch_out = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[(ID_VB, vb_bytes.as_slice())],
            &[
                (ID_RB_COLOR, color_rb_bytes as usize),
                (ID_RB_TRACE, trace_bytes as usize),
            ],
            std::slice::from_ref(&scene_pso),
            &[inject_pso, integ_pso],
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("froxel fog batch execution failed");

    // CPU reference simulation
    let vol_idx =
        |x: u32, y: u32, z: u32| -> usize { ((z * FROXEL_H + y) * FROXEL_W + x) as usize };
    let mut inject_vol = vec![[0.0f32; 4]; (FROXEL_W * FROXEL_H * FROXEL_D) as usize];
    for z in 0..FROXEL_D {
        let w = (z as f32 + 0.5) / FROXEL_D as f32;
        for y in 0..FROXEL_H {
            let v = (y as f32 + 0.5) / FROXEL_H as f32;
            for x in 0..FROXEL_W {
                let u = (x as f32 + 0.5) / FROXEL_W as f32;
                let base_density = 0.08 + 0.28 * v * v;
                let ambient_col = [0.42f32, 0.56, 0.78];
                let dx = (u - 0.35) * 3.0;
                let dy = (v - 0.55) * 3.0;
                let dz = (w - 0.45) * 2.5;
                let spot = (-(dx * dx + dy * dy + dz * dz)).exp();
                let spot_density = 0.45 * spot;
                let spot_col = [1.0f32, 0.76, 0.38];
                let sigma_t = base_density + spot_density;
                let scat = [
                    base_density * ambient_col[0] + spot_density * spot_col[0],
                    base_density * ambient_col[1] + spot_density * spot_col[1],
                    base_density * ambient_col[2] + spot_density * spot_col[2],
                ];
                inject_vol[vol_idx(x, y, z)] = [
                    round_f32_via_f16(scat[0]),
                    round_f32_via_f16(scat[1]),
                    round_f32_via_f16(scat[2]),
                    round_f32_via_f16(sigma_t),
                ];
            }
        }
    }

    let mut integ_vol = vec![[0.0f32; 4]; (FROXEL_W * FROXEL_H * FROXEL_D) as usize];
    let mut trace_ref = [0.0f32; FROXEL_D as usize];
    for y in 0..FROXEL_H {
        for x in 0..FROXEL_W {
            let mut accum_inscatter = [0.0f32; 3];
            let mut accum_trans = 1.0f32;
            let slice_dt = 0.25f32;
            for z in 0..FROXEL_D {
                let v = inject_vol[vol_idx(x, y, z)];
                let sigma = v[3].max(1e-5);
                let slice_trans = (-sigma * slice_dt).exp();
                let factor = (1.0 - slice_trans) / sigma;
                for c in 0..3 {
                    accum_inscatter[c] += accum_trans * v[c] * factor;
                }
                accum_trans *= slice_trans;
                integ_vol[vol_idx(x, y, z)] = [
                    round_f32_via_f16(accum_inscatter[0]),
                    round_f32_via_f16(accum_inscatter[1]),
                    round_f32_via_f16(accum_inscatter[2]),
                    round_f32_via_f16(accum_trans),
                ];
                if x == 11 && y == 18 {
                    trace_ref[z as usize] = accum_trans;
                }
            }
        }
    }

    // Verify exact monotonic Beer-Lambert transmittance decay along column (11, 18)
    let rb_trace = find_rb(&batch_out.readback_buffers, ID_RB_TRACE);
    let mut max_trans_err = 0.0f32;
    let mut prev_t = 1.0f32;
    let mut gpu_t0 = 0.0f32;
    let mut gpu_t15 = 0.0f32;
    for (z, &ref_t) in trace_ref.iter().enumerate() {
        let gpu_t = read_f32_buf(rb_trace, z);
        if z == 0 {
            gpu_t0 = gpu_t;
        }
        if z == (FROXEL_D as usize - 1) {
            gpu_t15 = gpu_t;
        }
        assert!(
            gpu_t < prev_t,
            "transmittance must strictly decay at slice {z}: prev={prev_t} cur={gpu_t}"
        );
        prev_t = gpu_t;
        let err = (gpu_t - ref_t).abs();
        max_trans_err = max_trans_err.max(err);
        assert!(
            err <= 5e-4,
            "transmittance mismatch at slice {z}: gpu={gpu_t} ref={ref_t} err={err}",
        );
    }

    let sample_trilinear = |u: f32, v: f32, w: f32| -> [f32; 4] {
        let fx = (u * FROXEL_W as f32 - 0.5).clamp(0.0, (FROXEL_W - 1) as f32);
        let fy = (v * FROXEL_H as f32 - 0.5).clamp(0.0, (FROXEL_H - 1) as f32);
        let fz = (w * FROXEL_D as f32 - 0.5).clamp(0.0, (FROXEL_D - 1) as f32);
        let x0 = fx.floor() as u32;
        let y0 = fy.floor() as u32;
        let z0 = fz.floor() as u32;
        let x1 = (x0 + 1).min(FROXEL_W - 1);
        let y1 = (y0 + 1).min(FROXEL_H - 1);
        let z1 = (z0 + 1).min(FROXEL_D - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let tz = fz - z0 as f32;

        let mut out = [0.0f32; 4];
        for dz in 0..2 {
            let wz = if dz == 0 { 1.0 - tz } else { tz };
            let zz = if dz == 0 { z0 } else { z1 };
            for dy in 0..2 {
                let wy = if dy == 0 { 1.0 - ty } else { ty };
                let yy = if dy == 0 { y0 } else { y1 };
                for dx in 0..2 {
                    let wx = if dx == 0 { 1.0 - tx } else { tx };
                    let xx = if dx == 0 { x0 } else { x1 };
                    let wgt = wx * wy * wz;
                    let c = integ_vol[vol_idx(xx, yy, zz)];
                    for k in 0..4 {
                        out[k] += c[k] * wgt;
                    }
                }
            }
        }
        out
    };

    let rb_color = find_rb(&batch_out.readback_buffers, ID_RB_COLOR);
    let mut max_lsb = 0u8;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let mut best_depth = 1.0f32;
            let mut best_col = [0.0f32; 3];
            for p in &planes {
                if x >= p.x0 && x < p.x1 && y >= p.y0 && y < p.y1 && p.linear_depth < best_depth {
                    best_depth = p.linear_depth;
                    best_col = p.color;
                }
            }
            let u = (x as f32 + 0.5) / IMG_W as f32;
            let v = (y as f32 + 0.5) / IMG_H as f32;
            let fog = sample_trilinear(u, v, best_depth);
            let expected = rgba_f32_to_u8([
                best_col[0] * fog[3] + fog[0],
                best_col[1] * fog[3] + fog[1],
                best_col[2] * fog[3] + fog[2],
                1.0,
            ]);
            let actual = read_rgba8(rb_color, color_pitch, x, y);
            let diff = max_rgba_diff(actual, expected);
            max_lsb = max_lsb.max(diff);
            assert!(
                diff <= 1,
                "froxel pixel mismatch at ({x}, {y}): actual={actual:?} expected={expected:?} diff={diff}"
            );
        }
    }

    eprintln!(
        "[entry856 PASS] froxel_volumetric_fog on `{}`: trans[0]={gpu_t0:.4} trans[15]={gpu_t15:.4} max_trans_err={max_trans_err:.6} pixels=4096/4096 max_lsb={max_lsb}",
        caps.device_name
    );

    let all_ids = [
        ID_VB,
        ID_INJECT_VOL,
        ID_INTEG_VOL,
        ID_TRACE_BUF,
        ID_DEPTH,
        ID_FINAL_RT,
        ID_RB_COLOR,
        ID_RB_TRACE,
    ];
    cleanup_and_check_leaks(&mut exec, &all_ids, "froxel_volumetric_fog");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// =============================================================================
// Test 3: Prefiltered Cubemap IBL PBR Specular Reflections
// =============================================================================

#[test]
fn entry856_prefiltered_cubemap_ibl_pbr_specular_reflections_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("prefiltered_cubemap_ibl_pbr") else {
        return;
    };

    const CUBE_BASE: u32 = 16;
    const CUBE_MIPS: u32 = 4; // 16x16, 8x8, 4x4, 2x2

    // Distinct per-face base colors at mip 0:
    // 0: +X (Red-Orange), 1: -X (Cyan), 2: +Y (Sky Gold),
    // 3: -Y (Forest Green), 4: +Z (Royal Blue), 5: -Z (Magenta)
    let face_base_colors: [[f32; 3]; 6] = [
        [0.95, 0.25, 0.15],
        [0.15, 0.85, 0.95],
        [0.95, 0.90, 0.30],
        [0.18, 0.65, 0.25],
        [0.22, 0.35, 0.95],
        [0.88, 0.20, 0.82],
    ];
    let avg_env = [0.555f32, 0.533, 0.570];

    // Prefiltered per-(face, mip) colors quantized to RGBA8_UNORM so GPU and CPU match exactly.
    let mut cube_face_mip_u8 = [[[0u8; 4]; CUBE_MIPS as usize]; 6];
    let mut cube_face_mip_f32 = [[[0.0f32; 3]; CUBE_MIPS as usize]; 6];
    for face in 0..6usize {
        for mip in 0..CUBE_MIPS as usize {
            let t = mip as f32 / (CUBE_MIPS - 1) as f32;
            let c = [
                face_base_colors[face][0] * (1.0 - t) + avg_env[0] * t,
                face_base_colors[face][1] * (1.0 - t) + avg_env[1] * t,
                face_base_colors[face][2] * (1.0 - t) + avg_env[2] * t,
            ];
            let q = rgba_f32_to_u8([c[0], c[1], c[2], 1.0]);
            cube_face_mip_u8[face][mip] = q;
            cube_face_mip_f32[face][mip] = [
                f32::from(q[0]) / 255.0,
                f32::from(q[1]) / 255.0,
                f32::from(q[2]) / 255.0,
            ];
        }
    }

    const IBL_PBR_HLSL: &str = r#"
TextureCube<float4> gPrefilterEnv : register(t0);
SamplerState gCubeSamp : register(s0);

struct VSOut {
    float4 pos : SV_Position;
};
VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? -3.0 : 1.0);
    o.pos = float4(p, 0.0, 1.0);
    return o;
}

float4 PSMain(VSOut i) : SV_Target0 {
    float px = i.pos.x;
    float py = i.pos.y;

    // 2x2 grid of PBR spheres with slight sub-pixel center offset so no pixel lands on an exact
    // 45-degree cubemap face-diagonal tie (|rx| == |ry|).
    float qx = (px < 32.0) ? 0.0 : 1.0;
    float qy = (py < 32.0) ? 0.0 : 1.0;
    float2 center = float2(16.13 + qx * 32.0, 15.93 + qy * 32.0);
    float radius = 13.5;

    float2 d = (float2(px, py) - center) / radius;
    float r2 = dot(d, d);
    if (r2 > 1.0) {
        // Background environment sample at mip 0 along view ray (asymmetric scale avoids face-edge ties)
        float2 uv = float2(px / 64.0, py / 64.0) * 2.0 - 1.0;
        float3 bg_dir = normalize(float3(uv.x * 1.07, -uv.y * 0.93, 0.85));
        float3 env = gPrefilterEnv.SampleLevel(gCubeSamp, bg_dir, 0.0).rgb;
        return float4(env * 0.35, 1.0);
    }

    float nz = sqrt(max(1.0 - r2, 0.0));
    float3 N = normalize(float3(d.x, -d.y, nz));
    float3 V = float3(0.0, 0.0, 1.0);
    float NdotV = saturate(dot(N, V));
    float3 R = reflect(-V, N);

    // Quadrant material parameters:
    // (0,0): Smooth dielectric (roughness=0.0, F0=0.04) -> strong Fresnel rim contrast
    // (1,0): Mirror gold       (roughness=0.0, F0=(0.95, 0.78, 0.42)) -> sharp mip 0
    // (0,1): Brushed chrome    (roughness=0.5, F0=(0.90, 0.90, 0.92)) -> midpoint mip 1.5
    // (1,1): Rough aluminum    (roughness=1.0, F0=(0.90, 0.90, 0.92)) -> prefiltered mip 3.0
    float roughness = 0.0;
    float3 F0 = float3(0.04, 0.04, 0.04);
    float3 diffuse_albedo = float3(0.18, 0.20, 0.24);
    float metallic = 0.0;
    if (qx > 0.5 && qy < 0.5) {
        roughness = 0.0;
        F0 = float3(0.95, 0.78, 0.42);
        diffuse_albedo = float3(0.0, 0.0, 0.0);
        metallic = 1.0;
    } else if (qx < 0.5 && qy > 0.5) {
        roughness = 0.5;
        F0 = float3(0.90, 0.90, 0.92);
        diffuse_albedo = float3(0.0, 0.0, 0.0);
        metallic = 1.0;
    } else if (qx > 0.5 && qy > 0.5) {
        roughness = 1.0;
        F0 = float3(0.90, 0.90, 0.92);
        diffuse_albedo = float3(0.0, 0.0, 0.0);
        metallic = 1.0;
    }

    float lod = roughness * 3.0;
    float3 prefiltered = gPrefilterEnv.SampleLevel(gCubeSamp, R, lod).rgb;

    // Schlick Fresnel with roughness attenuation
    float om = 1.0 - NdotV;
    float om5 = om * om * om * om * om;
    float3 F = F0 + (max(float3(1.0 - roughness, 1.0 - roughness, 1.0 - roughness), F0) - F0) * om5;
    float3 kD = (1.0 - F) * (1.0 - metallic);
    float3 diffuse_ibl = kD * diffuse_albedo * (0.25 + 0.75 * NdotV);
    float3 specular_ibl = prefiltered * F;
    return float4(saturate(diffuse_ibl + specular_ibl), 1.0);
}
"#;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e856_t3_ibl_vs",
        IBL_PBR_HLSL,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e856_t3_ibl_ps",
        IBL_PBR_HLSL,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const ID_CUBE: u64 = 856_301;
    const ID_FINAL_RT: u64 = 856_302;
    const ID_RB_COLOR: u64 = 856_303;
    const ID_UPLOAD_BASE: u64 = 856_320;

    let color_pitch = aligned_pitch(IMG_W * 4);
    let color_rb_bytes = u64::from(color_pitch * IMG_H);

    let mut resources = vec![
        make_texcube_spec(ID_CUBE, CUBE_BASE, CUBE_MIPS, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_tex2d_spec(
            ID_FINAL_RT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(ID_RB_COLOR, color_rb_bytes, false, true),
    ];

    let mut upload_bufs: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut cmds: Vec<D3d12ExecCommand> = Vec::new();
    let mut all_ids = vec![ID_CUBE, ID_FINAL_RT, ID_RB_COLOR];

    // Upload all 6 faces x 4 mip levels (24 subresources)
    let mut up_idx = 0u64;
    for face in 0..6u32 {
        for mip in 0..CUBE_MIPS {
            let dim = (CUBE_BASE >> mip).max(1);
            let row_pitch = aligned_pitch(dim * 4);
            let mut data = vec![0u8; (row_pitch * dim) as usize];
            let px = cube_face_mip_u8[face as usize][mip as usize];
            for y in 0..dim {
                for x in 0..dim {
                    let off = (y * row_pitch + x * 4) as usize;
                    data[off..off + 4].copy_from_slice(&px);
                }
            }
            let uid = ID_UPLOAD_BASE + up_idx;
            up_idx += 1;
            resources.push(make_buffer_spec(uid, data.len() as u64, true, false));
            all_ids.push(uid);
            upload_bufs.push((uid, data));
            cmds.push(D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: ID_CUBE,
                dst_mip: mip,
                dst_array_slice: face,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: uid,
                src_offset: 0,
                row_pitch,
                width: dim,
                height: dim,
                depth: 1,
            });
        }
    }

    let pso = make_gfx_pso(
        856_310,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        Vec::new(),
        Vec::new(),
        [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
        1,
        0,
        false,
        false,
        D3D12_COMPARISON_FUNC_NEVER,
    );

    let b_t0 = find_binding(&ps_b, &[1], 0);
    let b_s0 = find_binding(&ps_b, &[3], 0);

    cmds.push(barrier_cmd(
        ID_CUBE,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    ));
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: ID_FINAL_RT,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 0.0, 0.0, 1.0],
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget {
            resource_id: ID_FINAL_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
        }],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0,
        0.0,
        IMG_W as f32,
        IMG_H as f32,
        0.0,
        1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0,
        0,
        IMG_W as i32,
        IMG_H as i32,
    ]]));
    cmds.push(D3d12ExecCommand::SetTopology(
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
    ));
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: pso.id,
        bindings: vec![
            texcube_srv_slot(
                b_t0,
                SHADER_STAGE_FRAGMENT_BIT,
                ID_CUBE,
                CUBE_MIPS,
                DXGI_FORMAT_R8G8B8A8_UNORM,
            ),
            sampler_slot(
                b_s0,
                SHADER_STAGE_FRAGMENT_BIT,
                D3D12_FILTER_MIN_MAG_POINT_MIP_LINEAR,
                D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            ),
        ],
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    cmds.push(barrier_cmd(
        ID_FINAL_RT,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: ID_RB_COLOR,
        dst_offset: 0,
        row_pitch: color_pitch,
        width: IMG_W,
        height: IMG_H,
        src_tex_id: ID_FINAL_RT,
        src_mip: 0,
        src_array_slice: 0,
    });

    let uploads_ref: Vec<(u64, &[u8])> = upload_bufs
        .iter()
        .map(|(id, bytes)| (*id, bytes.as_slice()))
        .collect();

    let batch_out = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &uploads_ref,
            &[(ID_RB_COLOR, color_rb_bytes as usize)],
            std::slice::from_ref(&pso),
            &[],
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("prefiltered cubemap IBL PBR batch execution failed");

    let select_cube_face = |dir: [f32; 3]| -> usize {
        let ax = dir[0].abs();
        let ay = dir[1].abs();
        let az = dir[2].abs();
        if ax >= ay && ax >= az {
            if dir[0] >= 0.0 {
                0
            } else {
                1
            }
        } else if ay >= ax && ay >= az {
            if dir[1] >= 0.0 {
                2
            } else {
                3
            }
        } else if dir[2] >= 0.0 {
            4
        } else {
            5
        }
    };

    let sample_cube = |dir: [f32; 3], lod: f32| -> ([f32; 3], usize) {
        let face = select_cube_face(dir);
        let l = lod.clamp(0.0, (CUBE_MIPS - 1) as f32);
        let m0 = l.floor() as usize;
        let m1 = (m0 + 1).min((CUBE_MIPS - 1) as usize);
        let frac = l - m0 as f32;
        let c0 = cube_face_mip_f32[face][m0];
        let c1 = cube_face_mip_f32[face][m1];
        (
            [
                c0[0] * (1.0 - frac) + c1[0] * frac,
                c0[1] * (1.0 - frac) + c1[1] * frac,
                c0[2] * (1.0 - frac) + c1[2] * frac,
            ],
            face,
        )
    };

    let rb_color = find_rb(&batch_out.readback_buffers, ID_RB_COLOR);
    let mut faces_hit = [0u32; 6];
    let mut max_lsb = 0u8;

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;
            let qx = if px < 32.0 { 0.0f32 } else { 1.0f32 };
            let qy = if py < 32.0 { 0.0f32 } else { 1.0f32 };
            let cx = 16.13 + qx * 32.0;
            let cy = 15.93 + qy * 32.0;
            let radius = 13.5f32;
            let dx = (px - cx) / radius;
            let dy = (py - cy) / radius;
            let r2 = dx * dx + dy * dy;

            let expected = if r2 > 1.0 {
                let u = (px / 64.0) * 2.0 - 1.0;
                let v = (py / 64.0) * 2.0 - 1.0;
                let bg_dir = normalize3([u * 1.07, -v * 0.93, 0.85]);
                let (env, _face) = sample_cube(bg_dir, 0.0);
                rgba_f32_to_u8([env[0] * 0.35, env[1] * 0.35, env[2] * 0.35, 1.0])
            } else {
                let nz = (1.0 - r2).max(0.0).sqrt();
                let n = normalize3([dx, -dy, nz]);
                let v = [0.0f32, 0.0, 1.0];
                let ndotv = dot3(n, v).clamp(0.0, 1.0);
                // reflect(-V, N) = -V - 2 * dot(-V, N) * N = 2 * dot(N, V) * N - V
                let r = [
                    2.0 * ndotv * n[0] - v[0],
                    2.0 * ndotv * n[1] - v[1],
                    2.0 * ndotv * n[2] - v[2],
                ];

                let (roughness, f0, diffuse_albedo, metallic) = if qx > 0.5 && qy < 0.5 {
                    (0.0f32, [0.95f32, 0.78, 0.42], [0.0f32; 3], 1.0f32)
                } else if qx < 0.5 && qy > 0.5 {
                    (0.5f32, [0.90f32, 0.90, 0.92], [0.0f32; 3], 1.0f32)
                } else if qx > 0.5 && qy > 0.5 {
                    (1.0f32, [0.90f32, 0.90, 0.92], [0.0f32; 3], 1.0f32)
                } else {
                    (0.0f32, [0.04f32, 0.04, 0.04], [0.18f32, 0.20, 0.24], 0.0f32)
                };

                let lod = roughness * 3.0;
                let (prefiltered, face) = sample_cube(r, lod);
                faces_hit[face] += 1;

                let om = 1.0 - ndotv;
                let om5 = om * om * om * om * om;
                let mut out_rgb = [0.0f32; 3];
                for c in 0..3 {
                    let f = f0[c] + ((1.0 - roughness).max(f0[c]) - f0[c]) * om5;
                    let kd = (1.0 - f) * (1.0 - metallic);
                    let diff_ibl = kd * diffuse_albedo[c] * (0.25 + 0.75 * ndotv);
                    let spec_ibl = prefiltered[c] * f;
                    out_rgb[c] = diff_ibl + spec_ibl;
                }
                rgba_f32_to_u8([out_rgb[0], out_rgb[1], out_rgb[2], 1.0])
            };

            let actual = read_rgba8(rb_color, color_pitch, x, y);
            let diff = max_rgba_diff(actual, expected);
            max_lsb = max_lsb.max(diff);
            assert!(
                diff <= 1,
                "IBL pixel mismatch at ({x}, {y}): actual={actual:?} expected={expected:?} diff={diff}"
            );
        }
    }

    // Verify all 6 cubemap faces were hit across the spheres
    for (face, &count) in faces_hit.iter().enumerate() {
        assert!(count > 0, "cubemap face {face} was never sampled");
    }

    // Verify Fresnel rim brightening on the smooth dielectric sphere (top-left quadrant):
    // Center (16, 16) has NdotV ~ 1.0 (F ~ 0.04) vs grazing rim (28, 16) where NdotV ~ 0.40 (high F).
    let diel_center = read_rgba8(rb_color, color_pitch, 16, 16);
    let diel_rim = read_rgba8(rb_color, color_pitch, 29, 16);
    let luma = |c: [u8; 4]| u32::from(c[0]) + u32::from(c[1]) + u32::from(c[2]);
    assert!(
        luma(diel_rim) > luma(diel_center) + 30,
        "expected dielectric Fresnel rim brightening: center={diel_center:?} rim={diel_rim:?}"
    );

    // Verify roughness mip progression on identical-F0 metallic spheres (bottom-left lod=1.5 vs bottom-right lod=3.0)
    // At sphere center (+Z Royal Blue face), higher roughness blends more toward avg_env (higher R, lower B).
    let brushed_center = read_rgba8(rb_color, color_pitch, 16, 48);
    let rough_center = read_rgba8(rb_color, color_pitch, 48, 48);
    assert!(
        rough_center[0] > brushed_center[0] + 15 && rough_center[2] + 15 < brushed_center[2],
        "expected roughness mip progression (+Z center): brushed(lod=1.5)={brushed_center:?} rough(lod=3.0)={rough_center:?}"
    );

    eprintln!(
        "[entry856 PASS] prefiltered_cubemap_ibl_pbr on `{}`: faces_hit={faces_hit:?} diel_center={diel_center:?} diel_rim={diel_rim:?} brushed={brushed_center:?} rough={rough_center:?} pixels=4096/4096 max_lsb={max_lsb}",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &all_ids, "prefiltered_cubemap_ibl_pbr");
    let _ = std::fs::remove_dir_all(&cache_dir);
}
