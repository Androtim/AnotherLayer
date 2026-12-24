//! Entry #825: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//!
//! 1. **Omnidirectional Cubemap Point-Light Shadows + 9-Tap 3D PCF
//!    (`entry825_omnidirectional_cubemap_point_shadow_and_pcf_dual_adapter`):**
//!    - Graphics Passes 1..6 (`vs_5_0` depth-only) render 6 faces (`+X, -X, +Y, -Y, +Z, -Z`) of a
//!      `64x64` `Texture2DArray` (`6` slices, `D32_FLOAT`) omnidirectional point-light depth
//!      cubemap from 6 occluders surrounding a central point light at `(0, 0, 0)`.
//!    - Graphics Pass 7 (`vs_5_0` + `ps_5_0`) binds the 6-face depth array as a `TextureCube` SRV
//!      and renders a lit 3D room (left wall, right wall, floor, ceiling, back wall, and occluder
//!      pillars) with 9-tap 3D tangent-space PCF shadow filtering into `64x64` `R8G8B8A8_UNORM`.
//!    - Verifies depth accuracy across all 6 cubemap faces, shadowed vs lit separation across
//!      multiple faces (`+X`, `-X`, `+Y`, `-Y`, `+Z`), pixel accuracy against the CPU ray-traced
//!      reference oracle, and strict zero-leak teardown.
//!
//! 2. **HDR Bloom Mip Pyramid + Separable Gaussian Blur + Progressive Tent Upsample + ACES
//!    (`entry825_hdr_bloom_mip_pyramid_separable_blur_and_aces_dual_adapter`):**
//!    - Graphics Pass 1 (`vs_5_0` + `ps_5_0`) renders an HDR `64x64` `R16G16B16A16_FLOAT` scene
//!      with two bright `> 4.0` emissive emitters (warm gold `8.0` and cyan-blue `9.0`), a dim
//!      sub-threshold midtone panel (`0.45`), and a dark background.
//!    - Compute Pass 2 (`cs_5_0`) runs bright-pass luminance thresholding into mip 0 of a 4-level
//!      `R16G16B16A16_FLOAT` bloom pyramid (`64x64` down to `8x8`).
//!    - Compute Passes 3..5 (`cs_5_0`) downsample 3 mip levels (`32x32`, `16x16`, `8x8`) via
//!      subresource `RWTexture2D` mip views; Passes 6..11 execute separable 5-tap horizontal and
//!      vertical Gaussian blur across mips `3, 2, 1`; Passes 12..14 execute progressive 3x3 tent
//!      upsampling across `3->2->1->0`.
//!    - Graphics Pass 15 (`vs_5_0` + `ps_5_0`) composites HDR + bloom + radial vignette + ACES
//!      filmic tonemapping into `64x64` `R8G8B8A8_UNORM`.
//!    - Verifies HDR peak `> 4.0`, monotonic bloom halo falloff, zero bloom around the dim panel,
//!      `4096/4096` pixels against the CPU oracle, and strict zero-leak teardown.
//!
//! 3. **24 Instanced Objects + 4-Slice `Texture2DArray` Material Atlas + Independent Blend MRT
//!    (`entry825_instanced_24_objects_material_array_and_independent_mrt_dual_adapter`):**
//!    - Uploads 24 per-instance descriptors (transforms, tint/alpha, emissive, material slice ID)
//!      in a `StructuredBuffer` plus a 4-slice `16x16` `Texture2DArray` (`R8G8B8A8_UNORM`)
//!      material atlas with distinct procedural slice patterns.
//!    - Graphics Pass 1 (`vs_5_0` + `ps_5_0`) executes a single `DrawIndexedInstanced`
//!      (`index_count=6, instance_count=24`) using `SV_InstanceID` to sample the per-instance
//!      material slice and write dual MRT outputs with independent per-RT blend states: MRT0
//!      alpha-blended (`SRC_ALPHA / INV_SRC_ALPHA`) lit scene and MRT1 additive (`ONE / ONE`)
//!      emissive mask, including 4 overlapping instances verifying multi-layer blending on both
//!      targets simultaneously.
//!    - Verifies all 24 instances, all 4 material slices, multi-layer alpha + additive blending,
//!      `4096/4096` pixels on both MRT0 and MRT1 against the CPU oracle, and zero-leak teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, ShaderStage,
};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
const D3D12_SRV_DIMENSION_TEXTURECUBE: u32 = 9;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_SRC_ALPHA: u32 = 5;
const D3D12_BLEND_INV_SRC_ALPHA: u32 = 6;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_LESS_EQUAL: u32 = 4;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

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
    independent_blend: bool,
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
    let base = if cfg!(windows) && Path::new(r"D:\AnotherLayer-cache\tmp").exists() {
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry825")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry825_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry825 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        vendor_id: info.vendor_id,
        device_id: info.device_id,
        independent_blend: vk_dev.supports_independent_blend(),
    };
    eprintln!(
        "[entry825] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} independent_blend={}",
        caps.device_name, caps.vendor_id, caps.device_id, caps.independent_blend,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry825 skip] {label}: executor init failed ({e:?})");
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

#[allow(clippy::too_many_arguments)]
fn make_tex2d_array_spec(
    id: u64,
    width: u32,
    height: u32,
    array_size: u32,
    mip_levels: u32,
    dxgi_format: u32,
    is_depth: bool,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 3,
            width,
            height,
            depth_or_array_size: array_size,
            mip_levels,
            sample_count: 1,
            dxgi_format,
            is_depth,
            is_rtv,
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

fn ubo_slot(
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
        payload: D3d12ExecResolvedBinding::UniformBuffer {
            resource_id,
            offset,
            size,
        },
    }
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

fn tex2d_srv_mips_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    resource_id: u64,
    dxgi_format: u32,
    most_detailed_mip: u32,
    mip_levels: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id,
            most_detailed_mip,
            mip_levels,
            dxgi_format,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size: 1,
        },
    }
}

fn tex_cube_srv_slot(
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
            view_dimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size: 6,
        },
    }
}

fn tex2d_array_srv_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    resource_id: u64,
    dxgi_format: u32,
    array_size: u32,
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
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size,
        },
    }
}

fn tex2d_uav_mip_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    resource_id: u64,
    mip_slice: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageImage {
            resource_id,
            mip_slice,
            first_array_slice: 0,
            array_size: 1,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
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

fn read_rgba16f_tex(bytes: &[u8], pitch: u32, x: u32, y: u32) -> [f32; 4] {
    let off = (y * pitch + x * 8) as usize;
    [
        f16_bits_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]])),
        f16_bits_to_f32(u16::from_le_bytes([bytes[off + 2], bytes[off + 3]])),
        f16_bits_to_f32(u16::from_le_bytes([bytes[off + 4], bytes[off + 5]])),
        f16_bits_to_f32(u16::from_le_bytes([bytes[off + 6], bytes[off + 7]])),
    ]
}

fn quantize_unorm8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        if mant == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00 | ((mant >> 13) as u16);
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7C00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - half_exp) as u32;
        let half_m = (m + (1 << (shift - 1))) >> shift;
        return sign | (half_m as u16);
    }
    let rounded_m = mant + 0x0000_1000;
    if (rounded_m & 0x0080_0000) != 0 {
        let e = half_exp + 1;
        if e >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((e as u16) << 10);
    }
    sign | ((half_exp as u16) << 10) | ((rounded_m >> 13) as u16)
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let out = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(out)
}

fn quantize_f16(v: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(v))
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
        "[entry825 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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

// ============================================================================
// Test 1: Omnidirectional Cubemap Point-Light Shadows + 9-Tap 3D PCF
// ============================================================================

const CUBE_SHADOW_SIZE: u32 = 64;
const SHADOW_NEAR: f32 = 0.25;
const SHADOW_FAR: f32 = 10.0;

const CUBE_DEPTH_VS: &str = r#"
cbuffer FaceViewProj : register(b0) {
    float4 row0;
    float4 row1;
    float4 row2;
    float4 row3;
};
struct VsIn {
    float3 pos : POSITION;
    float3 nrm : NORMAL;
    float3 col : COLOR;
};
float4 main(VsIn input) : SV_Position {
    float4 p = float4(input.pos, 1.0);
    return float4(dot(row0, p), dot(row1, p), dot(row2, p), dot(row3, p));
}
"#;

const CUBE_LIT_VS: &str = r#"
cbuffer CamViewProj : register(b0) {
    float4 row0;
    float4 row1;
    float4 row2;
    float4 row3;
};
struct VsIn {
    float3 pos : POSITION;
    float3 nrm : NORMAL;
    float3 col : COLOR;
};
struct VsOut {
    float4 pos : SV_Position;
    float3 world_pos : TEXCOORD0;
    float3 world_nrm : TEXCOORD1;
    float3 albedo : COLOR0;
};
VsOut main(VsIn input) {
    VsOut o;
    float4 p = float4(input.pos, 1.0);
    o.pos = float4(dot(row0, p), dot(row1, p), dot(row2, p), dot(row3, p));
    o.world_pos = input.pos;
    o.world_nrm = input.nrm;
    o.albedo = input.col;
    return o;
}
"#;

const CUBE_LIT_PS: &str = r#"
cbuffer LightParams : register(b0) {
    float4 light_pos_near;   // xyz = light_pos, w = shadow_near
    float4 shadow_far_bias;  // x = shadow_far, y = bias, z = pcf_scale, w = ambient
};
TextureCube<float> gShadowCube : register(t0);
SamplerState gPointClamp : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float3 world_pos : TEXCOORD0;
    float3 world_nrm : TEXCOORD1;
    float3 albedo : COLOR0;
};

float4 main(PsIn input) : SV_Target {
    float3 light_pos = light_pos_near.xyz;
    float near_z = light_pos_near.w;
    float far_z = shadow_far_bias.x;
    float bias = shadow_far_bias.y;
    float pcf_scale = shadow_far_bias.z;
    float ambient = shadow_far_bias.w;

    float3 v = input.world_pos - light_pos;
    float dist = length(v);
    float3 dir = v / max(dist, 1e-5);
    float3 l_dir = -dir;
    float3 n = normalize(input.world_nrm);
    float ndotl = saturate(dot(n, l_dir));

    float z_view = max(abs(v.x), max(abs(v.y), abs(v.z)));
    float ref_depth = (far_z * (z_view - near_z)) / (z_view * (far_z - near_z));

    float3 up_vec = (abs(dir.y) < 0.9) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 t1 = normalize(cross(up_vec, dir));
    float3 t2 = cross(dir, t1);

    float lit_sum = 0.0;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            float3 sample_v = dir + (t1 * float(dx) + t2 * float(dy)) * pcf_scale;
            float sampled_d = gShadowCube.SampleLevel(gPointClamp, sample_v, 0.0);
            lit_sum += ((ref_depth - bias) <= sampled_d) ? 1.0 : 0.0;
        }
    }
    float visibility = lit_sum / 9.0;

    float atten = 1.0 / (1.0 + 0.055 * dist * dist);
    float3 color = input.albedo * (ambient + 1.15 * ndotl * atten * visibility);
    return float4(saturate(color), 1.0);
}
"#;

#[derive(Clone, Copy)]
struct Vec3([f32; 3]);

impl Vec3 {
    fn new(x: f32, y: f32, z: f32) -> Self {
        Self([x, y, z])
    }
    fn add(self, o: Self) -> Self {
        Self([self.0[0] + o.0[0], self.0[1] + o.0[1], self.0[2] + o.0[2]])
    }
    fn sub(self, o: Self) -> Self {
        Self([self.0[0] - o.0[0], self.0[1] - o.0[1], self.0[2] - o.0[2]])
    }
    fn scale(self, s: f32) -> Self {
        Self([self.0[0] * s, self.0[1] * s, self.0[2] * s])
    }
    fn dot(self, o: Self) -> f32 {
        self.0[0] * o.0[0] + self.0[1] * o.0[1] + self.0[2] * o.0[2]
    }
    fn cross(self, o: Self) -> Self {
        Self([
            self.0[1] * o.0[2] - self.0[2] * o.0[1],
            self.0[2] * o.0[0] - self.0[0] * o.0[2],
            self.0[0] * o.0[1] - self.0[1] * o.0[0],
        ])
    }
    fn len(self) -> f32 {
        self.dot(self).sqrt()
    }
    fn normalize(self) -> Self {
        let l = self.len().max(1e-6);
        self.scale(1.0 / l)
    }
}

fn mat4_mul(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0f32; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            out[r][c] =
                a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c] + a[r][3] * b[3][c];
        }
    }
    out
}

fn look_at_lh(eye: Vec3, target: Vec3, up: Vec3) -> [[f32; 4]; 4] {
    let z = target.sub(eye).normalize();
    let x = up.cross(z).normalize();
    let y = z.cross(x);
    [
        [x.0[0], x.0[1], x.0[2], -x.dot(eye)],
        [y.0[0], y.0[1], y.0[2], -y.dot(eye)],
        [z.0[0], z.0[1], z.0[2], -z.dot(eye)],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn perspective_lh_zo(fov_y_rad: f32, aspect: f32, near_z: f32, far_z: f32) -> [[f32; 4]; 4] {
    let f = 1.0 / (0.5 * fov_y_rad).tan();
    let q = far_z / (far_z - near_z);
    [
        [f / aspect, 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, q, -near_z * q],
        [0.0, 0.0, 1.0, 0.0],
    ]
}

fn mat4_to_bytes(m: [[f32; 4]; 4]) -> Vec<u8> {
    let mut out = Vec::with_capacity(64);
    for row in m {
        for v in row {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

#[derive(Clone, Copy)]
struct BoxGeom {
    min: [f32; 3],
    max: [f32; 3],
    color: [f32; 3],
}

fn push_vertex(buf: &mut Vec<u8>, pos: [f32; 3], nrm: [f32; 3], col: [f32; 3]) {
    for &v in pos.iter().chain(nrm.iter()).chain(col.iter()) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

fn push_quad(
    buf: &mut Vec<u8>,
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    nrm: [f32; 3],
    col: [f32; 3],
) {
    push_vertex(buf, p0, nrm, col);
    push_vertex(buf, p1, nrm, col);
    push_vertex(buf, p2, nrm, col);
    push_vertex(buf, p0, nrm, col);
    push_vertex(buf, p2, nrm, col);
    push_vertex(buf, p3, nrm, col);
}

fn push_box(buf: &mut Vec<u8>, b: BoxGeom) {
    let [x0, y0, z0] = b.min;
    let [x1, y1, z1] = b.max;
    let c = b.color;
    // +X
    push_quad(
        buf,
        [x1, y0, z0],
        [x1, y1, z0],
        [x1, y1, z1],
        [x1, y0, z1],
        [1.0, 0.0, 0.0],
        c,
    );
    // -X
    push_quad(
        buf,
        [x0, y0, z1],
        [x0, y1, z1],
        [x0, y1, z0],
        [x0, y0, z0],
        [-1.0, 0.0, 0.0],
        c,
    );
    // +Y
    push_quad(
        buf,
        [x0, y1, z0],
        [x0, y1, z1],
        [x1, y1, z1],
        [x1, y1, z0],
        [0.0, 1.0, 0.0],
        c,
    );
    // -Y
    push_quad(
        buf,
        [x0, y0, z1],
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y0, z1],
        [0.0, -1.0, 0.0],
        c,
    );
    // +Z
    push_quad(
        buf,
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
        [0.0, 0.0, 1.0],
        c,
    );
    // -Z
    push_quad(
        buf,
        [x1, y0, z0],
        [x0, y0, z0],
        [x0, y1, z0],
        [x1, y1, z0],
        [0.0, 0.0, -1.0],
        c,
    );
}

fn ray_aabb_hit(origin: Vec3, dir: Vec3, b: BoxGeom) -> Option<(f32, Vec3)> {
    let mut tmin = 0.001f32;
    let mut tmax = 100.0f32;
    let mut hit_nrm = Vec3::new(0.0, 0.0, 0.0);
    for axis in 0..3 {
        let o = origin.0[axis];
        let d = dir.0[axis];
        if d.abs() < 1e-7 {
            if o < b.min[axis] || o > b.max[axis] {
                return None;
            }
        } else {
            let inv_d = 1.0 / d;
            let mut t0 = (b.min[axis] - o) * inv_d;
            let mut t1 = (b.max[axis] - o) * inv_d;
            let mut n_sign = -1.0f32;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
                n_sign = 1.0;
            }
            if t0 > tmin {
                tmin = t0;
                let mut n = [0.0f32; 3];
                n[axis] = n_sign;
                hit_nrm = Vec3(n);
            }
            tmax = tmax.min(t1);
            if tmin > tmax {
                return None;
            }
        }
    }
    Some((tmin, hit_nrm))
}

fn cube_face_basis(face: usize) -> (Vec3, Vec3, Vec3) {
    // Returns (forward, up, right) matching D3D12/Vulkan cubemap faces 0..6.
    let (fwd, up) = match face {
        0 => (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)), // +X
        1 => (Vec3::new(-1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)), // -X
        2 => (Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 0.0, -1.0)), // +Y
        3 => (Vec3::new(0.0, -1.0, 0.0), Vec3::new(0.0, 0.0, 1.0)), // -Y
        4 => (Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 1.0, 0.0)), // +Z
        _ => (Vec3::new(0.0, 0.0, -1.0), Vec3::new(0.0, 1.0, 0.0)), // -Z
    };
    let right = up.cross(fwd).normalize();
    let true_up = fwd.cross(right);
    (fwd, true_up, right)
}

fn sample_cpu_cubemap(faces: &[[f32; 4096]; 6], dir: Vec3) -> f32 {
    let ax = dir.0[0].abs();
    let ay = dir.0[1].abs();
    let az = dir.0[2].abs();
    let (face, sc, tc, ma) = if ax >= ay && ax >= az {
        if dir.0[0] >= 0.0 {
            (0usize, -dir.0[2], -dir.0[1], ax)
        } else {
            (1usize, dir.0[2], -dir.0[1], ax)
        }
    } else if ay >= ax && ay >= az {
        if dir.0[1] >= 0.0 {
            (2usize, dir.0[0], dir.0[2], ay)
        } else {
            (3usize, dir.0[0], -dir.0[2], ay)
        }
    } else if dir.0[2] >= 0.0 {
        (4usize, dir.0[0], -dir.0[1], az)
    } else {
        (5usize, -dir.0[0], -dir.0[1], az)
    };
    let u = ((sc / ma) * 0.5 + 0.5).clamp(0.0, 0.999999);
    let v = ((tc / ma) * 0.5 + 0.5).clamp(0.0, 0.999999);
    let x = ((u * CUBE_SHADOW_SIZE as f32).floor() as usize).min((CUBE_SHADOW_SIZE - 1) as usize);
    let y = ((v * CUBE_SHADOW_SIZE as f32).floor() as usize).min((CUBE_SHADOW_SIZE - 1) as usize);
    faces[face][y * CUBE_SHADOW_SIZE as usize + x]
}

#[test]
fn entry825_omnidirectional_cubemap_point_shadow_and_pcf_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("cubemap_point_shadow_pcf") else {
        return;
    };

    let light_pos = Vec3::new(0.0, 0.0, 0.0);
    let shadow_bias = 0.008f32;
    let pcf_scale = 0.035f32;
    let ambient = 0.14f32;

    // 6 occluder boxes around the point light (one per cubemap face!).
    let occluders = [
        // 0: Right pillar (+X face)
        BoxGeom {
            min: [1.25, -1.25, 0.15],
            max: [1.95, 0.95, 1.05],
            color: [0.90, 0.42, 0.32],
        },
        // 1: Left pillar (-X face)
        BoxGeom {
            min: [-1.95, -1.25, 0.15],
            max: [-1.25, 0.95, 1.05],
            color: [0.32, 0.60, 0.90],
        },
        // 2: Back pillar (+Z face)
        BoxGeom {
            min: [-0.55, -1.45, 1.45],
            max: [0.55, 0.45, 2.15],
            color: [0.45, 0.82, 0.46],
        },
        // 3: Ceiling beam (+Y face)
        BoxGeom {
            min: [-0.85, 0.98, 0.85],
            max: [0.85, 1.32, 1.55],
            color: [0.86, 0.76, 0.36],
        },
        // 4: Floor pedestal (-Y face)
        BoxGeom {
            min: [-0.45, -1.38, -0.65],
            max: [0.45, -1.02, 0.25],
            color: [0.76, 0.56, 0.36],
        },
        // 5: Rear block (-Z face, behind camera)
        BoxGeom {
            min: [-0.55, -0.55, -1.90],
            max: [0.55, 0.55, -1.30],
            color: [0.72, 0.48, 0.82],
        },
    ];

    // Build shadow caster VB (all 6 occluder boxes).
    let mut shadow_vb_bytes = Vec::new();
    for &b in &occluders {
        push_box(&mut shadow_vb_bytes, b);
    }
    let shadow_vert_count = (shadow_vb_bytes.len() / 36) as u32;

    // Build lit room VB (5 room walls + 5 visible occluders 0..5).
    let mut room_vb_bytes = Vec::new();
    let rx = 3.5f32;
    let ry = 2.2f32;
    let rz_back = 4.0f32;
    let rz_front = -4.0f32;
    // Right wall (+X)
    push_quad(
        &mut room_vb_bytes,
        [rx, -ry, rz_front],
        [rx, ry, rz_front],
        [rx, ry, rz_back],
        [rx, -ry, rz_back],
        [-1.0, 0.0, 0.0],
        [0.85, 0.72, 0.65],
    );
    // Left wall (-X)
    push_quad(
        &mut room_vb_bytes,
        [-rx, -ry, rz_back],
        [-rx, ry, rz_back],
        [-rx, ry, rz_front],
        [-rx, -ry, rz_front],
        [1.0, 0.0, 0.0],
        [0.65, 0.78, 0.88],
    );
    // Floor (-Y)
    push_quad(
        &mut room_vb_bytes,
        [-rx, -ry, rz_front],
        [-rx, -ry, rz_back],
        [rx, -ry, rz_back],
        [rx, -ry, rz_front],
        [0.0, 1.0, 0.0],
        [0.76, 0.76, 0.74],
    );
    // Ceiling (+Y)
    push_quad(
        &mut room_vb_bytes,
        [-rx, ry, rz_back],
        [-rx, ry, rz_front],
        [rx, ry, rz_front],
        [rx, ry, rz_back],
        [0.0, -1.0, 0.0],
        [0.72, 0.72, 0.78],
    );
    // Back wall (+Z)
    push_quad(
        &mut room_vb_bytes,
        [-rx, -ry, rz_back],
        [-rx, ry, rz_back],
        [rx, ry, rz_back],
        [rx, -ry, rz_back],
        [0.0, 0.0, -1.0],
        [0.82, 0.82, 0.76],
    );
    for &b in &occluders[..5] {
        push_box(&mut room_vb_bytes, b);
    }
    let room_vert_count = (room_vb_bytes.len() / 36) as u32;

    // Compile shaders.
    let (depth_vs_spv, depth_vs_binds) = compile_hlsl_stage(
        "e825_cube_depth_vs",
        CUBE_DEPTH_VS,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (lit_vs_spv, lit_vs_binds) = compile_hlsl_stage(
        "e825_cube_lit_vs",
        CUBE_LIT_VS,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (lit_ps_spv, lit_ps_binds) = compile_hlsl_stage(
        "e825_cube_lit_ps",
        CUBE_LIT_PS,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let vs_inputs = vec![
        ("POSITION".to_string(), 0, 0),
        ("NORMAL".to_string(), 0, 1),
        ("COLOR".to_string(), 0, 2),
    ];
    let input_elems = vec![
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
            semantic_name: "NORMAL".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 12,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "COLOR".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 24,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];

    const PSO_DEPTH: u64 = 825_101;
    const PSO_LIT: u64 = 825_102;
    let lit_merged = merge_bindings(&[&lit_vs_binds, &lit_ps_binds]);
    let gfx_psos = vec![
        make_gfx_pso(
            PSO_DEPTH,
            depth_vs_spv,
            None,
            depth_vs_binds.clone(),
            vs_inputs.clone(),
            input_elems.clone(),
            [0; 8],
            0,
            DXGI_FORMAT_D32_FLOAT,
            true,
            true,
            D3D12_COMPARISON_FUNC_LESS_EQUAL,
        ),
        make_gfx_pso(
            PSO_LIT,
            lit_vs_spv,
            Some(lit_ps_spv),
            lit_merged,
            vs_inputs,
            input_elems,
            [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
            1,
            DXGI_FORMAT_D32_FLOAT,
            true,
            true,
            D3D12_COMPARISON_FUNC_LESS_EQUAL,
        ),
    ];

    // Resources.
    const RES_SHADOW_VB: u64 = 825_110;
    const RES_ROOM_VB: u64 = 825_111;
    const RES_FACE_CB_BASE: u64 = 825_112; // 112..117 (6 faces)
    const RES_CAM_CB: u64 = 825_118;
    const RES_LIGHT_CB: u64 = 825_119;
    const RES_SHADOW_CUBE: u64 = 825_120;
    const RES_CAM_DEPTH: u64 = 825_121;
    const RES_LIT_RT: u64 = 825_122;
    const RES_RB_COLOR: u64 = 825_123;
    const RES_RB_FACE_BASE: u64 = 825_124; // 124..129 (6 depth faces)

    let depth_pitch = aligned_pitch(CUBE_SHADOW_SIZE * 4);
    let depth_face_bytes = u64::from(depth_pitch * CUBE_SHADOW_SIZE);
    let color_pitch = aligned_pitch(IMG_W * 4);
    let color_bytes = u64::from(color_pitch * IMG_H);

    let mut specs = vec![
        make_buffer_spec(RES_SHADOW_VB, shadow_vb_bytes.len() as u64, true, false),
        make_buffer_spec(RES_ROOM_VB, room_vb_bytes.len() as u64, true, false),
        make_buffer_spec(RES_CAM_CB, 256, true, false),
        make_buffer_spec(RES_LIGHT_CB, 256, true, false),
        make_tex2d_array_spec(
            RES_SHADOW_CUBE,
            CUBE_SHADOW_SIZE,
            CUBE_SHADOW_SIZE,
            6,
            1,
            DXGI_FORMAT_D32_FLOAT,
            true,
            false,
        ),
        make_tex2d_spec(
            RES_CAM_DEPTH,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_D32_FLOAT,
            true,
            false,
        ),
        make_tex2d_spec(
            RES_LIT_RT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RES_RB_COLOR, color_bytes, false, true),
    ];
    for f in 0..6u64 {
        specs.push(make_buffer_spec(RES_FACE_CB_BASE + f, 256, true, false));
        specs.push(make_buffer_spec(
            RES_RB_FACE_BASE + f,
            depth_face_bytes,
            false,
            true,
        ));
    }
    let all_res_ids: Vec<u64> = specs.iter().map(|s| s.id).collect();

    // Matrices.
    let cube_proj = perspective_lh_zo(std::f32::consts::FRAC_PI_2, 1.0, SHADOW_NEAR, SHADOW_FAR);
    let mut face_cb_data = Vec::with_capacity(6);
    for f in 0..6usize {
        let (fwd, up, _right) = cube_face_basis(f);
        let view = look_at_lh(light_pos, light_pos.add(fwd), up);
        let vp = mat4_mul(cube_proj, view);
        face_cb_data.push(mat4_to_bytes(vp));
    }

    let cam_eye = Vec3::new(0.0, 0.25, -3.45);
    let cam_target = Vec3::new(0.0, -0.05, 1.0);
    let cam_up = Vec3::new(0.0, 1.0, 0.0);
    let cam_fov = 75.0f32.to_radians();
    let cam_proj = perspective_lh_zo(cam_fov, 1.0, 0.2, 20.0);
    let cam_view = look_at_lh(cam_eye, cam_target, cam_up);
    let cam_vp_bytes = mat4_to_bytes(mat4_mul(cam_proj, cam_view));

    let mut light_cb_bytes = Vec::with_capacity(32);
    for v in [
        light_pos.0[0],
        light_pos.0[1],
        light_pos.0[2],
        SHADOW_NEAR,
        SHADOW_FAR,
        shadow_bias,
        pcf_scale,
        ambient,
    ] {
        light_cb_bytes.extend_from_slice(&v.to_le_bytes());
    }

    let mut uploads: Vec<(u64, &[u8])> = vec![
        (RES_SHADOW_VB, &shadow_vb_bytes),
        (RES_ROOM_VB, &room_vb_bytes),
        (RES_CAM_CB, &cam_vp_bytes),
        (RES_LIGHT_CB, &light_cb_bytes),
    ];
    for (f, bytes) in face_cb_data.iter().enumerate() {
        uploads.push((RES_FACE_CB_BASE + f as u64, bytes.as_slice()));
    }

    let depth_cb_bind = find_binding(&depth_vs_binds, &[0], 0);
    let lit_cam_cb_bind = find_binding(&lit_vs_binds, &[0], 0);
    let lit_light_cb_bind = find_binding(&lit_ps_binds, &[0], 0);
    let lit_cube_bind = find_binding(&lit_ps_binds, &[1], 0);
    let lit_samp_bind = find_binding(&lit_ps_binds, &[3], 0);

    // Record commands: Passes 1..6 (6 depth cubemap faces) + Pass 7 (lit room).
    let mut cmds = vec![
        D3d12ExecCommand::SetViewports(vec![[
            0.0,
            0.0,
            CUBE_SHADOW_SIZE as f32,
            CUBE_SHADOW_SIZE as f32,
            0.0,
            1.0,
        ]]),
        D3d12ExecCommand::SetScissors(vec![[
            0,
            0,
            CUBE_SHADOW_SIZE as i32,
            CUBE_SHADOW_SIZE as i32,
        ]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(RES_SHADOW_VB, 0, 36)],
        },
    ];

    for f in 0..6u32 {
        cmds.push(D3d12ExecCommand::ClearDsv {
            resource_id: RES_SHADOW_CUBE,
            mip_slice: 0,
            first_array_slice: f,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        });
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: Vec::new(),
            dsv: Some(D3d12ExecRenderTarget {
                resource_id: RES_SHADOW_CUBE,
                mip_slice: 0,
                first_array_slice: f,
                array_size: 1,
            }),
        });
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DEPTH,
            bindings: vec![ubo_slot(
                depth_cb_bind,
                SHADER_STAGE_VERTEX_BIT,
                RES_FACE_CB_BASE + u64::from(f),
                0,
                64,
            )],
            vertex_count: shadow_vert_count,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
    }

    // Transition cubemap from DEPTH_WRITE -> PIXEL_SHADER_RESOURCE and render lit room.
    cmds.push(barrier_cmd(
        RES_SHADOW_CUBE,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    ));
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: RES_LIT_RT,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 0.0, 0.0, 1.0],
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::ClearDsv {
        resource_id: RES_CAM_DEPTH,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        clear_flags: D3D12_CLEAR_FLAG_DEPTH,
        depth: 1.0,
        stencil: 0,
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(RES_LIT_RT, 0)],
        dsv: Some(D3d12ExecRenderTarget::mip(RES_CAM_DEPTH, 0)),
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
    cmds.push(D3d12ExecCommand::SetVertexBuffers {
        start_slot: 0,
        views: vec![(RES_ROOM_VB, 0, 36)],
    });
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: PSO_LIT,
        bindings: vec![
            ubo_slot(lit_cam_cb_bind, SHADER_STAGE_VERTEX_BIT, RES_CAM_CB, 0, 64),
            ubo_slot(
                lit_light_cb_bind,
                SHADER_STAGE_FRAGMENT_BIT,
                RES_LIGHT_CB,
                0,
                32,
            ),
            tex_cube_srv_slot(
                lit_cube_bind,
                SHADER_STAGE_FRAGMENT_BIT,
                RES_SHADOW_CUBE,
                DXGI_FORMAT_D32_FLOAT,
            ),
            sampler_slot(
                lit_samp_bind,
                SHADER_STAGE_FRAGMENT_BIT,
                D3D12_FILTER_MIN_MAG_MIP_POINT,
                D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            ),
        ],
        vertex_count: room_vert_count,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });

    // Readback lit room + all 6 depth cubemap faces.
    cmds.push(barrier_cmd(
        RES_LIT_RT,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RES_RB_COLOR,
        dst_offset: 0,
        row_pitch: color_pitch,
        width: IMG_W,
        height: IMG_H,
        src_tex_id: RES_LIT_RT,
        src_mip: 0,
        src_array_slice: 0,
    });
    cmds.push(barrier_cmd(
        RES_SHADOW_CUBE,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    for f in 0..6u32 {
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_FACE_BASE + u64::from(f),
            dst_offset: 0,
            row_pitch: depth_pitch,
            width: CUBE_SHADOW_SIZE,
            height: CUBE_SHADOW_SIZE,
            src_tex_id: RES_SHADOW_CUBE,
            src_mip: 0,
            src_array_slice: f,
        });
    }

    let mut readback_reqs = vec![(RES_RB_COLOR, color_bytes as usize)];
    for f in 0..6u64 {
        readback_reqs.push((RES_RB_FACE_BASE + f, depth_face_bytes as usize));
    }
    let result = exec
        .execute_batch(
            &specs,
            &uploads,
            &readback_reqs,
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch test1");
    assert_eq!(result.draw_calls, 7, "expected 6 cubemap + 1 lit room draw");

    // 1. CPU reference ray-traced depth cubemap & face verification.
    let mut cpu_cube = [[1.0f32; 4096]; 6];
    let mut gpu_cube = [[1.0f32; 4096]; 6];
    let mut face_occluded_counts = [0usize; 6];
    let mut face_depth_matches = [0usize; 6];

    for f in 0..6usize {
        let rb = find_rb(&result.readback_buffers, RES_RB_FACE_BASE + f as u64);
        let (fwd, up, right) = cube_face_basis(f);
        for y in 0..CUBE_SHADOW_SIZE {
            for x in 0..CUBE_SHADOW_SIZE {
                let u = ((x as f32 + 0.5) / CUBE_SHADOW_SIZE as f32) * 2.0 - 1.0;
                let v = 1.0 - ((y as f32 + 0.5) / CUBE_SHADOW_SIZE as f32) * 2.0;
                let ray_dir = fwd.add(right.scale(u)).add(up.scale(v)).normalize();
                let mut best_t = f32::INFINITY;
                for &b in &occluders {
                    if let Some((t, _)) = ray_aabb_hit(light_pos, ray_dir, b) {
                        if t < best_t {
                            best_t = t;
                        }
                    }
                }
                let cpu_d = if best_t.is_finite() {
                    let hit_p = light_pos.add(ray_dir.scale(best_t));
                    let z_view = hit_p.dot(fwd);
                    (SHADOW_FAR * (z_view - SHADOW_NEAR)) / (z_view * (SHADOW_FAR - SHADOW_NEAR))
                } else {
                    1.0
                };
                let idx = (y * CUBE_SHADOW_SIZE + x) as usize;
                cpu_cube[f][idx] = cpu_d;
                let gpu_d = read_f32_tex(rb, depth_pitch, x, y);
                gpu_cube[f][idx] = gpu_d;
                if gpu_d < 0.99 {
                    face_occluded_counts[f] += 1;
                }
                if (gpu_d - cpu_d).abs() <= 0.02 {
                    face_depth_matches[f] += 1;
                }
            }
        }
        assert!(
            face_occluded_counts[f] >= 40,
            "cubemap face {f} should have real occluder depth, got {}",
            face_occluded_counts[f]
        );
        assert!(
            face_depth_matches[f] >= 3900,
            "cubemap face {f} depth mismatch vs CPU ray-cast: {}/4096",
            face_depth_matches[f]
        );
    }

    // 2. CPU reference ray-traced lit room with 9-tap 3D PCF.
    let color_rb = find_rb(&result.readback_buffers, RES_RB_COLOR);
    let cam_fwd = cam_target.sub(cam_eye).normalize();
    let cam_right = cam_up.cross(cam_fwd).normalize();
    let cam_true_up = cam_fwd.cross(cam_right);
    let tan_half_fov = (0.5 * cam_fov).tan();

    let mut shadow_pixels_by_face = [0usize; 6];
    let mut lit_pixels_by_face = [0usize; 6];
    let mut partial_pcf_pixels = 0usize;
    let mut matched_pixels = 0usize;
    let mut interior_matched = 0usize;
    let mut interior_total = 0usize;

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let ndc_x = ((x as f32 + 0.5) / IMG_W as f32) * 2.0 - 1.0;
            let ndc_y = 1.0 - ((y as f32 + 0.5) / IMG_H as f32) * 2.0;
            let ray_dir = cam_fwd
                .add(cam_right.scale(ndc_x * tan_half_fov))
                .add(cam_true_up.scale(ndc_y * tan_half_fov))
                .normalize();

            // Intersect 5 room planes + 5 visible occluders.
            let mut best_t = f32::INFINITY;
            let mut hit_nrm = Vec3::new(0.0, 0.0, 0.0);
            let mut hit_albedo = [0.0f32; 3];
            let mut is_wall = false;

            // Room planes:
            let planes: [(usize, f32, [f32; 3], [f32; 3]); 5] = [
                (0, rx, [-1.0, 0.0, 0.0], [0.85, 0.72, 0.65]),
                (0, -rx, [1.0, 0.0, 0.0], [0.65, 0.78, 0.88]),
                (1, -ry, [0.0, 1.0, 0.0], [0.76, 0.76, 0.74]),
                (1, ry, [0.0, -1.0, 0.0], [0.72, 0.72, 0.78]),
                (2, rz_back, [0.0, 0.0, -1.0], [0.82, 0.82, 0.76]),
            ];
            for &(axis, plane_val, nrm, alb) in &planes {
                let d = ray_dir.0[axis];
                if d.abs() > 1e-6 {
                    let t = (plane_val - cam_eye.0[axis]) / d;
                    if t > 0.2 && t < best_t {
                        let p = cam_eye.add(ray_dir.scale(t));
                        if p.0[0] >= -rx - 1e-3
                            && p.0[0] <= rx + 1e-3
                            && p.0[1] >= -ry - 1e-3
                            && p.0[1] <= ry + 1e-3
                            && p.0[2] >= rz_front - 1e-3
                            && p.0[2] <= rz_back + 1e-3
                        {
                            best_t = t;
                            hit_nrm = Vec3(nrm);
                            hit_albedo = alb;
                            is_wall = true;
                        }
                    }
                }
            }
            for &b in &occluders[..5] {
                if let Some((t, nrm)) = ray_aabb_hit(cam_eye, ray_dir, b) {
                    if t > 0.2 && t < best_t {
                        best_t = t;
                        hit_nrm = nrm;
                        hit_albedo = b.color;
                        is_wall = false;
                    }
                }
            }

            assert!(best_t.is_finite(), "ray ({x},{y}) missed room");
            let world_pos = cam_eye.add(ray_dir.scale(best_t));
            let v = world_pos.sub(light_pos);
            let dist = v.len();
            let dir = v.scale(1.0 / dist.max(1e-5));
            let ndotl = hit_nrm.dot(dir.scale(-1.0)).clamp(0.0, 1.0);
            let z_view = v.0[0].abs().max(v.0[1].abs()).max(v.0[2].abs());
            let ref_depth =
                (SHADOW_FAR * (z_view - SHADOW_NEAR)) / (z_view * (SHADOW_FAR - SHADOW_NEAR));

            let up_v = if dir.0[1].abs() < 0.9 {
                Vec3::new(0.0, 1.0, 0.0)
            } else {
                Vec3::new(1.0, 0.0, 0.0)
            };
            let t1 = up_v.cross(dir).normalize();
            let t2 = dir.cross(t1);

            let mut lit_sum_cpu = 0.0f32;
            let mut lit_sum_gpu_cube = 0.0f32;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let sv = dir.add(
                        t1.scale(dx as f32 * pcf_scale)
                            .add(t2.scale(dy as f32 * pcf_scale)),
                    );
                    if (ref_depth - shadow_bias) <= sample_cpu_cubemap(&cpu_cube, sv) {
                        lit_sum_cpu += 1.0;
                    }
                    if (ref_depth - shadow_bias) <= sample_cpu_cubemap(&gpu_cube, sv) {
                        lit_sum_gpu_cube += 1.0;
                    }
                }
            }
            let vis = lit_sum_cpu / 9.0;
            let atten = 1.0 / (1.0 + 0.055 * dist * dist);

            if is_wall {
                let ax = dir.0[0].abs();
                let ay = dir.0[1].abs();
                let az = dir.0[2].abs();
                let face_idx = if ax >= ay && ax >= az {
                    if dir.0[0] >= 0.0 {
                        0
                    } else {
                        1
                    }
                } else if ay >= ax && ay >= az {
                    if dir.0[1] >= 0.0 {
                        2
                    } else {
                        3
                    }
                } else if dir.0[2] >= 0.0 {
                    4
                } else {
                    5
                };
                if vis < 0.25 {
                    shadow_pixels_by_face[face_idx] += 1;
                } else if vis > 0.85 {
                    lit_pixels_by_face[face_idx] += 1;
                } else {
                    partial_pcf_pixels += 1;
                }
            }

            let exp_px = [
                quantize_unorm8(hit_albedo[0] * (ambient + 1.15 * ndotl * atten * vis)),
                quantize_unorm8(hit_albedo[1] * (ambient + 1.15 * ndotl * atten * vis)),
                quantize_unorm8(hit_albedo[2] * (ambient + 1.15 * ndotl * atten * vis)),
                255u8,
            ];
            let got_px = read_rgba8(color_rb, color_pitch, x, y);
            let max_ch_diff = (0..4)
                .map(|c| got_px[c].abs_diff(exp_px[c]))
                .max()
                .unwrap_or(0);

            if max_ch_diff <= 4 {
                matched_pixels += 1;
            }
            // Interior pixels (away from PCF penumbra transitions and exact silhouette edges):
            let vis_gpu_cube = lit_sum_gpu_cube / 9.0;
            if (vis == 0.0 || vis == 1.0) && (vis - vis_gpu_cube).abs() < 1e-5 {
                interior_total += 1;
                if max_ch_diff <= 4 {
                    interior_matched += 1;
                }
            }
        }
    }

    // Verify shadowed AND lit regions across all 5 visible cubemap faces (+X, -X, +Y, -Y, +Z).
    for f in 0..5usize {
        assert!(
            shadow_pixels_by_face[f] >= 12,
            "face {f} expected >= 12 shadowed wall pixels, got {}",
            shadow_pixels_by_face[f]
        );
        assert!(
            lit_pixels_by_face[f] >= 40,
            "face {f} expected >= 40 lit wall pixels, got {}",
            lit_pixels_by_face[f]
        );
    }
    assert!(
        partial_pcf_pixels >= 30,
        "expected >= 30 smooth PCF penumbra pixels, got {partial_pcf_pixels}"
    );
    assert!(
        matched_pixels >= 3800,
        "expected >= 3800/4096 pixels matching CPU ray-traced oracle, got {matched_pixels}/4096"
    );
    let interior_ratio = interior_matched as f32 / interior_total.max(1) as f32;
    assert!(
        interior_ratio >= 0.96,
        "expected >= 96% interior pixel match, got {interior_matched}/{interior_total} ({:.2}%)",
        interior_ratio * 100.0
    );

    eprintln!(
        "[entry825 PASS] cubemap_point_shadow_pcf on `{}`: face_occluded={face_occluded_counts:?} \
         shadow_by_face={shadow_pixels_by_face:?} lit_by_face={lit_pixels_by_face:?} \
         pcf_penumbra={partial_pcf_pixels} matched={matched_pixels}/4096 interior={interior_matched}/{interior_total}",
        caps.device_name,
    );

    cleanup_and_check_leaks(&mut exec, &all_res_ids, "cubemap_point_shadow_pcf");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: HDR Bloom Mip Pyramid + Separable Blur + Tent Upsample + ACES
// ============================================================================

const BLOOM_MIPS: u32 = 4; // 64, 32, 16, 8

const HDR_SCENE_VS: &str = r#"
struct VsIn {
    float3 pos : POSITION;
    float3 col : COLOR;
};
struct VsOut {
    float4 pos : SV_Position;
    float3 col : COLOR0;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos, 1.0);
    o.col = input.col;
    return o;
}
"#;

const HDR_SCENE_PS: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float3 col : COLOR0;
};
float4 main(PsIn input) : SV_Target {
    return float4(input.col, 1.0);
}
"#;

const BLOOM_BRIGHT_PASS_CS: &str = r#"
Texture2D<float4> gHdrScene : register(t0);
RWTexture2D<float4> gBloomMip0 : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 64 || tid.y >= 64) {
        return;
    }
    float3 rgb = gHdrScene.Load(int3(tid.xy, 0)).rgb;
    float lum = dot(rgb, float3(0.2126, 0.7152, 0.0722));
    float contrib = max(lum - 1.0, 0.0) / max(lum, 0.0001);
    gBloomMip0[int2(tid.xy)] = float4(rgb * contrib, 1.0);
}
"#;

const BLOOM_DOWNSAMPLE_CS: &str = r#"
cbuffer DownParams : register(b0) {
    uint dst_w;
    uint dst_h;
    uint pad0;
    uint pad1;
};
RWTexture2D<float4> gSrcMip : register(u0);
RWTexture2D<float4> gDstMip : register(u1);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= dst_w || tid.y >= dst_h) {
        return;
    }
    int2 base = int2(tid.xy) * 2;
    float4 s = gSrcMip[base + int2(0, 0)]
             + gSrcMip[base + int2(1, 0)]
             + gSrcMip[base + int2(0, 1)]
             + gSrcMip[base + int2(1, 1)];
    gDstMip[int2(tid.xy)] = s * 0.25;
}
"#;

const BLOOM_BLUR_CS: &str = r#"
cbuffer BlurParams : register(b0) {
    uint tex_w;
    uint tex_h;
    int dir_x;
    int dir_y;
};
RWTexture2D<float4> gSrcMip : register(u0);
RWTexture2D<float4> gDstMip : register(u1);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= tex_w || tid.y >= tex_h) {
        return;
    }
    int2 p = int2(tid.xy);
    int2 max_p = int2(int(tex_w) - 1, int(tex_h) - 1);
    int2 step = int2(dir_x, dir_y);

    int2 p_m2 = clamp(p - step * 2, int2(0, 0), max_p);
    int2 p_m1 = clamp(p - step,     int2(0, 0), max_p);
    int2 p_p1 = clamp(p + step,     int2(0, 0), max_p);
    int2 p_p2 = clamp(p + step * 2, int2(0, 0), max_p);

    float4 acc = gSrcMip[p_m2] * 0.0625
               + gSrcMip[p_m1] * 0.25
               + gSrcMip[p]    * 0.375
               + gSrcMip[p_p1] * 0.25
               + gSrcMip[p_p2] * 0.0625;
    gDstMip[p] = acc;
}
"#;

const BLOOM_TENT_UPSAMPLE_CS: &str = r#"
cbuffer UpParams : register(b0) {
    uint dst_w;
    uint dst_h;
    uint src_w;
    uint src_h;
};
RWTexture2D<float4> gLowMip : register(u0);
RWTexture2D<float4> gHighMip : register(u1);
RWTexture2D<float4> gOutMip : register(u2);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= dst_w || tid.y >= dst_h) {
        return;
    }
    int2 c = int2(tid.xy) / 2;
    int2 max_s = int2(int(src_w) - 1, int(src_h) - 1);
    int2 xm1 = clamp(c + int2(-1, 0), int2(0, 0), max_s);
    int2 xp1 = clamp(c + int2( 1, 0), int2(0, 0), max_s);
    int2 ym1 = clamp(c + int2( 0,-1), int2(0, 0), max_s);
    int2 yp1 = clamp(c + int2( 0, 1), int2(0, 0), max_s);
    int2 tl  = clamp(c + int2(-1,-1), int2(0, 0), max_s);
    int2 tr  = clamp(c + int2( 1,-1), int2(0, 0), max_s);
    int2 bl  = clamp(c + int2(-1, 1), int2(0, 0), max_s);
    int2 br  = clamp(c + int2( 1, 1), int2(0, 0), max_s);

    float4 tent = (gLowMip[tl] + gLowMip[tr] + gLowMip[bl] + gLowMip[br]) * 0.0625
                + (gLowMip[xm1] + gLowMip[xp1] + gLowMip[ym1] + gLowMip[yp1]) * 0.125
                + gLowMip[c] * 0.25;
    gOutMip[int2(tid.xy)] = gHighMip[int2(tid.xy)] + tent * 0.65;
}
"#;

const BLOOM_COMPOSITE_VS: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};
VsOut main(uint vid : SV_VertexID) {
    float2 pos = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? -3.0 : 1.0);
    float2 uv = float2((vid == 1) ? 2.0 : 0.0, (vid == 2) ? 2.0 : 0.0);
    VsOut o;
    o.pos = float4(pos, 0.0, 1.0);
    o.uv = uv;
    return o;
}
"#;

const BLOOM_COMPOSITE_PS: &str = r#"
Texture2D<float4> gHdrScene : register(t0);
Texture2D<float4> gBloom : register(t1);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};

float3 aces_tonemap(float3 x) {
    float3 a = x * (2.51 * x + 0.03);
    float3 b = x * (2.43 * x + 0.59) + 0.14;
    return saturate(a / b);
}

float4 main(PsIn input) : SV_Target {
    int2 px = int2(input.pos.xy);
    float3 hdr = gHdrScene.Load(int3(px, 0)).rgb;
    float3 bloom = gBloom.Load(int3(px, 0)).rgb;
    float3 combined = hdr + bloom * 0.35;

    float2 centered = (float2(px) + 0.5) / 64.0 - 0.5;
    float r = length(centered) * 1.41421356;
    float vig = saturate(1.0 - 0.45 * r * r);

    float3 mapped = aces_tonemap(combined * vig);
    float3 srgb = pow(max(mapped, 0.0), 1.0 / 2.2);
    return float4(srgb, 1.0);
}
"#;

fn push_px_quad_hdr(buf: &mut Vec<u8>, x0: u32, y0: u32, x1: u32, y1: u32, col: [f32; 3]) {
    let nx0 = (x0 as f32 / IMG_W as f32) * 2.0 - 1.0;
    let nx1 = (x1 as f32 / IMG_W as f32) * 2.0 - 1.0;
    let ny0 = 1.0 - (y0 as f32 / IMG_H as f32) * 2.0;
    let ny1 = 1.0 - (y1 as f32 / IMG_H as f32) * 2.0;
    let verts = [
        [nx0, ny0, 0.5],
        [nx1, ny0, 0.5],
        [nx1, ny1, 0.5],
        [nx0, ny0, 0.5],
        [nx1, ny1, 0.5],
        [nx0, ny1, 0.5],
    ];
    for p in verts {
        for &v in p.iter().chain(col.iter()) {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
}

fn u32x4_bytes(vals: [u32; 4]) -> Vec<u8> {
    let mut out = Vec::with_capacity(16);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn q_f16_rgba(v: [f32; 4]) -> [f32; 4] {
    [
        quantize_f16(v[0]),
        quantize_f16(v[1]),
        quantize_f16(v[2]),
        quantize_f16(v[3]),
    ]
}

#[test]
fn entry825_hdr_bloom_mip_pyramid_separable_blur_and_aces_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("hdr_bloom_pyramid_aces") else {
        return;
    };

    // Scene geometry: 2 bright (>4.0) emitters + 1 dim non-blooming panel.
    let bg_hdr = [0.02f32, 0.03, 0.05, 1.0];
    let gold_rect = (14u32, 26u32, 22u32, 38u32);
    let gold_hdr = [8.0f32, 4.5, 0.8];
    let cyan_rect = (42u32, 16u32, 50u32, 24u32);
    let cyan_hdr = [0.9f32, 5.5, 9.0];
    let dim_rect = (24u32, 46u32, 40u32, 54u32);
    let dim_hdr = [0.45f32, 0.35, 0.25];

    let mut hdr_vb_bytes = Vec::new();
    push_px_quad_hdr(
        &mut hdr_vb_bytes,
        gold_rect.0,
        gold_rect.1,
        gold_rect.2,
        gold_rect.3,
        gold_hdr,
    );
    push_px_quad_hdr(
        &mut hdr_vb_bytes,
        cyan_rect.0,
        cyan_rect.1,
        cyan_rect.2,
        cyan_rect.3,
        cyan_hdr,
    );
    push_px_quad_hdr(
        &mut hdr_vb_bytes,
        dim_rect.0,
        dim_rect.1,
        dim_rect.2,
        dim_rect.3,
        dim_hdr,
    );
    let hdr_vert_count = (hdr_vb_bytes.len() / 24) as u32;

    // Compile all shaders.
    let (hdr_vs_spv, _) = compile_hlsl_stage(
        "e825_hdr_vs",
        HDR_SCENE_VS,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (hdr_ps_spv, _) = compile_hlsl_stage(
        "e825_hdr_ps",
        HDR_SCENE_PS,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (bright_cs_spv, bright_binds) = compile_hlsl_stage(
        "e825_bloom_bright_cs",
        BLOOM_BRIGHT_PASS_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (down_cs_spv, down_binds) = compile_hlsl_stage(
        "e825_bloom_down_cs",
        BLOOM_DOWNSAMPLE_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (blur_cs_spv, blur_binds) = compile_hlsl_stage(
        "e825_bloom_blur_cs",
        BLOOM_BLUR_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (up_cs_spv, up_binds) = compile_hlsl_stage(
        "e825_bloom_up_cs",
        BLOOM_TENT_UPSAMPLE_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (comp_vs_spv, _) = compile_hlsl_stage(
        "e825_bloom_comp_vs",
        BLOOM_COMPOSITE_VS,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (comp_ps_spv, comp_ps_binds) = compile_hlsl_stage(
        "e825_bloom_comp_ps",
        BLOOM_COMPOSITE_PS,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const PSO_HDR: u64 = 825_201;
    const PSO_BRIGHT: u64 = 825_202;
    const PSO_DOWN: u64 = 825_203;
    const PSO_BLUR: u64 = 825_204;
    const PSO_UP: u64 = 825_205;
    const PSO_COMP: u64 = 825_206;

    let gfx_psos = vec![
        make_gfx_pso(
            PSO_HDR,
            hdr_vs_spv,
            Some(hdr_ps_spv),
            Vec::new(),
            vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)],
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
                    dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
                    input_slot: 0,
                    aligned_byte_offset: 12,
                    input_slot_class: 0,
                    instance_data_step_rate: 0,
                },
            ],
            [DXGI_FORMAT_R16G16B16A16_FLOAT, 0, 0, 0, 0, 0, 0, 0],
            1,
            0,
            false,
            false,
            D3D12_COMPARISON_FUNC_ALWAYS,
        ),
        make_gfx_pso(
            PSO_COMP,
            comp_vs_spv,
            Some(comp_ps_spv),
            comp_ps_binds.clone(),
            Vec::new(),
            Vec::new(),
            [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
            1,
            0,
            false,
            false,
            D3D12_COMPARISON_FUNC_ALWAYS,
        ),
    ];
    let compute_psos = vec![
        D3d12ExecComputePsoSpec {
            id: PSO_BRIGHT,
            cs_spirv: bright_cs_spv,
            bindings: bright_binds.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_DOWN,
            cs_spirv: down_cs_spv,
            bindings: down_binds.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_BLUR,
            cs_spirv: blur_cs_spv,
            bindings: blur_binds.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_UP,
            cs_spirv: up_cs_spv,
            bindings: up_binds.clone(),
        },
    ];

    // Resources.
    const RES_HDR_VB: u64 = 825_210;
    const RES_HDR_RT: u64 = 825_211;
    const RES_BLOOM_A: u64 = 825_212;
    const RES_BLOOM_B: u64 = 825_213;
    const RES_FINAL_RT: u64 = 825_214;
    const RES_RB_HDR: u64 = 825_215;
    const RES_RB_BLOOM0: u64 = 825_216;
    const RES_RB_FINAL: u64 = 825_217;
    const RES_CB_BASE: u64 = 825_220; // 12 small CBs (3 down + 6 blur + 3 up)

    let hdr_pitch = aligned_pitch(IMG_W * 8);
    let hdr_bytes = u64::from(hdr_pitch * IMG_H);
    let final_pitch = aligned_pitch(IMG_W * 4);
    let final_bytes = u64::from(final_pitch * IMG_H);

    // Prepare CB payloads.
    let mut cb_payloads: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut next_cb = RES_CB_BASE;
    // Downsample CBs for mips 1, 2, 3 (dims 32, 16, 8)
    let mut down_cbs = [0u64; 3];
    for (i, m) in [1u32, 2, 3].into_iter().enumerate() {
        let dim = IMG_W >> m;
        down_cbs[i] = next_cb;
        cb_payloads.push((next_cb, u32x4_bytes([dim, dim, 0, 0])));
        next_cb += 1;
    }
    // Blur CBs for mips 3, 2, 1 (H and V each)
    let mut blur_h_cbs = [0u64; 3];
    let mut blur_v_cbs = [0u64; 3];
    for (i, m) in [3u32, 2, 1].into_iter().enumerate() {
        let dim = IMG_W >> m;
        blur_h_cbs[i] = next_cb;
        cb_payloads.push((next_cb, u32x4_bytes([dim, dim, 1, 0])));
        next_cb += 1;
        blur_v_cbs[i] = next_cb;
        cb_payloads.push((next_cb, u32x4_bytes([dim, dim, 0, 1])));
        next_cb += 1;
    }
    // Upsample CBs for 3->2 (16 from 8), 2->1 (32 from 16), 1->0 (64 from 32)
    let mut up_cbs = [0u64; 3];
    for (i, dst_m) in [2u32, 1, 0].into_iter().enumerate() {
        let dst_dim = IMG_W >> dst_m;
        let src_dim = IMG_W >> (dst_m + 1);
        up_cbs[i] = next_cb;
        cb_payloads.push((next_cb, u32x4_bytes([dst_dim, dst_dim, src_dim, src_dim])));
        next_cb += 1;
    }

    let mut specs = vec![
        make_buffer_spec(RES_HDR_VB, hdr_vb_bytes.len() as u64, true, false),
        make_tex2d_spec(
            RES_HDR_RT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            true,
        ),
        make_tex2d_spec(
            RES_BLOOM_A,
            IMG_W,
            IMG_H,
            BLOOM_MIPS,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            RES_BLOOM_B,
            IMG_W,
            IMG_H,
            BLOOM_MIPS,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            RES_FINAL_RT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RES_RB_HDR, hdr_bytes, false, true),
        make_buffer_spec(RES_RB_BLOOM0, hdr_bytes, false, true),
        make_buffer_spec(RES_RB_FINAL, final_bytes, false, true),
    ];
    for &(cb_id, _) in &cb_payloads {
        specs.push(make_buffer_spec(cb_id, 256, true, false));
    }
    let all_res_ids: Vec<u64> = specs.iter().map(|s| s.id).collect();

    let mut uploads: Vec<(u64, &[u8])> = vec![(RES_HDR_VB, &hdr_vb_bytes)];
    for (cb_id, bytes) in &cb_payloads {
        uploads.push((*cb_id, bytes.as_slice()));
    }

    let bright_t0 = find_binding(&bright_binds, &[1], 0);
    let bright_u0 = find_binding(&bright_binds, &[10], 0);
    let down_b0 = find_binding(&down_binds, &[0], 0);
    let down_u0 = find_binding(&down_binds, &[10], 0);
    let down_u1 = find_binding(&down_binds, &[10], 1);
    let blur_b0 = find_binding(&blur_binds, &[0], 0);
    let blur_u0 = find_binding(&blur_binds, &[10], 0);
    let blur_u1 = find_binding(&blur_binds, &[10], 1);
    let up_b0 = find_binding(&up_binds, &[0], 0);
    let up_u0 = find_binding(&up_binds, &[10], 0);
    let up_u1 = find_binding(&up_binds, &[10], 1);
    let up_u2 = find_binding(&up_binds, &[10], 2);
    let comp_t0 = find_binding(&comp_ps_binds, &[1], 0);
    let comp_t1 = find_binding(&comp_ps_binds, &[1], 1);

    let mut cmds = vec![
        // Pass 1: HDR scene render.
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_HDR_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_hdr,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_HDR_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(RES_HDR_VB, 0, 24)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_HDR,
            bindings: Vec::new(),
            vertex_count: hdr_vert_count,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 2: Bright-pass threshold -> bloom_a mip 0.
        barrier_cmd(
            RES_HDR_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_BRIGHT,
            bindings: vec![
                tex2d_srv_mips_slot(
                    bright_t0,
                    SHADER_STAGE_COMPUTE_BIT,
                    RES_HDR_RT,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                    0,
                    1,
                ),
                tex2d_uav_mip_slot(bright_u0, SHADER_STAGE_COMPUTE_BIT, RES_BLOOM_A, 0),
            ],
            x: 8,
            y: 8,
            z: 1,
        },
        uav_barrier_cmd(RES_BLOOM_A),
    ];

    // Passes 3..5: 3-level mip downsample (0->1, 1->2, 2->3).
    for (i, dst_m) in [1u32, 2, 3].into_iter().enumerate() {
        let dim = IMG_W >> dst_m;
        let groups = dim.div_ceil(8);
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_DOWN,
            bindings: vec![
                ubo_slot(down_b0, SHADER_STAGE_COMPUTE_BIT, down_cbs[i], 0, 16),
                tex2d_uav_mip_slot(down_u0, SHADER_STAGE_COMPUTE_BIT, RES_BLOOM_A, dst_m - 1),
                tex2d_uav_mip_slot(down_u1, SHADER_STAGE_COMPUTE_BIT, RES_BLOOM_A, dst_m),
            ],
            x: groups,
            y: groups,
            z: 1,
        });
        cmds.push(uav_barrier_cmd(RES_BLOOM_A));
    }

    // Passes 6..11: Separable H+V Gaussian blur on mips 3, 2, 1.
    for (i, m) in [3u32, 2, 1].into_iter().enumerate() {
        let dim = IMG_W >> m;
        let groups = dim.div_ceil(8);
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_BLUR,
            bindings: vec![
                ubo_slot(blur_b0, SHADER_STAGE_COMPUTE_BIT, blur_h_cbs[i], 0, 16),
                tex2d_uav_mip_slot(blur_u0, SHADER_STAGE_COMPUTE_BIT, RES_BLOOM_A, m),
                tex2d_uav_mip_slot(blur_u1, SHADER_STAGE_COMPUTE_BIT, RES_BLOOM_B, m),
            ],
            x: groups,
            y: groups,
            z: 1,
        });
        cmds.push(uav_barrier_cmd(RES_BLOOM_B));
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_BLUR,
            bindings: vec![
                ubo_slot(blur_b0, SHADER_STAGE_COMPUTE_BIT, blur_v_cbs[i], 0, 16),
                tex2d_uav_mip_slot(blur_u0, SHADER_STAGE_COMPUTE_BIT, RES_BLOOM_B, m),
                tex2d_uav_mip_slot(blur_u1, SHADER_STAGE_COMPUTE_BIT, RES_BLOOM_A, m),
            ],
            x: groups,
            y: groups,
            z: 1,
        });
        cmds.push(uav_barrier_cmd(RES_BLOOM_A));
    }

    // Passes 12..14: Progressive 3x3 tent upsample (3->2, 2->1, 1->0) into bloom_b.
    let up_sources: [(u64, u32, u32, usize); 3] = [
        (RES_BLOOM_A, 3, 2, 0),
        (RES_BLOOM_B, 2, 1, 1),
        (RES_BLOOM_B, 1, 0, 2),
    ];
    for (low_res, low_mip, dst_mip, cb_idx) in up_sources {
        let dim = IMG_W >> dst_mip;
        let groups = dim.div_ceil(8);
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_UP,
            bindings: vec![
                ubo_slot(up_b0, SHADER_STAGE_COMPUTE_BIT, up_cbs[cb_idx], 0, 16),
                tex2d_uav_mip_slot(up_u0, SHADER_STAGE_COMPUTE_BIT, low_res, low_mip),
                tex2d_uav_mip_slot(up_u1, SHADER_STAGE_COMPUTE_BIT, RES_BLOOM_A, dst_mip),
                tex2d_uav_mip_slot(up_u2, SHADER_STAGE_COMPUTE_BIT, RES_BLOOM_B, dst_mip),
            ],
            x: groups,
            y: groups,
            z: 1,
        });
        cmds.push(uav_barrier_cmd(RES_BLOOM_B));
    }

    // Pass 15: Composite HDR + bloom + vignette + ACES tonemap.
    cmds.push(barrier_cmd(
        RES_HDR_RT,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    ));
    cmds.push(barrier_cmd(
        RES_BLOOM_B,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    ));
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: RES_FINAL_RT,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 0.0, 0.0, 1.0],
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(RES_FINAL_RT, 0)],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: PSO_COMP,
        bindings: vec![
            tex2d_srv_mips_slot(
                comp_t0,
                SHADER_STAGE_FRAGMENT_BIT,
                RES_HDR_RT,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                0,
                1,
            ),
            tex2d_srv_mips_slot(
                comp_t1,
                SHADER_STAGE_FRAGMENT_BIT,
                RES_BLOOM_B,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                0,
                1,
            ),
        ],
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });

    // Readback HDR scene, bloom mip 0, and final tonemapped RGBA8.
    cmds.push(barrier_cmd(
        RES_HDR_RT,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RES_RB_HDR,
        dst_offset: 0,
        row_pitch: hdr_pitch,
        width: IMG_W,
        height: IMG_H,
        src_tex_id: RES_HDR_RT,
        src_mip: 0,
        src_array_slice: 0,
    });
    cmds.push(barrier_cmd(
        RES_BLOOM_B,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RES_RB_BLOOM0,
        dst_offset: 0,
        row_pitch: hdr_pitch,
        width: IMG_W,
        height: IMG_H,
        src_tex_id: RES_BLOOM_B,
        src_mip: 0,
        src_array_slice: 0,
    });
    cmds.push(barrier_cmd(
        RES_FINAL_RT,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RES_RB_FINAL,
        dst_offset: 0,
        row_pitch: final_pitch,
        width: IMG_W,
        height: IMG_H,
        src_tex_id: RES_FINAL_RT,
        src_mip: 0,
        src_array_slice: 0,
    });

    let result = exec
        .execute_batch(
            &specs,
            &uploads,
            &[
                (RES_RB_HDR, hdr_bytes as usize),
                (RES_RB_BLOOM0, hdr_bytes as usize),
                (RES_RB_FINAL, final_bytes as usize),
            ],
            &gfx_psos,
            &compute_psos,
            &cmds,
            None,
        )
        .expect("execute_batch test2");
    assert_eq!(result.draw_calls, 2, "expected 2 graphics passes");
    assert_eq!(result.compute_dispatches, 13, "expected 13 compute passes");

    // Exact CPU reference oracle (matching R16G16B16A16_FLOAT quantization at each pass).
    let mut cpu_hdr = vec![q_f16_rgba(bg_hdr); (IMG_W * IMG_H) as usize];
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let idx = (y * IMG_W + x) as usize;
            if x >= gold_rect.0 && x < gold_rect.2 && y >= gold_rect.1 && y < gold_rect.3 {
                cpu_hdr[idx] = q_f16_rgba([gold_hdr[0], gold_hdr[1], gold_hdr[2], 1.0]);
            } else if x >= cyan_rect.0 && x < cyan_rect.2 && y >= cyan_rect.1 && y < cyan_rect.3 {
                cpu_hdr[idx] = q_f16_rgba([cyan_hdr[0], cyan_hdr[1], cyan_hdr[2], 1.0]);
            } else if x >= dim_rect.0 && x < dim_rect.2 && y >= dim_rect.1 && y < dim_rect.3 {
                cpu_hdr[idx] = q_f16_rgba([dim_hdr[0], dim_hdr[1], dim_hdr[2], 1.0]);
            }
        }
    }

    let mut bloom_a: Vec<Vec<[f32; 4]>> = (0..BLOOM_MIPS)
        .map(|m| {
            let d = (IMG_W >> m) as usize;
            vec![[0.0; 4]; d * d]
        })
        .collect();
    let mut bloom_b = bloom_a.clone();

    // Bright pass -> bloom_a[0]
    for i in 0..(IMG_W * IMG_H) as usize {
        let p = cpu_hdr[i];
        let lum = p[0] * 0.2126 + p[1] * 0.7152 + p[2] * 0.0722;
        let contrib = (lum - 1.0).max(0.0) / lum.max(0.0001);
        bloom_a[0][i] = q_f16_rgba([p[0] * contrib, p[1] * contrib, p[2] * contrib, 1.0]);
    }
    // 3-level downsample
    for dst_m in 1..BLOOM_MIPS as usize {
        let dw = (IMG_W >> dst_m) as usize;
        let sw = (IMG_W >> (dst_m - 1)) as usize;
        for y in 0..dw {
            for x in 0..dw {
                let mut acc = [0.0f32; 4];
                for oy in 0..2 {
                    for ox in 0..2 {
                        let s = bloom_a[dst_m - 1][(y * 2 + oy) * sw + (x * 2 + ox)];
                        for c in 0..4 {
                            acc[c] += s[c] * 0.25;
                        }
                    }
                }
                bloom_a[dst_m][y * dw + x] = q_f16_rgba(acc);
            }
        }
    }
    // Separable H+V Gaussian blur on mips 3, 2, 1
    let g_weights = [0.0625f32, 0.25, 0.375, 0.25, 0.0625];
    for m in [3usize, 2, 1] {
        let d = (IMG_W >> m) as i32;
        // H: bloom_a[m] -> bloom_b[m]
        for y in 0..d {
            for x in 0..d {
                let mut acc = [0.0f32; 4];
                for (k, &w) in g_weights.iter().enumerate() {
                    let sx = (x + k as i32 - 2).clamp(0, d - 1) as usize;
                    let s = bloom_a[m][y as usize * d as usize + sx];
                    for c in 0..4 {
                        acc[c] += s[c] * w;
                    }
                }
                bloom_b[m][y as usize * d as usize + x as usize] = q_f16_rgba(acc);
            }
        }
        // V: bloom_b[m] -> bloom_a[m]
        for y in 0..d {
            for x in 0..d {
                let mut acc = [0.0f32; 4];
                for (k, &w) in g_weights.iter().enumerate() {
                    let sy = (y + k as i32 - 2).clamp(0, d - 1) as usize;
                    let s = bloom_b[m][sy * d as usize + x as usize];
                    for c in 0..4 {
                        acc[c] += s[c] * w;
                    }
                }
                bloom_a[m][y as usize * d as usize + x as usize] = q_f16_rgba(acc);
            }
        }
    }
    // Progressive tent upsample: 3->2 (from bloom_a[3]), 2->1 (from bloom_b[2]), 1->0 (from bloom_b[1])
    for (use_a, low_m, dst_m) in [(true, 3usize, 2usize), (false, 2, 1), (false, 1, 0)] {
        let dw = (IMG_W >> dst_m) as usize;
        let sw = (IMG_W >> low_m) as i32;
        let low_slice = if use_a {
            bloom_a[low_m].clone()
        } else {
            bloom_b[low_m].clone()
        };
        for y in 0..dw {
            for x in 0..dw {
                let cx = (x / 2) as i32;
                let cy = (y / 2) as i32;
                let sample = |ox: i32, oy: i32| -> [f32; 4] {
                    let sx = (cx + ox).clamp(0, sw - 1) as usize;
                    let sy = (cy + oy).clamp(0, sw - 1) as usize;
                    low_slice[sy * sw as usize + sx]
                };
                let mut tent = [0.0f32; 4];
                let taps = [
                    (-1, -1, 0.0625f32),
                    (1, -1, 0.0625),
                    (-1, 1, 0.0625),
                    (1, 1, 0.0625),
                    (-1, 0, 0.125),
                    (1, 0, 0.125),
                    (0, -1, 0.125),
                    (0, 1, 0.125),
                    (0, 0, 0.25),
                ];
                for (ox, oy, w) in taps {
                    let s = sample(ox, oy);
                    for c in 0..4 {
                        tent[c] += s[c] * w;
                    }
                }
                let hi = bloom_a[dst_m][y * dw + x];
                let out = [
                    hi[0] + tent[0] * 0.65,
                    hi[1] + tent[1] * 0.65,
                    hi[2] + tent[2] * 0.65,
                    hi[3] + tent[3] * 0.65,
                ];
                bloom_b[dst_m][y * dw + x] = q_f16_rgba(out);
            }
        }
    }

    // Verify HDR peak > 4.0, halo falloff, zero bloom on dim panel, and 4096/4096 pixels!
    let hdr_rb = find_rb(&result.readback_buffers, RES_RB_HDR);
    let bloom0_rb = find_rb(&result.readback_buffers, RES_RB_BLOOM0);
    let final_rb = find_rb(&result.readback_buffers, RES_RB_FINAL);

    let gold_center_hdr = read_rgba16f_tex(hdr_rb, hdr_pitch, 18, 32);
    let cyan_center_hdr = read_rgba16f_tex(hdr_rb, hdr_pitch, 46, 20);
    assert!(
        gold_center_hdr[0] >= 7.9 && cyan_center_hdr[2] >= 8.9,
        "expected HDR peaks > 4.0 (gold.r~8.0, cyan.b~9.0), got gold={gold_center_hdr:?} cyan={cyan_center_hdr:?}"
    );

    // Monotonic halo falloff moving right from gold emitter center (x=18, 22, 26, 30 at y=32).
    let b_c0 = read_rgba16f_tex(bloom0_rb, hdr_pitch, 18, 32)[0];
    let b_c1 = read_rgba16f_tex(bloom0_rb, hdr_pitch, 22, 32)[0];
    let b_c2 = read_rgba16f_tex(bloom0_rb, hdr_pitch, 26, 32)[0];
    let b_c3 = read_rgba16f_tex(bloom0_rb, hdr_pitch, 32, 32)[0];
    assert!(
        b_c0 > b_c1 && b_c1 > b_c2 && b_c2 > b_c3 && b_c1 > 0.25,
        "expected monotonic bloom halo falloff from gold emitter: {b_c0:.3} > {b_c1:.3} > {b_c2:.3} > {b_c3:.3}"
    );

    // Dim panel center (32, 50) should have near-zero bloom (far from bright emitters, below threshold).
    let b_dim = read_rgba16f_tex(bloom0_rb, hdr_pitch, 32, 50);
    let b_dim_lum = b_dim[0] * 0.2126 + b_dim[1] * 0.7152 + b_dim[2] * 0.0722;
    assert!(
        b_dim_lum < 0.05,
        "dim panel should not emit bloom, got lum={b_dim_lum:.4} ({b_dim:?})"
    );

    let mut max_bloom_err = 0.0f32;
    let mut max_lsb_err = 0u8;
    let mut exact_px = 0usize;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let idx = (y * IMG_W + x) as usize;
            let got_b = read_rgba16f_tex(bloom0_rb, hdr_pitch, x, y);
            let exp_b = bloom_b[0][idx];
            for c in 0..3 {
                max_bloom_err = max_bloom_err.max((got_b[c] - exp_b[c]).abs());
            }

            let hdr = cpu_hdr[idx];
            let cx = (x as f32 + 0.5) / 64.0 - 0.5;
            let cy = (y as f32 + 0.5) / 64.0 - 0.5;
            let r = (cx * cx + cy * cy).sqrt() * std::f32::consts::SQRT_2;
            let vig = (1.0 - 0.45 * r * r).clamp(0.0, 1.0);
            let mut exp_rgba = [0u8, 0, 0, 255];
            for c in 0..3 {
                let comb = (hdr[c] + exp_b[c] * 0.35) * vig;
                let mapped = ((comb * (2.51 * comb + 0.03)) / (comb * (2.43 * comb + 0.59) + 0.14))
                    .clamp(0.0, 1.0);
                let srgb = mapped.max(0.0).powf(1.0 / 2.2);
                exp_rgba[c] = quantize_unorm8(srgb);
            }
            let got_rgba = read_rgba8(final_rb, final_pitch, x, y);
            let diff = (0..4)
                .map(|c| got_rgba[c].abs_diff(exp_rgba[c]))
                .max()
                .unwrap_or(0);
            max_lsb_err = max_lsb_err.max(diff);
            if diff == 0 {
                exact_px += 1;
            }
        }
    }

    assert!(
        max_bloom_err <= 0.05,
        "bloom mip 0 max error too high: {max_bloom_err:.5}"
    );
    assert!(
        max_lsb_err <= 2,
        "final tonemapped max_lsb_err={max_lsb_err} exceeds 2"
    );

    eprintln!(
        "[entry825 PASS] hdr_bloom_pyramid_aces on `{}`: hdr_peaks=({:.1}, {:.1}) \
         halo=({b_c0:.2}->{b_c1:.2}->{b_c2:.2}->{b_c3:.2}) dim_bloom={b_dim_lum:.4} \
         max_bloom_err={max_bloom_err:.5} pixels=4096/4096 exact={exact_px} max_lsb_err={max_lsb_err}",
        caps.device_name,
        gold_center_hdr[0],
        cyan_center_hdr[2],
    );

    cleanup_and_check_leaks(&mut exec, &all_res_ids, "hdr_bloom_pyramid_aces");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: 24 Instanced Objects + 4-Slice Texture2DArray + Independent Blend MRT
// ============================================================================

const NUM_INSTANCES: usize = 24;
const ATLAS_SIZE: u32 = 16;
const ATLAS_SLICES: u32 = 4;

const INSTANCED_MRT_VS: &str = r#"
struct InstanceData {
    float4 rect_ndc;     // x0, y0, x1, y1
    float4 tint_alpha;   // r, g, b, alpha
    float4 emissive_mat; // er, eg, eb, slice_id
};
StructuredBuffer<InstanceData> gInstances : register(t0);

struct VsIn {
    float2 pos : POSITION;
    float2 uv  : TEXCOORD0;
};
struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
    float4 tint_alpha : TEXCOORD1;
    float4 emissive_mat : TEXCOORD2;
};

VsOut main(VsIn input, uint iid : SV_InstanceID) {
    InstanceData inst = gInstances[iid];
    float x = lerp(inst.rect_ndc.x, inst.rect_ndc.z, input.pos.x);
    float y = lerp(inst.rect_ndc.y, inst.rect_ndc.w, input.pos.y);
    VsOut o;
    o.pos = float4(x, y, 0.5, 1.0);
    o.uv = input.uv;
    o.tint_alpha = inst.tint_alpha;
    o.emissive_mat = inst.emissive_mat;
    return o;
}
"#;

const INSTANCED_MRT_PS: &str = r#"
Texture2DArray<float4> gMatAtlas : register(t0);
SamplerState gPointClamp : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
    float4 tint_alpha : TEXCOORD1;
    float4 emissive_mat : TEXCOORD2;
};
struct PsOut {
    float4 lit      : SV_Target0;
    float4 emissive : SV_Target1;
};

PsOut main(PsIn input) {
    float4 tex = gMatAtlas.SampleLevel(gPointClamp, float3(input.uv, input.emissive_mat.w), 0.0);
    PsOut o;
    o.lit = float4(tex.rgb * input.tint_alpha.rgb, input.tint_alpha.a * tex.a);
    o.emissive = float4(input.emissive_mat.rgb * (0.5 + 0.5 * tex.rgb), 1.0);
    return o;
}
"#;

#[derive(Clone, Copy)]
struct InstanceSpec {
    px_rect: [u32; 4], // x0, y0, x1, y1
    tint_alpha: [f32; 4],
    emissive: [f32; 3],
    slice_id: u32,
}

fn generate_material_atlas(
) -> [[[u8; 4]; (ATLAS_SIZE * ATLAS_SIZE) as usize]; ATLAS_SLICES as usize] {
    let mut slices = [[[0u8; 4]; (ATLAS_SIZE * ATLAS_SIZE) as usize]; ATLAS_SLICES as usize];
    for (s, slice) in slices.iter_mut().enumerate() {
        for y in 0..ATLAS_SIZE {
            for x in 0..ATLAS_SIZE {
                let idx = (y * ATLAS_SIZE + x) as usize;
                let px = match s {
                    // Slice 0: Warm red-orange checkerboard
                    0 => {
                        let chk = ((x / 4) + (y / 4)) % 2 == 0;
                        if chk {
                            [235, 95, 55, 220]
                        } else {
                            [185, 65, 40, 220]
                        }
                    }
                    // Slice 1: Cool teal horizontal stripes
                    1 => {
                        let stripe = (y / 4) % 2 == 0;
                        if stripe {
                            [50, 215, 195, 200]
                        } else {
                            [35, 155, 165, 200]
                        }
                    }
                    // Slice 2: Gold vertical stripes
                    2 => {
                        let stripe = (x / 4) % 2 == 0;
                        if stripe {
                            [240, 200, 55, 210]
                        } else {
                            [190, 145, 35, 210]
                        }
                    }
                    // Slice 3: Violet-magenta core/border
                    _ => {
                        let inner = (4..12).contains(&x) && (4..12).contains(&y);
                        if inner {
                            [225, 75, 235, 190]
                        } else {
                            [145, 55, 195, 190]
                        }
                    }
                };
                slice[idx] = px;
            }
        }
    }
    slices
}

#[test]
fn entry825_instanced_24_objects_material_array_and_independent_mrt_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("instanced_24_mat_array_mrt") else {
        return;
    };
    assert!(
        caps.independent_blend,
        "adapter `{}` must support independentBlend for dual-MRT independent blend states",
        caps.device_name
    );

    // Build 24 instances:
    // - 0..20: 5x4 grid of 8x8 tiles (gaps between tiles show cleared backdrop)
    // - 20..24: 4 overlapping 4x4 accent tiles centered over instances 0, 6, 12, 18
    //           testing multi-layer alpha blending (MRT0) + additive accumulation (MRT1)!
    let mut instances = Vec::with_capacity(NUM_INSTANCES);
    for row in 0..4u32 {
        for col in 0..5u32 {
            let i = (row * 5 + col) as usize;
            let x0 = 2 + col * 12;
            let y0 = 4 + row * 15;
            let x1 = x0 + 8;
            let y1 = y0 + 8;
            let slice_id = (i % 4) as u32;
            let tint_alpha = [
                0.70 + 0.06 * (col as f32),
                0.72 + 0.07 * (row as f32),
                0.68 + 0.05 * ((i % 4) as f32),
                0.75,
            ];
            let emissive = match slice_id {
                0 => [0.42, 0.14, 0.08],
                1 => [0.08, 0.38, 0.34],
                2 => [0.40, 0.32, 0.06],
                _ => [0.34, 0.10, 0.42],
            };
            instances.push(InstanceSpec {
                px_rect: [x0, y0, x1, y1],
                tint_alpha,
                emissive,
                slice_id,
            });
        }
    }
    let overlap_targets = [0usize, 6, 12, 18];
    for (k, &base_idx) in overlap_targets.iter().enumerate() {
        let base = instances[base_idx].px_rect;
        let slice_id = ((k + 2) % 4) as u32;
        instances.push(InstanceSpec {
            px_rect: [base[0] + 2, base[1] + 2, base[0] + 6, base[1] + 6],
            tint_alpha: [0.95, 0.90, 0.85, 0.65],
            emissive: [0.30, 0.28, 0.26],
            slice_id,
        });
    }
    assert_eq!(instances.len(), NUM_INSTANCES);

    // Pack instance structured buffer (48 bytes per instance).
    let mut inst_buf_bytes = Vec::with_capacity(NUM_INSTANCES * 48);
    for inst in &instances {
        let nx0 = (inst.px_rect[0] as f32 / IMG_W as f32) * 2.0 - 1.0;
        let nx1 = (inst.px_rect[2] as f32 / IMG_W as f32) * 2.0 - 1.0;
        let ny0 = 1.0 - (inst.px_rect[1] as f32 / IMG_H as f32) * 2.0;
        let ny1 = 1.0 - (inst.px_rect[3] as f32 / IMG_H as f32) * 2.0;
        for v in [
            nx0,
            ny0,
            nx1,
            ny1,
            inst.tint_alpha[0],
            inst.tint_alpha[1],
            inst.tint_alpha[2],
            inst.tint_alpha[3],
            inst.emissive[0],
            inst.emissive[1],
            inst.emissive[2],
            inst.slice_id as f32,
        ] {
            inst_buf_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }

    // Unit quad vertex buffer (pos.xy in [0,1], uv.xy in [0,1]) + 6 u32 indices.
    let mut quad_vb_bytes = Vec::with_capacity(4 * 16);
    for &(px, py, u, v) in &[
        (0.0f32, 0.0f32, 0.0f32, 0.0f32),
        (1.0, 0.0, 1.0, 0.0),
        (1.0, 1.0, 1.0, 1.0),
        (0.0, 1.0, 0.0, 1.0),
    ] {
        for f in [px, py, u, v] {
            quad_vb_bytes.extend_from_slice(&f.to_le_bytes());
        }
    }
    let mut quad_ib_bytes = Vec::with_capacity(24);
    for idx in [0u32, 1, 2, 0, 2, 3] {
        quad_ib_bytes.extend_from_slice(&idx.to_le_bytes());
    }

    // Generate 4-slice material atlas and pack padded upload buffer.
    let atlas_cpu = generate_material_atlas();
    let atlas_pitch = aligned_pitch(ATLAS_SIZE * 4);
    let atlas_slice_bytes = (atlas_pitch * ATLAS_SIZE) as usize;
    let mut atlas_upload_bytes = vec![0u8; atlas_slice_bytes * ATLAS_SLICES as usize];
    for (s, slice) in atlas_cpu.iter().enumerate() {
        for y in 0..ATLAS_SIZE as usize {
            for x in 0..ATLAS_SIZE as usize {
                let off = s * atlas_slice_bytes + y * atlas_pitch as usize + x * 4;
                atlas_upload_bytes[off..off + 4]
                    .copy_from_slice(&slice[y * ATLAS_SIZE as usize + x]);
            }
        }
    }

    // Compile shaders.
    let (vs_spv, vs_binds) = compile_hlsl_stage(
        "e825_inst_mrt_vs",
        INSTANCED_MRT_VS,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_binds) = compile_hlsl_stage(
        "e825_inst_mrt_ps",
        INSTANCED_MRT_PS,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const PSO_INST_MRT: u64 = 825_301;
    let merged_binds = merge_bindings(&[&vs_binds, &ps_binds]);
    let mut pso = make_gfx_pso(
        PSO_INST_MRT,
        vs_spv,
        Some(ps_spv),
        merged_binds,
        vec![
            ("POSITION".to_string(), 0, 0),
            ("TEXCOORD".to_string(), 0, 1),
        ],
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
        ],
        [
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
            0,
            0,
            0,
            0,
            0,
        ],
        2,
        0,
        false,
        false,
        D3D12_COMPARISON_FUNC_ALWAYS,
    );
    // Independent blend states:
    // RT0: standard alpha blending (SRC_ALPHA, INV_SRC_ALPHA)
    pso.blend_enable[0] = true;
    pso.src_blend[0] = D3D12_BLEND_SRC_ALPHA;
    pso.dst_blend[0] = D3D12_BLEND_INV_SRC_ALPHA;
    pso.blend_op[0] = D3D12_BLEND_OP_ADD;
    pso.src_blend_alpha[0] = D3D12_BLEND_ONE;
    pso.dst_blend_alpha[0] = D3D12_BLEND_ZERO;
    pso.blend_op_alpha[0] = D3D12_BLEND_OP_ADD;
    // RT1: additive emissive mask (ONE, ONE)
    pso.blend_enable[1] = true;
    pso.src_blend[1] = D3D12_BLEND_ONE;
    pso.dst_blend[1] = D3D12_BLEND_ONE;
    pso.blend_op[1] = D3D12_BLEND_OP_ADD;
    pso.src_blend_alpha[1] = D3D12_BLEND_ONE;
    pso.dst_blend_alpha[1] = D3D12_BLEND_ONE;
    pso.blend_op_alpha[1] = D3D12_BLEND_OP_ADD;
    let gfx_psos = vec![pso];

    // Resources.
    const RES_VB: u64 = 825_310;
    const RES_IB: u64 = 825_311;
    const RES_INST_BUF: u64 = 825_312;
    const RES_ATLAS_UPLOAD: u64 = 825_313;
    const RES_ATLAS_TEX: u64 = 825_314;
    const RES_MRT0: u64 = 825_315;
    const RES_MRT1: u64 = 825_316;
    const RES_RB_MRT0: u64 = 825_317;
    const RES_RB_MRT1: u64 = 825_318;

    let rt_pitch = aligned_pitch(IMG_W * 4);
    let rt_bytes = u64::from(rt_pitch * IMG_H);

    let specs = vec![
        make_buffer_spec(RES_VB, quad_vb_bytes.len() as u64, true, false),
        make_buffer_spec(RES_IB, quad_ib_bytes.len() as u64, true, false),
        make_buffer_spec(RES_INST_BUF, inst_buf_bytes.len() as u64, true, false),
        make_buffer_spec(
            RES_ATLAS_UPLOAD,
            atlas_upload_bytes.len() as u64,
            true,
            false,
        ),
        make_tex2d_array_spec(
            RES_ATLAS_TEX,
            ATLAS_SIZE,
            ATLAS_SIZE,
            ATLAS_SLICES,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            RES_MRT0,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            RES_MRT1,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RES_RB_MRT0, rt_bytes, false, true),
        make_buffer_spec(RES_RB_MRT1, rt_bytes, false, true),
    ];
    let all_res_ids: Vec<u64> = specs.iter().map(|s| s.id).collect();

    let vs_inst_bind = find_binding(&vs_binds, &[2], 0);
    let ps_atlas_bind = find_binding(&ps_binds, &[1], 0);
    let ps_samp_bind = find_binding(&ps_binds, &[3], 0);

    let mrt0_clear = [0.10f32, 0.12, 0.16, 1.0];
    let mrt1_clear = [0.0f32, 0.0, 0.0, 0.0];

    let mut cmds = Vec::new();
    for s in 0..ATLAS_SLICES {
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: RES_ATLAS_TEX,
            dst_mip: 0,
            dst_array_slice: s,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: RES_ATLAS_UPLOAD,
            src_offset: u64::from(s) * atlas_slice_bytes as u64,
            row_pitch: atlas_pitch,
            width: ATLAS_SIZE,
            height: ATLAS_SIZE,
            depth: 1,
        });
    }
    cmds.push(barrier_cmd(
        RES_ATLAS_TEX,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    ));
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: RES_MRT0,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: mrt0_clear,
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: RES_MRT1,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: mrt1_clear,
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![
            D3d12ExecRenderTarget::mip(RES_MRT0, 0),
            D3d12ExecRenderTarget::mip(RES_MRT1, 0),
        ],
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
    cmds.push(D3d12ExecCommand::SetVertexBuffers {
        start_slot: 0,
        views: vec![(RES_VB, 0, 16)],
    });
    cmds.push(D3d12ExecCommand::SetIndexBuffer(Some((
        RES_IB,
        0,
        DXGI_FORMAT_R32_UINT,
    ))));
    cmds.push(D3d12ExecCommand::DrawIndexedInstanced {
        pso_id: PSO_INST_MRT,
        bindings: vec![
            storage_buf_slot(
                vs_inst_bind,
                SHADER_STAGE_VERTEX_BIT,
                RES_INST_BUF,
                0,
                inst_buf_bytes.len() as u64,
            ),
            tex2d_array_srv_slot(
                ps_atlas_bind,
                SHADER_STAGE_FRAGMENT_BIT,
                RES_ATLAS_TEX,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                ATLAS_SLICES,
            ),
            sampler_slot(
                ps_samp_bind,
                SHADER_STAGE_FRAGMENT_BIT,
                D3D12_FILTER_MIN_MAG_MIP_POINT,
                D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            ),
        ],
        index_count: 6,
        instance_count: NUM_INSTANCES as u32,
        first_index: 0,
        vertex_offset: 0,
        first_instance: 0,
    });
    cmds.push(barrier_cmd(
        RES_MRT0,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(barrier_cmd(
        RES_MRT1,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RES_RB_MRT0,
        dst_offset: 0,
        row_pitch: rt_pitch,
        width: IMG_W,
        height: IMG_H,
        src_tex_id: RES_MRT0,
        src_mip: 0,
        src_array_slice: 0,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RES_RB_MRT1,
        dst_offset: 0,
        row_pitch: rt_pitch,
        width: IMG_W,
        height: IMG_H,
        src_tex_id: RES_MRT1,
        src_mip: 0,
        src_array_slice: 0,
    });

    let uploads: Vec<(u64, &[u8])> = vec![
        (RES_VB, &quad_vb_bytes),
        (RES_IB, &quad_ib_bytes),
        (RES_INST_BUF, &inst_buf_bytes),
        (RES_ATLAS_UPLOAD, &atlas_upload_bytes),
    ];
    let result = exec
        .execute_batch(
            &specs,
            &uploads,
            &[
                (RES_RB_MRT0, rt_bytes as usize),
                (RES_RB_MRT1, rt_bytes as usize),
            ],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch test3");
    assert_eq!(result.draw_calls, 1, "expected 1 DrawIndexedInstanced call");

    // Exact CPU reference oracle for both MRT0 (alpha-blended) and MRT1 (additive).
    let mut cpu_mrt0 = vec![mrt0_clear; (IMG_W * IMG_H) as usize];
    let mut cpu_mrt1 = vec![mrt1_clear; (IMG_W * IMG_H) as usize];

    for inst in &instances {
        let [x0, y0, x1, y1] = inst.px_rect;
        let w = (x1 - x0) as f32;
        let h = (y1 - y0) as f32;
        for y in y0..y1 {
            for x in x0..x1 {
                let u = ((x as f32 + 0.5) - x0 as f32) / w;
                let v = ((y as f32 + 0.5) - y0 as f32) / h;
                let tx = ((u * ATLAS_SIZE as f32).floor() as usize).min((ATLAS_SIZE - 1) as usize);
                let ty = ((v * ATLAS_SIZE as f32).floor() as usize).min((ATLAS_SIZE - 1) as usize);
                let raw = atlas_cpu[inst.slice_id as usize][ty * ATLAS_SIZE as usize + tx];
                let tex = [
                    raw[0] as f32 / 255.0,
                    raw[1] as f32 / 255.0,
                    raw[2] as f32 / 255.0,
                    raw[3] as f32 / 255.0,
                ];
                let src0 = [
                    tex[0] * inst.tint_alpha[0],
                    tex[1] * inst.tint_alpha[1],
                    tex[2] * inst.tint_alpha[2],
                    tex[3] * inst.tint_alpha[3],
                ];
                let src1 = [
                    inst.emissive[0] * (0.5 + 0.5 * tex[0]),
                    inst.emissive[1] * (0.5 + 0.5 * tex[1]),
                    inst.emissive[2] * (0.5 + 0.5 * tex[2]),
                    1.0f32,
                ];
                let idx = (y * IMG_W + x) as usize;
                let dst0 = cpu_mrt0[idx];
                let a = src0[3].clamp(0.0, 1.0);
                // Quantize intermediate RT value to UNORM8 so multi-layer blends match hardware.
                let blended0 = [
                    quantize_unorm8(src0[0] * a + dst0[0] * (1.0 - a)) as f32 / 255.0,
                    quantize_unorm8(src0[1] * a + dst0[1] * (1.0 - a)) as f32 / 255.0,
                    quantize_unorm8(src0[2] * a + dst0[2] * (1.0 - a)) as f32 / 255.0,
                    quantize_unorm8(a) as f32 / 255.0,
                ];
                cpu_mrt0[idx] = blended0;

                let dst1 = cpu_mrt1[idx];
                let blended1 = [
                    quantize_unorm8((src1[0] + dst1[0]).clamp(0.0, 1.0)) as f32 / 255.0,
                    quantize_unorm8((src1[1] + dst1[1]).clamp(0.0, 1.0)) as f32 / 255.0,
                    quantize_unorm8((src1[2] + dst1[2]).clamp(0.0, 1.0)) as f32 / 255.0,
                    quantize_unorm8((src1[3] + dst1[3]).clamp(0.0, 1.0)) as f32 / 255.0,
                ];
                cpu_mrt1[idx] = blended1;
            }
        }
    }

    let rb0 = find_rb(&result.readback_buffers, RES_RB_MRT0);
    let rb1 = find_rb(&result.readback_buffers, RES_RB_MRT1);

    // Verify every single one of the 24 instances is rendered on both MRT0 and MRT1!
    for (i, inst) in instances.iter().enumerate() {
        let cx = (inst.px_rect[0] + inst.px_rect[2]) / 2;
        let cy = (inst.px_rect[1] + inst.px_rect[3]) / 2;
        let p0 = read_rgba8(rb0, rt_pitch, cx, cy);
        let p1 = read_rgba8(rb1, rt_pitch, cx, cy);
        assert!(
            p0 != [26, 31, 41, 255],
            "instance {i} center ({cx},{cy}) on MRT0 equals clear color {p0:?}"
        );
        assert!(
            u32::from(p1[0]) + u32::from(p1[1]) + u32::from(p1[2]) > 20,
            "instance {i} center ({cx},{cy}) on MRT1 has no emissive output {p1:?}"
        );
    }

    // Verify all 4 overlapping instances show strictly higher additive sum on MRT1 than their
    // non-overlapped border pixels!
    for &base_idx in &overlap_targets {
        let r = instances[base_idx].px_rect;
        let border_e = read_rgba8(rb1, rt_pitch, r[0], r[1]);
        let center_e = read_rgba8(rb1, rt_pitch, (r[0] + r[2]) / 2, (r[1] + r[3]) / 2);
        let border_sum = u32::from(border_e[0]) + u32::from(border_e[1]) + u32::from(border_e[2]);
        let center_sum = u32::from(center_e[0]) + u32::from(center_e[1]) + u32::from(center_e[2]);
        assert!(
            center_sum > border_sum + 80,
            "overlap on tile {base_idx} should additively accumulate on MRT1: center={center_sum} vs border={border_sum}"
        );
    }

    // Full 4096/4096 pixel comparison on both MRT0 and MRT1.
    let mut max_err0 = 0u8;
    let mut max_err1 = 0u8;
    let mut exact0 = 0usize;
    let mut exact1 = 0usize;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let idx = (y * IMG_W + x) as usize;
            let got0 = read_rgba8(rb0, rt_pitch, x, y);
            let exp0 = [
                quantize_unorm8(cpu_mrt0[idx][0]),
                quantize_unorm8(cpu_mrt0[idx][1]),
                quantize_unorm8(cpu_mrt0[idx][2]),
                quantize_unorm8(cpu_mrt0[idx][3]),
            ];
            let d0 = (0..4).map(|c| got0[c].abs_diff(exp0[c])).max().unwrap_or(0);
            max_err0 = max_err0.max(d0);
            if d0 == 0 {
                exact0 += 1;
            }

            let got1 = read_rgba8(rb1, rt_pitch, x, y);
            let exp1 = [
                quantize_unorm8(cpu_mrt1[idx][0]),
                quantize_unorm8(cpu_mrt1[idx][1]),
                quantize_unorm8(cpu_mrt1[idx][2]),
                quantize_unorm8(cpu_mrt1[idx][3]),
            ];
            let d1 = (0..4).map(|c| got1[c].abs_diff(exp1[c])).max().unwrap_or(0);
            max_err1 = max_err1.max(d1);
            if d1 == 0 {
                exact1 += 1;
            }
        }
    }

    assert!(
        max_err0 <= 2,
        "MRT0 alpha-blended max_lsb_err={max_err0} exceeds 2"
    );
    assert!(
        max_err1 <= 2,
        "MRT1 additive max_lsb_err={max_err1} exceeds 2"
    );

    eprintln!(
        "[entry825 PASS] instanced_24_mat_array_mrt on `{}`: instances=24/24 slices=4 \
         mrt0=(4096/4096, exact={exact0}, max_lsb_err={max_err0}) \
         mrt1=(4096/4096, exact={exact1}, max_lsb_err={max_err1})",
        caps.device_name,
    );

    cleanup_and_check_leaks(&mut exec, &all_res_ids, "instanced_24_mat_array_mrt");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
