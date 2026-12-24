//! Entry #815: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//!
//! 1. **Volumetric Cloud Raymarch (3D LUT/Noise Texture) + Temporal Reprojection + ACES Tonemap
//!    (`entry815_volumetric_cloud_raymarch_3d_lut_and_temporal_reproj_dual_adapter`):**
//!    - Uploads a `16x16x16` procedural 3D density/detail noise volume (`Texture3D<float4>`,
//!      `R8G8B8A8_UNORM`) via `CopyBufferToTexture`.
//!    - Compute Pass 1 (`cs_5_0`) raymarches shadowed volumetric clouds across a horizontal slab
//!      with Beer-Lambert sun transmittance, Beer-Powder silver lining, and dual-lobe
//!      Henyey-Greenstein phase scattering into an offscreen `64x64` `RGBA16F` HDR render buffer.
//!    - Compute Pass 2 (`cs_5_0`) applies temporal reprojection against a pre-uploaded history
//!      buffer (containing an intentional stale ghosting spike) with 3x3 neighborhood variance
//!      clamping (`m1 +/- 1.25 * sigma`), then applies ACES filmic tonemapping + sRGB gamma into
//!      `64x64` `R8G8B8A8_UNORM`.
//!    - Verifies forward-scattering HG peak near the sun, cloud transmittance attenuation, strict
//!      variance-clamping of the stale history ghosting outlier, `4096/4096` final pixels against
//!      the CPU reference oracle, and zero-leak teardown on both adapters.
//!
//! 2. **Clustered Forward+ Light Assignment + GPU-Driven Count-Buffered `DrawIndexedIndirect` +
//!    4-Tap PCF Shadow Map (`entry815_clustered_forward_plus_indirect_count_and_pcf_shadow_dual_adapter`):**
//!    - Compute Pass 1 (`cs_5_0`) assigns 64 point lights into a `4x4x4` 3D frustum cluster grid
//!      using `InterlockedAdd` on a global light-index counter (`RWStructuredBuffer<uint>` light
//!      index list + per-cluster `(offset, count)` grid).
//!    - Compute Pass 2 (`cs_5_0`) performs frustum + backface + distance culling on 12 instanced
//!      geometry candidates (6 valid, 6 culled) and appends surviving `DrawIndexedArguments` into
//!      an indirect argument buffer plus an atomic draw-count buffer.
//!    - Graphics Pass 3 (`vs_5_0` depth-only) renders the shadow-casting occluder into a `64x64`
//!      `D32_FLOAT` shadow map.
//!    - Graphics Pass 4 (`vs_5_0` + `ps_5_0`) executes GPU-driven `DrawIndexedIndirect` with
//!      `count_buf_id` clamping, sampling per-cluster point light lists and 4-tap PCF shadow
//!      filtering into `64x64` `R8G8B8A8_UNORM`.
//!    - Verifies exact culled draw count (`6/12`), exact per-cluster light assignments against the
//!      CPU oracle, shadowed vs sunlit floor contrast + PCF penumbra edge, distinct quadrant point
//!      light colors, `4096/4096` pixels against the CPU reference, and zero-leak teardown.
//!
//! 3. **Jump Flood Algorithm (JFA) 2D Signed Distance Field + Soft Contact Shadows + Anti-Aliased
//!    Isoline Contours (`entry815_jump_flood_2d_sdf_soft_shadows_and_contour_dual_adapter`):**
//!    - Compute Pass 1 (`cs_5_0`) seeds two 2D occluder shapes (a circle and a box) into a `64x64`
//!      `RGBA32F` dual-coordinate buffer (`.xy` = nearest inside seed, `.zw` = nearest outside seed).
//!    - Compute Passes 2..7 (`cs_5_0`) run `log2(64) = 6` ping-pong JFA compute passes (step sizes
//!      `32, 16, 8, 4, 2, 1`) with explicit resource/UAV barriers between every pass.
//!    - Compute Pass 8 (`cs_5_0`) resolves the exact signed distance field into `64x64` `R32_FLOAT`.
//!    - Compute Pass 9 (`cs_5_0`) raymarches SDF soft contact shadows toward a 2D light source and
//!      overlays anti-aliased distance isoline contours into `64x64` `R8G8B8A8_UNORM`.
//!    - Verifies GPU JFA SDF against both the CPU JFA oracle (`max_err < 1e-4`) and exact
//!      brute-force Euclidean SDF, soft shadow darkening behind occluders, isoline contour
//!      visibility, `4096/4096` output pixels against the CPU reference, and zero-leak teardown.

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

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE3D: u32 = 8;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_TEXTURE_ADDRESS_MODE_WRAP: u32 = 1;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_LESS_EQUAL: u32 = 4;

const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT: u32 = 0x0000_0200;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

struct AdapterCaps {
    device_name: String,
    vendor_id: u32,
    device_id: u32,
    draw_indirect_count: bool,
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry815")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry815_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry815 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        vendor_id: info.vendor_id,
        device_id: info.device_id,
        draw_indirect_count: vk_dev.supports_draw_indirect_count(),
    };
    eprintln!(
        "[entry815] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} draw_indirect_count={}",
        caps.device_name, caps.vendor_id, caps.device_id, caps.draw_indirect_count,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry815 skip] {label}: executor init failed ({e:?})");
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
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 4, // TEXTURE3D
            width,
            height,
            depth_or_array_size: depth,
            mip_levels: 1,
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
        "[entry815 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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
// Test 1: Volumetric Cloud Raymarch (3D LUT/Noise) + Temporal Reprojection + ACES
// ============================================================================

const IMG_W: u32 = 64;
const IMG_H: u32 = 64;
const VOL_DIM: u32 = 16;

const VOL_CLOUD_RAYMARCH_CS: &str = r#"
Texture3D<float4> gCloudVol : register(t0);
SamplerState gLinearWrap : register(s0);
RWTexture2D<float4> gHdrOut : register(u0);

float hg_phase(float cos_theta, float g) {
    float g2 = g * g;
    float denom = max(0.001, 1.0 + g2 - 2.0 * g * cos_theta);
    return (1.0 - g2) / (12.5663706 * denom * sqrt(denom));
}

float eval_cloud_density(float3 p) {
    float h = saturate((p.y - 1.2) / 1.6);
    float height_env = smoothstep(0.0, 0.25, h) * (1.0 - smoothstep(0.70, 1.0, h));
    float3 uvw = float3(p.x * 0.14 + 0.5, h, p.z * 0.14 + 0.25);
    float4 n = gCloudVol.SampleLevel(gLinearWrap, uvw, 0.0);
    float base_d = n.r * n.b - 0.28 * n.g;
    return max(0.0, base_d) * height_env * 2.4;
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 64 || tid.y >= 64) {
        return;
    }
    float2 uv = (float2(tid.xy) + 0.5) / 64.0;
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    float3 rd = normalize(float3(ndc.x * 1.15, ndc.y * 0.85 + 0.30, 1.0));
    float3 sun_dir = normalize(float3(0.42, 0.58, 0.70));

    float sky_t = saturate(rd.y * 1.25);
    float3 sky = lerp(float3(0.68, 0.78, 0.92), float3(0.14, 0.30, 0.62), sky_t);
    float cos_theta = dot(rd, sun_dir);
    float sun_glow = pow(saturate(cos_theta), 24.0) * 1.6;
    sky += float3(1.0, 0.90, 0.72) * sun_glow;

    float3 accum = float3(0.0, 0.0, 0.0);
    float transmittance = 1.0;

    if (rd.y > 0.06) {
        float t_enter = 1.2 / rd.y;
        float t_exit = min(2.8 / rd.y, t_enter + 7.2);
        float dt = (t_exit - t_enter) / 12.0;
        float phase = 0.72 * hg_phase(cos_theta, 0.62) + 0.28 * hg_phase(cos_theta, -0.22);
        float3 sun_col = float3(2.8, 2.45, 2.05);
        float3 amb_col = float3(0.32, 0.42, 0.58);

        for (int i = 0; i < 12; ++i) {
            float t = t_enter + (float(i) + 0.5) * dt;
            float3 pos = rd * t;
            float sigma = eval_cloud_density(pos);
            if (sigma > 0.001) {
                float tau_sun = 0.0;
                float ds = 0.42;
                for (int s = 0; s < 4; ++s) {
                    float3 sp = pos + sun_dir * ((float(s) + 0.5) * ds);
                    if (sp.y >= 1.2 && sp.y <= 2.8) {
                        tau_sun += eval_cloud_density(sp) * ds;
                    }
                }
                float sun_trans = exp(-tau_sun * 1.45);
                float powder = 1.0 - exp(-sigma * 2.2);
                float h_norm = saturate((pos.y - 1.2) / 1.6);
                float3 scatter = sun_col * (sun_trans * phase * (0.45 + 0.85 * powder))
                               + amb_col * (0.45 + 0.55 * h_norm);
                float step_trans = exp(-sigma * dt);
                accum += transmittance * scatter * (1.0 - step_trans);
                transmittance *= step_trans;
            }
        }
    }

    float3 hdr = accum + transmittance * sky;
    gHdrOut[int2(tid.xy)] = float4(hdr, transmittance);
}
"#;

const VOL_CLOUD_TEMPORAL_ACES_CS: &str = r#"
Texture2D<float4> gCurrHdr : register(t0);
Texture2D<float4> gHistHdr : register(t1);
RWTexture2D<float4> gFinalOut : register(u0);

float3 aces_tonemap(float3 x) {
    float3 a = x * (2.51 * x + 0.03);
    float3 b = x * (2.43 * x + 0.59) + 0.14;
    return saturate(a / b);
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 64 || tid.y >= 64) {
        return;
    }
    int2 p = int2(tid.xy);
    float3 m1 = float3(0.0, 0.0, 0.0);
    float3 m2 = float3(0.0, 0.0, 0.0);
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 q = clamp(p + int2(dx, dy), int2(0, 0), int2(63, 63));
            float3 c = gCurrHdr.Load(int3(q, 0)).rgb;
            m1 += c;
            m2 += c * c;
        }
    }
    m1 /= 9.0;
    m2 /= 9.0;
    float3 sigma = sqrt(max(float3(0.0, 0.0, 0.0), m2 - m1 * m1));
    float3 c_min = m1 - 1.25 * sigma;
    float3 c_max = m1 + 1.25 * sigma;

    float3 curr = gCurrHdr.Load(int3(p, 0)).rgb;
    int2 prev_p = clamp(p + int2(-1, 0), int2(0, 0), int2(63, 63));
    float3 hist = gHistHdr.Load(int3(prev_p, 0)).rgb;
    float3 hist_clamped = clamp(hist, c_min, c_max);
    float3 resolved = lerp(curr, hist_clamped, 0.72);

    float3 mapped = aces_tonemap(resolved);
    float3 srgb = pow(max(mapped, float3(0.0, 0.0, 0.0)), float3(1.0 / 2.2, 1.0 / 2.2, 1.0 / 2.2));
    gFinalOut[p] = float4(srgb, 1.0);
}
"#;

fn build_cloud_volume_3d() -> Vec<[u8; 4]> {
    let mut vol = vec![[0u8; 4]; (VOL_DIM * VOL_DIM * VOL_DIM) as usize];
    for z in 0..VOL_DIM {
        for y in 0..VOL_DIM {
            for x in 0..VOL_DIM {
                let fx = (x as f32 + 0.5) / VOL_DIM as f32;
                let fy = (y as f32 + 0.5) / VOL_DIM as f32;
                let fz = (z as f32 + 0.5) / VOL_DIM as f32;
                let tau = std::f32::consts::TAU;
                // Smooth periodic 3D cloud billow density + detail erosion + coverage.
                let billow = 0.52
                    + 0.24 * (fx * tau).sin() * (fz * tau).cos()
                    + 0.16 * ((fx + fz) * tau).cos() * (fy * tau * 0.5).sin()
                    + 0.12 * (fz * tau * 2.0).sin();
                let detail = 0.50
                    + 0.28 * (fx * tau * 3.0 + 0.4).cos() * (fy * tau * 2.0).sin()
                    + 0.22 * (fz * tau * 3.0 - 0.7).sin();
                let coverage = 0.65 + 0.35 * (fx * tau - 0.6).cos() * (fz * tau + 0.3).cos();
                let powder_lut = 0.40 + 0.60 * fy;
                let idx = ((z * VOL_DIM + y) * VOL_DIM + x) as usize;
                vol[idx] = [
                    quantize_unorm8(billow),
                    quantize_unorm8(detail),
                    quantize_unorm8(coverage),
                    quantize_unorm8(powder_lut),
                ];
            }
        }
    }
    vol
}

fn sample_vol3d_trilinear_wrap(vol: &[[u8; 4]], uvw: [f32; 3]) -> [f32; 4] {
    let n = VOL_DIM as i32;
    let nf = VOL_DIM as f32;
    let cx = uvw[0].rem_euclid(1.0) * nf - 0.5;
    let cy = uvw[1].rem_euclid(1.0) * nf - 0.5;
    let cz = uvw[2].rem_euclid(1.0) * nf - 0.5;

    let x0 = cx.floor() as i32;
    let y0 = cy.floor() as i32;
    let z0 = cz.floor() as i32;
    let fx = cx - x0 as f32;
    let fy = cy - y0 as f32;
    let fz = cz - z0 as f32;

    let fetch = |x: i32, y: i32, z: i32| -> [f32; 4] {
        let wx = x.rem_euclid(n) as usize;
        let wy = y.rem_euclid(n) as usize;
        let wz = z.rem_euclid(n) as usize;
        let p = vol[(wz * VOL_DIM as usize + wy) * VOL_DIM as usize + wx];
        [
            f32::from(p[0]) / 255.0,
            f32::from(p[1]) / 255.0,
            f32::from(p[2]) / 255.0,
            f32::from(p[3]) / 255.0,
        ]
    };

    let lerp4 = |a: [f32; 4], b: [f32; 4], t: f32| -> [f32; 4] {
        [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
            a[3] + (b[3] - a[3]) * t,
        ]
    };

    let c000 = fetch(x0, y0, z0);
    let c100 = fetch(x0 + 1, y0, z0);
    let c010 = fetch(x0, y0 + 1, z0);
    let c110 = fetch(x0 + 1, y0 + 1, z0);
    let c001 = fetch(x0, y0, z0 + 1);
    let c101 = fetch(x0 + 1, y0, z0 + 1);
    let c011 = fetch(x0, y0 + 1, z0 + 1);
    let c111 = fetch(x0 + 1, y0 + 1, z0 + 1);

    let c00 = lerp4(c000, c100, fx);
    let c10 = lerp4(c010, c110, fx);
    let c01 = lerp4(c001, c101, fx);
    let c11 = lerp4(c011, c111, fx);
    let c0 = lerp4(c00, c10, fy);
    let c1 = lerp4(c01, c11, fy);
    lerp4(c0, c1, fz)
}

fn smoothstep_cpu(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn hg_phase_cpu(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = (1.0 + g2 - 2.0 * g * cos_theta).max(0.001);
    (1.0 - g2) / (12.566_371 * denom * denom.sqrt())
}

fn eval_cloud_density_cpu(vol: &[[u8; 4]], p: [f32; 3]) -> f32 {
    let h = ((p[1] - 1.2) / 1.6).clamp(0.0, 1.0);
    let height_env = smoothstep_cpu(0.0, 0.25, h) * (1.0 - smoothstep_cpu(0.70, 1.0, h));
    let uvw = [p[0] * 0.14 + 0.5, h, p[2] * 0.14 + 0.25];
    let n = sample_vol3d_trilinear_wrap(vol, uvw);
    let base_d = n[0] * n[2] - 0.28 * n[1];
    base_d.max(0.0) * height_env * 2.4
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / len, v[1] / len, v[2] / len]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cpu_volumetric_cloud_pass(vol: &[[u8; 4]]) -> Vec<[f32; 4]> {
    let sun_dir = normalize3([0.42, 0.58, 0.70]);
    let mut out = vec![[0.0f32; 4]; (IMG_W * IMG_H) as usize];
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let uv_x = (x as f32 + 0.5) / 64.0;
            let uv_y = (y as f32 + 0.5) / 64.0;
            let ndc_x = uv_x * 2.0 - 1.0;
            let ndc_y = 1.0 - uv_y * 2.0;
            let rd = normalize3([ndc_x * 1.15, ndc_y * 0.85 + 0.30, 1.0]);

            let sky_t = (rd[1] * 1.25).clamp(0.0, 1.0);
            let mut sky = [
                0.68 + (0.14 - 0.68) * sky_t,
                0.78 + (0.30 - 0.78) * sky_t,
                0.92 + (0.62 - 0.92) * sky_t,
            ];
            let cos_theta = dot3(rd, sun_dir);
            let sun_glow = cos_theta.clamp(0.0, 1.0).powf(24.0) * 1.6;
            sky[0] += sun_glow;
            sky[1] += 0.90 * sun_glow;
            sky[2] += 0.72 * sun_glow;

            let mut accum = [0.0f32; 3];
            let mut transmittance = 1.0f32;
            if rd[1] > 0.06 {
                let t_enter = 1.2 / rd[1];
                let t_exit = (2.8 / rd[1]).min(t_enter + 7.2);
                let dt = (t_exit - t_enter) / 12.0;
                let phase =
                    0.72 * hg_phase_cpu(cos_theta, 0.62) + 0.28 * hg_phase_cpu(cos_theta, -0.22);
                let sun_col = [2.8f32, 2.45, 2.05];
                let amb_col = [0.32f32, 0.42, 0.58];

                for i in 0..12 {
                    let t = t_enter + (i as f32 + 0.5) * dt;
                    let pos = [rd[0] * t, rd[1] * t, rd[2] * t];
                    let sigma = eval_cloud_density_cpu(vol, pos);
                    if sigma > 0.001 {
                        let mut tau_sun = 0.0f32;
                        let ds = 0.42f32;
                        for s in 0..4 {
                            let step = (s as f32 + 0.5) * ds;
                            let sp = [
                                pos[0] + sun_dir[0] * step,
                                pos[1] + sun_dir[1] * step,
                                pos[2] + sun_dir[2] * step,
                            ];
                            if sp[1] >= 1.2 && sp[1] <= 2.8 {
                                tau_sun += eval_cloud_density_cpu(vol, sp) * ds;
                            }
                        }
                        let sun_trans = (-tau_sun * 1.45).exp();
                        let powder = 1.0 - (-sigma * 2.2).exp();
                        let h_norm = ((pos[1] - 1.2) / 1.6).clamp(0.0, 1.0);
                        let sun_w = sun_trans * phase * (0.45 + 0.85 * powder);
                        let amb_w = 0.45 + 0.55 * h_norm;
                        let step_trans = (-sigma * dt).exp();
                        let contrib = transmittance * (1.0 - step_trans);
                        for c in 0..3 {
                            let scatter = sun_col[c] * sun_w + amb_col[c] * amb_w;
                            accum[c] += contrib * scatter;
                        }
                        transmittance *= step_trans;
                    }
                }
            }

            let hdr = [
                quantize_f16(accum[0] + transmittance * sky[0]),
                quantize_f16(accum[1] + transmittance * sky[1]),
                quantize_f16(accum[2] + transmittance * sky[2]),
                quantize_f16(transmittance),
            ];
            out[(y * IMG_W + x) as usize] = hdr;
        }
    }
    out
}

fn build_history_hdr_with_ghost_spike(curr_hdr: &[[f32; 4]]) -> Vec<[f32; 4]> {
    let mut hist = vec![[0.0f32; 4]; (IMG_W * IMG_H) as usize];
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            // Simulate previous frame slightly warmer/shifted, plus an intentional stale bright
            // magenta ghosting spike around (20..26, 20..26) that variance clamping must suppress.
            let src_x = (x + 1).min(IMG_W - 1);
            let mut c = curr_hdr[(y * IMG_W + src_x) as usize];
            c[0] = quantize_f16(c[0] * 0.96 + 0.02);
            c[1] = quantize_f16(c[1] * 0.98 + 0.01);
            c[2] = quantize_f16(c[2] * 1.02);
            if (20..26).contains(&x) && (20..26).contains(&y) {
                c = [
                    quantize_f16(6.0),
                    quantize_f16(0.05),
                    quantize_f16(6.0),
                    1.0,
                ];
            }
            hist[(y * IMG_W + x) as usize] = c;
        }
    }
    hist
}

fn aces_tonemap_cpu(x: f32) -> f32 {
    let a = x * (2.51 * x + 0.03);
    let b = x * (2.43 * x + 0.59) + 0.14;
    (a / b).clamp(0.0, 1.0)
}

fn cpu_temporal_aces_pass(curr_hdr: &[[f32; 4]], hist_hdr: &[[f32; 4]]) -> Vec<[u8; 4]> {
    let mut out = vec![[0u8; 4]; (IMG_W * IMG_H) as usize];
    for y in 0..IMG_H as i32 {
        for x in 0..IMG_W as i32 {
            let mut m1 = [0.0f32; 3];
            let mut m2 = [0.0f32; 3];
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let qx = (x + dx).clamp(0, IMG_W as i32 - 1) as usize;
                    let qy = (y + dy).clamp(0, IMG_H as i32 - 1) as usize;
                    let c = curr_hdr[qy * IMG_W as usize + qx];
                    for ch in 0..3 {
                        m1[ch] += c[ch];
                        m2[ch] += c[ch] * c[ch];
                    }
                }
            }
            let mut c_min = [0.0f32; 3];
            let mut c_max = [0.0f32; 3];
            for ch in 0..3 {
                m1[ch] /= 9.0;
                m2[ch] /= 9.0;
                let sigma = (m2[ch] - m1[ch] * m1[ch]).max(0.0).sqrt();
                c_min[ch] = m1[ch] - 1.25 * sigma;
                c_max[ch] = m1[ch] + 1.25 * sigma;
            }
            let curr = curr_hdr[y as usize * IMG_W as usize + x as usize];
            let prev_x = (x - 1).clamp(0, IMG_W as i32 - 1) as usize;
            let hist = hist_hdr[y as usize * IMG_W as usize + prev_x];
            let mut px = [0u8, 0, 0, 255];
            for ch in 0..3 {
                let hc = hist[ch].clamp(c_min[ch], c_max[ch]);
                let resolved = curr[ch] + (hc - curr[ch]) * 0.72;
                let mapped = aces_tonemap_cpu(resolved);
                let srgb = mapped.max(0.0).powf(1.0 / 2.2);
                px[ch] = quantize_unorm8(srgb);
            }
            out[y as usize * IMG_W as usize + x as usize] = px;
        }
    }
    out
}

#[test]
fn entry815_volumetric_cloud_raymarch_3d_lut_and_temporal_reproj_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("vol_clouds") else {
        return;
    };

    let (raymarch_spv, raymarch_b) = compile_hlsl_stage(
        "e815_vol_cloud_raymarch.hlsl",
        VOL_CLOUD_RAYMARCH_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (temporal_spv, temporal_b) = compile_hlsl_stage(
        "e815_vol_cloud_temporal_aces.hlsl",
        VOL_CLOUD_TEMPORAL_ACES_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );

    let vol_data = build_cloud_volume_3d();
    let cpu_hdr = cpu_volumetric_cloud_pass(&vol_data);
    let hist_hdr = build_history_hdr_with_ghost_spike(&cpu_hdr);
    let cpu_final = cpu_temporal_aces_pass(&cpu_hdr, &hist_hdr);

    // Pack 3D volume upload buffer: row_pitch = aligned_pitch(16 * 4) = 256.
    let vol_pitch = aligned_pitch(VOL_DIM * 4);
    let vol_upload_size = u64::from(vol_pitch) * u64::from(VOL_DIM) * u64::from(VOL_DIM);
    let mut vol_upload_bytes = vec![0u8; vol_upload_size as usize];
    for z in 0..VOL_DIM {
        for y in 0..VOL_DIM {
            let row_off = ((z * VOL_DIM + y) * vol_pitch) as usize;
            for x in 0..VOL_DIM {
                let p = vol_data[((z * VOL_DIM + y) * VOL_DIM + x) as usize];
                let off = row_off + (x * 4) as usize;
                vol_upload_bytes[off..off + 4].copy_from_slice(&p);
            }
        }
    }

    // Pack history RGBA16F upload buffer: row_pitch = aligned_pitch(64 * 8) = 512.
    let hdr_pitch = aligned_pitch(IMG_W * 8);
    let hdr_bytes = u64::from(hdr_pitch) * u64::from(IMG_H);
    let mut hist_upload_bytes = vec![0u8; hdr_bytes as usize];
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let c = hist_hdr[(y * IMG_W + x) as usize];
            let off = (y * hdr_pitch + x * 8) as usize;
            for ch in 0..4 {
                hist_upload_bytes[off + ch * 2..off + ch * 2 + 2]
                    .copy_from_slice(&f32_to_f16_bits(c[ch]).to_le_bytes());
            }
        }
    }

    let final_pitch = aligned_pitch(IMG_W * 4);
    let final_bytes = u64::from(final_pitch) * u64::from(IMG_H);

    const ID_VOL_UP: u64 = 815_101;
    const ID_VOL_TEX: u64 = 815_102;
    const ID_HIST_UP: u64 = 815_103;
    const ID_HIST_TEX: u64 = 815_104;
    const ID_CURR_HDR: u64 = 815_105;
    const ID_FINAL_TEX: u64 = 815_106;
    const ID_RB_HDR: u64 = 815_107;
    const ID_RB_FINAL: u64 = 815_108;
    const PSO_RAYMARCH: u64 = 815_150;
    const PSO_TEMPORAL: u64 = 815_151;

    let resources = [
        make_buffer_spec(ID_VOL_UP, vol_upload_size, true, false),
        make_tex3d_spec(
            ID_VOL_TEX,
            VOL_DIM,
            VOL_DIM,
            VOL_DIM,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        make_buffer_spec(ID_HIST_UP, hdr_bytes, true, false),
        make_tex2d_spec(
            ID_HIST_TEX,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            ID_CURR_HDR,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            ID_FINAL_TEX,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_buffer_spec(ID_RB_HDR, hdr_bytes, false, true),
        make_buffer_spec(ID_RB_FINAL, final_bytes, false, true),
    ];

    let cmp_psos = [
        D3d12ExecComputePsoSpec {
            id: PSO_RAYMARCH,
            cs_spirv: raymarch_spv,
            bindings: raymarch_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_TEMPORAL,
            cs_spirv: temporal_spv,
            bindings: temporal_b.clone(),
        },
    ];

    let b_vol_srv = find_binding(&raymarch_b, &[1], 0);
    let b_vol_samp = find_binding(&raymarch_b, &[3], 0);
    let b_hdr_uav = find_binding(&raymarch_b, &[10], 0);

    let b_curr_srv = find_binding(&temporal_b, &[1], 0);
    let b_hist_srv = find_binding(&temporal_b, &[1], 1);
    let b_final_uav = find_binding(&temporal_b, &[10], 0);

    let cmds = [
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_VOL_TEX,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_VOL_UP,
            src_offset: 0,
            row_pitch: vol_pitch,
            width: VOL_DIM,
            height: VOL_DIM,
            depth: VOL_DIM,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_HIST_TEX,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_HIST_UP,
            src_offset: 0,
            row_pitch: hdr_pitch,
            width: IMG_W,
            height: IMG_H,
            depth: 1,
        },
        barrier_cmd(
            ID_VOL_TEX,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_HIST_TEX,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        // Pass 1: Volumetric cloud raymarch into offscreen RGBA16F HDR RT.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_RAYMARCH,
            bindings: vec![
                tex3d_srv_slot(
                    b_vol_srv,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_VOL_TEX,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                ),
                sampler_slot(
                    b_vol_samp,
                    SHADER_STAGE_COMPUTE_BIT,
                    D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                    D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                ),
                tex2d_uav_slot(b_hdr_uav, SHADER_STAGE_COMPUTE_BIT, ID_CURR_HDR),
            ],
            x: IMG_W / 8,
            y: IMG_H / 8,
            z: 1,
        },
        barrier_cmd(
            ID_CURR_HDR,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        // Pass 2: Temporal reprojection + 3x3 variance clamp + ACES tonemap.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_TEMPORAL,
            bindings: vec![
                tex2d_srv_slot(
                    b_curr_srv,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_CURR_HDR,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                ),
                tex2d_srv_slot(
                    b_hist_srv,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_HIST_TEX,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                ),
                tex2d_uav_slot(b_final_uav, SHADER_STAGE_COMPUTE_BIT, ID_FINAL_TEX),
            ],
            x: IMG_W / 8,
            y: IMG_H / 8,
            z: 1,
        },
        barrier_cmd(
            ID_CURR_HDR,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            ID_FINAL_TEX,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_HDR,
            dst_offset: 0,
            row_pitch: hdr_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: ID_CURR_HDR,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_FINAL,
            dst_offset: 0,
            row_pitch: final_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: ID_FINAL_TEX,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[
                (ID_VOL_UP, vol_upload_bytes.as_slice()),
                (ID_HIST_UP, hist_upload_bytes.as_slice()),
            ],
            &[
                (ID_RB_HDR, hdr_bytes as usize),
                (ID_RB_FINAL, final_bytes as usize),
            ],
            &[],
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("volumetric clouds execute_batch");

    let gpu_hdr_bytes = find_rb(&batch.readback_buffers, ID_RB_HDR);
    let gpu_final_bytes = find_rb(&batch.readback_buffers, ID_RB_FINAL);

    let mut cloud_pixels = 0u32;
    let mut clear_sky_pixels = 0u32;
    let mut min_trans = 1.0f32;
    let mut max_hdr_err = 0.0f32;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let g = read_rgba16f_tex(gpu_hdr_bytes, hdr_pitch, x, y);
            let e = cpu_hdr[(y * IMG_W + x) as usize];
            if g[3] < 0.85 {
                cloud_pixels += 1;
            }
            if g[3] > 0.999 {
                clear_sky_pixels += 1;
            }
            min_trans = min_trans.min(g[3]);
            for ch in 0..4 {
                max_hdr_err = max_hdr_err.max((g[ch] - e[ch]).abs());
            }
        }
    }

    // Verify forward-scattering HG peak near the sun (upper-right) vs away from sun (upper-left).
    let near_sun = read_rgba16f_tex(gpu_hdr_bytes, hdr_pitch, 46, 12);
    let away_sun = read_rgba16f_tex(gpu_hdr_bytes, hdr_pitch, 12, 12);
    let near_sun_luma = near_sun[0] + near_sun[1] + near_sun[2];
    let away_sun_luma = away_sun[0] + away_sun[1] + away_sun[2];

    // Verify stale magenta ghosting spike at (23, 23) was clamped by neighborhood variance clamp:
    // without clamping, R and B would be blown out to near 255 while G stays low.
    let ghost_px = read_rgba8(gpu_final_bytes, final_pitch, 23, 23);
    let ghost_exp = cpu_final[(23 * IMG_W + 23) as usize];
    let ghost_magenta_excess =
        (i32::from(ghost_px[0]) + i32::from(ghost_px[2])) / 2 - i32::from(ghost_px[1]);

    let mut exact = 0u32;
    let mut max_lsb_err = 0u8;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let g = read_rgba8(gpu_final_bytes, final_pitch, x, y);
            let e = cpu_final[(y * IMG_W + x) as usize];
            if g == e {
                exact += 1;
            }
            for ch in 0..4 {
                let diff = g[ch].abs_diff(e[ch]);
                max_lsb_err = max_lsb_err.max(diff);
                assert!(
                    diff <= 3,
                    "vol_clouds pixel ({x},{y}) ch={ch} mismatch: gpu={g:?} cpu={e:?}"
                );
            }
        }
    }

    eprintln!(
        "[entry815 vol_clouds] adapter=`{}` cloud_px={cloud_pixels} clear_px={clear_sky_pixels} min_trans={min_trans:.4} near_sun_luma={near_sun_luma:.3} away_sun_luma={away_sun_luma:.3} ghost_px={ghost_px:?} ghost_exp={ghost_exp:?} max_hdr_err={max_hdr_err:.5} pixels=4096/4096 exact={exact} max_lsb_err={max_lsb_err}",
        caps.device_name,
    );

    assert!(
        cloud_pixels > 500,
        "expected substantial volumetric cloud coverage, got {cloud_pixels}"
    );
    assert!(
        clear_sky_pixels > 200,
        "expected clear sky pixels below cloud slab, got {clear_sky_pixels}"
    );
    assert!(
        min_trans < 0.60,
        "expected dense cloud attenuation (min_trans={min_trans:.4})"
    );
    assert!(
        near_sun_luma > away_sun_luma * 1.35,
        "expected HG forward scattering peak near sun: near={near_sun_luma:.3} away={away_sun_luma:.3}"
    );
    assert!(
        ghost_magenta_excess < 30,
        "stale history ghosting spike was not clamped: px={ghost_px:?}"
    );
    assert!(
        max_hdr_err < 0.035,
        "HDR volumetric raymarch error too high: {max_hdr_err:.5}"
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            ID_VOL_UP,
            ID_VOL_TEX,
            ID_HIST_UP,
            ID_HIST_TEX,
            ID_CURR_HDR,
            ID_FINAL_TEX,
            ID_RB_HDR,
            ID_RB_FINAL,
        ],
        "vol_clouds",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Clustered Forward+ (64 Lights, 4x4x4 Clusters) + Indirect Count + 4-Tap PCF Shadow
// ============================================================================

const CLUSTER_X: u32 = 4;
const CLUSTER_Y: u32 = 4;
const CLUSTER_Z: u32 = 4;
const NUM_CLUSTERS: u32 = CLUSTER_X * CLUSTER_Y * CLUSTER_Z;
const NUM_LIGHTS: u32 = 64;
const NUM_CANDIDATES: u32 = 12;

#[derive(Clone, Copy)]
struct PointLightCpu {
    pos: [f32; 3],
    radius: f32,
    color: [f32; 3],
    intensity: f32,
}

#[derive(Clone, Copy)]
struct DrawCandidateCpu {
    center: [f32; 3],
    half_ext: [f32; 2],
    normal_z: f32,
    distance: f32,
    index_count: u32,
    first_index: u32,
    base_vertex: i32,
    instance_id: u32,
}

const CLUSTER_LIGHT_ASSIGN_CS: &str = r#"
struct PointLight {
    float4 pos_radius;
    float4 color_intensity;
};

StructuredBuffer<PointLight> gLights : register(t0);
RWStructuredBuffer<uint> gGlobalCounter : register(u0);
RWStructuredBuffer<uint2> gClusterGrid : register(u1);
RWStructuredBuffer<uint> gLightIndices : register(u2);

float sq_dist_point_aabb(float3 p, float3 bmin, float3 bmax) {
    float3 q = clamp(p, bmin, bmax);
    float3 d = p - q;
    return dot(d, d);
}

[numthreads(4, 4, 4)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 4 || tid.y >= 4 || tid.z >= 4) {
        return;
    }
    uint cluster_id = (tid.z * 4 + tid.y) * 4 + tid.x;
    float3 bmin = float3(
        -1.0 + float(tid.x) * 0.5,
        1.0 - float(tid.y + 1) * 0.5,
        float(tid.z) * 0.25
    );
    float3 bmax = float3(
        -1.0 + float(tid.x + 1) * 0.5,
        1.0 - float(tid.y) * 0.5,
        float(tid.z + 1) * 0.25
    );

    uint local_count = 0;
    for (uint i = 0; i < 64; ++i) {
        PointLight l = gLights[i];
        float r = l.pos_radius.w;
        if (sq_dist_point_aabb(l.pos_radius.xyz, bmin, bmax) <= r * r) {
            local_count += 1;
        }
    }

    uint base_offset = 0;
    if (local_count > 0) {
        InterlockedAdd(gGlobalCounter[0], local_count, base_offset);
    }
    gClusterGrid[cluster_id] = uint2(base_offset, local_count);

    uint cursor = 0;
    for (uint j = 0; j < 64; ++j) {
        PointLight l = gLights[j];
        float r = l.pos_radius.w;
        if (sq_dist_point_aabb(l.pos_radius.xyz, bmin, bmax) <= r * r) {
            gLightIndices[base_offset + cursor] = j;
            cursor += 1;
        }
    }
}
"#;

const GPU_CULL_INDIRECT_CS: &str = r#"
struct DrawCandidate {
    float4 center_nz;      // xyz = ndc center, w = normal_z
    float4 halfext_dist;   // xy = half extents, z = distance, w = max_dist
    uint4 draw_params;     // x = index_count, y = first_index, z = base_vertex, w = instance_id
};

StructuredBuffer<DrawCandidate> gCandidates : register(t0);
RWStructuredBuffer<uint> gDrawCount : register(u0);
RWStructuredBuffer<uint> gIndirectArgs : register(u1);

[numthreads(16, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= 12) {
        return;
    }
    DrawCandidate c = gCandidates[idx];
    bool in_frustum = (abs(c.center_nz.x) <= 1.0 + c.halfext_dist.x)
                   && (abs(c.center_nz.y) <= 1.0 + c.halfext_dist.y)
                   && (c.center_nz.z >= 0.0 && c.center_nz.z <= 1.0);
    bool front_facing = (c.center_nz.w > 0.0);
    bool within_dist = (c.halfext_dist.z <= c.halfext_dist.w);

    if (in_frustum && front_facing && within_dist) {
        uint slot = 0;
        InterlockedAdd(gDrawCount[0], 1, slot);
        uint base = slot * 5;
        gIndirectArgs[base + 0] = c.draw_params.x; // IndexCountPerInstance
        gIndirectArgs[base + 1] = 1;               // InstanceCount
        gIndirectArgs[base + 2] = c.draw_params.y; // StartIndexLocation
        gIndirectArgs[base + 3] = c.draw_params.z; // BaseVertexLocation
        gIndirectArgs[base + 4] = c.draw_params.w; // StartInstanceLocation
    }
}
"#;

const SHADOW_DEPTH_VS: &str = r#"
struct VsIn {
    float3 pos : POSITION;
    float3 albedo : COLOR;
};
float4 main(VsIn input) : SV_Position {
    // Orthographic directional light projection with slight X/Y skew so the shadow casts cleanly.
    float2 shadow_xy = input.pos.xy + float2(0.1875, -0.1875) * (0.8 - input.pos.z);
    return float4(shadow_xy, input.pos.z, 1.0);
}
"#;

const CLUSTERED_FWD_VS: &str = r#"
struct VsIn {
    float3 pos : POSITION;
    float3 albedo : COLOR;
};
struct VsOut {
    float4 sv_pos : SV_Position;
    float3 ndc_pos : TEXCOORD0;
    float3 albedo : COLOR;
};
VsOut main(VsIn input) {
    VsOut o;
    o.sv_pos = float4(input.pos, 1.0);
    o.ndc_pos = input.pos;
    o.albedo = input.albedo;
    return o;
}
"#;

const CLUSTERED_FWD_PS: &str = r#"
struct PointLight {
    float4 pos_radius;
    float4 color_intensity;
};

struct PsIn {
    float4 sv_pos : SV_Position;
    float3 ndc_pos : TEXCOORD0;
    float3 albedo : COLOR;
};

StructuredBuffer<PointLight> gLights : register(t0);
StructuredBuffer<uint2> gClusterGrid : register(t1);
StructuredBuffer<uint> gLightIndices : register(t2);
Texture2D<float> gShadowMap : register(t3);
SamplerState gPointClamp : register(s0);

float sample_pcf4(float2 uv, float cmp_z) {
    float texel = 1.0 / 64.0;
    float bias = 0.015;
    float s = 0.0;
    float d0 = gShadowMap.SampleLevel(gPointClamp, uv + float2(-0.5 * texel, -0.5 * texel), 0.0);
    float d1 = gShadowMap.SampleLevel(gPointClamp, uv + float2( 0.5 * texel, -0.5 * texel), 0.0);
    float d2 = gShadowMap.SampleLevel(gPointClamp, uv + float2(-0.5 * texel,  0.5 * texel), 0.0);
    float d3 = gShadowMap.SampleLevel(gPointClamp, uv + float2( 0.5 * texel,  0.5 * texel), 0.0);
    s += (cmp_z - bias <= d0) ? 1.0 : 0.0;
    s += (cmp_z - bias <= d1) ? 1.0 : 0.0;
    s += (cmp_z - bias <= d2) ? 1.0 : 0.0;
    s += (cmp_z - bias <= d3) ? 1.0 : 0.0;
    return s * 0.25;
}

float4 main(PsIn input) : SV_Target {
    uint cx = min(3u, uint(input.sv_pos.x) / 16u);
    uint cy = min(3u, uint(input.sv_pos.y) / 16u);
    uint cz = min(3u, uint(saturate(input.sv_pos.z) * 4.0));
    uint cluster_id = (cz * 4u + cy) * 4u + cx;

    uint2 range = gClusterGrid[cluster_id];
    float3 point_lit = float3(0.0, 0.0, 0.0);
    for (uint i = 0; i < range.y; ++i) {
        uint lid = gLightIndices[range.x + i];
        PointLight l = gLights[lid];
        float3 d = l.pos_radius.xyz - input.ndc_pos;
        float dist = length(d);
        float att = saturate(1.0 - dist / l.pos_radius.w);
        float att2 = att * att;
        point_lit += l.color_intensity.rgb * (l.color_intensity.w * att2);
    }

    float2 shadow_ndc = input.ndc_pos.xy + float2(0.1875, -0.1875) * (0.8 - input.ndc_pos.z);
    float2 shadow_uv = float2(shadow_ndc.x * 0.5 + 0.5, 0.5 - shadow_ndc.y * 0.5);
    float shadow_vis = sample_pcf4(shadow_uv, input.ndc_pos.z);

    float3 ambient = float3(0.10, 0.11, 0.14);
    float3 dir_light = float3(0.42, 0.40, 0.36) * shadow_vis;
    float3 col = saturate(input.albedo * (ambient + dir_light + point_lit));
    return float4(col, 1.0);
}
"#;

fn build_64_point_lights() -> Vec<PointLightCpu> {
    let mut lights = Vec::with_capacity(NUM_LIGHTS as usize);
    for i in 0..NUM_LIGHTS {
        let q = i % 4;
        let k = i / 4; // 0..15 per quadrant
        let sub_x = ((k % 4) as f32 - 1.5) * 0.14;
        let sub_y = ((k / 4) as f32 - 1.5) * 0.14;
        let (base_x, base_y, color) = match q {
            0 => (-0.52, 0.52, [1.0, 0.22, 0.15]),   // Top-left: warm red
            1 => (0.52, 0.52, [0.15, 0.72, 1.0]),    // Top-right: cool cyan
            2 => (-0.52, -0.52, [0.20, 0.95, 0.30]), // Bottom-left: emerald green
            _ => (0.52, -0.52, [1.0, 0.82, 0.18]),   // Bottom-right: golden yellow
        };
        let z = if k < 8 { 0.72 } else { 0.30 };
        lights.push(PointLightCpu {
            pos: [base_x + sub_x, base_y + sub_y, z],
            radius: 0.36,
            color,
            intensity: 0.16,
        });
    }
    lights
}

fn sq_dist_point_aabb_cpu(p: [f32; 3], bmin: [f32; 3], bmax: [f32; 3]) -> f32 {
    let mut d2 = 0.0f32;
    for c in 0..3 {
        let q = p[c].clamp(bmin[c], bmax[c]);
        let d = p[c] - q;
        d2 += d * d;
    }
    d2
}

fn cpu_cluster_assign(lights: &[PointLightCpu]) -> (Vec<u32>, Vec<Vec<u32>>) {
    let mut counts = vec![0u32; NUM_CLUSTERS as usize];
    let mut lists = vec![Vec::new(); NUM_CLUSTERS as usize];
    for cz in 0..CLUSTER_Z {
        for cy in 0..CLUSTER_Y {
            for cx in 0..CLUSTER_X {
                let cid = ((cz * CLUSTER_Y + cy) * CLUSTER_X + cx) as usize;
                let bmin = [
                    -1.0 + cx as f32 * 0.5,
                    1.0 - (cy + 1) as f32 * 0.5,
                    cz as f32 * 0.25,
                ];
                let bmax = [
                    -1.0 + (cx + 1) as f32 * 0.5,
                    1.0 - cy as f32 * 0.5,
                    (cz + 1) as f32 * 0.25,
                ];
                for (i, l) in lights.iter().enumerate() {
                    if sq_dist_point_aabb_cpu(l.pos, bmin, bmax) <= l.radius * l.radius {
                        lists[cid].push(i as u32);
                    }
                }
                counts[cid] = lists[cid].len() as u32;
            }
        }
    }
    (counts, lists)
}

#[allow(clippy::too_many_arguments)]
fn push_indexed_quad(
    verts: &mut Vec<f32>,
    indices: &mut Vec<u32>,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    z: f32,
    albedo: [f32; 3],
) -> (u32, u32, i32) {
    let base_vertex = (verts.len() / 6) as i32;
    let first_index = indices.len() as u32;
    let corners = [
        [x0, y1, z], // top-left
        [x1, y1, z], // top-right
        [x1, y0, z], // bottom-right
        [x0, y0, z], // bottom-left
    ];
    for p in corners {
        verts.extend_from_slice(&p);
        verts.extend_from_slice(&albedo);
    }
    indices.extend_from_slice(&[0, 1, 2, 0, 2, 3]);
    (6, first_index, base_vertex)
}

#[test]
fn entry815_clustered_forward_plus_indirect_count_and_pcf_shadow_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("clustered_fwd_plus") else {
        return;
    };
    if !caps.draw_indirect_count {
        eprintln!(
            "[entry815 skip] clustered_fwd_plus: adapter `{}` lacks drawIndirectCount",
            caps.device_name
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    let (cluster_spv, cluster_b) = compile_hlsl_stage(
        "e815_cluster_assign.hlsl",
        CLUSTER_LIGHT_ASSIGN_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (cull_spv, cull_b) = compile_hlsl_stage(
        "e815_gpu_cull_indirect.hlsl",
        GPU_CULL_INDIRECT_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (shadow_vs_spv, shadow_vs_b) = compile_hlsl_stage(
        "e815_shadow_depth_vs.hlsl",
        SHADOW_DEPTH_VS,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (fwd_vs_spv, fwd_vs_b) = compile_hlsl_stage(
        "e815_clustered_fwd_vs.hlsl",
        CLUSTERED_FWD_VS,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (fwd_ps_spv, fwd_ps_b) = compile_hlsl_stage(
        "e815_clustered_fwd_ps.hlsl",
        CLUSTERED_FWD_PS,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let fwd_gfx_b = merge_bindings(&[&fwd_vs_b, &fwd_ps_b]);

    let lights = build_64_point_lights();
    let (cpu_cluster_counts, cpu_cluster_lists) = cpu_cluster_assign(&lights);
    let cpu_total_assigned: u32 = cpu_cluster_counts.iter().sum();

    // Build scene geometry (indexed quads):
    // 6 surviving quads + 6 culled candidates (2 frustum-culled, 2 back-facing, 2 distance-culled).
    struct QuadDef {
        rect: [f32; 4], // x0, y0, x1, y1
        z: f32,
        albedo: [f32; 3],
        normal_z: f32,
        distance: f32,
        casts_shadow: bool,
    }
    let quad_defs = [
        // 0: Full floor receiver at z=0.80
        QuadDef {
            rect: [-0.9375, -0.9375, 0.9375, 0.9375],
            z: 0.80,
            albedo: [0.85, 0.85, 0.85],
            normal_z: 1.0,
            distance: 4.0,
            casts_shadow: false,
        },
        // 1..4: Four quadrant elevated panels at z=0.72
        QuadDef {
            rect: [-0.8125, 0.1875, -0.25, 0.8125],
            z: 0.72,
            albedo: [0.92, 0.88, 0.88],
            normal_z: 1.0,
            distance: 3.5,
            casts_shadow: false,
        },
        QuadDef {
            rect: [0.25, 0.1875, 0.8125, 0.8125],
            z: 0.72,
            albedo: [0.88, 0.90, 0.92],
            normal_z: 1.0,
            distance: 3.5,
            casts_shadow: false,
        },
        QuadDef {
            rect: [-0.8125, -0.8125, -0.25, -0.1875],
            z: 0.72,
            albedo: [0.88, 0.92, 0.88],
            normal_z: 1.0,
            distance: 3.5,
            casts_shadow: false,
        },
        QuadDef {
            rect: [0.25, -0.8125, 0.8125, -0.1875],
            z: 0.72,
            albedo: [0.92, 0.92, 0.86],
            normal_z: 1.0,
            distance: 3.5,
            casts_shadow: false,
        },
        // 5: Foreground shadow-casting occluder at z=0.30 (centered slightly upper-left so shadow
        //    falls cleanly onto the central/lower-right floor!)
        QuadDef {
            rect: [-0.3125, -0.0625, 0.1875, 0.4375],
            z: 0.30,
            albedo: [0.75, 0.78, 0.84],
            normal_z: 1.0,
            distance: 2.0,
            casts_shadow: true,
        },
        // 6..7: Culled outside frustum (left & right)
        QuadDef {
            rect: [-1.8, -0.2, -1.3, 0.2],
            z: 0.50,
            albedo: [1.0, 0.0, 1.0],
            normal_z: 1.0,
            distance: 3.0,
            casts_shadow: false,
        },
        QuadDef {
            rect: [1.3, -0.2, 1.8, 0.2],
            z: 0.50,
            albedo: [1.0, 0.0, 1.0],
            normal_z: 1.0,
            distance: 3.0,
            casts_shadow: false,
        },
        // 8..9: Culled back-facing (normal_z <= 0)
        QuadDef {
            rect: [-0.5, -0.5, 0.5, 0.5],
            z: 0.20,
            albedo: [1.0, 0.0, 1.0],
            normal_z: -1.0,
            distance: 2.5,
            casts_shadow: false,
        },
        QuadDef {
            rect: [-0.4, -0.4, 0.4, 0.4],
            z: 0.22,
            albedo: [1.0, 0.0, 1.0],
            normal_z: 0.0,
            distance: 2.5,
            casts_shadow: false,
        },
        // 10..11: Culled beyond max draw distance (> 10.0)
        QuadDef {
            rect: [-0.6, -0.6, 0.6, 0.6],
            z: 0.25,
            albedo: [1.0, 0.0, 1.0],
            normal_z: 1.0,
            distance: 15.0,
            casts_shadow: false,
        },
        QuadDef {
            rect: [-0.7, -0.7, 0.7, 0.7],
            z: 0.26,
            albedo: [1.0, 0.0, 1.0],
            normal_z: 1.0,
            distance: 25.0,
            casts_shadow: false,
        },
    ];

    let mut verts = Vec::<f32>::new();
    let mut indices = Vec::<u32>::new();
    let mut candidates = Vec::<DrawCandidateCpu>::with_capacity(NUM_CANDIDATES as usize);
    let mut shadow_caster_draw = (0u32, 0u32, 0i32);

    for (idx, q) in quad_defs.iter().enumerate() {
        let (ic, fi, bv) = push_indexed_quad(
            &mut verts,
            &mut indices,
            q.rect[0],
            q.rect[1],
            q.rect[2],
            q.rect[3],
            q.z,
            q.albedo,
        );
        if q.casts_shadow {
            shadow_caster_draw = (ic, fi, bv);
        }
        candidates.push(DrawCandidateCpu {
            center: [
                0.5 * (q.rect[0] + q.rect[2]),
                0.5 * (q.rect[1] + q.rect[3]),
                q.z,
            ],
            half_ext: [0.5 * (q.rect[2] - q.rect[0]), 0.5 * (q.rect[3] - q.rect[1])],
            normal_z: q.normal_z,
            distance: q.distance,
            index_count: ic,
            first_index: fi,
            base_vertex: bv,
            instance_id: idx as u32,
        });
    }

    let vb_bytes: Vec<u8> = verts.iter().flat_map(|f| f.to_le_bytes()).collect();
    let ib_bytes: Vec<u8> = indices.iter().flat_map(|u| u.to_le_bytes()).collect();
    let mut lights_bytes = Vec::with_capacity(lights.len() * 32);
    for l in &lights {
        for f in [
            l.pos[0],
            l.pos[1],
            l.pos[2],
            l.radius,
            l.color[0],
            l.color[1],
            l.color[2],
            l.intensity,
        ] {
            lights_bytes.extend_from_slice(&f.to_le_bytes());
        }
    }
    let mut cand_bytes = Vec::with_capacity(candidates.len() * 48);
    for c in &candidates {
        for f in [
            c.center[0],
            c.center[1],
            c.center[2],
            c.normal_z,
            c.half_ext[0],
            c.half_ext[1],
            c.distance,
            10.0f32,
        ] {
            cand_bytes.extend_from_slice(&f.to_le_bytes());
        }
        cand_bytes.extend_from_slice(&c.index_count.to_le_bytes());
        cand_bytes.extend_from_slice(&c.first_index.to_le_bytes());
        cand_bytes.extend_from_slice(&(c.base_vertex as u32).to_le_bytes());
        cand_bytes.extend_from_slice(&c.instance_id.to_le_bytes());
    }

    // CPU reference rasterizer for shadow map + clustered forward+ shading.
    let mut cpu_shadow = vec![1.0f32; (IMG_W * IMG_H) as usize];
    {
        let occl = &quad_defs[5];
        let shift_x = 0.1875 * (0.8 - occl.z);
        let shift_y = -0.1875 * (0.8 - occl.z);
        let sx0 = occl.rect[0] + shift_x;
        let sx1 = occl.rect[2] + shift_x;
        let sy0 = occl.rect[1] + shift_y;
        let sy1 = occl.rect[3] + shift_y;
        for y in 0..IMG_H {
            for x in 0..IMG_W {
                let ndc_x = ((x as f32 + 0.5) / 64.0) * 2.0 - 1.0;
                let ndc_y = 1.0 - ((y as f32 + 0.5) / 64.0) * 2.0;
                if ndc_x >= sx0 && ndc_x <= sx1 && ndc_y >= sy0 && ndc_y <= sy1 {
                    cpu_shadow[(y * IMG_W + x) as usize] = occl.z;
                }
            }
        }
    }

    let sample_shadow_cpu = |u: f32, v: f32| -> f32 {
        let cu = u.clamp(0.0, 1.0);
        let cv = v.clamp(0.0, 1.0);
        let ix = ((cu * 64.0).floor() as i32).clamp(0, 63) as usize;
        let iy = ((cv * 64.0).floor() as i32).clamp(0, 63) as usize;
        cpu_shadow[iy * IMG_W as usize + ix]
    };

    let clear_bg = [12u8, 16, 24, 255];
    let mut cpu_color = vec![clear_bg; (IMG_W * IMG_H) as usize];
    let mut cpu_depth = vec![1.0f32; (IMG_W * IMG_H) as usize];
    for q in &quad_defs[0..6] {
        for y in 0..IMG_H {
            for x in 0..IMG_W {
                let ndc_x = ((x as f32 + 0.5) / 64.0) * 2.0 - 1.0;
                let ndc_y = 1.0 - ((y as f32 + 0.5) / 64.0) * 2.0;
                if ndc_x >= q.rect[0]
                    && ndc_x <= q.rect[2]
                    && ndc_y >= q.rect[1]
                    && ndc_y <= q.rect[3]
                    && q.z <= cpu_depth[(y * IMG_W + x) as usize]
                {
                    cpu_depth[(y * IMG_W + x) as usize] = q.z;
                    let cx = (x / 16).min(3);
                    let cy = (y / 16).min(3);
                    let cz = ((q.z.clamp(0.0, 1.0) * 4.0) as u32).min(3);
                    let cid = ((cz * 4 + cy) * 4 + cx) as usize;
                    let mut point_lit = [0.0f32; 3];
                    for &lid in &cpu_cluster_lists[cid] {
                        let l = &lights[lid as usize];
                        let dx = l.pos[0] - ndc_x;
                        let dy = l.pos[1] - ndc_y;
                        let dz = l.pos[2] - q.z;
                        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                        let att = (1.0 - dist / l.radius).clamp(0.0, 1.0);
                        let att2 = att * att;
                        for (pl, &lc) in point_lit.iter_mut().zip(l.color.iter()) {
                            *pl += lc * l.intensity * att2;
                        }
                    }
                    let sh_x = ndc_x + 0.1875 * (0.8 - q.z);
                    let sh_y = ndc_y - 0.1875 * (0.8 - q.z);
                    let sh_u = sh_x * 0.5 + 0.5;
                    let sh_v = 0.5 - sh_y * 0.5;
                    let texel = 1.0 / 64.0;
                    let bias = 0.015;
                    let mut vis = 0.0f32;
                    for &(du, dv) in &[
                        (-0.5 * texel, -0.5 * texel),
                        (0.5 * texel, -0.5 * texel),
                        (-0.5 * texel, 0.5 * texel),
                        (0.5 * texel, 0.5 * texel),
                    ] {
                        if q.z - bias <= sample_shadow_cpu(sh_u + du, sh_v + dv) {
                            vis += 0.25;
                        }
                    }
                    let ambient = [0.10f32, 0.11, 0.14];
                    let dir = [0.42 * vis, 0.40 * vis, 0.36 * vis];
                    let mut out_px = [0u8, 0, 0, 255];
                    for ch in 0..3 {
                        let v = (q.albedo[ch] * (ambient[ch] + dir[ch] + point_lit[ch]))
                            .clamp(0.0, 1.0);
                        out_px[ch] = quantize_unorm8(v);
                    }
                    cpu_color[(y * IMG_W + x) as usize] = out_px;
                }
            }
        }
    }

    const ID_LIGHTS_UP: u64 = 815_201;
    const ID_CANDS_UP: u64 = 815_202;
    const ID_VB: u64 = 815_203;
    const ID_IB: u64 = 815_204;
    const ID_LIGHT_CTR: u64 = 815_205;
    const ID_CLUSTER_GRID: u64 = 815_206;
    const ID_LIGHT_INDICES: u64 = 815_207;
    const ID_DRAW_COUNT: u64 = 815_208;
    const ID_INDIRECT_ARGS: u64 = 815_209;
    const ID_SHADOW_TEX: u64 = 815_210;
    const ID_MAIN_COLOR: u64 = 815_211;
    const ID_MAIN_DEPTH: u64 = 815_212;
    const ID_RB_COLOR: u64 = 815_213;
    const ID_RB_DRAW_COUNT: u64 = 815_214;
    const ID_RB_CLUSTER_GRID: u64 = 815_215;

    const PSO_CLUSTER: u64 = 815_250;
    const PSO_CULL: u64 = 815_251;
    const PSO_SHADOW: u64 = 815_252;
    const PSO_FWD: u64 = 815_253;

    let color_pitch = aligned_pitch(IMG_W * 4);
    let color_bytes = u64::from(color_pitch) * u64::from(IMG_H);
    let cluster_grid_bytes = u64::from(NUM_CLUSTERS) * 8;
    let light_indices_bytes = u64::from(NUM_CLUSTERS * NUM_LIGHTS) * 4;
    let indirect_args_bytes = u64::from(NUM_CANDIDATES) * 20;

    let resources = [
        make_buffer_spec(ID_LIGHTS_UP, lights_bytes.len() as u64, true, false),
        make_buffer_spec(ID_CANDS_UP, cand_bytes.len() as u64, true, false),
        make_buffer_spec(ID_VB, vb_bytes.len() as u64, true, false),
        make_buffer_spec(ID_IB, ib_bytes.len() as u64, true, false),
        make_buffer_spec(ID_LIGHT_CTR, 16, false, false),
        make_buffer_spec(ID_CLUSTER_GRID, cluster_grid_bytes, false, false),
        make_buffer_spec(ID_LIGHT_INDICES, light_indices_bytes, false, false),
        make_buffer_spec(ID_DRAW_COUNT, 16, false, false),
        make_buffer_spec(ID_INDIRECT_ARGS, indirect_args_bytes, false, false),
        make_tex2d_spec(
            ID_SHADOW_TEX,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_D32_FLOAT,
            true,
            false,
        ),
        make_tex2d_spec(
            ID_MAIN_COLOR,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            ID_MAIN_DEPTH,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_D32_FLOAT,
            true,
            false,
        ),
        make_buffer_spec(ID_RB_COLOR, color_bytes, false, true),
        make_buffer_spec(ID_RB_DRAW_COUNT, 16, false, true),
        make_buffer_spec(ID_RB_CLUSTER_GRID, cluster_grid_bytes, false, true),
    ];

    let vs_inputs = vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)];
    let input_elements = vec![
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
    ];

    let gfx_psos = [
        make_gfx_pso(
            PSO_SHADOW,
            shadow_vs_spv,
            None,
            shadow_vs_b,
            vs_inputs.clone(),
            input_elements.clone(),
            [0; 8],
            0,
            DXGI_FORMAT_D32_FLOAT,
            true,
            true,
            D3D12_COMPARISON_FUNC_LESS,
        ),
        make_gfx_pso(
            PSO_FWD,
            fwd_vs_spv,
            Some(fwd_ps_spv),
            fwd_gfx_b,
            vs_inputs,
            input_elements,
            [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
            1,
            DXGI_FORMAT_D32_FLOAT,
            true,
            true,
            D3D12_COMPARISON_FUNC_LESS_EQUAL,
        ),
    ];
    let cmp_psos = [
        D3d12ExecComputePsoSpec {
            id: PSO_CLUSTER,
            cs_spirv: cluster_spv,
            bindings: cluster_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_CULL,
            cs_spirv: cull_spv,
            bindings: cull_b.clone(),
        },
    ];

    let b_cl_lights = find_binding(&cluster_b, &[2], 0);
    let b_cl_ctr = find_binding(&cluster_b, &[4], 0);
    let b_cl_grid = find_binding(&cluster_b, &[4], 1);
    let b_cl_idx = find_binding(&cluster_b, &[4], 2);

    let b_cull_cands = find_binding(&cull_b, &[2], 0);
    let b_cull_cnt = find_binding(&cull_b, &[4], 0);
    let b_cull_args = find_binding(&cull_b, &[4], 1);

    let b_ps_lights = find_binding(&fwd_ps_b, &[2], 0);
    let b_ps_grid = find_binding(&fwd_ps_b, &[2], 1);
    let b_ps_idx = find_binding(&fwd_ps_b, &[2], 2);
    let b_ps_shadow = find_binding(&fwd_ps_b, &[1], 3);
    let b_ps_samp = find_binding(&fwd_ps_b, &[3], 0);

    let bg_f32 = clear_bg.map(|c| f32::from(c) / 255.0);
    let cmds = vec![
        // Zero atomic counters before compute passes.
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_LIGHT_CTR,
            dst_offset: 0,
            num_bytes: 16,
            pattern: vec![0, 0, 0, 0],
        },
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_DRAW_COUNT,
            dst_offset: 0,
            num_bytes: 16,
            pattern: vec![0, 0, 0, 0],
        },
        barrier_cmd(
            ID_LIGHT_CTR,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            ID_DRAW_COUNT,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Pass 1: Clustered Light Assignment (64 lights -> 4x4x4 clusters).
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CLUSTER,
            bindings: vec![
                storage_buf_slot(
                    b_cl_lights,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_LIGHTS_UP,
                    0,
                    lights_bytes.len() as u64,
                ),
                storage_buf_slot(b_cl_ctr, SHADER_STAGE_COMPUTE_BIT, ID_LIGHT_CTR, 0, 16),
                storage_buf_slot(
                    b_cl_grid,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_CLUSTER_GRID,
                    0,
                    cluster_grid_bytes,
                ),
                storage_buf_slot(
                    b_cl_idx,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_LIGHT_INDICES,
                    0,
                    light_indices_bytes,
                ),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        // Pass 2: GPU Frustum + Backface + Distance Culling -> DrawIndexedArguments + Count.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CULL,
            bindings: vec![
                storage_buf_slot(
                    b_cull_cands,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_CANDS_UP,
                    0,
                    cand_bytes.len() as u64,
                ),
                storage_buf_slot(b_cull_cnt, SHADER_STAGE_COMPUTE_BIT, ID_DRAW_COUNT, 0, 16),
                storage_buf_slot(
                    b_cull_args,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_INDIRECT_ARGS,
                    0,
                    indirect_args_bytes,
                ),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            ID_CLUSTER_GRID,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_LIGHT_INDICES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_INDIRECT_ARGS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        barrier_cmd(
            ID_DRAW_COUNT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        // Pass 3: Shadow depth pass (D32_FLOAT) rendering foreground occluder.
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_SHADOW_TEX,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: Vec::new(),
            dsv: Some(D3d12ExecRenderTarget {
                resource_id: ID_SHADOW_TEX,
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
        D3d12ExecCommand::SetIndexBuffer(Some((ID_IB, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_SHADOW,
            bindings: Vec::new(),
            index_count: shadow_caster_draw.0,
            instance_count: 1,
            first_index: shadow_caster_draw.1,
            vertex_offset: shadow_caster_draw.2,
            first_instance: 0,
        },
        barrier_cmd(
            ID_SHADOW_TEX,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        // Pass 4: Clustered Forward+ GPU-driven DrawIndexedIndirect with count_buf_id!
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_MAIN_COLOR,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_MAIN_DEPTH,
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
                resource_id: ID_MAIN_COLOR,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: Some(D3d12ExecRenderTarget {
                resource_id: ID_MAIN_DEPTH,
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
        D3d12ExecCommand::SetIndexBuffer(Some((ID_IB, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::DrawIndexedIndirect {
            pso_id: PSO_FWD,
            bindings: vec![
                storage_buf_slot(
                    b_ps_lights,
                    SHADER_STAGE_FRAGMENT_BIT,
                    ID_LIGHTS_UP,
                    0,
                    lights_bytes.len() as u64,
                ),
                storage_buf_slot(
                    b_ps_grid,
                    SHADER_STAGE_FRAGMENT_BIT,
                    ID_CLUSTER_GRID,
                    0,
                    cluster_grid_bytes,
                ),
                storage_buf_slot(
                    b_ps_idx,
                    SHADER_STAGE_FRAGMENT_BIT,
                    ID_LIGHT_INDICES,
                    0,
                    light_indices_bytes,
                ),
                tex2d_srv_slot(
                    b_ps_shadow,
                    SHADER_STAGE_FRAGMENT_BIT,
                    ID_SHADOW_TEX,
                    DXGI_FORMAT_R32_FLOAT,
                ),
                sampler_slot(
                    b_ps_samp,
                    SHADER_STAGE_FRAGMENT_BIT,
                    D3D12_FILTER_MIN_MAG_MIP_POINT,
                    D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                ),
            ],
            arg_buf_id: ID_INDIRECT_ARGS,
            arg_offset: 0,
            count_buf_id: Some(ID_DRAW_COUNT),
            count_offset: 0,
            max_count: NUM_CANDIDATES,
            stride: 20,
        },
        barrier_cmd(
            ID_MAIN_COLOR,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            ID_DRAW_COUNT,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            ID_CLUSTER_GRID,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_COLOR,
            dst_offset: 0,
            row_pitch: color_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: ID_MAIN_COLOR,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_RB_DRAW_COUNT,
            dst_offset: 0,
            src_id: ID_DRAW_COUNT,
            src_offset: 0,
            num_bytes: 16,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_RB_CLUSTER_GRID,
            dst_offset: 0,
            src_id: ID_CLUSTER_GRID,
            src_offset: 0,
            num_bytes: cluster_grid_bytes,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[
                (ID_LIGHTS_UP, lights_bytes.as_slice()),
                (ID_CANDS_UP, cand_bytes.as_slice()),
                (ID_VB, vb_bytes.as_slice()),
                (ID_IB, ib_bytes.as_slice()),
            ],
            &[
                (ID_RB_COLOR, color_bytes as usize),
                (ID_RB_DRAW_COUNT, 16),
                (ID_RB_CLUSTER_GRID, cluster_grid_bytes as usize),
            ],
            &gfx_psos,
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("clustered forward+ execute_batch");

    let draw_count_bytes = find_rb(&batch.readback_buffers, ID_RB_DRAW_COUNT);
    let gpu_draw_count = u32::from_le_bytes([
        draw_count_bytes[0],
        draw_count_bytes[1],
        draw_count_bytes[2],
        draw_count_bytes[3],
    ]);
    assert_eq!(
        gpu_draw_count, 6,
        "expected exactly 6 surviving draws after frustum/backface/distance culling"
    );

    let grid_bytes = find_rb(&batch.readback_buffers, ID_RB_CLUSTER_GRID);
    let mut gpu_total_assigned = 0u32;
    for cid in 0..NUM_CLUSTERS as usize {
        let count = u32::from_le_bytes([
            grid_bytes[cid * 8 + 4],
            grid_bytes[cid * 8 + 5],
            grid_bytes[cid * 8 + 6],
            grid_bytes[cid * 8 + 7],
        ]);
        assert_eq!(
            count, cpu_cluster_counts[cid],
            "cluster {cid} light count mismatch: gpu={count} cpu={}",
            cpu_cluster_counts[cid]
        );
        gpu_total_assigned += count;
    }
    assert_eq!(gpu_total_assigned, cpu_total_assigned);

    let gpu_color_bytes = find_rb(&batch.readback_buffers, ID_RB_COLOR);
    let mut exact = 0u32;
    let mut max_lsb_err = 0u8;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let g = read_rgba8(gpu_color_bytes, color_pitch, x, y);
            let e = cpu_color[(y * IMG_W + x) as usize];
            if g == e {
                exact += 1;
            }
            for ch in 0..4 {
                let diff = g[ch].abs_diff(e[ch]);
                max_lsb_err = max_lsb_err.max(diff);
                assert!(
                    diff <= 2,
                    "clustered_fwd pixel ({x},{y}) ch={ch} mismatch: gpu={g:?} cpu={e:?}"
                );
            }
        }
    }

    // Check quadrant clustered point light color signatures:
    let tl_px = read_rgba8(gpu_color_bytes, color_pitch, 14, 14); // Red-dominant
    let tr_px = read_rgba8(gpu_color_bytes, color_pitch, 50, 14); // Cyan/blue-dominant
    let bl_px = read_rgba8(gpu_color_bytes, color_pitch, 14, 50); // Green-dominant
    let br_px = read_rgba8(gpu_color_bytes, color_pitch, 50, 50); // Yellow-dominant
    assert!(tl_px[0] > tl_px[2] + 35, "TL should be red-lit: {tl_px:?}");
    assert!(tr_px[2] > tr_px[0] + 35, "TR should be cyan-lit: {tr_px:?}");
    assert!(
        bl_px[1] > bl_px[0] + 35,
        "BL should be green-lit: {bl_px:?}"
    );
    assert!(
        br_px[0] > br_px[2] + 35 && br_px[1] > br_px[2] + 25,
        "BR should be yellow-lit: {br_px:?}"
    );

    // Check shadow cast onto floor below-right of the occluder vs sunlit floor:
    // Occluder occupies x=[22..38], y=[18..34]; its cast shadow reaches x=[25..41], y=[21..37].
    let shadowed_floor = read_rgba8(gpu_color_bytes, color_pitch, 35, 35);
    let sunlit_floor = read_rgba8(gpu_color_bytes, color_pitch, 35, 58);
    let sh_luma =
        u32::from(shadowed_floor[0]) + u32::from(shadowed_floor[1]) + u32::from(shadowed_floor[2]);
    let sun_luma =
        u32::from(sunlit_floor[0]) + u32::from(sunlit_floor[1]) + u32::from(sunlit_floor[2]);
    assert!(
        sun_luma > sh_luma + 60,
        "expected shadow darkening on floor: shadowed={shadowed_floor:?} sunlit={sunlit_floor:?}"
    );

    eprintln!(
        "[entry815 clustered_fwd] adapter=`{}` culled_draws={gpu_draw_count}/12 cluster_refs={gpu_total_assigned} tl={tl_px:?} tr={tr_px:?} bl={bl_px:?} br={br_px:?} shadow_px={shadowed_floor:?} sunlit_px={sunlit_floor:?} pixels=4096/4096 exact={exact} max_lsb_err={max_lsb_err}",
        caps.device_name,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            ID_LIGHTS_UP,
            ID_CANDS_UP,
            ID_VB,
            ID_IB,
            ID_LIGHT_CTR,
            ID_CLUSTER_GRID,
            ID_LIGHT_INDICES,
            ID_DRAW_COUNT,
            ID_INDIRECT_ARGS,
            ID_SHADOW_TEX,
            ID_MAIN_COLOR,
            ID_MAIN_DEPTH,
            ID_RB_COLOR,
            ID_RB_DRAW_COUNT,
            ID_RB_CLUSTER_GRID,
        ],
        "clustered_fwd_plus",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Jump Flood Algorithm (JFA) 2D SDF + Soft Contact Shadows + Isoline Contours
// ============================================================================

const JFA_SEED_CS: &str = r#"
RWTexture2D<float4> gSeedOut : register(u0);

bool is_inside_occluder(float2 p) {
    // Shape A: Circle centered at (20.0, 22.0), radius 9.0
    float2 d_circ = p - float2(20.0, 22.0);
    bool in_circle = dot(d_circ, d_circ) <= 81.0;
    // Shape B: Axis-aligned box centered at (45.0, 42.0), half-extents (9.0, 6.0)
    float2 d_box = abs(p - float2(45.0, 42.0));
    bool in_box = (d_box.x <= 9.0) && (d_box.y <= 6.0);
    return in_circle || in_box;
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 64 || tid.y >= 64) {
        return;
    }
    float2 p = float2(tid.xy);
    float2 invalid = float2(-1000.0, -1000.0);
    if (is_inside_occluder(p)) {
        gSeedOut[int2(tid.xy)] = float4(p, invalid);
    } else {
        gSeedOut[int2(tid.xy)] = float4(invalid, p);
    }
}
"#;

const JFA_STEP_CS: &str = r#"
cbuffer JfaParams : register(b0) {
    int gStep;
    int3 _pad;
};
Texture2D<float4> gSrc : register(t0);
RWTexture2D<float4> gDst : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 64 || tid.y >= 64) {
        return;
    }
    int2 p = int2(tid.xy);
    float2 pf = float2(p);
    float2 best_in = float2(-1000.0, -1000.0);
    float best_in_d2 = 1e20;
    float2 best_out = float2(-1000.0, -1000.0);
    float best_out_d2 = 1e20;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 q = p + int2(dx * gStep, dy * gStep);
            if (q.x >= 0 && q.x < 64 && q.y >= 0 && q.y < 64) {
                float4 s = gSrc.Load(int3(q, 0));
                if (s.x > -500.0) {
                    float2 d = pf - s.xy;
                    float d2 = dot(d, d);
                    if (d2 < best_in_d2) {
                        best_in_d2 = d2;
                        best_in = s.xy;
                    }
                }
                if (s.z > -500.0) {
                    float2 d = pf - s.zw;
                    float d2 = dot(d, d);
                    if (d2 < best_out_d2) {
                        best_out_d2 = d2;
                        best_out = s.zw;
                    }
                }
            }
        }
    }
    gDst[p] = float4(best_in, best_out);
}
"#;

const JFA_SDF_RESOLVE_CS: &str = r#"
Texture2D<float4> gJfaFinal : register(t0);
RWTexture2D<float> gSdfOut : register(u0);

bool is_inside_occluder(float2 p) {
    float2 d_circ = p - float2(20.0, 22.0);
    bool in_circle = dot(d_circ, d_circ) <= 81.0;
    float2 d_box = abs(p - float2(45.0, 42.0));
    bool in_box = (d_box.x <= 9.0) && (d_box.y <= 6.0);
    return in_circle || in_box;
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 64 || tid.y >= 64) {
        return;
    }
    int2 p = int2(tid.xy);
    float2 pf = float2(p);
    float4 s = gJfaFinal.Load(int3(p, 0));
    float sdf = 0.0;
    if (is_inside_occluder(pf)) {
        sdf = -length(pf - s.zw);
    } else {
        sdf = length(pf - s.xy);
    }
    gSdfOut[p] = sdf;
}
"#;

const JFA_SHADOW_CONTOUR_CS: &str = r#"
Texture2D<float> gSdf : register(t0);
RWTexture2D<float4> gFinalOut : register(u0);

float sample_sdf_bilinear(float2 p) {
    float2 cp = clamp(p, float2(0.0, 0.0), float2(63.0, 63.0));
    int2 p0 = int2(floor(cp));
    int2 p1 = min(p0 + int2(1, 1), int2(63, 63));
    float2 f = cp - float2(p0);
    float s00 = gSdf.Load(int3(p0.x, p0.y, 0));
    float s10 = gSdf.Load(int3(p1.x, p0.y, 0));
    float s01 = gSdf.Load(int3(p0.x, p1.y, 0));
    float s11 = gSdf.Load(int3(p1.x, p1.y, 0));
    float sx0 = lerp(s00, s10, f.x);
    float sx1 = lerp(s01, s11, f.x);
    return lerp(sx0, sx1, f.y);
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 64 || tid.y >= 64) {
        return;
    }
    int2 p = int2(tid.xy);
    float2 pf = float2(p);
    float sdf = gSdf.Load(int3(p, 0));

    float3 col;
    if (sdf < 0.0) {
        float depth_t = saturate(-sdf / 9.0);
        col = lerp(float3(0.24, 0.36, 0.56), float3(0.10, 0.16, 0.28), depth_t);
    } else {
        float2 light_pos = float2(6.0, 8.0);
        float2 to_light = light_pos - pf;
        float light_dist = max(0.001, length(to_light));
        float2 dir = to_light / light_dist;

        // Soft contact shadow via SDF sphere-assisted raymarch toward the 2D light.
        float shadow = 1.0;
        float t = 1.5;
        for (int i = 0; i < 16; ++i) {
            if (t >= light_dist - 0.5) {
                break;
            }
            float d = sample_sdf_bilinear(pf + dir * t);
            if (d <= 0.25) {
                shadow = 0.0;
                break;
            }
            shadow = min(shadow, saturate(4.0 * d / t));
            t += clamp(d, 0.75, 4.0);
        }
        float atten = 1.0 / (1.0 + 0.0005 * light_dist * light_dist);
        float3 base_paper = float3(0.92, 0.89, 0.82);
        col = base_paper * (0.28 + 0.72 * shadow * atten);

        // Anti-aliased distance isoline contours every 6.0 pixels.
        float period = 6.0;
        float dist_to_line = abs(frac(sdf / period + 0.5) - 0.5) * period;
        float contour = 1.0 - smoothstep(0.35, 1.15, dist_to_line);
        col = lerp(col, float3(0.12, 0.58, 0.68), contour * 0.65);
    }

    // Crisp anti-aliased shape silhouette boundary.
    float edge = 1.0 - smoothstep(0.4, 1.2, abs(sdf));
    col = lerp(col, float3(0.08, 0.10, 0.14), edge);

    gFinalOut[p] = float4(saturate(col), 1.0);
}
"#;

fn is_inside_occluder_cpu(x: f32, y: f32) -> bool {
    let dx = x - 20.0;
    let dy = y - 22.0;
    let in_circle = dx * dx + dy * dy <= 81.0;
    let in_box = (x - 45.0).abs() <= 9.0 && (y - 42.0).abs() <= 6.0;
    in_circle || in_box
}

fn cpu_jfa_and_render() -> (Vec<f32>, Vec<f32>, Vec<[u8; 4]>) {
    let n = (IMG_W * IMG_H) as usize;
    let mut cur = vec![[-1000.0f32; 4]; n];
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let fx = x as f32;
            let fy = y as f32;
            cur[(y * IMG_W + x) as usize] = if is_inside_occluder_cpu(fx, fy) {
                [fx, fy, -1000.0, -1000.0]
            } else {
                [-1000.0, -1000.0, fx, fy]
            };
        }
    }

    for step in [32i32, 16, 8, 4, 2, 1] {
        let mut next = vec![[-1000.0f32; 4]; n];
        for y in 0..IMG_H as i32 {
            for x in 0..IMG_W as i32 {
                let pf = [x as f32, y as f32];
                let mut best_in = [-1000.0f32, -1000.0];
                let mut best_in_d2 = 1e20f32;
                let mut best_out = [-1000.0f32, -1000.0];
                let mut best_out_d2 = 1e20f32;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let qx = x + dx * step;
                        let qy = y + dy * step;
                        if (0..IMG_W as i32).contains(&qx) && (0..IMG_H as i32).contains(&qy) {
                            let s = cur[(qy as u32 * IMG_W + qx as u32) as usize];
                            if s[0] > -500.0 {
                                let d0 = pf[0] - s[0];
                                let d1 = pf[1] - s[1];
                                let d2 = d0 * d0 + d1 * d1;
                                if d2 < best_in_d2 {
                                    best_in_d2 = d2;
                                    best_in = [s[0], s[1]];
                                }
                            }
                            if s[2] > -500.0 {
                                let d0 = pf[0] - s[2];
                                let d1 = pf[1] - s[3];
                                let d2 = d0 * d0 + d1 * d1;
                                if d2 < best_out_d2 {
                                    best_out_d2 = d2;
                                    best_out = [s[2], s[3]];
                                }
                            }
                        }
                    }
                }
                next[(y as u32 * IMG_W + x as u32) as usize] =
                    [best_in[0], best_in[1], best_out[0], best_out[1]];
            }
        }
        cur = next;
    }

    let mut jfa_sdf = vec![0.0f32; n];
    let mut exact_sdf = vec![0.0f32; n];
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let fx = x as f32;
            let fy = y as f32;
            let idx = (y * IMG_W + x) as usize;
            let inside = is_inside_occluder_cpu(fx, fy);
            let s = cur[idx];
            jfa_sdf[idx] = if inside {
                -((fx - s[2]).hypot(fy - s[3]))
            } else {
                (fx - s[0]).hypot(fy - s[1])
            };

            // Brute-force exact Euclidean SDF for ground-truth accuracy check.
            let mut min_d2 = 1e20f32;
            for qy in 0..IMG_H {
                for qx in 0..IMG_W {
                    if is_inside_occluder_cpu(qx as f32, qy as f32) != inside {
                        let d0 = fx - qx as f32;
                        let d1 = fy - qy as f32;
                        min_d2 = min_d2.min(d0 * d0 + d1 * d1);
                    }
                }
            }
            exact_sdf[idx] = if inside {
                -min_d2.sqrt()
            } else {
                min_d2.sqrt()
            };
        }
    }

    let sample_sdf_bilinear = |px: f32, py: f32| -> f32 {
        let cx = px.clamp(0.0, 63.0);
        let cy = py.clamp(0.0, 63.0);
        let x0 = cx.floor() as usize;
        let y0 = cy.floor() as usize;
        let x1 = (x0 + 1).min(63);
        let y1 = (y0 + 1).min(63);
        let fx = cx - x0 as f32;
        let fy = cy - y0 as f32;
        let s00 = jfa_sdf[y0 * IMG_W as usize + x0];
        let s10 = jfa_sdf[y0 * IMG_W as usize + x1];
        let s01 = jfa_sdf[y1 * IMG_W as usize + x0];
        let s11 = jfa_sdf[y1 * IMG_W as usize + x1];
        let sx0 = s00 + (s10 - s00) * fx;
        let sx1 = s01 + (s11 - s01) * fx;
        sx0 + (sx1 - sx0) * fy
    };

    let mut final_rgba = vec![[0u8; 4]; n];
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let fx = x as f32;
            let fy = y as f32;
            let idx = (y * IMG_W + x) as usize;
            let sdf = jfa_sdf[idx];
            let mut col = if sdf < 0.0 {
                let dt = (-sdf / 9.0).clamp(0.0, 1.0);
                [
                    0.24 + (0.10 - 0.24) * dt,
                    0.36 + (0.16 - 0.36) * dt,
                    0.56 + (0.28 - 0.56) * dt,
                ]
            } else {
                let tx = 6.0 - fx;
                let ty = 8.0 - fy;
                let light_dist = (tx * tx + ty * ty).sqrt().max(0.001);
                let dx = tx / light_dist;
                let dy = ty / light_dist;
                let mut shadow = 1.0f32;
                let mut t = 1.5f32;
                for _ in 0..16 {
                    if t >= light_dist - 0.5 {
                        break;
                    }
                    let d = sample_sdf_bilinear(fx + dx * t, fy + dy * t);
                    if d <= 0.25 {
                        shadow = 0.0;
                        break;
                    }
                    shadow = shadow.min((4.0 * d / t).clamp(0.0, 1.0));
                    t += d.clamp(0.75, 4.0);
                }
                let atten = 1.0 / (1.0 + 0.0005 * light_dist * light_dist);
                let lit = 0.28 + 0.72 * shadow * atten;
                let mut c = [0.92 * lit, 0.89 * lit, 0.82 * lit];
                let period = 6.0f32;
                let frac_v = (sdf / period + 0.5).rem_euclid(1.0);
                let dist_to_line = (frac_v - 0.5).abs() * period;
                let contour = 1.0 - smoothstep_cpu(0.35, 1.15, dist_to_line);
                let w = contour * 0.65;
                c[0] += (0.12 - c[0]) * w;
                c[1] += (0.58 - c[1]) * w;
                c[2] += (0.68 - c[2]) * w;
                c
            };
            let edge = 1.0 - smoothstep_cpu(0.4, 1.2, sdf.abs());
            col[0] += (0.08 - col[0]) * edge;
            col[1] += (0.10 - col[1]) * edge;
            col[2] += (0.14 - col[2]) * edge;
            final_rgba[idx] = [
                quantize_unorm8(col[0]),
                quantize_unorm8(col[1]),
                quantize_unorm8(col[2]),
                255,
            ];
        }
    }
    (jfa_sdf, exact_sdf, final_rgba)
}

#[test]
fn entry815_jump_flood_2d_sdf_soft_shadows_and_contour_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("jfa_sdf") else {
        return;
    };

    let (seed_spv, seed_b) = compile_hlsl_stage(
        "e815_jfa_seed.hlsl",
        JFA_SEED_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (step_spv, step_b) = compile_hlsl_stage(
        "e815_jfa_step.hlsl",
        JFA_STEP_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (resolve_spv, resolve_b) = compile_hlsl_stage(
        "e815_jfa_sdf_resolve.hlsl",
        JFA_SDF_RESOLVE_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (render_spv, render_b) = compile_hlsl_stage(
        "e815_jfa_shadow_contour.hlsl",
        JFA_SHADOW_CONTOUR_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );

    let (cpu_jfa_sdf, cpu_exact_sdf, cpu_final) = cpu_jfa_and_render();

    // 6 step sizes packed at 256-byte aligned CB offsets.
    let steps: [i32; 6] = [32, 16, 8, 4, 2, 1];
    let mut cb_bytes = vec![0u8; 6 * 256];
    for (i, &s) in steps.iter().enumerate() {
        cb_bytes[i * 256..i * 256 + 4].copy_from_slice(&s.to_le_bytes());
    }

    let sdf_pitch = aligned_pitch(IMG_W * 4);
    let sdf_bytes = u64::from(sdf_pitch) * u64::from(IMG_H);
    let final_pitch = aligned_pitch(IMG_W * 4);
    let final_bytes = u64::from(final_pitch) * u64::from(IMG_H);

    const ID_CB: u64 = 815_301;
    const ID_JFA_A: u64 = 815_302;
    const ID_JFA_B: u64 = 815_303;
    const ID_SDF_TEX: u64 = 815_304;
    const ID_FINAL_TEX: u64 = 815_305;
    const ID_RB_SDF: u64 = 815_306;
    const ID_RB_FINAL: u64 = 815_307;

    const PSO_SEED: u64 = 815_350;
    const PSO_STEP: u64 = 815_351;
    const PSO_RESOLVE: u64 = 815_352;
    const PSO_RENDER: u64 = 815_353;

    let resources = [
        make_buffer_spec(ID_CB, cb_bytes.len() as u64, true, false),
        make_tex2d_spec(
            ID_JFA_A,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            ID_JFA_B,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            ID_SDF_TEX,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R32_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            ID_FINAL_TEX,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_buffer_spec(ID_RB_SDF, sdf_bytes, false, true),
        make_buffer_spec(ID_RB_FINAL, final_bytes, false, true),
    ];

    let cmp_psos = [
        D3d12ExecComputePsoSpec {
            id: PSO_SEED,
            cs_spirv: seed_spv,
            bindings: seed_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_STEP,
            cs_spirv: step_spv,
            bindings: step_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_RESOLVE,
            cs_spirv: resolve_spv,
            bindings: resolve_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_RENDER,
            cs_spirv: render_spv,
            bindings: render_b.clone(),
        },
    ];

    let b_seed_out = find_binding(&seed_b, &[10], 0);
    let b_step_cb = find_binding(&step_b, &[0], 0);
    let b_step_src = find_binding(&step_b, &[1], 0);
    let b_step_dst = find_binding(&step_b, &[10], 0);
    let b_res_src = find_binding(&resolve_b, &[1], 0);
    let b_res_out = find_binding(&resolve_b, &[10], 0);
    let b_ren_sdf = find_binding(&render_b, &[1], 0);
    let b_ren_out = find_binding(&render_b, &[10], 0);

    let mut cmds = vec![
        // Pass 1: Seed 2D occluder coordinates into ID_JFA_A.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_SEED,
            bindings: vec![tex2d_uav_slot(
                b_seed_out,
                SHADER_STAGE_COMPUTE_BIT,
                ID_JFA_A,
            )],
            x: IMG_W / 8,
            y: IMG_H / 8,
            z: 1,
        },
        uav_barrier_cmd(ID_JFA_A),
        barrier_cmd(
            ID_JFA_A,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
    ];

    // Passes 2..7: 6 ping-pong JFA steps (32, 16, 8, 4, 2, 1).
    let mut src_id = ID_JFA_A;
    let mut dst_id = ID_JFA_B;
    for i in 0..steps.len() {
        if i > 0 {
            cmds.push(barrier_cmd(
                dst_id,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ));
        }
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_STEP,
            bindings: vec![
                ubo_slot(
                    b_step_cb,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_CB,
                    (i * 256) as u64,
                    256,
                ),
                tex2d_srv_slot(
                    b_step_src,
                    SHADER_STAGE_COMPUTE_BIT,
                    src_id,
                    DXGI_FORMAT_R32G32B32A32_FLOAT,
                ),
                tex2d_uav_slot(b_step_dst, SHADER_STAGE_COMPUTE_BIT, dst_id),
            ],
            x: IMG_W / 8,
            y: IMG_H / 8,
            z: 1,
        });
        cmds.push(uav_barrier_cmd(dst_id));
        cmds.push(barrier_cmd(
            dst_id,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ));
        std::mem::swap(&mut src_id, &mut dst_id);
    }
    // After 6 steps (even count), final JFA result is in src_id == ID_JFA_A.
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: PSO_RESOLVE,
        bindings: vec![
            tex2d_srv_slot(
                b_res_src,
                SHADER_STAGE_COMPUTE_BIT,
                src_id,
                DXGI_FORMAT_R32G32B32A32_FLOAT,
            ),
            tex2d_uav_slot(b_res_out, SHADER_STAGE_COMPUTE_BIT, ID_SDF_TEX),
        ],
        x: IMG_W / 8,
        y: IMG_H / 8,
        z: 1,
    });
    cmds.push(uav_barrier_cmd(ID_SDF_TEX));
    cmds.push(barrier_cmd(
        ID_SDF_TEX,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    ));
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: PSO_RENDER,
        bindings: vec![
            tex2d_srv_slot(
                b_ren_sdf,
                SHADER_STAGE_COMPUTE_BIT,
                ID_SDF_TEX,
                DXGI_FORMAT_R32_FLOAT,
            ),
            tex2d_uav_slot(b_ren_out, SHADER_STAGE_COMPUTE_BIT, ID_FINAL_TEX),
        ],
        x: IMG_W / 8,
        y: IMG_H / 8,
        z: 1,
    });
    cmds.push(barrier_cmd(
        ID_SDF_TEX,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(barrier_cmd(
        ID_FINAL_TEX,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: ID_RB_SDF,
        dst_offset: 0,
        row_pitch: sdf_pitch,
        width: IMG_W,
        height: IMG_H,
        src_tex_id: ID_SDF_TEX,
        src_mip: 0,
        src_array_slice: 0,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: ID_RB_FINAL,
        dst_offset: 0,
        row_pitch: final_pitch,
        width: IMG_W,
        height: IMG_H,
        src_tex_id: ID_FINAL_TEX,
        src_mip: 0,
        src_array_slice: 0,
    });

    let batch = exec
        .execute_batch(
            &resources,
            &[(ID_CB, cb_bytes.as_slice())],
            &[
                (ID_RB_SDF, sdf_bytes as usize),
                (ID_RB_FINAL, final_bytes as usize),
            ],
            &[],
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("jfa sdf execute_batch");

    let gpu_sdf_bytes = find_rb(&batch.readback_buffers, ID_RB_SDF);
    let gpu_final_bytes = find_rb(&batch.readback_buffers, ID_RB_FINAL);

    let mut max_jfa_oracle_err = 0.0f32;
    let mut max_exact_euclid_err = 0.0f32;
    let mut sum_exact_euclid_err = 0.0f64;
    let mut interior_count = 0u32;
    let mut exterior_count = 0u32;

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let idx = (y * IMG_W + x) as usize;
            let g_sdf = read_f32_tex(gpu_sdf_bytes, sdf_pitch, x, y);
            let e_jfa = cpu_jfa_sdf[idx];
            let e_exact = cpu_exact_sdf[idx];
            if g_sdf < 0.0 {
                interior_count += 1;
            } else {
                exterior_count += 1;
            }
            max_jfa_oracle_err = max_jfa_oracle_err.max((g_sdf - e_jfa).abs());
            let euclid_err = (g_sdf - e_exact).abs();
            max_exact_euclid_err = max_exact_euclid_err.max(euclid_err);
            sum_exact_euclid_err += f64::from(euclid_err);
        }
    }
    let mean_euclid_err = sum_exact_euclid_err / f64::from(IMG_W * IMG_H);

    let mut exact_px = 0u32;
    let mut max_lsb_err = 0u8;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let g = read_rgba8(gpu_final_bytes, final_pitch, x, y);
            let e = cpu_final[(y * IMG_W + x) as usize];
            if g == e {
                exact_px += 1;
            }
            for ch in 0..4 {
                let diff = g[ch].abs_diff(e[ch]);
                max_lsb_err = max_lsb_err.max(diff);
                assert!(
                    diff <= 2,
                    "jfa_sdf pixel ({x},{y}) ch={ch} mismatch: gpu={g:?} cpu={e:?}"
                );
            }
        }
    }

    // Verify soft contact shadow behind circle (light at (6,8), circle at (20,22) r=9):
    // Pixel (32, 34) lies directly in the circle's umbra; pixel (10, 12) is directly lit.
    let lit_px = read_rgba8(gpu_final_bytes, final_pitch, 10, 12);
    let umbra_px = read_rgba8(gpu_final_bytes, final_pitch, 32, 34);
    let lit_luma = u32::from(lit_px[0]) + u32::from(lit_px[1]) + u32::from(lit_px[2]);
    let umbra_luma = u32::from(umbra_px[0]) + u32::from(umbra_px[1]) + u32::from(umbra_px[2]);

    eprintln!(
        "[entry815 jfa_sdf] adapter=`{}` inside={interior_count} outside={exterior_count} max_jfa_err={max_jfa_oracle_err:.6} mean_euclid_err={mean_euclid_err:.5} max_euclid_err={max_exact_euclid_err:.4} lit_px={lit_px:?} umbra_px={umbra_px:?} pixels=4096/4096 exact={exact_px} max_lsb_err={max_lsb_err}",
        caps.device_name,
    );

    assert!(
        interior_count > 400 && exterior_count > 3000,
        "unexpected SDF sign split: inside={interior_count} outside={exterior_count}"
    );
    assert!(
        max_jfa_oracle_err < 1e-4,
        "GPU JFA SDF diverged from CPU JFA oracle: max_err={max_jfa_oracle_err}"
    );
    assert!(
        mean_euclid_err < 0.05 && max_exact_euclid_err < 1.0,
        "JFA SDF accuracy against exact Euclidean SDF out of bounds: mean={mean_euclid_err:.5} max={max_exact_euclid_err:.4}"
    );
    assert!(
        lit_luma > umbra_luma + 150,
        "expected soft contact shadow darkening behind circle: lit={lit_px:?} umbra={umbra_px:?}"
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            ID_CB,
            ID_JFA_A,
            ID_JFA_B,
            ID_SDF_TEX,
            ID_FINAL_TEX,
            ID_RB_SDF,
            ID_RB_FINAL,
        ],
        "jfa_sdf",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
