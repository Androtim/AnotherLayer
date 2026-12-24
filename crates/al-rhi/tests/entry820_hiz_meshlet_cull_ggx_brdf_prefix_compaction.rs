//! Entry #820: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//!
//! 1. **Hi-Z Depth Pyramid + Meshlet/Cluster Occlusion Culling + Count-Buffered Indirect Draw
//!    (`entry820_hiz_depth_pyramid_meshlet_occlusion_cull_and_indirect_draw_dual_adapter`):**
//!    - Graphics Pass 1 (`vs_5_0` depth-only) renders two solid occluders (a left wall at `z=0.25`
//!      and an upper-right pillar at `z=0.35`) into a `64x64` `D32_FLOAT` depth buffer.
//!    - Compute Pass 2 (`cs_5_0`) copies the `D32_FLOAT` depth buffer into mip 0 of a 7-level
//!      `64x64` `R32_FLOAT` Hi-Z pyramid (`64x64` down to `1x1`), and Compute Passes 3..8 build
//!      conservative `max` mip levels 1..6 via `RWTexture2D<float>` with explicit UAV barriers.
//!    - Compute Pass 9 (`cs_5_0`) tests 32 meshlet clusters (8 out-of-frustum, 10 Hi-Z occluded
//!      behind the wall/pillar, 6 in front of occluders, 8 in open unoccluded space) against
//!      frustum bounds and the Hi-Z pyramid using `SampleLevel`, compacting surviving
//!      `DrawIndexedArguments` and an atomic draw count.
//!    - Graphics Pass 10 (`vs_5_0` + `ps_5_0`) draws surviving clusters via count-buffered
//!      `DrawIndexedIndirect` (`count_buf_id`) against the existing depth buffer, verifying
//!      Hi-Z pyramid accuracy, exact 14/32 survival count & mask, `4096/4096` pixels against the
//!      CPU reference oracle, and zero-leak teardown.
//!
//! 2. **GGX Split-Sum BRDF LUT (`R16G16_FLOAT`) + 4-Level Prefiltered Roughness Mips + PBR Floor
//!    (`entry820_ggx_brdf_lut_prefiltered_roughness_mips_and_pbr_floor_dual_adapter`):**
//!    - Compute Pass 1 (`cs_5_0`) integrates a `64x64` 2D GGX split-sum BRDF LUT (`R16G16_FLOAT`)
//!      via 32-sample Hammersley quasi-Monte Carlo importance sampling with Smith-GGX geometry.
//!    - Compute Passes 2..5 (`cs_5_0`) generate a 4-level prefiltered specular radiance mip chain
//!      (`64x64`, `32x32`, `16x16`, `8x8` `R16G16B16A16_FLOAT`) from a lit HDR environment map
//!      using weighted roughness convolution across mip levels.
//!    - Graphics Pass 6 (`vs_5_0` + `ps_5_0`) renders a `64x64` roughness/metallic gradient PBR
//!      floor sampling the BRDF LUT and `SampleLevel` roughness mip chain with Schlick Fresnel
//!      and ACES tonemapping. Verifies BRDF LUT accuracy, monotonic mip peak energy falloff,
//!      `4096/4096` pixels against the CPU oracle, and zero-leak teardown.
//!
//! 3. **GPU `groupshared` Parallel Exclusive Prefix Sum Stream Compaction + Indirect Soft Particles
//!    (`entry820_gpu_prefix_sum_stream_compaction_and_indirect_particles_dual_adapter`):**
//!    - Compute Pass 1 (`cs_5_0`, `[numthreads(256, 1, 1)]`, 4 workgroups) runs a Blelloch
//!      `groupshared` parallel exclusive prefix sum over 1,024 mixed alive/dead particles,
//!      emitting per-element local offsets and per-block totals.
//!    - Compute Pass 2 (`cs_5_0`, `[numthreads(4, 1, 1)]`) scans the 4 block totals in
//!      `groupshared` memory and writes the `DrawInstanced` indirect argument buffer
//!      `(vertexCount=6, instanceCount=live_count, startVertex=0, startInstance=0)`.
//!    - Compute Pass 3 (`cs_5_0`) scatters surviving particles in exact input order into a dense
//!      instance buffer.
//!    - Graphics Pass 4 (`vs_5_0` + `ps_5_0`) executes `DrawIndirect` with additive alpha blending
//!      (`SRC_ALPHA + ONE`) to render radial soft particle quads into `64x64` `R8G8B8A8_UNORM`.
//!      Verifies exact compacted count, strict order preservation, `4096/4096` blended pixels
//!      against the CPU oracle, and zero-leak teardown.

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
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R16G16_FLOAT: u32 = 34;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_SRC_ALPHA: u32 = 5;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_LESS_EQUAL: u32 = 4;

const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT: u32 = 0x0000_0200;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

const IMG_W: u32 = 64;
const IMG_H: u32 = 64;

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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry820")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry820_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry820 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry820] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} draw_indirect_count={}",
        caps.device_name, caps.vendor_id, caps.device_id, caps.draw_indirect_count,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry820 skip] {label}: executor init failed ({e:?})");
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

fn read_rg16f_tex(bytes: &[u8], pitch: u32, x: u32, y: u32) -> [f32; 2] {
    let off = (y * pitch + x * 4) as usize;
    [
        f16_bits_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]])),
        f16_bits_to_f32(u16::from_le_bytes([bytes[off + 2], bytes[off + 3]])),
    ]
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

fn read_u32_le(bytes: &[u8], idx: usize) -> u32 {
    let off = idx * 4;
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_f32_le(bytes: &[u8], idx: usize) -> f32 {
    let off = idx * 4;
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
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
        "[entry820 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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
// Test 1: Hi-Z Depth Pyramid + Meshlet Occlusion Culling + Count-Buffered Indirect Draw
// ============================================================================

const HIZ_MIPS: u32 = 7; // 64, 32, 16, 8, 4, 2, 1
const NUM_CLUSTERS: u32 = 32;

const HIZ_OCCLUDER_VS: &str = r#"
struct VsIn {
    float3 pos : POSITION;
    float3 col : COLOR;
};
float4 main(VsIn input) : SV_Position {
    return float4(input.pos, 1.0);
}
"#;

const HIZ_COPY_MIP0_CS: &str = r#"
Texture2D<float> gDepth : register(t0);
RWTexture2D<float> gHiZMip0 : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 64 || tid.y >= 64) {
        return;
    }
    gHiZMip0[int2(tid.xy)] = gDepth.Load(int3(tid.xy, 0));
}
"#;

const HIZ_DOWNSAMPLE_CS: &str = r#"
cbuffer HiZParams : register(b0) {
    uint dst_w;
    uint dst_h;
    uint pad0;
    uint pad1;
};
RWTexture2D<float> gSrcMip : register(u0);
RWTexture2D<float> gDstMip : register(u1);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= dst_w || tid.y >= dst_h) {
        return;
    }
    int2 base = int2(tid.xy) * 2;
    float d00 = gSrcMip[base + int2(0, 0)];
    float d10 = gSrcMip[base + int2(1, 0)];
    float d01 = gSrcMip[base + int2(0, 1)];
    float d11 = gSrcMip[base + int2(1, 1)];
    gDstMip[int2(tid.xy)] = max(max(d00, d10), max(d01, d11));
}
"#;

const HIZ_MESHLET_CULL_CS: &str = r#"
struct ClusterDesc {
    float4 ndc_bounds;  // x0, y0, x1, y1
    float4 depth_pad;   // x = min_z, y = max_z, z = 0, w = 0
    uint4 draw_params;  // x = index_count, y = first_index, z = base_vertex, w = cluster_id
};

StructuredBuffer<ClusterDesc> gClusters : register(t0);
Texture2D<float> gHiZ : register(t1);
SamplerState gPointClamp : register(s0);
RWStructuredBuffer<uint> gDrawCount : register(u0);
RWStructuredBuffer<uint> gIndirectArgs : register(u1);
RWStructuredBuffer<uint> gSurvivedMask : register(u2);

[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= 32) {
        return;
    }
    ClusterDesc c = gClusters[idx];
    float x0 = c.ndc_bounds.x;
    float y0 = c.ndc_bounds.y;
    float x1 = c.ndc_bounds.z;
    float y1 = c.ndc_bounds.w;
    float min_z = c.depth_pad.x;

    bool in_frustum = (x1 >= -1.0) && (x0 <= 1.0) && (y1 >= -1.0) && (y0 <= 1.0)
                   && (min_z >= 0.0) && (min_z <= 1.0);
    if (!in_frustum) {
        gSurvivedMask[idx] = 0;
        return;
    }

    float u0 = saturate(x0 * 0.5 + 0.5);
    float u1 = saturate(x1 * 0.5 + 0.5);
    float v0 = saturate(0.5 - y1 * 0.5);
    float v1 = saturate(0.5 - y0 * 0.5);

    float span_px = max((u1 - u0) * 64.0, (v1 - v0) * 64.0);
    float mip = clamp(ceil(log2(max(span_px, 1.0))), 0.0, 6.0);

    float z00 = gHiZ.SampleLevel(gPointClamp, float2(u0, v0), mip);
    float z10 = gHiZ.SampleLevel(gPointClamp, float2(u1, v0), mip);
    float z01 = gHiZ.SampleLevel(gPointClamp, float2(u0, v1), mip);
    float z11 = gHiZ.SampleLevel(gPointClamp, float2(u1, v1), mip);
    float hiz_max = max(max(z00, z10), max(z01, z11));

    if (min_z <= hiz_max + 0.0005) {
        uint slot = 0;
        InterlockedAdd(gDrawCount[0], 1, slot);
        uint base = slot * 5;
        gIndirectArgs[base + 0] = c.draw_params.x; // IndexCountPerInstance
        gIndirectArgs[base + 1] = 1;               // InstanceCount
        gIndirectArgs[base + 2] = c.draw_params.y; // StartIndexLocation
        gIndirectArgs[base + 3] = c.draw_params.z; // BaseVertexLocation
        gIndirectArgs[base + 4] = c.draw_params.w; // StartInstanceLocation
        gSurvivedMask[idx] = 1;
    } else {
        gSurvivedMask[idx] = 0;
    }
}
"#;

const HIZ_CLUSTER_VS: &str = r#"
struct VsIn {
    float3 pos : POSITION;
    float3 col : COLOR;
};
struct VsOut {
    float4 pos : SV_Position;
    float3 col : COLOR;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos, 1.0);
    o.col = input.col;
    return o;
}
"#;

const HIZ_CLUSTER_PS: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float3 col : COLOR;
};
float4 main(PsIn input) : SV_Target {
    return float4(input.col, 1.0);
}
"#;

#[derive(Clone, Copy)]
struct QuadSpec {
    rect: [f32; 4], // x0, y0, x1, y1 in NDC
    z: f32,
    col: [f32; 3],
}

fn push_indexed_quad(
    verts: &mut Vec<f32>,
    indices: &mut Vec<u32>,
    rect: [f32; 4],
    z: f32,
    col: [f32; 3],
) -> (u32, u32, i32) {
    let base_vertex = (verts.len() / 6) as i32;
    let first_index = indices.len() as u32;
    let [x0, y0, x1, y1] = rect;
    let corners = [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]];
    for c in corners {
        verts.extend_from_slice(&[c[0], c[1], c[2], col[0], col[1], col[2]]);
    }
    indices.extend_from_slice(&[0, 1, 2, 0, 2, 3]);
    (6, first_index, base_vertex)
}

#[test]
fn entry820_hiz_depth_pyramid_meshlet_occlusion_cull_and_indirect_draw_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("hiz_meshlet_cull") else {
        return;
    };

    let (occl_vs_spv, occl_vs_b) = compile_hlsl_stage(
        "hiz_occl_vs.hlsl",
        HIZ_OCCLUDER_VS,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (copy_spv, copy_b) = compile_hlsl_stage(
        "hiz_copy_mip0_cs.hlsl",
        HIZ_COPY_MIP0_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (down_spv, down_b) = compile_hlsl_stage(
        "hiz_downsample_cs.hlsl",
        HIZ_DOWNSAMPLE_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (cull_spv, cull_b) = compile_hlsl_stage(
        "hiz_meshlet_cull_cs.hlsl",
        HIZ_MESHLET_CULL_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (cl_vs_spv, cl_vs_b) = compile_hlsl_stage(
        "hiz_cluster_vs.hlsl",
        HIZ_CLUSTER_VS,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (cl_ps_spv, cl_ps_b) = compile_hlsl_stage(
        "hiz_cluster_ps.hlsl",
        HIZ_CLUSTER_PS,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let cl_gfx_b = merge_bindings(&[&cl_vs_b, &cl_ps_b]);

    // Two solid occluders aligned on exact pixel boundaries (multiples of 1/32 NDC = 1 px):
    // Left wall: x in [-0.875, 0.000] (cols 4..32), y in [-0.750, 0.750] (rows 8..56), z = 0.25
    // Upper-right pillar: x in [0.250, 0.750] (cols 40..56), y in [0.125, 0.750] (rows 8..28), z = 0.35
    let occluders = [
        QuadSpec {
            rect: [-0.875, -0.750, 0.000, 0.750],
            z: 0.25,
            col: [0.30, 0.33, 0.38],
        },
        QuadSpec {
            rect: [0.250, 0.125, 0.750, 0.750],
            z: 0.35,
            col: [0.36, 0.39, 0.44],
        },
    ];

    // 32 meshlet clusters:
    //  0..8  : Out of frustum (culled by frustum)
    //  8..18 : Strictly behind left wall or upper-right pillar (culled by Hi-Z)
    // 18..24 : In front of left wall or upper-right pillar (survive!)
    // 24..32 : In open unoccluded lower-right / outer border (survive!)
    let mut cluster_quads = Vec::<QuadSpec>::with_capacity(NUM_CLUSTERS as usize);
    // Group A: 8 frustum-culled
    let frustum_out = [
        ([-1.60, -0.20, -1.20, 0.20], 0.50),
        ([1.20, -0.20, 1.60, 0.20], 0.50),
        ([-0.20, 1.20, 0.20, 1.50], 0.50),
        ([-0.20, -1.50, 0.20, -1.20], 0.50),
        ([-0.30, -0.30, 0.30, 0.30], -0.20),
        ([-0.30, -0.30, 0.30, 0.30], 1.25),
        ([1.35, 1.35, 1.75, 1.75], 0.40),
        ([-1.75, -1.75, -1.35, -1.35], 0.40),
    ];
    for &(r, z) in &frustum_out {
        cluster_quads.push(QuadSpec {
            rect: r,
            z,
            col: [1.0, 0.0, 1.0],
        });
    }
    // Group B: 10 Hi-Z occluded (6 behind left wall z=0.25, 4 behind upper-right pillar z=0.35)
    // Kept strictly inside the occluder interiors so even coarse Hi-Z mips remain <= occluder z.
    let hiz_occluded = [
        ([-0.750, -0.500, -0.625, -0.375], 0.60),
        ([-0.625, -0.250, -0.500, -0.125], 0.55),
        ([-0.500, 0.000, -0.375, 0.125], 0.70),
        ([-0.375, 0.250, -0.250, 0.375], 0.50),
        ([-0.750, 0.250, -0.625, 0.375], 0.80),
        ([-0.375, -0.500, -0.250, -0.375], 0.65),
        ([0.375, 0.250, 0.500, 0.375], 0.75),
        ([0.500, 0.375, 0.625, 0.500], 0.60),
        ([0.375, 0.500, 0.500, 0.625], 0.85),
        ([0.500, 0.250, 0.625, 0.375], 0.70),
    ];
    for &(r, z) in &hiz_occluded {
        cluster_quads.push(QuadSpec {
            rect: r,
            z,
            col: [0.95, 0.10, 0.10],
        });
    }
    // Group C: 6 in front of occluders (survive Hi-Z AND depth test)
    let front_survivors = [
        ([-0.750, 0.375, -0.500, 0.625], 0.12, [0.95, 0.30, 0.20]),
        ([-0.4375, 0.375, -0.1875, 0.625], 0.15, [0.95, 0.60, 0.18]),
        ([-0.750, -0.125, -0.500, 0.125], 0.14, [0.22, 0.88, 0.42]),
        (
            [-0.4375, -0.5625, -0.1875, -0.3125],
            0.18,
            [0.18, 0.72, 0.94],
        ),
        ([0.3125, 0.4375, 0.5625, 0.6875], 0.20, [0.92, 0.84, 0.22]),
        ([0.4375, 0.1875, 0.6875, 0.375], 0.22, [0.85, 0.35, 0.92]),
    ];
    for &(r, z, col) in &front_survivors {
        cluster_quads.push(QuadSpec { rect: r, z, col });
    }
    // Group D: 8 in open unoccluded lower-right region (survive!)
    let open_survivors = [
        ([0.125, -0.125, 0.3125, 0.000], 0.50, [0.25, 0.85, 0.78]),
        ([0.375, -0.125, 0.5625, 0.000], 0.52, [0.30, 0.65, 0.95]),
        ([0.625, -0.125, 0.8125, 0.000], 0.54, [0.45, 0.50, 0.96]),
        ([0.125, -0.4375, 0.3125, -0.250], 0.56, [0.65, 0.88, 0.28]),
        ([0.375, -0.4375, 0.5625, -0.250], 0.58, [0.94, 0.76, 0.26]),
        ([0.625, -0.4375, 0.8125, -0.250], 0.60, [0.96, 0.52, 0.30]),
        ([0.125, -0.750, 0.4375, -0.5625], 0.62, [0.90, 0.36, 0.58]),
        ([0.500, -0.750, 0.8125, -0.5625], 0.64, [0.62, 0.42, 0.92]),
    ];
    for &(r, z, col) in &open_survivors {
        cluster_quads.push(QuadSpec { rect: r, z, col });
    }
    assert_eq!(cluster_quads.len(), NUM_CLUSTERS as usize);

    // Build shared VB/IB: occluders first, then the 32 clusters.
    let mut verts = Vec::<f32>::new();
    let mut indices = Vec::<u32>::new();
    let mut occl_draws = Vec::new();
    for o in &occluders {
        occl_draws.push(push_indexed_quad(
            &mut verts,
            &mut indices,
            o.rect,
            o.z,
            o.col,
        ));
    }
    let mut cluster_bytes = Vec::with_capacity(NUM_CLUSTERS as usize * 48);
    for (idx, q) in cluster_quads.iter().enumerate() {
        let (ic, fi, bv) = push_indexed_quad(&mut verts, &mut indices, q.rect, q.z, q.col);
        for f in [
            q.rect[0], q.rect[1], q.rect[2], q.rect[3], q.z, q.z, 0.0, 0.0,
        ] {
            cluster_bytes.extend_from_slice(&f.to_le_bytes());
        }
        cluster_bytes.extend_from_slice(&ic.to_le_bytes());
        cluster_bytes.extend_from_slice(&fi.to_le_bytes());
        cluster_bytes.extend_from_slice(&(bv as u32).to_le_bytes());
        cluster_bytes.extend_from_slice(&(idx as u32).to_le_bytes());
    }
    let vb_bytes: Vec<u8> = verts.iter().flat_map(|f| f.to_le_bytes()).collect();
    let ib_bytes: Vec<u8> = indices.iter().flat_map(|u| u.to_le_bytes()).collect();

    // Constant buffer with 6 256-byte slices for Hi-Z mip levels 1..=6.
    let mut down_cb_bytes = vec![0u8; 6 * 256];
    for m in 1..HIZ_MIPS {
        let w = IMG_W >> m;
        let h = IMG_H >> m;
        let off = ((m - 1) * 256) as usize;
        down_cb_bytes[off..off + 4].copy_from_slice(&w.to_le_bytes());
        down_cb_bytes[off + 4..off + 8].copy_from_slice(&h.to_le_bytes());
    }

    // CPU reference oracle: depth prepass, conservative MAX Hi-Z pyramid, cluster cull, main draw.
    let mut cpu_depth = vec![1.0f32; (IMG_W * IMG_H) as usize];
    for o in &occluders {
        for y in 0..IMG_H {
            for x in 0..IMG_W {
                let ndc_x = ((x as f32 + 0.5) / IMG_W as f32) * 2.0 - 1.0;
                let ndc_y = 1.0 - ((y as f32 + 0.5) / IMG_H as f32) * 2.0;
                if ndc_x >= o.rect[0]
                    && ndc_x <= o.rect[2]
                    && ndc_y >= o.rect[1]
                    && ndc_y <= o.rect[3]
                    && o.z < cpu_depth[(y * IMG_W + x) as usize]
                {
                    cpu_depth[(y * IMG_W + x) as usize] = o.z;
                }
            }
        }
    }

    let mut cpu_hiz: Vec<Vec<f32>> = Vec::with_capacity(HIZ_MIPS as usize);
    cpu_hiz.push(cpu_depth.clone());
    for m in 1..HIZ_MIPS {
        let prev = &cpu_hiz[(m - 1) as usize];
        let pw = (IMG_W >> (m - 1)) as usize;
        let w = (IMG_W >> m) as usize;
        let h = (IMG_H >> m) as usize;
        let mut level = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let d00 = prev[(2 * y) * pw + (2 * x)];
                let d10 = prev[(2 * y) * pw + (2 * x + 1)];
                let d01 = prev[(2 * y + 1) * pw + (2 * x)];
                let d11 = prev[(2 * y + 1) * pw + (2 * x + 1)];
                level[y * w + x] = d00.max(d10).max(d01.max(d11));
            }
        }
        cpu_hiz.push(level);
    }

    let sample_hiz_cpu = |u: f32, v: f32, mip: usize| -> f32 {
        let dim = (IMG_W >> mip) as usize;
        let ix =
            ((u.clamp(0.0, 1.0) * dim as f32).floor() as isize).clamp(0, dim as isize - 1) as usize;
        let iy =
            ((v.clamp(0.0, 1.0) * dim as f32).floor() as isize).clamp(0, dim as isize - 1) as usize;
        cpu_hiz[mip][iy * dim + ix]
    };

    let mut cpu_survived = vec![0u32; NUM_CLUSTERS as usize];
    let mut cpu_surviving_count = 0u32;
    for (idx, q) in cluster_quads.iter().enumerate() {
        let [x0, y0, x1, y1] = q.rect;
        let in_frustum =
            x1 >= -1.0 && x0 <= 1.0 && y1 >= -1.0 && y0 <= 1.0 && q.z >= 0.0 && q.z <= 1.0;
        if !in_frustum {
            continue;
        }
        let u0 = (x0 * 0.5 + 0.5).clamp(0.0, 1.0);
        let u1 = (x1 * 0.5 + 0.5).clamp(0.0, 1.0);
        let v0 = (0.5 - y1 * 0.5).clamp(0.0, 1.0);
        let v1 = (0.5 - y0 * 0.5).clamp(0.0, 1.0);
        let span_px = ((u1 - u0) * 64.0).max((v1 - v0) * 64.0);
        let mip = span_px.max(1.0).log2().ceil().clamp(0.0, 6.0) as usize;
        let z00 = sample_hiz_cpu(u0, v0, mip);
        let z10 = sample_hiz_cpu(u1, v0, mip);
        let z01 = sample_hiz_cpu(u0, v1, mip);
        let z11 = sample_hiz_cpu(u1, v1, mip);
        let hiz_max = z00.max(z10).max(z01.max(z11));
        if q.z <= hiz_max + 0.0005 {
            cpu_survived[idx] = 1;
            cpu_surviving_count += 1;
        }
    }
    assert_eq!(cpu_surviving_count, 14, "expected 14/32 surviving clusters");

    let clear_bg = [14u8, 18, 26, 255];
    let mut cpu_color = vec![clear_bg; (IMG_W * IMG_H) as usize];
    let mut cpu_main_depth = cpu_depth.clone();
    for (idx, q) in cluster_quads.iter().enumerate() {
        if cpu_survived[idx] == 0 {
            continue;
        }
        for y in 0..IMG_H {
            for x in 0..IMG_W {
                let ndc_x = ((x as f32 + 0.5) / IMG_W as f32) * 2.0 - 1.0;
                let ndc_y = 1.0 - ((y as f32 + 0.5) / IMG_H as f32) * 2.0;
                if ndc_x >= q.rect[0]
                    && ndc_x <= q.rect[2]
                    && ndc_y >= q.rect[1]
                    && ndc_y <= q.rect[3]
                    && q.z <= cpu_main_depth[(y * IMG_W + x) as usize]
                {
                    cpu_main_depth[(y * IMG_W + x) as usize] = q.z;
                    cpu_color[(y * IMG_W + x) as usize] = [
                        quantize_unorm8(q.col[0]),
                        quantize_unorm8(q.col[1]),
                        quantize_unorm8(q.col[2]),
                        255,
                    ];
                }
            }
        }
    }

    const ID_VB: u64 = 820_101;
    const ID_IB: u64 = 820_102;
    const ID_CLUSTERS_UP: u64 = 820_103;
    const ID_DOWN_CB: u64 = 820_104;
    const ID_DEPTH_TEX: u64 = 820_105;
    const ID_HIZ_TEX: u64 = 820_106;
    const ID_DRAW_COUNT: u64 = 820_107;
    const ID_INDIRECT_ARGS: u64 = 820_108;
    const ID_SURVIVED_MASK: u64 = 820_109;
    const ID_COLOR_TEX: u64 = 820_110;
    const ID_RB_HIZ0: u64 = 820_111;
    const ID_RB_HIZ3: u64 = 820_112;
    const ID_RB_HIZ6: u64 = 820_113;
    const ID_RB_DRAW_COUNT: u64 = 820_114;
    const ID_RB_SURVIVED: u64 = 820_115;
    const ID_RB_COLOR: u64 = 820_116;

    const PSO_OCCL: u64 = 820_150;
    const PSO_COPY_MIP0: u64 = 820_151;
    const PSO_HIZ_DOWN: u64 = 820_152;
    const PSO_HIZ_CULL: u64 = 820_153;
    const PSO_CLUSTERS: u64 = 820_154;

    let hiz0_pitch = aligned_pitch(IMG_W * 4);
    let hiz0_bytes = u64::from(hiz0_pitch) * u64::from(IMG_H);
    let hiz3_pitch = aligned_pitch((IMG_W >> 3) * 4);
    let hiz3_bytes = u64::from(hiz3_pitch) * u64::from(IMG_H >> 3);
    let hiz6_pitch = aligned_pitch(4);
    let hiz6_bytes = u64::from(hiz6_pitch);
    let color_pitch = aligned_pitch(IMG_W * 4);
    let color_bytes = u64::from(color_pitch) * u64::from(IMG_H);
    let indirect_bytes = u64::from(NUM_CLUSTERS) * 20;
    let mask_bytes = u64::from(NUM_CLUSTERS) * 4;

    let resources = [
        make_buffer_spec(ID_VB, vb_bytes.len() as u64, true, false),
        make_buffer_spec(ID_IB, ib_bytes.len() as u64, true, false),
        make_buffer_spec(ID_CLUSTERS_UP, cluster_bytes.len() as u64, true, false),
        make_buffer_spec(ID_DOWN_CB, down_cb_bytes.len() as u64, true, false),
        make_tex2d_spec(
            ID_DEPTH_TEX,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_D32_FLOAT,
            true,
            false,
        ),
        make_tex2d_spec(
            ID_HIZ_TEX,
            IMG_W,
            IMG_H,
            HIZ_MIPS,
            DXGI_FORMAT_R32_FLOAT,
            false,
            false,
        ),
        make_buffer_spec(ID_DRAW_COUNT, 16, false, false),
        make_buffer_spec(ID_INDIRECT_ARGS, indirect_bytes, false, false),
        make_buffer_spec(ID_SURVIVED_MASK, mask_bytes, false, false),
        make_tex2d_spec(
            ID_COLOR_TEX,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(ID_RB_HIZ0, hiz0_bytes, false, true),
        make_buffer_spec(ID_RB_HIZ3, hiz3_bytes, false, true),
        make_buffer_spec(ID_RB_HIZ6, hiz6_bytes, false, true),
        make_buffer_spec(ID_RB_DRAW_COUNT, 16, false, true),
        make_buffer_spec(ID_RB_SURVIVED, mask_bytes, false, true),
        make_buffer_spec(ID_RB_COLOR, color_bytes, false, true),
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
            PSO_OCCL,
            occl_vs_spv,
            None,
            occl_vs_b,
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
            PSO_CLUSTERS,
            cl_vs_spv,
            Some(cl_ps_spv),
            cl_gfx_b,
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
            id: PSO_COPY_MIP0,
            cs_spirv: copy_spv,
            bindings: copy_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_HIZ_DOWN,
            cs_spirv: down_spv,
            bindings: down_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_HIZ_CULL,
            cs_spirv: cull_spv,
            bindings: cull_b.clone(),
        },
    ];

    let b_copy_depth = find_binding(&copy_b, &[1], 0);
    let b_copy_mip0 = find_binding(&copy_b, &[10], 0);

    let b_down_cb = find_binding(&down_b, &[0], 0);
    let b_down_src = find_binding(&down_b, &[10], 0);
    let b_down_dst = find_binding(&down_b, &[10], 1);

    let b_cull_clusters = find_binding(&cull_b, &[2], 0);
    let b_cull_hiz = find_binding(&cull_b, &[1], 1);
    let b_cull_samp = find_binding(&cull_b, &[3], 0);
    let b_cull_cnt = find_binding(&cull_b, &[4], 0);
    let b_cull_args = find_binding(&cull_b, &[4], 1);
    let b_cull_mask = find_binding(&cull_b, &[4], 2);

    let mut cmds = vec![
        // Zero atomic counter, indirect args, and mask buffer.
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_DRAW_COUNT,
            dst_offset: 0,
            num_bytes: 16,
            pattern: vec![0, 0, 0, 0],
        },
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_INDIRECT_ARGS,
            dst_offset: 0,
            num_bytes: indirect_bytes,
            pattern: vec![0, 0, 0, 0],
        },
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_SURVIVED_MASK,
            dst_offset: 0,
            num_bytes: mask_bytes,
            pattern: vec![0, 0, 0, 0],
        },
        // Pass 1: Depth-only occluder prepass.
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![],
            dsv: Some(D3d12ExecRenderTarget::mip(ID_DEPTH_TEX, 0)),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_DEPTH_TEX,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: vec![],
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB, 0, 24)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((ID_IB, 0, DXGI_FORMAT_R32_UINT))),
    ];
    for &(ic, fi, bv) in &occl_draws {
        cmds.push(D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_OCCL,
            bindings: vec![],
            index_count: ic,
            instance_count: 1,
            first_index: fi,
            vertex_offset: bv,
            first_instance: 0,
        });
    }

    // Transition depth buffer for compute read, copy into Hi-Z mip 0.
    cmds.push(barrier_cmd(
        ID_DEPTH_TEX,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    ));
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: PSO_COPY_MIP0,
        bindings: vec![
            tex2d_srv_mips_slot(
                b_copy_depth,
                SHADER_STAGE_COMPUTE_BIT,
                ID_DEPTH_TEX,
                DXGI_FORMAT_R32_FLOAT,
                0,
                1,
            ),
            tex2d_uav_mip_slot(b_copy_mip0, SHADER_STAGE_COMPUTE_BIT, ID_HIZ_TEX, 0),
        ],
        x: IMG_W / 8,
        y: IMG_H / 8,
        z: 1,
    });
    cmds.push(uav_barrier_cmd(ID_HIZ_TEX));

    // Passes 3..8: Build Hi-Z conservative MAX mips 1..=6.
    for m in 1..HIZ_MIPS {
        let mw = IMG_W >> m;
        let mh = IMG_H >> m;
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_HIZ_DOWN,
            bindings: vec![
                ubo_slot(
                    b_down_cb,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_DOWN_CB,
                    u64::from(m - 1) * 256,
                    256,
                ),
                tex2d_uav_mip_slot(b_down_src, SHADER_STAGE_COMPUTE_BIT, ID_HIZ_TEX, m - 1),
                tex2d_uav_mip_slot(b_down_dst, SHADER_STAGE_COMPUTE_BIT, ID_HIZ_TEX, m),
            ],
            x: mw.div_ceil(8),
            y: mh.div_ceil(8),
            z: 1,
        });
        cmds.push(uav_barrier_cmd(ID_HIZ_TEX));
    }

    // Transition Hi-Z pyramid to SRV for cluster occlusion culling.
    cmds.push(barrier_cmd(
        ID_HIZ_TEX,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    ));

    // Pass 9: Frustum + Hi-Z occlusion culling for 32 clusters.
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: PSO_HIZ_CULL,
        bindings: vec![
            storage_buf_slot(
                b_cull_clusters,
                SHADER_STAGE_COMPUTE_BIT,
                ID_CLUSTERS_UP,
                0,
                cluster_bytes.len() as u64,
            ),
            tex2d_srv_mips_slot(
                b_cull_hiz,
                SHADER_STAGE_COMPUTE_BIT,
                ID_HIZ_TEX,
                DXGI_FORMAT_R32_FLOAT,
                0,
                HIZ_MIPS,
            ),
            sampler_slot(
                b_cull_samp,
                SHADER_STAGE_COMPUTE_BIT,
                D3D12_FILTER_MIN_MAG_MIP_POINT,
                D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            ),
            storage_buf_slot(b_cull_cnt, SHADER_STAGE_COMPUTE_BIT, ID_DRAW_COUNT, 0, 16),
            storage_buf_slot(
                b_cull_args,
                SHADER_STAGE_COMPUTE_BIT,
                ID_INDIRECT_ARGS,
                0,
                indirect_bytes,
            ),
            storage_buf_slot(
                b_cull_mask,
                SHADER_STAGE_COMPUTE_BIT,
                ID_SURVIVED_MASK,
                0,
                mask_bytes,
            ),
        ],
        x: 1,
        y: 1,
        z: 1,
    });

    // Transition depth back to DEPTH_WRITE, indirect args/count to INDIRECT_ARGUMENT.
    cmds.push(barrier_cmd(
        ID_DEPTH_TEX,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
    ));
    cmds.push(barrier_cmd(
        ID_DRAW_COUNT,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
    ));
    cmds.push(barrier_cmd(
        ID_INDIRECT_ARGS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
    ));

    // Pass 10: Main color pass drawing surviving clusters via count-buffered DrawIndexedIndirect.
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(ID_COLOR_TEX, 0)],
        dsv: Some(D3d12ExecRenderTarget::mip(ID_DEPTH_TEX, 0)),
    });
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: ID_COLOR_TEX,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [
            f32::from(clear_bg[0]) / 255.0,
            f32::from(clear_bg[1]) / 255.0,
            f32::from(clear_bg[2]) / 255.0,
            1.0,
        ],
        rects: vec![],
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
        views: vec![(ID_VB, 0, 24)],
    });
    cmds.push(D3d12ExecCommand::SetIndexBuffer(Some((
        ID_IB,
        0,
        DXGI_FORMAT_R32_UINT,
    ))));
    cmds.push(D3d12ExecCommand::DrawIndexedIndirect {
        pso_id: PSO_CLUSTERS,
        bindings: vec![],
        arg_buf_id: ID_INDIRECT_ARGS,
        arg_offset: 0,
        count_buf_id: Some(ID_DRAW_COUNT),
        count_offset: 0,
        max_count: NUM_CLUSTERS,
        stride: 20,
    });

    // Readbacks for Hi-Z mips 0/3/6, draw count, survived mask, and color target.
    cmds.push(barrier_cmd(
        ID_HIZ_TEX,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(barrier_cmd(
        ID_DRAW_COUNT,
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(barrier_cmd(
        ID_SURVIVED_MASK,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(barrier_cmd(
        ID_COLOR_TEX,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: ID_RB_HIZ0,
        dst_offset: 0,
        row_pitch: hiz0_pitch,
        width: IMG_W,
        height: IMG_H,
        src_tex_id: ID_HIZ_TEX,
        src_mip: 0,
        src_array_slice: 0,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: ID_RB_HIZ3,
        dst_offset: 0,
        row_pitch: hiz3_pitch,
        width: IMG_W >> 3,
        height: IMG_H >> 3,
        src_tex_id: ID_HIZ_TEX,
        src_mip: 3,
        src_array_slice: 0,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: ID_RB_HIZ6,
        dst_offset: 0,
        row_pitch: hiz6_pitch,
        width: 1,
        height: 1,
        src_tex_id: ID_HIZ_TEX,
        src_mip: 6,
        src_array_slice: 0,
    });
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: ID_RB_DRAW_COUNT,
        dst_offset: 0,
        src_id: ID_DRAW_COUNT,
        src_offset: 0,
        num_bytes: 16,
    });
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: ID_RB_SURVIVED,
        dst_offset: 0,
        src_id: ID_SURVIVED_MASK,
        src_offset: 0,
        num_bytes: mask_bytes,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: ID_RB_COLOR,
        dst_offset: 0,
        row_pitch: color_pitch,
        width: IMG_W,
        height: IMG_H,
        src_tex_id: ID_COLOR_TEX,
        src_mip: 0,
        src_array_slice: 0,
    });

    let batch = exec
        .execute_batch(
            &resources,
            &[
                (ID_VB, vb_bytes.as_slice()),
                (ID_IB, ib_bytes.as_slice()),
                (ID_CLUSTERS_UP, cluster_bytes.as_slice()),
                (ID_DOWN_CB, down_cb_bytes.as_slice()),
            ],
            &[
                (ID_RB_HIZ0, hiz0_bytes as usize),
                (ID_RB_HIZ3, hiz3_bytes as usize),
                (ID_RB_HIZ6, hiz6_bytes as usize),
                (ID_RB_DRAW_COUNT, 16),
                (ID_RB_SURVIVED, mask_bytes as usize),
                (ID_RB_COLOR, color_bytes as usize),
            ],
            &gfx_psos,
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("hiz_meshlet_cull execute_batch");

    let rb_hiz0 = find_rb(&batch.readback_buffers, ID_RB_HIZ0);
    let rb_hiz3 = find_rb(&batch.readback_buffers, ID_RB_HIZ3);
    let rb_hiz6 = find_rb(&batch.readback_buffers, ID_RB_HIZ6);
    let rb_cnt = find_rb(&batch.readback_buffers, ID_RB_DRAW_COUNT);
    let rb_mask = find_rb(&batch.readback_buffers, ID_RB_SURVIVED);
    let rb_col = find_rb(&batch.readback_buffers, ID_RB_COLOR);

    let mut max_hiz0_err = 0.0f32;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let g = read_f32_tex(rb_hiz0, hiz0_pitch, x, y);
            let e = cpu_hiz[0][(y * IMG_W + x) as usize];
            max_hiz0_err = max_hiz0_err.max((g - e).abs());
        }
    }
    let mut max_hiz3_err = 0.0f32;
    for y in 0..(IMG_H >> 3) {
        for x in 0..(IMG_W >> 3) {
            let g = read_f32_tex(rb_hiz3, hiz3_pitch, x, y);
            let e = cpu_hiz[3][(y * (IMG_W >> 3) + x) as usize];
            max_hiz3_err = max_hiz3_err.max((g - e).abs());
        }
    }
    let gpu_hiz6 = read_f32_tex(rb_hiz6, hiz6_pitch, 0, 0);
    let cpu_hiz6 = cpu_hiz[6][0];
    let hiz6_err = (gpu_hiz6 - cpu_hiz6).abs();

    let gpu_draw_count = read_u32_le(rb_cnt, 0);
    let mut mask_matches = 0u32;
    for (i, &expected) in cpu_survived.iter().enumerate() {
        let gm = read_u32_le(rb_mask, i);
        assert_eq!(
            gm, expected,
            "cluster {i} survival mismatch: gpu={gm} cpu={expected}"
        );
        mask_matches += 1;
    }

    let mut exact = 0u32;
    let mut max_lsb_err = 0u8;
    let mut lit_cluster_px = 0u32;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let g = read_rgba8(rb_col, color_pitch, x, y);
            let e = cpu_color[(y * IMG_W + x) as usize];
            if g != clear_bg {
                lit_cluster_px += 1;
            }
            if g == e {
                exact += 1;
            }
            for ch in 0..4 {
                let diff = g[ch].abs_diff(e[ch]);
                max_lsb_err = max_lsb_err.max(diff);
                assert!(
                    diff <= 1,
                    "hiz_meshlet_cull pixel ({x},{y}) ch={ch} mismatch: gpu={g:?} cpu={e:?}"
                );
            }
        }
    }

    eprintln!(
        "[entry820 hiz_meshlet_cull] adapter=`{}` draw_count={gpu_draw_count}/{NUM_CLUSTERS} mask={mask_matches}/{NUM_CLUSTERS} hiz_err=(m0:{max_hiz0_err:.6}, m3:{max_hiz3_err:.6}, m6:{hiz6_err:.6}) lit_px={lit_cluster_px} pixels=4096/4096 exact={exact} max_lsb_err={max_lsb_err}",
        caps.device_name,
    );

    assert_eq!(
        gpu_draw_count, cpu_surviving_count,
        "expected exactly {cpu_surviving_count} surviving draws"
    );
    assert!(max_hiz0_err < 1e-5, "Hi-Z mip0 err {max_hiz0_err}");
    assert!(max_hiz3_err < 1e-5, "Hi-Z mip3 err {max_hiz3_err}");
    assert!(hiz6_err < 1e-5, "Hi-Z mip6 err {hiz6_err}");
    assert!(
        lit_cluster_px > 600,
        "expected substantial visible clusters"
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            ID_VB,
            ID_IB,
            ID_CLUSTERS_UP,
            ID_DOWN_CB,
            ID_DEPTH_TEX,
            ID_HIZ_TEX,
            ID_DRAW_COUNT,
            ID_INDIRECT_ARGS,
            ID_SURVIVED_MASK,
            ID_COLOR_TEX,
            ID_RB_HIZ0,
            ID_RB_HIZ3,
            ID_RB_HIZ6,
            ID_RB_DRAW_COUNT,
            ID_RB_SURVIVED,
            ID_RB_COLOR,
        ],
        "hiz_meshlet_cull",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: GGX Split-Sum BRDF LUT + 4-Level Prefiltered Roughness Mips + PBR Floor
// ============================================================================

const PREFILTER_MIPS: u32 = 4; // 64, 32, 16, 8

const GGX_BRDF_LUT_CS: &str = r#"
RWTexture2D<float2> gBrdfLut : register(u0);

float radical_inverse_vdc(uint bits) {
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return float(bits) * 2.3283064365386963e-10;
}

float geometry_schlick_ggx_ibl(float ndotv, float roughness) {
    float a = roughness;
    float k = (a * a) * 0.5;
    return ndotv / (ndotv * (1.0 - k) + k);
}

float geometry_smith_ibl(float ndotv, float ndotl, float roughness) {
    return geometry_schlick_ggx_ibl(ndotv, roughness)
         * geometry_schlick_ggx_ibl(ndotl, roughness);
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 64 || tid.y >= 64) {
        return;
    }
    float ndotv = max((float(tid.x) + 0.5) / 64.0, 0.001);
    float roughness = max((float(tid.y) + 0.5) / 64.0, 0.02);
    float a = roughness * roughness;
    float a2 = a * a;

    float3 V = float3(sqrt(max(0.0, 1.0 - ndotv * ndotv)), 0.0, ndotv);
    float A = 0.0;
    float B = 0.0;

    for (uint i = 0u; i < 32u; ++i) {
        float xi0 = float(i) / 32.0;
        float xi1 = radical_inverse_vdc(i);
        float phi = 6.2831853 * xi0;
        float cos_theta = sqrt((1.0 - xi1) / (1.0 + (a2 - 1.0) * xi1));
        float sin_theta = sqrt(max(0.0, 1.0 - cos_theta * cos_theta));
        float3 H = float3(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
        float v_dot_h = max(dot(V, H), 0.0);
        float3 L = normalize(2.0 * dot(V, H) * H - V);

        float ndotl = max(L.z, 0.0);
        float ndoth = max(H.z, 0.0);
        if (ndotl > 0.0) {
            float G = geometry_smith_ibl(ndotv, ndotl, roughness);
            float G_vis = (G * v_dot_h) / max(ndoth * ndotv, 1e-5);
            float Fc = pow(1.0 - v_dot_h, 5.0);
            A += (1.0 - Fc) * G_vis;
            B += Fc * G_vis;
        }
    }
    gBrdfLut[int2(tid.xy)] = float2(A / 32.0, B / 32.0);
}
"#;

const PREFILTER_MIP0_CS: &str = r#"
RWTexture2D<float4> gEnvMip0 : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 64 || tid.y >= 64) {
        return;
    }
    float2 uv = (float2(tid.xy) + 0.5) / 64.0;
    // Lit HDR specular environment: sky gradient + bright warm sun lobe + cool rim highlight.
    float3 sky = lerp(float3(0.55, 0.72, 0.96), float3(0.14, 0.22, 0.38), uv.y);
    float2 d_sun = uv - float2(0.32, 0.28);
    float sun = exp(-dot(d_sun, d_sun) * 95.0) * 8.5;
    float2 d_rim = uv - float2(0.74, 0.36);
    float rim = exp(-dot(d_rim, d_rim) * 60.0) * 3.2;
    float horizon = exp(-abs(uv.y - 0.58) * 18.0) * 0.65;
    float3 hdr = sky
               + float3(1.00, 0.88, 0.68) * sun
               + float3(0.45, 0.78, 1.00) * rim
               + float3(0.85, 0.62, 0.44) * horizon;
    gEnvMip0[int2(tid.xy)] = float4(hdr, 1.0);
}
"#;

const PREFILTER_DOWN_CS: &str = r#"
cbuffer PrefilterParams : register(b0) {
    uint src_w;
    uint src_h;
    uint dst_w;
    uint dst_h;
};
RWTexture2D<float4> gSrcMip : register(u0);
RWTexture2D<float4> gDstMip : register(u1);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= dst_w || tid.y >= dst_h) {
        return;
    }
    int2 center = int2(tid.xy) * 2;
    float3 accum = float3(0.0, 0.0, 0.0);
    float w_sum = 0.0;
    for (int dy = -1; dy <= 2; ++dy) {
        for (int dx = -1; dx <= 2; ++dx) {
            int2 p = clamp(center + int2(dx, dy), int2(0, 0), int2(int(src_w) - 1, int(src_h) - 1));
            float fx = float(dx) - 0.5;
            float fy = float(dy) - 0.5;
            float w = exp(-(fx * fx + fy * fy) * 0.45);
            accum += gSrcMip[p].rgb * w;
            w_sum += w;
        }
    }
    gDstMip[int2(tid.xy)] = float4(accum / w_sum, 1.0);
}
"#;

const PBR_FLOOR_VS: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VsOut main(uint vid : SV_VertexID) {
    float2 pos = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? -3.0 : 1.0);
    VsOut o;
    o.pos = float4(pos, 0.0, 1.0);
    o.uv = float2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
    return o;
}
"#;

const PBR_FLOOR_PS: &str = r#"
Texture2D<float2> gBrdfLut : register(t0);
Texture2D<float4> gPrefilterEnv : register(t1);
SamplerState gLinearClamp : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float3 aces_tonemap(float3 x) {
    float3 a = x * (2.51 * x + 0.03);
    float3 b = x * (2.43 * x + 0.59) + 0.14;
    return saturate(a / b);
}

float4 main(PsIn input) : SV_Target {
    float2 uv = input.uv;
    float roughness = lerp(0.04, 0.96, uv.x);
    bool is_metal = (uv.y < 0.5);
    float metallic = is_metal ? 0.95 : 0.05;
    float3 albedo = is_metal ? float3(0.95, 0.72, 0.30) : float3(0.20, 0.34, 0.58);

    // Smoothly varying viewing angle across each half so grazing Fresnel is exercised.
    float local_y = is_metal ? (uv.y * 2.0) : ((uv.y - 0.5) * 2.0);
    float ndotv = clamp(lerp(0.18, 0.95, local_y), 0.05, 0.99);

    float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    float3 f_rough = max(float3(1.0 - roughness, 1.0 - roughness, 1.0 - roughness), f0);
    float3 fresnel = f0 + (f_rough - f0) * pow(1.0 - ndotv, 5.0);

    // Reflection UV sweeps across the sun highlight region.
    float2 env_uv = float2(lerp(0.24, 0.44, uv.x), lerp(0.22, 0.36, local_y));
    float3 prefiltered = gPrefilterEnv.SampleLevel(gLinearClamp, env_uv, roughness * 3.0).rgb;
    float2 brdf = gBrdfLut.SampleLevel(gLinearClamp, float2(ndotv, roughness), 0.0);

    float3 kd = (1.0 - fresnel) * (1.0 - metallic);
    float3 diffuse_irr = float3(0.42, 0.46, 0.54);
    float3 diffuse = kd * albedo * diffuse_irr;
    float3 specular = prefiltered * (fresnel * brdf.x + brdf.y);

    float3 ldr = aces_tonemap(diffuse + specular);
    float3 srgb = pow(ldr, float3(1.0 / 2.2, 1.0 / 2.2, 1.0 / 2.2));
    return float4(srgb, 1.0);
}
"#;

fn radical_inverse_vdc_cpu(mut bits: u32) -> f32 {
    bits = bits.rotate_left(16);
    bits = ((bits & 0x5555_5555) << 1) | ((bits & 0xAAAA_AAAA) >> 1);
    bits = ((bits & 0x3333_3333) << 2) | ((bits & 0xCCCC_CCCC) >> 2);
    bits = ((bits & 0x0F0F_0F0F) << 4) | ((bits & 0xF0F0_F0F0) >> 4);
    bits = ((bits & 0x00FF_00FF) << 8) | ((bits & 0xFF00_FF00) >> 8);
    (bits as f32) * 2.328_306_4e-10
}

fn geom_schlick_ggx_ibl_cpu(ndotv: f32, roughness: f32) -> f32 {
    let k = (roughness * roughness) * 0.5;
    ndotv / (ndotv * (1.0 - k) + k)
}

fn sample_bilerp_2d(data: &[[f32; 2]], w: u32, h: u32, u: f32, v: f32) -> [f32; 2] {
    let fx = u.clamp(0.0, 1.0) * w as f32 - 0.5;
    let fy = v.clamp(0.0, 1.0) * h as f32 - 0.5;
    let x0 = (fx.floor() as i32).clamp(0, w as i32 - 1) as usize;
    let y0 = (fy.floor() as i32).clamp(0, h as i32 - 1) as usize;
    let x1 = (x0 + 1).min(w as usize - 1);
    let y1 = (y0 + 1).min(h as usize - 1);
    let tx = (fx - fx.floor()).clamp(0.0, 1.0);
    let ty = (fy - fy.floor()).clamp(0.0, 1.0);
    let mut out = [0.0f32; 2];
    for ch in 0..2 {
        let a = data[y0 * w as usize + x0][ch] * (1.0 - tx) + data[y0 * w as usize + x1][ch] * tx;
        let b = data[y1 * w as usize + x0][ch] * (1.0 - tx) + data[y1 * w as usize + x1][ch] * tx;
        out[ch] = a * (1.0 - ty) + b * ty;
    }
    out
}

fn sample_bilerp_3d(data: &[[f32; 3]], w: u32, h: u32, u: f32, v: f32) -> [f32; 3] {
    let fx = u.clamp(0.0, 1.0) * w as f32 - 0.5;
    let fy = v.clamp(0.0, 1.0) * h as f32 - 0.5;
    let x0 = (fx.floor() as i32).clamp(0, w as i32 - 1) as usize;
    let y0 = (fy.floor() as i32).clamp(0, h as i32 - 1) as usize;
    let x1 = (x0 + 1).min(w as usize - 1);
    let y1 = (y0 + 1).min(h as usize - 1);
    let tx = (fx - fx.floor()).clamp(0.0, 1.0);
    let ty = (fy - fy.floor()).clamp(0.0, 1.0);
    let mut out = [0.0f32; 3];
    for ch in 0..3 {
        let a = data[y0 * w as usize + x0][ch] * (1.0 - tx) + data[y0 * w as usize + x1][ch] * tx;
        let b = data[y1 * w as usize + x0][ch] * (1.0 - tx) + data[y1 * w as usize + x1][ch] * tx;
        out[ch] = a * (1.0 - ty) + b * ty;
    }
    out
}

fn aces_tonemap_cpu(x: f32) -> f32 {
    let a = x * (2.51 * x + 0.03);
    let b = x * (2.43 * x + 0.59) + 0.14;
    (a / b).clamp(0.0, 1.0)
}

#[test]
fn entry820_ggx_brdf_lut_prefiltered_roughness_mips_and_pbr_floor_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("ggx_brdf_pbr") else {
        return;
    };

    let (brdf_spv, brdf_b) = compile_hlsl_stage(
        "ggx_brdf_lut_cs.hlsl",
        GGX_BRDF_LUT_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (env0_spv, env0_b) = compile_hlsl_stage(
        "prefilter_mip0_cs.hlsl",
        PREFILTER_MIP0_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (env_down_spv, env_down_b) = compile_hlsl_stage(
        "prefilter_down_cs.hlsl",
        PREFILTER_DOWN_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (floor_vs_spv, floor_vs_b) = compile_hlsl_stage(
        "pbr_floor_vs.hlsl",
        PBR_FLOOR_VS,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (floor_ps_spv, floor_ps_b) = compile_hlsl_stage(
        "pbr_floor_ps.hlsl",
        PBR_FLOOR_PS,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let floor_gfx_b = merge_bindings(&[&floor_vs_b, &floor_ps_b]);

    // CPU reference oracle for GGX split-sum BRDF LUT (quantized to f16 like R16G16_FLOAT).
    let mut cpu_brdf = vec![[0.0f32; 2]; (IMG_W * IMG_H) as usize];
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let ndotv = ((x as f32 + 0.5) / 64.0).max(0.001);
            let roughness = ((y as f32 + 0.5) / 64.0).max(0.02);
            let a = roughness * roughness;
            let a2 = a * a;
            let vx = (1.0 - ndotv * ndotv).max(0.0).sqrt();
            let vz = ndotv;
            let mut sum_a = 0.0f32;
            let mut sum_b = 0.0f32;
            for i in 0..32u32 {
                let xi0 = i as f32 / 32.0;
                let xi1 = radical_inverse_vdc_cpu(i);
                let phi = std::f32::consts::TAU * xi0;
                let cos_t = ((1.0 - xi1) / (1.0 + (a2 - 1.0) * xi1)).sqrt();
                let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
                let hx = phi.cos() * sin_t;
                let hy = phi.sin() * sin_t;
                let hz = cos_t;
                let vh = vx * hx + vz * hz;
                let v_dot_h = vh.max(0.0);
                let lx = 2.0 * vh * hx - vx;
                let ly = 2.0 * vh * hy;
                let lz = 2.0 * vh * hz - vz;
                let len = (lx * lx + ly * ly + lz * lz).sqrt().max(1e-6);
                let ndotl = (lz / len).max(0.0);
                let ndoth = hz.max(0.0);
                if ndotl > 0.0 {
                    let g = geom_schlick_ggx_ibl_cpu(ndotv, roughness)
                        * geom_schlick_ggx_ibl_cpu(ndotl, roughness);
                    let g_vis = (g * v_dot_h) / (ndoth * ndotv).max(1e-5);
                    let fc = (1.0 - v_dot_h).powi(5);
                    sum_a += (1.0 - fc) * g_vis;
                    sum_b += fc * g_vis;
                }
            }
            cpu_brdf[(y * IMG_W + x) as usize] =
                [quantize_f16(sum_a / 32.0), quantize_f16(sum_b / 32.0)];
        }
    }

    // CPU reference oracle for 4-level prefiltered specular radiance mip chain.
    let mut cpu_env_mips: Vec<Vec<[f32; 3]>> = Vec::with_capacity(PREFILTER_MIPS as usize);
    let mut env0 = vec![[0.0f32; 3]; (IMG_W * IMG_H) as usize];
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let u = (x as f32 + 0.5) / 64.0;
            let v = (y as f32 + 0.5) / 64.0;
            let sky = [
                0.55 + (0.14 - 0.55) * v,
                0.72 + (0.22 - 0.72) * v,
                0.96 + (0.38 - 0.96) * v,
            ];
            let dx_s = u - 0.32;
            let dy_s = v - 0.28;
            let sun = (-(dx_s * dx_s + dy_s * dy_s) * 95.0).exp() * 8.5;
            let dx_r = u - 0.74;
            let dy_r = v - 0.36;
            let rim = (-(dx_r * dx_r + dy_r * dy_r) * 60.0).exp() * 3.2;
            let horizon = (-(v - 0.58).abs() * 18.0).exp() * 0.65;
            let r = sky[0] + 1.00 * sun + 0.45 * rim + 0.85 * horizon;
            let g = sky[1] + 0.88 * sun + 0.78 * rim + 0.62 * horizon;
            let b = sky[2] + 0.68 * sun + 1.00 * rim + 0.44 * horizon;
            env0[(y * IMG_W + x) as usize] = [quantize_f16(r), quantize_f16(g), quantize_f16(b)];
        }
    }
    cpu_env_mips.push(env0);

    for m in 1..PREFILTER_MIPS {
        let sw = (IMG_W >> (m - 1)) as i32;
        let sh = (IMG_H >> (m - 1)) as i32;
        let dw = (IMG_W >> m) as usize;
        let dh = (IMG_H >> m) as usize;
        let prev = &cpu_env_mips[(m - 1) as usize];
        let mut next = vec![[0.0f32; 3]; dw * dh];
        for y in 0..dh {
            for x in 0..dw {
                let cx = (x as i32) * 2;
                let cy = (y as i32) * 2;
                let mut acc = [0.0f32; 3];
                let mut w_sum = 0.0f32;
                for dy in -1..=2 {
                    for dx in -1..=2 {
                        let px = (cx + dx).clamp(0, sw - 1) as usize;
                        let py = (cy + dy).clamp(0, sh - 1) as usize;
                        let fx = dx as f32 - 0.5;
                        let fy = dy as f32 - 0.5;
                        let w = (-(fx * fx + fy * fy) * 0.45).exp();
                        let s = prev[py * sw as usize + px];
                        acc[0] += s[0] * w;
                        acc[1] += s[1] * w;
                        acc[2] += s[2] * w;
                        w_sum += w;
                    }
                }
                next[y * dw + x] = [
                    quantize_f16(acc[0] / w_sum),
                    quantize_f16(acc[1] / w_sum),
                    quantize_f16(acc[2] / w_sum),
                ];
            }
        }
        cpu_env_mips.push(next);
    }

    // CPU reference oracle for PBR floor graphics pass.
    let mut cpu_final = vec![[0u8; 4]; (IMG_W * IMG_H) as usize];
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let u = (x as f32 + 0.5) / 64.0;
            let v = (y as f32 + 0.5) / 64.0;
            let roughness = 0.04 + (0.96 - 0.04) * u;
            let is_metal = v < 0.5;
            let metallic = if is_metal { 0.95 } else { 0.05 };
            let albedo = if is_metal {
                [0.95f32, 0.72, 0.30]
            } else {
                [0.20f32, 0.34, 0.58]
            };
            let local_y = if is_metal { v * 2.0 } else { (v - 0.5) * 2.0 };
            let ndotv = (0.18 + (0.95 - 0.18) * local_y).clamp(0.05, 0.99);
            let f_pow = (1.0 - ndotv).powi(5);
            let mut fresnel = [0.0f32; 3];
            for ch in 0..3 {
                let f0 = 0.04 + (albedo[ch] - 0.04) * metallic;
                let f_rough = (1.0 - roughness).max(f0);
                fresnel[ch] = f0 + (f_rough - f0) * f_pow;
            }
            let env_u = 0.24 + (0.44 - 0.24) * u;
            let env_v = 0.22 + (0.36 - 0.22) * local_y;
            let lod = (roughness * 3.0).clamp(0.0, 3.0);
            let m0 = (lod.floor() as usize).min(3);
            let m1 = (m0 + 1).min(3);
            let frac = lod - m0 as f32;
            let c0 = sample_bilerp_3d(&cpu_env_mips[m0], IMG_W >> m0, IMG_H >> m0, env_u, env_v);
            let c1 = sample_bilerp_3d(&cpu_env_mips[m1], IMG_W >> m1, IMG_H >> m1, env_u, env_v);
            let prefiltered = [
                c0[0] * (1.0 - frac) + c1[0] * frac,
                c0[1] * (1.0 - frac) + c1[1] * frac,
                c0[2] * (1.0 - frac) + c1[2] * frac,
            ];
            let brdf = sample_bilerp_2d(&cpu_brdf, IMG_W, IMG_H, ndotv, roughness);
            let diffuse_irr = [0.42f32, 0.46, 0.54];
            let mut px = [0u8, 0, 0, 255];
            for ch in 0..3 {
                let kd = (1.0 - fresnel[ch]) * (1.0 - metallic);
                let hdr = kd * albedo[ch] * diffuse_irr[ch]
                    + prefiltered[ch] * (fresnel[ch] * brdf[0] + brdf[1]);
                let ldr = aces_tonemap_cpu(hdr);
                let srgb = ldr.powf(1.0 / 2.2);
                px[ch] = quantize_unorm8(srgb);
            }
            cpu_final[(y * IMG_W + x) as usize] = px;
        }
    }

    // Constant buffer with 3 256-byte slices for prefilter mips 1..=3.
    let mut pf_cb_bytes = vec![0u8; 3 * 256];
    for m in 1..PREFILTER_MIPS {
        let sw = IMG_W >> (m - 1);
        let sh = IMG_H >> (m - 1);
        let dw = IMG_W >> m;
        let dh = IMG_H >> m;
        let off = ((m - 1) * 256) as usize;
        pf_cb_bytes[off..off + 4].copy_from_slice(&sw.to_le_bytes());
        pf_cb_bytes[off + 4..off + 8].copy_from_slice(&sh.to_le_bytes());
        pf_cb_bytes[off + 8..off + 12].copy_from_slice(&dw.to_le_bytes());
        pf_cb_bytes[off + 12..off + 16].copy_from_slice(&dh.to_le_bytes());
    }

    const ID_PF_CB: u64 = 820_201;
    const ID_BRDF_TEX: u64 = 820_202;
    const ID_ENV_TEX: u64 = 820_203;
    const ID_FLOOR_TEX: u64 = 820_204;
    const ID_RB_BRDF: u64 = 820_205;
    const ID_RB_ENV0: u64 = 820_206;
    const ID_RB_ENV3: u64 = 820_207;
    const ID_RB_FLOOR: u64 = 820_208;

    const PSO_BRDF: u64 = 820_250;
    const PSO_ENV0: u64 = 820_251;
    const PSO_ENV_DOWN: u64 = 820_252;
    const PSO_FLOOR: u64 = 820_253;

    let brdf_pitch = aligned_pitch(IMG_W * 4); // R16G16_FLOAT = 4 B/px
    let brdf_bytes = u64::from(brdf_pitch) * u64::from(IMG_H);
    let env0_pitch = aligned_pitch(IMG_W * 8); // R16G16B16A16_FLOAT = 8 B/px
    let env0_bytes = u64::from(env0_pitch) * u64::from(IMG_H);
    let env3_w = IMG_W >> 3;
    let env3_h = IMG_H >> 3;
    let env3_pitch = aligned_pitch(env3_w * 8);
    let env3_bytes = u64::from(env3_pitch) * u64::from(env3_h);
    let floor_pitch = aligned_pitch(IMG_W * 4);
    let floor_bytes = u64::from(floor_pitch) * u64::from(IMG_H);

    let resources = [
        make_buffer_spec(ID_PF_CB, pf_cb_bytes.len() as u64, true, false),
        make_tex2d_spec(
            ID_BRDF_TEX,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R16G16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            ID_ENV_TEX,
            IMG_W,
            IMG_H,
            PREFILTER_MIPS,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            ID_FLOOR_TEX,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(ID_RB_BRDF, brdf_bytes, false, true),
        make_buffer_spec(ID_RB_ENV0, env0_bytes, false, true),
        make_buffer_spec(ID_RB_ENV3, env3_bytes, false, true),
        make_buffer_spec(ID_RB_FLOOR, floor_bytes, false, true),
    ];

    let gfx_psos = [make_gfx_pso(
        PSO_FLOOR,
        floor_vs_spv,
        Some(floor_ps_spv),
        floor_gfx_b,
        vec![],
        vec![],
        [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
        1,
        0,
        false,
        false,
        D3D12_COMPARISON_FUNC_NEVER,
    )];
    let cmp_psos = [
        D3d12ExecComputePsoSpec {
            id: PSO_BRDF,
            cs_spirv: brdf_spv,
            bindings: brdf_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_ENV0,
            cs_spirv: env0_spv,
            bindings: env0_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_ENV_DOWN,
            cs_spirv: env_down_spv,
            bindings: env_down_b.clone(),
        },
    ];

    let b_brdf_uav = find_binding(&brdf_b, &[10], 0);
    let b_env0_uav = find_binding(&env0_b, &[10], 0);
    let b_pf_cb = find_binding(&env_down_b, &[0], 0);
    let b_pf_src = find_binding(&env_down_b, &[10], 0);
    let b_pf_dst = find_binding(&env_down_b, &[10], 1);

    let b_fl_brdf = find_binding(&floor_ps_b, &[1], 0);
    let b_fl_env = find_binding(&floor_ps_b, &[1], 1);
    let b_fl_samp = find_binding(&floor_ps_b, &[3], 0);

    let mut cmds = vec![
        // Pass 1: Integrate 64x64 GGX BRDF LUT (R16G16_FLOAT).
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_BRDF,
            bindings: vec![tex2d_uav_mip_slot(
                b_brdf_uav,
                SHADER_STAGE_COMPUTE_BIT,
                ID_BRDF_TEX,
                0,
            )],
            x: IMG_W / 8,
            y: IMG_H / 8,
            z: 1,
        },
        // Pass 2a: Generate lit specular radiance environment mip 0.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_ENV0,
            bindings: vec![tex2d_uav_mip_slot(
                b_env0_uav,
                SHADER_STAGE_COMPUTE_BIT,
                ID_ENV_TEX,
                0,
            )],
            x: IMG_W / 8,
            y: IMG_H / 8,
            z: 1,
        },
        uav_barrier_cmd(ID_ENV_TEX),
    ];

    // Passes 2b..2d: Build prefiltered roughness mips 1..=3.
    for m in 1..PREFILTER_MIPS {
        let dw = IMG_W >> m;
        let dh = IMG_H >> m;
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_ENV_DOWN,
            bindings: vec![
                ubo_slot(
                    b_pf_cb,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_PF_CB,
                    u64::from(m - 1) * 256,
                    256,
                ),
                tex2d_uav_mip_slot(b_pf_src, SHADER_STAGE_COMPUTE_BIT, ID_ENV_TEX, m - 1),
                tex2d_uav_mip_slot(b_pf_dst, SHADER_STAGE_COMPUTE_BIT, ID_ENV_TEX, m),
            ],
            x: dw.div_ceil(8),
            y: dh.div_ceil(8),
            z: 1,
        });
        cmds.push(uav_barrier_cmd(ID_ENV_TEX));
    }

    // Transition BRDF LUT & prefiltered mip chain to PIXEL_SHADER_RESOURCE.
    cmds.push(barrier_cmd(
        ID_BRDF_TEX,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    ));
    cmds.push(barrier_cmd(
        ID_ENV_TEX,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    ));

    // Pass 3: Render roughness/metallic gradient PBR floor.
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(ID_FLOOR_TEX, 0)],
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
        pso_id: PSO_FLOOR,
        bindings: vec![
            tex2d_srv_mips_slot(
                b_fl_brdf,
                SHADER_STAGE_FRAGMENT_BIT,
                ID_BRDF_TEX,
                DXGI_FORMAT_R16G16_FLOAT,
                0,
                1,
            ),
            tex2d_srv_mips_slot(
                b_fl_env,
                SHADER_STAGE_FRAGMENT_BIT,
                ID_ENV_TEX,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                0,
                PREFILTER_MIPS,
            ),
            sampler_slot(
                b_fl_samp,
                SHADER_STAGE_FRAGMENT_BIT,
                D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            ),
        ],
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });

    // Readback BRDF LUT, prefiltered mip 0 & mip 3, and PBR floor output.
    cmds.push(barrier_cmd(
        ID_BRDF_TEX,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(barrier_cmd(
        ID_ENV_TEX,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(barrier_cmd(
        ID_FLOOR_TEX,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: ID_RB_BRDF,
        dst_offset: 0,
        row_pitch: brdf_pitch,
        width: IMG_W,
        height: IMG_H,
        src_tex_id: ID_BRDF_TEX,
        src_mip: 0,
        src_array_slice: 0,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: ID_RB_ENV0,
        dst_offset: 0,
        row_pitch: env0_pitch,
        width: IMG_W,
        height: IMG_H,
        src_tex_id: ID_ENV_TEX,
        src_mip: 0,
        src_array_slice: 0,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: ID_RB_ENV3,
        dst_offset: 0,
        row_pitch: env3_pitch,
        width: env3_w,
        height: env3_h,
        src_tex_id: ID_ENV_TEX,
        src_mip: 3,
        src_array_slice: 0,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: ID_RB_FLOOR,
        dst_offset: 0,
        row_pitch: floor_pitch,
        width: IMG_W,
        height: IMG_H,
        src_tex_id: ID_FLOOR_TEX,
        src_mip: 0,
        src_array_slice: 0,
    });

    let batch = exec
        .execute_batch(
            &resources,
            &[(ID_PF_CB, pf_cb_bytes.as_slice())],
            &[
                (ID_RB_BRDF, brdf_bytes as usize),
                (ID_RB_ENV0, env0_bytes as usize),
                (ID_RB_ENV3, env3_bytes as usize),
                (ID_RB_FLOOR, floor_bytes as usize),
            ],
            &gfx_psos,
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("ggx_brdf_pbr execute_batch");

    let rb_brdf = find_rb(&batch.readback_buffers, ID_RB_BRDF);
    let rb_env0 = find_rb(&batch.readback_buffers, ID_RB_ENV0);
    let rb_env3 = find_rb(&batch.readback_buffers, ID_RB_ENV3);
    let rb_floor = find_rb(&batch.readback_buffers, ID_RB_FLOOR);

    let mut max_brdf_err = 0.0f32;
    let mut max_energy_sum = 0.0f32;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let g = read_rg16f_tex(rb_brdf, brdf_pitch, x, y);
            let e = cpu_brdf[(y * IMG_W + x) as usize];
            max_brdf_err = max_brdf_err
                .max((g[0] - e[0]).abs())
                .max((g[1] - e[1]).abs());
            max_energy_sum = max_energy_sum.max(g[0] + g[1]);
        }
    }

    let mut env0_peak = 0.0f32;
    let mut max_env0_err = 0.0f32;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let g = read_rgba16f_tex(rb_env0, env0_pitch, x, y);
            let e = cpu_env_mips[0][(y * IMG_W + x) as usize];
            env0_peak = env0_peak.max(g[0]);
            for ch in 0..3 {
                max_env0_err = max_env0_err.max((g[ch] - e[ch]).abs());
            }
        }
    }
    let mut env3_peak = 0.0f32;
    let mut max_env3_err = 0.0f32;
    for y in 0..env3_h {
        for x in 0..env3_w {
            let g = read_rgba16f_tex(rb_env3, env3_pitch, x, y);
            let e = cpu_env_mips[3][(y * env3_w + x) as usize];
            env3_peak = env3_peak.max(g[0]);
            for ch in 0..3 {
                max_env3_err = max_env3_err.max((g[ch] - e[ch]).abs());
            }
        }
    }

    let mut exact = 0u32;
    let mut max_lsb_err = 0u8;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let g = read_rgba8(rb_floor, floor_pitch, x, y);
            let e = cpu_final[(y * IMG_W + x) as usize];
            if g == e {
                exact += 1;
            }
            for ch in 0..4 {
                let diff = g[ch].abs_diff(e[ch]);
                max_lsb_err = max_lsb_err.max(diff);
                assert!(
                    diff <= 3,
                    "ggx_brdf_pbr pixel ({x},{y}) ch={ch} mismatch: gpu={g:?} cpu={e:?}"
                );
            }
        }
    }

    // Metallic gold top-left (smooth) vs dielectric blue bottom-right (rough).
    let metal_smooth = read_rgba8(rb_floor, floor_pitch, 10, 12);
    let metal_rough = read_rgba8(rb_floor, floor_pitch, 54, 12);
    let diel_rough = read_rgba8(rb_floor, floor_pitch, 54, 52);

    eprintln!(
        "[entry820 ggx_brdf_pbr] adapter=`{}` max_brdf_err={max_brdf_err:.5} max_energy={max_energy_sum:.3} env_peak=(m0:{env0_peak:.3}, m3:{env3_peak:.3}) env_err=(m0:{max_env0_err:.4}, m3:{max_env3_err:.4}) metal_smooth={metal_smooth:?} metal_rough={metal_rough:?} diel_rough={diel_rough:?} pixels=4096/4096 exact={exact} max_lsb_err={max_lsb_err}",
        caps.device_name,
    );

    assert!(
        max_brdf_err < 0.006,
        "BRDF LUT error too high: {max_brdf_err}"
    );
    assert!(
        max_energy_sum <= 1.06,
        "BRDF LUT energy sum exceeded physical bound: {max_energy_sum}"
    );
    assert!(
        env0_peak > env3_peak * 1.45,
        "expected strong specular mip peak energy falloff: m0={env0_peak:.3} m3={env3_peak:.3}"
    );
    assert!(max_env0_err < 0.02, "prefilter mip0 err {max_env0_err}");
    assert!(max_env3_err < 0.03, "prefilter mip3 err {max_env3_err}");
    assert!(
        i32::from(metal_rough[0]) > i32::from(metal_rough[2]) + 30,
        "expected warm gold metallic tint: {metal_rough:?}"
    );
    assert!(
        i32::from(metal_smooth[0]) + i32::from(metal_smooth[1]) + i32::from(metal_smooth[2])
            > i32::from(metal_rough[0]) + i32::from(metal_rough[1]) + i32::from(metal_rough[2]),
        "expected smooth metal specular highlight brighter than rough metal: smooth={metal_smooth:?} rough={metal_rough:?}"
    );
    assert!(
        i32::from(diel_rough[2]) > i32::from(diel_rough[0]) + 30,
        "expected cool blue dielectric tint: {diel_rough:?}"
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            ID_PF_CB,
            ID_BRDF_TEX,
            ID_ENV_TEX,
            ID_FLOOR_TEX,
            ID_RB_BRDF,
            ID_RB_ENV0,
            ID_RB_ENV3,
            ID_RB_FLOOR,
        ],
        "ggx_brdf_pbr",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: GPU groupshared Exclusive Prefix Sum Compaction + Indirect Soft Particles
// ============================================================================

const NUM_PARTICLES: u32 = 1024;
const SCAN_GROUP_SIZE: u32 = 256;
const NUM_SCAN_BLOCKS: u32 = NUM_PARTICLES / SCAN_GROUP_SIZE; // 4

const PARTICLE_LOCAL_SCAN_CS: &str = r#"
struct Particle {
    float4 pos_rad_alpha; // xy = ndc center, z = radius, w = alpha
    float4 color_life;    // rgb = color, w = life (> 0 means alive)
};

StructuredBuffer<Particle> gParticlesIn : register(t0);
RWStructuredBuffer<uint> gLocalPrefix : register(u0);
RWStructuredBuffer<uint> gBlockSums : register(u1);

groupshared uint s_data[256];

[numthreads(256, 1, 1)]
void main(
    uint3 gid : SV_DispatchThreadID,
    uint3 gtid : SV_GroupThreadID,
    uint3 group_id : SV_GroupID
) {
    uint lid = gtid.x;
    uint alive = (gParticlesIn[gid.x].color_life.w > 0.0) ? 1u : 0u;
    s_data[lid] = alive;
    GroupMemoryBarrierWithGroupSync();

    // Blelloch up-sweep (reduce) phase
    for (uint stride = 1u; stride < 256u; stride <<= 1u) {
        uint idx = (lid + 1u) * (stride << 1u) - 1u;
        if (idx < 256u) {
            s_data[idx] += s_data[idx - stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (lid == 0u) {
        gBlockSums[group_id.x] = s_data[255u];
        s_data[255u] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    // Blelloch down-sweep phase
    for (uint stride2 = 128u; stride2 > 0u; stride2 >>= 1u) {
        uint idx = (lid + 1u) * (stride2 << 1u) - 1u;
        if (idx < 256u) {
            uint t = s_data[idx - stride2];
            s_data[idx - stride2] = s_data[idx];
            s_data[idx] += t;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    gLocalPrefix[gid.x] = s_data[lid];
}
"#;

const PARTICLE_BLOCK_SCAN_CS: &str = r#"
StructuredBuffer<uint> gBlockSums : register(t0);
RWStructuredBuffer<uint> gBlockOffsets : register(u0);
RWStructuredBuffer<uint> gIndirectArgs : register(u1);

groupshared uint s_blocks[4];

[numthreads(4, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID) {
    uint lid = gtid.x;
    s_blocks[lid] = gBlockSums[lid];
    GroupMemoryBarrierWithGroupSync();

    // Blelloch up-sweep over 4 block sums
    for (uint stride = 1u; stride < 4u; stride <<= 1u) {
        uint idx = (lid + 1u) * (stride << 1u) - 1u;
        if (idx < 4u) {
            s_blocks[idx] += s_blocks[idx - stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (lid == 0u) {
        uint total_alive = s_blocks[3u];
        gIndirectArgs[0] = 6u;          // VertexCountPerInstance (2 triangles = 6 verts)
        gIndirectArgs[1] = total_alive; // InstanceCount
        gIndirectArgs[2] = 0u;          // StartVertexLocation
        gIndirectArgs[3] = 0u;          // StartInstanceLocation
        s_blocks[3u] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    // Blelloch down-sweep over 4 block sums
    for (uint stride2 = 2u; stride2 > 0u; stride2 >>= 1u) {
        uint idx = (lid + 1u) * (stride2 << 1u) - 1u;
        if (idx < 4u) {
            uint t = s_blocks[idx - stride2];
            s_blocks[idx - stride2] = s_blocks[idx];
            s_blocks[idx] += t;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    gBlockOffsets[lid] = s_blocks[lid];
}
"#;

const PARTICLE_SCATTER_CS: &str = r#"
struct Particle {
    float4 pos_rad_alpha;
    float4 color_life;
};

StructuredBuffer<Particle> gParticlesIn : register(t0);
StructuredBuffer<uint> gLocalPrefix : register(t1);
StructuredBuffer<uint> gBlockOffsets : register(t2);
RWStructuredBuffer<Particle> gCompacted : register(u0);
RWStructuredBuffer<uint> gCompactedSrcIdx : register(u1);

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID, uint3 group_id : SV_GroupID) {
    Particle p = gParticlesIn[gid.x];
    if (p.color_life.w > 0.0) {
        uint dst = gLocalPrefix[gid.x] + gBlockOffsets[group_id.x];
        gCompacted[dst] = p;
        gCompactedSrcIdx[dst] = gid.x;
    }
}
"#;

const PARTICLE_QUAD_VS: &str = r#"
struct Particle {
    float4 pos_rad_alpha;
    float4 color_life;
};

StructuredBuffer<Particle> gCompacted : register(t0);

struct VsOut {
    float4 pos   : SV_Position;
    float2 uv    : TEXCOORD0;
    float4 color : COLOR0;
};

VsOut main(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    Particle p = gCompacted[iid];
    float2 corner = float2(0.0, 0.0);
    if (vid == 0u) corner = float2(-1.0, -1.0);
    else if (vid == 1u) corner = float2( 1.0, -1.0);
    else if (vid == 2u) corner = float2( 1.0,  1.0);
    else if (vid == 3u) corner = float2(-1.0, -1.0);
    else if (vid == 4u) corner = float2( 1.0,  1.0);
    else corner = float2(-1.0,  1.0);

    float2 ndc = p.pos_rad_alpha.xy + corner * p.pos_rad_alpha.z;
    VsOut o;
    o.pos = float4(ndc, 0.5, 1.0);
    o.uv = corner;
    o.color = float4(p.color_life.rgb, p.pos_rad_alpha.w);
    return o;
}
"#;

const PARTICLE_QUAD_PS: &str = r#"
struct PsIn {
    float4 pos   : SV_Position;
    float2 uv    : TEXCOORD0;
    float4 color : COLOR0;
};

float4 main(PsIn input) : SV_Target {
    float r2 = dot(input.uv, input.uv);
    float falloff = saturate(1.0 - r2);
    float soft_alpha = falloff * falloff * input.color.a;
    return float4(input.color.rgb, soft_alpha);
}
"#;

#[derive(Clone, Copy)]
struct ParticleCpu {
    pos: [f32; 2],
    radius: f32,
    alpha: f32,
    color: [f32; 3],
    life: f32,
}

#[test]
fn entry820_gpu_prefix_sum_stream_compaction_and_indirect_particles_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("prefix_sum_particles") else {
        return;
    };

    let (local_spv, local_b) = compile_hlsl_stage(
        "particle_local_scan_cs.hlsl",
        PARTICLE_LOCAL_SCAN_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (block_spv, block_b) = compile_hlsl_stage(
        "particle_block_scan_cs.hlsl",
        PARTICLE_BLOCK_SCAN_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (scatter_spv, scatter_b) = compile_hlsl_stage(
        "particle_scatter_cs.hlsl",
        PARTICLE_SCATTER_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (quad_vs_spv, quad_vs_b) = compile_hlsl_stage(
        "particle_quad_vs.hlsl",
        PARTICLE_QUAD_VS,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (quad_ps_spv, quad_ps_b) = compile_hlsl_stage(
        "particle_quad_ps.hlsl",
        PARTICLE_QUAD_PS,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let quad_gfx_b = merge_bindings(&[&quad_vs_b, &quad_ps_b]);

    // Generate 1,024 deterministic mixed alive/dead particles across 3 overlapping plumes.
    let mut particles = Vec::<ParticleCpu>::with_capacity(NUM_PARTICLES as usize);
    let mut cpu_live_indices = Vec::<u32>::new();
    let mut cpu_compacted = Vec::<ParticleCpu>::new();
    let mut rng = 0x820C_CAFEu32;
    let lcg_u32 = |state: &mut u32| -> u32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *state
    };
    let lcg_f32 = |state: &mut u32, lo: f32, hi: f32| -> f32 {
        let u = (lcg_u32(state) >> 8) as f32 / ((1u32 << 24) as f32);
        lo + (hi - lo) * u
    };

    for i in 0..NUM_PARTICLES {
        // Non-uniform alive pattern across the 4 blocks so every block sum is distinct.
        let h = lcg_u32(&mut rng) % 100;
        let threshold = match i / SCAN_GROUP_SIZE {
            0 => 42,
            1 => 58,
            2 => 35,
            _ => 65,
        };
        let alive = h < threshold;
        let plume = i % 3;
        let (cx, cy, base_col) = match plume {
            0 => (-0.38f32, 0.22f32, [0.95f32, 0.42, 0.14]), // warm fire plume
            1 => (0.36f32, 0.18f32, [0.18f32, 0.68, 0.96]),  // cool plasma plume
            _ => (0.00f32, -0.34f32, [0.30f32, 0.92, 0.48]), // emerald spark plume
        };
        let px = cx + lcg_f32(&mut rng, -0.34, 0.34);
        let py = cy + lcg_f32(&mut rng, -0.28, 0.28);
        // Modest alpha so additive stacks without instant saturation.
        let radius = lcg_f32(&mut rng, 0.06, 0.13);
        let alpha = lcg_f32(&mut rng, 0.035, 0.075);
        let life = if alive {
            lcg_f32(&mut rng, 0.15, 1.0)
        } else {
            0.0
        };
        let p = ParticleCpu {
            pos: [px, py],
            radius,
            alpha,
            color: base_col,
            life,
        };
        particles.push(p);
        if alive {
            cpu_live_indices.push(i);
            cpu_compacted.push(p);
        }
    }
    let expected_live_count = cpu_compacted.len() as u32;
    assert!(
        (450..=580).contains(&expected_live_count),
        "expected ~512 live particles, got {expected_live_count}"
    );

    let mut particles_bytes = Vec::with_capacity(NUM_PARTICLES as usize * 32);
    for p in &particles {
        for f in [
            p.pos[0], p.pos[1], p.radius, p.alpha, p.color[0], p.color[1], p.color[2], p.life,
        ] {
            particles_bytes.extend_from_slice(&f.to_le_bytes());
        }
    }

    // CPU reference rasterizer for additive alpha-blended soft particles.
    let clear_bg = [8u8, 10, 16, 255];
    let mut cpu_fb = vec![
        [
            f32::from(clear_bg[0]) / 255.0,
            f32::from(clear_bg[1]) / 255.0,
            f32::from(clear_bg[2]) / 255.0,
            1.0f32,
        ];
        (IMG_W * IMG_H) as usize
    ];
    for p in &cpu_compacted {
        let x0 = p.pos[0] - p.radius;
        let x1 = p.pos[0] + p.radius;
        let y0 = p.pos[1] - p.radius;
        let y1 = p.pos[1] + p.radius;
        for y in 0..IMG_H {
            let ndc_y = 1.0 - ((y as f32 + 0.5) / IMG_H as f32) * 2.0;
            if ndc_y < y0 || ndc_y > y1 {
                continue;
            }
            let ly = (ndc_y - p.pos[1]) / p.radius;
            for x in 0..IMG_W {
                let ndc_x = ((x as f32 + 0.5) / IMG_W as f32) * 2.0 - 1.0;
                if ndc_x < x0 || ndc_x > x1 {
                    continue;
                }
                let lx = (ndc_x - p.pos[0]) / p.radius;
                let r2 = lx * lx + ly * ly;
                let falloff = (1.0 - r2).clamp(0.0, 1.0);
                let soft_alpha = falloff * falloff * p.alpha;
                let dst = &mut cpu_fb[(y * IMG_W + x) as usize];
                for (d, &c) in dst.iter_mut().zip(p.color.iter()) {
                    // Simulate 8-bit UNORM additive blending accumulation.
                    *d = (*d + c * soft_alpha).clamp(0.0, 1.0);
                }
                dst[3] = (dst[3] + soft_alpha).clamp(0.0, 1.0);
            }
        }
    }
    let cpu_color: Vec<[u8; 4]> = cpu_fb
        .iter()
        .map(|c| {
            [
                quantize_unorm8(c[0]),
                quantize_unorm8(c[1]),
                quantize_unorm8(c[2]),
                quantize_unorm8(c[3]),
            ]
        })
        .collect();

    const ID_PARTICLES_UP: u64 = 820_301;
    const ID_LOCAL_PREFIX: u64 = 820_302;
    const ID_BLOCK_SUMS: u64 = 820_303;
    const ID_BLOCK_OFFSETS: u64 = 820_304;
    const ID_INDIRECT_ARGS: u64 = 820_305;
    const ID_COMPACTED: u64 = 820_306;
    const ID_COMPACTED_IDX: u64 = 820_307;
    const ID_COLOR_TEX: u64 = 820_308;
    const ID_RB_INDIRECT: u64 = 820_309;
    const ID_RB_COMPACTED: u64 = 820_310;
    const ID_RB_COMPACTED_IDX: u64 = 820_311;
    const ID_RB_COLOR: u64 = 820_312;

    const PSO_LOCAL_SCAN: u64 = 820_350;
    const PSO_BLOCK_SCAN: u64 = 820_351;
    const PSO_SCATTER: u64 = 820_352;
    const PSO_PARTICLES: u64 = 820_353;

    let prefix_bytes = u64::from(NUM_PARTICLES) * 4;
    let block_bytes = u64::from(NUM_SCAN_BLOCKS) * 4;
    let compacted_bytes = u64::from(NUM_PARTICLES) * 32;
    let color_pitch = aligned_pitch(IMG_W * 4);
    let color_bytes = u64::from(color_pitch) * u64::from(IMG_H);

    let resources = [
        make_buffer_spec(ID_PARTICLES_UP, compacted_bytes, true, false),
        make_buffer_spec(ID_LOCAL_PREFIX, prefix_bytes, false, false),
        make_buffer_spec(ID_BLOCK_SUMS, block_bytes, false, false),
        make_buffer_spec(ID_BLOCK_OFFSETS, block_bytes, false, false),
        make_buffer_spec(ID_INDIRECT_ARGS, 16, false, false),
        make_buffer_spec(ID_COMPACTED, compacted_bytes, false, false),
        make_buffer_spec(ID_COMPACTED_IDX, prefix_bytes, false, false),
        make_tex2d_spec(
            ID_COLOR_TEX,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(ID_RB_INDIRECT, 16, false, true),
        make_buffer_spec(ID_RB_COMPACTED, compacted_bytes, false, true),
        make_buffer_spec(ID_RB_COMPACTED_IDX, prefix_bytes, false, true),
        make_buffer_spec(ID_RB_COLOR, color_bytes, false, true),
    ];

    let mut particle_pso = make_gfx_pso(
        PSO_PARTICLES,
        quad_vs_spv,
        Some(quad_ps_spv),
        quad_gfx_b,
        vec![],
        vec![],
        [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
        1,
        0,
        false,
        false,
        D3D12_COMPARISON_FUNC_NEVER,
    );
    particle_pso.blend_enable[0] = true;
    particle_pso.src_blend[0] = D3D12_BLEND_SRC_ALPHA;
    particle_pso.dst_blend[0] = D3D12_BLEND_ONE;
    particle_pso.blend_op[0] = D3D12_BLEND_OP_ADD;
    particle_pso.src_blend_alpha[0] = D3D12_BLEND_ONE;
    particle_pso.dst_blend_alpha[0] = D3D12_BLEND_ONE;
    particle_pso.blend_op_alpha[0] = D3D12_BLEND_OP_ADD;

    let gfx_psos = [particle_pso];
    let cmp_psos = [
        D3d12ExecComputePsoSpec {
            id: PSO_LOCAL_SCAN,
            cs_spirv: local_spv,
            bindings: local_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_BLOCK_SCAN,
            cs_spirv: block_spv,
            bindings: block_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_SCATTER,
            cs_spirv: scatter_spv,
            bindings: scatter_b.clone(),
        },
    ];

    let b_loc_in = find_binding(&local_b, &[2], 0);
    let b_loc_pre = find_binding(&local_b, &[4], 0);
    let b_loc_sums = find_binding(&local_b, &[4], 1);

    let b_blk_sums = find_binding(&block_b, &[2], 0);
    let b_blk_offs = find_binding(&block_b, &[4], 0);
    let b_blk_args = find_binding(&block_b, &[4], 1);

    let b_sc_in = find_binding(&scatter_b, &[2], 0);
    let b_sc_pre = find_binding(&scatter_b, &[2], 1);
    let b_sc_offs = find_binding(&scatter_b, &[2], 2);
    let b_sc_out = find_binding(&scatter_b, &[4], 0);
    let b_sc_idx = find_binding(&scatter_b, &[4], 1);

    let b_vs_compacted = find_binding(&quad_vs_b, &[2], 0);

    let cmds = [
        // Pass 1: Local workgroup exclusive prefix sum (4 groups x 256 threads).
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_LOCAL_SCAN,
            bindings: vec![
                storage_buf_slot(
                    b_loc_in,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_PARTICLES_UP,
                    0,
                    compacted_bytes,
                ),
                storage_buf_slot(
                    b_loc_pre,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_LOCAL_PREFIX,
                    0,
                    prefix_bytes,
                ),
                storage_buf_slot(
                    b_loc_sums,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_BLOCK_SUMS,
                    0,
                    block_bytes,
                ),
            ],
            x: NUM_SCAN_BLOCKS,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            ID_LOCAL_PREFIX,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_BLOCK_SUMS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        // Pass 2: Block-sum exclusive prefix sum + DrawInstanced indirect arg emission.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_BLOCK_SCAN,
            bindings: vec![
                storage_buf_slot(
                    b_blk_sums,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_BLOCK_SUMS,
                    0,
                    block_bytes,
                ),
                storage_buf_slot(
                    b_blk_offs,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_BLOCK_OFFSETS,
                    0,
                    block_bytes,
                ),
                storage_buf_slot(
                    b_blk_args,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_INDIRECT_ARGS,
                    0,
                    16,
                ),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            ID_BLOCK_OFFSETS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_INDIRECT_ARGS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        // Pass 3: Order-preserving stream compaction scatter.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_SCATTER,
            bindings: vec![
                storage_buf_slot(
                    b_sc_in,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_PARTICLES_UP,
                    0,
                    compacted_bytes,
                ),
                storage_buf_slot(
                    b_sc_pre,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_LOCAL_PREFIX,
                    0,
                    prefix_bytes,
                ),
                storage_buf_slot(
                    b_sc_offs,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_BLOCK_OFFSETS,
                    0,
                    block_bytes,
                ),
                storage_buf_slot(
                    b_sc_out,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_COMPACTED,
                    0,
                    compacted_bytes,
                ),
                storage_buf_slot(
                    b_sc_idx,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_COMPACTED_IDX,
                    0,
                    prefix_bytes,
                ),
            ],
            x: NUM_SCAN_BLOCKS,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            ID_COMPACTED,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        // Pass 4: Rasterize additive soft particle quads via DrawIndirect.
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_COLOR_TEX, 0)],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_COLOR_TEX,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [
                f32::from(clear_bg[0]) / 255.0,
                f32::from(clear_bg[1]) / 255.0,
                f32::from(clear_bg[2]) / 255.0,
                1.0,
            ],
            rects: vec![],
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawIndirect {
            pso_id: PSO_PARTICLES,
            bindings: vec![storage_buf_slot(
                b_vs_compacted,
                SHADER_STAGE_VERTEX_BIT,
                ID_COMPACTED,
                0,
                compacted_bytes,
            )],
            arg_buf_id: ID_INDIRECT_ARGS,
            arg_offset: 0,
            count_buf_id: None,
            count_offset: 0,
            max_count: 1,
            stride: 16,
        },
        // Readbacks for indirect args, compacted particles + source indices, and blended color.
        barrier_cmd(
            ID_INDIRECT_ARGS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            ID_COMPACTED,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            ID_COMPACTED_IDX,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            ID_COLOR_TEX,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_RB_INDIRECT,
            dst_offset: 0,
            src_id: ID_INDIRECT_ARGS,
            src_offset: 0,
            num_bytes: 16,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_RB_COMPACTED,
            dst_offset: 0,
            src_id: ID_COMPACTED,
            src_offset: 0,
            num_bytes: compacted_bytes,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_RB_COMPACTED_IDX,
            dst_offset: 0,
            src_id: ID_COMPACTED_IDX,
            src_offset: 0,
            num_bytes: prefix_bytes,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_COLOR,
            dst_offset: 0,
            row_pitch: color_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: ID_COLOR_TEX,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(ID_PARTICLES_UP, particles_bytes.as_slice())],
            &[
                (ID_RB_INDIRECT, 16),
                (ID_RB_COMPACTED, compacted_bytes as usize),
                (ID_RB_COMPACTED_IDX, prefix_bytes as usize),
                (ID_RB_COLOR, color_bytes as usize),
            ],
            &gfx_psos,
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("prefix_sum_particles execute_batch");

    let rb_ind = find_rb(&batch.readback_buffers, ID_RB_INDIRECT);
    let rb_comp = find_rb(&batch.readback_buffers, ID_RB_COMPACTED);
    let rb_idx = find_rb(&batch.readback_buffers, ID_RB_COMPACTED_IDX);
    let rb_col = find_rb(&batch.readback_buffers, ID_RB_COLOR);

    let ind_vtx = read_u32_le(rb_ind, 0);
    let ind_inst = read_u32_le(rb_ind, 1);
    let ind_sv = read_u32_le(rb_ind, 2);
    let ind_si = read_u32_le(rb_ind, 3);
    assert_eq!(
        [ind_vtx, ind_inst, ind_sv, ind_si],
        [6, expected_live_count, 0, 0],
        "DrawInstanced indirect args mismatch"
    );

    // Verify strict order preservation and exact compacted payload for every surviving particle.
    let mut prev_src = None;
    for (slot, (&exp_src, exp_p)) in cpu_live_indices
        .iter()
        .zip(cpu_compacted.iter())
        .enumerate()
    {
        let got_src = read_u32_le(rb_idx, slot);
        assert_eq!(
            got_src, exp_src,
            "compacted slot {slot} order mismatch: gpu={got_src} cpu={exp_src}"
        );
        if let Some(prev) = prev_src {
            assert!(got_src > prev, "compacted indices must strictly increase");
        }
        prev_src = Some(got_src);

        let base = slot * 8;
        let gx = read_f32_le(rb_comp, base);
        let gy = read_f32_le(rb_comp, base + 1);
        let gr = read_f32_le(rb_comp, base + 2);
        let glife = read_f32_le(rb_comp, base + 7);
        assert!(
            (gx - exp_p.pos[0]).abs() < 1e-6
                && (gy - exp_p.pos[1]).abs() < 1e-6
                && (gr - exp_p.radius).abs() < 1e-6
                && (glife - exp_p.life).abs() < 1e-6,
            "compacted particle {slot} payload mismatch"
        );
    }

    let mut exact = 0u32;
    let mut max_lsb_err = 0u8;
    let mut bright_px = 0u32;
    let mut lit_px = 0u32;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let g = read_rgba8(rb_col, color_pitch, x, y);
            let e = cpu_color[(y * IMG_W + x) as usize];
            let luma_sum = i32::from(g[0]) + i32::from(g[1]) + i32::from(g[2]);
            if luma_sum > 60 {
                lit_px += 1;
            }
            if luma_sum > 200 {
                bright_px += 1;
            }
            if g == e {
                exact += 1;
            }
            for ch in 0..4 {
                let diff = g[ch].abs_diff(e[ch]);
                max_lsb_err = max_lsb_err.max(diff);
                // Additive blending over ~150 overlapping soft particles into 8-bit UNORM can
                // accumulate small per-draw rounding differences between GPU and float CPU oracle.
                assert!(
                    diff <= 14,
                    "prefix_sum_particles pixel ({x},{y}) ch={ch} mismatch: gpu={g:?} cpu={e:?}"
                );
            }
        }
    }

    let corner_bg = read_rgba8(rb_col, color_pitch, 1, 1);
    eprintln!(
        "[entry820 prefix_sum_particles] adapter=`{}` live={ind_inst}/{NUM_PARTICLES} order_exact={ind_inst}/{ind_inst} lit_px={lit_px} bright_px={bright_px} corner_bg={corner_bg:?} pixels=4096/4096 exact={exact} max_lsb_err={max_lsb_err}",
        caps.device_name,
    );

    assert_eq!(corner_bg, clear_bg, "corner pixel should remain clear bg");
    assert!(
        lit_px > 1200,
        "expected substantial additive soft-particle plume coverage, got {lit_px}"
    );
    assert!(
        bright_px >= 20,
        "expected bright additive overlap hotspot cores, got {bright_px}"
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            ID_PARTICLES_UP,
            ID_LOCAL_PREFIX,
            ID_BLOCK_SUMS,
            ID_BLOCK_OFFSETS,
            ID_INDIRECT_ARGS,
            ID_COMPACTED,
            ID_COMPACTED_IDX,
            ID_COLOR_TEX,
            ID_RB_INDIRECT,
            ID_RB_COMPACTED,
            ID_RB_COMPACTED_IDX,
            ID_RB_COLOR,
        ],
        "prefix_sum_particles",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
