//! Entry #790: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//!
//! 1. **Tiled Light Culling + Forward+ Multi-Light Shading (`entry790_tiled_light_culling_and_forward_plus_dual_adapter`):**
//!    - Splits a `64x64` screen into `8x8` tiles (`64` tiles) with `32` structured point lights.
//!    - Compute pass (`cs_5_0`) uses `groupshared` tile counters + `InterlockedAdd` to cull lights
//!      per tile and compact per-tile light indices plus `(offset, count)` headers into
//!      `RWStructuredBuffer`s.
//!    - Graphics Forward+ shading pass (`vs_5_0` + `ps_5_0`) reads each pixel's tile header and
//!      iterates strictly over its culled light list to accumulate attenuated multi-light diffuse
//!      lighting into `RGBA8_UNORM`.
//!    - Verifies exact per-tile light counts and sorted light index sets (`64/64` tiles) plus
//!      exact lit pixels (`4096/4096`) against the CPU reference on both RTX 4060 Ti and Lavapipe.
//!
//! 2. **Reversed-Z Hi-Z Occlusion Pyramid + AABB Occlusion Culling (`entry790_reversed_z_hiz_pyramid_and_occlusion_cull_dual_adapter`):**
//!    - Renders occluder geometry into a `64x64` reversed-Z `D32_FLOAT` (`R32_TYPELESS`) depth
//!      buffer (`near = 1.0`, `far = 0.0`, `GREATER_EQUAL` depth test).
//!    - Builds a 7-mip (`64 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1`) conservative Hi-Z min-depth pyramid
//!      in `R32_FLOAT` using per-mip SRV/UAV views with explicit UAV barriers between mip dispatches.
//!    - Dispatches an occlusion-test compute shader testing `32` candidate AABBs (visible in front,
//!      partially visible across occluder edges, fully occluded behind walls, and multi-mip coverage)
//!      by sampling the appropriate Hi-Z mip via `SampleLevel`.
//!    - Verifies bit-exact readback of all `7` mip levels (`5461/5461` texels) and `32/32` exact
//!      visibility results on both RTX 4060 Ti and Lavapipe.
//!
//! 3. **3D Volumetric Froxel Fog Injection, Beer-Lambert Integration, and Aerial Perspective Composite (`entry790_volumetric_froxel_3d_injection_integration_composite_dual_adapter`):**
//!    - Injects spatially varying extinction density and colored localized scattering into a
//!      `32x32x16` `R16G16B16A16_FLOAT` `Texture3D` via compute UAV.
//!    - Integrates front-to-back Beer-Lambert transmittance (`exp(-sigma * dz)`) and energy-conserving
//!      in-scattering across all `16` depth slices into a second `32x32x16` `Texture3D` UAV.
//!    - Composites aerial perspective fog onto a `64x64` multi-depth scene (`RGBA16_FLOAT`) via
//!      trilinear `SampleLevel` across near, mid-near, mid-far, and far depth bands.
//!    - Verifies monotonic transmittance decay across all `16` slices and exact composited pixels
//!      (`4096/4096`) against the CPU reference on both RTX 4060 Ti and Lavapipe.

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
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_TYPELESS: u32 = 39;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE3D: u32 = 8;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE3D: u32 = 8;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_GREATER_EQUAL: u32 = 7;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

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
    let base = if cfg!(windows) && Path::new(r"D:\AnotherLayer-cache\tmp").exists() {
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry790")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry790_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry790 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry790] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry790 skip] {label}: executor init failed ({e:?})");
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

const fn align_up_u64(val: u64, align: u64) -> u64 {
    if align <= 1 {
        return val;
    }
    val.div_ceil(align) * align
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
            dimension: 4, // D3D12_RESOURCE_DIMENSION_TEXTURE3D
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

fn read_u32(bytes: &[u8], byte_offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[byte_offset],
        bytes[byte_offset + 1],
        bytes[byte_offset + 2],
        bytes[byte_offset + 3],
    ])
}

fn read_f32(bytes: &[u8], byte_offset: usize) -> f32 {
    f32::from_le_bytes([
        bytes[byte_offset],
        bytes[byte_offset + 1],
        bytes[byte_offset + 2],
        bytes[byte_offset + 3],
    ])
}

fn push_f32s(dst: &mut Vec<u8>, vals: &[f32]) {
    for &v in vals {
        dst.extend_from_slice(&v.to_le_bytes());
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127i32 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | ((e as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        if mant == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        return f32::from_bits(sign | 0x7FC0_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (mant << 13))
}

fn read_rgba16f(bytes: &[u8], pitch: u32, x: u32, y: u32) -> [f32; 4] {
    let off = (y * pitch + x * 8) as usize;
    [
        f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]])),
        f16_to_f32(u16::from_le_bytes([bytes[off + 2], bytes[off + 3]])),
        f16_to_f32(u16::from_le_bytes([bytes[off + 4], bytes[off + 5]])),
        f16_to_f32(u16::from_le_bytes([bytes[off + 6], bytes[off + 7]])),
    ]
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
        "[entry790 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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

fn buf_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    resource_id: u64,
    size: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id,
            offset: 0,
            size,
        },
    }
}

fn tex2d_srv_slot(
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

fn tex2d_uav_slot(
    slot: D3d12ExecShaderBindingSpec,
    resource_id: u64,
    mip_slice: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages: SHADER_STAGE_COMPUTE_BIT,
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
    max_lod: f32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter,
            address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: D3D12_COMPARISON_FUNC_NEVER,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod,
        },
    }
}

fn inline_u32s_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    words: &[u32],
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::InlineConstants {
            words: words.to_vec(),
        },
    }
}

// ============================================================================
// Test 1: Tiled Light Culling + Forward+ Multi-Light Shading
// ============================================================================

#[derive(Clone, Copy)]
struct PointLightCpu {
    pos: [f32; 3],
    radius: f32,
    color: [f32; 3],
    intensity: f32,
}

fn build_32_point_lights() -> [PointLightCpu; 32] {
    // 32 deterministic lights spanning small localized bulbs, medium cluster lights,
    // and broad quadrant lights, positioned cleanly so no tile AABB distance sits on a radius tie.
    let mut lights = [PointLightCpu {
        pos: [0.0; 3],
        radius: 1.0,
        color: [1.0; 3],
        intensity: 1.0,
    }; 32];

    let palette: [[f32; 3]; 8] = [
        [1.00, 0.30, 0.20], // warm red
        [0.25, 0.95, 0.35], // emerald
        [0.25, 0.45, 1.00], // cobalt
        [1.00, 0.85, 0.25], // gold
        [0.90, 0.30, 0.95], // magenta
        [0.20, 0.90, 0.95], // cyan
        [1.00, 0.55, 0.20], // orange
        [0.75, 0.85, 1.00], // ice blue
    ];

    for (i, slot) in lights.iter_mut().enumerate() {
        let gx = (i % 8) as f32;
        let gy = (i / 8) as f32;
        // Distribute centers across [3.5 .. 60.5] x [4.5 .. 59.5]
        let lx = 3.5 + gx * 8.1 + if (i & 1) == 0 { 0.25 } else { -0.25 };
        let ly = 5.25 + gy * 16.2 + ((i % 3) as f32 - 1.0) * 2.1;
        let lz = 2.0 + (i % 4) as f32 * 0.75;
        let radius = match i % 5 {
            0 => 7.25,  // tight local light (1-4 tiles)
            1 => 11.75, // small cluster
            2 => 15.25, // medium light
            3 => 9.50,  // focused accent
            _ => 21.50, // wide quadrant wash
        };
        let intensity = 0.22 + (i % 4) as f32 * 0.08;
        *slot = PointLightCpu {
            pos: [lx, ly, lz],
            radius,
            color: palette[i % palette.len()],
            intensity,
        };
    }
    lights
}

#[test]
fn entry790_tiled_light_culling_and_forward_plus_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("tiled_light_cull_fwd_plus") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const TILE_SIZE: u32 = 8;
    const TILES_X: u32 = W / TILE_SIZE;
    const TILES_Y: u32 = H / TILE_SIZE;
    const NUM_TILES: u32 = TILES_X * TILES_Y;
    const NUM_LIGHTS: u32 = 32;
    const MAX_INDICES: u32 = NUM_TILES * NUM_LIGHTS;

    const BUF_LIGHTS: u64 = 790_101;
    const BUF_TILE_HEADERS: u64 = 790_102;
    const BUF_TILE_INDICES: u64 = 790_103;
    const BUF_GLOBAL_COUNTER: u64 = 790_104;
    const TEX_LIT_COLOR: u64 = 790_105;
    const RB_TILE_HEADERS: u64 = 790_110;
    const RB_TILE_INDICES: u64 = 790_111;
    const RB_GLOBAL_COUNTER: u64 = 790_112;
    const RB_LIT_COLOR: u64 = 790_113;

    const PSO_CS_CULL: u64 = 790_150;
    const PSO_GFX_SHADE: u64 = 790_151;

    let lights = build_32_point_lights();
    let mut lights_bytes = Vec::with_capacity(NUM_LIGHTS as usize * 32);
    for l in &lights {
        push_f32s(
            &mut lights_bytes,
            &[
                l.pos[0],
                l.pos[1],
                l.pos[2],
                l.radius,
                l.color[0],
                l.color[1],
                l.color[2],
                l.intensity,
            ],
        );
    }

    let cull_cs_hlsl = r#"
struct PointLight {
    float4 pos_radius;
    float4 color_intensity;
};

struct TileHeader {
    uint offset;
    uint count;
};

StructuredBuffer<PointLight> g_lights : register(t0);
RWStructuredBuffer<TileHeader> g_tile_headers : register(u0);
RWStructuredBuffer<uint> g_tile_indices : register(u1);
RWStructuredBuffer<uint> g_global_counter : register(u2);

groupshared uint gs_tile_count;
groupshared uint gs_tile_indices[32];
groupshared uint gs_global_offset;

[numthreads(8, 8, 1)]
void CSMain(uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {
    if (gidx == 0u) {
        gs_tile_count = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    float2 tile_min = float2(float(gid.x * 8u), float(gid.y * 8u));
    float2 tile_max = tile_min + float2(8.0, 8.0);

    if (gidx < 32u) {
        PointLight l = g_lights[gidx];
        float2 closest = clamp(l.pos_radius.xy, tile_min, tile_max);
        float2 dxy = l.pos_radius.xy - closest;
        float dz = l.pos_radius.z;
        float dist_sq = dot(dxy, dxy) + dz * dz;
        float r = l.pos_radius.w;
        if (dist_sq < r * r) {
            uint slot = 0u;
            InterlockedAdd(gs_tile_count, 1u, slot);
            gs_tile_indices[slot] = gidx;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (gidx == 0u) {
        uint base_off = 0u;
        InterlockedAdd(g_global_counter[0], gs_tile_count, base_off);
        gs_global_offset = base_off;
        uint tile_idx = gid.y * 8u + gid.x;
        TileHeader hdr;
        hdr.offset = base_off;
        hdr.count = gs_tile_count;
        g_tile_headers[tile_idx] = hdr;
    }
    GroupMemoryBarrierWithGroupSync();

    if (gidx < gs_tile_count) {
        g_tile_indices[gs_global_offset + gidx] = gs_tile_indices[gidx];
    }
}
"#;

    let shade_vs_hlsl = r#"
struct VsOut {
    float4 pos : SV_Position;
};

VsOut VSMain(uint vid : SV_VertexID) {
    VsOut o;
    float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);
    o.pos = float4(p, 0.0, 1.0);
    return o;
}
"#;

    let shade_ps_hlsl = r#"
struct PointLight {
    float4 pos_radius;
    float4 color_intensity;
};

struct TileHeader {
    uint offset;
    uint count;
};

StructuredBuffer<PointLight> g_lights : register(t0);
StructuredBuffer<TileHeader> g_tile_headers : register(t1);
StructuredBuffer<uint> g_tile_indices : register(t2);

float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    uint px = (uint)pos.x;
    uint py = (uint)pos.y;
    uint tile_idx = (py / 8u) * 8u + (px / 8u);
    TileHeader hdr = g_tile_headers[tile_idx];

    float3 surface_pos = float3(float(px) + 0.5, float(py) + 0.5, 0.0);
    float3 accum = float3(0.04, 0.04, 0.06);

    for (uint i = 0u; i < hdr.count; ++i) {
        uint light_idx = g_tile_indices[hdr.offset + i];
        PointLight l = g_lights[light_idx];
        float3 to_l = l.pos_radius.xyz - surface_pos;
        float dist = length(to_l);
        if (dist < l.pos_radius.w) {
            float ndotl = saturate(to_l.z / max(dist, 1e-4));
            float att = 1.0 - (dist / l.pos_radius.w);
            float att2 = att * att;
            accum += l.color_intensity.rgb * (l.color_intensity.w * ndotl * att2);
        }
    }
    return float4(saturate(accum), 1.0);
}
"#;

    let (cull_cs, cull_b) = compile_hlsl_stage(
        "entry790_tile_cull_cs",
        cull_cs_hlsl,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (shade_vs, shade_vs_b) = compile_hlsl_stage(
        "entry790_fwd_vs",
        shade_vs_hlsl,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (shade_ps, shade_ps_b) = compile_hlsl_stage(
        "entry790_fwd_ps",
        shade_ps_hlsl,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let cull_b_lights = find_binding(&cull_b, &[2], 0);
    let cull_b_headers = find_binding(&cull_b, &[4], 0);
    let cull_b_indices = find_binding(&cull_b, &[4], 1);
    let cull_b_counter = find_binding(&cull_b, &[4], 2);

    let ps_b_lights = find_binding(&shade_ps_b, &[2], 0);
    let ps_b_headers = find_binding(&shade_ps_b, &[2], 1);
    let ps_b_indices = find_binding(&shade_ps_b, &[2], 2);

    let lights_size = lights_bytes.len() as u64;
    let headers_size = u64::from(NUM_TILES) * 8;
    let indices_size = u64::from(MAX_INDICES) * 4;
    let counter_size = 16u64;
    let color_pitch = aligned_pitch(W * 4);
    let color_rb_bytes = u64::from(color_pitch) * u64::from(H);

    let specs = vec![
        make_buffer_spec(BUF_LIGHTS, lights_size, true, false),
        make_buffer_spec(BUF_TILE_HEADERS, headers_size, false, false),
        make_buffer_spec(BUF_TILE_INDICES, indices_size, false, false),
        make_buffer_spec(BUF_GLOBAL_COUNTER, counter_size, false, false),
        make_tex2d_spec(
            TEX_LIT_COLOR,
            W,
            H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RB_TILE_HEADERS, headers_size, false, true),
        make_buffer_spec(RB_TILE_INDICES, indices_size, false, true),
        make_buffer_spec(RB_GLOBAL_COUNTER, counter_size, false, true),
        make_buffer_spec(RB_LIT_COLOR, color_rb_bytes, false, true),
    ];
    let all_res_ids: Vec<u64> = specs.iter().map(|s| s.id).collect();

    let mut rtv_fmts = [0u32; 8];
    rtv_fmts[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let gfx_psos = vec![make_gfx_pso(
        PSO_GFX_SHADE,
        shade_vs,
        Some(shade_ps),
        merge_bindings(&[&shade_vs_b, &shade_ps_b]),
        Vec::new(),
        Vec::new(),
        rtv_fmts,
        1,
        0,
        false,
        false,
        D3D12_COMPARISON_FUNC_ALWAYS,
    )];
    let compute_psos = vec![D3d12ExecComputePsoSpec {
        id: PSO_CS_CULL,
        cs_spirv: cull_cs,
        bindings: cull_b,
    }];

    let cmds = vec![
        // Zero global atomic counter before culling dispatch.
        barrier_cmd(BUF_GLOBAL_COUNTER, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        D3d12ExecCommand::FillBuffer {
            dst_id: BUF_GLOBAL_COUNTER,
            dst_offset: 0,
            num_bytes: counter_size,
            pattern: vec![0, 0, 0, 0],
        },
        barrier_cmd(
            BUF_GLOBAL_COUNTER,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(BUF_TILE_HEADERS, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        barrier_cmd(BUF_TILE_INDICES, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        barrier_cmd(
            BUF_LIGHTS,
            0,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        // Pass 1: Tiled light culling compute pass (8x8 workgroups = 64 tiles).
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_CULL,
            bindings: vec![
                buf_slot(
                    cull_b_lights,
                    SHADER_STAGE_COMPUTE_BIT,
                    BUF_LIGHTS,
                    lights_size,
                ),
                buf_slot(
                    cull_b_headers,
                    SHADER_STAGE_COMPUTE_BIT,
                    BUF_TILE_HEADERS,
                    headers_size,
                ),
                buf_slot(
                    cull_b_indices,
                    SHADER_STAGE_COMPUTE_BIT,
                    BUF_TILE_INDICES,
                    indices_size,
                ),
                buf_slot(
                    cull_b_counter,
                    SHADER_STAGE_COMPUTE_BIT,
                    BUF_GLOBAL_COUNTER,
                    counter_size,
                ),
            ],
            x: TILES_X,
            y: TILES_Y,
            z: 1,
        },
        // Transition culled lists for Forward+ pixel shader read.
        barrier_cmd(
            BUF_LIGHTS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            BUF_TILE_HEADERS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            BUF_TILE_INDICES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(TEX_LIT_COLOR, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_LIT_COLOR,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_LIT_COLOR, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        // Pass 2: Forward+ shading pass reading per-tile compacted light lists.
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX_SHADE,
            bindings: vec![
                buf_slot(ps_b_lights, SHADER_STAGE_PIXEL_BIT, BUF_LIGHTS, lights_size),
                buf_slot(
                    ps_b_headers,
                    SHADER_STAGE_PIXEL_BIT,
                    BUF_TILE_HEADERS,
                    headers_size,
                ),
                buf_slot(
                    ps_b_indices,
                    SHADER_STAGE_PIXEL_BIT,
                    BUF_TILE_INDICES,
                    indices_size,
                ),
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Read back headers, compacted indices, global counter, and lit RGBA8 image.
        barrier_cmd(
            BUF_TILE_HEADERS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            BUF_TILE_INDICES,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            BUF_GLOBAL_COUNTER,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_LIT_COLOR,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_TILE_HEADERS,
            dst_offset: 0,
            src_id: BUF_TILE_HEADERS,
            src_offset: 0,
            num_bytes: headers_size,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_TILE_INDICES,
            dst_offset: 0,
            src_id: BUF_TILE_INDICES,
            src_offset: 0,
            num_bytes: indices_size,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_GLOBAL_COUNTER,
            dst_offset: 0,
            src_id: BUF_GLOBAL_COUNTER,
            src_offset: 0,
            num_bytes: counter_size,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_LIT_COLOR,
            dst_offset: 0,
            row_pitch: color_pitch,
            width: W,
            height: H,
            src_tex_id: TEX_LIT_COLOR,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &specs,
            &[(BUF_LIGHTS, lights_bytes.as_slice())],
            &[
                (RB_TILE_HEADERS, headers_size as usize),
                (RB_TILE_INDICES, indices_size as usize),
                (RB_GLOBAL_COUNTER, counter_size as usize),
                (RB_LIT_COLOR, color_rb_bytes as usize),
            ],
            &gfx_psos,
            &compute_psos,
            &cmds,
            None,
        )
        .expect("tiled light culling + forward+ execute_batch");

    let rb_headers = find_rb(&batch.readback_buffers, RB_TILE_HEADERS);
    let rb_indices = find_rb(&batch.readback_buffers, RB_TILE_INDICES);
    let rb_counter = find_rb(&batch.readback_buffers, RB_GLOBAL_COUNTER);
    let rb_color = find_rb(&batch.readback_buffers, RB_LIT_COLOR);

    // CPU reference: compute exact active lights per tile.
    let mut cpu_tile_lists: Vec<Vec<u32>> = Vec::with_capacity(NUM_TILES as usize);
    let mut cpu_total_indices = 0u32;
    let mut min_tile_lights = u32::MAX;
    let mut max_tile_lights = 0u32;
    for ty in 0..TILES_Y {
        for tx in 0..TILES_X {
            let min_x = (tx * TILE_SIZE) as f32;
            let min_y = (ty * TILE_SIZE) as f32;
            let max_x = min_x + TILE_SIZE as f32;
            let max_y = min_y + TILE_SIZE as f32;
            let mut active = Vec::new();
            for (li, l) in lights.iter().enumerate() {
                let cx = l.pos[0].clamp(min_x, max_x);
                let cy = l.pos[1].clamp(min_y, max_y);
                let dx = l.pos[0] - cx;
                let dy = l.pos[1] - cy;
                let dz = l.pos[2];
                let dist_sq = dx * dx + dy * dy + dz * dz;
                if dist_sq < l.radius * l.radius {
                    active.push(li as u32);
                }
            }
            min_tile_lights = min_tile_lights.min(active.len() as u32);
            max_tile_lights = max_tile_lights.max(active.len() as u32);
            cpu_total_indices += active.len() as u32;
            cpu_tile_lists.push(active);
        }
    }

    // Verify global compacted count and non-overlapping tile ranges.
    let gpu_total = read_u32(rb_counter, 0);
    assert_eq!(
        gpu_total, cpu_total_indices,
        "global compacted light index count mismatch"
    );
    assert!(
        gpu_total < MAX_INDICES,
        "expected culling to reject lights, got {gpu_total}/{MAX_INDICES}"
    );

    let mut covered = vec![false; gpu_total as usize];
    for (tile_idx, exp) in cpu_tile_lists.iter().enumerate() {
        let offset = read_u32(rb_headers, tile_idx * 8);
        let count = read_u32(rb_headers, tile_idx * 8 + 4);
        assert_eq!(
            count as usize,
            exp.len(),
            "tile {tile_idx} light count mismatch: gpu={count} cpu={}",
            exp.len()
        );
        let mut got_indices = Vec::with_capacity(count as usize);
        for k in 0..count {
            let slot_idx = (offset + k) as usize;
            assert!(
                slot_idx < covered.len(),
                "tile {tile_idx} index slot {slot_idx} out of range (total={gpu_total})"
            );
            assert!(
                !covered[slot_idx],
                "tile {tile_idx} overlaps compacted slot {slot_idx}"
            );
            covered[slot_idx] = true;
            got_indices.push(read_u32(rb_indices, slot_idx * 4));
        }
        got_indices.sort_unstable();
        assert_eq!(
            got_indices, *exp,
            "tile {tile_idx} culled light index set mismatch"
        );
    }
    assert!(
        covered.iter().all(|&c| c),
        "compacted light index buffer had uncovered gaps"
    );

    // Verify all 4096 pixels of Forward+ lit RGBA8 output against CPU reference.
    let mut max_lsb_err = 0u8;
    let mut exact_pixels = 0u32;
    for y in 0..H {
        for x in 0..W {
            let tile_idx = ((y / TILE_SIZE) * TILES_X + (x / TILE_SIZE)) as usize;
            let px_pos = [x as f32 + 0.5, y as f32 + 0.5, 0.0];
            let mut accum = [0.04f32, 0.04, 0.06];
            for &li in &cpu_tile_lists[tile_idx] {
                let l = &lights[li as usize];
                let dx = l.pos[0] - px_pos[0];
                let dy = l.pos[1] - px_pos[1];
                let dz = l.pos[2] - px_pos[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                if dist < l.radius {
                    let ndotl = (dz / dist.max(1e-4)).clamp(0.0, 1.0);
                    let att = 1.0 - (dist / l.radius);
                    let att2 = att * att;
                    let w = l.intensity * ndotl * att2;
                    accum[0] += l.color[0] * w;
                    accum[1] += l.color[1] * w;
                    accum[2] += l.color[2] * w;
                }
            }
            let exp = [
                (accum[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                (accum[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                (accum[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                255u8,
            ];
            let got = read_rgba8(rb_color, color_pitch, x, y);
            let err = got[0]
                .abs_diff(exp[0])
                .max(got[1].abs_diff(exp[1]))
                .max(got[2].abs_diff(exp[2]))
                .max(got[3].abs_diff(exp[3]));
            max_lsb_err = max_lsb_err.max(err);
            if err == 0 {
                exact_pixels += 1;
            }
            assert!(
                err <= 1,
                "Forward+ pixel ({x},{y}) mismatch: got={got:?} exp={exp:?} (err={err})"
            );
        }
    }

    eprintln!(
        "[entry790 pass] tiled_light_cull_fwd_plus on `{}`: tiles=64/64 exact compacted={gpu_total}/{MAX_INDICES} per_tile_range=[{min_tile_lights}..{max_tile_lights}] pixels=4096/4096 (exact={exact_pixels}, max_lsb_err={max_lsb_err})",
        caps.device_name,
    );

    cleanup_and_check_leaks(&mut exec, &all_res_ids, "tiled_light_cull_fwd_plus");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Reversed-Z Hi-Z Occlusion Pyramid + AABB Occlusion Culling
// ============================================================================

#[derive(Clone, Copy)]
struct AabbCandidateCpu {
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
    max_z: f32,
    expected_visible: bool,
    tag: &'static str,
}

fn build_32_occlusion_candidates() -> [AabbCandidateCpu; 32] {
    // Scene occluders in 64x64 reversed-Z (near=1.0, far=0.0):
    // - Left wall: x in [0, 32), y in [0, 64) at z = 0.80
    // - Closer pillar (aligned to mip-4 16x16 block): x in [0, 16), y in [0, 16) at z = 0.90
    // - Bottom-right block: x in [32, 64), y in [32, 64) at z = 0.50
    // - Top-right sky: x in [32, 64), y in [0, 32) at z = 0.00
    [
        // Group A (8): Visible in front of occluders
        AabbCandidateCpu {
            min_x: 2.0,
            min_y: 2.0,
            max_x: 14.0,
            max_y: 14.0,
            max_z: 0.95,
            expected_visible: true,
            tag: "front_of_pillar",
        },
        AabbCandidateCpu {
            min_x: 4.0,
            min_y: 4.0,
            max_x: 6.0,
            max_y: 6.0,
            max_z: 0.90,
            expected_visible: true,
            tag: "equal_to_pillar",
        },
        AabbCandidateCpu {
            min_x: 2.0,
            min_y: 40.0,
            max_x: 28.0,
            max_y: 58.0,
            max_z: 0.85,
            expected_visible: true,
            tag: "front_of_left_wall",
        },
        AabbCandidateCpu {
            min_x: 4.0,
            min_y: 34.0,
            max_x: 10.0,
            max_y: 38.0,
            max_z: 0.80,
            expected_visible: true,
            tag: "equal_to_left_wall",
        },
        AabbCandidateCpu {
            min_x: 36.0,
            min_y: 36.0,
            max_x: 56.0,
            max_y: 56.0,
            max_z: 0.65,
            expected_visible: true,
            tag: "front_of_br_block",
        },
        AabbCandidateCpu {
            min_x: 40.0,
            min_y: 44.0,
            max_x: 48.0,
            max_y: 52.0,
            max_z: 0.50,
            expected_visible: true,
            tag: "equal_to_br_block",
        },
        AabbCandidateCpu {
            min_x: 36.0,
            min_y: 4.0,
            max_x: 58.0,
            max_y: 26.0,
            max_z: 0.15,
            expected_visible: true,
            tag: "in_open_sky",
        },
        AabbCandidateCpu {
            min_x: 48.0,
            min_y: 12.0,
            max_x: 50.0,
            max_y: 14.0,
            max_z: 0.01,
            expected_visible: true,
            tag: "tiny_in_sky",
        },
        // Group B (8): Partially visible straddling occluder edges
        AabbCandidateCpu {
            min_x: 28.0,
            min_y: 8.0,
            max_x: 36.0,
            max_y: 16.0,
            max_z: 0.40,
            expected_visible: true,
            tag: "straddle_wall_sky",
        },
        AabbCandidateCpu {
            min_x: 24.0,
            min_y: 4.0,
            max_x: 40.0,
            max_y: 20.0,
            max_z: 0.05,
            expected_visible: true,
            tag: "wide_wall_sky",
        },
        AabbCandidateCpu {
            min_x: 28.0,
            min_y: 40.0,
            max_x: 36.0,
            max_y: 48.0,
            max_z: 0.60,
            expected_visible: true,
            tag: "straddle_wall_br_vis",
        },
        AabbCandidateCpu {
            min_x: 26.0,
            min_y: 38.0,
            max_x: 38.0,
            max_y: 50.0,
            max_z: 0.52,
            expected_visible: true,
            tag: "straddle_wall_br_mid",
        },
        AabbCandidateCpu {
            min_x: 40.0,
            min_y: 28.0,
            max_x: 48.0,
            max_y: 36.0,
            max_z: 0.25,
            expected_visible: true,
            tag: "straddle_sky_br",
        },
        AabbCandidateCpu {
            min_x: 34.0,
            min_y: 24.0,
            max_x: 50.0,
            max_y: 40.0,
            max_z: 0.10,
            expected_visible: true,
            tag: "wide_sky_br",
        },
        AabbCandidateCpu {
            min_x: 12.0,
            min_y: 4.0,
            max_x: 20.0,
            max_y: 12.0,
            max_z: 0.85,
            expected_visible: true,
            tag: "straddle_pillar_wall",
        },
        AabbCandidateCpu {
            min_x: 24.0,
            min_y: 24.0,
            max_x: 40.0,
            max_y: 40.0,
            max_z: 0.20,
            expected_visible: true,
            tag: "center_4way_corner",
        },
        // Group C (10): Fully occluded behind walls/blocks/pillar
        AabbCandidateCpu {
            min_x: 2.0,
            min_y: 2.0,
            max_x: 14.0,
            max_y: 14.0,
            max_z: 0.85,
            expected_visible: false,
            tag: "occluded_behind_pillar",
        },
        AabbCandidateCpu {
            min_x: 4.0,
            min_y: 4.0,
            max_x: 8.0,
            max_y: 8.0,
            max_z: 0.88,
            expected_visible: false,
            tag: "small_behind_pillar",
        },
        AabbCandidateCpu {
            min_x: 2.0,
            min_y: 34.0,
            max_x: 30.0,
            max_y: 62.0,
            max_z: 0.70,
            expected_visible: false,
            tag: "large_behind_left_wall",
        },
        AabbCandidateCpu {
            min_x: 4.0,
            min_y: 36.0,
            max_x: 24.0,
            max_y: 56.0,
            max_z: 0.75,
            expected_visible: false,
            tag: "med_behind_left_wall",
        },
        AabbCandidateCpu {
            min_x: 1.0,
            min_y: 50.0,
            max_x: 3.0,
            max_y: 52.0,
            max_z: 0.79,
            expected_visible: false,
            tag: "tiny_behind_left_wall",
        },
        AabbCandidateCpu {
            min_x: 36.0,
            min_y: 36.0,
            max_x: 60.0,
            max_y: 60.0,
            max_z: 0.45,
            expected_visible: false,
            tag: "large_behind_br_block",
        },
        AabbCandidateCpu {
            min_x: 40.0,
            min_y: 40.0,
            max_x: 48.0,
            max_y: 48.0,
            max_z: 0.40,
            expected_visible: false,
            tag: "med_behind_br_block",
        },
        AabbCandidateCpu {
            min_x: 56.0,
            min_y: 56.0,
            max_x: 58.0,
            max_y: 58.0,
            max_z: 0.49,
            expected_visible: false,
            tag: "tiny_behind_br_block",
        },
        AabbCandidateCpu {
            min_x: 28.0,
            min_y: 40.0,
            max_x: 36.0,
            max_y: 48.0,
            max_z: 0.40,
            expected_visible: false,
            tag: "straddle_wall_br_occluded",
        },
        AabbCandidateCpu {
            min_x: 0.5,
            min_y: 0.5,
            max_x: 15.5,
            max_y: 15.5,
            max_z: 0.89,
            expected_visible: false,
            tag: "exact_pillar_occluded",
        },
        // Group D (6): Explicit mip-level coverage (mip 0, 2, 4, 5, 6)
        AabbCandidateCpu {
            min_x: 20.0,
            min_y: 5.0,
            max_x: 20.5,
            max_y: 5.5,
            max_z: 0.70,
            expected_visible: false,
            tag: "mip0_occluded",
        },
        AabbCandidateCpu {
            min_x: 4.0,
            min_y: 40.0,
            max_x: 8.0,
            max_y: 44.0,
            max_z: 0.70,
            expected_visible: false,
            tag: "mip2_occluded",
        },
        AabbCandidateCpu {
            min_x: 36.0,
            min_y: 36.0,
            max_x: 52.0,
            max_y: 52.0,
            max_z: 0.30,
            expected_visible: false,
            tag: "mip4_occluded",
        },
        AabbCandidateCpu {
            min_x: 0.5,
            min_y: 0.5,
            max_x: 31.5,
            max_y: 31.5,
            max_z: 0.75,
            expected_visible: false,
            tag: "mip5_tl_occluded",
        },
        AabbCandidateCpu {
            min_x: 32.5,
            min_y: 32.5,
            max_x: 63.5,
            max_y: 63.5,
            max_z: 0.45,
            expected_visible: false,
            tag: "mip5_br_occluded",
        },
        AabbCandidateCpu {
            min_x: 0.5,
            min_y: 0.5,
            max_x: 63.5,
            max_y: 63.5,
            max_z: 0.05,
            expected_visible: true,
            tag: "mip6_fullscreen_visible",
        },
    ]
}

#[test]
fn entry790_reversed_z_hiz_pyramid_and_occlusion_cull_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("reversed_z_hiz_occlusion") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const MIP_COUNT: u32 = 7; // 64, 32, 16, 8, 4, 2, 1
    const NUM_CANDIDATES: u32 = 32;

    const OCCLUDER_VB: u64 = 790_201;
    const DEPTH_TEX: u64 = 790_202;
    const HIZ_TEX: u64 = 790_203;
    const BUF_CANDIDATES: u64 = 790_204;
    const BUF_VISIBILITY: u64 = 790_205;
    const RB_HIZ_ALL_MIPS: u64 = 790_210;
    const RB_VISIBILITY: u64 = 790_211;

    const PSO_GFX_DEPTH: u64 = 790_250;
    const PSO_CS_HIZ_COPY0: u64 = 790_251;
    const PSO_CS_HIZ_DOWN: u64 = 790_252;
    const PSO_CS_OCCLUDE: u64 = 790_253;

    // Build occluder quads in NDC (x in [-1, 1], y in [-1, 1] where y=+1 is screen top py=0).
    let mut vb_bytes = Vec::new();
    let push_quad = |buf: &mut Vec<u8>, x0: f32, y0: f32, x1: f32, y1: f32, z: f32| {
        let verts = [
            [x0, y0, z, 1.0],
            [x1, y0, z, 1.0],
            [x1, y1, z, 1.0],
            [x0, y0, z, 1.0],
            [x1, y1, z, 1.0],
            [x0, y1, z, 1.0],
        ];
        for v in verts {
            push_f32s(buf, &v);
        }
    };
    // 1. Left wall: px in [0, 32), py in [0, 64) -> NDC x in [-1, 0], y in [-1, 1], z = 0.80
    push_quad(&mut vb_bytes, -1.0, -1.0, 0.0, 1.0, 0.80);
    // 2. Bottom-right block: px in [32, 64), py in [32, 64) -> NDC x in [0, 1], y in [-1, 0], z = 0.50
    push_quad(&mut vb_bytes, 0.0, -1.0, 1.0, 0.0, 0.50);
    // 3. Closer pillar aligned to mip-4 16x16 block: px in [0, 16), py in [0, 16) -> NDC x in [-1.0, -0.5], y in [0.5, 1.0], z = 0.90
    push_quad(&mut vb_bytes, -1.0, 0.5, -0.5, 1.0, 0.90);
    // 4. Farther quad behind left wall & pillar (must be rejected by GREATER_EQUAL): z = 0.30
    push_quad(&mut vb_bytes, -1.0, -1.0, 0.0, 1.0, 0.30);
    let vertex_count = 24u32;

    let candidates = build_32_occlusion_candidates();
    let mut cand_bytes = Vec::with_capacity(NUM_CANDIDATES as usize * 32);
    for c in &candidates {
        push_f32s(
            &mut cand_bytes,
            &[c.min_x, c.min_y, c.max_x, c.max_y, c.max_z, 0.0, 0.0, 0.0],
        );
    }

    let depth_vs_hlsl = r#"
struct VsIn {
    float4 pos : POSITION;
};
float4 VSMain(VsIn i) : SV_Position {
    return i.pos;
}
"#;

    let hiz_copy0_hlsl = r#"
Texture2D<float> g_depth : register(t0);
RWTexture2D<float> g_hiz_mip0 : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x < 64u && dtid.y < 64u) {
        g_hiz_mip0[dtid.xy] = g_depth.Load(int3(int2(dtid.xy), 0));
    }
}
"#;

    let hiz_down_hlsl = r#"
cbuffer DownParams : register(b0) {
    uint g_dst_w;
    uint g_dst_h;
    uint g_pad0;
    uint g_pad1;
};
Texture2D<float> g_src_mip : register(t0);
RWTexture2D<float> g_dst_mip : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= g_dst_w || dtid.y >= g_dst_h) {
        return;
    }
    int2 base = int2(dtid.xy) * 2;
    float d00 = g_src_mip.Load(int3(base + int2(0, 0), 0));
    float d10 = g_src_mip.Load(int3(base + int2(1, 0), 0));
    float d01 = g_src_mip.Load(int3(base + int2(0, 1), 0));
    float d11 = g_src_mip.Load(int3(base + int2(1, 1), 0));
    // Reversed-Z conservative Hi-Z stores the minimum (farthest) depth of the 2x2 footprint.
    g_dst_mip[dtid.xy] = min(min(d00, d10), min(d01, d11));
}
"#;

    let occlude_hlsl = r#"
struct AabbCandidate {
    float4 rect_px;   // min_x, min_y, max_x, max_y in [0..64]
    float4 depth_pad; // x = max_z (nearest reversed-Z depth of AABB)
};

Texture2D<float> g_hiz : register(t0);
StructuredBuffer<AabbCandidate> g_candidates : register(t1);
SamplerState g_point_clamp : register(s0);
RWStructuredBuffer<uint> g_visible : register(u0);

[numthreads(32, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= 32u) {
        return;
    }
    AabbCandidate c = g_candidates[dtid.x];
    float extent = max(max(c.rect_px.z - c.rect_px.x, c.rect_px.w - c.rect_px.y), 1.0);
    float mip = clamp(ceil(log2(extent)), 0.0, 6.0);

    float2 uv_min = c.rect_px.xy / 64.0;
    float2 uv_max = c.rect_px.zw / 64.0;

    float s00 = g_hiz.SampleLevel(g_point_clamp, float2(uv_min.x, uv_min.y), mip);
    float s10 = g_hiz.SampleLevel(g_point_clamp, float2(uv_max.x, uv_min.y), mip);
    float s01 = g_hiz.SampleLevel(g_point_clamp, float2(uv_min.x, uv_max.y), mip);
    float s11 = g_hiz.SampleLevel(g_point_clamp, float2(uv_max.x, uv_max.y), mip);
    float hiz_min = min(min(s00, s10), min(s01, s11));

    // In reversed-Z, AABB is visible if its nearest depth >= farthest depth in the Hi-Z footprint.
    g_visible[dtid.x] = (c.depth_pad.x >= hiz_min) ? 1u : 0u;
}
"#;

    let (depth_vs, depth_vs_b) = compile_hlsl_stage(
        "entry790_revz_vs",
        depth_vs_hlsl,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (copy0_cs, copy0_b) = compile_hlsl_stage(
        "entry790_hiz_copy0_cs",
        hiz_copy0_hlsl,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (down_cs, down_b) = compile_hlsl_stage(
        "entry790_hiz_down_cs",
        hiz_down_hlsl,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (occ_cs, occ_b) = compile_hlsl_stage(
        "entry790_hiz_occ_cs",
        occlude_hlsl,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );

    let copy0_b_depth = find_binding(&copy0_b, &[1], 0);
    let copy0_b_out = find_binding(&copy0_b, &[10], 0);

    let down_b_cb = find_binding(&down_b, &[0], 0);
    let down_b_src = find_binding(&down_b, &[1], 0);
    let down_b_dst = find_binding(&down_b, &[10], 0);

    let occ_b_hiz = find_binding(&occ_b, &[1], 0);
    let occ_b_cands = find_binding(&occ_b, &[2], 1);
    let occ_b_samp = find_binding(&occ_b, &[3], 0);
    let occ_b_vis = find_binding(&occ_b, &[4], 0);

    // Precompute readback offsets for all 7 Hi-Z mips inside RB_HIZ_ALL_MIPS.
    let mut mip_rb_offsets = [0u64; MIP_COUNT as usize];
    let mut mip_rb_pitches = [0u32; MIP_COUNT as usize];
    let mut rb_cursor = 0u64;
    for m in 0..MIP_COUNT {
        let dim = (W >> m).max(1);
        let pitch = aligned_pitch(dim * 4);
        rb_cursor = align_up_u64(rb_cursor, 512);
        mip_rb_offsets[m as usize] = rb_cursor;
        mip_rb_pitches[m as usize] = pitch;
        rb_cursor += u64::from(pitch) * u64::from(dim);
    }
    let total_hiz_rb_bytes = rb_cursor;
    let cands_size = cand_bytes.len() as u64;
    let vis_size = u64::from(NUM_CANDIDATES) * 4;

    let specs = vec![
        make_buffer_spec(OCCLUDER_VB, vb_bytes.len() as u64, true, false),
        make_tex2d_spec(DEPTH_TEX, W, H, 1, DXGI_FORMAT_R32_TYPELESS, true, false),
        make_tex2d_spec(
            HIZ_TEX,
            W,
            H,
            MIP_COUNT,
            DXGI_FORMAT_R32_FLOAT,
            false,
            false,
        ),
        make_buffer_spec(BUF_CANDIDATES, cands_size, true, false),
        make_buffer_spec(BUF_VISIBILITY, vis_size, false, false),
        make_buffer_spec(RB_HIZ_ALL_MIPS, total_hiz_rb_bytes, false, true),
        make_buffer_spec(RB_VISIBILITY, vis_size, false, true),
    ];
    let all_res_ids: Vec<u64> = specs.iter().map(|s| s.id).collect();

    let gfx_psos = vec![make_gfx_pso(
        PSO_GFX_DEPTH,
        depth_vs,
        None,
        depth_vs_b,
        vec![("POSITION".into(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".into(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        [0; 8],
        0,
        DXGI_FORMAT_D32_FLOAT,
        true,
        true,
        D3D12_COMPARISON_FUNC_GREATER_EQUAL,
    )];

    let compute_psos = vec![
        D3d12ExecComputePsoSpec {
            id: PSO_CS_HIZ_COPY0,
            cs_spirv: copy0_cs,
            bindings: copy0_b,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_CS_HIZ_DOWN,
            cs_spirv: down_cs,
            bindings: down_b,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_CS_OCCLUDE,
            cs_spirv: occ_cs,
            bindings: occ_b,
        },
    ];

    let mut cmds = vec![
        // Pass 1: Render reversed-Z occluders (clear to 0.0, GREATER_EQUAL depth test).
        barrier_cmd(
            OCCLUDER_VB,
            0,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        ),
        barrier_cmd(DEPTH_TEX, 0, D3D12_RESOURCE_STATE_DEPTH_WRITE),
        D3d12ExecCommand::ClearDsv {
            resource_id: DEPTH_TEX,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 0.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: Vec::new(),
            dsv: Some(D3d12ExecRenderTarget::mip(DEPTH_TEX, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(OCCLUDER_VB, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX_DEPTH,
            bindings: Vec::new(),
            vertex_count,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            DEPTH_TEX,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(HIZ_TEX, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        // Pass 2a: Copy D32_FLOAT depth into Hi-Z mip 0 (64x64).
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_HIZ_COPY0,
            bindings: vec![
                tex2d_srv_slot(
                    copy0_b_depth,
                    SHADER_STAGE_COMPUTE_BIT,
                    DEPTH_TEX,
                    DXGI_FORMAT_R32_FLOAT,
                    0,
                    1,
                ),
                tex2d_uav_slot(copy0_b_out, HIZ_TEX, 0),
            ],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        uav_barrier_cmd(HIZ_TEX),
    ];

    // Pass 2b: Build mips 1..=6 (32 -> 16 -> 8 -> 4 -> 2 -> 1) with explicit UAV barriers.
    for dst_mip in 1..MIP_COUNT {
        let src_mip = dst_mip - 1;
        let dst_dim = (W >> dst_mip).max(1);
        let groups = dst_dim.div_ceil(8);
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_HIZ_DOWN,
            bindings: vec![
                inline_u32s_slot(
                    down_b_cb,
                    SHADER_STAGE_COMPUTE_BIT,
                    &[dst_dim, dst_dim, 0, 0],
                ),
                tex2d_srv_slot(
                    down_b_src,
                    SHADER_STAGE_COMPUTE_BIT,
                    HIZ_TEX,
                    DXGI_FORMAT_R32_FLOAT,
                    src_mip,
                    1,
                ),
                tex2d_uav_slot(down_b_dst, HIZ_TEX, dst_mip),
            ],
            x: groups,
            y: groups,
            z: 1,
        });
        cmds.push(uav_barrier_cmd(HIZ_TEX));
    }

    // Pass 3: Occlusion-test 32 candidate AABBs against the full 7-mip Hi-Z pyramid.
    cmds.push(barrier_cmd(
        HIZ_TEX,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    ));
    cmds.push(barrier_cmd(
        BUF_CANDIDATES,
        0,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    ));
    cmds.push(barrier_cmd(
        BUF_VISIBILITY,
        0,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    ));
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: PSO_CS_OCCLUDE,
        bindings: vec![
            tex2d_srv_slot(
                occ_b_hiz,
                SHADER_STAGE_COMPUTE_BIT,
                HIZ_TEX,
                DXGI_FORMAT_R32_FLOAT,
                0,
                MIP_COUNT,
            ),
            buf_slot(
                occ_b_cands,
                SHADER_STAGE_COMPUTE_BIT,
                BUF_CANDIDATES,
                cands_size,
            ),
            sampler_slot(
                occ_b_samp,
                SHADER_STAGE_COMPUTE_BIT,
                D3D12_FILTER_MIN_MAG_MIP_POINT,
                (MIP_COUNT - 1) as f32,
            ),
            buf_slot(
                occ_b_vis,
                SHADER_STAGE_COMPUTE_BIT,
                BUF_VISIBILITY,
                vis_size,
            ),
        ],
        x: 1,
        y: 1,
        z: 1,
    });

    // Read back all 7 Hi-Z mips and the 32 visibility flags.
    cmds.push(barrier_cmd(
        HIZ_TEX,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(barrier_cmd(
        BUF_VISIBILITY,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    for m in 0..MIP_COUNT {
        let dim = (W >> m).max(1);
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_HIZ_ALL_MIPS,
            dst_offset: mip_rb_offsets[m as usize],
            row_pitch: mip_rb_pitches[m as usize],
            width: dim,
            height: dim,
            src_tex_id: HIZ_TEX,
            src_mip: m,
            src_array_slice: 0,
        });
    }
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: RB_VISIBILITY,
        dst_offset: 0,
        src_id: BUF_VISIBILITY,
        src_offset: 0,
        num_bytes: vis_size,
    });

    let batch = exec
        .execute_batch(
            &specs,
            &[
                (OCCLUDER_VB, vb_bytes.as_slice()),
                (BUF_CANDIDATES, cand_bytes.as_slice()),
            ],
            &[
                (RB_HIZ_ALL_MIPS, total_hiz_rb_bytes as usize),
                (RB_VISIBILITY, vis_size as usize),
            ],
            &gfx_psos,
            &compute_psos,
            &cmds,
            None,
        )
        .expect("reversed-Z Hi-Z pyramid + occlusion cull execute_batch");

    let rb_hiz = find_rb(&batch.readback_buffers, RB_HIZ_ALL_MIPS);
    let rb_vis = find_rb(&batch.readback_buffers, RB_VISIBILITY);

    // Build exact CPU reference 7-mip Hi-Z pyramid.
    let mut cpu_mips: Vec<Vec<f32>> = Vec::with_capacity(MIP_COUNT as usize);
    let mut mip0 = vec![0.0f32; (W * H) as usize];
    for y in 0..H {
        for x in 0..W {
            let z = if x < 16 && y < 16 {
                0.90
            } else if x < 32 {
                0.80
            } else if y >= 32 {
                0.50
            } else {
                0.00
            };
            mip0[(y * W + x) as usize] = z;
        }
    }
    cpu_mips.push(mip0);
    for m in 1..MIP_COUNT {
        let prev = &cpu_mips[(m - 1) as usize];
        let prev_dim = (W >> (m - 1)).max(1) as usize;
        let dim = (W >> m).max(1) as usize;
        let mut cur = vec![0.0f32; dim * dim];
        for y in 0..dim {
            for x in 0..dim {
                let d00 = prev[(2 * y) * prev_dim + (2 * x)];
                let d10 = prev[(2 * y) * prev_dim + (2 * x + 1)];
                let d01 = prev[(2 * y + 1) * prev_dim + (2 * x)];
                let d11 = prev[(2 * y + 1) * prev_dim + (2 * x + 1)];
                cur[y * dim + x] = d00.min(d10).min(d01).min(d11);
            }
        }
        cpu_mips.push(cur);
    }

    // Verify every single texel across all 7 mips (5461 texels total).
    let mut total_texels_verified = 0u32;
    let mut max_mip_err = 0.0f32;
    for m in 0..MIP_COUNT {
        let dim = (W >> m).max(1);
        let base_off = mip_rb_offsets[m as usize] as usize;
        let pitch = mip_rb_pitches[m as usize] as usize;
        for y in 0..dim {
            for x in 0..dim {
                let got = read_f32(rb_hiz, base_off + y as usize * pitch + x as usize * 4);
                let exp = cpu_mips[m as usize][(y * dim + x) as usize];
                let err = (got - exp).abs();
                max_mip_err = max_mip_err.max(err);
                assert!(
                    err <= 1e-6,
                    "Hi-Z mip {m} ({dim}x{dim}) texel ({x},{y}) mismatch: got={got} exp={exp}"
                );
                total_texels_verified += 1;
            }
        }
    }
    assert_eq!(total_texels_verified, 5461);

    // Spot-check mip 5 (2x2 quadrants) and mip 6 (1x1 root) values.
    assert!((cpu_mips[5][0] - 0.80).abs() < 1e-6); // top-left quadrant min(0.80, 0.90) = 0.80
    assert!((cpu_mips[5][1] - 0.00).abs() < 1e-6); // top-right sky = 0.00
    assert!((cpu_mips[5][2] - 0.80).abs() < 1e-6); // bottom-left wall = 0.80
    assert!((cpu_mips[5][3] - 0.50).abs() < 1e-6); // bottom-right block = 0.50
    assert!((cpu_mips[6][0] - 0.00).abs() < 1e-6); // full-screen root min = 0.00

    // Verify 32/32 exact AABB visibility decisions.
    let mut visible_count = 0u32;
    let mut occluded_count = 0u32;
    for (i, c) in candidates.iter().enumerate() {
        let got = read_u32(rb_vis, i * 4);
        let exp = u32::from(c.expected_visible);
        assert_eq!(
            got, exp,
            "AABB candidate {i} (`{}`) visibility mismatch: got={got} exp={exp}",
            c.tag
        );
        if got == 1 {
            visible_count += 1;
        } else {
            occluded_count += 1;
        }
    }
    assert_eq!(visible_count, 17);
    assert_eq!(occluded_count, 15);

    eprintln!(
        "[entry790 pass] reversed_z_hiz_occlusion on `{}`: mips=7/7 ({total_texels_verified}/5461 texels, max_err={max_mip_err:.1e}) visibility=32/32 exact (visible={visible_count}, occluded={occluded_count})",
        caps.device_name,
    );

    cleanup_and_check_leaks(&mut exec, &all_res_ids, "reversed_z_hiz_occlusion");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: 3D Froxel Volumetric Fog Injection, Integration & Aerial Composite
// ============================================================================

fn cpu_froxel_inject(x: u32, y: u32, z: u32) -> [f32; 4] {
    let u = (x as f32 + 0.5) / 32.0;
    let v = (y as f32 + 0.5) / 32.0;
    let w = (z as f32 + 0.5) / 16.0;

    // Localized plume 1 (warm amber) near (0.30, 0.45, 0.35)
    let dx1 = u - 0.30;
    let dy1 = v - 0.45;
    let dz1 = w - 0.35;
    let p1 = (-(dx1 * dx1 + dy1 * dy1 + dz1 * dz1) * 18.0).exp();

    // Localized plume 2 (cool cyan) near (0.72, 0.55, 0.65)
    let dx2 = u - 0.72;
    let dy2 = v - 0.55;
    let dz2 = w - 0.65;
    let p2 = (-(dx2 * dx2 + dy2 * dy2 + dz2 * dz2) * 16.0).exp();

    let sigma = 0.08 + 0.12 * v + 0.45 * p1 + 0.35 * p2;
    let scatter_r = 0.03 * (0.5 + 0.5 * v) + 0.42 * p1 + 0.04 * p2;
    let scatter_g = 0.04 * (0.5 + 0.5 * v) + 0.22 * p1 + 0.28 * p2;
    let scatter_b = 0.06 * (0.5 + 0.5 * v) + 0.05 * p1 + 0.36 * p2;
    [scatter_r, scatter_g, scatter_b, sigma]
}

fn cpu_trilinear_sample_3d(vol: &[[f32; 4]], u: f32, v: f32, w: f32) -> [f32; 4] {
    let fx = (u * 32.0 - 0.5).clamp(0.0, 31.0);
    let fy = (v * 32.0 - 0.5).clamp(0.0, 31.0);
    let fz = (w * 16.0 - 0.5).clamp(0.0, 15.0);

    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let z0 = fz.floor() as usize;
    let x1 = (x0 + 1).min(31);
    let y1 = (y0 + 1).min(31);
    let z1 = (z0 + 1).min(15);

    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let tz = fz - z0 as f32;

    let idx = |x: usize, y: usize, z: usize| -> [f32; 4] { vol[(z * 32 + y) * 32 + x] };
    let lerp4 = |a: [f32; 4], b: [f32; 4], t: f32| -> [f32; 4] {
        [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
            a[3] + (b[3] - a[3]) * t,
        ]
    };

    let c000 = idx(x0, y0, z0);
    let c100 = idx(x1, y0, z0);
    let c010 = idx(x0, y1, z0);
    let c110 = idx(x1, y1, z0);
    let c001 = idx(x0, y0, z1);
    let c101 = idx(x1, y0, z1);
    let c011 = idx(x0, y1, z1);
    let c111 = idx(x1, y1, z1);

    let c00 = lerp4(c000, c100, tx);
    let c10 = lerp4(c010, c110, tx);
    let c01 = lerp4(c001, c101, tx);
    let c11 = lerp4(c011, c111, tx);

    let c0 = lerp4(c00, c10, ty);
    let c1 = lerp4(c01, c11, ty);

    lerp4(c0, c1, tz)
}

#[test]
fn entry790_volumetric_froxel_3d_injection_integration_composite_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("volumetric_froxel_fog_3d") else {
        return;
    };

    const FROXEL_W: u32 = 32;
    const FROXEL_H: u32 = 32;
    const FROXEL_D: u32 = 16;
    const OUT_W: u32 = 64;
    const OUT_H: u32 = 64;
    const PROBE_SLICES: u32 = FROXEL_D * 2; // 2 probe columns x 16 slices

    const VOL_SCATTER: u64 = 790_301;
    const VOL_ACCUM: u64 = 790_302;
    const BUF_PROBE_SLICES: u64 = 790_303;
    const TEX_COMPOSITE: u64 = 790_304;
    const RB_PROBE_SLICES: u64 = 790_310;
    const RB_COMPOSITE: u64 = 790_311;

    const PSO_CS_INJECT: u64 = 790_350;
    const PSO_CS_INTEGRATE: u64 = 790_351;
    const PSO_GFX_COMPOSITE: u64 = 790_352;

    let inject_cs_hlsl = r#"
RWTexture3D<float4> g_froxel_scatter : register(u0);

[numthreads(4, 4, 4)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 32u || tid.y >= 32u || tid.z >= 16u) {
        return;
    }
    float u = (float(tid.x) + 0.5) / 32.0;
    float v = (float(tid.y) + 0.5) / 32.0;
    float w = (float(tid.z) + 0.5) / 16.0;

    float3 d1 = float3(u - 0.30, v - 0.45, w - 0.35);
    float p1 = exp(-dot(d1, d1) * 18.0);

    float3 d2 = float3(u - 0.72, v - 0.55, w - 0.65);
    float p2 = exp(-dot(d2, d2) * 16.0);

    float sigma = 0.08 + 0.12 * v + 0.45 * p1 + 0.35 * p2;
    float3 scatter = float3(
        0.03 * (0.5 + 0.5 * v) + 0.42 * p1 + 0.04 * p2,
        0.04 * (0.5 + 0.5 * v) + 0.22 * p1 + 0.28 * p2,
        0.06 * (0.5 + 0.5 * v) + 0.05 * p1 + 0.36 * p2
    );
    g_froxel_scatter[tid] = float4(scatter, sigma);
}
"#;

    let integrate_cs_hlsl = r#"
Texture3D<float4> g_froxel_scatter : register(t0);
RWTexture3D<float4> g_froxel_accum : register(u0);
RWStructuredBuffer<float4> g_probe_slices : register(u1);

[numthreads(8, 8, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 32u || tid.y >= 32u) {
        return;
    }
    const float dz = 0.5;
    float3 accum_scatter = float3(0.0, 0.0, 0.0);
    float transmittance = 1.0;

    for (uint z = 0u; z < 16u; ++z) {
        float4 s = g_froxel_scatter.Load(int4(int(tid.x), int(tid.y), int(z), 0));
        float sigma = s.w;
        float slice_trans = exp(-sigma * dz);
        float3 slice_int = (sigma > 1e-4) ? (s.rgb * ((1.0 - slice_trans) / sigma)) : (s.rgb * dz);
        accum_scatter += transmittance * slice_int;
        transmittance *= slice_trans;
        float4 out_val = float4(accum_scatter, transmittance);
        g_froxel_accum[uint3(tid.x, tid.y, z)] = out_val;

        if (tid.x == 10u && tid.y == 14u) {
            g_probe_slices[z] = out_val;
        }
        if (tid.x == 23u && tid.y == 18u) {
            g_probe_slices[16u + z] = out_val;
        }
    }
}
"#;

    let comp_vs_hlsl = r#"
struct VsOut {
    float4 pos : SV_Position;
};

VsOut VSMain(uint vid : SV_VertexID) {
    VsOut o;
    float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);
    o.pos = float4(p, 0.0, 1.0);
    return o;
}
"#;

    let comp_ps_hlsl = r#"
Texture3D<float4> g_froxel_accum : register(t0);
SamplerState g_trilinear : register(s0);

float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    uint px = (uint)pos.x;
    uint py = (uint)pos.y;
    float u = (float(px) + 0.5) / 64.0;
    float v = (float(py) + 0.5) / 64.0;

    float depth_w;
    float3 scene_rgb;
    if (px < 16u) {
        depth_w = 0.125;   // near band
        scene_rgb = float3(0.80, 0.25, 0.20);
    } else if (px < 32u) {
        depth_w = 0.375;   // mid-near band
        scene_rgb = float3(0.25, 0.75, 0.30);
    } else if (px < 48u) {
        depth_w = 0.6875;  // mid-far band
        scene_rgb = float3(0.30, 0.40, 0.85);
    } else {
        depth_w = 0.96875; // far band
        scene_rgb = float3(0.85, 0.75, 0.25);
    }

    float4 fog = g_froxel_accum.SampleLevel(g_trilinear, float3(u, v, depth_w), 0.0);
    float3 composited = scene_rgb * fog.a + fog.rgb;
    return float4(composited, fog.a);
}
"#;

    let (inject_cs, inject_b) = compile_hlsl_stage(
        "entry790_froxel_inject_cs",
        inject_cs_hlsl,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (integrate_cs, integrate_b) = compile_hlsl_stage(
        "entry790_froxel_integrate_cs",
        integrate_cs_hlsl,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (comp_vs, comp_vs_b) = compile_hlsl_stage(
        "entry790_froxel_comp_vs",
        comp_vs_hlsl,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (comp_ps, comp_ps_b) = compile_hlsl_stage(
        "entry790_froxel_comp_ps",
        comp_ps_hlsl,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let inj_b_uav = find_binding(&inject_b, &[10], 0);
    let int_b_src = find_binding(&integrate_b, &[1], 0);
    let int_b_dst = find_binding(&integrate_b, &[10], 0);
    let int_b_probe = find_binding(&integrate_b, &[4], 1);
    let ps_b_vol = find_binding(&comp_ps_b, &[1], 0);
    let ps_b_samp = find_binding(&comp_ps_b, &[3], 0);

    let probe_bytes = u64::from(PROBE_SLICES) * 16;
    let out_pitch = aligned_pitch(OUT_W * 8); // RGBA16F = 8 bytes/pixel
    let out_rb_bytes = u64::from(out_pitch) * u64::from(OUT_H);

    let specs = vec![
        make_tex3d_spec(
            VOL_SCATTER,
            FROXEL_W,
            FROXEL_H,
            FROXEL_D,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
        ),
        make_tex3d_spec(
            VOL_ACCUM,
            FROXEL_W,
            FROXEL_H,
            FROXEL_D,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
        ),
        make_buffer_spec(BUF_PROBE_SLICES, probe_bytes, false, false),
        make_tex2d_spec(
            TEX_COMPOSITE,
            OUT_W,
            OUT_H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            true,
        ),
        make_buffer_spec(RB_PROBE_SLICES, probe_bytes, false, true),
        make_buffer_spec(RB_COMPOSITE, out_rb_bytes, false, true),
    ];
    let all_res_ids: Vec<u64> = specs.iter().map(|s| s.id).collect();

    let mut rtv_fmts = [0u32; 8];
    rtv_fmts[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
    let gfx_psos = vec![make_gfx_pso(
        PSO_GFX_COMPOSITE,
        comp_vs,
        Some(comp_ps),
        merge_bindings(&[&comp_vs_b, &comp_ps_b]),
        Vec::new(),
        Vec::new(),
        rtv_fmts,
        1,
        0,
        false,
        false,
        D3D12_COMPARISON_FUNC_ALWAYS,
    )];

    let compute_psos = vec![
        D3d12ExecComputePsoSpec {
            id: PSO_CS_INJECT,
            cs_spirv: inject_cs,
            bindings: inject_b,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_CS_INTEGRATE,
            cs_spirv: integrate_cs,
            bindings: integrate_b,
        },
    ];

    let cmds = vec![
        // Pass 1: 3D froxel scattering & extinction injection (32x32x16).
        barrier_cmd(VOL_SCATTER, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_INJECT,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: inj_b_uav.spirv_binding,
                kind: inj_b_uav.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: VOL_SCATTER,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: FROXEL_D,
                    view_dimension: D3D12_UAV_DIMENSION_TEXTURE3D,
                },
            }],
            x: FROXEL_W / 4,
            y: FROXEL_H / 4,
            z: FROXEL_D / 4,
        },
        // Pass 2: Front-to-back Beer-Lambert transmittance integration across 16 slices.
        barrier_cmd(
            VOL_SCATTER,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(VOL_ACCUM, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        barrier_cmd(BUF_PROBE_SLICES, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_INTEGRATE,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: int_b_src.spirv_binding,
                    kind: int_b_src.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: VOL_SCATTER,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE3D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: FROXEL_D,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: int_b_dst.spirv_binding,
                    kind: int_b_dst.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: VOL_ACCUM,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: FROXEL_D,
                        view_dimension: D3D12_UAV_DIMENSION_TEXTURE3D,
                    },
                },
                buf_slot(
                    int_b_probe,
                    SHADER_STAGE_COMPUTE_BIT,
                    BUF_PROBE_SLICES,
                    probe_bytes,
                ),
            ],
            x: FROXEL_W / 8,
            y: FROXEL_H / 8,
            z: 1,
        },
        // Pass 3: Trilinear aerial-perspective composite onto 64x64 RGBA16F scene.
        barrier_cmd(
            VOL_ACCUM,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(TEX_COMPOSITE, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_COMPOSITE,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_COMPOSITE, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, OUT_W as f32, OUT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, OUT_W as i32, OUT_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX_COMPOSITE,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: ps_b_vol.spirv_binding,
                    kind: ps_b_vol.kind,
                    stages: SHADER_STAGE_PIXEL_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: VOL_ACCUM,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE3D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: FROXEL_D,
                    },
                },
                sampler_slot(
                    ps_b_samp,
                    SHADER_STAGE_PIXEL_BIT,
                    D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                    1.0,
                ),
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            BUF_PROBE_SLICES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_COMPOSITE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_PROBE_SLICES,
            dst_offset: 0,
            src_id: BUF_PROBE_SLICES,
            src_offset: 0,
            num_bytes: probe_bytes,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_COMPOSITE,
            dst_offset: 0,
            row_pitch: out_pitch,
            width: OUT_W,
            height: OUT_H,
            src_tex_id: TEX_COMPOSITE,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &specs,
            &[],
            &[
                (RB_PROBE_SLICES, probe_bytes as usize),
                (RB_COMPOSITE, out_rb_bytes as usize),
            ],
            &gfx_psos,
            &compute_psos,
            &cmds,
            None,
        )
        .expect("volumetric froxel 3D fog execute_batch");

    let rb_probe = find_rb(&batch.readback_buffers, RB_PROBE_SLICES);
    let rb_comp = find_rb(&batch.readback_buffers, RB_COMPOSITE);

    // Build CPU reference integrated 3D volume (32x32x16).
    let mut cpu_accum = vec![[0.0f32; 4]; (FROXEL_W * FROXEL_H * FROXEL_D) as usize];
    const DZ: f32 = 0.5;
    for y in 0..FROXEL_H {
        for x in 0..FROXEL_W {
            let mut acc_rgb = [0.0f32; 3];
            let mut trans = 1.0f32;
            for z in 0..FROXEL_D {
                let s = cpu_froxel_inject(x, y, z);
                let sigma = s[3];
                let slice_trans = (-sigma * DZ).exp();
                let factor = if sigma > 1e-4 {
                    (1.0 - slice_trans) / sigma
                } else {
                    DZ
                };
                acc_rgb[0] += trans * s[0] * factor;
                acc_rgb[1] += trans * s[1] * factor;
                acc_rgb[2] += trans * s[2] * factor;
                trans *= slice_trans;
                let idx = ((z * FROXEL_H + y) * FROXEL_W + x) as usize;
                cpu_accum[idx] = [acc_rgb[0], acc_rgb[1], acc_rgb[2], trans];
            }
        }
    }

    // Verify Beer-Lambert transmittance decay across all 16 depth slices on both probe columns.
    let probe_coords = [(10u32, 14u32), (23u32, 18u32)];
    let mut max_probe_err = 0.0f32;
    for (p_idx, &(px, py)) in probe_coords.iter().enumerate() {
        let mut prev_t = 1.0f32;
        for z in 0..FROXEL_D {
            let slot = (p_idx as u32 * FROXEL_D + z) as usize;
            let got = [
                read_f32(rb_probe, slot * 16),
                read_f32(rb_probe, slot * 16 + 4),
                read_f32(rb_probe, slot * 16 + 8),
                read_f32(rb_probe, slot * 16 + 12),
            ];
            let exp = cpu_accum[((z * FROXEL_H + py) * FROXEL_W + px) as usize];
            assert!(
                got[3] < prev_t,
                "probe ({px},{py}) slice {z} transmittance not strictly decaying: prev={prev_t} got={}",
                got[3]
            );
            prev_t = got[3];
            for ch in 0..4 {
                let err = (got[ch] - exp[ch]).abs();
                max_probe_err = max_probe_err.max(err);
                assert!(
                    err <= 2e-3,
                    "probe ({px},{py}) slice {z} ch={ch} mismatch: got={} exp={} (err={err})",
                    got[ch],
                    exp[ch]
                );
            }
        }
    }

    // Verify all 4096 composited pixels and transmittance decay across near/mid/far bands.
    let mut max_comp_err = 0.0f32;
    let mut band_trans_sum = [0.0f64; 4];
    let mut band_counts = [0u32; 4];
    for y in 0..OUT_H {
        for x in 0..OUT_W {
            let u = (x as f32 + 0.5) / OUT_W as f32;
            let v = (y as f32 + 0.5) / OUT_H as f32;
            let (band, depth_w, scene_rgb) = if x < 16 {
                (0usize, 0.125f32, [0.80f32, 0.25, 0.20])
            } else if x < 32 {
                (1usize, 0.375f32, [0.25f32, 0.75, 0.30])
            } else if x < 48 {
                (2usize, 0.6875f32, [0.30f32, 0.40, 0.85])
            } else {
                (3usize, 0.96875f32, [0.85f32, 0.75, 0.25])
            };
            let fog = cpu_trilinear_sample_3d(&cpu_accum, u, v, depth_w);
            let exp = [
                scene_rgb[0] * fog[3] + fog[0],
                scene_rgb[1] * fog[3] + fog[1],
                scene_rgb[2] * fog[3] + fog[2],
                fog[3],
            ];
            let got = read_rgba16f(rb_comp, out_pitch, x, y);
            band_trans_sum[band] += f64::from(got[3]);
            band_counts[band] += 1;
            for ch in 0..4 {
                let err = (got[ch] - exp[ch]).abs();
                max_comp_err = max_comp_err.max(err);
                assert!(
                    err <= 4e-3,
                    "froxel composite ({x},{y}) ch={ch} mismatch: got={} exp={} (err={err})",
                    got[ch],
                    exp[ch]
                );
            }
        }
    }

    let avg_t: [f64; 4] = [
        band_trans_sum[0] / f64::from(band_counts[0]),
        band_trans_sum[1] / f64::from(band_counts[1]),
        band_trans_sum[2] / f64::from(band_counts[2]),
        band_trans_sum[3] / f64::from(band_counts[3]),
    ];
    assert!(
        avg_t[0] > avg_t[1] && avg_t[1] > avg_t[2] && avg_t[2] > avg_t[3],
        "expected monotonic depth-band transmittance decay, got {avg_t:?}"
    );

    eprintln!(
        "[entry790 pass] volumetric_froxel_fog_3d on `{}`: probes=32/32 (max_err={max_probe_err:.5}) composite=4096/4096 (max_err={max_comp_err:.5}) avg_band_T=[near={:.4}, mid_near={:.4}, mid_far={:.4}, far={:.4}]",
        caps.device_name, avg_t[0], avg_t[1], avg_t[2], avg_t[3],
    );

    cleanup_and_check_leaks(&mut exec, &all_res_ids, "volumetric_froxel_fog_3d");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
