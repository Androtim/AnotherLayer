//! Entry #795: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//!
//! 1. **Visibility Buffer + Material Classify + Indirect Compute Shading (`entry795_visbuf_material_classify_and_indirect_shade_dual_adapter`):**
//!    - Rasterizes multi-material indexed geometry (4 distinct materials plus an occluded deeper
//!      draw tested by `LESS` depth testing) into a `64x64` `R32_UINT` visibility buffer encoding
//!      `(material_id << 24) | (draw_id << 16) | prim_id` alongside `D32_FLOAT` depth.
//!    - Runs a compute classify pass (`cs_5_0`) using `InterlockedAdd` atomic counters to bin
//!      every covered pixel by `material_id` into compacted per-material pixel lists
//!      (`RWStructuredBuffer`), followed by a compact args-build pass writing
//!      `(ceil(count / 64), 1, 1)` dispatch arguments.
//!    - Executes per-material indirect compute shading via `ExecuteIndirect` (`Dispatch`),
//!      reading the compacted lists and visibility buffer to write distinct material responses
//!      into `RGBA8_UNORM`.
//!    - Verifies exact per-material pixel counts (`sum == covered pixels`), exact indirect
//!      dispatch arguments, and all `4096/4096` pixels against the CPU reference on both
//!      RTX 4060 Ti and Lavapipe.
//!
//! 2. **HDR Bloom Pyramid + 256-Bin Log-Luminance Histogram + ACES Tonemap (`entry795_hdr_bloom_pyramid_histogram_and_aces_tonemap_dual_adapter`):**
//!    - Synthesizes a `64x64` `R16G16B16A16_FLOAT` HDR scene (`0.0..8.0` with two bright emissive
//!      cores and a dark shadow corner).
//!    - Computes a 256-bin log-luminance histogram using `groupshared` atomic bins merged via
//!      global `InterlockedAdd` into a `RWByteAddressBuffer`, followed by an exposure-adaptation
//!      compute pass computing weighted average luminance and adapted exposure.
//!    - Builds a 5-mip bloom downsample pyramid (`64 -> 32 -> 16 -> 8 -> 4` `RGBA16F` with
//!      bright-pass thresholding on mip 0) and a 4-step progressive 3x3 tent-filter upsample
//!      additive chain back to `64x64` with explicit UAV barriers per mip, then applies ACES
//!      filmic tonemapping and sRGB encoding into `RGBA8_UNORM`.
//!    - Verifies exact 256-bin histogram counts (`sum == 4096`), adapted exposure, bloom halo
//!      energy around emissive hotspots, and all `4096/4096` final pixels against the CPU
//!      reference on both RTX 4060 Ti and Lavapipe.
//!
//! 3. **Compute Terrain/Normal/Splat + Multi-Viewport Dynamic CBV Ring + Instanced Props (`entry795_compute_terrain_splat_and_multi_viewport_instanced_dual_adapter`):**
//!    - Generates a `64x64` procedural heightmap (`R32_FLOAT`) and finite-difference normal +
//!      biome splat texture (`RGBA8_UNORM`) via compute shaders, transitioned via explicit
//!      `UAV -> SRV` barriers.
//!    - Renders 4 distinct `32x32` screen quadrants in a single Graphics command list using
//!      `RSSetViewports`, `RSSetScissorRects`, and 256-byte-aligned dynamic CBV ring offsets
//!      (4 distinct camera/tint transforms), plus instanced prop markers (`SV_InstanceID`,
//!      including a seam-straddling instance) sampling the compute-generated height and splat
//!      textures.
//!    - Verifies exact quadrant boundary isolation (zero scissor bleed across seams) and all
//!      `4096/4096` pixels against the CPU reference on both RTX 4060 Ti and Lavapipe.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecIndirectArg, D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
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
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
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
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT: u32 = 0x0000_0200;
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry795")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry795_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry795 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry795] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry795 skip] {label}: executor init failed ({e:?})");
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

fn f32_to_f16(val: f32) -> u16 {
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
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - new_exp);
        let round = ((mant | 0x0080_0000) >> (13 - new_exp)) & 1;
        return sign | ((m + round) as u16);
    }
    let half_mant = (mant >> 13) as u16;
    let rem = mant & 0x1FFF;
    let round_up = rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) != 0);
    let mut res = sign | ((new_exp as u16) << 10) | half_mant;
    if round_up {
        res = res.wrapping_add(1);
    }
    res
}

fn quantize_f16(v: f32) -> f32 {
    f16_to_f32(f32_to_f16(v))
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

fn unorm8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8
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
        "[entry795 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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
// Test 1: Visibility Buffer + Material Classify + Indirect Compute Shading
// ============================================================================

#[derive(Clone, Copy)]
struct VisQuad {
    mat_id: u32,
    draw_id: u32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    z: f32,
}

#[test]
fn entry795_visbuf_material_classify_and_indirect_shade_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("visbuf_indirect_shade") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const NUM_PIXELS: u32 = W * H;
    const NUM_MATS: u32 = 4;

    // Each quad has even width and odd height so the diagonal never intersects a pixel center
    // (x + 0.5, y + 0.5), making triangle prim_id ownership 100% deterministic across GPUs.
    let quads = [
        VisQuad {
            mat_id: 0,
            draw_id: 0,
            x0: 4,
            y0: 4,
            x1: 44,
            y1: 43,
            z: 0.80,
        },
        VisQuad {
            mat_id: 1,
            draw_id: 1,
            x0: 20,
            y0: 6,
            x1: 60,
            y1: 45,
            z: 0.60,
        },
        VisQuad {
            mat_id: 2,
            draw_id: 2,
            x0: 10,
            y0: 25,
            x1: 50,
            y1: 60,
            z: 0.40,
        },
        VisQuad {
            mat_id: 3,
            draw_id: 3,
            x0: 22,
            y0: 17,
            x1: 42,
            y1: 48,
            z: 0.20,
        },
        // Fully occluded behind Draw 3 (z = 0.20) to verify depth test rejection.
        VisQuad {
            mat_id: 0,
            draw_id: 4,
            x0: 24,
            y0: 19,
            x1: 40,
            y1: 46,
            z: 0.90,
        },
    ];

    let mut vb_bytes = Vec::<u8>::with_capacity(quads.len() * 4 * 16);
    let mut ib_bytes = Vec::<u8>::with_capacity(quads.len() * 6 * 4);
    for (qi, q) in quads.iter().enumerate() {
        let to_ndc_x = |px: u32| (px as f32 / W as f32) * 2.0 - 1.0;
        let to_ndc_y = |py: u32| 1.0 - (py as f32 / H as f32) * 2.0;
        let verts = [
            [to_ndc_x(q.x0), to_ndc_y(q.y0), q.z, 1.0],
            [to_ndc_x(q.x1), to_ndc_y(q.y0), q.z, 1.0],
            [to_ndc_x(q.x1), to_ndc_y(q.y1), q.z, 1.0],
            [to_ndc_x(q.x0), to_ndc_y(q.y1), q.z, 1.0],
        ];
        for v in verts {
            for f in v {
                vb_bytes.extend_from_slice(&f.to_le_bytes());
            }
        }
        let base_v = (qi as u32) * 4;
        for idx in [
            base_v,
            base_v + 1,
            base_v + 2,
            base_v,
            base_v + 2,
            base_v + 3,
        ] {
            ib_bytes.extend_from_slice(&idx.to_le_bytes());
        }
    }

    let vis_vs_hlsl = r#"
struct VsIn {
    float4 pos : POSITION;
};
struct VsOut {
    float4 pos : SV_Position;
};
VsOut VSMain(VsIn i) {
    VsOut o;
    o.pos = i.pos;
    return o;
}
"#;

    let vis_ps_hlsl = r#"
cbuffer DrawMeta : register(b0) {
    uint g_mat_id;
    uint g_draw_id;
    uint g_pad0;
    uint g_pad1;
};
uint PSMain(float4 pos : SV_Position, uint prim_id : SV_PrimitiveID) : SV_Target0 {
    return (g_mat_id << 24u) | (g_draw_id << 16u) | (prim_id & 0xFFFFu);
}
"#;

    let classify_cs_hlsl = r#"
Texture2D<uint> g_visbuf : register(t0);
RWStructuredBuffer<uint> g_mat_counts : register(u0);
RWStructuredBuffer<uint> g_mat_lists : register(u1);

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= 64u || dtid.y >= 64u) {
        return;
    }
    uint vis = g_visbuf.Load(int3(dtid.x, dtid.y, 0));
    if (vis == 0xFFFFFFFFu) {
        return;
    }
    uint mat_id = (vis >> 24u) & 0xFFu;
    if (mat_id >= 4u) {
        return;
    }
    uint slot = 0u;
    InterlockedAdd(g_mat_counts[mat_id], 1u, slot);
    g_mat_lists[mat_id * 4096u + slot] = (dtid.y << 16u) | dtid.x;
}
"#;

    let args_cs_hlsl = r#"
StructuredBuffer<uint> g_mat_counts : register(t0);
RWStructuredBuffer<uint> g_indirect_args : register(u0);

[numthreads(4, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint m = dtid.x;
    if (m >= 4u) {
        return;
    }
    uint count = g_mat_counts[m];
    uint groups_x = (count + 63u) / 64u;
    g_indirect_args[m * 4u + 0u] = groups_x;
    g_indirect_args[m * 4u + 1u] = 1u;
    g_indirect_args[m * 4u + 2u] = 1u;
    g_indirect_args[m * 4u + 3u] = count;
}
"#;

    let shade_cs_hlsl = r#"
cbuffer ShadeMeta : register(b0) {
    uint g_mat_id;
    uint g_pad0;
    uint g_pad1;
    uint g_pad2;
};
Texture2D<uint> g_visbuf : register(t0);
StructuredBuffer<uint> g_mat_counts : register(t1);
StructuredBuffer<uint> g_mat_lists : register(t2);
RWTexture2D<float4> g_out_rgba : register(u0);

[numthreads(64, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    uint count = g_mat_counts[g_mat_id];
    if (idx >= count) {
        return;
    }
    uint packed = g_mat_lists[g_mat_id * 4096u + idx];
    uint px = packed & 0xFFFFu;
    uint py = (packed >> 16u) & 0xFFFFu;
    uint vis = g_visbuf.Load(int3(px, py, 0));
    uint draw_id = (vis >> 16u) & 0xFFu;
    uint prim_id = vis & 0xFFFFu;

    float fx = float(px) / 63.0;
    float fy = float(py) / 63.0;
    float pf = float(prim_id & 1u);
    float df = float(draw_id) * 0.05;

    float3 rgb = float3(0.0, 0.0, 0.0);
    if (g_mat_id == 0u) {
        rgb = float3(0.68 + 0.24 * fx, 0.20 + 0.16 * fy, 0.12 + 0.22 * pf + df);
    } else if (g_mat_id == 1u) {
        rgb = float3(0.12 + 0.20 * pf, 0.64 + 0.26 * fx, 0.26 + 0.22 * fy + df);
    } else if (g_mat_id == 2u) {
        rgb = float3(0.14 + 0.16 * fy, 0.28 + 0.20 * pf + df, 0.70 + 0.24 * fx);
    } else {
        rgb = float3(0.76 + 0.16 * pf, 0.62 + 0.22 * fx, 0.14 + 0.16 * fy + df);
    }
    g_out_rgba[uint2(px, py)] = float4(saturate(rgb), 1.0);
}
"#;

    let (vis_vs, vis_vs_b) = compile_hlsl_stage(
        "entry795_vis_vs",
        vis_vs_hlsl,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (vis_ps, vis_ps_b) = compile_hlsl_stage(
        "entry795_vis_ps",
        vis_ps_hlsl,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (classify_cs, classify_b) = compile_hlsl_stage(
        "entry795_vis_classify_cs",
        classify_cs_hlsl,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (args_cs, args_b) = compile_hlsl_stage(
        "entry795_vis_args_cs",
        args_cs_hlsl,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (shade_cs, shade_b) = compile_hlsl_stage(
        "entry795_vis_shade_cs",
        shade_cs_hlsl,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );

    const BUF_VB: u64 = 101;
    const BUF_IB: u64 = 102;
    const TEX_VISBUF: u64 = 103;
    const TEX_DEPTH: u64 = 104;
    const BUF_MAT_COUNTS: u64 = 105;
    const BUF_MAT_LISTS: u64 = 106;
    const BUF_INDIRECT_ARGS: u64 = 107;
    const TEX_OUT_RGBA: u64 = 108;
    const RB_MAT_COUNTS: u64 = 109;
    const RB_INDIRECT_ARGS: u64 = 110;
    const RB_OUT_RGBA: u64 = 111;

    const PSO_VIS_GFX: u64 = 1001;
    const PSO_CLASSIFY: u64 = 1002;
    const PSO_ARGS: u64 = 1003;
    const PSO_SHADE: u64 = 1004;

    let counts_size = (NUM_MATS * 4) as u64;
    let lists_size = (NUM_MATS * NUM_PIXELS * 4) as u64;
    let args_size = (NUM_MATS * 16) as u64;
    let out_pitch = aligned_pitch(W * 4);
    let out_rb_bytes = (out_pitch * H) as u64;

    let specs = vec![
        make_buffer_spec(BUF_VB, vb_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_IB, ib_bytes.len() as u64, true, false),
        make_tex2d_spec(TEX_VISBUF, W, H, 1, DXGI_FORMAT_R32_UINT, false, true),
        make_tex2d_spec(TEX_DEPTH, W, H, 1, DXGI_FORMAT_D32_FLOAT, true, false),
        make_buffer_spec(BUF_MAT_COUNTS, counts_size, false, false),
        make_buffer_spec(BUF_MAT_LISTS, lists_size, false, false),
        make_buffer_spec(BUF_INDIRECT_ARGS, args_size, false, false),
        make_tex2d_spec(
            TEX_OUT_RGBA,
            W,
            H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RB_MAT_COUNTS, counts_size, false, true),
        make_buffer_spec(RB_INDIRECT_ARGS, args_size, false, true),
        make_buffer_spec(RB_OUT_RGBA, out_rb_bytes, false, true),
    ];
    let all_ids: Vec<u64> = specs.iter().map(|s| s.id).collect();

    let gfx_psos = vec![make_gfx_pso(
        PSO_VIS_GFX,
        vis_vs,
        Some(vis_ps),
        merge_bindings(&[&vis_vs_b, &vis_ps_b]),
        vec![("POSITION".to_string(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        [DXGI_FORMAT_R32_UINT, 0, 0, 0, 0, 0, 0, 0],
        1,
        DXGI_FORMAT_D32_FLOAT,
        true,
        true,
        D3D12_COMPARISON_FUNC_LESS,
    )];

    let compute_psos = vec![
        D3d12ExecComputePsoSpec {
            id: PSO_CLASSIFY,
            cs_spirv: classify_cs,
            bindings: classify_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_ARGS,
            cs_spirv: args_cs,
            bindings: args_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_SHADE,
            cs_spirv: shade_cs,
            bindings: shade_b.clone(),
        },
    ];

    let ps_b_meta = find_binding(&vis_ps_b, &[0], 0);
    let cl_b_vis = find_binding(&classify_b, &[1], 0);
    let cl_b_counts = find_binding(&classify_b, &[4], 0);
    let cl_b_lists = find_binding(&classify_b, &[4], 1);
    let ar_b_counts = find_binding(&args_b, &[2], 0);
    let ar_b_args = find_binding(&args_b, &[4], 0);
    let sh_b_meta = find_binding(&shade_b, &[0], 0);
    let sh_b_vis = find_binding(&shade_b, &[1], 0);
    let sh_b_counts = find_binding(&shade_b, &[2], 1);
    let sh_b_lists = find_binding(&shade_b, &[2], 2);
    let sh_b_out = find_binding(&shade_b, &[10], 0);

    let mut cmds = vec![
        // Zero atomic counters and indirect args buffer.
        D3d12ExecCommand::FillBuffer {
            dst_id: BUF_MAT_COUNTS,
            dst_offset: 0,
            num_bytes: counts_size,
            pattern: vec![0u8; 4],
        },
        D3d12ExecCommand::FillBuffer {
            dst_id: BUF_INDIRECT_ARGS,
            dst_offset: 0,
            num_bytes: args_size,
            pattern: vec![0u8; 4],
        },
        barrier_cmd(
            BUF_MAT_COUNTS,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            BUF_INDIRECT_ARGS,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Clear visibility buffer to 0xFFFF_FFFF (uncovered sentinel) and depth to 1.0.
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: TEX_VISBUF,
            mip_slice: 0,
            array_slice: 0,
            color_bits: [0xFFFF_FFFF; 4],
            dst_box: None,
        },
        barrier_cmd(
            TEX_VISBUF,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearDsv {
            resource_id: TEX_DEPTH,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        // Clear output RGBA8 target to dark background color for uncovered pixels.
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_OUT_RGBA,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [16.0 / 255.0, 20.0 / 255.0, 28.0 / 255.0, 1.0],
            rects: Vec::new(),
        },
        // Graphics visibility pass.
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_VISBUF, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(TEX_DEPTH, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_VB, 0, 16)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((BUF_IB, 0, DXGI_FORMAT_R32_UINT))),
    ];

    for (qi, q) in quads.iter().enumerate() {
        cmds.push(D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_VIS_GFX,
            bindings: vec![inline_u32s_slot(
                ps_b_meta,
                SHADER_STAGE_PIXEL_BIT,
                &[q.mat_id, q.draw_id, 0, 0],
            )],
            index_count: 6,
            instance_count: 1,
            first_index: (qi as u32) * 6,
            vertex_offset: 0,
            first_instance: 0,
        });
    }

    // Transition visibility buffer to compute SRV and run material classify pass.
    cmds.extend([
        barrier_cmd(
            TEX_VISBUF,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CLASSIFY,
            bindings: vec![
                tex2d_srv_slot(
                    cl_b_vis,
                    SHADER_STAGE_COMPUTE_BIT,
                    TEX_VISBUF,
                    DXGI_FORMAT_R32_UINT,
                    0,
                    1,
                ),
                buf_slot(
                    cl_b_counts,
                    SHADER_STAGE_COMPUTE_BIT,
                    BUF_MAT_COUNTS,
                    counts_size,
                ),
                buf_slot(
                    cl_b_lists,
                    SHADER_STAGE_COMPUTE_BIT,
                    BUF_MAT_LISTS,
                    lists_size,
                ),
            ],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        barrier_cmd(
            BUF_MAT_COUNTS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            BUF_MAT_LISTS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        // Build indirect dispatch args (ceil(count / 64), 1, 1) per material.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_ARGS,
            bindings: vec![
                buf_slot(
                    ar_b_counts,
                    SHADER_STAGE_COMPUTE_BIT,
                    BUF_MAT_COUNTS,
                    counts_size,
                ),
                buf_slot(
                    ar_b_args,
                    SHADER_STAGE_COMPUTE_BIT,
                    BUF_INDIRECT_ARGS,
                    args_size,
                ),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            BUF_INDIRECT_ARGS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        barrier_cmd(
            TEX_OUT_RGBA,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
    ]);

    // Execute per-material indirect compute shading via ExecuteIndirect(Dispatch).
    for mat_id in 0..NUM_MATS {
        cmds.push(D3d12ExecCommand::ExecuteIndirect {
            pso_id: PSO_SHADE,
            bindings: vec![
                inline_u32s_slot(sh_b_meta, SHADER_STAGE_COMPUTE_BIT, &[mat_id, 0, 0, 0]),
                tex2d_srv_slot(
                    sh_b_vis,
                    SHADER_STAGE_COMPUTE_BIT,
                    TEX_VISBUF,
                    DXGI_FORMAT_R32_UINT,
                    0,
                    1,
                ),
                buf_slot(
                    sh_b_counts,
                    SHADER_STAGE_COMPUTE_BIT,
                    BUF_MAT_COUNTS,
                    counts_size,
                ),
                buf_slot(
                    sh_b_lists,
                    SHADER_STAGE_COMPUTE_BIT,
                    BUF_MAT_LISTS,
                    lists_size,
                ),
                tex2d_uav_slot(sh_b_out, TEX_OUT_RGBA, 0),
            ],
            args: vec![D3d12ExecIndirectArg::Dispatch],
            arg_buf_id: BUF_INDIRECT_ARGS,
            arg_offset: u64::from(mat_id) * 16,
            count_buf_id: None,
            count_offset: 0,
            max_count: 1,
            stride: 12,
        });
    }

    // Read back counts, indirect args, and shaded output.
    cmds.extend([
        barrier_cmd(
            BUF_MAT_COUNTS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            BUF_INDIRECT_ARGS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_OUT_RGBA,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_MAT_COUNTS,
            dst_offset: 0,
            src_id: BUF_MAT_COUNTS,
            src_offset: 0,
            num_bytes: counts_size,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_INDIRECT_ARGS,
            dst_offset: 0,
            src_id: BUF_INDIRECT_ARGS,
            src_offset: 0,
            num_bytes: args_size,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_OUT_RGBA,
            dst_offset: 0,
            row_pitch: out_pitch,
            width: W,
            height: H,
            src_tex_id: TEX_OUT_RGBA,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let batch = exec
        .execute_batch(
            &specs,
            &[(BUF_VB, vb_bytes.as_slice()), (BUF_IB, ib_bytes.as_slice())],
            &[
                (RB_MAT_COUNTS, counts_size as usize),
                (RB_INDIRECT_ARGS, args_size as usize),
                (RB_OUT_RGBA, out_rb_bytes as usize),
            ],
            &gfx_psos,
            &compute_psos,
            &cmds,
            None,
        )
        .expect("visbuf + material classify + indirect shade execute_batch");

    let rb_counts = find_rb(&batch.readback_buffers, RB_MAT_COUNTS);
    let rb_args = find_rb(&batch.readback_buffers, RB_INDIRECT_ARGS);
    let rb_out = find_rb(&batch.readback_buffers, RB_OUT_RGBA);

    // CPU reference rasterization, classification, and per-material shading.
    let mut cpu_vis = vec![0xFFFF_FFFFu32; NUM_PIXELS as usize];
    let mut cpu_depth = vec![1.0f32; NUM_PIXELS as usize];
    for q in &quads {
        let qw = (q.x1 - q.x0) as f32;
        let qh = (q.y1 - q.y0) as f32;
        for py in q.y0..q.y1 {
            for px in q.x0..q.x1 {
                let idx = (py * W + px) as usize;
                if q.z < cpu_depth[idx] {
                    cpu_depth[idx] = q.z;
                    let lx = (px - q.x0) as f32 + 0.5;
                    let ly = (py - q.y0) as f32 + 0.5;
                    // Triangle 0 is (v0, v1, v2) upper-right; triangle 1 is (v0, v2, v3) lower-left.
                    let prim_id = if lx * qh > ly * qw { 0u32 } else { 1u32 };
                    cpu_vis[idx] = (q.mat_id << 24) | (q.draw_id << 16) | prim_id;
                }
            }
        }
    }

    let mut cpu_counts = [0u32; NUM_MATS as usize];
    for &vis in &cpu_vis {
        if vis != 0xFFFF_FFFF {
            let m = ((vis >> 24) & 0xFF) as usize;
            cpu_counts[m] += 1;
        }
    }
    let cpu_covered: u32 = cpu_counts.iter().sum();

    let mut gpu_counts = [0u32; NUM_MATS as usize];
    for m in 0..NUM_MATS as usize {
        gpu_counts[m] = read_u32(rb_counts, m * 4);
        assert_eq!(
            gpu_counts[m], cpu_counts[m],
            "material {m} pixel count mismatch: gpu={} cpu={}",
            gpu_counts[m], cpu_counts[m]
        );
        let gx = read_u32(rb_args, m * 16);
        let gy = read_u32(rb_args, m * 16 + 4);
        let gz = read_u32(rb_args, m * 16 + 8);
        let cnt = read_u32(rb_args, m * 16 + 12);
        assert_eq!(gx, cpu_counts[m].div_ceil(64), "mat {m} groups_x mismatch");
        assert_eq!(gy, 1, "mat {m} groups_y mismatch");
        assert_eq!(gz, 1, "mat {m} groups_z mismatch");
        assert_eq!(cnt, cpu_counts[m], "mat {m} args count mismatch");
    }
    let gpu_covered: u32 = gpu_counts.iter().sum();
    assert_eq!(gpu_covered, cpu_covered, "total covered pixel sum mismatch");
    assert!(gpu_covered > 0 && gpu_covered < NUM_PIXELS);

    let mut exact_pixels = 0u32;
    let mut max_lsb_err = 0u8;
    for py in 0..H {
        for px in 0..W {
            let vis = cpu_vis[(py * W + px) as usize];
            let exp = if vis == 0xFFFF_FFFF {
                [16u8, 20, 28, 255]
            } else {
                let mat_id = (vis >> 24) & 0xFF;
                let draw_id = (vis >> 16) & 0xFF;
                let prim_id = vis & 0xFFFF;
                let fx = px as f32 / 63.0;
                let fy = py as f32 / 63.0;
                let pf = (prim_id & 1) as f32;
                let df = draw_id as f32 * 0.05;
                let rgb = match mat_id {
                    0 => [0.68 + 0.24 * fx, 0.20 + 0.16 * fy, 0.12 + 0.22 * pf + df],
                    1 => [0.12 + 0.20 * pf, 0.64 + 0.26 * fx, 0.26 + 0.22 * fy + df],
                    2 => [0.14 + 0.16 * fy, 0.28 + 0.20 * pf + df, 0.70 + 0.24 * fx],
                    _ => [0.76 + 0.16 * pf, 0.62 + 0.22 * fx, 0.14 + 0.16 * fy + df],
                };
                [unorm8(rgb[0]), unorm8(rgb[1]), unorm8(rgb[2]), 255]
            };
            let got = read_rgba8(rb_out, out_pitch, px, py);
            let mut px_err = 0u8;
            for c in 0..4 {
                let d = got[c].abs_diff(exp[c]);
                px_err = px_err.max(d);
            }
            if px_err == 0 {
                exact_pixels += 1;
            }
            max_lsb_err = max_lsb_err.max(px_err);
            assert!(
                px_err <= 1,
                "visbuf pixel ({px},{py}) vis=0x{vis:08x} mismatch: got={got:?} exp={exp:?}"
            );
        }
    }

    eprintln!(
        "[entry795 PASS] visbuf_indirect_shade on `{}`: mat_counts={gpu_counts:?} covered={gpu_covered}/{NUM_PIXELS} pixels={NUM_PIXELS}/{NUM_PIXELS} exact={exact_pixels} max_lsb_err={max_lsb_err}",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &all_ids, "visbuf_indirect_shade");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: HDR Bloom Pyramid + 256-Bin Log-Luminance Histogram + ACES Tonemap
// ============================================================================

fn cpu_hdr_scene_pixel(x: u32, y: u32) -> [f32; 3] {
    if x < 8 && y < 8 {
        let v = 1.0 / 4096.0;
        return [v, v, v];
    }
    let cx = (x / 4) * 4;
    let cy = (y / 4) * 4;
    let fx = cx as f32 / 63.0;
    let fy = cy as f32 / 63.0;
    let mut r = 0.223 + 0.40 * fx;
    let mut g = 0.187 + 0.35 * fy;
    let mut b = 0.261 + 0.30 * ((cx + cy) as f32 / 126.0);

    if x < 16 && y < 16 {
        r *= 0.08;
        g *= 0.08;
        b *= 0.08;
    }

    let dx1 = cx as f32 - 44.0;
    let dy1 = cy as f32 - 20.0;
    let d1_sq = dx1 * dx1 + dy1 * dy1;
    let e1 = 1.0 / (1.0 + d1_sq * (1.0 / 12.0));
    let e1_2 = e1 * e1;
    r += e1_2 * 7.2;
    g += e1_2 * 4.4;
    b += e1_2 * 1.4;

    let dx2 = cx as f32 - 24.0;
    let dy2 = cy as f32 - 46.0;
    let d2_sq = dx2 * dx2 + dy2 * dy2;
    let e2 = 1.0 / (1.0 + d2_sq * (1.0 / 14.0));
    let e2_2 = e2 * e2;
    r += e2_2 * 1.1;
    g += e2_2 * 5.2;
    b += e2_2 * 7.6;

    // Snap to exact FP16 dyadic fractions (multiples of 1/256) so RGBA16F storage is bit-exact
    // across hardware RTZ and IEEE RTE implementations.
    [
        (r * 256.0).floor() / 256.0,
        (g * 256.0).floor() / 256.0,
        (b * 256.0).floor() / 256.0,
    ]
}

fn cpu_linear_sample_clamp(img: &[[f32; 3]], w: u32, h: u32, u: f32, v: f32) -> [f32; 3] {
    let sx = (u.clamp(0.0, 1.0) * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
    let sy = (v.clamp(0.0, 1.0) * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
    let x0 = sx.floor() as u32;
    let y0 = sy.floor() as u32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = sx - x0 as f32;
    let ty = sy - y0 as f32;

    let c00 = img[(y0 * w + x0) as usize];
    let c10 = img[(y0 * w + x1) as usize];
    let c01 = img[(y1 * w + x0) as usize];
    let c11 = img[(y1 * w + x1) as usize];

    let mut out = [0.0f32; 3];
    for ch in 0..3 {
        let top = c00[ch] * (1.0 - tx) + c10[ch] * tx;
        let bot = c01[ch] * (1.0 - tx) + c11[ch] * tx;
        out[ch] = top * (1.0 - ty) + bot * ty;
    }
    out
}

fn cpu_srgb_encode(c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0);
    if x <= 0.003_130_8 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

#[test]
fn entry795_hdr_bloom_pyramid_histogram_and_aces_tonemap_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("hdr_bloom_hist_aces") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const NUM_PIXELS: u32 = W * H;
    const MIP_COUNT: u32 = 5; // 64, 32, 16, 8, 4

    let synth_cs_hlsl = r#"
RWTexture2D<float4> g_hdr : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= 64u || dtid.y >= 64u) {
        return;
    }
    if (dtid.x < 8u && dtid.y < 8u) {
        float v = 1.0 / 4096.0;
        g_hdr[dtid.xy] = float4(v, v, v, 1.0);
        return;
    }
    uint cx = (dtid.x / 4u) * 4u;
    uint cy = (dtid.y / 4u) * 4u;
    float fx = float(cx) / 63.0;
    float fy = float(cy) / 63.0;
    float3 rgb = float3(
        0.223 + 0.40 * fx,
        0.187 + 0.35 * fy,
        0.261 + 0.30 * (float(cx + cy) / 126.0)
    );
    if (dtid.x < 16u && dtid.y < 16u) {
        rgb *= 0.08;
    }

    float dx1 = float(cx) - 44.0;
    float dy1 = float(cy) - 20.0;
    float e1 = 1.0 / (1.0 + (dx1 * dx1 + dy1 * dy1) * (1.0 / 12.0));
    rgb += (e1 * e1) * float3(7.2, 4.4, 1.4);

    float dx2 = float(cx) - 24.0;
    float dy2 = float(cy) - 46.0;
    float e2 = 1.0 / (1.0 + (dx2 * dx2 + dy2 * dy2) * (1.0 / 14.0));
    rgb += (e2 * e2) * float3(1.1, 5.2, 7.6);

    rgb = floor(rgb * 256.0) / 256.0;
    g_hdr[dtid.xy] = float4(rgb, 1.0);
}
"#;

    let hist_cs_hlsl = r#"
Texture2D<float4> g_hdr : register(t0);
RWByteAddressBuffer g_hist : register(u0);

groupshared uint gs_bins[256];

[numthreads(16, 16, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID, uint gidx : SV_GroupIndex) {
    gs_bins[gidx] = 0u;
    GroupMemoryBarrierWithGroupSync();

    if (dtid.x < 64u && dtid.y < 64u) {
        float3 rgb = g_hdr.Load(int3(dtid.x, dtid.y, 0)).rgb;
        float lum = dot(rgb, float3(0.2126, 0.7152, 0.0722));
        uint bin = 0u;
        if (lum >= 0.001) {
            float norm = saturate((log2(lum) + 8.0) / 12.0);
            bin = clamp((uint)(norm * 254.0 + 1.0), 1u, 255u);
        }
        InterlockedAdd(gs_bins[bin], 1u);
    }
    GroupMemoryBarrierWithGroupSync();

    uint c = gs_bins[gidx];
    if (c > 0u) {
        g_hist.InterlockedAdd(gidx * 4u, c);
    }
}
"#;

    let adapt_cs_hlsl = r#"
RWByteAddressBuffer g_hist : register(u0);
RWStructuredBuffer<float> g_exposure : register(u1);

groupshared uint gs_weighted[256];
groupshared uint gs_nonzero[256];

[numthreads(256, 1, 1)]
void CSMain(uint gidx : SV_GroupIndex) {
    uint c = g_hist.Load(gidx * 4u);
    gs_weighted[gidx] = (gidx > 0u) ? (c * gidx) : 0u;
    gs_nonzero[gidx] = (gidx > 0u) ? c : 0u;
    GroupMemoryBarrierWithGroupSync();

    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (gidx < s) {
            gs_weighted[gidx] += gs_weighted[gidx + s];
            gs_nonzero[gidx] += gs_nonzero[gidx + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (gidx == 0u) {
        float nz = max(float(gs_nonzero[0]), 1.0);
        float avg_bin = float(gs_weighted[0]) / nz;
        float avg_log_lum = -8.0 + ((avg_bin - 1.0) / 254.0) * 12.0;
        float avg_lum = exp2(avg_log_lum);
        float target_exp = clamp(0.18 / max(avg_lum, 0.05), 0.15, 4.0);
        float adapted_exp = lerp(1.0, target_exp, 0.5);
        g_exposure[0] = avg_lum;
        g_exposure[1] = target_exp;
        g_exposure[2] = adapted_exp;
        g_exposure[3] = nz;
    }
}
"#;

    let bright_cs_hlsl = r#"
Texture2D<float4> g_hdr : register(t0);
RWTexture2D<float4> g_bloom_mip0 : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= 64u || dtid.y >= 64u) {
        return;
    }
    float3 rgb = g_hdr.Load(int3(dtid.x, dtid.y, 0)).rgb;
    float3 bright = max(rgb - float3(1.0, 1.0, 1.0), float3(0.0, 0.0, 0.0));
    g_bloom_mip0[dtid.xy] = float4(bright, 1.0);
}
"#;

    let down_cs_hlsl = r#"
cbuffer DownParams : register(b0) {
    uint g_dst_w;
    uint g_dst_h;
    uint g_pad0;
    uint g_pad1;
};
Texture2D<float4> g_src : register(t0);
RWTexture2D<float4> g_dst : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= g_dst_w || dtid.y >= g_dst_h) {
        return;
    }
    int2 base = int2(dtid.xy * 2u);
    float3 c00 = g_src.Load(int3(base + int2(0, 0), 0)).rgb;
    float3 c10 = g_src.Load(int3(base + int2(1, 0), 0)).rgb;
    float3 c01 = g_src.Load(int3(base + int2(0, 1), 0)).rgb;
    float3 c11 = g_src.Load(int3(base + int2(1, 1), 0)).rgb;
    g_dst[dtid.xy] = float4(0.25 * (c00 + c10 + c01 + c11), 1.0);
}
"#;

    let up_cs_hlsl = r#"
cbuffer UpParams : register(b0) {
    uint g_dst_w;
    uint g_dst_h;
    uint g_src_w;
    uint g_src_h;
};
Texture2D<float4> g_src_up : register(t0);
Texture2D<float4> g_src_down : register(t1);
SamplerState g_lin_clamp : register(s0);
RWTexture2D<float4> g_dst_up : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= g_dst_w || dtid.y >= g_dst_h) {
        return;
    }
    float2 uv = (float2(dtid.xy) + 0.5) / float2(float(g_dst_w), float(g_dst_h));
    float2 texel = float2(1.0 / float(g_src_w), 1.0 / float(g_src_h));

    float3 s00 = g_src_up.SampleLevel(g_lin_clamp, uv + float2(-texel.x, -texel.y), 0.0).rgb;
    float3 s10 = g_src_up.SampleLevel(g_lin_clamp, uv + float2(     0.0, -texel.y), 0.0).rgb;
    float3 s20 = g_src_up.SampleLevel(g_lin_clamp, uv + float2( texel.x, -texel.y), 0.0).rgb;
    float3 s01 = g_src_up.SampleLevel(g_lin_clamp, uv + float2(-texel.x,      0.0), 0.0).rgb;
    float3 s11 = g_src_up.SampleLevel(g_lin_clamp, uv,                              0.0).rgb;
    float3 s21 = g_src_up.SampleLevel(g_lin_clamp, uv + float2( texel.x,      0.0), 0.0).rgb;
    float3 s02 = g_src_up.SampleLevel(g_lin_clamp, uv + float2(-texel.x,  texel.y), 0.0).rgb;
    float3 s12 = g_src_up.SampleLevel(g_lin_clamp, uv + float2(     0.0,  texel.y), 0.0).rgb;
    float3 s22 = g_src_up.SampleLevel(g_lin_clamp, uv + float2( texel.x,  texel.y), 0.0).rgb;

    float3 tent = (s00 + s20 + s02 + s22) * (1.0 / 16.0)
                + (s10 + s01 + s21 + s12) * (2.0 / 16.0)
                + s11 * (4.0 / 16.0);
    float3 base = g_src_down.Load(int3(dtid.xy, 0)).rgb;
    g_dst_up[dtid.xy] = float4(base + tent, 1.0);
}
"#;

    let tonemap_cs_hlsl = r#"
Texture2D<float4> g_hdr : register(t0);
Texture2D<float4> g_bloom : register(t1);
StructuredBuffer<float> g_exposure : register(t2);
RWTexture2D<float4> g_out_rgba : register(u0);

float srgb_ch(float c) {
    float x = saturate(c);
    return (x <= 0.0031308) ? (12.92 * x) : (1.055 * pow(x, 1.0 / 2.4) - 0.055);
}

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= 64u || dtid.y >= 64u) {
        return;
    }
    float3 scene = g_hdr.Load(int3(dtid.xy, 0)).rgb;
    float3 bloom = g_bloom.Load(int3(dtid.xy, 0)).rgb;
    float exp_val = g_exposure[2];
    float3 c = (scene + 0.35 * bloom) * exp_val;
    float3 tm = saturate((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14));
    float3 srgb = float3(srgb_ch(tm.r), srgb_ch(tm.g), srgb_ch(tm.b));
    g_out_rgba[dtid.xy] = float4(srgb, 1.0);
}
"#;

    let (synth_cs, synth_b) = compile_hlsl_stage(
        "entry795_hdr_synth_cs",
        synth_cs_hlsl,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (hist_cs, hist_b) = compile_hlsl_stage(
        "entry795_hdr_hist_cs",
        hist_cs_hlsl,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (adapt_cs, adapt_b) = compile_hlsl_stage(
        "entry795_hdr_adapt_cs",
        adapt_cs_hlsl,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (bright_cs, bright_b) = compile_hlsl_stage(
        "entry795_hdr_bright_cs",
        bright_cs_hlsl,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (down_cs, down_b) = compile_hlsl_stage(
        "entry795_hdr_down_cs",
        down_cs_hlsl,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (up_cs, up_b) = compile_hlsl_stage(
        "entry795_hdr_up_cs",
        up_cs_hlsl,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (tonemap_cs, tonemap_b) = compile_hlsl_stage(
        "entry795_hdr_tonemap_cs",
        tonemap_cs_hlsl,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );

    const TEX_HDR: u64 = 201;
    const BUF_HIST: u64 = 202;
    const BUF_EXPOSURE: u64 = 203;
    const TEX_BLOOM_DOWN: u64 = 204;
    const TEX_BLOOM_UP: u64 = 205;
    const TEX_FINAL_RGBA: u64 = 206;
    const RB_HIST: u64 = 207;
    const RB_EXPOSURE: u64 = 208;
    const RB_BLOOM_MIP0: u64 = 209;
    const RB_FINAL_RGBA: u64 = 210;

    const PSO_SYNTH: u64 = 2001;
    const PSO_HIST: u64 = 2002;
    const PSO_ADAPT: u64 = 2003;
    const PSO_BRIGHT: u64 = 2004;
    const PSO_DOWN: u64 = 2005;
    const PSO_UP: u64 = 2006;
    const PSO_TONEMAP: u64 = 2007;

    let hist_size = 256 * 4u64;
    let exp_size = 4 * 4u64;
    let bloom_pitch = aligned_pitch(W * 8);
    let bloom_rb_bytes = (bloom_pitch * H) as u64;
    let final_pitch = aligned_pitch(W * 4);
    let final_rb_bytes = (final_pitch * H) as u64;

    let specs = vec![
        make_tex2d_spec(
            TEX_HDR,
            W,
            H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_buffer_spec(BUF_HIST, hist_size, false, false),
        make_buffer_spec(BUF_EXPOSURE, exp_size, false, false),
        make_tex2d_spec(
            TEX_BLOOM_DOWN,
            W,
            H,
            MIP_COUNT,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_BLOOM_UP,
            W,
            H,
            MIP_COUNT,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_FINAL_RGBA,
            W,
            H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_buffer_spec(RB_HIST, hist_size, false, true),
        make_buffer_spec(RB_EXPOSURE, exp_size, false, true),
        make_buffer_spec(RB_BLOOM_MIP0, bloom_rb_bytes, false, true),
        make_buffer_spec(RB_FINAL_RGBA, final_rb_bytes, false, true),
    ];
    let all_ids: Vec<u64> = specs.iter().map(|s| s.id).collect();

    let compute_psos = vec![
        D3d12ExecComputePsoSpec {
            id: PSO_SYNTH,
            cs_spirv: synth_cs,
            bindings: synth_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_HIST,
            cs_spirv: hist_cs,
            bindings: hist_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_ADAPT,
            cs_spirv: adapt_cs,
            bindings: adapt_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_BRIGHT,
            cs_spirv: bright_cs,
            bindings: bright_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_DOWN,
            cs_spirv: down_cs,
            bindings: down_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_UP,
            cs_spirv: up_cs,
            bindings: up_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_TONEMAP,
            cs_spirv: tonemap_cs,
            bindings: tonemap_b.clone(),
        },
    ];

    let sy_b_hdr = find_binding(&synth_b, &[10], 0);
    let hi_b_hdr = find_binding(&hist_b, &[1], 0);
    let hi_b_hist = find_binding(&hist_b, &[4], 0);
    let ad_b_hist = find_binding(&adapt_b, &[4], 0);
    let ad_b_exp = find_binding(&adapt_b, &[4], 1);
    let br_b_hdr = find_binding(&bright_b, &[1], 0);
    let br_b_out = find_binding(&bright_b, &[10], 0);
    let dn_b_cb = find_binding(&down_b, &[0], 0);
    let dn_b_src = find_binding(&down_b, &[1], 0);
    let dn_b_dst = find_binding(&down_b, &[10], 0);
    let up_b_cb = find_binding(&up_b, &[0], 0);
    let up_b_src_up = find_binding(&up_b, &[1], 0);
    let up_b_src_dn = find_binding(&up_b, &[1], 1);
    let up_b_samp = find_binding(&up_b, &[3], 0);
    let up_b_dst = find_binding(&up_b, &[10], 0);
    let tm_b_hdr = find_binding(&tonemap_b, &[1], 0);
    let tm_b_bloom = find_binding(&tonemap_b, &[1], 1);
    let tm_b_exp = find_binding(&tonemap_b, &[2], 2);
    let tm_b_out = find_binding(&tonemap_b, &[10], 0);

    let mut cmds = vec![
        D3d12ExecCommand::FillBuffer {
            dst_id: BUF_HIST,
            dst_offset: 0,
            num_bytes: hist_size,
            pattern: vec![0u8; 4],
        },
        barrier_cmd(
            BUF_HIST,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // 1. Synthesize 64x64 RGBA16F HDR scene.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_SYNTH,
            bindings: vec![tex2d_uav_slot(sy_b_hdr, TEX_HDR, 0)],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        barrier_cmd(
            TEX_HDR,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        // 2. 256-bin log-luminance histogram.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_HIST,
            bindings: vec![
                tex2d_srv_slot(
                    hi_b_hdr,
                    SHADER_STAGE_COMPUTE_BIT,
                    TEX_HDR,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                    0,
                    1,
                ),
                buf_slot(hi_b_hist, SHADER_STAGE_COMPUTE_BIT, BUF_HIST, hist_size),
            ],
            x: W / 16,
            y: H / 16,
            z: 1,
        },
        uav_barrier_cmd(BUF_HIST),
        // 3. Exposure adaptation pass.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_ADAPT,
            bindings: vec![
                buf_slot(ad_b_hist, SHADER_STAGE_COMPUTE_BIT, BUF_HIST, hist_size),
                buf_slot(ad_b_exp, SHADER_STAGE_COMPUTE_BIT, BUF_EXPOSURE, exp_size),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            BUF_EXPOSURE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        // 4. Bloom bright-pass into mip 0.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_BRIGHT,
            bindings: vec![
                tex2d_srv_slot(
                    br_b_hdr,
                    SHADER_STAGE_COMPUTE_BIT,
                    TEX_HDR,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                    0,
                    1,
                ),
                tex2d_uav_slot(br_b_out, TEX_BLOOM_DOWN, 0),
            ],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        uav_barrier_cmd(TEX_BLOOM_DOWN),
    ];

    // 5. Bloom downsample chain: mip 1..=4 (32 -> 16 -> 8 -> 4).
    for mip in 1..MIP_COUNT {
        let dst_w = W >> mip;
        let dst_h = H >> mip;
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_DOWN,
            bindings: vec![
                inline_u32s_slot(dn_b_cb, SHADER_STAGE_COMPUTE_BIT, &[dst_w, dst_h, 0, 0]),
                tex2d_srv_slot(
                    dn_b_src,
                    SHADER_STAGE_COMPUTE_BIT,
                    TEX_BLOOM_DOWN,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                    mip - 1,
                    1,
                ),
                tex2d_uav_slot(dn_b_dst, TEX_BLOOM_DOWN, mip),
            ],
            x: dst_w.div_ceil(8),
            y: dst_h.div_ceil(8),
            z: 1,
        });
        cmds.push(uav_barrier_cmd(TEX_BLOOM_DOWN));
    }

    // Seed TEX_BLOOM_UP mip 4 from TEX_BLOOM_DOWN mip 4.
    cmds.extend([
        barrier_cmd(
            TEX_BLOOM_DOWN,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_BLOOM_UP,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyTextureToTexture {
            dst_id: TEX_BLOOM_UP,
            src_id: TEX_BLOOM_DOWN,
            dst_mip: MIP_COUNT - 1,
            dst_array_slice: 0,
            src_mip: MIP_COUNT - 1,
            src_array_slice: 0,
        },
        barrier_cmd(
            TEX_BLOOM_DOWN,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_BLOOM_UP,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
    ]);

    // 6. 4-step progressive 3x3 tent-filter upsample additive chain: 4 -> 8 -> 16 -> 32 -> 64.
    for mip in (0..(MIP_COUNT - 1)).rev() {
        let dst_w = W >> mip;
        let dst_h = H >> mip;
        let src_w = W >> (mip + 1);
        let src_h = H >> (mip + 1);
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_UP,
            bindings: vec![
                inline_u32s_slot(
                    up_b_cb,
                    SHADER_STAGE_COMPUTE_BIT,
                    &[dst_w, dst_h, src_w, src_h],
                ),
                tex2d_srv_slot(
                    up_b_src_up,
                    SHADER_STAGE_COMPUTE_BIT,
                    TEX_BLOOM_UP,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                    mip + 1,
                    1,
                ),
                tex2d_srv_slot(
                    up_b_src_dn,
                    SHADER_STAGE_COMPUTE_BIT,
                    TEX_BLOOM_DOWN,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                    mip,
                    1,
                ),
                sampler_slot(
                    up_b_samp,
                    SHADER_STAGE_COMPUTE_BIT,
                    D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                    0.0,
                ),
                tex2d_uav_slot(up_b_dst, TEX_BLOOM_UP, mip),
            ],
            x: dst_w.div_ceil(8),
            y: dst_h.div_ceil(8),
            z: 1,
        });
        cmds.push(uav_barrier_cmd(TEX_BLOOM_UP));
    }

    // 7. ACES filmic tonemap + sRGB encode.
    cmds.extend([
        barrier_cmd(
            TEX_BLOOM_UP,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_TONEMAP,
            bindings: vec![
                tex2d_srv_slot(
                    tm_b_hdr,
                    SHADER_STAGE_COMPUTE_BIT,
                    TEX_HDR,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                    0,
                    1,
                ),
                tex2d_srv_slot(
                    tm_b_bloom,
                    SHADER_STAGE_COMPUTE_BIT,
                    TEX_BLOOM_UP,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                    0,
                    1,
                ),
                buf_slot(tm_b_exp, SHADER_STAGE_COMPUTE_BIT, BUF_EXPOSURE, exp_size),
                tex2d_uav_slot(tm_b_out, TEX_FINAL_RGBA, 0),
            ],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        barrier_cmd(
            BUF_HIST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            BUF_EXPOSURE,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_BLOOM_UP,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_FINAL_RGBA,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_HIST,
            dst_offset: 0,
            src_id: BUF_HIST,
            src_offset: 0,
            num_bytes: hist_size,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_EXPOSURE,
            dst_offset: 0,
            src_id: BUF_EXPOSURE,
            src_offset: 0,
            num_bytes: exp_size,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_BLOOM_MIP0,
            dst_offset: 0,
            row_pitch: bloom_pitch,
            width: W,
            height: H,
            src_tex_id: TEX_BLOOM_UP,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_FINAL_RGBA,
            dst_offset: 0,
            row_pitch: final_pitch,
            width: W,
            height: H,
            src_tex_id: TEX_FINAL_RGBA,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let batch = exec
        .execute_batch(
            &specs,
            &[],
            &[
                (RB_HIST, hist_size as usize),
                (RB_EXPOSURE, exp_size as usize),
                (RB_BLOOM_MIP0, bloom_rb_bytes as usize),
                (RB_FINAL_RGBA, final_rb_bytes as usize),
            ],
            &[],
            &compute_psos,
            &cmds,
            None,
        )
        .expect("hdr bloom + histogram + ACES execute_batch");

    let rb_hist = find_rb(&batch.readback_buffers, RB_HIST);
    let rb_exp = find_rb(&batch.readback_buffers, RB_EXPOSURE);
    let rb_bloom = find_rb(&batch.readback_buffers, RB_BLOOM_MIP0);
    let rb_final = find_rb(&batch.readback_buffers, RB_FINAL_RGBA);

    // CPU reference: HDR scene, 256-bin histogram, adapted exposure, bloom pyramid, ACES + sRGB.
    let mut cpu_hdr = vec![[0.0f32; 3]; NUM_PIXELS as usize];
    let mut cpu_hist = [0u32; 256];
    for y in 0..H {
        for x in 0..W {
            let rgb = cpu_hdr_scene_pixel(x, y);
            cpu_hdr[(y * W + x) as usize] = rgb;
            let lum = rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722;
            let bin = if lum < 0.001 {
                0usize
            } else {
                let norm = ((lum.log2() + 8.0) / 12.0).clamp(0.0, 1.0);
                ((norm * 254.0 + 1.0) as u32).clamp(1, 255) as usize
            };
            cpu_hist[bin] += 1;
        }
    }

    let mut gpu_hist_sum = 0u32;
    for (bin, &exp_cnt) in cpu_hist.iter().enumerate() {
        let got = read_u32(rb_hist, bin * 4);
        gpu_hist_sum += got;
        assert_eq!(
            got, exp_cnt,
            "histogram bin {bin} mismatch: gpu={got} cpu={exp_cnt}"
        );
    }
    assert_eq!(gpu_hist_sum, NUM_PIXELS, "histogram total count != 4096");
    assert_eq!(
        cpu_hist[0], 64,
        "dark shadow corner must map 64 pixels to bin 0"
    );

    let mut cpu_weighted = 0u32;
    let mut cpu_nonzero = 0u32;
    for (bin, &cnt) in cpu_hist.iter().enumerate().skip(1) {
        cpu_weighted += cnt * (bin as u32);
        cpu_nonzero += cnt;
    }
    let cpu_avg_bin = cpu_weighted as f32 / (cpu_nonzero.max(1) as f32);
    let cpu_avg_lum = (-8.0 + ((cpu_avg_bin - 1.0) / 254.0) * 12.0).exp2();
    let cpu_target_exp = (0.18 / cpu_avg_lum.max(0.05)).clamp(0.15, 4.0);
    let cpu_adapted_exp = 1.0 + (cpu_target_exp - 1.0) * 0.5;

    let gpu_avg_lum = read_f32(rb_exp, 0);
    let gpu_target_exp = read_f32(rb_exp, 4);
    let gpu_adapted_exp = read_f32(rb_exp, 8);
    let gpu_nonzero = read_f32(rb_exp, 12);
    assert!(
        (gpu_avg_lum - cpu_avg_lum).abs() < 1e-4,
        "avg_lum mismatch: gpu={gpu_avg_lum} cpu={cpu_avg_lum}"
    );
    assert!(
        (gpu_target_exp - cpu_target_exp).abs() < 1e-4,
        "target_exp mismatch: gpu={gpu_target_exp} cpu={cpu_target_exp}"
    );
    assert!(
        (gpu_adapted_exp - cpu_adapted_exp).abs() < 1e-4,
        "adapted_exp mismatch: gpu={gpu_adapted_exp} cpu={cpu_adapted_exp}"
    );
    assert_eq!(gpu_nonzero as u32, cpu_nonzero);

    // CPU bloom downsample pyramid (f16 quantized per mip).
    let mut down_mips: Vec<Vec<[f32; 3]>> = Vec::with_capacity(MIP_COUNT as usize);
    let mip0: Vec<[f32; 3]> = cpu_hdr
        .iter()
        .map(|rgb| {
            [
                quantize_f16((rgb[0] - 1.0).max(0.0)),
                quantize_f16((rgb[1] - 1.0).max(0.0)),
                quantize_f16((rgb[2] - 1.0).max(0.0)),
            ]
        })
        .collect();
    down_mips.push(mip0);
    for mip in 1..MIP_COUNT {
        let sw = W >> (mip - 1);
        let dw = W >> mip;
        let dh = H >> mip;
        let prev = &down_mips[(mip - 1) as usize];
        let mut cur = vec![[0.0f32; 3]; (dw * dh) as usize];
        for y in 0..dh {
            for x in 0..dw {
                let c00 = prev[((2 * y) * sw + (2 * x)) as usize];
                let c10 = prev[((2 * y) * sw + (2 * x + 1)) as usize];
                let c01 = prev[((2 * y + 1) * sw + (2 * x)) as usize];
                let c11 = prev[((2 * y + 1) * sw + (2 * x + 1)) as usize];
                cur[(y * dw + x) as usize] = [
                    quantize_f16(0.25 * (c00[0] + c10[0] + c01[0] + c11[0])),
                    quantize_f16(0.25 * (c00[1] + c10[1] + c01[1] + c11[1])),
                    quantize_f16(0.25 * (c00[2] + c10[2] + c01[2] + c11[2])),
                ];
            }
        }
        down_mips.push(cur);
    }

    // CPU 4-step tent-filter upsample chain.
    let mut up_mips: Vec<Vec<[f32; 3]>> = vec![Vec::new(); MIP_COUNT as usize];
    up_mips[(MIP_COUNT - 1) as usize] = down_mips[(MIP_COUNT - 1) as usize].clone();
    let tent_offsets: [(f32, f32, f32); 9] = [
        (-1.0, -1.0, 1.0 / 16.0),
        (0.0, -1.0, 2.0 / 16.0),
        (1.0, -1.0, 1.0 / 16.0),
        (-1.0, 0.0, 2.0 / 16.0),
        (0.0, 0.0, 4.0 / 16.0),
        (1.0, 0.0, 2.0 / 16.0),
        (-1.0, 1.0, 1.0 / 16.0),
        (0.0, 1.0, 2.0 / 16.0),
        (1.0, 1.0, 1.0 / 16.0),
    ];
    for mip in (0..(MIP_COUNT - 1)).rev() {
        let dw = W >> mip;
        let dh = H >> mip;
        let sw = W >> (mip + 1);
        let sh = H >> (mip + 1);
        let src_up = &up_mips[(mip + 1) as usize];
        let src_dn = &down_mips[mip as usize];
        let mut cur = vec![[0.0f32; 3]; (dw * dh) as usize];
        for y in 0..dh {
            for x in 0..dw {
                let u = (x as f32 + 0.5) / dw as f32;
                let v = (y as f32 + 0.5) / dh as f32;
                let mut tent = [0.0f32; 3];
                for &(ox, oy, wgt) in &tent_offsets {
                    let s = cpu_linear_sample_clamp(
                        src_up,
                        sw,
                        sh,
                        u + ox / sw as f32,
                        v + oy / sh as f32,
                    );
                    for ch in 0..3 {
                        tent[ch] += s[ch] * wgt;
                    }
                }
                let base = src_dn[(y * dw + x) as usize];
                cur[(y * dw + x) as usize] = [
                    quantize_f16(base[0] + tent[0]),
                    quantize_f16(base[1] + tent[1]),
                    quantize_f16(base[2] + tent[2]),
                ];
            }
        }
        up_mips[mip as usize] = cur;
    }

    // Verify bloom halo energy around emissive hotspots vs dark shadow corner.
    let mut halo_energy_sum = 0.0f32;
    let mut halo_count = 0u32;
    let mut shadow_energy_sum = 0.0f32;
    let mut shadow_count = 0u32;
    for y in 0..H {
        for x in 0..W {
            let b = read_rgba16f(rb_bloom, bloom_pitch, x, y);
            let e = (b[0] + b[1] + b[2]) / 3.0;
            let d1 = ((x as f32 - 44.0).powi(2) + (y as f32 - 20.0).powi(2)).sqrt();
            if (6.0..=11.0).contains(&d1) {
                halo_energy_sum += e;
                halo_count += 1;
            }
            if x < 10 && y < 10 {
                shadow_energy_sum += e;
                shadow_count += 1;
            }
        }
    }
    let avg_halo_energy = halo_energy_sum / halo_count.max(1) as f32;
    let avg_shadow_energy = shadow_energy_sum / shadow_count.max(1) as f32;
    assert!(
        avg_halo_energy > 0.25,
        "expected strong bloom halo energy around emissive core, got {avg_halo_energy}"
    );
    assert!(
        avg_halo_energy > avg_shadow_energy * 8.0,
        "bloom halo ({avg_halo_energy}) should strongly exceed dark shadow corner ({avg_shadow_energy})"
    );

    // Verify all 4096/4096 ACES + sRGB final pixels.
    let mut exact_pixels = 0u32;
    let mut max_lsb_err = 0u8;
    for y in 0..H {
        for x in 0..W {
            let idx = (y * W + x) as usize;
            let scene = cpu_hdr[idx];
            let bloom = up_mips[0][idx];
            let mut exp = [0u8; 4];
            for ch in 0..3 {
                let c = (scene[ch] + 0.35 * bloom[ch]) * cpu_adapted_exp;
                let tm = ((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14)).clamp(0.0, 1.0);
                exp[ch] = unorm8(cpu_srgb_encode(tm));
            }
            exp[3] = 255;
            let got = read_rgba8(rb_final, final_pitch, x, y);
            let mut px_err = 0u8;
            for ch in 0..4 {
                px_err = px_err.max(got[ch].abs_diff(exp[ch]));
            }
            if px_err == 0 {
                exact_pixels += 1;
            }
            max_lsb_err = max_lsb_err.max(px_err);
            assert!(
                px_err <= 2,
                "tonemap pixel ({x},{y}) mismatch: got={got:?} exp={exp:?}"
            );
        }
    }

    eprintln!(
        "[entry795 PASS] hdr_bloom_hist_aces on `{}`: hist=256/256 sum={gpu_hist_sum} avg_lum={gpu_avg_lum:.4} adapted_exp={gpu_adapted_exp:.4} halo_energy={avg_halo_energy:.4} shadow_energy={avg_shadow_energy:.4} pixels={NUM_PIXELS}/{NUM_PIXELS} exact={exact_pixels} max_lsb_err={max_lsb_err}",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &all_ids, "hdr_bloom_hist_aces");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Compute Terrain/Normal/Splat + Multi-Viewport Dynamic CBV + Instanced Props
// ============================================================================

#[derive(Clone, Copy)]
struct QuadCameraCb {
    uv_xform: [f32; 4],       // (scale_u, scale_v, offset_u, offset_v)
    tint: [f32; 4],           // (r, g, b, strength)
    light_and_quad: [f32; 4], // (lx, ly, lz, quad_id)
}

fn cpu_terrain_height(x: u32, y: u32) -> f32 {
    let u = (x as f32 + 0.5) / 64.0;
    let v = (y as f32 + 0.5) / 64.0;
    let tau = std::f32::consts::TAU;
    let du = u - 0.5;
    let dv = v - 0.5;
    (0.45
        + 0.25 * (u * tau * 2.0).sin() * (v * tau * 1.5).cos()
        + 0.30 * (-(du * du + dv * dv) / 0.08).exp())
    .clamp(0.0, 1.0)
}

fn cpu_biome_color(biome: f32) -> [f32; 3] {
    if biome < 0.30 {
        [0.14, 0.36, 0.72]
    } else if biome < 0.60 {
        [0.24, 0.58, 0.26]
    } else if biome < 0.85 {
        [0.52, 0.48, 0.44]
    } else {
        [0.92, 0.94, 0.98]
    }
}

#[test]
fn entry795_compute_terrain_splat_and_multi_viewport_instanced_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("terrain_multi_viewport") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const NUM_PIXELS: u32 = W * H;

    let height_cs_hlsl = r#"
RWTexture2D<float> g_height : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= 64u || dtid.y >= 64u) {
        return;
    }
    float u = (float(dtid.x) + 0.5) / 64.0;
    float v = (float(dtid.y) + 0.5) / 64.0;
    float tau = 6.2831853;
    float du = u - 0.5;
    float dv = v - 0.5;
    float h = saturate(
        0.45
        + 0.25 * sin(u * tau * 2.0) * cos(v * tau * 1.5)
        + 0.30 * exp(-(du * du + dv * dv) / 0.08)
    );
    g_height[dtid.xy] = h;
}
"#;

    let normal_splat_cs_hlsl = r#"
Texture2D<float> g_height : register(t0);
RWTexture2D<float4> g_normal_splat : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= 64u || dtid.y >= 64u) {
        return;
    }
    int x = int(dtid.x);
    int y = int(dtid.y);
    int xl = max(x - 1, 0);
    int xr = min(x + 1, 63);
    int yu = max(y - 1, 0);
    int yd = min(y + 1, 63);

    float h = g_height.Load(int3(x, y, 0));
    float hl = g_height.Load(int3(xl, y, 0));
    float hr = g_height.Load(int3(xr, y, 0));
    float hu = g_height.Load(int3(x, yu, 0));
    float hd = g_height.Load(int3(x, yd, 0));

    float3 n = normalize(float3((hl - hr) * 4.0, (hu - hd) * 4.0, 1.0));
    float biome = (h < 0.30) ? 0.15 : ((h < 0.55) ? 0.45 : ((h < 0.78) ? 0.75 : 0.95));
    g_normal_splat[dtid.xy] = float4(n * 0.5 + 0.5, biome);
}
"#;

    // Oversized quad [-1.5, 1.5] deliberately spills outside viewport to verify scissor isolation.
    let terrain_vs_hlsl = r#"
struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

VsOut VSMain(uint vid : SV_VertexID) {
    float2 corners[6] = {
        float2(-1.5,  1.5),
        float2( 1.5,  1.5),
        float2( 1.5, -1.5),
        float2(-1.5,  1.5),
        float2( 1.5, -1.5),
        float2(-1.5, -1.5)
    };
    float2 p = corners[vid];
    VsOut o;
    o.pos = float4(p, 0.0, 1.0);
    o.uv = float2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return o;
}
"#;

    let terrain_ps_hlsl = r#"
cbuffer QuadCam : register(b0) {
    float4 g_uv_xform;
    float4 g_tint;
    float4 g_light_quad;
};
Texture2D<float> g_height : register(t0);
Texture2D<float4> g_normal_splat : register(t1);
SamplerState g_pt_clamp : register(s0);

float3 biome_albedo(float b) {
    if (b < 0.30) return float3(0.14, 0.36, 0.72);
    if (b < 0.60) return float3(0.24, 0.58, 0.26);
    if (b < 0.85) return float3(0.52, 0.48, 0.44);
    return float3(0.92, 0.94, 0.98);
}

float4 PSMain(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target0 {
    float2 tuv = saturate(uv * g_uv_xform.xy + g_uv_xform.zw + float2(0.25 / 64.0, 0.25 / 64.0));
    float h = g_height.SampleLevel(g_pt_clamp, tuv, 0.0);
    float4 ns = g_normal_splat.SampleLevel(g_pt_clamp, tuv, 0.0);
    float3 n = normalize(ns.xyz * 2.0 - 1.0);
    float3 ldir = normalize(g_light_quad.xyz);
    float ndotl = saturate(dot(n, ldir));
    float3 base = biome_albedo(ns.w) * (0.35 + 0.65 * ndotl) * (0.80 + 0.20 * h);
    float3 col = saturate(base * g_tint.rgb);
    return float4(col, 1.0);
}
"#;

    // 4 instanced prop markers per quadrant via SV_InstanceID; instance 3 straddles the 32x32
    // right/bottom boundary [29..35, 29..35] to prove zero scissor bleed across quadrant seams.
    let prop_vs_hlsl = r#"
struct VsOut {
    float4 pos  : SV_Position;
    float2 uv   : TEXCOORD0;
    float  inst : TEXCOORD1;
};

VsOut VSMain(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    float4 rects[4] = {
        float4( 4.0,  4.0,  8.0,  8.0),
        float4(20.0,  6.0, 24.0, 10.0),
        float4( 8.0, 20.0, 12.0, 24.0),
        float4(29.0, 29.0, 35.0, 35.0)
    };
    float4 r = rects[iid];
    float2 corners[6] = {
        float2(r.x, r.y),
        float2(r.z, r.y),
        float2(r.z, r.w),
        float2(r.x, r.y),
        float2(r.z, r.w),
        float2(r.x, r.w)
    };
    float2 qpx = corners[vid];
    float2 ndc = float2((qpx.x / 32.0) * 2.0 - 1.0, 1.0 - (qpx.y / 32.0) * 2.0);
    VsOut o;
    o.pos = float4(ndc, 0.0, 1.0);
    o.uv = qpx / 32.0;
    o.inst = float(iid);
    return o;
}
"#;

    let prop_ps_hlsl = r#"
cbuffer QuadCam : register(b0) {
    float4 g_uv_xform;
    float4 g_tint;
    float4 g_light_quad;
};
Texture2D<float> g_height : register(t0);
Texture2D<float4> g_normal_splat : register(t1);
SamplerState g_pt_clamp : register(s0);

float4 PSMain(float4 pos : SV_Position, float2 uv : TEXCOORD0, float inst : TEXCOORD1) : SV_Target0 {
    float2 tuv = saturate(uv * g_uv_xform.xy + g_uv_xform.zw + float2(0.25 / 64.0, 0.25 / 64.0));
    float h = g_height.SampleLevel(g_pt_clamp, tuv, 0.0);
    float4 ns = g_normal_splat.SampleLevel(g_pt_clamp, tuv, 0.0);
    float id_f = inst / 3.0;
    float3 marker = float3(
        saturate(0.35 + 0.55 * id_f),
        saturate(0.25 + 0.60 * h),
        saturate(0.85 - 0.55 * ns.w)
    );
    return float4(saturate(marker * g_tint.rgb), 1.0);
}
"#;

    let (height_cs, height_b) = compile_hlsl_stage(
        "entry795_terrain_height_cs",
        height_cs_hlsl,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (ns_cs, ns_b) = compile_hlsl_stage(
        "entry795_terrain_ns_cs",
        normal_splat_cs_hlsl,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (terrain_vs, terrain_vs_b) = compile_hlsl_stage(
        "entry795_terrain_vs",
        terrain_vs_hlsl,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (terrain_ps, terrain_ps_b) = compile_hlsl_stage(
        "entry795_terrain_ps",
        terrain_ps_hlsl,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (prop_vs, prop_vs_b) = compile_hlsl_stage(
        "entry795_prop_vs",
        prop_vs_hlsl,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (prop_ps, prop_ps_b) = compile_hlsl_stage(
        "entry795_prop_ps",
        prop_ps_hlsl,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let quad_cbs = [
        QuadCameraCb {
            uv_xform: [1.0, 1.0, 0.0, 0.0],
            tint: [1.0, 0.96, 0.90, 1.0],
            light_and_quad: [0.45, 0.35, 0.82, 0.0],
        },
        QuadCameraCb {
            uv_xform: [-1.0, 1.0, 1.0, 0.0],
            tint: [0.78, 0.88, 1.0, 1.0],
            light_and_quad: [-0.50, 0.25, 0.83, 1.0],
        },
        QuadCameraCb {
            uv_xform: [0.5, 0.5, 0.25, 0.25],
            tint: [0.76, 1.0, 0.82, 1.0],
            light_and_quad: [0.20, -0.55, 0.81, 2.0],
        },
        QuadCameraCb {
            uv_xform: [1.0, -1.0, 0.0, 1.0],
            tint: [1.0, 0.82, 0.68, 1.0],
            light_and_quad: [-0.30, -0.40, 0.86, 3.0],
        },
    ];

    // Pack 4 x 256-byte-aligned CBV slots into a single ring buffer.
    let mut cbv_ring_bytes = vec![0u8; 4 * 256];
    for (q, cb) in quad_cbs.iter().enumerate() {
        let base = q * 256;
        let words = [
            cb.uv_xform[0],
            cb.uv_xform[1],
            cb.uv_xform[2],
            cb.uv_xform[3],
            cb.tint[0],
            cb.tint[1],
            cb.tint[2],
            cb.tint[3],
            cb.light_and_quad[0],
            cb.light_and_quad[1],
            cb.light_and_quad[2],
            cb.light_and_quad[3],
        ];
        for (i, w) in words.iter().enumerate() {
            cbv_ring_bytes[base + i * 4..base + (i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
    }

    const TEX_HEIGHT: u64 = 301;
    const TEX_NS: u64 = 302;
    const BUF_CBV_RING: u64 = 303;
    const TEX_OUT: u64 = 304;
    const RB_OUT: u64 = 305;

    const PSO_HEIGHT: u64 = 3001;
    const PSO_NS: u64 = 3002;
    const PSO_TERRAIN: u64 = 3003;
    const PSO_PROP: u64 = 3004;

    let out_pitch = aligned_pitch(W * 4);
    let out_rb_bytes = (out_pitch * H) as u64;

    let specs = vec![
        make_tex2d_spec(TEX_HEIGHT, W, H, 1, DXGI_FORMAT_R32_FLOAT, false, false),
        make_tex2d_spec(TEX_NS, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, false),
        make_buffer_spec(BUF_CBV_RING, cbv_ring_bytes.len() as u64, true, false),
        make_tex2d_spec(TEX_OUT, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RB_OUT, out_rb_bytes, false, true),
    ];
    let all_ids: Vec<u64> = specs.iter().map(|s| s.id).collect();

    let compute_psos = vec![
        D3d12ExecComputePsoSpec {
            id: PSO_HEIGHT,
            cs_spirv: height_cs,
            bindings: height_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_NS,
            cs_spirv: ns_cs,
            bindings: ns_b.clone(),
        },
    ];
    let gfx_psos = vec![
        make_gfx_pso(
            PSO_TERRAIN,
            terrain_vs,
            Some(terrain_ps),
            merge_bindings(&[&terrain_vs_b, &terrain_ps_b]),
            Vec::new(),
            Vec::new(),
            [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
            1,
            0,
            false,
            false,
            D3D12_COMPARISON_FUNC_ALWAYS,
        ),
        make_gfx_pso(
            PSO_PROP,
            prop_vs,
            Some(prop_ps),
            merge_bindings(&[&prop_vs_b, &prop_ps_b]),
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

    let h_b_out = find_binding(&height_b, &[10], 0);
    let ns_b_h = find_binding(&ns_b, &[1], 0);
    let ns_b_out = find_binding(&ns_b, &[10], 0);

    let tp_b_cb = find_binding(&terrain_ps_b, &[0], 0);
    let tp_b_h = find_binding(&terrain_ps_b, &[1], 0);
    let tp_b_ns = find_binding(&terrain_ps_b, &[1], 1);
    let tp_b_samp = find_binding(&terrain_ps_b, &[3], 0);

    let pp_b_cb = find_binding(&prop_ps_b, &[0], 0);
    let pp_b_h = find_binding(&prop_ps_b, &[1], 0);
    let pp_b_ns = find_binding(&prop_ps_b, &[1], 1);
    let pp_b_samp = find_binding(&prop_ps_b, &[3], 0);

    let mut cmds = vec![
        // 1. Compute heightmap (R32_FLOAT).
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_HEIGHT,
            bindings: vec![tex2d_uav_slot(h_b_out, TEX_HEIGHT, 0)],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        barrier_cmd(
            TEX_HEIGHT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        // 2. Compute finite-difference normals + biome splat (RGBA8_UNORM).
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_NS,
            bindings: vec![
                tex2d_srv_slot(
                    ns_b_h,
                    SHADER_STAGE_COMPUTE_BIT,
                    TEX_HEIGHT,
                    DXGI_FORMAT_R32_FLOAT,
                    0,
                    1,
                ),
                tex2d_uav_slot(ns_b_out, TEX_NS, 0),
            ],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        // Explicit UAV -> SRV barriers for graphics pixel shader sampling.
        barrier_cmd(
            TEX_HEIGHT,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_NS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        // 3. Single Graphics render pass drawing all 4 32x32 quadrants.
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_OUT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_OUT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
    ];

    for q in 0..4u32 {
        let qx = (q % 2) * 32;
        let qy = (q / 2) * 32;
        let cb_off = u64::from(q) * 256;
        cmds.extend([
            D3d12ExecCommand::SetViewports(vec![[qx as f32, qy as f32, 32.0, 32.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[
                qx as i32,
                qy as i32,
                (qx + 32) as i32,
                (qy + 32) as i32,
            ]]),
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_TERRAIN,
                bindings: vec![
                    ubo_slot(tp_b_cb, SHADER_STAGE_PIXEL_BIT, BUF_CBV_RING, cb_off, 256),
                    tex2d_srv_slot(
                        tp_b_h,
                        SHADER_STAGE_PIXEL_BIT,
                        TEX_HEIGHT,
                        DXGI_FORMAT_R32_FLOAT,
                        0,
                        1,
                    ),
                    tex2d_srv_slot(
                        tp_b_ns,
                        SHADER_STAGE_PIXEL_BIT,
                        TEX_NS,
                        DXGI_FORMAT_R8G8B8A8_UNORM,
                        0,
                        1,
                    ),
                    sampler_slot(
                        tp_b_samp,
                        SHADER_STAGE_PIXEL_BIT,
                        D3D12_FILTER_MIN_MAG_MIP_POINT,
                        0.0,
                    ),
                ],
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_PROP,
                bindings: vec![
                    ubo_slot(pp_b_cb, SHADER_STAGE_PIXEL_BIT, BUF_CBV_RING, cb_off, 256),
                    tex2d_srv_slot(
                        pp_b_h,
                        SHADER_STAGE_PIXEL_BIT,
                        TEX_HEIGHT,
                        DXGI_FORMAT_R32_FLOAT,
                        0,
                        1,
                    ),
                    tex2d_srv_slot(
                        pp_b_ns,
                        SHADER_STAGE_PIXEL_BIT,
                        TEX_NS,
                        DXGI_FORMAT_R8G8B8A8_UNORM,
                        0,
                        1,
                    ),
                    sampler_slot(
                        pp_b_samp,
                        SHADER_STAGE_PIXEL_BIT,
                        D3D12_FILTER_MIN_MAG_MIP_POINT,
                        0.0,
                    ),
                ],
                vertex_count: 6,
                instance_count: 4,
                first_vertex: 0,
                first_instance: 0,
            },
        ]);
    }

    cmds.extend([
        barrier_cmd(
            TEX_OUT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_OUT,
            dst_offset: 0,
            row_pitch: out_pitch,
            width: W,
            height: H,
            src_tex_id: TEX_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let batch = exec
        .execute_batch(
            &specs,
            &[(BUF_CBV_RING, cbv_ring_bytes.as_slice())],
            &[(RB_OUT, out_rb_bytes as usize)],
            &gfx_psos,
            &compute_psos,
            &cmds,
            None,
        )
        .expect("compute terrain + multi-viewport instanced execute_batch");

    let rb_out = find_rb(&batch.readback_buffers, RB_OUT);

    // CPU reference heightmap and RGBA8-quantized normal+splat texture.
    let mut cpu_h = vec![0.0f32; NUM_PIXELS as usize];
    for y in 0..H {
        for x in 0..W {
            cpu_h[(y * W + x) as usize] = cpu_terrain_height(x, y);
        }
    }
    let mut cpu_ns = vec![[0.0f32; 4]; NUM_PIXELS as usize];
    for y in 0..H {
        for x in 0..W {
            let h = cpu_h[(y * W + x) as usize];
            let hl = cpu_h[(y * W + x.saturating_sub(1)) as usize];
            let hr = cpu_h[(y * W + (x + 1).min(W - 1)) as usize];
            let hu = cpu_h[(y.saturating_sub(1) * W + x) as usize];
            let hd = cpu_h[((y + 1).min(H - 1) * W + x) as usize];
            let nx = (hl - hr) * 4.0;
            let ny = (hu - hd) * 4.0;
            let nz = 1.0f32;
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            let biome = if h < 0.30 {
                0.15
            } else if h < 0.55 {
                0.45
            } else if h < 0.78 {
                0.75
            } else {
                0.95
            };
            // Match RGBA8_UNORM storage quantization.
            cpu_ns[(y * W + x) as usize] = [
                unorm8(nx / len * 0.5 + 0.5) as f32 / 255.0,
                unorm8(ny / len * 0.5 + 0.5) as f32 / 255.0,
                unorm8(nz / len * 0.5 + 0.5) as f32 / 255.0,
                unorm8(biome) as f32 / 255.0,
            ];
        }
    }

    let prop_rects: [(u32, u32, u32, u32); 4] = [
        (4, 4, 8, 8),
        (20, 6, 24, 10),
        (8, 20, 12, 24),
        (29, 29, 32, 32), // Clipped from [29..35, 29..35] by quadrant scissor.
    ];

    let mut exact_pixels = 0u32;
    let mut max_lsb_err = 0u8;
    let mut seam_checks = 0u32;
    for y in 0..H {
        for x in 0..W {
            let q = ((y / 32) * 2 + (x / 32)) as usize;
            let lx = x % 32;
            let ly = y % 32;
            let cb = quad_cbs[q];

            let uv_x = (lx as f32 + 0.5) / 32.0;
            let uv_y = (ly as f32 + 0.5) / 32.0;
            let tuv_x = (uv_x * cb.uv_xform[0] + cb.uv_xform[2] + 0.25 / 64.0).clamp(0.0, 1.0);
            let tuv_y = (uv_y * cb.uv_xform[1] + cb.uv_xform[3] + 0.25 / 64.0).clamp(0.0, 1.0);
            let tx = ((tuv_x * W as f32).floor() as u32).min(W - 1);
            let ty = ((tuv_y * H as f32).floor() as u32).min(H - 1);
            let h = cpu_h[(ty * W + tx) as usize];
            let ns = cpu_ns[(ty * W + tx) as usize];

            let mut prop_inst: Option<usize> = None;
            for (iid, &(x0, y0, x1, y1)) in prop_rects.iter().enumerate() {
                if lx >= x0 && lx < x1 && ly >= y0 && ly < y1 {
                    prop_inst = Some(iid);
                }
            }

            let rgb = if let Some(iid) = prop_inst {
                let id_f = iid as f32 / 3.0;
                let m = [
                    (0.35 + 0.55 * id_f).clamp(0.0, 1.0),
                    (0.25 + 0.60 * h).clamp(0.0, 1.0),
                    (0.85 - 0.55 * ns[3]).clamp(0.0, 1.0),
                ];
                [
                    (m[0] * cb.tint[0]).clamp(0.0, 1.0),
                    (m[1] * cb.tint[1]).clamp(0.0, 1.0),
                    (m[2] * cb.tint[2]).clamp(0.0, 1.0),
                ]
            } else {
                let nx = ns[0] * 2.0 - 1.0;
                let ny = ns[1] * 2.0 - 1.0;
                let nz = ns[2] * 2.0 - 1.0;
                let nlen = (nx * nx + ny * ny + nz * nz).sqrt();
                let lx_d = cb.light_and_quad[0];
                let ly_d = cb.light_and_quad[1];
                let lz_d = cb.light_and_quad[2];
                let llen = (lx_d * lx_d + ly_d * ly_d + lz_d * lz_d).sqrt();
                let ndotl = ((nx * lx_d + ny * ly_d + nz * lz_d) / (nlen * llen)).clamp(0.0, 1.0);
                let alb = cpu_biome_color(ns[3]);
                let shade = (0.35 + 0.65 * ndotl) * (0.80 + 0.20 * h);
                [
                    (alb[0] * shade * cb.tint[0]).clamp(0.0, 1.0),
                    (alb[1] * shade * cb.tint[1]).clamp(0.0, 1.0),
                    (alb[2] * shade * cb.tint[2]).clamp(0.0, 1.0),
                ]
            };

            let exp = [unorm8(rgb[0]), unorm8(rgb[1]), unorm8(rgb[2]), 255];
            let got = read_rgba8(rb_out, out_pitch, x, y);
            let mut px_err = 0u8;
            for ch in 0..4 {
                px_err = px_err.max(got[ch].abs_diff(exp[ch]));
            }
            if px_err == 0 {
                exact_pixels += 1;
            }
            max_lsb_err = max_lsb_err.max(px_err);
            if x == 31 || x == 32 || y == 31 || y == 32 {
                seam_checks += 1;
            }
            assert!(
                px_err <= 2,
                "terrain quad={q} pixel ({x},{y}) local=({lx},{ly}) prop={prop_inst:?} mismatch: got={got:?} exp={exp:?}"
            );
        }
    }

    eprintln!(
        "[entry795 PASS] terrain_multi_viewport on `{}`: quadrants=4/4 seam_pixels={seam_checks} pixels={NUM_PIXELS}/{NUM_PIXELS} exact={exact_pixels} max_lsb_err={max_lsb_err}",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &all_ids, "terrain_multi_viewport");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
