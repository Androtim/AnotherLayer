//! Entry #812: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//!
//! 1. **SSGI Raymarch + 2-Step Atrous Wavelet Denoiser (`entry812_ssgi_raymarch_and_atrous_wavelet_denoise_dual_adapter`):**
//!    - Synthesizes a `64x64` Cornell-box G-buffer (`RGBA16F` direct lighting with a bright red
//!      left wall and bright green right wall, `R32_FLOAT` depth with a foreground occluder cliff,
//!      and `RGBA8_UNORM` world normal + diffuse albedo).
//!    - Compute Pass 1 (`cs_5_0`) marches 8 screen-space GI rays across the G-buffer into an
//!      `RGBA16F` raw indirect lighting buffer.
//!    - Compute Pass 2 (`cs_5_0`) executes 2 edge-stopping Atrous Wavelet spatial filter passes
//!      (`step=1`, `step=2`, normal + depth edge stopping, explicit UAV barriers between ping-pong
//!      `RGBA16F` textures) and composites direct + denoised GI into `64x64` `RGBA8_UNORM`.
//!    - Verifies left-floor red GI bleed > green, right-floor green GI bleed > red, sharp edge
//!      preservation across depth discontinuities, and `4096/4096` pixels against the CPU
//!      reference on both RTX 4060 Ti and Lavapipe.
//!
//! 2. **2D Eulerian Fluid 16-Iteration Jacobi Pressure Projection + Dye Advection (`entry812_eulerian_fluid_16iter_jacobi_projection_and_dye_dual_adapter`):**
//!    - Initializes a `64x64` `RG16F` velocity field + `RGBA16F` dye plume with a divergent
//!      buoyant jet impulse.
//!    - Compute Pass 1 (`cs_5_0`) evaluates velocity divergence into `R16F` and records the
//!      initial RMS divergence.
//!    - Compute Pass 2 (`cs_5_0`) executes 16 ping-pong Jacobi pressure-Poisson iterations with
//!      explicit UAV barriers across `R16F` textures, subtracts the pressure gradient to project
//!      velocity divergence-free, re-evaluates post-projection RMS divergence, and runs
//!      semi-Lagrangian dye advection into `64x64` `RGBA8_UNORM`.
//!    - Verifies the divergence drop ratio, dye plume upward advection and mass conservation
//!      bounds, and `4096/4096` pixels against the CPU reference on both RTX 4060 Ti and Lavapipe.
//!
//! 3. **4-MRT G-Buffer + Stencil-Masked Decal Projection (`entry812_4mrt_gbuffer_and_stencil_masked_decal_dual_adapter`):**
//!    - Graphics Pass 1 (`vs_5_0` + `ps_5_0`) renders overlapping floor + hero prop geometry into
//!      4 simultaneous Render Targets (RT0 `RGBA8_UNORM` albedo, RT1 `RGBA16F` normal, RT2
//!      `R8G8_UNORM` roughness/metallic, RT3 `R32_UINT` object_id) plus `D24_UNORM_S8_UINT`,
//!      writing distinct stencil values (`StencilRef=1` for floor, `StencilRef=2` for hero prop).
//!    - Graphics Pass 2 (`vs_5_0` + `ps_5_0`) draws a full-overlap decal quad onto RT0 with
//!      stencil test `EQUAL` (`StencilRef == 1`, depth write off) so the decal modifies ONLY floor
//!      pixels and leaves hero prop pixels untouched.
//!    - Compute Pass 3 (`cs_5_0`) resolves all 4 MRTs into final lit `64x64` `RGBA8_UNORM`.
//!    - Verifies all 4 MRT targets, zero decal bleed onto hero prop (`stencil=2`) pixels, exact
//!      decal coverage on floor (`stencil=1`) pixels, and `4096/4096` final pixels against the CPU
//!      reference on both RTX 4060 Ti and Lavapipe.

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
const DXGI_FORMAT_R16G16_FLOAT: u32 = 34;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_D24_UNORM_S8_UINT: u32 = 45;
const DXGI_FORMAT_R8G8_UNORM: u32 = 49;
const DXGI_FORMAT_R16_FLOAT: u32 = 54;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_EQUAL: u32 = 3;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_STENCIL_OP_REPLACE: u32 = 3;

const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;
const D3D12_CLEAR_FLAG_STENCIL: u8 = 2;

const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;

const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_DEPTH_READ: u32 = 0x0000_0020;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry812")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry812_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry812 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry812] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry812 skip] {label}: executor init failed ({e:?})");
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
    stencil_enable: bool,
    stencil_read_mask: u8,
    stencil_write_mask: u8,
    stencil_op: D3d12ExecStencilOpDesc,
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
        stencil_enable,
        stencil_read_mask,
        stencil_write_mask,
        front_stencil: stencil_op,
        back_stencil: stencil_op,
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

fn read_rg8(bytes: &[u8], pitch: u32, x: u32, y: u32) -> [u8; 2] {
    let off = (y * pitch + x * 2) as usize;
    [bytes[off], bytes[off + 1]]
}

fn read_u32_tex(bytes: &[u8], pitch: u32, x: u32, y: u32) -> u32 {
    let off = (y * pitch + x * 4) as usize;
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_f16_tex(bytes: &[u8], pitch: u32, x: u32, y: u32) -> f32 {
    let off = (y * pitch + x * 2) as usize;
    let bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
    f16_bits_to_f32(bits)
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
        "[entry812 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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
// Test 1: SSGI Raymarch + 2-Step Atrous Wavelet Denoiser
// ============================================================================

const IMG_W: u32 = 64;
const IMG_H: u32 = 64;

const SSGI_RAYMARCH_CS: &str = r#"
Texture2D<float4> gDirect : register(t0);
Texture2D<float>  gDepth  : register(t1);
Texture2D<float4> gNormal : register(t2);
Texture2D<float4> gAlbedo : register(t3);
RWTexture2D<float4> gGiRaw : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 64 || tid.y >= 64) {
        return;
    }
    int2 p = int2(tid.xy);
    float zc = gDepth.Load(int3(p, 0));
    float3 alb = gAlbedo.Load(int3(p, 0)).rgb;

    float2 dirs[8];
    dirs[0] = float2( 1.0,  0.0);
    dirs[1] = float2(-1.0,  0.0);
    dirs[2] = float2( 0.0,  1.0);
    dirs[3] = float2( 0.0, -1.0);
    dirs[4] = float2( 0.70710678,  0.70710678);
    dirs[5] = float2(-0.70710678,  0.70710678);
    dirs[6] = float2( 0.70710678, -0.70710678);
    dirs[7] = float2(-0.70710678, -0.70710678);

    float3 accum = float3(0.0, 0.0, 0.0);
    [unroll]
    for (int d = 0; d < 8; ++d) {
        float2 dir = dirs[d];
        float3 hit_rad = float3(0.0, 0.0, 0.0);
        for (int s = 1; s <= 12; ++s) {
            float dist = float(s) * 2.0;
            int2 q = int2(round(float2(p) + dir * dist));
            if (q.x < 0 || q.x >= 64 || q.y < 0 || q.y >= 64) {
                break;
            }
            float zs = gDepth.Load(int3(q, 0));
            float dz = abs(zs - zc);
            if (dz > 0.20) {
                continue;
            }
            float3 ls = gDirect.Load(int3(q, 0)).rgb;
            float luma = dot(ls, float3(0.299, 0.587, 0.114));
            if (luma > 0.35) {
                float3 ns = normalize(gNormal.Load(int3(q, 0)).rgb * 2.0 - 1.0);
                float3 to_src = normalize(float3(-dir.x, -dir.y, 0.35));
                float facing = max(0.25, dot(ns, to_src));
                float att = 1.0 / (1.0 + 0.12 * dist);
                hit_rad = ls * (facing * att);
                break;
            }
        }
        accum += hit_rad;
    }

    float jitter = (((tid.x ^ tid.y) & 1) != 0) ? 1.12 : 0.88;
    float3 gi = (accum * (1.0 / 8.0)) * alb * 1.45 * jitter;
    gGiRaw[tid.xy] = float4(gi, 1.0);
}
"#;

const SSGI_ATROUS_CS: &str = r#"
cbuffer AtrousParams : register(b0) {
    int gStep;
    int gComposite;
    int gPad0;
    int gPad1;
};

Texture2D<float4> gDirect : register(t0);
Texture2D<float>  gDepth  : register(t1);
Texture2D<float4> gNormal : register(t2);
RWTexture2D<float4> gGiIn    : register(u0);
RWTexture2D<float4> gGiOut   : register(u1);
RWTexture2D<float4> gFinal   : register(u2);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 64 || tid.y >= 64) {
        return;
    }
    int2 p = int2(tid.xy);
    float zp = gDepth.Load(int3(p, 0));
    float3 np = normalize(gNormal.Load(int3(p, 0)).rgb * 2.0 - 1.0);

    float w1d[3];
    w1d[0] = 0.25;
    w1d[1] = 0.50;
    w1d[2] = 0.25;

    float3 sum_gi = float3(0.0, 0.0, 0.0);
    float sum_w = 0.0;

    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            int2 q = clamp(p + int2(dx * gStep, dy * gStep), int2(0, 0), int2(63, 63));
            float zq = gDepth.Load(int3(q, 0));
            float3 nq = normalize(gNormal.Load(int3(q, 0)).rgb * 2.0 - 1.0);
            float3 giq = gGiIn[uint2(q)].rgb;

            float h = w1d[dx + 1] * w1d[dy + 1];
            float wz = exp(-abs(zq - zp) * 28.0);
            float wn = pow(max(0.0, dot(np, nq)), 16.0);
            float w = h * wz * wn;

            sum_gi += giq * w;
            sum_w += w;
        }
    }

    float3 denoised = (sum_w > 1e-5) ? (sum_gi / sum_w) : gGiIn[tid.xy].rgb;
    gGiOut[tid.xy] = float4(denoised, 1.0);

    if (gComposite != 0) {
        float3 direct = gDirect.Load(int3(p, 0)).rgb;
        float3 hdr = direct + denoised;
        float3 ldr = hdr / (1.0 + hdr);
        gFinal[tid.xy] = float4(saturate(ldr), 1.0);
    }
}
"#;

struct CornellGbuffer {
    direct: Vec<[f32; 4]>,
    depth: Vec<f32>,
    normal_u8: Vec<[u8; 4]>,
    albedo_u8: Vec<[u8; 4]>,
}

fn build_cornell_gbuffer() -> CornellGbuffer {
    let n = (IMG_W * IMG_H) as usize;
    let mut direct = vec![[0.0f32; 4]; n];
    let mut depth = vec![0.0f32; n];
    let mut normal_u8 = vec![[0u8; 4]; n];
    let mut albedo_u8 = vec![[0u8; 4]; n];

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let idx = (y * IMG_W + x) as usize;
            let (dir_col, z, nrm, alb) = if (28..36).contains(&x) && (38..52).contains(&y) {
                // Foreground occluder pillar on the floor (sharp depth + normal cliff)
                (
                    [0.14f32, 0.14, 0.34, 1.0],
                    0.15f32,
                    [0.0f32, 0.0, 1.0],
                    [0.25f32, 0.25, 0.70, 1.0],
                )
            } else if x < 12 && (8..56).contains(&y) {
                // Bright red left wall
                (
                    [2.60f32, 0.06, 0.06, 1.0],
                    0.46f32,
                    [1.0f32, 0.0, 0.0],
                    [0.92f32, 0.10, 0.10, 1.0],
                )
            } else if x >= 52 && (8..56).contains(&y) {
                // Bright green right wall
                (
                    [0.06f32, 2.60, 0.06, 1.0],
                    0.46f32,
                    [-1.0f32, 0.0, 0.0],
                    [0.10f32, 0.92, 0.10, 1.0],
                )
            } else if y < 8 {
                // Ceiling
                (
                    [0.24f32, 0.24, 0.24, 1.0],
                    0.56f32,
                    [0.0f32, -1.0, 0.0],
                    [0.75f32, 0.75, 0.75, 1.0],
                )
            } else if y >= 36 {
                // Neutral diffuse floor
                (
                    [0.18f32, 0.18, 0.18, 1.0],
                    0.50f32,
                    [0.0f32, 1.0, 0.0],
                    [0.82f32, 0.82, 0.82, 1.0],
                )
            } else {
                // Neutral back wall
                (
                    [0.20f32, 0.20, 0.20, 1.0],
                    0.82f32,
                    [0.0f32, 0.0, 1.0],
                    [0.76f32, 0.76, 0.76, 1.0],
                )
            };

            direct[idx] = [
                quantize_f16(dir_col[0]),
                quantize_f16(dir_col[1]),
                quantize_f16(dir_col[2]),
                quantize_f16(dir_col[3]),
            ];
            depth[idx] = z;
            normal_u8[idx] = [
                quantize_unorm8(nrm[0] * 0.5 + 0.5),
                quantize_unorm8(nrm[1] * 0.5 + 0.5),
                quantize_unorm8(nrm[2] * 0.5 + 0.5),
                255,
            ];
            albedo_u8[idx] = [
                quantize_unorm8(alb[0]),
                quantize_unorm8(alb[1]),
                quantize_unorm8(alb[2]),
                255,
            ];
        }
    }

    CornellGbuffer {
        direct,
        depth,
        normal_u8,
        albedo_u8,
    }
}

fn decode_normal_u8(n: [u8; 4]) -> [f32; 3] {
    let v = [
        (f32::from(n[0]) / 255.0) * 2.0 - 1.0,
        (f32::from(n[1]) / 255.0) * 2.0 - 1.0,
        (f32::from(n[2]) / 255.0) * 2.0 - 1.0,
    ];
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
    [v[0] / len, v[1] / len, v[2] / len]
}

fn cpu_ssgi_reference(gb: &CornellGbuffer) -> (Vec<[f32; 3]>, Vec<[u8; 4]>) {
    let n = (IMG_W * IMG_H) as usize;
    let dirs: [[f32; 2]; 8] = [
        [1.0, 0.0],
        [-1.0, 0.0],
        [0.0, 1.0],
        [0.0, -1.0],
        [0.707_106_77, 0.707_106_77],
        [-0.707_106_77, 0.707_106_77],
        [0.707_106_77, -0.707_106_77],
        [-0.707_106_77, -0.707_106_77],
    ];

    let mut gi_raw = vec![[0.0f32; 3]; n];
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let idx = (y * IMG_W + x) as usize;
            let zc = gb.depth[idx];
            let alb = [
                f32::from(gb.albedo_u8[idx][0]) / 255.0,
                f32::from(gb.albedo_u8[idx][1]) / 255.0,
                f32::from(gb.albedo_u8[idx][2]) / 255.0,
            ];
            let mut accum = [0.0f32; 3];
            for dir in dirs {
                let mut hit_rad = [0.0f32; 3];
                for s in 1..=12 {
                    let dist = (s as f32) * 2.0;
                    let qx = (x as f32 + dir[0] * dist).round() as i32;
                    let qy = (y as f32 + dir[1] * dist).round() as i32;
                    if !(0..64).contains(&qx) || !(0..64).contains(&qy) {
                        break;
                    }
                    let qidx = (qy as u32 * IMG_W + qx as u32) as usize;
                    let zs = gb.depth[qidx];
                    if (zs - zc).abs() > 0.20 {
                        continue;
                    }
                    let ls = gb.direct[qidx];
                    let luma = ls[0] * 0.299 + ls[1] * 0.587 + ls[2] * 0.114;
                    if luma > 0.35 {
                        let ns = decode_normal_u8(gb.normal_u8[qidx]);
                        let tx = -dir[0];
                        let ty = -dir[1];
                        let tz = 0.35f32;
                        let tlen = (tx * tx + ty * ty + tz * tz).sqrt();
                        let dot_nt = (ns[0] * tx + ns[1] * ty + ns[2] * tz) / tlen;
                        let facing = dot_nt.max(0.25);
                        let att = 1.0 / (1.0 + 0.12 * dist);
                        let scale = facing * att;
                        hit_rad = [ls[0] * scale, ls[1] * scale, ls[2] * scale];
                        break;
                    }
                }
                accum[0] += hit_rad[0];
                accum[1] += hit_rad[1];
                accum[2] += hit_rad[2];
            }
            let jitter = if ((x ^ y) & 1) != 0 { 1.12f32 } else { 0.88f32 };
            gi_raw[idx] = [
                quantize_f16((accum[0] / 8.0) * alb[0] * 1.45 * jitter),
                quantize_f16((accum[1] / 8.0) * alb[1] * 1.45 * jitter),
                quantize_f16((accum[2] / 8.0) * alb[2] * 1.45 * jitter),
            ];
        }
    }

    let atrous_pass = |input: &[[f32; 3]], step: i32| -> Vec<[f32; 3]> {
        let w1d = [0.25f32, 0.50, 0.25];
        let mut out = vec![[0.0f32; 3]; n];
        for y in 0..IMG_H {
            for x in 0..IMG_W {
                let idx = (y * IMG_W + x) as usize;
                let zp = gb.depth[idx];
                let np = decode_normal_u8(gb.normal_u8[idx]);
                let mut sum_gi = [0.0f32; 3];
                let mut sum_w = 0.0f32;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let qx = (x as i32 + dx * step).clamp(0, 63) as u32;
                        let qy = (y as i32 + dy * step).clamp(0, 63) as u32;
                        let qidx = (qy * IMG_W + qx) as usize;
                        let zq = gb.depth[qidx];
                        let nq = decode_normal_u8(gb.normal_u8[qidx]);
                        let giq = input[qidx];

                        let h = w1d[(dx + 1) as usize] * w1d[(dy + 1) as usize];
                        let wz = (-(zq - zp).abs() * 28.0).exp();
                        let ndot = (np[0] * nq[0] + np[1] * nq[1] + np[2] * nq[2]).max(0.0);
                        let wn = ndot.powf(16.0);
                        let w = h * wz * wn;

                        sum_gi[0] += giq[0] * w;
                        sum_gi[1] += giq[1] * w;
                        sum_gi[2] += giq[2] * w;
                        sum_w += w;
                    }
                }
                let den = if sum_w > 1e-5 {
                    [sum_gi[0] / sum_w, sum_gi[1] / sum_w, sum_gi[2] / sum_w]
                } else {
                    input[idx]
                };
                out[idx] = [
                    quantize_f16(den[0]),
                    quantize_f16(den[1]),
                    quantize_f16(den[2]),
                ];
            }
        }
        out
    };

    let gi_step1 = atrous_pass(&gi_raw, 1);
    let gi_step2 = atrous_pass(&gi_step1, 2);

    let mut final_rgba = vec![[0u8; 4]; n];
    for i in 0..n {
        let d = gb.direct[i];
        let g = gi_step2[i];
        let hdr = [d[0] + g[0], d[1] + g[1], d[2] + g[2]];
        final_rgba[i] = [
            quantize_unorm8(hdr[0] / (1.0 + hdr[0])),
            quantize_unorm8(hdr[1] / (1.0 + hdr[1])),
            quantize_unorm8(hdr[2] / (1.0 + hdr[2])),
            255,
        ];
    }

    (gi_step2, final_rgba)
}

#[test]
fn entry812_ssgi_raymarch_and_atrous_wavelet_denoise_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "ssgi_atrous";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    let gb = build_cornell_gbuffer();
    let (ref_gi, ref_final) = cpu_ssgi_reference(&gb);

    let (ray_spv, ray_b) = compile_hlsl_stage(
        "entry812_ssgi_raymarch.hlsl",
        SSGI_RAYMARCH_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (atr_spv, atr_b) = compile_hlsl_stage(
        "entry812_ssgi_atrous.hlsl",
        SSGI_ATROUS_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );

    const TEX_DIRECT: u64 = 1001;
    const TEX_DEPTH: u64 = 1002;
    const TEX_NORMAL: u64 = 1003;
    const TEX_ALBEDO: u64 = 1004;
    const TEX_GI_A: u64 = 1005;
    const TEX_GI_B: u64 = 1006;
    const TEX_FINAL: u64 = 1007;

    const UP_DIRECT: u64 = 1011;
    const UP_DEPTH: u64 = 1012;
    const UP_NORMAL: u64 = 1013;
    const UP_ALBEDO: u64 = 1014;
    const UP_CB_STEP1: u64 = 1015;
    const UP_CB_STEP2: u64 = 1016;

    const RB_GI: u64 = 1021;
    const RB_FINAL: u64 = 1022;

    let pitch_rgba16f = aligned_pitch(IMG_W * 8);
    let pitch_rgba8 = aligned_pitch(IMG_W * 4);
    let pitch_r32f = aligned_pitch(IMG_W * 4);

    let mut direct_bytes = vec![0u8; (pitch_rgba16f * IMG_H) as usize];
    let mut depth_bytes = vec![0u8; (pitch_r32f * IMG_H) as usize];
    let mut normal_bytes = vec![0u8; (pitch_rgba8 * IMG_H) as usize];
    let mut albedo_bytes = vec![0u8; (pitch_rgba8 * IMG_H) as usize];

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let idx = (y * IMG_W + x) as usize;
            let off16 = (y * pitch_rgba16f + x * 8) as usize;
            for c in 0..4 {
                let b = f32_to_f16_bits(gb.direct[idx][c]).to_le_bytes();
                direct_bytes[off16 + c * 2] = b[0];
                direct_bytes[off16 + c * 2 + 1] = b[1];
            }
            let off32 = (y * pitch_r32f + x * 4) as usize;
            depth_bytes[off32..off32 + 4].copy_from_slice(&gb.depth[idx].to_le_bytes());
            let off8 = (y * pitch_rgba8 + x * 4) as usize;
            normal_bytes[off8..off8 + 4].copy_from_slice(&gb.normal_u8[idx]);
            albedo_bytes[off8..off8 + 4].copy_from_slice(&gb.albedo_u8[idx]);
        }
    }

    let make_cb = |step: i32, composite: i32| -> Vec<u8> {
        let mut buf = vec![0u8; 256];
        buf[0..4].copy_from_slice(&step.to_le_bytes());
        buf[4..8].copy_from_slice(&composite.to_le_bytes());
        buf
    };

    let rb_gi_size = (pitch_rgba16f * IMG_H) as usize;
    let rb_final_size = (pitch_rgba8 * IMG_H) as usize;
    let cb_step1_bytes = make_cb(1, 0);
    let cb_step2_bytes = make_cb(2, 1);

    let resource_specs = vec![
        make_tex2d_spec(
            TEX_DIRECT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_DEPTH,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R32_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_NORMAL,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_ALBEDO,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_GI_A,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_GI_B,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_FINAL,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_buffer_spec(UP_DIRECT, direct_bytes.len() as u64, true, false),
        make_buffer_spec(UP_DEPTH, depth_bytes.len() as u64, true, false),
        make_buffer_spec(UP_NORMAL, normal_bytes.len() as u64, true, false),
        make_buffer_spec(UP_ALBEDO, albedo_bytes.len() as u64, true, false),
        make_buffer_spec(UP_CB_STEP1, 256, true, false),
        make_buffer_spec(UP_CB_STEP2, 256, true, false),
        make_buffer_spec(RB_GI, rb_gi_size as u64, false, true),
        make_buffer_spec(RB_FINAL, rb_final_size as u64, false, true),
    ];
    let all_ids: Vec<u64> = resource_specs.iter().map(|s| s.id).collect();

    let uploads: Vec<(u64, &[u8])> = vec![
        (UP_DIRECT, direct_bytes.as_slice()),
        (UP_DEPTH, depth_bytes.as_slice()),
        (UP_NORMAL, normal_bytes.as_slice()),
        (UP_ALBEDO, albedo_bytes.as_slice()),
        (UP_CB_STEP1, cb_step1_bytes.as_slice()),
        (UP_CB_STEP2, cb_step2_bytes.as_slice()),
    ];
    let readbacks = vec![(RB_GI, rb_gi_size), (RB_FINAL, rb_final_size)];

    const PSO_RAY: u64 = 1101;
    const PSO_ATROUS: u64 = 1102;
    let compute_psos = vec![
        D3d12ExecComputePsoSpec {
            id: PSO_RAY,
            cs_spirv: ray_spv,
            bindings: ray_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_ATROUS,
            cs_spirv: atr_spv,
            bindings: atr_b.clone(),
        },
    ];

    let ray_bindings = vec![
        tex2d_srv_slot(
            find_binding(&ray_b, &[1], 0),
            SHADER_STAGE_COMPUTE_BIT,
            TEX_DIRECT,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
        ),
        tex2d_srv_slot(
            find_binding(&ray_b, &[1], 1),
            SHADER_STAGE_COMPUTE_BIT,
            TEX_DEPTH,
            DXGI_FORMAT_R32_FLOAT,
        ),
        tex2d_srv_slot(
            find_binding(&ray_b, &[1], 2),
            SHADER_STAGE_COMPUTE_BIT,
            TEX_NORMAL,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        tex2d_srv_slot(
            find_binding(&ray_b, &[1], 3),
            SHADER_STAGE_COMPUTE_BIT,
            TEX_ALBEDO,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        tex2d_uav_slot(
            find_binding(&ray_b, &[10], 0),
            SHADER_STAGE_COMPUTE_BIT,
            TEX_GI_A,
        ),
    ];

    let atrous_step1_bindings = vec![
        ubo_slot(
            find_binding(&atr_b, &[0], 0),
            SHADER_STAGE_COMPUTE_BIT,
            UP_CB_STEP1,
            0,
            256,
        ),
        tex2d_srv_slot(
            find_binding(&atr_b, &[1], 0),
            SHADER_STAGE_COMPUTE_BIT,
            TEX_DIRECT,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
        ),
        tex2d_srv_slot(
            find_binding(&atr_b, &[1], 1),
            SHADER_STAGE_COMPUTE_BIT,
            TEX_DEPTH,
            DXGI_FORMAT_R32_FLOAT,
        ),
        tex2d_srv_slot(
            find_binding(&atr_b, &[1], 2),
            SHADER_STAGE_COMPUTE_BIT,
            TEX_NORMAL,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        tex2d_uav_slot(
            find_binding(&atr_b, &[10], 0),
            SHADER_STAGE_COMPUTE_BIT,
            TEX_GI_A,
        ),
        tex2d_uav_slot(
            find_binding(&atr_b, &[10], 1),
            SHADER_STAGE_COMPUTE_BIT,
            TEX_GI_B,
        ),
        tex2d_uav_slot(
            find_binding(&atr_b, &[10], 2),
            SHADER_STAGE_COMPUTE_BIT,
            TEX_FINAL,
        ),
    ];

    let atrous_step2_bindings = vec![
        ubo_slot(
            find_binding(&atr_b, &[0], 0),
            SHADER_STAGE_COMPUTE_BIT,
            UP_CB_STEP2,
            0,
            256,
        ),
        tex2d_srv_slot(
            find_binding(&atr_b, &[1], 0),
            SHADER_STAGE_COMPUTE_BIT,
            TEX_DIRECT,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
        ),
        tex2d_srv_slot(
            find_binding(&atr_b, &[1], 1),
            SHADER_STAGE_COMPUTE_BIT,
            TEX_DEPTH,
            DXGI_FORMAT_R32_FLOAT,
        ),
        tex2d_srv_slot(
            find_binding(&atr_b, &[1], 2),
            SHADER_STAGE_COMPUTE_BIT,
            TEX_NORMAL,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        tex2d_uav_slot(
            find_binding(&atr_b, &[10], 0),
            SHADER_STAGE_COMPUTE_BIT,
            TEX_GI_B,
        ),
        tex2d_uav_slot(
            find_binding(&atr_b, &[10], 1),
            SHADER_STAGE_COMPUTE_BIT,
            TEX_GI_A,
        ),
        tex2d_uav_slot(
            find_binding(&atr_b, &[10], 2),
            SHADER_STAGE_COMPUTE_BIT,
            TEX_FINAL,
        ),
    ];

    let cmds = vec![
        // Upload G-buffer inputs
        barrier_cmd(TEX_DIRECT, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        barrier_cmd(TEX_DEPTH, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        barrier_cmd(TEX_NORMAL, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        barrier_cmd(TEX_ALBEDO, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_DIRECT,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: UP_DIRECT,
            src_offset: 0,
            row_pitch: pitch_rgba16f,
            width: IMG_W,
            height: IMG_H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_DEPTH,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: UP_DEPTH,
            src_offset: 0,
            row_pitch: pitch_r32f,
            width: IMG_W,
            height: IMG_H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_NORMAL,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: UP_NORMAL,
            src_offset: 0,
            row_pitch: pitch_rgba8,
            width: IMG_W,
            height: IMG_H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_ALBEDO,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: UP_ALBEDO,
            src_offset: 0,
            row_pitch: pitch_rgba8,
            width: IMG_W,
            height: IMG_H,
            depth: 1,
        },
        barrier_cmd(
            TEX_DIRECT,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_DEPTH,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_NORMAL,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_ALBEDO,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(TEX_GI_A, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        barrier_cmd(TEX_GI_B, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        barrier_cmd(TEX_FINAL, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        // Pass 1: SSGI screen-space raymarch -> TEX_GI_A
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_RAY,
            bindings: ray_bindings,
            x: IMG_W / 8,
            y: IMG_H / 8,
            z: 1,
        },
        uav_barrier_cmd(TEX_GI_A),
        // Pass 2a: Atrous wavelet step=1 (TEX_GI_A -> TEX_GI_B)
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_ATROUS,
            bindings: atrous_step1_bindings,
            x: IMG_W / 8,
            y: IMG_H / 8,
            z: 1,
        },
        uav_barrier_cmd(TEX_GI_B),
        // Pass 2b: Atrous wavelet step=2 (TEX_GI_B -> TEX_GI_A) + composite -> TEX_FINAL
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_ATROUS,
            bindings: atrous_step2_bindings,
            x: IMG_W / 8,
            y: IMG_H / 8,
            z: 1,
        },
        barrier_cmd(
            TEX_GI_A,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_FINAL,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_GI,
            dst_offset: 0,
            row_pitch: pitch_rgba16f,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: TEX_GI_A,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_FINAL,
            dst_offset: 0,
            row_pitch: pitch_rgba8,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: TEX_FINAL,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resource_specs,
            &uploads,
            &readbacks,
            &[],
            &compute_psos,
            &cmds,
            None,
        )
        .expect("ssgi + atrous execute_batch");

    let gi_rb = find_rb(&res.readback_buffers, RB_GI);
    let final_rb = find_rb(&res.readback_buffers, RB_FINAL);

    let mut left_r_sum = 0.0f64;
    let mut left_g_sum = 0.0f64;
    let mut left_cnt = 0u32;
    let mut right_r_sum = 0.0f64;
    let mut right_g_sum = 0.0f64;
    let mut right_cnt = 0u32;
    let mut pillar_max_gi = 0.0f32;
    let mut max_gi_err = 0.0f32;
    let mut exact_pixels = 0u32;
    let mut max_lsb_err = 0u8;

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let idx = (y * IMG_W + x) as usize;
            let gi = read_rgba16f_tex(gi_rb, pitch_rgba16f, x, y);
            let r_gi = ref_gi[idx];
            for c in 0..3 {
                max_gi_err = max_gi_err.max((gi[c] - r_gi[c]).abs());
            }
            if (14..24).contains(&x) && (40..52).contains(&y) {
                left_r_sum += f64::from(gi[0]);
                left_g_sum += f64::from(gi[1]);
                left_cnt += 1;
            }
            if (40..50).contains(&x) && (40..52).contains(&y) {
                right_r_sum += f64::from(gi[0]);
                right_g_sum += f64::from(gi[1]);
                right_cnt += 1;
            }
            if (28..36).contains(&x) && (38..52).contains(&y) {
                pillar_max_gi = pillar_max_gi.max(gi[0]).max(gi[1]).max(gi[2]);
            }

            let px = read_rgba8(final_rb, pitch_rgba8, x, y);
            let exp = ref_final[idx];
            if px == exp {
                exact_pixels += 1;
            }
            for c in 0..4 {
                let diff = px[c].abs_diff(exp[c]);
                max_lsb_err = max_lsb_err.max(diff);
                assert!(
                    diff <= 1,
                    "ssgi final pixel mismatch at ({x},{y}) ch={c}: got={px:?} exp={exp:?}"
                );
            }
        }
    }

    let left_r_mean = left_r_sum / f64::from(left_cnt);
    let left_g_mean = left_g_sum / f64::from(left_cnt);
    let right_r_mean = right_r_sum / f64::from(right_cnt);
    let right_g_mean = right_g_sum / f64::from(right_cnt);

    eprintln!(
        "[entry812 ssgi] adapter=`{}` left_floor_gi=(R={left_r_mean:.4}, G={left_g_mean:.4}) right_floor_gi=(R={right_r_mean:.4}, G={right_g_mean:.4}) pillar_max_gi={pillar_max_gi:.5} max_gi_err={max_gi_err:.5} pixels=4096/4096 exact={exact_pixels} max_lsb_err={max_lsb_err}",
        caps.device_name,
    );

    assert!(
        left_r_mean > left_g_mean * 3.0 && left_r_mean > 0.05,
        "left floor must show strong red GI bleed: R={left_r_mean:.4} G={left_g_mean:.4}"
    );
    assert!(
        right_g_mean > right_r_mean * 3.0 && right_g_mean > 0.05,
        "right floor must show strong green GI bleed: R={right_r_mean:.4} G={right_g_mean:.4}"
    );
    assert!(
        pillar_max_gi < 0.005,
        "foreground occluder must reject wall GI bleed across depth cliff: pillar_max_gi={pillar_max_gi:.5}"
    );
    assert!(
        max_gi_err <= 0.004,
        "denoised GI field must match CPU reference: max_gi_err={max_gi_err:.5}"
    );

    cleanup_and_check_leaks(&mut exec, &all_ids, label);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: 2D Eulerian Fluid 16-Iteration Jacobi Pressure Projection + Dye
// ============================================================================

const FLUID_DIV_CS: &str = r#"
RWTexture2D<float2> gVel : register(u0);
RWTexture2D<float>  gDiv : register(u1);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 64 || tid.y >= 64) {
        return;
    }
    if (tid.x == 0 || tid.x == 63 || tid.y == 0 || tid.y == 63) {
        gDiv[tid.xy] = 0.0;
        return;
    }
    float uC = gVel[uint2(tid.x, tid.y)].x;
    float uL = gVel[uint2(tid.x - 1, tid.y)].x;
    float vC = gVel[uint2(tid.x, tid.y)].y;
    float vD = gVel[uint2(tid.x, tid.y - 1)].y;
    gDiv[tid.xy] = (uC - uL) + (vC - vD);
}
"#;

const FLUID_JACOBI_CS: &str = r#"
RWTexture2D<float> gPressureIn  : register(u0);
RWTexture2D<float> gDiv         : register(u1);
RWTexture2D<float> gPressureOut : register(u2);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 64 || tid.y >= 64) {
        return;
    }
    if (tid.x == 0 || tid.x == 63 || tid.y == 0 || tid.y == 63) {
        gPressureOut[tid.xy] = 0.0;
        return;
    }
    float pL = gPressureIn[uint2(tid.x - 1, tid.y)];
    float pR = gPressureIn[uint2(tid.x + 1, tid.y)];
    float pD = gPressureIn[uint2(tid.x, tid.y - 1)];
    float pU = gPressureIn[uint2(tid.x, tid.y + 1)];
    float b  = gDiv[tid.xy];
    gPressureOut[tid.xy] = 0.25 * (pL + pR + pD + pU - b);
}
"#;

const FLUID_PROJECT_CS: &str = r#"
RWTexture2D<float2> gVelIn    : register(u0);
RWTexture2D<float>  gPressure : register(u1);
RWTexture2D<float2> gVelOut   : register(u2);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 64 || tid.y >= 64) {
        return;
    }
    if (tid.x == 0 || tid.x == 63 || tid.y == 0 || tid.y == 63) {
        gVelOut[tid.xy] = float2(0.0, 0.0);
        return;
    }
    float pC = gPressure[uint2(tid.x, tid.y)];
    float pR = gPressure[uint2(tid.x + 1, tid.y)];
    float pU = gPressure[uint2(tid.x, tid.y + 1)];
    float2 v = gVelIn[tid.xy];
    v.x -= (pR - pC);
    v.y -= (pU - pC);
    gVelOut[tid.xy] = v;
}
"#;

const FLUID_ADVECT_DYE_CS: &str = r#"
RWTexture2D<float2> gVel   : register(u0);
RWTexture2D<float4> gDyeIn : register(u1);
RWTexture2D<float4> gFinal : register(u2);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 64 || tid.y >= 64) {
        return;
    }
    float2 vel = gVel[tid.xy];
    float2 pos = clamp(float2(tid.xy) - 1.5 * vel, float2(0.0, 0.0), float2(63.0, 63.0));

    int2 i0 = int2(floor(pos));
    int2 i1 = min(i0 + int2(1, 1), int2(63, 63));
    float2 f = pos - float2(i0);

    float4 d00 = gDyeIn[uint2(i0.x, i0.y)];
    float4 d10 = gDyeIn[uint2(i1.x, i0.y)];
    float4 d01 = gDyeIn[uint2(i0.x, i1.y)];
    float4 d11 = gDyeIn[uint2(i1.x, i1.y)];

    float4 dx0 = lerp(d00, d10, f.x);
    float4 dx1 = lerp(d01, d11, f.x);
    float4 adv = lerp(dx0, dx1, f.y);

    gFinal[tid.xy] = float4(saturate(adv.rgb), 1.0);
}
"#;

fn build_fluid_initial_fields() -> (Vec<[f32; 2]>, Vec<[f32; 4]>) {
    let n = (IMG_W * IMG_H) as usize;
    let mut vel = vec![[0.0f32; 2]; n];
    let mut dye = vec![[0.0f32; 4]; n];

    let cx = 31.5f32;
    let cy = 46.0f32;
    for y in 1..(IMG_H - 1) {
        for x in 1..(IMG_W - 1) {
            let idx = (y * IMG_W + x) as usize;
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let r2 = dx * dx + dy * dy;
            let falloff = (-r2 / 14.0).exp();
            let pulse = (-r2 / 4.5).exp();
            if falloff > 1e-3 {
                // Upward buoyant jet (negative y) + compact radial divergent nozzle impulse
                let vx = quantize_f16(dx * 1.15 * pulse);
                let vy = quantize_f16(-5.2 * falloff + dy * 1.15 * pulse);
                vel[idx] = [vx, vy];
                dye[idx] = [
                    quantize_f16((0.95 * falloff).clamp(0.0, 1.0)),
                    quantize_f16((0.48 * falloff).clamp(0.0, 1.0)),
                    quantize_f16((0.18 * falloff).clamp(0.0, 1.0)),
                    quantize_f16(1.0),
                ];
            } else {
                dye[idx] = [0.0, 0.0, 0.0, 1.0];
            }
        }
    }
    (vel, dye)
}

fn cpu_fluid_reference(vel_init: &[[f32; 2]], dye_init: &[[f32; 4]]) -> (f64, f64, Vec<[u8; 4]>) {
    let n = (IMG_W * IMG_H) as usize;
    let compute_div = |v: &[[f32; 2]]| -> Vec<f32> {
        let mut d = vec![0.0f32; n];
        for y in 1..(IMG_H - 1) {
            for x in 1..(IMG_W - 1) {
                let idx = (y * IMG_W + x) as usize;
                let uc = v[idx][0];
                let ul = v[(y * IMG_W + (x - 1)) as usize][0];
                let vc = v[idx][1];
                let vd = v[((y - 1) * IMG_W + x) as usize][1];
                d[idx] = quantize_f16((uc - ul) + (vc - vd));
            }
        }
        d
    };

    let rms = |vals: &[f32]| -> f64 {
        let sum_sq: f64 = vals.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        (sum_sq / (vals.len() as f64)).sqrt()
    };

    let div_init = compute_div(vel_init);
    let rms_init = rms(&div_init);

    let mut p_a = vec![0.0f32; n];
    let mut p_b = vec![0.0f32; n];
    for iter in 0..16 {
        let (src, dst) = if iter % 2 == 0 {
            (&p_a, &mut p_b)
        } else {
            (&p_b, &mut p_a)
        };
        for y in 0..IMG_H {
            for x in 0..IMG_W {
                let idx = (y * IMG_W + x) as usize;
                if x == 0 || x == IMG_W - 1 || y == 0 || y == IMG_H - 1 {
                    dst[idx] = 0.0;
                } else {
                    let pl = src[(y * IMG_W + (x - 1)) as usize];
                    let pr = src[(y * IMG_W + (x + 1)) as usize];
                    let pd = src[((y - 1) * IMG_W + x) as usize];
                    let pu = src[((y + 1) * IMG_W + x) as usize];
                    dst[idx] = quantize_f16(0.25 * (pl + pr + pd + pu - div_init[idx]));
                }
            }
        }
    }

    let mut vel_proj = vec![[0.0f32; 2]; n];
    for y in 1..(IMG_H - 1) {
        for x in 1..(IMG_W - 1) {
            let idx = (y * IMG_W + x) as usize;
            let pc = p_a[idx];
            let pr = p_a[(y * IMG_W + (x + 1)) as usize];
            let pu = p_a[((y + 1) * IMG_W + x) as usize];
            vel_proj[idx] = [
                quantize_f16(vel_init[idx][0] - (pr - pc)),
                quantize_f16(vel_init[idx][1] - (pu - pc)),
            ];
        }
    }

    let div_post = compute_div(&vel_proj);
    let rms_post = rms(&div_post);

    let mut final_rgba = vec![[0u8; 4]; n];
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let idx = (y * IMG_W + x) as usize;
            let v = vel_proj[idx];
            let px = (x as f32 - 1.5 * v[0]).clamp(0.0, 63.0);
            let py = (y as f32 - 1.5 * v[1]).clamp(0.0, 63.0);
            let i0x = px.floor() as u32;
            let i0y = py.floor() as u32;
            let i1x = (i0x + 1).min(63);
            let i1y = (i0y + 1).min(63);
            let fx = px - i0x as f32;
            let fy = py - i0y as f32;

            let d00 = dye_init[(i0y * IMG_W + i0x) as usize];
            let d10 = dye_init[(i0y * IMG_W + i1x) as usize];
            let d01 = dye_init[(i1y * IMG_W + i0x) as usize];
            let d11 = dye_init[(i1y * IMG_W + i1x) as usize];

            let mut rgb = [0u8; 4];
            for c in 0..3 {
                let dx0 = d00[c] + (d10[c] - d00[c]) * fx;
                let dx1 = d01[c] + (d11[c] - d01[c]) * fx;
                let adv = dx0 + (dx1 - dx0) * fy;
                rgb[c] = quantize_unorm8(adv);
            }
            rgb[3] = 255;
            final_rgba[idx] = rgb;
        }
    }

    (rms_init, rms_post, final_rgba)
}

#[test]
fn entry812_eulerian_fluid_16iter_jacobi_projection_and_dye_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "fluid_jacobi_16iter";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    let (vel_init, dye_init) = build_fluid_initial_fields();
    let (ref_rms_init, ref_rms_post, ref_final) = cpu_fluid_reference(&vel_init, &dye_init);

    let (div_spv, div_b) = compile_hlsl_stage(
        "entry812_fluid_div.hlsl",
        FLUID_DIV_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (jac_spv, jac_b) = compile_hlsl_stage(
        "entry812_fluid_jacobi.hlsl",
        FLUID_JACOBI_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (proj_spv, proj_b) = compile_hlsl_stage(
        "entry812_fluid_project.hlsl",
        FLUID_PROJECT_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (adv_spv, adv_b) = compile_hlsl_stage(
        "entry812_fluid_advect.hlsl",
        FLUID_ADVECT_DYE_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );

    const TEX_VEL_A: u64 = 2001;
    const TEX_VEL_B: u64 = 2002;
    const TEX_DYE_A: u64 = 2003;
    const TEX_DIV_INIT: u64 = 2004;
    const TEX_DIV_POST: u64 = 2005;
    const TEX_P_A: u64 = 2006;
    const TEX_P_B: u64 = 2007;
    const TEX_FINAL: u64 = 2008;

    const UP_VEL: u64 = 2011;
    const UP_DYE: u64 = 2012;
    const UP_ZERO_P: u64 = 2013;

    const RB_DIV_INIT: u64 = 2021;
    const RB_DIV_POST: u64 = 2022;
    const RB_FINAL: u64 = 2023;

    let pitch_rg16f = aligned_pitch(IMG_W * 4);
    let pitch_rgba16f = aligned_pitch(IMG_W * 8);
    let pitch_r16f = aligned_pitch(IMG_W * 2);
    let pitch_rgba8 = aligned_pitch(IMG_W * 4);

    let mut vel_bytes = vec![0u8; (pitch_rg16f * IMG_H) as usize];
    let mut dye_bytes = vec![0u8; (pitch_rgba16f * IMG_H) as usize];
    let zero_p_bytes = vec![0u8; (pitch_r16f * IMG_H) as usize];

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let idx = (y * IMG_W + x) as usize;
            let off_v = (y * pitch_rg16f + x * 4) as usize;
            vel_bytes[off_v..off_v + 2]
                .copy_from_slice(&f32_to_f16_bits(vel_init[idx][0]).to_le_bytes());
            vel_bytes[off_v + 2..off_v + 4]
                .copy_from_slice(&f32_to_f16_bits(vel_init[idx][1]).to_le_bytes());

            let off_d = (y * pitch_rgba16f + x * 8) as usize;
            for c in 0..4 {
                let b = f32_to_f16_bits(dye_init[idx][c]).to_le_bytes();
                dye_bytes[off_d + c * 2] = b[0];
                dye_bytes[off_d + c * 2 + 1] = b[1];
            }
        }
    }

    let rb_div_size = (pitch_r16f * IMG_H) as usize;
    let rb_final_size = (pitch_rgba8 * IMG_H) as usize;

    let resource_specs = vec![
        make_tex2d_spec(
            TEX_VEL_A,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R16G16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_VEL_B,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R16G16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_DYE_A,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_DIV_INIT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_DIV_POST,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_P_A,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_P_B,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_FINAL,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_buffer_spec(UP_VEL, vel_bytes.len() as u64, true, false),
        make_buffer_spec(UP_DYE, dye_bytes.len() as u64, true, false),
        make_buffer_spec(UP_ZERO_P, zero_p_bytes.len() as u64, true, false),
        make_buffer_spec(RB_DIV_INIT, rb_div_size as u64, false, true),
        make_buffer_spec(RB_DIV_POST, rb_div_size as u64, false, true),
        make_buffer_spec(RB_FINAL, rb_final_size as u64, false, true),
    ];
    let all_ids: Vec<u64> = resource_specs.iter().map(|s| s.id).collect();

    let uploads: Vec<(u64, &[u8])> = vec![
        (UP_VEL, vel_bytes.as_slice()),
        (UP_DYE, dye_bytes.as_slice()),
        (UP_ZERO_P, zero_p_bytes.as_slice()),
    ];
    let readbacks = vec![
        (RB_DIV_INIT, rb_div_size),
        (RB_DIV_POST, rb_div_size),
        (RB_FINAL, rb_final_size),
    ];

    const PSO_DIV: u64 = 2101;
    const PSO_JACOBI: u64 = 2102;
    const PSO_PROJECT: u64 = 2103;
    const PSO_ADVECT: u64 = 2104;
    let compute_psos = vec![
        D3d12ExecComputePsoSpec {
            id: PSO_DIV,
            cs_spirv: div_spv,
            bindings: div_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_JACOBI,
            cs_spirv: jac_spv,
            bindings: jac_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_PROJECT,
            cs_spirv: proj_spv,
            bindings: proj_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_ADVECT,
            cs_spirv: adv_spv,
            bindings: adv_b.clone(),
        },
    ];

    let mut cmds = vec![
        barrier_cmd(TEX_VEL_A, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        barrier_cmd(TEX_DYE_A, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        barrier_cmd(TEX_P_A, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_VEL_A,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: UP_VEL,
            src_offset: 0,
            row_pitch: pitch_rg16f,
            width: IMG_W,
            height: IMG_H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_DYE_A,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: UP_DYE,
            src_offset: 0,
            row_pitch: pitch_rgba16f,
            width: IMG_W,
            height: IMG_H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_P_A,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: UP_ZERO_P,
            src_offset: 0,
            row_pitch: pitch_r16f,
            width: IMG_W,
            height: IMG_H,
            depth: 1,
        },
        barrier_cmd(
            TEX_VEL_A,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            TEX_DYE_A,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            TEX_P_A,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(TEX_VEL_B, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        barrier_cmd(TEX_DIV_INIT, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        barrier_cmd(TEX_DIV_POST, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        barrier_cmd(TEX_P_B, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        barrier_cmd(TEX_FINAL, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        // Pass 1: Initial velocity divergence -> TEX_DIV_INIT
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_DIV,
            bindings: vec![
                tex2d_uav_slot(
                    find_binding(&div_b, &[10], 0),
                    SHADER_STAGE_COMPUTE_BIT,
                    TEX_VEL_A,
                ),
                tex2d_uav_slot(
                    find_binding(&div_b, &[10], 1),
                    SHADER_STAGE_COMPUTE_BIT,
                    TEX_DIV_INIT,
                ),
            ],
            x: IMG_W / 8,
            y: IMG_H / 8,
            z: 1,
        },
        uav_barrier_cmd(TEX_DIV_INIT),
    ];

    // Pass 2: 16 ping-pong Jacobi pressure-Poisson iterations with explicit UAV barriers
    for iter in 0..16 {
        let (p_src, p_dst) = if iter % 2 == 0 {
            (TEX_P_A, TEX_P_B)
        } else {
            (TEX_P_B, TEX_P_A)
        };
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_JACOBI,
            bindings: vec![
                tex2d_uav_slot(
                    find_binding(&jac_b, &[10], 0),
                    SHADER_STAGE_COMPUTE_BIT,
                    p_src,
                ),
                tex2d_uav_slot(
                    find_binding(&jac_b, &[10], 1),
                    SHADER_STAGE_COMPUTE_BIT,
                    TEX_DIV_INIT,
                ),
                tex2d_uav_slot(
                    find_binding(&jac_b, &[10], 2),
                    SHADER_STAGE_COMPUTE_BIT,
                    p_dst,
                ),
            ],
            x: IMG_W / 8,
            y: IMG_H / 8,
            z: 1,
        });
        cmds.push(uav_barrier_cmd(p_dst));
    }

    // Subtract pressure gradient (final pressure is in TEX_P_A after 16 even iterations)
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: PSO_PROJECT,
        bindings: vec![
            tex2d_uav_slot(
                find_binding(&proj_b, &[10], 0),
                SHADER_STAGE_COMPUTE_BIT,
                TEX_VEL_A,
            ),
            tex2d_uav_slot(
                find_binding(&proj_b, &[10], 1),
                SHADER_STAGE_COMPUTE_BIT,
                TEX_P_A,
            ),
            tex2d_uav_slot(
                find_binding(&proj_b, &[10], 2),
                SHADER_STAGE_COMPUTE_BIT,
                TEX_VEL_B,
            ),
        ],
        x: IMG_W / 8,
        y: IMG_H / 8,
        z: 1,
    });
    cmds.push(uav_barrier_cmd(TEX_VEL_B));

    // Re-evaluate post-projection divergence -> TEX_DIV_POST
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: PSO_DIV,
        bindings: vec![
            tex2d_uav_slot(
                find_binding(&div_b, &[10], 0),
                SHADER_STAGE_COMPUTE_BIT,
                TEX_VEL_B,
            ),
            tex2d_uav_slot(
                find_binding(&div_b, &[10], 1),
                SHADER_STAGE_COMPUTE_BIT,
                TEX_DIV_POST,
            ),
        ],
        x: IMG_W / 8,
        y: IMG_H / 8,
        z: 1,
    });

    // Semi-Lagrangian dye advection -> TEX_FINAL
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: PSO_ADVECT,
        bindings: vec![
            tex2d_uav_slot(
                find_binding(&adv_b, &[10], 0),
                SHADER_STAGE_COMPUTE_BIT,
                TEX_VEL_B,
            ),
            tex2d_uav_slot(
                find_binding(&adv_b, &[10], 1),
                SHADER_STAGE_COMPUTE_BIT,
                TEX_DYE_A,
            ),
            tex2d_uav_slot(
                find_binding(&adv_b, &[10], 2),
                SHADER_STAGE_COMPUTE_BIT,
                TEX_FINAL,
            ),
        ],
        x: IMG_W / 8,
        y: IMG_H / 8,
        z: 1,
    });

    cmds.extend([
        barrier_cmd(
            TEX_DIV_INIT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_DIV_POST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_FINAL,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_DIV_INIT,
            dst_offset: 0,
            row_pitch: pitch_r16f,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: TEX_DIV_INIT,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_DIV_POST,
            dst_offset: 0,
            row_pitch: pitch_r16f,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: TEX_DIV_POST,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_FINAL,
            dst_offset: 0,
            row_pitch: pitch_rgba8,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: TEX_FINAL,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let res = exec
        .execute_batch(
            &resource_specs,
            &uploads,
            &readbacks,
            &[],
            &compute_psos,
            &cmds,
            None,
        )
        .expect("fluid jacobi + dye execute_batch");

    let div_init_rb = find_rb(&res.readback_buffers, RB_DIV_INIT);
    let div_post_rb = find_rb(&res.readback_buffers, RB_DIV_POST);
    let final_rb = find_rb(&res.readback_buffers, RB_FINAL);

    let mut sum_sq_init = 0.0f64;
    let mut sum_sq_post = 0.0f64;
    let mut init_mass = 0.0f64;
    let mut init_y_moment = 0.0f64;
    let mut adv_mass = 0.0f64;
    let mut adv_y_moment = 0.0f64;
    let mut exact_pixels = 0u32;
    let mut max_lsb_err = 0u8;

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let idx = (y * IMG_W + x) as usize;
            let di = f64::from(read_f16_tex(div_init_rb, pitch_r16f, x, y));
            let dp = f64::from(read_f16_tex(div_post_rb, pitch_r16f, x, y));
            sum_sq_init += di * di;
            sum_sq_post += dp * dp;

            let m_init = f64::from(dye_init[idx][0] + dye_init[idx][1] + dye_init[idx][2]);
            init_mass += m_init;
            init_y_moment += m_init * f64::from(y);

            let px = read_rgba8(final_rb, pitch_rgba8, x, y);
            let m_adv = (f64::from(px[0]) + f64::from(px[1]) + f64::from(px[2])) / 255.0;
            adv_mass += m_adv;
            adv_y_moment += m_adv * f64::from(y);

            let exp = ref_final[idx];
            if px == exp {
                exact_pixels += 1;
            }
            for c in 0..4 {
                let diff = px[c].abs_diff(exp[c]);
                max_lsb_err = max_lsb_err.max(diff);
                assert!(
                    diff <= 1,
                    "fluid final pixel mismatch at ({x},{y}) ch={c}: got={px:?} exp={exp:?}"
                );
            }
        }
    }

    let gpu_rms_init = (sum_sq_init / f64::from(IMG_W * IMG_H)).sqrt();
    let gpu_rms_post = (sum_sq_post / f64::from(IMG_W * IMG_H)).sqrt();
    let drop_ratio = gpu_rms_init / gpu_rms_post.max(1e-9);
    let init_com_y = init_y_moment / init_mass;
    let adv_com_y = adv_y_moment / adv_mass;
    let mass_ratio = adv_mass / init_mass;

    eprintln!(
        "[entry812 fluid] adapter=`{}` rms_div=({gpu_rms_init:.5} -> {gpu_rms_post:.5}, ref={ref_rms_init:.5} -> {ref_rms_post:.5}, drop={drop_ratio:.2}x) dye_com_y=({init_com_y:.2} -> {adv_com_y:.2}) mass_ratio={mass_ratio:.3} pixels=4096/4096 exact={exact_pixels} max_lsb_err={max_lsb_err}",
        caps.device_name,
    );

    assert!(
        (gpu_rms_init - ref_rms_init).abs() < 1e-3 && (gpu_rms_post - ref_rms_post).abs() < 1e-3,
        "GPU RMS divergence must match CPU reference"
    );
    assert!(
        drop_ratio > 2.2,
        "16 Jacobi iterations must dramatically reduce RMS divergence: drop={drop_ratio:.2}x"
    );
    assert!(
        adv_com_y < init_com_y - 2.0,
        "buoyant dye plume must advect upward (smaller y): {init_com_y:.2} -> {adv_com_y:.2}"
    );
    assert!(
        (0.75..=1.15).contains(&mass_ratio),
        "advected dye mass must stay within conservation bounds: ratio={mass_ratio:.3}"
    );

    cleanup_and_check_leaks(&mut exec, &all_ids, label);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: 4-MRT G-Buffer + Stencil-Masked Decal Projection
// ============================================================================

const GBUF_VS: &str = r#"
struct VSIn {
    float4 pos : POSITION;
};
struct VSOut {
    float4 pos : SV_Position;
};
VSOut main(VSIn v) {
    VSOut o;
    o.pos = v.pos;
    return o;
}
"#;

const GBUF_4MRT_PS: &str = r#"
cbuffer MatParams : register(b0) {
    float4 gAlbedo;
    float4 gNormal;
    float2 gRoughMetal;
    uint   gObjectId;
    uint   gPad;
};

struct PSOut {
    float4 rt0_albedo : SV_Target0;
    float4 rt1_normal : SV_Target1;
    float2 rt2_rm     : SV_Target2;
    uint   rt3_objid  : SV_Target3;
};

PSOut main(float4 pos : SV_Position) {
    PSOut o;
    o.rt0_albedo = gAlbedo;
    o.rt1_normal = gNormal;
    o.rt2_rm     = gRoughMetal;
    o.rt3_objid  = gObjectId;
    return o;
}
"#;

const DECAL_PS: &str = r#"
float4 main(float4 pos : SV_Position) : SV_Target0 {
    uint tx = uint(pos.x) / 4u;
    uint ty = uint(pos.y) / 4u;
    bool even = (((tx ^ ty) & 1u) == 0u);
    return even ? float4(0.95, 0.80, 0.15, 1.0) : float4(0.20, 0.75, 0.85, 1.0);
}
"#;

const GBUF_RESOLVE_CS: &str = r#"
Texture2D<float4> gRt0Albedo : register(t0);
Texture2D<float4> gRt1Normal : register(t1);
Texture2D<float2> gRt2Rm     : register(t2);
Texture2D<uint>   gRt3ObjId  : register(t3);
RWTexture2D<float4> gFinal   : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 64 || tid.y >= 64) {
        return;
    }
    int3 p = int3(tid.xy, 0);
    uint obj_id = gRt3ObjId.Load(p);
    if (obj_id == 0u) {
        gFinal[tid.xy] = float4(0.06, 0.08, 0.12, 1.0);
        return;
    }

    float3 alb = gRt0Albedo.Load(p).rgb;
    float3 nrm = normalize(gRt1Normal.Load(p).xyz);
    float2 rm  = gRt2Rm.Load(p);
    float rough = rm.x;
    float metal = rm.y;

    float3 L = normalize(float3(0.45, 0.75, 0.48));
    float3 V = float3(0.0, 0.0, 1.0);
    float3 H = normalize(L + V);

    float ndl = max(0.0, dot(nrm, L));
    float ndh = max(0.0, dot(nrm, H));
    float shininess = lerp(32.0, 4.0, rough);
    float spec = pow(ndh, shininess) * lerp(0.15, 0.75, metal);

    float3 diff = alb * (0.20 + 0.80 * ndl) * (1.0 - 0.50 * metal);
    float3 spec_col = lerp(float3(1.0, 1.0, 1.0), alb, metal) * spec;
    float id_boost = (obj_id == 202u) ? 1.05 : 1.00;
    float3 color = saturate((diff + spec_col) * id_boost);

    gFinal[tid.xy] = float4(color, 1.0);
}
"#;

fn make_pixel_quad_verts(x0: u32, y0: u32, x1: u32, y1: u32, z: f32) -> Vec<u8> {
    let to_x = |px: u32| (px as f32 / 32.0) - 1.0;
    let to_y = |py: u32| 1.0 - (py as f32 / 32.0);
    let lx = to_x(x0);
    let rx = to_x(x1);
    let ty = to_y(y0);
    let by = to_y(y1);
    let verts: [[f32; 4]; 6] = [
        [lx, ty, z, 1.0],
        [rx, ty, z, 1.0],
        [rx, by, z, 1.0],
        [lx, ty, z, 1.0],
        [rx, by, z, 1.0],
        [lx, by, z, 1.0],
    ];
    let mut out = Vec::with_capacity(6 * 16);
    for v in verts {
        for f in v {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
    out
}

fn make_mat_cb(albedo: [f32; 4], normal: [f32; 4], rm: [f32; 2], obj_id: u32) -> Vec<u8> {
    let mut buf = vec![0u8; 256];
    for i in 0..4 {
        buf[i * 4..i * 4 + 4].copy_from_slice(&albedo[i].to_le_bytes());
    }
    for i in 0..4 {
        buf[16 + i * 4..16 + i * 4 + 4].copy_from_slice(&normal[i].to_le_bytes());
    }
    buf[32..36].copy_from_slice(&rm[0].to_le_bytes());
    buf[36..40].copy_from_slice(&rm[1].to_le_bytes());
    buf[40..44].copy_from_slice(&obj_id.to_le_bytes());
    buf
}

struct MrtDecalRef {
    rt0: Vec<[u8; 4]>,
    rt1: Vec<[f32; 4]>,
    rt2: Vec<[u8; 2]>,
    rt3: Vec<u32>,
    final_rgba: Vec<[u8; 4]>,
}

fn cpu_4mrt_decal_reference() -> MrtDecalRef {
    let n = (IMG_W * IMG_H) as usize;
    let mut rt0 = vec![[0u8; 4]; n];
    let mut rt1 = vec![[0.0f32; 4]; n];
    let mut rt2 = vec![[0u8; 2]; n];
    let mut rt3 = vec![0u32; n];
    let mut stencil = vec![0u8; n];

    let floor_alb = [
        quantize_unorm8(0.35),
        quantize_unorm8(0.45),
        quantize_unorm8(0.55),
        255,
    ];
    let floor_rm = [quantize_unorm8(0.75), quantize_unorm8(0.10)];
    let hero_alb = [
        quantize_unorm8(0.85),
        quantize_unorm8(0.25),
        quantize_unorm8(0.15),
        255,
    ];
    let hero_rm = [quantize_unorm8(0.20), quantize_unorm8(0.90)];
    let decal_even = [
        quantize_unorm8(0.95),
        quantize_unorm8(0.80),
        quantize_unorm8(0.15),
        255,
    ];
    let decal_odd = [
        quantize_unorm8(0.20),
        quantize_unorm8(0.75),
        quantize_unorm8(0.85),
        255,
    ];

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let idx = (y * IMG_W + x) as usize;
            // Floor [8..56) x [8..56)
            if (8..56).contains(&x) && (8..56).contains(&y) {
                rt0[idx] = floor_alb;
                rt1[idx] = [0.0, 1.0, 0.0, 1.0];
                rt2[idx] = floor_rm;
                rt3[idx] = 101;
                stencil[idx] = 1;
            }
            // Hero prop [22..42) x [20..44) (closer z=0.30 overrides floor)
            if (22..42).contains(&x) && (20..44).contains(&y) {
                rt0[idx] = hero_alb;
                rt1[idx] = [0.0, 0.0, 1.0, 1.0];
                rt2[idx] = hero_rm;
                rt3[idx] = 202;
                stencil[idx] = 2;
            }
            // Decal [14..50) x [14..50) with stencil EQUAL 1
            if (14..50).contains(&x) && (14..50).contains(&y) && stencil[idx] == 1 {
                let even = (((x / 4) ^ (y / 4)) & 1) == 0;
                rt0[idx] = if even { decal_even } else { decal_odd };
            }
        }
    }

    let lx = 0.45f32;
    let ly = 0.75f32;
    let lz = 0.48f32;
    let llen = (lx * lx + ly * ly + lz * lz).sqrt();
    let l = [lx / llen, ly / llen, lz / llen];
    let hx = l[0];
    let hy = l[1];
    let hz = l[2] + 1.0;
    let hlen = (hx * hx + hy * hy + hz * hz).sqrt();
    let h = [hx / hlen, hy / hlen, hz / hlen];

    let mut final_rgba = vec![[0u8; 4]; n];
    for i in 0..n {
        let obj_id = rt3[i];
        if obj_id == 0 {
            final_rgba[i] = [
                quantize_unorm8(0.06),
                quantize_unorm8(0.08),
                quantize_unorm8(0.12),
                255,
            ];
            continue;
        }
        let alb = [
            f32::from(rt0[i][0]) / 255.0,
            f32::from(rt0[i][1]) / 255.0,
            f32::from(rt0[i][2]) / 255.0,
        ];
        let nrm = [rt1[i][0], rt1[i][1], rt1[i][2]];
        let rough = f32::from(rt2[i][0]) / 255.0;
        let metal = f32::from(rt2[i][1]) / 255.0;

        let ndl = (nrm[0] * l[0] + nrm[1] * l[1] + nrm[2] * l[2]).max(0.0);
        let ndh = (nrm[0] * h[0] + nrm[1] * h[1] + nrm[2] * h[2]).max(0.0);
        let shininess = 32.0 + (4.0 - 32.0) * rough;
        let spec = ndh.powf(shininess) * (0.15 + (0.75 - 0.15) * metal);
        let id_boost = if obj_id == 202 { 1.05f32 } else { 1.00f32 };

        let mut out = [0u8; 4];
        for c in 0..3 {
            let diff = alb[c] * (0.20 + 0.80 * ndl) * (1.0 - 0.50 * metal);
            let sc = (1.0 + (alb[c] - 1.0) * metal) * spec;
            out[c] = quantize_unorm8((diff + sc) * id_boost);
        }
        out[3] = 255;
        final_rgba[i] = out;
    }

    MrtDecalRef {
        rt0,
        rt1,
        rt2,
        rt3,
        final_rgba,
    }
}

#[test]
fn entry812_4mrt_gbuffer_and_stencil_masked_decal_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "4mrt_stencil_decal";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    let MrtDecalRef {
        rt0: ref_rt0,
        rt1: ref_rt1,
        rt2: ref_rt2,
        rt3: ref_rt3,
        final_rgba: ref_final,
    } = cpu_4mrt_decal_reference();

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry812_gbuf_vs.hlsl",
        GBUF_VS,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_gbuf_spv, ps_gbuf_b) = compile_hlsl_stage(
        "entry812_gbuf_ps.hlsl",
        GBUF_4MRT_PS,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_decal_spv, ps_decal_b) = compile_hlsl_stage(
        "entry812_decal_ps.hlsl",
        DECAL_PS,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (cs_res_spv, cs_res_b) = compile_hlsl_stage(
        "entry812_gbuf_resolve.hlsl",
        GBUF_RESOLVE_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );

    const RT0_ALBEDO: u64 = 3001;
    const RT1_NORMAL: u64 = 3002;
    const RT2_RM: u64 = 3003;
    const RT3_OBJID: u64 = 3004;
    const DSV_TEX: u64 = 3005;
    const TEX_FINAL: u64 = 3006;

    const VB_FLOOR: u64 = 3011;
    const VB_HERO: u64 = 3012;
    const VB_DECAL: u64 = 3013;
    const CB_FLOOR: u64 = 3014;
    const CB_HERO: u64 = 3015;

    const RB_RT0: u64 = 3021;
    const RB_RT1: u64 = 3022;
    const RB_RT2: u64 = 3023;
    const RB_RT3: u64 = 3024;
    const RB_FINAL: u64 = 3025;

    let pitch_rgba8 = aligned_pitch(IMG_W * 4);
    let pitch_rgba16f = aligned_pitch(IMG_W * 8);
    let pitch_rg8 = aligned_pitch(IMG_W * 2);
    let pitch_r32u = aligned_pitch(IMG_W * 4);

    let vb_floor_bytes = make_pixel_quad_verts(8, 8, 56, 56, 0.60);
    let vb_hero_bytes = make_pixel_quad_verts(22, 20, 42, 44, 0.30);
    let vb_decal_bytes = make_pixel_quad_verts(14, 14, 50, 50, 0.10);
    let cb_floor_bytes = make_mat_cb(
        [0.35, 0.45, 0.55, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.75, 0.10],
        101,
    );
    let cb_hero_bytes = make_mat_cb(
        [0.85, 0.25, 0.15, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        [0.20, 0.90],
        202,
    );

    let rb_rt0_size = (pitch_rgba8 * IMG_H) as usize;
    let rb_rt1_size = (pitch_rgba16f * IMG_H) as usize;
    let rb_rt2_size = (pitch_rg8 * IMG_H) as usize;
    let rb_rt3_size = (pitch_r32u * IMG_H) as usize;
    let rb_final_size = (pitch_rgba8 * IMG_H) as usize;

    let resource_specs = vec![
        make_tex2d_spec(
            RT0_ALBEDO,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            RT1_NORMAL,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            true,
        ),
        make_tex2d_spec(RT2_RM, IMG_W, IMG_H, 1, DXGI_FORMAT_R8G8_UNORM, false, true),
        make_tex2d_spec(
            RT3_OBJID,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R32_UINT,
            false,
            true,
        ),
        make_tex2d_spec(
            DSV_TEX,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_D24_UNORM_S8_UINT,
            true,
            false,
        ),
        make_tex2d_spec(
            TEX_FINAL,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_buffer_spec(VB_FLOOR, vb_floor_bytes.len() as u64, true, false),
        make_buffer_spec(VB_HERO, vb_hero_bytes.len() as u64, true, false),
        make_buffer_spec(VB_DECAL, vb_decal_bytes.len() as u64, true, false),
        make_buffer_spec(CB_FLOOR, 256, true, false),
        make_buffer_spec(CB_HERO, 256, true, false),
        make_buffer_spec(RB_RT0, rb_rt0_size as u64, false, true),
        make_buffer_spec(RB_RT1, rb_rt1_size as u64, false, true),
        make_buffer_spec(RB_RT2, rb_rt2_size as u64, false, true),
        make_buffer_spec(RB_RT3, rb_rt3_size as u64, false, true),
        make_buffer_spec(RB_FINAL, rb_final_size as u64, false, true),
    ];
    let all_ids: Vec<u64> = resource_specs.iter().map(|s| s.id).collect();

    let uploads: Vec<(u64, &[u8])> = vec![
        (VB_FLOOR, vb_floor_bytes.as_slice()),
        (VB_HERO, vb_hero_bytes.as_slice()),
        (VB_DECAL, vb_decal_bytes.as_slice()),
        (CB_FLOOR, cb_floor_bytes.as_slice()),
        (CB_HERO, cb_hero_bytes.as_slice()),
    ];
    let readbacks = vec![
        (RB_RT0, rb_rt0_size),
        (RB_RT1, rb_rt1_size),
        (RB_RT2, rb_rt2_size),
        (RB_RT3, rb_rt3_size),
        (RB_FINAL, rb_final_size),
    ];

    let vs_inputs = vec![("POSITION".to_string(), 0, 0)];
    let input_elements = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_string(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];

    const PSO_GBUF: u64 = 3101;
    const PSO_DECAL: u64 = 3102;
    const PSO_RESOLVE: u64 = 3103;

    let gbuf_pso = make_gfx_pso(
        PSO_GBUF,
        vs_spv.clone(),
        Some(ps_gbuf_spv),
        merge_bindings(&[&vs_b, &ps_gbuf_b]),
        vs_inputs.clone(),
        input_elements.clone(),
        [
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            DXGI_FORMAT_R8G8_UNORM,
            DXGI_FORMAT_R32_UINT,
            0,
            0,
            0,
            0,
        ],
        4,
        DXGI_FORMAT_D24_UNORM_S8_UINT,
        true,
        true,
        D3D12_COMPARISON_FUNC_LESS,
        true,
        0xFF,
        0xFF,
        D3d12ExecStencilOpDesc {
            fail_op: D3D12_STENCIL_OP_KEEP,
            depth_fail_op: D3D12_STENCIL_OP_KEEP,
            pass_op: D3D12_STENCIL_OP_REPLACE,
            func: D3D12_COMPARISON_FUNC_ALWAYS,
        },
    );

    let decal_pso = make_gfx_pso(
        PSO_DECAL,
        vs_spv,
        Some(ps_decal_spv),
        merge_bindings(&[&vs_b, &ps_decal_b]),
        vs_inputs,
        input_elements,
        [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
        1,
        DXGI_FORMAT_D24_UNORM_S8_UINT,
        false,
        false,
        D3D12_COMPARISON_FUNC_ALWAYS,
        true,
        0xFF,
        0x00,
        D3d12ExecStencilOpDesc {
            fail_op: D3D12_STENCIL_OP_KEEP,
            depth_fail_op: D3D12_STENCIL_OP_KEEP,
            pass_op: D3D12_STENCIL_OP_KEEP,
            func: D3D12_COMPARISON_FUNC_EQUAL,
        },
    );

    let gfx_psos = vec![gbuf_pso, decal_pso];
    let compute_psos = vec![D3d12ExecComputePsoSpec {
        id: PSO_RESOLVE,
        cs_spirv: cs_res_spv,
        bindings: cs_res_b.clone(),
    }];

    let rt_view = |id: u64| D3d12ExecRenderTarget {
        resource_id: id,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };

    let ps_cb_slot = find_binding(&ps_gbuf_b, &[0], 0);
    let ps_stages = SHADER_STAGE_VERTEX_BIT | SHADER_STAGE_FRAGMENT_BIT;

    let resolve_bindings = vec![
        tex2d_srv_slot(
            find_binding(&cs_res_b, &[1], 0),
            SHADER_STAGE_COMPUTE_BIT,
            RT0_ALBEDO,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        tex2d_srv_slot(
            find_binding(&cs_res_b, &[1], 1),
            SHADER_STAGE_COMPUTE_BIT,
            RT1_NORMAL,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
        ),
        tex2d_srv_slot(
            find_binding(&cs_res_b, &[1], 2),
            SHADER_STAGE_COMPUTE_BIT,
            RT2_RM,
            DXGI_FORMAT_R8G8_UNORM,
        ),
        tex2d_srv_slot(
            find_binding(&cs_res_b, &[1], 3),
            SHADER_STAGE_COMPUTE_BIT,
            RT3_OBJID,
            DXGI_FORMAT_R32_UINT,
        ),
        tex2d_uav_slot(
            find_binding(&cs_res_b, &[10], 0),
            SHADER_STAGE_COMPUTE_BIT,
            TEX_FINAL,
        ),
    ];

    let cmds = vec![
        barrier_cmd(RT0_ALBEDO, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        barrier_cmd(RT1_NORMAL, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        barrier_cmd(RT2_RM, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        barrier_cmd(RT3_OBJID, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        barrier_cmd(DSV_TEX, 0, D3D12_RESOURCE_STATE_DEPTH_WRITE),
        barrier_cmd(VB_FLOOR, 0, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER),
        barrier_cmd(VB_HERO, 0, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER),
        barrier_cmd(VB_DECAL, 0, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER),
        // Clear all 4 MRTs and Depth+Stencil
        D3d12ExecCommand::ClearRtv {
            resource_id: RT0_ALBEDO,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: vec![],
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT1_NORMAL,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: vec![],
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT2_RM,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: vec![],
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT3_OBJID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: vec![],
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: DSV_TEX,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL,
            depth: 1.0,
            stencil: 0,
            rects: vec![],
        },
        // Pass 1: 4-MRT G-buffer + StencilRef=1 (floor) and StencilRef=2 (hero prop)
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![
                rt_view(RT0_ALBEDO),
                rt_view(RT1_NORMAL),
                rt_view(RT2_RM),
                rt_view(RT3_OBJID),
            ],
            dsv: Some(rt_view(DSV_TEX)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetStencilRef(1),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_FLOOR, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GBUF,
            bindings: vec![ubo_slot(ps_cb_slot, ps_stages, CB_FLOOR, 0, 256)],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::SetStencilRef(2),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_HERO, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GBUF,
            bindings: vec![ubo_slot(ps_cb_slot, ps_stages, CB_HERO, 0, 256)],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 2: Stencil-masked decal onto RT0 only (StencilRef == 1, depth write off)
        barrier_cmd(
            DSV_TEX,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_DEPTH_READ,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![rt_view(RT0_ALBEDO)],
            dsv: Some(rt_view(DSV_TEX)),
        },
        D3d12ExecCommand::SetStencilRef(1),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_DECAL, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DECAL,
            bindings: vec![],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 3: Compute resolve all 4 MRTs -> TEX_FINAL
        barrier_cmd(
            RT0_ALBEDO,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RT1_NORMAL,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RT2_RM,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RT3_OBJID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(TEX_FINAL, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_RESOLVE,
            bindings: resolve_bindings,
            x: IMG_W / 8,
            y: IMG_H / 8,
            z: 1,
        },
        // Copy all 4 MRTs + final resolved output to readback buffers
        barrier_cmd(
            RT0_ALBEDO,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            RT1_NORMAL,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            RT2_RM,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            RT3_OBJID,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_FINAL,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_RT0,
            dst_offset: 0,
            row_pitch: pitch_rgba8,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RT0_ALBEDO,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_RT1,
            dst_offset: 0,
            row_pitch: pitch_rgba16f,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RT1_NORMAL,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_RT2,
            dst_offset: 0,
            row_pitch: pitch_rg8,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RT2_RM,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_RT3,
            dst_offset: 0,
            row_pitch: pitch_r32u,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RT3_OBJID,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_FINAL,
            dst_offset: 0,
            row_pitch: pitch_rgba8,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: TEX_FINAL,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resource_specs,
            &uploads,
            &readbacks,
            &gfx_psos,
            &compute_psos,
            &cmds,
            None,
        )
        .expect("4-MRT + stencil decal execute_batch");

    let rt0_rb = find_rb(&res.readback_buffers, RB_RT0);
    let rt1_rb = find_rb(&res.readback_buffers, RB_RT1);
    let rt2_rb = find_rb(&res.readback_buffers, RB_RT2);
    let rt3_rb = find_rb(&res.readback_buffers, RB_RT3);
    let final_rb = find_rb(&res.readback_buffers, RB_FINAL);

    let mut hero_pixels = 0u32;
    let mut hero_bleed = 0u32;
    let mut decal_floor_pixels = 0u32;
    let mut untouched_floor_pixels = 0u32;
    let mut exact_final = 0u32;
    let mut max_lsb_err = 0u8;

    let hero_expected_alb = [
        quantize_unorm8(0.85),
        quantize_unorm8(0.25),
        quantize_unorm8(0.15),
        255,
    ];
    let floor_expected_alb = [
        quantize_unorm8(0.35),
        quantize_unorm8(0.45),
        quantize_unorm8(0.55),
        255,
    ];

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let idx = (y * IMG_W + x) as usize;
            let got_rt0 = read_rgba8(rt0_rb, pitch_rgba8, x, y);
            let got_rt1 = read_rgba16f_tex(rt1_rb, pitch_rgba16f, x, y);
            let got_rt2 = read_rg8(rt2_rb, pitch_rg8, x, y);
            let got_rt3 = read_u32_tex(rt3_rb, pitch_r32u, x, y);
            let got_final = read_rgba8(final_rb, pitch_rgba8, x, y);

            assert_eq!(
                got_rt3, ref_rt3[idx],
                "RT3 object_id mismatch at ({x},{y}): got={got_rt3} exp={}",
                ref_rt3[idx]
            );
            for c in 0..4 {
                assert!(
                    got_rt0[c].abs_diff(ref_rt0[idx][c]) <= 1,
                    "RT0 albedo mismatch at ({x},{y}): got={got_rt0:?} exp={:?}",
                    ref_rt0[idx]
                );
                assert!(
                    (got_rt1[c] - ref_rt1[idx][c]).abs() <= 1e-3,
                    "RT1 normal mismatch at ({x},{y}): got={got_rt1:?} exp={:?}",
                    ref_rt1[idx]
                );
            }
            for c in 0..2 {
                assert!(
                    got_rt2[c].abs_diff(ref_rt2[idx][c]) <= 1,
                    "RT2 rough/metal mismatch at ({x},{y}): got={got_rt2:?} exp={:?}",
                    ref_rt2[idx]
                );
            }

            if got_rt3 == 202 {
                hero_pixels += 1;
                if (0..4).any(|c| got_rt0[c].abs_diff(hero_expected_alb[c]) > 1) {
                    hero_bleed += 1;
                }
            } else if got_rt3 == 101 {
                if (14..50).contains(&x) && (14..50).contains(&y) {
                    decal_floor_pixels += 1;
                } else {
                    assert!(
                        (0..4).all(|c| got_rt0[c].abs_diff(floor_expected_alb[c]) <= 1),
                        "floor pixel outside decal modified at ({x},{y}): got={got_rt0:?}"
                    );
                    untouched_floor_pixels += 1;
                }
            }

            let exp = ref_final[idx];
            if got_final == exp {
                exact_final += 1;
            }
            for c in 0..4 {
                let diff = got_final[c].abs_diff(exp[c]);
                max_lsb_err = max_lsb_err.max(diff);
                assert!(
                    diff <= 1,
                    "4-MRT resolved pixel mismatch at ({x},{y}) ch={c}: got={got_final:?} exp={exp:?}"
                );
            }
        }
    }

    eprintln!(
        "[entry812 4mrt] adapter=`{}` hero_pixels={hero_pixels} hero_bleed={hero_bleed} decal_floor={decal_floor_pixels} untouched_floor={untouched_floor_pixels} pixels=4096/4096 exact={exact_final} max_lsb_err={max_lsb_err}",
        caps.device_name,
    );

    assert_eq!(hero_pixels, 480, "expected 20x24 = 480 hero prop pixels");
    assert_eq!(
        hero_bleed, 0,
        "stencil test EQUAL(1) must prevent any decal bleed onto hero prop (stencil=2)"
    );
    assert_eq!(
        decal_floor_pixels, 816,
        "expected 36x36 - 20x24 = 816 stencil-masked decal pixels on floor"
    );
    assert_eq!(
        untouched_floor_pixels, 1008,
        "expected 48x48 - 36x36 = 1008 untouched floor border pixels"
    );

    cleanup_and_check_leaks(&mut exec, &all_ids, label);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
