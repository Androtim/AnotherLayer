//! Entry #799: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//!
//! 1. **Screen-Space Reflections Raymarch + Specular Composite (`entry799_ssr_depth_raymarch_and_fresnel_composite_dual_adapter`):**
//!    - Synthesizes a `64x64` G-buffer (`RGBA16F` scene radiance with 4 colored emissive vertical
//!      beacon bands on the wall, `R32_FLOAT` linear depth with floor + wall geometry, and
//!      `RGBA8_UNORM` normal/roughness with alternating mirror vs rough floor strips).
//!    - Compute SSR raymarch pass (`cs_5_0`) marches screen-space rays from reflective floor
//!      pixels against the linear depth buffer with thickness testing and 4-step binary
//!      refinement, writing reflected wall radiance + hit mask into an `RGBA16F` reflection buffer.
//!    - Composite compute pass (`cs_5_0`) blends base radiance + Fresnel-weighted
//!      roughness-filtered reflection (sharp 1-tap on mirror strips, 5-tap horizontal kernel on
//!      rough strips) with Reinhard tonemapping into `RGBA8_UNORM`.
//!    - Verifies exact reflection hit coverage (`2048/2048` floor pixels hit, `0/2048` wall
//!      pixels), mirror vs rough strip energy separation, and all `4096/4096` pixels against the
//!      CPU reference on both RTX 4060 Ti and Lavapipe.
//!
//! 2. **GPU Bitonic-Sorted Translucent Particles + Alpha Indirect Draw (`entry799_gpu_bitonic_sort_256_particles_and_alpha_indirect_draw_dual_adapter`):**
//!    - Compute Pass 1 (`cs_5_0`) initializes and steps 256 overlapping translucent particles
//!      with distinct colors and scrambled depth keys in an `RWStructuredBuffer`, and writes
//!      `DrawInstanced` indirect arguments (`vertex_count=6, instance_count=256`).
//!    - Compute Pass 2 (`cs_5_0`) runs a full 36-stage GPU Bitonic Sort across `k=2..256`,
//!      `j=k/2..1` with a 36-slot 256-byte-aligned CBV ring and explicit UAV barriers between
//!      every stage, sorting all 256 particles strictly back-to-front by depth key.
//!    - Graphics Pass renders all 256 sorted particles via `ExecuteIndirect` `DrawInstanced`
//!      (`DrawIndirect`) with order-dependent alpha blending (`SRC_ALPHA / INV_SRC_ALPHA`) into
//!      `64x64` `RGBA8_UNORM`.
//!    - Verifies `256/256` strictly sorted depth keys (and exact ID permutation) in readback AND
//!      exact order-dependent composited `RGBA8` pixels across `4096/4096` pixels against the CPU
//!      reference on both RTX 4060 Ti and Lavapipe.
//!
//! 3. **Multi-Slice Sub-Tile Atlas Streaming + UAV Uint/Float Clears + 4-Frame Recycle (`entry799_atlas_subtile_streaming_uav_clears_and_4frame_recycle_dual_adapter`):**
//!    - Allocates a `64x64` 4-slice `Texture2DArray` (`3` mips: `64x64`, `32x32`, `16x16`), an
//!      `R32_UINT` UAV buffer, an `R32_UINT` UAV texture, and an `RGBA16F` UAV texture.
//!    - Exercises `ClearUnorderedAccessViewUint` (`FillBuffer` with a 4-component uint pattern and
//!      `ClearTextureRegion` full + sub-rect uint clears) and `ClearUnorderedAccessViewFloat`
//!      (`ClearTextureRegion` full + sub-rect `RGBA16F` float clears) and verifies exact readback.
//!    - Streams 16 distinct sub-tiles across all 4 slices and 3 mips via `CopyTextureRegion`
//!      (`CopyBufferToTexture` and `CopyTextureToTextureRegion`) with non-zero destination
//!      `(x, y, slice, mip)` offsets over 4 recycled command-allocator/fence frames, then samples
//!      all 4 slices and 3 mips in a Graphics pass into `64x64` `RGBA8_UNORM`.
//!    - Verifies exact UAV clear values, exact sub-tile placement across all 4 slices and mips,
//!      and all `4096/4096` pixels against the CPU reference on both RTX 4060 Ti and Lavapipe.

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

const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_SRC_ALPHA: u32 = 5;
const D3D12_BLEND_INV_SRC_ALPHA: u32 = 6;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry799")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry799_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry799 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry799] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry799 skip] {label}: executor init failed ({e:?})");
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

fn make_tex2d_array_spec(
    id: u64,
    width: u32,
    height: u32,
    array_size: u32,
    mip_levels: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 3, // TEXTURE2D
            width,
            height,
            depth_or_array_size: array_size,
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
    alpha_blend: bool,
) -> D3d12ExecGraphicsPsoSpec {
    let mut blend_enable = [false; 8];
    let mut src_blend = [D3D12_BLEND_ONE; 8];
    let mut dst_blend = [D3D12_BLEND_ZERO; 8];
    let mut src_blend_alpha = [D3D12_BLEND_ONE; 8];
    let mut dst_blend_alpha = [D3D12_BLEND_ZERO; 8];
    if alpha_blend {
        blend_enable[0] = true;
        src_blend[0] = D3D12_BLEND_SRC_ALPHA;
        dst_blend[0] = D3D12_BLEND_INV_SRC_ALPHA;
        src_blend_alpha[0] = D3D12_BLEND_ONE;
        dst_blend_alpha[0] = D3D12_BLEND_INV_SRC_ALPHA;
    }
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
        depth_enable: false,
        depth_write: false,
        depth_func: D3D12_COMPARISON_FUNC_ALWAYS,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: D3d12ExecStencilOpDesc::default(),
        back_stencil: D3d12ExecStencilOpDesc::default(),
        sample_count: 1,
        depth_clamp_enable: false,
        alpha_to_coverage_enable: false,
        blend_enable,
        src_blend,
        dst_blend,
        blend_op: [D3D12_BLEND_OP_ADD; 8],
        src_blend_alpha,
        dst_blend_alpha,
        blend_op_alpha: [D3D12_BLEND_OP_ADD; 8],
        write_mask: [D3D12_COLOR_WRITE_ENABLE_ALL; 8],
        num_rts,
        rtv_formats,
        dsv_format: 0,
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
        "[entry799 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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

fn point_sampler_slot(slot: D3d12ExecShaderBindingSpec, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
            address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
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

// ============================================================================
// Test 1: Screen-Space Reflections Raymarch + Fresnel Specular Composite
// ============================================================================

fn ssr_gbuffer_radiance(x: u32, y: u32) -> [f32; 4] {
    if y < 32 {
        if (4..32).contains(&y) {
            if (6..14).contains(&x) {
                return [0.20, 2.40, 2.80, 1.0];
            }
            if (20..28).contains(&x) {
                return [2.60, 0.30, 2.20, 1.0];
            }
            if (36..44).contains(&x) {
                return [2.80, 1.80, 0.20, 1.0];
            }
            if (50..58).contains(&x) {
                return [0.30, 2.60, 0.90, 1.0];
            }
        }
        [0.06, 0.08, 0.12, 1.0]
    } else {
        let checker = (((x / 8) + (y / 8)) & 1) as f32 * 0.015;
        [0.04 + checker, 0.05 + checker, 0.07 + checker, 1.0]
    }
}

fn ssr_gbuffer_depth(y: u32) -> f32 {
    if y < 32 {
        4.0
    } else {
        2.0 + 2.0 * ((63.0 - y as f32) / 31.0)
    }
}

fn ssr_gbuffer_norm_rough_u8(y: u32) -> [u8; 4] {
    if y < 32 {
        [128, 128, 255, 255]
    } else {
        let strip = (y - 32) / 8;
        let rough_u8 = if (strip & 1) == 0 { 10u8 } else { 217u8 };
        [128, 255, 128, rough_u8]
    }
}

fn cpu_ssr_reference() -> (Vec<[f32; 4]>, Vec<[u8; 4]>) {
    let w = 64usize;
    let h = 64usize;
    let mut rad = vec![[0.0f32; 4]; w * h];
    let mut depth = vec![0.0f32; w * h];
    let mut nr = vec![[0.0f32; 4]; w * h];
    for y in 0..h {
        for x in 0..w {
            let r = ssr_gbuffer_radiance(x as u32, y as u32);
            rad[y * w + x] = [
                quantize_f16(r[0]),
                quantize_f16(r[1]),
                quantize_f16(r[2]),
                quantize_f16(r[3]),
            ];
            depth[y * w + x] = ssr_gbuffer_depth(y as u32);
            let nru = ssr_gbuffer_norm_rough_u8(y as u32);
            nr[y * w + x] = [
                nru[0] as f32 / 255.0,
                nru[1] as f32 / 255.0,
                nru[2] as f32 / 255.0,
                nru[3] as f32 / 255.0,
            ];
        }
    }

    let mut refl = vec![[0.0f32; 4]; w * h];
    for y in 0..h {
        for x in 0..w {
            if y < 32 {
                refl[y * w + x] = [0.0, 0.0, 0.0, 0.0];
                continue;
            }
            let z0 = depth[y * w + x];
            let mut prev_y = y as f32 + 0.5;
            let mut prev_z = z0;
            let mut hit = false;
            let mut hit_y = prev_y;
            let thickness = 0.40f32;
            let dz = 0.060f32;

            for step in 1..=38 {
                let cur_y = (y as f32 + 0.5) - (step as f32);
                let cur_z = z0 + dz * (step as f32);
                if cur_y < 0.0 {
                    break;
                }
                let sy = (cur_y.floor() as i32).clamp(0, 63) as usize;
                let scene_z = depth[sy * w + x];
                let diff = cur_z - scene_z;
                if diff >= 0.0 && diff <= thickness {
                    let mut lo_y = prev_y;
                    let mut lo_z = prev_z;
                    let mut hi_y = cur_y;
                    let mut hi_z = cur_z;
                    for _ in 0..4 {
                        let mid_y = 0.5 * (lo_y + hi_y);
                        let mid_z = 0.5 * (lo_z + hi_z);
                        let my = (mid_y.floor() as i32).clamp(0, 63) as usize;
                        let mz = depth[my * w + x];
                        if mid_z >= mz {
                            hi_y = mid_y;
                            hi_z = mid_z;
                        } else {
                            lo_y = mid_y;
                            lo_z = mid_z;
                        }
                    }
                    hit = true;
                    hit_y = hi_y;
                    break;
                }
                prev_y = cur_y;
                prev_z = cur_z;
            }

            if hit {
                let hy = (hit_y.floor() as i32).clamp(0, 63) as usize;
                let c = rad[hy * w + x];
                refl[y * w + x] = [
                    quantize_f16(c[0]),
                    quantize_f16(c[1]),
                    quantize_f16(c[2]),
                    quantize_f16(1.0),
                ];
            } else {
                refl[y * w + x] = [0.0, 0.0, 0.0, 0.0];
            }
        }
    }

    let mut final_px = vec![[0u8; 4]; w * h];
    for y in 0..h {
        for x in 0..w {
            let base = rad[y * w + x];
            let roughness = nr[y * w + x][3];
            let r_center = refl[y * w + x];

            let mut filt = [0.0f32; 3];
            if roughness > 0.5 {
                let mut acc = [0.0f32; 3];
                for dx in -2i32..=2i32 {
                    let sx = (x as i32 + dx).clamp(0, 63) as usize;
                    let sample = refl[y * w + sx];
                    acc[0] += sample[0];
                    acc[1] += sample[1];
                    acc[2] += sample[2];
                }
                let atten = 1.0 - roughness * 0.85;
                filt[0] = (acc[0] * 0.2) * atten;
                filt[1] = (acc[1] * 0.2) * atten;
                filt[2] = (acc[2] * 0.2) * atten;
            } else {
                let atten = 1.0 - roughness * 0.85;
                filt[0] = r_center[0] * atten;
                filt[1] = r_center[1] * atten;
                filt[2] = r_center[2] * atten;
            }

            let ndotv = (0.15 + 0.70 * ((63.0 - y as f32) / 31.0)).clamp(0.15, 0.85);
            let one_minus = 1.0 - ndotv;
            let fresnel = 0.04 + 0.96 * one_minus * one_minus * one_minus * one_minus * one_minus;
            let refl_weight = (fresnel + (0.85 - fresnel) * (1.0 - roughness)) * r_center[3];

            let hdr = [
                base[0] + filt[0] * refl_weight,
                base[1] + filt[1] * refl_weight,
                base[2] + filt[2] * refl_weight,
            ];
            let ldr = [
                hdr[0] / (1.0 + hdr[0]),
                hdr[1] / (1.0 + hdr[1]),
                hdr[2] / (1.0 + hdr[2]),
            ];
            final_px[y * w + x] = [unorm8(ldr[0]), unorm8(ldr[1]), unorm8(ldr[2]), 255];
        }
    }
    (refl, final_px)
}

#[test]
fn entry799_ssr_depth_raymarch_and_fresnel_composite_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "ssr_raymarch_composite";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;

    const RAD_UPLOAD_ID: u64 = 799_101;
    const DEPTH_UPLOAD_ID: u64 = 799_102;
    const NR_UPLOAD_ID: u64 = 799_103;
    const RAD_TEX_ID: u64 = 799_104;
    const DEPTH_TEX_ID: u64 = 799_105;
    const NR_TEX_ID: u64 = 799_106;
    const REFL_TEX_ID: u64 = 799_107;
    const OUT_TEX_ID: u64 = 799_108;
    const REFL_RB_ID: u64 = 799_109;
    const OUT_RB_ID: u64 = 799_110;
    const PSO_SSR_ID: u64 = 799_151;
    const PSO_COMP_ID: u64 = 799_152;

    let pitch_rgba16f = aligned_pitch(W * 8);
    let pitch_r32f = aligned_pitch(W * 4);
    let pitch_rgba8 = aligned_pitch(W * 4);

    let mut rad_bytes = vec![0u8; (pitch_rgba16f * H) as usize];
    let mut depth_bytes = vec![0u8; (pitch_r32f * H) as usize];
    let mut nr_bytes = vec![0u8; (pitch_rgba8 * H) as usize];
    for y in 0..H {
        for x in 0..W {
            let r = ssr_gbuffer_radiance(x, y);
            let roff = (y * pitch_rgba16f + x * 8) as usize;
            rad_bytes[roff..roff + 2].copy_from_slice(&f32_to_f16(r[0]).to_le_bytes());
            rad_bytes[roff + 2..roff + 4].copy_from_slice(&f32_to_f16(r[1]).to_le_bytes());
            rad_bytes[roff + 4..roff + 6].copy_from_slice(&f32_to_f16(r[2]).to_le_bytes());
            rad_bytes[roff + 6..roff + 8].copy_from_slice(&f32_to_f16(r[3]).to_le_bytes());

            let doff = (y * pitch_r32f + x * 4) as usize;
            depth_bytes[doff..doff + 4].copy_from_slice(&ssr_gbuffer_depth(y).to_le_bytes());

            let noff = (y * pitch_rgba8 + x * 4) as usize;
            nr_bytes[noff..noff + 4].copy_from_slice(&ssr_gbuffer_norm_rough_u8(y));
        }
    }

    let ssr_cs_hlsl = r#"
Texture2D<float4> gRadiance : register(t0);
Texture2D<float>  gDepth    : register(t1);
Texture2D<float4> gNormRough : register(t2);
RWTexture2D<float4> gReflOut : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint px = tid.x;
    uint py = tid.y;
    if (px >= 64u || py >= 64u) {
        return;
    }
    float4 nr = gNormRough.Load(int3(px, py, 0));
    if (py < 32u || nr.a >= 0.99) {
        gReflOut[uint2(px, py)] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    float z0 = gDepth.Load(int3(px, py, 0));
    float prev_y = float(py) + 0.5;
    float prev_z = z0;
    bool hit = false;
    float hit_y = prev_y;
    float thickness = 0.40;
    float dz = 0.060;

    [loop]
    for (int step = 1; step <= 38; step++) {
        float cur_y = (float(py) + 0.5) - float(step);
        float cur_z = z0 + dz * float(step);
        if (cur_y < 0.0) {
            break;
        }
        int sy = clamp(int(floor(cur_y)), 0, 63);
        float scene_z = gDepth.Load(int3(int(px), sy, 0));
        float diff = cur_z - scene_z;
        if (diff >= 0.0 && diff <= thickness) {
            float lo_y = prev_y;
            float lo_z = prev_z;
            float hi_y = cur_y;
            float hi_z = cur_z;
            [unroll]
            for (int r = 0; r < 4; r++) {
                float mid_y = 0.5 * (lo_y + hi_y);
                float mid_z = 0.5 * (lo_z + hi_z);
                int my = clamp(int(floor(mid_y)), 0, 63);
                float mz = gDepth.Load(int3(int(px), my, 0));
                if (mid_z >= mz) {
                    hi_y = mid_y;
                    hi_z = mid_z;
                } else {
                    lo_y = mid_y;
                    lo_z = mid_z;
                }
            }
            hit = true;
            hit_y = hi_y;
            break;
        }
        prev_y = cur_y;
        prev_z = cur_z;
    }

    if (hit) {
        int hy = clamp(int(floor(hit_y)), 0, 63);
        float4 c = gRadiance.Load(int3(int(px), hy, 0));
        gReflOut[uint2(px, py)] = float4(c.rgb, 1.0);
    } else {
        gReflOut[uint2(px, py)] = float4(0.0, 0.0, 0.0, 0.0);
    }
}
"#;

    let comp_cs_hlsl = r#"
Texture2D<float4> gRadiance  : register(t0);
Texture2D<float4> gNormRough : register(t1);
Texture2D<float4> gRefl      : register(t2);
RWTexture2D<float4> gFinalOut : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint px = tid.x;
    uint py = tid.y;
    if (px >= 64u || py >= 64u) {
        return;
    }
    float4 base = gRadiance.Load(int3(px, py, 0));
    float roughness = gNormRough.Load(int3(px, py, 0)).a;
    float4 r_center = gRefl.Load(int3(px, py, 0));

    float3 filt;
    float atten = 1.0 - roughness * 0.85;
    if (roughness > 0.5) {
        float3 acc = float3(0.0, 0.0, 0.0);
        [unroll]
        for (int dx = -2; dx <= 2; dx++) {
            int sx = clamp(int(px) + dx, 0, 63);
            acc += gRefl.Load(int3(sx, int(py), 0)).rgb;
        }
        filt = (acc * 0.2) * atten;
    } else {
        filt = r_center.rgb * atten;
    }

    float ndotv = clamp(0.15 + 0.70 * ((63.0 - float(py)) / 31.0), 0.15, 0.85);
    float om = 1.0 - ndotv;
    float om2 = om * om;
    float fresnel = 0.04 + 0.96 * (om2 * om2 * om);
    float refl_weight = lerp(fresnel, 0.85, 1.0 - roughness) * r_center.a;

    float3 hdr = base.rgb + filt * refl_weight;
    float3 ldr = hdr / (1.0 + hdr);
    gFinalOut[uint2(px, py)] = float4(ldr, 1.0);
}
"#;

    let (ssr_spv, ssr_bindings) = compile_hlsl_stage(
        "entry799_ssr_cs.hlsl",
        ssr_cs_hlsl,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (comp_spv, comp_bindings) = compile_hlsl_stage(
        "entry799_comp_cs.hlsl",
        comp_cs_hlsl,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );

    let resources = vec![
        make_buffer_spec(RAD_UPLOAD_ID, rad_bytes.len() as u64, true, false),
        make_buffer_spec(DEPTH_UPLOAD_ID, depth_bytes.len() as u64, true, false),
        make_buffer_spec(NR_UPLOAD_ID, nr_bytes.len() as u64, true, false),
        make_tex2d_spec(
            RAD_TEX_ID,
            W,
            H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(DEPTH_TEX_ID, W, H, 1, DXGI_FORMAT_R32_FLOAT, false, false),
        make_tex2d_spec(NR_TEX_ID, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, false),
        make_tex2d_spec(
            REFL_TEX_ID,
            W,
            H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            OUT_TEX_ID,
            W,
            H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_buffer_spec(REFL_RB_ID, (pitch_rgba16f * H) as u64, false, true),
        make_buffer_spec(OUT_RB_ID, (pitch_rgba8 * H) as u64, false, true),
    ];
    let resource_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();

    let ssr_t0 = find_binding(&ssr_bindings, &[1], 0);
    let ssr_t1 = find_binding(&ssr_bindings, &[1], 1);
    let ssr_t2 = find_binding(&ssr_bindings, &[1], 2);
    let ssr_u0 = find_binding(&ssr_bindings, &[10], 0);

    let comp_t0 = find_binding(&comp_bindings, &[1], 0);
    let comp_t1 = find_binding(&comp_bindings, &[1], 1);
    let comp_t2 = find_binding(&comp_bindings, &[1], 2);
    let comp_u0 = find_binding(&comp_bindings, &[10], 0);

    let compute_psos = vec![
        D3d12ExecComputePsoSpec {
            id: PSO_SSR_ID,
            cs_spirv: ssr_spv,
            bindings: ssr_bindings,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_COMP_ID,
            cs_spirv: comp_spv,
            bindings: comp_bindings,
        },
    ];

    let commands = vec![
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: RAD_TEX_ID,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: RAD_UPLOAD_ID,
            src_offset: 0,
            row_pitch: pitch_rgba16f,
            width: W,
            height: H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: DEPTH_TEX_ID,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: DEPTH_UPLOAD_ID,
            src_offset: 0,
            row_pitch: pitch_r32f,
            width: W,
            height: H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: NR_TEX_ID,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: NR_UPLOAD_ID,
            src_offset: 0,
            row_pitch: pitch_rgba8,
            width: W,
            height: H,
            depth: 1,
        },
        barrier_cmd(
            RAD_TEX_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            DEPTH_TEX_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            NR_TEX_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_SSR_ID,
            bindings: vec![
                tex2d_srv_slot(
                    ssr_t0,
                    SHADER_STAGE_COMPUTE_BIT,
                    RAD_TEX_ID,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                ),
                tex2d_srv_slot(
                    ssr_t1,
                    SHADER_STAGE_COMPUTE_BIT,
                    DEPTH_TEX_ID,
                    DXGI_FORMAT_R32_FLOAT,
                ),
                tex2d_srv_slot(
                    ssr_t2,
                    SHADER_STAGE_COMPUTE_BIT,
                    NR_TEX_ID,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                ),
                tex2d_uav_slot(ssr_u0, SHADER_STAGE_COMPUTE_BIT, REFL_TEX_ID),
            ],
            x: 8,
            y: 8,
            z: 1,
        },
        barrier_cmd(
            REFL_TEX_ID,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_COMP_ID,
            bindings: vec![
                tex2d_srv_slot(
                    comp_t0,
                    SHADER_STAGE_COMPUTE_BIT,
                    RAD_TEX_ID,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                ),
                tex2d_srv_slot(
                    comp_t1,
                    SHADER_STAGE_COMPUTE_BIT,
                    NR_TEX_ID,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                ),
                tex2d_srv_slot(
                    comp_t2,
                    SHADER_STAGE_COMPUTE_BIT,
                    REFL_TEX_ID,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                ),
                tex2d_uav_slot(comp_u0, SHADER_STAGE_COMPUTE_BIT, OUT_TEX_ID),
            ],
            x: 8,
            y: 8,
            z: 1,
        },
        barrier_cmd(
            REFL_TEX_ID,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            OUT_TEX_ID,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: REFL_RB_ID,
            dst_offset: 0,
            row_pitch: pitch_rgba16f,
            width: W,
            height: H,
            src_tex_id: REFL_TEX_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: OUT_RB_ID,
            dst_offset: 0,
            row_pitch: pitch_rgba8,
            width: W,
            height: H,
            src_tex_id: OUT_TEX_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[
                (RAD_UPLOAD_ID, rad_bytes.as_slice()),
                (DEPTH_UPLOAD_ID, depth_bytes.as_slice()),
                (NR_UPLOAD_ID, nr_bytes.as_slice()),
            ],
            &[
                (REFL_RB_ID, (pitch_rgba16f * H) as usize),
                (OUT_RB_ID, (pitch_rgba8 * H) as usize),
            ],
            &[],
            &compute_psos,
            &commands,
            None,
        )
        .expect("SSR execute_batch failed");

    let refl_rb = find_rb(&res.readback_buffers, REFL_RB_ID);
    let out_rb = find_rb(&res.readback_buffers, OUT_RB_ID);
    let (ref_refl, ref_final) = cpu_ssr_reference();

    let mut floor_hits = 0u32;
    let mut wall_hits = 0u32;
    let mut max_refl_err = 0.0f32;
    let mut mirror_energy_sum = 0.0f64;
    let mut mirror_samples = 0u32;
    let mut rough_energy_sum = 0.0f64;
    let mut rough_samples = 0u32;
    let mut exact_px = 0u32;
    let mut max_lsb_err = 0u8;

    for y in 0..H {
        for x in 0..W {
            let idx = (y * W + x) as usize;
            let got_r = read_rgba16f(refl_rb, pitch_rgba16f, x, y);
            let exp_r = ref_refl[idx];
            for c in 0..4 {
                max_refl_err = max_refl_err.max((got_r[c] - exp_r[c]).abs());
            }
            if got_r[3] > 0.5 {
                if y >= 32 {
                    floor_hits += 1;
                } else {
                    wall_hits += 1;
                }
            }

            let got_p = read_rgba8(out_rb, pitch_rgba8, x, y);
            let exp_p = ref_final[idx];
            let mut px_err = 0u8;
            for c in 0..4 {
                px_err = px_err.max(got_p[c].abs_diff(exp_p[c]));
            }
            if px_err == 0 {
                exact_px += 1;
            }
            max_lsb_err = max_lsb_err.max(px_err);
            assert!(
                px_err <= 1,
                "{label} ({}): pixel ({x},{y}) mismatch got={got_p:?} exp={exp_p:?}",
                caps.device_name
            );

            // Track mirror vs rough strip energy under the 4 beacon columns.
            let in_beacon = (6..14).contains(&x)
                || (20..28).contains(&x)
                || (36..44).contains(&x)
                || (50..58).contains(&x);
            if y >= 32 && in_beacon {
                let lum = (got_p[0] as f64 + got_p[1] as f64 + got_p[2] as f64) / (3.0 * 255.0);
                let strip = (y - 32) / 8;
                if (strip & 1) == 0 {
                    mirror_energy_sum += lum;
                    mirror_samples += 1;
                } else {
                    rough_energy_sum += lum;
                    rough_samples += 1;
                }
            }
        }
    }

    let mirror_energy = mirror_energy_sum / (mirror_samples as f64);
    let rough_energy = rough_energy_sum / (rough_samples as f64);

    assert_eq!(
        floor_hits, 2048,
        "{label}: expected 2048/2048 floor SSR hits"
    );
    assert_eq!(wall_hits, 0, "{label}: expected 0/2048 wall SSR hits");
    assert!(
        max_refl_err <= 0.002,
        "{label}: reflection RGBA16F max_err={max_refl_err}"
    );
    assert!(
        mirror_energy > rough_energy * 2.0,
        "{label}: mirror strip energy ({mirror_energy:.4}) must strongly exceed rough strip ({rough_energy:.4})"
    );

    eprintln!(
        "[entry799 PASS] {label} ({}): floor_hits={floor_hits}/2048 wall_hits={wall_hits} mirror_energy={mirror_energy:.4} rough_energy={rough_energy:.4} max_refl_err={max_refl_err:.5} pixels=4096/4096 exact={exact_px} max_lsb_err={max_lsb_err}",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &resource_ids, label);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: GPU Bitonic Sort (256 Particles, 36 Stages) + Alpha Indirect Draw
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct CpuParticle {
    rect: [f32; 4],
    color: [f32; 4],
    depth: f32,
    id: u32,
}

fn cpu_init_particles() -> Vec<CpuParticle> {
    (0..256u32)
        .map(|i| {
            let rank = (i * 73 + 19) & 255;
            let gx = ((rank & 7) * 6 + 2) as f32;
            let gy = (((rank >> 3) & 7) * 6 + 2) as f32;
            let r = 0.15 + 0.80 * ((rank & 15) as f32 / 15.0);
            let g = 0.15 + 0.80 * (((rank >> 4) & 15) as f32 / 15.0);
            let b = 0.20 + 0.75 * (((rank * 11) & 15) as f32 / 15.0);
            let depth = 1.0 + (rank as f32) * 0.25 + 0.05;
            CpuParticle {
                rect: [gx, gy, gx + 16.0, gy + 16.0],
                color: [r, g, b, 0.25],
                depth,
                id: i,
            }
        })
        .collect()
}

fn cpu_bitonic_and_blend_reference() -> (Vec<CpuParticle>, Vec<[u8; 4]>) {
    let mut particles = cpu_init_particles();
    particles.sort_by(|a, b| b.depth.total_cmp(&a.depth));

    const W: usize = 64;
    const H: usize = 64;
    let bg = [0.05f32, 0.08f32, 0.12f32, 1.0f32];
    let mut fb = vec![bg; W * H];

    for p in &particles {
        let x0 = (p.rect[0] as usize).min(W);
        let y0 = (p.rect[1] as usize).min(H);
        let x1 = (p.rect[2] as usize).min(W);
        let y1 = (p.rect[3] as usize).min(H);
        let a = p.color[3];
        let inv_a = 1.0 - a;
        for y in y0..y1 {
            for x in x0..x1 {
                let dst = &mut fb[y * W + x];
                dst[0] = (p.color[0] * a + dst[0] * inv_a).clamp(0.0, 1.0);
                dst[1] = (p.color[1] * a + dst[1] * inv_a).clamp(0.0, 1.0);
                dst[2] = (p.color[2] * a + dst[2] * inv_a).clamp(0.0, 1.0);
                dst[3] = (a + dst[3] * inv_a).clamp(0.0, 1.0);
            }
        }
    }

    let pixels = fb
        .into_iter()
        .map(|c| [unorm8(c[0]), unorm8(c[1]), unorm8(c[2]), unorm8(c[3])])
        .collect();
    (particles, pixels)
}

#[test]
fn entry799_gpu_bitonic_sort_256_particles_and_alpha_indirect_draw_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "bitonic_particles_indirect_alpha";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const NUM_PARTICLES: u32 = 256;
    const PARTICLE_STRIDE: u64 = 48;
    const PARTICLES_BYTES: u64 = (NUM_PARTICLES as u64) * PARTICLE_STRIDE;

    const PARTICLES_BUF_ID: u64 = 799_201;
    const DRAW_ARGS_BUF_ID: u64 = 799_202;
    const SORT_CB_RING_ID: u64 = 799_203;
    const OUT_RT_ID: u64 = 799_204;
    const PARTICLES_RB_ID: u64 = 799_205;
    const OUT_RB_ID: u64 = 799_206;

    const PSO_INIT_ID: u64 = 799_251;
    const PSO_SORT_ID: u64 = 799_252;
    const PSO_DRAW_ID: u64 = 799_253;

    let init_cs_hlsl = r#"
struct Particle {
    float4 rect;
    float4 color;
    float  depth;
    uint   id;
    uint   pad0;
    uint   pad1;
};

RWStructuredBuffer<Particle> gParticles : register(u0);
RWByteAddressBuffer          gDrawArgs  : register(u1);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= 256u) {
        return;
    }
    uint rank = (i * 73u + 19u) & 255u;
    float gx = float((rank & 7u) * 6u + 2u);
    float gy = float(((rank >> 3u) & 7u) * 6u + 2u);
    float r = 0.15 + 0.80 * (float(rank & 15u) / 15.0);
    float g = 0.15 + 0.80 * (float((rank >> 4u) & 15u) / 15.0);
    float b = 0.20 + 0.75 * (float((rank * 11u) & 15u) / 15.0);
    float depth = 1.0 + float(rank) * 0.25 + 0.05;

    Particle p;
    p.rect = float4(gx, gy, gx + 16.0, gy + 16.0);
    p.color = float4(r, g, b, 0.25);
    p.depth = depth;
    p.id = i;
    p.pad0 = 0u;
    p.pad1 = 0u;
    gParticles[i] = p;

    if (i == 0u) {
        gDrawArgs.Store(0u, 6u);
        gDrawArgs.Store(4u, 256u);
        gDrawArgs.Store(8u, 0u);
        gDrawArgs.Store(12u, 0u);
    }
}
"#;

    let sort_cs_hlsl = r#"
struct Particle {
    float4 rect;
    float4 color;
    float  depth;
    uint   id;
    uint   pad0;
    uint   pad1;
};

cbuffer SortParams : register(b0) {
    uint gK;
    uint gJ;
    uint gPad0;
    uint gPad1;
};

RWStructuredBuffer<Particle> gParticles : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= 256u) {
        return;
    }
    uint ixj = i ^ gJ;
    if (ixj > i) {
        Particle a = gParticles[i];
        Particle b = gParticles[ixj];
        bool ascending_block = ((i & gK) == 0u);
        bool should_swap = ascending_block ? (a.depth < b.depth) : (a.depth > b.depth);
        if (should_swap) {
            gParticles[i] = b;
            gParticles[ixj] = a;
        }
    }
}
"#;

    let particle_vs_hlsl = r#"
struct Particle {
    float4 rect;
    float4 color;
    float  depth;
    uint   id;
    uint   pad0;
    uint   pad1;
};

StructuredBuffer<Particle> gParticles : register(t0);

struct VSOut {
    float4 pos   : SV_Position;
    float4 color : COLOR0;
};

VSOut main(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    Particle p = gParticles[iid];
    float2 corner;
    if (vid == 0u)      corner = float2(p.rect.x, p.rect.y);
    else if (vid == 1u) corner = float2(p.rect.z, p.rect.y);
    else if (vid == 2u) corner = float2(p.rect.x, p.rect.w);
    else if (vid == 3u) corner = float2(p.rect.z, p.rect.y);
    else if (vid == 4u) corner = float2(p.rect.z, p.rect.w);
    else                corner = float2(p.rect.x, p.rect.w);

    float ndc_x = (corner.x / 64.0) * 2.0 - 1.0;
    float ndc_y = 1.0 - (corner.y / 64.0) * 2.0;

    VSOut o;
    o.pos = float4(ndc_x, ndc_y, 0.5, 1.0);
    o.color = p.color;
    return o;
}
"#;

    let particle_ps_hlsl = r#"
struct PSIn {
    float4 pos   : SV_Position;
    float4 color : COLOR0;
};

float4 main(PSIn i) : SV_Target0 {
    return i.color;
}
"#;

    let (init_spv, init_bindings) = compile_hlsl_stage(
        "entry799_particle_init_cs.hlsl",
        init_cs_hlsl,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (sort_spv, sort_bindings) = compile_hlsl_stage(
        "entry799_bitonic_sort_cs.hlsl",
        sort_cs_hlsl,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "entry799_particle_vs.hlsl",
        particle_vs_hlsl,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "entry799_particle_ps.hlsl",
        particle_ps_hlsl,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    // Build 36-stage bitonic sort CBV ring (256-byte aligned per stage).
    let mut stages: Vec<(u32, u32)> = Vec::with_capacity(36);
    let mut k = 2u32;
    while k <= NUM_PARTICLES {
        let mut j = k / 2;
        while j >= 1 {
            stages.push((k, j));
            j /= 2;
        }
        k *= 2;
    }
    assert_eq!(
        stages.len(),
        36,
        "256-element bitonic sort must have 36 stages"
    );

    let mut sort_cb_bytes = vec![0u8; stages.len() * 256];
    for (idx, &(sk, sj)) in stages.iter().enumerate() {
        let off = idx * 256;
        sort_cb_bytes[off..off + 4].copy_from_slice(&sk.to_le_bytes());
        sort_cb_bytes[off + 4..off + 8].copy_from_slice(&sj.to_le_bytes());
    }

    let pitch_rgba8 = aligned_pitch(W * 4);
    let resources = vec![
        make_buffer_spec(PARTICLES_BUF_ID, PARTICLES_BYTES, false, false),
        make_buffer_spec(DRAW_ARGS_BUF_ID, 64, false, false),
        make_buffer_spec(SORT_CB_RING_ID, sort_cb_bytes.len() as u64, true, false),
        make_tex2d_spec(OUT_RT_ID, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(PARTICLES_RB_ID, PARTICLES_BYTES, false, true),
        make_buffer_spec(OUT_RB_ID, (pitch_rgba8 * H) as u64, false, true),
    ];
    let resource_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();

    let init_u0 = find_binding(&init_bindings, &[4], 0);
    let init_u1 = find_binding(&init_bindings, &[4], 1);
    let sort_b0 = find_binding(&sort_bindings, &[0], 0);
    let sort_u0 = find_binding(&sort_bindings, &[4], 0);
    let vs_t0 = find_binding(&vs_bindings, &[2], 0);

    let gfx_bindings = merge_bindings(&[&vs_bindings, &ps_bindings]);
    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let gfx_psos = vec![make_gfx_pso(
        PSO_DRAW_ID,
        vs_spv,
        Some(ps_spv),
        gfx_bindings,
        vec![],
        vec![],
        rtv_formats,
        1,
        true,
    )];

    let compute_psos = vec![
        D3d12ExecComputePsoSpec {
            id: PSO_INIT_ID,
            cs_spirv: init_spv,
            bindings: init_bindings,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_SORT_ID,
            cs_spirv: sort_spv,
            bindings: sort_bindings,
        },
    ];

    let mut commands = Vec::with_capacity(96);
    // Compute Pass 1: init + step 256 particles & write indirect draw args.
    commands.push(D3d12ExecCommand::Dispatch {
        pso_id: PSO_INIT_ID,
        bindings: vec![
            buf_slot(
                init_u0,
                SHADER_STAGE_COMPUTE_BIT,
                PARTICLES_BUF_ID,
                0,
                PARTICLES_BYTES,
            ),
            buf_slot(init_u1, SHADER_STAGE_COMPUTE_BIT, DRAW_ARGS_BUF_ID, 0, 64),
        ],
        x: 4,
        y: 1,
        z: 1,
    });
    commands.push(uav_barrier_cmd(PARTICLES_BUF_ID));
    commands.push(uav_barrier_cmd(DRAW_ARGS_BUF_ID));

    // Compute Pass 2: 36 bitonic sort stages with explicit UAV barrier after each stage.
    for idx in 0..stages.len() {
        commands.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_SORT_ID,
            bindings: vec![
                ubo_slot(
                    sort_b0,
                    SHADER_STAGE_COMPUTE_BIT,
                    SORT_CB_RING_ID,
                    (idx * 256) as u64,
                    256,
                ),
                buf_slot(
                    sort_u0,
                    SHADER_STAGE_COMPUTE_BIT,
                    PARTICLES_BUF_ID,
                    0,
                    PARTICLES_BYTES,
                ),
            ],
            x: 4,
            y: 1,
            z: 1,
        });
        commands.push(uav_barrier_cmd(PARTICLES_BUF_ID));
    }

    // Transition sorted particle buffer + indirect draw args for Graphics pass.
    commands.push(barrier_cmd(
        PARTICLES_BUF_ID,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    ));
    commands.push(barrier_cmd(
        DRAW_ARGS_BUF_ID,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
    ));

    // Graphics Pass: alpha-blended indirect DrawInstanced of all 256 sorted particles.
    commands.push(D3d12ExecCommand::ClearRtv {
        resource_id: OUT_RT_ID,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.05, 0.08, 0.12, 1.0],
        rects: vec![],
    });
    commands.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget {
            resource_id: OUT_RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
        }],
        dsv: None,
    });
    commands.push(D3d12ExecCommand::SetViewports(vec![[
        0.0, 0.0, W as f32, H as f32, 0.0, 1.0,
    ]]));
    commands.push(D3d12ExecCommand::SetScissors(vec![[
        0, 0, W as i32, H as i32,
    ]]));
    commands.push(D3d12ExecCommand::SetTopology(
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
    ));
    commands.push(D3d12ExecCommand::DrawIndirect {
        pso_id: PSO_DRAW_ID,
        bindings: vec![buf_slot(
            vs_t0,
            SHADER_STAGE_VERTEX_BIT,
            PARTICLES_BUF_ID,
            0,
            PARTICLES_BYTES,
        )],
        arg_buf_id: DRAW_ARGS_BUF_ID,
        arg_offset: 0,
        count_buf_id: None,
        count_offset: 0,
        max_count: 1,
        stride: 16,
    });

    // Readback both the sorted particle buffer and the blended RGBA8 target.
    commands.push(barrier_cmd(
        PARTICLES_BUF_ID,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    commands.push(barrier_cmd(
        OUT_RT_ID,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    commands.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: PARTICLES_RB_ID,
        dst_offset: 0,
        src_id: PARTICLES_BUF_ID,
        src_offset: 0,
        num_bytes: PARTICLES_BYTES,
    });
    commands.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: OUT_RB_ID,
        dst_offset: 0,
        row_pitch: pitch_rgba8,
        width: W,
        height: H,
        src_tex_id: OUT_RT_ID,
        src_mip: 0,
        src_array_slice: 0,
    });

    let res = exec
        .execute_batch(
            &resources,
            &[(SORT_CB_RING_ID, sort_cb_bytes.as_slice())],
            &[
                (PARTICLES_RB_ID, PARTICLES_BYTES as usize),
                (OUT_RB_ID, (pitch_rgba8 * H) as usize),
            ],
            &gfx_psos,
            &compute_psos,
            &commands,
            None,
        )
        .expect("Bitonic particle execute_batch failed");

    let p_rb = find_rb(&res.readback_buffers, PARTICLES_RB_ID);
    let out_rb = find_rb(&res.readback_buffers, OUT_RB_ID);
    let (ref_particles, ref_pixels) = cpu_bitonic_and_blend_reference();

    // Verify 256/256 strictly back-to-front sorted depth keys and exact ID permutation.
    let mut seen_ids = [false; 256];
    let mut prev_depth = f32::INFINITY;
    for (idx, exp) in ref_particles.iter().enumerate() {
        let base = idx * (PARTICLE_STRIDE as usize);
        let depth = read_f32(p_rb, base + 32);
        let id = read_u32(p_rb, base + 36);
        assert!(
            depth < prev_depth,
            "{label}: particle[{idx}] depth={depth} not strictly < prev_depth={prev_depth}"
        );
        assert!(
            (depth - exp.depth).abs() < 1e-5,
            "{label}: particle[{idx}] depth={depth} != expected {}",
            exp.depth
        );
        assert_eq!(
            id, exp.id,
            "{label}: particle[{idx}] id={id} != expected {}",
            exp.id
        );
        seen_ids[id as usize] = true;
        prev_depth = depth;
    }
    assert!(
        seen_ids.iter().all(|&s| s),
        "{label}: particle ID permutation incomplete"
    );

    // Verify all 4096/4096 order-dependent composited RGBA8 pixels against CPU reference.
    let mut exact_px = 0u32;
    let mut max_lsb_err = 0u8;
    for y in 0..H {
        for x in 0..W {
            let got = read_rgba8(out_rb, pitch_rgba8, x, y);
            let exp = ref_pixels[(y * W + x) as usize];
            let mut px_err = 0u8;
            for c in 0..4 {
                px_err = px_err.max(got[c].abs_diff(exp[c]));
            }
            if px_err == 0 {
                exact_px += 1;
            }
            max_lsb_err = max_lsb_err.max(px_err);
            // Multi-layer 8-bit UNORM blending accumulates <= 3 LSB across up to 16 layers
            // between hardware FP ROP (RTX 4060 Ti) and software fixed-point ROP (Lavapipe).
            assert!(
                px_err <= 3,
                "{label} ({}): pixel ({x},{y}) mismatch got={got:?} exp={exp:?}",
                caps.device_name
            );
        }
    }

    eprintln!(
        "[entry799 PASS] {label} ({}): sorted=256/256 stages=36 pixels=4096/4096 exact={exact_px} max_lsb_err={max_lsb_err}",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &resource_ids, label);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Multi-Slice Sub-Tile Atlas Streaming + UAV Uint/Float Clears + 4-Frame Recycle
// ============================================================================

fn atlas_bg_pixel(slice: u32, mip: u32) -> [u8; 4] {
    [
        (16 + slice * 12) as u8,
        (20 + mip * 16) as u8,
        (28 + slice * 8 + mip * 10) as u8,
        255,
    ]
}

fn atlas_subtile_pixel(slice: u32, tile_idx: u32, lx: u32, ly: u32) -> [u8; 4] {
    let r = (40 + slice * 45 + tile_idx * 17 + lx * 5) & 0xFF;
    let g = (30 + tile_idx * 55 + ly * 7 + slice * 13) & 0xFF;
    let b = (50 + slice * 35 + ((lx + ly) * 9) + tile_idx * 23) & 0xFF;
    [r as u8, g as u8, b as u8, 255]
}

fn make_subtile_upload_bytes(slice: u32, tile_idx: u32, tw: u32, th: u32) -> (Vec<u8>, u32) {
    let pitch = aligned_pitch(tw * 4);
    let mut bytes = vec![0u8; (pitch * th) as usize];
    for y in 0..th {
        for x in 0..tw {
            let off = (y * pitch + x * 4) as usize;
            bytes[off..off + 4].copy_from_slice(&atlas_subtile_pixel(slice, tile_idx, x, y));
        }
    }
    (bytes, pitch)
}

fn cpu_atlas_reference() -> Vec<[u8; 4]> {
    // Model all 4 slices x 3 mips (64x64, 32x32, 16x16).
    let mut mips: Vec<Vec<Vec<[u8; 4]>>> = Vec::with_capacity(4);
    for s in 0..4u32 {
        let mut mip0 = vec![atlas_bg_pixel(s, 0); 64 * 64];
        let mut mip1 = vec![atlas_bg_pixel(s, 1); 32 * 32];
        let mut mip2 = vec![atlas_bg_pixel(s, 2); 16 * 16];

        // Tile 0: mip 0, 16x16 at (8, 12)
        for ly in 0..16u32 {
            for lx in 0..16u32 {
                mip0[((12 + ly) * 64 + (8 + lx)) as usize] = atlas_subtile_pixel(s, 0, lx, ly);
            }
        }
        // Tile 1: mip 0, 16x16 at (36, 40)
        for ly in 0..16u32 {
            for lx in 0..16u32 {
                mip0[((40 + ly) * 64 + (36 + lx)) as usize] = atlas_subtile_pixel(s, 1, lx, ly);
            }
        }
        // Tile 2: mip 1, 8x8 at (16, 12)
        for ly in 0..8u32 {
            for lx in 0..8u32 {
                mip1[((12 + ly) * 32 + (16 + lx)) as usize] = atlas_subtile_pixel(s, 2, lx, ly);
            }
        }
        // Tile 3: mip 2, 8x8 at (4, 6)
        for ly in 0..8u32 {
            for lx in 0..8u32 {
                mip2[((6 + ly) * 16 + (4 + lx)) as usize] = atlas_subtile_pixel(s, 3, lx, ly);
            }
        }
        mips.push(vec![mip0, mip1, mip2]);
    }

    let mut out = vec![[0u8; 4]; 64 * 64];
    for y in 0..64u32 {
        for x in 0..64u32 {
            let slice = ((y / 32) * 2 + (x / 32)) as usize;
            let lx = x & 31;
            let ly = y & 31;
            let px = if lx < 16 {
                if ly < 16 {
                    // Top-left 16x16: mip 0 at (8 + lx, 12 + ly)
                    mips[slice][0][((12 + ly) * 64 + (8 + lx)) as usize]
                } else {
                    // Bottom-left 16x16: mip 0 at (36 + lx, 40 + (ly - 16))
                    mips[slice][0][((40 + (ly - 16)) * 64 + (36 + lx)) as usize]
                }
            } else if ly < 16 {
                // Top-right 16x16: mip 1 at (lx, ly) covering [16..32, 0..16]
                mips[slice][1][(ly * 32 + lx) as usize]
            } else {
                // Bottom-right 16x16: mip 2 at (lx - 16, ly - 16)
                mips[slice][2][((ly - 16) * 16 + (lx - 16)) as usize]
            };
            out[(y * 64 + x) as usize] = px;
        }
    }
    out
}

#[test]
fn entry799_atlas_subtile_streaming_uav_clears_and_4frame_recycle_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "atlas_subtile_uav_clear_4frame";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const SLICES: u32 = 4;
    const MIPS: u32 = 3;

    const ATLAS_TEX_ID: u64 = 799_301;
    const UINT_UAV_BUF_ID: u64 = 799_302;
    const UINT_UAV_TEX_ID: u64 = 799_303;
    const FLOAT_UAV_TEX_ID: u64 = 799_304;
    const STAGE_T0_BUF_ID: u64 = 799_305;
    const STAGE_T1_BUF_ID: u64 = 799_306;
    const STAGE_T1_TEX_ID: u64 = 799_307;
    const STAGE_T2_BUF_ID: u64 = 799_308;
    const STAGE_T3_BUF_ID: u64 = 799_309;
    const OUT_RT_ID: u64 = 799_310;

    const UINT_BUF_RB_ID: u64 = 799_321;
    const UINT_TEX_RB_ID: u64 = 799_322;
    const FLOAT_TEX_RB_ID: u64 = 799_323;
    const OUT_RB_ID: u64 = 799_324;
    const PSO_ATLAS_ID: u64 = 799_351;

    let atlas_vs_hlsl = r#"
struct VSOut {
    float4 pos : SV_Position;
};

VSOut main(uint vid : SV_VertexID) {
    float2 p;
    if (vid == 0u)      p = float2(-1.0,  1.0);
    else if (vid == 1u) p = float2( 3.0,  1.0);
    else                p = float2(-1.0, -3.0);
    VSOut o;
    o.pos = float4(p, 0.0, 1.0);
    return o;
}
"#;

    let atlas_ps_hlsl = r#"
Texture2DArray<float4> gAtlas : register(t0);
SamplerState           gSamp  : register(s0);

struct PSIn {
    float4 pos : SV_Position;
};

float4 main(PSIn i) : SV_Target0 {
    uint px = uint(i.pos.x);
    uint py = uint(i.pos.y);
    uint slice = (py / 32u) * 2u + (px / 32u);
    uint lx = px & 31u;
    uint ly = py & 31u;

    float2 uv;
    float lod;
    if (lx < 16u) {
        if (ly < 16u) {
            uv = float2(float(8u + lx) + 0.5, float(12u + ly) + 0.5) / 64.0;
            lod = 0.0;
        } else {
            uv = float2(float(36u + lx) + 0.5, float(40u + (ly - 16u)) + 0.5) / 64.0;
            lod = 0.0;
        }
    } else if (ly < 16u) {
        uv = float2(float(lx) + 0.5, float(ly) + 0.5) / 32.0;
        lod = 1.0;
    } else {
        uv = float2(float(lx - 16u) + 0.5, float(ly - 16u) + 0.5) / 16.0;
        lod = 2.0;
    }

    return gAtlas.SampleLevel(gSamp, float3(uv, float(slice)), lod);
}
"#;

    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "entry799_atlas_vs.hlsl",
        atlas_vs_hlsl,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "entry799_atlas_ps.hlsl",
        atlas_ps_hlsl,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let ps_t0 = find_binding(&ps_bindings, &[1], 0);
    let ps_s0 = find_binding(&ps_bindings, &[3], 0);
    let gfx_bindings = merge_bindings(&[&vs_bindings, &ps_bindings]);

    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let gfx_psos = vec![make_gfx_pso(
        PSO_ATLAS_ID,
        vs_spv,
        Some(ps_spv),
        gfx_bindings,
        vec![],
        vec![],
        rtv_formats,
        1,
        false,
    )];

    let uint_buf_bytes = 256u64;
    let uav_tex_w = 16u32;
    let uav_tex_h = 16u32;
    let pitch_u32_16 = aligned_pitch(uav_tex_w * 4);
    let pitch_f16_16 = aligned_pitch(uav_tex_w * 8);
    let pitch_t0 = aligned_pitch(16 * 4);
    let pitch_t2 = aligned_pitch(8 * 4);
    let pitch_out = aligned_pitch(W * 4);

    let resources = vec![
        make_tex2d_array_spec(ATLAS_TEX_ID, W, H, SLICES, MIPS, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_buffer_spec(UINT_UAV_BUF_ID, uint_buf_bytes, false, false),
        make_tex2d_spec(
            UINT_UAV_TEX_ID,
            uav_tex_w,
            uav_tex_h,
            1,
            DXGI_FORMAT_R32_UINT,
            false,
            false,
        ),
        make_tex2d_spec(
            FLOAT_UAV_TEX_ID,
            uav_tex_w,
            uav_tex_h,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_buffer_spec(STAGE_T0_BUF_ID, (pitch_t0 * 16) as u64, true, false),
        make_buffer_spec(STAGE_T1_BUF_ID, (pitch_t0 * 16) as u64, true, false),
        make_tex2d_spec(
            STAGE_T1_TEX_ID,
            16,
            16,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_buffer_spec(STAGE_T2_BUF_ID, (pitch_t2 * 8) as u64, true, false),
        make_buffer_spec(STAGE_T3_BUF_ID, (pitch_t2 * 8) as u64, true, false),
        make_tex2d_spec(OUT_RT_ID, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(UINT_BUF_RB_ID, uint_buf_bytes, false, true),
        make_buffer_spec(
            UINT_TEX_RB_ID,
            (pitch_u32_16 * uav_tex_h) as u64,
            false,
            true,
        ),
        make_buffer_spec(
            FLOAT_TEX_RB_ID,
            (pitch_f16_16 * uav_tex_h) as u64,
            false,
            true,
        ),
        make_buffer_spec(OUT_RB_ID, (pitch_out * H) as u64, false, true),
    ];
    let resource_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();

    // Non-trivial 4-component patterns for ClearUnorderedAccessViewUint and ClearUnorderedAccessViewFloat.
    let uav_buf_pattern_words: [u32; 4] = [0x1234_5678, 0x9ABC_DEF0, 0x0F1E_2D3C, 0xA55A_C33C];
    let uav_buf_pattern_bytes: Vec<u8> = uav_buf_pattern_words
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let uav_uint_tex_full: [u32; 4] = [0x1357_9BDF, 0x2468_ACE0, 0xDEAD_BEEF, 0xCAFE_BABE];
    let uav_uint_tex_sub: [u32; 4] = [0x7654_3210, 0xFEDC_BA98, 0x1122_3344, 0x5566_7788];
    let uav_float_full_f = [0.25f32, 0.50f32, 0.75f32, 1.25f32];
    let uav_float_sub_f = [1.50f32, 0.125f32, 0.875f32, 0.50f32];
    let uav_float_full_bits = [
        uav_float_full_f[0].to_bits(),
        uav_float_full_f[1].to_bits(),
        uav_float_full_f[2].to_bits(),
        uav_float_full_f[3].to_bits(),
    ];
    let uav_float_sub_bits = [
        uav_float_sub_f[0].to_bits(),
        uav_float_sub_f[1].to_bits(),
        uav_float_sub_f[2].to_bits(),
        uav_float_sub_f[3].to_bits(),
    ];

    // Stream 16 sub-tiles (4 per frame across 4 recycled command-allocator/fence frames).
    let mut last_readbacks = Vec::new();
    for frame in 0..4u32 {
        let slice = frame;
        let (t0_bytes, t0_pitch) = make_subtile_upload_bytes(slice, 0, 16, 16);
        let (t1_bytes, t1_pitch) = make_subtile_upload_bytes(slice, 1, 16, 16);
        let (t2_bytes, t2_pitch) = make_subtile_upload_bytes(slice, 2, 8, 8);
        let (t3_bytes, t3_pitch) = make_subtile_upload_bytes(slice, 3, 8, 8);

        let mut cmds = Vec::new();

        // On frame 0, run ClearUnorderedAccessViewUint and ClearUnorderedAccessViewFloat + readbacks.
        if frame == 0 {
            cmds.push(D3d12ExecCommand::FillBuffer {
                dst_id: UINT_UAV_BUF_ID,
                dst_offset: 0,
                num_bytes: uint_buf_bytes,
                pattern: uav_buf_pattern_bytes.clone(),
            });
            cmds.push(D3d12ExecCommand::ClearTextureRegion {
                dst_id: UINT_UAV_TEX_ID,
                mip_slice: 0,
                array_slice: 0,
                color_bits: uav_uint_tex_full,
                dst_box: None,
            });
            cmds.push(D3d12ExecCommand::ClearTextureRegion {
                dst_id: UINT_UAV_TEX_ID,
                mip_slice: 0,
                array_slice: 0,
                color_bits: uav_uint_tex_sub,
                dst_box: Some([4, 6, 0, 6, 5, 1]),
            });
            cmds.push(D3d12ExecCommand::ClearTextureRegion {
                dst_id: FLOAT_UAV_TEX_ID,
                mip_slice: 0,
                array_slice: 0,
                color_bits: uav_float_full_bits,
                dst_box: None,
            });
            cmds.push(D3d12ExecCommand::ClearTextureRegion {
                dst_id: FLOAT_UAV_TEX_ID,
                mip_slice: 0,
                array_slice: 0,
                color_bits: uav_float_sub_bits,
                dst_box: Some([3, 5, 0, 7, 6, 1]),
            });
            cmds.push(D3d12ExecCommand::CopyBufferRegion {
                dst_id: UINT_BUF_RB_ID,
                dst_offset: 0,
                src_id: UINT_UAV_BUF_ID,
                src_offset: 0,
                num_bytes: uint_buf_bytes,
            });
            cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: UINT_TEX_RB_ID,
                dst_offset: 0,
                row_pitch: pitch_u32_16,
                width: uav_tex_w,
                height: uav_tex_h,
                src_tex_id: UINT_UAV_TEX_ID,
                src_mip: 0,
                src_array_slice: 0,
            });
            cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: FLOAT_TEX_RB_ID,
                dst_offset: 0,
                row_pitch: pitch_f16_16,
                width: uav_tex_w,
                height: uav_tex_h,
                src_tex_id: FLOAT_UAV_TEX_ID,
                src_mip: 0,
                src_array_slice: 0,
            });
        }

        // Clear all 3 mips of the current slice to deterministic background before sub-tile copies.
        for mip in 0..MIPS {
            let bg = atlas_bg_pixel(slice, mip);
            cmds.push(D3d12ExecCommand::ClearTextureRegion {
                dst_id: ATLAS_TEX_ID,
                mip_slice: mip,
                array_slice: slice,
                color_bits: [
                    (bg[0] as f32 / 255.0).to_bits(),
                    (bg[1] as f32 / 255.0).to_bits(),
                    (bg[2] as f32 / 255.0).to_bits(),
                    (bg[3] as f32 / 255.0).to_bits(),
                ],
                dst_box: None,
            });
        }

        // Tile 0: CopyBufferToTexture into mip 0 at non-zero offset (8, 12, slice).
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ATLAS_TEX_ID,
            dst_mip: 0,
            dst_array_slice: slice,
            dst_x: 8,
            dst_y: 12,
            dst_z: 0,
            src_buf_id: STAGE_T0_BUF_ID,
            src_offset: 0,
            row_pitch: t0_pitch,
            width: 16,
            height: 16,
            depth: 1,
        });

        // Tile 1: Upload to staging 2D texture, then CopyTextureToTextureRegion into mip 0 at (36, 40, slice).
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: STAGE_T1_TEX_ID,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: STAGE_T1_BUF_ID,
            src_offset: 0,
            row_pitch: t1_pitch,
            width: 16,
            height: 16,
            depth: 1,
        });
        cmds.push(barrier_cmd(
            STAGE_T1_TEX_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ));
        cmds.push(D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: ATLAS_TEX_ID,
            dst_mip: 0,
            dst_array_slice: slice,
            dst_offset: [36, 40, 0],
            src_id: STAGE_T1_TEX_ID,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0, 0],
            extent: [16, 16, 1],
        });
        cmds.push(barrier_cmd(
            STAGE_T1_TEX_ID,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ));

        // Tile 2: CopyBufferToTexture into mip 1 at non-zero offset (16, 12, slice).
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ATLAS_TEX_ID,
            dst_mip: 1,
            dst_array_slice: slice,
            dst_x: 16,
            dst_y: 12,
            dst_z: 0,
            src_buf_id: STAGE_T2_BUF_ID,
            src_offset: 0,
            row_pitch: t2_pitch,
            width: 8,
            height: 8,
            depth: 1,
        });

        // Tile 3: CopyBufferToTexture into mip 2 at non-zero offset (4, 6, slice).
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ATLAS_TEX_ID,
            dst_mip: 2,
            dst_array_slice: slice,
            dst_x: 4,
            dst_y: 6,
            dst_z: 0,
            src_buf_id: STAGE_T3_BUF_ID,
            src_offset: 0,
            row_pitch: t3_pitch,
            width: 8,
            height: 8,
            depth: 1,
        });

        // On the final frame (frame 3), sample all 4 slices and 3 mips in a Graphics pass.
        if frame == 3 {
            cmds.push(barrier_cmd(
                ATLAS_TEX_ID,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            ));
            cmds.push(D3d12ExecCommand::ClearRtv {
                resource_id: OUT_RT_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: vec![],
            });
            cmds.push(D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget {
                    resource_id: OUT_RT_ID,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                }],
                dsv: None,
            });
            cmds.push(D3d12ExecCommand::SetViewports(vec![[
                0.0, 0.0, W as f32, H as f32, 0.0, 1.0,
            ]]));
            cmds.push(D3d12ExecCommand::SetScissors(vec![[
                0, 0, W as i32, H as i32,
            ]]));
            cmds.push(D3d12ExecCommand::SetTopology(
                D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
            ));
            cmds.push(D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_ATLAS_ID,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: ps_t0.spirv_binding,
                        kind: ps_t0.kind,
                        stages: SHADER_STAGE_PIXEL_BIT,
                        payload: D3d12ExecResolvedBinding::TextureSrv {
                            resource_id: ATLAS_TEX_ID,
                            most_detailed_mip: 0,
                            mip_levels: MIPS,
                            dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            first_array_slice: 0,
                            array_size: SLICES,
                        },
                    },
                    point_sampler_slot(ps_s0, SHADER_STAGE_PIXEL_BIT),
                ],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            });
            cmds.push(barrier_cmd(
                OUT_RT_ID,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ));
            cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: OUT_RB_ID,
                dst_offset: 0,
                row_pitch: pitch_out,
                width: W,
                height: H,
                src_tex_id: OUT_RT_ID,
                src_mip: 0,
                src_array_slice: 0,
            });
        }

        let readback_reqs: Vec<(u64, usize)> = match frame {
            0 => vec![
                (UINT_BUF_RB_ID, uint_buf_bytes as usize),
                (UINT_TEX_RB_ID, (pitch_u32_16 * uav_tex_h) as usize),
                (FLOAT_TEX_RB_ID, (pitch_f16_16 * uav_tex_h) as usize),
            ],
            3 => vec![(OUT_RB_ID, (pitch_out * H) as usize)],
            _ => vec![],
        };

        let batch_res = exec
            .execute_batch(
                &resources,
                &[
                    (STAGE_T0_BUF_ID, t0_bytes.as_slice()),
                    (STAGE_T1_BUF_ID, t1_bytes.as_slice()),
                    (STAGE_T2_BUF_ID, t2_bytes.as_slice()),
                    (STAGE_T3_BUF_ID, t3_bytes.as_slice()),
                ],
                &readback_reqs,
                &gfx_psos,
                &[],
                &cmds,
                None,
            )
            .unwrap_or_else(|e| panic!("{label}: frame {frame} execute_batch failed: {e:?}"));

        // Verify frame 0 UAV clear readbacks immediately.
        if frame == 0 {
            let ub_rb = find_rb(&batch_res.readback_buffers, UINT_BUF_RB_ID);
            for w_idx in 0..(uint_buf_bytes as usize / 4) {
                let got = read_u32(ub_rb, w_idx * 4);
                let exp = uav_buf_pattern_words[w_idx & 3];
                assert_eq!(
                    got, exp,
                    "{label}: R32_UINT UAV buffer clear word[{w_idx}] got=0x{got:08x} exp=0x{exp:08x}"
                );
            }

            let ut_rb = find_rb(&batch_res.readback_buffers, UINT_TEX_RB_ID);
            for y in 0..uav_tex_h {
                for x in 0..uav_tex_w {
                    let got = read_u32(ut_rb, (y * pitch_u32_16 + x * 4) as usize);
                    let in_sub = (4..10).contains(&x) && (6..11).contains(&y);
                    let exp = if in_sub {
                        uav_uint_tex_sub[0]
                    } else {
                        uav_uint_tex_full[0]
                    };
                    assert_eq!(
                        got, exp,
                        "{label}: R32_UINT UAV tex ({x},{y}) got=0x{got:08x} exp=0x{exp:08x}"
                    );
                }
            }

            let ft_rb = find_rb(&batch_res.readback_buffers, FLOAT_TEX_RB_ID);
            for y in 0..uav_tex_h {
                for x in 0..uav_tex_w {
                    let got = read_rgba16f(ft_rb, pitch_f16_16, x, y);
                    let in_sub = (3..10).contains(&x) && (5..11).contains(&y);
                    let exp = if in_sub {
                        uav_float_sub_f
                    } else {
                        uav_float_full_f
                    };
                    for c in 0..4 {
                        assert!(
                            (got[c] - exp[c]).abs() < 1e-4,
                            "{label}: RGBA16F UAV tex ({x},{y}) ch={c} got={} exp={}",
                            got[c],
                            exp[c]
                        );
                    }
                }
            }
        }

        // Recycle command allocators and fences between frames.
        exec.wait_all_pending_submissions()
            .expect("frame wait_all_pending_submissions");
        exec.retire_completed();

        if frame == 3 {
            last_readbacks = batch_res.readback_buffers;
        }
    }

    let out_rb = find_rb(&last_readbacks, OUT_RB_ID);
    let ref_pixels = cpu_atlas_reference();
    let mut exact_px = 0u32;
    let mut max_lsb_err = 0u8;
    for y in 0..H {
        for x in 0..W {
            let got = read_rgba8(out_rb, pitch_out, x, y);
            let exp = ref_pixels[(y * W + x) as usize];
            let mut px_err = 0u8;
            for c in 0..4 {
                px_err = px_err.max(got[c].abs_diff(exp[c]));
            }
            if px_err == 0 {
                exact_px += 1;
            }
            max_lsb_err = max_lsb_err.max(px_err);
            assert_eq!(
                px_err, 0,
                "{label} ({}): atlas pixel ({x},{y}) mismatch got={got:?} exp={exp:?}",
                caps.device_name
            );
        }
    }

    eprintln!(
        "[entry799 PASS] {label} ({}): uav_clears=uint_buf+uint_tex+rgba16f_tex_exact subtiles=16/16 frames=4 pixels=4096/4096 exact={exact_px} max_lsb_err={max_lsb_err}",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &resource_ids, label);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
