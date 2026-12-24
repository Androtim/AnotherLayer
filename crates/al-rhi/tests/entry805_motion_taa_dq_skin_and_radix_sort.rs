//! Entry #805: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//!
//! 1. **Half-Res Bilateral Upsample + Motion-Vector Disocclusion TAA (`entry805_halfres_bilateral_upsample_and_mv_disocclusion_taa_dual_adapter`):**
//!    - Synthesizes `64x64` full-res current depth (`R32_FLOAT`), current color (`RGBA8_UNORM`),
//!      `R16G16_FLOAT` motion vectors, `32x32` half-res lighting/AO (`R32_FLOAT`) + half-res depth
//!      (`R32_FLOAT`), and previous-frame color (`RGBA8_UNORM`) + depth (`R32_FLOAT`) with an
//!      intentional moving foreground box creating a 168-pixel disoccluded shadow edge and a
//!      stale outlier patch.
//!    - Compute Pass 1 (`cs_5_0`) performs depth-aware 2x2 bilateral upsample from `32x32 -> 64x64`
//!      preserving the crisp foreground/background depth cliff without cross-edge bleed.
//!    - Compute Pass 2 (`cs_5_0`) performs motion-vector reprojection, `3x3` neighborhood AABB
//!      history clamping, and depth-disocclusion rejection into `64x64` `RGBA8_UNORM`.
//!    - Verifies sharp edge preservation across the depth cliff, zero ghosting on all 168
//!      disoccluded pixels, active AABB outlier clamping, and `4096/4096` pixels against the CPU
//!      reference on both RTX 4060 Ti and Lavapipe.
//!
//! 2. **Dual-Quaternion Compute Skinning + Multi-Draw ExecuteIndirect (`entry805_dual_quat_compute_skinning_and_multidraw_indirect_dual_adapter`):**
//!    - Compute Pass 1 (`cs_5_0`) skins 8 instanced skeletal meshes (`128` vertices total, varying
//!      4-bone dual-quaternion palettes including antipodal hemisphere sign tests + 4-bone blend
//!      weights) into a shared dynamic GPU vertex buffer transitioned
//!      `UNORDERED_ACCESS -> VERTEX_AND_CONSTANT_BUFFER`, and emits 8 `DrawIndexedInstanced`
//!      indirect commands into an indirect argument buffer transitioned
//!      `UNORDERED_ACCESS -> INDIRECT_ARGUMENT`.
//!    - Graphics Pass (`vs_5_0` + `ps_5_0`) executes all 8 skinned meshes in a single
//!      `DrawIndexedIndirect` (`ExecuteIndirect`) call with `D32_FLOAT` depth testing and
//!      per-mesh albedo + directional lighting into `64x64` `RGBA8_UNORM`.
//!    - Verifies `128/128` skinned vertices (positions + normals), `8/8` indirect draw commands,
//!      and `4096/4096` rendered pixels against the CPU reference on both RTX 4060 Ti and Lavapipe.
//!
//! 3. **8-Pass 4-Bit GPU Radix Sort (512 KV Pairs) + Verification Visualization (`entry805_gpu_radix_sort_512_kv_pairs_and_viz_dual_adapter`):**
//!    - Initializes 512 scrambled 32-bit key-value pairs (`u32 key, u32 payload`) including edge
//!      values and deliberate duplicate-key groups in an `RWStructuredBuffer`.
//!    - Executes an 8-pass 4-bit GPU Radix Sort (`32 bits / 4 bits = 8 passes`, each pass running
//!      per-tile histogram -> exclusive prefix sum -> stable scatter with explicit UAV barriers
//!      between ping-pong buffers).
//!    - Verifies `512/512` strictly sorted ascending keys, 100% payload bijection, exact stability
//!      across all duplicate-key groups, and a `64x64` `RGBA8_UNORM` verification stripe against
//!      the CPU reference on both RTX 4060 Ti and Lavapipe.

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
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R16G16_FLOAT: u32 = 34;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;
const D3D12_RESOURCE_STATE_INDEX_BUFFER: u32 = 0x0000_0002;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry805")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry805_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry805 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry805] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry805 skip] {label}: executor init failed ({e:?})");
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

fn sampler_slot(slot: D3d12ExecShaderBindingSpec, stages: u32, filter: u32) -> D3d12ExecBoundSlot {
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
            comparison_func: D3D12_COMPARISON_FUNC_ALWAYS,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 0.0,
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
        "[entry805 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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
// Test 1: Half-Res Bilateral Upsample + Motion-Vector Disocclusion TAA
// ============================================================================

const TAA_W: u32 = 64;
const TAA_H: u32 = 64;
const TAA_HW: u32 = 32;
const TAA_HH: u32 = 32;

const FG_DEPTH: f32 = 0.25;
const BG_DEPTH: f32 = 0.85;
const FG_X0: u32 = 20;
const FG_X1: u32 = 44;
const FG_Y0: u32 = 18;
const FG_Y1: u32 = 46;
const PREV_FG_X0: u32 = 14;
const PREV_FG_X1: u32 = 38;
const FG_MV_X: f32 = -6.0 / 64.0; // -0.09375, exact in IEEE 754 binary16

fn in_curr_fg(x: u32, y: u32) -> bool {
    (FG_X0..FG_X1).contains(&x) && (FG_Y0..FG_Y1).contains(&y)
}

fn in_prev_fg(x: u32, y: u32) -> bool {
    (PREV_FG_X0..PREV_FG_X1).contains(&x) && (FG_Y0..FG_Y1).contains(&y)
}

fn in_disoccluded(x: u32, y: u32) -> bool {
    (PREV_FG_X0..FG_X0).contains(&x) && (FG_Y0..FG_Y1).contains(&y)
}

fn in_outlier_patch(x: u32, y: u32) -> bool {
    (4..8).contains(&x) && (4..8).contains(&y)
}

fn synth_curr_color_u8(x: u32, y: u32) -> [u8; 4] {
    if in_curr_fg(x, y) {
        let u = (x - FG_X0) as f32 / (FG_X1 - FG_X0) as f32;
        let v = (y - FG_Y0) as f32 / (FG_Y1 - FG_Y0) as f32;
        let r = 0.88 - 0.12 * u;
        let g = 0.30 + 0.18 * v;
        let b = 0.16 + 0.08 * u;
        [
            quantize_unorm8(r),
            quantize_unorm8(g),
            quantize_unorm8(b),
            255,
        ]
    } else {
        let u = x as f32 / TAA_W as f32;
        let v = y as f32 / TAA_H as f32;
        // Disoccluded shadow strip has a slightly deeper cool shadow tint.
        let shadow_mul = if in_disoccluded(x, y) { 0.82 } else { 1.0 };
        let r = (0.18 + 0.10 * u) * shadow_mul;
        let g = (0.42 + 0.14 * v) * shadow_mul;
        let b = (0.76 + 0.12 * (1.0 - u)) * shadow_mul;
        [
            quantize_unorm8(r),
            quantize_unorm8(g),
            quantize_unorm8(b),
            255,
        ]
    }
}

fn synth_half_ao(hx: u32, hy: u32) -> f32 {
    let fg_hx = (FG_X0 / 2)..(FG_X1 / 2);
    let fg_hy = (FG_Y0 / 2)..(FG_Y1 / 2);
    if fg_hx.contains(&hx) && fg_hy.contains(&hy) {
        let t = (hx - FG_X0 / 2) as f32 / 12.0;
        0.90 + 0.06 * t
    } else {
        let t = (hy as f32) / (TAA_HH as f32);
        0.26 + 0.06 * t
    }
}

fn synth_half_depth(hx: u32, hy: u32) -> f32 {
    let fg_hx = (FG_X0 / 2)..(FG_X1 / 2);
    let fg_hy = (FG_Y0 / 2)..(FG_Y1 / 2);
    if fg_hx.contains(&hx) && fg_hy.contains(&hy) {
        FG_DEPTH
    } else {
        BG_DEPTH
    }
}

fn cpu_bilateral_upsample(curr_depth: &[f32], half_ao: &[f32], half_depth: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; (TAA_W * TAA_H) as usize];
    for y in 0..TAA_H {
        for x in 0..TAA_W {
            let d_full = curr_depth[(y * TAA_W + x) as usize];
            let hf_x = (x as f32 + 0.5) * 0.5 - 0.5;
            let hf_y = (y as f32 + 0.5) * 0.5 - 0.5;
            let ix0 = (hf_x.floor() as i32).clamp(0, (TAA_HW - 1) as i32) as u32;
            let iy0 = (hf_y.floor() as i32).clamp(0, (TAA_HH - 1) as i32) as u32;
            let ix1 = (ix0 + 1).min(TAA_HW - 1);
            let iy1 = (iy0 + 1).min(TAA_HH - 1);
            let fx = (hf_x - hf_x.floor()).clamp(0.0, 1.0);
            let fy = (hf_y - hf_y.floor()).clamp(0.0, 1.0);

            let taps = [
                (ix0, iy0, (1.0 - fx) * (1.0 - fy)),
                (ix1, iy0, fx * (1.0 - fy)),
                (ix0, iy1, (1.0 - fx) * fy),
                (ix1, iy1, fx * fy),
            ];
            let mut sum_v = 0.0f32;
            let mut sum_w = 0.0f32;
            for (tx, ty, ws) in taps {
                let idx = (ty * TAA_HW + tx) as usize;
                let dh = half_depth[idx];
                let wd = (-((d_full - dh).abs() * 40.0)).exp();
                let w = ws * wd;
                sum_v += half_ao[idx] * w;
                sum_w += w;
            }
            out[(y * TAA_W + x) as usize] = sum_v / sum_w.max(1e-6);
        }
    }
    out
}

fn cpu_taa_resolve(
    curr_color: &[[u8; 4]],
    upsampled_ao: &[f32],
    curr_depth: &[f32],
    prev_color: &[[u8; 4]],
    prev_depth: &[f32],
) -> Vec<[u8; 4]> {
    let mut curr_lit = vec![[0.0f32; 3]; (TAA_W * TAA_H) as usize];
    for i in 0..(TAA_W * TAA_H) as usize {
        let ao = upsampled_ao[i];
        curr_lit[i] = [
            (curr_color[i][0] as f32 / 255.0) * ao,
            (curr_color[i][1] as f32 / 255.0) * ao,
            (curr_color[i][2] as f32 / 255.0) * ao,
        ];
    }
    let mut out = vec![[0u8; 4]; (TAA_W * TAA_H) as usize];
    for y in 0..TAA_H {
        for x in 0..TAA_W {
            let idx = (y * TAA_W + x) as usize;
            let c = curr_lit[idx];
            let mut bmin = [1.0e9f32; 3];
            let mut bmax = [-1.0e9f32; 3];
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let nx = (x as i32 + dx).clamp(0, (TAA_W - 1) as i32) as u32;
                    let ny = (y as i32 + dy).clamp(0, (TAA_H - 1) as i32) as u32;
                    let nc = curr_lit[(ny * TAA_W + nx) as usize];
                    for ch in 0..3 {
                        bmin[ch] = bmin[ch].min(nc[ch]);
                        bmax[ch] = bmax[ch].max(nc[ch]);
                    }
                }
            }
            let mv_x = if in_curr_fg(x, y) { FG_MV_X } else { 0.0 };
            let uv_prev_x = (x as f32 + 0.5) / TAA_W as f32 + mv_x;
            let uv_prev_y = (y as f32 + 0.5) / TAA_H as f32;
            let oob = !(0.0..=1.0).contains(&uv_prev_x) || !(0.0..=1.0).contains(&uv_prev_y);
            let px =
                ((uv_prev_x * TAA_W as f32).floor() as i32).clamp(0, (TAA_W - 1) as i32) as u32;
            let py =
                ((uv_prev_y * TAA_H as f32).floor() as i32).clamp(0, (TAA_H - 1) as i32) as u32;
            let p_idx = (py * TAA_W + px) as usize;
            let disoccluded = oob || (curr_depth[idx] - prev_depth[p_idx]).abs() > 0.10;
            let hist_raw = [
                prev_color[p_idx][0] as f32 / 255.0,
                prev_color[p_idx][1] as f32 / 255.0,
                prev_color[p_idx][2] as f32 / 255.0,
            ];
            let mut final_rgb = [0.0f32; 3];
            for ch in 0..3 {
                let hist_clamped = hist_raw[ch].clamp(bmin[ch], bmax[ch]);
                final_rgb[ch] = if disoccluded {
                    c[ch]
                } else {
                    hist_clamped + (c[ch] - hist_clamped) * 0.25
                };
            }
            out[idx] = [
                quantize_unorm8(final_rgb[0]),
                quantize_unorm8(final_rgb[1]),
                quantize_unorm8(final_rgb[2]),
                255,
            ];
        }
    }
    out
}

#[test]
fn entry805_halfres_bilateral_upsample_and_mv_disocclusion_taa_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("halfres_bilateral_taa") else {
        return;
    };

    let bilateral_cs_hlsl = r#"
Texture2D<float>   gCurrDepth  : register(t0);
Texture2D<float>   gHalfAo     : register(t1);
Texture2D<float>   gHalfDepth  : register(t2);
RWTexture2D<float> gUpsampled  : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= 64u || y >= 64u) {
        return;
    }
    float d_full = gCurrDepth.Load(int3(int(x), int(y), 0));
    float2 hf = (float2(float(x), float(y)) + 0.5) * 0.5 - 0.5;
    int ix0 = clamp(int(floor(hf.x)), 0, 31);
    int iy0 = clamp(int(floor(hf.y)), 0, 31);
    int ix1 = min(ix0 + 1, 31);
    int iy1 = min(iy0 + 1, 31);
    float fx = saturate(hf.x - floor(hf.x));
    float fy = saturate(hf.y - floor(hf.y));

    float ws0 = (1.0 - fx) * (1.0 - fy);
    float ws1 = fx * (1.0 - fy);
    float ws2 = (1.0 - fx) * fy;
    float ws3 = fx * fy;

    float d0 = gHalfDepth.Load(int3(ix0, iy0, 0));
    float d1 = gHalfDepth.Load(int3(ix1, iy0, 0));
    float d2 = gHalfDepth.Load(int3(ix0, iy1, 0));
    float d3 = gHalfDepth.Load(int3(ix1, iy1, 0));

    float w0 = ws0 * exp(-abs(d_full - d0) * 40.0);
    float w1 = ws1 * exp(-abs(d_full - d1) * 40.0);
    float w2 = ws2 * exp(-abs(d_full - d2) * 40.0);
    float w3 = ws3 * exp(-abs(d_full - d3) * 40.0);

    float v0 = gHalfAo.Load(int3(ix0, iy0, 0));
    float v1 = gHalfAo.Load(int3(ix1, iy0, 0));
    float v2 = gHalfAo.Load(int3(ix0, iy1, 0));
    float v3 = gHalfAo.Load(int3(ix1, iy1, 0));

    float sum_v = v0 * w0 + v1 * w1 + v2 * w2 + v3 * w3;
    float sum_w = max(w0 + w1 + w2 + w3, 1e-6);
    gUpsampled[uint2(x, y)] = sum_v / sum_w;
}
"#;

    let taa_cs_hlsl = r#"
Texture2D<float4>   gCurrColor   : register(t0);
Texture2D<float>    gUpsampledAo : register(t1);
Texture2D<float>    gCurrDepth   : register(t2);
Texture2D<float2>   gMotionVec   : register(t3);
Texture2D<float4>   gPrevColor   : register(t4);
Texture2D<float>    gPrevDepth   : register(t5);
SamplerState        gLinSamp     : register(s0);
RWTexture2D<float4> gTaaOut      : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= 64u || y >= 64u) {
        return;
    }
    int ix = int(x);
    int iy = int(y);

    float3 curr_lit = gCurrColor.Load(int3(ix, iy, 0)).rgb * gUpsampledAo.Load(int3(ix, iy, 0));
    float3 bmin = float3(1e9, 1e9, 1e9);
    float3 bmax = float3(-1e9, -1e9, -1e9);
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = clamp(ix + dx, 0, 63);
            int ny = clamp(iy + dy, 0, 63);
            float3 nc = gCurrColor.Load(int3(nx, ny, 0)).rgb * gUpsampledAo.Load(int3(nx, ny, 0));
            bmin = min(bmin, nc);
            bmax = max(bmax, nc);
        }
    }

    float2 mv = gMotionVec.Load(int3(ix, iy, 0)).xy;
    float2 uv_prev = (float2(float(x), float(y)) + 0.5) / 64.0 + mv;
    bool oob = (uv_prev.x < 0.0 || uv_prev.x > 1.0 || uv_prev.y < 0.0 || uv_prev.y > 1.0);
    int px = clamp(int(floor(uv_prev.x * 64.0)), 0, 63);
    int py = clamp(int(floor(uv_prev.y * 64.0)), 0, 63);

    float d_curr = gCurrDepth.Load(int3(ix, iy, 0));
    float d_prev = gPrevDepth.Load(int3(px, py, 0));
    bool disoccluded = oob || (abs(d_curr - d_prev) > 0.10);

    float3 hist_raw = gPrevColor.SampleLevel(gLinSamp, uv_prev, 0.0).rgb;
    float3 hist_clamped = clamp(hist_raw, bmin, bmax);
    float3 out_rgb = disoccluded ? curr_lit : lerp(hist_clamped, curr_lit, 0.25);
    gTaaOut[uint2(x, y)] = float4(saturate(out_rgb), 1.0);
}
"#;

    let (bilat_spv, bilat_bindings) = compile_hlsl_stage(
        "entry805_bilateral_cs.hlsl",
        bilateral_cs_hlsl,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (taa_spv, taa_bindings) = compile_hlsl_stage(
        "entry805_taa_cs.hlsl",
        taa_cs_hlsl,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );

    const PSO_BILAT_ID: u64 = 805_001;
    const PSO_TAA_ID: u64 = 805_002;
    let compute_psos = vec![
        D3d12ExecComputePsoSpec {
            id: PSO_BILAT_ID,
            cs_spirv: bilat_spv,
            bindings: bilat_bindings.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_TAA_ID,
            cs_spirv: taa_spv,
            bindings: taa_bindings.clone(),
        },
    ];

    // Synthesize CPU input arrays.
    let mut curr_depth = vec![0.0f32; (TAA_W * TAA_H) as usize];
    let mut prev_depth = vec![0.0f32; (TAA_W * TAA_H) as usize];
    let mut curr_color = vec![[0u8; 4]; (TAA_W * TAA_H) as usize];
    let mut half_ao = vec![0.0f32; (TAA_HW * TAA_HH) as usize];
    let mut half_depth = vec![0.0f32; (TAA_HW * TAA_HH) as usize];

    for hy in 0..TAA_HH {
        for hx in 0..TAA_HW {
            let idx = (hy * TAA_HW + hx) as usize;
            half_ao[idx] = synth_half_ao(hx, hy);
            half_depth[idx] = synth_half_depth(hx, hy);
        }
    }
    for y in 0..TAA_H {
        for x in 0..TAA_W {
            let idx = (y * TAA_W + x) as usize;
            curr_depth[idx] = if in_curr_fg(x, y) { FG_DEPTH } else { BG_DEPTH };
            prev_depth[idx] = if in_prev_fg(x, y) { FG_DEPTH } else { BG_DEPTH };
            curr_color[idx] = synth_curr_color_u8(x, y);
        }
    }
    let cpu_upsampled_ao = cpu_bilateral_upsample(&curr_depth, &half_ao, &half_depth);

    // Synthesize prev_color: previous-frame lit color with moving foreground, ghost-prone red on
    // disoccluded strip, slight temporal offset on moving fg, and bright outlier patch at (4..8,4..8).
    let mut prev_color = vec![[0u8; 4]; (TAA_W * TAA_H) as usize];
    for y in 0..TAA_H {
        for x in 0..TAA_W {
            let idx = (y * TAA_W + x) as usize;
            if in_outlier_patch(x, y) {
                prev_color[idx] = [255, 255, 255, 255];
            } else if in_prev_fg(x, y) {
                // Previous foreground box at (x, y) corresponds to current (x + 6, y).
                let cx = x + 6;
                let c_idx = (y * TAA_W + cx) as usize;
                let ao = cpu_upsampled_ao[c_idx];
                let r = (curr_color[c_idx][0] as f32 / 255.0) * ao + 0.05;
                let g = (curr_color[c_idx][1] as f32 / 255.0) * ao - 0.03;
                let b = (curr_color[c_idx][2] as f32 / 255.0) * ao + 0.02;
                prev_color[idx] = [
                    quantize_unorm8(r),
                    quantize_unorm8(g),
                    quantize_unorm8(b),
                    255,
                ];
            } else {
                let ao = cpu_upsampled_ao[idx];
                let r = (curr_color[idx][0] as f32 / 255.0) * ao;
                let g = (curr_color[idx][1] as f32 / 255.0) * ao + 0.03;
                let b = (curr_color[idx][2] as f32 / 255.0) * ao;
                prev_color[idx] = [
                    quantize_unorm8(r),
                    quantize_unorm8(g),
                    quantize_unorm8(b),
                    255,
                ];
            }
        }
    }
    let cpu_taa = cpu_taa_resolve(
        &curr_color,
        &cpu_upsampled_ao,
        &curr_depth,
        &prev_color,
        &prev_depth,
    );

    // Pack upload buffers with 256-byte aligned row pitches.
    let full_pitch = aligned_pitch(TAA_W * 4);
    let half_pitch = aligned_pitch(TAA_HW * 4);
    let full_bytes = (full_pitch * TAA_H) as u64;
    let half_bytes = (half_pitch * TAA_HH) as u64;

    let mut curr_depth_upload = vec![0u8; full_bytes as usize];
    let mut prev_depth_upload = vec![0u8; full_bytes as usize];
    let mut curr_color_upload = vec![0u8; full_bytes as usize];
    let mut prev_color_upload = vec![0u8; full_bytes as usize];
    let mut mv_upload = vec![0u8; full_bytes as usize];
    for y in 0..TAA_H {
        for x in 0..TAA_W {
            let idx = (y * TAA_W + x) as usize;
            let off = (y * full_pitch + x * 4) as usize;
            curr_depth_upload[off..off + 4].copy_from_slice(&curr_depth[idx].to_le_bytes());
            prev_depth_upload[off..off + 4].copy_from_slice(&prev_depth[idx].to_le_bytes());
            curr_color_upload[off..off + 4].copy_from_slice(&curr_color[idx]);
            prev_color_upload[off..off + 4].copy_from_slice(&prev_color[idx]);
            let mv_x_bits = f32_to_f16_bits(if in_curr_fg(x, y) { FG_MV_X } else { 0.0 });
            let mv_y_bits = f32_to_f16_bits(0.0);
            mv_upload[off..off + 2].copy_from_slice(&mv_x_bits.to_le_bytes());
            mv_upload[off + 2..off + 4].copy_from_slice(&mv_y_bits.to_le_bytes());
        }
    }

    let mut half_ao_upload = vec![0u8; half_bytes as usize];
    let mut half_depth_upload = vec![0u8; half_bytes as usize];
    for hy in 0..TAA_HH {
        for hx in 0..TAA_HW {
            let idx = (hy * TAA_HW + hx) as usize;
            let off = (hy * half_pitch + hx * 4) as usize;
            half_ao_upload[off..off + 4].copy_from_slice(&half_ao[idx].to_le_bytes());
            half_depth_upload[off..off + 4].copy_from_slice(&half_depth[idx].to_le_bytes());
        }
    }

    // Resource IDs.
    const UP_CURR_DEPTH_ID: u64 = 805_101;
    const UP_PREV_DEPTH_ID: u64 = 805_102;
    const UP_CURR_COLOR_ID: u64 = 805_103;
    const UP_PREV_COLOR_ID: u64 = 805_104;
    const UP_MV_ID: u64 = 805_105;
    const UP_HALF_AO_ID: u64 = 805_106;
    const UP_HALF_DEPTH_ID: u64 = 805_107;

    const TEX_CURR_DEPTH_ID: u64 = 805_111;
    const TEX_PREV_DEPTH_ID: u64 = 805_112;
    const TEX_CURR_COLOR_ID: u64 = 805_113;
    const TEX_PREV_COLOR_ID: u64 = 805_114;
    const TEX_MV_ID: u64 = 805_115;
    const TEX_HALF_AO_ID: u64 = 805_116;
    const TEX_HALF_DEPTH_ID: u64 = 805_117;
    const TEX_UPSAMPLED_AO_ID: u64 = 805_118;
    const TEX_TAA_OUT_ID: u64 = 805_119;

    const RB_UPSAMPLED_AO_ID: u64 = 805_120;
    const RB_TAA_OUT_ID: u64 = 805_121;

    let resources = vec![
        make_buffer_spec(UP_CURR_DEPTH_ID, full_bytes, true, false),
        make_buffer_spec(UP_PREV_DEPTH_ID, full_bytes, true, false),
        make_buffer_spec(UP_CURR_COLOR_ID, full_bytes, true, false),
        make_buffer_spec(UP_PREV_COLOR_ID, full_bytes, true, false),
        make_buffer_spec(UP_MV_ID, full_bytes, true, false),
        make_buffer_spec(UP_HALF_AO_ID, half_bytes, true, false),
        make_buffer_spec(UP_HALF_DEPTH_ID, half_bytes, true, false),
        make_tex2d_spec(
            TEX_CURR_DEPTH_ID,
            TAA_W,
            TAA_H,
            1,
            DXGI_FORMAT_R32_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_PREV_DEPTH_ID,
            TAA_W,
            TAA_H,
            1,
            DXGI_FORMAT_R32_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_CURR_COLOR_ID,
            TAA_W,
            TAA_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_PREV_COLOR_ID,
            TAA_W,
            TAA_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_MV_ID,
            TAA_W,
            TAA_H,
            1,
            DXGI_FORMAT_R16G16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_HALF_AO_ID,
            TAA_HW,
            TAA_HH,
            1,
            DXGI_FORMAT_R32_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_HALF_DEPTH_ID,
            TAA_HW,
            TAA_HH,
            1,
            DXGI_FORMAT_R32_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_UPSAMPLED_AO_ID,
            TAA_W,
            TAA_H,
            1,
            DXGI_FORMAT_R32_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_TAA_OUT_ID,
            TAA_W,
            TAA_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_buffer_spec(RB_UPSAMPLED_AO_ID, full_bytes, false, true),
        make_buffer_spec(RB_TAA_OUT_ID, full_bytes, false, true),
    ];
    let res_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    let uploads = [
        (UP_CURR_DEPTH_ID, curr_depth_upload),
        (UP_PREV_DEPTH_ID, prev_depth_upload),
        (UP_CURR_COLOR_ID, curr_color_upload),
        (UP_PREV_COLOR_ID, prev_color_upload),
        (UP_MV_ID, mv_upload),
        (UP_HALF_AO_ID, half_ao_upload),
        (UP_HALF_DEPTH_ID, half_depth_upload),
    ];

    let bilat_t0 = find_binding(&bilat_bindings, &[1], 0);
    let bilat_t1 = find_binding(&bilat_bindings, &[1], 1);
    let bilat_t2 = find_binding(&bilat_bindings, &[1], 2);
    let bilat_u0 = find_binding(&bilat_bindings, &[10], 0);

    let taa_t0 = find_binding(&taa_bindings, &[1], 0);
    let taa_t1 = find_binding(&taa_bindings, &[1], 1);
    let taa_t2 = find_binding(&taa_bindings, &[1], 2);
    let taa_t3 = find_binding(&taa_bindings, &[1], 3);
    let taa_t4 = find_binding(&taa_bindings, &[1], 4);
    let taa_t5 = find_binding(&taa_bindings, &[1], 5);
    let taa_s0 = find_binding(&taa_bindings, &[3], 0);
    let taa_u0 = find_binding(&taa_bindings, &[10], 0);

    let mut commands = Vec::new();
    for (src_buf, dst_tex, w, h, pitch) in [
        (
            UP_CURR_DEPTH_ID,
            TEX_CURR_DEPTH_ID,
            TAA_W,
            TAA_H,
            full_pitch,
        ),
        (
            UP_PREV_DEPTH_ID,
            TEX_PREV_DEPTH_ID,
            TAA_W,
            TAA_H,
            full_pitch,
        ),
        (
            UP_CURR_COLOR_ID,
            TEX_CURR_COLOR_ID,
            TAA_W,
            TAA_H,
            full_pitch,
        ),
        (
            UP_PREV_COLOR_ID,
            TEX_PREV_COLOR_ID,
            TAA_W,
            TAA_H,
            full_pitch,
        ),
        (UP_MV_ID, TEX_MV_ID, TAA_W, TAA_H, full_pitch),
        (UP_HALF_AO_ID, TEX_HALF_AO_ID, TAA_HW, TAA_HH, half_pitch),
        (
            UP_HALF_DEPTH_ID,
            TEX_HALF_DEPTH_ID,
            TAA_HW,
            TAA_HH,
            half_pitch,
        ),
    ] {
        commands.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: dst_tex,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: src_buf,
            src_offset: 0,
            row_pitch: pitch,
            width: w,
            height: h,
            depth: 1,
        });
        commands.push(barrier_cmd(
            dst_tex,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ));
    }

    // Pass 1: Half-res 32x32 -> 64x64 depth-aware 2x2 bilateral upsample.
    commands.push(D3d12ExecCommand::Dispatch {
        pso_id: PSO_BILAT_ID,
        bindings: vec![
            tex2d_srv_slot(
                bilat_t0,
                SHADER_STAGE_COMPUTE_BIT,
                TEX_CURR_DEPTH_ID,
                DXGI_FORMAT_R32_FLOAT,
            ),
            tex2d_srv_slot(
                bilat_t1,
                SHADER_STAGE_COMPUTE_BIT,
                TEX_HALF_AO_ID,
                DXGI_FORMAT_R32_FLOAT,
            ),
            tex2d_srv_slot(
                bilat_t2,
                SHADER_STAGE_COMPUTE_BIT,
                TEX_HALF_DEPTH_ID,
                DXGI_FORMAT_R32_FLOAT,
            ),
            tex2d_uav_slot(bilat_u0, SHADER_STAGE_COMPUTE_BIT, TEX_UPSAMPLED_AO_ID),
        ],
        x: TAA_W / 8,
        y: TAA_H / 8,
        z: 1,
    });
    commands.push(barrier_cmd(
        TEX_UPSAMPLED_AO_ID,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    ));

    // Pass 2: Motion-vector reprojection + 3x3 AABB history clamp + depth-disocclusion rejection.
    commands.push(D3d12ExecCommand::Dispatch {
        pso_id: PSO_TAA_ID,
        bindings: vec![
            tex2d_srv_slot(
                taa_t0,
                SHADER_STAGE_COMPUTE_BIT,
                TEX_CURR_COLOR_ID,
                DXGI_FORMAT_R8G8B8A8_UNORM,
            ),
            tex2d_srv_slot(
                taa_t1,
                SHADER_STAGE_COMPUTE_BIT,
                TEX_UPSAMPLED_AO_ID,
                DXGI_FORMAT_R32_FLOAT,
            ),
            tex2d_srv_slot(
                taa_t2,
                SHADER_STAGE_COMPUTE_BIT,
                TEX_CURR_DEPTH_ID,
                DXGI_FORMAT_R32_FLOAT,
            ),
            tex2d_srv_slot(
                taa_t3,
                SHADER_STAGE_COMPUTE_BIT,
                TEX_MV_ID,
                DXGI_FORMAT_R16G16_FLOAT,
            ),
            tex2d_srv_slot(
                taa_t4,
                SHADER_STAGE_COMPUTE_BIT,
                TEX_PREV_COLOR_ID,
                DXGI_FORMAT_R8G8B8A8_UNORM,
            ),
            tex2d_srv_slot(
                taa_t5,
                SHADER_STAGE_COMPUTE_BIT,
                TEX_PREV_DEPTH_ID,
                DXGI_FORMAT_R32_FLOAT,
            ),
            sampler_slot(
                taa_s0,
                SHADER_STAGE_COMPUTE_BIT,
                D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            ),
            tex2d_uav_slot(taa_u0, SHADER_STAGE_COMPUTE_BIT, TEX_TAA_OUT_ID),
        ],
        x: TAA_W / 8,
        y: TAA_H / 8,
        z: 1,
    });

    // Readback both upsampled AO and final TAA output.
    commands.push(barrier_cmd(
        TEX_UPSAMPLED_AO_ID,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    commands.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RB_UPSAMPLED_AO_ID,
        dst_offset: 0,
        row_pitch: full_pitch,
        width: TAA_W,
        height: TAA_H,
        src_tex_id: TEX_UPSAMPLED_AO_ID,
        src_mip: 0,
        src_array_slice: 0,
    });
    commands.push(barrier_cmd(
        TEX_TAA_OUT_ID,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    commands.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RB_TAA_OUT_ID,
        dst_offset: 0,
        row_pitch: full_pitch,
        width: TAA_W,
        height: TAA_H,
        src_tex_id: TEX_TAA_OUT_ID,
        src_mip: 0,
        src_array_slice: 0,
    });

    let upload_slices: Vec<(u64, &[u8])> = uploads
        .iter()
        .map(|(id, data)| (*id, data.as_slice()))
        .collect();
    let batch = exec
        .execute_batch(
            &resources,
            &upload_slices,
            &[
                (RB_UPSAMPLED_AO_ID, full_bytes as usize),
                (RB_TAA_OUT_ID, full_bytes as usize),
            ],
            &[],
            &compute_psos,
            &commands,
            None,
        )
        .expect("execute_batch halfres bilateral + TAA");

    let ao_rb = find_rb(&batch.readback_buffers, RB_UPSAMPLED_AO_ID);
    let taa_rb = find_rb(&batch.readback_buffers, RB_TAA_OUT_ID);

    // Verify depth-cliff preservation on upsampled AO.
    let mut max_ao_err = 0.0f32;
    let mut min_fg_edge_ao = 1.0f32;
    let mut max_bg_edge_ao = 0.0f32;
    for y in 0..TAA_H {
        for x in 0..TAA_W {
            let off = (y * full_pitch + x * 4) as usize;
            let got = read_f32(ao_rb, off);
            let exp = cpu_upsampled_ao[(y * TAA_W + x) as usize];
            max_ao_err = max_ao_err.max((got - exp).abs());
            if x == FG_X0 && (FG_Y0..FG_Y1).contains(&y) {
                min_fg_edge_ao = min_fg_edge_ao.min(got);
            }
            if x == FG_X0 - 1 && (FG_Y0..FG_Y1).contains(&y) {
                max_bg_edge_ao = max_bg_edge_ao.max(got);
            }
        }
    }
    assert!(
        max_ao_err < 1e-4,
        "bilateral upsample AO mismatch: max_ao_err={max_ao_err}"
    );
    assert!(
        min_fg_edge_ao >= 0.88 && max_bg_edge_ao <= 0.35,
        "depth cliff bleed detected: min_fg_edge_ao={min_fg_edge_ao:.4} max_bg_edge_ao={max_bg_edge_ao:.4}"
    );

    // Verify 4096/4096 TAA pixels, zero ghosting on disoccluded strip, and active outlier clamp.
    let mut exact = 0u32;
    let mut max_lsb_err = 0u8;
    let mut disoccl_checked = 0u32;
    let mut outlier_clamped = 0u32;
    for y in 0..TAA_H {
        for x in 0..TAA_W {
            let got = read_rgba8(taa_rb, full_pitch, x, y);
            let exp = cpu_taa[(y * TAA_W + x) as usize];
            let err = got
                .iter()
                .zip(exp.iter())
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            if err == 0 {
                exact += 1;
            }
            max_lsb_err = max_lsb_err.max(err);
            assert!(
                err <= 1,
                "TAA pixel ({x},{y}) mismatch: got={got:?} exp={exp:?} err={err}"
            );
            if in_disoccluded(x, y) {
                disoccl_checked += 1;
                // Background is cool blue (B > R); foreground ghost would make R > B.
                assert!(
                    got[2] > got[0] + 20,
                    "ghosting detected on disoccluded pixel ({x},{y}): got={got:?}"
                );
            }
            if in_outlier_patch(x, y) {
                outlier_clamped += 1;
                // Unclamped white outlier (255,255,255) blended at 0.75 would exceed 190 in R.
                assert!(
                    got[0] < 80,
                    "3x3 AABB clamp failed on outlier pixel ({x},{y}): got={got:?}"
                );
            }
        }
    }
    assert_eq!(disoccl_checked, 168);
    assert_eq!(outlier_clamped, 16);

    eprintln!(
        "[entry805 PASS] halfres_bilateral_taa ({}): max_ao_err={max_ao_err:.6} cliff=[fg_min={min_fg_edge_ao:.3}, bg_max={max_bg_edge_ao:.3}] disoccl={disoccl_checked} clamped={outlier_clamped} pixels=4096/4096 exact={exact} max_lsb_err={max_lsb_err}",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &res_ids, "halfres_bilateral_taa");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Dual-Quaternion Compute Skinning + Multi-Draw ExecuteIndirect
// ============================================================================

const SKIN_W: u32 = 64;
const SKIN_H: u32 = 64;
const NUM_MESHES: u32 = 8;
const VERTS_PER_MESH: u32 = 16;
const TOTAL_VERTS: u32 = NUM_MESHES * VERTS_PER_MESH; // 128
const BONES_PER_MESH: u32 = 4;
const INDICES_PER_MESH: u32 = 72; // 3 segments * 4 faces * 2 tris * 3 indices

fn v3_add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn v3_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn v3_scale(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn v3_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn v3_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn v3_norm(a: [f32; 3]) -> [f32; 3] {
    let l = v3_dot(a, a).sqrt().max(1e-8);
    [a[0] / l, a[1] / l, a[2] / l]
}

fn q_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let av = [a[0], a[1], a[2]];
    let bv = [b[0], b[1], b[2]];
    let cr = v3_cross(av, bv);
    [
        a[3] * b[0] + b[3] * a[0] + cr[0],
        a[3] * b[1] + b[3] * a[1] + cr[1],
        a[3] * b[2] + b[3] * a[2] + cr[2],
        a[3] * b[3] - v3_dot(av, bv),
    ]
}

fn q_from_axis_angle(axis: [f32; 3], angle: f32) -> [f32; 4] {
    let n = v3_norm(axis);
    let half = angle * 0.5;
    let s = half.sin();
    let c = half.cos();
    [n[0] * s, n[1] * s, n[2] * s, c]
}

fn make_dual_quat(rot: [f32; 4], trans: [f32; 3], flip_hemisphere: bool) -> ([f32; 4], [f32; 4]) {
    let tq = [trans[0], trans[1], trans[2], 0.0];
    let prod = q_mul(tq, rot);
    let dual = [prod[0] * 0.5, prod[1] * 0.5, prod[2] * 0.5, prod[3] * 0.5];
    if flip_hemisphere {
        (
            [-rot[0], -rot[1], -rot[2], -rot[3]],
            [-dual[0], -dual[1], -dual[2], -dual[3]],
        )
    } else {
        (rot, dual)
    }
}

fn dq_skin_vertex(
    pos: [f32; 3],
    nrm: [f32; 3],
    weights: [f32; 4],
    bones: &[([f32; 4], [f32; 4]); 4],
) -> ([f32; 3], [f32; 3]) {
    let r0 = bones[0].0;
    let mut br = [0.0f32; 4];
    let mut bd = [0.0f32; 4];
    for k in 0..4 {
        let mut w = weights[k];
        let rk = bones[k].0;
        let dk = bones[k].1;
        let dp = r0[0] * rk[0] + r0[1] * rk[1] + r0[2] * rk[2] + r0[3] * rk[3];
        if dp < 0.0 {
            w = -w;
        }
        for c in 0..4 {
            br[c] += rk[c] * w;
            bd[c] += dk[c] * w;
        }
    }
    let inv_len = 1.0 / (br[0] * br[0] + br[1] * br[1] + br[2] * br[2] + br[3] * br[3]).sqrt();
    let qr = [
        br[0] * inv_len,
        br[1] * inv_len,
        br[2] * inv_len,
        br[3] * inv_len,
    ];
    let qd = [
        bd[0] * inv_len,
        bd[1] * inv_len,
        bd[2] * inv_len,
        bd[3] * inv_len,
    ];
    let qrv = [qr[0], qr[1], qr[2]];
    let qdv = [qd[0], qd[1], qd[2]];
    let trans = v3_scale(
        v3_add(
            v3_sub(v3_scale(qdv, qr[3]), v3_scale(qrv, qd[3])),
            v3_cross(qrv, qdv),
        ),
        2.0,
    );
    let p_rot = v3_add(
        pos,
        v3_scale(
            v3_cross(qrv, v3_add(v3_cross(qrv, pos), v3_scale(pos, qr[3]))),
            2.0,
        ),
    );
    let n_rot = v3_norm(v3_add(
        nrm,
        v3_scale(
            v3_cross(qrv, v3_add(v3_cross(qrv, nrm), v3_scale(nrm, qr[3]))),
            2.0,
        ),
    ));
    (v3_add(p_rot, trans), n_rot)
}

fn mesh_palette_color(mesh_id: u32) -> [f32; 3] {
    match mesh_id {
        0 => [0.90, 0.25, 0.22],
        1 => [0.22, 0.80, 0.35],
        2 => [0.22, 0.48, 0.92],
        3 => [0.92, 0.76, 0.20],
        4 => [0.85, 0.28, 0.82],
        5 => [0.20, 0.82, 0.85],
        6 => [0.94, 0.52, 0.18],
        _ => [0.68, 0.62, 0.94],
    }
}

type SkinSceneData = (
    Vec<[f32; 3]>,
    Vec<[f32; 3]>,
    Vec<[f32; 4]>,
    Vec<([f32; 4], [f32; 4])>,
    Vec<u32>,
);

fn build_skin_scene() -> SkinSceneData {
    let ring_y = [-0.22f32, -0.073, 0.073, 0.22];
    let ring_w = [
        [0.75f32, 0.15, 0.07, 0.03],
        [0.20, 0.55, 0.18, 0.07],
        [0.07, 0.18, 0.55, 0.20],
        [0.03, 0.07, 0.15, 0.75],
    ];
    let half_w = 0.095f32;
    let corners = [
        ([-half_w, -half_w], [-0.70710677f32, -0.70710677]),
        ([half_w, -half_w], [0.70710677, -0.70710677]),
        ([half_w, half_w], [0.70710677, 0.70710677]),
        ([-half_w, half_w], [-0.70710677, 0.70710677]),
    ];

    let mut base_pos = Vec::with_capacity(VERTS_PER_MESH as usize);
    let mut base_nrm = Vec::with_capacity(VERTS_PER_MESH as usize);
    let mut base_w = Vec::with_capacity(VERTS_PER_MESH as usize);
    for r in 0..4 {
        for &(xz, nxz) in &corners {
            base_pos.push([xz[0], ring_y[r], xz[1]]);
            base_nrm.push([nxz[0], 0.0, nxz[1]]);
            base_w.push(ring_w[r]);
        }
    }

    let mut indices = Vec::with_capacity(INDICES_PER_MESH as usize);
    for seg in 0..3u32 {
        let r0 = seg * 4;
        let r1 = (seg + 1) * 4;
        for c in 0..4u32 {
            let cn = (c + 1) % 4;
            let a = r0 + c;
            let b = r0 + cn;
            let d = r1 + cn;
            let e = r1 + c;
            indices.extend_from_slice(&[a, b, d, a, d, e]);
        }
    }

    let mut bone_dqs = Vec::with_capacity((NUM_MESHES * BONES_PER_MESH) as usize);
    for m in 0..NUM_MESHES {
        let col = (m % 4) as f32;
        let row = (m / 4) as f32;
        let cx = -0.69 + col * 0.46;
        let cy = 0.46 - row * 0.92;
        let base_yaw = 0.35 + (m as f32) * 0.22;
        let base_pitch = -0.25 + (row - 0.5) * 0.20;
        for b in 0..BONES_PER_MESH {
            let bf = b as f32;
            let bend_z = ((m as f32 - 3.5) * 0.09) * (bf - 1.5);
            let twist_y = base_yaw + bf * 0.14;
            let qz = q_from_axis_angle([0.0, 0.0, 1.0], bend_z);
            let qy = q_from_axis_angle([0.0, 1.0, 0.0], twist_y);
            let qx = q_from_axis_angle([1.0, 0.0, 0.0], base_pitch);
            let q = q_mul(qz, q_mul(qy, qx));
            let tx = cx + bend_z * 0.05;
            let ty = cy + (bf - 1.5) * 0.015;
            let tz = 0.50 + ((m % 2) as f32 - 0.5) * 0.04;
            // Intentionally flip hemisphere on bone 2 of odd meshes to test antipodality handling.
            let flip = (m % 2 == 1) && (b == 2);
            bone_dqs.push(make_dual_quat(q, [tx, ty, tz], flip));
        }
    }

    (base_pos, base_nrm, base_w, bone_dqs, indices)
}

fn cpu_rasterize_skinned_meshes(
    skinned_pos: &[[f32; 3]],
    skinned_nrm: &[[f32; 3]],
    indices: &[u32],
) -> Vec<[u8; 4]> {
    let bg = [
        quantize_unorm8(0.06),
        quantize_unorm8(0.08),
        quantize_unorm8(0.12),
        255,
    ];
    let mut color = vec![bg; (SKIN_W * SKIN_H) as usize];
    let mut depth = vec![1.0f32; (SKIN_W * SKIN_H) as usize];
    let light_dir = v3_norm([0.35, 0.55, -0.75]);

    for m in 0..NUM_MESHES {
        let base_v = (m * VERTS_PER_MESH) as usize;
        let albedo = mesh_palette_color(m);
        for tri in indices.chunks_exact(3) {
            let v0 = skinned_pos[base_v + tri[0] as usize];
            let v1 = skinned_pos[base_v + tri[1] as usize];
            let v2 = skinned_pos[base_v + tri[2] as usize];
            let n0 = skinned_nrm[base_v + tri[0] as usize];
            let n1 = skinned_nrm[base_v + tri[1] as usize];
            let n2 = skinned_nrm[base_v + tri[2] as usize];

            let to_screen = |p: [f32; 3]| -> [f32; 3] {
                [
                    (p[0] * 0.5 + 0.5) * SKIN_W as f32,
                    (0.5 - p[1] * 0.5) * SKIN_H as f32,
                    p[2],
                ]
            };
            let s0 = to_screen(v0);
            let s1 = to_screen(v1);
            let s2 = to_screen(v2);

            let area = (s1[0] - s0[0]) * (s2[1] - s0[1]) - (s1[1] - s0[1]) * (s2[0] - s0[0]);
            if area.abs() < 1e-6 {
                continue;
            }
            let sign = if area > 0.0 { 1.0 } else { -1.0 };
            let min_x = s0[0].min(s1[0]).min(s2[0]).floor().max(0.0) as u32;
            let max_x = s0[0].max(s1[0]).max(s2[0]).ceil().min((SKIN_W - 1) as f32) as u32;
            let min_y = s0[1].min(s1[1]).min(s2[1]).floor().max(0.0) as u32;
            let max_y = s0[1].max(s1[1]).max(s2[1]).ceil().min((SKIN_H - 1) as f32) as u32;

            for y in min_y..=max_y {
                for x in min_x..=max_x {
                    let px = x as f32 + 0.5;
                    let py = y as f32 + 0.5;
                    let e0 =
                        ((s2[0] - s1[0]) * (py - s1[1]) - (s2[1] - s1[1]) * (px - s1[0])) * sign;
                    let e1 =
                        ((s0[0] - s2[0]) * (py - s2[1]) - (s0[1] - s2[1]) * (px - s2[0])) * sign;
                    let e2 =
                        ((s1[0] - s0[0]) * (py - s0[1]) - (s1[1] - s0[1]) * (px - s0[0])) * sign;
                    if e0 >= 0.0 && e1 >= 0.0 && e2 >= 0.0 {
                        let inv_a = 1.0 / area.abs();
                        let w0 = e0 * inv_a;
                        let w1 = e1 * inv_a;
                        let w2 = e2 * inv_a;
                        let z = w0 * s0[2] + w1 * s1[2] + w2 * s2[2];
                        let idx = (y * SKIN_W + x) as usize;
                        if z >= 0.0 && z < depth[idx] {
                            depth[idx] = z;
                            let n = v3_norm([
                                w0 * n0[0] + w1 * n1[0] + w2 * n2[0],
                                w0 * n0[1] + w1 * n1[1] + w2 * n2[1],
                                w0 * n0[2] + w1 * n1[2] + w2 * n2[2],
                            ]);
                            let ndotl = v3_dot(n, light_dir).abs();
                            let shade = 0.25 + 0.75 * ndotl;
                            color[idx] = [
                                quantize_unorm8(albedo[0] * shade),
                                quantize_unorm8(albedo[1] * shade),
                                quantize_unorm8(albedo[2] * shade),
                                255,
                            ];
                        }
                    }
                }
            }
        }
    }
    color
}

#[test]
fn entry805_dual_quat_compute_skinning_and_multidraw_indirect_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("dq_skin_multidraw_indirect") else {
        return;
    };

    let skin_cs_hlsl = r#"
struct BaseVertex {
    float4 pos;
    float4 nrm;
    float4 weights;
};

struct DualQuat {
    float4 q_real;
    float4 q_dual;
};

struct SkinnedVertex {
    float4 pos_mesh;
    float4 nrm_pad;
};

struct DrawIndexedArgs {
    uint index_count;
    uint instance_count;
    uint first_index;
    int  vertex_offset;
    uint first_instance;
};

StructuredBuffer<BaseVertex>        gBaseVerts    : register(t0);
StructuredBuffer<DualQuat>          gBones        : register(t1);
RWStructuredBuffer<SkinnedVertex>   gSkinnedVb    : register(u0);
RWStructuredBuffer<DrawIndexedArgs> gIndirectArgs : register(u1);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint gidx = tid.x;
    if (gidx < 128u) {
        uint mesh_id = gidx / 16u;
        uint local_v = gidx % 16u;
        BaseVertex bv = gBaseVerts[local_v];
        uint bbase = mesh_id * 4u;

        DualQuat dq0 = gBones[bbase + 0u];
        DualQuat dq1 = gBones[bbase + 1u];
        DualQuat dq2 = gBones[bbase + 2u];
        DualQuat dq3 = gBones[bbase + 3u];

        float w0 = bv.weights.x;
        float w1 = (dot(dq0.q_real, dq1.q_real) < 0.0) ? -bv.weights.y : bv.weights.y;
        float w2 = (dot(dq0.q_real, dq2.q_real) < 0.0) ? -bv.weights.z : bv.weights.z;
        float w3 = (dot(dq0.q_real, dq3.q_real) < 0.0) ? -bv.weights.w : bv.weights.w;

        float4 br = dq0.q_real * w0 + dq1.q_real * w1 + dq2.q_real * w2 + dq3.q_real * w3;
        float4 bd = dq0.q_dual * w0 + dq1.q_dual * w1 + dq2.q_dual * w2 + dq3.q_dual * w3;
        float inv_len = rsqrt(dot(br, br));
        float4 qr = br * inv_len;
        float4 qd = bd * inv_len;

        float3 trans = 2.0 * (qr.w * qd.xyz - qd.w * qr.xyz + cross(qr.xyz, qd.xyz));
        float3 p = bv.pos.xyz;
        float3 n = bv.nrm.xyz;
        float3 p_rot = p + 2.0 * cross(qr.xyz, cross(qr.xyz, p) + qr.w * p);
        float3 n_rot = normalize(n + 2.0 * cross(qr.xyz, cross(qr.xyz, n) + qr.w * n));

        SkinnedVertex sv;
        sv.pos_mesh = float4(p_rot + trans, float(mesh_id));
        sv.nrm_pad = float4(n_rot, 1.0);
        gSkinnedVb[gidx] = sv;
    }

    if (gidx < 8u) {
        DrawIndexedArgs cmd;
        cmd.index_count = 72u;
        cmd.instance_count = 1u;
        cmd.first_index = 0u;
        cmd.vertex_offset = int(gidx * 16u);
        cmd.first_instance = 0u;
        gIndirectArgs[gidx] = cmd;
    }
}
"#;

    let skin_vs_hlsl = r#"
struct VSIn {
    float4 pos_mesh : POSITION;
    float4 nrm_pad  : NORMAL;
};

struct VSOut {
    float4 pos      : SV_Position;
    float3 nrm      : TEXCOORD0;
    float  mesh_id  : TEXCOORD1;
};

VSOut main(VSIn v) {
    VSOut o;
    o.pos = float4(v.pos_mesh.xyz, 1.0);
    o.nrm = v.nrm_pad.xyz;
    o.mesh_id = v.pos_mesh.w;
    return o;
}
"#;

    let skin_ps_hlsl = r#"
struct PSIn {
    float4 pos     : SV_Position;
    float3 nrm     : TEXCOORD0;
    float  mesh_id : TEXCOORD1;
};

float4 main(PSIn i) : SV_Target0 {
    uint mid = uint(i.mesh_id + 0.5);
    float3 albedo = float3(0.68, 0.62, 0.94);
    if (mid == 0u)      albedo = float3(0.90, 0.25, 0.22);
    else if (mid == 1u) albedo = float3(0.22, 0.80, 0.35);
    else if (mid == 2u) albedo = float3(0.22, 0.48, 0.92);
    else if (mid == 3u) albedo = float3(0.92, 0.76, 0.20);
    else if (mid == 4u) albedo = float3(0.85, 0.28, 0.82);
    else if (mid == 5u) albedo = float3(0.20, 0.82, 0.85);
    else if (mid == 6u) albedo = float3(0.94, 0.52, 0.18);

    float3 light_dir = normalize(float3(0.35, 0.55, -0.75));
    float ndotl = abs(dot(normalize(i.nrm), light_dir));
    float shade = 0.25 + 0.75 * ndotl;
    return float4(saturate(albedo * shade), 1.0);
}
"#;

    let (skin_cs_spv, skin_cs_bindings) = compile_hlsl_stage(
        "entry805_dq_skin_cs.hlsl",
        skin_cs_hlsl,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (skin_vs_spv, skin_vs_bindings) = compile_hlsl_stage(
        "entry805_dq_skin_vs.hlsl",
        skin_vs_hlsl,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (skin_ps_spv, skin_ps_bindings) = compile_hlsl_stage(
        "entry805_dq_skin_ps.hlsl",
        skin_ps_hlsl,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const PSO_SKIN_CS_ID: u64 = 805_201;
    const PSO_SKIN_GFX_ID: u64 = 805_202;
    let compute_psos = vec![D3d12ExecComputePsoSpec {
        id: PSO_SKIN_CS_ID,
        cs_spirv: skin_cs_spv,
        bindings: skin_cs_bindings.clone(),
    }];
    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let gfx_psos = vec![make_gfx_pso(
        PSO_SKIN_GFX_ID,
        skin_vs_spv,
        Some(skin_ps_spv),
        merge_bindings(&[&skin_vs_bindings, &skin_ps_bindings]),
        vec![("POSITION".to_string(), 0, 0), ("NORMAL".to_string(), 0, 1)],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "NORMAL".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 16,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        rtv_formats,
        1,
        DXGI_FORMAT_D32_FLOAT,
        true,
        true,
        D3D12_COMPARISON_FUNC_LESS,
    )];

    let (base_pos, base_nrm, base_w, bone_dqs, indices) = build_skin_scene();

    // CPU reference skinning + software rasterization.
    let mut cpu_skinned_pos = Vec::with_capacity(TOTAL_VERTS as usize);
    let mut cpu_skinned_nrm = Vec::with_capacity(TOTAL_VERTS as usize);
    for m in 0..NUM_MESHES as usize {
        let b4 = [
            bone_dqs[m * 4],
            bone_dqs[m * 4 + 1],
            bone_dqs[m * 4 + 2],
            bone_dqs[m * 4 + 3],
        ];
        for v in 0..VERTS_PER_MESH as usize {
            let (p, n) = dq_skin_vertex(base_pos[v], base_nrm[v], base_w[v], &b4);
            cpu_skinned_pos.push(p);
            cpu_skinned_nrm.push(n);
        }
    }
    let cpu_pixels = cpu_rasterize_skinned_meshes(&cpu_skinned_pos, &cpu_skinned_nrm, &indices);

    // Pack upload buffers.
    let mut base_verts_bytes = Vec::with_capacity((VERTS_PER_MESH * 48) as usize);
    for v in 0..VERTS_PER_MESH as usize {
        for f in [base_pos[v][0], base_pos[v][1], base_pos[v][2], 1.0] {
            base_verts_bytes.extend_from_slice(&f.to_le_bytes());
        }
        for f in [base_nrm[v][0], base_nrm[v][1], base_nrm[v][2], 0.0] {
            base_verts_bytes.extend_from_slice(&f.to_le_bytes());
        }
        for f in base_w[v] {
            base_verts_bytes.extend_from_slice(&f.to_le_bytes());
        }
    }
    let mut bones_bytes = Vec::with_capacity((NUM_MESHES * BONES_PER_MESH * 32) as usize);
    for &(qr, qd) in &bone_dqs {
        for f in qr {
            bones_bytes.extend_from_slice(&f.to_le_bytes());
        }
        for f in qd {
            bones_bytes.extend_from_slice(&f.to_le_bytes());
        }
    }
    let mut ib_bytes = Vec::with_capacity((INDICES_PER_MESH * 4) as usize);
    for &idx in &indices {
        ib_bytes.extend_from_slice(&idx.to_le_bytes());
    }

    let base_verts_size = base_verts_bytes.len() as u64;
    let bones_size = bones_bytes.len() as u64;
    let ib_size = ib_bytes.len() as u64;
    let skinned_vb_size = (TOTAL_VERTS * 32) as u64;
    let indirect_args_size = (NUM_MESHES * 20) as u64;
    let rt_pitch = aligned_pitch(SKIN_W * 4);
    let rt_rb_size = (rt_pitch * SKIN_H) as u64;

    const UP_BASE_VERTS_ID: u64 = 805_210;
    const UP_BONES_ID: u64 = 805_211;
    const UP_IB_ID: u64 = 805_212;
    const BUF_BASE_VERTS_ID: u64 = 805_213;
    const BUF_BONES_ID: u64 = 805_214;
    const BUF_IB_ID: u64 = 805_215;
    const BUF_SKINNED_VB_ID: u64 = 805_216;
    const BUF_INDIRECT_ARGS_ID: u64 = 805_217;
    const TEX_RTV_ID: u64 = 805_218;
    const TEX_DSV_ID: u64 = 805_219;
    const RB_SKINNED_VB_ID: u64 = 805_220;
    const RB_INDIRECT_ARGS_ID: u64 = 805_221;
    const RB_RTV_ID: u64 = 805_222;

    let resources = vec![
        make_buffer_spec(UP_BASE_VERTS_ID, base_verts_size, true, false),
        make_buffer_spec(UP_BONES_ID, bones_size, true, false),
        make_buffer_spec(UP_IB_ID, ib_size, true, false),
        make_buffer_spec(BUF_BASE_VERTS_ID, base_verts_size, false, false),
        make_buffer_spec(BUF_BONES_ID, bones_size, false, false),
        make_buffer_spec(BUF_IB_ID, ib_size, false, false),
        make_buffer_spec(BUF_SKINNED_VB_ID, skinned_vb_size, false, false),
        make_buffer_spec(BUF_INDIRECT_ARGS_ID, indirect_args_size, false, false),
        make_tex2d_spec(
            TEX_RTV_ID,
            SKIN_W,
            SKIN_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            TEX_DSV_ID,
            SKIN_W,
            SKIN_H,
            1,
            DXGI_FORMAT_D32_FLOAT,
            true,
            false,
        ),
        make_buffer_spec(RB_SKINNED_VB_ID, skinned_vb_size, false, true),
        make_buffer_spec(RB_INDIRECT_ARGS_ID, indirect_args_size, false, true),
        make_buffer_spec(RB_RTV_ID, rt_rb_size, false, true),
    ];
    let res_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    let uploads = [
        (UP_BASE_VERTS_ID, base_verts_bytes),
        (UP_BONES_ID, bones_bytes),
        (UP_IB_ID, ib_bytes),
    ];

    let cs_t0 = find_binding(&skin_cs_bindings, &[2], 0);
    let cs_t1 = find_binding(&skin_cs_bindings, &[2], 1);
    let cs_u0 = find_binding(&skin_cs_bindings, &[4], 0);
    let cs_u1 = find_binding(&skin_cs_bindings, &[4], 1);

    let commands = vec![
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_BASE_VERTS_ID,
            dst_offset: 0,
            src_id: UP_BASE_VERTS_ID,
            src_offset: 0,
            num_bytes: base_verts_size,
        },
        barrier_cmd(
            BUF_BASE_VERTS_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_BONES_ID,
            dst_offset: 0,
            src_id: UP_BONES_ID,
            src_offset: 0,
            num_bytes: bones_size,
        },
        barrier_cmd(
            BUF_BONES_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_IB_ID,
            dst_offset: 0,
            src_id: UP_IB_ID,
            src_offset: 0,
            num_bytes: ib_size,
        },
        barrier_cmd(
            BUF_IB_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_INDEX_BUFFER,
        ),
        // Compute Pass 1: Dual-Quaternion skinning (128 verts) + 8 indirect draw commands.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_SKIN_CS_ID,
            bindings: vec![
                buf_slot(
                    cs_t0,
                    SHADER_STAGE_COMPUTE_BIT,
                    BUF_BASE_VERTS_ID,
                    base_verts_size,
                ),
                buf_slot(cs_t1, SHADER_STAGE_COMPUTE_BIT, BUF_BONES_ID, bones_size),
                buf_slot(
                    cs_u0,
                    SHADER_STAGE_COMPUTE_BIT,
                    BUF_SKINNED_VB_ID,
                    skinned_vb_size,
                ),
                buf_slot(
                    cs_u1,
                    SHADER_STAGE_COMPUTE_BIT,
                    BUF_INDIRECT_ARGS_ID,
                    indirect_args_size,
                ),
            ],
            x: 2,
            y: 1,
            z: 1,
        },
        // Transition skinned VB and indirect argument buffer for Graphics pass.
        barrier_cmd(
            BUF_SKINNED_VB_ID,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        ),
        barrier_cmd(
            BUF_INDIRECT_ARGS_ID,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        // Graphics Pass: single DrawIndexedIndirect executing all 8 skinned meshes.
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_RTV_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.06, 0.08, 0.12, 1.0],
            rects: vec![],
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: TEX_DSV_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: TEX_RTV_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: Some(D3d12ExecRenderTarget {
                resource_id: TEX_DSV_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, SKIN_W as f32, SKIN_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, SKIN_W as i32, SKIN_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_SKINNED_VB_ID, 0, 32)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((BUF_IB_ID, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::DrawIndexedIndirect {
            pso_id: PSO_SKIN_GFX_ID,
            bindings: vec![],
            arg_buf_id: BUF_INDIRECT_ARGS_ID,
            arg_offset: 0,
            count_buf_id: None,
            count_offset: 0,
            max_count: NUM_MESHES,
            stride: 20,
        },
        // Readbacks: skinned VB, indirect args, and rendered color target.
        barrier_cmd(
            BUF_SKINNED_VB_ID,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_SKINNED_VB_ID,
            dst_offset: 0,
            src_id: BUF_SKINNED_VB_ID,
            src_offset: 0,
            num_bytes: skinned_vb_size,
        },
        barrier_cmd(
            BUF_INDIRECT_ARGS_ID,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_INDIRECT_ARGS_ID,
            dst_offset: 0,
            src_id: BUF_INDIRECT_ARGS_ID,
            src_offset: 0,
            num_bytes: indirect_args_size,
        },
        barrier_cmd(
            TEX_RTV_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_RTV_ID,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: SKIN_W,
            height: SKIN_H,
            src_tex_id: TEX_RTV_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let upload_slices: Vec<(u64, &[u8])> = uploads
        .iter()
        .map(|(id, data)| (*id, data.as_slice()))
        .collect();
    let batch = exec
        .execute_batch(
            &resources,
            &upload_slices,
            &[
                (RB_SKINNED_VB_ID, skinned_vb_size as usize),
                (RB_INDIRECT_ARGS_ID, indirect_args_size as usize),
                (RB_RTV_ID, rt_rb_size as usize),
            ],
            &gfx_psos,
            &compute_psos,
            &commands,
            None,
        )
        .expect("execute_batch dq skinning + multidraw indirect");

    // Verify 128/128 skinned vertices.
    let vb_rb = find_rb(&batch.readback_buffers, RB_SKINNED_VB_ID);
    let mut max_pos_err = 0.0f32;
    let mut max_nrm_err = 0.0f32;
    for i in 0..TOTAL_VERTS as usize {
        let base = i * 32;
        let gp = [
            read_f32(vb_rb, base),
            read_f32(vb_rb, base + 4),
            read_f32(vb_rb, base + 8),
        ];
        let gmesh = read_f32(vb_rb, base + 12);
        let gn = [
            read_f32(vb_rb, base + 16),
            read_f32(vb_rb, base + 20),
            read_f32(vb_rb, base + 24),
        ];
        let ep = cpu_skinned_pos[i];
        let en = cpu_skinned_nrm[i];
        for c in 0..3 {
            max_pos_err = max_pos_err.max((gp[c] - ep[c]).abs());
            max_nrm_err = max_nrm_err.max((gn[c] - en[c]).abs());
        }
        assert_eq!(
            gmesh as u32,
            (i as u32) / VERTS_PER_MESH,
            "mesh_id mismatch at vertex {i}"
        );
    }
    assert!(
        max_pos_err < 1e-4,
        "skinned vertex position error too large: {max_pos_err}"
    );
    assert!(
        max_nrm_err < 1e-4,
        "skinned vertex normal error too large: {max_nrm_err}"
    );

    // Verify 8/8 indirect draw commands.
    let args_rb = find_rb(&batch.readback_buffers, RB_INDIRECT_ARGS_ID);
    for m in 0..NUM_MESHES {
        let base = (m * 20) as usize;
        assert_eq!(read_u32(args_rb, base), INDICES_PER_MESH);
        assert_eq!(read_u32(args_rb, base + 4), 1);
        assert_eq!(read_u32(args_rb, base + 8), 0);
        assert_eq!(
            read_u32(args_rb, base + 12) as i32,
            (m * VERTS_PER_MESH) as i32
        );
        assert_eq!(read_u32(args_rb, base + 16), 0);
    }

    // Verify 4096/4096 rendered pixels and coverage of all 8 mesh quadrants.
    let rt_rb = find_rb(&batch.readback_buffers, RB_RTV_ID);
    let bg = [
        quantize_unorm8(0.06),
        quantize_unorm8(0.08),
        quantize_unorm8(0.12),
        255,
    ];
    let mut covered = 0u32;
    let mut exact = 0u32;
    let mut edge_snaps = 0u32;
    let mut max_interior_err = 0u8;
    let mut tile_hits = [0u32; 8];

    for y in 0..SKIN_H {
        for x in 0..SKIN_W {
            let got = read_rgba8(rt_rb, rt_pitch, x, y);
            let exp = cpu_pixels[(y * SKIN_W + x) as usize];
            if got != bg {
                covered += 1;
                let tile = ((y / 32) * 4 + (x / 16)) as usize;
                tile_hits[tile] += 1;
            }
            let diff = got
                .iter()
                .zip(exp.iter())
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            if diff == 0 {
                exact += 1;
                continue;
            }
            if diff <= 1 {
                max_interior_err = max_interior_err.max(diff);
                continue;
            }
            // Check whether this pixel lies on a silhouette/triangle edge where 1-px raster
            // tie-breaking can differ slightly between hardware and CPU reference.
            let mut has_neighbor_match = false;
            let mut is_edge = false;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let nx = (x as i32 + dx).clamp(0, (SKIN_W - 1) as i32) as u32;
                    let ny = (y as i32 + dy).clamp(0, (SKIN_H - 1) as i32) as u32;
                    let ne = cpu_pixels[(ny * SKIN_W + nx) as usize];
                    let ndiff = got
                        .iter()
                        .zip(ne.iter())
                        .map(|(&a, &b)| a.abs_diff(b))
                        .max()
                        .unwrap_or(0);
                    if ndiff <= 4 {
                        has_neighbor_match = true;
                    }
                    let ediff = exp
                        .iter()
                        .zip(ne.iter())
                        .map(|(&a, &b)| a.abs_diff(b))
                        .max()
                        .unwrap_or(0);
                    if ediff > 12 {
                        is_edge = true;
                    }
                }
            }
            if is_edge && has_neighbor_match {
                edge_snaps += 1;
            } else {
                max_interior_err = max_interior_err.max(diff);
                assert!(
                    diff <= 2,
                    "skinned mesh interior pixel ({x},{y}) mismatch: got={got:?} exp={exp:?} diff={diff}"
                );
            }
        }
    }
    for (m, &hits) in tile_hits.iter().enumerate() {
        assert!(
            hits >= 20,
            "mesh {m} had insufficient rendered coverage: hits={hits}"
        );
    }
    assert!(
        edge_snaps <= 64,
        "too many raster edge snaps: edge_snaps={edge_snaps}"
    );

    eprintln!(
        "[entry805 PASS] dq_skin_multidraw_indirect ({}): verts=128/128 max_pos_err={max_pos_err:.6} max_nrm_err={max_nrm_err:.6} indirect_cmds=8/8 covered={covered} tile_hits={tile_hits:?} pixels=4096/4096 exact={exact} max_interior_err={max_interior_err} edge_snaps={edge_snaps}",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &res_ids, "dq_skin_multidraw_indirect");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: 8-Pass 4-Bit GPU Radix Sort (512 KV Pairs) + Verification Stripe
// ============================================================================

const RADIX_N: u32 = 512;
const RADIX_TILES: u32 = 8;
const RADIX_HIST_LEN: u32 = 16 * RADIX_TILES; // 128
const RADIX_VIZ_W: u32 = 64;
const RADIX_VIZ_H: u32 = 64;

fn synth_radix_input() -> Vec<(u32, u32)> {
    let mut out = Vec::with_capacity(RADIX_N as usize);
    let mut state: u32 = 0x9E37_79B9;
    let dup_keys: [u32; 16] = [
        0x0000_0000,
        0x0000_0001,
        0x0000_FFFF,
        0x0123_4567,
        0x1111_2222,
        0x3333_4444,
        0x5555_6666,
        0x7FFF_FFFF,
        0x8000_0000,
        0x89AB_CDEF,
        0xAAAA_BBBB,
        0xC0DE_CAFE,
        0xDEAD_BEEF,
        0xEEEE_0000,
        0xFFFF_FFFE,
        0xFFFF_FFFF,
    ];
    for i in 0..RADIX_N {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let key = if i % 8 == 0 {
            // 64 elements spread across 16 duplicate keys (4 duplicates per key) to verify stability.
            dup_keys[((i / 8) % 16) as usize]
        } else {
            state.wrapping_add(i.wrapping_mul(0x27D4_EB2D))
        };
        out.push((key, i));
    }
    out
}

#[test]
fn entry805_gpu_radix_sort_512_kv_pairs_and_viz_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("gpu_radix_sort_512") else {
        return;
    };

    let hist_cs_hlsl = r#"
struct KvPair {
    uint key;
    uint payload;
};

cbuffer PassParams : register(b0) {
    uint gShift;
    uint gPad0;
    uint gPad1;
    uint gPad2;
};

RWStructuredBuffer<KvPair> gSrc      : register(u0);
RWStructuredBuffer<uint>   gTileHist : register(u1);

groupshared uint s_hist[16];

[numthreads(64, 1, 1)]
void main(
    uint3 gtid : SV_GroupThreadID,
    uint3 gid  : SV_GroupID
) {
    uint ltid = gtid.x;
    uint tile = gid.x;
    if (ltid < 16u) {
        s_hist[ltid] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint idx = tile * 64u + ltid;
    uint digit = (gSrc[idx].key >> gShift) & 0xFu;
    uint prev;
    InterlockedAdd(s_hist[digit], 1u, prev);
    GroupMemoryBarrierWithGroupSync();

    if (ltid < 16u) {
        gTileHist[ltid * 8u + tile] = s_hist[ltid];
    }
}
"#;

    let scan_cs_hlsl = r#"
RWStructuredBuffer<uint> gTileHist    : register(u0);
RWStructuredBuffer<uint> gTileOffsets : register(u1);

groupshared uint s_a[128];
groupshared uint s_b[128];

[numthreads(128, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    s_a[tid] = (tid > 0u) ? gTileHist[tid - 1u] : 0u;
    GroupMemoryBarrierWithGroupSync();

    // 7-step Hillis-Steele exclusive prefix sum over 128 elements.
    s_b[tid] = (tid >= 1u)  ? (s_a[tid] + s_a[tid - 1u])  : s_a[tid];
    GroupMemoryBarrierWithGroupSync();
    s_a[tid] = (tid >= 2u)  ? (s_b[tid] + s_b[tid - 2u])  : s_b[tid];
    GroupMemoryBarrierWithGroupSync();
    s_b[tid] = (tid >= 4u)  ? (s_a[tid] + s_a[tid - 4u])  : s_a[tid];
    GroupMemoryBarrierWithGroupSync();
    s_a[tid] = (tid >= 8u)  ? (s_b[tid] + s_b[tid - 8u])  : s_b[tid];
    GroupMemoryBarrierWithGroupSync();
    s_b[tid] = (tid >= 16u) ? (s_a[tid] + s_a[tid - 16u]) : s_a[tid];
    GroupMemoryBarrierWithGroupSync();
    s_a[tid] = (tid >= 32u) ? (s_b[tid] + s_b[tid - 32u]) : s_b[tid];
    GroupMemoryBarrierWithGroupSync();
    s_b[tid] = (tid >= 64u) ? (s_a[tid] + s_a[tid - 64u]) : s_a[tid];
    GroupMemoryBarrierWithGroupSync();

    gTileOffsets[tid] = s_b[tid];
}
"#;

    let scatter_cs_hlsl = r#"
struct KvPair {
    uint key;
    uint payload;
};

cbuffer PassParams : register(b0) {
    uint gShift;
    uint gPad0;
    uint gPad1;
    uint gPad2;
};

RWStructuredBuffer<KvPair> gSrc         : register(u0);
RWStructuredBuffer<uint>   gTileOffsets : register(u1);
RWStructuredBuffer<KvPair> gDst         : register(u2);

groupshared uint s_digits[64];

[numthreads(64, 1, 1)]
void main(
    uint3 gtid : SV_GroupThreadID,
    uint3 gid  : SV_GroupID
) {
    uint ltid = gtid.x;
    uint tile = gid.x;
    uint idx = tile * 64u + ltid;
    KvPair kv = gSrc[idx];
    uint digit = (kv.key >> gShift) & 0xFu;
    s_digits[ltid] = digit;
    GroupMemoryBarrierWithGroupSync();

    uint local_rank = 0u;
    for (uint j = 0u; j < ltid; ++j) {
        if (s_digits[j] == digit) {
            local_rank += 1u;
        }
    }

    uint dst_idx = gTileOffsets[digit * 8u + tile] + local_rank;
    gDst[dst_idx] = kv;
}
"#;

    let viz_cs_hlsl = r#"
struct KvPair {
    uint key;
    uint payload;
};

RWStructuredBuffer<KvPair> gSorted : register(u0);
RWTexture2D<float4>        gVizOut : register(u1);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= 64u || y >= 64u) {
        return;
    }
    uint idx = (y / 8u) * 64u + x;
    KvPair kv = gSorted[idx];
    float r = float((kv.key >> 24u) & 0xFFu) / 255.0;
    float g = float((kv.key >> 16u) & 0xFFu) / 255.0;
    float b = float(kv.payload & 0x1FFu) / 511.0;
    gVizOut[uint2(x, y)] = float4(r, g, b, 1.0);
}
"#;

    let (hist_spv, hist_bindings) = compile_hlsl_stage(
        "entry805_radix_hist_cs.hlsl",
        hist_cs_hlsl,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (scan_spv, scan_bindings) = compile_hlsl_stage(
        "entry805_radix_scan_cs.hlsl",
        scan_cs_hlsl,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (scatter_spv, scatter_bindings) = compile_hlsl_stage(
        "entry805_radix_scatter_cs.hlsl",
        scatter_cs_hlsl,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (viz_spv, viz_bindings) = compile_hlsl_stage(
        "entry805_radix_viz_cs.hlsl",
        viz_cs_hlsl,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );

    const PSO_HIST_ID: u64 = 805_301;
    const PSO_SCAN_ID: u64 = 805_302;
    const PSO_SCATTER_ID: u64 = 805_303;
    const PSO_VIZ_ID: u64 = 805_304;
    let compute_psos = vec![
        D3d12ExecComputePsoSpec {
            id: PSO_HIST_ID,
            cs_spirv: hist_spv,
            bindings: hist_bindings.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_SCAN_ID,
            cs_spirv: scan_spv,
            bindings: scan_bindings.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_SCATTER_ID,
            cs_spirv: scatter_spv,
            bindings: scatter_bindings.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_VIZ_ID,
            cs_spirv: viz_spv,
            bindings: viz_bindings.clone(),
        },
    ];

    let input_kv = synth_radix_input();
    let mut cpu_sorted = input_kv.clone();
    cpu_sorted.sort_by_key(|&(k, _)| k); // Rust slice::sort_by_key is stable.

    let mut kv_upload = Vec::with_capacity((RADIX_N * 8) as usize);
    for &(k, p) in &input_kv {
        kv_upload.extend_from_slice(&k.to_le_bytes());
        kv_upload.extend_from_slice(&p.to_le_bytes());
    }
    let mut cb_ring_upload = vec![0u8; 8 * 256];
    for pass in 0..8u32 {
        let off = (pass * 256) as usize;
        cb_ring_upload[off..off + 4].copy_from_slice(&(pass * 4).to_le_bytes());
    }

    let kv_bytes = (RADIX_N * 8) as u64;
    let hist_bytes = (RADIX_HIST_LEN * 4) as u64;
    let cb_ring_bytes = cb_ring_upload.len() as u64;
    let viz_pitch = aligned_pitch(RADIX_VIZ_W * 4);
    let viz_rb_bytes = (viz_pitch * RADIX_VIZ_H) as u64;

    const UP_KV_ID: u64 = 805_310;
    const UP_CB_RING_ID: u64 = 805_311;
    const BUF_CB_RING_ID: u64 = 805_312;
    const BUF_KV_A_ID: u64 = 805_313;
    const BUF_KV_B_ID: u64 = 805_314;
    const BUF_TILE_HIST_ID: u64 = 805_315;
    const BUF_TILE_OFFSETS_ID: u64 = 805_316;
    const TEX_VIZ_OUT_ID: u64 = 805_317;
    const RB_KV_SORTED_ID: u64 = 805_318;
    const RB_VIZ_OUT_ID: u64 = 805_319;

    let resources = vec![
        make_buffer_spec(UP_KV_ID, kv_bytes, true, false),
        make_buffer_spec(UP_CB_RING_ID, cb_ring_bytes, true, false),
        make_buffer_spec(BUF_CB_RING_ID, cb_ring_bytes, false, false),
        make_buffer_spec(BUF_KV_A_ID, kv_bytes, false, false),
        make_buffer_spec(BUF_KV_B_ID, kv_bytes, false, false),
        make_buffer_spec(BUF_TILE_HIST_ID, hist_bytes, false, false),
        make_buffer_spec(BUF_TILE_OFFSETS_ID, hist_bytes, false, false),
        make_tex2d_spec(
            TEX_VIZ_OUT_ID,
            RADIX_VIZ_W,
            RADIX_VIZ_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_buffer_spec(RB_KV_SORTED_ID, kv_bytes, false, true),
        make_buffer_spec(RB_VIZ_OUT_ID, viz_rb_bytes, false, true),
    ];
    let res_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    let uploads = [(UP_KV_ID, kv_upload), (UP_CB_RING_ID, cb_ring_upload)];

    let hist_b0 = find_binding(&hist_bindings, &[0], 0);
    let hist_u0 = find_binding(&hist_bindings, &[4], 0);
    let hist_u1 = find_binding(&hist_bindings, &[4], 1);

    let scan_u0 = find_binding(&scan_bindings, &[4], 0);
    let scan_u1 = find_binding(&scan_bindings, &[4], 1);

    let scat_b0 = find_binding(&scatter_bindings, &[0], 0);
    let scat_u0 = find_binding(&scatter_bindings, &[4], 0);
    let scat_u1 = find_binding(&scatter_bindings, &[4], 1);
    let scat_u2 = find_binding(&scatter_bindings, &[4], 2);

    let viz_u0 = find_binding(&viz_bindings, &[4], 0);
    let viz_u1 = find_binding(&viz_bindings, &[10], 1);

    let mut commands = vec![
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_KV_A_ID,
            dst_offset: 0,
            src_id: UP_KV_ID,
            src_offset: 0,
            num_bytes: kv_bytes,
        },
        barrier_cmd(
            BUF_KV_A_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_CB_RING_ID,
            dst_offset: 0,
            src_id: UP_CB_RING_ID,
            src_offset: 0,
            num_bytes: cb_ring_bytes,
        },
        barrier_cmd(
            BUF_CB_RING_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        ),
    ];

    // 8 passes of 4-bit radix sort: histogram -> exclusive prefix sum -> stable scatter.
    for pass in 0..8u64 {
        let (src_buf, dst_buf) = if pass % 2 == 0 {
            (BUF_KV_A_ID, BUF_KV_B_ID)
        } else {
            (BUF_KV_B_ID, BUF_KV_A_ID)
        };
        let cb_off = pass * 256;

        commands.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_HIST_ID,
            bindings: vec![
                ubo_slot(
                    hist_b0,
                    SHADER_STAGE_COMPUTE_BIT,
                    BUF_CB_RING_ID,
                    cb_off,
                    256,
                ),
                buf_slot(hist_u0, SHADER_STAGE_COMPUTE_BIT, src_buf, kv_bytes),
                buf_slot(
                    hist_u1,
                    SHADER_STAGE_COMPUTE_BIT,
                    BUF_TILE_HIST_ID,
                    hist_bytes,
                ),
            ],
            x: RADIX_TILES,
            y: 1,
            z: 1,
        });
        commands.push(uav_barrier_cmd(BUF_TILE_HIST_ID));

        commands.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_SCAN_ID,
            bindings: vec![
                buf_slot(
                    scan_u0,
                    SHADER_STAGE_COMPUTE_BIT,
                    BUF_TILE_HIST_ID,
                    hist_bytes,
                ),
                buf_slot(
                    scan_u1,
                    SHADER_STAGE_COMPUTE_BIT,
                    BUF_TILE_OFFSETS_ID,
                    hist_bytes,
                ),
            ],
            x: 1,
            y: 1,
            z: 1,
        });
        commands.push(uav_barrier_cmd(BUF_TILE_OFFSETS_ID));

        commands.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_SCATTER_ID,
            bindings: vec![
                ubo_slot(
                    scat_b0,
                    SHADER_STAGE_COMPUTE_BIT,
                    BUF_CB_RING_ID,
                    cb_off,
                    256,
                ),
                buf_slot(scat_u0, SHADER_STAGE_COMPUTE_BIT, src_buf, kv_bytes),
                buf_slot(
                    scat_u1,
                    SHADER_STAGE_COMPUTE_BIT,
                    BUF_TILE_OFFSETS_ID,
                    hist_bytes,
                ),
                buf_slot(scat_u2, SHADER_STAGE_COMPUTE_BIT, dst_buf, kv_bytes),
            ],
            x: RADIX_TILES,
            y: 1,
            z: 1,
        });
        commands.push(uav_barrier_cmd(dst_buf));
    }

    // After 8 passes (even), sorted KV pairs reside in BUF_KV_A_ID. Render 64x64 viz stripe.
    commands.push(D3d12ExecCommand::Dispatch {
        pso_id: PSO_VIZ_ID,
        bindings: vec![
            buf_slot(viz_u0, SHADER_STAGE_COMPUTE_BIT, BUF_KV_A_ID, kv_bytes),
            tex2d_uav_slot(viz_u1, SHADER_STAGE_COMPUTE_BIT, TEX_VIZ_OUT_ID),
        ],
        x: RADIX_VIZ_W / 8,
        y: RADIX_VIZ_H / 8,
        z: 1,
    });

    commands.push(barrier_cmd(
        BUF_KV_A_ID,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    commands.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: RB_KV_SORTED_ID,
        dst_offset: 0,
        src_id: BUF_KV_A_ID,
        src_offset: 0,
        num_bytes: kv_bytes,
    });
    commands.push(barrier_cmd(
        TEX_VIZ_OUT_ID,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    commands.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RB_VIZ_OUT_ID,
        dst_offset: 0,
        row_pitch: viz_pitch,
        width: RADIX_VIZ_W,
        height: RADIX_VIZ_H,
        src_tex_id: TEX_VIZ_OUT_ID,
        src_mip: 0,
        src_array_slice: 0,
    });

    let upload_slices: Vec<(u64, &[u8])> = uploads
        .iter()
        .map(|(id, data)| (*id, data.as_slice()))
        .collect();
    let batch = exec
        .execute_batch(
            &resources,
            &upload_slices,
            &[
                (RB_KV_SORTED_ID, kv_bytes as usize),
                (RB_VIZ_OUT_ID, viz_rb_bytes as usize),
            ],
            &[],
            &compute_psos,
            &commands,
            None,
        )
        .expect("execute_batch gpu radix sort 512");

    // Verify 512/512 sorted keys, exact bijection, and stability across duplicate keys.
    let kv_rb = find_rb(&batch.readback_buffers, RB_KV_SORTED_ID);
    let mut seen_payload = vec![false; RADIX_N as usize];
    let mut dup_pairs_checked = 0u32;
    for (i, &(exp_k, exp_p)) in cpu_sorted.iter().enumerate() {
        let got_k = read_u32(kv_rb, i * 8);
        let got_p = read_u32(kv_rb, i * 8 + 4);
        assert_eq!(
            (got_k, got_p),
            (exp_k, exp_p),
            "radix sort mismatch at index {i}: got=(0x{got_k:08x}, {got_p}) exp=(0x{exp_k:08x}, {exp_p})"
        );
        assert!(
            (got_p as usize) < RADIX_N as usize && !seen_payload[got_p as usize],
            "payload bijection violated at index {i}: payload={got_p}"
        );
        seen_payload[got_p as usize] = true;
        if i > 0 {
            let prev_k = read_u32(kv_rb, (i - 1) * 8);
            let prev_p = read_u32(kv_rb, (i - 1) * 8 + 4);
            assert!(prev_k <= got_k, "key ordering violated at {i}");
            if prev_k == got_k {
                dup_pairs_checked += 1;
                assert!(
                    prev_p < got_p,
                    "radix stability violated at {i}: key=0x{got_k:08x} prev_p={prev_p} got_p={got_p}"
                );
            }
        }
    }
    assert!(
        dup_pairs_checked >= 48,
        "expected >=48 duplicate-key stability pairs, got {dup_pairs_checked}"
    );

    // Verify 4096/4096 visualization stripe pixels against CPU reference.
    let viz_rb = find_rb(&batch.readback_buffers, RB_VIZ_OUT_ID);
    let mut exact = 0u32;
    let mut max_lsb_err = 0u8;
    for y in 0..RADIX_VIZ_H {
        for x in 0..RADIX_VIZ_W {
            let idx = ((y / 8) * 64 + x) as usize;
            let (k, p) = cpu_sorted[idx];
            let exp = [
                ((k >> 24) & 0xFF) as u8,
                ((k >> 16) & 0xFF) as u8,
                quantize_unorm8((p & 0x1FF) as f32 / 511.0),
                255,
            ];
            let got = read_rgba8(viz_rb, viz_pitch, x, y);
            let err = got
                .iter()
                .zip(exp.iter())
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            if err == 0 {
                exact += 1;
            }
            max_lsb_err = max_lsb_err.max(err);
            assert!(
                err <= 1,
                "radix viz pixel ({x},{y}) mismatch: got={got:?} exp={exp:?} err={err}"
            );
        }
    }

    eprintln!(
        "[entry805 PASS] gpu_radix_sort_512 ({}): sorted=512/512 bijection=512/512 stable_dups={dup_pairs_checked} min_key=0x{:08x} max_key=0x{:08x} viz_pixels=4096/4096 exact={exact} max_lsb_err={max_lsb_err}",
        caps.device_name,
        cpu_sorted[0].0,
        cpu_sorted[(RADIX_N - 1) as usize].0,
    );

    cleanup_and_check_leaks(&mut exec, &res_ids, "gpu_radix_sort_512");
    let _ = std::fs::remove_dir_all(&cache_dir);
}
