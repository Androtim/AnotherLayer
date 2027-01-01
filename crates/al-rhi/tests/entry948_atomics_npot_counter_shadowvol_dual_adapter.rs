//! Entry #948: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **Signed 32-bit Integer Atomics (`InterlockedMin`, `InterlockedMax`, `InterlockedAdd`,
//!    `InterlockedCompareExchange`) on `RWTexture2D<int>` (`R32_SINT`) + `RWByteAddressBuffer`
//!    (`entry948_signed_i32_atomics_rwtex2d_rawbuf_dual_adapter`):**
//!    - Compute Pass 1 initializes 4 tile columns in a `4x4` `R32_SINT` `RWTexture2D<int>` and a
//!      matching `RWByteAddressBuffer` (`i32::MAX` for min, `i32::MIN` for max, `0` for sum,
//!      `-999999` sentinel for CAS) plus a CAS-winner counter buffer.
//!    - Compute Pass 2 dispatches `4x1x1` threadgroups (`[numthreads(64, 1, 1)]`, 256 threads total)
//!      writing signed negative and positive 32-bit integers into each tile's shared slots using
//!      all four atomic operations on both `RWTexture2D<int>` and `RWByteAddressBuffer`.
//!    - Readback verifies exact signed per-tile min (negative), max (positive), sum, CAS winner
//!      value in candidate range, strictly `1` CAS winner per tile on both targets, and strict
//!      zero-leak teardown.
//!
//! 2. **Odd Non-Power-of-Two (`137x89`) HDR `R16G16B16A16_FLOAT` Render Target + Mipped
//!    Downsample/Upsample Chain + Sub-Rect `CopyTextureRegion` Blit
//!    (`entry948_npot_hdr_rgba16f_mip_chain_subrect_blit_dual_adapter`):**
//!    - Renders an analytical HDR pattern (values spanning `0.25..4.5`) into an odd-dimension
//!      `137x89` `DXGI_FORMAT_R16G16B16A16_FLOAT` render target (`mip 0` of a 3-mip texture with
//!      `137x89`, `68x44`, `34x22`).
//!    - Downsamples `137x89 -> 68x44 -> 34x22` via graphics passes, populates mip 1 and mip 2 of
//!      the 3-mip HDR texture, then upsamples `34x22 -> 68x44 -> 137x89` sampling the mipped
//!      texture via `SampleLevel`.
//!    - Copies a non-aligned sub-rect `(19, 13, 73x47)` via `CopyTextureToTextureRegion` into a
//!      `73x47` `RGBA16F` destination texture.
//!    - Readback verifies 256-byte row-pitch alignment (`1280`, `768`, `512`, `768`), FP16 HDR
//!      accuracy across all mip levels and upsampled output, bit-exact `u16` match for all
//!      `73*47 = 3431` sub-rect pixels, and strict zero-leak teardown.
//!
//! 3. **GPU Append/Consume Counter + `CopyStructureCount` -> `ExecuteIndirect` Pipeline
//!    (`entry948_append_counter_copy_structure_count_execute_indirect_dual_adapter`):**
//!    - Compute Pass filters an `8x8` grid (64 candidate quads) and atomically appends only the
//!      surviving elements into an `AppendStructuredBuffer<Survivor>` backed by a structured UAV
//!      buffer and a dedicated UAV counter buffer.
//!    - Copies the 4-byte GPU counter into `InstanceCount` (offset 4) of a `D3D12_DRAW_ARGUMENTS`
//!      buffer via `CopyBufferRegion` (matching D3D12 `CopyStructureCount` semantics).
//!    - Graphics Pass renders ONLY the surviving items via `DrawIndirect` (`ExecuteIndirect`) into
//!      a `64x64` `R8G8B8A8_UNORM` target.
//!    - Readback verifies exact survivor count (`22`), indirect argument buffer `[6, 22, 0, 0]`,
//!      exact rendered pixels (`4096/4096` match: all 22 surviving cells colored, all 42 culled
//!      cells untouched at clear color), and strict zero-leak teardown.
//!
//! 4. **Depth-Fail Two-Sided Stencil Shadow Volumes (Carmack's Reverse) + Fullscreen Shadow-Mask
//!    Composite (`entry948_carmacks_reverse_stencil_shadow_volume_dual_adapter`):**
//!    - Pass 1 renders a floor (`z = 0.70`) and an elevated occluder (`z = 0.30`) into `64x64`
//!      `R8G8B8A8_UNORM` + `D24_UNORM_S8_UINT` (with automatic `D32_FLOAT_S8_UINT` fallback).
//!    - Pass 2 renders a watertight closed shadow-volume hexahedron extruded along the light
//!      direction in a single two-sided stencil pass (`cull_mode = NONE`, `depth_write = false`,
//!      `write_mask = 0`, `back_stencil.depth_fail_op = INCR_SAT`,
//!      `front_stencil.depth_fail_op = DECR_SAT`).
//!    - Pass 3 runs a stencil-tested (`NOT_EQUAL 0`) fullscreen alpha-darkening composite pass.
//!    - Readback verifies shadowed floor pixels, lit floor pixels, and unshadowed occluder pixels
//!      match the CPU geometric reference, with strict zero-leak teardown.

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
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_SINT: u32 = 43;
const DXGI_FORMAT_D24_UNORM_S8_UINT: u32 = 45;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_SRC_ALPHA: u32 = 5;
const D3D12_BLEND_INV_SRC_ALPHA: u32 = 6;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_NOT_EQUAL: u32 = 6;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_STENCIL_OP_INCR_SAT: u32 = 4;
const D3D12_STENCIL_OP_DECR_SAT: u32 = 5;

const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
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
    let dir = std::env::temp_dir().join(format!("al_entry948_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry948 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry948] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry948 skip] {label}: executor init failed ({e:?})");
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

fn default_stencil() -> D3d12ExecStencilOpDesc {
    D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    }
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
            size_bytes: size_bytes.max(256),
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
fn base_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_formats_slice: &[u32],
    dsv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_formats = [0u32; 8];
    for (i, &fmt) in rtv_formats_slice.iter().take(8).enumerate() {
        rtv_formats[i] = fmt;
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
        depth_func: D3D12_COMPARISON_FUNC_LESS,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: default_stencil(),
        back_stencil: default_stencil(),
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
        num_rts: rtv_formats_slice.len() as u32,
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

fn read_i32_le(bytes: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_rgba16f_bits(bytes: &[u8], pitch: u32, x: u32, y: u32) -> [u16; 4] {
    let off = (y * pitch + x * 8) as usize;
    [
        u16::from_le_bytes([bytes[off], bytes[off + 1]]),
        u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]),
        u16::from_le_bytes([bytes[off + 4], bytes[off + 5]]),
        u16::from_le_bytes([bytes[off + 6], bytes[off + 7]]),
    ]
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1);
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            (sign << 31) | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xFF << 23) | (mant << 13)
    } else {
        (sign << 31) | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

fn read_rgba16f(bytes: &[u8], pitch: u32, x: u32, y: u32) -> [f32; 4] {
    let b = read_rgba16f_bits(bytes, pitch, x, y);
    [
        f16_to_f32(b[0]),
        f16_to_f32(b[1]),
        f16_to_f32(b[2]),
        f16_to_f32(b[3]),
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

    let (mat_res, mat_heaps) = exec.materialized_ids();
    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry948 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
        mat_res.len(),
        mat_heaps.len(),
    );
    assert!(
        mat_res.is_empty(),
        "{label}: materialized resources leaked: {mat_res:?}"
    );
    assert!(
        mat_heaps.is_empty(),
        "{label}: materialized heaps leaked: {mat_heaps:?}"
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
    assert_eq!(ring.pending_submits, 0, "{label}: pending_submits leak");
}

// ============================================================================
// Test 1: Signed 32-bit Integer Atomics on RWTexture2D<int> + RWByteAddressBuffer
// ============================================================================

const ATOMICS_INIT_CS_HLSL: &str = r#"
RWTexture2D<int> gTex : register(u0);
RWByteAddressBuffer gRaw : register(u1);
RWByteAddressBuffer gCasStats : register(u2);

[numthreads(4, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint tile = tid.x;
    if (tile >= 4u) {
        return;
    }

    int init_min = 2147483647;
    int init_max = -2147483647 - 1;
    int init_sum = 0;
    int cas_sentinel = -999999;

    gTex[int2(int(tile), 0)] = init_min;
    gTex[int2(int(tile), 1)] = init_max;
    gTex[int2(int(tile), 2)] = init_sum;
    gTex[int2(int(tile), 3)] = cas_sentinel;

    uint base_off = tile * 16u;
    gRaw.Store(base_off + 0u, asuint(init_min));
    gRaw.Store(base_off + 4u, asuint(init_max));
    gRaw.Store(base_off + 8u, asuint(init_sum));
    gRaw.Store(base_off + 12u, asuint(cas_sentinel));

    gCasStats.Store(tile * 8u + 0u, 0u);
    gCasStats.Store(tile * 8u + 4u, 0u);
}
"#;

const ATOMICS_RUN_CS_HLSL: &str = r#"
RWTexture2D<int> gTex : register(u0);
RWByteAddressBuffer gRaw : register(u1);
RWByteAddressBuffer gCasStats : register(u2);

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tile = gid.x;
    uint lane = gtid.x;

    // Deterministic signed values spanning both negative and positive 32-bit integers.
    int signed_val = (int(lane) - 32) * (int(tile) + 3) + (int(tile) * 11 - 20);
    int cas_sentinel = -999999;
    int cas_candidate = -(int(tile) + 1) * 1000 - int(lane);

    // 1) RWTexture2D<int> (R32_SINT) signed atomics
    InterlockedMin(gTex[int2(int(tile), 0)], signed_val);
    InterlockedMax(gTex[int2(int(tile), 1)], signed_val);
    InterlockedAdd(gTex[int2(int(tile), 2)], signed_val);
    int orig_tex = 0;
    InterlockedCompareExchange(gTex[int2(int(tile), 3)], cas_sentinel, cas_candidate, orig_tex);
    if (orig_tex == cas_sentinel) {
        gCasStats.InterlockedAdd(tile * 8u + 0u, 1u);
    }

    // 2) RWByteAddressBuffer signed atomics
    uint base_off = tile * 16u;
    gRaw.InterlockedMin(base_off + 0u, signed_val);
    gRaw.InterlockedMax(base_off + 4u, signed_val);
    gRaw.InterlockedAdd(base_off + 8u, signed_val);
    uint orig_buf_u = 0u;
    gRaw.InterlockedCompareExchange(base_off + 12u, asuint(cas_sentinel), asuint(cas_candidate), orig_buf_u);
    if (asint(orig_buf_u) == cas_sentinel) {
        gCasStats.InterlockedAdd(tile * 8u + 4u, 1u);
    }
}
"#;

#[test]
fn entry948_signed_i32_atomics_rwtex2d_rawbuf_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "signed_i32_atomics";
    let Some((mut exec, _caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const TILES: u32 = 4;
    const ROWS: u32 = 4;
    const TEX_PITCH: u32 = aligned_pitch(TILES * 4);
    const RB_TEX_BYTES: usize = (TEX_PITCH * ROWS) as usize;
    const RAW_BYTES: usize = 256;
    const CAS_STATS_BYTES: usize = 256;

    const TEX_ATOMICS: u64 = 948101;
    const BUF_RAW: u64 = 948102;
    const BUF_CAS_STATS: u64 = 948103;
    const BUF_RB_TEX: u64 = 948104;
    const BUF_RB_RAW: u64 = 948105;
    const BUF_RB_CAS: u64 = 948106;

    const PSO_INIT: u64 = 948110;
    const PSO_RUN: u64 = 948111;

    let (init_spv, init_b) = compile_hlsl_stage(
        "entry948_atomics_init.hlsl",
        ATOMICS_INIT_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (run_spv, run_b) = compile_hlsl_stage(
        "entry948_atomics_run.hlsl",
        ATOMICS_RUN_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );

    let b_init_u0 = find_binding(&init_b, &[10], 0);
    let b_init_u1 = find_binding(&init_b, &[4], 1);
    let b_init_u2 = find_binding(&init_b, &[4], 2);

    let b_run_u0 = find_binding(&run_b, &[10], 0);
    let b_run_u1 = find_binding(&run_b, &[4], 1);
    let b_run_u2 = find_binding(&run_b, &[4], 2);

    let resources = [
        make_tex2d_spec(
            TEX_ATOMICS,
            TILES,
            ROWS,
            1,
            DXGI_FORMAT_R32_SINT,
            false,
            false,
        ),
        make_buffer_spec(BUF_RAW, RAW_BYTES as u64, false, false),
        make_buffer_spec(BUF_CAS_STATS, CAS_STATS_BYTES as u64, false, false),
        make_buffer_spec(BUF_RB_TEX, RB_TEX_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_RAW, RAW_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_CAS, CAS_STATS_BYTES as u64, false, true),
    ];

    let compute_psos = [
        D3d12ExecComputePsoSpec {
            id: PSO_INIT,
            cs_spirv: init_spv,
            bindings: init_b,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_RUN,
            cs_spirv: run_spv,
            bindings: run_b,
        },
    ];

    let make_uav_slots = |u0: D3d12ExecShaderBindingSpec,
                          u1: D3d12ExecShaderBindingSpec,
                          u2: D3d12ExecShaderBindingSpec| {
        vec![
            D3d12ExecBoundSlot {
                spirv_binding: u0.spirv_binding,
                kind: u0.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: TEX_ATOMICS,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    view_dimension: 4,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: u1.spirv_binding,
                kind: u1.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: BUF_RAW,
                    offset: 0,
                    size: RAW_BYTES as u64,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: u2.spirv_binding,
                kind: u2.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: BUF_CAS_STATS,
                    offset: 0,
                    size: CAS_STATS_BYTES as u64,
                },
            },
        ]
    };

    let cmds = vec![
        barrier_cmd(
            TEX_ATOMICS,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            BUF_RAW,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            BUF_CAS_STATS,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_INIT,
            bindings: make_uav_slots(b_init_u0, b_init_u1, b_init_u2),
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            TEX_ATOMICS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            BUF_RAW,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            BUF_CAS_STATS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_RUN,
            bindings: make_uav_slots(b_run_u0, b_run_u1, b_run_u2),
            x: TILES,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            TEX_ATOMICS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            BUF_RAW,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            BUF_CAS_STATS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_TEX,
            dst_offset: 0,
            row_pitch: TEX_PITCH,
            width: TILES,
            height: ROWS,
            src_tex_id: TEX_ATOMICS,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_RB_RAW,
            dst_offset: 0,
            src_id: BUF_RAW,
            src_offset: 0,
            num_bytes: RAW_BYTES as u64,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_RB_CAS,
            dst_offset: 0,
            src_id: BUF_CAS_STATS,
            src_offset: 0,
            num_bytes: CAS_STATS_BYTES as u64,
        },
    ];

    let readbacks = [
        (BUF_RB_TEX, RB_TEX_BYTES),
        (BUF_RB_RAW, RAW_BYTES),
        (BUF_RB_CAS, CAS_STATS_BYTES),
    ];

    let batch = exec
        .execute_batch(&resources, &[], &readbacks, &[], &compute_psos, &cmds, None)
        .expect("execute_batch failed for signed i32 atomics");
    assert_eq!(batch.compute_dispatches, 2);

    let rb_tex = find_rb(&batch.readback_buffers, BUF_RB_TEX);
    let rb_raw = find_rb(&batch.readback_buffers, BUF_RB_RAW);
    let rb_cas = find_rb(&batch.readback_buffers, BUF_RB_CAS);

    for tile in 0..TILES {
        let mut exp_min = i32::MAX;
        let mut exp_max = i32::MIN;
        let mut exp_sum = 0i32;
        for lane in 0..64i32 {
            let v = (lane - 32) * (tile as i32 + 3) + (tile as i32 * 11 - 20);
            exp_min = exp_min.min(v);
            exp_max = exp_max.max(v);
            exp_sum += v;
        }
        assert!(exp_min < 0 && exp_max > 0, "expected mixed signed range");

        let tex_min = read_i32_le(rb_tex, (tile * 4) as usize);
        let tex_max = read_i32_le(rb_tex, (TEX_PITCH + tile * 4) as usize);
        let tex_sum = read_i32_le(rb_tex, (2 * TEX_PITCH + tile * 4) as usize);
        let tex_cas = read_i32_le(rb_tex, (3 * TEX_PITCH + tile * 4) as usize);

        let raw_base = (tile * 16) as usize;
        let raw_min = read_i32_le(rb_raw, raw_base);
        let raw_max = read_i32_le(rb_raw, raw_base + 4);
        let raw_sum = read_i32_le(rb_raw, raw_base + 8);
        let raw_cas = read_i32_le(rb_raw, raw_base + 12);

        let cas_win_tex = read_u32_le(rb_cas, (tile * 8) as usize);
        let cas_win_raw = read_u32_le(rb_cas, (tile * 8 + 4) as usize);

        let cas_lo = -((tile as i32) + 1) * 1000 - 63;
        let cas_hi = -((tile as i32) + 1) * 1000;

        eprintln!(
            "[entry948] {label} tile={tile}: tex=(min={tex_min},max={tex_max},sum={tex_sum},cas={tex_cas},wins={cas_win_tex}) raw=(min={raw_min},max={raw_max},sum={raw_sum},cas={raw_cas},wins={cas_win_raw}) exp=(min={exp_min},max={exp_max},sum={exp_sum})"
        );

        assert_eq!(
            tex_min, exp_min,
            "tile {tile} RWTexture2D InterlockedMin mismatch"
        );
        assert_eq!(
            tex_max, exp_max,
            "tile {tile} RWTexture2D InterlockedMax mismatch"
        );
        assert_eq!(
            tex_sum, exp_sum,
            "tile {tile} RWTexture2D InterlockedAdd mismatch"
        );
        assert!(
            (cas_lo..=cas_hi).contains(&tex_cas),
            "tile {tile} RWTexture2D CAS winner {tex_cas} out of [{cas_lo}..={cas_hi}]"
        );
        assert_eq!(
            cas_win_tex, 1,
            "tile {tile} RWTexture2D CAS must have exactly 1 winner"
        );

        assert_eq!(
            raw_min, exp_min,
            "tile {tile} RWByteAddressBuffer InterlockedMin mismatch"
        );
        assert_eq!(
            raw_max, exp_max,
            "tile {tile} RWByteAddressBuffer InterlockedMax mismatch"
        );
        assert_eq!(
            raw_sum, exp_sum,
            "tile {tile} RWByteAddressBuffer InterlockedAdd mismatch"
        );
        assert!(
            (cas_lo..=cas_hi).contains(&raw_cas),
            "tile {tile} RWByteAddressBuffer CAS winner {raw_cas} out of [{cas_lo}..={cas_hi}]"
        );
        assert_eq!(
            cas_win_raw, 1,
            "tile {tile} RWByteAddressBuffer CAS must have exactly 1 winner"
        );
    }

    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    cleanup_and_check_leaks(&mut exec, &all_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Odd NPOT (137x89) HDR RGBA16F Mip Chain + Sub-Rect CopyTextureRegion
// ============================================================================

const FULLSCREEN_TRI_VS_HLSL: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

VsOut main(uint vid : SV_VertexID) {
    float2 uv = float2((vid << 1) & 2u, vid & 2u);
    VsOut o;
    o.pos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    o.uv = uv;
    return o;
}
"#;

const NPOT_HDR_GEN_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 main(PsIn inp) : SV_Target {
    float u = inp.pos.x / 137.0;
    float v = inp.pos.y / 89.0;
    float r = 0.25 + 3.5 * u;
    float g = 0.50 + 2.5 * v;
    float b = 0.125 + 1.75 * (u * v) + 0.5 * (1.0 - u);
    float a = 1.0 + 0.5 * (u + v);
    return float4(r, g, b, a);
}
"#;

const NPOT_SAMPLE_MIP_PS_HLSL: &str = r#"
Texture2D<float4> gSrc : register(t0);
SamplerState gLin : register(s0);
cbuffer Params : register(b0) {
    float gMip;
    float gPad0;
    float gPad1;
    float gPad2;
};

struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 main(PsIn inp) : SV_Target {
    return gSrc.SampleLevel(gLin, inp.uv, gMip);
}
"#;

fn analytical_hdr(u: f32, v: f32) -> [f32; 4] {
    let r = 0.25 + 3.5 * u;
    let g = 0.50 + 2.5 * v;
    let b = 0.125 + 1.75 * (u * v) + 0.5 * (1.0 - u);
    let a = 1.0 + 0.5 * (u + v);
    [r, g, b, a]
}

#[test]
fn entry948_npot_hdr_rgba16f_mip_chain_subrect_blit_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "npot_hdr_mip_subrect";
    let Some((mut exec, _caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W0: u32 = 137;
    const H0: u32 = 89;
    const W1: u32 = 68;
    const H1: u32 = 44;
    const W2: u32 = 34;
    const H2: u32 = 22;

    const SUB_X: u32 = 19;
    const SUB_Y: u32 = 13;
    const SUB_W: u32 = 73;
    const SUB_H: u32 = 47;

    // RGBA16F = 8 bytes/pixel -> all pitches are non-aligned before 256-byte alignment.
    const PITCH0: u32 = aligned_pitch(W0 * 8); // 1096 -> 1280
    const PITCH1: u32 = aligned_pitch(W1 * 8); // 544 -> 768
    const PITCH2: u32 = aligned_pitch(W2 * 8); // 272 -> 512
    const PITCH_SUB: u32 = aligned_pitch(SUB_W * 8); // 584 -> 768

    assert_eq!(PITCH0, 1280);
    assert_eq!(PITCH1, 768);
    assert_eq!(PITCH2, 512);
    assert_eq!(PITCH_SUB, 768);

    const TEX_CHAIN: u64 = 948201; // 137x89, 3 mips (137x89, 68x44, 34x22)
    const TEX_MIP1_TMP: u64 = 948202; // 68x44 RTV
    const TEX_MIP2_TMP: u64 = 948203; // 34x22 RTV
    const TEX_UP1: u64 = 948204; // 68x44 RTV
    const TEX_UP0: u64 = 948205; // 137x89 RTV
    const TEX_SUBRECT_DST: u64 = 948206; // 73x47 copy destination

    const BUF_RB_MIP0: u64 = 948210;
    const BUF_RB_MIP1: u64 = 948211;
    const BUF_RB_MIP2: u64 = 948212;
    const BUF_RB_UP0: u64 = 948213;
    const BUF_RB_SUB: u64 = 948214;

    const PSO_GEN: u64 = 948220;
    const PSO_SAMPLE: u64 = 948221;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry948_npot_vs.hlsl",
        FULLSCREEN_TRI_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (gen_ps_spv, gen_ps_b) = compile_hlsl_stage(
        "entry948_npot_gen_ps.hlsl",
        NPOT_HDR_GEN_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (sample_ps_spv, sample_ps_b) = compile_hlsl_stage(
        "entry948_npot_sample_ps.hlsl",
        NPOT_SAMPLE_MIP_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_t0 = find_binding(&sample_ps_b, &[1], 0);
    let b_s0 = find_binding(&sample_ps_b, &[3], 0);
    let b_b0 = find_binding(&sample_ps_b, &[0], 0);

    let resources = [
        make_tex2d_spec(
            TEX_CHAIN,
            W0,
            H0,
            3,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            true,
        ),
        make_tex2d_spec(
            TEX_MIP1_TMP,
            W1,
            H1,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            true,
        ),
        make_tex2d_spec(
            TEX_MIP2_TMP,
            W2,
            H2,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            true,
        ),
        make_tex2d_spec(
            TEX_UP1,
            W1,
            H1,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            true,
        ),
        make_tex2d_spec(
            TEX_UP0,
            W0,
            H0,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            true,
        ),
        make_tex2d_spec(
            TEX_SUBRECT_DST,
            SUB_W,
            SUB_H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_buffer_spec(BUF_RB_MIP0, u64::from(PITCH0 * H0), false, true),
        make_buffer_spec(BUF_RB_MIP1, u64::from(PITCH1 * H1), false, true),
        make_buffer_spec(BUF_RB_MIP2, u64::from(PITCH2 * H2), false, true),
        make_buffer_spec(BUF_RB_UP0, u64::from(PITCH0 * H0), false, true),
        make_buffer_spec(BUF_RB_SUB, u64::from(PITCH_SUB * SUB_H), false, true),
    ];

    let gfx_psos = [
        base_gfx_pso(
            PSO_GEN,
            vs_spv.clone(),
            Some(gen_ps_spv),
            merge_bindings(&[&vs_b, &gen_ps_b]),
            Vec::new(),
            Vec::new(),
            &[DXGI_FORMAT_R16G16B16A16_FLOAT],
            0,
        ),
        base_gfx_pso(
            PSO_SAMPLE,
            vs_spv,
            Some(sample_ps_spv),
            merge_bindings(&[&vs_b, &sample_ps_b]),
            Vec::new(),
            Vec::new(),
            &[DXGI_FORMAT_R16G16B16A16_FLOAT],
            0,
        ),
    ];

    let make_sample_slots = |src_id: u64, mip_levels: u32, mip_val: f32| {
        vec![
            D3d12ExecBoundSlot {
                spirv_binding: b_t0.spirv_binding,
                kind: b_t0.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::texture_srv_2d(src_id, 0, mip_levels),
            },
            D3d12ExecBoundSlot {
                spirv_binding: b_s0.spirv_binding,
                kind: b_s0.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::Sampler {
                    filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                    address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    mip_lod_bias: 0.0,
                    max_anisotropy: 1,
                    comparison_func: D3D12_COMPARISON_FUNC_ALWAYS,
                    border_color: 0,
                    custom_border_rgba: None,
                    min_lod: 0.0,
                    max_lod: 16.0,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: b_b0.spirv_binding,
                kind: b_b0.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::InlineConstants {
                    words: vec![mip_val.to_bits(), 0, 0, 0],
                },
            },
        ]
    };

    let cmds = vec![
        // 1) Render analytical HDR pattern into TEX_CHAIN mip 0 (137x89).
        barrier_cmd(
            TEX_CHAIN,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_CHAIN, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W0 as f32, H0 as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W0 as i32, H0 as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GEN,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // 2) Downsample TEX_CHAIN mip 0 (137x89) -> TEX_MIP1_TMP (68x44).
        barrier_cmd(
            TEX_CHAIN,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_MIP1_TMP,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_MIP1_TMP, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W1 as f32, H1 as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W1 as i32, H1 as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SAMPLE,
            bindings: make_sample_slots(TEX_CHAIN, 3, 0.0),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // 3) Copy TEX_MIP1_TMP (68x44) into TEX_CHAIN mip 1.
        barrier_cmd(
            TEX_MIP1_TMP,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_CHAIN,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyTextureToTexture {
            dst_id: TEX_CHAIN,
            src_id: TEX_MIP1_TMP,
            dst_mip: 1,
            dst_array_slice: 0,
            src_mip: 0,
            src_array_slice: 0,
        },
        // 4) Downsample TEX_CHAIN mip 1 (68x44) -> TEX_MIP2_TMP (34x22).
        barrier_cmd(
            TEX_CHAIN,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_MIP2_TMP,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_MIP2_TMP, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W2 as f32, H2 as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W2 as i32, H2 as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SAMPLE,
            bindings: make_sample_slots(TEX_CHAIN, 3, 1.0),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // 5) Copy TEX_MIP2_TMP (34x22) into TEX_CHAIN mip 2.
        barrier_cmd(
            TEX_MIP2_TMP,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_CHAIN,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyTextureToTexture {
            dst_id: TEX_CHAIN,
            src_id: TEX_MIP2_TMP,
            dst_mip: 2,
            dst_array_slice: 0,
            src_mip: 0,
            src_array_slice: 0,
        },
        // 6) Upsample TEX_CHAIN mip 2 (34x22) -> TEX_UP1 (68x44) -> TEX_UP0 (137x89).
        barrier_cmd(
            TEX_CHAIN,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_UP1,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_UP1, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W1 as f32, H1 as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W1 as i32, H1 as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SAMPLE,
            bindings: make_sample_slots(TEX_CHAIN, 3, 2.0),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_UP1,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_UP0,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_UP0, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W0 as f32, H0 as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W0 as i32, H0 as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SAMPLE,
            bindings: make_sample_slots(TEX_UP1, 1, 0.0),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // 7) Sub-rect CopyTextureToTextureRegion (19, 13, 73x47) from TEX_UP0 -> TEX_SUBRECT_DST.
        barrier_cmd(
            TEX_UP0,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_SUBRECT_DST,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: TEX_SUBRECT_DST,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0, 0],
            src_id: TEX_UP0,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [SUB_X, SUB_Y, 0],
            extent: [SUB_W, SUB_H, 1],
        },
        // 8) Readback all 3 mips of TEX_CHAIN, TEX_UP0, and TEX_SUBRECT_DST.
        barrier_cmd(
            TEX_CHAIN,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_SUBRECT_DST,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_MIP0,
            dst_offset: 0,
            row_pitch: PITCH0,
            width: W0,
            height: H0,
            src_tex_id: TEX_CHAIN,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_MIP1,
            dst_offset: 0,
            row_pitch: PITCH1,
            width: W1,
            height: H1,
            src_tex_id: TEX_CHAIN,
            src_mip: 1,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_MIP2,
            dst_offset: 0,
            row_pitch: PITCH2,
            width: W2,
            height: H2,
            src_tex_id: TEX_CHAIN,
            src_mip: 2,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_UP0,
            dst_offset: 0,
            row_pitch: PITCH0,
            width: W0,
            height: H0,
            src_tex_id: TEX_UP0,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_SUB,
            dst_offset: 0,
            row_pitch: PITCH_SUB,
            width: SUB_W,
            height: SUB_H,
            src_tex_id: TEX_SUBRECT_DST,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let readbacks = [
        (BUF_RB_MIP0, (PITCH0 * H0) as usize),
        (BUF_RB_MIP1, (PITCH1 * H1) as usize),
        (BUF_RB_MIP2, (PITCH2 * H2) as usize),
        (BUF_RB_UP0, (PITCH0 * H0) as usize),
        (BUF_RB_SUB, (PITCH_SUB * SUB_H) as usize),
    ];

    let batch = exec
        .execute_batch(&resources, &[], &readbacks, &gfx_psos, &[], &cmds, None)
        .expect("execute_batch failed for NPOT HDR mip chain + subrect blit");
    assert_eq!(batch.draw_calls, 5);

    let rb_mip0 = find_rb(&batch.readback_buffers, BUF_RB_MIP0);
    let rb_mip1 = find_rb(&batch.readback_buffers, BUF_RB_MIP1);
    let rb_mip2 = find_rb(&batch.readback_buffers, BUF_RB_MIP2);
    let rb_up0 = find_rb(&batch.readback_buffers, BUF_RB_UP0);
    let rb_sub = find_rb(&batch.readback_buffers, BUF_RB_SUB);

    // Verify mip 0 (137x89) matches analytical HDR reference.
    let mut max_err_mip0 = 0.0f32;
    let mut max_hdr_val = 0.0f32;
    for y in 0..H0 {
        for x in 0..W0 {
            let got = read_rgba16f(rb_mip0, PITCH0, x, y);
            let exp = analytical_hdr((x as f32 + 0.5) / W0 as f32, (y as f32 + 0.5) / H0 as f32);
            for c in 0..4 {
                max_err_mip0 = max_err_mip0.max((got[c] - exp[c]).abs());
                max_hdr_val = max_hdr_val.max(got[c]);
            }
        }
    }
    assert!(
        max_hdr_val > 3.5,
        "expected true HDR FP16 values > 3.5, got max={max_hdr_val}"
    );
    assert!(
        max_err_mip0 <= 0.015,
        "mip0 (137x89) HDR error too large: max_err={max_err_mip0}"
    );

    // Verify mip 1 (68x44) and mip 2 (34x22) match smooth analytical HDR field.
    let mut max_err_mip1 = 0.0f32;
    for y in 0..H1 {
        for x in 0..W1 {
            let got = read_rgba16f(rb_mip1, PITCH1, x, y);
            let exp = analytical_hdr((x as f32 + 0.5) / W1 as f32, (y as f32 + 0.5) / H1 as f32);
            for c in 0..4 {
                max_err_mip1 = max_err_mip1.max((got[c] - exp[c]).abs());
            }
        }
    }
    assert!(
        max_err_mip1 <= 0.05,
        "mip1 (68x44) downsample error too large: max_err={max_err_mip1}"
    );

    let mut max_err_mip2 = 0.0f32;
    for y in 0..H2 {
        for x in 0..W2 {
            let got = read_rgba16f(rb_mip2, PITCH2, x, y);
            let exp = analytical_hdr((x as f32 + 0.5) / W2 as f32, (y as f32 + 0.5) / H2 as f32);
            for c in 0..4 {
                max_err_mip2 = max_err_mip2.max((got[c] - exp[c]).abs());
            }
        }
    }
    assert!(
        max_err_mip2 <= 0.08,
        "mip2 (34x22) downsample error too large: max_err={max_err_mip2}"
    );

    // Verify upsampled 137x89 interior (away from 2px clamp border) matches analytical HDR field.
    let mut max_err_up0 = 0.0f32;
    for y in 3..(H0 - 3) {
        for x in 3..(W0 - 3) {
            let got = read_rgba16f(rb_up0, PITCH0, x, y);
            let exp = analytical_hdr((x as f32 + 0.5) / W0 as f32, (y as f32 + 0.5) / H0 as f32);
            for c in 0..4 {
                max_err_up0 = max_err_up0.max((got[c] - exp[c]).abs());
            }
        }
    }
    assert!(
        max_err_up0 <= 0.08,
        "upsampled (137x89) interior error too large: max_err={max_err_up0}"
    );

    // Verify sub-rect CopyTextureToTextureRegion (19, 13, 73x47) is bit-exact against TEX_UP0.
    let mut subrect_mismatches = 0usize;
    for y in 0..SUB_H {
        for x in 0..SUB_W {
            let got_bits = read_rgba16f_bits(rb_sub, PITCH_SUB, x, y);
            let exp_bits = read_rgba16f_bits(rb_up0, PITCH0, SUB_X + x, SUB_Y + y);
            if got_bits != exp_bits {
                subrect_mismatches += 1;
            }
        }
    }
    eprintln!(
        "[entry948] {label}: max_hdr={max_hdr_val:.3} max_err=(mip0={max_err_mip0:.4}, mip1={max_err_mip1:.4}, mip2={max_err_mip2:.4}, up0={max_err_up0:.4}) subrect_bitexact={}/{} mismatches={subrect_mismatches}",
        (SUB_W * SUB_H) as usize - subrect_mismatches,
        SUB_W * SUB_H
    );
    assert_eq!(
        subrect_mismatches, 0,
        "sub-rect (19,13,73x47) CopyTextureToTextureRegion must be bit-exact"
    );

    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    cleanup_and_check_leaks(&mut exec, &all_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: GPU Append/Consume Counter + CopyStructureCount -> ExecuteIndirect
// ============================================================================

const APPEND_FILTER_CS_HLSL: &str = r#"
struct Survivor {
    float4 rect;  // (x0, y0, x1, y1) in 64x64 pixel coords
    float4 color; // (r, g, b, a)
};

AppendStructuredBuffer<Survivor> gSurvivors : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint cx = tid.x;
    uint cy = tid.y;
    if (cx >= 8u || cy >= 8u) {
        return;
    }

    // Deterministic filter: keeps exactly 22 of 64 candidate cells.
    if (((cx + cy * 2u) % 3u) != 0u) {
        return;
    }

    float x0 = float(cx * 8u + 1u);
    float y0 = float(cy * 8u + 1u);
    float x1 = float(cx * 8u + 7u);
    float y1 = float(cy * 8u + 7u);

    Survivor s;
    s.rect = float4(x0, y0, x1, y1);
    s.color = float4(
        (float(cx) + 1.0) / 8.0,
        (float(cy) + 1.0) / 8.0,
        0.25 + 0.5 * float((cx + cy) & 1u),
        1.0
    );
    gSurvivors.Append(s);
}
"#;

const SURVIVOR_QUAD_VS_HLSL: &str = r#"
struct Survivor {
    float4 rect;
    float4 color;
};

StructuredBuffer<Survivor> gSurvivors : register(t0);

struct VsOut {
    float4 pos   : SV_Position;
    float4 color : COLOR0;
};

VsOut main(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    Survivor s = gSurvivors[iid];
    float x0 = (s.rect.x / 64.0) * 2.0 - 1.0;
    float x1 = (s.rect.z / 64.0) * 2.0 - 1.0;
    float y0 = 1.0 - (s.rect.y / 64.0) * 2.0;
    float y1 = 1.0 - (s.rect.w / 64.0) * 2.0;

    float2 corners[6] = {
        float2(x0, y0),
        float2(x1, y0),
        float2(x1, y1),
        float2(x0, y0),
        float2(x1, y1),
        float2(x0, y1),
    };

    VsOut o;
    o.pos = float4(corners[vid], 0.5, 1.0);
    o.color = s.color;
    return o;
}
"#;

const SURVIVOR_QUAD_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos   : SV_Position;
    float4 color : COLOR0;
};

float4 main(PsIn inp) : SV_Target {
    return inp.color;
}
"#;

fn unorm8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[test]
fn entry948_append_counter_copy_structure_count_execute_indirect_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "append_counter_indirect";
    let Some((mut exec, _caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_IMG_BYTES: usize = (PITCH * H) as usize;
    const SURVIVOR_STRIDE: u64 = 32; // 2 * float4
    const SURVIVOR_BUF_BYTES: usize = (64 * SURVIVOR_STRIDE) as usize;
    const COUNTER_BYTES: usize = 256;
    const INDIRECT_BYTES: usize = 256;

    const BUF_SURVIVORS: u64 = 948301;
    const BUF_COUNTER: u64 = 948302;
    const BUF_INDIRECT: u64 = 948303;
    const TEX_OUT: u64 = 948304;
    const BUF_RB_COUNTER: u64 = 948305;
    const BUF_RB_INDIRECT: u64 = 948306;
    const BUF_RB_IMG: u64 = 948307;

    const PSO_FILTER: u64 = 948310;
    const PSO_DRAW: u64 = 948311;

    let (cs_spv, cs_b) = compile_hlsl_stage(
        "entry948_append_filter.hlsl",
        APPEND_FILTER_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry948_survivor_vs.hlsl",
        SURVIVOR_QUAD_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry948_survivor_ps.hlsl",
        SURVIVOR_QUAD_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_cs_u0 = find_binding(&cs_b, &[4], 0);
    let b_cs_u0_ctr = find_binding(&cs_b, &[9], 0);
    let b_vs_t0 = find_binding(&vs_b, &[2], 0);

    let resources = [
        make_buffer_spec(BUF_SURVIVORS, SURVIVOR_BUF_BYTES as u64, false, false),
        make_buffer_spec(BUF_COUNTER, COUNTER_BYTES as u64, false, false),
        make_buffer_spec(BUF_INDIRECT, INDIRECT_BYTES as u64, false, false),
        make_tex2d_spec(TEX_OUT, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB_COUNTER, COUNTER_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_INDIRECT, INDIRECT_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_IMG, RB_IMG_BYTES as u64, false, true),
    ];

    let compute_psos = [D3d12ExecComputePsoSpec {
        id: PSO_FILTER,
        cs_spirv: cs_spv,
        bindings: cs_b,
    }];

    let gfx_psos = [base_gfx_pso(
        PSO_DRAW,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        Vec::new(),
        Vec::new(),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    )];

    // Initial D3D12_DRAW_ARGUMENTS: { VertexCountPerInstance=6, InstanceCount=0, StartVertex=0, StartInstance=0 }
    let mut init_indirect = Vec::with_capacity(16);
    init_indirect.extend_from_slice(&6u32.to_le_bytes());
    init_indirect.extend_from_slice(&0u32.to_le_bytes());
    init_indirect.extend_from_slice(&0u32.to_le_bytes());
    init_indirect.extend_from_slice(&0u32.to_le_bytes());

    let clear_rgba = [12u8, 18, 28, 255];
    let clear_f = [
        clear_rgba[0] as f32 / 255.0,
        clear_rgba[1] as f32 / 255.0,
        clear_rgba[2] as f32 / 255.0,
        1.0,
    ];

    let cmds = vec![
        // Reset UAV counter to 0 and seed D3D12_DRAW_ARGUMENTS template {6, 0, 0, 0}.
        barrier_cmd(
            BUF_COUNTER,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        barrier_cmd(
            BUF_INDIRECT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::FillBuffer {
            dst_id: BUF_COUNTER,
            dst_offset: 0,
            num_bytes: 16,
            pattern: vec![0, 0, 0, 0],
        },
        D3d12ExecCommand::FillBuffer {
            dst_id: BUF_INDIRECT,
            dst_offset: 0,
            num_bytes: 16,
            pattern: init_indirect,
        },
        // Compute Pass: filter 8x8 candidates and Append() survivors + atomic UAV counter.
        barrier_cmd(
            BUF_SURVIVORS,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            BUF_COUNTER,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_FILTER,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_u0.spirv_binding,
                    kind: b_cs_u0.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_SURVIVORS,
                        offset: 0,
                        size: SURVIVOR_BUF_BYTES as u64,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_u0_ctr.spirv_binding,
                    kind: b_cs_u0_ctr.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_COUNTER,
                        offset: 0,
                        size: COUNTER_BYTES as u64,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        // CopyStructureCount: copy 4-byte UAV counter -> D3D12_DRAW_ARGUMENTS.InstanceCount (offset 4).
        barrier_cmd(
            BUF_COUNTER,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_INDIRECT,
            dst_offset: 4,
            src_id: BUF_COUNTER,
            src_offset: 0,
            num_bytes: 4,
        },
        // Graphics Pass: DrawIndirect draws ONLY the surviving items.
        barrier_cmd(
            BUF_SURVIVORS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            BUF_INDIRECT,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        barrier_cmd(
            TEX_OUT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_OUT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_f,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_OUT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawIndirect {
            pso_id: PSO_DRAW,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_vs_t0.spirv_binding,
                kind: b_vs_t0.kind,
                stages: SHADER_STAGE_VERTEX_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: BUF_SURVIVORS,
                    offset: 0,
                    size: SURVIVOR_BUF_BYTES as u64,
                },
            }],
            arg_buf_id: BUF_INDIRECT,
            arg_offset: 0,
            count_buf_id: None,
            count_offset: 0,
            max_count: 1,
            stride: 16,
        },
        // Readbacks
        barrier_cmd(
            BUF_INDIRECT,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_OUT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_RB_COUNTER,
            dst_offset: 0,
            src_id: BUF_COUNTER,
            src_offset: 0,
            num_bytes: 16,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_RB_INDIRECT,
            dst_offset: 0,
            src_id: BUF_INDIRECT,
            src_offset: 0,
            num_bytes: 16,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_IMG,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: TEX_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let readbacks = [
        (BUF_RB_COUNTER, COUNTER_BYTES),
        (BUF_RB_INDIRECT, INDIRECT_BYTES),
        (BUF_RB_IMG, RB_IMG_BYTES),
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[],
            &readbacks,
            &gfx_psos,
            &compute_psos,
            &cmds,
            None,
        )
        .expect(
            "execute_batch failed for AppendStructuredBuffer + CopyStructureCount + DrawIndirect",
        );
    assert_eq!(batch.compute_dispatches, 1);
    assert_eq!(batch.draw_calls, 1);

    let rb_ctr = find_rb(&batch.readback_buffers, BUF_RB_COUNTER);
    let rb_ind = find_rb(&batch.readback_buffers, BUF_RB_INDIRECT);
    let rb_img = find_rb(&batch.readback_buffers, BUF_RB_IMG);

    let mut expected_survivors = 0u32;
    for cy in 0..8u32 {
        for cx in 0..8u32 {
            if (cx + cy * 2) % 3 == 0 {
                expected_survivors += 1;
            }
        }
    }
    assert_eq!(expected_survivors, 22);

    let gpu_counter = read_u32_le(rb_ctr, 0);
    let ind_args = [
        read_u32_le(rb_ind, 0),
        read_u32_le(rb_ind, 4),
        read_u32_le(rb_ind, 8),
        read_u32_le(rb_ind, 12),
    ];
    assert_eq!(
        gpu_counter, expected_survivors,
        "AppendStructuredBuffer UAV counter mismatch"
    );
    assert_eq!(
        ind_args,
        [6, expected_survivors, 0, 0],
        "CopyStructureCount indirect draw args mismatch"
    );

    let mut mismatches = 0usize;
    let mut survivor_pixels = 0usize;
    let mut background_pixels = 0usize;
    for y in 0..H {
        for x in 0..W {
            let cx = x / 8;
            let cy = y / 8;
            let lx = x % 8;
            let ly = y % 8;
            let in_quad = (1..7).contains(&lx) && (1..7).contains(&ly);
            let survives = (cx + cy * 2) % 3 == 0;
            let exp = if survives && in_quad {
                survivor_pixels += 1;
                [
                    unorm8((cx as f32 + 1.0) / 8.0),
                    unorm8((cy as f32 + 1.0) / 8.0),
                    unorm8(0.25 + 0.5 * ((cx + cy) & 1) as f32),
                    255,
                ]
            } else {
                background_pixels += 1;
                clear_rgba
            };
            let got = read_rgba8(rb_img, PITCH, x, y);
            let diff = got[0]
                .abs_diff(exp[0])
                .max(got[1].abs_diff(exp[1]))
                .max(got[2].abs_diff(exp[2]))
                .max(got[3].abs_diff(exp[3]));
            if diff > 1 {
                mismatches += 1;
            }
        }
    }
    eprintln!(
        "[entry948] {label}: counter={gpu_counter} ind_args={ind_args:?} survivor_px={survivor_pixels} bg_px={background_pixels} mismatches={mismatches}"
    );
    assert_eq!(survivor_pixels, (expected_survivors * 36) as usize);
    assert_eq!(mismatches, 0, "rendered survivor pixels mismatch");

    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    cleanup_and_check_leaks(&mut exec, &all_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: Depth-Fail Two-Sided Stencil Shadow Volumes (Carmack's Reverse)
// ============================================================================

const POS_COLOR_VS_HLSL: &str = r#"
struct VsIn {
    float3 pos   : POSITION0;
    float4 color : COLOR0;
};

struct VsOut {
    float4 pos   : SV_Position;
    float4 color : COLOR0;
};

VsOut main(VsIn inp) {
    VsOut o;
    o.pos = float4(inp.pos, 1.0);
    o.color = inp.color;
    return o;
}
"#;

const POS_COLOR_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos   : SV_Position;
    float4 color : COLOR0;
};

float4 main(PsIn inp) : SV_Target {
    return inp.color;
}
"#;

const SHADOW_VOL_VS_HLSL: &str = r#"
struct VsIn {
    float3 pos : POSITION0;
};

float4 main(VsIn inp) : SV_Position {
    return float4(inp.pos, 1.0);
}
"#;

const SHADOW_DARKEN_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 main(PsIn inp) : SV_Target {
    return float4(0.0, 0.0, 0.0, 0.6);
}
"#;

fn push_scene_quad(out: &mut Vec<u8>, x0: f32, y0: f32, x1: f32, y1: f32, z: f32, color: [f32; 4]) {
    let verts = [
        [x0, y0, z],
        [x1, y0, z],
        [x1, y1, z],
        [x0, y0, z],
        [x1, y1, z],
        [x0, y1, z],
    ];
    for p in verts {
        for f in p {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for c in color {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
}

/// Builds a watertight closed 3D shadow-volume hexahedron connecting the front cap at `z_front`
/// to the shifted back cap at `z_back`. Returns `(vertex_bytes, vertex_count)` with all
/// back-facing triangles ordered before front-facing triangles so `INCR_SAT`/`DECR_SAT` from
/// stencil=0 never underflows on pixels where both front and back faces fail depth.
#[allow(clippy::too_many_arguments)]
fn build_closed_shadow_volume(
    fx0: f32,
    fy_top: f32,
    fx1: f32,
    fy_bot: f32,
    z_front: f32,
    dx: f32,
    dy: f32,
    z_back: f32,
) -> (Vec<u8>, u32) {
    // Front cap corners (TL, TR, BR, BL) in NDC (+X right, +Y up, +Z away).
    let f_tl = [fx0, fy_top, z_front];
    let f_tr = [fx1, fy_top, z_front];
    let f_br = [fx1, fy_bot, z_front];
    let f_bl = [fx0, fy_bot, z_front];

    // Back cap corners shifted by (+dx, +dy) in NDC.
    let b_tl = [fx0 + dx, fy_top + dy, z_back];
    let b_tr = [fx1 + dx, fy_top + dy, z_back];
    let b_br = [fx1 + dx, fy_bot + dy, z_back];
    let b_bl = [fx0 + dx, fy_bot + dy, z_back];

    // Outward-facing triangles (CW when viewed from outside in D3D12 screen space):
    // Since the volume shifts (+dx, dy) = (+right, -up) as +z increases:
    //   - Back-facing relative to camera (outward normal has nz > 0, CCW in screen space, det < 0):
    //     Back cap (+Z), Left wall (-X, +Z), Top wall (+Y, +Z).
    //   - Front-facing relative to camera (outward normal has nz < 0, CW in screen space, det > 0):
    //     Front cap (-Z), Right wall (+X, -Z), Bottom wall (-Y, -Z).
    let tris: [[[f32; 3]; 3]; 12] = [
        // --- BACK-FACING (emitted first) ---
        // Back cap
        [b_tl, b_br, b_tr],
        [b_tl, b_bl, b_br],
        // Left wall
        [f_tl, f_bl, b_bl],
        [f_tl, b_bl, b_tl],
        // Top wall
        [f_tl, b_tl, b_tr],
        [f_tl, b_tr, f_tr],
        // --- FRONT-FACING (emitted second) ---
        // Front cap
        [f_tl, f_tr, f_br],
        [f_tl, f_br, f_bl],
        // Right wall
        [f_tr, b_tr, b_br],
        [f_tr, b_br, f_br],
        // Bottom wall
        [f_bl, f_br, b_br],
        [f_bl, b_br, b_bl],
    ];

    // Sanity check winding orientation in screen space (+sx right, +sy down):
    // det = (b.sx - a.sx)*(c.sy - a.sy) - (b.sy - a.sy)*(c.sx - a.sx)
    // > 0 => CW (front-facing with front_ccw = false), < 0 => CCW (back-facing).
    let to_screen = |p: [f32; 3]| -> (f32, f32) { ((p[0] + 1.0) * 32.0, (1.0 - p[1]) * 32.0) };
    for (idx, tri) in tris.iter().enumerate() {
        let a = to_screen(tri[0]);
        let b = to_screen(tri[1]);
        let c = to_screen(tri[2]);
        let det = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
        if idx < 6 {
            assert!(
                det < -1e-3,
                "shadow volume tri {idx} expected BACK-facing (det < 0), got det={det}"
            );
        } else {
            assert!(
                det > 1e-3,
                "shadow volume tri {idx} expected FRONT-facing (det > 0), got det={det}"
            );
        }
    }

    let mut bytes = Vec::with_capacity(12 * 3 * 12);
    for tri in tris {
        for v in tri {
            for f in v {
                bytes.extend_from_slice(&f.to_le_bytes());
            }
        }
    }
    (bytes, 36)
}

#[test]
fn entry948_carmacks_reverse_stencil_shadow_volume_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "carmacks_reverse_shadow_vol";
    let Some((mut exec, _caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_IMG_BYTES: usize = (PITCH * H) as usize;

    // Scene geometry in NDC:
    // Floor at z = 0.70 covering [-1, 1] x [-1, 1].
    // Occluder at z = 0.30 covering x in [-0.375, 0.125] (px 20..36), y in [-0.125, 0.375] (px 20..36).
    const OCC_X0: f32 = -0.375;
    const OCC_X1: f32 = 0.125;
    const OCC_Y_TOP: f32 = 0.375;
    const OCC_Y_BOT: f32 = -0.125;
    const Z_OCC: f32 = 0.30;
    const Z_FLOOR: f32 = 0.70;

    // Closed shadow volume from z_front = 0.32 to z_back = 0.90, shifting (+0.375, -0.375) in NDC
    // (+12px right, +12px down in screen space).
    // At the floor plane z = 0.70, interpolation t = (0.70 - 0.32) / (0.90 - 0.32) = 0.38 / 0.58.
    const Z_VOL_FRONT: f32 = 0.32;
    const Z_VOL_BACK: f32 = 0.90;
    const VOL_DX: f32 = 0.375;
    const VOL_DY: f32 = -0.375;

    let floor_color = [200.0 / 255.0, 210.0 / 255.0, 220.0 / 255.0, 1.0];
    let occ_color = [220.0 / 255.0, 80.0 / 255.0, 60.0 / 255.0, 1.0];

    let mut scene_vb = Vec::new();
    push_scene_quad(&mut scene_vb, -1.0, 1.0, 1.0, -1.0, Z_FLOOR, floor_color);
    push_scene_quad(
        &mut scene_vb,
        OCC_X0,
        OCC_Y_TOP,
        OCC_X1,
        OCC_Y_BOT,
        Z_OCC,
        occ_color,
    );
    let scene_vert_count = 12u32;

    let (vol_vb, vol_vert_count) = build_closed_shadow_volume(
        OCC_X0,
        OCC_Y_TOP,
        OCC_X1,
        OCC_Y_BOT,
        Z_VOL_FRONT,
        VOL_DX,
        VOL_DY,
        Z_VOL_BACK,
    );

    const BUF_SCENE_VB: u64 = 948401;
    const BUF_VOL_VB: u64 = 948402;
    const TEX_COLOR: u64 = 948403;
    const TEX_DSV: u64 = 948404;
    const BUF_RB_IMG: u64 = 948405;

    const PSO_SCENE: u64 = 948410;
    const PSO_SHADOW_VOL: u64 = 948411;
    const PSO_COMPOSITE: u64 = 948412;

    let (scene_vs_spv, scene_vs_b) = compile_hlsl_stage(
        "entry948_scene_vs.hlsl",
        POS_COLOR_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (scene_ps_spv, scene_ps_b) = compile_hlsl_stage(
        "entry948_scene_ps.hlsl",
        POS_COLOR_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (vol_vs_spv, vol_vs_b) = compile_hlsl_stage(
        "entry948_shadow_vol_vs.hlsl",
        SHADOW_VOL_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (fs_vs_spv, fs_vs_b) = compile_hlsl_stage(
        "entry948_shadow_fs_vs.hlsl",
        FULLSCREEN_TRI_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (darken_ps_spv, darken_ps_b) = compile_hlsl_stage(
        "entry948_shadow_darken_ps.hlsl",
        SHADOW_DARKEN_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let resources = [
        make_buffer_spec(BUF_SCENE_VB, scene_vb.len() as u64, true, false),
        make_buffer_spec(BUF_VOL_VB, vol_vb.len() as u64, true, false),
        make_tex2d_spec(TEX_COLOR, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(TEX_DSV, W, H, 1, DXGI_FORMAT_D24_UNORM_S8_UINT, true, false),
        make_buffer_spec(BUF_RB_IMG, RB_IMG_BYTES as u64, false, true),
    ];

    // Pass 1 PSO: Render floor + occluder with depth write enabled.
    let mut pso_scene = base_gfx_pso(
        PSO_SCENE,
        scene_vs_spv,
        Some(scene_ps_spv),
        merge_bindings(&[&scene_vs_b, &scene_ps_b]),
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
                dxgi_format: 2, // DXGI_FORMAT_R32G32B32A32_FLOAT
                input_slot: 0,
                aligned_byte_offset: 12,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        DXGI_FORMAT_D24_UNORM_S8_UINT,
    );
    pso_scene.depth_enable = true;
    pso_scene.depth_write = true;
    pso_scene.depth_func = D3D12_COMPARISON_FUNC_LESS;

    // Pass 2 PSO: Carmack's Reverse two-sided depth-fail stencil shadow volume pass.
    let mut pso_vol = base_gfx_pso(
        PSO_SHADOW_VOL,
        vol_vs_spv,
        None,
        vol_vs_b,
        vec![("POSITION".to_string(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        DXGI_FORMAT_D24_UNORM_S8_UINT,
    );
    pso_vol.cull_mode = D3D12_CULL_MODE_NONE;
    pso_vol.front_ccw = false;
    pso_vol.depth_enable = true;
    pso_vol.depth_write = false;
    pso_vol.depth_func = D3D12_COMPARISON_FUNC_LESS;
    pso_vol.write_mask[0] = 0; // Depth-stencil only; do not touch color target.
    pso_vol.stencil_enable = true;
    pso_vol.stencil_read_mask = 0xFF;
    pso_vol.stencil_write_mask = 0xFF;
    pso_vol.back_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_INCR_SAT,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    };
    pso_vol.front_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_DECR_SAT,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    };

    // Pass 3 PSO: Fullscreen darkening composite where stencil != 0.
    let mut pso_comp = base_gfx_pso(
        PSO_COMPOSITE,
        fs_vs_spv,
        Some(darken_ps_spv),
        merge_bindings(&[&fs_vs_b, &darken_ps_b]),
        Vec::new(),
        Vec::new(),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        DXGI_FORMAT_D24_UNORM_S8_UINT,
    );
    pso_comp.depth_enable = false;
    pso_comp.depth_write = false;
    pso_comp.stencil_enable = true;
    pso_comp.stencil_read_mask = 0xFF;
    pso_comp.stencil_write_mask = 0x00;
    let stencil_not_eq = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_NOT_EQUAL,
    };
    pso_comp.front_stencil = stencil_not_eq;
    pso_comp.back_stencil = stencil_not_eq;
    pso_comp.blend_enable[0] = true;
    pso_comp.src_blend[0] = D3D12_BLEND_SRC_ALPHA;
    pso_comp.dst_blend[0] = D3D12_BLEND_INV_SRC_ALPHA;
    pso_comp.blend_op[0] = D3D12_BLEND_OP_ADD;
    pso_comp.src_blend_alpha[0] = D3D12_BLEND_ZERO;
    pso_comp.dst_blend_alpha[0] = D3D12_BLEND_ONE;
    pso_comp.blend_op_alpha[0] = D3D12_BLEND_OP_ADD;

    let gfx_psos = [pso_scene, pso_vol, pso_comp];
    let uploads: [(u64, &[u8]); 2] = [(BUF_SCENE_VB, &scene_vb), (BUF_VOL_VB, &vol_vb)];

    let cmds = vec![
        barrier_cmd(
            TEX_COLOR,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        barrier_cmd(
            TEX_DSV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_COLOR,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: TEX_DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 3, // Depth + Stencil
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_COLOR, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(TEX_DSV, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        // Pass 1: Render floor + occluder.
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_SCENE_VB, 0, 28)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SCENE,
            bindings: Vec::new(),
            vertex_count: scene_vert_count,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 2: Single two-sided depth-fail stencil shadow volume pass.
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_VOL_VB, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SHADOW_VOL,
            bindings: Vec::new(),
            vertex_count: vol_vert_count,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 3: Fullscreen darkening composite where stencil != 0.
        D3d12ExecCommand::SetStencilRef(0),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_COMPOSITE,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_COLOR,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_IMG,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: TEX_COLOR,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let readbacks = [(BUF_RB_IMG, RB_IMG_BYTES)];

    let batch = exec
        .execute_batch(
            &resources,
            &uploads,
            &readbacks,
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch failed for Carmack's Reverse shadow volume");
    assert_eq!(batch.draw_calls, 3);

    let rb_img = find_rb(&batch.readback_buffers, BUF_RB_IMG);

    // Compute exact cross-section of the shadow volume at the floor plane z = Z_FLOOR (0.70).
    let t_floor = (Z_FLOOR - Z_VOL_FRONT) / (Z_VOL_BACK - Z_VOL_FRONT);
    let sh_x0 = OCC_X0 + VOL_DX * t_floor;
    let sh_x1 = OCC_X1 + VOL_DX * t_floor;
    let sh_y_top = OCC_Y_TOP + VOL_DY * t_floor;
    let sh_y_bot = OCC_Y_BOT + VOL_DY * t_floor;

    let lit_floor_rgba = [200u8, 210, 220, 255];
    let shadow_floor_rgba = [80u8, 84, 88, 255]; // 0.4 * lit_floor
    let occ_rgba = [220u8, 80, 60, 255];

    let eps = 0.04f32; // ~1.3px margin around edges
    let mut occ_ok = 0usize;
    let mut shadow_ok = 0usize;
    let mut lit_ok = 0usize;
    let mut interior_mismatches = 0usize;

    for y in 0..H {
        for x in 0..W {
            let ndc_x = ((x as f32 + 0.5) / W as f32) * 2.0 - 1.0;
            let ndc_y = 1.0 - ((y as f32 + 0.5) / H as f32) * 2.0;

            let in_occ_inner = ndc_x > OCC_X0 + eps
                && ndc_x < OCC_X1 - eps
                && ndc_y > OCC_Y_BOT + eps
                && ndc_y < OCC_Y_TOP - eps;
            let near_occ = ndc_x > OCC_X0 - eps
                && ndc_x < OCC_X1 + eps
                && ndc_y > OCC_Y_BOT - eps
                && ndc_y < OCC_Y_TOP + eps;

            let in_sh_inner = ndc_x > sh_x0 + eps
                && ndc_x < sh_x1 - eps
                && ndc_y > sh_y_bot + eps
                && ndc_y < sh_y_top - eps;
            let near_sh = ndc_x > sh_x0 - eps
                && ndc_x < sh_x1 + eps
                && ndc_y > sh_y_bot - eps
                && ndc_y < sh_y_top + eps;

            let got = read_rgba8(rb_img, PITCH, x, y);
            let close = |a: [u8; 4], b: [u8; 4]| {
                a[0].abs_diff(b[0])
                    .max(a[1].abs_diff(b[1]))
                    .max(a[2].abs_diff(b[2]))
                    .max(a[3].abs_diff(b[3]))
                    <= 2
            };

            if in_occ_inner {
                if close(got, occ_rgba) {
                    occ_ok += 1;
                } else {
                    interior_mismatches += 1;
                }
            } else if in_sh_inner && !near_occ {
                if close(got, shadow_floor_rgba) {
                    shadow_ok += 1;
                } else {
                    interior_mismatches += 1;
                }
            } else if !near_occ && !near_sh {
                if close(got, lit_floor_rgba) {
                    lit_ok += 1;
                } else {
                    interior_mismatches += 1;
                }
            }
        }
    }

    eprintln!(
        "[entry948] {label}: occ_ok={occ_ok} shadow_ok={shadow_ok} lit_ok={lit_ok} interior_mismatches={interior_mismatches}"
    );
    assert!(
        occ_ok >= 160,
        "expected unshadowed occluder interior >= 160 px, got {occ_ok}"
    );
    assert!(
        shadow_ok >= 100,
        "expected shadowed floor interior >= 100 px, got {shadow_ok}"
    );
    assert!(
        lit_ok >= 3200,
        "expected lit floor interior >= 3200 px, got {lit_ok}"
    );
    assert_eq!(
        interior_mismatches, 0,
        "Carmack's Reverse shadow volume interior pixel mismatch"
    );

    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    cleanup_and_check_leaks(&mut exec, &all_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
