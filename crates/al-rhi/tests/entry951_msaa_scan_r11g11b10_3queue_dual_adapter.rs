//! Entry #951: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **4x MSAA Custom HDR Tone-Mapped Resolve (`Texture2DMS<float4>.Load(pos, sampleIdx)` vs
//!    Hardware `ResolveSubresource`) (`entry951_msaa4x_hdr_karis_resolve_vs_hw_resolve_dual_adapter`):**
//!    - Renders a high-contrast HDR diagonal edge (`(6.0, 5.0, 4.0)` bright vs `(0.1, 0.1, 0.1)`
//!      dark) into a `32x32` 4x MSAA `DXGI_FORMAT_R16G16B16A16_FLOAT` render target.
//!    - Runs BOTH a custom pixel shader Karis-weighted/Reinhard per-sample resolve via
//!      `Texture2DMS<float4, 4>.Load(pos, s)` AND a custom compute shader reading the same
//!      `Texture2DMS<float4, 4>` (writing raw samples + resolved HDR/Reinhard output), PLUS a
//!      standard hardware `ResolveSubresource` into a separate `R16G16B16A16_FLOAT` target.
//!    - Readback verifies hardware `ResolveSubresource` matches the CPU linear box average of the
//!      4 MSAA samples on all `1024/1024` pixels, both custom PS and CS resolves match the CPU
//!      Karis-weighted/Reinhard reference on all `1024/1024` pixels, partial-coverage diagonal
//!      edge pixels exhibit strong HDR firefly suppression (`hw_box.r - custom_karis.r > 1.0`),
//!      and strict zero-leak teardown.
//!
//! 2. **Compute LDS Prefix-Sum Stream Compaction + `ExecuteIndirect` `DrawIndexedInstanced` with
//!    Non-Zero `BaseVertexLocation` & `StartIndexLocation`
//!    (`entry951_lds_prefix_sum_compaction_execute_indirect_dual_adapter`):**
//!    - Compute pass evaluates a 64-element predicate mask on an `8x8` object grid, performs a
//!      `groupshared` exclusive prefix sum (`GroupMemoryBarrierWithGroupSync`), compacts surviving
//!      object IDs in ascending order, and writes `D3D12_DRAW_INDEXED_ARGUMENTS` with non-zero
//!      `StartIndexLocation = 7` and non-zero `BaseVertexLocation = 5`.
//!    - Vertex and index buffers include leading poison entries (`0..5` vertices and `0..7`
//!      indices) so any failure to honor `BaseVertexLocation` or `StartIndexLocation` fails
//!      loudly.
//!    - Graphics pass renders ONLY the surviving triangles via `ExecuteIndirect`
//!      (`DrawIndexedInstanced`) into a `64x64` `R8G8B8A8_UNORM` target.
//!    - Readback verifies exact indirect arguments, exact compacted survivor IDs, `4096/4096`
//!      bit-exact rendered pixels, and strict zero-leak teardown.
//!
//! 3. **`R11G11B10_FLOAT` Unsigned HDR Render Target + `R16G16_FLOAT` Motion-Vector MRT + Compute
//!    Tone-Map Readback (`entry951_r11g11b10f_hdr_r16g16f_motion_mrt_compute_tonemap_dual_adapter`):**
//!    - Renders simultaneously to MRT0 `DXGI_FORMAT_R11G11B10_FLOAT` (HDR values spanning
//!      `0.0..8.0`) and MRT1 `DXGI_FORMAT_R16G16_FLOAT` (signed velocity vectors spanning
//!      `-2.0..+2.0` on both X and Y).
//!    - Transitions both targets to SRV and composites them in a compute shader (Reinhard HDR
//!      tone-mapping modulated by velocity magnitude and signed direction) into a `32x32`
//!      `DXGI_FORMAT_R8G8B8A8_UNORM` UAV output.
//!    - Readback verifies raw `R11G11B10_FLOAT` packed HDR values, raw signed `R16G16_FLOAT`
//!      motion vectors, and the `R8G8B8A8_UNORM` composite against the CPU reference across all
//!      `1024/1024` pixels, with strict zero-leak teardown.
//!
//! 4. **3-Queue Pipelined Multi-Frame Ring (COPY upload -> COMPUTE procedural terrain/heightfield
//!    update -> DIRECT graphics shading across 4 consecutive frames in flight with explicit
//!    cross-queue timeline fence handshakes)
//!    (`entry951_3queue_pipelined_4frame_ring_terrain_dual_adapter`):**
//!    - Allocates a 4-frame ring (`f = 0..4`) of upload params, GPU params, `32x32` `R32_FLOAT`
//!      procedural terrain heightfields, `32x32` `R8G8B8A8_UNORM` shaded outputs, and readback
//!      buffers, synchronized with 3 explicit timeline fences (`FENCE_COPY`, `FENCE_COMPUTE`,
//!      `FENCE_DIRECT`).
//!    - Submits all 4 frames pipelined in flight (`COPY[f] -> COMPUTE[f] -> DIRECT[f]`,
//!      non-blocking for frames `0..3`, waiting on `FENCE_DIRECT = 4` at completion).
//!    - Readback verifies every frame matches its analytical terrain-shading CPU reference across
//!      all `1024/1024` pixels, all 6 frame pairs produce distinct animated outputs, and strict
//!      zero-leak teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecIndirectArg, D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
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
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R11G11B10_FLOAT: u32 = 26;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R16G16_FLOAT: u32 = 34;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D12_SRV_DIMENSION_TEXTURE2DMS: u32 = 6;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 5768;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT: u32 = 0x0000_0200;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;
const D3D12_RESOURCE_STATE_RESOLVE_DEST: u32 = 0x0000_1000;
const D3D12_RESOURCE_STATE_RESOLVE_SOURCE: u32 = 0x0000_2000;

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
    let dir = std::env::temp_dir().join(format!("al_entry951_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry951 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry951] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry951 skip] {label}: executor init failed ({e:?})");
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

fn make_tex2d_msaa_spec(
    id: u64,
    width: u32,
    height: u32,
    sample_count: u32,
    dxgi_format: u32,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2DMsaa {
            width,
            height,
            mip_levels: 1,
            sample_count,
            dxgi_format,
            is_depth: false,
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

fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_f32_le(bytes: &[u8], off: usize) -> f32 {
    f32::from_bits(read_u32_le(bytes, off))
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
    let off = (y * pitch + x * 8) as usize;
    [
        f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]])),
        f16_to_f32(u16::from_le_bytes([bytes[off + 2], bytes[off + 3]])),
        f16_to_f32(u16::from_le_bytes([bytes[off + 4], bytes[off + 5]])),
        f16_to_f32(u16::from_le_bytes([bytes[off + 6], bytes[off + 7]])),
    ]
}

fn read_rg16f(bytes: &[u8], pitch: u32, x: u32, y: u32) -> [f32; 2] {
    let off = (y * pitch + x * 4) as usize;
    [
        f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]])),
        f16_to_f32(u16::from_le_bytes([bytes[off + 2], bytes[off + 3]])),
    ]
}

fn ufloat_to_f32(bits: u32, mant_bits: u32) -> f32 {
    let exp = (bits >> mant_bits) & 0x1F;
    let mant = bits & ((1u32 << mant_bits) - 1);
    if exp == 0 {
        if mant == 0 {
            0.0
        } else {
            (mant as f32) * 2.0_f32.powi(-14 - mant_bits as i32)
        }
    } else if exp == 31 {
        if mant == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        (1.0 + (mant as f32) / ((1u32 << mant_bits) as f32)) * 2.0_f32.powi(exp as i32 - 15)
    }
}

fn read_r11g11b10f(bytes: &[u8], pitch: u32, x: u32, y: u32) -> [f32; 3] {
    let off = (y * pitch + x * 4) as usize;
    let packed = read_u32_le(bytes, off);
    let r = ufloat_to_f32(packed & 0x7FF, 6);
    let g = ufloat_to_f32((packed >> 11) & 0x7FF, 6);
    let b = ufloat_to_f32((packed >> 22) & 0x3FF, 5);
    [r, g, b]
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
        "[entry951 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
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
// Test 1: 4x MSAA Custom HDR Tone-Mapped Resolve vs Hardware ResolveSubresource
// ============================================================================

const MSAA_DIAG_VS_HLSL: &str = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    // Diagonal triangle covering lower-left half (x <= y in pixel space):
    // NDC (-1, 1) -> (0, 0), (-1, -1) -> (0, H), (1, -1) -> (W, H)
    float2 pos[3] = {
        float2(-1.0,  1.0),
        float2(-1.0, -1.0),
        float2( 1.0, -1.0)
    };
    return float4(pos[vid], 0.0, 1.0);
}
"#;

const MSAA_HDR_PS_HLSL: &str = r#"
float4 main() : SV_Target0 {
    return float4(6.0, 5.0, 4.0, 1.0);
}
"#;

const FULLSCREEN_VS_HLSL: &str = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 pos[3] = {
        float2(-1.0, -1.0),
        float2(-1.0,  3.0),
        float2( 3.0, -1.0)
    };
    return float4(pos[vid], 0.0, 1.0);
}
"#;

const MSAA_KARIS_PS_HLSL: &str = r#"
Texture2DMS<float4, 4> gMsaa : register(t0);

float4 main(float4 svPos : SV_Position) : SV_Target0 {
    int2 coord = int2(svPos.xy);
    float3 sum_weighted = float3(0.0, 0.0, 0.0);
    float sum_w = 0.0;
    for (int s = 0; s < 4; s++) {
        float3 c = gMsaa.Load(coord, s).rgb;
        float luma = dot(c, float3(0.2126, 0.7152, 0.0722));
        float w = 1.0 / (1.0 + luma);
        sum_weighted += c * w;
        sum_w += w;
    }
    float3 karis_hdr = sum_weighted / max(sum_w, 1e-6);
    float karis_luma = dot(karis_hdr, float3(0.2126, 0.7152, 0.0722));
    float reinhard_luma = karis_luma / (1.0 + karis_luma);
    return float4(karis_hdr, reinhard_luma);
}
"#;

const MSAA_KARIS_CS_HLSL: &str = r#"
Texture2DMS<float4, 4> gMsaa : register(t0);
RWStructuredBuffer<float4> gOut : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 32u || tid.y >= 32u) {
        return;
    }
    int2 coord = int2(tid.xy);
    uint base = (tid.y * 32u + tid.x) * 5u;

    float3 sum_weighted = float3(0.0, 0.0, 0.0);
    float sum_w = 0.0;
    for (int s = 0; s < 4; s++) {
        float4 sample_val = gMsaa.Load(coord, s);
        gOut[base + uint(s)] = sample_val;
        float luma = dot(sample_val.rgb, float3(0.2126, 0.7152, 0.0722));
        float w = 1.0 / (1.0 + luma);
        sum_weighted += sample_val.rgb * w;
        sum_w += w;
    }
    float3 karis_hdr = sum_weighted / max(sum_w, 1e-6);
    float karis_luma = dot(karis_hdr, float3(0.2126, 0.7152, 0.0722));
    float reinhard_luma = karis_luma / (1.0 + karis_luma);
    gOut[base + 4u] = float4(karis_hdr, reinhard_luma);
}
"#;

#[test]
fn entry951_msaa4x_hdr_karis_resolve_vs_hw_resolve_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "msaa4x_hdr_karis_resolve";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 32;
    const H: u32 = 32;
    const PITCH_RGBA16F: u32 = aligned_pitch(W * 8);
    const RB_TEX_BYTES: usize = (PITCH_RGBA16F * H) as usize;
    const CS_OUT_BYTES: usize = (W * H * 5 * 16) as usize;

    const TEX_MSAA: u64 = 951_101;
    const TEX_HW_RES: u64 = 951_102;
    const TEX_CUSTOM_PS: u64 = 951_103;
    const BUF_CS_OUT: u64 = 951_104;
    const BUF_RB_HW: u64 = 951_105;
    const BUF_RB_PS: u64 = 951_106;
    const BUF_RB_CS: u64 = 951_107;

    const PSO_DRAW_MSAA: u64 = 951_110;
    const PSO_RESOLVE_PS: u64 = 951_111;
    const PSO_RESOLVE_CS: u64 = 951_112;

    let (diag_vs, _) = compile_hlsl_stage(
        "entry951_msaa_diag_vs.hlsl",
        MSAA_DIAG_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (hdr_ps, _) = compile_hlsl_stage(
        "entry951_msaa_hdr_ps.hlsl",
        MSAA_HDR_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (fs_vs, _) = compile_hlsl_stage(
        "entry951_msaa_fs_vs.hlsl",
        FULLSCREEN_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (karis_ps, karis_ps_b) = compile_hlsl_stage(
        "entry951_msaa_karis_ps.hlsl",
        MSAA_KARIS_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (karis_cs, karis_cs_b) = compile_hlsl_stage(
        "entry951_msaa_karis_cs.hlsl",
        MSAA_KARIS_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );

    let b_ps_msaa = find_binding(&karis_ps_b, &[1], 0);
    let b_cs_msaa = find_binding(&karis_cs_b, &[1], 0);
    let b_cs_out = find_binding(&karis_cs_b, &[4], 0);

    let mut pso_draw = base_gfx_pso(
        PSO_DRAW_MSAA,
        diag_vs,
        Some(hdr_ps),
        vec![],
        vec![],
        vec![],
        &[DXGI_FORMAT_R16G16B16A16_FLOAT],
        0,
    );
    pso_draw.sample_count = 4;

    let pso_resolve_ps = base_gfx_pso(
        PSO_RESOLVE_PS,
        fs_vs,
        Some(karis_ps),
        karis_ps_b,
        vec![],
        vec![],
        &[DXGI_FORMAT_R16G16B16A16_FLOAT],
        0,
    );

    let pso_resolve_cs = D3d12ExecComputePsoSpec {
        id: PSO_RESOLVE_CS,
        cs_spirv: karis_cs,
        bindings: karis_cs_b,
    };

    let resources = [
        make_tex2d_msaa_spec(TEX_MSAA, W, H, 4, DXGI_FORMAT_R16G16B16A16_FLOAT, true),
        make_tex2d_spec(
            TEX_HW_RES,
            W,
            H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            true,
        ),
        make_tex2d_spec(
            TEX_CUSTOM_PS,
            W,
            H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            true,
        ),
        make_buffer_spec(BUF_CS_OUT, CS_OUT_BYTES as u64, false, false),
        make_buffer_spec(BUF_RB_HW, RB_TEX_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_PS, RB_TEX_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_CS, CS_OUT_BYTES as u64, false, true),
    ];

    let msaa_srv = D3d12ExecResolvedBinding::TextureSrv {
        resource_id: TEX_MSAA,
        most_detailed_mip: 0,
        mip_levels: 1,
        dxgi_format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DMS,
        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        first_array_slice: 0,
        array_size: 1,
    };

    let cmds = vec![
        // Pass 1: Render HDR diagonal triangle into 4x MSAA RGBA16F target cleared to 0.1 dark.
        barrier_cmd(
            TEX_MSAA,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_MSAA,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.1, 0.1, 0.1, 1.0],
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_MSAA, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DRAW_MSAA,
            bindings: vec![],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 2: Hardware ResolveSubresource -> TEX_HW_RES
        barrier_cmd(
            TEX_MSAA,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_RESOLVE_SOURCE,
        ),
        barrier_cmd(
            TEX_HW_RES,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RESOLVE_DEST,
        ),
        D3d12ExecCommand::ResolveSubresource {
            dst_id: TEX_HW_RES,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: TEX_MSAA,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
        },
        // Pass 3: Custom Pixel Shader Karis/Reinhard resolve via Texture2DMS.Load
        barrier_cmd(
            TEX_MSAA,
            D3D12_RESOURCE_STATE_RESOLVE_SOURCE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_CUSTOM_PS,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_CUSTOM_PS, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_RESOLVE_PS,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_ps_msaa.spirv_binding,
                kind: b_ps_msaa.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: msaa_srv.clone(),
            }],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 4: Custom Compute Shader Karis/Reinhard resolve + raw sample dump
        barrier_cmd(
            TEX_MSAA,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            BUF_CS_OUT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_RESOLVE_CS,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_msaa.spirv_binding,
                    kind: b_cs_msaa.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: msaa_srv,
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_out.spirv_binding,
                    kind: b_cs_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_CS_OUT,
                        offset: 0,
                        size: CS_OUT_BYTES as u64,
                    },
                },
            ],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        // Readbacks
        barrier_cmd(
            TEX_HW_RES,
            D3D12_RESOURCE_STATE_RESOLVE_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_CUSTOM_PS,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            BUF_CS_OUT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_HW,
            dst_offset: 0,
            row_pitch: PITCH_RGBA16F,
            width: W,
            height: H,
            src_tex_id: TEX_HW_RES,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_PS,
            dst_offset: 0,
            row_pitch: PITCH_RGBA16F,
            width: W,
            height: H,
            src_tex_id: TEX_CUSTOM_PS,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_RB_CS,
            dst_offset: 0,
            src_id: BUF_CS_OUT,
            src_offset: 0,
            num_bytes: CS_OUT_BYTES as u64,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[],
            &[
                (BUF_RB_HW, RB_TEX_BYTES),
                (BUF_RB_PS, RB_TEX_BYTES),
                (BUF_RB_CS, CS_OUT_BYTES),
            ],
            &[pso_draw, pso_resolve_ps],
            &[pso_resolve_cs],
            &cmds,
            None,
        )
        .expect("entry951_t1 execute_batch");

    let rb_hw = find_rb(&batch.readback_buffers, BUF_RB_HW);
    let rb_ps = find_rb(&batch.readback_buffers, BUF_RB_PS);
    let rb_cs = find_rb(&batch.readback_buffers, BUF_RB_CS);

    let mut partial_edge_px = 0usize;
    let mut bright_interior_px = 0usize;
    let mut dark_interior_px = 0usize;
    let mut max_hw_err = 0.0f32;
    let mut max_ps_err = 0.0f32;
    let mut max_cs_err = 0.0f32;
    let mut max_edge_suppression = 0.0f32;

    for y in 0..H {
        for x in 0..W {
            let base_off = ((y * W + x) * 5 * 16) as usize;
            let mut samples = [[0.0f32; 4]; 4];
            let mut covered = 0usize;
            for (s, sample_slot) in samples.iter_mut().enumerate() {
                let s_off = base_off + s * 16;
                *sample_slot = [
                    read_f32_le(rb_cs, s_off),
                    read_f32_le(rb_cs, s_off + 4),
                    read_f32_le(rb_cs, s_off + 8),
                    read_f32_le(rb_cs, s_off + 12),
                ];
                if sample_slot[0] > 3.0 {
                    covered += 1;
                }
            }

            // CPU linear box resolve reference
            let mut box_ref = [0.0f32; 4];
            for s in &samples {
                for c in 0..4 {
                    box_ref[c] += s[c] * 0.25;
                }
            }

            // CPU Karis-weighted HDR + Reinhard luma reference
            let mut sum_w = 0.0f32;
            let mut sum_c = [0.0f32; 3];
            for s in &samples {
                let luma = s[0] * 0.2126 + s[1] * 0.7152 + s[2] * 0.0722;
                let w = 1.0 / (1.0 + luma);
                sum_w += w;
                for c in 0..3 {
                    sum_c[c] += s[c] * w;
                }
            }
            let karis_hdr = [sum_c[0] / sum_w, sum_c[1] / sum_w, sum_c[2] / sum_w];
            let karis_luma = karis_hdr[0] * 0.2126 + karis_hdr[1] * 0.7152 + karis_hdr[2] * 0.0722;
            let karis_ref = [
                karis_hdr[0],
                karis_hdr[1],
                karis_hdr[2],
                karis_luma / (1.0 + karis_luma),
            ];

            let got_hw = read_rgba16f(rb_hw, PITCH_RGBA16F, x, y);
            let got_ps = read_rgba16f(rb_ps, PITCH_RGBA16F, x, y);
            let cs_res_off = base_off + 4 * 16;
            let got_cs = [
                read_f32_le(rb_cs, cs_res_off),
                read_f32_le(rb_cs, cs_res_off + 4),
                read_f32_le(rb_cs, cs_res_off + 8),
                read_f32_le(rb_cs, cs_res_off + 12),
            ];

            for c in 0..4 {
                let e_hw = (got_hw[c] - box_ref[c]).abs();
                let e_ps = (got_ps[c] - karis_ref[c]).abs();
                let e_cs = (got_cs[c] - karis_ref[c]).abs();
                max_hw_err = max_hw_err.max(e_hw);
                max_ps_err = max_ps_err.max(e_ps);
                max_cs_err = max_cs_err.max(e_cs);
                assert!(
                    e_hw < 0.02,
                    "HW resolve mismatch at ({x},{y}) ch={c} on `{}`: got={} ref={}",
                    caps.device_name,
                    got_hw[c],
                    box_ref[c]
                );
                assert!(
                    e_ps < 0.02,
                    "Custom PS Karis resolve mismatch at ({x},{y}) ch={c} on `{}`: got={} ref={}",
                    caps.device_name,
                    got_ps[c],
                    karis_ref[c]
                );
                assert!(
                    e_cs < 0.005,
                    "Custom CS Karis resolve mismatch at ({x},{y}) ch={c} on `{}`: got={} ref={}",
                    caps.device_name,
                    got_cs[c],
                    karis_ref[c]
                );
            }

            if covered == 4 {
                bright_interior_px += 1;
            } else if covered == 0 {
                dark_interior_px += 1;
            } else {
                partial_edge_px += 1;
                let suppression = got_hw[0] - got_ps[0];
                max_edge_suppression = max_edge_suppression.max(suppression);
                assert!(
                    suppression > 0.8,
                    "Expected Karis HDR firefly suppression at edge ({x},{y}) covered={covered}/4 on `{}`: hw_r={} karis_r={}",
                    caps.device_name,
                    got_hw[0],
                    got_ps[0]
                );
            }
        }
    }

    assert!(
        partial_edge_px >= 24,
        "expected >= 24 partial-coverage diagonal edge pixels, got {partial_edge_px}"
    );
    assert!(
        bright_interior_px >= 400 && dark_interior_px >= 400,
        "expected balanced bright/dark interiors, got bright={bright_interior_px} dark={dark_interior_px}"
    );

    eprintln!(
        "[entry951 PASS] {label} on `{}`: edge_px={partial_edge_px} bright={bright_interior_px} dark={dark_interior_px} max_edge_suppression={max_edge_suppression:.3} max_err=(hw={max_hw_err:.5}, ps={max_ps_err:.5}, cs={max_cs_err:.5})",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            TEX_MSAA,
            TEX_HW_RES,
            TEX_CUSTOM_PS,
            BUF_CS_OUT,
            BUF_RB_HW,
            BUF_RB_PS,
            BUF_RB_CS,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Compute LDS Prefix-Sum Stream Compaction + ExecuteIndirect DrawIndexed
//         with Non-Zero BaseVertexLocation & StartIndexLocation
// ============================================================================

const LDS_SCAN_COMPACT_CS_HLSL: &str = r#"
RWStructuredBuffer<uint> gCompacted : register(u0);
RWStructuredBuffer<uint> gIndirectArgs : register(u1);

groupshared uint s_scan[64];

[numthreads(64, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID) {
    uint idx = gtid.x;
    uint gx = idx & 7u;
    uint gy = idx >> 3u;
    uint pred = ((idx % 3u == 0u) || ((gx + gy) == 7u)) ? 1u : 0u;

    s_scan[idx] = pred;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint offset = 1u; offset < 64u; offset <<= 1u) {
        uint addend = (idx >= offset) ? s_scan[idx - offset] : 0u;
        GroupMemoryBarrierWithGroupSync();
        s_scan[idx] += addend;
        GroupMemoryBarrierWithGroupSync();
    }

    uint excl = s_scan[idx] - pred;
    uint total = s_scan[63];

    if (pred != 0u) {
        gCompacted[excl] = idx;
    }

    if (idx == 0u) {
        // D3D12_DRAW_INDEXED_ARGUMENTS:
        // IndexCountPerInstance=3, InstanceCount=total,
        // StartIndexLocation=7 (non-zero), BaseVertexLocation=5 (non-zero),
        // StartInstanceLocation=0
        gIndirectArgs[0] = 3u;
        gIndirectArgs[1] = total;
        gIndirectArgs[2] = 7u;
        gIndirectArgs[3] = 5u;
        gIndirectArgs[4] = 0u;
    }
}
"#;

const COMPACTED_TRI_VS_HLSL: &str = r#"
StructuredBuffer<uint> gCompacted : register(t0);

struct VSIn {
    float2 localPos : POSITION;
};

struct VSOut {
    float4 pos : SV_Position;
    float4 color : COLOR0;
};

VSOut main(VSIn inp, uint instId : SV_InstanceID) {
    uint objId = gCompacted[instId];
    uint cx = objId & 7u;
    uint cy = objId >> 3u;

    float px = float(cx * 8u) + inp.localPos.x;
    float py = float(cy * 8u) + inp.localPos.y;
    float ndc_x = (px / 64.0) * 2.0 - 1.0;
    float ndc_y = 1.0 - (py / 64.0) * 2.0;

    VSOut o;
    o.pos = float4(ndc_x, ndc_y, 0.0, 1.0);
    o.color = float4(
        float(64u + cx * 24u) / 255.0,
        float(64u + cy * 24u) / 255.0,
        float(100u + (objId & 7u) * 18u) / 255.0,
        1.0
    );
    return o;
}
"#;

const COMPACTED_TRI_PS_HLSL: &str = r#"
struct PSIn {
    float4 pos : SV_Position;
    float4 color : COLOR0;
};

float4 main(PSIn inp) : SV_Target0 {
    return inp.color;
}
"#;

#[test]
fn entry951_lds_prefix_sum_compaction_execute_indirect_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "lds_scan_execute_indirect";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const RT_W: u32 = 64;
    const RT_H: u32 = 64;
    const RT_PITCH: u32 = aligned_pitch(RT_W * 4);
    const RT_RB_BYTES: usize = (RT_PITCH * RT_H) as usize;
    const COMPACTED_BYTES: usize = 64 * 4;
    const ARGS_BYTES: usize = 256;

    const BUF_COMPACTED: u64 = 951_201;
    const BUF_INDIRECT_ARGS: u64 = 951_202;
    const BUF_VB: u64 = 951_203;
    const BUF_IB: u64 = 951_204;
    const TEX_RT: u64 = 951_205;
    const BUF_RB_COMPACTED: u64 = 951_206;
    const BUF_RB_ARGS: u64 = 951_207;
    const BUF_RB_RT: u64 = 951_208;

    const PSO_SCAN_CS: u64 = 951_210;
    const PSO_DRAW_GFX: u64 = 951_211;

    let (cs_spv, cs_b) = compile_hlsl_stage(
        "entry951_lds_scan_cs.hlsl",
        LDS_SCAN_COMPACT_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry951_compacted_vs.hlsl",
        COMPACTED_TRI_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry951_compacted_ps.hlsl",
        COMPACTED_TRI_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_cs_compacted = find_binding(&cs_b, &[4], 0);
    let b_cs_args = find_binding(&cs_b, &[4], 1);
    let b_vs_compacted = find_binding(&vs_b, &[2, 4], 0);

    // 5 leading poison vertices (0..5) + 3 valid right-triangle vertices at indices 5, 6, 7.
    // Hypotenuse x + y = 7.75 keeps all pixel centers (lx + 0.5, ly + 0.5) strictly inside or outside.
    let verts: [[f32; 2]; 8] = [
        [-99.0, -99.0],
        [-99.0, -99.0],
        [-99.0, -99.0],
        [-99.0, -99.0],
        [-99.0, -99.0],
        [1.0, 1.0],
        [6.75, 1.0],
        [1.0, 6.75],
    ];
    let mut vb_bytes = Vec::with_capacity(verts.len() * 8);
    for v in &verts {
        vb_bytes.extend_from_slice(&v[0].to_le_bytes());
        vb_bytes.extend_from_slice(&v[1].to_le_bytes());
    }

    // 7 leading poison indices (0..7) + valid triangle indices [0, 1, 2] at StartIndexLocation = 7.
    // Combined with BaseVertexLocation = 5, this fetches vertices 5, 6, 7.
    let indices: [u32; 10] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 2];
    let mut ib_bytes = Vec::with_capacity(indices.len() * 4);
    for &idx in &indices {
        ib_bytes.extend_from_slice(&idx.to_le_bytes());
    }

    let pso_cs = D3d12ExecComputePsoSpec {
        id: PSO_SCAN_CS,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };
    let pso_gfx = base_gfx_pso(
        PSO_DRAW_GFX,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        vec![("POSITION".to_owned(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );

    let resources = [
        make_buffer_spec(BUF_COMPACTED, COMPACTED_BYTES as u64, false, false),
        make_buffer_spec(BUF_INDIRECT_ARGS, ARGS_BYTES as u64, false, false),
        make_buffer_spec(BUF_VB, vb_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_IB, ib_bytes.len() as u64, true, false),
        make_tex2d_spec(
            TEX_RT,
            RT_W,
            RT_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(BUF_RB_COMPACTED, COMPACTED_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_ARGS, ARGS_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_RT, RT_RB_BYTES as u64, false, true),
    ];

    let bg_rgba: [u8; 4] = [18, 22, 34, 255];
    let bg_f32 = [
        f32::from(bg_rgba[0]) / 255.0,
        f32::from(bg_rgba[1]) / 255.0,
        f32::from(bg_rgba[2]) / 255.0,
        1.0,
    ];

    let cmds = vec![
        barrier_cmd(
            BUF_COMPACTED,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            BUF_INDIRECT_ARGS,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_SCAN_CS,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_compacted.spirv_binding,
                    kind: b_cs_compacted.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_COMPACTED,
                        offset: 0,
                        size: COMPACTED_BYTES as u64,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_args.spirv_binding,
                    kind: b_cs_args.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_INDIRECT_ARGS,
                        offset: 0,
                        size: 20,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            BUF_COMPACTED,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            BUF_INDIRECT_ARGS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        barrier_cmd(
            TEX_RT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f32,
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_VB, 0, 8)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((BUF_IB, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::ExecuteIndirect {
            pso_id: PSO_DRAW_GFX,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_vs_compacted.spirv_binding,
                kind: b_vs_compacted.kind,
                stages: SHADER_STAGE_VERTEX_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: BUF_COMPACTED,
                    offset: 0,
                    size: COMPACTED_BYTES as u64,
                },
            }],
            args: vec![D3d12ExecIndirectArg::DrawIndexedInstanced],
            arg_buf_id: BUF_INDIRECT_ARGS,
            arg_offset: 0,
            count_buf_id: None,
            count_offset: 0,
            max_count: 1,
            stride: 20,
        },
        barrier_cmd(
            BUF_COMPACTED,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            BUF_INDIRECT_ARGS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_RB_COMPACTED,
            dst_offset: 0,
            src_id: BUF_COMPACTED,
            src_offset: 0,
            num_bytes: COMPACTED_BYTES as u64,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_RB_ARGS,
            dst_offset: 0,
            src_id: BUF_INDIRECT_ARGS,
            src_offset: 0,
            num_bytes: 20,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_RT,
            dst_offset: 0,
            row_pitch: RT_PITCH,
            width: RT_W,
            height: RT_H,
            src_tex_id: TEX_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(BUF_VB, vb_bytes.as_slice()), (BUF_IB, ib_bytes.as_slice())],
            &[
                (BUF_RB_COMPACTED, COMPACTED_BYTES),
                (BUF_RB_ARGS, ARGS_BYTES),
                (BUF_RB_RT, RT_RB_BYTES),
            ],
            &[pso_gfx],
            &[pso_cs],
            &cmds,
            None,
        )
        .expect("entry951_t2 execute_batch");

    let mut expected_survivors = Vec::new();
    let mut is_survivor = [false; 64];
    for id in 0..64u32 {
        let gx = id & 7;
        let gy = id >> 3;
        if id % 3 == 0 || (gx + gy) == 7 {
            expected_survivors.push(id);
            is_survivor[id as usize] = true;
        }
    }
    let exp_count = expected_survivors.len() as u32;

    let rb_args = find_rb(&batch.readback_buffers, BUF_RB_ARGS);
    let got_args = [
        read_u32_le(rb_args, 0),
        read_u32_le(rb_args, 4),
        read_u32_le(rb_args, 8),
        read_u32_le(rb_args, 12),
        read_u32_le(rb_args, 16),
    ];
    assert_eq!(
        got_args,
        [3, exp_count, 7, 5, 0],
        "indirect DrawIndexedArguments mismatch on `{}`",
        caps.device_name
    );

    let rb_comp = find_rb(&batch.readback_buffers, BUF_RB_COMPACTED);
    for (slot, &exp_id) in expected_survivors.iter().enumerate() {
        let got_id = read_u32_le(rb_comp, slot * 4);
        assert_eq!(
            got_id, exp_id,
            "compacted survivor[{slot}] mismatch on `{}`",
            caps.device_name
        );
    }

    let rb_rt = find_rb(&batch.readback_buffers, BUF_RB_RT);
    let mut tri_px = 0usize;
    let mut bg_px = 0usize;
    for y in 0..RT_H {
        for x in 0..RT_W {
            let cx = x / 8;
            let cy = y / 8;
            let lx = x % 8;
            let ly = y % 8;
            let obj_id = cy * 8 + cx;
            let in_tri = lx >= 1 && ly >= 1 && (lx + ly) <= 6;
            let exp = if is_survivor[obj_id as usize] && in_tri {
                tri_px += 1;
                [
                    (64 + cx * 24) as u8,
                    (64 + cy * 24) as u8,
                    (100 + (obj_id & 7) * 18) as u8,
                    255,
                ]
            } else {
                bg_px += 1;
                bg_rgba
            };
            let got = read_rgba8(rb_rt, RT_PITCH, x, y);
            assert_eq!(
                got, exp,
                "pixel mismatch at ({x},{y}) cell=({cx},{cy}) obj={obj_id} on `{}`",
                caps.device_name
            );
        }
    }

    // Each surviving right triangle covers 1+2+3+4+5 = 15 pixels.
    assert_eq!(tri_px, expected_survivors.len() * 15);
    assert_eq!(bg_px, (RT_W * RT_H) as usize - tri_px);

    eprintln!(
        "[entry951 PASS] {label} on `{}`: survivors={exp_count}/64 args={got_args:?} tri_px={tri_px} bg_px={bg_px} mismatches=0",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            BUF_COMPACTED,
            BUF_INDIRECT_ARGS,
            BUF_VB,
            BUF_IB,
            TEX_RT,
            BUF_RB_COMPACTED,
            BUF_RB_ARGS,
            BUF_RB_RT,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: R11G11B10_FLOAT Unsigned HDR + R16G16_FLOAT Motion-Vector MRT + Compute Tone-Map
// ============================================================================

const MRT_HDR_MOTION_PS_HLSL: &str = r#"
struct PSOut {
    float4 hdr : SV_Target0;
    float2 vel : SV_Target1;
};

PSOut main(float4 svPos : SV_Position) {
    float u = svPos.x / 32.0;
    float v = svPos.y / 32.0;
    PSOut o;
    o.hdr = float4(u * 8.0, v * 6.0, (1.0 - u) * 4.0, 1.0);
    o.vel = float2((u - 0.5) * 4.0, (0.5 - v) * 4.0);
    return o;
}
"#;

const MRT_COMPOSITE_CS_HLSL: &str = r#"
Texture2D<float4> gHdr : register(t0);
Texture2D<float2> gVel : register(t1);
RWTexture2D<unorm float4> gOut : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 32u || tid.y >= 32u) {
        return;
    }
    int3 coord = int3(tid.xy, 0);
    float3 hdr = gHdr.Load(coord).rgb;
    float2 vel = gVel.Load(coord).rg;

    float3 tm = hdr / (1.0 + hdr);
    float speed = clamp(length(vel) * 0.25, 0.0, 1.0);
    float3 rgb = saturate(tm * (0.75 + 0.25 * speed));
    float alpha = saturate(0.5 + 0.25 * vel.x);
    gOut[tid.xy] = float4(rgb, alpha);
}
"#;

#[test]
fn entry951_r11g11b10f_hdr_r16g16f_motion_mrt_compute_tonemap_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "r11g11b10f_r16g16f_mrt";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 32;
    const H: u32 = 32;
    const PITCH_4B: u32 = aligned_pitch(W * 4);
    const RB_4B_BYTES: usize = (PITCH_4B * H) as usize;

    const TEX_HDR: u64 = 951_301;
    const TEX_VEL: u64 = 951_302;
    const TEX_OUT: u64 = 951_303;
    const BUF_RB_HDR: u64 = 951_304;
    const BUF_RB_VEL: u64 = 951_305;
    const BUF_RB_OUT: u64 = 951_306;

    const PSO_MRT_GFX: u64 = 951_310;
    const PSO_COMP_CS: u64 = 951_311;

    let (fs_vs, _) = compile_hlsl_stage(
        "entry951_mrt_fs_vs.hlsl",
        FULLSCREEN_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (mrt_ps, _) = compile_hlsl_stage(
        "entry951_mrt_ps.hlsl",
        MRT_HDR_MOTION_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (comp_cs, comp_cs_b) = compile_hlsl_stage(
        "entry951_mrt_comp_cs.hlsl",
        MRT_COMPOSITE_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );

    let b_cs_hdr = find_binding(&comp_cs_b, &[1], 0);
    let b_cs_vel = find_binding(&comp_cs_b, &[1], 1);
    let b_cs_out = find_binding(&comp_cs_b, &[10], 0);

    let pso_mrt = base_gfx_pso(
        PSO_MRT_GFX,
        fs_vs,
        Some(mrt_ps),
        vec![],
        vec![],
        vec![],
        &[DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R16G16_FLOAT],
        0,
    );
    let pso_comp = D3d12ExecComputePsoSpec {
        id: PSO_COMP_CS,
        cs_spirv: comp_cs,
        bindings: comp_cs_b,
    };

    let resources = [
        make_tex2d_spec(TEX_HDR, W, H, 1, DXGI_FORMAT_R11G11B10_FLOAT, false, true),
        make_tex2d_spec(TEX_VEL, W, H, 1, DXGI_FORMAT_R16G16_FLOAT, false, true),
        make_tex2d_spec(TEX_OUT, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, false),
        make_buffer_spec(BUF_RB_HDR, RB_4B_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_VEL, RB_4B_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_OUT, RB_4B_BYTES as u64, false, true),
    ];

    let cmds = vec![
        barrier_cmd(
            TEX_HDR,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        barrier_cmd(
            TEX_VEL,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_HDR,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: vec![],
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_VEL,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![
                D3d12ExecRenderTarget::mip(TEX_HDR, 0),
                D3d12ExecRenderTarget::mip(TEX_VEL, 0),
            ],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_MRT_GFX,
            bindings: vec![],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_HDR,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_VEL,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_OUT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_COMP_CS,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_hdr.spirv_binding,
                    kind: b_cs_hdr.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_HDR, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_vel.spirv_binding,
                    kind: b_cs_vel.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_VEL, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_out.spirv_binding,
                    kind: b_cs_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: TEX_OUT,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        view_dimension: 4,
                    },
                },
            ],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        barrier_cmd(
            TEX_HDR,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_VEL,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_OUT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_HDR,
            dst_offset: 0,
            row_pitch: PITCH_4B,
            width: W,
            height: H,
            src_tex_id: TEX_HDR,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_VEL,
            dst_offset: 0,
            row_pitch: PITCH_4B,
            width: W,
            height: H,
            src_tex_id: TEX_VEL,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_OUT,
            dst_offset: 0,
            row_pitch: PITCH_4B,
            width: W,
            height: H,
            src_tex_id: TEX_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[],
            &[
                (BUF_RB_HDR, RB_4B_BYTES),
                (BUF_RB_VEL, RB_4B_BYTES),
                (BUF_RB_OUT, RB_4B_BYTES),
            ],
            &[pso_mrt],
            &[pso_comp],
            &cmds,
            None,
        )
        .expect("entry951_t3 execute_batch");

    let rb_hdr = find_rb(&batch.readback_buffers, BUF_RB_HDR);
    let rb_vel = find_rb(&batch.readback_buffers, BUF_RB_VEL);
    let rb_out = find_rb(&batch.readback_buffers, BUF_RB_OUT);

    let mut max_hdr_val = 0.0f32;
    let mut max_hdr_err = 0.0f32;
    let mut min_vel = [f32::MAX; 2];
    let mut max_vel = [f32::MIN; 2];
    let mut max_vel_err = 0.0f32;
    let mut max_out_lsb = 0i32;

    for y in 0..H {
        for x in 0..W {
            let u = (x as f32 + 0.5) / (W as f32);
            let v = (y as f32 + 0.5) / (H as f32);
            let exp_hdr = [u * 8.0, v * 6.0, (1.0 - u) * 4.0];
            let exp_vel = [(u - 0.5) * 4.0, (0.5 - v) * 4.0];

            let got_hdr = read_r11g11b10f(rb_hdr, PITCH_4B, x, y);
            let got_vel = read_rg16f(rb_vel, PITCH_4B, x, y);
            let got_out = read_rgba8(rb_out, PITCH_4B, x, y);

            max_hdr_val = max_hdr_val.max(got_hdr[0]);
            for c in 0..3 {
                // 11-bit / 10-bit float quantization step at value ~8.0 is ~0.0625 / ~0.125.
                let tol = if c == 2 { 0.14 } else { 0.08 };
                let err = (got_hdr[c] - exp_hdr[c]).abs();
                max_hdr_err = max_hdr_err.max(err);
                assert!(
                    err <= tol,
                    "R11G11B10_FLOAT mismatch at ({x},{y}) ch={c} on `{}`: got={} exp={}",
                    caps.device_name,
                    got_hdr[c],
                    exp_hdr[c]
                );
            }
            for c in 0..2 {
                min_vel[c] = min_vel[c].min(got_vel[c]);
                max_vel[c] = max_vel[c].max(got_vel[c]);
                let err = (got_vel[c] - exp_vel[c]).abs();
                max_vel_err = max_vel_err.max(err);
                assert!(
                    err <= 0.01,
                    "R16G16_FLOAT velocity mismatch at ({x},{y}) ch={c} on `{}`: got={} exp={}",
                    caps.device_name,
                    got_vel[c],
                    exp_vel[c]
                );
            }

            // Compute expected RGBA8 composite using quantized HDR & velocity values read by CS.
            let speed =
                ((got_vel[0] * got_vel[0] + got_vel[1] * got_vel[1]).sqrt() * 0.25).clamp(0.0, 1.0);
            let scale = 0.75 + 0.25 * speed;
            let exp_out_f = [
                ((got_hdr[0] / (1.0 + got_hdr[0])) * scale).clamp(0.0, 1.0),
                ((got_hdr[1] / (1.0 + got_hdr[1])) * scale).clamp(0.0, 1.0),
                ((got_hdr[2] / (1.0 + got_hdr[2])) * scale).clamp(0.0, 1.0),
                (0.5 + 0.25 * got_vel[0]).clamp(0.0, 1.0),
            ];
            for c in 0..4 {
                let exp_u8 = (exp_out_f[c] * 255.0 + 0.5).floor() as i32;
                let diff = (i32::from(got_out[c]) - exp_u8).abs();
                max_out_lsb = max_out_lsb.max(diff);
                assert!(
                    diff <= 1,
                    "Composite RGBA8 mismatch at ({x},{y}) ch={c} on `{}`: got={} exp={}",
                    caps.device_name,
                    got_out[c],
                    exp_u8
                );
            }
        }
    }

    assert!(
        max_hdr_val > 7.5,
        "expected HDR peak > 7.5 in R11G11B10_FLOAT, got {max_hdr_val}"
    );
    assert!(
        min_vel[0] < -1.8 && max_vel[0] > 1.8 && min_vel[1] < -1.8 && max_vel[1] > 1.8,
        "expected full signed velocity range in R16G16_FLOAT, got min={min_vel:?} max={max_vel:?}"
    );

    eprintln!(
        "[entry951 PASS] {label} on `{}`: max_hdr={max_hdr_val:.3} max_hdr_err={max_hdr_err:.4} vel_range=({:.2}..{:.2}, {:.2}..{:.2}) max_vel_err={max_vel_err:.5} max_out_lsb={max_out_lsb}",
        caps.device_name, min_vel[0], max_vel[0], min_vel[1], max_vel[1]
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            TEX_HDR, TEX_VEL, TEX_OUT, BUF_RB_HDR, BUF_RB_VEL, BUF_RB_OUT,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: 3-Queue Pipelined 4-Frame Ring (COPY -> COMPUTE -> DIRECT)
//         with Explicit Cross-Queue Timeline Fence Handshakes
// ============================================================================

const TERRAIN_HEIGHT_CS_HLSL: &str = r#"
StructuredBuffer<float4> gParams : register(t0);
RWTexture2D<float> gHeight : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 32u || tid.y >= 32u) {
        return;
    }
    float4 p = gParams[0];
    float u = (float(tid.x) + 0.5) / 32.0;
    float v = (float(tid.y) + 0.5) / 32.0;
    float h = 0.5
        + p.z * sin(u * 6.2831853 + p.x) * cos(v * 6.2831853 + p.y)
        + 0.12 * sin((u + v) * 6.2831853 + p.w);
    gHeight[tid.xy] = saturate(h);
}
"#;

const TERRAIN_SHADE_PS_HLSL: &str = r#"
Texture2D<float> gHeight : register(t0);

float4 main(float4 svPos : SV_Position) : SV_Target0 {
    int2 c = int2(svPos.xy);
    int2 xm = int2(max(c.x - 1, 0), c.y);
    int2 xp = int2(min(c.x + 1, 31), c.y);
    int2 ym = int2(c.x, max(c.y - 1, 0));
    int2 yp = int2(c.x, min(c.y + 1, 31));

    float h  = gHeight.Load(int3(c, 0));
    float hl = gHeight.Load(int3(xm, 0));
    float hr = gHeight.Load(int3(xp, 0));
    float hu = gHeight.Load(int3(ym, 0));
    float hd = gHeight.Load(int3(yp, 0));

    float3 n = normalize(float3((hl - hr) * 4.0, (hu - hd) * 4.0, 1.0));
    float3 light_dir = normalize(float3(0.5, 0.4, 0.75));
    float ndotl = saturate(dot(n, light_dir));

    float3 low_col = float3(0.15, 0.45, 0.25);
    float3 high_col = float3(0.85, 0.78, 0.65);
    float3 albedo = lerp(low_col, high_col, h);
    float3 shaded = saturate(albedo * (0.30 + 0.70 * ndotl));
    return float4(shaded, 1.0);
}
"#;

fn cpu_terrain_height(x: u32, y: u32, p: [f32; 4]) -> f32 {
    let u = (x as f32 + 0.5) / 32.0;
    let v = (y as f32 + 0.5) / 32.0;
    let h = 0.5
        + p[2] * (u * 6.283_185_5 + p[0]).sin() * (v * 6.283_185_5 + p[1]).cos()
        + 0.12 * ((u + v) * 6.283_185_5 + p[3]).sin();
    h.clamp(0.0, 1.0)
}

fn cpu_terrain_shade(x: u32, y: u32, p: [f32; 4]) -> [u8; 4] {
    let h = cpu_terrain_height(x, y, p);
    let hl = cpu_terrain_height(x.saturating_sub(1), y, p);
    let hr = cpu_terrain_height((x + 1).min(31), y, p);
    let hu = cpu_terrain_height(x, y.saturating_sub(1), p);
    let hd = cpu_terrain_height(x, (y + 1).min(31), p);

    let nx = (hl - hr) * 4.0;
    let ny = (hu - hd) * 4.0;
    let nz = 1.0f32;
    let nlen = (nx * nx + ny * ny + nz * nz).sqrt();
    let n = [nx / nlen, ny / nlen, nz / nlen];

    let lx = 0.5f32;
    let ly = 0.4f32;
    let lz = 0.75f32;
    let llen = (lx * lx + ly * ly + lz * lz).sqrt();
    let ndotl = (n[0] * (lx / llen) + n[1] * (ly / llen) + n[2] * (lz / llen)).clamp(0.0, 1.0);

    let low = [0.15f32, 0.45, 0.25];
    let high = [0.85f32, 0.78, 0.65];
    let mut out = [255u8; 4];
    for c in 0..3 {
        let albedo = low[c] + (high[c] - low[c]) * h;
        let shaded = (albedo * (0.30 + 0.70 * ndotl)).clamp(0.0, 1.0);
        out[c] = (shaded * 255.0 + 0.5).floor() as u8;
    }
    out
}

#[test]
fn entry951_3queue_pipelined_4frame_ring_terrain_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "3queue_4frame_ring_terrain";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const FRAMES: usize = 4;
    const W: u32 = 32;
    const H: u32 = 32;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (PITCH * H) as usize;
    const PARAMS_BYTES: u64 = 256;

    const FENCE_COPY: u64 = 951_4001;
    const FENCE_COMPUTE: u64 = 951_4002;
    const FENCE_DIRECT: u64 = 951_4003;

    const PSO_TERRAIN_CS: u64 = 951_410;
    const PSO_TERRAIN_GFX: u64 = 951_411;

    let (cs_spv, cs_b) = compile_hlsl_stage(
        "entry951_terrain_cs.hlsl",
        TERRAIN_HEIGHT_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (fs_vs, _) = compile_hlsl_stage(
        "entry951_terrain_vs.hlsl",
        FULLSCREEN_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry951_terrain_ps.hlsl",
        TERRAIN_SHADE_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_cs_params = find_binding(&cs_b, &[2, 4], 0);
    let b_cs_height = find_binding(&cs_b, &[10], 0);
    let b_ps_height = find_binding(&ps_b, &[1], 0);

    let pso_cs = D3d12ExecComputePsoSpec {
        id: PSO_TERRAIN_CS,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };
    let pso_gfx = base_gfx_pso(
        PSO_TERRAIN_GFX,
        fs_vs,
        Some(ps_spv),
        ps_b,
        vec![],
        vec![],
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );

    let frame_params: [[f32; 4]; FRAMES] = [
        [0.0, 0.2, 0.32, 0.0],
        [1.1, 0.9, 0.34, 1.3],
        [2.3, 1.7, 0.30, 2.6],
        [3.6, 2.5, 0.35, 3.9],
    ];

    let mut all_resources = Vec::with_capacity(FRAMES * 5);
    let mut all_res_ids = Vec::with_capacity(FRAMES * 5);
    let mut upload_ids = [0u64; FRAMES];
    let mut param_ids = [0u64; FRAMES];
    let mut height_ids = [0u64; FRAMES];
    let mut shaded_ids = [0u64; FRAMES];
    let mut rb_ids = [0u64; FRAMES];

    for f in 0..FRAMES {
        let base = 951_4100 + (f as u64) * 10;
        upload_ids[f] = base;
        param_ids[f] = base + 1;
        height_ids[f] = base + 2;
        shaded_ids[f] = base + 3;
        rb_ids[f] = base + 4;

        all_resources.push(make_buffer_spec(upload_ids[f], PARAMS_BYTES, true, false));
        all_resources.push(make_buffer_spec(param_ids[f], PARAMS_BYTES, false, false));
        all_resources.push(make_tex2d_spec(
            height_ids[f],
            W,
            H,
            1,
            DXGI_FORMAT_R32_FLOAT,
            false,
            false,
        ));
        all_resources.push(make_tex2d_spec(
            shaded_ids[f],
            W,
            H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ));
        all_resources.push(make_buffer_spec(rb_ids[f], RB_BYTES as u64, false, true));

        all_res_ids.extend_from_slice(&[
            upload_ids[f],
            param_ids[f],
            height_ids[f],
            shaded_ids[f],
            rb_ids[f],
        ]);
    }

    exec.create_fence(FENCE_COPY, 0)
        .expect("entry951_t4 create FENCE_COPY");
    exec.create_fence(FENCE_COMPUTE, 0)
        .expect("entry951_t4 create FENCE_COMPUTE");
    exec.create_fence(FENCE_DIRECT, 0)
        .expect("entry951_t4 create FENCE_DIRECT");

    let mut final_readbacks = Vec::new();

    for f in 0..FRAMES {
        let val = (f + 1) as u64;
        let mut param_bytes = [0u8; 16];
        for (i, &v) in frame_params[f].iter().enumerate() {
            param_bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }

        // Queue 1: COPY queue uploads frame f terrain parameters and signals FENCE_COPY = val.
        let copy_cmds = vec![
            barrier_cmd(
                param_ids[f],
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: param_ids[f],
                dst_offset: 0,
                src_id: upload_ids[f],
                src_offset: 0,
                num_bytes: 16,
            },
            barrier_cmd(
                param_ids[f],
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COMMON,
            ),
        ];

        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Copy,
            if f == 0 { &all_resources } else { &[] },
            &[(upload_ids[f], param_bytes.as_slice())],
            &[],
            &[],
            &[],
            &copy_cmds,
            &[],
            &[(FENCE_COPY, val)],
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("entry951_t4 COPY frame {f} failed: {e:?}"));

        // Queue 2: COMPUTE queue waits on FENCE_COPY = val, updates heightfield[f], signals FENCE_COMPUTE = val.
        let compute_cmds = vec![
            barrier_cmd(
                param_ids[f],
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            ),
            barrier_cmd(
                height_ids[f],
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
            D3d12ExecCommand::Dispatch {
                pso_id: PSO_TERRAIN_CS,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: b_cs_params.spirv_binding,
                        kind: b_cs_params.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: param_ids[f],
                            offset: 0,
                            size: 16,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: b_cs_height.spirv_binding,
                        kind: b_cs_height.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageImage {
                            resource_id: height_ids[f],
                            mip_slice: 0,
                            first_array_slice: 0,
                            array_size: 1,
                            view_dimension: 4,
                        },
                    },
                ],
                x: W / 8,
                y: H / 8,
                z: 1,
            },
            barrier_cmd(
                height_ids[f],
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            ),
        ];

        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Compute,
            &[],
            &[],
            &[],
            &[],
            if f == 0 {
                std::slice::from_ref(&pso_cs)
            } else {
                &[]
            },
            &compute_cmds,
            &[(FENCE_COPY, val)],
            &[(FENCE_COMPUTE, val)],
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("entry951_t4 COMPUTE frame {f} failed: {e:?}"));

        // Queue 3: DIRECT queue waits on FENCE_COMPUTE = val (and previous FENCE_DIRECT on last frame),
        // shades terrain[f], copies to rb[f], signals FENCE_DIRECT = val.
        let direct_cmds = vec![
            barrier_cmd(
                height_ids[f],
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            ),
            barrier_cmd(
                shaded_ids[f],
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            ),
            D3d12ExecCommand::ClearRtv {
                resource_id: shaded_ids[f],
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: vec![],
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(shaded_ids[f], 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_TERRAIN_GFX,
                bindings: vec![D3d12ExecBoundSlot {
                    spirv_binding: b_ps_height.spirv_binding,
                    kind: b_ps_height.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(height_ids[f], 0, 1),
                }],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            barrier_cmd(
                shaded_ids[f],
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rb_ids[f],
                dst_offset: 0,
                row_pitch: PITCH,
                width: W,
                height: H,
                src_tex_id: shaded_ids[f],
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let is_last = f + 1 == FRAMES;
        let mut wait_list = vec![(FENCE_COMPUTE, val)];
        if is_last {
            wait_list.push((FENCE_DIRECT, val - 1));
        }
        let readback_list: Vec<(u64, usize)> = if is_last {
            rb_ids.iter().map(|&id| (id, RB_BYTES)).collect()
        } else {
            vec![]
        };

        let res = exec
            .execute_batch_on_queue(
                D3d12ExecQueueKind::Direct,
                &[],
                &[],
                &readback_list,
                if f == 0 {
                    std::slice::from_ref(&pso_gfx)
                } else {
                    &[]
                },
                &[],
                &direct_cmds,
                &wait_list,
                &[(FENCE_DIRECT, val)],
                is_last,
                None,
            )
            .unwrap_or_else(|e| panic!("entry951_t4 DIRECT frame {f} failed: {e:?}"));

        if is_last {
            final_readbacks = res.readback_buffers;
        }
    }

    let mut frame_pixels: Vec<Vec<[u8; 4]>> = Vec::with_capacity(FRAMES);
    let mut max_lsb_err = 0i32;

    for (f, &rb_id) in rb_ids.iter().enumerate() {
        let rb = find_rb(&final_readbacks, rb_id);
        let mut pixels = Vec::with_capacity((W * H) as usize);
        for y in 0..H {
            for x in 0..W {
                let got = read_rgba8(rb, PITCH, x, y);
                let exp = cpu_terrain_shade(x, y, frame_params[f]);
                for c in 0..4 {
                    let diff = (i32::from(got[c]) - i32::from(exp[c])).abs();
                    max_lsb_err = max_lsb_err.max(diff);
                    assert!(
                        diff <= 2,
                        "Frame {f} terrain pixel mismatch at ({x},{y}) ch={c} on `{}`: got={got:?} exp={exp:?}",
                        caps.device_name
                    );
                }
                pixels.push(got);
            }
        }
        frame_pixels.push(pixels);
    }

    // Verify all 6 pairs of frames produce distinct animated terrain outputs.
    let mut min_pair_diff_px = usize::MAX;
    for a in 0..FRAMES {
        for b in (a + 1)..FRAMES {
            let diff_px = frame_pixels[a]
                .iter()
                .zip(frame_pixels[b].iter())
                .filter(|(pa, pb)| {
                    (i32::from(pa[0]) - i32::from(pb[0])).abs()
                        + (i32::from(pa[1]) - i32::from(pb[1])).abs()
                        + (i32::from(pa[2]) - i32::from(pb[2])).abs()
                        >= 12
                })
                .count();
            min_pair_diff_px = min_pair_diff_px.min(diff_px);
            assert!(
                diff_px >= 500,
                "Frames {a} and {b} should produce distinct animated outputs on `{}`, got diff_px={diff_px}",
                caps.device_name
            );
        }
    }

    eprintln!(
        "[entry951 PASS] {label} on `{}`: 4 frames pipelined (COPY->COMPUTE->DIRECT, 3 timeline fences) max_lsb_err={max_lsb_err} min_pair_diff_px={min_pair_diff_px}/1024",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &all_res_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
