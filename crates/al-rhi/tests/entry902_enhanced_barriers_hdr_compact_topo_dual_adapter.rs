//! Entry #902: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **Enhanced Barriers Subresource Mip Flip + `CopyBufferRegion` Staging Ring
//!    (`entry902_enhanced_barriers_mip_chain_copy_ring_dual_adapter`):**
//!    - Uses `D3d12ExecCommand::EnhancedBarriers` (`D3d12ExecEnhancedBarrier::Texture` with
//!      per-subresource mip ranges and `D3d12ExecEnhancedBarrier::Buffer`) to drive a 3-mip
//!      render-to-texture chain on a single `32x32` `R8G8B8A8_UNORM` 3-mip texture
//!      (mip 0 RTV -> SRV -> mip 1 RTV -> SRV -> mip 2 RTV).
//!    - Uploads 3 distinct 256-byte-aligned constant-buffer parameter records from a staging
//!      ring buffer via multi-offset `CopyBufferRegion` (`0`, `256`, `512`) into a device-local
//!      ring CBV buffer, synchronized by Enhanced Buffer Barriers.
//!    - Verifies every pixel across all 3 mip levels (`32x32` mip 0, `16x16` mip 1, `8x8` mip 2)
//!      matches the exact CPU averaged and tinted reference (`<= 1 LSB`), plus zero-leak teardown.
//!
//! 2. **HDR Floating-Point Blending + Dynamic `OMSetBlendFactor`
//!    (`entry902_hdr_float_dynamic_blend_factor_dual_adapter`):**
//!    - Binds both `R11G11B10_FLOAT` (MRT 0) and `R16G16B16A16_FLOAT` (MRT 1) `32x32` RTVs
//!      configured with `D3D12_BLEND_BLEND_FACTOR` / `D3D12_BLEND_INV_BLEND_FACTOR`.
//!    - Clears both targets to HDR base values (`> 1.0`) and executes 3 overlapping scissored
//!      draws inside one render pass with mid-command-list dynamic `SetBlendFactor` updates.
//!    - Decodes packed `R11G11B10_FLOAT` and IEEE-754 `f16` `R16G16B16A16_FLOAT` readbacks and
//!      verifies all 3 blend stages match exact CPU float references within tight tolerance,
//!      plus zero-leak teardown.
//!
//! 3. **Two-Pass GPU Stream Compaction + Indirect `Dispatch`
//!    (`entry902_atomic_stream_compaction_indirect_dispatch_dual_adapter`):**
//!    - Compute Pass 1 filters 256 structured inputs via UAV `InterlockedAdd` counter into a
//!      compacted output buffer (`120` surviving items) and writes `D3D12_DISPATCH_ARGUMENTS`
//!      (`(ceil(120/64), 1, 1) = (2, 1, 1)`) into a device-local indirect arguments buffer.
//!    - Compute Pass 2 executes via `ExecuteIndirect` (`[D3d12ExecIndirectArg::Dispatch]`) to
//!      transform only surviving elements (`tid.x < count`).
//!    - Verifies exact `[2, 1, 1]` indirect dispatch args, exact `120` compacted count, order-
//!      independent multiset + checksum parity on all 120 transformed elements, strictly zeroed
//!      tail slots (`120..256`), and zero-leak teardown.
//!
//! 4. **Multi-Topology Single Render Pass + Depth-Bias Coplanar Decal
//!    (`entry902_multi_topology_depth_bias_decal_dual_adapter`):**
//!    - Switches across 4 graphics PSOs inside a single `64x64` render pass (`R8G8B8A8_UNORM` +
//!      `D32_FLOAT`):
//!      1) `TRIANGLELIST` sloped solid base plane (`depth_bias = 0`),
//!      2) `TRIANGLELIST` coplanar decal (`depth_bias = -100`, `slope_scaled_depth_bias = -2.0`)
//!         defeating Z-fighting cleanly under `LESS` depth testing,
//!      3) `LINELIST` crisp axis-aligned border lines,
//!      4) `POINTLIST` 4 corner markers.
//!    - Verifies base, decal (zero Z-fighting), border lines, corner markers, background pixels,
//!      and zero-leak teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecEnhancedBarrier,
    D3d12ExecEnhancedBufferBarrier, D3d12ExecEnhancedTextureBarrier, D3d12ExecGraphicsPsoSpec,
    D3d12ExecIndirectArg, D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::enhanced_barriers::{D3d12BarrierAccess, D3d12BarrierLayout, D3d12BarrierSync};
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
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R11G11B10_FLOAT: u32 = 26;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;

const D3D_PRIMITIVE_TOPOLOGY_POINTLIST: u32 = 1;
const D3D_PRIMITIVE_TOPOLOGY_LINELIST: u32 = 2;
const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_BLEND_FACTOR: u32 = 14;
const D3D12_BLEND_INV_BLEND_FACTOR: u32 = 15;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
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
    let dir = std::env::temp_dir().join(format!("al_entry902_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor_in_dir(label: &str, cache_dir: &Path) -> Option<(D3d12VkExecutor, AdapterCaps)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry902 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry902] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry902 skip] {label}: executor init failed ({e:?})");
            return None;
        }
    };
    Some((exec, caps))
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let Some((exec, caps)) = open_executor_in_dir(label, &cache_dir) else {
        let _ = std::fs::remove_dir_all(&cache_dir);
        return None;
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

fn make_fullscreen_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = rtv_format;
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spirv),
        bindings,
        vs_inputs: Vec::new(),
        input_elements: Vec::new(),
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
        num_rts: 1,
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

#[allow(clippy::too_many_arguments)]
fn enhanced_tex_mip_barrier(
    resource_id: u64,
    mip: u32,
    sync_before: D3d12BarrierSync,
    sync_after: D3d12BarrierSync,
    access_before: D3d12BarrierAccess,
    access_after: D3d12BarrierAccess,
    layout_before: D3d12BarrierLayout,
    layout_after: D3d12BarrierLayout,
) -> D3d12ExecEnhancedBarrier {
    D3d12ExecEnhancedBarrier::Texture(D3d12ExecEnhancedTextureBarrier {
        sync_before: sync_before.bits(),
        sync_after: sync_after.bits(),
        access_before: access_before.bits(),
        access_after: access_after.bits(),
        layout_before: layout_before.0,
        layout_after: layout_after.0,
        resource_id,
        subresources: [mip, 1, 0, 1, 0, 1],
        flags: 0,
    })
}

fn enhanced_buf_barrier(
    resource_id: u64,
    offset: u64,
    size: u64,
    sync_before: D3d12BarrierSync,
    sync_after: D3d12BarrierSync,
    access_before: D3d12BarrierAccess,
    access_after: D3d12BarrierAccess,
) -> D3d12ExecEnhancedBarrier {
    D3d12ExecEnhancedBarrier::Buffer(D3d12ExecEnhancedBufferBarrier {
        sync_before: sync_before.bits(),
        sync_after: sync_after.bits(),
        access_before: access_before.bits(),
        access_after: access_after.bits(),
        resource_id,
        offset,
        size,
    })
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

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x3FF);
    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            let v = (frac as f32) * 2.0f32.powi(-24);
            if sign != 0 {
                -v
            } else {
                v
            }
        }
    } else if exp == 31 {
        let f_bits = sign | (0xFF << 23) | (frac << 13);
        f32::from_bits(f_bits)
    } else {
        let f_exp = (exp + 112) << 23;
        let f_frac = frac << 13;
        f32::from_bits(sign | f_exp | f_frac)
    }
}

fn decode_ufloat_n(bits: u32, mantissa_bits: u32) -> f32 {
    let mant_mask = (1u32 << mantissa_bits) - 1;
    let exp = (bits >> mantissa_bits) & 0x1F;
    let frac = bits & mant_mask;
    if exp == 0 {
        if frac == 0 {
            0.0
        } else {
            (frac as f32) * 2.0f32.powi(-14 - mantissa_bits as i32)
        }
    } else if exp == 31 {
        if frac == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        let scale = 1.0 + (frac as f32) / (1u32 << mantissa_bits) as f32;
        scale * 2.0f32.powi(exp as i32 - 15)
    }
}

fn decode_r11g11b10_float(packed: u32) -> [f32; 3] {
    let r_bits = packed & 0x7FF;
    let g_bits = (packed >> 11) & 0x7FF;
    let b_bits = (packed >> 22) & 0x3FF;
    [
        decode_ufloat_n(r_bits, 6),
        decode_ufloat_n(g_bits, 6),
        decode_ufloat_n(b_bits, 5),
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
        "[entry902 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
        mat_res.len(),
        mat_heaps.len(),
    );
    assert_eq!(ring.active_slab_count, 0, "{label}: active slab leak");
    assert_eq!(ring.resident_slab_bytes, 0, "{label}: resident slab leak");
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: pending resource destroy leak"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending slab retire leak"
    );
    assert_eq!(tracked, 0, "{label}: tracked allocated bytes leak");
    assert_eq!(recycled, (0, 0), "{label}: recycled slab leak");
    assert!(
        mat_res.is_empty(),
        "{label}: materialized resource leak: {mat_res:?}"
    );
    assert!(
        mat_heaps.is_empty(),
        "{label}: materialized heap leak: {mat_heaps:?}"
    );
}

const FULLSCREEN_TRI_VS_HLSL: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
};

VsOut main(uint vid : SV_VertexID) {
    float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? -3.0 : 1.0);
    VsOut o;
    o.pos = float4(p, 0.0, 1.0);
    return o;
}
"#;

// ============================================================================
// Test 1: Enhanced Barriers Subresource Mip Flip + CopyBufferRegion Ring
// ============================================================================

const MIP0_PATTERN_PS_HLSL: &str = r#"
cbuffer RingParams : register(b0) {
    float4 gTint;
    float4 gBias;
};

float4 main(float4 pos : SV_Position) : SV_Target0 {
    uint x = uint(pos.x);
    uint y = uint(pos.y);
    uint qx = x >> 4u;
    uint qy = y >> 4u;
    uint checker = (x & 1u) ^ (y & 1u);

    float3 base;
    if (qx == 0u && qy == 0u) {
        base = checker != 0u ? float3(200.0, 40.0, 40.0) : float3(120.0, 80.0, 40.0);
    } else if (qx == 1u && qy == 0u) {
        base = checker != 0u ? float3(40.0, 200.0, 60.0) : float3(40.0, 120.0, 100.0);
    } else if (qx == 0u && qy == 1u) {
        base = checker != 0u ? float3(40.0, 80.0, 220.0) : float3(80.0, 80.0, 140.0);
    } else {
        base = checker != 0u ? float3(220.0, 200.0, 40.0) : float3(140.0, 160.0, 80.0);
    }
    float3 rgb = saturate((base / 255.0) * gTint.rgb + gBias.rgb);
    return float4(rgb, 1.0);
}
"#;

const MIP_DOWNSAMPLE_PS_HLSL: &str = r#"
cbuffer RingParams : register(b0) {
    float4 gTint;
    float4 gBias;
};

Texture2D<float4> gSrcMip : register(t0);

float4 main(float4 pos : SV_Position) : SV_Target0 {
    int2 dst = int2(pos.xy);
    int2 src = dst * 2;
    float4 c00 = gSrcMip.Load(int3(src + int2(0, 0), 0));
    float4 c10 = gSrcMip.Load(int3(src + int2(1, 0), 0));
    float4 c01 = gSrcMip.Load(int3(src + int2(0, 1), 0));
    float4 c11 = gSrcMip.Load(int3(src + int2(1, 1), 0));
    float3 avg = (c00.rgb + c10.rgb + c01.rgb + c11.rgb) * 0.25;
    float3 rgb = saturate(avg * gTint.rgb + gBias.rgb);
    return float4(rgb, 1.0);
}
"#;

fn push_ring_slot(buf: &mut Vec<u8>, tint: [f32; 4], bias: [f32; 4]) {
    let start = buf.len();
    for v in tint {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for v in bias {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.resize(start + 256, 0);
}

#[test]
fn entry902_enhanced_barriers_mip_chain_copy_ring_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "enhanced_barriers_mip_chain_copy_ring";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W0: u32 = 32;
    const H0: u32 = 32;
    const W1: u32 = 16;
    const H1: u32 = 16;
    const W2: u32 = 8;
    const H2: u32 = 8;
    const PITCH0: u32 = aligned_pitch(W0 * 4);
    const PITCH1: u32 = aligned_pitch(W1 * 4);
    const PITCH2: u32 = aligned_pitch(W2 * 4);
    const RING_BYTES: u64 = 1024;

    const RES_RING_UP: u64 = 902_1001;
    const RES_CB_RING: u64 = 902_1002;
    const RES_MIP_TEX: u64 = 902_1003;
    const RES_RB_M0: u64 = 902_1004;
    const RES_RB_M1: u64 = 902_1005;
    const RES_RB_M2: u64 = 902_1006;

    const PSO_MIP0: u64 = 902_1101;
    const PSO_DOWN: u64 = 902_1102;

    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "entry902_fullscreen_vs.hlsl",
        FULLSCREEN_TRI_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps0_spv, ps0_bindings) = compile_hlsl_stage(
        "entry902_mip0_ps.hlsl",
        MIP0_PATTERN_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (psd_spv, psd_bindings) = compile_hlsl_stage(
        "entry902_mip_down_ps.hlsl",
        MIP_DOWNSAMPLE_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_ps0_cb = find_binding(&ps0_bindings, &[0], 0);
    let b_psd_cb = find_binding(&psd_bindings, &[0], 0);
    let b_psd_tex = find_binding(&psd_bindings, &[1], 0);

    // 3 distinct ring slots (offsets 0, 256, 512) uploaded via CopyBufferRegion.
    let tint0 = [0.90f32, 1.00, 0.95, 1.0];
    let bias0 = [0.04f32, 0.02, 0.06, 0.0];
    let tint1 = [0.85f32, 0.90, 0.80, 1.0];
    let bias1 = [0.05f32, 0.08, 0.10, 0.0];
    let tint2 = [0.75f32, 0.85, 0.90, 1.0];
    let bias2 = [0.12f32, 0.06, 0.04, 0.0];

    let mut ring_upload_bytes = Vec::with_capacity(RING_BYTES as usize);
    push_ring_slot(&mut ring_upload_bytes, tint0, bias0);
    push_ring_slot(&mut ring_upload_bytes, tint1, bias1);
    push_ring_slot(&mut ring_upload_bytes, tint2, bias2);
    ring_upload_bytes.resize(RING_BYTES as usize, 0);

    let resources = [
        make_buffer_spec(RES_RING_UP, RING_BYTES, true, false),
        make_buffer_spec(RES_CB_RING, RING_BYTES, false, false),
        make_tex2d_spec(
            RES_MIP_TEX,
            W0,
            H0,
            3,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RES_RB_M0, u64::from(PITCH0 * H0), false, true),
        make_buffer_spec(RES_RB_M1, u64::from(PITCH1 * H1), false, true),
        make_buffer_spec(RES_RB_M2, u64::from(PITCH2 * H2), false, true),
    ];

    let gfx_psos = [
        make_fullscreen_gfx_pso(
            PSO_MIP0,
            vs_spv.clone(),
            ps0_spv,
            merge_bindings(&[&vs_bindings, &ps0_bindings]),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        make_fullscreen_gfx_pso(
            PSO_DOWN,
            vs_spv,
            psd_spv,
            merge_bindings(&[&vs_bindings, &psd_bindings]),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
    ];

    let cmds = vec![
        // Upload ring slot 0 (offset 0) and transition mip 0 -> RENDER_TARGET via Enhanced Barriers.
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RES_CB_RING,
            dst_offset: 0,
            src_id: RES_RING_UP,
            src_offset: 0,
            num_bytes: 32,
        },
        D3d12ExecCommand::EnhancedBarriers(vec![
            enhanced_buf_barrier(
                RES_CB_RING,
                0,
                256,
                D3d12BarrierSync::COPY,
                D3d12BarrierSync::PIXEL_SHADING,
                D3d12BarrierAccess::COPY_DEST,
                D3d12BarrierAccess::CONSTANT_BUFFER,
            ),
            enhanced_tex_mip_barrier(
                RES_MIP_TEX,
                0,
                D3d12BarrierSync::NONE,
                D3d12BarrierSync::RENDER_TARGET,
                D3d12BarrierAccess::NO_ACCESS,
                D3d12BarrierAccess::RENDER_TARGET,
                D3d12BarrierLayout::UNDEFINED,
                D3d12BarrierLayout::RENDER_TARGET,
            ),
        ]),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_MIP_TEX, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W0 as f32, H0 as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W0 as i32, H0 as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_MIP0,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_ps0_cb.spirv_binding,
                kind: b_ps0_cb.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: RES_CB_RING,
                    offset: 0,
                    size: 256,
                },
            }],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Upload ring slot 1 (offset 256), flip mip 0 RTV -> SRV and mip 1 UNDEFINED -> RTV.
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RES_CB_RING,
            dst_offset: 256,
            src_id: RES_RING_UP,
            src_offset: 256,
            num_bytes: 32,
        },
        D3d12ExecCommand::EnhancedBarriers(vec![
            enhanced_buf_barrier(
                RES_CB_RING,
                256,
                256,
                D3d12BarrierSync::COPY,
                D3d12BarrierSync::PIXEL_SHADING,
                D3d12BarrierAccess::COPY_DEST,
                D3d12BarrierAccess::CONSTANT_BUFFER,
            ),
            enhanced_tex_mip_barrier(
                RES_MIP_TEX,
                0,
                D3d12BarrierSync::RENDER_TARGET,
                D3d12BarrierSync::PIXEL_SHADING,
                D3d12BarrierAccess::RENDER_TARGET,
                D3d12BarrierAccess::SHADER_RESOURCE,
                D3d12BarrierLayout::RENDER_TARGET,
                D3d12BarrierLayout::SHADER_RESOURCE,
            ),
            enhanced_tex_mip_barrier(
                RES_MIP_TEX,
                1,
                D3d12BarrierSync::NONE,
                D3d12BarrierSync::RENDER_TARGET,
                D3d12BarrierAccess::NO_ACCESS,
                D3d12BarrierAccess::RENDER_TARGET,
                D3d12BarrierLayout::UNDEFINED,
                D3d12BarrierLayout::RENDER_TARGET,
            ),
        ]),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_MIP_TEX, 1)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W1 as f32, H1 as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W1 as i32, H1 as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DOWN,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_psd_cb.spirv_binding,
                    kind: b_psd_cb.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: RES_CB_RING,
                        offset: 256,
                        size: 256,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_psd_tex.spirv_binding,
                    kind: b_psd_tex.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: RES_MIP_TEX,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Upload ring slot 2 (offset 512), flip mip 1 RTV -> SRV and mip 2 UNDEFINED -> RTV.
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RES_CB_RING,
            dst_offset: 512,
            src_id: RES_RING_UP,
            src_offset: 512,
            num_bytes: 32,
        },
        D3d12ExecCommand::EnhancedBarriers(vec![
            enhanced_buf_barrier(
                RES_CB_RING,
                512,
                256,
                D3d12BarrierSync::COPY,
                D3d12BarrierSync::PIXEL_SHADING,
                D3d12BarrierAccess::COPY_DEST,
                D3d12BarrierAccess::CONSTANT_BUFFER,
            ),
            enhanced_tex_mip_barrier(
                RES_MIP_TEX,
                1,
                D3d12BarrierSync::RENDER_TARGET,
                D3d12BarrierSync::PIXEL_SHADING,
                D3d12BarrierAccess::RENDER_TARGET,
                D3d12BarrierAccess::SHADER_RESOURCE,
                D3d12BarrierLayout::RENDER_TARGET,
                D3d12BarrierLayout::SHADER_RESOURCE,
            ),
            enhanced_tex_mip_barrier(
                RES_MIP_TEX,
                2,
                D3d12BarrierSync::NONE,
                D3d12BarrierSync::RENDER_TARGET,
                D3d12BarrierAccess::NO_ACCESS,
                D3d12BarrierAccess::RENDER_TARGET,
                D3d12BarrierLayout::UNDEFINED,
                D3d12BarrierLayout::RENDER_TARGET,
            ),
        ]),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_MIP_TEX, 2)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W2 as f32, H2 as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W2 as i32, H2 as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DOWN,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_psd_cb.spirv_binding,
                    kind: b_psd_cb.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: RES_CB_RING,
                        offset: 512,
                        size: 256,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_psd_tex.spirv_binding,
                    kind: b_psd_tex.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: RES_MIP_TEX,
                        most_detailed_mip: 1,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Transition all 3 mips individually to COPY_SOURCE via Enhanced Barriers for readback.
        D3d12ExecCommand::EnhancedBarriers(vec![
            enhanced_tex_mip_barrier(
                RES_MIP_TEX,
                0,
                D3d12BarrierSync::PIXEL_SHADING,
                D3d12BarrierSync::COPY,
                D3d12BarrierAccess::SHADER_RESOURCE,
                D3d12BarrierAccess::COPY_SOURCE,
                D3d12BarrierLayout::SHADER_RESOURCE,
                D3d12BarrierLayout::COPY_SOURCE,
            ),
            enhanced_tex_mip_barrier(
                RES_MIP_TEX,
                1,
                D3d12BarrierSync::PIXEL_SHADING,
                D3d12BarrierSync::COPY,
                D3d12BarrierAccess::SHADER_RESOURCE,
                D3d12BarrierAccess::COPY_SOURCE,
                D3d12BarrierLayout::SHADER_RESOURCE,
                D3d12BarrierLayout::COPY_SOURCE,
            ),
            enhanced_tex_mip_barrier(
                RES_MIP_TEX,
                2,
                D3d12BarrierSync::RENDER_TARGET,
                D3d12BarrierSync::COPY,
                D3d12BarrierAccess::RENDER_TARGET,
                D3d12BarrierAccess::COPY_SOURCE,
                D3d12BarrierLayout::RENDER_TARGET,
                D3d12BarrierLayout::COPY_SOURCE,
            ),
        ]),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_M0,
            dst_offset: 0,
            row_pitch: PITCH0,
            width: W0,
            height: H0,
            src_tex_id: RES_MIP_TEX,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_M1,
            dst_offset: 0,
            row_pitch: PITCH1,
            width: W1,
            height: H1,
            src_tex_id: RES_MIP_TEX,
            src_mip: 1,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_M2,
            dst_offset: 0,
            row_pitch: PITCH2,
            width: W2,
            height: H2,
            src_tex_id: RES_MIP_TEX,
            src_mip: 2,
            src_array_slice: 0,
        },
    ];

    let uploads = [(RES_RING_UP, ring_upload_bytes.as_slice())];
    let result = exec
        .execute_batch(
            &resources,
            &uploads,
            &[
                (RES_RB_M0, (PITCH0 * H0) as usize),
                (RES_RB_M1, (PITCH1 * H1) as usize),
                (RES_RB_M2, (PITCH2 * H2) as usize),
            ],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("entry902 test 1 execute_batch failed");

    // Build exact CPU reference for all 3 mip levels.
    let quantize = |v: f32| -> u8 { (v.clamp(0.0, 1.0) * 255.0).round() as u8 };
    let mut ref_m0 = vec![[0u8; 4]; (W0 * H0) as usize];
    for y in 0..H0 {
        for x in 0..W0 {
            let qx = x >> 4;
            let qy = y >> 4;
            let checker = (x & 1) ^ (y & 1);
            let base = match (qx, qy, checker != 0) {
                (0, 0, true) => [200.0f32, 40.0, 40.0],
                (0, 0, false) => [120.0, 80.0, 40.0],
                (1, 0, true) => [40.0, 200.0, 60.0],
                (1, 0, false) => [40.0, 120.0, 100.0],
                (0, 1, true) => [40.0, 80.0, 220.0],
                (0, 1, false) => [80.0, 80.0, 140.0],
                (_, _, true) => [220.0, 200.0, 40.0],
                (_, _, false) => [140.0, 160.0, 80.0],
            };
            let px = [
                quantize((base[0] / 255.0) * tint0[0] + bias0[0]),
                quantize((base[1] / 255.0) * tint0[1] + bias0[1]),
                quantize((base[2] / 255.0) * tint0[2] + bias0[2]),
                255,
            ];
            ref_m0[(y * W0 + x) as usize] = px;
        }
    }

    let downsample_ref = |src: &[[u8; 4]],
                          src_w: u32,
                          dst_w: u32,
                          dst_h: u32,
                          tint: [f32; 4],
                          bias: [f32; 4]|
     -> Vec<[u8; 4]> {
        let mut dst = vec![[0u8; 4]; (dst_w * dst_h) as usize];
        for y in 0..dst_h {
            for x in 0..dst_w {
                let mut sum = [0.0f32; 3];
                for dy in 0..2 {
                    for dx in 0..2 {
                        let p = src[((2 * y + dy) * src_w + (2 * x + dx)) as usize];
                        for c in 0..3 {
                            sum[c] += f32::from(p[c]) / 255.0;
                        }
                    }
                }
                dst[(y * dst_w + x) as usize] = [
                    quantize(sum[0] * 0.25 * tint[0] + bias[0]),
                    quantize(sum[1] * 0.25 * tint[1] + bias[1]),
                    quantize(sum[2] * 0.25 * tint[2] + bias[2]),
                    255,
                ];
            }
        }
        dst
    };

    let ref_m1 = downsample_ref(&ref_m0, W0, W1, H1, tint1, bias1);
    let ref_m2 = downsample_ref(&ref_m1, W1, W2, H2, tint2, bias2);

    let verify_mip = |mip_idx: u32, rb: &[u8], pitch: u32, w: u32, h: u32, expected: &[[u8; 4]]| {
        let mut max_diff = 0u8;
        let mut mismatches = 0usize;
        for y in 0..h {
            for x in 0..w {
                let got = read_rgba8(rb, pitch, x, y);
                let exp = expected[(y * w + x) as usize];
                let d = (0..4).map(|c| got[c].abs_diff(exp[c])).max().unwrap_or(0);
                max_diff = max_diff.max(d);
                if d > 1 {
                    if mismatches < 8 {
                        eprintln!(
                            "[entry902 mip{mip_idx} mismatch] ({x},{y}) got={got:?} exp={exp:?}"
                        );
                    }
                    mismatches += 1;
                }
            }
        }
        assert_eq!(
            mismatches, 0,
            "mip {mip_idx}: {mismatches} pixels exceeded 1 LSB tolerance (max_diff={max_diff})"
        );
        max_diff
    };

    let d0 = verify_mip(
        0,
        find_rb(&result.readback_buffers, RES_RB_M0),
        PITCH0,
        W0,
        H0,
        &ref_m0,
    );
    let d1 = verify_mip(
        1,
        find_rb(&result.readback_buffers, RES_RB_M1),
        PITCH1,
        W1,
        H1,
        &ref_m1,
    );
    let d2 = verify_mip(
        2,
        find_rb(&result.readback_buffers, RES_RB_M2),
        PITCH2,
        W2,
        H2,
        &ref_m2,
    );

    eprintln!(
        "[entry902 PASS] {label} on `{}`: m0(32x32) max_diff={d0}, m1(16x16) max_diff={d1}, m2(8x8) max_diff={d2}",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            RES_RING_UP,
            RES_CB_RING,
            RES_MIP_TEX,
            RES_RB_M0,
            RES_RB_M1,
            RES_RB_M2,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: HDR Float Blending (R11G11B10_FLOAT + R16G16B16A16_FLOAT) +
//         Dynamic OMSetBlendFactor across 3 draws
// ============================================================================

const HDR_BLEND_MRT_PS_HLSL: &str = r#"
cbuffer DrawColor : register(b0) {
    float4 gColor;
};

struct PsOut {
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
};

PsOut main(float4 pos : SV_Position) {
    PsOut o;
    o.rt0 = gColor;
    o.rt1 = gColor;
    return o;
}
"#;

#[test]
fn entry902_hdr_float_dynamic_blend_factor_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "hdr_float_dynamic_blend_factor";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 32;
    const H: u32 = 32;
    const PITCH_11: u32 = aligned_pitch(W * 4);
    const PITCH_16: u32 = aligned_pitch(W * 8);

    const RES_RTV_11: u64 = 902_2001;
    const RES_RTV_16: u64 = 902_2002;
    const RES_RB_11: u64 = 902_2003;
    const RES_RB_16: u64 = 902_2004;
    const PSO_HDR: u64 = 902_2101;

    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "entry902_hdr_vs.hlsl",
        FULLSCREEN_TRI_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "entry902_hdr_ps.hlsl",
        HDR_BLEND_MRT_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let b_ps_cb = find_binding(&ps_bindings, &[0], 0);

    let resources = [
        make_tex2d_spec(
            RES_RTV_11,
            W,
            H,
            1,
            DXGI_FORMAT_R11G11B10_FLOAT,
            false,
            true,
        ),
        make_tex2d_spec(
            RES_RTV_16,
            W,
            H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            true,
        ),
        make_buffer_spec(RES_RB_11, u64::from(PITCH_11 * H), false, true),
        make_buffer_spec(RES_RB_16, u64::from(PITCH_16 * H), false, true),
    ];

    let mut pso = make_fullscreen_gfx_pso(
        PSO_HDR,
        vs_spv,
        ps_spv,
        merge_bindings(&[&vs_bindings, &ps_bindings]),
        DXGI_FORMAT_R11G11B10_FLOAT,
    );
    pso.num_rts = 2;
    pso.rtv_formats[0] = DXGI_FORMAT_R11G11B10_FLOAT;
    pso.rtv_formats[1] = DXGI_FORMAT_R16G16B16A16_FLOAT;
    for slot in 0..2 {
        pso.blend_enable[slot] = true;
        pso.src_blend[slot] = D3D12_BLEND_BLEND_FACTOR;
        pso.dst_blend[slot] = D3D12_BLEND_INV_BLEND_FACTOR;
        pso.blend_op[slot] = D3D12_BLEND_OP_ADD;
        pso.src_blend_alpha[slot] = D3D12_BLEND_BLEND_FACTOR;
        pso.dst_blend_alpha[slot] = D3D12_BLEND_INV_BLEND_FACTOR;
        pso.blend_op_alpha[slot] = D3D12_BLEND_OP_ADD;
    }

    // Dyadic HDR values (> 1.0) and dyadic blend factors so f16 and R11G11B10_FLOAT are exact.
    let base: [f32; 4] = [2.0, 1.0, 0.5, 1.0];
    let f1: [f32; 4] = [0.25, 0.50, 0.75, 0.50];
    let c1: [f32; 4] = [6.0, 5.0, 4.5, 3.0];
    let f2: [f32; 4] = [0.50, 0.25, 0.25, 0.75];
    let c2: [f32; 4] = [11.0, 7.0, 7.5, 6.0];
    let f3: [f32; 4] = [0.75, 0.50, 0.50, 0.25];
    let c3: [f32; 4] = [3.0, 10.0, 12.5, 1.0];

    let blend_step = |dst: [f32; 4], src: [f32; 4], fac: [f32; 4]| -> [f32; 4] {
        [
            src[0] * fac[0] + dst[0] * (1.0 - fac[0]),
            src[1] * fac[1] + dst[1] * (1.0 - fac[1]),
            src[2] * fac[2] + dst[2] * (1.0 - fac[2]),
            src[3] * fac[3] + dst[3] * (1.0 - fac[3]),
        ]
    };
    let stage1 = blend_step(base, c1, f1); // [3.0, 3.0, 3.5, 2.0]
    let stage2 = blend_step(stage1, c2, f2); // [7.0, 4.0, 4.5, 5.0]
    let stage3 = blend_step(stage2, c3, f3); // [4.0, 7.0, 8.5, 4.0]

    let inline_color = |c: [f32; 4]| -> Vec<D3d12ExecBoundSlot> {
        vec![D3d12ExecBoundSlot {
            spirv_binding: b_ps_cb.spirv_binding,
            kind: b_ps_cb.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::InlineConstants {
                words: c.iter().map(|v| v.to_bits()).collect(),
            },
        }]
    };

    let cmds = vec![
        barrier_cmd(
            RES_RTV_11,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        barrier_cmd(
            RES_RTV_16,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_RTV_11,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: base,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_RTV_16,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: base,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![
                D3d12ExecRenderTarget::mip(RES_RTV_11, 0),
                D3d12ExecRenderTarget::mip(RES_RTV_16, 0),
            ],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        // Draw 1: full 32x32 with blend factor f1.
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetBlendFactor(f1),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_HDR,
            bindings: inline_color(c1),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Draw 2: x in 10..32 with mid-command-list dynamic SetBlendFactor(f2).
        D3d12ExecCommand::SetScissors(vec![[10, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetBlendFactor(f2),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_HDR,
            bindings: inline_color(c2),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Draw 3: x in 20..32 with mid-command-list dynamic SetBlendFactor(f3).
        D3d12ExecCommand::SetScissors(vec![[20, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetBlendFactor(f3),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_HDR,
            bindings: inline_color(c3),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RES_RTV_11,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            RES_RTV_16,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_11,
            dst_offset: 0,
            row_pitch: PITCH_11,
            width: W,
            height: H,
            src_tex_id: RES_RTV_11,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_16,
            dst_offset: 0,
            row_pitch: PITCH_16,
            width: W,
            height: H,
            src_tex_id: RES_RTV_16,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let result = exec
        .execute_batch(
            &resources,
            &[],
            &[
                (RES_RB_11, (PITCH_11 * H) as usize),
                (RES_RB_16, (PITCH_16 * H) as usize),
            ],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("entry902 test 2 execute_batch failed");

    let rb11 = find_rb(&result.readback_buffers, RES_RB_11);
    let rb16 = find_rb(&result.readback_buffers, RES_RB_16);

    let mut max_err_11 = 0.0f32;
    let mut max_err_16 = 0.0f32;
    for y in 0..H {
        for x in 0..W {
            let exp = if x < 10 {
                stage1
            } else if x < 20 {
                stage2
            } else {
                stage3
            };

            // R11G11B10_FLOAT check (RGB).
            let off11 = (y * PITCH_11 + x * 4) as usize;
            let packed11 = u32::from_le_bytes([
                rb11[off11],
                rb11[off11 + 1],
                rb11[off11 + 2],
                rb11[off11 + 3],
            ]);
            let got11 = decode_r11g11b10_float(packed11);
            for c in 0..3 {
                let err = (got11[c] - exp[c]).abs();
                max_err_11 = max_err_11.max(err);
                assert!(
                    err <= 0.02,
                    "R11G11B10_FLOAT mismatch at ({x},{y}) ch={c}: got={} exp={} (err={err})",
                    got11[c],
                    exp[c]
                );
            }

            // R16G16B16A16_FLOAT check (RGBA).
            let off16 = (y * PITCH_16 + x * 8) as usize;
            let got16 = [
                f16_to_f32(u16::from_le_bytes([rb16[off16], rb16[off16 + 1]])),
                f16_to_f32(u16::from_le_bytes([rb16[off16 + 2], rb16[off16 + 3]])),
                f16_to_f32(u16::from_le_bytes([rb16[off16 + 4], rb16[off16 + 5]])),
                f16_to_f32(u16::from_le_bytes([rb16[off16 + 6], rb16[off16 + 7]])),
            ];
            for c in 0..4 {
                let err = (got16[c] - exp[c]).abs();
                max_err_16 = max_err_16.max(err);
                assert!(
                    err <= 0.005,
                    "R16G16B16A16_FLOAT mismatch at ({x},{y}) ch={c}: got={} exp={} (err={err})",
                    got16[c],
                    exp[c]
                );
            }
        }
    }

    eprintln!(
        "[entry902 PASS] {label} on `{}`: pixels=1024/1024, max_err_r11g11b10={max_err_11:.6}, max_err_rgba16f={max_err_16:.6}",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[RES_RTV_11, RES_RTV_16, RES_RB_11, RES_RB_16],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Two-Pass Atomic Stream Compaction + ExecuteIndirect Dispatch
// ============================================================================

const COMPACT_FILTER_CS_HLSL: &str = r#"
struct StreamItem {
    uint id;
    uint value;
    uint keep;
    uint tag;
};

StructuredBuffer<StreamItem> gInput : register(t0);
RWStructuredBuffer<StreamItem> gCompact : register(u0);
RWByteAddressBuffer gCounter : register(u1);
RWByteAddressBuffer gArgs : register(u2);

[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < 256u) {
        StreamItem item = gInput[i];
        if (item.keep != 0u) {
            uint slot = 0u;
            gCounter.InterlockedAdd(0u, 1u, slot);
            gCompact[slot] = item;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (i == 0u) {
        uint count = gCounter.Load(0u);
        uint groups = (count + 63u) / 64u;
        gArgs.Store3(0u, uint3(groups, 1u, 1u));
    }
}
"#;

const COMPACT_TRANSFORM_CS_HLSL: &str = r#"
struct StreamItem {
    uint id;
    uint value;
    uint keep;
    uint tag;
};

ByteAddressBuffer gCounter : register(t0);
RWStructuredBuffer<StreamItem> gCompact : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint count = gCounter.Load(0u);
    uint idx = tid.x;
    if (idx >= count) {
        return;
    }
    StreamItem item = gCompact[idx];
    uint new_val = item.value * 3u + 17u;
    item.value = new_val;
    item.keep = 2u;
    item.tag = (item.id * 131u) ^ new_val ^ 0xA5A5u;
    gCompact[idx] = item;
}
"#;

#[test]
fn entry902_atomic_stream_compaction_indirect_dispatch_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "atomic_stream_compaction_indirect_dispatch";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const ITEM_COUNT: usize = 256;
    const ITEM_STRIDE: usize = 16;
    const BUF_BYTES: u64 = (ITEM_COUNT * ITEM_STRIDE) as u64;
    const META_BYTES: u64 = 256;

    const RES_IN_UP: u64 = 902_3001;
    const RES_ZERO_UP: u64 = 902_3002;
    const RES_INPUT: u64 = 902_3003;
    const RES_COMPACT: u64 = 902_3004;
    const RES_COUNTER: u64 = 902_3005;
    const RES_ARGS: u64 = 902_3006;
    const RES_RB_COMPACT: u64 = 902_3007;
    const RES_RB_COUNTER: u64 = 902_3008;
    const RES_RB_ARGS: u64 = 902_3009;

    const PSO_PASS1: u64 = 902_3101;
    const PSO_PASS2: u64 = 902_3102;

    let (cs1_spv, cs1_bindings) = compile_hlsl_stage(
        "entry902_compact_pass1_cs.hlsl",
        COMPACT_FILTER_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (cs2_spv, cs2_bindings) = compile_hlsl_stage(
        "entry902_compact_pass2_cs.hlsl",
        COMPACT_TRANSFORM_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );

    let b1_in = find_binding(&cs1_bindings, &[2], 0);
    let b1_out = find_binding(&cs1_bindings, &[4], 0);
    let b1_cnt = find_binding(&cs1_bindings, &[4], 1);
    let b1_args = find_binding(&cs1_bindings, &[4], 2);

    let b2_cnt = find_binding(&cs2_bindings, &[2], 0);
    let b2_out = find_binding(&cs2_bindings, &[4], 0);

    // Build 256 deterministic inputs: keep when (i % 3 == 0) || (i % 5 == 0) -> 120 survivors.
    let mut input_bytes = Vec::with_capacity(BUF_BYTES as usize);
    let mut expected_survivors = std::collections::BTreeMap::<u32, (u32, u32)>::new();
    for i in 0..ITEM_COUNT as u32 {
        let keep = u32::from(i % 3 == 0 || i % 5 == 0);
        let value = i * 7 + 11;
        let tag = 0x1000 + i;
        input_bytes.extend_from_slice(&i.to_le_bytes());
        input_bytes.extend_from_slice(&value.to_le_bytes());
        input_bytes.extend_from_slice(&keep.to_le_bytes());
        input_bytes.extend_from_slice(&tag.to_le_bytes());
        if keep != 0 {
            let new_val = value * 3 + 17;
            let new_tag = (i * 131) ^ new_val ^ 0xA5A5;
            expected_survivors.insert(i, (new_val, new_tag));
        }
    }
    assert_eq!(expected_survivors.len(), 120);

    let zero_bytes = vec![0u8; BUF_BYTES as usize];

    let resources = [
        make_buffer_spec(RES_IN_UP, BUF_BYTES, true, false),
        make_buffer_spec(RES_ZERO_UP, BUF_BYTES, true, false),
        make_buffer_spec(RES_INPUT, BUF_BYTES, false, false),
        make_buffer_spec(RES_COMPACT, BUF_BYTES, false, false),
        make_buffer_spec(RES_COUNTER, META_BYTES, false, false),
        make_buffer_spec(RES_ARGS, META_BYTES, false, false),
        make_buffer_spec(RES_RB_COMPACT, BUF_BYTES, false, true),
        make_buffer_spec(RES_RB_COUNTER, META_BYTES, false, true),
        make_buffer_spec(RES_RB_ARGS, META_BYTES, false, true),
    ];

    let cmp_psos = [
        D3d12ExecComputePsoSpec {
            id: PSO_PASS1,
            cs_spirv: cs1_spv,
            bindings: cs1_bindings,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_PASS2,
            cs_spirv: cs2_spv,
            bindings: cs2_bindings,
        },
    ];

    let cmds = vec![
        // Upload input + zero-initialize compact buffer, atomic counter, and indirect args.
        barrier_cmd(
            RES_INPUT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        barrier_cmd(
            RES_COMPACT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        barrier_cmd(
            RES_COUNTER,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        barrier_cmd(
            RES_ARGS,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RES_INPUT,
            dst_offset: 0,
            src_id: RES_IN_UP,
            src_offset: 0,
            num_bytes: BUF_BYTES,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RES_COMPACT,
            dst_offset: 0,
            src_id: RES_ZERO_UP,
            src_offset: 0,
            num_bytes: BUF_BYTES,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RES_COUNTER,
            dst_offset: 0,
            src_id: RES_ZERO_UP,
            src_offset: 0,
            num_bytes: META_BYTES,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RES_ARGS,
            dst_offset: 0,
            src_id: RES_ZERO_UP,
            src_offset: 0,
            num_bytes: META_BYTES,
        },
        barrier_cmd(
            RES_INPUT,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RES_COMPACT,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            RES_COUNTER,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            RES_ARGS,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Pass 1: filter 256 items via InterlockedAdd and emit DispatchIndirect arguments.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_PASS1,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b1_in.spirv_binding,
                    kind: b1_in.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: RES_INPUT,
                        offset: 0,
                        size: BUF_BYTES,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b1_out.spirv_binding,
                    kind: b1_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: RES_COMPACT,
                        offset: 0,
                        size: BUF_BYTES,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b1_cnt.spirv_binding,
                    kind: b1_cnt.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: RES_COUNTER,
                        offset: 0,
                        size: META_BYTES,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b1_args.spirv_binding,
                    kind: b1_args.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: RES_ARGS,
                        offset: 0,
                        size: META_BYTES,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        // Synchronize Pass 1 -> Pass 2.
        barrier_cmd(
            RES_ARGS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        barrier_cmd(
            RES_COUNTER,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RES_COMPACT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Pass 2: ExecuteIndirect(Dispatch) transforming only surviving elements.
        D3d12ExecCommand::ExecuteIndirect {
            pso_id: PSO_PASS2,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b2_cnt.spirv_binding,
                    kind: b2_cnt.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: RES_COUNTER,
                        offset: 0,
                        size: META_BYTES,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b2_out.spirv_binding,
                    kind: b2_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: RES_COMPACT,
                        offset: 0,
                        size: BUF_BYTES,
                    },
                },
            ],
            args: vec![D3d12ExecIndirectArg::Dispatch],
            arg_buf_id: RES_ARGS,
            arg_offset: 0,
            count_buf_id: None,
            count_offset: 0,
            max_count: 1,
            stride: 12,
        },
        // Read back compacted output, counter, and indirect dispatch arguments.
        barrier_cmd(
            RES_COMPACT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            RES_COUNTER,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            RES_ARGS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RES_RB_COMPACT,
            dst_offset: 0,
            src_id: RES_COMPACT,
            src_offset: 0,
            num_bytes: BUF_BYTES,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RES_RB_COUNTER,
            dst_offset: 0,
            src_id: RES_COUNTER,
            src_offset: 0,
            num_bytes: META_BYTES,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RES_RB_ARGS,
            dst_offset: 0,
            src_id: RES_ARGS,
            src_offset: 0,
            num_bytes: META_BYTES,
        },
    ];

    let uploads = [
        (RES_IN_UP, input_bytes.as_slice()),
        (RES_ZERO_UP, zero_bytes.as_slice()),
    ];

    let result = exec
        .execute_batch(
            &resources,
            &uploads,
            &[
                (RES_RB_COMPACT, BUF_BYTES as usize),
                (RES_RB_COUNTER, META_BYTES as usize),
                (RES_RB_ARGS, META_BYTES as usize),
            ],
            &[],
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("entry902 test 3 execute_batch failed");

    let rb_counter = find_rb(&result.readback_buffers, RES_RB_COUNTER);
    let rb_args = find_rb(&result.readback_buffers, RES_RB_ARGS);
    let rb_compact = find_rb(&result.readback_buffers, RES_RB_COMPACT);

    let count = u32::from_le_bytes([rb_counter[0], rb_counter[1], rb_counter[2], rb_counter[3]]);
    let args = [
        u32::from_le_bytes([rb_args[0], rb_args[1], rb_args[2], rb_args[3]]),
        u32::from_le_bytes([rb_args[4], rb_args[5], rb_args[6], rb_args[7]]),
        u32::from_le_bytes([rb_args[8], rb_args[9], rb_args[10], rb_args[11]]),
    ];
    assert_eq!(count, 120, "compacted count mismatch");
    assert_eq!(args, [2, 1, 1], "indirect dispatch arguments mismatch");

    let mut seen_ids = std::collections::BTreeSet::<u32>::new();
    let mut gpu_val_sum = 0u64;
    let mut gpu_tag_xor = 0u32;
    for slot in 0..count as usize {
        let off = slot * ITEM_STRIDE;
        let id = u32::from_le_bytes(rb_compact[off..off + 4].try_into().unwrap());
        let val = u32::from_le_bytes(rb_compact[off + 4..off + 8].try_into().unwrap());
        let keep = u32::from_le_bytes(rb_compact[off + 8..off + 12].try_into().unwrap());
        let tag = u32::from_le_bytes(rb_compact[off + 12..off + 16].try_into().unwrap());

        assert!(
            seen_ids.insert(id),
            "duplicate compacted id={id} at slot={slot}"
        );
        let &(exp_val, exp_tag) = expected_survivors
            .get(&id)
            .unwrap_or_else(|| panic!("unexpected non-surviving id={id} at slot={slot}"));
        assert_eq!(keep, 2, "slot={slot} id={id} was not transformed by Pass 2");
        assert_eq!(val, exp_val, "slot={slot} id={id} value mismatch");
        assert_eq!(tag, exp_tag, "slot={slot} id={id} tag mismatch");
        gpu_val_sum += u64::from(val);
        gpu_tag_xor ^= tag;
    }
    assert_eq!(seen_ids.len(), expected_survivors.len());

    let exp_val_sum: u64 = expected_survivors
        .values()
        .map(|&(v, _)| u64::from(v))
        .sum();
    let exp_tag_xor: u32 = expected_survivors
        .values()
        .fold(0u32, |acc, &(_, t)| acc ^ t);
    assert_eq!(
        gpu_val_sum, exp_val_sum,
        "compacted value checksum mismatch"
    );
    assert_eq!(
        gpu_tag_xor, exp_tag_xor,
        "compacted tag XOR checksum mismatch"
    );

    // Verify all tail slots (120..256) remain strictly zeroed.
    for slot in count as usize..ITEM_COUNT {
        let off = slot * ITEM_STRIDE;
        let tail = &rb_compact[off..off + ITEM_STRIDE];
        assert!(
            tail.iter().all(|&b| b == 0),
            "non-zero tail slot={slot}: {tail:?}"
        );
    }

    eprintln!(
        "[entry902 PASS] {label} on `{}`: count={count}, args={args:?}, sum={gpu_val_sum}, xor=0x{gpu_tag_xor:08x}, zero_tail=136/136",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            RES_IN_UP,
            RES_ZERO_UP,
            RES_INPUT,
            RES_COMPACT,
            RES_COUNTER,
            RES_ARGS,
            RES_RB_COMPACT,
            RES_RB_COUNTER,
            RES_RB_ARGS,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: Single Render Pass Multi-Topology (TRIANGLELIST + Depth-Biased
//         Coplanar Decal + LINELIST + POINTLIST)
// ============================================================================

const TOPO_POS3_VS_HLSL: &str = r#"
struct VsIn {
    float3 pos : POSITION;
};

struct VsOut {
    float4 pos : SV_Position;
};

VsOut main(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos, 1.0);
    return o;
}
"#;

const TOPO_SOLID_PS_HLSL: &str = r#"
cbuffer SolidColor : register(b0) {
    float4 gColor;
};

float4 main(float4 pos : SV_Position) : SV_Target0 {
    return gColor;
}
"#;

fn push_vertex3(buf: &mut Vec<u8>, x: f32, y: f32, z: f32) {
    buf.extend_from_slice(&x.to_le_bytes());
    buf.extend_from_slice(&y.to_le_bytes());
    buf.extend_from_slice(&z.to_le_bytes());
}

fn px_to_ndc_x(px: f32, w: f32) -> f32 {
    (px / w) * 2.0 - 1.0
}

fn px_to_ndc_y(py: f32, h: f32) -> f32 {
    1.0 - (py / h) * 2.0
}

#[test]
fn entry902_multi_topology_depth_bias_decal_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "multi_topology_depth_bias_decal";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_BYTES: u64 = (PITCH * H) as u64;

    const RES_VB_UP: u64 = 902_4001;
    const RES_RTV: u64 = 902_4002;
    const RES_DSV: u64 = 902_4003;
    const RES_RB: u64 = 902_4004;

    const PSO_BASE: u64 = 902_4101;
    const PSO_DECAL: u64 = 902_4102;
    const PSO_LINES: u64 = 902_4103;
    const PSO_POINTS: u64 = 902_4104;

    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "entry902_topo_vs.hlsl",
        TOPO_POS3_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "entry902_topo_ps.hlsl",
        TOPO_SOLID_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let b_ps_cb = find_binding(&ps_bindings, &[0], 0);
    let merged_bindings = merge_bindings(&[&vs_bindings, &ps_bindings]);

    // Sloped depth plane: z(x_px) = 0.40 + 0.20 * ((x_px - 8.0) / 48.0).
    let plane_z = |x_px: f32| -> f32 { 0.40 + 0.20 * ((x_px - 8.0) / 48.0) };

    let mut vb_bytes = Vec::new();
    let wf = W as f32;
    let hf = H as f32;

    // 1. Base plane TRIANGLELIST (6 vertices, vertex offset 0): x in [8, 56], y in [8, 56].
    let bx0 = px_to_ndc_x(8.0, wf);
    let bx1 = px_to_ndc_x(56.0, wf);
    let by0 = px_to_ndc_y(8.0, hf);
    let by1 = px_to_ndc_y(56.0, hf);
    let bz0 = plane_z(8.0);
    let bz1 = plane_z(56.0);
    push_vertex3(&mut vb_bytes, bx0, by0, bz0);
    push_vertex3(&mut vb_bytes, bx1, by0, bz1);
    push_vertex3(&mut vb_bytes, bx1, by1, bz1);
    push_vertex3(&mut vb_bytes, bx0, by0, bz0);
    push_vertex3(&mut vb_bytes, bx1, by1, bz1);
    push_vertex3(&mut vb_bytes, bx0, by1, bz0);

    // 2. Coplanar decal TRIANGLELIST (6 vertices, vertex offset 6): x in [20, 44], y in [20, 44].
    // Uses the EXACT same z(x) equation as the base plane; DepthBias + SlopeScaledDepthBias
    // must defeat Z-fighting cleanly under LESS depth testing.
    let dx0 = px_to_ndc_x(20.0, wf);
    let dx1 = px_to_ndc_x(44.0, wf);
    let dy0 = px_to_ndc_y(20.0, hf);
    let dy1 = px_to_ndc_y(44.0, hf);
    let dz0 = plane_z(20.0);
    let dz1 = plane_z(44.0);
    push_vertex3(&mut vb_bytes, dx0, dy0, dz0);
    push_vertex3(&mut vb_bytes, dx1, dy0, dz1);
    push_vertex3(&mut vb_bytes, dx1, dy1, dz1);
    push_vertex3(&mut vb_bytes, dx0, dy0, dz0);
    push_vertex3(&mut vb_bytes, dx1, dy1, dz1);
    push_vertex3(&mut vb_bytes, dx0, dy1, dz0);

    // 3. Crisp border LINELIST (8 vertices, vertex offset 12): pixel centers on rows/cols 6 & 57.
    let lx0 = px_to_ndc_x(6.5, wf);
    let lx1 = px_to_ndc_x(57.5, wf);
    let ly0 = px_to_ndc_y(6.5, hf);
    let ly1 = px_to_ndc_y(57.5, hf);
    // Top, bottom, left, right border lines.
    push_vertex3(&mut vb_bytes, lx0, ly0, 0.1);
    push_vertex3(&mut vb_bytes, lx1, ly0, 0.1);
    push_vertex3(&mut vb_bytes, lx0, ly1, 0.1);
    push_vertex3(&mut vb_bytes, lx1, ly1, 0.1);
    push_vertex3(&mut vb_bytes, lx0, ly0, 0.1);
    push_vertex3(&mut vb_bytes, lx0, ly1, 0.1);
    push_vertex3(&mut vb_bytes, lx1, ly0, 0.1);
    push_vertex3(&mut vb_bytes, lx1, ly1, 0.1);

    // 4. Corner markers POINTLIST (4 vertices, vertex offset 20): exact pixel centers.
    let corner_pts: [(u32, u32); 4] = [(2, 2), (61, 2), (2, 61), (61, 61)];
    for &(px, py) in &corner_pts {
        push_vertex3(
            &mut vb_bytes,
            px_to_ndc_x(px as f32 + 0.5, wf),
            px_to_ndc_y(py as f32 + 0.5, hf),
            0.05,
        );
    }
    vb_bytes.resize(vb_bytes.len().max(256), 0);

    let make_topo_pso = |id: u64,
                         depth_enable: bool,
                         depth_write: bool,
                         depth_bias: i32,
                         slope_scaled_depth_bias: f32|
     -> D3d12ExecGraphicsPsoSpec {
        let mut pso = make_fullscreen_gfx_pso(
            id,
            vs_spv.clone(),
            ps_spv.clone(),
            merged_bindings.clone(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        pso.vs_inputs = vec![("POSITION".to_string(), 0, 0)];
        pso.input_elements = vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }];
        pso.dsv_format = DXGI_FORMAT_D32_FLOAT;
        pso.depth_enable = depth_enable;
        pso.depth_write = depth_write;
        pso.depth_func = D3D12_COMPARISON_FUNC_LESS;
        pso.depth_bias = depth_bias;
        pso.slope_scaled_depth_bias = slope_scaled_depth_bias;
        pso
    };

    let gfx_psos = [
        make_topo_pso(PSO_BASE, true, true, 0, 0.0),
        make_topo_pso(PSO_DECAL, true, false, -100, -2.0),
        make_topo_pso(PSO_LINES, false, false, 0, 0.0),
        make_topo_pso(PSO_POINTS, false, false, 0, 0.0),
    ];

    let resources = [
        make_buffer_spec(RES_VB_UP, vb_bytes.len() as u64, true, false),
        make_tex2d_spec(RES_RTV, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(RES_DSV, W, H, 1, DXGI_FORMAT_D32_FLOAT, true, false),
        make_buffer_spec(RES_RB, RB_BYTES, false, true),
    ];

    let bg_u8: [u8; 4] = [16, 20, 28, 255];
    let base_u8: [u8; 4] = [40, 100, 200, 255];
    let decal_u8: [u8; 4] = [240, 160, 32, 255];
    let line_u8: [u8; 4] = [48, 224, 224, 255];
    let point_u8: [u8; 4] = [244, 48, 220, 255];

    let to_f32_rgba = |c: [u8; 4]| -> [f32; 4] {
        [
            f32::from(c[0]) / 255.0,
            f32::from(c[1]) / 255.0,
            f32::from(c[2]) / 255.0,
            f32::from(c[3]) / 255.0,
        ]
    };

    let solid_binding = |c: [u8; 4]| -> Vec<D3d12ExecBoundSlot> {
        let cf = to_f32_rgba(c);
        vec![D3d12ExecBoundSlot {
            spirv_binding: b_ps_cb.spirv_binding,
            kind: b_ps_cb.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::InlineConstants {
                words: cf.iter().map(|v| v.to_bits()).collect(),
            },
        }]
    };

    let cmds = vec![
        barrier_cmd(
            RES_RTV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        barrier_cmd(
            RES_DSV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_RTV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: to_f32_rgba(bg_u8),
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: RES_DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1, // D3D12_CLEAR_FLAG_DEPTH
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        // Single render pass across all 4 PSOs and 3 topologies.
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_RTV, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(RES_DSV, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, wf, hf, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(RES_VB_UP, 0, 12)],
        },
        // Draw 1: TRIANGLELIST sloped base plane.
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_BASE,
            bindings: solid_binding(base_u8),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Draw 2: TRIANGLELIST coplanar decal with DepthBias + SlopeScaledDepthBias.
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DECAL,
            bindings: solid_binding(decal_u8),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        // Draw 3: LINELIST border lines.
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_LINELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_LINES,
            bindings: solid_binding(line_u8),
            vertex_count: 8,
            instance_count: 1,
            first_vertex: 12,
            first_instance: 0,
        },
        // Draw 4: POINTLIST corner markers.
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_POINTS,
            bindings: solid_binding(point_u8),
            vertex_count: 4,
            instance_count: 1,
            first_vertex: 20,
            first_instance: 0,
        },
        barrier_cmd(
            RES_RTV,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: RES_RTV,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let uploads = [(RES_VB_UP, vb_bytes.as_slice())];
    let result = exec
        .execute_batch(
            &resources,
            &uploads,
            &[(RES_RB, RB_BYTES as usize)],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("entry902 test 4 execute_batch failed");

    let rb = find_rb(&result.readback_buffers, RES_RB);

    // 1. Verify coplanar decal interior (20..44 x 20..44 = 576 pixels): ZERO Z-fighting.
    let mut decal_px = 0usize;
    for y in 20..44 {
        for x in 20..44 {
            let got = read_rgba8(rb, PITCH, x, y);
            assert_eq!(
                got, decal_u8,
                "decal Z-fighting or mismatch at ({x},{y}): got={got:?} exp={decal_u8:?}"
            );
            decal_px += 1;
        }
    }

    // 2. Verify base plane ring around decal (8..56 minus 20..44 = 1728 pixels).
    let mut base_px = 0usize;
    for y in 8..56 {
        for x in 8..56 {
            if (20..44).contains(&x) && (20..44).contains(&y) {
                continue;
            }
            let got = read_rgba8(rb, PITCH, x, y);
            assert_eq!(
                got, base_u8,
                "base plane mismatch at ({x},{y}): got={got:?} exp={base_u8:?}"
            );
            base_px += 1;
        }
    }

    // 3. Verify crisp LINELIST border segments (interior of top/bottom/left/right lines).
    let mut line_px = 0usize;
    for x in 8..56 {
        assert_eq!(
            read_rgba8(rb, PITCH, x, 6),
            line_u8,
            "top border line mismatch at ({x},6)"
        );
        assert_eq!(
            read_rgba8(rb, PITCH, x, 57),
            line_u8,
            "bottom border line mismatch at ({x},57)"
        );
        line_px += 2;
    }
    for y in 8..56 {
        assert_eq!(
            read_rgba8(rb, PITCH, 6, y),
            line_u8,
            "left border line mismatch at (6,{y})"
        );
        assert_eq!(
            read_rgba8(rb, PITCH, 57, y),
            line_u8,
            "right border line mismatch at (57,{y})"
        );
        line_px += 2;
    }

    // 4. Verify POINTLIST 4 corner markers + surrounding background pixels.
    for &(px, py) in &corner_pts {
        let got = read_rgba8(rb, PITCH, px, py);
        assert_eq!(
            got, point_u8,
            "POINTLIST corner marker mismatch at ({px},{py}): got={got:?} exp={point_u8:?}"
        );
    }
    for &(bx, by) in &[(0u32, 0u32), (32, 2), (2, 32), (63, 63), (1, 1), (62, 62)] {
        assert_eq!(
            read_rgba8(rb, PITCH, bx, by),
            bg_u8,
            "background pixel mismatch at ({bx},{by})"
        );
    }

    eprintln!(
        "[entry902 PASS] {label} on `{}`: base={base_px}, decal={decal_px} (0 Z-fighting), lines={line_px}, points=4/4",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &[RES_VB_UP, RES_RTV, RES_DSV, RES_RB], label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
