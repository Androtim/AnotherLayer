//! Entry #730: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. Simultaneous 8-MRT (`SV_Target0..SV_Target7`) Mixed-Format Output:
//!    binds 8 simultaneous render targets in a single graphics PSO (`R8G8B8A8_UNORM`,
//!    `R16G16B16A16_FLOAT`, `R32_UINT`, `R16G16_FLOAT`, `R10G10B10A2_UNORM`,
//!    `R11G11B10_FLOAT`, `R8G8_UNORM`, `R32_FLOAT`), renders a 4-quadrant fullscreen pass
//!    writing distinct exact analytical values to all 8 targets, reads back all 8 targets,
//!    and asserts 100% exact pixel values across all `8 x 1024 = 8192` pixels.
//! 2. `SampleGrad` (Explicit `ddx`/`ddy` Across 4 Mips) + Border Color Samplers
//!    (`TRANSPARENT_BLACK`, `OPAQUE_BLACK`, `OPAQUE_WHITE`) + `ANISOTROPIC` (`MaxAnisotropy = 16`):
//!    uploads a 4-mip texture (`16x16 -> 8x8 -> 4x4 -> 2x2`) with distinct solid colors per
//!    mip level, samples with explicit `SampleGrad` gradients selecting mip `0, 1, 2, 3` using
//!    an `ANISOTROPIC` (`MaxAnisotropy = 16`) sampler, plus samples out-of-bounds UVs
//!    `(-0.5, 0.5)` and `(1.5, 0.5)` across all 3 border-color sampler modes, verifying exact
//!    color readback for every mip and every border color.
//! 3. Per-Mip Subresource Barriers + Split Barriers (`D3D12_BARRIER_SYNC_SPLIT`) Mip-Chain
//!    Downsample Chain:
//!    creates a 4-mip `R8G8B8A8_UNORM` texture (`32x32 -> 16x16 -> 8x8 -> 4x4`), uploads mip 0
//!    with a multi-frequency pattern whose 2x2 box-filter averages are exact integers at every
//!    mip, then generates mip 1 from mip 0, mip 2 from mip 1, and mip 3 from mip 2 using
//!    independent per-mip enhanced subresource transitions (mip `k` in `SHADER_RESOURCE` while
//!    mip `k+1` is simultaneously in `RENDER_TARGET`) paired with split barrier begin/end
//!    transitions, verifying exact downsampled colors on all 4 mips (`1360/1360` pixels).
//! 4. Zero-Leak Teardown: asserts `active_slabs == 0`, `resident_bytes == 0`,
//!    `pending_res == 0`, `pending_slabs == 0`, `tracked == 0`, and `recycled == (0, 0)` on
//!    all 3 tests on both adapters.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecEnhancedBarrier,
    D3d12ExecEnhancedTextureBarrier, D3d12ExecGraphicsPsoSpec, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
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
const DXGI_FORMAT_R10G10B10A2_UNORM: u32 = 24;
const DXGI_FORMAT_R11G11B10_FLOAT: u32 = 26;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R16G16_FLOAT: u32 = 34;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_R8G8_UNORM: u32 = 49;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT: u32 = 0x14;
const D3D12_FILTER_ANISOTROPIC: u32 = 0x55;

const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_TEXTURE_ADDRESS_MODE_BORDER: u32 = 4;

// Vulkan VkBorderColor values used by D3d12ExecResolvedBinding::Sampler.
const VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK: u32 = 0;
const VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK: u32 = 2;
const VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE: u32 = 4;

const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

struct AdapterCaps {
    device_name: String,
    sampler_anisotropy: bool,
    max_anisotropy: f32,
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry730")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry730_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry730 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        sampler_anisotropy: vk_dev.supports_sampler_anisotropy(),
        max_anisotropy: vk_dev.max_sampler_anisotropy(),
    };
    eprintln!(
        "[entry730] {label}: adapter={} vendor=0x{:04x} device=0x{:04x} aniso={} max_aniso={}",
        caps.device_name,
        info.vendor_id,
        info.device_id,
        caps.sampler_anisotropy,
        caps.max_anisotropy,
    );
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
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

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, register: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == register && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={register} in {bindings:?}"))
        .spirv_binding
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
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels,
            dxgi_format,
            is_depth: false,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn base_gfx_pso_mrt(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_formats: [u32; 8],
    num_rts: u32,
) -> D3d12ExecGraphicsPsoSpec {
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
fn enhanced_mip_barrier(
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

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn read_rgba8(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * pitch + x as usize * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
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
            let mut e = 127i32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            (sign << 31) | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xFF << 23) | (mant << 13)
    } else {
        (sign << 31) | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

fn unpack_ufloat_e5m(bits: u32, mant_bits: u32) -> f32 {
    let mant_mask = (1u32 << mant_bits) - 1;
    let exp = (bits >> mant_bits) & 0x1F;
    let mant = bits & mant_mask;
    if exp == 0 {
        (mant as f32) * 2.0f32.powi(-(14 + mant_bits as i32))
    } else if exp == 31 {
        if mant == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        let scale = 2.0f32.powi(exp as i32 - 15);
        scale * (1.0 + (mant as f32) / ((1u32 << mant_bits) as f32))
    }
}

fn unpack_r11g11b10_float(word: u32) -> [f32; 3] {
    let r = unpack_ufloat_e5m(word & 0x7FF, 6);
    let g = unpack_ufloat_e5m((word >> 11) & 0x7FF, 6);
    let b = unpack_ufloat_e5m((word >> 22) & 0x3FF, 5);
    [r, g, b]
}

fn unpack_r10g10b10a2_unorm(word: u32) -> [u32; 4] {
    [
        word & 0x3FF,
        (word >> 10) & 0x3FF,
        (word >> 20) & 0x3FF,
        (word >> 30) & 0x3,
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
        "[entry730 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
    );
    assert_eq!(ring.active_slab_count, 0, "{label}: leaked active slabs");
    assert_eq!(
        ring.resident_slab_bytes, 0,
        "{label}: leaked resident bytes"
    );
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: pending resource destroys remain"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending slab retires remain"
    );
    assert_eq!(tracked, 0, "{label}: tracked allocated bytes leaked");
    assert_eq!(recycled, (0, 0), "{label}: recycled slabs not drained");
}

const FULLSCREEN_TRI_VS_HLSL: &str = r#"
struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

VSOut main(uint vid : SV_VertexID) {
    VSOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.uv = uv;
    o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return o;
}
"#;

// ============================================================================
// Test 1: Simultaneous 8-MRT Mixed-Format Output (SV_Target0..SV_Target7)
// ============================================================================

const MRT8_PS_HLSL: &str = r#"
struct PSOut {
    float4 rt0 : SV_Target0; // R8G8B8A8_UNORM
    float4 rt1 : SV_Target1; // R16G16B16A16_FLOAT
    uint   rt2 : SV_Target2; // R32_UINT
    float2 rt3 : SV_Target3; // R16G16_FLOAT
    float4 rt4 : SV_Target4; // R10G10B10A2_UNORM
    float3 rt5 : SV_Target5; // R11G11B10_FLOAT
    float2 rt6 : SV_Target6; // R8G8_UNORM
    float  rt7 : SV_Target7; // R32_FLOAT
};

PSOut main(float4 pos : SV_Position, float2 uv : TEXCOORD0) {
    PSOut o;
    uint qx = (pos.x >= 16.0) ? 1u : 0u;
    uint qy = (pos.y >= 16.0) ? 1u : 0u;
    uint q = qy * 2u + qx;

    if (q == 0u) {
        o.rt0 = float4(1.0, 0.0, 0.0, 1.0);
        o.rt1 = float4(1.5, -2.0, 4.25, 0.5);
        o.rt2 = 0x11223344u;
        o.rt3 = float2(2.25, -3.5);
        o.rt4 = float4(1.0, 0.0, 341.0 / 1023.0, 0.0);
        o.rt5 = float3(1.5, 2.0, 4.0);
        o.rt6 = float2(0.0, 1.0);
        o.rt7 = 1.25;
    } else if (q == 1u) {
        o.rt0 = float4(0.0, 1.0, 0.0, 1.0);
        o.rt1 = float4(-0.25, 8.0, -16.5, 1.0);
        o.rt2 = 0x55667788u;
        o.rt3 = float2(-6.0, 1.75);
        o.rt4 = float4(0.0, 1.0, 682.0 / 1023.0, 1.0 / 3.0);
        o.rt5 = float3(0.5, 8.0, 0.25);
        o.rt6 = float2(1.0, 0.0);
        o.rt7 = -3.75;
    } else if (q == 2u) {
        o.rt0 = float4(0.0, 0.0, 1.0, 1.0);
        o.rt1 = float4(32.0, 0.125, -0.5, 2.5);
        o.rt2 = 0x99AABBCCu;
        o.rt3 = float2(0.5, 10.0);
        o.rt4 = float4(341.0 / 1023.0, 682.0 / 1023.0, 1.0, 2.0 / 3.0);
        o.rt5 = float3(16.0, 0.75, 1.5);
        o.rt6 = float2(51.0 / 255.0, 204.0 / 255.0);
        o.rt7 = 42.5;
    } else {
        o.rt0 = float4(1.0, 1.0, 0.0, 1.0);
        o.rt1 = float4(-4.0, 12.5, 0.75, -1.5);
        o.rt2 = 0xDDEEFF01u;
        o.rt3 = float2(-0.125, -8.5);
        o.rt4 = float4(682.0 / 1023.0, 341.0 / 1023.0, 0.0, 1.0);
        o.rt5 = float3(3.0, 0.125, 6.0);
        o.rt6 = float2(102.0 / 255.0, 153.0 / 255.0);
        o.rt7 = -0.0625;
    }
    return o;
}
"#;

#[test]
fn entry730_simultaneous_8mrt_mixed_formats() {
    let _guard = gpu_test_lock();
    let label = "8mrt_mixed";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 32;
    const H: u32 = 32;

    let rtv_formats: [u32; 8] = [
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_R16G16B16A16_FLOAT,
        DXGI_FORMAT_R32_UINT,
        DXGI_FORMAT_R16G16_FLOAT,
        DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R11G11B10_FLOAT,
        DXGI_FORMAT_R8G8_UNORM,
        DXGI_FORMAT_R32_FLOAT,
    ];
    let bpp: [u32; 8] = [4, 8, 4, 4, 4, 4, 2, 4];

    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "entry730_mrt8_vs",
        FULLSCREEN_TRI_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "entry730_mrt8_ps",
        MRT8_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let mut bindings = vs_bindings;
    bindings.extend(ps_bindings);

    let pso = base_gfx_pso_mrt(7301, vs_spv, ps_spv, bindings, rtv_formats, 8);

    let mut resources = Vec::with_capacity(16);
    let mut resource_ids = Vec::with_capacity(16);
    let mut rt_ids = [0u64; 8];
    let mut rb_ids = [0u64; 8];
    let mut pitches = [0u32; 8];

    for i in 0..8 {
        let rt_id = 100 + i as u64;
        let rb_id = 200 + i as u64;
        let pitch = aligned_pitch(W * bpp[i]);
        rt_ids[i] = rt_id;
        rb_ids[i] = rb_id;
        pitches[i] = pitch;
        resources.push(make_tex2d_spec(rt_id, W, H, 1, rtv_formats[i], true));
        resources.push(make_buffer_spec(rb_id, u64::from(pitch * H), false, true));
        resource_ids.push(rt_id);
        resource_ids.push(rb_id);
    }

    let mut cmds = Vec::new();
    for &rt_id in &rt_ids {
        cmds.push(barrier_cmd(rt_id, 0, D3D12_RESOURCE_STATE_RENDER_TARGET));
    }
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: rt_ids
            .iter()
            .map(|&id| D3d12ExecRenderTarget::mip(id, 0))
            .collect(),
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
        pso_id: 7301,
        bindings: Vec::new(),
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    for i in 0..8 {
        cmds.push(barrier_cmd(
            rt_ids[i],
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ));
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_ids[i],
            dst_offset: 0,
            row_pitch: pitches[i],
            width: W,
            height: H,
            src_tex_id: rt_ids[i],
            src_mip: 0,
            src_array_slice: 0,
        });
    }

    let readback_specs: Vec<(u64, usize)> = (0..8)
        .map(|i| (rb_ids[i], (pitches[i] * H) as usize))
        .collect();
    let result = exec
        .execute_batch(&resources, &[], &readback_specs, &[pso], &[], &cmds, None)
        .expect("execute 8-MRT batch");

    let exp_rt0: [[u8; 4]; 4] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
    ];
    let exp_rt1: [[f32; 4]; 4] = [
        [1.5, -2.0, 4.25, 0.5],
        [-0.25, 8.0, -16.5, 1.0],
        [32.0, 0.125, -0.5, 2.5],
        [-4.0, 12.5, 0.75, -1.5],
    ];
    let exp_rt2: [u32; 4] = [0x1122_3344, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF01];
    let exp_rt3: [[f32; 2]; 4] = [[2.25, -3.5], [-6.0, 1.75], [0.5, 10.0], [-0.125, -8.5]];
    let exp_rt4: [[u32; 4]; 4] = [
        [1023, 0, 341, 0],
        [0, 1023, 682, 1],
        [341, 682, 1023, 2],
        [682, 341, 0, 3],
    ];
    let exp_rt5: [[f32; 3]; 4] = [
        [1.5, 2.0, 4.0],
        [0.5, 8.0, 0.25],
        [16.0, 0.75, 1.5],
        [3.0, 0.125, 6.0],
    ];
    let exp_rt6: [[u8; 2]; 4] = [[0, 255], [255, 0], [51, 204], [102, 153]];
    let exp_rt7: [f32; 4] = [1.25, -3.75, 42.5, -0.0625];

    let buf0 = find_rb(&result.readback_buffers, rb_ids[0]);
    let buf1 = find_rb(&result.readback_buffers, rb_ids[1]);
    let buf2 = find_rb(&result.readback_buffers, rb_ids[2]);
    let buf3 = find_rb(&result.readback_buffers, rb_ids[3]);
    let buf4 = find_rb(&result.readback_buffers, rb_ids[4]);
    let buf5 = find_rb(&result.readback_buffers, rb_ids[5]);
    let buf6 = find_rb(&result.readback_buffers, rb_ids[6]);
    let buf7 = find_rb(&result.readback_buffers, rb_ids[7]);

    for y in 0..H {
        for x in 0..W {
            let q = (usize::from(y >= 16) << 1) | usize::from(x >= 16);

            // RT0: R8G8B8A8_UNORM
            let got0 = read_rgba8(buf0, pitches[0] as usize, x, y);
            assert_eq!(got0, exp_rt0[q], "RT0 mismatch at ({x},{y}) q={q}");

            // RT1: R16G16B16A16_FLOAT
            let off1 = y as usize * pitches[1] as usize + x as usize * 8;
            let got1 = [
                f16_to_f32(u16::from_le_bytes([buf1[off1], buf1[off1 + 1]])),
                f16_to_f32(u16::from_le_bytes([buf1[off1 + 2], buf1[off1 + 3]])),
                f16_to_f32(u16::from_le_bytes([buf1[off1 + 4], buf1[off1 + 5]])),
                f16_to_f32(u16::from_le_bytes([buf1[off1 + 6], buf1[off1 + 7]])),
            ];
            assert_eq!(got1, exp_rt1[q], "RT1 mismatch at ({x},{y}) q={q}");

            // RT2: R32_UINT
            let off2 = y as usize * pitches[2] as usize + x as usize * 4;
            let got2 =
                u32::from_le_bytes([buf2[off2], buf2[off2 + 1], buf2[off2 + 2], buf2[off2 + 3]]);
            assert_eq!(got2, exp_rt2[q], "RT2 mismatch at ({x},{y}) q={q}");

            // RT3: R16G16_FLOAT
            let off3 = y as usize * pitches[3] as usize + x as usize * 4;
            let got3 = [
                f16_to_f32(u16::from_le_bytes([buf3[off3], buf3[off3 + 1]])),
                f16_to_f32(u16::from_le_bytes([buf3[off3 + 2], buf3[off3 + 3]])),
            ];
            assert_eq!(got3, exp_rt3[q], "RT3 mismatch at ({x},{y}) q={q}");

            // RT4: R10G10B10A2_UNORM
            let off4 = y as usize * pitches[4] as usize + x as usize * 4;
            let word4 =
                u32::from_le_bytes([buf4[off4], buf4[off4 + 1], buf4[off4 + 2], buf4[off4 + 3]]);
            let got4 = unpack_r10g10b10a2_unorm(word4);
            assert_eq!(got4, exp_rt4[q], "RT4 mismatch at ({x},{y}) q={q}");

            // RT5: R11G11B10_FLOAT
            let off5 = y as usize * pitches[5] as usize + x as usize * 4;
            let word5 =
                u32::from_le_bytes([buf5[off5], buf5[off5 + 1], buf5[off5 + 2], buf5[off5 + 3]]);
            let got5 = unpack_r11g11b10_float(word5);
            assert_eq!(got5, exp_rt5[q], "RT5 mismatch at ({x},{y}) q={q}");

            // RT6: R8G8_UNORM
            let off6 = y as usize * pitches[6] as usize + x as usize * 2;
            let got6 = [buf6[off6], buf6[off6 + 1]];
            assert_eq!(got6, exp_rt6[q], "RT6 mismatch at ({x},{y}) q={q}");

            // RT7: R32_FLOAT
            let off7 = y as usize * pitches[7] as usize + x as usize * 4;
            let got7 =
                f32::from_le_bytes([buf7[off7], buf7[off7 + 1], buf7[off7 + 2], buf7[off7 + 3]]);
            assert_eq!(got7, exp_rt7[q], "RT7 mismatch at ({x},{y}) q={q}");
        }
    }

    eprintln!(
        "[entry730 pass] {label}: adapter={} verified 8/8 MRTs (8192/8192 exact pixels across mixed formats)",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &resource_ids, label);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: SampleGrad (4 Mips) + Border Color Samplers + Anisotropic (16x)
// ============================================================================

const SAMPLEGRAD_BORDER_PS_HLSL: &str = r#"
Texture2D<float4> g_tex : register(t0);
SamplerState g_aniso : register(s0);
SamplerState g_border_trans_black : register(s1);
SamplerState g_border_opaque_black : register(s2);
SamplerState g_border_opaque_white : register(s3);

float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target0 {
    uint col = (uint)(pos.x / 8.0);
    float2 center = float2(0.5, 0.5);
    float2 oob_neg = float2(-0.5, 0.5);
    float2 oob_pos = float2(1.5, 0.5);
    float2 d0x = float2(1.0 / 16.0, 0.0);
    float2 d0y = float2(0.0, 1.0 / 16.0);

    if (col == 0u) {
        return g_tex.SampleGrad(g_aniso, center, d0x, d0y);
    } else if (col == 1u) {
        return g_tex.SampleGrad(g_aniso, center, float2(2.0 / 16.0, 0.0), float2(0.0, 2.0 / 16.0));
    } else if (col == 2u) {
        return g_tex.SampleGrad(g_aniso, center, float2(4.0 / 16.0, 0.0), float2(0.0, 4.0 / 16.0));
    } else if (col == 3u) {
        return g_tex.SampleGrad(g_aniso, center, float2(8.0 / 16.0, 0.0), float2(0.0, 8.0 / 16.0));
    } else if (col == 4u) {
        return g_tex.SampleGrad(g_border_trans_black, oob_neg, d0x, d0y);
    } else if (col == 5u) {
        return g_tex.SampleGrad(g_border_trans_black, oob_pos, d0x, d0y);
    } else if (col == 6u) {
        return g_tex.SampleGrad(g_border_opaque_black, oob_neg, d0x, d0y);
    } else if (col == 7u) {
        return g_tex.SampleGrad(g_border_opaque_black, oob_pos, d0x, d0y);
    } else if (col == 8u) {
        return g_tex.SampleGrad(g_border_opaque_white, oob_neg, d0x, d0y);
    } else {
        return g_tex.SampleGrad(g_border_opaque_white, oob_pos, d0x, d0y);
    }
}
"#;

fn make_solid_mip_upload(width: u32, height: u32, rgba: [u8; 4]) -> (u32, Vec<u8>) {
    let pitch = aligned_pitch(width * 4);
    let mut data = vec![0u8; (pitch * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let off = (y * pitch + x * 4) as usize;
            data[off..off + 4].copy_from_slice(&rgba);
        }
    }
    (pitch, data)
}

#[test]
fn entry730_samplegrad_border_colors_and_aniso() {
    let _guard = gpu_test_lock();
    let label = "samplegrad_border_aniso";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const OUT_W: u32 = 80;
    const OUT_H: u32 = 16;
    const OUT_PITCH: u32 = aligned_pitch(OUT_W * 4);

    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "entry730_sg_vs",
        FULLSCREEN_TRI_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "entry730_sg_ps",
        SAMPLEGRAD_BORDER_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let tex_slot = find_binding(&ps_bindings, 1, 0);
    let aniso_slot = find_binding(&ps_bindings, 3, 0);
    let border_tb_slot = find_binding(&ps_bindings, 3, 1);
    let border_ob_slot = find_binding(&ps_bindings, 3, 2);
    let border_ow_slot = find_binding(&ps_bindings, 3, 3);

    let mut bindings = vs_bindings;
    bindings.extend(ps_bindings);

    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let pso = base_gfx_pso_mrt(7302, vs_spv, ps_spv, bindings, rtv_formats, 1);

    let mip_colors: [[u8; 4]; 4] = [
        [255, 0, 0, 255],   // Mip 0 (16x16): Red
        [0, 255, 0, 255],   // Mip 1 (8x8):   Green
        [0, 0, 255, 255],   // Mip 2 (4x4):   Blue
        [255, 255, 0, 255], // Mip 3 (2x2):   Yellow
    ];
    let mip_dims: [u32; 4] = [16, 8, 4, 2];

    const TEX_ID: u64 = 300;
    const RT_ID: u64 = 301;
    const RB_ID: u64 = 302;
    let up_ids: [u64; 4] = [310, 311, 312, 313];

    let mut mip_uploads = Vec::with_capacity(4);
    let mut mip_pitches = [0u32; 4];
    for i in 0..4 {
        let (p, bytes) = make_solid_mip_upload(mip_dims[i], mip_dims[i], mip_colors[i]);
        mip_pitches[i] = p;
        mip_uploads.push(bytes);
    }

    let mut resources = vec![
        make_tex2d_spec(TEX_ID, 16, 16, 4, DXGI_FORMAT_R8G8B8A8_UNORM, false),
        make_tex2d_spec(RT_ID, OUT_W, OUT_H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        make_buffer_spec(RB_ID, u64::from(OUT_PITCH * OUT_H), false, true),
    ];
    let mut resource_ids = vec![TEX_ID, RT_ID, RB_ID];
    for i in 0..4 {
        resources.push(make_buffer_spec(
            up_ids[i],
            mip_uploads[i].len() as u64,
            true,
            false,
        ));
        resource_ids.push(up_ids[i]);
    }

    let upload_refs: Vec<(u64, &[u8])> = (0..4)
        .map(|i| (up_ids[i], mip_uploads[i].as_slice()))
        .collect();

    let border_sampler = |spirv_binding: u32, border_color: u32| D3d12ExecBoundSlot {
        spirv_binding,
        kind: 3,
        stages: SHADER_STAGE_FRAGMENT_BIT,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
            address_u: D3D12_TEXTURE_ADDRESS_MODE_BORDER,
            address_v: D3D12_TEXTURE_ADDRESS_MODE_BORDER,
            address_w: D3D12_TEXTURE_ADDRESS_MODE_BORDER,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 0,
            border_color,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 3.0,
        },
    };

    let draw_bindings = vec![
        D3d12ExecBoundSlot {
            spirv_binding: tex_slot,
            kind: 1,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::TextureSrv {
                resource_id: TEX_ID,
                most_detailed_mip: 0,
                mip_levels: 4,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                first_array_slice: 0,
                array_size: 1,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: aniso_slot,
            kind: 3,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::Sampler {
                filter: D3D12_FILTER_ANISOTROPIC,
                address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                mip_lod_bias: 0.0,
                max_anisotropy: 16,
                comparison_func: 0,
                border_color: VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
                custom_border_rgba: None,
                min_lod: 0.0,
                max_lod: 3.0,
            },
        },
        border_sampler(border_tb_slot, VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK),
        border_sampler(border_ob_slot, VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK),
        border_sampler(border_ow_slot, VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE),
    ];

    let mut cmds = vec![
        barrier_cmd(TEX_ID, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        barrier_cmd(RT_ID, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
    ];
    for i in 0..4 {
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_ID,
            dst_mip: i as u32,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: up_ids[i],
            src_offset: 0,
            row_pitch: mip_pitches[i],
            width: mip_dims[i],
            height: mip_dims[i],
            depth: 1,
        });
    }
    cmds.push(barrier_cmd(
        TEX_ID,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    ));
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0,
        0.0,
        OUT_W as f32,
        OUT_H as f32,
        0.0,
        1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0,
        0,
        OUT_W as i32,
        OUT_H as i32,
    ]]));
    cmds.push(D3d12ExecCommand::SetTopology(
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
    ));
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: 7302,
        bindings: draw_bindings,
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    cmds.push(barrier_cmd(
        RT_ID,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RB_ID,
        dst_offset: 0,
        row_pitch: OUT_PITCH,
        width: OUT_W,
        height: OUT_H,
        src_tex_id: RT_ID,
        src_mip: 0,
        src_array_slice: 0,
    });

    let result = exec
        .execute_batch(
            &resources,
            &upload_refs,
            &[(RB_ID, (OUT_PITCH * OUT_H) as usize)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute SampleGrad + border color batch");

    let expected_cols: [[u8; 4]; 10] = [
        [255, 0, 0, 255],     // col 0: SampleGrad mip 0 (Red)
        [0, 255, 0, 255],     // col 1: SampleGrad mip 1 (Green)
        [0, 0, 255, 255],     // col 2: SampleGrad mip 2 (Blue)
        [255, 255, 0, 255],   // col 3: SampleGrad mip 3 (Yellow)
        [0, 0, 0, 0],         // col 4: (-0.5, 0.5) TRANSPARENT_BLACK
        [0, 0, 0, 0],         // col 5: ( 1.5, 0.5) TRANSPARENT_BLACK
        [0, 0, 0, 255],       // col 6: (-0.5, 0.5) OPAQUE_BLACK
        [0, 0, 0, 255],       // col 7: ( 1.5, 0.5) OPAQUE_BLACK
        [255, 255, 255, 255], // col 8: (-0.5, 0.5) OPAQUE_WHITE
        [255, 255, 255, 255], // col 9: ( 1.5, 0.5) OPAQUE_WHITE
    ];

    let rb = find_rb(&result.readback_buffers, RB_ID);
    for y in 0..OUT_H {
        for x in 0..OUT_W {
            let col = (x / 8) as usize;
            let got = read_rgba8(rb, OUT_PITCH as usize, x, y);
            assert_eq!(
                got, expected_cols[col],
                "SampleGrad/border mismatch at ({x},{y}) col={col}"
            );
        }
    }

    eprintln!(
        "[entry730 pass] {label}: adapter={} verified 4/4 SampleGrad mips (aniso={} max={}) + 3/3 border modes (1280/1280 exact pixels)",
        caps.device_name, caps.sampler_anisotropy, caps.max_anisotropy
    );

    cleanup_and_check_leaks(&mut exec, &resource_ids, label);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Per-Mip Subresource Barriers + Split Barriers Mip-Chain Downsample
// ============================================================================

const DOWNSAMPLE_PS_HLSL: &str = r#"
Texture2D<float4> g_src_mip : register(t0);
SamplerState g_linear : register(s0);

float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target0 {
    return g_src_mip.SampleLevel(g_linear, uv, 0.0);
}
"#;

#[test]
fn entry730_per_mip_subresource_and_split_barriers_downsample() {
    let _guard = gpu_test_lock();
    let label = "per_mip_split_barriers";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const BASE_W: u32 = 32;
    const BASE_H: u32 = 32;
    let mip_dims: [u32; 4] = [32, 16, 8, 4];

    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "entry730_ds_vs",
        FULLSCREEN_TRI_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "entry730_ds_ps",
        DOWNSAMPLE_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let tex_slot = find_binding(&ps_bindings, 1, 0);
    let lin_slot = find_binding(&ps_bindings, 3, 0);
    let mut bindings = vs_bindings;
    bindings.extend(ps_bindings);

    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let pso = base_gfx_pso_mrt(7303, vs_spv, ps_spv, bindings, rtv_formats, 1);

    const TEX_ID: u64 = 400;
    const UP0_ID: u64 = 401;
    let rb_ids: [u64; 4] = [410, 411, 412, 413];
    let mip_pitches: [u32; 4] = mip_dims.map(|d| aligned_pitch(d * 4));

    // Multi-frequency pattern on mip 0 whose 2x2 box-filter averages are exact integers at every mip:
    // - Mip 0 (32x32): R alternates every 1px (40/120), G every 2px (20/180), B every 4px (60/220)
    // - Mip 1 (16x16): R = 80, G alternates every 1px (20/180), B every 2px (60/220)
    // - Mip 2 (8x8):   R = 80, G = 100, B alternates every 1px (60/220)
    // - Mip 3 (4x4):   R = 80, G = 100, B = 140
    let mut mip0_upload = vec![0u8; (mip_pitches[0] * BASE_H) as usize];
    for y in 0..BASE_H {
        for x in 0..BASE_W {
            let r = if (x & 1) == 0 { 40 } else { 120 };
            let g = if (y & 2) == 0 { 20 } else { 180 };
            let b = if (x & 4) == 0 { 60 } else { 220 };
            let off = (y * mip_pitches[0] + x * 4) as usize;
            mip0_upload[off..off + 4].copy_from_slice(&[r, g, b, 255]);
        }
    }

    let mut resources = vec![
        make_tex2d_spec(TEX_ID, BASE_W, BASE_H, 4, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        make_buffer_spec(UP0_ID, mip0_upload.len() as u64, true, false),
    ];
    let mut resource_ids = vec![TEX_ID, UP0_ID];
    for i in 0..4 {
        resources.push(make_buffer_spec(
            rb_ids[i],
            u64::from(mip_pitches[i] * mip_dims[i]),
            false,
            true,
        ));
        resource_ids.push(rb_ids[i]);
    }

    let linear_sampler = D3d12ExecBoundSlot {
        spirv_binding: lin_slot,
        kind: 3,
        stages: SHADER_STAGE_FRAGMENT_BIT,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter: D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT,
            address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 0,
            border_color: VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 0.0,
        },
    };

    let srv_for_mip = |mip: u32| D3d12ExecBoundSlot {
        spirv_binding: tex_slot,
        kind: 1,
        stages: SHADER_STAGE_FRAGMENT_BIT,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id: TEX_ID,
            most_detailed_mip: mip,
            mip_levels: 1,
            dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size: 1,
        },
    };

    let mut cmds = Vec::with_capacity(24);

    // 1. Transition ONLY mip 0 -> COPY_DEST and upload mip 0.
    cmds.push(D3d12ExecCommand::EnhancedBarriers(vec![
        enhanced_mip_barrier(
            TEX_ID,
            0,
            D3d12BarrierSync::NONE,
            D3d12BarrierSync::COPY,
            D3d12BarrierAccess::NO_ACCESS,
            D3d12BarrierAccess::COPY_DEST,
            D3d12BarrierLayout::UNDEFINED,
            D3d12BarrierLayout::COPY_DEST,
        ),
    ]));
    cmds.push(D3d12ExecCommand::CopyBufferToTexture {
        dst_tex_id: TEX_ID,
        dst_mip: 0,
        dst_array_slice: 0,
        dst_x: 0,
        dst_y: 0,
        dst_z: 0,
        src_buf_id: UP0_ID,
        src_offset: 0,
        row_pitch: mip_pitches[0],
        width: BASE_W,
        height: BASE_H,
        depth: 1,
    });

    // 2. Begin split barrier on mip 0 (COPY_DEST -> SHADER_RESOURCE) and mip 2 (UNDEFINED -> RENDER_TARGET),
    //    and transition mip 1 (UNDEFINED -> RENDER_TARGET).
    cmds.push(D3d12ExecCommand::EnhancedBarriers(vec![
        enhanced_mip_barrier(
            TEX_ID,
            0,
            D3d12BarrierSync::COPY,
            D3d12BarrierSync::SPLIT,
            D3d12BarrierAccess::COPY_DEST,
            D3d12BarrierAccess::SHADER_RESOURCE,
            D3d12BarrierLayout::COPY_DEST,
            D3d12BarrierLayout::SHADER_RESOURCE,
        ),
        enhanced_mip_barrier(
            TEX_ID,
            1,
            D3d12BarrierSync::NONE,
            D3d12BarrierSync::RENDER_TARGET,
            D3d12BarrierAccess::NO_ACCESS,
            D3d12BarrierAccess::RENDER_TARGET,
            D3d12BarrierLayout::UNDEFINED,
            D3d12BarrierLayout::RENDER_TARGET,
        ),
        enhanced_mip_barrier(
            TEX_ID,
            2,
            D3d12BarrierSync::NONE,
            D3d12BarrierSync::SPLIT,
            D3d12BarrierAccess::NO_ACCESS,
            D3d12BarrierAccess::RENDER_TARGET,
            D3d12BarrierLayout::UNDEFINED,
            D3d12BarrierLayout::RENDER_TARGET,
        ),
    ]));
    // End split barrier on mip 0 right before Pass 1 samples mip 0.
    cmds.push(D3d12ExecCommand::EnhancedBarriers(vec![
        enhanced_mip_barrier(
            TEX_ID,
            0,
            D3d12BarrierSync::SPLIT,
            D3d12BarrierSync::PIXEL_SHADING,
            D3d12BarrierAccess::COPY_DEST,
            D3d12BarrierAccess::SHADER_RESOURCE,
            D3d12BarrierLayout::COPY_DEST,
            D3d12BarrierLayout::SHADER_RESOURCE,
        ),
    ]));

    // Pass 1: Sample mip 0 (SHADER_RESOURCE) -> Render mip 1 (RENDER_TARGET, 16x16).
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(TEX_ID, 1)],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0,
        0.0,
        mip_dims[1] as f32,
        mip_dims[1] as f32,
        0.0,
        1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0,
        0,
        mip_dims[1] as i32,
        mip_dims[1] as i32,
    ]]));
    cmds.push(D3d12ExecCommand::SetTopology(
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
    ));
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: 7303,
        bindings: vec![srv_for_mip(0), linear_sampler.clone()],
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });

    // 3. Begin split barrier on mip 1 (RENDER_TARGET -> SHADER_RESOURCE) & mip 3 (UNDEFINED -> RENDER_TARGET),
    //    and end split barrier on mip 2 (RENDER_TARGET) started before Pass 1!
    cmds.push(D3d12ExecCommand::EnhancedBarriers(vec![
        enhanced_mip_barrier(
            TEX_ID,
            1,
            D3d12BarrierSync::RENDER_TARGET,
            D3d12BarrierSync::SPLIT,
            D3d12BarrierAccess::RENDER_TARGET,
            D3d12BarrierAccess::SHADER_RESOURCE,
            D3d12BarrierLayout::RENDER_TARGET,
            D3d12BarrierLayout::SHADER_RESOURCE,
        ),
        enhanced_mip_barrier(
            TEX_ID,
            2,
            D3d12BarrierSync::SPLIT,
            D3d12BarrierSync::RENDER_TARGET,
            D3d12BarrierAccess::NO_ACCESS,
            D3d12BarrierAccess::RENDER_TARGET,
            D3d12BarrierLayout::UNDEFINED,
            D3d12BarrierLayout::RENDER_TARGET,
        ),
        enhanced_mip_barrier(
            TEX_ID,
            3,
            D3d12BarrierSync::NONE,
            D3d12BarrierSync::SPLIT,
            D3d12BarrierAccess::NO_ACCESS,
            D3d12BarrierAccess::RENDER_TARGET,
            D3d12BarrierLayout::UNDEFINED,
            D3d12BarrierLayout::RENDER_TARGET,
        ),
    ]));
    cmds.push(D3d12ExecCommand::EnhancedBarriers(vec![
        enhanced_mip_barrier(
            TEX_ID,
            1,
            D3d12BarrierSync::SPLIT,
            D3d12BarrierSync::PIXEL_SHADING,
            D3d12BarrierAccess::RENDER_TARGET,
            D3d12BarrierAccess::SHADER_RESOURCE,
            D3d12BarrierLayout::RENDER_TARGET,
            D3d12BarrierLayout::SHADER_RESOURCE,
        ),
    ]));

    // Pass 2: Sample mip 1 (SHADER_RESOURCE) -> Render mip 2 (RENDER_TARGET, 8x8).
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(TEX_ID, 2)],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0,
        0.0,
        mip_dims[2] as f32,
        mip_dims[2] as f32,
        0.0,
        1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0,
        0,
        mip_dims[2] as i32,
        mip_dims[2] as i32,
    ]]));
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: 7303,
        bindings: vec![srv_for_mip(1), linear_sampler.clone()],
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });

    // 4. Transition mip 2 (RENDER_TARGET -> SHADER_RESOURCE) and end split barrier on mip 3 (RENDER_TARGET).
    cmds.push(D3d12ExecCommand::EnhancedBarriers(vec![
        enhanced_mip_barrier(
            TEX_ID,
            2,
            D3d12BarrierSync::RENDER_TARGET,
            D3d12BarrierSync::PIXEL_SHADING,
            D3d12BarrierAccess::RENDER_TARGET,
            D3d12BarrierAccess::SHADER_RESOURCE,
            D3d12BarrierLayout::RENDER_TARGET,
            D3d12BarrierLayout::SHADER_RESOURCE,
        ),
        enhanced_mip_barrier(
            TEX_ID,
            3,
            D3d12BarrierSync::SPLIT,
            D3d12BarrierSync::RENDER_TARGET,
            D3d12BarrierAccess::NO_ACCESS,
            D3d12BarrierAccess::RENDER_TARGET,
            D3d12BarrierLayout::UNDEFINED,
            D3d12BarrierLayout::RENDER_TARGET,
        ),
    ]));

    // Pass 3: Sample mip 2 (SHADER_RESOURCE) -> Render mip 3 (RENDER_TARGET, 4x4).
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(TEX_ID, 3)],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0,
        0.0,
        mip_dims[3] as f32,
        mip_dims[3] as f32,
        0.0,
        1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0,
        0,
        mip_dims[3] as i32,
        mip_dims[3] as i32,
    ]]));
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: 7303,
        bindings: vec![srv_for_mip(2), linear_sampler],
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });

    // 5. Transition all 4 mips independently to COPY_SOURCE and read back every mip.
    cmds.push(D3d12ExecCommand::EnhancedBarriers(vec![
        enhanced_mip_barrier(
            TEX_ID,
            0,
            D3d12BarrierSync::PIXEL_SHADING,
            D3d12BarrierSync::COPY,
            D3d12BarrierAccess::SHADER_RESOURCE,
            D3d12BarrierAccess::COPY_SOURCE,
            D3d12BarrierLayout::SHADER_RESOURCE,
            D3d12BarrierLayout::COPY_SOURCE,
        ),
        enhanced_mip_barrier(
            TEX_ID,
            1,
            D3d12BarrierSync::PIXEL_SHADING,
            D3d12BarrierSync::COPY,
            D3d12BarrierAccess::SHADER_RESOURCE,
            D3d12BarrierAccess::COPY_SOURCE,
            D3d12BarrierLayout::SHADER_RESOURCE,
            D3d12BarrierLayout::COPY_SOURCE,
        ),
        enhanced_mip_barrier(
            TEX_ID,
            2,
            D3d12BarrierSync::PIXEL_SHADING,
            D3d12BarrierSync::COPY,
            D3d12BarrierAccess::SHADER_RESOURCE,
            D3d12BarrierAccess::COPY_SOURCE,
            D3d12BarrierLayout::SHADER_RESOURCE,
            D3d12BarrierLayout::COPY_SOURCE,
        ),
        enhanced_mip_barrier(
            TEX_ID,
            3,
            D3d12BarrierSync::RENDER_TARGET,
            D3d12BarrierSync::COPY,
            D3d12BarrierAccess::RENDER_TARGET,
            D3d12BarrierAccess::COPY_SOURCE,
            D3d12BarrierLayout::RENDER_TARGET,
            D3d12BarrierLayout::COPY_SOURCE,
        ),
    ]));

    for i in 0..4 {
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_ids[i],
            dst_offset: 0,
            row_pitch: mip_pitches[i],
            width: mip_dims[i],
            height: mip_dims[i],
            src_tex_id: TEX_ID,
            src_mip: i as u32,
            src_array_slice: 0,
        });
    }

    let readback_specs: Vec<(u64, usize)> = (0..4)
        .map(|i| (rb_ids[i], (mip_pitches[i] * mip_dims[i]) as usize))
        .collect();
    let result = exec
        .execute_batch(
            &resources,
            &[(UP0_ID, mip0_upload.as_slice())],
            &readback_specs,
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute per-mip subresource + split barrier downsample batch");

    // Verify mip 0 (32x32)
    let rb0 = find_rb(&result.readback_buffers, rb_ids[0]);
    for y in 0..mip_dims[0] {
        for x in 0..mip_dims[0] {
            let exp = [
                if (x & 1) == 0 { 40 } else { 120 },
                if (y & 2) == 0 { 20 } else { 180 },
                if (x & 4) == 0 { 60 } else { 220 },
                255,
            ];
            let got = read_rgba8(rb0, mip_pitches[0] as usize, x, y);
            assert_eq!(got, exp, "mip 0 mismatch at ({x},{y})");
        }
    }

    // Verify mip 1 (16x16)
    let rb1 = find_rb(&result.readback_buffers, rb_ids[1]);
    for y in 0..mip_dims[1] {
        for x in 0..mip_dims[1] {
            let exp = [
                80,
                if (y & 1) == 0 { 20 } else { 180 },
                if (x & 2) == 0 { 60 } else { 220 },
                255,
            ];
            let got = read_rgba8(rb1, mip_pitches[1] as usize, x, y);
            assert_eq!(got, exp, "mip 1 mismatch at ({x},{y})");
        }
    }

    // Verify mip 2 (8x8)
    let rb2 = find_rb(&result.readback_buffers, rb_ids[2]);
    for y in 0..mip_dims[2] {
        for x in 0..mip_dims[2] {
            let exp = [80, 100, if (x & 1) == 0 { 60 } else { 220 }, 255];
            let got = read_rgba8(rb2, mip_pitches[2] as usize, x, y);
            assert_eq!(got, exp, "mip 2 mismatch at ({x},{y})");
        }
    }

    // Verify mip 3 (4x4)
    let rb3 = find_rb(&result.readback_buffers, rb_ids[3]);
    for y in 0..mip_dims[3] {
        for x in 0..mip_dims[3] {
            let exp = [80, 100, 140, 255];
            let got = read_rgba8(rb3, mip_pitches[3] as usize, x, y);
            assert_eq!(got, exp, "mip 3 mismatch at ({x},{y})");
        }
    }

    eprintln!(
        "[entry730 pass] {label}: adapter={} verified 4/4 mips (1360/1360 exact pixels, vk_barriers={})",
        caps.device_name, result.vk_barriers
    );

    cleanup_and_check_leaks(&mut exec, &resource_ids, label);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
