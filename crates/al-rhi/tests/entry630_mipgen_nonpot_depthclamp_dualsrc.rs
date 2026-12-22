//! Entry #630: Live dual-adapter GPU hardware verification (RTX 4060 Ti + WSL Lavapipe):
//! 1. Compute `RWTexture2D` 4-level mip-chain downsample (`32x32 -> 16x16 -> 8x8 -> 4x4`) with
//!    explicit per-subresource enhanced barriers: uploads a 4-quadrant checkerboard image into mip
//!    `0`, runs 3 compute box-filter passes reading mip `i` (`SRV`) and writing mip `i + 1` (`UAV`),
//!    transitions all 4 mips individually to `SHADER_RESOURCE`, samples every mip level via
//!    `SampleLevel` in one graphics pass onto a `64x64` target, and verifies exact averaged RGB
//!    colors at every mip level.
//! 2. Non-power-of-two odd-width (`37x23`) row-pitch upload and readback (`RGBA8_UNORM` and
//!    `R16G16B16A16_FLOAT`): uploads unique per-pixel `(x, y)` patterns using `256`-byte-aligned
//!    `RowPitch` with sentinel padding bytes, executes GPU copy (plus a textured render pass for
//!    `RGBA8_UNORM`), reads back with strided `RowPitch`, and verifies every one of all
//!    `37 * 23 = 851` pixels matches with zero row skew.
//! 3. `DepthClipEnable = false` (hardware depth clamping on `z > 1.0`) and dual-source blending
//!    (`SRC1_COLOR` / `INV_SRC1_COLOR` from `SV_Target0` + `SV_Target1`): verifies a triangle at
//!    `z = 1.5` is clipped when `depth_clamp_enable = false` and rendered when
//!    `depth_clamp_enable = true` (passing `LESS_EQUAL` against a depth buffer cleared to `1.0`),
//!    and verifies dual-source per-channel blend math (`dst_out = src0 * 1 + dst * (1 - src1)`
//!    and `dst_out = src0 * src1 + dst * (1 - src1)`) produces exact RGB outputs with `0`
//!    teardown leaks.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecEnhancedBarrier,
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
    HlslCompileOptions,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_SRC1_COLOR: u32 = 16;
const D3D12_BLEND_INV_SRC1_COLOR: u32 = 17;
const D3D12_BLEND_SRC1_ALPHA: u32 = 18;
const D3D12_BLEND_INV_SRC1_ALPHA: u32 = 19;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_LESS_EQUAL: u32 = 4;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let base = if cfg!(windows) && std::path::Path::new(r"D:\AnotherLayer-cache\tmp").exists() {
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry630")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry630_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct AdapterCaps {
    device_name: String,
    depth_clamp: bool,
    depth_clip_enable: bool,
    dual_src_blend: bool,
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry630 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        depth_clamp: vk_dev.supports_depth_clamp(),
        depth_clip_enable: vk_dev.supports_depth_clip_enable(),
        dual_src_blend: vk_dev.supports_dual_src_blend(),
    };
    eprintln!(
        "[entry630] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} discrete={} depth_clamp={} depth_clip_enable={} dual_src={}",
        info.device_name,
        info.vendor_id,
        info.device_id,
        info.is_discrete,
        caps.depth_clamp,
        caps.depth_clip_enable,
        caps.dual_src_blend,
    );
    let cache_dir = temp_cache_dir(label);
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

fn compile_hlsl_opt(
    source_name: &str,
    src: &str,
    entry_point: &str,
    target: &str,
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
    .unwrap_or_else(|e| panic!("HLSL compile failed for {source_name} ({target}): {e:?}"));
    let mut words = compiled.spirv.words;
    if binding_offset != 0 {
        shift_spirv_bindings(&mut words, binding_offset);
    }
    validate_spirv(&words)
        .unwrap_or_else(|e| panic!("pre-opt validate_spirv failed for {source_name}: {e:?}"));
    let (opt, _stats) = optimize_spirv_with_stats(words)
        .unwrap_or_else(|e| panic!("optimize_spirv_with_stats failed for {source_name}: {e:?}"));
    validate_spirv(&opt)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv failed for {source_name}: {e:?}"));
    let bindings = convert_bindings(&compiled.bindings, binding_offset);
    (opt, bindings)
}

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, reg: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={reg} in {bindings:?}"))
        .spirv_binding
}

fn aligned_pitch(row_bytes: u32) -> u32 {
    let a = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    row_bytes.div_ceil(a) * a
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, bytes)| bytes.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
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
fn make_subres_barrier(
    resource_id: u64,
    mip: u32,
    num_mips: u32,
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
        subresources: [mip, num_mips, 0, 1, 0, 1],
        flags: 0,
    })
}

fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
    dsv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = rtv_format;
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv,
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
        num_rts: 1,
        rtv_formats,
        dsv_format,
    }
}

fn srv_binding(
    spirv_binding: u32,
    stages: u32,
    resource_id: u64,
    most_detailed_mip: u32,
    mip_levels: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 1,
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id,
            most_detailed_mip,
            mip_levels,
            dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size: 1,
        },
    }
}

fn uav_image_binding(spirv_binding: u32, resource_id: u64, mip_slice: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 10,
        stages: SHADER_STAGE_COMPUTE_BIT,
        payload: D3d12ExecResolvedBinding::StorageImage {
            resource_id,
            mip_slice,
            first_array_slice: 0,
            array_size: 1,
            view_dimension: D3D_SRV_DIMENSION_TEXTURE2D,
        },
    }
}

fn point_clamp_sampler_binding(spirv_binding: u32, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 3,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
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
    }
}

fn sample_rgba(bytes: &[u8], pitch: u32, x: u32, y: u32) -> [u8; 4] {
    let o = (y * pitch + x * 4) as usize;
    [bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]
}

fn assert_rgba_near(actual: [u8; 4], expected: [u8; 4], tol: u8, label: &str) {
    for c in 0..4 {
        let diff = actual[c].abs_diff(expected[c]);
        assert!(
            diff <= tol,
            "{label}: channel {c} mismatch actual={actual:?} expected={expected:?} (tol={tol})"
        );
    }
}

fn cleanup_and_check_leaks(exec: &mut D3d12VkExecutor, ids: &[u64], label: &str) {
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
    let _ = exec.evict_resources(ids);

    assert_eq!(
        exec.recycled_slab_stats(),
        (0, 0),
        "{label}: recycled slab leak"
    );
    assert_eq!(
        exec.tracked_allocated_bytes(),
        0,
        "{label}: tracked byte leak"
    );
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry630 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
    );
}

/// Convert an `f32` to IEEE 754 binary16 (`u16`) using round-to-nearest-even for test data.
fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let unb = exp - 127 + 15;
    if unb >= 31 {
        return sign | 0x7C00;
    }
    if unb <= 0 {
        if unb < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - unb) as u32;
        let rounded = (m + (1u32 << (shift - 1)) - 1 + ((m >> shift) & 1)) >> shift;
        return sign | (rounded as u16);
    }
    let half_mant = mant + 0x0000_0FFF + ((mant >> 13) & 1);
    if (half_mant & 0x0080_0000) != 0 {
        let new_exp = unb + 1;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((new_exp as u16) << 10);
    }
    sign | ((unb as u16) << 10) | ((half_mant >> 13) as u16)
}

#[test]
fn entry630_compute_mipchain_downsample_with_per_subresource_barriers() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("mipgen_subres") else {
        return;
    };

    const MIP_RES_ID: u64 = 1001;
    const UPLOAD_BUF_ID: u64 = 1002;
    const RT_ID: u64 = 1003;
    const READBACK_BUF_ID: u64 = 1004;
    const CS_PSO_ID: u64 = 2001;
    const GFX_PSO_ID: u64 = 2002;

    const TEX_W: u32 = 32;
    const TEX_H: u32 = 32;
    const MIP_COUNT: u32 = 4;
    const RT_W: u32 = 64;
    const RT_H: u32 = 64;

    let upload_pitch = aligned_pitch(TEX_W * 4);
    let upload_size = u64::from(upload_pitch * TEX_H);
    let rt_pitch = aligned_pitch(RT_W * 4);
    let rt_size = u64::from(rt_pitch * RT_H);

    // 4-quadrant checkerboard image at mip 0:
    //   TL: alternates [255,0,0,255] / [127,0,0,255]     -> avg [191,0,0,255]
    //   TR: alternates [0,255,0,255] / [0,127,0,255]     -> avg [0,191,0,255]
    //   BL: alternates [0,0,255,255] / [0,0,127,255]     -> avg [0,0,191,255]
    //   BR: alternates [255,255,0,255] / [127,127,0,255] -> avg [191,191,0,255]
    let mut upload_bytes = vec![0u8; upload_size as usize];
    for y in 0..TEX_H {
        for x in 0..TEX_W {
            let hi = ((x + y) & 1) == 0;
            let v: u8 = if hi { 255 } else { 127 };
            let px = match (x < 16, y < 16) {
                (true, true) => [v, 0, 0, 255],
                (false, true) => [0, v, 0, 255],
                (true, false) => [0, 0, v, 255],
                (false, false) => [v, v, 0, 255],
            };
            let o = (y * upload_pitch + x * 4) as usize;
            upload_bytes[o..o + 4].copy_from_slice(&px);
        }
    }

    let cs_src = r#"
Texture2D<float4> src_mip : register(t0);
RWTexture2D<float4> dst_mip : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint2 base = dtid.xy * 2;
    float4 c0 = src_mip.Load(int3(base + uint2(0, 0), 0));
    float4 c1 = src_mip.Load(int3(base + uint2(1, 0), 0));
    float4 c2 = src_mip.Load(int3(base + uint2(0, 1), 0));
    float4 c3 = src_mip.Load(int3(base + uint2(1, 1), 0));
    dst_mip[dtid.xy] = 0.25 * (c0 + c1 + c2 + c3);
}
"#;
    let vs_src = r#"
struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VSOut main(uint vid : SV_VertexID) {
    VSOut o;
    float2 p = float2((vid << 1) & 2, vid & 2);
    o.pos = float4(p * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    o.uv = p;
    return o;
}
"#;
    let ps_src = r#"
Texture2D<float4> mip_tex : register(t0);
SamplerState samp0 : register(s0);
struct PSIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 main(PSIn i) : SV_Target0 {
    float2 q = step(float2(0.5, 0.5), i.uv);
    float mip = q.x + 2.0 * q.y;
    float2 local_uv = frac(i.uv * 2.0);
    return mip_tex.SampleLevel(samp0, local_uv, mip);
}
"#;

    let (cs_spv, cs_bindings) = compile_hlsl_opt("e630_mip_cs", cs_src, "main", "cs_5_0", 0);
    let (vs_spv, vs_bindings) = compile_hlsl_opt("e630_mip_vs", vs_src, "main", "vs_5_0", 0);
    let (ps_spv, ps_bindings) = compile_hlsl_opt(
        "e630_mip_ps",
        ps_src,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_srv_slot = find_binding(&cs_bindings, 1, 0);
    let cs_uav_slot = find_binding(&cs_bindings, 10, 0);
    let ps_srv_slot = find_binding(&ps_bindings, 1, 0);
    let ps_samp_slot = find_binding(&ps_bindings, 3, 0);

    let mut gfx_bindings = vs_bindings;
    gfx_bindings.extend(ps_bindings);

    let resources = vec![
        make_tex2d_spec(
            MIP_RES_ID,
            TEX_W,
            TEX_H,
            MIP_COUNT,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_buffer_spec(UPLOAD_BUF_ID, upload_size, true, false),
        make_tex2d_spec(
            RT_ID,
            RT_W,
            RT_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(READBACK_BUF_ID, rt_size, false, true),
    ];

    let cs_pso = D3d12ExecComputePsoSpec {
        id: CS_PSO_ID,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    };
    let gfx_pso = make_gfx_pso(
        GFX_PSO_ID,
        vs_spv,
        Some(ps_spv),
        gfx_bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );

    let mut cmds = vec![
        // Transition mip 0 to COPY_DEST and upload the 32x32 checkerboard.
        D3d12ExecCommand::EnhancedBarriers(vec![make_subres_barrier(
            MIP_RES_ID,
            0,
            1,
            D3d12BarrierSync::NONE,
            D3d12BarrierSync::COPY,
            D3d12BarrierAccess::COMMON,
            D3d12BarrierAccess::COPY_DEST,
            D3d12BarrierLayout::UNDEFINED,
            D3d12BarrierLayout::COPY_DEST,
        )]),
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: MIP_RES_ID,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: UPLOAD_BUF_ID,
            src_offset: 0,
            row_pitch: upload_pitch,
            width: TEX_W,
            height: TEX_H,
            depth: 1,
        },
    ];

    // 3 compute box-filter passes: mip 0->1 (16x16), 1->2 (8x8), 2->3 (4x4).
    for src_mip in 0..3u32 {
        let dst_mip = src_mip + 1;
        let dst_w = (TEX_W >> dst_mip).max(1);
        let dst_h = (TEX_H >> dst_mip).max(1);
        let (src_from_sync, src_from_access, src_from_layout) = if src_mip == 0 {
            (
                D3d12BarrierSync::COPY,
                D3d12BarrierAccess::COPY_DEST,
                D3d12BarrierLayout::COPY_DEST,
            )
        } else {
            (
                D3d12BarrierSync::COMPUTE_SHADING,
                D3d12BarrierAccess::UNORDERED_ACCESS,
                D3d12BarrierLayout::UNORDERED_ACCESS,
            )
        };
        cmds.push(D3d12ExecCommand::EnhancedBarriers(vec![
            make_subres_barrier(
                MIP_RES_ID,
                src_mip,
                1,
                src_from_sync,
                D3d12BarrierSync::COMPUTE_SHADING,
                src_from_access,
                D3d12BarrierAccess::SHADER_RESOURCE,
                src_from_layout,
                D3d12BarrierLayout::SHADER_RESOURCE,
            ),
            make_subres_barrier(
                MIP_RES_ID,
                dst_mip,
                1,
                D3d12BarrierSync::NONE,
                D3d12BarrierSync::COMPUTE_SHADING,
                D3d12BarrierAccess::COMMON,
                D3d12BarrierAccess::UNORDERED_ACCESS,
                D3d12BarrierLayout::UNDEFINED,
                D3d12BarrierLayout::UNORDERED_ACCESS,
            ),
        ]));
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: CS_PSO_ID,
            bindings: vec![
                srv_binding(
                    cs_srv_slot,
                    SHADER_STAGE_COMPUTE_BIT,
                    MIP_RES_ID,
                    src_mip,
                    1,
                ),
                uav_image_binding(cs_uav_slot, MIP_RES_ID, dst_mip),
            ],
            x: dst_w.div_ceil(8),
            y: dst_h.div_ceil(8),
            z: 1,
        });
    }

    // Transition mip 3 from UNORDERED_ACCESS to SHADER_RESOURCE (mips 0..2 are already SRV).
    cmds.push(D3d12ExecCommand::EnhancedBarriers(vec![
        make_subres_barrier(
            MIP_RES_ID,
            3,
            1,
            D3d12BarrierSync::COMPUTE_SHADING,
            D3d12BarrierSync::PIXEL_SHADING,
            D3d12BarrierAccess::UNORDERED_ACCESS,
            D3d12BarrierAccess::SHADER_RESOURCE,
            D3d12BarrierLayout::UNORDERED_ACCESS,
            D3d12BarrierLayout::SHADER_RESOURCE,
        ),
        make_subres_barrier(
            MIP_RES_ID,
            0,
            3,
            D3d12BarrierSync::COMPUTE_SHADING,
            D3d12BarrierSync::PIXEL_SHADING,
            D3d12BarrierAccess::SHADER_RESOURCE,
            D3d12BarrierAccess::SHADER_RESOURCE,
            D3d12BarrierLayout::SHADER_RESOURCE,
            D3d12BarrierLayout::SHADER_RESOURCE,
        ),
    ]));

    // Sample all 4 mip levels via SampleLevel into the 4 quadrants of a 64x64 RT.
    cmds.extend([
        D3d12ExecCommand::ResourceBarrier {
            resource_id: RT_ID,
            before: 0,
            after: D3D12_RESOURCE_STATE_RENDER_TARGET,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: GFX_PSO_ID,
            bindings: vec![
                srv_binding(
                    ps_srv_slot,
                    SHADER_STAGE_PIXEL_BIT,
                    MIP_RES_ID,
                    0,
                    MIP_COUNT,
                ),
                point_clamp_sampler_binding(ps_samp_slot, SHADER_STAGE_PIXEL_BIT),
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: RT_ID,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: READBACK_BUF_ID,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: RT_W,
            height: RT_H,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let summary = exec
        .execute_batch(
            &resources,
            &[(UPLOAD_BUF_ID, upload_bytes.as_slice())],
            &[(READBACK_BUF_ID, rt_size as usize)],
            &[gfx_pso],
            &[cs_pso],
            &cmds,
            None,
        )
        .expect("execute mipgen batch");
    assert_eq!(summary.compute_dispatches, 3);
    assert_eq!(summary.draw_calls, 1);
    let rb = find_rb(&summary.readback_buffers, READBACK_BUF_ID);

    // Verify mip 0 (TL quadrant of 64x64 RT) shows alternating checkerboard red values (255 or 127).
    let mip0_a = sample_rgba(rb, rt_pitch, 8, 8);
    let mip0_b = sample_rgba(rb, rt_pitch, 9, 8);
    assert!(
        (mip0_a[0] == 255 && mip0_b[0] == 127) || (mip0_a[0] == 127 && mip0_b[0] == 255),
        "mip0 checkerboard not preserved on {}: a={mip0_a:?} b={mip0_b:?}",
        caps.device_name
    );

    // Verify mip 1 (TR), mip 2 (BL), mip 3 (BR) all show exact averaged quadrant colors.
    let quadrants = [("mip1", 32, 0), ("mip2", 0, 32), ("mip3", 32, 32)];
    for (name, ox, oy) in quadrants {
        let tl = sample_rgba(rb, rt_pitch, ox + 8, oy + 8);
        let tr = sample_rgba(rb, rt_pitch, ox + 24, oy + 8);
        let bl = sample_rgba(rb, rt_pitch, ox + 8, oy + 24);
        let br = sample_rgba(rb, rt_pitch, ox + 24, oy + 24);
        assert_rgba_near(tl, [191, 0, 0, 255], 2, &format!("{name} TL"));
        assert_rgba_near(tr, [0, 191, 0, 255], 2, &format!("{name} TR"));
        assert_rgba_near(bl, [0, 0, 191, 255], 2, &format!("{name} BL"));
        assert_rgba_near(br, [191, 191, 0, 255], 2, &format!("{name} BR"));
        eprintln!(
            "[entry630] {} {name}: TL={tl:?} TR={tr:?} BL={bl:?} BR={br:?}",
            caps.device_name
        );
    }

    cleanup_and_check_leaks(
        &mut exec,
        &[MIP_RES_ID, UPLOAD_BUF_ID, RT_ID, READBACK_BUF_ID],
        "mipgen_subres",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry630_nonpot_odd_width_row_pitch_roundtrip() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("nonpot_pitch") else {
        return;
    };

    const W: u32 = 37;
    const H: u32 = 23;
    const PIXELS: usize = (W * H) as usize; // 851

    // --- 1. R8G8B8A8_UNORM (37*4 = 148 B -> pitch = 256 B) + GPU copy + RT blit ---
    {
        const UP_ID: u64 = 3001;
        const TEX_SRC: u64 = 3002;
        const TEX_DST: u64 = 3003;
        const TEX_RT: u64 = 3004;
        const RB_COPY: u64 = 3005;
        const RB_RT: u64 = 3006;
        const PSO_BLIT: u64 = 3100;

        let row_bytes = W * 4;
        let pitch = aligned_pitch(row_bytes);
        assert_eq!(row_bytes, 148);
        assert_eq!(pitch, 256);
        let buf_size = u64::from(pitch * H);

        let mut upload = vec![0xA5u8; buf_size as usize];
        for y in 0..H {
            for x in 0..W {
                let idx = y * W + x;
                let r = ((x * 7 + y * 3) & 0xFF) as u8;
                let g = ((y * 11 + x * 5) & 0xFF) as u8;
                let b = ((idx * 13 + 17) & 0xFF) as u8;
                let a = (128 + ((x ^ y) & 0x7F)) as u8;
                let o = (y * pitch + x * 4) as usize;
                upload[o..o + 4].copy_from_slice(&[r, g, b, a]);
            }
        }

        let vs_src = r#"
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
VSOut main(uint vid : SV_VertexID) {
    VSOut o;
    float2 p = float2((vid << 1) & 2, vid & 2);
    o.pos = float4(p * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    o.uv = p;
    return o;
}
"#;
        let ps_src = r#"
Texture2D<float4> src_tex : register(t0);
struct PSIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
float4 main(PSIn i) : SV_Target0 {
    return src_tex.Load(int3(int2(i.pos.xy), 0));
}
"#;
        let (vs_spv, vs_b) = compile_hlsl_opt("e630_npot_vs", vs_src, "main", "vs_5_0", 0);
        let (ps_spv, ps_b) = compile_hlsl_opt(
            "e630_npot_ps",
            ps_src,
            "main",
            "ps_5_0",
            PS_SPIRV_BINDING_OFFSET,
        );
        let srv_slot = find_binding(&ps_b, 1, 0);
        let mut gfx_b = vs_b;
        gfx_b.extend(ps_b);

        let resources = vec![
            make_buffer_spec(UP_ID, buf_size, true, false),
            make_tex2d_spec(TEX_SRC, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, false),
            make_tex2d_spec(TEX_DST, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, false),
            make_tex2d_spec(TEX_RT, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
            make_buffer_spec(RB_COPY, buf_size, false, true),
            make_buffer_spec(RB_RT, buf_size, false, true),
        ];
        let pso_blit = make_gfx_pso(
            PSO_BLIT,
            vs_spv,
            Some(ps_spv),
            gfx_b,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
        );

        let cmds = vec![
            D3d12ExecCommand::ResourceBarrier {
                resource_id: TEX_SRC,
                before: 0,
                after: D3D12_RESOURCE_STATE_COPY_DEST,
            },
            D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: TEX_SRC,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: UP_ID,
                src_offset: 0,
                row_pitch: pitch,
                width: W,
                height: H,
                depth: 1,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: TEX_SRC,
                before: D3D12_RESOURCE_STATE_COPY_DEST,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: TEX_DST,
                before: 0,
                after: D3D12_RESOURCE_STATE_COPY_DEST,
            },
            D3d12ExecCommand::CopyTextureToTexture {
                dst_id: TEX_DST,
                src_id: TEX_SRC,
                dst_mip: 0,
                dst_array_slice: 0,
                src_mip: 0,
                src_array_slice: 0,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: TEX_DST,
                before: D3D12_RESOURCE_STATE_COPY_DEST,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_COPY,
                dst_offset: 0,
                row_pitch: pitch,
                width: W,
                height: H,
                src_tex_id: TEX_DST,
                src_mip: 0,
                src_array_slice: 0,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: TEX_SRC,
                before: D3D12_RESOURCE_STATE_COPY_SOURCE,
                after: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: TEX_RT,
                before: 0,
                after: D3D12_RESOURCE_STATE_RENDER_TARGET,
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(TEX_RT, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_BLIT,
                bindings: vec![srv_binding(srv_slot, SHADER_STAGE_PIXEL_BIT, TEX_SRC, 0, 1)],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: TEX_RT,
                before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_RT,
                dst_offset: 0,
                row_pitch: pitch,
                width: W,
                height: H,
                src_tex_id: TEX_RT,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let batch = exec
            .execute_batch(
                &resources,
                &[(UP_ID, upload.as_slice())],
                &[(RB_COPY, buf_size as usize), (RB_RT, buf_size as usize)],
                &[pso_blit],
                &[],
                &cmds,
                None,
            )
            .expect("execute rgba8 nonpot batch");
        assert_eq!(batch.draw_calls, 1);

        let rb_copy = find_rb(&batch.readback_buffers, RB_COPY);
        let rb_rt = find_rb(&batch.readback_buffers, RB_RT);

        let mut matched_copy = 0usize;
        let mut matched_rt = 0usize;
        for y in 0..H {
            for x in 0..W {
                let o = (y * pitch + x * 4) as usize;
                let exp = &upload[o..o + 4];
                assert_eq!(
                    &rb_copy[o..o + 4],
                    exp,
                    "RGBA8 copy skew at ({x},{y}) on {}",
                    caps.device_name
                );
                matched_copy += 1;
                assert_eq!(
                    &rb_rt[o..o + 4],
                    exp,
                    "RGBA8 rt blit skew at ({x},{y}) on {}",
                    caps.device_name
                );
                matched_rt += 1;
            }
        }
        assert_eq!(matched_copy, PIXELS);
        assert_eq!(matched_rt, PIXELS);
        eprintln!(
            "[entry630] {} RGBA8_UNORM 37x23 pitch={pitch}: {matched_copy}/{PIXELS} copy + {matched_rt}/{PIXELS} rt blit exact",
            caps.device_name
        );
        cleanup_and_check_leaks(
            &mut exec,
            &[UP_ID, TEX_SRC, TEX_DST, TEX_RT, RB_COPY, RB_RT],
            "nonpot_rgba8",
        );
    }

    // --- 2. R16G16B16A16_FLOAT (37*8 = 296 B -> pitch = 512 B) ---
    {
        const UP_ID: u64 = 4001;
        const TEX_SRC: u64 = 4002;
        const TEX_DST: u64 = 4003;
        const RB_ID: u64 = 4004;

        let row_bytes = W * 8;
        let pitch = aligned_pitch(row_bytes);
        assert_eq!(row_bytes, 296);
        assert_eq!(pitch, 512);
        let buf_size = u64::from(pitch * H);

        let mut upload = vec![0x5Au8; buf_size as usize];
        for y in 0..H {
            for x in 0..W {
                let r = f32_to_f16_bits((x as f32) * 0.25);
                let g = f32_to_f16_bits((y as f32) * 0.5);
                let b = f32_to_f16_bits(((x + y) as f32) * -0.125);
                let a = f32_to_f16_bits(1.0 + ((x * 3 + y) as f32) * 0.0625);
                let o = (y * pitch + x * 8) as usize;
                upload[o..o + 2].copy_from_slice(&r.to_le_bytes());
                upload[o + 2..o + 4].copy_from_slice(&g.to_le_bytes());
                upload[o + 4..o + 6].copy_from_slice(&b.to_le_bytes());
                upload[o + 6..o + 8].copy_from_slice(&a.to_le_bytes());
            }
        }

        let resources = vec![
            make_buffer_spec(UP_ID, buf_size, true, false),
            make_tex2d_spec(
                TEX_SRC,
                W,
                H,
                1,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                false,
                false,
            ),
            make_tex2d_spec(
                TEX_DST,
                W,
                H,
                1,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                false,
                false,
            ),
            make_buffer_spec(RB_ID, buf_size, false, true),
        ];

        let cmds = vec![
            D3d12ExecCommand::ResourceBarrier {
                resource_id: TEX_SRC,
                before: 0,
                after: D3D12_RESOURCE_STATE_COPY_DEST,
            },
            D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: TEX_SRC,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: UP_ID,
                src_offset: 0,
                row_pitch: pitch,
                width: W,
                height: H,
                depth: 1,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: TEX_SRC,
                before: D3D12_RESOURCE_STATE_COPY_DEST,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: TEX_DST,
                before: 0,
                after: D3D12_RESOURCE_STATE_COPY_DEST,
            },
            D3d12ExecCommand::CopyTextureToTexture {
                dst_id: TEX_DST,
                src_id: TEX_SRC,
                dst_mip: 0,
                dst_array_slice: 0,
                src_mip: 0,
                src_array_slice: 0,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: TEX_DST,
                before: D3D12_RESOURCE_STATE_COPY_DEST,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_ID,
                dst_offset: 0,
                row_pitch: pitch,
                width: W,
                height: H,
                src_tex_id: TEX_DST,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let batch = exec
            .execute_batch(
                &resources,
                &[(UP_ID, upload.as_slice())],
                &[(RB_ID, buf_size as usize)],
                &[],
                &[],
                &cmds,
                None,
            )
            .expect("execute f16 nonpot batch");
        let rb = find_rb(&batch.readback_buffers, RB_ID);

        let mut matched = 0usize;
        for y in 0..H {
            for x in 0..W {
                let o = (y * pitch + x * 8) as usize;
                assert_eq!(
                    &rb[o..o + 8],
                    &upload[o..o + 8],
                    "RGBA16F copy skew at ({x},{y}) on {}",
                    caps.device_name
                );
                matched += 1;
            }
        }
        assert_eq!(matched, PIXELS);
        eprintln!(
            "[entry630] {} R16G16B16A16_FLOAT 37x23 pitch={pitch}: {matched}/{PIXELS} exact",
            caps.device_name
        );
        cleanup_and_check_leaks(&mut exec, &[UP_ID, TEX_SRC, TEX_DST, RB_ID], "nonpot_f16");
    }

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry630_depth_clip_disable_and_dual_source_blend() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("depthclamp_dualsrc") else {
        return;
    };

    const W: u32 = 32;
    const H: u32 = 32;
    let pitch = aligned_pitch(W * 4);
    let rb_size = u64::from(pitch * H);

    // --- Part A: DepthClipEnable = false (hardware depth clamping on z = 1.5 > 1.0) ---
    if caps.depth_clamp && caps.depth_clip_enable {
        const RT_ID: u64 = 5001;
        const DSV_ID: u64 = 5002;
        const RB_ID: u64 = 5003;
        const PSO_CLIP: u64 = 5101;
        const PSO_CLAMP: u64 = 5102;

        let vs_left = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid << 1) & 2, vid & 2);
    float x = lerp(-1.0, 0.0, p.x);
    float y = lerp(1.0, -1.0, p.y);
    return float4(x, y, 1.5, 1.0);
}
"#;
        let vs_right = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid << 1) & 2, vid & 2);
    float x = lerp(0.0, 1.0, p.x);
    float y = lerp(1.0, -1.0, p.y);
    return float4(x, y, 1.5, 1.0);
}
"#;
        let ps_red = "float4 main() : SV_Target0 { return float4(1.0, 0.0, 0.0, 1.0); }";
        let ps_green = "float4 main() : SV_Target0 { return float4(0.0, 1.0, 0.0, 1.0); }";

        let (vsl_spv, vsl_b) = compile_hlsl_opt("e630_dc_vsl", vs_left, "main", "vs_5_0", 0);
        let (vsr_spv, vsr_b) = compile_hlsl_opt("e630_dc_vsr", vs_right, "main", "vs_5_0", 0);
        let (psr_spv, psr_b) = compile_hlsl_opt(
            "e630_dc_psr",
            ps_red,
            "main",
            "ps_5_0",
            PS_SPIRV_BINDING_OFFSET,
        );
        let (psg_spv, psg_b) = compile_hlsl_opt(
            "e630_dc_psg",
            ps_green,
            "main",
            "ps_5_0",
            PS_SPIRV_BINDING_OFFSET,
        );

        let mut bl = vsl_b;
        bl.extend(psr_b);
        let mut pso_clip = make_gfx_pso(
            PSO_CLIP,
            vsl_spv,
            Some(psr_spv),
            bl,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_D32_FLOAT,
        );
        pso_clip.depth_enable = true;
        pso_clip.depth_write = true;
        pso_clip.depth_func = D3D12_COMPARISON_FUNC_LESS_EQUAL;
        pso_clip.depth_clamp_enable = false;

        let mut br = vsr_b;
        br.extend(psg_b);
        let mut pso_clamp = make_gfx_pso(
            PSO_CLAMP,
            vsr_spv,
            Some(psg_spv),
            br,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_D32_FLOAT,
        );
        pso_clamp.depth_enable = true;
        pso_clamp.depth_write = true;
        pso_clamp.depth_func = D3D12_COMPARISON_FUNC_LESS_EQUAL;
        pso_clamp.depth_clamp_enable = true;

        let resources = vec![
            make_tex2d_spec(RT_ID, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
            make_tex2d_spec(DSV_ID, W, H, 1, DXGI_FORMAT_D32_FLOAT, true, false),
            make_buffer_spec(RB_ID, rb_size, false, true),
        ];

        let cmds = vec![
            D3d12ExecCommand::ResourceBarrier {
                resource_id: RT_ID,
                before: 0,
                after: D3D12_RESOURCE_STATE_RENDER_TARGET,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: DSV_ID,
                before: 0,
                after: D3D12_RESOURCE_STATE_DEPTH_WRITE,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: RT_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [16.0 / 255.0, 20.0 / 255.0, 28.0 / 255.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::ClearDsv {
                resource_id: DSV_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 1,
                depth: 1.0,
                stencil: 0,
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
                dsv: Some(D3d12ExecRenderTarget::mip(DSV_ID, 0)),
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, (W / 2) as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_CLIP,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::SetScissors(vec![[(W / 2) as i32, 0, W as i32, H as i32]]),
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_CLAMP,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: RT_ID,
                before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_ID,
                dst_offset: 0,
                row_pitch: pitch,
                width: W,
                height: H,
                src_tex_id: RT_ID,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let batch = exec
            .execute_batch(
                &resources,
                &[],
                &[(RB_ID, rb_size as usize)],
                &[pso_clip, pso_clamp],
                &[],
                &cmds,
                None,
            )
            .expect("execute depth clamp batch");
        assert_eq!(batch.draw_calls, 2);
        let rb = find_rb(&batch.readback_buffers, RB_ID);

        let left_px = sample_rgba(rb, pitch, 8, 8);
        let right_px = sample_rgba(rb, pitch, 24, 8);
        assert_rgba_near(
            left_px,
            [16, 20, 28, 255],
            1,
            "depth_clip=true must clip z=1.5",
        );
        assert_rgba_near(
            right_px,
            [0, 255, 0, 255],
            1,
            "depth_clip=false must clamp z=1.5",
        );
        eprintln!(
            "[entry630] {} depth_clamp: left(clipped)={left_px:?} right(clamped)={right_px:?}",
            caps.device_name
        );
        cleanup_and_check_leaks(&mut exec, &[RT_ID, DSV_ID, RB_ID], "depth_clamp");
    } else {
        eprintln!(
            "[entry630 skip] {}: depth_clamp={} depth_clip_enable={}",
            caps.device_name, caps.depth_clamp, caps.depth_clip_enable
        );
    }

    // --- Part B: Dual-source blending (SRC1_COLOR / INV_SRC1_COLOR) ---
    if caps.dual_src_blend {
        const RT_ID: u64 = 6001;
        const RB_ID: u64 = 6002;
        const PSO_ADD_INV: u64 = 6101;
        const PSO_SRC1_INV: u64 = 6102;

        let vs_left = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid << 1) & 2, vid & 2);
    float x = lerp(-1.0, 0.0, p.x);
    float y = lerp(1.0, -1.0, p.y);
    return float4(x, y, 0.0, 1.0);
}
"#;
        let vs_right = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid << 1) & 2, vid & 2);
    float x = lerp(0.0, 1.0, p.x);
    float y = lerp(1.0, -1.0, p.y);
    return float4(x, y, 0.0, 1.0);
}
"#;
        let ps_dual = r#"
struct PSOut {
    float4 src0 : SV_Target0;
    float4 src1 : SV_Target1;
};
PSOut main() {
    PSOut o;
    o.src0 = float4(0.50, 0.20, 0.10, 1.00);
    o.src1 = float4(0.25, 0.50, 0.75, 0.80);
    return o;
}
"#;

        let (vsl_spv, vsl_b) = compile_hlsl_opt("e630_ds_vsl", vs_left, "main", "vs_5_0", 0);
        let (vsr_spv, vsr_b) = compile_hlsl_opt("e630_ds_vsr", vs_right, "main", "vs_5_0", 0);
        let (psd_spv, psd_b) = compile_hlsl_opt(
            "e630_ds_ps",
            ps_dual,
            "main",
            "ps_5_0",
            PS_SPIRV_BINDING_OFFSET,
        );

        // Left half: dst_out = src0 * 1 + dst * (1 - src1)
        //   dst  = [0.40, 0.60, 0.80, 1.00]
        //   src0 = [0.50, 0.20, 0.10, 1.00]
        //   src1 = [0.25, 0.50, 0.75, 0.80]
        //   out  = [0.80, 0.50, 0.30, 1.00] -> [204, 128, 77, 255]
        let mut bl = vsl_b;
        bl.extend(psd_b.clone());
        let mut pso_left = make_gfx_pso(
            PSO_ADD_INV,
            vsl_spv,
            Some(psd_spv.clone()),
            bl,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
        );
        pso_left.blend_enable[0] = true;
        pso_left.src_blend[0] = D3D12_BLEND_ONE;
        pso_left.dst_blend[0] = D3D12_BLEND_INV_SRC1_COLOR;
        pso_left.blend_op[0] = D3D12_BLEND_OP_ADD;
        pso_left.src_blend_alpha[0] = D3D12_BLEND_ONE;
        pso_left.dst_blend_alpha[0] = D3D12_BLEND_INV_SRC1_ALPHA;
        pso_left.blend_op_alpha[0] = D3D12_BLEND_OP_ADD;

        // Right half: dst_out = src0 * src1 + dst * (1 - src1)
        //   out = [0.425, 0.40, 0.275, 1.00] -> [108, 102, 70, 255]
        let mut br = vsr_b;
        br.extend(psd_b);
        let mut pso_right = make_gfx_pso(
            PSO_SRC1_INV,
            vsr_spv,
            Some(psd_spv),
            br,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
        );
        pso_right.blend_enable[0] = true;
        pso_right.src_blend[0] = D3D12_BLEND_SRC1_COLOR;
        pso_right.dst_blend[0] = D3D12_BLEND_INV_SRC1_COLOR;
        pso_right.blend_op[0] = D3D12_BLEND_OP_ADD;
        pso_right.src_blend_alpha[0] = D3D12_BLEND_SRC1_ALPHA;
        pso_right.dst_blend_alpha[0] = D3D12_BLEND_INV_SRC1_ALPHA;
        pso_right.blend_op_alpha[0] = D3D12_BLEND_OP_ADD;

        let resources = vec![
            make_tex2d_spec(RT_ID, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
            make_buffer_spec(RB_ID, rb_size, false, true),
        ];

        let cmds = vec![
            D3d12ExecCommand::ResourceBarrier {
                resource_id: RT_ID,
                before: 0,
                after: D3D12_RESOURCE_STATE_RENDER_TARGET,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: RT_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.40, 0.60, 0.80, 1.00],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, (W / 2) as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_ADD_INV,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::SetScissors(vec![[(W / 2) as i32, 0, W as i32, H as i32]]),
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_SRC1_INV,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: RT_ID,
                before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_ID,
                dst_offset: 0,
                row_pitch: pitch,
                width: W,
                height: H,
                src_tex_id: RT_ID,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let batch = exec
            .execute_batch(
                &resources,
                &[],
                &[(RB_ID, rb_size as usize)],
                &[pso_left, pso_right],
                &[],
                &cmds,
                None,
            )
            .expect("execute dual_src batch");
        assert_eq!(batch.draw_calls, 2);
        let rb = find_rb(&batch.readback_buffers, RB_ID);

        let left_px = sample_rgba(rb, pitch, 8, 8);
        let right_px = sample_rgba(rb, pitch, 24, 8);
        assert_rgba_near(
            left_px,
            [204, 128, 77, 255],
            2,
            "dual_src ONE + INV_SRC1_COLOR",
        );
        assert_rgba_near(
            right_px,
            [108, 102, 70, 255],
            2,
            "dual_src SRC1_COLOR + INV_SRC1_COLOR",
        );
        eprintln!(
            "[entry630] {} dual_src: left(ONE/INV_SRC1)={left_px:?} right(SRC1/INV_SRC1)={right_px:?}",
            caps.device_name
        );
        cleanup_and_check_leaks(&mut exec, &[RT_ID, RB_ID], "dual_src");
    } else {
        eprintln!("[entry630 skip] {}: dual_src_blend=false", caps.device_name);
    }

    let _ = std::fs::remove_dir_all(&cache_dir);
}
