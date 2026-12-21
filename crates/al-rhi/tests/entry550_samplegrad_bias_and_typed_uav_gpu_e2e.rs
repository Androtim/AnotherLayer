//! Entry #550: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E verification for:
//! 1. `Texture2D.SampleGrad(s, uv, ddx, ddy)` across explicit gradient magnitudes selecting mips
//!    `0`, `1`, `2`, and `3` in both `cs_6_6` and `ps_6_6`, plus `Texture2D.SampleBias` (`+1.0`,
//!    `+2.0`, `-1.0`) and `CalculateLevelOfDetail` in `ps_6_6` on a 4-mip color-coded `16x16`
//!    `RGBA8_UNORM` texture (`mip0=red`, `mip1=green`, `mip2=blue`, `mip3=yellow`), verifying exact
//!    colors, exact LOD values, and strict zero-leak teardown.
//! 2. Typed UAV in-place read-modify-write (`RWTexture2D` load -> modify -> store AND `RWBuffer`
//!    load -> modify -> store) in `cs_6_6` across `R32_FLOAT`, `R32_UINT`, `R32_SINT`,
//!    `R16G16B16A16_FLOAT`, and `R8G8B8A8_UNORM`, verifying exact updated texel and element
//!    values and strict zero-leak teardown (`tracked_allocated_bytes() == 0`,
//!    `active_slab_count == 0`, `pending_res_destroys == 0`).

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
};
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
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_R32_SINT: u32 = 43;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;

const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry550")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry550_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, String, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry550 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let name = info.device_name.clone();
    eprintln!(
        "[entry550] {label}: adapter=`{name}` vendor=0x{:04x} device=0x{:04x} discrete={}",
        info.vendor_id, info.device_id, info.is_discrete,
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, name, cache_dir))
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
    let (opt1, _stats) = optimize_spirv_with_stats(words)
        .unwrap_or_else(|e| panic!("optimize_spirv_with_stats failed for {source_name}: {e:?}"));
    validate_spirv(&opt1)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv failed for {source_name}: {e:?}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone()).unwrap_or_else(|e| {
        panic!("second optimize_spirv_with_stats failed for {source_name}: {e:?}")
    });
    assert_eq!(opt1, opt2, "{source_name}: optimizer must be idempotent");
    let bindings = convert_bindings(&compiled.bindings, binding_offset);
    (opt1, bindings)
}

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, reg: u32, space: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg && b.space == space)
        .unwrap_or_else(|| {
            panic!("missing binding kind={kind} reg={reg} space={space} in {bindings:?}")
        })
        .spirv_binding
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

fn ubo_slot(stages: u32, spirv_binding: u32, resource_id: u64, size: u64) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: binding_kind_code(DxbcBindingKind::ConstantBuffer),
        stages,
        payload: D3d12ExecResolvedBinding::UniformBuffer {
            resource_id,
            offset: 0,
            size,
        },
    }
}

fn srv_tex2d_slot(
    stages: u32,
    spirv_binding: u32,
    resource_id: u64,
    mip_levels: u32,
    dxgi_format: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: binding_kind_code(DxbcBindingKind::TextureSrv),
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id,
            most_detailed_mip: 0,
            mip_levels,
            dxgi_format,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size: 1,
        },
    }
}

fn sampler_mip_slot(stages: u32, spirv_binding: u32, max_lod: f32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: binding_kind_code(DxbcBindingKind::Sampler),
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
            max_lod,
        },
    }
}

fn storage_img_2d_slot(stages: u32, spirv_binding: u32, resource_id: u64) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: binding_kind_code(DxbcBindingKind::StorageImage),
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

fn texel_buf_uav_slot(
    stages: u32,
    spirv_binding: u32,
    resource_id: u64,
    dxgi_format: u32,
    size: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: binding_kind_code(DxbcBindingKind::TexelBufferUav),
        stages,
        payload: D3d12ExecResolvedBinding::TexelBuffer {
            resource_id,
            dxgi_format,
            offset: 0,
            size,
        },
    }
}

fn storage_buf_slot(stages: u32, spirv_binding: u32, res_id: u64, size: u64) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: binding_kind_code(DxbcBindingKind::StructuredUav),
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: res_id,
            offset: 0,
            size,
        },
    }
}

fn default_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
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
        num_rts: 1,
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    }
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    &readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
        .1
}

fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(bytes.len() % 4, 0, "f32 readback length must be 4-aligned");
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn bytes_to_u32_vec(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(bytes.len() % 4, 0, "u32 readback length must be 4-aligned");
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn bytes_to_i32_vec(bytes: &[u8]) -> Vec<i32> {
    assert_eq!(bytes.len() % 4, 0, "i32 readback length must be 4-aligned");
    bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn assert_vec4_near(actual: [f32; 4], expected: [f32; 4], eps: f32, label: &str) {
    for c in 0..4 {
        let diff = (actual[c] - expected[c]).abs();
        assert!(
            diff <= eps,
            "{label} lane {c}: actual={actual:?} expected={expected:?} (diff={diff} > eps={eps})"
        );
    }
}

fn assert_zero_leaks(exec: &mut D3d12VkExecutor, ids: &[u64]) {
    for &id in ids {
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
    let _ = exec.evict_resources(ids);

    assert_eq!(exec.recycled_slab_stats(), (0, 0));
    assert_eq!(exec.tracked_allocated_bytes(), 0);
    let ring = exec.ring_retirement_stats();
    assert_eq!(ring.active_slab_count, 0);
    assert_eq!(ring.resident_slab_bytes, 0);
    assert_eq!(ring.pending_res_destroys, 0);
    assert_eq!(ring.pending_slab_retires, 0);
}

/// Exact IEEE-754 binary16 encoding for normal and zero finite test values.
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0 {
        return sign;
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 0x1F {
        return sign | 0x7C00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - half_exp + 13);
        return sign | (m as u16);
    }
    let rounded = mant + 0x0000_1000;
    if (rounded & 0x0080_0000) != 0 {
        return sign | (((half_exp + 1) as u16) << 10);
    }
    sign | ((half_exp as u16) << 10) | ((rounded >> 13) as u16)
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = (h >> 10) & 0x1F;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | (((exp as u32) + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn pack_rgba8_mip(width: u32, height: u32, rgba: [u8; 4]) -> Vec<u8> {
    let pitch = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT as usize;
    let mut out = vec![0u8; pitch * height as usize];
    for y in 0..height as usize {
        let row = y * pitch;
        for x in 0..width as usize {
            let off = row + x * 4;
            out[off..off + 4].copy_from_slice(&rgba);
        }
    }
    out
}

// ============================================================================
// Test 1: SampleGrad (cs_6_6 & ps_6_6), SampleBias (ps_6_6), CalculateLevelOfDetail (ps_6_6)
// ============================================================================

#[test]
fn entry550_sample_grad_bias_and_lod_query_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, dev_name, cache_dir)) = open_executor("samplegrad_bias_lod") else {
        return;
    };

    // Constant buffer prevents compile-time constant folding of gradients, biases, and UV scales.
    let cs_hlsl = r#"
cbuffer Params : register(b0) {
    float4 gGrads;    // (1/16, 2/16, 4/16, 8/16) -> mips 0, 1, 2, 3
    float4 gBiases;   // (-1.0, +1.0, +2.0, 0.0)
    float4 gUvScales; // (0.5, 1.0, 2.0, 4.0)
};
Texture2D<float4> gTex : register(t0);
SamplerState      gSamp : register(s0);
RWStructuredBuffer<float4> gOut : register(u0);

[numthreads(1, 1, 1)]
void main() {
    float2 uv = float2(0.5, 0.5);
    gOut[0] = gTex.SampleGrad(gSamp, uv, float2(gGrads.x, 0.0), float2(0.0, gGrads.x));
    gOut[1] = gTex.SampleGrad(gSamp, uv, float2(gGrads.y, 0.0), float2(0.0, gGrads.y));
    gOut[2] = gTex.SampleGrad(gSamp, uv, float2(gGrads.z, 0.0), float2(0.0, gGrads.z));
    gOut[3] = gTex.SampleGrad(gSamp, uv, float2(gGrads.w, 0.0), float2(0.0, gGrads.w));
}
"#;

    let vs_hlsl = r#"
struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VsOut main(uint vid : SV_VertexID) {
    VsOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    o.uv = uv;
    return o;
}
"#;

    // On an 8x8 RT, ddx(uv) = (1/8, 0) = (2/16, 0) and ddy(uv) = (0, 2/16) -> base implicit LOD = 1.0.
    // All derivative-dependent intrinsics execute uniformly across the full 2x2 pixel quad before
    // storing results from pixel (2, 2).
    let ps_hlsl = r#"
cbuffer Params : register(b0) {
    float4 gGrads;    // (1/16, 2/16, 4/16, 8/16) -> mips 0, 1, 2, 3
    float4 gBiases;   // (-1.0, +1.0, +2.0, 0.0)
    float4 gUvScales; // (0.5, 1.0, 2.0, 4.0)
};
Texture2D<float4> gTex : register(t0);
SamplerState      gSamp : register(s0);
RWStructuredBuffer<float4> gOut : register(u0);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 main(PsIn input) : SV_Target0 {
    float2 uv = input.uv;
    float4 grad0 = gTex.SampleGrad(gSamp, uv, float2(gGrads.x, 0.0), float2(0.0, gGrads.x));
    float4 grad1 = gTex.SampleGrad(gSamp, uv, float2(gGrads.y, 0.0), float2(0.0, gGrads.y));
    float4 grad2 = gTex.SampleGrad(gSamp, uv, float2(gGrads.z, 0.0), float2(0.0, gGrads.z));
    float4 grad3 = gTex.SampleGrad(gSamp, uv, float2(gGrads.w, 0.0), float2(0.0, gGrads.w));

    float4 biasNeg1 = gTex.SampleBias(gSamp, uv, gBiases.x); // 1.0 - 1.0 = 0.0 (red)
    float4 biasPos1 = gTex.SampleBias(gSamp, uv, gBiases.y); // 1.0 + 1.0 = 2.0 (blue)
    float4 biasPos2 = gTex.SampleBias(gSamp, uv, gBiases.z); // 1.0 + 2.0 = 3.0 (yellow)

    float lod0 = gTex.CalculateLevelOfDetail(gSamp, uv * gUvScales.x); // 0.0
    float lod1 = gTex.CalculateLevelOfDetail(gSamp, uv * gUvScales.y); // 1.0
    float lod2 = gTex.CalculateLevelOfDetail(gSamp, uv * gUvScales.z); // 2.0
    float lod3 = gTex.CalculateLevelOfDetail(gSamp, uv * gUvScales.w); // 3.0

    uint2 px = uint2(input.pos.xy);
    if (px.x == 2u && px.y == 2u) {
        gOut[0] = grad0;
        gOut[1] = grad1;
        gOut[2] = grad2;
        gOut[3] = grad3;
        gOut[4] = biasPos1;
        gOut[5] = biasPos2;
        gOut[6] = biasNeg1;
        gOut[7] = float4(lod0, lod1, lod2, lod3);
    }
    return grad1;
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_opt("e550_grad_cs", cs_hlsl, "main", "cs_6_6", 0);
    let (vs_spv, _) = compile_hlsl_opt("e550_grad_vs", vs_hlsl, "main", "vs_6_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "e550_grad_ps",
        ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    // Build 4-mip 16x16 RGBA8_UNORM color-coded texture.
    let mip0_bytes = pack_rgba8_mip(16, 16, [255, 0, 0, 255]); // red
    let mip1_bytes = pack_rgba8_mip(8, 8, [0, 255, 0, 255]); // green
    let mip2_bytes = pack_rgba8_mip(4, 4, [0, 0, 255, 255]); // blue
    let mip3_bytes = pack_rgba8_mip(2, 2, [255, 255, 0, 255]); // yellow

    let mip0_off = 0usize;
    let mip1_off = mip0_off + mip0_bytes.len();
    let mip2_off = mip1_off + mip1_bytes.len();
    let mip3_off = mip2_off + mip2_bytes.len();
    let mut tex_upload = Vec::with_capacity(mip3_off + mip3_bytes.len());
    tex_upload.extend_from_slice(&mip0_bytes);
    tex_upload.extend_from_slice(&mip1_bytes);
    tex_upload.extend_from_slice(&mip2_bytes);
    tex_upload.extend_from_slice(&mip3_bytes);

    let params: [f32; 12] = [
        1.0 / 16.0,
        2.0 / 16.0,
        4.0 / 16.0,
        8.0 / 16.0,
        -1.0,
        1.0,
        2.0,
        0.0,
        0.5,
        1.0,
        2.0,
        4.0,
    ];
    let mut cb_bytes = vec![0u8; 256];
    for (i, &val) in params.iter().enumerate() {
        cb_bytes[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
    }

    const CS_OUT_BYTES: u64 = 4 * 16;
    const PS_OUT_BYTES: u64 = 8 * 16;

    const ID_TEX_UP: u64 = 550_101;
    const ID_CB: u64 = 550_102;
    const ID_TEX: u64 = 550_103;
    const ID_CS_OUT: u64 = 550_104;
    const ID_PS_OUT: u64 = 550_105;
    const ID_PS_RT: u64 = 550_106;

    let all_ids = [ID_TEX_UP, ID_CB, ID_TEX, ID_CS_OUT, ID_PS_OUT, ID_PS_RT];

    let resources = vec![
        make_buffer_spec(ID_TEX_UP, tex_upload.len() as u64, true, false),
        make_buffer_spec(ID_CB, cb_bytes.len() as u64, true, false),
        make_tex2d_spec(ID_TEX, 16, 16, 4, DXGI_FORMAT_R8G8B8A8_UNORM, false),
        make_buffer_spec(ID_CS_OUT, CS_OUT_BYTES, false, true),
        make_buffer_spec(ID_PS_OUT, PS_OUT_BYTES, false, true),
        make_tex2d_spec(ID_PS_RT, 8, 8, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
    ];

    let k_cb = binding_kind_code(DxbcBindingKind::ConstantBuffer);
    let k_srv = binding_kind_code(DxbcBindingKind::TextureSrv);
    let k_samp = binding_kind_code(DxbcBindingKind::Sampler);
    let k_sb = binding_kind_code(DxbcBindingKind::StructuredUav);

    let cs_slots = vec![
        ubo_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_cb, 0, 0),
            ID_CB,
            cb_bytes.len() as u64,
        ),
        srv_tex2d_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_srv, 0, 0),
            ID_TEX,
            4,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        sampler_mip_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_samp, 0, 0),
            3.0,
        ),
        storage_buf_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_sb, 0, 0),
            ID_CS_OUT,
            CS_OUT_BYTES,
        ),
    ];

    let ps_slots = vec![
        ubo_slot(
            SHADER_STAGE_PIXEL_BIT,
            find_binding(&ps_b, k_cb, 0, 0),
            ID_CB,
            cb_bytes.len() as u64,
        ),
        srv_tex2d_slot(
            SHADER_STAGE_PIXEL_BIT,
            find_binding(&ps_b, k_srv, 0, 0),
            ID_TEX,
            4,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        sampler_mip_slot(
            SHADER_STAGE_PIXEL_BIT,
            find_binding(&ps_b, k_samp, 0, 0),
            3.0,
        ),
        storage_buf_slot(
            SHADER_STAGE_PIXEL_BIT,
            find_binding(&ps_b, k_sb, 0, 0),
            ID_PS_OUT,
            PS_OUT_BYTES,
        ),
    ];

    let cmp_psos = vec![D3d12ExecComputePsoSpec {
        id: 550_100,
        cs_spirv: cs_spv,
        bindings: cs_b,
    }];
    let gfx_psos = vec![default_gfx_pso(
        550_110,
        vs_spv,
        ps_spv,
        ps_b,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    )];

    let mut cmds = Vec::new();
    for (mip, off, w, h) in [
        (0u32, mip0_off, 16u32, 16u32),
        (1u32, mip1_off, 8u32, 8u32),
        (2u32, mip2_off, 4u32, 4u32),
        (3u32, mip3_off, 2u32, 2u32),
    ] {
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX,
            dst_mip: mip,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_TEX_UP,
            src_offset: off as u64,
            row_pitch: D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
            width: w,
            height: h,
            depth: 1,
        });
    }
    cmds.extend([
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_CS_OUT,
            dst_offset: 0,
            num_bytes: CS_OUT_BYTES,
            pattern: vec![0xCD; 4],
        },
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_PS_OUT,
            dst_offset: 0,
            num_bytes: PS_OUT_BYTES,
            pattern: vec![0xCD; 4],
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 550_100,
            bindings: cs_slots,
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_PS_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 8.0, 8.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 8, 8]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_PS_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 550_110,
            bindings: ps_slots,
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    ]);

    let uploads: [(u64, &[u8]); 2] = [(ID_TEX_UP, &tex_upload), (ID_CB, &cb_bytes)];
    let readbacks = vec![
        (ID_CS_OUT, CS_OUT_BYTES as usize),
        (ID_PS_OUT, PS_OUT_BYTES as usize),
    ];

    let res = exec
        .execute_batch(
            &resources, &uploads, &readbacks, &gfx_psos, &cmp_psos, &cmds, None,
        )
        .expect("execute_batch samplegrad_bias_lod");

    let red = [1.0, 0.0, 0.0, 1.0];
    let green = [0.0, 1.0, 0.0, 1.0];
    let blue = [0.0, 0.0, 1.0, 1.0];
    let yellow = [1.0, 1.0, 0.0, 1.0];
    let mip_colors = [red, green, blue, yellow];

    let cs_data = bytes_to_f32_vec(find_rb(&res.readback_buffers, ID_CS_OUT));
    assert_eq!(cs_data.len(), 16);
    for (mip, &exp) in mip_colors.iter().enumerate() {
        let b = mip * 4;
        let got = [cs_data[b], cs_data[b + 1], cs_data[b + 2], cs_data[b + 3]];
        assert_vec4_near(
            got,
            exp,
            1e-4,
            &format!("{dev_name} cs_6_6 SampleGrad mip={mip}"),
        );
    }

    let ps_data = bytes_to_f32_vec(find_rb(&res.readback_buffers, ID_PS_OUT));
    assert_eq!(ps_data.len(), 32);
    for (mip, &exp) in mip_colors.iter().enumerate() {
        let b = mip * 4;
        let got = [ps_data[b], ps_data[b + 1], ps_data[b + 2], ps_data[b + 3]];
        assert_vec4_near(
            got,
            exp,
            1e-4,
            &format!("{dev_name} ps_6_6 SampleGrad mip={mip}"),
        );
    }

    let bias_cases = [
        (4usize, "+1.0", blue),
        (5usize, "+2.0", yellow),
        (6usize, "-1.0", red),
    ];
    for (slot, label, exp) in bias_cases {
        let b = slot * 4;
        let got = [ps_data[b], ps_data[b + 1], ps_data[b + 2], ps_data[b + 3]];
        assert_vec4_near(
            got,
            exp,
            1e-4,
            &format!("{dev_name} ps_6_6 SampleBias({label})"),
        );
    }

    let got_lod = [ps_data[28], ps_data[29], ps_data[30], ps_data[31]];
    let exp_lod = [0.0, 1.0, 2.0, 3.0];
    assert_vec4_near(
        got_lod,
        exp_lod,
        1e-3,
        &format!("{dev_name} ps_6_6 CalculateLevelOfDetail"),
    );

    eprintln!(
        "[entry550::samplegrad_bias_lod] PASS on `{dev_name}`: cs/ps SampleGrad mips 0..3, ps SampleBias(+1,+2,-1), CalculateLevelOfDetail={got_lod:?}"
    );

    assert_zero_leaks(&mut exec, &all_ids);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Typed UAV in-place read-modify-write across 5 formats (RWTexture2D + RWBuffer)
// ============================================================================

#[test]
fn entry550_typed_uav_read_modify_write_formats_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, dev_name, cache_dir)) = open_executor("typed_uav_rmw") else {
        return;
    };

    let cs_hlsl = r#"
RWTexture2D<float>        gTexF32     : register(u0);
RWTexture2D<uint>         gTexU32     : register(u1);
RWTexture2D<int>          gTexI32     : register(u2);
RWTexture2D<float4>       gTexF16x4   : register(u3);
RWTexture2D<unorm float4> gTexUnorm8  : register(u4);

RWBuffer<float>           gBufF32     : register(u5);
RWBuffer<uint>            gBufU32     : register(u6);
RWBuffer<int>             gBufI32     : register(u7);
RWBuffer<float4>          gBufF16x4   : register(u8);
RWBuffer<unorm float4>    gBufUnorm8  : register(u9);

[numthreads(16, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    uint2 coord = uint2(idx & 3u, idx >> 2u);

    // 1. R32_FLOAT: multiply by 2.0 and add 0.5
    gTexF32[coord] = gTexF32[coord] * 2.0 + 0.5;
    gBufF32[idx]   = gBufF32[idx] * 2.0 + 0.5;

    // 2. R32_UINT: XOR mask and add stride
    gTexU32[coord] = (gTexU32[coord] ^ 0x5A00u) + 7u;
    gBufU32[idx]   = (gBufU32[idx] ^ 0xA500u) + 13u;

    // 3. R32_SINT: signed multiply and offset
    gTexI32[coord] = gTexI32[coord] * -3 + 11;
    gBufI32[idx]   = gBufI32[idx] * 2 - 19;

    // 4. R16G16B16A16_FLOAT: exact dyadic transforms
    float4 tf = gTexF16x4[coord];
    gTexF16x4[coord] = float4(tf.x + 1.0, tf.y * 2.0, tf.z - 0.5, tf.w + 0.25);
    float4 bf = gBufF16x4[idx];
    gBufF16x4[idx] = float4(bf.x - 0.5, bf.y + 1.5, bf.z * 2.0, bf.w - 0.25);

    // 5. R8G8B8A8_UNORM: exact integer steps / 255.0
    float4 tu = gTexUnorm8[coord];
    gTexUnorm8[coord] = saturate(tu + float4(10.0 / 255.0, -5.0 / 255.0, 20.0 / 255.0, -10.0 / 255.0));
    float4 bu = gBufUnorm8[idx];
    gBufUnorm8[idx] = saturate(bu + float4(12.0 / 255.0, -8.0 / 255.0, 16.0 / 255.0, -4.0 / 255.0));
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_opt("e550_typed_uav_cs", cs_hlsl, "main", "cs_6_6", 0);

    const W: u32 = 4;
    const H: u32 = 4;
    const N: usize = 16;
    let pitch = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT as usize;

    // Prepare initial data for all 5 formats (both texture and buffer).
    let mut init_tex_f32 = vec![0u8; pitch * H as usize];
    let mut init_buf_f32 = vec![0u8; N * 4];
    let mut exp_tex_f32 = [0.0f32; N];
    let mut exp_buf_f32 = [0.0f32; N];

    let mut init_tex_u32 = vec![0u8; pitch * H as usize];
    let mut init_buf_u32 = vec![0u8; N * 4];
    let mut exp_tex_u32 = [0u32; N];
    let mut exp_buf_u32 = [0u32; N];

    let mut init_tex_i32 = vec![0u8; pitch * H as usize];
    let mut init_buf_i32 = vec![0u8; N * 4];
    let mut exp_tex_i32 = [0i32; N];
    let mut exp_buf_i32 = [0i32; N];

    let mut init_tex_f16 = vec![0u8; pitch * H as usize];
    let mut init_buf_f16 = vec![0u8; N * 8];
    let mut exp_tex_f16 = [[0.0f32; 4]; N];
    let mut exp_buf_f16 = [[0.0f32; 4]; N];

    let mut init_tex_u8 = vec![0u8; pitch * H as usize];
    let mut init_buf_u8 = vec![0u8; N * 4];
    let mut exp_tex_u8 = [[0u8; 4]; N];
    let mut exp_buf_u8 = [[0u8; 4]; N];

    for i in 0..N {
        let x = i & 3;
        let y = i >> 2;
        let t4 = y * pitch + x * 4;
        let t8 = y * pitch + x * 8;
        let b4 = i * 4;
        let b8 = i * 8;

        // 1. R32_FLOAT
        let tf = (i as f32) * 0.25 - 1.5;
        let bf = (i as f32) * 0.5 + 0.125;
        init_tex_f32[t4..t4 + 4].copy_from_slice(&tf.to_le_bytes());
        init_buf_f32[b4..b4 + 4].copy_from_slice(&bf.to_le_bytes());
        exp_tex_f32[i] = tf * 2.0 + 0.5;
        exp_buf_f32[i] = bf * 2.0 + 0.5;

        // 2. R32_UINT
        let tu = 0x1000u32 + (i as u32) * 19;
        let bu = 0x2000u32 + (i as u32) * 29;
        init_tex_u32[t4..t4 + 4].copy_from_slice(&tu.to_le_bytes());
        init_buf_u32[b4..b4 + 4].copy_from_slice(&bu.to_le_bytes());
        exp_tex_u32[i] = (tu ^ 0x5A00u32) + 7u32;
        exp_buf_u32[i] = (bu ^ 0xA500u32) + 13u32;

        // 3. R32_SINT
        let ti = (i as i32) - 8;
        let bi = (i as i32) * 3 - 20;
        init_tex_i32[t4..t4 + 4].copy_from_slice(&ti.to_le_bytes());
        init_buf_i32[b4..b4 + 4].copy_from_slice(&bi.to_le_bytes());
        exp_tex_i32[i] = ti * -3 + 11;
        exp_buf_i32[i] = bi * 2 - 19;

        // 4. R16G16B16A16_FLOAT (exact dyadic quarters/halves)
        let q = (i as f32) * 0.25;
        let t_vec = [q, -q - 0.5, q + 1.0, 2.0 - q * 0.5];
        let b_vec = [q + 0.5, q - 1.0, 0.25 * ((i % 5) as f32), 1.5 + q];
        for c in 0..4 {
            let th = f32_to_f16_bits(t_vec[c]);
            let bh = f32_to_f16_bits(b_vec[c]);
            init_tex_f16[t8 + c * 2..t8 + c * 2 + 2].copy_from_slice(&th.to_le_bytes());
            init_buf_f16[b8 + c * 2..b8 + c * 2 + 2].copy_from_slice(&bh.to_le_bytes());
        }
        exp_tex_f16[i] = [
            t_vec[0] + 1.0,
            t_vec[1] * 2.0,
            t_vec[2] - 0.5,
            t_vec[3] + 0.25,
        ];
        exp_buf_f16[i] = [
            b_vec[0] - 0.5,
            b_vec[1] + 1.5,
            b_vec[2] * 2.0,
            b_vec[3] - 0.25,
        ];

        // 5. R8G8B8A8_UNORM (stay strictly within [0, 255] after delta)
        let tu8 = [
            (20 + i * 8) as u8,
            (200 - i * 6) as u8,
            (15 + i * 10) as u8,
            (240 - i * 5) as u8,
        ];
        let bu8 = [
            (30 + i * 7) as u8,
            (210 - i * 8) as u8,
            (25 + i * 9) as u8,
            (220 - i * 6) as u8,
        ];
        init_tex_u8[t4..t4 + 4].copy_from_slice(&tu8);
        init_buf_u8[b4..b4 + 4].copy_from_slice(&bu8);
        exp_tex_u8[i] = [tu8[0] + 10, tu8[1] - 5, tu8[2] + 20, tu8[3] - 10];
        exp_buf_u8[i] = [bu8[0] + 12, bu8[1] - 8, bu8[2] + 16, bu8[3] - 4];
    }

    // Resource IDs
    const ID_TEX_F32: u64 = 550_200;
    const ID_TEX_U32: u64 = 550_201;
    const ID_TEX_I32: u64 = 550_202;
    const ID_TEX_F16: u64 = 550_203;
    const ID_TEX_U8: u64 = 550_204;

    const ID_BUF_F32: u64 = 550_210;
    const ID_BUF_U32: u64 = 550_211;
    const ID_BUF_I32: u64 = 550_212;
    const ID_BUF_F16: u64 = 550_213;
    const ID_BUF_U8: u64 = 550_214;

    const ID_UP_TF32: u64 = 550_220;
    const ID_UP_TU32: u64 = 550_221;
    const ID_UP_TI32: u64 = 550_222;
    const ID_UP_TF16: u64 = 550_223;
    const ID_UP_TU8: u64 = 550_224;

    const ID_UP_BF32: u64 = 550_230;
    const ID_UP_BU32: u64 = 550_231;
    const ID_UP_BI32: u64 = 550_232;
    const ID_UP_BF16: u64 = 550_233;
    const ID_UP_BU8: u64 = 550_234;

    const ID_RB_TF32: u64 = 550_240;
    const ID_RB_TU32: u64 = 550_241;
    const ID_RB_TI32: u64 = 550_242;
    const ID_RB_TF16: u64 = 550_243;
    const ID_RB_TU8: u64 = 550_244;

    const ID_RB_BF32: u64 = 550_250;
    const ID_RB_BU32: u64 = 550_251;
    const ID_RB_BI32: u64 = 550_252;
    const ID_RB_BF16: u64 = 550_253;
    const ID_RB_BU8: u64 = 550_254;

    let all_ids = [
        ID_TEX_F32, ID_TEX_U32, ID_TEX_I32, ID_TEX_F16, ID_TEX_U8, ID_BUF_F32, ID_BUF_U32,
        ID_BUF_I32, ID_BUF_F16, ID_BUF_U8, ID_UP_TF32, ID_UP_TU32, ID_UP_TI32, ID_UP_TF16,
        ID_UP_TU8, ID_UP_BF32, ID_UP_BU32, ID_UP_BI32, ID_UP_BF16, ID_UP_BU8, ID_RB_TF32,
        ID_RB_TU32, ID_RB_TI32, ID_RB_TF16, ID_RB_TU8, ID_RB_BF32, ID_RB_BU32, ID_RB_BI32,
        ID_RB_BF16, ID_RB_BU8,
    ];

    let tex_rb_bytes = (pitch * H as usize) as u64;
    let buf4_bytes = (N * 4) as u64;
    let buf8_bytes = (N * 8) as u64;

    let resources = vec![
        make_tex2d_spec(ID_TEX_F32, W, H, 1, DXGI_FORMAT_R32_FLOAT, false),
        make_tex2d_spec(ID_TEX_U32, W, H, 1, DXGI_FORMAT_R32_UINT, false),
        make_tex2d_spec(ID_TEX_I32, W, H, 1, DXGI_FORMAT_R32_SINT, false),
        make_tex2d_spec(ID_TEX_F16, W, H, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, false),
        make_tex2d_spec(ID_TEX_U8, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false),
        make_buffer_spec(ID_BUF_F32, buf4_bytes, false, false),
        make_buffer_spec(ID_BUF_U32, buf4_bytes, false, false),
        make_buffer_spec(ID_BUF_I32, buf4_bytes, false, false),
        make_buffer_spec(ID_BUF_F16, buf8_bytes, false, false),
        make_buffer_spec(ID_BUF_U8, buf4_bytes, false, false),
        make_buffer_spec(ID_UP_TF32, tex_rb_bytes, true, false),
        make_buffer_spec(ID_UP_TU32, tex_rb_bytes, true, false),
        make_buffer_spec(ID_UP_TI32, tex_rb_bytes, true, false),
        make_buffer_spec(ID_UP_TF16, tex_rb_bytes, true, false),
        make_buffer_spec(ID_UP_TU8, tex_rb_bytes, true, false),
        make_buffer_spec(ID_UP_BF32, buf4_bytes, true, false),
        make_buffer_spec(ID_UP_BU32, buf4_bytes, true, false),
        make_buffer_spec(ID_UP_BI32, buf4_bytes, true, false),
        make_buffer_spec(ID_UP_BF16, buf8_bytes, true, false),
        make_buffer_spec(ID_UP_BU8, buf4_bytes, true, false),
        make_buffer_spec(ID_RB_TF32, tex_rb_bytes, false, true),
        make_buffer_spec(ID_RB_TU32, tex_rb_bytes, false, true),
        make_buffer_spec(ID_RB_TI32, tex_rb_bytes, false, true),
        make_buffer_spec(ID_RB_TF16, tex_rb_bytes, false, true),
        make_buffer_spec(ID_RB_TU8, tex_rb_bytes, false, true),
        make_buffer_spec(ID_RB_BF32, buf4_bytes, false, true),
        make_buffer_spec(ID_RB_BU32, buf4_bytes, false, true),
        make_buffer_spec(ID_RB_BI32, buf4_bytes, false, true),
        make_buffer_spec(ID_RB_BF16, buf8_bytes, false, true),
        make_buffer_spec(ID_RB_BU8, buf4_bytes, false, true),
    ];

    let k_img = binding_kind_code(DxbcBindingKind::StorageImage);
    let k_tbuf = binding_kind_code(DxbcBindingKind::TexelBufferUav);

    let slots = vec![
        storage_img_2d_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_img, 0, 0),
            ID_TEX_F32,
        ),
        storage_img_2d_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_img, 1, 0),
            ID_TEX_U32,
        ),
        storage_img_2d_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_img, 2, 0),
            ID_TEX_I32,
        ),
        storage_img_2d_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_img, 3, 0),
            ID_TEX_F16,
        ),
        storage_img_2d_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_img, 4, 0),
            ID_TEX_U8,
        ),
        texel_buf_uav_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_tbuf, 5, 0),
            ID_BUF_F32,
            DXGI_FORMAT_R32_FLOAT,
            buf4_bytes,
        ),
        texel_buf_uav_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_tbuf, 6, 0),
            ID_BUF_U32,
            DXGI_FORMAT_R32_UINT,
            buf4_bytes,
        ),
        texel_buf_uav_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_tbuf, 7, 0),
            ID_BUF_I32,
            DXGI_FORMAT_R32_SINT,
            buf4_bytes,
        ),
        texel_buf_uav_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_tbuf, 8, 0),
            ID_BUF_F16,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            buf8_bytes,
        ),
        texel_buf_uav_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_tbuf, 9, 0),
            ID_BUF_U8,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            buf4_bytes,
        ),
    ];

    let cmp_psos = vec![D3d12ExecComputePsoSpec {
        id: 550_200,
        cs_spirv: cs_spv,
        bindings: cs_b,
    }];

    let mut cmds = Vec::new();
    for (tex_id, up_id) in [
        (ID_TEX_F32, ID_UP_TF32),
        (ID_TEX_U32, ID_UP_TU32),
        (ID_TEX_I32, ID_UP_TI32),
        (ID_TEX_F16, ID_UP_TF16),
        (ID_TEX_U8, ID_UP_TU8),
    ] {
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: tex_id,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: up_id,
            src_offset: 0,
            row_pitch: D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
            width: W,
            height: H,
            depth: 1,
        });
    }
    for (buf_id, up_id, len) in [
        (ID_BUF_F32, ID_UP_BF32, buf4_bytes),
        (ID_BUF_U32, ID_UP_BU32, buf4_bytes),
        (ID_BUF_I32, ID_UP_BI32, buf4_bytes),
        (ID_BUF_F16, ID_UP_BF16, buf8_bytes),
        (ID_BUF_U8, ID_UP_BU8, buf4_bytes),
    ] {
        cmds.push(D3d12ExecCommand::CopyBufferRegion {
            dst_id: buf_id,
            dst_offset: 0,
            src_id: up_id,
            src_offset: 0,
            num_bytes: len,
        });
    }
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: 550_200,
        bindings: slots,
        x: 1,
        y: 1,
        z: 1,
    });
    for (tex_id, rb_id) in [
        (ID_TEX_F32, ID_RB_TF32),
        (ID_TEX_U32, ID_RB_TU32),
        (ID_TEX_I32, ID_RB_TI32),
        (ID_TEX_F16, ID_RB_TF16),
        (ID_TEX_U8, ID_RB_TU8),
    ] {
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch: D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
            width: W,
            height: H,
            src_tex_id: tex_id,
            src_mip: 0,
            src_array_slice: 0,
        });
    }
    for (buf_id, rb_id, len) in [
        (ID_BUF_F32, ID_RB_BF32, buf4_bytes),
        (ID_BUF_U32, ID_RB_BU32, buf4_bytes),
        (ID_BUF_I32, ID_RB_BI32, buf4_bytes),
        (ID_BUF_F16, ID_RB_BF16, buf8_bytes),
        (ID_BUF_U8, ID_RB_BU8, buf4_bytes),
    ] {
        cmds.push(D3d12ExecCommand::CopyBufferRegion {
            dst_id: rb_id,
            dst_offset: 0,
            src_id: buf_id,
            src_offset: 0,
            num_bytes: len,
        });
    }

    let uploads: [(u64, &[u8]); 10] = [
        (ID_UP_TF32, &init_tex_f32),
        (ID_UP_TU32, &init_tex_u32),
        (ID_UP_TI32, &init_tex_i32),
        (ID_UP_TF16, &init_tex_f16),
        (ID_UP_TU8, &init_tex_u8),
        (ID_UP_BF32, &init_buf_f32),
        (ID_UP_BU32, &init_buf_u32),
        (ID_UP_BI32, &init_buf_i32),
        (ID_UP_BF16, &init_buf_f16),
        (ID_UP_BU8, &init_buf_u8),
    ];
    let readbacks = vec![
        (ID_RB_TF32, tex_rb_bytes as usize),
        (ID_RB_TU32, tex_rb_bytes as usize),
        (ID_RB_TI32, tex_rb_bytes as usize),
        (ID_RB_TF16, tex_rb_bytes as usize),
        (ID_RB_TU8, tex_rb_bytes as usize),
        (ID_RB_BF32, buf4_bytes as usize),
        (ID_RB_BU32, buf4_bytes as usize),
        (ID_RB_BI32, buf4_bytes as usize),
        (ID_RB_BF16, buf8_bytes as usize),
        (ID_RB_BU8, buf4_bytes as usize),
    ];

    let res = exec
        .execute_batch(
            &resources,
            &uploads,
            &readbacks,
            &[],
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("execute_batch typed_uav_rmw");

    // Verify RWTexture2D read-modify-write across all 5 formats.
    let rb_tf32 = find_rb(&res.readback_buffers, ID_RB_TF32);
    let rb_tu32 = find_rb(&res.readback_buffers, ID_RB_TU32);
    let rb_ti32 = find_rb(&res.readback_buffers, ID_RB_TI32);
    let rb_tf16 = find_rb(&res.readback_buffers, ID_RB_TF16);
    let rb_tu8 = find_rb(&res.readback_buffers, ID_RB_TU8);

    for i in 0..N {
        let x = i & 3;
        let y = i >> 2;
        let o4 = y * pitch + x * 4;
        let o8 = y * pitch + x * 8;

        let got_f = f32::from_le_bytes(rb_tf32[o4..o4 + 4].try_into().unwrap());
        assert!(
            (got_f - exp_tex_f32[i]).abs() <= 1e-5,
            "{dev_name} RWTexture2D<R32_FLOAT>[{x},{y}]: got={got_f} exp={}",
            exp_tex_f32[i]
        );

        let got_u = u32::from_le_bytes(rb_tu32[o4..o4 + 4].try_into().unwrap());
        assert_eq!(
            got_u, exp_tex_u32[i],
            "{dev_name} RWTexture2D<R32_UINT>[{x},{y}]"
        );

        let got_s = i32::from_le_bytes(rb_ti32[o4..o4 + 4].try_into().unwrap());
        assert_eq!(
            got_s, exp_tex_i32[i],
            "{dev_name} RWTexture2D<R32_SINT>[{x},{y}]"
        );

        let got_f16 = [
            f16_bits_to_f32(u16::from_le_bytes([rb_tf16[o8], rb_tf16[o8 + 1]])),
            f16_bits_to_f32(u16::from_le_bytes([rb_tf16[o8 + 2], rb_tf16[o8 + 3]])),
            f16_bits_to_f32(u16::from_le_bytes([rb_tf16[o8 + 4], rb_tf16[o8 + 5]])),
            f16_bits_to_f32(u16::from_le_bytes([rb_tf16[o8 + 6], rb_tf16[o8 + 7]])),
        ];
        assert_vec4_near(
            got_f16,
            exp_tex_f16[i],
            1e-3,
            &format!("{dev_name} RWTexture2D<R16G16B16A16_FLOAT>[{x},{y}]"),
        );

        let got_u8 = [rb_tu8[o4], rb_tu8[o4 + 1], rb_tu8[o4 + 2], rb_tu8[o4 + 3]];
        for c in 0..4 {
            assert!(
                (got_u8[c] as i32 - exp_tex_u8[i][c] as i32).abs() <= 1,
                "{dev_name} RWTexture2D<R8G8B8A8_UNORM>[{x},{y}] c={c}: got={got_u8:?} exp={:?}",
                exp_tex_u8[i]
            );
        }
    }

    // Verify RWBuffer read-modify-write across all 5 formats.
    let got_bf32 = bytes_to_f32_vec(find_rb(&res.readback_buffers, ID_RB_BF32));
    let got_bu32 = bytes_to_u32_vec(find_rb(&res.readback_buffers, ID_RB_BU32));
    let got_bi32 = bytes_to_i32_vec(find_rb(&res.readback_buffers, ID_RB_BI32));
    let rb_bf16 = find_rb(&res.readback_buffers, ID_RB_BF16);
    let rb_bu8 = find_rb(&res.readback_buffers, ID_RB_BU8);

    for i in 0..N {
        assert!(
            (got_bf32[i] - exp_buf_f32[i]).abs() <= 1e-5,
            "{dev_name} RWBuffer<R32_FLOAT>[{i}]: got={} exp={}",
            got_bf32[i],
            exp_buf_f32[i]
        );
        assert_eq!(
            got_bu32[i], exp_buf_u32[i],
            "{dev_name} RWBuffer<R32_UINT>[{i}]"
        );
        assert_eq!(
            got_bi32[i], exp_buf_i32[i],
            "{dev_name} RWBuffer<R32_SINT>[{i}]"
        );

        let o8 = i * 8;
        let got_f16 = [
            f16_bits_to_f32(u16::from_le_bytes([rb_bf16[o8], rb_bf16[o8 + 1]])),
            f16_bits_to_f32(u16::from_le_bytes([rb_bf16[o8 + 2], rb_bf16[o8 + 3]])),
            f16_bits_to_f32(u16::from_le_bytes([rb_bf16[o8 + 4], rb_bf16[o8 + 5]])),
            f16_bits_to_f32(u16::from_le_bytes([rb_bf16[o8 + 6], rb_bf16[o8 + 7]])),
        ];
        assert_vec4_near(
            got_f16,
            exp_buf_f16[i],
            1e-3,
            &format!("{dev_name} RWBuffer<R16G16B16A16_FLOAT>[{i}]"),
        );

        let o4 = i * 4;
        let got_u8 = [rb_bu8[o4], rb_bu8[o4 + 1], rb_bu8[o4 + 2], rb_bu8[o4 + 3]];
        for c in 0..4 {
            assert!(
                (got_u8[c] as i32 - exp_buf_u8[i][c] as i32).abs() <= 1,
                "{dev_name} RWBuffer<R8G8B8A8_UNORM>[{i}] c={c}: got={got_u8:?} exp={:?}",
                exp_buf_u8[i]
            );
        }
    }

    eprintln!(
        "[entry550::typed_uav_rmw] PASS on `{dev_name}`: RWTexture2D + RWBuffer exact across all 5 formats (160 values)"
    );

    assert_zero_leaks(&mut exec, &all_ids);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
