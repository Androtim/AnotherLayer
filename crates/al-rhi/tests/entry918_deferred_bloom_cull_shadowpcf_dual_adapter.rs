//! Entry #918: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **3-MRT Deferred PBR G-Buffer -> Lighting
//!    (`entry918_deferred_pbr_gbuffer_lighting_dual_adapter`):**
//!    - Pass 1 writes `R8G8B8A8_UNORM` albedo + `R16G16B16A16_SNORM` signed world-space normal +
//!      `D32_FLOAT` depth for three distinct surfaces (specular-peak face, diffuse lit face, and
//!      back-facing ambient-only face with negative SNORM normal components).
//!    - Pass 2 transitions all three targets to `PIXEL_SHADER_RESOURCE` (`D32_FLOAT` viewed as
//!      `R32_FLOAT` SRV) and computes directional diffuse + Blinn-Phong specular + depth-attenuated
//!      PBR shading plus depth-classified sky background.
//!    - Readback verifies all `4096/4096` pixels cleanly separate specular, lit diffuse, ambient,
//!      and sky background regions against the CPU reference, plus strict zero-leak teardown.
//!
//! 2. **HDR Emissive Separable Compute Bloom + Tone-Map
//!    (`entry918_hdr_separable_compute_bloom_tonemap_dual_adapter`):**
//!    - Graphics Pass 0 renders a bright HDR (`> 2.0` float) emissive core and a sub-threshold
//!      mid-tone control patch into a `64x64` `R16G16B16A16_FLOAT` render target.
//!    - Compute Pass 1 extracts values above threshold (`1.0`) into a `RWTexture2D<float4>` bloom
//!      buffer, Compute Pass 2 runs a 9-tap horizontal Gaussian blur, and Compute Pass 3 runs a
//!      9-tap vertical Gaussian blur.
//!    - Graphics Pass 4 composites HDR + bloom with Reinhard tone-mapping into `R8G8B8A8_UNORM`.
//!    - Readback verifies finite float16 bloom texels (zero NaN/Inf), monotonic bloom halo spread
//!      in horizontal/vertical/diagonal directions, zero bloom on the sub-threshold patch, smooth
//!      HDR rolloff on the emissive core, and all `4096/4096` pixels matching the CPU reference,
//!      plus strict zero-leak teardown.
//!
//! 3. **GPU Frustum Culling -> `ExecuteIndirect` Multi-Object Draw
//!    (`entry918_gpu_frustum_cull_execute_indirect_dual_adapter`):**
//!    - Uploads 16 world objects (8 inside the `[-1, 1]^2` frustum at non-contiguous indices, 8
//!      outside).
//!    - Compute Pass 1 tests all 16 objects in parallel, compacts the 8 visible transforms via
//!      `InterlockedAdd` into a compacted output buffer, and populates `D3D12_DRAW_ARGUMENTS`
//!      (`vertex_count = 6`, `instance_count = 8`, `first_vertex = 0`, `first_instance = 0`).
//!    - Graphics Pass 2 renders ONLY the 8 visible tiles in a single `DrawIndirect` call.
//!    - Readback verifies indirect args `[6, 8, 0, 0]`, exact set of 8 compacted visible object
//!      IDs, and all `4096/4096` pixels showing all 8 visible tiles and zero culled tiles, plus
//!      strict zero-leak teardown.
//!
//! 4. **Depth-Biased Shadow Map -> `SampleCmpLevelZero` PCF Pass
//!    (`entry918_shadow_map_depth_bias_pcf_dual_adapter`):**
//!    - Pass 1 renders a sloped receiver plane and a closer center occluder quad into a `64x64`
//!      `D32_FLOAT` shadow map with `depth_bias = 2` and `slope_scaled_depth_bias = 1.5`.
//!    - Pass 2 transitions the shadow map to `R32_FLOAT` SRV and shades a `128x128` receiver
//!      plane using `SamplerComparisonState` (`COMPARISON_MIN_MAG_MIP_LINEAR`,
//!      `COMPARISON_FUNC_LESS_EQUAL`) via `SampleCmpLevelZero`.
//!    - Readback verifies crisp umbra interior, smooth bilinear PCF penumbra edges on all four
//!      sides, and acne-free lit exterior across `16384/16384` pixels, plus strict zero-leak
//!      teardown.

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
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R16G16B16A16_SNORM: u32 = 13;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_LESS_EQUAL: u32 = 4;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;

const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR: u32 = 0x95;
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
    let dir = std::env::temp_dir().join(format!("al_entry918_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry918 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry918] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry918 skip] {label}: executor init failed ({e:?})");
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

fn max_rgba_diff(a: [u8; 4], b: [u8; 4]) -> u8 {
    a[0].abs_diff(b[0])
        .max(a[1].abs_diff(b[1]))
        .max(a[2].abs_diff(b[2]))
        .max(a[3].abs_diff(b[3]))
}

fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn u32s_to_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x3FF);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3FF) << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

fn unorm8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn point_clamp_sampler() -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
        filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: 0,
        border_color: 0,
        custom_border_rgba: None,
        min_lod: 0.0,
        max_lod: 1000.0,
    }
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
        "[entry918 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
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

const FULLSCREEN_TRI_VS_HLSL: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

VsOut main(uint vid : SV_VertexID) {
    float2 uv = float2((vid == 1u) ? 2.0 : 0.0, (vid == 2u) ? 2.0 : 0.0);
    VsOut o;
    o.uv = uv;
    o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return o;
}
"#;

fn push_pixel_quad_pos_col_norm(
    out: &mut Vec<f32>,
    dims: [u32; 2],
    rect: [u32; 4],
    z: f32,
    albedo: [f32; 4],
    normal: [f32; 4],
) {
    let [w, h] = dims;
    let [x0, y0, x1, y1] = rect;
    let ndc_x0 = (x0 as f32 / w as f32) * 2.0 - 1.0;
    let ndc_x1 = (x1 as f32 / w as f32) * 2.0 - 1.0;
    let ndc_y0 = 1.0 - (y0 as f32 / h as f32) * 2.0;
    let ndc_y1 = 1.0 - (y1 as f32 / h as f32) * 2.0;
    let verts = [
        [ndc_x0, ndc_y0, z, 1.0],
        [ndc_x1, ndc_y0, z, 1.0],
        [ndc_x1, ndc_y1, z, 1.0],
        [ndc_x0, ndc_y0, z, 1.0],
        [ndc_x1, ndc_y1, z, 1.0],
        [ndc_x0, ndc_y1, z, 1.0],
    ];
    for pos in verts {
        out.extend_from_slice(&pos);
        out.extend_from_slice(&albedo);
        out.extend_from_slice(&normal);
    }
}

// ============================================================================
// Test 1: 3-MRT Deferred PBR G-Buffer -> Lighting
// ============================================================================

const DEFERRED_GBUF_VS_HLSL: &str = r#"
struct VsIn {
    float4 pos    : POSITION;
    float4 albedo : COLOR0;
    float4 normal : NORMAL0;
};

struct VsOut {
    float4 pos    : SV_Position;
    float4 albedo : COLOR0;
    float4 normal : NORMAL0;
};

VsOut main(VsIn inp) {
    VsOut o;
    o.pos = inp.pos;
    o.albedo = inp.albedo;
    o.normal = inp.normal;
    return o;
}
"#;

const DEFERRED_GBUF_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos    : SV_Position;
    float4 albedo : COLOR0;
    float4 normal : NORMAL0;
};

struct PsOut {
    float4 albedo : SV_Target0;
    float4 normal : SV_Target1;
};

PsOut main(PsIn inp) {
    PsOut o;
    o.albedo = inp.albedo;
    o.normal = float4(normalize(inp.normal.xyz), 1.0);
    return o;
}
"#;

const DEFERRED_LIGHTING_PS_HLSL: &str = r#"
Texture2D<float4> gAlbedo : register(t0);
Texture2D<float4> gNormal : register(t1);
Texture2D<float>  gDepth  : register(t2);
SamplerState      gPoint  : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 main(PsIn inp) : SV_Target0 {
    float depth = gDepth.SampleLevel(gPoint, inp.uv, 0.0);
    if (depth >= 0.999) {
        return float4(0.08, 0.12, 0.20, 1.0);
    }
    float4 alb = gAlbedo.SampleLevel(gPoint, inp.uv, 0.0);
    float3 n = normalize(gNormal.SampleLevel(gPoint, inp.uv, 0.0).xyz);
    float3 l = normalize(float3(0.0, 0.6, 0.8));
    float3 v = float3(0.0, 0.0, 1.0);
    float3 h = normalize(l + v);

    float ndotl = max(dot(n, l), 0.0);
    float ndoth = max(dot(n, h), 0.0);
    float spec = (ndotl > 0.0) ? pow(ndoth, 32.0) * 0.55 * alb.a : 0.0;
    float depth_atten = 1.0 - depth * 0.20;

    float3 ambient = alb.rgb * 0.18;
    float3 diffuse = alb.rgb * ndotl * 0.72;
    float3 color = (ambient + diffuse + float3(spec, spec, spec)) * depth_atten;
    return float4(saturate(color), 1.0);
}
"#;

fn cpu_deferred_shade(albedo: [f32; 4], normal: [f32; 3], depth: f32) -> [u8; 4] {
    let n_len = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
    let n = [normal[0] / n_len, normal[1] / n_len, normal[2] / n_len];
    let l = [0.0f32, 0.6, 0.8];
    let h_raw = [0.0f32, 0.6, 1.8];
    let h_len = (h_raw[0] * h_raw[0] + h_raw[1] * h_raw[1] + h_raw[2] * h_raw[2]).sqrt();
    let h = [h_raw[0] / h_len, h_raw[1] / h_len, h_raw[2] / h_len];

    let ndotl = (n[0] * l[0] + n[1] * l[1] + n[2] * l[2]).max(0.0);
    let ndoth = (n[0] * h[0] + n[1] * h[1] + n[2] * h[2]).max(0.0);
    let spec = if ndotl > 0.0 {
        ndoth.powf(32.0) * 0.55 * albedo[3]
    } else {
        0.0
    };
    let atten = 1.0 - depth * 0.20;
    let r = ((albedo[0] * 0.18 + albedo[0] * ndotl * 0.72 + spec) * atten).clamp(0.0, 1.0);
    let g = ((albedo[1] * 0.18 + albedo[1] * ndotl * 0.72 + spec) * atten).clamp(0.0, 1.0);
    let b = ((albedo[2] * 0.18 + albedo[2] * ndotl * 0.72 + spec) * atten).clamp(0.0, 1.0);
    [unorm8(r), unorm8(g), unorm8(b), 255]
}

#[test]
fn entry918_deferred_pbr_gbuffer_lighting_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "deferred_pbr_gbuffer_lighting";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (PITCH * H) as usize;

    // 3 distinct faces: specular-peak, diffuse lit, and back-facing ambient (negative SNORM normal).
    let spec_albedo = [0.70f32, 0.30, 0.20, 1.0];
    let spec_norm = [0.0f32, 0.316_227_76, 0.948_683_3, 1.0]; // aligned with half-vector H
    let spec_depth = 0.25f32;

    let diff_albedo = [0.20f32, 0.75, 0.35, 1.0];
    let diff_norm = [0.5f32, 0.5, 0.707_106_77, 1.0]; // strong diffuse, negligible specular
    let diff_depth = 0.50f32;

    let amb_albedo = [0.25f32, 0.45, 0.85, 1.0];
    let amb_norm = [0.0f32, -0.8, -0.6, 1.0]; // negative signed normal -> ambient only
    let amb_depth = 0.75f32;

    let mut verts = Vec::with_capacity(18 * 12);
    push_pixel_quad_pos_col_norm(
        &mut verts,
        [W, H],
        [4, 4, 28, 28],
        spec_depth,
        spec_albedo,
        spec_norm,
    );
    push_pixel_quad_pos_col_norm(
        &mut verts,
        [W, H],
        [36, 4, 60, 28],
        diff_depth,
        diff_albedo,
        diff_norm,
    );
    push_pixel_quad_pos_col_norm(
        &mut verts,
        [W, H],
        [4, 36, 28, 60],
        amb_depth,
        amb_albedo,
        amb_norm,
    );
    let vb_bytes = f32s_to_bytes(&verts);

    const BUF_VB: u64 = 918_1001;
    const TEX_ALBEDO: u64 = 918_1002;
    const TEX_NORMAL: u64 = 918_1003;
    const TEX_DEPTH: u64 = 918_1004;
    const TEX_OUT: u64 = 918_1005;
    const BUF_RB: u64 = 918_1006;
    const PSO_GBUF: u64 = 918_1101;
    const PSO_LIGHT: u64 = 918_1102;

    let (gbuf_vs_spv, gbuf_vs_b) = compile_hlsl_stage(
        "entry918_t1_gbuf_vs.hlsl",
        DEFERRED_GBUF_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (gbuf_ps_spv, gbuf_ps_b) = compile_hlsl_stage(
        "entry918_t1_gbuf_ps.hlsl",
        DEFERRED_GBUF_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (light_vs_spv, light_vs_b) = compile_hlsl_stage(
        "entry918_t1_light_vs.hlsl",
        FULLSCREEN_TRI_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (light_ps_spv, light_ps_b) = compile_hlsl_stage(
        "entry918_t1_light_ps.hlsl",
        DEFERRED_LIGHTING_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_albedo = find_binding(&light_ps_b, &[1], 0);
    let b_normal = find_binding(&light_ps_b, &[1], 1);
    let b_depth = find_binding(&light_ps_b, &[1], 2);
    let b_point = find_binding(&light_ps_b, &[3], 0);

    let resources = [
        make_buffer_spec(BUF_VB, vb_bytes.len() as u64, true, false),
        make_tex2d_spec(TEX_ALBEDO, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(
            TEX_NORMAL,
            W,
            H,
            1,
            DXGI_FORMAT_R16G16B16A16_SNORM,
            false,
            true,
        ),
        make_tex2d_spec(TEX_DEPTH, W, H, 1, DXGI_FORMAT_D32_FLOAT, true, false),
        make_tex2d_spec(TEX_OUT, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB, RB_BYTES as u64, false, true),
    ];

    let mut pso_gbuf = base_gfx_pso(
        PSO_GBUF,
        gbuf_vs_spv,
        Some(gbuf_ps_spv),
        merge_bindings(&[&gbuf_vs_b, &gbuf_ps_b]),
        vec![
            ("POSITION".to_string(), 0, 0),
            ("COLOR".to_string(), 0, 1),
            ("NORMAL".to_string(), 0, 2),
        ],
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
                semantic_name: "COLOR".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 16,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "NORMAL".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 32,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        &[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16B16A16_SNORM],
        DXGI_FORMAT_D32_FLOAT,
    );
    pso_gbuf.depth_enable = true;
    pso_gbuf.depth_write = true;
    pso_gbuf.depth_func = D3D12_COMPARISON_FUNC_LESS;

    let pso_light = base_gfx_pso(
        PSO_LIGHT,
        light_vs_spv,
        Some(light_ps_spv),
        merge_bindings(&[&light_vs_b, &light_ps_b]),
        Vec::new(),
        Vec::new(),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );

    let cmds = vec![
        // Pass 1: 3-MRT G-Buffer (Albedo + SNORM Normal + D32_FLOAT Depth)
        barrier_cmd(
            TEX_ALBEDO,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        barrier_cmd(
            TEX_NORMAL,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        barrier_cmd(
            TEX_DEPTH,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_ALBEDO,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_NORMAL,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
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
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![
                D3d12ExecRenderTarget::mip(TEX_ALBEDO, 0),
                D3d12ExecRenderTarget::mip(TEX_NORMAL, 0),
            ],
            dsv: Some(D3d12ExecRenderTarget::mip(TEX_DEPTH, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_VB, 0, 48)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GBUF,
            bindings: Vec::new(),
            vertex_count: 18,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Transition all 3 G-Buffer targets to SRVs for Pass 2 lighting
        barrier_cmd(
            TEX_ALBEDO,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_NORMAL,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_DEPTH,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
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
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_OUT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_LIGHT,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_albedo.spirv_binding,
                    kind: b_albedo.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_ALBEDO, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_normal.spirv_binding,
                    kind: b_normal.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_NORMAL, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_depth.spirv_binding,
                    kind: b_depth.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: TEX_DEPTH,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R32_FLOAT,
                        view_dimension: 4,
                        shader_4_component_mapping: 0x1688,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_point.spirv_binding,
                    kind: b_point.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: point_clamp_sampler(),
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_OUT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: TEX_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[(BUF_VB, vb_bytes.as_slice())],
            &[(BUF_RB, RB_BYTES)],
            &[pso_gbuf, pso_light],
            &[],
            &cmds,
            None,
        )
        .expect("deferred PBR G-Buffer lighting batch failed");

    let rb = find_rb(&res.readback_buffers, BUF_RB);
    let exp_spec = cpu_deferred_shade(
        spec_albedo,
        [spec_norm[0], spec_norm[1], spec_norm[2]],
        spec_depth,
    );
    let exp_diff = cpu_deferred_shade(
        diff_albedo,
        [diff_norm[0], diff_norm[1], diff_norm[2]],
        diff_depth,
    );
    let exp_amb = cpu_deferred_shade(
        amb_albedo,
        [amb_norm[0], amb_norm[1], amb_norm[2]],
        amb_depth,
    );
    let exp_bg = [unorm8(0.08), unorm8(0.12), unorm8(0.20), 255];

    let mut max_diff = 0u8;
    for y in 0..H {
        for x in 0..W {
            let got = read_rgba8(rb, PITCH, x, y);
            let exp = if (4..28).contains(&x) && (4..28).contains(&y) {
                exp_spec
            } else if (36..60).contains(&x) && (4..28).contains(&y) {
                exp_diff
            } else if (4..28).contains(&x) && (36..60).contains(&y) {
                exp_amb
            } else {
                exp_bg
            };
            let d = max_rgba_diff(got, exp);
            max_diff = max_diff.max(d);
            assert!(
                d <= 2,
                "[entry918 t1] adapter=`{}` ({x},{y}) got={got:?} expected={exp:?} diff={d}",
                caps.device_name,
            );
        }
    }

    let px_spec = read_rgba8(rb, PITCH, 16, 16);
    let px_diff = read_rgba8(rb, PITCH, 48, 16);
    let px_amb = read_rgba8(rb, PITCH, 16, 48);
    let px_bg = read_rgba8(rb, PITCH, 48, 48);
    // Specular peak face must be much brighter than diffuse/ambient and carry white highlight lift.
    assert!(px_spec[0] > 210 && px_spec[1] > 140 && px_spec[2] > 120);
    // Diffuse lit face must be clearly green-lit and brighter than ambient.
    assert!(px_diff[1] > 130 && px_diff[1] > px_diff[0] + 80);
    // Back-facing ambient face (negative SNORM normal) must stay dim ambient blue.
    assert!(px_amb[2] < 45 && px_amb[2] > px_amb[0] + 15);
    // Sky background classified via D32_FLOAT -> R32_FLOAT depth SRV.
    assert!(max_rgba_diff(px_bg, exp_bg) <= 1);

    eprintln!(
        "[entry918 PASS] {label} on `{}`: pixels={}/{}, max_diff={max_diff}, spec={px_spec:?} diff={px_diff:?} amb={px_amb:?} bg={px_bg:?}",
        caps.device_name,
        W * H,
        W * H,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[BUF_VB, TEX_ALBEDO, TEX_NORMAL, TEX_DEPTH, TEX_OUT, BUF_RB],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: HDR Emissive Separable Compute Bloom + Tone-Map
// ============================================================================

const HDR_SCENE_VS_HLSL: &str = r#"
struct VsIn {
    float4 pos : POSITION;
    float4 col : COLOR0;
};

struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

VsOut main(VsIn inp) {
    VsOut o;
    o.pos = inp.pos;
    o.col = inp.col;
    return o;
}
"#;

const HDR_SCENE_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

float4 main(PsIn inp) : SV_Target0 {
    return inp.col;
}
"#;

const BLOOM_THRESHOLD_CS_HLSL: &str = r#"
Texture2D<float4>   gHdr      : register(t0);
RWTexture2D<float4> gBloomOut : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= 64u || gid.y >= 64u) {
        return;
    }
    float4 c = gHdr.Load(int3(gid.xy, 0));
    float3 bright = max(c.rgb - float3(1.0, 1.0, 1.0), float3(0.0, 0.0, 0.0));
    gBloomOut[gid.xy] = float4(bright, 1.0);
}
"#;

const BLOOM_BLUR_H_CS_HLSL: &str = r#"
Texture2D<float4>   gBloomIn  : register(t0);
RWTexture2D<float4> gBloomOut : register(u0);

static const float WEIGHTS[9] = { 0.05, 0.09, 0.12, 0.15, 0.18, 0.15, 0.12, 0.09, 0.05 };

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= 64u || gid.y >= 64u) {
        return;
    }
    float3 acc = float3(0.0, 0.0, 0.0);
    [unroll]
    for (int i = -4; i <= 4; ++i) {
        int sx = clamp(int(gid.x) + i, 0, 63);
        acc += gBloomIn.Load(int3(sx, int(gid.y), 0)).rgb * WEIGHTS[i + 4];
    }
    gBloomOut[gid.xy] = float4(acc, 1.0);
}
"#;

const BLOOM_BLUR_V_CS_HLSL: &str = r#"
Texture2D<float4>   gBloomIn  : register(t0);
RWTexture2D<float4> gBloomOut : register(u0);

static const float WEIGHTS[9] = { 0.05, 0.09, 0.12, 0.15, 0.18, 0.15, 0.12, 0.09, 0.05 };

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= 64u || gid.y >= 64u) {
        return;
    }
    float3 acc = float3(0.0, 0.0, 0.0);
    [unroll]
    for (int i = -4; i <= 4; ++i) {
        int sy = clamp(int(gid.y) + i, 0, 63);
        acc += gBloomIn.Load(int3(int(gid.x), sy, 0)).rgb * WEIGHTS[i + 4];
    }
    gBloomOut[gid.xy] = float4(acc, 1.0);
}
"#;

const BLOOM_TONEMAP_PS_HLSL: &str = r#"
Texture2D<float4> gHdr   : register(t0);
Texture2D<float4> gBloom : register(t1);
SamplerState      gPoint : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 main(PsIn inp) : SV_Target0 {
    float3 hdr = gHdr.SampleLevel(gPoint, inp.uv, 0.0).rgb;
    float3 bloom = gBloom.SampleLevel(gPoint, inp.uv, 0.0).rgb;
    float3 combined = hdr + bloom * 0.65;
    float3 mapped = combined / (float3(1.0, 1.0, 1.0) + combined);
    return float4(saturate(mapped), 1.0);
}
"#;

fn push_pixel_quad_pos_col(out: &mut Vec<f32>, dims: [u32; 2], rect: [u32; 4], col: [f32; 4]) {
    let [w, h] = dims;
    let [x0, y0, x1, y1] = rect;
    let ndc_x0 = (x0 as f32 / w as f32) * 2.0 - 1.0;
    let ndc_x1 = (x1 as f32 / w as f32) * 2.0 - 1.0;
    let ndc_y0 = 1.0 - (y0 as f32 / h as f32) * 2.0;
    let ndc_y1 = 1.0 - (y1 as f32 / h as f32) * 2.0;
    let verts = [
        [ndc_x0, ndc_y0, 0.0, 1.0],
        [ndc_x1, ndc_y0, 0.0, 1.0],
        [ndc_x1, ndc_y1, 0.0, 1.0],
        [ndc_x0, ndc_y0, 0.0, 1.0],
        [ndc_x1, ndc_y1, 0.0, 1.0],
        [ndc_x0, ndc_y1, 0.0, 1.0],
    ];
    for pos in verts {
        out.extend_from_slice(&pos);
        out.extend_from_slice(&col);
    }
}

#[test]
fn entry918_hdr_separable_compute_bloom_tonemap_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "hdr_separable_compute_bloom_tonemap";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const OUT_PITCH: u32 = aligned_pitch(W * 4);
    const OUT_BYTES: usize = (OUT_PITCH * H) as usize;
    const HDR_PITCH: u32 = aligned_pitch(W * 8);
    const HDR_BYTES: usize = (HDR_PITCH * H) as usize;

    let bg_hdr = [0.10f32, 0.10, 0.10, 1.0];
    let sub_hdr = [0.60f32, 0.60, 0.60, 1.0];
    let core_hdr = [6.0f32, 3.0, 0.8, 1.0];

    let mut verts = Vec::with_capacity(12 * 8);
    push_pixel_quad_pos_col(&mut verts, [W, H], [4, 4, 16, 16], sub_hdr);
    push_pixel_quad_pos_col(&mut verts, [W, H], [26, 26, 38, 38], core_hdr);
    let vb_bytes = f32s_to_bytes(&verts);

    const BUF_VB: u64 = 918_2001;
    const TEX_HDR: u64 = 918_2002;
    const TEX_BLOOM_A: u64 = 918_2003;
    const TEX_BLOOM_B: u64 = 918_2004;
    const TEX_OUT: u64 = 918_2005;
    const BUF_RB_OUT: u64 = 918_2006;
    const BUF_RB_BLOOM: u64 = 918_2007;

    const PSO_HDR_SCENE: u64 = 918_2101;
    const PSO_THRESH: u64 = 918_2102;
    const PSO_BLUR_H: u64 = 918_2103;
    const PSO_BLUR_V: u64 = 918_2104;
    const PSO_TONEMAP: u64 = 918_2105;

    let (scene_vs_spv, scene_vs_b) = compile_hlsl_stage(
        "entry918_t2_scene_vs.hlsl",
        HDR_SCENE_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (scene_ps_spv, scene_ps_b) = compile_hlsl_stage(
        "entry918_t2_scene_ps.hlsl",
        HDR_SCENE_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (thresh_cs_spv, thresh_cs_b) = compile_hlsl_stage(
        "entry918_t2_thresh_cs.hlsl",
        BLOOM_THRESHOLD_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (blur_h_cs_spv, blur_h_cs_b) = compile_hlsl_stage(
        "entry918_t2_blur_h_cs.hlsl",
        BLOOM_BLUR_H_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (blur_v_cs_spv, blur_v_cs_b) = compile_hlsl_stage(
        "entry918_t2_blur_v_cs.hlsl",
        BLOOM_BLUR_V_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (tm_vs_spv, tm_vs_b) = compile_hlsl_stage(
        "entry918_t2_tm_vs.hlsl",
        FULLSCREEN_TRI_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (tm_ps_spv, tm_ps_b) = compile_hlsl_stage(
        "entry918_t2_tm_ps.hlsl",
        BLOOM_TONEMAP_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_th_in = find_binding(&thresh_cs_b, &[1], 0);
    let b_th_out = find_binding(&thresh_cs_b, &[10], 0);
    let b_bh_in = find_binding(&blur_h_cs_b, &[1], 0);
    let b_bh_out = find_binding(&blur_h_cs_b, &[10], 0);
    let b_bv_in = find_binding(&blur_v_cs_b, &[1], 0);
    let b_bv_out = find_binding(&blur_v_cs_b, &[10], 0);
    let b_tm_hdr = find_binding(&tm_ps_b, &[1], 0);
    let b_tm_bloom = find_binding(&tm_ps_b, &[1], 1);
    let b_tm_samp = find_binding(&tm_ps_b, &[3], 0);

    let resources = [
        make_buffer_spec(BUF_VB, vb_bytes.len() as u64, true, false),
        make_tex2d_spec(
            TEX_HDR,
            W,
            H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            true,
        ),
        make_tex2d_spec(
            TEX_BLOOM_A,
            W,
            H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_BLOOM_B,
            W,
            H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(TEX_OUT, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB_OUT, OUT_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_BLOOM, HDR_BYTES as u64, false, true),
    ];

    let pso_scene = base_gfx_pso(
        PSO_HDR_SCENE,
        scene_vs_spv,
        Some(scene_ps_spv),
        merge_bindings(&[&scene_vs_b, &scene_ps_b]),
        vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)],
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
                semantic_name: "COLOR".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 16,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        &[DXGI_FORMAT_R16G16B16A16_FLOAT],
        0,
    );

    let pso_tm = base_gfx_pso(
        PSO_TONEMAP,
        tm_vs_spv,
        Some(tm_ps_spv),
        merge_bindings(&[&tm_vs_b, &tm_ps_b]),
        Vec::new(),
        Vec::new(),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );

    let compute_psos = [
        D3d12ExecComputePsoSpec {
            id: PSO_THRESH,
            cs_spirv: thresh_cs_spv,
            bindings: thresh_cs_b,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_BLUR_H,
            cs_spirv: blur_h_cs_spv,
            bindings: blur_h_cs_b,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_BLUR_V,
            cs_spirv: blur_v_cs_spv,
            bindings: blur_v_cs_b,
        },
    ];

    let cmds = vec![
        // Pass 0: Render HDR scene into R16G16B16A16_FLOAT
        barrier_cmd(
            TEX_HDR,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_HDR,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_hdr,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_HDR, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_VB, 0, 32)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_HDR_SCENE,
            bindings: Vec::new(),
            vertex_count: 12,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Compute Pass 1: Threshold extract (TEX_HDR -> TEX_BLOOM_A)
        barrier_cmd(
            TEX_HDR,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_BLOOM_A,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_THRESH,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_th_in.spirv_binding,
                    kind: b_th_in.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_HDR, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_th_out.spirv_binding,
                    kind: b_th_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: TEX_BLOOM_A,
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
        // Compute Pass 2: Horizontal 9-tap Gaussian blur (TEX_BLOOM_A -> TEX_BLOOM_B)
        barrier_cmd(
            TEX_BLOOM_A,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_BLOOM_B,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_BLUR_H,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_bh_in.spirv_binding,
                    kind: b_bh_in.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_BLOOM_A, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_bh_out.spirv_binding,
                    kind: b_bh_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: TEX_BLOOM_B,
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
        // Compute Pass 3: Vertical 9-tap Gaussian blur (TEX_BLOOM_B -> TEX_BLOOM_A)
        barrier_cmd(
            TEX_BLOOM_B,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_BLOOM_A,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_BLUR_V,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_bv_in.spirv_binding,
                    kind: b_bv_in.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_BLOOM_B, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_bv_out.spirv_binding,
                    kind: b_bv_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: TEX_BLOOM_A,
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
        // Graphics Pass 4: Tone-map HDR + Bloom into R8G8B8A8_UNORM
        barrier_cmd(
            TEX_HDR,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_BLOOM_A,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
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
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_OUT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_TONEMAP,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_tm_hdr.spirv_binding,
                    kind: b_tm_hdr.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_HDR, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_tm_bloom.spirv_binding,
                    kind: b_tm_bloom.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_BLOOM_A, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_tm_samp.spirv_binding,
                    kind: b_tm_samp.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: point_clamp_sampler(),
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Readback both tone-mapped output and float16 bloom map
        barrier_cmd(
            TEX_OUT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_BLOOM_A,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_OUT,
            dst_offset: 0,
            row_pitch: OUT_PITCH,
            width: W,
            height: H,
            src_tex_id: TEX_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_BLOOM,
            dst_offset: 0,
            row_pitch: HDR_PITCH,
            width: W,
            height: H,
            src_tex_id: TEX_BLOOM_A,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[(BUF_VB, vb_bytes.as_slice())],
            &[(BUF_RB_OUT, OUT_BYTES), (BUF_RB_BLOOM, HDR_BYTES)],
            &[pso_scene, pso_tm],
            &compute_psos,
            &cmds,
            None,
        )
        .expect("HDR separable compute bloom + tone-map batch failed");

    // CPU reference simulation of exact 4-pass pipeline
    let w_us = W as usize;
    let h_us = H as usize;
    let mut cpu_hdr = vec![[bg_hdr[0], bg_hdr[1], bg_hdr[2]]; w_us * h_us];
    for y in 0..h_us {
        for x in 0..w_us {
            if (4..16).contains(&x) && (4..16).contains(&y) {
                cpu_hdr[y * w_us + x] = [sub_hdr[0], sub_hdr[1], sub_hdr[2]];
            } else if (26..38).contains(&x) && (26..38).contains(&y) {
                cpu_hdr[y * w_us + x] = [core_hdr[0], core_hdr[1], core_hdr[2]];
            }
        }
    }
    let cpu_thresh: Vec<[f32; 3]> = cpu_hdr
        .iter()
        .map(|c| {
            [
                (c[0] - 1.0).max(0.0),
                (c[1] - 1.0).max(0.0),
                (c[2] - 1.0).max(0.0),
            ]
        })
        .collect();
    let weights = [0.05f32, 0.09, 0.12, 0.15, 0.18, 0.15, 0.12, 0.09, 0.05];
    let mut cpu_blur_h = vec![[0.0f32; 3]; w_us * h_us];
    for y in 0..h_us {
        for x in 0..w_us {
            let mut acc = [0.0f32; 3];
            for (k, &wt) in weights.iter().enumerate() {
                let sx = (x as i32 + k as i32 - 4).clamp(0, (W - 1) as i32) as usize;
                let s = cpu_thresh[y * w_us + sx];
                acc[0] += s[0] * wt;
                acc[1] += s[1] * wt;
                acc[2] += s[2] * wt;
            }
            cpu_blur_h[y * w_us + x] = acc;
        }
    }
    let mut cpu_blur_v = vec![[0.0f32; 3]; w_us * h_us];
    for y in 0..h_us {
        for x in 0..w_us {
            let mut acc = [0.0f32; 3];
            for (k, &wt) in weights.iter().enumerate() {
                let sy = (y as i32 + k as i32 - 4).clamp(0, (H - 1) as i32) as usize;
                let s = cpu_blur_h[sy * w_us + x];
                acc[0] += s[0] * wt;
                acc[1] += s[1] * wt;
                acc[2] += s[2] * wt;
            }
            cpu_blur_v[y * w_us + x] = acc;
        }
    }

    // Verify float16 bloom buffer has zero NaN/Inf and matches CPU bloom
    let rb_bloom = find_rb(&res.readback_buffers, BUF_RB_BLOOM);
    let mut max_bloom_err = 0.0f32;
    for y in 0..H {
        for x in 0..W {
            let off = (y * HDR_PITCH + x * 8) as usize;
            let got = [
                f16_bits_to_f32(u16::from_le_bytes([rb_bloom[off], rb_bloom[off + 1]])),
                f16_bits_to_f32(u16::from_le_bytes([rb_bloom[off + 2], rb_bloom[off + 3]])),
                f16_bits_to_f32(u16::from_le_bytes([rb_bloom[off + 4], rb_bloom[off + 5]])),
                f16_bits_to_f32(u16::from_le_bytes([rb_bloom[off + 6], rb_bloom[off + 7]])),
            ];
            for c in got {
                assert!(
                    c.is_finite(),
                    "[entry918 t2] non-finite float16 bloom texel at ({x},{y}): {got:?}"
                );
            }
            let exp = cpu_blur_v[(y as usize) * w_us + (x as usize)];
            for ch in 0..3 {
                let err = (got[ch] - exp[ch]).abs();
                max_bloom_err = max_bloom_err.max(err);
                assert!(
                    err <= 0.02,
                    "[entry918 t2] bloom mismatch at ({x},{y}) ch={ch}: got={} exp={}",
                    got[ch],
                    exp[ch]
                );
            }
        }
    }

    // Verify all 4096 tone-mapped pixels
    let rb_out = find_rb(&res.readback_buffers, BUF_RB_OUT);
    let mut max_diff = 0u8;
    for y in 0..H {
        for x in 0..W {
            let idx = (y as usize) * w_us + (x as usize);
            let h_col = cpu_hdr[idx];
            let b_col = cpu_blur_v[idx];
            let comb = [
                h_col[0] + b_col[0] * 0.65,
                h_col[1] + b_col[1] * 0.65,
                h_col[2] + b_col[2] * 0.65,
            ];
            let exp = [
                unorm8(comb[0] / (1.0 + comb[0])),
                unorm8(comb[1] / (1.0 + comb[1])),
                unorm8(comb[2] / (1.0 + comb[2])),
                255,
            ];
            let got = read_rgba8(rb_out, OUT_PITCH, x, y);
            let d = max_rgba_diff(got, exp);
            max_diff = max_diff.max(d);
            assert!(
                d <= 2,
                "[entry918 t2] adapter=`{}` ({x},{y}) got={got:?} expected={exp:?} diff={d}",
                caps.device_name,
            );
        }
    }

    // Explicit semantic checks: HDR core rolloff, monotonic bloom halo, zero sub-threshold bleed
    let px_core = read_rgba8(rb_out, OUT_PITCH, 32, 32);
    let px_bg = read_rgba8(rb_out, OUT_PITCH, 60, 60);
    let px_sub_border = read_rgba8(rb_out, OUT_PITCH, 16, 10);
    assert!(
        px_core[0] > px_core[1] && px_core[1] > px_core[2] && px_core[0] < 245,
        "expected smooth HDR rolloff on core, got {px_core:?}"
    );
    // Horizontal halo decay to the right of core (x = 38, 39, 40, 41 at y = 32)
    let halo_h = [
        read_rgba8(rb_out, OUT_PITCH, 38, 32)[0],
        read_rgba8(rb_out, OUT_PITCH, 39, 32)[0],
        read_rgba8(rb_out, OUT_PITCH, 40, 32)[0],
        read_rgba8(rb_out, OUT_PITCH, 41, 32)[0],
    ];
    assert!(
        halo_h[0] > halo_h[1]
            && halo_h[1] > halo_h[2]
            && halo_h[2] > halo_h[3]
            && halo_h[3] > px_bg[0],
        "expected monotonic horizontal bloom halo decay, got {halo_h:?} vs bg={}",
        px_bg[0]
    );
    // Vertical halo decay below core (y = 38, 39, 40, 41 at x = 32)
    let halo_v = [
        read_rgba8(rb_out, OUT_PITCH, 32, 38)[0],
        read_rgba8(rb_out, OUT_PITCH, 32, 39)[0],
        read_rgba8(rb_out, OUT_PITCH, 32, 40)[0],
        read_rgba8(rb_out, OUT_PITCH, 32, 41)[0],
    ];
    assert!(
        halo_v[0] > halo_v[1]
            && halo_v[1] > halo_v[2]
            && halo_v[2] > halo_v[3]
            && halo_v[3] > px_bg[0],
        "expected monotonic vertical bloom halo decay, got {halo_v:?} vs bg={}",
        px_bg[0]
    );
    // Diagonal halo confirms separable H+V composition
    let halo_diag = read_rgba8(rb_out, OUT_PITCH, 38, 38)[0];
    assert!(
        halo_diag > px_bg[0] + 15,
        "expected diagonal bloom halo > bg, got {halo_diag} vs bg={}",
        px_bg[0]
    );
    // Sub-threshold patch border must have zero bloom halo
    assert!(
        max_rgba_diff(px_sub_border, px_bg) <= 1,
        "sub-threshold patch should not bloom: border={px_sub_border:?} bg={px_bg:?}"
    );

    eprintln!(
        "[entry918 PASS] {label} on `{}`: pixels={}/{}, max_diff={max_diff}, max_bloom_err={max_bloom_err:.4}, core={px_core:?}, halo_h={halo_h:?}, halo_v={halo_v:?}, diag={halo_diag}, bg={px_bg:?}",
        caps.device_name,
        W * H,
        W * H,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            BUF_VB,
            TEX_HDR,
            TEX_BLOOM_A,
            TEX_BLOOM_B,
            TEX_OUT,
            BUF_RB_OUT,
            BUF_RB_BLOOM,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: GPU Frustum Culling -> ExecuteIndirect Multi-Object Draw
// ============================================================================

const FRUSTUM_CULL_CS_HLSL: &str = r#"
StructuredBuffer<float4>   gObjects      : register(t0);
RWStructuredBuffer<float4> gVisibleOut   : register(u0);
RWStructuredBuffer<uint>   gIndirectArgs : register(u1);

[numthreads(16, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint id = gid.x;
    if (id >= 16u) {
        return;
    }
    float4 bounds = gObjects[id * 2u];
    float4 col    = gObjects[id * 2u + 1u];

    bool inside_x = (abs(bounds.x) - bounds.z) <= 1.0;
    bool inside_y = (abs(bounds.y) - bounds.w) <= 1.0;
    if (inside_x && inside_y) {
        uint slot;
        InterlockedAdd(gIndirectArgs[1], 1u, slot);
        gVisibleOut[slot * 2u]      = bounds;
        gVisibleOut[slot * 2u + 1u] = col;
    }
}
"#;

const INDIRECT_TILES_VS_HLSL: &str = r#"
StructuredBuffer<float4> gVisible : register(t0);

struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

static const float2 QUAD_CORNERS[6] = {
    float2(-1.0,  1.0),
    float2( 1.0,  1.0),
    float2( 1.0, -1.0),
    float2(-1.0,  1.0),
    float2( 1.0, -1.0),
    float2(-1.0, -1.0)
};

VsOut main(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    float4 bounds = gVisible[iid * 2u];
    float4 col    = gVisible[iid * 2u + 1u];
    float2 corner = QUAD_CORNERS[vid];
    float2 p = bounds.xy + corner * bounds.zw;

    VsOut o;
    o.pos = float4(p, 0.0, 1.0);
    o.col = float4(col.rgb, 1.0);
    return o;
}
"#;

const INDIRECT_TILES_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

float4 main(PsIn inp) : SV_Target0 {
    return inp.col;
}
"#;

#[test]
fn entry918_gpu_frustum_cull_execute_indirect_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "gpu_frustum_cull_execute_indirect";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_IMG_BYTES: usize = (PITCH * H) as usize;
    const BG_RGBA: [u8; 4] = [12, 16, 24, 255];

    // 8 visible tiles placed cleanly on integer 12x12 pixel blocks inside 64x64:
    // Row 0 (y in [8..20]):  x in [4..16], [20..32], [36..48], [52..64] -> keep 4px margin:
    // Use 4x2 grid of 10x10 tiles: x0 in {4, 20, 36, 50}, y0 in {10, 42}
    struct TileDef {
        obj_id: u32,
        visible: bool,
        px_rect: (u32, u32, u32, u32), // (x0, y0, x1, y1) for visible tiles
        bounds_ndc: [f32; 4],          // (cx, cy, half_w, half_h)
        color: [f32; 3],
    }

    let make_visible = |obj_id: u32, x0: u32, y0: u32, x1: u32, y1: u32, color: [f32; 3]| {
        let nx0 = (x0 as f32 / W as f32) * 2.0 - 1.0;
        let nx1 = (x1 as f32 / W as f32) * 2.0 - 1.0;
        let ny0 = 1.0 - (y0 as f32 / H as f32) * 2.0;
        let ny1 = 1.0 - (y1 as f32 / H as f32) * 2.0;
        let cx = 0.5 * (nx0 + nx1);
        let cy = 0.5 * (ny0 + ny1);
        let hw = 0.5 * (nx1 - nx0).abs();
        let hh = 0.5 * (ny0 - ny1).abs();
        TileDef {
            obj_id,
            visible: true,
            px_rect: (x0, y0, x1, y1),
            bounds_ndc: [cx, cy, hw, hh],
            color,
        }
    };
    let make_culled = |obj_id: u32, cx: f32, cy: f32| TileDef {
        obj_id,
        visible: false,
        px_rect: (0, 0, 0, 0),
        bounds_ndc: [cx, cy, 0.12, 0.12],
        color: [1.0, 0.0, 1.0],
    };

    // Interleave 8 visible and 8 culled objects across indices 0..16 so compaction is non-trivial.
    let objects = [
        make_visible(0, 4, 10, 14, 20, [0.95, 0.20, 0.20]),
        make_culled(1, 1.60, 0.00),
        make_visible(2, 20, 10, 30, 20, [0.20, 0.90, 0.25]),
        make_visible(3, 36, 10, 46, 20, [0.20, 0.45, 0.95]),
        make_culled(4, -1.75, 0.30),
        make_visible(5, 50, 10, 60, 20, [0.95, 0.85, 0.15]),
        make_culled(6, 0.20, 1.80),
        make_culled(7, -0.40, -1.55),
        make_visible(8, 4, 42, 14, 52, [0.90, 0.30, 0.85]),
        make_culled(9, 2.20, 2.20),
        make_visible(10, 20, 42, 30, 52, [0.15, 0.85, 0.90]),
        make_culled(11, -2.10, -1.90),
        make_culled(12, 1.35, -0.50),
        make_visible(13, 36, 42, 46, 52, [0.95, 0.55, 0.15]),
        make_culled(14, 0.00, -1.40),
        make_visible(15, 50, 42, 60, 52, [0.65, 0.90, 0.30]),
    ];

    let mut obj_floats = Vec::with_capacity(16 * 8);
    for o in &objects {
        obj_floats.extend_from_slice(&o.bounds_ndc);
        obj_floats.extend_from_slice(&[o.color[0], o.color[1], o.color[2], o.obj_id as f32]);
    }
    let obj_bytes = f32s_to_bytes(&obj_floats);
    // Initial D3D12_DRAW_ARGUMENTS: vertex_count = 6, instance_count = 0, first_vertex = 0, first_instance = 0
    let init_args_bytes = u32s_to_bytes(&[6, 0, 0, 0]);
    let zero_vis_bytes = vec![0u8; 16 * 32];

    const BUF_OBJ_UP: u64 = 918_3001;
    const BUF_OBJ_GPU: u64 = 918_3002;
    const BUF_ARGS_UP: u64 = 918_3003;
    const BUF_ARGS_GPU: u64 = 918_3004;
    const BUF_VIS_UP: u64 = 918_3005;
    const BUF_VIS_GPU: u64 = 918_3006;
    const TEX_OUT: u64 = 918_3007;
    const BUF_RB_IMG: u64 = 918_3008;
    const BUF_RB_ARGS: u64 = 918_3009;
    const BUF_RB_VIS: u64 = 918_3010;

    const PSO_CULL: u64 = 918_3101;
    const PSO_DRAW: u64 = 918_3102;

    let (cull_cs_spv, cull_cs_b) = compile_hlsl_stage(
        "entry918_t3_cull_cs.hlsl",
        FRUSTUM_CULL_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (draw_vs_spv, draw_vs_b) = compile_hlsl_stage(
        "entry918_t3_draw_vs.hlsl",
        INDIRECT_TILES_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (draw_ps_spv, draw_ps_b) = compile_hlsl_stage(
        "entry918_t3_draw_ps.hlsl",
        INDIRECT_TILES_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_cull_in = find_binding(&cull_cs_b, &[2], 0);
    let b_cull_vis = find_binding(&cull_cs_b, &[4], 0);
    let b_cull_args = find_binding(&cull_cs_b, &[4], 1);
    let b_draw_vis = find_binding(&draw_vs_b, &[2], 0);

    let resources = [
        make_buffer_spec(BUF_OBJ_UP, obj_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_OBJ_GPU, obj_bytes.len() as u64, false, false),
        make_buffer_spec(BUF_ARGS_UP, 256, true, false),
        make_buffer_spec(BUF_ARGS_GPU, 256, false, false),
        make_buffer_spec(BUF_VIS_UP, zero_vis_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_VIS_GPU, zero_vis_bytes.len() as u64, false, false),
        make_tex2d_spec(TEX_OUT, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB_IMG, RB_IMG_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_ARGS, 256, false, true),
        make_buffer_spec(BUF_RB_VIS, zero_vis_bytes.len() as u64, false, true),
    ];

    let pso_cull = D3d12ExecComputePsoSpec {
        id: PSO_CULL,
        cs_spirv: cull_cs_spv,
        bindings: cull_cs_b,
    };
    let pso_draw = base_gfx_pso(
        PSO_DRAW,
        draw_vs_spv,
        Some(draw_ps_spv),
        merge_bindings(&[&draw_vs_b, &draw_ps_b]),
        Vec::new(),
        Vec::new(),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );

    let cmds = vec![
        // Upload objects, zeroed visible list, and initial [6, 0, 0, 0] indirect args
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_OBJ_GPU,
            dst_offset: 0,
            src_id: BUF_OBJ_UP,
            src_offset: 0,
            num_bytes: obj_bytes.len() as u64,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_ARGS_GPU,
            dst_offset: 0,
            src_id: BUF_ARGS_UP,
            src_offset: 0,
            num_bytes: init_args_bytes.len() as u64,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_VIS_GPU,
            dst_offset: 0,
            src_id: BUF_VIS_UP,
            src_offset: 0,
            num_bytes: zero_vis_bytes.len() as u64,
        },
        barrier_cmd(
            BUF_OBJ_GPU,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            BUF_ARGS_GPU,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            BUF_VIS_GPU,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Compute Pass 1: Frustum cull + compact visible objects + populate DrawIndirect args
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CULL,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_cull_in.spirv_binding,
                    kind: b_cull_in.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_OBJ_GPU,
                        offset: 0,
                        size: obj_bytes.len() as u64,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_cull_vis.spirv_binding,
                    kind: b_cull_vis.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_VIS_GPU,
                        offset: 0,
                        size: zero_vis_bytes.len() as u64,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_cull_args.spirv_binding,
                    kind: b_cull_args.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_ARGS_GPU,
                        offset: 0,
                        size: 16,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        // Transition compacted buffers for indirect draw
        barrier_cmd(
            BUF_ARGS_GPU,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        barrier_cmd(
            BUF_VIS_GPU,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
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
            color: [
                BG_RGBA[0] as f32 / 255.0,
                BG_RGBA[1] as f32 / 255.0,
                BG_RGBA[2] as f32 / 255.0,
                1.0,
            ],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_OUT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        // Graphics Pass 2: Single ExecuteIndirect (DrawIndirect) drawing only the 8 visible tiles
        D3d12ExecCommand::DrawIndirect {
            pso_id: PSO_DRAW,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_draw_vis.spirv_binding,
                kind: b_draw_vis.kind,
                stages: SHADER_STAGE_VERTEX_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: BUF_VIS_GPU,
                    offset: 0,
                    size: zero_vis_bytes.len() as u64,
                },
            }],
            arg_buf_id: BUF_ARGS_GPU,
            arg_offset: 0,
            count_buf_id: None,
            count_offset: 0,
            max_count: 1,
            stride: 16,
        },
        // Readback indirect args, compacted visible buffer, and rendered target
        barrier_cmd(
            BUF_ARGS_GPU,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            BUF_VIS_GPU,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_OUT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_RB_ARGS,
            dst_offset: 0,
            src_id: BUF_ARGS_GPU,
            src_offset: 0,
            num_bytes: 16,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_RB_VIS,
            dst_offset: 0,
            src_id: BUF_VIS_GPU,
            src_offset: 0,
            num_bytes: zero_vis_bytes.len() as u64,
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

    let res = exec
        .execute_batch(
            &resources,
            &[
                (BUF_OBJ_UP, obj_bytes.as_slice()),
                (BUF_ARGS_UP, init_args_bytes.as_slice()),
                (BUF_VIS_UP, zero_vis_bytes.as_slice()),
            ],
            &[
                (BUF_RB_ARGS, 16),
                (BUF_RB_VIS, zero_vis_bytes.len()),
                (BUF_RB_IMG, RB_IMG_BYTES),
            ],
            &[pso_draw],
            &[pso_cull],
            &cmds,
            None,
        )
        .expect("GPU frustum cull -> ExecuteIndirect batch failed");

    // Verify indirect draw arguments == [6, 8, 0, 0]
    let rb_args = find_rb(&res.readback_buffers, BUF_RB_ARGS);
    let args = [
        u32::from_le_bytes(rb_args[0..4].try_into().unwrap()),
        u32::from_le_bytes(rb_args[4..8].try_into().unwrap()),
        u32::from_le_bytes(rb_args[8..12].try_into().unwrap()),
        u32::from_le_bytes(rb_args[12..16].try_into().unwrap()),
    ];
    assert_eq!(
        args,
        [6, 8, 0, 0],
        "[entry918 t3] adapter=`{}` expected indirect args [6, 8, 0, 0], got {args:?}",
        caps.device_name
    );

    // Verify compacted visible object IDs match the exact 8 visible objects
    let rb_vis = find_rb(&res.readback_buffers, BUF_RB_VIS);
    let expected_ids: BTreeSet<u32> = objects
        .iter()
        .filter(|o| o.visible)
        .map(|o| o.obj_id)
        .collect();
    let mut got_ids = BTreeSet::new();
    for slot in 0..8usize {
        let base = slot * 32;
        let id_f = f32::from_le_bytes(rb_vis[base + 28..base + 32].try_into().unwrap());
        got_ids.insert(id_f.round() as u32);
    }
    assert_eq!(
        got_ids, expected_ids,
        "[entry918 t3] compacted visible IDs mismatch"
    );

    // Verify all 4096 rendered pixels: all 8 visible tiles rendered, zero culled tiles drew
    let rb_img = find_rb(&res.readback_buffers, BUF_RB_IMG);
    let mut max_diff = 0u8;
    let mut visible_px = 0u32;
    for y in 0..H {
        for x in 0..W {
            let mut exp = BG_RGBA;
            for o in objects.iter().filter(|o| o.visible) {
                let (x0, y0, x1, y1) = o.px_rect;
                if (x0..x1).contains(&x) && (y0..y1).contains(&y) {
                    exp = [
                        unorm8(o.color[0]),
                        unorm8(o.color[1]),
                        unorm8(o.color[2]),
                        255,
                    ];
                    visible_px += 1;
                    break;
                }
            }
            let got = read_rgba8(rb_img, PITCH, x, y);
            let d = max_rgba_diff(got, exp);
            max_diff = max_diff.max(d);
            assert!(
                d <= 2,
                "[entry918 t3] adapter=`{}` ({x},{y}) got={got:?} expected={exp:?} diff={d}",
                caps.device_name,
            );
        }
    }
    assert_eq!(visible_px, 8 * 10 * 10);

    eprintln!(
        "[entry918 PASS] {label} on `{}`: args={args:?}, compacted_ids={got_ids:?}, pixels={}/{}, visible_px={visible_px}, max_diff={max_diff}",
        caps.device_name,
        W * H,
        W * H,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            BUF_OBJ_UP,
            BUF_OBJ_GPU,
            BUF_ARGS_UP,
            BUF_ARGS_GPU,
            BUF_VIS_UP,
            BUF_VIS_GPU,
            TEX_OUT,
            BUF_RB_IMG,
            BUF_RB_ARGS,
            BUF_RB_VIS,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: Depth-Biased Shadow Map -> SampleCmpLevelZero PCF Pass
// ============================================================================

const SHADOW_DEPTH_VS_HLSL: &str = r#"
struct VsIn {
    float4 pos : POSITION;
};

struct VsOut {
    float4 pos : SV_Position;
};

VsOut main(VsIn inp) {
    VsOut o;
    o.pos = inp.pos;
    return o;
}
"#;

const SHADOW_RECEIVER_PS_HLSL: &str = r#"
Texture2D<float>       gShadowMap : register(t0);
SamplerComparisonState gShadowCmp : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 main(PsIn inp) : SV_Target0 {
    float ref_z = 0.65 + 0.10 * inp.uv.x;
    float shadow = gShadowMap.SampleCmpLevelZero(gShadowCmp, inp.uv, ref_z);
    float3 base = float3(0.85, 0.80, 0.72);
    float lit = 0.20 + 0.80 * shadow;
    return float4(base * lit, 1.0);
}
"#;

#[test]
fn entry918_shadow_map_depth_bias_pcf_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "shadow_map_depth_bias_pcf";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const SHADOW_DIM: u32 = 64;
    const OUT_W: u32 = 128;
    const OUT_H: u32 = 128;
    const OUT_PITCH: u32 = aligned_pitch(OUT_W * 4);
    const OUT_BYTES: usize = (OUT_PITCH * OUT_H) as usize;

    // 2 quads rendered into the 64x64 shadow map with slope-scaled depth bias:
    // 1. Sloped receiver plane covering [-1, 1]^2 with z(u) = 0.65 + 0.10 * u
    // 2. Center occluder quad covering [-0.5, 0.5]^2 (shadow texels [16..48, 16..48]) at z = 0.30
    let shadow_verts: [f32; 12 * 4] = [
        // Sloped receiver quad (z = 0.65 at x=-1, z = 0.75 at x=+1)
        -1.0, 1.0, 0.65, 1.0, 1.0, 1.0, 0.75, 1.0, 1.0, -1.0, 0.75, 1.0, -1.0, 1.0, 0.65, 1.0, 1.0,
        -1.0, 0.75, 1.0, -1.0, -1.0, 0.65, 1.0, // Center occluder quad at z = 0.30
        -0.5, 0.5, 0.30, 1.0, 0.5, 0.5, 0.30, 1.0, 0.5, -0.5, 0.30, 1.0, -0.5, 0.5, 0.30, 1.0, 0.5,
        -0.5, 0.30, 1.0, -0.5, -0.5, 0.30, 1.0,
    ];
    let vb_bytes = f32s_to_bytes(&shadow_verts);

    const BUF_VB: u64 = 918_4001;
    const TEX_SHADOW: u64 = 918_4002;
    const TEX_OUT: u64 = 918_4003;
    const BUF_RB: u64 = 918_4004;
    const PSO_SHADOW_DEPTH: u64 = 918_4101;
    const PSO_RECEIVER: u64 = 918_4102;

    let (sd_vs_spv, sd_vs_b) = compile_hlsl_stage(
        "entry918_t4_sd_vs.hlsl",
        SHADOW_DEPTH_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (rcv_vs_spv, rcv_vs_b) = compile_hlsl_stage(
        "entry918_t4_rcv_vs.hlsl",
        FULLSCREEN_TRI_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (rcv_ps_spv, rcv_ps_b) = compile_hlsl_stage(
        "entry918_t4_rcv_ps.hlsl",
        SHADOW_RECEIVER_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_shadow_tex = find_binding(&rcv_ps_b, &[1], 0);
    let b_shadow_cmp = find_binding(&rcv_ps_b, &[3], 0);

    let resources = [
        make_buffer_spec(BUF_VB, vb_bytes.len() as u64, true, false),
        make_tex2d_spec(
            TEX_SHADOW,
            SHADOW_DIM,
            SHADOW_DIM,
            1,
            DXGI_FORMAT_D32_FLOAT,
            true,
            false,
        ),
        make_tex2d_spec(
            TEX_OUT,
            OUT_W,
            OUT_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(BUF_RB, OUT_BYTES as u64, false, true),
    ];

    let mut pso_shadow = base_gfx_pso(
        PSO_SHADOW_DEPTH,
        sd_vs_spv,
        None,
        sd_vs_b,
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
        &[],
        DXGI_FORMAT_D32_FLOAT,
    );
    pso_shadow.depth_enable = true;
    pso_shadow.depth_write = true;
    pso_shadow.depth_func = D3D12_COMPARISON_FUNC_LESS;
    pso_shadow.depth_bias = 2;
    pso_shadow.slope_scaled_depth_bias = 1.5;

    let pso_receiver = base_gfx_pso(
        PSO_RECEIVER,
        rcv_vs_spv,
        Some(rcv_ps_spv),
        merge_bindings(&[&rcv_vs_b, &rcv_ps_b]),
        Vec::new(),
        Vec::new(),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );

    let cmds = vec![
        // Pass 1: Depth-only shadow map pass with slope-scaled depth bias
        barrier_cmd(
            TEX_SHADOW,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        ),
        D3d12ExecCommand::ClearDsv {
            resource_id: TEX_SHADOW,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: Vec::new(),
            dsv: Some(D3d12ExecRenderTarget::mip(TEX_SHADOW, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[
            0.0,
            0.0,
            SHADOW_DIM as f32,
            SHADOW_DIM as f32,
            0.0,
            1.0,
        ]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, SHADOW_DIM as i32, SHADOW_DIM as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_VB, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SHADOW_DEPTH,
            bindings: Vec::new(),
            vertex_count: 12,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 2: Transition D32_FLOAT shadow map -> R32_FLOAT SRV and shade receiver with PCF
        barrier_cmd(
            TEX_SHADOW,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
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
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_OUT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, OUT_W as f32, OUT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, OUT_W as i32, OUT_H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_RECEIVER,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_shadow_tex.spirv_binding,
                    kind: b_shadow_tex.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: TEX_SHADOW,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R32_FLOAT,
                        view_dimension: 4,
                        shader_4_component_mapping: 0x1688,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_shadow_cmp.spirv_binding,
                    kind: b_shadow_cmp.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::Sampler {
                        filter: D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR,
                        address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        mip_lod_bias: 0.0,
                        max_anisotropy: 1,
                        comparison_func: D3D12_COMPARISON_FUNC_LESS_EQUAL,
                        border_color: 0,
                        custom_border_rgba: None,
                        min_lod: 0.0,
                        max_lod: 1000.0,
                    },
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_OUT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB,
            dst_offset: 0,
            row_pitch: OUT_PITCH,
            width: OUT_W,
            height: OUT_H,
            src_tex_id: TEX_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[(BUF_VB, vb_bytes.as_slice())],
            &[(BUF_RB, OUT_BYTES)],
            &[pso_shadow, pso_receiver],
            &[],
            &cmds,
            None,
        )
        .expect("shadow map + SampleCmpLevelZero PCF batch failed");

    let rb = find_rb(&res.readback_buffers, BUF_RB);
    let exp_umbra = [
        unorm8(0.85 * 0.20),
        unorm8(0.80 * 0.20),
        unorm8(0.72 * 0.20),
        255,
    ];
    let exp_lit = [unorm8(0.85), unorm8(0.80), unorm8(0.72), 255];

    let mut umbra_count = 0u32;
    let mut lit_count = 0u32;
    let mut penumbra_count = 0u32;
    let mut max_interior_diff = 0u8;
    let mut max_exterior_diff = 0u8;

    for y in 0..OUT_H {
        for x in 0..OUT_W {
            let got = read_rgba8(rb, OUT_PITCH, x, y);
            let in_umbra = (36..92).contains(&x) && (36..92).contains(&y);
            let in_exterior = !(28..100).contains(&x) || !(28..100).contains(&y);
            if in_umbra {
                let d = max_rgba_diff(got, exp_umbra);
                max_interior_diff = max_interior_diff.max(d);
                assert!(
                    d <= 2,
                    "[entry918 t4] umbra mismatch on `{}` at ({x},{y}): got={got:?} exp={exp_umbra:?}",
                    caps.device_name
                );
                umbra_count += 1;
            } else if in_exterior {
                let d = max_rgba_diff(got, exp_lit);
                max_exterior_diff = max_exterior_diff.max(d);
                assert!(
                    d <= 2,
                    "[entry918 t4] lit exterior mismatch (acne?) on `{}` at ({x},{y}): got={got:?} exp={exp_lit:?}",
                    caps.device_name
                );
                lit_count += 1;
            } else if got[0] > exp_umbra[0] + 10 && got[0] < exp_lit[0] - 10 {
                penumbra_count += 1;
            }
        }
    }

    // Verify smooth 2x2 bilinear PCF penumbra transitions on all 4 edges (outer > inner)
    let left_outer = read_rgba8(rb, OUT_PITCH, 31, 64);
    let left_inner = read_rgba8(rb, OUT_PITCH, 32, 64);
    let right_inner = read_rgba8(rb, OUT_PITCH, 95, 64);
    let right_outer = read_rgba8(rb, OUT_PITCH, 96, 64);
    let top_outer = read_rgba8(rb, OUT_PITCH, 64, 31);
    let top_inner = read_rgba8(rb, OUT_PITCH, 64, 32);
    let bot_inner = read_rgba8(rb, OUT_PITCH, 64, 95);
    let bot_outer = read_rgba8(rb, OUT_PITCH, 64, 96);

    for (name, outer, inner) in [
        ("left", left_outer, left_inner),
        ("right", right_outer, right_inner),
        ("top", top_outer, top_inner),
        ("bottom", bot_outer, bot_inner),
    ] {
        assert!(
            outer[0] < exp_lit[0] - 15
                && outer[0] > inner[0] + 20
                && inner[0] > exp_umbra[0] + 15,
            "[entry918 t4] expected crisp 2x2 PCF penumbra on {name} edge: outer={outer:?} inner={inner:?} umbra={exp_umbra:?} lit={exp_lit:?}"
        );
    }
    assert!(
        penumbra_count >= 256,
        "[entry918 t4] expected >= 256 penumbra pixels along 4 edges, got {penumbra_count}"
    );

    eprintln!(
        "[entry918 PASS] {label} on `{}`: umbra={umbra_count} (diff={max_interior_diff}), lit={lit_count} (diff={max_exterior_diff}), penumbra={penumbra_count}, left_pcf=({},{}) right_pcf=({},{})",
        caps.device_name,
        left_outer[0],
        left_inner[0],
        right_inner[0],
        right_outer[0],
    );

    cleanup_and_check_leaks(&mut exec, &[BUF_VB, TEX_SHADOW, TEX_OUT, BUF_RB], label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
