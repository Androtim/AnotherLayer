//! Entry #890: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **Compute Depth-Aware Joint Bilateral Denoiser (5x5 Kernel) (`entry890_compute_depth_aware_bilateral_denoiser_dual_adapter`):**
//!    - Uploads a noisy `64x64` `R8G8B8A8_UNORM` color signal and a sharp 2-plane `R32_FLOAT`
//!      depth texture (`z=0.2` on left half `x < 32`, `z=0.8` on right half `x >= 32`).
//!    - Dispatches a `cs_6_0` 5x5 joint-bilateral filter that smooths noise within each depth
//!      plane while preserving the sharp edge across the depth discontinuity.
//!    - Verifies exact `4096/4096` pixel parity (`<= 1 LSB`) vs CPU bilateral reference,
//!      measurable interior variance reduction (> 5x), preserved sharp edge contrast across
//!      `x=31` vs `x=32`, and zero-leak teardown.
//!
//! 2. **Normalized Texture Format Coverage Matrix (`entry890_normalized_texture_format_matrix_dual_adapter`):**
//!    - Uploads deterministic `32x32` textures in `R16G16B16A16_SNORM` (negative and positive
//!      signed 16-bit normalized values including `-32768` and `+32767`), `R16G16_UNORM`,
//!      `R8_UNORM`, and `R32_FLOAT`.
//!    - Samples all 4 formats in a single fullscreen `ps_6_0` shader into 4 quadrants of a
//!      `64x64` `R8G8B8A8_UNORM` render target using a point sampler.
//!    - Verifies exact `4096/4096` pixel parity (`<= 1 LSB`) vs CPU reference + zero-leak
//!      teardown.
//!
//! 3. **Sub-Rect `ClearRenderTargetView` + Independent `ClearDepthStencilView` (`CLEAR_FLAG_DEPTH` vs `CLEAR_FLAG_STENCIL`) (`entry890_subrect_rtv_clear_and_independent_dsv_clear_flags_dual_adapter`):**
//!    - Phase A: Clears full RTV + DSV (`depth=0.5, stencil=0x33`), issues a sub-rect RTV clear
//!      on `[16..48, 16..48]`, and verifies `1024/1024` interior pixels take the sub-rect color
//!      while `3072/3072` exterior pixels remain untouched (`0 LSB`).
//!    - Phase B: Issues `ClearDsv` with `CLEAR_FLAG_DEPTH` only (`depth=0.9`, canary stencil
//!      `0xAA`) and verifies via hardware depth+stencil testing that depth became `0.9` while
//!      stencil `0x33` survived intact (`4096/4096` exact parity).
//!    - Phase C: Issues `ClearDsv` with `CLEAR_FLAG_STENCIL` only (`stencil=0x77`, canary depth
//!      `0.1`) and verifies via hardware depth+stencil testing that stencil became `0x77` while
//!      depth `0.9` survived intact (`4096/4096` exact parity) + zero-leak teardown.
//!
//! 4. **16-Draw Multi-PSO Graphics + Compute Root-Signature Switching Stress (`entry890_multipso_16draw_gfx_compute_rootsig_stress_dual_adapter`):**
//!    - Alternates across 4 distinct graphics PSOs and 2 compute PSOs with different root
//!      signatures (inline root constants, uniform CBV, structured buffer SRV/UAV, texture SRV,
//!      storage image UAV, and sampler combinations) across 16 `16x16` tiles in a single command
//!      list submission.
//!    - Verifies exact `4096/4096` pixel parity (`<= 1 LSB`) across all 16 tiles with zero
//!      descriptor or binding bleed + zero-leak teardown.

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

const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R16G16B16A16_SNORM: u32 = 13;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R16G16_UNORM: u32 = 35;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_D24_UNORM_S8_UINT: u32 = 45;
const DXGI_FORMAT_R8_UNORM: u32 = 61;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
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

const D3D12_CLEAR_FLAG_DEPTH: u8 = 0x1;
const D3D12_CLEAR_FLAG_STENCIL: u8 = 0x2;

const D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA: u32 = 0;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

const IMG_W: u32 = 64;
const IMG_H: u32 = 64;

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
    let dir = std::env::temp_dir().join(format!("al_entry890_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor_in_dir(label: &str, cache_dir: &Path) -> Option<(D3d12VkExecutor, AdapterCaps)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry890 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry890] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry890 skip] {label}: executor init failed ({e:?})");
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

fn point_clamp_sampler() -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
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
        max_lod: 0.0,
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
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_formats = [0u32; 8];
    let num_rts = if rtv_format != 0 {
        rtv_formats[0] = rtv_format;
        1
    } else {
        0
    };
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

fn unorm8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn push_fullscreen_pos3_quad(out: &mut Vec<u8>, z: f32) {
    let verts = [
        [-1.0f32, 1.0, z],
        [1.0, 1.0, z],
        [-1.0, -1.0, z],
        [1.0, 1.0, z],
        [1.0, -1.0, z],
        [-1.0, -1.0, z],
    ];
    for v in verts {
        for f in v {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
}

fn pos3_input_elements() -> Vec<D3d12ExecInputElement> {
    vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_string(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
        instance_data_step_rate: 0,
    }]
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
        "[entry890 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
        mat_res.len(),
        mat_heaps.len(),
    );
    assert_eq!(ring.active_slab_count, 0, "{label}: leaked active slabs");
    assert_eq!(ring.resident_slab_bytes, 0, "{label}: leaked slab bytes");
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: leaked pending resources"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: leaked pending slabs"
    );
    assert_eq!(tracked, 0, "{label}: leaked tracked bytes");
    assert_eq!(recycled, (0, 0), "{label}: leaked recycled slabs");
    assert!(mat_res.is_empty(), "{label}: leaked materialized resources");
    assert!(mat_heaps.is_empty(), "{label}: leaked materialized heaps");
}

// =============================================================================
// Test 1: Compute Depth-Aware Joint Bilateral Denoiser (5x5 Kernel)
// =============================================================================

fn det_noise(x: u32, y: u32, ch: u32) -> f32 {
    let mut h = x
        .wrapping_mul(374_761_393)
        .wrapping_add(y.wrapping_mul(668_265_263))
        .wrapping_add(ch.wrapping_mul(2_147_483_647));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    let u = (h & 0xFFFF) as f32 / 65535.0; // [0, 1]
    (u * 2.0 - 1.0) * 0.14
}

#[test]
fn entry890_compute_depth_aware_bilateral_denoiser_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "bilateral_denoiser";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const DENOISE_CS_HLSL: &str = r#"
Texture2D<float4> g_noisy : register(t0);
Texture2D<float> g_depth : register(t1);
RWTexture2D<float4> g_out : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 64u || tid.y >= 64u) {
        return;
    }
    int2 center = int2(tid.xy);
    float3 c_center = g_noisy.Load(int3(center, 0)).rgb;
    float d_center = g_depth.Load(int3(center, 0));

    float inv_2sigma_s2 = 1.0 / 4.5;
    float inv_2sigma_d2 = 1.0 / 0.005;
    float inv_2sigma_r2 = 1.0 / 0.125;

    float3 accum = float3(0.0, 0.0, 0.0);
    float w_sum = 0.0;

    [unroll]
    for (int dy = -2; dy <= 2; ++dy) {
        [unroll]
        for (int dx = -2; dx <= 2; ++dx) {
            int2 p = clamp(center + int2(dx, dy), int2(0, 0), int2(63, 63));
            float3 c_n = g_noisy.Load(int3(p, 0)).rgb;
            float d_n = g_depth.Load(int3(p, 0));

            float dist2 = float(dx * dx + dy * dy);
            float dd = d_n - d_center;
            float3 dc = c_n - c_center;

            float w_s = exp(-dist2 * inv_2sigma_s2);
            float w_d = exp(-(dd * dd) * inv_2sigma_d2);
            float w_r = exp(-dot(dc, dc) * inv_2sigma_r2);
            float w = w_s * w_d * w_r;

            accum += c_n * w;
            w_sum += w;
        }
    }

    float3 filtered = accum / max(w_sum, 1e-6);
    g_out[tid.xy] = float4(saturate(filtered), 1.0);
}
"#;

    let (cs_spv, cs_bindings) = compile_hlsl_stage(
        "entry890_denoise_cs",
        DENOISE_CS_HLSL,
        "CSMain",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let b_noisy = find_binding(&cs_bindings, &[1], 0);
    let b_depth = find_binding(&cs_bindings, &[1], 1);
    let b_out = find_binding(&cs_bindings, &[10], 0);

    let cs_pso = D3d12ExecComputePsoSpec {
        id: 890_1001,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    };

    // Build noisy color input and 2-plane depth input.
    let color_pitch = aligned_pitch(IMG_W * 4);
    let depth_pitch = aligned_pitch(IMG_W * 4);
    let mut noisy_upload = vec![0u8; (color_pitch * IMG_H) as usize];
    let mut depth_upload = vec![0u8; (depth_pitch * IMG_H) as usize];
    let mut noisy_rgb_q = vec![[0.0f32; 3]; (IMG_W * IMG_H) as usize];
    let mut depth_vals = vec![0.0f32; (IMG_W * IMG_H) as usize];

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let is_left = x < 32;
            let base = if is_left {
                [0.78f32, 0.34, 0.18]
            } else {
                [0.16f32, 0.62, 0.76]
            };
            let r = unorm8(base[0] + det_noise(x, y, 0));
            let g = unorm8(base[1] + det_noise(x, y, 1));
            let b = unorm8(base[2] + det_noise(x, y, 2));
            let off = (y * color_pitch + x * 4) as usize;
            noisy_upload[off] = r;
            noisy_upload[off + 1] = g;
            noisy_upload[off + 2] = b;
            noisy_upload[off + 3] = 255;

            let idx = (y * IMG_W + x) as usize;
            noisy_rgb_q[idx] = [
                f32::from(r) / 255.0,
                f32::from(g) / 255.0,
                f32::from(b) / 255.0,
            ];

            let z = if is_left { 0.2f32 } else { 0.8f32 };
            depth_vals[idx] = z;
            let doff = (y * depth_pitch + x * 4) as usize;
            depth_upload[doff..doff + 4].copy_from_slice(&z.to_le_bytes());
        }
    }

    // CPU bilateral reference.
    let mut cpu_ref = vec![[0u8; 4]; (IMG_W * IMG_H) as usize];
    let inv_2s2 = 1.0f32 / 4.5;
    let inv_2d2 = 1.0f32 / 0.005;
    let inv_2r2 = 1.0f32 / 0.125;
    for y in 0..IMG_H as i32 {
        for x in 0..IMG_W as i32 {
            let c_idx = (y as u32 * IMG_W + x as u32) as usize;
            let c_center = noisy_rgb_q[c_idx];
            let d_center = depth_vals[c_idx];
            let mut accum = [0.0f32; 3];
            let mut w_sum = 0.0f32;
            for dy in -2..=2 {
                for dx in -2..=2 {
                    let nx = (x + dx).clamp(0, (IMG_W - 1) as i32) as u32;
                    let ny = (y + dy).clamp(0, (IMG_H - 1) as i32) as u32;
                    let n_idx = (ny * IMG_W + nx) as usize;
                    let c_n = noisy_rgb_q[n_idx];
                    let d_n = depth_vals[n_idx];

                    let dist2 = (dx * dx + dy * dy) as f32;
                    let dd = d_n - d_center;
                    let dc = [
                        c_n[0] - c_center[0],
                        c_n[1] - c_center[1],
                        c_n[2] - c_center[2],
                    ];
                    let dc2 = dc[0] * dc[0] + dc[1] * dc[1] + dc[2] * dc[2];

                    let w_s = (-dist2 * inv_2s2).exp();
                    let w_d = (-(dd * dd) * inv_2d2).exp();
                    let w_r = (-dc2 * inv_2r2).exp();
                    let w = w_s * w_d * w_r;

                    accum[0] += c_n[0] * w;
                    accum[1] += c_n[1] * w;
                    accum[2] += c_n[2] * w;
                    w_sum += w;
                }
            }
            let inv_w = 1.0 / w_sum.max(1e-6);
            cpu_ref[c_idx] = [
                unorm8(accum[0] * inv_w),
                unorm8(accum[1] * inv_w),
                unorm8(accum[2] * inv_w),
                255,
            ];
        }
    }

    let id_up_color = 890_1101;
    let id_up_depth = 890_1102;
    let id_tex_color = 890_1103;
    let id_tex_depth = 890_1104;
    let id_tex_out = 890_1105;
    let id_rb = 890_1106;

    let specs = vec![
        make_buffer_spec(id_up_color, noisy_upload.len() as u64, true, false),
        make_buffer_spec(id_up_depth, depth_upload.len() as u64, true, false),
        make_tex2d_spec(
            id_tex_color,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            id_tex_depth,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R32_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            id_tex_out,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_buffer_spec(id_rb, u64::from(color_pitch * IMG_H), false, true),
    ];

    let cmds = vec![
        barrier_cmd(
            id_tex_color,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        barrier_cmd(
            id_tex_depth,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: id_tex_color,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: id_up_color,
            src_offset: 0,
            row_pitch: color_pitch,
            width: IMG_W,
            height: IMG_H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: id_tex_depth,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: id_up_depth,
            src_offset: 0,
            row_pitch: depth_pitch,
            width: IMG_W,
            height: IMG_H,
            depth: 1,
        },
        barrier_cmd(
            id_tex_color,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            id_tex_depth,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            id_tex_out,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: cs_pso.id,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_noisy.spirv_binding,
                    kind: b_noisy.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: id_tex_color,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_depth.spirv_binding,
                    kind: b_depth.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: id_tex_depth,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R32_FLOAT,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_out.spirv_binding,
                    kind: b_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: id_tex_out,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    },
                },
            ],
            x: IMG_W / 8,
            y: IMG_H / 8,
            z: 1,
        },
        barrier_cmd(
            id_tex_out,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb,
            dst_offset: 0,
            row_pitch: color_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: id_tex_out,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let rb_bytes = (color_pitch * IMG_H) as usize;
    let report = exec
        .execute_batch(
            &specs,
            &[
                (id_up_color, noisy_upload.as_slice()),
                (id_up_depth, depth_upload.as_slice()),
            ],
            &[(id_rb, rb_bytes)],
            &[],
            &[cs_pso],
            &cmds,
            None,
        )
        .expect("bilateral denoiser execute_batch failed");

    let rb = find_rb(&report.readback_buffers, id_rb);
    let mut max_diff = 0u8;
    let mut exact_within_1 = 0u32;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let got = read_rgba8(rb, color_pitch, x, y);
            let exp = cpu_ref[(y * IMG_W + x) as usize];
            let d = max_rgba_diff(got, exp);
            max_diff = max_diff.max(d);
            assert!(
                d <= 1,
                "{label}: pixel ({x},{y}) mismatch got={got:?} exp={exp:?} diff={d}"
            );
            exact_within_1 += 1;
        }
    }

    // Verify genuine interior noise variance reduction and sharp edge preservation.
    let mut var_in = 0.0f64;
    let mut var_out = 0.0f64;
    let mut interior_n = 0u32;
    for y in 4..60 {
        for x in 4..28 {
            let idx = (y * IMG_W + x) as usize;
            let got = read_rgba8(rb, color_pitch, x, y);
            let in_r = f64::from(noisy_rgb_q[idx][0]) - 0.78;
            let out_r = f64::from(got[0]) / 255.0 - 0.78;
            var_in += in_r * in_r;
            var_out += out_r * out_r;
            interior_n += 1;
        }
    }
    var_in /= f64::from(interior_n);
    var_out /= f64::from(interior_n);
    let variance_ratio = var_in / var_out.max(1e-9);
    assert!(
        variance_ratio > 5.0,
        "{label}: expected >5x noise variance reduction, got {variance_ratio:.2}x (in={var_in:.6}, out={var_out:.6})"
    );

    let mut edge_contrast_sum = 0.0f64;
    for y in 0..IMG_H {
        let left_px = read_rgba8(rb, color_pitch, 31, y);
        let right_px = read_rgba8(rb, color_pitch, 32, y);
        edge_contrast_sum += f64::from(left_px[0].abs_diff(right_px[0]));
    }
    let avg_edge_contrast = edge_contrast_sum / f64::from(IMG_H);
    assert!(
        avg_edge_contrast > 140.0,
        "{label}: depth edge blurred! avg |R(31)-R(32)| = {avg_edge_contrast:.2}"
    );

    eprintln!(
        "[entry890 PASS] {label} on `{}`: {exact_within_1}/4096 parity (max_diff={max_diff} LSB), variance_reduction={variance_ratio:.2}x, edge_contrast={avg_edge_contrast:.1}/255",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            id_up_color,
            id_up_depth,
            id_tex_color,
            id_tex_depth,
            id_tex_out,
            id_rb,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// =============================================================================
// Test 2: Normalized Texture Format Matrix (SNORM16, UNORM16, UNORM8, R32_FLOAT)
// =============================================================================

#[test]
fn entry890_normalized_texture_format_matrix_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "format_matrix";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const FULLSCREEN_VS_HLSL: &str = r#"
struct VSIn {
    float3 pos : POSITION;
};
struct VSOut {
    float4 pos : SV_Position;
};
VSOut VSMain(VSIn input) {
    VSOut o;
    o.pos = float4(input.pos, 1.0);
    return o;
}
"#;

    const FORMAT_MATRIX_PS_HLSL: &str = r#"
Texture2D<float4> g_snorm16 : register(t0);
Texture2D<float2> g_unorm16 : register(t1);
Texture2D<float>  g_r8unorm : register(t2);
Texture2D<float>  g_r32f    : register(t3);
SamplerState      g_samp    : register(s0);

struct PSIn {
    float4 pos : SV_Position;
};

float4 PSMain(PSIn input) : SV_Target0 {
    uint2 px = uint2(input.pos.xy);
    uint lx = px.x & 31u;
    uint ly = px.y & 31u;
    float2 uv = (float2(lx, ly) + 0.5) / 32.0;

    if (px.x < 32u && px.y < 32u) {
        float4 s = g_snorm16.SampleLevel(g_samp, uv, 0.0);
        return saturate(s * 0.5 + 0.5);
    } else if (px.x >= 32u && px.y < 32u) {
        float2 rg = g_unorm16.SampleLevel(g_samp, uv, 0.0);
        return float4(rg.x, rg.y, 0.5 * (rg.x + rg.y), 1.0);
    } else if (px.x < 32u && px.y >= 32u) {
        float r = g_r8unorm.SampleLevel(g_samp, uv, 0.0);
        return float4(r, 1.0 - r, r * 0.5, 1.0);
    } else {
        float f = g_r32f.SampleLevel(g_samp, uv, 0.0);
        return float4(f, f * f, sqrt(saturate(f)), 1.0);
    }
}
"#;

    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "entry890_fmt_vs",
        FULLSCREEN_VS_HLSL,
        "VSMain",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "entry890_fmt_ps",
        FORMAT_MATRIX_PS_HLSL,
        "PSMain",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_snorm16 = find_binding(&ps_bindings, &[1], 0);
    let b_unorm16 = find_binding(&ps_bindings, &[1], 1);
    let b_r8unorm = find_binding(&ps_bindings, &[1], 2);
    let b_r32f = find_binding(&ps_bindings, &[1], 3);
    let b_samp = find_binding(&ps_bindings, &[3], 0);

    let pso = base_gfx_pso(
        890_2001,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_bindings, &ps_bindings]),
        vec![("POSITION".to_string(), 0, 0)],
        pos3_input_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    const QUAD_W: u32 = 32;
    const QUAD_H: u32 = 32;
    let pitch_snorm16 = aligned_pitch(QUAD_W * 8);
    let pitch_unorm16 = aligned_pitch(QUAD_W * 4);
    let pitch_r8 = aligned_pitch(QUAD_W);
    let pitch_r32f = aligned_pitch(QUAD_W * 4);
    let rtv_pitch = aligned_pitch(IMG_W * 4);

    let mut up_snorm16 = vec![0u8; (pitch_snorm16 * QUAD_H) as usize];
    let mut up_unorm16 = vec![0u8; (pitch_unorm16 * QUAD_H) as usize];
    let mut up_r8 = vec![0u8; (pitch_r8 * QUAD_H) as usize];
    let mut up_r32f = vec![0u8; (pitch_r32f * QUAD_H) as usize];

    let mut cpu_ref = vec![[0u8; 4]; (IMG_W * IMG_H) as usize];

    let snorm16_to_f32 = |v: i16| -> f32 { (f32::from(v) / 32767.0).max(-1.0) };

    for ly in 0..QUAD_H {
        for lx in 0..QUAD_W {
            // 1) R16G16B16A16_SNORM (top-left quadrant): covers negative, zero, positive, and -32768 edge case.
            let sr = (-32767i32 + ((lx as i32) * 65534) / 31) as i16;
            let sg = (32767i32 - ((ly as i32) * 65534) / 31) as i16;
            let sb = if ((lx ^ ly) & 1) == 0 {
                -16384i16
            } else {
                16384i16
            };
            let sa = if lx == 0 && ly == 0 {
                i16::MIN // -32768 -> must clamp to -1.0
            } else if ((lx + ly) & 3) == 0 {
                -24576i16
            } else {
                32767i16
            };
            let o1 = (ly * pitch_snorm16 + lx * 8) as usize;
            up_snorm16[o1..o1 + 2].copy_from_slice(&sr.to_le_bytes());
            up_snorm16[o1 + 2..o1 + 4].copy_from_slice(&sg.to_le_bytes());
            up_snorm16[o1 + 4..o1 + 6].copy_from_slice(&sb.to_le_bytes());
            up_snorm16[o1 + 6..o1 + 8].copy_from_slice(&sa.to_le_bytes());

            cpu_ref[(ly * IMG_W + lx) as usize] = [
                unorm8(snorm16_to_f32(sr) * 0.5 + 0.5),
                unorm8(snorm16_to_f32(sg) * 0.5 + 0.5),
                unorm8(snorm16_to_f32(sb) * 0.5 + 0.5),
                unorm8(snorm16_to_f32(sa) * 0.5 + 0.5),
            ];

            // 2) R16G16_UNORM (top-right quadrant)
            let ur = ((lx * 65535) / 31) as u16;
            let ug = (((31 - ly) * 65535) / 31) as u16;
            let o2 = (ly * pitch_unorm16 + lx * 4) as usize;
            up_unorm16[o2..o2 + 2].copy_from_slice(&ur.to_le_bytes());
            up_unorm16[o2 + 2..o2 + 4].copy_from_slice(&ug.to_le_bytes());

            let fr = f32::from(ur) / 65535.0;
            let fg = f32::from(ug) / 65535.0;
            cpu_ref[(ly * IMG_W + (lx + 32)) as usize] =
                [unorm8(fr), unorm8(fg), unorm8(0.5 * (fr + fg)), 255];

            // 3) R8_UNORM (bottom-left quadrant)
            let r8 = ((lx * 7 + ly * 5) & 0xFF) as u8;
            up_r8[(ly * pitch_r8 + lx) as usize] = r8;

            let f8 = f32::from(r8) / 255.0;
            cpu_ref[((ly + 32) * IMG_W + lx) as usize] =
                [unorm8(f8), unorm8(1.0 - f8), unorm8(f8 * 0.5), 255];

            // 4) R32_FLOAT (bottom-right quadrant)
            let rf = ((lx * 32 + ly) as f32) / 1023.0;
            let o4 = (ly * pitch_r32f + lx * 4) as usize;
            up_r32f[o4..o4 + 4].copy_from_slice(&rf.to_le_bytes());

            cpu_ref[((ly + 32) * IMG_W + (lx + 32)) as usize] =
                [unorm8(rf), unorm8(rf * rf), unorm8(rf.sqrt()), 255];
        }
    }

    let mut vb_bytes = Vec::new();
    push_fullscreen_pos3_quad(&mut vb_bytes, 0.5);

    let id_vb = 890_2101;
    let id_up_snorm16 = 890_2102;
    let id_up_unorm16 = 890_2103;
    let id_up_r8 = 890_2104;
    let id_up_r32f = 890_2105;
    let id_tex_snorm16 = 890_2106;
    let id_tex_unorm16 = 890_2107;
    let id_tex_r8 = 890_2108;
    let id_tex_r32f = 890_2109;
    let id_rtv = 890_2110;
    let id_rb = 890_2111;

    let specs = vec![
        make_buffer_spec(id_vb, vb_bytes.len() as u64, true, false),
        make_buffer_spec(id_up_snorm16, up_snorm16.len() as u64, true, false),
        make_buffer_spec(id_up_unorm16, up_unorm16.len() as u64, true, false),
        make_buffer_spec(id_up_r8, up_r8.len() as u64, true, false),
        make_buffer_spec(id_up_r32f, up_r32f.len() as u64, true, false),
        make_tex2d_spec(
            id_tex_snorm16,
            QUAD_W,
            QUAD_H,
            1,
            DXGI_FORMAT_R16G16B16A16_SNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            id_tex_unorm16,
            QUAD_W,
            QUAD_H,
            1,
            DXGI_FORMAT_R16G16_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            id_tex_r8,
            QUAD_W,
            QUAD_H,
            1,
            DXGI_FORMAT_R8_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            id_tex_r32f,
            QUAD_W,
            QUAD_H,
            1,
            DXGI_FORMAT_R32_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            id_rtv,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(id_rb, u64::from(rtv_pitch * IMG_H), false, true),
    ];

    let cmds = vec![
        barrier_cmd(
            id_tex_snorm16,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        barrier_cmd(
            id_tex_unorm16,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        barrier_cmd(
            id_tex_r8,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        barrier_cmd(
            id_tex_r32f,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: id_tex_snorm16,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: id_up_snorm16,
            src_offset: 0,
            row_pitch: pitch_snorm16,
            width: QUAD_W,
            height: QUAD_H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: id_tex_unorm16,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: id_up_unorm16,
            src_offset: 0,
            row_pitch: pitch_unorm16,
            width: QUAD_W,
            height: QUAD_H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: id_tex_r8,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: id_up_r8,
            src_offset: 0,
            row_pitch: pitch_r8,
            width: QUAD_W,
            height: QUAD_H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: id_tex_r32f,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: id_up_r32f,
            src_offset: 0,
            row_pitch: pitch_r32f,
            width: QUAD_W,
            height: QUAD_H,
            depth: 1,
        },
        barrier_cmd(
            id_tex_snorm16,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            id_tex_unorm16,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            id_tex_r8,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            id_tex_r32f,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            id_rtv,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rtv,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_rtv, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(id_vb, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: pso.id,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_snorm16.spirv_binding,
                    kind: b_snorm16.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: id_tex_snorm16,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R16G16B16A16_SNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_unorm16.spirv_binding,
                    kind: b_unorm16.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: id_tex_unorm16,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R16G16_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_r8unorm.spirv_binding,
                    kind: b_r8unorm.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: id_tex_r8,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_r32f.spirv_binding,
                    kind: b_r32f.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: id_tex_r32f,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R32_FLOAT,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_samp.spirv_binding,
                    kind: b_samp.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: point_clamp_sampler(),
                },
            ],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            id_rtv,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb,
            dst_offset: 0,
            row_pitch: rtv_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: id_rtv,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let rb_bytes = (rtv_pitch * IMG_H) as usize;
    let report = exec
        .execute_batch(
            &specs,
            &[
                (id_vb, vb_bytes.as_slice()),
                (id_up_snorm16, up_snorm16.as_slice()),
                (id_up_unorm16, up_unorm16.as_slice()),
                (id_up_r8, up_r8.as_slice()),
                (id_up_r32f, up_r32f.as_slice()),
            ],
            &[(id_rb, rb_bytes)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("format matrix execute_batch failed");

    let rb = find_rb(&report.readback_buffers, id_rb);
    let mut max_diff = 0u8;
    let mut quad_max_diff = [0u8; 4];
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let got = read_rgba8(rb, rtv_pitch, x, y);
            let exp = cpu_ref[(y * IMG_W + x) as usize];
            let d = max_rgba_diff(got, exp);
            max_diff = max_diff.max(d);
            let q = usize::from(x >= 32) + usize::from(y >= 32) * 2;
            quad_max_diff[q] = quad_max_diff[q].max(d);
            assert!(
                d <= 1,
                "{label}: pixel ({x},{y}) quad={q} mismatch got={got:?} exp={exp:?} diff={d}"
            );
        }
    }

    eprintln!(
        "[entry890 PASS] {label} on `{}`: 4096/4096 parity (max_diff={max_diff} LSB, snorm16={}, unorm16={}, r8={}, r32f={})",
        caps.device_name, quad_max_diff[0], quad_max_diff[1], quad_max_diff[2], quad_max_diff[3],
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            id_vb,
            id_up_snorm16,
            id_up_unorm16,
            id_up_r8,
            id_up_r32f,
            id_tex_snorm16,
            id_tex_unorm16,
            id_tex_r8,
            id_tex_r32f,
            id_rtv,
            id_rb,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// =============================================================================
// Test 3: Sub-Rect ClearRenderTargetView + Independent CLEAR_FLAG_DEPTH / STENCIL
// =============================================================================

#[test]
fn entry890_subrect_rtv_clear_and_independent_dsv_clear_flags_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "subrect_rtv_and_dsv_flags";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const SOLID_VS_HLSL: &str = r#"
struct VSIn {
    float3 pos : POSITION;
};
struct VSOut {
    float4 pos : SV_Position;
};
VSOut VSMain(VSIn input) {
    VSOut o;
    o.pos = float4(input.pos, 1.0);
    return o;
}
"#;

    const SOLID_PS_HLSL: &str = r#"
cbuffer SolidColor : register(b0) {
    float4 g_color;
};
float4 PSMain() : SV_Target0 {
    return g_color;
}
"#;

    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "entry890_clear_vs",
        SOLID_VS_HLSL,
        "VSMain",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "entry890_clear_ps",
        SOLID_PS_HLSL,
        "PSMain",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let b_color = find_binding(&ps_bindings, &[0], 0);

    let mut ds_pso = base_gfx_pso(
        890_3001,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_bindings, &ps_bindings]),
        vec![("POSITION".to_string(), 0, 0)],
        pos3_input_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    ds_pso.dsv_format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    ds_pso.depth_enable = true;
    ds_pso.depth_write = false;
    ds_pso.depth_func = D3D12_COMPARISON_FUNC_LESS;
    ds_pso.stencil_enable = true;
    ds_pso.stencil_read_mask = 0xFF;
    ds_pso.stencil_write_mask = 0x00;
    let stencil_eq = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_EQUAL,
    };
    ds_pso.front_stencil = stencil_eq;
    ds_pso.back_stencil = stencil_eq;

    // Two fullscreen quads in one vertex buffer:
    //   vertices 0..6:  z = 0.70 (passes LESS against 0.90, fails LESS against 0.50 or 0.10)
    //   vertices 6..12: z = 0.95 (fails LESS against 0.90, ensuring depth is NOT 1.0)
    let mut vb_bytes = Vec::new();
    push_fullscreen_pos3_quad(&mut vb_bytes, 0.70);
    push_fullscreen_pos3_quad(&mut vb_bytes, 0.95);

    let rtv_pitch = aligned_pitch(IMG_W * 4);
    let rb_size = u64::from(rtv_pitch * IMG_H);

    let id_vb = 890_3101;
    let id_rtv = 890_3102;
    let id_dsv = 890_3103;
    let id_rb_a = 890_3104;
    let id_rb_b = 890_3105;
    let id_rb_c = 890_3106;

    let specs = vec![
        make_buffer_spec(id_vb, vb_bytes.len() as u64, true, false),
        make_tex2d_spec(
            id_rtv,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            id_dsv,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_D24_UNORM_S8_UINT,
            true,
            false,
        ),
        make_buffer_spec(id_rb_a, rb_size, false, true),
        make_buffer_spec(id_rb_b, rb_size, false, true),
        make_buffer_spec(id_rb_c, rb_size, false, true),
    ];

    let bg_color = [26.0 / 255.0f32, 51.0 / 255.0, 77.0 / 255.0, 1.0];
    let sub_color = [230.0 / 255.0f32, 102.0 / 255.0, 38.0 / 255.0, 1.0];
    let dark_clear = [13.0 / 255.0f32, 13.0 / 255.0, 13.0 / 255.0, 1.0];
    let green_pass = [38.0 / 255.0f32, 217.0 / 255.0, 64.0 / 255.0, 1.0];
    let blue_pass = [51.0 / 255.0f32, 115.0 / 255.0, 242.0 / 255.0, 1.0];
    let red_fail = [1.0f32, 0.0, 0.0, 1.0];

    let color_slot = |rgba: [f32; 4]| -> Vec<D3d12ExecBoundSlot> {
        vec![D3d12ExecBoundSlot {
            spirv_binding: b_color.spirv_binding,
            kind: b_color.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::InlineConstants {
                words: rgba.iter().map(|f| f.to_bits()).collect(),
            },
        }]
    };

    let cmds = vec![
        // Phase A: Full RTV + full DSV (depth=0.5, stencil=0x33), then sub-rect RTV clear [16..48, 16..48].
        barrier_cmd(
            id_rtv,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        barrier_cmd(
            id_dsv,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rtv,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_color,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: id_dsv,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL,
            depth: 0.5,
            stencil: 0x33,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rtv,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: sub_color,
            rects: vec![[16, 16, 48, 48]],
        },
        barrier_cmd(
            id_rtv,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb_a,
            dst_offset: 0,
            row_pitch: rtv_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: id_rtv,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Phase B: Clear ONLY CLEAR_FLAG_DEPTH (0.9) with canary stencil 0xAA; verify stencil 0x33 survives.
        barrier_cmd(
            id_rtv,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rtv,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: dark_clear,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: id_dsv,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 0.9,
            stencil: 0xAA,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_rtv, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(id_dsv, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(id_vb, 0, 12)],
        },
        // Must PASS: z=0.70 < 0.90 and stencil == 0x33.
        D3d12ExecCommand::SetStencilRef(0x33),
        D3d12ExecCommand::DrawInstanced {
            pso_id: ds_pso.id,
            bindings: color_slot(green_pass),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Must FAIL: z=0.95 >= 0.90 (proves depth was set to 0.90, not 1.0).
        D3d12ExecCommand::DrawInstanced {
            pso_id: ds_pso.id,
            bindings: color_slot(red_fail),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        barrier_cmd(
            id_rtv,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb_b,
            dst_offset: 0,
            row_pitch: rtv_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: id_rtv,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Phase C: Clear ONLY CLEAR_FLAG_STENCIL (0x77) with canary depth 0.1; verify depth 0.9 survives.
        barrier_cmd(
            id_rtv,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rtv,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: dark_clear,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: id_dsv,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_STENCIL,
            depth: 0.1,
            stencil: 0x77,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_rtv, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(id_dsv, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(id_vb, 0, 12)],
        },
        // Must PASS: z=0.70 < 0.90 (depth survived!) and stencil == 0x77.
        D3d12ExecCommand::SetStencilRef(0x77),
        D3d12ExecCommand::DrawInstanced {
            pso_id: ds_pso.id,
            bindings: color_slot(blue_pass),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Must FAIL: stencil is now 0x77, not 0x33.
        D3d12ExecCommand::SetStencilRef(0x33),
        D3d12ExecCommand::DrawInstanced {
            pso_id: ds_pso.id,
            bindings: color_slot(red_fail),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Must FAIL: z=0.95 >= 0.90 even with stencil 0x77.
        D3d12ExecCommand::SetStencilRef(0x77),
        D3d12ExecCommand::DrawInstanced {
            pso_id: ds_pso.id,
            bindings: color_slot(red_fail),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        barrier_cmd(
            id_rtv,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb_c,
            dst_offset: 0,
            row_pitch: rtv_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: id_rtv,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let rb_len = rb_size as usize;
    let report = exec
        .execute_batch(
            &specs,
            &[(id_vb, vb_bytes.as_slice())],
            &[(id_rb_a, rb_len), (id_rb_b, rb_len), (id_rb_c, rb_len)],
            &[ds_pso],
            &[],
            &cmds,
            None,
        )
        .expect("subrect clear + dsv flags execute_batch failed");

    let exp_bg = [
        unorm8(bg_color[0]),
        unorm8(bg_color[1]),
        unorm8(bg_color[2]),
        255,
    ];
    let exp_sub = [
        unorm8(sub_color[0]),
        unorm8(sub_color[1]),
        unorm8(sub_color[2]),
        255,
    ];
    let exp_green = [
        unorm8(green_pass[0]),
        unorm8(green_pass[1]),
        unorm8(green_pass[2]),
        255,
    ];
    let exp_blue = [
        unorm8(blue_pass[0]),
        unorm8(blue_pass[1]),
        unorm8(blue_pass[2]),
        255,
    ];

    let rb_a = find_rb(&report.readback_buffers, id_rb_a);
    let rb_b = find_rb(&report.readback_buffers, id_rb_b);
    let rb_c = find_rb(&report.readback_buffers, id_rb_c);

    let mut inner_px = 0u32;
    let mut outer_px = 0u32;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let in_sub = (16..48).contains(&x) && (16..48).contains(&y);
            let got_a = read_rgba8(rb_a, rtv_pitch, x, y);
            let exp_a = if in_sub { exp_sub } else { exp_bg };
            assert_eq!(
                got_a, exp_a,
                "{label} Phase A (sub-rect RTV clear): pixel ({x},{y}) got={got_a:?} exp={exp_a:?}"
            );
            if in_sub {
                inner_px += 1;
            } else {
                outer_px += 1;
            }

            let got_b = read_rgba8(rb_b, rtv_pitch, x, y);
            assert_eq!(
                got_b, exp_green,
                "{label} Phase B (CLEAR_FLAG_DEPTH only, stencil 0x33 preserved): pixel ({x},{y}) got={got_b:?} exp={exp_green:?}"
            );

            let got_c = read_rgba8(rb_c, rtv_pitch, x, y);
            assert_eq!(
                got_c, exp_blue,
                "{label} Phase C (CLEAR_FLAG_STENCIL only, depth 0.9 preserved): pixel ({x},{y}) got={got_c:?} exp={exp_blue:?}"
            );
        }
    }
    assert_eq!(inner_px, 1024);
    assert_eq!(outer_px, 3072);

    eprintln!(
        "[entry890 PASS] {label} on `{}`: PhaseA=4096/4096 (subrect={inner_px}, outer={outer_px}), PhaseB(DEPTH_ONLY)=4096/4096, PhaseC(STENCIL_ONLY)=4096/4096 (0 LSB)",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[id_vb, id_rtv, id_dsv, id_rb_a, id_rb_b, id_rb_c],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// =============================================================================
// Test 4: 16-Draw Multi-PSO Graphics + Compute Root-Signature Switching Stress
// =============================================================================

#[test]
fn entry890_multipso_16draw_gfx_compute_rootsig_stress_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "multipso_16draw_rootsig_stress";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const FULLSCREEN_VS_HLSL: &str = r#"
struct VSIn {
    float3 pos : POSITION;
};
struct VSOut {
    float4 pos : SV_Position;
};
VSOut VSMain(VSIn input) {
    VSOut o;
    o.pos = float4(input.pos, 1.0);
    return o;
}
"#;

    // Compute PSO 0: InlineConstants (b0) + RWStructuredBuffer<uint> (u0).
    // Writes 16 packed RGBA8 u32 entries derived from (seed + i * mul).
    const CS0_HLSL: &str = r#"
cbuffer Cs0Params : register(b0) {
    uint4 g_params; // x = tile_id, y = r_base, z = g_base, w = b_base
};
RWStructuredBuffer<uint> g_buf : register(u0);

[numthreads(16, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= 16u) {
        return;
    }
    uint r = (g_params.y + i * 7u) & 255u;
    uint g = (g_params.z + i * 11u) & 255u;
    uint b = (g_params.w + i * 13u) & 255u;
    g_buf[i] = r | (g << 8u) | (b << 16u) | (255u << 24u);
}
"#;

    // Compute PSO 1: Uniform CBV (b0) + StructuredBuffer<uint> (t0) + RWTexture2D<float4> (u0).
    // Fills a 16x16 scratch texture from g_buf[tile_id] modulated by CBV bias.
    const CS1_HLSL: &str = r#"
cbuffer Cs1Cbuf : register(b0) {
    float4 g_bias; // xyz = bias, w = tile_index
};
StructuredBuffer<uint> g_buf : register(t0);
RWTexture2D<float4> g_tex : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 16u || tid.y >= 16u) {
        return;
    }
    uint idx = uint(g_bias.w + 0.5) & 15u;
    uint packed = g_buf[idx];
    float3 base = float3(
        float(packed & 255u) / 255.0,
        float((packed >> 8u) & 255u) / 255.0,
        float((packed >> 16u) & 255u) / 255.0
    );
    float checker = (((tid.x >> 2u) + (tid.y >> 2u)) & 1u) != 0u ? 0.12 : 0.0;
    float3 c = saturate(base * 0.5 + g_bias.xyz + float3(checker, checker * 0.5, 0.0));
    g_tex[tid.xy] = float4(c, 1.0);
}
"#;

    // Graphics PSO 0: InlineConstants (b0) only.
    const PS0_HLSL: &str = r#"
cbuffer G0Const : register(b0) {
    float4 g_col;
};
float4 PSMain() : SV_Target0 {
    return g_col;
}
"#;

    // Graphics PSO 1: Uniform CBV (b0) + StructuredBuffer<uint> (t0).
    const PS1_HLSL: &str = r#"
cbuffer G1Cbuf : register(b0) {
    float4 g_scale_idx; // xyz = scale, w = index
};
StructuredBuffer<uint> g_buf : register(t0);

float4 PSMain() : SV_Target0 {
    uint idx = uint(g_scale_idx.w + 0.5) & 15u;
    uint packed = g_buf[idx];
    float3 base = float3(
        float(packed & 255u) / 255.0,
        float((packed >> 8u) & 255u) / 255.0,
        float((packed >> 16u) & 255u) / 255.0
    );
    return float4(saturate(base * g_scale_idx.xyz), 1.0);
}
"#;

    // Graphics PSO 2: InlineConstants (b0) + Texture2D (t0) + Sampler (s0).
    const PS2_HLSL: &str = r#"
cbuffer G2Const : register(b0) {
    float4 g_tint;
};
Texture2D<float4> g_tex : register(t0);
SamplerState      g_smp : register(s0);

struct PSIn {
    float4 pos : SV_Position;
};
float4 PSMain(PSIn input) : SV_Target0 {
    uint2 local_px = uint2(input.pos.xy) & 15u;
    float2 uv = (float2(local_px) + 0.5) / 16.0;
    float3 s = g_tex.SampleLevel(g_smp, uv, 0.0).rgb;
    return float4(saturate(s * g_tint.rgb + g_tint.a), 1.0);
}
"#;

    // Graphics PSO 3: Uniform CBV (b0) + Texture2D (t0) + StructuredBuffer<uint> (t1) + Sampler (s0).
    const PS3_HLSL: &str = r#"
cbuffer G3Cbuf : register(b0) {
    float4 g_mix; // x = tex_weight, y = buf_weight, z = add, w = idx
};
Texture2D<float4>      g_tex : register(t0);
StructuredBuffer<uint> g_buf : register(t1);
SamplerState           g_smp : register(s0);

struct PSIn {
    float4 pos : SV_Position;
};
float4 PSMain(PSIn input) : SV_Target0 {
    uint2 local_px = uint2(input.pos.xy) & 15u;
    float2 uv = (float2(local_px) + 0.5) / 16.0;
    float3 t = g_tex.SampleLevel(g_smp, uv, 0.0).rgb;
    uint idx = uint(g_mix.w + 0.5) & 15u;
    uint packed = g_buf[idx];
    float3 b = float3(
        float(packed & 255u) / 255.0,
        float((packed >> 8u) & 255u) / 255.0,
        float((packed >> 16u) & 255u) / 255.0
    );
    return float4(saturate(t * g_mix.x + b * g_mix.y + g_mix.z), 1.0);
}
"#;

    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "entry890_stress_vs",
        FULLSCREEN_VS_HLSL,
        "VSMain",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (cs0_spv, cs0_bindings) = compile_hlsl_stage(
        "entry890_stress_cs0",
        CS0_HLSL,
        "CSMain",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (cs1_spv, cs1_bindings) = compile_hlsl_stage(
        "entry890_stress_cs1",
        CS1_HLSL,
        "CSMain",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (ps0_spv, ps0_bindings) = compile_hlsl_stage(
        "entry890_stress_ps0",
        PS0_HLSL,
        "PSMain",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps1_spv, ps1_bindings) = compile_hlsl_stage(
        "entry890_stress_ps1",
        PS1_HLSL,
        "PSMain",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps2_spv, ps2_bindings) = compile_hlsl_stage(
        "entry890_stress_ps2",
        PS2_HLSL,
        "PSMain",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps3_spv, ps3_bindings) = compile_hlsl_stage(
        "entry890_stress_ps3",
        PS3_HLSL,
        "PSMain",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_cs0_cb = find_binding(&cs0_bindings, &[0], 0);
    let b_cs0_uav = find_binding(&cs0_bindings, &[4], 0);

    let b_cs1_cb = find_binding(&cs1_bindings, &[0], 0);
    let b_cs1_srv = find_binding(&cs1_bindings, &[2], 0);
    let b_cs1_uav = find_binding(&cs1_bindings, &[10], 0);

    let b_ps0_cb = find_binding(&ps0_bindings, &[0], 0);

    let b_ps1_cb = find_binding(&ps1_bindings, &[0], 0);
    let b_ps1_srv = find_binding(&ps1_bindings, &[2], 0);

    let b_ps2_cb = find_binding(&ps2_bindings, &[0], 0);
    let b_ps2_tex = find_binding(&ps2_bindings, &[1], 0);
    let b_ps2_smp = find_binding(&ps2_bindings, &[3], 0);

    let b_ps3_cb = find_binding(&ps3_bindings, &[0], 0);
    let b_ps3_tex = find_binding(&ps3_bindings, &[1], 0);
    let b_ps3_srv = find_binding(&ps3_bindings, &[2], 1);
    let b_ps3_smp = find_binding(&ps3_bindings, &[3], 0);

    let cpso0 = D3d12ExecComputePsoSpec {
        id: 890_4001,
        cs_spirv: cs0_spv,
        bindings: cs0_bindings,
    };
    let cpso1 = D3d12ExecComputePsoSpec {
        id: 890_4002,
        cs_spirv: cs1_spv,
        bindings: cs1_bindings,
    };
    let gpso0 = base_gfx_pso(
        890_4010,
        vs_spv.clone(),
        Some(ps0_spv),
        merge_bindings(&[&vs_bindings, &ps0_bindings]),
        vec![("POSITION".to_string(), 0, 0)],
        pos3_input_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    let gpso1 = base_gfx_pso(
        890_4011,
        vs_spv.clone(),
        Some(ps1_spv),
        merge_bindings(&[&vs_bindings, &ps1_bindings]),
        vec![("POSITION".to_string(), 0, 0)],
        pos3_input_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    let gpso2 = base_gfx_pso(
        890_4012,
        vs_spv.clone(),
        Some(ps2_spv),
        merge_bindings(&[&vs_bindings, &ps2_bindings]),
        vec![("POSITION".to_string(), 0, 0)],
        pos3_input_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    let gpso3 = base_gfx_pso(
        890_4013,
        vs_spv,
        Some(ps3_spv),
        merge_bindings(&[&vs_bindings, &ps3_bindings]),
        vec![("POSITION".to_string(), 0, 0)],
        pos3_input_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let mut vb_bytes = Vec::new();
    push_fullscreen_pos3_quad(&mut vb_bytes, 0.5);

    // Pack 16 distinct 256-byte-aligned CBV slots into one uniform buffer so each tile can bind
    // its own offset cleanly without CPU stalls!
    // Slots 0..16: CS1 bias CBVs (used on tiles with t % 4 == 2 or 3)
    // Slots 16..32: PS1 / PS3 CBVs (used on tiles with t % 4 == 1 or 3)
    let mut cb_bytes = vec![0u8; 32 * 256];
    let write_cb_f4 = |buf: &mut [u8], slot: usize, vals: [f32; 4]| {
        let base = slot * 256;
        for (i, v) in vals.iter().enumerate() {
            buf[base + i * 4..base + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
    };

    for t in 0..16usize {
        let cs1_bias = [
            0.10 + (t as f32) * 0.02,
            0.25 - (t as f32) * 0.01,
            0.05 + ((t % 5) as f32) * 0.06,
            t as f32,
        ];
        write_cb_f4(&mut cb_bytes, t, cs1_bias);

        if t % 4 == 1 {
            let ps1_scale = [
                0.70 + (t as f32) * 0.015,
                0.55 + ((t % 3) as f32) * 0.12,
                0.85 - (t as f32) * 0.02,
                t as f32,
            ];
            write_cb_f4(&mut cb_bytes, 16 + t, ps1_scale);
        } else if t % 4 == 3 {
            let ps3_mix = [0.55, 0.35, 0.05 + (t as f32) * 0.004, t as f32];
            write_cb_f4(&mut cb_bytes, 16 + t, ps3_mix);
        }
    }

    let rtv_pitch = aligned_pitch(IMG_W * 4);
    let id_vb = 890_4101;
    let id_cb = 890_4102;
    let id_sbuf = 890_4103;
    let id_scratch_tex = 890_4104;
    let id_rtv = 890_4105;
    let id_rb = 890_4106;

    let specs = vec![
        make_buffer_spec(id_vb, vb_bytes.len() as u64, true, false),
        make_buffer_spec(id_cb, cb_bytes.len() as u64, true, false),
        make_buffer_spec(id_sbuf, 256, false, false),
        make_tex2d_spec(
            id_scratch_tex,
            16,
            16,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            id_rtv,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(id_rb, u64::from(rtv_pitch * IMG_H), false, true),
    ];

    let mut cmds = vec![
        barrier_cmd(
            id_rtv,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rtv,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
    ];

    let mut sbuf_state = D3D12_RESOURCE_STATE_COMMON;
    let mut tex_state = D3D12_RESOURCE_STATE_COMMON;

    let mut cpu_ref = vec![[0u8; 4]; (IMG_W * IMG_H) as usize];
    let mut sim_sbuf = [0u32; 16];
    let mut sim_tex = [[0.0f32; 3]; 16 * 16];

    for t in 0..16u32 {
        let tx = t % 4;
        let ty = t / 4;
        let x0 = tx * 16;
        let y0 = ty * 16;
        let mode = t % 4;

        // Every tile that uses buffer/texture updates them via compute dispatches first,
        // interleaving compute and graphics PSO + root-signature switches inside one submission.
        if mode == 1 || mode == 2 || mode == 3 {
            let r_base = (30 + t * 13) & 255;
            let g_base = (70 + t * 17) & 255;
            let b_base = (110 + t * 19) & 255;
            if sbuf_state != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
                cmds.push(barrier_cmd(
                    id_sbuf,
                    sbuf_state,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ));
                sbuf_state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            }
            cmds.push(D3d12ExecCommand::Dispatch {
                pso_id: cpso0.id,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: b_cs0_cb.spirv_binding,
                        kind: b_cs0_cb.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::InlineConstants {
                            words: vec![t, r_base, g_base, b_base],
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: b_cs0_uav.spirv_binding,
                        kind: b_cs0_uav.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: id_sbuf,
                            offset: 0,
                            size: 64,
                        },
                    },
                ],
                x: 1,
                y: 1,
                z: 1,
            });
            for (i, slot) in sim_sbuf.iter_mut().enumerate() {
                let iu = i as u32;
                let r = (r_base + iu * 7) & 255;
                let g = (g_base + iu * 11) & 255;
                let b = (b_base + iu * 13) & 255;
                *slot = r | (g << 8) | (b << 16) | (255 << 24);
            }
        }

        if mode == 2 || mode == 3 {
            cmds.push(barrier_cmd(
                id_sbuf,
                sbuf_state,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            ));
            sbuf_state = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

            if tex_state != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
                cmds.push(barrier_cmd(
                    id_scratch_tex,
                    tex_state,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ));
                tex_state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            }
            cmds.push(D3d12ExecCommand::Dispatch {
                pso_id: cpso1.id,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: b_cs1_cb.spirv_binding,
                        kind: b_cs1_cb.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::UniformBuffer {
                            resource_id: id_cb,
                            offset: u64::from(t) * 256,
                            size: 256,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: b_cs1_srv.spirv_binding,
                        kind: b_cs1_srv.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: id_sbuf,
                            offset: 0,
                            size: 64,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: b_cs1_uav.spirv_binding,
                        kind: b_cs1_uav.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageImage {
                            resource_id: id_scratch_tex,
                            mip_slice: 0,
                            first_array_slice: 0,
                            array_size: 1,
                            view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                        },
                    },
                ],
                x: 2,
                y: 2,
                z: 1,
            });

            let bias = [
                0.10 + (t as f32) * 0.02,
                0.25 - (t as f32) * 0.01,
                0.05 + ((t % 5) as f32) * 0.06,
            ];
            let packed = sim_sbuf[t as usize];
            let base = [
                f32::from((packed & 255) as u8) / 255.0,
                f32::from(((packed >> 8) & 255) as u8) / 255.0,
                f32::from(((packed >> 16) & 255) as u8) / 255.0,
            ];
            for ly in 0..16u32 {
                for lx in 0..16u32 {
                    let checker = if (((lx >> 2) + (ly >> 2)) & 1) != 0 {
                        0.12f32
                    } else {
                        0.0
                    };
                    let r = unorm8(base[0] * 0.5 + bias[0] + checker);
                    let g = unorm8(base[1] * 0.5 + bias[1] + checker * 0.5);
                    let b = unorm8(base[2] * 0.5 + bias[2]);
                    sim_tex[(ly * 16 + lx) as usize] = [
                        f32::from(r) / 255.0,
                        f32::from(g) / 255.0,
                        f32::from(b) / 255.0,
                    ];
                }
            }
        }

        // Transition resources needed by the upcoming graphics draw.
        if (mode == 1 || mode == 3) && sbuf_state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
            cmds.push(barrier_cmd(
                id_sbuf,
                sbuf_state,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            ));
            sbuf_state = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        }
        if (mode == 2 || mode == 3) && tex_state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
            cmds.push(barrier_cmd(
                id_scratch_tex,
                tex_state,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            ));
            tex_state = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        }

        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_rtv, 0)],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::SetViewports(vec![[
            x0 as f32, y0 as f32, 16.0, 16.0, 0.0, 1.0,
        ]]));
        cmds.push(D3d12ExecCommand::SetScissors(vec![[
            x0 as i32,
            y0 as i32,
            (x0 + 16) as i32,
            (y0 + 16) as i32,
        ]]));
        cmds.push(D3d12ExecCommand::SetTopology(
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
        ));
        cmds.push(D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(id_vb, 0, 12)],
        });

        match mode {
            0 => {
                let col = [
                    0.18 + (t as f32) * 0.04,
                    0.82 - (t as f32) * 0.03,
                    0.30 + ((t / 4) as f32) * 0.15,
                    1.0f32,
                ];
                cmds.push(D3d12ExecCommand::DrawInstanced {
                    pso_id: gpso0.id,
                    bindings: vec![D3d12ExecBoundSlot {
                        spirv_binding: b_ps0_cb.spirv_binding,
                        kind: b_ps0_cb.kind,
                        stages: SHADER_STAGE_FRAGMENT_BIT,
                        payload: D3d12ExecResolvedBinding::InlineConstants {
                            words: col.iter().map(|f| f.to_bits()).collect(),
                        },
                    }],
                    vertex_count: 6,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                });
                let exp = [unorm8(col[0]), unorm8(col[1]), unorm8(col[2]), 255];
                for ly in 0..16u32 {
                    for lx in 0..16u32 {
                        cpu_ref[((y0 + ly) * IMG_W + (x0 + lx)) as usize] = exp;
                    }
                }
            }
            1 => {
                cmds.push(D3d12ExecCommand::DrawInstanced {
                    pso_id: gpso1.id,
                    bindings: vec![
                        D3d12ExecBoundSlot {
                            spirv_binding: b_ps1_cb.spirv_binding,
                            kind: b_ps1_cb.kind,
                            stages: SHADER_STAGE_FRAGMENT_BIT,
                            payload: D3d12ExecResolvedBinding::UniformBuffer {
                                resource_id: id_cb,
                                offset: (16 + u64::from(t)) * 256,
                                size: 256,
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: b_ps1_srv.spirv_binding,
                            kind: b_ps1_srv.kind,
                            stages: SHADER_STAGE_FRAGMENT_BIT,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: id_sbuf,
                                offset: 0,
                                size: 64,
                            },
                        },
                    ],
                    vertex_count: 6,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                });
                let packed = sim_sbuf[t as usize];
                let base = [
                    f32::from((packed & 255) as u8) / 255.0,
                    f32::from(((packed >> 8) & 255) as u8) / 255.0,
                    f32::from(((packed >> 16) & 255) as u8) / 255.0,
                ];
                let scale = [
                    0.70 + (t as f32) * 0.015,
                    0.55 + ((t % 3) as f32) * 0.12,
                    0.85 - (t as f32) * 0.02,
                ];
                let exp = [
                    unorm8(base[0] * scale[0]),
                    unorm8(base[1] * scale[1]),
                    unorm8(base[2] * scale[2]),
                    255,
                ];
                for ly in 0..16u32 {
                    for lx in 0..16u32 {
                        cpu_ref[((y0 + ly) * IMG_W + (x0 + lx)) as usize] = exp;
                    }
                }
            }
            2 => {
                let tint = [0.85f32, 0.75, 0.90, 0.04 + (t as f32) * 0.005];
                cmds.push(D3d12ExecCommand::DrawInstanced {
                    pso_id: gpso2.id,
                    bindings: vec![
                        D3d12ExecBoundSlot {
                            spirv_binding: b_ps2_cb.spirv_binding,
                            kind: b_ps2_cb.kind,
                            stages: SHADER_STAGE_FRAGMENT_BIT,
                            payload: D3d12ExecResolvedBinding::InlineConstants {
                                words: tint.iter().map(|f| f.to_bits()).collect(),
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: b_ps2_tex.spirv_binding,
                            kind: b_ps2_tex.kind,
                            stages: SHADER_STAGE_FRAGMENT_BIT,
                            payload: D3d12ExecResolvedBinding::TextureSrv {
                                resource_id: id_scratch_tex,
                                most_detailed_mip: 0,
                                mip_levels: 1,
                                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                                shader_4_component_mapping:
                                    D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                                first_array_slice: 0,
                                array_size: 1,
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: b_ps2_smp.spirv_binding,
                            kind: b_ps2_smp.kind,
                            stages: SHADER_STAGE_FRAGMENT_BIT,
                            payload: point_clamp_sampler(),
                        },
                    ],
                    vertex_count: 6,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                });
                for ly in 0..16u32 {
                    for lx in 0..16u32 {
                        let s = sim_tex[(ly * 16 + lx) as usize];
                        cpu_ref[((y0 + ly) * IMG_W + (x0 + lx)) as usize] = [
                            unorm8(s[0] * tint[0] + tint[3]),
                            unorm8(s[1] * tint[1] + tint[3]),
                            unorm8(s[2] * tint[2] + tint[3]),
                            255,
                        ];
                    }
                }
            }
            _ => {
                cmds.push(D3d12ExecCommand::DrawInstanced {
                    pso_id: gpso3.id,
                    bindings: vec![
                        D3d12ExecBoundSlot {
                            spirv_binding: b_ps3_cb.spirv_binding,
                            kind: b_ps3_cb.kind,
                            stages: SHADER_STAGE_FRAGMENT_BIT,
                            payload: D3d12ExecResolvedBinding::UniformBuffer {
                                resource_id: id_cb,
                                offset: (16 + u64::from(t)) * 256,
                                size: 256,
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: b_ps3_tex.spirv_binding,
                            kind: b_ps3_tex.kind,
                            stages: SHADER_STAGE_FRAGMENT_BIT,
                            payload: D3d12ExecResolvedBinding::TextureSrv {
                                resource_id: id_scratch_tex,
                                most_detailed_mip: 0,
                                mip_levels: 1,
                                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                                shader_4_component_mapping:
                                    D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                                first_array_slice: 0,
                                array_size: 1,
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: b_ps3_srv.spirv_binding,
                            kind: b_ps3_srv.kind,
                            stages: SHADER_STAGE_FRAGMENT_BIT,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: id_sbuf,
                                offset: 0,
                                size: 64,
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: b_ps3_smp.spirv_binding,
                            kind: b_ps3_smp.kind,
                            stages: SHADER_STAGE_FRAGMENT_BIT,
                            payload: point_clamp_sampler(),
                        },
                    ],
                    vertex_count: 6,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                });
                let packed = sim_sbuf[t as usize];
                let b = [
                    f32::from((packed & 255) as u8) / 255.0,
                    f32::from(((packed >> 8) & 255) as u8) / 255.0,
                    f32::from(((packed >> 16) & 255) as u8) / 255.0,
                ];
                let add = 0.05 + (t as f32) * 0.004;
                for ly in 0..16u32 {
                    for lx in 0..16u32 {
                        let tv = sim_tex[(ly * 16 + lx) as usize];
                        cpu_ref[((y0 + ly) * IMG_W + (x0 + lx)) as usize] = [
                            unorm8(tv[0] * 0.55 + b[0] * 0.35 + add),
                            unorm8(tv[1] * 0.55 + b[1] * 0.35 + add),
                            unorm8(tv[2] * 0.55 + b[2] * 0.35 + add),
                            255,
                        ];
                    }
                }
            }
        }
    }

    cmds.push(barrier_cmd(
        id_rtv,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: id_rb,
        dst_offset: 0,
        row_pitch: rtv_pitch,
        width: IMG_W,
        height: IMG_H,
        src_tex_id: id_rtv,
        src_mip: 0,
        src_array_slice: 0,
    });

    let rb_len = (rtv_pitch * IMG_H) as usize;
    let report = exec
        .execute_batch(
            &specs,
            &[(id_vb, vb_bytes.as_slice()), (id_cb, cb_bytes.as_slice())],
            &[(id_rb, rb_len)],
            &[gpso0, gpso1, gpso2, gpso3],
            &[cpso0, cpso1],
            &cmds,
            None,
        )
        .expect("multipso 16-draw stress execute_batch failed");

    let rb = find_rb(&report.readback_buffers, id_rb);
    let mut max_diff = 0u8;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let got = read_rgba8(rb, rtv_pitch, x, y);
            let exp = cpu_ref[(y * IMG_W + x) as usize];
            let d = max_rgba_diff(got, exp);
            max_diff = max_diff.max(d);
            assert!(
                d <= 1,
                "{label}: pixel ({x},{y}) tile=({},{}) mismatch got={got:?} exp={exp:?} diff={d}",
                x / 16,
                y / 16
            );
        }
    }

    eprintln!(
        "[entry890 PASS] {label} on `{}`: 4096/4096 parity across 16 tiles / 4 gfx + 2 compute PSOs (max_diff={max_diff} LSB)",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[id_vb, id_cb, id_sbuf, id_scratch_tex, id_rtv, id_rb],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
