//! Entry #939: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **Compute Normal-Map Mip Re-Normalization + Toksvig Roughness AA
//!    (`entry939_compute_normal_mip_renorm_toksvig_aa_dual_adapter`):**
//!    - Uploads a high-frequency `64x64` normal + roughness map (`R32G32B32A32_FLOAT`, 4 mips)
//!      with alternating tilted normals and sharp base roughness (`0.08`) at mip 0.
//!    - Executes 3 compute mip-downsample passes (`mip 0 -> 1 -> 2 -> 3`) that average 2x2 normal
//!      blocks, re-normalize the averaged normal to unit length, and increase Toksvig roughness
//!      from normal-length variance `(1 - |n_avg|) / max(|n_avg|, 0.05)`.
//!    - Graphics pass renders GGX specular shading sampling mip 0 (left half) vs mip 2 (right half)
//!      via `SampleLevel`.
//!    - Readback verifies mip 2 and mip 3 normals are re-normalized (`|len - 1| < 1e-4`), mip
//!      roughness strictly increases (`r0 < r2 <= r3`), mip 2 produces a measurably softer specular
//!      peak than mip 0, all `4096/4096` shaded pixels match CPU reference, and strict zero-leak
//!      teardown.
//!
//! 2. **`BC4_UNORM` + `BC5_UNORM` Tangent Normal Shading
//!    (`entry939_bc4_bc5_unorm_tangent_normal_shading_dual_adapter`):**
//!    - Uploads valid pre-encoded `64x64` `BC4_UNORM` AO/height (including an 8-level interpolated
//!      4x4 block ramp) and `BC5_UNORM` tangent-normal XY textures across 4 quadrants.
//!    - Pixel shader reconstructs `Z = sqrt(saturate(1 - x^2 - y^2))` and shades with a directional
//!      light attenuated by BC4 occlusion into `R8G8B8A8_UNORM`.
//!    - Readback verifies exact normal tilt shading (lit quadrant vs away-tilted quadrant), exact
//!      BC4 attenuation ratio, 4x4 sub-block BC4 interpolation ramp, all `4096/4096` pixels against
//!      CPU BC4/BC5 decode reference, and strict zero-leak teardown.
//!
//! 3. **4-Slice `Texture2DArray` Chained `CopyTextureRegion` Blits
//!    (`entry939_tex2d_array_4slice_chained_copy_region_dual_adapter`):**
//!    - Uploads ONLY Slice 0 of a `32x32` 4-slice `R8G8B8A8_UNORM` `Texture2DArray` (base gradient
//!      plus Red top-left corner stamp).
//!    - Chains GPU-to-GPU `CopyTextureToTextureRegion` copies (`Slice 0 -> 1 -> 2 -> 3`) with
//!      per-subresource `EnhancedBarriers` and draws a distinct colored corner stamp on each hop
//!      (Green top-right on Slice 1, Blue bottom-left on Slice 2, Yellow bottom-right on Slice 3).
//!    - Composites all 4 slices via `Texture2DArray<float4>.Load()` into a `64x64` 2x2 grid RTV.
//!    - Readback verifies all `4096/4096` pixels exact: every slice carries inherited base plus all
//!      accumulated hop stamps, and strict zero-leak teardown.
//!
//! 4. **3-Buffer `R32_FLOAT` 2D Wave Equation Ripple Simulation
//!    (`entry939_r32f_3buf_wave2d_ripple_sim_dual_adapter`):**
//!    - Uploads a radially symmetric Gaussian impulse centered at `(32, 32)` into two `64x64`
//!      `R32_FLOAT` heightfields (`A`, `B`) and runs 3 rotating compute wave-equation steps
//!      (`u_next = 2*u_curr - u_prev + c^2 * laplacian(u_curr)`) across `(A, B -> C)`,
//!      `(B, C -> A)`, and `(C, A -> B)` with explicit UAV barriers.
//!    - Graphics pass renders finite-difference normal shading of the final `R32_FLOAT` heightfield
//!      into `R8G8B8A8_UNORM`.
//!    - Readback verifies all `4096/4096` `R32_FLOAT` heights match CPU reference (`< 1e-4`), exact
//!      4-way radial symmetry of the expanding ripple wavefront ring, all `4096/4096` shaded pixels
//!      match CPU reference, and strict zero-leak teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecEnhancedBarrier,
    D3d12ExecEnhancedTextureBarrier, D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement,
    D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::enhanced_barriers::{
    D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_COPY_SOURCE,
    D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_ACCESS_RENDER_TARGET,
    D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_LAYOUT_COPY_DEST,
    D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_LAYOUT_RENDER_TARGET,
    D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_BARRIER_SYNC_COPY,
    D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_SYNC_PIXEL_SHADING, D3D12_BARRIER_SYNC_RENDER_TARGET,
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

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_BC4_UNORM: u32 = 80;
const DXGI_FORMAT_BC5_UNORM: u32 = 83;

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

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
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
    let dir = std::env::temp_dir().join(format!("al_entry939_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry939 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry939] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry939 skip] {label}: executor init failed ({e:?})");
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

fn point_clamp_sampler(max_lod: f32) -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
        filter: 0, // D3D12_FILTER_MIN_MAG_MIP_POINT
        address_u: 3,
        address_v: 3,
        address_w: 3,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: 0,
        border_color: 0,
        custom_border_rgba: None,
        min_lod: 0.0,
        max_lod,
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

fn read_rgba32f(bytes: &[u8], pitch: u32, x: u32, y: u32) -> [f32; 4] {
    let off = (y * pitch + x * 16) as usize;
    [
        f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]),
        f32::from_le_bytes([
            bytes[off + 4],
            bytes[off + 5],
            bytes[off + 6],
            bytes[off + 7],
        ]),
        f32::from_le_bytes([
            bytes[off + 8],
            bytes[off + 9],
            bytes[off + 10],
            bytes[off + 11],
        ]),
        f32::from_le_bytes([
            bytes[off + 12],
            bytes[off + 13],
            bytes[off + 14],
            bytes[off + 15],
        ]),
    ]
}

fn read_r32f(bytes: &[u8], pitch: u32, x: u32, y: u32) -> f32 {
    let off = (y * pitch + x * 4) as usize;
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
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

fn unorm8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
    [v[0] / len, v[1] / len, v[2] / len]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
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
        "[entry939 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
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

fn push_pixel_quad(out: &mut Vec<f32>, dims: [u32; 2], rect: [u32; 4], z: f32) {
    let [w, h] = dims;
    let [x0, y0, x1, y1] = rect;
    let nx0 = (x0 as f32 / w as f32) * 2.0 - 1.0;
    let nx1 = (x1 as f32 / w as f32) * 2.0 - 1.0;
    let ny0 = 1.0 - (y0 as f32 / h as f32) * 2.0;
    let ny1 = 1.0 - (y1 as f32 / h as f32) * 2.0;
    let tl = [nx0, ny0, z, 1.0];
    let tr = [nx1, ny0, z, 1.0];
    let br = [nx1, ny1, z, 1.0];
    let bl = [nx0, ny1, z, 1.0];
    for pos in [tl, tr, br, tl, br, bl] {
        out.extend_from_slice(&pos);
    }
}

fn fullscreen_quad_pos_bytes(w: u32, h: u32) -> Vec<u8> {
    let mut verts = Vec::with_capacity(24);
    push_pixel_quad(&mut verts, [w, h], [0, 0, w, h], 0.5);
    f32s_to_bytes(&verts)
}

const POS_ONLY_VS_HLSL: &str = r#"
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

const SOLID_COLOR_PS_HLSL: &str = r#"
cbuffer ColorParams : register(b0) {
    float4 gColor;
};

struct PsIn {
    float4 pos : SV_Position;
};

float4 main(PsIn inp) : SV_Target0 {
    return gColor;
}
"#;

// ============================================================================
// Test 1: Compute Normal-Map Mip Re-Normalization + Toksvig Roughness AA
// ============================================================================

const TOKSVIG_MIP_CS_HLSL: &str = r#"
cbuffer MipParams : register(b0) {
    uint4 gDim;
};

RWTexture2D<float4> gSrc : register(u0);
RWTexture2D<float4> gDst : register(u1);

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= gDim.x || gid.y >= gDim.y) {
        return;
    }
    uint2 base = gid.xy * 2u;
    float4 s00 = gSrc[base + uint2(0u, 0u)];
    float4 s10 = gSrc[base + uint2(1u, 0u)];
    float4 s01 = gSrc[base + uint2(0u, 1u)];
    float4 s11 = gSrc[base + uint2(1u, 1u)];

    float3 n_avg = (s00.xyz + s10.xyz + s01.xyz + s11.xyz) * 0.25;
    float n_len = clamp(length(n_avg), 0.001, 1.0);
    float3 n_renorm = n_avg / n_len;

    float r_avg = (s00.w + s10.w + s01.w + s11.w) * 0.25;
    float toksvig_var = (1.0 - n_len) / max(n_len, 0.05);
    float r_new = clamp(sqrt(r_avg * r_avg + toksvig_var), 0.04, 0.99);

    gDst[gid.xy] = float4(n_renorm, r_new);
}
"#;

const TOKSVIG_SHADE_PS_HLSL: &str = r#"
Texture2D<float4> gNrmRough : register(t0);
SamplerState      gSamp     : register(s0);

struct PsIn {
    float4 pos : SV_Position;
};

float4 main(PsIn inp) : SV_Target0 {
    int2 p = int2(inp.pos.xy);
    float4 nr;
    if (p.x < 32) {
        float2 uv0 = float2((float(p.x) + 0.5) / 64.0, (float(p.y) + 0.5) / 64.0);
        nr = gNrmRough.SampleLevel(gSamp, uv0, 0.0);
    } else {
        int lx = (p.x - 32) / 2;
        int ly = p.y / 4;
        float2 uv2 = float2((float(lx) + 0.5) / 16.0, (float(ly) + 0.5) / 16.0);
        nr = gNrmRough.SampleLevel(gSamp, uv2, 2.0);
    }

    float3 N = normalize(nr.xyz);
    float rough = clamp(nr.w, 0.04, 0.99);

    float ty = (float(p.y - 32) / 32.0) * 1.4;
    float3 L = normalize(float3(0.0, ty, 1.0));
    float3 V = float3(0.0, 0.0, 1.0);
    float3 H = normalize(L + V);

    float ndoth = saturate(dot(N, H));
    float alpha = rough * rough;
    float a2 = alpha * alpha;
    float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    float ndf = a2 / (3.14159265 * denom * denom);
    float spec = (0.04 * ndf) / (1.0 + 0.04 * ndf);
    float base = 0.06;
    float out_v = saturate(base + 0.94 * spec);
    return float4(out_v, out_v * 0.96, out_v * 0.90, 1.0);
}
"#;

fn cpu_toksvig_mip0(w: u32, h: u32) -> Vec<[f32; 4]> {
    let mut out = vec![[0.0f32; 4]; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let parity = (x ^ y) & 1;
            let block_parity = ((x >> 1) ^ (y >> 1)) & 1;
            let n = if parity == 0 {
                // Flat texel so mip 0 has a sharp specular peak at H=(0,0,1).
                [0.0, 0.0, 1.0]
            } else {
                // Steep high-frequency microfacet tilt alternating across 2x2 blocks.
                let sx = if block_parity == 0 { 1.45 } else { -1.45 };
                let sy = if block_parity == 0 { 0.85 } else { -0.85 };
                normalize3([sx, sy, 1.0])
            };
            out[(y * w + x) as usize] = [n[0], n[1], n[2], 0.08];
        }
    }
    out
}

fn cpu_toksvig_downsample(src: &[[f32; 4]], src_w: u32, src_h: u32) -> Vec<[f32; 4]> {
    let dst_w = (src_w / 2).max(1);
    let dst_h = (src_h / 2).max(1);
    let mut out = vec![[0.0f32; 4]; (dst_w * dst_h) as usize];
    for y in 0..dst_h {
        for x in 0..dst_w {
            let s00 = src[((2 * y) * src_w + (2 * x)) as usize];
            let s10 = src[((2 * y) * src_w + (2 * x + 1)) as usize];
            let s01 = src[((2 * y + 1) * src_w + (2 * x)) as usize];
            let s11 = src[((2 * y + 1) * src_w + (2 * x + 1)) as usize];
            let n_avg = [
                (s00[0] + s10[0] + s01[0] + s11[0]) * 0.25,
                (s00[1] + s10[1] + s01[1] + s11[1]) * 0.25,
                (s00[2] + s10[2] + s01[2] + s11[2]) * 0.25,
            ];
            let n_len = (n_avg[0] * n_avg[0] + n_avg[1] * n_avg[1] + n_avg[2] * n_avg[2])
                .sqrt()
                .clamp(0.001, 1.0);
            let n_renorm = [n_avg[0] / n_len, n_avg[1] / n_len, n_avg[2] / n_len];
            let r_avg = (s00[3] + s10[3] + s01[3] + s11[3]) * 0.25;
            let toksvig_var = (1.0 - n_len) / n_len.max(0.05);
            let r_new = (r_avg * r_avg + toksvig_var).sqrt().clamp(0.04, 0.99);
            out[(y * dst_w + x) as usize] = [n_renorm[0], n_renorm[1], n_renorm[2], r_new];
        }
    }
    out
}

fn cpu_toksvig_shade_rgba(nr: [f32; 4], y: u32) -> [u8; 4] {
    let n = normalize3([nr[0], nr[1], nr[2]]);
    let rough = nr[3].clamp(0.04, 0.99);
    let ty = ((y as i32 - 32) as f32 / 32.0) * 1.4;
    let l = normalize3([0.0, ty, 1.0]);
    let v = [0.0, 0.0, 1.0];
    let h = normalize3([l[0] + v[0], l[1] + v[1], l[2] + v[2]]);
    let ndoth = dot3(n, h).clamp(0.0, 1.0);
    let alpha = rough * rough;
    let a2 = alpha * alpha;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let ndf = a2 / (std::f32::consts::PI * denom * denom);
    let spec = (0.04 * ndf) / (1.0 + 0.04 * ndf);
    let out_v = (0.06 + 0.94 * spec).clamp(0.0, 1.0);
    [
        unorm8(out_v),
        unorm8(out_v * 0.96),
        unorm8(out_v * 0.90),
        255,
    ]
}

#[test]
fn entry939_compute_normal_mip_renorm_toksvig_aa_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "compute_normal_mip_renorm_toksvig_aa";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH_MIP0: u32 = aligned_pitch(W * 16);
    const PITCH_MIP2: u32 = aligned_pitch(16 * 16);
    const PITCH_MIP3: u32 = aligned_pitch(8 * 16);
    const PITCH_RGBA8: u32 = aligned_pitch(W * 4);

    let mip0_cpu = cpu_toksvig_mip0(W, H);
    let mip1_cpu = cpu_toksvig_downsample(&mip0_cpu, 64, 64);
    let mip2_cpu = cpu_toksvig_downsample(&mip1_cpu, 32, 32);
    let mip3_cpu = cpu_toksvig_downsample(&mip2_cpu, 16, 16);

    let mut mip0_upload = vec![0u8; (PITCH_MIP0 * H) as usize];
    for y in 0..H {
        for x in 0..W {
            let v = mip0_cpu[(y * W + x) as usize];
            let off = (y * PITCH_MIP0 + x * 16) as usize;
            mip0_upload[off..off + 4].copy_from_slice(&v[0].to_le_bytes());
            mip0_upload[off + 4..off + 8].copy_from_slice(&v[1].to_le_bytes());
            mip0_upload[off + 8..off + 12].copy_from_slice(&v[2].to_le_bytes());
            mip0_upload[off + 12..off + 16].copy_from_slice(&v[3].to_le_bytes());
        }
    }
    let fs_vb_bytes = fullscreen_quad_pos_bytes(W, H);

    const BUF_MIP0_UP: u64 = 939_1001;
    const BUF_FS_VB: u64 = 939_1002;
    const TEX_NRM_ROUGH: u64 = 939_1003;
    const TEX_FINAL: u64 = 939_1004;
    const BUF_RB_MIP2: u64 = 939_1005;
    const BUF_RB_MIP3: u64 = 939_1006;
    const BUF_RB_FINAL: u64 = 939_1007;

    const PSO_MIP_CS: u64 = 939_1101;
    const PSO_SHADE: u64 = 939_1102;

    let (mip_cs_spv, mip_cs_b) = compile_hlsl_stage(
        "entry939_t1_mip_cs.hlsl",
        TOKSVIG_MIP_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry939_t1_vs.hlsl",
        POS_ONLY_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry939_t1_shade_ps.hlsl",
        TOKSVIG_SHADE_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_cs_cb = find_binding(&mip_cs_b, &[0], 0);
    let b_cs_src = find_binding(&mip_cs_b, &[10], 0);
    let b_cs_dst = find_binding(&mip_cs_b, &[10], 1);
    let b_ps_tex = find_binding(&ps_b, &[1], 0);
    let b_ps_samp = find_binding(&ps_b, &[3], 0);

    let pso_mip = D3d12ExecComputePsoSpec {
        id: PSO_MIP_CS,
        cs_spirv: mip_cs_spv,
        bindings: mip_cs_b,
    };
    let pso_shade = base_gfx_pso(
        PSO_SHADE,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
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
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );

    let rb_mip2_bytes = (PITCH_MIP2 * 16) as usize;
    let rb_mip3_bytes = (PITCH_MIP3 * 8) as usize;
    let rb_final_bytes = (PITCH_RGBA8 * H) as usize;

    let resources = vec![
        make_buffer_spec(BUF_MIP0_UP, mip0_upload.len() as u64, true, false),
        make_buffer_spec(BUF_FS_VB, fs_vb_bytes.len() as u64, true, false),
        make_tex2d_spec(
            TEX_NRM_ROUGH,
            W,
            H,
            4,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(TEX_FINAL, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB_MIP2, rb_mip2_bytes as u64, false, true),
        make_buffer_spec(BUF_RB_MIP3, rb_mip3_bytes as u64, false, true),
        make_buffer_spec(BUF_RB_FINAL, rb_final_bytes as u64, false, true),
    ];
    let resource_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();

    let mut commands = vec![
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_NRM_ROUGH,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: BUF_MIP0_UP,
            src_offset: 0,
            row_pitch: PITCH_MIP0,
            width: W,
            height: H,
            depth: 1,
        },
        barrier_cmd(
            TEX_NRM_ROUGH,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
    ];

    // 3 compute mip-downsample hops: 0->1 (32x32), 1->2 (16x16), 2->3 (8x8).
    for (src_mip, dst_mip, dst_dim) in [(0u32, 1u32, 32u32), (1, 2, 16), (2, 3, 8)] {
        let groups = dst_dim.div_ceil(8);
        commands.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_MIP_CS,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_cb.spirv_binding,
                    kind: b_cs_cb.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants {
                        words: vec![dst_dim, dst_dim, 0, 0],
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_src.spirv_binding,
                    kind: b_cs_src.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: TEX_NRM_ROUGH,
                        mip_slice: src_mip,
                        first_array_slice: 0,
                        array_size: 1,
                        view_dimension: 4,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_dst.spirv_binding,
                    kind: b_cs_dst.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: TEX_NRM_ROUGH,
                        mip_slice: dst_mip,
                        first_array_slice: 0,
                        array_size: 1,
                        view_dimension: 4,
                    },
                },
            ],
            x: groups,
            y: groups,
            z: 1,
        });
        commands.push(barrier_cmd(
            TEX_NRM_ROUGH,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ));
    }

    commands.extend([
        barrier_cmd(
            TEX_NRM_ROUGH,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_FINAL,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_FINAL,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_FINAL, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_FS_VB, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SHADE,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_ps_tex.spirv_binding,
                    kind: b_ps_tex.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_NRM_ROUGH, 0, 4),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_ps_samp.spirv_binding,
                    kind: b_ps_samp.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: point_clamp_sampler(3.0),
                },
            ],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_NRM_ROUGH,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_FINAL,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_MIP2,
            dst_offset: 0,
            row_pitch: PITCH_MIP2,
            width: 16,
            height: 16,
            src_tex_id: TEX_NRM_ROUGH,
            src_mip: 2,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_MIP3,
            dst_offset: 0,
            row_pitch: PITCH_MIP3,
            width: 8,
            height: 8,
            src_tex_id: TEX_NRM_ROUGH,
            src_mip: 3,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_FINAL,
            dst_offset: 0,
            row_pitch: PITCH_RGBA8,
            width: W,
            height: H,
            src_tex_id: TEX_FINAL,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let result = exec
        .execute_batch(
            &resources,
            &[(BUF_MIP0_UP, &mip0_upload), (BUF_FS_VB, &fs_vb_bytes)],
            &[
                (BUF_RB_MIP2, rb_mip2_bytes),
                (BUF_RB_MIP3, rb_mip3_bytes),
                (BUF_RB_FINAL, rb_final_bytes),
            ],
            &[pso_shade],
            &[pso_mip],
            &commands,
            None,
        )
        .expect("entry939 test 1 execute_batch");

    let rb_mip2 = find_rb(&result.readback_buffers, BUF_RB_MIP2);
    let rb_mip3 = find_rb(&result.readback_buffers, BUF_RB_MIP3);
    let rb_final = find_rb(&result.readback_buffers, BUF_RB_FINAL);

    let mut max_mip2_err = 0.0f32;
    let mut max_mip2_len_err = 0.0f32;
    let mut mip2_rough_sum = 0.0f32;
    for y in 0..16u32 {
        for x in 0..16u32 {
            let gpu = read_rgba32f(rb_mip2, PITCH_MIP2, x, y);
            let cpu = mip2_cpu[(y * 16 + x) as usize];
            let len = (gpu[0] * gpu[0] + gpu[1] * gpu[1] + gpu[2] * gpu[2]).sqrt();
            max_mip2_len_err = max_mip2_len_err.max((len - 1.0).abs());
            for c in 0..4 {
                max_mip2_err = max_mip2_err.max((gpu[c] - cpu[c]).abs());
            }
            mip2_rough_sum += gpu[3];
        }
    }
    let mip2_rough_avg = mip2_rough_sum / 256.0;

    let mut max_mip3_err = 0.0f32;
    let mut max_mip3_len_err = 0.0f32;
    let mut mip3_rough_sum = 0.0f32;
    for y in 0..8u32 {
        for x in 0..8u32 {
            let gpu = read_rgba32f(rb_mip3, PITCH_MIP3, x, y);
            let cpu = mip3_cpu[(y * 8 + x) as usize];
            let len = (gpu[0] * gpu[0] + gpu[1] * gpu[1] + gpu[2] * gpu[2]).sqrt();
            max_mip3_len_err = max_mip3_len_err.max((len - 1.0).abs());
            for c in 0..4 {
                max_mip3_err = max_mip3_err.max((gpu[c] - cpu[c]).abs());
            }
            mip3_rough_sum += gpu[3];
        }
    }
    let mip3_rough_avg = mip3_rough_sum / 64.0;

    let mut max_shade_diff = 0u8;
    let mut peak_mip0_r = 0u8;
    let mut peak_mip2_r = 0u8;
    for y in 0..H {
        for x in 0..W {
            let gpu = read_rgba8(rb_final, PITCH_RGBA8, x, y);
            let nr = if x < 32 {
                peak_mip0_r = peak_mip0_r.max(gpu[0]);
                mip0_cpu[(y * W + x) as usize]
            } else {
                peak_mip2_r = peak_mip2_r.max(gpu[0]);
                let lx = (x - 32) / 2;
                let ly = y / 4;
                mip2_cpu[(ly * 16 + lx) as usize]
            };
            let cpu = cpu_toksvig_shade_rgba(nr, y);
            max_shade_diff = max_shade_diff.max(max_rgba_diff(gpu, cpu));
        }
    }

    eprintln!(
        "[entry939] {label} on `{}`: mip2_rough={mip2_rough_avg:.4} mip3_rough={mip3_rough_avg:.4} max_mip2_err={max_mip2_err:.6} max_mip3_err={max_mip3_err:.6} max_len_err={:.6} peak_mip0_r={peak_mip0_r} peak_mip2_r={peak_mip2_r} max_shade_diff={max_shade_diff}",
        caps.device_name,
        max_mip2_len_err.max(max_mip3_len_err),
    );

    assert!(
        max_mip2_len_err < 1e-4 && max_mip3_len_err < 1e-4,
        "re-normalized mip normals must have unit length"
    );
    assert!(
        max_mip2_err < 1e-4 && max_mip3_err < 1e-4,
        "compute Toksvig mip levels must match CPU reference"
    );
    assert!(
        mip2_rough_avg > 0.35 && mip3_rough_avg >= mip2_rough_avg - 1e-4,
        "Toksvig roughness must increase substantially from mip 0 (0.08) to mip 2 ({mip2_rough_avg:.4}) and mip 3 ({mip3_rough_avg:.4})"
    );
    assert!(
        peak_mip0_r >= 240 && peak_mip2_r <= 160 && peak_mip0_r > peak_mip2_r + 80,
        "mip 2 must produce a measurably softer specular peak than mip 0 (mip0={peak_mip0_r}, mip2={peak_mip2_r})"
    );
    assert!(
        max_shade_diff <= 2,
        "all 4096/4096 Toksvig shaded pixels must match CPU reference (max_diff={max_shade_diff})"
    );

    cleanup_and_check_leaks(&mut exec, &resource_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: BC4_UNORM + BC5_UNORM Tangent Normal Shading
// ============================================================================

const BC45_SHADE_PS_HLSL: &str = r#"
Texture2D<float4> gBc4Ao  : register(t0);
Texture2D<float4> gBc5Nrm : register(t1);
SamplerState      gSamp   : register(s0);

struct PsIn {
    float4 pos : SV_Position;
};

float4 main(PsIn inp) : SV_Target0 {
    int2 p = int2(inp.pos.xy);
    float2 uv = float2((float(p.x) + 0.5) / 64.0, (float(p.y) + 0.5) / 64.0);
    float ao = gBc4Ao.SampleLevel(gSamp, uv, 0.0).r;
    float2 nxy = gBc5Nrm.SampleLevel(gSamp, uv, 0.0).rg * 2.0 - 1.0;
    float nz = sqrt(saturate(1.0 - dot(nxy, nxy)));
    float3 N = normalize(float3(nxy, nz));
    float3 L = normalize(float3(0.6, 0.3, 0.75));
    float ndotl = saturate(dot(N, L));
    float lit = (0.10 + 0.90 * ndotl) * ao;
    return float4(lit, lit * 0.94, lit * 0.86, 1.0);
}
"#;

fn encode_bc4_solid(val: u8) -> [u8; 8] {
    [val, val, 0, 0, 0, 0, 0, 0]
}

fn encode_bc4_ramp(red0: u8, red1: u8) -> [u8; 8] {
    // 16 3-bit indices for 4x4 texels:
    // Row 0..3: columns 0,1,2,3 map to BC4 8-value palette indices [0, 2, 4, 7]
    // (strictly decreasing from red0 down toward red1 since red0 > red1).
    let col_idx = [0u64, 2, 4, 7];
    let mut bits = 0u64;
    for ty in 0..4u32 {
        for tx in 0..4u32 {
            let texel = ty * 4 + tx;
            let idx = col_idx[tx as usize] & 7;
            bits |= idx << (texel * 3);
        }
    }
    let idx_bytes = bits.to_le_bytes();
    [
        red0,
        red1,
        idx_bytes[0],
        idx_bytes[1],
        idx_bytes[2],
        idx_bytes[3],
        idx_bytes[4],
        idx_bytes[5],
    ]
}

fn decode_bc4_block_texel(block: [u8; 8], tx: u32, ty: u32) -> f32 {
    let r0 = block[0] as f32;
    let r1 = block[1] as f32;
    let mut bits = 0u64;
    for (i, &b) in block[2..8].iter().enumerate() {
        bits |= (b as u64) << (i * 8);
    }
    let idx = ((bits >> ((ty * 4 + tx) * 3)) & 7) as u32;
    let val = if block[0] > block[1] {
        match idx {
            0 => r0,
            1 => r1,
            2..=7 => ((8 - idx) as f32 * r0 + (idx - 1) as f32 * r1) / 7.0,
            _ => r0,
        }
    } else {
        match idx {
            0 => r0,
            1 => r1,
            2..=5 => ((6 - idx) as f32 * r0 + (idx - 1) as f32 * r1) / 5.0,
            6 => 0.0,
            _ => 255.0,
        }
    };
    val / 255.0
}

fn encode_bc5_solid(nx_u8: u8, ny_u8: u8) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&encode_bc4_solid(nx_u8));
    out[8..16].copy_from_slice(&encode_bc4_solid(ny_u8));
    out
}

fn cpu_bc45_shade_rgba(ao: f32, nxy_u: [f32; 2]) -> [u8; 4] {
    let nx = nxy_u[0] * 2.0 - 1.0;
    let ny = nxy_u[1] * 2.0 - 1.0;
    let nz = (1.0 - (nx * nx + ny * ny)).clamp(0.0, 1.0).sqrt();
    let n = normalize3([nx, ny, nz]);
    let l = normalize3([0.6, 0.3, 0.75]);
    let ndotl = dot3(n, l).clamp(0.0, 1.0);
    let lit = ((0.10 + 0.90 * ndotl) * ao).clamp(0.0, 1.0);
    [unorm8(lit), unorm8(lit * 0.94), unorm8(lit * 0.86), 255]
}

#[test]
fn entry939_bc4_bc5_unorm_tangent_normal_shading_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "bc4_bc5_unorm_tangent_normal_shading";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const BLOCKS_X: u32 = W / 4;
    const BLOCKS_Y: u32 = H / 4;
    const PITCH_BC4: u32 = aligned_pitch(BLOCKS_X * 8);
    const PITCH_BC5: u32 = aligned_pitch(BLOCKS_X * 16);
    const PITCH_RGBA8: u32 = aligned_pitch(W * 4);

    // Quadrant normal & AO definitions:
    // TL: normal (+0.6, +0.3), AO=1.0 (255) -> brightest (facing light)
    // TR: normal (-0.6, -0.3), AO=1.0 (255) -> dim (tilted away from light)
    // BL: normal (+0.6, +0.3), AO=90/255 (~0.353) -> attenuated copy of TL
    // BR: flat normal (0, 0, 1), AO=BC4 8-level ramp (240 -> 30) across each 4x4 block
    let nx_pos = ((0.6f32 * 0.5 + 0.5) * 255.0).round() as u8; // 204
    let ny_pos = ((0.3f32 * 0.5 + 0.5) * 255.0).round() as u8; // 166
    let nx_neg = ((-0.6f32 * 0.5 + 0.5) * 255.0).round() as u8; // 51
    let ny_neg = ((-0.3f32 * 0.5 + 0.5) * 255.0).round() as u8; // 89
    let n_flat = 128u8;

    let mut bc4_upload = vec![0u8; (PITCH_BC4 * BLOCKS_Y) as usize];
    let mut bc5_upload = vec![0u8; (PITCH_BC5 * BLOCKS_Y) as usize];
    let mut bc4_blocks = vec![[0u8; 8]; (BLOCKS_X * BLOCKS_Y) as usize];
    let mut bc5_blocks = vec![[0u8; 16]; (BLOCKS_X * BLOCKS_Y) as usize];

    for by in 0..BLOCKS_Y {
        for bx in 0..BLOCKS_X {
            let (b4, b5) = match (bx < 8, by < 8) {
                (true, true) => (encode_bc4_solid(255), encode_bc5_solid(nx_pos, ny_pos)),
                (false, true) => (encode_bc4_solid(255), encode_bc5_solid(nx_neg, ny_neg)),
                (true, false) => (encode_bc4_solid(90), encode_bc5_solid(nx_pos, ny_pos)),
                (false, false) => (encode_bc4_ramp(240, 30), encode_bc5_solid(n_flat, n_flat)),
            };
            bc4_blocks[(by * BLOCKS_X + bx) as usize] = b4;
            bc5_blocks[(by * BLOCKS_X + bx) as usize] = b5;
            let off4 = (by * PITCH_BC4 + bx * 8) as usize;
            bc4_upload[off4..off4 + 8].copy_from_slice(&b4);
            let off5 = (by * PITCH_BC5 + bx * 16) as usize;
            bc5_upload[off5..off5 + 16].copy_from_slice(&b5);
        }
    }

    let fs_vb_bytes = fullscreen_quad_pos_bytes(W, H);

    const BUF_BC4_UP: u64 = 939_2001;
    const BUF_BC5_UP: u64 = 939_2002;
    const BUF_FS_VB: u64 = 939_2003;
    const TEX_BC4_AO: u64 = 939_2004;
    const TEX_BC5_NRM: u64 = 939_2005;
    const TEX_FINAL: u64 = 939_2006;
    const BUF_RB_FINAL: u64 = 939_2007;

    const PSO_SHADE: u64 = 939_2101;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry939_t2_vs.hlsl",
        POS_ONLY_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry939_t2_ps.hlsl",
        BC45_SHADE_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_bc4 = find_binding(&ps_b, &[1], 0);
    let b_bc5 = find_binding(&ps_b, &[1], 1);
    let b_samp = find_binding(&ps_b, &[3], 0);

    let pso_shade = base_gfx_pso(
        PSO_SHADE,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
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
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );

    let rb_final_bytes = (PITCH_RGBA8 * H) as usize;
    let resources = vec![
        make_buffer_spec(BUF_BC4_UP, bc4_upload.len() as u64, true, false),
        make_buffer_spec(BUF_BC5_UP, bc5_upload.len() as u64, true, false),
        make_buffer_spec(BUF_FS_VB, fs_vb_bytes.len() as u64, true, false),
        make_tex2d_spec(TEX_BC4_AO, W, H, 1, DXGI_FORMAT_BC4_UNORM, false, false),
        make_tex2d_spec(TEX_BC5_NRM, W, H, 1, DXGI_FORMAT_BC5_UNORM, false, false),
        make_tex2d_spec(TEX_FINAL, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB_FINAL, rb_final_bytes as u64, false, true),
    ];
    let resource_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();

    let commands = vec![
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_BC4_AO,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: BUF_BC4_UP,
            src_offset: 0,
            row_pitch: PITCH_BC4,
            width: W,
            height: H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_BC5_NRM,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: BUF_BC5_UP,
            src_offset: 0,
            row_pitch: PITCH_BC5,
            width: W,
            height: H,
            depth: 1,
        },
        barrier_cmd(
            TEX_BC4_AO,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_BC5_NRM,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_FINAL,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_FINAL,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_FINAL, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_FS_VB, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SHADE,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_bc4.spirv_binding,
                    kind: b_bc4.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_BC4_AO, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_bc5.spirv_binding,
                    kind: b_bc5.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_BC5_NRM, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_samp.spirv_binding,
                    kind: b_samp.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: point_clamp_sampler(0.0),
                },
            ],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_FINAL,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_FINAL,
            dst_offset: 0,
            row_pitch: PITCH_RGBA8,
            width: W,
            height: H,
            src_tex_id: TEX_FINAL,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let result = exec
        .execute_batch(
            &resources,
            &[
                (BUF_BC4_UP, &bc4_upload),
                (BUF_BC5_UP, &bc5_upload),
                (BUF_FS_VB, &fs_vb_bytes),
            ],
            &[(BUF_RB_FINAL, rb_final_bytes)],
            &[pso_shade],
            &[],
            &commands,
            None,
        )
        .expect("entry939 test 2 execute_batch");

    let rb = find_rb(&result.readback_buffers, BUF_RB_FINAL);

    let mut max_diff = 0u8;
    for y in 0..H {
        for x in 0..W {
            let bx = x / 4;
            let by = y / 4;
            let tx = x % 4;
            let ty = y % 4;
            let b4 = bc4_blocks[(by * BLOCKS_X + bx) as usize];
            let b5 = bc5_blocks[(by * BLOCKS_X + bx) as usize];
            let ao = decode_bc4_block_texel(b4, tx, ty);
            let mut b5_r = [0u8; 8];
            let mut b5_g = [0u8; 8];
            b5_r.copy_from_slice(&b5[0..8]);
            b5_g.copy_from_slice(&b5[8..16]);
            let nx_u = decode_bc4_block_texel(b5_r, tx, ty);
            let ny_u = decode_bc4_block_texel(b5_g, tx, ty);
            let cpu = cpu_bc45_shade_rgba(ao, [nx_u, ny_u]);
            let gpu = read_rgba8(rb, PITCH_RGBA8, x, y);
            max_diff = max_diff.max(max_rgba_diff(gpu, cpu));
        }
    }

    let tl_r = read_rgba8(rb, PITCH_RGBA8, 16, 16)[0];
    let tr_r = read_rgba8(rb, PITCH_RGBA8, 48, 16)[0];
    let bl_r = read_rgba8(rb, PITCH_RGBA8, 16, 48)[0];
    let br_ramp = [
        read_rgba8(rb, PITCH_RGBA8, 40, 40)[0],
        read_rgba8(rb, PITCH_RGBA8, 41, 40)[0],
        read_rgba8(rb, PITCH_RGBA8, 42, 40)[0],
        read_rgba8(rb, PITCH_RGBA8, 43, 40)[0],
    ];
    let ao_ratio = bl_r as f32 / tl_r.max(1) as f32;

    eprintln!(
        "[entry939] {label} on `{}`: tl_r={tl_r} tr_r={tr_r} bl_r={bl_r} ao_ratio={ao_ratio:.3} br_ramp={br_ramp:?} max_diff={max_diff}",
        caps.device_name,
    );

    assert!(
        tl_r >= 240 && tr_r <= 90 && tl_r > tr_r + 140,
        "BC5 normal tilt must separate lit vs away-facing quadrants (tl={tl_r}, tr={tr_r})"
    );
    assert!(
        (ao_ratio - 90.0 / 255.0).abs() < 0.03,
        "BC4 AO attenuation ratio must match 90/255 ({ao_ratio:.3})"
    );
    assert!(
        br_ramp[0] > br_ramp[1] && br_ramp[1] > br_ramp[2] && br_ramp[2] > br_ramp[3],
        "BC4 4x4 block ramp must strictly decrease across interpolated indices ({br_ramp:?})"
    );
    assert!(
        max_diff <= 2,
        "all 4096/4096 BC4+BC5 shaded pixels must match CPU reference (max_diff={max_diff})"
    );

    cleanup_and_check_leaks(&mut exec, &resource_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: 4-Slice Texture2DArray Chained CopyTextureRegion Blits
// ============================================================================

const ARRAY_COMPOSITE_PS_HLSL: &str = r#"
Texture2DArray<float4> gSlices : register(t0);

struct PsIn {
    float4 pos : SV_Position;
};

float4 main(PsIn inp) : SV_Target0 {
    int2 p = int2(inp.pos.xy);
    int qx = (p.x >= 32) ? 1 : 0;
    int qy = (p.y >= 32) ? 1 : 0;
    int slice = qy * 2 + qx;
    int lx = p.x - qx * 32;
    int ly = p.y - qy * 32;
    return gSlices.Load(int4(lx, ly, slice, 0));
}
"#;

#[allow(clippy::too_many_arguments)]
fn tex_subres_barrier(
    resource_id: u64,
    first_slice: u32,
    num_slices: u32,
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
    layout_before: u32,
    layout_after: u32,
) -> D3d12ExecEnhancedBarrier {
    D3d12ExecEnhancedBarrier::Texture(D3d12ExecEnhancedTextureBarrier {
        sync_before,
        sync_after,
        access_before,
        access_after,
        layout_before,
        layout_after,
        resource_id,
        subresources: [0, 1, first_slice, num_slices, 0, 1],
        flags: 0,
    })
}

fn cpu_slice_base_rgba(x: u32, y: u32) -> [u8; 4] {
    if (2..10).contains(&x) && (2..10).contains(&y) {
        [240, 30, 30, 255] // Slice 0 Red TL stamp
    } else {
        let r = (30 + x * 4) as u8;
        let g = (40 + y * 4) as u8;
        let b = (90 + ((x + y) % 16) * 6) as u8;
        [r, g, b, 255]
    }
}

fn cpu_slice_expected_rgba(slice: u32, x: u32, y: u32) -> [u8; 4] {
    if slice >= 3 && (22..30).contains(&x) && (22..30).contains(&y) {
        return [245, 220, 35, 255]; // Hop 3 Yellow BR
    }
    if slice >= 2 && (2..10).contains(&x) && (22..30).contains(&y) {
        return [40, 100, 245, 255]; // Hop 2 Blue BL
    }
    if slice >= 1 && (22..30).contains(&x) && (2..10).contains(&y) {
        return [30, 235, 45, 255]; // Hop 1 Green TR
    }
    cpu_slice_base_rgba(x, y)
}

#[test]
fn entry939_tex2d_array_4slice_chained_copy_region_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "tex2d_array_4slice_chained_copy_region";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const SLICE_W: u32 = 32;
    const SLICE_H: u32 = 32;
    const GRID_W: u32 = 64;
    const GRID_H: u32 = 64;
    const PITCH_SLICE: u32 = aligned_pitch(SLICE_W * 4);
    const PITCH_GRID: u32 = aligned_pitch(GRID_W * 4);

    let mut slice0_upload = vec![0u8; (PITCH_SLICE * SLICE_H) as usize];
    for y in 0..SLICE_H {
        for x in 0..SLICE_W {
            let px = cpu_slice_base_rgba(x, y);
            let off = (y * PITCH_SLICE + x * 4) as usize;
            slice0_upload[off..off + 4].copy_from_slice(&px);
        }
    }

    let mut vb_tr = Vec::with_capacity(24);
    push_pixel_quad(&mut vb_tr, [SLICE_W, SLICE_H], [22, 2, 30, 10], 0.5);
    let vb_tr_bytes = f32s_to_bytes(&vb_tr);

    let mut vb_bl = Vec::with_capacity(24);
    push_pixel_quad(&mut vb_bl, [SLICE_W, SLICE_H], [2, 22, 10, 30], 0.5);
    let vb_bl_bytes = f32s_to_bytes(&vb_bl);

    let mut vb_br = Vec::with_capacity(24);
    push_pixel_quad(&mut vb_br, [SLICE_W, SLICE_H], [22, 22, 30, 30], 0.5);
    let vb_br_bytes = f32s_to_bytes(&vb_br);

    let fs_vb_bytes = fullscreen_quad_pos_bytes(GRID_W, GRID_H);

    const BUF_SLICE0_UP: u64 = 939_3001;
    const BUF_VB_TR: u64 = 939_3002;
    const BUF_VB_BL: u64 = 939_3003;
    const BUF_VB_BR: u64 = 939_3004;
    const BUF_FS_VB: u64 = 939_3005;
    const TEX_ARRAY: u64 = 939_3006;
    const TEX_GRID: u64 = 939_3007;
    const BUF_RB_GRID: u64 = 939_3008;

    const PSO_STAMP: u64 = 939_3101;
    const PSO_COMP: u64 = 939_3102;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry939_t3_vs.hlsl",
        POS_ONLY_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (stamp_ps_spv, stamp_ps_b) = compile_hlsl_stage(
        "entry939_t3_stamp_ps.hlsl",
        SOLID_COLOR_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (comp_ps_spv, comp_ps_b) = compile_hlsl_stage(
        "entry939_t3_comp_ps.hlsl",
        ARRAY_COMPOSITE_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_stamp_cb = find_binding(&stamp_ps_b, &[0], 0);
    let b_comp_arr = find_binding(&comp_ps_b, &[1, 8], 0);

    let pos_inputs = vec![("POSITION".to_string(), 0, 0)];
    let pos_elems = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_string(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];

    let pso_stamp = base_gfx_pso(
        PSO_STAMP,
        vs_spv.clone(),
        Some(stamp_ps_spv),
        merge_bindings(&[&vs_b, &stamp_ps_b]),
        pos_inputs.clone(),
        pos_elems.clone(),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );
    let pso_comp = base_gfx_pso(
        PSO_COMP,
        vs_spv,
        Some(comp_ps_spv),
        merge_bindings(&[&vs_b, &comp_ps_b]),
        pos_inputs,
        pos_elems,
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );

    let rb_grid_bytes = (PITCH_GRID * GRID_H) as usize;
    let resources = vec![
        make_buffer_spec(BUF_SLICE0_UP, slice0_upload.len() as u64, true, false),
        make_buffer_spec(BUF_VB_TR, vb_tr_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_VB_BL, vb_bl_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_VB_BR, vb_br_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_FS_VB, fs_vb_bytes.len() as u64, true, false),
        D3d12ExecResourceSpec {
            id: TEX_ARRAY,
            kind: D3d12ExecResourceKind::Texture {
                dimension: 3,
                width: SLICE_W,
                height: SLICE_H,
                depth_or_array_size: 4,
                mip_levels: 1,
                sample_count: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        make_tex2d_spec(
            TEX_GRID,
            GRID_W,
            GRID_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(BUF_RB_GRID, rb_grid_bytes as u64, false, true),
    ];
    let resource_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();

    let color_words = |rgba: [u8; 4]| -> Vec<u32> {
        rgba.iter().map(|&c| (c as f32 / 255.0).to_bits()).collect()
    };

    let mut commands = vec![
        // Upload ONLY Slice 0.
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_ARRAY,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: BUF_SLICE0_UP,
            src_offset: 0,
            row_pitch: PITCH_SLICE,
            width: SLICE_W,
            height: SLICE_H,
            depth: 1,
        },
    ];

    let hops: [(u32, u32, u64, [u8; 4]); 3] = [
        (0, 1, BUF_VB_TR, [30, 235, 45, 255]),
        (1, 2, BUF_VB_BL, [40, 100, 245, 255]),
        (2, 3, BUF_VB_BR, [245, 220, 35, 255]),
    ];

    for (src_slice, dst_slice, stamp_vb, stamp_rgba) in hops {
        let (src_sync_b, src_acc_b, src_lay_b) = if src_slice == 0 {
            (
                D3D12_BARRIER_SYNC_COPY.0,
                D3D12_BARRIER_ACCESS_COPY_DEST.0,
                D3D12_BARRIER_LAYOUT_COPY_DEST.0,
            )
        } else {
            (
                D3D12_BARRIER_SYNC_RENDER_TARGET.0,
                D3D12_BARRIER_ACCESS_RENDER_TARGET.0,
                D3D12_BARRIER_LAYOUT_RENDER_TARGET.0,
            )
        };
        commands.push(D3d12ExecCommand::EnhancedBarriers(vec![
            tex_subres_barrier(
                TEX_ARRAY,
                src_slice,
                1,
                src_sync_b,
                D3D12_BARRIER_SYNC_COPY.0,
                src_acc_b,
                D3D12_BARRIER_ACCESS_COPY_SOURCE.0,
                src_lay_b,
                D3D12_BARRIER_LAYOUT_COPY_SOURCE.0,
            ),
            tex_subres_barrier(
                TEX_ARRAY,
                dst_slice,
                1,
                D3D12_BARRIER_SYNC_NONE.0,
                D3D12_BARRIER_SYNC_COPY.0,
                D3D12_BARRIER_ACCESS_NO_ACCESS.0,
                D3D12_BARRIER_ACCESS_COPY_DEST.0,
                D3D12_BARRIER_LAYOUT_UNDEFINED.0,
                D3D12_BARRIER_LAYOUT_COPY_DEST.0,
            ),
        ]));
        commands.push(D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: TEX_ARRAY,
            dst_mip: 0,
            dst_array_slice: dst_slice,
            dst_offset: [0, 0, 0],
            src_id: TEX_ARRAY,
            src_mip: 0,
            src_array_slice: src_slice,
            src_offset: [0, 0, 0],
            extent: [SLICE_W, SLICE_H, 1],
        });
        commands.push(D3d12ExecCommand::EnhancedBarriers(vec![
            tex_subres_barrier(
                TEX_ARRAY,
                dst_slice,
                1,
                D3D12_BARRIER_SYNC_COPY.0,
                D3D12_BARRIER_SYNC_RENDER_TARGET.0,
                D3D12_BARRIER_ACCESS_COPY_DEST.0,
                D3D12_BARRIER_ACCESS_RENDER_TARGET.0,
                D3D12_BARRIER_LAYOUT_COPY_DEST.0,
                D3D12_BARRIER_LAYOUT_RENDER_TARGET.0,
            ),
        ]));
        commands.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: TEX_ARRAY,
                mip_slice: 0,
                first_array_slice: dst_slice,
                array_size: 1,
            }],
            dsv: None,
        });
        commands.push(D3d12ExecCommand::SetViewports(vec![[
            0.0,
            0.0,
            SLICE_W as f32,
            SLICE_H as f32,
            0.0,
            1.0,
        ]]));
        commands.push(D3d12ExecCommand::SetScissors(vec![[
            0,
            0,
            SLICE_W as i32,
            SLICE_H as i32,
        ]]));
        commands.push(D3d12ExecCommand::SetTopology(
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
        ));
        commands.push(D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(stamp_vb, 0, 16)],
        });
        commands.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_STAMP,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_stamp_cb.spirv_binding,
                kind: b_stamp_cb.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::InlineConstants {
                    words: color_words(stamp_rgba),
                },
            }],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
    }

    commands.extend([
        D3d12ExecCommand::EnhancedBarriers(vec![
            tex_subres_barrier(
                TEX_ARRAY,
                0,
                3,
                D3D12_BARRIER_SYNC_COPY.0,
                D3D12_BARRIER_SYNC_PIXEL_SHADING.0,
                D3D12_BARRIER_ACCESS_COPY_SOURCE.0,
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
                D3D12_BARRIER_LAYOUT_COPY_SOURCE.0,
                D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0,
            ),
            tex_subres_barrier(
                TEX_ARRAY,
                3,
                1,
                D3D12_BARRIER_SYNC_RENDER_TARGET.0,
                D3D12_BARRIER_SYNC_PIXEL_SHADING.0,
                D3D12_BARRIER_ACCESS_RENDER_TARGET.0,
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
                D3D12_BARRIER_LAYOUT_RENDER_TARGET.0,
                D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0,
            ),
        ]),
        barrier_cmd(
            TEX_GRID,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_GRID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_GRID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, GRID_W as f32, GRID_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, GRID_W as i32, GRID_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_FS_VB, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_COMP,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_comp_arr.spirv_binding,
                kind: b_comp_arr.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::TextureSrv {
                    resource_id: TEX_ARRAY,
                    most_detailed_mip: 0,
                    mip_levels: 1,
                    dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    view_dimension: 5, // D3D12_SRV_DIMENSION_TEXTURE2DARRAY
                    shader_4_component_mapping: 0x1688,
                    first_array_slice: 0,
                    array_size: 4,
                },
            }],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_GRID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_GRID,
            dst_offset: 0,
            row_pitch: PITCH_GRID,
            width: GRID_W,
            height: GRID_H,
            src_tex_id: TEX_GRID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let result = exec
        .execute_batch(
            &resources,
            &[
                (BUF_SLICE0_UP, &slice0_upload),
                (BUF_VB_TR, &vb_tr_bytes),
                (BUF_VB_BL, &vb_bl_bytes),
                (BUF_VB_BR, &vb_br_bytes),
                (BUF_FS_VB, &fs_vb_bytes),
            ],
            &[(BUF_RB_GRID, rb_grid_bytes)],
            &[pso_stamp, pso_comp],
            &[],
            &commands,
            None,
        )
        .expect("entry939 test 3 execute_batch");

    let rb = find_rb(&result.readback_buffers, BUF_RB_GRID);

    let mut exact = 0u32;
    let mut max_diff = 0u8;
    for y in 0..GRID_H {
        for x in 0..GRID_W {
            let qx = u32::from(x >= 32);
            let qy = u32::from(y >= 32);
            let slice = qy * 2 + qx;
            let lx = x - qx * 32;
            let ly = y - qy * 32;
            let cpu = cpu_slice_expected_rgba(slice, lx, ly);
            let gpu = read_rgba8(rb, PITCH_GRID, x, y);
            let d = max_rgba_diff(gpu, cpu);
            max_diff = max_diff.max(d);
            if d == 0 {
                exact += 1;
            }
        }
    }

    eprintln!(
        "[entry939] {label} on `{}`: exact={exact}/4096 max_diff={max_diff} s3_stamps=[TL:{:?}, TR:{:?}, BL:{:?}, BR:{:?}]",
        caps.device_name,
        read_rgba8(rb, PITCH_GRID, 32 + 5, 32 + 5),
        read_rgba8(rb, PITCH_GRID, 32 + 25, 32 + 5),
        read_rgba8(rb, PITCH_GRID, 32 + 5, 32 + 25),
        read_rgba8(rb, PITCH_GRID, 32 + 25, 32 + 25),
    );

    assert_eq!(
        exact, 4096,
        "all 4096/4096 2x2 grid pixels must match chained 4-slice copy + hop stamps exactly (max_diff={max_diff})"
    );

    cleanup_and_check_leaks(&mut exec, &resource_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: 3-Buffer R32_FLOAT 2D Wave Equation Ripple Simulation
// ============================================================================

const WAVE_STEP_CS_HLSL: &str = r#"
RWTexture2D<float> gPrev : register(u0);
RWTexture2D<float> gCurr : register(u1);
RWTexture2D<float> gNext : register(u2);

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= 64u || gid.y >= 64u) {
        return;
    }
    if (gid.x == 0u || gid.x == 63u || gid.y == 0u || gid.y == 63u) {
        gNext[gid.xy] = 0.0;
        return;
    }
    float c = gCurr[gid.xy];
    float p = gPrev[gid.xy];
    float l = gCurr[uint2(gid.x - 1u, gid.y)];
    float r = gCurr[uint2(gid.x + 1u, gid.y)];
    float u = gCurr[uint2(gid.x, gid.y - 1u)];
    float d = gCurr[uint2(gid.x, gid.y + 1u)];
    float lap = (l + r + u + d) - 4.0 * c;
    gNext[gid.xy] = 2.0 * c - p + 0.22 * lap;
}
"#;

const WAVE_SHADE_PS_HLSL: &str = r#"
Texture2D<float> gHeight : register(t0);

struct PsIn {
    float4 pos : SV_Position;
};

float4 main(PsIn inp) : SV_Target0 {
    int2 p = int2(inp.pos.xy);
    int xm = max(p.x - 1, 0);
    int xp = min(p.x + 1, 63);
    int ym = max(p.y - 1, 0);
    int yp = min(p.y + 1, 63);

    float hL = gHeight.Load(int3(xm, p.y, 0));
    float hR = gHeight.Load(int3(xp, p.y, 0));
    float hU = gHeight.Load(int3(p.x, ym, 0));
    float hD = gHeight.Load(int3(p.x, yp, 0));
    float hC = gHeight.Load(int3(p.x, p.y, 0));

    float hx = (hR - hL) * 4.0;
    float hy = (hD - hU) * 4.0;
    float3 N = normalize(float3(-hx, -hy, 1.0));
    float3 L = normalize(float3(0.5, -0.4, 0.76));
    float ndotl = saturate(dot(N, L));

    float3 base = float3(0.10, 0.32, 0.55) + float3(0.25, 0.30, 0.35) * saturate(hC + 0.5);
    float3 col = base * (0.25 + 0.75 * ndotl);
    return float4(saturate(col), 1.0);
}
"#;

fn cpu_wave_initial(w: u32, h: u32) -> Vec<f32> {
    let mut out = vec![0.0f32; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let dx = x as f32 - 32.0;
            let dy = y as f32 - 32.0;
            let r2 = dx * dx + dy * dy;
            out[(y * w + x) as usize] = if r2 <= 64.0 { (-r2 / 2.5).exp() } else { 0.0 };
        }
    }
    out
}

fn cpu_wave_step(prev: &[f32], curr: &[f32], w: u32, h: u32) -> Vec<f32> {
    let mut next = vec![0.0f32; (w * h) as usize];
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let c = curr[(y * w + x) as usize];
            let p = prev[(y * w + x) as usize];
            let l = curr[(y * w + (x - 1)) as usize];
            let r = curr[(y * w + (x + 1)) as usize];
            let u = curr[((y - 1) * w + x) as usize];
            let d = curr[((y + 1) * w + x) as usize];
            let lap = (l + r + u + d) - 4.0 * c;
            next[(y * w + x) as usize] = 2.0 * c - p + 0.22 * lap;
        }
    }
    next
}

fn cpu_wave_shade_rgba(height: &[f32], w: u32, h: u32, x: u32, y: u32) -> [u8; 4] {
    let xm = x.saturating_sub(1);
    let xp = (x + 1).min(w - 1);
    let ym = y.saturating_sub(1);
    let yp = (y + 1).min(h - 1);
    let hl = height[(y * w + xm) as usize];
    let hr = height[(y * w + xp) as usize];
    let hu = height[(ym * w + x) as usize];
    let hd = height[(yp * w + x) as usize];
    let hc = height[(y * w + x) as usize];

    let hx = (hr - hl) * 4.0;
    let hy = (hd - hu) * 4.0;
    let n = normalize3([-hx, -hy, 1.0]);
    let l = normalize3([0.5, -0.4, 0.76]);
    let ndotl = dot3(n, l).clamp(0.0, 1.0);
    let t = (hc + 0.5).clamp(0.0, 1.0);
    let k = 0.25 + 0.75 * ndotl;
    [
        unorm8((0.10 + 0.25 * t) * k),
        unorm8((0.32 + 0.30 * t) * k),
        unorm8((0.55 + 0.35 * t) * k),
        255,
    ]
}

#[test]
fn entry939_r32f_3buf_wave2d_ripple_sim_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "r32f_3buf_wave2d_ripple_sim";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH_R32F: u32 = aligned_pitch(W * 4);
    const PITCH_RGBA8: u32 = aligned_pitch(W * 4);

    let init_h = cpu_wave_initial(W, H);
    let step1_cpu = cpu_wave_step(&init_h, &init_h, W, H);
    let step2_cpu = cpu_wave_step(&init_h, &step1_cpu, W, H);
    let step3_cpu = cpu_wave_step(&step1_cpu, &step2_cpu, W, H);

    let mut init_upload = vec![0u8; (PITCH_R32F * H) as usize];
    for y in 0..H {
        for x in 0..W {
            let off = (y * PITCH_R32F + x * 4) as usize;
            init_upload[off..off + 4].copy_from_slice(&init_h[(y * W + x) as usize].to_le_bytes());
        }
    }
    let fs_vb_bytes = fullscreen_quad_pos_bytes(W, H);

    const BUF_INIT_UP: u64 = 939_4001;
    const BUF_FS_VB: u64 = 939_4002;
    const TEX_WAVE_A: u64 = 939_4003;
    const TEX_WAVE_B: u64 = 939_4004;
    const TEX_WAVE_C: u64 = 939_4005;
    const TEX_SHADED: u64 = 939_4006;
    const BUF_RB_HEIGHT: u64 = 939_4007;
    const BUF_RB_SHADED: u64 = 939_4008;

    const PSO_WAVE_CS: u64 = 939_4101;
    const PSO_SHADE: u64 = 939_4102;

    let (wave_cs_spv, wave_cs_b) = compile_hlsl_stage(
        "entry939_t4_wave_cs.hlsl",
        WAVE_STEP_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry939_t4_vs.hlsl",
        POS_ONLY_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry939_t4_shade_ps.hlsl",
        WAVE_SHADE_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_u_prev = find_binding(&wave_cs_b, &[10], 0);
    let b_u_curr = find_binding(&wave_cs_b, &[10], 1);
    let b_u_next = find_binding(&wave_cs_b, &[10], 2);
    let b_ps_h = find_binding(&ps_b, &[1], 0);

    let pso_wave = D3d12ExecComputePsoSpec {
        id: PSO_WAVE_CS,
        cs_spirv: wave_cs_spv,
        bindings: wave_cs_b,
    };
    let pso_shade = base_gfx_pso(
        PSO_SHADE,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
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
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );

    let rb_height_bytes = (PITCH_R32F * H) as usize;
    let rb_shaded_bytes = (PITCH_RGBA8 * H) as usize;

    let resources = vec![
        make_buffer_spec(BUF_INIT_UP, init_upload.len() as u64, true, false),
        make_buffer_spec(BUF_FS_VB, fs_vb_bytes.len() as u64, true, false),
        make_tex2d_spec(TEX_WAVE_A, W, H, 1, DXGI_FORMAT_R32_FLOAT, false, false),
        make_tex2d_spec(TEX_WAVE_B, W, H, 1, DXGI_FORMAT_R32_FLOAT, false, false),
        make_tex2d_spec(TEX_WAVE_C, W, H, 1, DXGI_FORMAT_R32_FLOAT, false, false),
        make_tex2d_spec(TEX_SHADED, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB_HEIGHT, rb_height_bytes as u64, false, true),
        make_buffer_spec(BUF_RB_SHADED, rb_shaded_bytes as u64, false, true),
    ];
    let resource_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();

    let uav_slot = |binding: D3d12ExecShaderBindingSpec, res_id: u64| D3d12ExecBoundSlot {
        spirv_binding: binding.spirv_binding,
        kind: binding.kind,
        stages: SHADER_STAGE_COMPUTE_BIT,
        payload: D3d12ExecResolvedBinding::StorageImage {
            resource_id: res_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            view_dimension: 4,
        },
    };

    let commands = vec![
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_WAVE_A,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: BUF_INIT_UP,
            src_offset: 0,
            row_pitch: PITCH_R32F,
            width: W,
            height: H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_WAVE_B,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: BUF_INIT_UP,
            src_offset: 0,
            row_pitch: PITCH_R32F,
            width: W,
            height: H,
            depth: 1,
        },
        barrier_cmd(
            TEX_WAVE_A,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            TEX_WAVE_B,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            TEX_WAVE_C,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Step 1: (A, B) -> C
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_WAVE_CS,
            bindings: vec![
                uav_slot(b_u_prev, TEX_WAVE_A),
                uav_slot(b_u_curr, TEX_WAVE_B),
                uav_slot(b_u_next, TEX_WAVE_C),
            ],
            x: 8,
            y: 8,
            z: 1,
        },
        barrier_cmd(
            TEX_WAVE_C,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Step 2: (B, C) -> A
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_WAVE_CS,
            bindings: vec![
                uav_slot(b_u_prev, TEX_WAVE_B),
                uav_slot(b_u_curr, TEX_WAVE_C),
                uav_slot(b_u_next, TEX_WAVE_A),
            ],
            x: 8,
            y: 8,
            z: 1,
        },
        barrier_cmd(
            TEX_WAVE_A,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Step 3: (C, A) -> B
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_WAVE_CS,
            bindings: vec![
                uav_slot(b_u_prev, TEX_WAVE_C),
                uav_slot(b_u_curr, TEX_WAVE_A),
                uav_slot(b_u_next, TEX_WAVE_B),
            ],
            x: 8,
            y: 8,
            z: 1,
        },
        barrier_cmd(
            TEX_WAVE_B,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_SHADED,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_SHADED,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_SHADED, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_FS_VB, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SHADE,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_ps_h.spirv_binding,
                kind: b_ps_h.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_WAVE_B, 0, 1),
            }],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_WAVE_B,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_SHADED,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_HEIGHT,
            dst_offset: 0,
            row_pitch: PITCH_R32F,
            width: W,
            height: H,
            src_tex_id: TEX_WAVE_B,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_SHADED,
            dst_offset: 0,
            row_pitch: PITCH_RGBA8,
            width: W,
            height: H,
            src_tex_id: TEX_SHADED,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let result = exec
        .execute_batch(
            &resources,
            &[(BUF_INIT_UP, &init_upload), (BUF_FS_VB, &fs_vb_bytes)],
            &[
                (BUF_RB_HEIGHT, rb_height_bytes),
                (BUF_RB_SHADED, rb_shaded_bytes),
            ],
            &[pso_shade],
            &[pso_wave],
            &commands,
            None,
        )
        .expect("entry939 test 4 execute_batch");

    let rb_h = find_rb(&result.readback_buffers, BUF_RB_HEIGHT);
    let rb_s = find_rb(&result.readback_buffers, BUF_RB_SHADED);

    let mut max_h_err = 0.0f32;
    let mut max_shade_diff = 0u8;
    for y in 0..H {
        for x in 0..W {
            let gpu_h = read_r32f(rb_h, PITCH_R32F, x, y);
            let cpu_h = step3_cpu[(y * W + x) as usize];
            max_h_err = max_h_err.max((gpu_h - cpu_h).abs());

            let gpu_s = read_rgba8(rb_s, PITCH_RGBA8, x, y);
            let cpu_s = cpu_wave_shade_rgba(&step3_cpu, W, H, x, y);
            max_shade_diff = max_shade_diff.max(max_rgba_diff(gpu_s, cpu_s));
        }
    }

    let h_center = read_r32f(rb_h, PITCH_R32F, 32, 32);
    let mut max_sym_err = 0.0f32;
    let mut ring_peak = f32::NEG_INFINITY;
    let mut ring_peak_r = 0u32;
    for d in 1..=10u32 {
        let hp_x = read_r32f(rb_h, PITCH_R32F, 32 + d, 32);
        let hm_x = read_r32f(rb_h, PITCH_R32F, 32 - d, 32);
        let hp_y = read_r32f(rb_h, PITCH_R32F, 32, 32 + d);
        let hm_y = read_r32f(rb_h, PITCH_R32F, 32, 32 - d);
        max_sym_err = max_sym_err
            .max((hp_x - hm_x).abs())
            .max((hp_x - hp_y).abs())
            .max((hp_x - hm_y).abs());
        if hp_x > ring_peak {
            ring_peak = hp_x;
            ring_peak_r = d;
        }
    }
    let far_corner = read_r32f(rb_h, PITCH_R32F, 2, 2);

    eprintln!(
        "[entry939] {label} on `{}`: h_center={h_center:.4} ring_peak={ring_peak:.4} (r={ring_peak_r}) far_corner={far_corner:.4} max_sym_err={max_sym_err:.6} max_h_err={max_h_err:.6} max_shade_diff={max_shade_diff}",
        caps.device_name,
    );

    assert!(
        max_h_err < 1e-4,
        "all 4096/4096 R32_FLOAT wave heights must match CPU reference (max_h_err={max_h_err})"
    );
    assert!(
        max_sym_err < 1e-5,
        "expanding ripple wavefront must be 4-way radially symmetric (max_sym_err={max_sym_err})"
    );
    assert!(
        ring_peak_r >= 2 && ring_peak > h_center + 0.15 && far_corner.abs() < 1e-5,
        "ripple wavefront crest must expand outward past center (center={h_center:.4}, peak={ring_peak:.4} at r={ring_peak_r})"
    );
    assert!(
        max_shade_diff <= 2,
        "all 4096/4096 finite-difference normal shaded pixels must match CPU reference (max_shade_diff={max_shade_diff})"
    );

    cleanup_and_check_leaks(&mut exec, &resource_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
