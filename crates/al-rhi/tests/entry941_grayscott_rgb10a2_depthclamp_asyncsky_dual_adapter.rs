//! Entry #941: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **8-Pass Gray-Scott Reaction-Diffusion `R16G16_FLOAT` Ping-Pong
//!    (`entry941_grayscott_r16g16f_8pass_pingpong_dual_adapter`):**
//!    - Uploads a `64x64` `R16G16_FLOAT` `(U, V)` initial concentration field (`U=1.0, V=0.0`
//!      background with a central `8x8` seed square at `U=0.5, V=0.25`).
//!    - Executes 8 compute diffusion steps alternating between two `R16G16_FLOAT` UAV textures
//!      (`Ping -> Pong -> Ping ...`) with explicit UAV barriers between every pass.
//!    - Graphics pass maps the final `(U, V)` field through a false-color ramp into
//!      `R8G8B8A8_UNORM`.
//!    - Readback verifies all `4096/4096` `R16G16_FLOAT` `(U, V)` texels match the CPU
//!      binary16-quantized Gray-Scott reference, exact 4-way radial symmetry, outward diffusion
//!      into the halo around the seed, all `4096/4096` false-color pixels, and strict zero-leak
//!      teardown.
//!
//! 2. **`R10G10B10A2_UNORM` 10-Bit HDR Gradient Precision vs `R8G8B8A8_UNORM`
//!    (`entry941_r10g10b10a2_10bit_gradient_vs_rgba8_dual_adapter`):**
//!    - Renders the exact same smooth low-intensity gradient (`0.0..0.1` across 128 pixels in R,
//!      `0.1..0.0` in G, `0.02..0.10` in B, and 4 horizontal 2-bit alpha bands `0/3, 1/3, 2/3, 3/3`
//!      in A) into both `R10G10B10A2_UNORM` (DXGI 24) and `R8G8B8A8_UNORM` (DXGI 28).
//!    - Readback unpacks the `10/10/10/2` bitfields and verifies every pixel against CPU
//!      quantization, confirms `R10G10B10A2_UNORM` preserves at least 3x more distinct gradient
//!      steps than `R8G8B8A8_UNORM` (`>= 95` vs `<= 27`), verifies zero cross-channel bitfield
//!      bleed across all 4 alpha bands, and strict zero-leak teardown.
//!
//! 3. **`DepthClipEnable = FALSE` Depth Clamping + `FrontCounterClockwise` Winding Flip Matrix
//!    (`entry941_depthclamp_frontccw_cull_matrix_dual_adapter`):**
//!    - Renders 6 non-overlapping regions into a `64x64` `R8G8B8A8_UNORM` RTV with a `D32_FLOAT`
//!      DSV cleared to `1.0`:
//!      - Region A1: Triangle A at `z = 1.5` with `DepthClipEnable = FALSE` (`depth_clamp_enable =
//!        true`, `LESS_EQUAL`) must clamp to `1.0` and render Green.
//!      - Region A0: Control triangle at `z = 1.5` with `DepthClipEnable = TRUE`
//!        (`depth_clamp_enable = false`) must be clipped to background.
//!      - Region B (`FrontCounterClockwise = TRUE` + `CULL_MODE_BACK`): CCW triangle renders Cyan
//!        while CW triangle is culled.
//!      - Region C (`FrontCounterClockwise = FALSE` + `CULL_MODE_FRONT`): CW triangle is culled
//!        while CCW triangle renders Yellow.
//!    - Readback verifies exact drawn vs culled/clipped regions and strict zero-leak teardown.
//!
//! 4. **Async `DIRECT` Skybox + `COMPUTE` Skinning Timeline Overlap
//!    (`entry941_async_direct_skybox_compute_skinning_timeline_dual_adapter`):**
//!    - Runs 4 consecutive multi-queue iterations sharing a single `ID3D12Fence` timeline:
//!      `DIRECT` uploads rest vertices (signal `base + 1`) -> concurrently `DIRECT` renders a
//!      zenith-to-horizon skybox gradient into the RTV while `COMPUTE` deforms the mesh vertices
//!      with a rotation + scale + translation skinning transform (wait `base + 1`, signal
//!      `base + 2`) -> `DIRECT` waits on `COMPUTE` (`base + 2`) and renders the deformed mesh over
//!      the preserved skybox (signal `base + 3`).
//!    - Readback verifies every deformed vertex position against CPU reference, verifies BOTH the
//!      skybox gradient and the overlaid deformed mesh pixels cleanly with zero race or deadlock,
//!      and strict zero-leak teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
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

const DXGI_FORMAT_R10G10B10A2_UNORM: u32 = 24;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R16G16_FLOAT: u32 = 34;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CULL_MODE_FRONT: u32 = 2;
const D3D12_CULL_MODE_BACK: u32 = 3;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_LESS_EQUAL: u32 = 4;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_STENCIL_OP_KEEP: u32 = 1;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

struct AdapterCaps {
    device_name: String,
    vendor_id: u32,
    device_id: u32,
    supports_depth_clamp: bool,
    supports_depth_clip_enable: bool,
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
    let dir = std::env::temp_dir().join(format!("al_entry941_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry941 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        vendor_id: info.vendor_id,
        device_id: info.device_id,
        supports_depth_clamp: vk_dev.supports_depth_clamp(),
        supports_depth_clip_enable: vk_dev.supports_depth_clip_enable(),
    };
    eprintln!(
        "[entry941] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} depth_clamp={} depth_clip_ext={}",
        caps.device_name,
        caps.vendor_id,
        caps.device_id,
        caps.supports_depth_clamp,
        caps.supports_depth_clip_enable,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry941 skip] {label}: executor init failed ({e:?})");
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

fn read_u32(bytes: &[u8], pitch: u32, x: u32, y: u32) -> u32 {
    let off = (y * pitch + x * 4) as usize;
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn max_rgba_diff(a: [u8; 4], b: [u8; 4]) -> u8 {
    a[0].abs_diff(b[0])
        .max(a[1].abs_diff(b[1]))
        .max(a[2].abs_diff(b[2]))
        .max(a[3].abs_diff(b[3]))
}

fn f32s_to_u32_words(vals: &[f32]) -> Vec<u32> {
    vals.iter().map(|&v| v.to_bits()).collect()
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

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let unbiased = exp - 127;
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let shift = (-14 - unbiased) as u32;
        let sub = (0x80_0000 | mant) >> (shift + 13);
        return sign | (sub as u16);
    }
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    let rounded_mant = mant + 0x1000;
    if rounded_mant >= 0x80_0000 {
        let next_exp = unbiased + 16;
        if next_exp >= 31 {
            return sign | 0x7c00;
        }
        return sign | ((next_exp as u16) << 10);
    }
    sign | (((unbiased + 15) as u16) << 10) | ((rounded_mant >> 13) as u16)
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        let f_mant = if mant != 0 {
            (mant << 13) | 0x40_0000
        } else {
            0
        };
        return f32::from_bits(sign | 0x7f80_0000 | f_mant);
    }
    let f_exp = (exp + 112) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

fn quantize_f16(v: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(v))
}

fn read_rg16f(bytes: &[u8], pitch: u32, x: u32, y: u32) -> [f32; 2] {
    let off = (y * pitch + x * 4) as usize;
    let u = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
    let v = u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]);
    [f16_bits_to_f32(u), f16_bits_to_f32(v)]
}

fn unpack_r10g10b10a2_unorm(word: u32) -> [u32; 4] {
    [
        word & 0x3ff,
        (word >> 10) & 0x3ff,
        (word >> 20) & 0x3ff,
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

    let (mat_res, mat_heaps) = exec.materialized_ids();
    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry941 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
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
// Test 1: 8-Pass Gray-Scott Reaction-Diffusion R16G16_FLOAT Ping-Pong
// ============================================================================

const GRAYSCOTT_STEP_CS_HLSL: &str = r#"
cbuffer GrayScottParams : register(b0) {
    float4 gCoeffs; // (Du, Dv, F, k)
};

RWTexture2D<float2> gSrc : register(u0);
RWTexture2D<float2> gDst : register(u1);

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= 64u || gid.y >= 64u) {
        return;
    }
    int2 p = int2(gid.xy);
    int2 pL = int2(max(p.x - 1, 0), p.y);
    int2 pR = int2(min(p.x + 1, 63), p.y);
    int2 pU = int2(p.x, max(p.y - 1, 0));
    int2 pD = int2(p.x, min(p.y + 1, 63));

    float2 c = gSrc[p];
    float2 lap = gSrc[pL] + gSrc[pR] + gSrc[pU] + gSrc[pD] - 4.0 * c;

    float u = c.x;
    float v = c.y;
    float uvv = u * v * v;

    float Du = gCoeffs.x;
    float Dv = gCoeffs.y;
    float F  = gCoeffs.z;
    float k  = gCoeffs.w;

    float u_next = saturate(u + (Du * lap.x - uvv + F * (1.0 - u)));
    float v_next = saturate(v + (Dv * lap.y + uvv - (F + k) * v));
    gDst[p] = float2(u_next, v_next);
}
"#;

const GRAYSCOTT_RAMP_PS_HLSL: &str = r#"
Texture2D<float2> gField : register(t0);

struct PsIn {
    float4 pos : SV_Position;
};

float4 main(PsIn inp) : SV_Target0 {
    int2 p = int2(inp.pos.xy);
    float2 uv = gField.Load(int3(p, 0));
    float u = uv.x;
    float v = uv.y;
    float r = saturate(v * 3.0);
    float g = saturate(u * 0.5 + v * 1.2);
    float b = saturate(1.0 - u + v * 0.5);
    return float4(r, g, b, 1.0);
}
"#;

fn cpu_grayscott_init(w: u32, h: u32) -> Vec<[f32; 2]> {
    let mut grid = vec![[1.0f32, 0.0f32]; (w * h) as usize];
    for y in 28..36 {
        for x in 28..36 {
            grid[(y * w + x) as usize] = [0.5, 0.25];
        }
    }
    grid
}

fn cpu_grayscott_step(src: &[[f32; 2]], w: u32, h: u32, coeffs: [f32; 4]) -> Vec<[f32; 2]> {
    let [du, dv, f, k] = coeffs;
    let mut dst = vec![[0.0f32; 2]; (w * h) as usize];
    for y in 0..h {
        let yu = y.saturating_sub(1);
        let yd = (y + 1).min(h - 1);
        for x in 0..w {
            let xl = x.saturating_sub(1);
            let xr = (x + 1).min(w - 1);
            let c = src[(y * w + x) as usize];
            let l = src[(y * w + xl) as usize];
            let r = src[(y * w + xr) as usize];
            let u_nb = src[(yu * w + x) as usize];
            let d_nb = src[(yd * w + x) as usize];
            let lap_u = l[0] + r[0] + u_nb[0] + d_nb[0] - 4.0 * c[0];
            let lap_v = l[1] + r[1] + u_nb[1] + d_nb[1] - 4.0 * c[1];
            let u = c[0];
            let v = c[1];
            let uvv = u * v * v;
            let u_next = (u + (du * lap_u - uvv + f * (1.0 - u))).clamp(0.0, 1.0);
            let v_next = (v + (dv * lap_v + uvv - (f + k) * v)).clamp(0.0, 1.0);
            dst[(y * w + x) as usize] = [quantize_f16(u_next), quantize_f16(v_next)];
        }
    }
    dst
}

fn cpu_grayscott_ramp_rgba(uv: [f32; 2]) -> [u8; 4] {
    let u = uv[0];
    let v = uv[1];
    [
        unorm8((v * 3.0).clamp(0.0, 1.0)),
        unorm8((u * 0.5 + v * 1.2).clamp(0.0, 1.0)),
        unorm8((1.0 - u + v * 0.5).clamp(0.0, 1.0)),
        255,
    ]
}

#[test]
fn entry941_grayscott_r16g16f_8pass_pingpong_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "grayscott_r16g16f_8pass_pingpong";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const STEPS: usize = 8;
    const PITCH_RG16F: u32 = aligned_pitch(W * 4);
    const PITCH_RGBA8: u32 = aligned_pitch(W * 4);
    const COEFFS: [f32; 4] = [0.16, 0.08, 0.035, 0.065];

    let init_cpu = cpu_grayscott_init(W, H);
    let mut cpu_cur = init_cpu.clone();
    for _ in 0..STEPS {
        cpu_cur = cpu_grayscott_step(&cpu_cur, W, H, COEFFS);
    }

    let mut init_upload = vec![0u8; (PITCH_RG16F * H) as usize];
    for y in 0..H {
        for x in 0..W {
            let uv = init_cpu[(y * W + x) as usize];
            let off = (y * PITCH_RG16F + x * 4) as usize;
            init_upload[off..off + 2].copy_from_slice(&f32_to_f16_bits(uv[0]).to_le_bytes());
            init_upload[off + 2..off + 4].copy_from_slice(&f32_to_f16_bits(uv[1]).to_le_bytes());
        }
    }
    let fs_vb_bytes = fullscreen_quad_pos_bytes(W, H);

    const BUF_INIT_UP: u64 = 941_1001;
    const BUF_FS_VB: u64 = 941_1002;
    const TEX_PING: u64 = 941_1003;
    const TEX_PONG: u64 = 941_1004;
    const TEX_FINAL: u64 = 941_1005;
    const BUF_RB_FIELD: u64 = 941_1006;
    const BUF_RB_FINAL: u64 = 941_1007;

    const PSO_GS_CS: u64 = 941_1101;
    const PSO_RAMP_GFX: u64 = 941_1102;

    let (cs_spv, cs_b) = compile_hlsl_stage(
        "entry941_t1_grayscott_cs.hlsl",
        GRAYSCOTT_STEP_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry941_t1_vs.hlsl",
        POS_ONLY_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry941_t1_ramp_ps.hlsl",
        GRAYSCOTT_RAMP_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_cs_cb = find_binding(&cs_b, &[0], 0);
    let b_cs_src = find_binding(&cs_b, &[10], 0);
    let b_cs_dst = find_binding(&cs_b, &[10], 1);
    let b_ps_field = find_binding(&ps_b, &[1], 0);

    let pso_cs = D3d12ExecComputePsoSpec {
        id: PSO_GS_CS,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };
    let pso_ramp = base_gfx_pso(
        PSO_RAMP_GFX,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        vec![("POSITION".to_string(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: 2,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );

    let resources = vec![
        make_buffer_spec(BUF_INIT_UP, init_upload.len() as u64, true, false),
        make_buffer_spec(BUF_FS_VB, fs_vb_bytes.len() as u64, true, false),
        make_tex2d_spec(TEX_PING, W, H, 1, DXGI_FORMAT_R16G16_FLOAT, false, false),
        make_tex2d_spec(TEX_PONG, W, H, 1, DXGI_FORMAT_R16G16_FLOAT, false, false),
        make_tex2d_spec(TEX_FINAL, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB_FIELD, u64::from(PITCH_RG16F * H), false, true),
        make_buffer_spec(BUF_RB_FINAL, u64::from(PITCH_RGBA8 * H), false, true),
    ];
    let coeffs_words = f32s_to_u32_words(&COEFFS);

    let mut cmds = vec![
        barrier_cmd(
            TEX_PING,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_PING,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: BUF_INIT_UP,
            src_offset: 0,
            row_pitch: PITCH_RG16F,
            width: W,
            height: H,
            depth: 1,
        },
        barrier_cmd(
            TEX_PING,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            TEX_PONG,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
    ];

    for step in 0..STEPS {
        let (src_id, dst_id) = if step % 2 == 0 {
            (TEX_PING, TEX_PONG)
        } else {
            (TEX_PONG, TEX_PING)
        };
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_GS_CS,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_cb.spirv_binding,
                    kind: b_cs_cb.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants {
                        words: coeffs_words.clone(),
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_src.spirv_binding,
                    kind: b_cs_src.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: src_id,
                        mip_slice: 0,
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
                        resource_id: dst_id,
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
        });
        cmds.push(barrier_cmd(
            dst_id,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ));
    }

    // After 8 steps (even count), final (U, V) resides in TEX_PING.
    cmds.extend([
        barrier_cmd(
            TEX_PING,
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
            pso_id: PSO_RAMP_GFX,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_ps_field.spirv_binding,
                kind: b_ps_field.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_PING, 0, 1),
            }],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_PING,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_FIELD,
            dst_offset: 0,
            row_pitch: PITCH_RG16F,
            src_tex_id: TEX_PING,
            src_mip: 0,
            src_array_slice: 0,
            width: W,
            height: H,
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
            src_tex_id: TEX_FINAL,
            src_mip: 0,
            src_array_slice: 0,
            width: W,
            height: H,
        },
    ]);

    let result = exec
        .execute_batch(
            &resources,
            &[(BUF_INIT_UP, &init_upload), (BUF_FS_VB, &fs_vb_bytes)],
            &[
                (BUF_RB_FIELD, (PITCH_RG16F * H) as usize),
                (BUF_RB_FINAL, (PITCH_RGBA8 * H) as usize),
            ],
            &[pso_ramp],
            &[pso_cs],
            &cmds,
            None,
        )
        .expect("entry941 Test 1 execute_batch");

    let field_rb = find_rb(&result.readback_buffers, BUF_RB_FIELD);
    let final_rb = find_rb(&result.readback_buffers, BUF_RB_FINAL);

    let mut max_u_err = 0.0f32;
    let mut max_v_err = 0.0f32;
    let mut max_sym_err = 0.0f32;
    let mut max_px_err = 0u8;

    for y in 0..H {
        for x in 0..W {
            let got = read_rg16f(field_rb, PITCH_RG16F, x, y);
            let want = cpu_cur[(y * W + x) as usize];
            max_u_err = max_u_err.max((got[0] - want[0]).abs());
            max_v_err = max_v_err.max((got[1] - want[1]).abs());

            let sym_x = (W - 1) - x;
            let sym_y = (H - 1) - y;
            let got_sym = read_rg16f(field_rb, PITCH_RG16F, sym_x, sym_y);
            max_sym_err = max_sym_err
                .max((got[0] - got_sym[0]).abs())
                .max((got[1] - got_sym[1]).abs());

            let got_px = read_rgba8(final_rb, PITCH_RGBA8, x, y);
            let want_px = cpu_grayscott_ramp_rgba(want);
            max_px_err = max_px_err.max(max_rgba_diff(got_px, want_px));
        }
    }

    let center_uv = read_rg16f(field_rb, PITCH_RG16F, 32, 32);
    let halo_uv = read_rg16f(field_rb, PITCH_RG16F, 26, 32);
    let far_uv = read_rg16f(field_rb, PITCH_RG16F, 2, 2);

    eprintln!(
        "[entry941 Test 1] `{}`: center=({:.4},{:.4}) halo(26,32)=({:.4},{:.4}) far(2,2)=({:.4},{:.4}) max_u_err={:.6} max_v_err={:.6} max_sym_err={:.6} max_px_err={}",
        caps.device_name,
        center_uv[0],
        center_uv[1],
        halo_uv[0],
        halo_uv[1],
        far_uv[0],
        far_uv[1],
        max_u_err,
        max_v_err,
        max_sym_err,
        max_px_err,
    );

    assert!(
        max_u_err < 3e-3 && max_v_err < 3e-3,
        "Gray-Scott R16G16_FLOAT mismatch vs CPU ref on `{}`: max_u_err={max_u_err} max_v_err={max_v_err}",
        caps.device_name,
    );
    assert!(
        max_sym_err < 1e-4,
        "Gray-Scott 4-way symmetry broken on `{}`: max_sym_err={max_sym_err}",
        caps.device_name,
    );
    assert!(
        halo_uv[1] > 0.005 && halo_uv[0] < 0.99,
        "Gray-Scott diffusion did not propagate into halo (26,32) on `{}`: halo={halo_uv:?}",
        caps.device_name,
    );
    assert!(
        (far_uv[0] - 1.0).abs() < 1e-3 && far_uv[1].abs() < 1e-3,
        "Gray-Scott far corner (2,2) corrupted on `{}`: far={far_uv:?}",
        caps.device_name,
    );
    assert!(
        max_px_err <= 2,
        "Gray-Scott false-color ramp mismatch on `{}`: max_px_err={max_px_err}",
        caps.device_name,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            BUF_INIT_UP,
            BUF_FS_VB,
            TEX_PING,
            TEX_PONG,
            TEX_FINAL,
            BUF_RB_FIELD,
            BUF_RB_FINAL,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: R10G10B10A2_UNORM 10-Bit Precision vs R8G8B8A8_UNORM
// ============================================================================

const GRADIENT_10BIT_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
};

float4 main(PsIn inp) : SV_Target0 {
    int2 p = int2(inp.pos.xy);
    float t = (float(p.x) + 0.5) / 128.0;
    float r = t * 0.1;
    float g = (1.0 - t) * 0.1;
    float b = 0.02 + 0.08 * t;
    float a = float(p.y / 4) / 3.0;
    return float4(r, g, b, a);
}
"#;

#[test]
fn entry941_r10g10b10a2_10bit_gradient_vs_rgba8_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "r10g10b10a2_10bit_gradient_vs_rgba8";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 128;
    const H: u32 = 16;
    const PITCH: u32 = aligned_pitch(W * 4);

    let fs_vb_bytes = fullscreen_quad_pos_bytes(W, H);

    const BUF_FS_VB: u64 = 941_2001;
    const TEX_R10: u64 = 941_2002;
    const TEX_R8: u64 = 941_2003;
    const BUF_RB_R10: u64 = 941_2004;
    const BUF_RB_R8: u64 = 941_2005;

    const PSO_R10: u64 = 941_2101;
    const PSO_R8: u64 = 941_2102;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry941_t2_vs.hlsl",
        POS_ONLY_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry941_t2_grad_ps.hlsl",
        GRADIENT_10BIT_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let merged_b = merge_bindings(&[&vs_b, &ps_b]);
    let vs_inputs = vec![("POSITION".to_string(), 0, 0)];
    let input_elems = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_string(),
        semantic_index: 0,
        dxgi_format: 2,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];

    let pso_r10 = base_gfx_pso(
        PSO_R10,
        vs_spv.clone(),
        Some(ps_spv.clone()),
        merged_b.clone(),
        vs_inputs.clone(),
        input_elems.clone(),
        &[DXGI_FORMAT_R10G10B10A2_UNORM],
        0,
    );
    let pso_r8 = base_gfx_pso(
        PSO_R8,
        vs_spv,
        Some(ps_spv),
        merged_b,
        vs_inputs,
        input_elems,
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );

    let resources = vec![
        make_buffer_spec(BUF_FS_VB, fs_vb_bytes.len() as u64, true, false),
        make_tex2d_spec(TEX_R10, W, H, 1, DXGI_FORMAT_R10G10B10A2_UNORM, false, true),
        make_tex2d_spec(TEX_R8, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB_R10, u64::from(PITCH * H), false, true),
        make_buffer_spec(BUF_RB_R8, u64::from(PITCH * H), false, true),
    ];

    let cmds = vec![
        barrier_cmd(
            TEX_R10,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_R10,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_R10, 0)],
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
            pso_id: PSO_R10,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_R8,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_R8,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_R8, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_R8,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_R10,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_R10,
            dst_offset: 0,
            row_pitch: PITCH,
            src_tex_id: TEX_R10,
            src_mip: 0,
            src_array_slice: 0,
            width: W,
            height: H,
        },
        barrier_cmd(
            TEX_R8,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_R8,
            dst_offset: 0,
            row_pitch: PITCH,
            src_tex_id: TEX_R8,
            src_mip: 0,
            src_array_slice: 0,
            width: W,
            height: H,
        },
    ];

    let result = exec
        .execute_batch(
            &resources,
            &[(BUF_FS_VB, &fs_vb_bytes)],
            &[
                (BUF_RB_R10, (PITCH * H) as usize),
                (BUF_RB_R8, (PITCH * H) as usize),
            ],
            &[pso_r10, pso_r8],
            &[],
            &cmds,
            None,
        )
        .expect("entry941 Test 2 execute_batch");

    let r10_rb = find_rb(&result.readback_buffers, BUF_RB_R10);
    let r8_rb = find_rb(&result.readback_buffers, BUF_RB_R8);

    let mut distinct_r10 = BTreeSet::new();
    let mut distinct_g10 = BTreeSet::new();
    let mut distinct_b10 = BTreeSet::new();
    let mut distinct_a10 = BTreeSet::new();
    let mut distinct_r8 = BTreeSet::new();

    let mut max_rgb10_err = 0u32;
    let mut max_r8_err = 0u8;

    for y in 0..H {
        let want_a2 = y / 4;
        let want_a8 = unorm8(want_a2 as f32 / 3.0);
        let mut prev_r10 = 0u32;
        let mut prev_g10 = 1023u32;
        for x in 0..W {
            let t = (x as f32 + 0.5) / 128.0;
            let rf = t * 0.1;
            let gf = (1.0 - t) * 0.1;
            let bf = 0.02 + 0.08 * t;

            let word = read_u32(r10_rb, PITCH, x, y);
            let [r10, g10, b10, a2] = unpack_r10g10b10a2_unorm(word);
            let want_r10 = (rf * 1023.0).round() as u32;
            let want_g10 = (gf * 1023.0).round() as u32;
            let want_b10 = (bf * 1023.0).round() as u32;

            max_rgb10_err = max_rgb10_err
                .max(r10.abs_diff(want_r10))
                .max(g10.abs_diff(want_g10))
                .max(b10.abs_diff(want_b10));
            assert_eq!(
                a2, want_a2,
                "R10G10B10A2 2-bit alpha mismatch at ({x},{y}) on `{}`: got {a2} want {want_a2} (word=0x{word:08x})",
                caps.device_name,
            );
            assert!(
                r10 >= prev_r10,
                "R10 non-monotonic at ({x},{y}) on `{}`: {r10} < {prev_r10}",
                caps.device_name,
            );
            assert!(
                g10 <= prev_g10,
                "G10 non-monotonic at ({x},{y}) on `{}`: {g10} > {prev_g10}",
                caps.device_name,
            );
            prev_r10 = r10;
            prev_g10 = g10;

            let rgba8 = read_rgba8(r8_rb, PITCH, x, y);
            let want_rgba8 = [unorm8(rf), unorm8(gf), unorm8(bf), want_a8];
            max_r8_err = max_r8_err.max(max_rgba_diff(rgba8, want_rgba8));

            if y == 0 {
                distinct_r10.insert(r10);
                distinct_g10.insert(g10);
                distinct_b10.insert(b10);
                distinct_r8.insert(rgba8[0]);
            }
            distinct_a10.insert(a2);
        }
    }

    eprintln!(
        "[entry941 Test 2] `{}`: distinct_r10={} distinct_g10={} distinct_b10={} distinct_a10={} distinct_r8={} max_rgb10_err={} max_r8_err={}",
        caps.device_name,
        distinct_r10.len(),
        distinct_g10.len(),
        distinct_b10.len(),
        distinct_a10.len(),
        distinct_r8.len(),
        max_rgb10_err,
        max_r8_err,
    );

    assert!(
        max_rgb10_err <= 1,
        "R10G10B10A2 quantization error > 1 LSB on `{}`: {max_rgb10_err}",
        caps.device_name,
    );
    assert!(
        max_r8_err <= 1,
        "R8G8B8A8 quantization error > 1 LSB on `{}`: {max_r8_err}",
        caps.device_name,
    );
    assert!(
        distinct_r10.len() >= 95,
        "R10G10B10A2 lost 10-bit gradient precision on `{}`: only {} distinct R steps",
        caps.device_name,
        distinct_r10.len(),
    );
    assert!(
        distinct_r8.len() <= 27,
        "R8G8B8A8 unexpected step count on `{}`: {}",
        caps.device_name,
        distinct_r8.len(),
    );
    assert!(
        distinct_r10.len() >= distinct_r8.len() * 3,
        "R10G10B10A2 ({}) not >= 3x finer than R8G8B8A8 ({}) on `{}`",
        distinct_r10.len(),
        distinct_r8.len(),
        caps.device_name,
    );
    assert_eq!(
        distinct_a10.len(),
        4,
        "R10G10B10A2 missing 2-bit alpha levels on `{}`: {distinct_a10:?}",
        caps.device_name,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[BUF_FS_VB, TEX_R10, TEX_R8, BUF_RB_R10, BUF_RB_R8],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: DepthClipEnable = FALSE Clamping + FrontCounterClockwise Matrix
// ============================================================================

fn push_triangle_rect(
    out: &mut Vec<f32>,
    dims: [u32; 2],
    rect: [u32; 4],
    z: f32,
    ccw_on_screen: bool,
) {
    let [w, h] = dims;
    let [x0, y0, x1, y1] = rect;
    let nx0 = (x0 as f32 / w as f32) * 2.0 - 1.0;
    let nx1 = (x1 as f32 / w as f32) * 2.0 - 1.0;
    let nxc = 0.5 * (nx0 + nx1);
    let ny_top = 1.0 - (y0 as f32 / h as f32) * 2.0;
    let ny_bot = 1.0 - (y1 as f32 / h as f32) * 2.0;
    let top = [nxc, ny_top, z, 1.0];
    let br = [nx1, ny_bot, z, 1.0];
    let bl = [nx0, ny_bot, z, 1.0];
    let verts = if ccw_on_screen {
        [top, bl, br]
    } else {
        [top, br, bl]
    };
    for v in verts {
        out.extend_from_slice(&v);
    }
}

#[test]
fn entry941_depthclamp_frontccw_cull_matrix_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "depthclamp_frontccw_cull_matrix";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };
    if !caps.supports_depth_clamp && !caps.supports_depth_clip_enable {
        eprintln!(
            "[entry941 skip] {label}: `{}` lacks depthClamp and VK_EXT_depth_clip_enable",
            caps.device_name
        );
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const BG: [u8; 4] = [16, 24, 32, 255];

    // 6 triangles packed into one vertex buffer (3 vertices each = 18 vertices total):
    // 0: Region A1 (top-left)    z=1.5, depth_clamp=true  -> MUST CLAMP & RENDER Green
    // 1: Region A0 (top-right)   z=1.5, depth_clamp=false -> MUST CLIP (BG)
    // 2: Region B_ccw (bot-left-L)  z=0.5, CCW, FrontCCW=true + CULL_BACK  -> MUST RENDER Cyan
    // 3: Region B_cw  (bot-left-R)  z=0.5, CW,  FrontCCW=true + CULL_BACK  -> MUST CULL (BG)
    // 4: Region C_cw  (bot-right-L) z=0.5, CW,  FrontCCW=false + CULL_FRONT -> MUST CULL (BG)
    // 5: Region C_ccw (bot-right-R) z=0.5, CCW, FrontCCW=false + CULL_FRONT -> MUST RENDER Yellow
    let mut vb_floats = Vec::with_capacity(18 * 4);
    push_triangle_rect(&mut vb_floats, [W, H], [2, 2, 30, 30], 1.5, false);
    push_triangle_rect(&mut vb_floats, [W, H], [34, 2, 62, 30], 1.5, false);
    push_triangle_rect(&mut vb_floats, [W, H], [2, 34, 15, 62], 0.5, true);
    push_triangle_rect(&mut vb_floats, [W, H], [17, 34, 30, 62], 0.5, false);
    push_triangle_rect(&mut vb_floats, [W, H], [34, 34, 47, 62], 0.5, false);
    push_triangle_rect(&mut vb_floats, [W, H], [49, 34, 62, 62], 0.5, true);
    let vb_bytes = f32s_to_bytes(&vb_floats);

    const BUF_VB: u64 = 941_3001;
    const TEX_RT: u64 = 941_3002;
    const TEX_DSV: u64 = 941_3003;
    const BUF_RB: u64 = 941_3004;

    const PSO_CLAMP_ON: u64 = 941_3101;
    const PSO_CLAMP_OFF: u64 = 941_3102;
    const PSO_CCW_CULL_BACK: u64 = 941_3103;
    const PSO_CW_CULL_FRONT: u64 = 941_3104;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry941_t3_vs.hlsl",
        POS_ONLY_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry941_t3_ps.hlsl",
        SOLID_COLOR_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let b_ps_cb = find_binding(&ps_b, &[0], 0);
    let merged_b = merge_bindings(&[&vs_b, &ps_b]);
    let vs_inputs = vec![("POSITION".to_string(), 0, 0)];
    let input_elems = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_string(),
        semantic_index: 0,
        dxgi_format: 2,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];

    let mut pso_clamp_on = base_gfx_pso(
        PSO_CLAMP_ON,
        vs_spv.clone(),
        Some(ps_spv.clone()),
        merged_b.clone(),
        vs_inputs.clone(),
        input_elems.clone(),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        DXGI_FORMAT_D32_FLOAT,
    );
    pso_clamp_on.depth_enable = true;
    pso_clamp_on.depth_write = true;
    pso_clamp_on.depth_func = D3D12_COMPARISON_FUNC_LESS_EQUAL;
    pso_clamp_on.depth_clamp_enable = true;
    pso_clamp_on.cull_mode = D3D12_CULL_MODE_NONE;

    let mut pso_clamp_off = pso_clamp_on.clone();
    pso_clamp_off.id = PSO_CLAMP_OFF;
    pso_clamp_off.depth_clamp_enable = false;

    let mut pso_ccw_cull_back = pso_clamp_off.clone();
    pso_ccw_cull_back.id = PSO_CCW_CULL_BACK;
    pso_ccw_cull_back.front_ccw = true;
    pso_ccw_cull_back.cull_mode = D3D12_CULL_MODE_BACK;

    let mut pso_cw_cull_front = pso_clamp_off.clone();
    pso_cw_cull_front.id = PSO_CW_CULL_FRONT;
    pso_cw_cull_front.front_ccw = false;
    pso_cw_cull_front.cull_mode = D3D12_CULL_MODE_FRONT;

    let resources = vec![
        make_buffer_spec(BUF_VB, vb_bytes.len() as u64, true, false),
        make_tex2d_spec(TEX_RT, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(TEX_DSV, W, H, 1, DXGI_FORMAT_D32_FLOAT, true, false),
        make_buffer_spec(BUF_RB, u64::from(PITCH * H), false, true),
    ];

    let color_slot = |rgba: [f32; 4]| {
        vec![D3d12ExecBoundSlot {
            spirv_binding: b_ps_cb.spirv_binding,
            kind: b_ps_cb.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::InlineConstants {
                words: f32s_to_u32_words(&rgba),
            },
        }]
    };

    let cmds = vec![
        barrier_cmd(
            TEX_RT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        barrier_cmd(
            TEX_DSV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [
                BG[0] as f32 / 255.0,
                BG[1] as f32 / 255.0,
                BG[2] as f32 / 255.0,
                1.0,
            ],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: TEX_DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_RT, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(TEX_DSV, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_VB, 0, 16)],
        },
        // Triangle A1: z=1.5, depth_clamp=true -> Green
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_CLAMP_ON,
            bindings: color_slot([0.0, 1.0, 0.0, 1.0]),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Triangle A0: z=1.5, depth_clamp=false -> clipped (would be Magenta)
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_CLAMP_OFF,
            bindings: color_slot([1.0, 0.0, 1.0, 1.0]),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 3,
            first_instance: 0,
        },
        // Triangle B (CCW + CW) with FrontCCW=true, CULL_BACK -> CCW Cyan, CW culled
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_CCW_CULL_BACK,
            bindings: color_slot([0.0, 1.0, 1.0, 1.0]),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        // Triangle C (CW + CCW) with FrontCCW=false, CULL_FRONT -> CW culled, CCW Yellow
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_CW_CULL_FRONT,
            bindings: color_slot([1.0, 1.0, 0.0, 1.0]),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 12,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB,
            dst_offset: 0,
            row_pitch: PITCH,
            src_tex_id: TEX_RT,
            src_mip: 0,
            src_array_slice: 0,
            width: W,
            height: H,
        },
    ];

    let result = exec
        .execute_batch(
            &resources,
            &[(BUF_VB, &vb_bytes)],
            &[(BUF_RB, (PITCH * H) as usize)],
            &[
                pso_clamp_on,
                pso_clamp_off,
                pso_ccw_cull_back,
                pso_cw_cull_front,
            ],
            &[],
            &cmds,
            None,
        )
        .expect("entry941 Test 3 execute_batch");

    let rb = find_rb(&result.readback_buffers, BUF_RB);

    // Sample interior centroid of each triangle (x = mid, y = 2/3 down from top).
    let px_a1 = read_rgba8(rb, PITCH, 16, 20);
    let px_a0 = read_rgba8(rb, PITCH, 48, 20);
    let px_b_ccw = read_rgba8(rb, PITCH, 8, 52);
    let px_b_cw = read_rgba8(rb, PITCH, 23, 52);
    let px_c_cw = read_rgba8(rb, PITCH, 40, 52);
    let px_c_ccw = read_rgba8(rb, PITCH, 55, 52);

    let count_non_bg = |x0: u32, y0: u32, x1: u32, y1: u32| -> u32 {
        let mut n = 0u32;
        for y in y0..y1 {
            for x in x0..x1 {
                if read_rgba8(rb, PITCH, x, y) != BG {
                    n += 1;
                }
            }
        }
        n
    };
    let n_a1 = count_non_bg(2, 2, 30, 30);
    let n_a0 = count_non_bg(34, 2, 62, 30);
    let n_b_ccw = count_non_bg(2, 34, 15, 62);
    let n_b_cw = count_non_bg(17, 34, 30, 62);
    let n_c_cw = count_non_bg(34, 34, 47, 62);
    let n_c_ccw = count_non_bg(49, 34, 62, 62);

    eprintln!(
        "[entry941 Test 3] `{}`: A1(clamp)={px_a1:?}({n_a1}px) A0(clip)={px_a0:?}({n_a0}px) B_ccw={px_b_ccw:?}({n_b_ccw}px) B_cw={px_b_cw:?}({n_b_cw}px) C_cw={px_c_cw:?}({n_c_cw}px) C_ccw={px_c_ccw:?}({n_c_ccw}px)",
        caps.device_name,
    );

    assert_eq!(
        px_a1,
        [0, 255, 0, 255],
        "Triangle A1 (z=1.5, DepthClipEnable=FALSE) did not clamp & render Green on `{}`",
        caps.device_name,
    );
    assert!(
        n_a1 > 200,
        "Triangle A1 pixel count too low on `{}`: {n_a1}",
        caps.device_name,
    );
    assert_eq!(
        px_a0, BG,
        "Triangle A0 (z=1.5, DepthClipEnable=TRUE) was not clipped on `{}`",
        caps.device_name,
    );
    assert_eq!(
        n_a0, 0,
        "Triangle A0 leaked {n_a0} pixels on `{}`",
        caps.device_name,
    );

    assert_eq!(
        px_b_ccw,
        [0, 255, 255, 255],
        "Triangle B_ccw (FrontCCW=TRUE, CULL_BACK) did not render Cyan on `{}`",
        caps.device_name,
    );
    assert!(
        n_b_ccw > 100,
        "Triangle B_ccw pixel count too low on `{}`: {n_b_ccw}",
        caps.device_name,
    );
    assert_eq!(
        px_b_cw, BG,
        "Triangle B_cw (FrontCCW=TRUE, CULL_BACK) was not culled on `{}`",
        caps.device_name,
    );
    assert_eq!(
        n_b_cw, 0,
        "Triangle B_cw leaked {n_b_cw} pixels on `{}`",
        caps.device_name,
    );

    assert_eq!(
        px_c_cw, BG,
        "Triangle C_cw (FrontCCW=FALSE, CULL_FRONT) was not culled on `{}`",
        caps.device_name,
    );
    assert_eq!(
        n_c_cw, 0,
        "Triangle C_cw leaked {n_c_cw} pixels on `{}`",
        caps.device_name,
    );
    assert_eq!(
        px_c_ccw,
        [255, 255, 0, 255],
        "Triangle C_ccw (FrontCCW=FALSE, CULL_FRONT) did not render Yellow on `{}`",
        caps.device_name,
    );
    assert!(
        n_c_ccw > 100,
        "Triangle C_ccw pixel count too low on `{}`: {n_c_ccw}",
        caps.device_name,
    );

    cleanup_and_check_leaks(&mut exec, &[BUF_VB, TEX_RT, TEX_DSV, BUF_RB], label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: Async DIRECT Skybox + COMPUTE Skinning Timeline Overlap
// ============================================================================

const SKYBOX_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
};

float4 main(PsIn inp) : SV_Target0 {
    float v = saturate((inp.pos.y) / 64.0);
    float3 zenith  = float3(0.08, 0.22, 0.62);
    float3 horizon = float3(0.95, 0.55, 0.20);
    float3 col = lerp(zenith, horizon, v);
    return float4(col, 1.0);
}
"#;

const SKINNING_CS_HLSL: &str = r#"
cbuffer SkinParams : register(b0) {
    float4 gXform; // (cos_theta * scale, sin_theta * scale, tx, ty)
};

StructuredBuffer<float4>   gRestVerts    : register(t0);
RWStructuredBuffer<float4> gSkinnedVerts : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= 6u) {
        return;
    }
    float4 p = gRestVerts[gid.x];
    float c = gXform.x;
    float s = gXform.y;
    float tx = gXform.z;
    float ty = gXform.w;
    float rx = p.x * c - p.y * s + tx;
    float ry = p.x * s + p.y * c + ty;
    gSkinnedVerts[gid.x] = float4(rx, ry, p.z, 1.0);
}
"#;

const SKINNED_PULL_VS_HLSL: &str = r#"
StructuredBuffer<float4> gSkinnedVerts : register(t0);

struct VsOut {
    float4 pos : SV_Position;
};

VsOut main(uint vid : SV_VertexID) {
    VsOut o;
    o.pos = gSkinnedVerts[vid];
    return o;
}
"#;

fn cpu_skybox_rgba(y: u32) -> [u8; 4] {
    let v = ((y as f32 + 0.5) / 64.0).clamp(0.0, 1.0);
    let r = 0.08 + (0.95 - 0.08) * v;
    let g = 0.22 + (0.55 - 0.22) * v;
    let b = 0.62 + (0.20 - 0.62) * v;
    [unorm8(r), unorm8(g), unorm8(b), 255]
}

#[test]
fn entry941_async_direct_skybox_compute_skinning_timeline_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "async_direct_skybox_compute_skinning_timeline";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const VERT_COUNT: usize = 6;
    const VERT_BYTES: u64 = (VERT_COUNT * 16) as u64;
    const FENCE_ID: u64 = 941_4900;

    exec.create_fence(FENCE_ID, 0).expect("create shared fence");

    let fs_vb_bytes = fullscreen_quad_pos_bytes(W, H);
    // Rest-pose quad centered at origin: [-0.30, +0.30]^2
    let rest_verts: [[f32; 4]; VERT_COUNT] = [
        [-0.30, 0.30, 0.5, 1.0],
        [0.30, 0.30, 0.5, 1.0],
        [0.30, -0.30, 0.5, 1.0],
        [-0.30, 0.30, 0.5, 1.0],
        [0.30, -0.30, 0.5, 1.0],
        [-0.30, -0.30, 0.5, 1.0],
    ];
    let rest_flat: Vec<f32> = rest_verts.iter().flat_map(|v| *v).collect();
    let rest_bytes = f32s_to_bytes(&rest_flat);

    const BUF_FS_VB: u64 = 941_4001;
    const BUF_REST_UP: u64 = 941_4002;
    const BUF_REST_DEV: u64 = 941_4003;
    const BUF_SKINNED: u64 = 941_4004;
    const TEX_FINAL: u64 = 941_4005;
    const BUF_RB_FINAL: u64 = 941_4006;
    const BUF_RB_SKINNED: u64 = 941_4007;

    const PSO_SKYBOX: u64 = 941_4101;
    const PSO_SKIN_CS: u64 = 941_4102;
    const PSO_MESH: u64 = 941_4103;

    let (sky_vs_spv, sky_vs_b) = compile_hlsl_stage(
        "entry941_t4_sky_vs.hlsl",
        POS_ONLY_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (sky_ps_spv, sky_ps_b) = compile_hlsl_stage(
        "entry941_t4_sky_ps.hlsl",
        SKYBOX_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (skin_cs_spv, skin_cs_b) = compile_hlsl_stage(
        "entry941_t4_skin_cs.hlsl",
        SKINNING_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (mesh_vs_spv, mesh_vs_b) = compile_hlsl_stage(
        "entry941_t4_mesh_vs.hlsl",
        SKINNED_PULL_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (mesh_ps_spv, mesh_ps_b) = compile_hlsl_stage(
        "entry941_t4_mesh_ps.hlsl",
        SOLID_COLOR_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_cs_cb = find_binding(&skin_cs_b, &[0], 0);
    let b_cs_rest = find_binding(&skin_cs_b, &[2], 0);
    let b_cs_out = find_binding(&skin_cs_b, &[4], 0);
    let b_mesh_vs_srv = find_binding(&mesh_vs_b, &[2], 0);
    let b_mesh_ps_cb = find_binding(&mesh_ps_b, &[0], 0);

    let pso_skybox = base_gfx_pso(
        PSO_SKYBOX,
        sky_vs_spv,
        Some(sky_ps_spv),
        merge_bindings(&[&sky_vs_b, &sky_ps_b]),
        vec![("POSITION".to_string(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: 2,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );
    let pso_skin = D3d12ExecComputePsoSpec {
        id: PSO_SKIN_CS,
        cs_spirv: skin_cs_spv,
        bindings: skin_cs_b,
    };
    let pso_mesh = base_gfx_pso(
        PSO_MESH,
        mesh_vs_spv,
        Some(mesh_ps_spv),
        merge_bindings(&[&mesh_vs_b, &mesh_ps_b]),
        Vec::new(),
        Vec::new(),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );

    let resources = vec![
        make_buffer_spec(BUF_FS_VB, fs_vb_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_REST_UP, VERT_BYTES, true, false),
        make_buffer_spec(BUF_REST_DEV, VERT_BYTES, false, false),
        make_buffer_spec(BUF_SKINNED, VERT_BYTES, false, false),
        make_tex2d_spec(TEX_FINAL, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB_FINAL, u64::from(PITCH * H), false, true),
        make_buffer_spec(BUF_RB_SKINNED, VERT_BYTES, false, true),
    ];

    // 4 consecutive frames with distinct skinning poses (angle, scale, tx, ty) and mesh colors.
    let poses: [(f32, f32, f32, f32, [f32; 4]); 4] = [
        (
            std::f32::consts::FRAC_PI_4,
            1.10,
            0.12,
            -0.06,
            [0.15, 0.92, 0.35, 1.0],
        ),
        (0.35, 0.95, -0.15, 0.10, [0.95, 0.18, 0.55, 1.0]),
        (1.10, 1.05, 0.08, 0.14, [0.10, 0.85, 0.95, 1.0]),
        (-0.50, 1.15, -0.08, -0.12, [0.98, 0.90, 0.12, 1.0]),
    ];

    for (iter, &(angle, scale, tx, ty, mesh_col_f)) in poses.iter().enumerate() {
        let base_val = (iter as u64) * 3;
        let up_sig = base_val + 1;
        let skin_sig = base_val + 2;
        let done_sig = base_val + 3;

        let c = angle.cos() * scale;
        let s = angle.sin() * scale;
        let xform_words = f32s_to_u32_words(&[c, s, tx, ty]);

        // Submit 1 (DIRECT): initialize resources on iter 0 and upload rest vertices.
        let init_res = if iter == 0 { resources.as_slice() } else { &[] };
        let init_ups: Vec<(u64, &[u8])> = if iter == 0 {
            vec![(BUF_FS_VB, &fs_vb_bytes), (BUF_REST_UP, &rest_bytes)]
        } else {
            Vec::new()
        };
        let init_gfx = if iter == 0 {
            vec![pso_skybox.clone(), pso_mesh.clone()]
        } else {
            Vec::new()
        };
        let init_cmp = if iter == 0 {
            vec![pso_skin.clone()]
        } else {
            Vec::new()
        };
        let wait_prev: Vec<(u64, u64)> = if iter == 0 {
            Vec::new()
        } else {
            vec![(FENCE_ID, base_val)]
        };

        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            init_res,
            &init_ups,
            &[],
            &init_gfx,
            &init_cmp,
            &[D3d12ExecCommand::CopyBufferRegion {
                dst_id: BUF_REST_DEV,
                dst_offset: 0,
                src_id: BUF_REST_UP,
                src_offset: 0,
                num_bytes: VERT_BYTES,
            }],
            &wait_prev,
            &[(FENCE_ID, up_sig)],
            false,
            None,
        )
        .expect("Test 4 upload submit");

        // Submit 2 (DIRECT, concurrent with Submit 3): render skybox gradient into TEX_FINAL.
        let sky_before = if iter == 0 {
            D3D12_RESOURCE_STATE_COMMON
        } else {
            D3D12_RESOURCE_STATE_COPY_SOURCE
        };
        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[
                barrier_cmd(TEX_FINAL, sky_before, D3D12_RESOURCE_STATE_RENDER_TARGET),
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
                    pso_id: PSO_SKYBOX,
                    bindings: Vec::new(),
                    vertex_count: 6,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
            ],
            &[(FENCE_ID, up_sig)],
            &[],
            false,
            None,
        )
        .expect("Test 4 direct skybox submit");

        // Submit 3 (COMPUTE, concurrent with Submit 2): deform mesh vertices and signal skin_sig.
        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Compute,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[D3d12ExecCommand::Dispatch {
                pso_id: PSO_SKIN_CS,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: b_cs_cb.spirv_binding,
                        kind: b_cs_cb.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::InlineConstants { words: xform_words },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: b_cs_rest.spirv_binding,
                        kind: b_cs_rest.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: BUF_REST_DEV,
                            offset: 0,
                            size: VERT_BYTES,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: b_cs_out.spirv_binding,
                        kind: b_cs_out.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: BUF_SKINNED,
                            offset: 0,
                            size: VERT_BYTES,
                        },
                    },
                ],
                x: 1,
                y: 1,
                z: 1,
            }],
            &[(FENCE_ID, up_sig)],
            &[(FENCE_ID, skin_sig)],
            false,
            None,
        )
        .expect("Test 4 async compute skinning submit");

        // Submit 4 (DIRECT): wait on COMPUTE (skin_sig), overlay deformed mesh over skybox, readback.
        let res = exec
            .execute_batch_on_queue(
                D3d12ExecQueueKind::Direct,
                &[],
                &[],
                &[
                    (BUF_RB_FINAL, (PITCH * H) as usize),
                    (BUF_RB_SKINNED, VERT_BYTES as usize),
                ],
                &[],
                &[],
                &[
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![D3d12ExecRenderTarget::mip(TEX_FINAL, 0)],
                        dsv: None,
                    },
                    D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
                    D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
                    D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
                    D3d12ExecCommand::DrawInstanced {
                        pso_id: PSO_MESH,
                        bindings: vec![
                            D3d12ExecBoundSlot {
                                spirv_binding: b_mesh_vs_srv.spirv_binding,
                                kind: b_mesh_vs_srv.kind,
                                stages: SHADER_STAGE_VERTEX_BIT,
                                payload: D3d12ExecResolvedBinding::StorageBuffer {
                                    resource_id: BUF_SKINNED,
                                    offset: 0,
                                    size: VERT_BYTES,
                                },
                            },
                            D3d12ExecBoundSlot {
                                spirv_binding: b_mesh_ps_cb.spirv_binding,
                                kind: b_mesh_ps_cb.kind,
                                stages: SHADER_STAGE_FRAGMENT_BIT,
                                payload: D3d12ExecResolvedBinding::InlineConstants {
                                    words: f32s_to_u32_words(&mesh_col_f),
                                },
                            },
                        ],
                        vertex_count: VERT_COUNT as u32,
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
                        row_pitch: PITCH,
                        src_tex_id: TEX_FINAL,
                        src_mip: 0,
                        src_array_slice: 0,
                        width: W,
                        height: H,
                    },
                    D3d12ExecCommand::CopyBufferRegion {
                        dst_id: BUF_RB_SKINNED,
                        dst_offset: 0,
                        src_id: BUF_SKINNED,
                        src_offset: 0,
                        num_bytes: VERT_BYTES,
                    },
                ],
                &[(FENCE_ID, skin_sig)],
                &[(FENCE_ID, done_sig)],
                true,
                None,
            )
            .expect("Test 4 direct mesh overlay submit");

        exec.fence_wait_cpu(FENCE_ID, done_sig)
            .expect("Test 4 fence_wait_cpu");

        // 1. Verify compute-skinned vertex buffer matches CPU reference.
        let skinned_rb = find_rb(&res.readback_buffers, BUF_RB_SKINNED);
        let mut max_v_err = 0.0f32;
        for (i, rv) in rest_verts.iter().enumerate() {
            let off = i * 16;
            let gx = f32::from_le_bytes(skinned_rb[off..off + 4].try_into().unwrap());
            let gy = f32::from_le_bytes(skinned_rb[off + 4..off + 8].try_into().unwrap());
            let gz = f32::from_le_bytes(skinned_rb[off + 8..off + 12].try_into().unwrap());
            let gw = f32::from_le_bytes(skinned_rb[off + 12..off + 16].try_into().unwrap());
            let wx = rv[0] * c - rv[1] * s + tx;
            let wy = rv[0] * s + rv[1] * c + ty;
            max_v_err = max_v_err
                .max((gx - wx).abs())
                .max((gy - wy).abs())
                .max((gz - rv[2]).abs())
                .max((gw - 1.0).abs());
        }
        assert!(
            max_v_err < 1e-4,
            "Test 4 iter {iter} skinned vertex mismatch on `{}`: max_v_err={max_v_err}",
            caps.device_name,
        );

        // 2. Verify BOTH skybox gradient (corners) AND deformed mesh center pixel.
        let final_rb = find_rb(&res.readback_buffers, BUF_RB_FINAL);
        let mesh_u8 = [
            unorm8(mesh_col_f[0]),
            unorm8(mesh_col_f[1]),
            unorm8(mesh_col_f[2]),
            255,
        ];
        // Deformed quad center in pixel space is ((tx + 1) * 0.5 * W, (1 - ty) * 0.5 * H).
        let cx = (((tx + 1.0) * 0.5) * W as f32).round() as u32;
        let cy = (((1.0 - ty) * 0.5) * H as f32).round() as u32;
        let px_center = read_rgba8(final_rb, PITCH, cx, cy);
        assert!(
            max_rgba_diff(px_center, mesh_u8) <= 1,
            "Test 4 iter {iter} deformed mesh center ({cx},{cy}) mismatch on `{}`: got {px_center:?} want {mesh_u8:?}",
            caps.device_name,
        );

        // Verify top and bottom skybox corners remained intact (zenith blue vs horizon orange).
        for &(sx, sy) in &[(2u32, 2u32), (61, 2), (2, 61), (61, 61)] {
            let got = read_rgba8(final_rb, PITCH, sx, sy);
            let want = cpu_skybox_rgba(sy);
            assert!(
                max_rgba_diff(got, want) <= 2,
                "Test 4 iter {iter} skybox corner ({sx},{sy}) mismatch on `{}`: got {got:?} want {want:?}",
                caps.device_name,
            );
        }

        // Count mesh pixels vs skybox pixels across the entire 64x64 frame.
        let mut mesh_px = 0u32;
        let mut sky_px = 0u32;
        for y in 0..H {
            let sky_want = cpu_skybox_rgba(y);
            for x in 0..W {
                let got = read_rgba8(final_rb, PITCH, x, y);
                if max_rgba_diff(got, mesh_u8) <= 1 {
                    mesh_px += 1;
                } else if max_rgba_diff(got, sky_want) <= 2 {
                    sky_px += 1;
                } else {
                    panic!(
                        "Test 4 iter {iter} unexpected pixel at ({x},{y}) on `{}`: got {got:?} (sky={sky_want:?} mesh={mesh_u8:?})",
                        caps.device_name,
                    );
                }
            }
        }
        assert!(
            mesh_px > 250 && sky_px > 3000,
            "Test 4 iter {iter} pixel distribution invalid on `{}`: mesh_px={mesh_px} sky_px={sky_px}",
            caps.device_name,
        );
        eprintln!(
            "[entry941 Test 4] `{}` iter={iter}: max_v_err={max_v_err:.6} center=({cx},{cy}) mesh_px={mesh_px} sky_px={sky_px}",
            caps.device_name,
        );
    }

    exec.destroy_fence(FENCE_ID);
    cleanup_and_check_leaks(
        &mut exec,
        &[
            BUF_FS_VB,
            BUF_REST_UP,
            BUF_REST_DEV,
            BUF_SKINNED,
            TEX_FINAL,
            BUF_RB_FINAL,
            BUF_RB_SKINNED,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
