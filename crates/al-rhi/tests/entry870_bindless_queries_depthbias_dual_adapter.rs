//! Entry #870: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **GPU Timestamp + Binary/Exact Occlusion Queries (`BeginQuery` / `EndQuery` / `ResolveQueryData`)
//!    (`entry870_timestamp_and_occlusion_queries_dual_adapter`):**
//!    - Records paired start/end `D3D12_QUERY_TYPE_TIMESTAMP` queries around a non-trivial compute
//!      dispatch (`64x64` threads running a 64-iteration hash loop) plus a depth-tested graphics
//!      pass.
//!    - Executes exact `D3D12_QUERY_TYPE_OCCLUSION` queries on a visible `24x24` quad (`576`
//!      samples) and a depth-occluded `24x24` quad (`0` samples), plus `D3D12_QUERY_TYPE_BINARY_OCCLUSION`
//!      queries on a visible `16x16` quad (`1`) and a depth-occluded `16x16` quad (`0`).
//!    - Resolves all queries into readback buffers via `ResolveQueryData`, verifies monotonic
//!      timestamps (`end >= start`), exact occlusion sample counts (`576` vs `0`), binary occlusion
//!      flags (`1` vs `0`), `4096/4096` compute and pixel parity, and strict zero-leak teardown.
//!
//! 2. **Bindless Dynamic Texture Array Indexing + 32-bit Root Constants
//!    (`entry870_bindless_texture_array_and_root_constants_dual_adapter`):**
//!    - Uploads 4 distinct `16x16` RGBA textures with deterministic per-texel patterns and binds
//!      them through a `Texture2D<float4> g_textures[4] : register(t0)` descriptor array.
//!    - Renders 4 screen quadrants in one pass, updating only 32-bit root constants
//!      (`InlineConstants`: texture index + RGB tint) per draw, verifying exact `4096/4096` pixel
//!      parity across all 4 quadrants and strict zero-leak teardown.
//!
//! 3. **Mipmapped Texture Sampling with Explicit LOD / Mip Bias + Anisotropic/Clamp/Mirror/Border Samplers
//!    (`entry870_mip_lod_bias_and_sampler_address_modes_dual_adapter`):**
//!    - Uploads a 4-level color-coded mipchain (`64x64` red, `32x32` green, `16x16` blue, `8x8`
//!      yellow) and verifies both explicit `SampleLevel(..., lod)` and anisotropic implicit
//!      `Sample(...)` with `mip_lod_bias = 0, 1, 2, 3` select each exact mip level (`4096/4096`).
//!    - Samples a `4x4` 4-quadrant texture over `UV in [-0.5, 1.5]` across 4 quadrants testing
//!      `CLAMP`, `WRAP`, `MIRROR`, and `BORDER` (opaque white border) address modes with exact
//!      `4096/4096` pixel parity and strict zero-leak teardown.
//!
//! 4. **Depth Bias (`DepthBias` + `SlopeScaledDepthBias` + `DepthBiasClamp` + `SetDepthBias`) +
//!    Conservative Depth (`SV_DepthGreaterEqual` / `SV_DepthLessEqual`)
//!    (`entry870_depth_bias_and_conservative_depth_dual_adapter`):**
//!    - Renders a sloped base plane (`z` from `0.40` to `0.60`) and 3 coplanar overlapping decals:
//!      negative PSO-baked bias (wins cleanly), positive PSO-baked bias (rejected cleanly), and
//!      dynamic `SetDepthBias` negative override (wins cleanly).
//!    - Verifies `SV_DepthGreaterEqual` (`OpExecutionMode DepthGreater`) and `SV_DepthLessEqual`
//!      (`OpExecutionMode DepthLess`) conservative depth shaders against a `z = 0.50` base plane
//!      with passing and failing depth overrides, exact `4096/4096` pixel parity, and strict
//!      zero-leak teardown.

use al_rhi::d3d12_vk_exec::{
    timestamp_delta_ticks, valid_timestamp_mask, D3d12ExecBoundSlot, D3d12ExecCommand,
    D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoExt, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, D3D12_QUERY_HEAP_TYPE_OCCLUSION,
    D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE_BINARY_OCCLUSION, D3D12_QUERY_TYPE_OCCLUSION,
    D3D12_QUERY_TYPE_TIMESTAMP, PS_SPIRV_BINDING_OFFSET,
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

const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_FILTER_ANISOTROPIC: u32 = 0x55;

const D3D12_TEXTURE_ADDRESS_MODE_WRAP: u32 = 1;
const D3D12_TEXTURE_ADDRESS_MODE_MIRROR: u32 = 2;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_TEXTURE_ADDRESS_MODE_BORDER: u32 = 4;

const VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE: u32 = 4;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

const OP_EXECUTION_MODE: u16 = 16;
const EXEC_MODE_DEPTH_GREATER: u32 = 14;
const EXEC_MODE_DEPTH_LESS: u32 = 15;

const IMG_W: u32 = 64;
const IMG_H: u32 = 64;

struct AdapterCaps {
    device_name: String,
    vendor_id: u32,
    device_id: u32,
    descriptor_indexing: bool,
    sampler_anisotropy: bool,
    depth_bias_clamp: bool,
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
    let dir = std::env::temp_dir().join(format!("al_entry870_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry870 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        vendor_id: info.vendor_id,
        device_id: info.device_id,
        descriptor_indexing: info.capabilities.descriptor_indexing,
        sampler_anisotropy: vk_dev.supports_sampler_anisotropy(),
        depth_bias_clamp: vk_dev.supports_depth_bias_clamp(),
    };
    eprintln!(
        "[entry870] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} desc_idx={} aniso={} depth_bias_clamp={}",
        caps.device_name,
        caps.vendor_id,
        caps.device_id,
        caps.descriptor_indexing,
        caps.sampler_anisotropy,
        caps.depth_bias_clamp,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry870 skip] {label}: executor init failed ({e:?})");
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

fn spirv_has_execution_mode(words: &[u32], expected_mode: u32) -> bool {
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == OP_EXECUTION_MODE && wc >= 3 && words[i + 2] == expected_mode {
            return true;
        }
        i += wc;
    }
    false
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
        num_rts: 1,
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

fn inline_cbv_slot(
    binding: D3d12ExecShaderBindingSpec,
    stages: u32,
    words: Vec<u32>,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding.spirv_binding,
        kind: binding.kind,
        stages,
        payload: D3d12ExecResolvedBinding::InlineConstants { words },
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

fn read_u32_le(bytes: &[u8], index: usize) -> u32 {
    let off = index * 4;
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_u64_le(bytes: &[u8], index: usize) -> u64 {
    let off = index * 8;
    u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

fn max_rgba_diff(a: [u8; 4], b: [u8; 4]) -> u8 {
    a[0].abs_diff(b[0])
        .max(a[1].abs_diff(b[1]))
        .max(a[2].abs_diff(b[2]))
        .max(a[3].abs_diff(b[3]))
}

fn pack_rgba_upload(width: u32, height: u32, pixel_fn: impl Fn(u32, u32) -> [u8; 4]) -> Vec<u8> {
    let pitch = aligned_pitch(width * 4) as usize;
    let mut buf = vec![0u8; pitch * height as usize];
    for y in 0..height {
        for x in 0..width {
            let rgba = pixel_fn(x, y);
            let off = y as usize * pitch + (x * 4) as usize;
            buf[off..off + 4].copy_from_slice(&rgba);
        }
    }
    buf
}

fn push_pos3_quad(out: &mut Vec<u8>, x0: u32, y0: u32, x1: u32, y1: u32, z: f32) {
    let nx0 = (x0 as f32 / IMG_W as f32) * 2.0 - 1.0;
    let nx1 = (x1 as f32 / IMG_W as f32) * 2.0 - 1.0;
    let ny0 = 1.0 - (y0 as f32 / IMG_H as f32) * 2.0;
    let ny1 = 1.0 - (y1 as f32 / IMG_H as f32) * 2.0;
    let verts = [
        [nx0, ny0, z],
        [nx1, ny0, z],
        [nx0, ny1, z],
        [nx1, ny0, z],
        [nx1, ny1, z],
        [nx0, ny1, z],
    ];
    for v in verts {
        for f in v {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_pos3_sloped_quad(
    out: &mut Vec<u8>,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    z_left: f32,
    z_right: f32,
) {
    let nx0 = (x0 as f32 / IMG_W as f32) * 2.0 - 1.0;
    let nx1 = (x1 as f32 / IMG_W as f32) * 2.0 - 1.0;
    let ny0 = 1.0 - (y0 as f32 / IMG_H as f32) * 2.0;
    let ny1 = 1.0 - (y1 as f32 / IMG_H as f32) * 2.0;
    let verts = [
        [nx0, ny0, z_left],
        [nx1, ny0, z_right],
        [nx0, ny1, z_left],
        [nx1, ny0, z_right],
        [nx1, ny1, z_right],
        [nx0, ny1, z_left],
    ];
    for v in verts {
        for f in v {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_pos3_uv2_quad(
    out: &mut Vec<u8>,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    u0: f32,
    v0: f32,
    u1: f32,
    v1: f32,
) {
    let nx0 = (x0 as f32 / IMG_W as f32) * 2.0 - 1.0;
    let nx1 = (x1 as f32 / IMG_W as f32) * 2.0 - 1.0;
    let ny0 = 1.0 - (y0 as f32 / IMG_H as f32) * 2.0;
    let ny1 = 1.0 - (y1 as f32 / IMG_H as f32) * 2.0;
    let verts = [
        [nx0, ny0, 0.5, u0, v0],
        [nx1, ny0, 0.5, u1, v0],
        [nx0, ny1, 0.5, u0, v1],
        [nx1, ny0, 0.5, u1, v0],
        [nx1, ny1, 0.5, u1, v1],
        [nx0, ny1, 0.5, u0, v1],
    ];
    for v in verts {
        for f in v {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
}

fn cleanup_and_check_leaks(
    exec: &mut D3d12VkExecutor,
    resource_ids: &[u64],
    query_heap_ids: &[u64],
    label: &str,
) {
    for &qid in query_heap_ids {
        exec.destroy_query_heap(qid);
    }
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
        "[entry870 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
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
// Test 1: GPU Timestamp + Binary/Exact Occlusion Queries
// ============================================================================

#[test]
fn entry870_timestamp_and_occlusion_queries_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "timestamp_and_occlusion_queries";
    let Some((mut exec, _caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const CS_SRC: &str = r#"
RWStructuredBuffer<uint> g_out : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.y * 64u + tid.x;
    uint acc = idx ^ 0x5A3C1E7Fu;
    for (uint i = 0u; i < 64u; ++i) {
        acc = (acc * 1664525u + 1013904223u) ^ (i * 0x9E3779B9u);
    }
    g_out[idx] = acc;
}
"#;

    const VS_SRC: &str = r#"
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

    const PS_SRC: &str = r#"
cbuffer DrawColor : register(b0) {
    float4 g_color;
};
float4 main(float4 pos : SV_Position) : SV_Target0 {
    return g_color;
}
"#;

    let (cs_spv, cs_bindings) = compile_hlsl_stage(
        "e870_t1_cs.hlsl",
        CS_SRC,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "e870_t1_vs.hlsl",
        VS_SRC,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "e870_t1_ps.hlsl",
        PS_SRC,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_uav_b = find_binding(&cs_bindings, &[4], 0);
    let ps_cbv_b = find_binding(&ps_bindings, &[0], 0);
    let merged_gfx_bindings = merge_bindings(&[&vs_bindings, &ps_bindings]);

    const RES_VB: u64 = 870_101;
    const RES_CS_OUT: u64 = 870_102;
    const RES_CS_RB: u64 = 870_103;
    const RES_RT: u64 = 870_104;
    const RES_DSV: u64 = 870_105;
    const RES_RT_RB: u64 = 870_106;
    const RES_TS_RB: u64 = 870_107;
    const RES_OCC_RB: u64 = 870_108;

    const QHEAP_TS: u64 = 870_901;
    const QHEAP_OCC: u64 = 870_902;

    const PSO_CS: u64 = 870_110;
    const PSO_GFX: u64 = 870_111;

    exec.create_query_heap(QHEAP_TS, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2)
        .expect("create timestamp query heap");
    exec.create_query_heap(QHEAP_OCC, D3D12_QUERY_HEAP_TYPE_OCCLUSION, 4)
        .expect("create occlusion query heap");

    // Vertex buffer holds 5 quads (6 vertices each):
    // 0..6:   Full-screen occluder at z=0.50
    // 6..12:  Visible exact-occlusion quad [8..32, 8..32] (24x24 = 576 pixels) at z=0.25
    // 12..18: Occluded exact-occlusion quad [36..60, 8..32] at z=0.75
    // 18..24: Visible binary-occlusion quad [8..24, 36..52] (16x16 = 256 pixels) at z=0.25
    // 24..30: Occluded binary-occlusion quad [36..52, 36..52] at z=0.75
    let mut vb_bytes = Vec::with_capacity(30 * 12);
    push_pos3_quad(&mut vb_bytes, 0, 0, IMG_W, IMG_H, 0.50);
    push_pos3_quad(&mut vb_bytes, 8, 8, 32, 32, 0.25);
    push_pos3_quad(&mut vb_bytes, 36, 8, 60, 32, 0.75);
    push_pos3_quad(&mut vb_bytes, 8, 36, 24, 52, 0.25);
    push_pos3_quad(&mut vb_bytes, 36, 36, 52, 52, 0.75);

    let pitch = aligned_pitch(IMG_W * 4);
    let rt_rb_size = u64::from(pitch) * u64::from(IMG_H);
    let cs_buf_size = u64::from(IMG_W * IMG_H * 4);

    let resources = vec![
        make_buffer_spec(RES_VB, vb_bytes.len() as u64, true, false),
        make_buffer_spec(RES_CS_OUT, cs_buf_size, false, false),
        make_buffer_spec(RES_CS_RB, cs_buf_size, false, true),
        make_tex2d_spec(
            RES_RT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(RES_DSV, IMG_W, IMG_H, 1, DXGI_FORMAT_D32_FLOAT, true, false),
        make_buffer_spec(RES_RT_RB, rt_rb_size, false, true),
        make_buffer_spec(RES_TS_RB, 256, false, true),
        make_buffer_spec(RES_OCC_RB, 256, false, true),
    ];

    let mut gfx_pso = base_gfx_pso(
        PSO_GFX,
        vs_spv,
        Some(ps_spv),
        merged_gfx_bindings,
        vec![("POSITION".to_owned(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
    );
    gfx_pso.depth_enable = true;
    gfx_pso.depth_write = true;
    gfx_pso.depth_func = D3D12_COMPARISON_FUNC_LESS;

    let cs_pso = D3d12ExecComputePsoSpec {
        id: PSO_CS,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    };

    let color_slot = |rgba: [f32; 4]| {
        vec![inline_cbv_slot(
            ps_cbv_b,
            SHADER_STAGE_FRAGMENT_BIT,
            rgba.iter().map(|v| v.to_bits()).collect(),
        )]
    };

    let commands = vec![
        // Start timestamp query 0 before compute + graphics workload
        D3d12ExecCommand::EndQuery {
            query_heap_id: QHEAP_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 0,
        },
        // Non-trivial compute workload
        barrier_cmd(
            RES_CS_OUT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: cs_uav_b.spirv_binding,
                kind: cs_uav_b.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: RES_CS_OUT,
                    offset: 0,
                    size: cs_buf_size,
                },
            }],
            x: 8,
            y: 8,
            z: 1,
        },
        barrier_cmd(
            RES_CS_OUT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RES_CS_RB,
            dst_offset: 0,
            src_id: RES_CS_OUT,
            src_offset: 0,
            num_bytes: cs_buf_size,
        },
        // Graphics workload with depth occluder + 4 occlusion queries
        barrier_cmd(
            RES_RT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        barrier_cmd(
            RES_DSV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: RES_DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_RT, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(RES_DSV, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(RES_VB, 0, 12)],
        },
        // Full-screen occluder at z=0.50 (slate gray)
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX,
            bindings: color_slot([0.15, 0.15, 0.20, 1.0]),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Query 0 (OCCLUSION): visible 24x24 quad at z=0.25 (green)
        D3d12ExecCommand::BeginQuery {
            query_heap_id: QHEAP_OCC,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX,
            bindings: color_slot([0.0, 1.0, 0.0, 1.0]),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: QHEAP_OCC,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 0,
        },
        // Query 1 (OCCLUSION): occluded 24x24 quad at z=0.75 (red, hidden behind z=0.50)
        D3d12ExecCommand::BeginQuery {
            query_heap_id: QHEAP_OCC,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 1,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX,
            bindings: color_slot([1.0, 0.0, 0.0, 1.0]),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 12,
            first_instance: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: QHEAP_OCC,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 1,
        },
        // Query 2 (BINARY_OCCLUSION): visible 16x16 quad at z=0.25 (blue)
        D3d12ExecCommand::BeginQuery {
            query_heap_id: QHEAP_OCC,
            query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            index: 2,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX,
            bindings: color_slot([0.0, 0.0, 1.0, 1.0]),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 18,
            first_instance: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: QHEAP_OCC,
            query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            index: 2,
        },
        // Query 3 (BINARY_OCCLUSION): occluded 16x16 quad at z=0.75 (yellow, hidden behind z=0.50)
        D3d12ExecCommand::BeginQuery {
            query_heap_id: QHEAP_OCC,
            query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            index: 3,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX,
            bindings: color_slot([1.0, 1.0, 0.0, 1.0]),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 24,
            first_instance: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: QHEAP_OCC,
            query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            index: 3,
        },
        // End timestamp query 1 after all compute + graphics work
        D3d12ExecCommand::EndQuery {
            query_heap_id: QHEAP_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 1,
        },
        // Resolve timestamp and occlusion queries into readback buffers
        D3d12ExecCommand::ResolveQueryData {
            query_heap_id: QHEAP_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            start_index: 0,
            num_queries: 2,
            dst_res_id: RES_TS_RB,
            aligned_dst_offset: 0,
        },
        D3d12ExecCommand::ResolveQueryData {
            query_heap_id: QHEAP_OCC,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            start_index: 0,
            num_queries: 2,
            dst_res_id: RES_OCC_RB,
            aligned_dst_offset: 0,
        },
        D3d12ExecCommand::ResolveQueryData {
            query_heap_id: QHEAP_OCC,
            query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            start_index: 2,
            num_queries: 2,
            dst_res_id: RES_OCC_RB,
            aligned_dst_offset: 16,
        },
        barrier_cmd(
            RES_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RT_RB,
            dst_offset: 0,
            row_pitch: pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RES_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(RES_VB, vb_bytes.as_slice())],
            &[
                (RES_CS_RB, cs_buf_size as usize),
                (RES_RT_RB, rt_rb_size as usize),
                (RES_TS_RB, 64),
                (RES_OCC_RB, 64),
            ],
            &[gfx_pso],
            &[cs_pso],
            &commands,
            None,
        )
        .expect("execute_batch timestamp + occlusion queries");

    // Verify timestamp readback buffer
    let ts_rb = find_rb(&batch.readback_buffers, RES_TS_RB);
    let ts_start = read_u64_le(ts_rb, 0);
    let ts_end = read_u64_le(ts_rb, 1);
    let valid_bits = exec.queue_timestamp_valid_bits(D3d12ExecQueueKind::Direct);
    let freq_hz = exec.timestamp_frequency(D3d12ExecQueueKind::Direct);
    assert!(freq_hz > 0, "timestamp_frequency must be > 0");
    let ts_delta = if valid_bits > 0 {
        timestamp_delta_ticks(ts_start, ts_end, valid_bits)
    } else {
        ts_end.saturating_sub(ts_start)
    };
    if valid_bits == 0 || ts_end >= ts_start {
        assert!(
            ts_end >= ts_start,
            "expected monotonic timestamps: start={ts_start} end={ts_end}"
        );
    } else {
        let half_range = valid_timestamp_mask(valid_bits) / 2;
        assert!(
            ts_delta <= half_range,
            "wrapped timestamp delta out of range: start={ts_start} end={ts_end} delta={ts_delta}"
        );
    }

    // Verify occlusion + binary occlusion readback buffer
    let occ_rb = find_rb(&batch.readback_buffers, RES_OCC_RB);
    let occ_visible = read_u64_le(occ_rb, 0);
    let occ_occluded = read_u64_le(occ_rb, 1);
    let bin_visible = read_u64_le(occ_rb, 2);
    let bin_occluded = read_u64_le(occ_rb, 3);

    eprintln!(
        "[entry870] {label}: ts=({ts_start} -> {ts_end}, delta={ts_delta}, valid_bits={valid_bits}, freq_hz={freq_hz}) occ=({occ_visible}, {occ_occluded}) bin=({bin_visible}, {bin_occluded})"
    );

    assert_eq!(
        occ_visible, 576,
        "expected exact 24x24=576 visible samples for OCCLUSION query 0"
    );
    assert_eq!(
        occ_occluded, 0,
        "expected 0 samples for fully occluded OCCLUSION query 1"
    );
    assert_eq!(
        bin_visible, 1,
        "expected binary_occlusion == 1 for visible BINARY_OCCLUSION query 2"
    );
    assert_eq!(
        bin_occluded, 0,
        "expected binary_occlusion == 0 for occluded BINARY_OCCLUSION query 3"
    );

    // Verify compute output parity (4096/4096)
    let cs_rb = find_rb(&batch.readback_buffers, RES_CS_RB);
    let mut cs_ok = 0u32;
    for idx in 0..(IMG_W * IMG_H) {
        let mut expected = idx ^ 0x5A3C_1E7Fu32;
        for i in 0u32..64u32 {
            expected = expected.wrapping_mul(1_664_525).wrapping_add(1_013_904_223)
                ^ i.wrapping_mul(0x9E37_79B9);
        }
        let actual = read_u32_le(cs_rb, idx as usize);
        assert_eq!(actual, expected, "compute mismatch at idx={idx}");
        cs_ok += 1;
    }

    // Verify RTV pixel parity (4096/4096)
    let rt_rb = find_rb(&batch.readback_buffers, RES_RT_RB);
    let expected_bg = [38u8, 38, 51, 255];
    let expected_green = [0u8, 255, 0, 255];
    let expected_blue = [0u8, 0, 255, 255];
    let mut px_ok = 0u32;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let expected = if (8..32).contains(&x) && (8..32).contains(&y) {
                expected_green
            } else if (8..24).contains(&x) && (36..52).contains(&y) {
                expected_blue
            } else {
                expected_bg
            };
            let actual = read_rgba8(rt_rb, pitch, x, y);
            assert!(
                max_rgba_diff(actual, expected) <= 1,
                "RT mismatch at ({x},{y}): got={actual:?} expected={expected:?}"
            );
            px_ok += 1;
        }
    }
    eprintln!("[entry870] {label}: cs={cs_ok}/4096 pixels={px_ok}/4096");

    cleanup_and_check_leaks(
        &mut exec,
        &[
            RES_VB, RES_CS_OUT, RES_CS_RB, RES_RT, RES_DSV, RES_RT_RB, RES_TS_RB, RES_OCC_RB,
        ],
        &[QHEAP_TS, QHEAP_OCC],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Bindless Dynamic Texture Array Indexing + 32-bit Root Constants
// ============================================================================

#[test]
fn entry870_bindless_texture_array_and_root_constants_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "bindless_texture_array_root_constants";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };
    if !caps.descriptor_indexing {
        eprintln!("[entry870 skip] {label}: adapter lacks descriptor_indexing");
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const VS_SRC: &str = r#"
struct VsIn {
    float3 pos : POSITION;
    float2 uv  : TEXCOORD0;
};
struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos, 1.0);
    o.uv  = input.uv;
    return o;
}
"#;

    const PS_SRC: &str = r#"
Texture2D<float4> g_textures[4] : register(t0);
SamplerState g_samp : register(s0);

cbuffer RootConsts : register(b0) {
    uint  g_tex_index;
    float g_tint_r;
    float g_tint_g;
    float g_tint_b;
};

struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 main(PsIn input) : SV_Target0 {
    float4 texel = g_textures[g_tex_index].Sample(g_samp, input.uv);
    return float4(texel.rgb * float3(g_tint_r, g_tint_g, g_tint_b), 1.0);
}
"#;

    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "e870_t2_vs.hlsl",
        VS_SRC,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "e870_t2_ps.hlsl",
        PS_SRC,
        "main",
        "ps_5_1",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let tex_arr_b = find_binding(&ps_bindings, &[5, 8], 0);
    let samp_b = find_binding(&ps_bindings, &[3], 0);
    let cbv_b = find_binding(&ps_bindings, &[0], 0);
    let merged_bindings = merge_bindings(&[&vs_bindings, &ps_bindings]);

    const TEX_W: u32 = 16;
    const TEX_H: u32 = 16;
    let tex_pitch = aligned_pitch(TEX_W * 4);

    // 4 distinct 16x16 RGBA patterns
    let tex_pattern = |idx: u32, tx: u32, ty: u32| -> [u8; 4] {
        let checker = ((tx / 4) + (ty / 4)) & 1;
        match idx {
            0 => {
                if checker == 0 {
                    [240, 40, 40, 255]
                } else {
                    [160, 80, 40, 255]
                }
            }
            1 => {
                if checker == 0 {
                    [40, 240, 40, 255]
                } else {
                    [40, 160, 120, 255]
                }
            }
            2 => {
                if checker == 0 {
                    [40, 80, 240, 255]
                } else {
                    [120, 40, 200, 255]
                }
            }
            _ => {
                if checker == 0 {
                    [240, 200, 40, 255]
                } else {
                    [200, 120, 80, 255]
                }
            }
        }
    };

    let up_bytes: Vec<Vec<u8>> = (0..4u32)
        .map(|i| pack_rgba_upload(TEX_W, TEX_H, |tx, ty| tex_pattern(i, tx, ty)))
        .collect();

    // 4 screen quadrants, each sampling full [0..1] UV
    let mut vb_bytes = Vec::with_capacity(24 * 20);
    push_pos3_uv2_quad(&mut vb_bytes, 0, 0, 32, 32, 0.0, 0.0, 1.0, 1.0);
    push_pos3_uv2_quad(&mut vb_bytes, 32, 0, 64, 32, 0.0, 0.0, 1.0, 1.0);
    push_pos3_uv2_quad(&mut vb_bytes, 0, 32, 32, 64, 0.0, 0.0, 1.0, 1.0);
    push_pos3_uv2_quad(&mut vb_bytes, 32, 32, 64, 64, 0.0, 0.0, 1.0, 1.0);

    const RES_VB: u64 = 870_201;
    const RES_TEX_BASE: u64 = 870_210;
    const RES_UP_BASE: u64 = 870_220;
    const RES_RT: u64 = 870_230;
    const RES_RB: u64 = 870_231;
    const PSO_BINDLESS: u64 = 870_240;

    let rt_pitch = aligned_pitch(IMG_W * 4);
    let rt_rb_size = u64::from(rt_pitch) * u64::from(IMG_H);

    let mut resources = vec![
        make_buffer_spec(RES_VB, vb_bytes.len() as u64, true, false),
        make_tex2d_spec(
            RES_RT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RES_RB, rt_rb_size, false, true),
    ];
    let mut uploads: Vec<(u64, &[u8])> = vec![(RES_VB, vb_bytes.as_slice())];
    let mut commands = Vec::new();
    let mut all_res_ids = vec![RES_VB, RES_RT, RES_RB];

    for i in 0..4u64 {
        let tex_id = RES_TEX_BASE + i;
        let up_id = RES_UP_BASE + i;
        all_res_ids.push(tex_id);
        all_res_ids.push(up_id);
        resources.push(make_tex2d_spec(
            tex_id,
            TEX_W,
            TEX_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ));
        resources.push(make_buffer_spec(
            up_id,
            up_bytes[i as usize].len() as u64,
            true,
            false,
        ));
        uploads.push((up_id, up_bytes[i as usize].as_slice()));
        commands.push(barrier_cmd(
            tex_id,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ));
        commands.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: tex_id,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: up_id,
            src_offset: 0,
            row_pitch: tex_pitch,
            width: TEX_W,
            height: TEX_H,
            depth: 1,
        });
        commands.push(barrier_cmd(
            tex_id,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ));
    }

    let pso = base_gfx_pso(
        PSO_BINDLESS,
        vs_spv,
        Some(ps_spv),
        merged_bindings,
        vec![("POSITION".to_owned(), 0, 0), ("TEXCOORD".to_owned(), 0, 1)],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_owned(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "TEXCOORD".to_owned(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 12,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );

    let tex_array_slot = D3d12ExecBoundSlot {
        spirv_binding: tex_arr_b.spirv_binding,
        kind: tex_arr_b.kind,
        stages: SHADER_STAGE_FRAGMENT_BIT,
        payload: D3d12ExecResolvedBinding::DescriptorArray(
            (0..4u32)
                .map(|i| {
                    (
                        i,
                        D3d12ExecResolvedBinding::texture_srv_2d(RES_TEX_BASE + u64::from(i), 0, 1),
                    )
                })
                .collect(),
        ),
    };
    let sampler_slot = D3d12ExecBoundSlot {
        spirv_binding: samp_b.spirv_binding,
        kind: samp_b.kind,
        stages: SHADER_STAGE_FRAGMENT_BIT,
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
            max_lod: 0.0,
        },
    };

    let tints: [[f32; 3]; 4] = [
        [1.0, 0.5, 0.5],
        [0.5, 1.0, 0.75],
        [0.75, 0.5, 1.0],
        [1.0, 0.75, 0.5],
    ];

    commands.extend([
        barrier_cmd(
            RES_RT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(RES_VB, 0, 20)],
        },
    ]);

    for (q, tint) in tints.iter().enumerate() {
        commands.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_BINDLESS,
            bindings: vec![
                tex_array_slot.clone(),
                sampler_slot.clone(),
                inline_cbv_slot(
                    cbv_b,
                    SHADER_STAGE_FRAGMENT_BIT,
                    vec![
                        q as u32,
                        tint[0].to_bits(),
                        tint[1].to_bits(),
                        tint[2].to_bits(),
                    ],
                ),
            ],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: (q as u32) * 6,
            first_instance: 0,
        });
    }

    commands.extend([
        barrier_cmd(
            RES_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RES_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let batch = exec
        .execute_batch(
            &resources,
            &uploads,
            &[(RES_RB, rt_rb_size as usize)],
            &[pso],
            &[],
            &commands,
            None,
        )
        .expect("execute_batch bindless texture array + root constants");

    let rb = find_rb(&batch.readback_buffers, RES_RB);
    let mut matched = 0u32;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let qx = u32::from(x >= 32);
            let qy = u32::from(y >= 32);
            let q = qy * 2 + qx;
            let local_x = x % 32;
            let local_y = y % 32;
            let tx = (local_x * TEX_W / 32).min(TEX_W - 1);
            let ty = (local_y * TEX_H / 32).min(TEX_H - 1);
            let src = tex_pattern(q, tx, ty);
            let tint = tints[q as usize];
            let expected = [
                ((f32::from(src[0]) * tint[0]).round()).clamp(0.0, 255.0) as u8,
                ((f32::from(src[1]) * tint[1]).round()).clamp(0.0, 255.0) as u8,
                ((f32::from(src[2]) * tint[2]).round()).clamp(0.0, 255.0) as u8,
                255u8,
            ];
            let actual = read_rgba8(rb, rt_pitch, x, y);
            assert!(
                max_rgba_diff(actual, expected) <= 1,
                "bindless mismatch at ({x},{y}) q={q}: got={actual:?} expected={expected:?}"
            );
            matched += 1;
        }
    }
    eprintln!(
        "[entry870] {label}: pixels={matched}/4096 (4 quadrants x bindless t0[4] + root constants)"
    );

    cleanup_and_check_leaks(&mut exec, &all_res_ids, &[], label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Mipmapped Sampling (SampleLevel + mip_lod_bias + Aniso) & Address Modes
// ============================================================================

#[test]
fn entry870_mip_lod_bias_and_sampler_address_modes_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "mip_lod_bias_and_sampler_address_modes";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const VS_SRC: &str = r#"
struct VsIn {
    float3 pos : POSITION;
    float2 uv  : TEXCOORD0;
};
struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos, 1.0);
    o.uv  = input.uv;
    return o;
}
"#;

    const PS_LEVEL_SRC: &str = r#"
Texture2D<float4> g_tex : register(t0);
SamplerState g_samp : register(s0);
cbuffer LodParams : register(b0) {
    float g_lod;
    float3 _pad;
};
struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 main(PsIn input) : SV_Target0 {
    return g_tex.SampleLevel(g_samp, input.uv, g_lod);
}
"#;

    const PS_IMPLICIT_SRC: &str = r#"
Texture2D<float4> g_tex : register(t0);
SamplerState g_samp : register(s0);
struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 main(PsIn input) : SV_Target0 {
    return g_tex.Sample(g_samp, input.uv);
}
"#;

    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "e870_t3_vs.hlsl",
        VS_SRC,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_lvl_spv, ps_lvl_bindings) = compile_hlsl_stage(
        "e870_t3_ps_lvl.hlsl",
        PS_LEVEL_SRC,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_imp_spv, ps_imp_bindings) = compile_hlsl_stage(
        "e870_t3_ps_imp.hlsl",
        PS_IMPLICIT_SRC,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let lvl_tex_b = find_binding(&ps_lvl_bindings, &[1], 0);
    let lvl_samp_b = find_binding(&ps_lvl_bindings, &[3], 0);
    let lvl_cbv_b = find_binding(&ps_lvl_bindings, &[0], 0);
    let imp_tex_b = find_binding(&ps_imp_bindings, &[1], 0);
    let imp_samp_b = find_binding(&ps_imp_bindings, &[3], 0);

    const RES_VB_MIP: u64 = 870_301;
    const RES_VB_ADDR: u64 = 870_302;
    const RES_MIP_TEX: u64 = 870_303;
    const RES_MIP_UP_BASE: u64 = 870_310;
    const RES_ADDR_TEX: u64 = 870_320;
    const RES_ADDR_UP: u64 = 870_321;
    const RES_RT_MIP: u64 = 870_330;
    const RES_RB_MIP: u64 = 870_331;
    const RES_RT_ADDR: u64 = 870_332;
    const RES_RB_ADDR: u64 = 870_333;

    const PSO_LVL: u64 = 870_340;
    const PSO_IMP: u64 = 870_341;

    // 4-level color-coded mipchain: 64x64 red, 32x32 green, 16x16 blue, 8x8 yellow
    let mip_colors: [[u8; 4]; 4] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
    ];
    let mip_uploads: Vec<(u32, u32, Vec<u8>)> = (0..4u32)
        .map(|m| {
            let dim = 64u32 >> m;
            let pitch = aligned_pitch(dim * 4);
            let data = pack_rgba_upload(dim, dim, |_, _| mip_colors[m as usize]);
            (dim, pitch, data)
        })
        .collect();

    // 4x4 4-quadrant texture for address-mode verification:
    // TL=[255,0,0], TR=[0,255,0], BL=[0,0,255], BR=[255,255,0]
    let addr_texel = |tx: u32, ty: u32| -> [u8; 4] {
        match (tx >= 2, ty >= 2) {
            (false, false) => [255, 0, 0, 255],
            (true, false) => [0, 255, 0, 255],
            (false, true) => [0, 0, 255, 255],
            (true, true) => [255, 255, 0, 255],
        }
    };
    let addr_pitch = aligned_pitch(4 * 4);
    let addr_up_bytes = pack_rgba_upload(4, 4, addr_texel);

    // VB for mip test:
    // 4 columns on top half [y=0..32] (SampleLevel) and 4 columns on bottom half [y=32..64] (mip_lod_bias)
    // Use 1:1 texel-to-pixel UV scale (16 pixels -> 0.25 UV span on 64x64 texture) so base implicit LOD == 0.0!
    let mut vb_mip = Vec::with_capacity(8 * 6 * 20);
    for col in 0..4u32 {
        let x0 = col * 16;
        let x1 = x0 + 16;
        let u0 = x0 as f32 / 64.0;
        let u1 = x1 as f32 / 64.0;
        push_pos3_uv2_quad(&mut vb_mip, x0, 0, x1, 32, u0, 0.0, u1, 0.5);
    }
    for col in 0..4u32 {
        let x0 = col * 16;
        let x1 = x0 + 16;
        let u0 = x0 as f32 / 64.0;
        let u1 = x1 as f32 / 64.0;
        push_pos3_uv2_quad(&mut vb_mip, x0, 32, x1, 64, u0, 0.5, u1, 1.0);
    }

    // VB for address-mode test: 4 quadrants (32x32 each), UV spanning [-0.5, 1.5] x [-0.5, 1.5]
    let mut vb_addr = Vec::with_capacity(4 * 6 * 20);
    push_pos3_uv2_quad(&mut vb_addr, 0, 0, 32, 32, -0.5, -0.5, 1.5, 1.5);
    push_pos3_uv2_quad(&mut vb_addr, 32, 0, 64, 32, -0.5, -0.5, 1.5, 1.5);
    push_pos3_uv2_quad(&mut vb_addr, 0, 32, 32, 64, -0.5, -0.5, 1.5, 1.5);
    push_pos3_uv2_quad(&mut vb_addr, 32, 32, 64, 64, -0.5, -0.5, 1.5, 1.5);

    let rt_pitch = aligned_pitch(IMG_W * 4);
    let rt_rb_size = u64::from(rt_pitch) * u64::from(IMG_H);

    let mut resources = vec![
        make_buffer_spec(RES_VB_MIP, vb_mip.len() as u64, true, false),
        make_buffer_spec(RES_VB_ADDR, vb_addr.len() as u64, true, false),
        make_tex2d_spec(
            RES_MIP_TEX,
            64,
            64,
            4,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            RES_ADDR_TEX,
            4,
            4,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_buffer_spec(RES_ADDR_UP, addr_up_bytes.len() as u64, true, false),
        make_tex2d_spec(
            RES_RT_MIP,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RES_RB_MIP, rt_rb_size, false, true),
        make_tex2d_spec(
            RES_RT_ADDR,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RES_RB_ADDR, rt_rb_size, false, true),
    ];

    let mut uploads: Vec<(u64, &[u8])> = vec![
        (RES_VB_MIP, vb_mip.as_slice()),
        (RES_VB_ADDR, vb_addr.as_slice()),
        (RES_ADDR_UP, addr_up_bytes.as_slice()),
    ];
    let mut all_res_ids = vec![
        RES_VB_MIP,
        RES_VB_ADDR,
        RES_MIP_TEX,
        RES_ADDR_TEX,
        RES_ADDR_UP,
        RES_RT_MIP,
        RES_RB_MIP,
        RES_RT_ADDR,
        RES_RB_ADDR,
    ];
    let mut commands = Vec::new();

    commands.push(barrier_cmd(
        RES_MIP_TEX,
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_DEST,
    ));
    for (m, (dim, pitch, data)) in mip_uploads.iter().enumerate() {
        let up_id = RES_MIP_UP_BASE + m as u64;
        all_res_ids.push(up_id);
        resources.push(make_buffer_spec(up_id, data.len() as u64, true, false));
        uploads.push((up_id, data.as_slice()));
        commands.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: RES_MIP_TEX,
            dst_mip: m as u32,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: up_id,
            src_offset: 0,
            row_pitch: *pitch,
            width: *dim,
            height: *dim,
            depth: 1,
        });
    }
    commands.push(barrier_cmd(
        RES_MIP_TEX,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    ));

    commands.push(barrier_cmd(
        RES_ADDR_TEX,
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_DEST,
    ));
    commands.push(D3d12ExecCommand::CopyBufferToTexture {
        dst_tex_id: RES_ADDR_TEX,
        dst_mip: 0,
        dst_array_slice: 0,
        dst_x: 0,
        dst_y: 0,
        dst_z: 0,
        src_buf_id: RES_ADDR_UP,
        src_offset: 0,
        row_pitch: addr_pitch,
        width: 4,
        height: 4,
        depth: 1,
    });
    commands.push(barrier_cmd(
        RES_ADDR_TEX,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    ));

    let vs_inputs = vec![("POSITION".to_owned(), 0, 0), ("TEXCOORD".to_owned(), 0, 1)];
    let input_elems = vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "TEXCOORD".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 12,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];

    let pso_lvl = base_gfx_pso(
        PSO_LVL,
        vs_spv.clone(),
        Some(ps_lvl_spv),
        merge_bindings(&[&vs_bindings, &ps_lvl_bindings]),
        vs_inputs.clone(),
        input_elems.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    let pso_imp = base_gfx_pso(
        PSO_IMP,
        vs_spv,
        Some(ps_imp_spv),
        merge_bindings(&[&vs_bindings, &ps_imp_bindings]),
        vs_inputs,
        input_elems,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );

    // Pass 1: Mipchain sampling (top half: SampleLevel, bottom half: mip_lod_bias + anisotropic)
    commands.extend([
        barrier_cmd(
            RES_RT_MIP,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_RT_MIP,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_RT_MIP, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(RES_VB_MIP, 0, 20)],
        },
    ]);

    for col in 0..4u32 {
        commands.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_LVL,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: lvl_tex_b.spirv_binding,
                    kind: lvl_tex_b.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(RES_MIP_TEX, 0, 4),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: lvl_samp_b.spirv_binding,
                    kind: lvl_samp_b.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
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
                        max_lod: 3.0,
                    },
                },
                inline_cbv_slot(
                    lvl_cbv_b,
                    SHADER_STAGE_FRAGMENT_BIT,
                    vec![(col as f32).to_bits(), 0, 0, 0],
                ),
            ],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: col * 6,
            first_instance: 0,
        });
    }

    let bias_filter = if caps.sampler_anisotropy {
        D3D12_FILTER_ANISOTROPIC
    } else {
        D3D12_FILTER_MIN_MAG_MIP_POINT
    };
    let bias_aniso = if caps.sampler_anisotropy { 8 } else { 1 };
    for col in 0..4u32 {
        commands.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_IMP,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: imp_tex_b.spirv_binding,
                    kind: imp_tex_b.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(RES_MIP_TEX, 0, 4),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: imp_samp_b.spirv_binding,
                    kind: imp_samp_b.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::Sampler {
                        filter: bias_filter,
                        address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        mip_lod_bias: col as f32,
                        max_anisotropy: bias_aniso,
                        comparison_func: D3D12_COMPARISON_FUNC_ALWAYS,
                        border_color: 0,
                        custom_border_rgba: None,
                        min_lod: 0.0,
                        max_lod: 3.0,
                    },
                },
            ],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: (4 + col) * 6,
            first_instance: 0,
        });
    }

    commands.extend([
        barrier_cmd(
            RES_RT_MIP,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_MIP,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RES_RT_MIP,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    // Pass 2: Address modes (CLAMP, WRAP, MIRROR, BORDER) across 4 quadrants
    commands.extend([
        barrier_cmd(
            RES_RT_ADDR,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_RT_ADDR,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_RT_ADDR, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(RES_VB_ADDR, 0, 20)],
        },
    ]);

    let addr_modes = [
        D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        D3D12_TEXTURE_ADDRESS_MODE_WRAP,
        D3D12_TEXTURE_ADDRESS_MODE_MIRROR,
        D3D12_TEXTURE_ADDRESS_MODE_BORDER,
    ];
    for (q, &mode) in addr_modes.iter().enumerate() {
        commands.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_IMP,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: imp_tex_b.spirv_binding,
                    kind: imp_tex_b.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(RES_ADDR_TEX, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: imp_samp_b.spirv_binding,
                    kind: imp_samp_b.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::Sampler {
                        filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                        address_u: mode,
                        address_v: mode,
                        address_w: mode,
                        mip_lod_bias: 0.0,
                        max_anisotropy: 1,
                        comparison_func: D3D12_COMPARISON_FUNC_ALWAYS,
                        border_color: VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
                        custom_border_rgba: Some([1.0, 1.0, 1.0, 1.0]),
                        min_lod: 0.0,
                        max_lod: 0.0,
                    },
                },
            ],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: (q as u32) * 6,
            first_instance: 0,
        });
    }

    commands.extend([
        barrier_cmd(
            RES_RT_ADDR,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_ADDR,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RES_RT_ADDR,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let batch = exec
        .execute_batch(
            &resources,
            &uploads,
            &[
                (RES_RB_MIP, rt_rb_size as usize),
                (RES_RB_ADDR, rt_rb_size as usize),
            ],
            &[pso_lvl, pso_imp],
            &[],
            &commands,
            None,
        )
        .expect("execute_batch mip lod bias + address modes");

    // Verify Pass 1 (4096/4096 exact mip level parity)
    let rb_mip = find_rb(&batch.readback_buffers, RES_RB_MIP);
    let mut mip_ok = 0u32;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let col = (x / 16).min(3) as usize;
            let expected = mip_colors[col];
            let actual = read_rgba8(rb_mip, rt_pitch, x, y);
            assert!(
                max_rgba_diff(actual, expected) <= 1,
                "mip mismatch at ({x},{y}) col={col} half={}: got={actual:?} expected={expected:?}",
                if y < 32 {
                    "SampleLevel"
                } else {
                    "mip_lod_bias"
                }
            );
            mip_ok += 1;
        }
    }

    // Verify Pass 2 (4096/4096 exact address mode parity)
    let rb_addr = find_rb(&batch.readback_buffers, RES_RB_ADDR);
    let apply_addr = |coord: f32, mode: u32| -> Option<u32> {
        let u = match mode {
            D3D12_TEXTURE_ADDRESS_MODE_CLAMP => coord.clamp(0.0, 0.999_999),
            D3D12_TEXTURE_ADDRESS_MODE_WRAP => coord.rem_euclid(1.0),
            D3D12_TEXTURE_ADDRESS_MODE_MIRROR => {
                let t = coord.rem_euclid(2.0);
                if t >= 1.0 {
                    (2.0 - t).clamp(0.0, 0.999_999)
                } else {
                    t.clamp(0.0, 0.999_999)
                }
            }
            D3D12_TEXTURE_ADDRESS_MODE_BORDER => {
                if !(0.0..1.0).contains(&coord) {
                    return None;
                }
                coord
            }
            _ => coord.clamp(0.0, 0.999_999),
        };
        Some(((u * 4.0).floor() as u32).min(3))
    };

    let mut addr_ok = 0u32;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let qx = u32::from(x >= 32);
            let qy = u32::from(y >= 32);
            let q = (qy * 2 + qx) as usize;
            let mode = addr_modes[q];
            let lx = (x % 32) as f32 + 0.5;
            let ly = (y % 32) as f32 + 0.5;
            let u = -0.5 + (lx / 32.0) * 2.0;
            let v = -0.5 + (ly / 32.0) * 2.0;
            let expected = match (apply_addr(u, mode), apply_addr(v, mode)) {
                (Some(tx), Some(ty)) => addr_texel(tx, ty),
                _ => [255, 255, 255, 255],
            };
            let actual = read_rgba8(rb_addr, rt_pitch, x, y);
            assert_eq!(
                actual, expected,
                "address-mode mismatch at ({x},{y}) q={q} mode={mode} uv=({u:.4},{v:.4}): got={actual:?} expected={expected:?}"
            );
            addr_ok += 1;
        }
    }

    eprintln!(
        "[entry870] {label}: mip_pixels={mip_ok}/4096 addr_pixels={addr_ok}/4096 aniso={}",
        caps.sampler_anisotropy
    );

    cleanup_and_check_leaks(&mut exec, &all_res_ids, &[], label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: Depth Bias (PSO + Clamp + Dynamic) & Conservative Depth (GE / LE)
// ============================================================================

#[test]
fn entry870_depth_bias_and_conservative_depth_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "depth_bias_and_conservative_depth";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const VS_SRC: &str = r#"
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

    const PS_FLAT_SRC: &str = r#"
cbuffer DrawColor : register(b0) {
    float4 g_color;
};
float4 main(float4 pos : SV_Position) : SV_Target0 {
    return g_color;
}
"#;

    // Conservative depth GE: interpolated z = 0.40 vs base z = 0.50.
    // Top half (pos.y < 48): outputs 0.45 (>= 0.40, < 0.50 -> passes).
    // Bottom half (pos.y >= 48): outputs 0.65 (>= 0.40, > 0.50 -> fails).
    const PS_DEPTH_GE_SRC: &str = r#"
struct PsOut {
    float4 color : SV_Target0;
    float  depth : SV_DepthGreaterEqual;
};
PsOut main(float4 pos : SV_Position) {
    PsOut o;
    o.color = float4(220.0 / 255.0, 40.0 / 255.0, 220.0 / 255.0, 1.0);
    o.depth = (pos.y < 48.0) ? 0.45 : 0.65;
    return o;
}
"#;

    // Conservative depth LE: interpolated z = 0.60 vs base z = 0.50.
    // Top half (pos.y < 48): outputs 0.35 (<= 0.60, < 0.50 -> passes).
    // Bottom half (pos.y >= 48): outputs 0.55 (<= 0.60, > 0.50 -> fails).
    const PS_DEPTH_LE_SRC: &str = r#"
struct PsOut {
    float4 color : SV_Target0;
    float  depth : SV_DepthLessEqual;
};
PsOut main(float4 pos : SV_Position) {
    PsOut o;
    o.color = float4(1.0, 160.0 / 255.0, 20.0 / 255.0, 1.0);
    o.depth = (pos.y < 48.0) ? 0.35 : 0.55;
    return o;
}
"#;

    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "e870_t4_vs.hlsl",
        VS_SRC,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_flat_spv, ps_flat_bindings) = compile_hlsl_stage(
        "e870_t4_ps_flat.hlsl",
        PS_FLAT_SRC,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_ge_spv, ps_ge_bindings) = compile_hlsl_stage(
        "e870_t4_ps_ge.hlsl",
        PS_DEPTH_GE_SRC,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_le_spv, ps_le_bindings) = compile_hlsl_stage(
        "e870_t4_ps_le.hlsl",
        PS_DEPTH_LE_SRC,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    assert!(
        spirv_has_execution_mode(&ps_ge_spv, EXEC_MODE_DEPTH_GREATER),
        "SV_DepthGreaterEqual PS must emit OpExecutionMode DepthGreater"
    );
    assert!(
        spirv_has_execution_mode(&ps_le_spv, EXEC_MODE_DEPTH_LESS),
        "SV_DepthLessEqual PS must emit OpExecutionMode DepthLess"
    );

    let flat_cbv_b = find_binding(&ps_flat_bindings, &[0], 0);
    let flat_merged = merge_bindings(&[&vs_bindings, &ps_flat_bindings]);
    let ge_merged = merge_bindings(&[&vs_bindings, &ps_ge_bindings]);
    let le_merged = merge_bindings(&[&vs_bindings, &ps_le_bindings]);

    // Sloped top-half plane z(x) = 0.40 + 0.20 * (x / 64.0)
    let sloped_z = |x: u32| -> f32 { 0.40 + 0.20 * (x as f32 / IMG_W as f32) };

    let mut vb_bytes = Vec::with_capacity(7 * 6 * 12);
    // 0..6:   Top half base sloped plane [0..64, 0..32]
    push_pos3_sloped_quad(&mut vb_bytes, 0, 0, 64, 32, sloped_z(0), sloped_z(64));
    // 6..12:  Coplanar decal 1 (negative PSO bias, wins) [4..20, 4..28]
    push_pos3_sloped_quad(&mut vb_bytes, 4, 4, 20, 28, sloped_z(4), sloped_z(20));
    // 12..18: Coplanar decal 2 (positive PSO bias, rejected) [24..40, 4..28]
    push_pos3_sloped_quad(&mut vb_bytes, 24, 4, 40, 28, sloped_z(24), sloped_z(40));
    // 18..24: Coplanar decal 3 (dynamic SetDepthBias negative, wins) [44..60, 4..28]
    push_pos3_sloped_quad(&mut vb_bytes, 44, 4, 60, 28, sloped_z(44), sloped_z(60));
    // 24..30: Bottom half base flat plane at z=0.50 [0..64, 32..64]
    push_pos3_quad(&mut vb_bytes, 0, 32, 64, 64, 0.50);
    // 30..36: Conservative DepthGreaterEqual quad at z=0.40 [4..28, 36..60]
    push_pos3_quad(&mut vb_bytes, 4, 36, 28, 60, 0.40);
    // 36..42: Conservative DepthLessEqual quad at z=0.60 [36..60, 36..60]
    push_pos3_quad(&mut vb_bytes, 36, 36, 60, 60, 0.60);

    const RES_VB: u64 = 870_401;
    const RES_RT: u64 = 870_402;
    const RES_DSV: u64 = 870_403;
    const RES_RB: u64 = 870_404;

    const PSO_BASE: u64 = 870_410;
    const PSO_BIAS_NEG: u64 = 870_411;
    const PSO_BIAS_POS: u64 = 870_412;
    const PSO_DEPTH_GE: u64 = 870_413;
    const PSO_DEPTH_LE: u64 = 870_414;

    let rt_pitch = aligned_pitch(IMG_W * 4);
    let rt_rb_size = u64::from(rt_pitch) * u64::from(IMG_H);

    let resources = vec![
        make_buffer_spec(RES_VB, vb_bytes.len() as u64, true, false),
        make_tex2d_spec(
            RES_RT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(RES_DSV, IMG_W, IMG_H, 1, DXGI_FORMAT_D32_FLOAT, true, false),
        make_buffer_spec(RES_RB, rt_rb_size, false, true),
    ];

    let pos_inputs = vec![("POSITION".to_owned(), 0, 0)];
    let pos_elems = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_owned(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];

    let make_depth_pso = |id: u64,
                          ps: Vec<u32>,
                          bindings: Vec<D3d12ExecShaderBindingSpec>,
                          depth_bias: i32,
                          slope_bias: f32| {
        let mut p = base_gfx_pso(
            id,
            vs_spv.clone(),
            Some(ps),
            bindings,
            pos_inputs.clone(),
            pos_elems.clone(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_D32_FLOAT,
        );
        p.depth_enable = true;
        p.depth_write = true;
        p.depth_func = D3D12_COMPARISON_FUNC_LESS;
        p.depth_bias = depth_bias;
        p.slope_scaled_depth_bias = slope_bias;
        p
    };

    let pso_base = make_depth_pso(PSO_BASE, ps_flat_spv.clone(), flat_merged.clone(), 0, 0.0);
    let pso_bias_neg = make_depth_pso(
        PSO_BIAS_NEG,
        ps_flat_spv.clone(),
        flat_merged.clone(),
        -10_000,
        -2.0,
    );
    let pso_bias_pos = make_depth_pso(PSO_BIAS_POS, ps_flat_spv, flat_merged, 10_000, 2.0);
    let pso_depth_ge = make_depth_pso(PSO_DEPTH_GE, ps_ge_spv, ge_merged, 0, 0.0);
    let pso_depth_le = make_depth_pso(PSO_DEPTH_LE, ps_le_spv, le_merged, 0, 0.0);

    if caps.depth_bias_clamp {
        exec.set_graphics_pso_ext(
            PSO_BIAS_NEG,
            D3d12ExecGraphicsPsoExt::default().with_depth_bias_clamp(-0.05),
        );
        exec.set_graphics_pso_ext(
            PSO_BIAS_POS,
            D3d12ExecGraphicsPsoExt::default().with_depth_bias_clamp(0.05),
        );
    }

    let color_slot = |rgba: [f32; 4]| {
        vec![inline_cbv_slot(
            flat_cbv_b,
            SHADER_STAGE_FRAGMENT_BIT,
            rgba.iter().map(|v| v.to_bits()).collect(),
        )]
    };

    let dyn_clamp = if caps.depth_bias_clamp { -0.05 } else { 0.0 };

    let commands = vec![
        barrier_cmd(
            RES_RT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        barrier_cmd(
            RES_DSV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: RES_DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_RT, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(RES_DSV, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(RES_VB, 0, 12)],
        },
        // Top half base sloped plane (dark gray)
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_BASE,
            bindings: color_slot([40.0 / 255.0, 40.0 / 255.0, 40.0 / 255.0, 1.0]),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Coplanar decal 1: negative PSO bias (green, wins cleanly)
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_BIAS_NEG,
            bindings: color_slot([0.0, 220.0 / 255.0, 60.0 / 255.0, 1.0]),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        // Coplanar decal 2: positive PSO bias (red, completely rejected)
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_BIAS_POS,
            bindings: color_slot([1.0, 0.0, 0.0, 1.0]),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 12,
            first_instance: 0,
        },
        // Coplanar decal 3: dynamic SetDepthBias negative override on PSO_BASE (cyan, wins cleanly)
        D3d12ExecCommand::SetDepthBias {
            constant_factor: -10_000.0,
            clamp: dyn_clamp,
            slope_factor: -2.0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_BASE,
            bindings: color_slot([0.0, 200.0 / 255.0, 1.0, 1.0]),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 18,
            first_instance: 0,
        },
        // Reset dynamic depth bias to 0 before bottom-half conservative depth pass
        D3d12ExecCommand::SetDepthBias {
            constant_factor: 0.0,
            clamp: 0.0,
            slope_factor: 0.0,
        },
        // Bottom half base flat plane at z=0.50 (dark blue)
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_BASE,
            bindings: color_slot([30.0 / 255.0, 40.0 / 255.0, 90.0 / 255.0, 1.0]),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 24,
            first_instance: 0,
        },
        // Conservative SV_DepthGreaterEqual quad (interpolated z=0.40, top=0.45 pass, bottom=0.65 fail)
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DEPTH_GE,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 30,
            first_instance: 0,
        },
        // Conservative SV_DepthLessEqual quad (interpolated z=0.60, top=0.35 pass, bottom=0.55 fail)
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DEPTH_LE,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 36,
            first_instance: 0,
        },
        barrier_cmd(
            RES_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RES_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(RES_VB, vb_bytes.as_slice())],
            &[(RES_RB, rt_rb_size as usize)],
            &[
                pso_base,
                pso_bias_neg,
                pso_bias_pos,
                pso_depth_ge,
                pso_depth_le,
            ],
            &[],
            &commands,
            None,
        )
        .expect("execute_batch depth bias + conservative depth");

    let rb = find_rb(&batch.readback_buffers, RES_RB);
    let c_top_base = [40u8, 40, 40, 255];
    let c_neg_decal = [0u8, 220, 60, 255];
    let c_dyn_decal = [0u8, 200, 255, 255];
    let c_bot_base = [30u8, 40, 90, 255];
    let c_ge_pass = [220u8, 40, 220, 255];
    let c_le_pass = [255u8, 160, 20, 255];

    let mut matched = 0u32;
    let mut neg_cnt = 0u32;
    let mut dyn_cnt = 0u32;
    let mut ge_cnt = 0u32;
    let mut le_cnt = 0u32;

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let expected = if y < 32 {
                if (4..20).contains(&x) && (4..28).contains(&y) {
                    neg_cnt += 1;
                    c_neg_decal
                } else if (44..60).contains(&x) && (4..28).contains(&y) {
                    dyn_cnt += 1;
                    c_dyn_decal
                } else {
                    c_top_base
                }
            } else if (4..28).contains(&x) && (36..48).contains(&y) {
                ge_cnt += 1;
                c_ge_pass
            } else if (36..60).contains(&x) && (36..48).contains(&y) {
                le_cnt += 1;
                c_le_pass
            } else {
                c_bot_base
            };
            let actual = read_rgba8(rb, rt_pitch, x, y);
            assert!(
                max_rgba_diff(actual, expected) <= 1,
                "depth_bias/conservative_depth mismatch at ({x},{y}): got={actual:?} expected={expected:?}"
            );
            matched += 1;
        }
    }

    eprintln!(
        "[entry870] {label}: pixels={matched}/4096 (neg_decal={neg_cnt} dyn_decal={dyn_cnt} ge_pass={ge_cnt} le_pass={le_cnt} clamp={})",
        caps.depth_bias_clamp
    );

    cleanup_and_check_leaks(&mut exec, &[RES_VB, RES_RT, RES_DSV, RES_RB], &[], label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
