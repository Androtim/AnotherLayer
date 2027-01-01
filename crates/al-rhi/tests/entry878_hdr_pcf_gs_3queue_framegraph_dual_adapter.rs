//! Entry #878: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **HDR `R16G16B16A16_FLOAT` Render -> Bright-Pass Threshold + `2x` Downsample Bloom ->
//!    ACES Filmic Tone-Map to `R8G8B8A8_UNORM`
//!    (`entry878_hdr_bloom_aces_tonemap_chain_dual_adapter`):**
//!    - Renders super-bright (`> 4.0` radiance) emissive geometry plus mid-tone (`0.5`) geometry
//!      over dark ambient clear into a `64x64` `R16G16B16A16_FLOAT` HDR render target.
//!    - Runs a compute bright-pass threshold + `2x` downsample + `3x3` box-filter blur into a
//!      `32x32` `R16G16B16A16_FLOAT` bloom `RWTexture2D` (`StorageImage`).
//!    - Composites the HDR buffer with the bilinearly upsampled bloom halo and applies Narkowicz
//!      ACES filmic tone-mapping into a `64x64` `R8G8B8A8_UNORM` target.
//!    - Verifies halo bleed outside emissive borders, HDR compression without clipping,
//!      `4096/4096` pixel parity (`<= 1 LSB`) against CPU reference, and zero-leak teardown.
//!
//! 2. **Depth-Only Shadow Pass (`D32_FLOAT`/`R32_TYPELESS` and `D24_UNORM_S8_UINT`/`R24G8_TYPELESS`)
//!    -> Hardware PCF `SampleCmpLevelZero` Shadowed Receiver Pass
//!    (`entry878_shadow_map_pcf_sample_cmp_level_zero_dual_adapter`):**
//!    - Renders a depth-only occluder quad (`ps_spirv: None`, `num_rts: 0`) into a `64x64` shadow
//!      map depth target (`z = 0.40` against cleared `1.0`).
//!    - Transitions `DEPTH_WRITE -> PIXEL_SHADER_RESOURCE` and samples the shadow map with a
//!      hardware comparison sampler (`LESS_EQUAL` + linear PCF) via `SampleCmpLevelZero`.
//!    - Exercises both `R32_TYPELESS`/`D32_FLOAT`/`R32_FLOAT` and
//!      `R24G8_TYPELESS`/`D24_UNORM_S8_UINT`/`R24_UNORM_X8_TYPELESS` depth formats and verifies
//!      exact lit (`1.0`), shadowed (`0.0`), soft penumbra edge (`0.5`), and soft penumbra corner
//!      (`0.75`) parity (`4096/4096` pixels, `<= 1 LSB`) + zero-leak teardown.
//!
//! 3. **Geometry Shader (`gs_5_0`) Point-to-Quad Billboard Expansion
//!    (`PointList -> TriangleStream`)
//!    (`entry878_geometry_shader_billboard_expansion_dual_adapter`):**
//!    - Submits 4 point vertices (`D3D_PRIMITIVE_TOPOLOGY_POINTLIST`) with center position, RGBA
//!      color, and NDC half-extent.
//!    - Expands each point into a 4-vertex (2-triangle) colored billboard quad in `gs_5_0` using
//!      `TriangleStream::Append` + `RestartStrip`.
//!    - Verifies exact `4096/4096` pixel parity across all 4 billboards and background +
//!      zero-leak teardown.
//!
//! 4. **3-Queue Timeline Frame Graph (`Copy` Upload -> `Compute` Procedural Noise/Lighting ->
//!    `Direct` Graphics Composite)
//!    (`entry878_three_queue_timeline_frame_graph_dual_adapter`):**
//!    - Chains three queue submissions strictly via monotonic timeline semaphore waits/signals:
//!      - `Copy` queue: uploads a `64x64` albedo texture and procedural lighting parameter buffer,
//!        signaling timeline value `1`.
//!      - `Compute` queue: waits on `1`, synthesizes a `64x64` procedural hash-noise + radial
//!        point-light lightmap into an `RWTexture2D<float4>`, signaling `2`.
//!      - `Direct` queue: waits on `2`, composites albedo and lightmap into a `64x64`
//!        `R8G8B8A8_UNORM` target and copies to readback, signaling `3`.
//!    - Verifies completed timeline value `3`, `4096/4096` pixel parity (`<= 1 LSB`) against CPU
//!      reference, and zero-leak teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, GS_SPIRV_BINDING_OFFSET, PS_SPIRV_BINDING_OFFSET,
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
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_TYPELESS: u32 = 39;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_R24G8_TYPELESS: u32 = 44;
const DXGI_FORMAT_D24_UNORM_S8_UINT: u32 = 45;
const DXGI_FORMAT_R24_UNORM_X8_TYPELESS: u32 = 46;

const D3D_PRIMITIVE_TOPOLOGY_POINTLIST: u32 = 1;
const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT: u32 = 0x94;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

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

const D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA: u32 = 0;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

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
const BLOOM_W: u32 = 32;
const BLOOM_H: u32 = 32;

struct AdapterCaps {
    device_name: String,
    vendor_id: u32,
    device_id: u32,
    geometry_shader: bool,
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
    let dir = std::env::temp_dir().join(format!("al_entry878_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry878 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        vendor_id: info.vendor_id,
        device_id: info.device_id,
        geometry_shader: vk_dev.supports_geometry_shader(),
    };
    eprintln!(
        "[entry878] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} gs={}",
        caps.device_name, caps.vendor_id, caps.device_id, caps.geometry_shader,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry878 skip] {label}: executor init failed ({e:?})");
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

fn push_fullscreen_pos3_quad(out: &mut Vec<u8>) {
    let verts = [
        [-1.0f32, 1.0, 0.5],
        [1.0, 1.0, 0.5],
        [-1.0, -1.0, 0.5],
        [1.0, 1.0, 0.5],
        [1.0, -1.0, 0.5],
        [-1.0, -1.0, 0.5],
    ];
    for v in verts {
        for f in v {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
}

fn push_rect_pos3_quad_z(
    out: &mut Vec<u8>,
    x0_px: u32,
    y0_px: u32,
    x1_px: u32,
    y1_px: u32,
    z: f32,
) {
    let l = (x0_px as f32 / IMG_W as f32) * 2.0 - 1.0;
    let r = (x1_px as f32 / IMG_W as f32) * 2.0 - 1.0;
    let t = 1.0 - (y0_px as f32 / IMG_H as f32) * 2.0;
    let b = 1.0 - (y1_px as f32 / IMG_H as f32) * 2.0;
    let verts = [
        [l, t, z],
        [r, t, z],
        [l, b, z],
        [r, t, z],
        [r, b, z],
        [l, b, z],
    ];
    for v in verts {
        for f in v {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
}

fn push_rect_pos3_color4_quad(
    out: &mut Vec<u8>,
    x0_px: u32,
    y0_px: u32,
    x1_px: u32,
    y1_px: u32,
    color: [f32; 4],
) {
    let l = (x0_px as f32 / IMG_W as f32) * 2.0 - 1.0;
    let r = (x1_px as f32 / IMG_W as f32) * 2.0 - 1.0;
    let t = 1.0 - (y0_px as f32 / IMG_H as f32) * 2.0;
    let b = 1.0 - (y1_px as f32 / IMG_H as f32) * 2.0;
    let verts = [
        [l, t, 0.5],
        [r, t, 0.5],
        [l, b, 0.5],
        [r, t, 0.5],
        [r, b, 0.5],
        [l, b, 0.5],
    ];
    for v in verts {
        for f in v {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for c in color {
            out.extend_from_slice(&c.to_le_bytes());
        }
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
        "[entry878 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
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
    assert_eq!(
        ring.active_slab_count, 0,
        "{label}: active ring slabs leaked"
    );
    assert_eq!(
        ring.resident_slab_bytes, 0,
        "{label}: resident ring slab bytes leaked"
    );
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: pending resource destroys leaked"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending slab retires leaked"
    );
    assert_eq!(tracked, 0, "{label}: tracked allocated bytes leaked");
    assert_eq!(recycled, (0, 0), "{label}: recycled ring slabs leaked");
}

// ============================================================================
// Test 1: HDR R16G16B16A16_FLOAT Render -> Bright-Pass + 2x Downsample Bloom
//         -> ACES Filmic Tone-Map to R8G8B8A8_UNORM
// ============================================================================

fn aces_filmic(x: f32) -> f32 {
    let a = 2.51f32;
    let b = 0.03f32;
    let c = 2.43f32;
    let d = 0.59f32;
    let e = 0.14f32;
    ((x * (a * x + b)) / (x * (c * x + d) + e)).clamp(0.0, 1.0)
}

fn cpu_hdr_pixel(x: u32, y: u32) -> [f32; 3] {
    // Emissive box 1: [24..40, 24..40] super-bright warm (> 4.0 radiance)
    if (24..40).contains(&x) && (24..40).contains(&y) {
        return [4.2, 2.5, 0.5];
    }
    // Emissive box 2: [44..52, 12..20] super-bright cyan-green (> 4.0 radiance)
    if (44..52).contains(&x) && (12..20).contains(&y) {
        return [0.4, 5.0, 4.5];
    }
    // Mid-tone backdrop: [8..56, 8..56] (below bright-pass threshold 1.0)
    if (8..56).contains(&x) && (8..56).contains(&y) {
        return [0.50, 0.35, 0.25];
    }
    // Dark ambient clear
    [0.08, 0.08, 0.12]
}

fn cpu_hdr_bloom_aces_reference() -> Vec<[u8; 4]> {
    // Step 1: 64x64 HDR image
    let mut hdr = vec![[0.0f32; 3]; (IMG_W * IMG_H) as usize];
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            hdr[(y * IMG_W + x) as usize] = cpu_hdr_pixel(x, y);
        }
    }

    // Step 2: 32x32 2x-downsampled bright-pass (threshold = 1.0)
    let mut bright = vec![[0.0f32; 3]; (BLOOM_W * BLOOM_H) as usize];
    for by in 0..BLOOM_H {
        for bx in 0..BLOOM_W {
            let mut sum = [0.0f32; 3];
            for oy in 0..2 {
                for ox in 0..2 {
                    let p = hdr[((by * 2 + oy) * IMG_W + (bx * 2 + ox)) as usize];
                    for ch in 0..3 {
                        sum[ch] += p[ch];
                    }
                }
            }
            for ch in 0..3 {
                bright[(by * BLOOM_W + bx) as usize][ch] = (sum[ch] * 0.25 - 1.0).max(0.0);
            }
        }
    }

    // Step 3: 3x3 box-filter blur on the 32x32 bright-pass buffer
    let mut bloom = vec![[0.0f32; 3]; (BLOOM_W * BLOOM_H) as usize];
    for by in 0..BLOOM_H as i32 {
        for bx in 0..BLOOM_W as i32 {
            let mut acc = [0.0f32; 3];
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let sx = (bx + dx).clamp(0, BLOOM_W as i32 - 1) as u32;
                    let sy = (by + dy).clamp(0, BLOOM_H as i32 - 1) as u32;
                    let p = bright[(sy * BLOOM_W + sx) as usize];
                    for ch in 0..3 {
                        acc[ch] += p[ch];
                    }
                }
            }
            for ch in 0..3 {
                bloom[(by as u32 * BLOOM_W + bx as u32) as usize][ch] = acc[ch] / 9.0;
            }
        }
    }

    // Step 4: Composite (HDR + 0.35 * bilinear(bloom)) + ACES filmic tone-map
    let sample_bloom_bilinear = |u: f32, v: f32| -> [f32; 3] {
        let fx = (u * BLOOM_W as f32 - 0.5).clamp(0.0, (BLOOM_W - 1) as f32);
        let fy = (v * BLOOM_H as f32 - 0.5).clamp(0.0, (BLOOM_H - 1) as f32);
        let x0 = fx.floor() as u32;
        let y0 = fy.floor() as u32;
        let x1 = (x0 + 1).min(BLOOM_W - 1);
        let y1 = (y0 + 1).min(BLOOM_H - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let p00 = bloom[(y0 * BLOOM_W + x0) as usize];
        let p10 = bloom[(y0 * BLOOM_W + x1) as usize];
        let p01 = bloom[(y1 * BLOOM_W + x0) as usize];
        let p11 = bloom[(y1 * BLOOM_W + x1) as usize];
        let mut out = [0.0f32; 3];
        for ch in 0..3 {
            let top = p00[ch] + (p10[ch] - p00[ch]) * tx;
            let bot = p01[ch] + (p11[ch] - p01[ch]) * tx;
            out[ch] = top + (bot - top) * ty;
        }
        out
    };

    let mut ldr = vec![[0u8; 4]; (IMG_W * IMG_H) as usize];
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let u = (x as f32 + 0.5) / IMG_W as f32;
            let v = (y as f32 + 0.5) / IMG_H as f32;
            let h = hdr[(y * IMG_W + x) as usize];
            let b = sample_bloom_bilinear(u, v);
            let r = aces_filmic(h[0] + 0.35 * b[0]);
            let g = aces_filmic(h[1] + 0.35 * b[1]);
            let bl = aces_filmic(h[2] + 0.35 * b[2]);
            ldr[(y * IMG_W + x) as usize] = [unorm8(r), unorm8(g), unorm8(bl), 255];
        }
    }
    ldr
}

#[test]
fn entry878_hdr_bloom_aces_tonemap_chain_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("hdr_bloom_aces") else {
        return;
    };

    // Pass 1 shaders: render colored HDR quads into R16G16B16A16_FLOAT
    const HDR_SCENE_HLSL: &str = r#"
struct VSIn {
    float3 pos : POSITION;
    float4 col : COLOR0;
};
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut VSMain(VSIn input) {
    VSOut o;
    o.pos = float4(input.pos, 1.0);
    o.col = input.col;
    return o;
}
float4 PSMain(VSOut input) : SV_Target {
    return input.col;
}
"#;

    // Pass 2 compute shader: bright-pass threshold (1.0) + 2x downsample + 3x3 box blur
    const BLOOM_CS_HLSL: &str = r#"
Texture2D<float4> hdrTex : register(t0);
RWTexture2D<float4> bloomOut : register(u0);

float3 sampleBright2x2(int bx, int by) {
    int cx = clamp(bx, 0, 31);
    int cy = clamp(by, 0, 31);
    int sx = cx * 2;
    int sy = cy * 2;
    float3 s00 = hdrTex.Load(int3(sx,     sy,     0)).rgb;
    float3 s10 = hdrTex.Load(int3(sx + 1, sy,     0)).rgb;
    float3 s01 = hdrTex.Load(int3(sx,     sy + 1, 0)).rgb;
    float3 s11 = hdrTex.Load(int3(sx + 1, sy + 1, 0)).rgb;
    float3 avg = (s00 + s10 + s01 + s11) * 0.25;
    return max(avg - float3(1.0, 1.0, 1.0), float3(0.0, 0.0, 0.0));
}

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= 32 || dtid.y >= 32) {
        return;
    }
    int bx = (int)dtid.x;
    int by = (int)dtid.y;
    float3 acc = float3(0.0, 0.0, 0.0);
    acc += sampleBright2x2(bx - 1, by - 1);
    acc += sampleBright2x2(bx,     by - 1);
    acc += sampleBright2x2(bx + 1, by - 1);
    acc += sampleBright2x2(bx - 1, by    );
    acc += sampleBright2x2(bx,     by    );
    acc += sampleBright2x2(bx + 1, by    );
    acc += sampleBright2x2(bx - 1, by + 1);
    acc += sampleBright2x2(bx,     by + 1);
    acc += sampleBright2x2(bx + 1, by + 1);
    bloomOut[dtid.xy] = float4(acc / 9.0, 1.0);
}
"#;

    // Pass 3 shaders: composite HDR + bilinear bloom + ACES filmic tone-map -> R8G8B8A8_UNORM
    const TONEMAP_HLSL: &str = r#"
Texture2D<float4> hdrTex : register(t0);
Texture2D<float4> bloomTex : register(t1);
SamplerState linearSamp : register(s0);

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
float3 acesFilmic(float3 x) {
    float a = 2.51;
    float b = 0.03;
    float c = 2.43;
    float d = 0.59;
    float e = 0.14;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}
float4 PSMain(VSOut input) : SV_Target {
    int2 px = int2(input.pos.xy);
    float2 uv = (float2(px) + 0.5) / 64.0;
    float3 hdr = hdrTex.Load(int3(px, 0)).rgb;
    float3 bloom = bloomTex.SampleLevel(linearSamp, uv, 0.0).rgb;
    float3 combined = hdr + 0.35 * bloom;
    return float4(acesFilmic(combined), 1.0);
}
"#;

    let (hdr_vs_spv, hdr_vs_b) = compile_hlsl_stage(
        "hdr_scene.hlsl",
        HDR_SCENE_HLSL,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (hdr_ps_spv, hdr_ps_b) = compile_hlsl_stage(
        "hdr_scene.hlsl",
        HDR_SCENE_HLSL,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (bloom_cs_spv, bloom_cs_b) = compile_hlsl_stage(
        "bloom_cs.hlsl",
        BLOOM_CS_HLSL,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (tm_vs_spv, tm_vs_b) = compile_hlsl_stage(
        "tonemap.hlsl",
        TONEMAP_HLSL,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (tm_ps_spv, tm_ps_b) = compile_hlsl_stage(
        "tonemap.hlsl",
        TONEMAP_HLSL,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_hdr_srv = find_binding(&bloom_cs_b, &[1], 0);
    let cs_bloom_uav = find_binding(&bloom_cs_b, &[10], 0);
    let tm_hdr_srv = find_binding(&tm_ps_b, &[1], 0);
    let tm_bloom_srv = find_binding(&tm_ps_b, &[1], 1);
    let tm_samp = find_binding(&tm_ps_b, &[3], 0);

    const RES_VB_SCENE: u64 = 878101;
    const RES_VB_FS: u64 = 878102;
    const RES_HDR_TEX: u64 = 878103;
    const RES_BLOOM_TEX: u64 = 878104;
    const RES_LDR_TEX: u64 = 878105;
    const RES_RB_LDR: u64 = 878106;

    let mut scene_vb = Vec::new();
    push_rect_pos3_color4_quad(&mut scene_vb, 8, 8, 56, 56, [0.50, 0.35, 0.25, 1.0]);
    push_rect_pos3_color4_quad(&mut scene_vb, 24, 24, 40, 40, [4.2, 2.5, 0.5, 1.0]);
    push_rect_pos3_color4_quad(&mut scene_vb, 44, 12, 52, 20, [0.4, 5.0, 4.5, 1.0]);

    let mut fs_vb = Vec::new();
    push_fullscreen_pos3_quad(&mut fs_vb);

    let pitch = aligned_pitch(IMG_W * 4);
    let rb_size = u64::from(pitch * IMG_H);

    let resources = vec![
        make_buffer_spec(RES_VB_SCENE, scene_vb.len() as u64, true, false),
        make_buffer_spec(RES_VB_FS, fs_vb.len() as u64, true, false),
        make_tex2d_spec(
            RES_HDR_TEX,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            true,
        ),
        make_tex2d_spec(
            RES_BLOOM_TEX,
            BLOOM_W,
            BLOOM_H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            RES_LDR_TEX,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RES_RB_LDR, rb_size, false, true),
    ];

    const PSO_HDR_SCENE: u64 = 878110;
    const PSO_BLOOM_CS: u64 = 878111;
    const PSO_TONEMAP: u64 = 878112;

    let hdr_pso = base_gfx_pso(
        PSO_HDR_SCENE,
        hdr_vs_spv,
        Some(hdr_ps_spv),
        merge_bindings(&[&hdr_vs_b, &hdr_ps_b]),
        vec![("POSITION".into(), 0, 0), ("COLOR".into(), 0, 1)],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".into(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "COLOR".into(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 12,
                input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                instance_data_step_rate: 0,
            },
        ],
        DXGI_FORMAT_R16G16B16A16_FLOAT,
    );

    let bloom_pso = D3d12ExecComputePsoSpec {
        id: PSO_BLOOM_CS,
        cs_spirv: bloom_cs_spv,
        bindings: bloom_cs_b,
    };

    let tm_pso = base_gfx_pso(
        PSO_TONEMAP,
        tm_vs_spv,
        Some(tm_ps_spv),
        merge_bindings(&[&tm_vs_b, &tm_ps_b]),
        vec![("POSITION".into(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".into(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            instance_data_step_rate: 0,
        }],
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let cmds = vec![
        // Pass 1: HDR scene draw into R16G16B16A16_FLOAT
        barrier_cmd(
            RES_HDR_TEX,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_HDR_TEX,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.08, 0.08, 0.12, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_HDR_TEX, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(RES_VB_SCENE, 0, 28)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_HDR_SCENE,
            bindings: Vec::new(),
            vertex_count: 18,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 2: Compute bright-pass + 2x downsample + 3x3 box blur into 32x32 R16G16B16A16_FLOAT
        barrier_cmd(
            RES_HDR_TEX,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RES_BLOOM_TEX,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_BLOOM_CS,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cs_hdr_srv.spirv_binding,
                    kind: cs_hdr_srv.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: RES_HDR_TEX,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cs_bloom_uav.spirv_binding,
                    kind: cs_bloom_uav.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: RES_BLOOM_TEX,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    },
                },
            ],
            x: BLOOM_W / 8,
            y: BLOOM_H / 8,
            z: 1,
        },
        // Pass 3: Composite + ACES filmic tone-map -> 64x64 R8G8B8A8_UNORM
        barrier_cmd(
            RES_HDR_TEX,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RES_BLOOM_TEX,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RES_LDR_TEX,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_LDR_TEX,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_LDR_TEX, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(RES_VB_FS, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_TONEMAP,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: tm_hdr_srv.spirv_binding,
                    kind: tm_hdr_srv.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: RES_HDR_TEX,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: tm_bloom_srv.spirv_binding,
                    kind: tm_bloom_srv.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: RES_BLOOM_TEX,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: tm_samp.spirv_binding,
                    kind: tm_samp.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::Sampler {
                        filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                        address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        mip_lod_bias: 0.0,
                        max_anisotropy: 1,
                        comparison_func: 0,
                        border_color: 0,
                        custom_border_rgba: None,
                        min_lod: 0.0,
                        max_lod: 0.0,
                    },
                },
            ],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RES_LDR_TEX,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_LDR,
            dst_offset: 0,
            row_pitch: pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RES_LDR_TEX,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[(RES_VB_SCENE, &scene_vb), (RES_VB_FS, &fs_vb)],
            &[(RES_RB_LDR, rb_size as usize)],
            &[hdr_pso, tm_pso],
            &[bloom_pso],
            &cmds,
            None,
        )
        .expect("entry878 HDR bloom + ACES tone-map batch");

    let rb = find_rb(&out.readback_buffers, RES_RB_LDR);
    let expected = cpu_hdr_bloom_aces_reference();

    // Check bloom halo bleed outside the emissive [24..40, 24..40] box onto the mid-tone quad
    let mid_unbloomed = read_rgba8(rb, pitch, 10, 32);
    let mid_halo = read_rgba8(rb, pitch, 23, 32);
    let emissive_core = read_rgba8(rb, pitch, 32, 32);
    assert!(
        mid_halo[0] > mid_unbloomed[0] + 10,
        "expected visible red bloom halo bleed at (23,32)={mid_halo:?} vs unbloomed (10,32)={mid_unbloomed:?}"
    );
    assert!(
        emissive_core[0] > 235 && emissive_core[0] < 255,
        "expected ACES filmic compression on super-bright core (32,32)={emissive_core:?}"
    );

    let mut max_diff = 0u8;
    let mut matched = 0u32;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let got = read_rgba8(rb, pitch, x, y);
            let exp = expected[(y * IMG_W + x) as usize];
            let diff = max_rgba_diff(got, exp);
            max_diff = max_diff.max(diff);
            assert!(
                diff <= 1,
                "HDR/bloom/ACES mismatch at ({x},{y}) on `{}`: got={got:?} exp={exp:?} diff={diff}",
                caps.device_name
            );
            matched += 1;
        }
    }

    eprintln!(
        "[entry878 PASS] hdr_bloom_aces on `{}`: pixels={matched}/4096 max_diff={max_diff} LSB unbloomed={mid_unbloomed:?} halo={mid_halo:?} core={emissive_core:?}",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            RES_VB_SCENE,
            RES_VB_FS,
            RES_HDR_TEX,
            RES_BLOOM_TEX,
            RES_LDR_TEX,
            RES_RB_LDR,
        ],
        "hdr_bloom_aces",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Depth-Only Shadow Pass (R32_TYPELESS/D32_FLOAT + R24G8_TYPELESS/
//         D24_UNORM_S8_UINT) -> Hardware PCF SampleCmpLevelZero Receiver Pass
// ============================================================================

fn cpu_shadow_pcf_reference(x: u32, y: u32) -> (f32, [u8; 4]) {
    // Occluder occupies [16..48, 16..48] at depth 0.40; background is 1.0.
    // Receiver samples at uv = (float2(x, y) + 1.0) / 64.0 with ref_z = 0.60 and LESS_EQUAL.
    // u * 64 - 0.5 = x + 0.5 -> exact 50/50 bilinear midpoint between texels x and min(x+1, 63).
    let x0 = x.min(IMG_W - 1);
    let x1 = (x + 1).min(IMG_W - 1);
    let y0 = y.min(IMG_H - 1);
    let y1 = (y + 1).min(IMG_H - 1);
    let lit_texel = |tx: u32, ty: u32| -> f32 {
        let occluded = (16..48).contains(&tx) && (16..48).contains(&ty);
        if occluded {
            0.0 // 0.60 <= 0.40 is false
        } else {
            1.0 // 0.60 <= 1.00 is true
        }
    };
    let shadow =
        0.25 * (lit_texel(x0, y0) + lit_texel(x1, y0) + lit_texel(x0, y1) + lit_texel(x1, y1));
    let r = 0.15 + (0.95 - 0.15) * shadow;
    let g = 0.20 + (0.90 - 0.20) * shadow;
    let b = 0.35 + (0.75 - 0.35) * shadow;
    (shadow, [unorm8(r), unorm8(g), unorm8(b), 255])
}

#[allow(clippy::too_many_arguments)]
fn run_shadow_pcf_variant(
    exec: &mut D3d12VkExecutor,
    caps: &AdapterCaps,
    tag: &str,
    base_id: u64,
    tex_dxgi_format: u32,
    dsv_dxgi_format: u32,
    srv_dxgi_format: u32,
    occ_vs_spv: &[u32],
    occ_vs_b: &[D3d12ExecShaderBindingSpec],
    rcv_vs_spv: &[u32],
    rcv_vs_b: &[D3d12ExecShaderBindingSpec],
    rcv_ps_spv: &[u32],
    rcv_ps_b: &[D3d12ExecShaderBindingSpec],
) {
    let shadow_srv = find_binding(rcv_ps_b, &[1], 0);
    let shadow_samp = find_binding(rcv_ps_b, &[3], 0);

    let res_vb_occ = base_id + 1;
    let res_vb_fs = base_id + 2;
    let res_shadow_map = base_id + 3;
    let res_color_rt = base_id + 4;
    let res_rb_color = base_id + 5;

    let pso_shadow_depth = base_id + 10;
    let pso_receiver = base_id + 11;

    let mut occ_vb = Vec::new();
    push_rect_pos3_quad_z(&mut occ_vb, 16, 16, 48, 48, 0.40);

    let mut fs_vb = Vec::new();
    push_fullscreen_pos3_quad(&mut fs_vb);

    let pitch = aligned_pitch(IMG_W * 4);
    let rb_size = u64::from(pitch * IMG_H);

    let resources = vec![
        make_buffer_spec(res_vb_occ, occ_vb.len() as u64, true, false),
        make_buffer_spec(res_vb_fs, fs_vb.len() as u64, true, false),
        make_tex2d_spec(
            res_shadow_map,
            IMG_W,
            IMG_H,
            1,
            tex_dxgi_format,
            true,
            false,
        ),
        make_tex2d_spec(
            res_color_rt,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(res_rb_color, rb_size, false, true),
    ];

    let mut shadow_pso = base_gfx_pso(
        pso_shadow_depth,
        occ_vs_spv.to_vec(),
        None, // Depth-only shadow pass (no PS)
        occ_vs_b.to_vec(),
        vec![("POSITION".into(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".into(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            instance_data_step_rate: 0,
        }],
        0,
    );
    shadow_pso.num_rts = 0;
    shadow_pso.rtv_formats = [0; 8];
    shadow_pso.dsv_format = dsv_dxgi_format;
    shadow_pso.depth_enable = true;
    shadow_pso.depth_write = true;
    shadow_pso.depth_func = D3D12_COMPARISON_FUNC_LESS;

    let receiver_pso = base_gfx_pso(
        pso_receiver,
        rcv_vs_spv.to_vec(),
        Some(rcv_ps_spv.to_vec()),
        merge_bindings(&[rcv_vs_b, rcv_ps_b]),
        vec![("POSITION".into(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".into(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            instance_data_step_rate: 0,
        }],
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let cmds = vec![
        // Pass 1: Depth-only occluder pass into 64x64 shadow map
        barrier_cmd(
            res_shadow_map,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        ),
        D3d12ExecCommand::ClearDsv {
            resource_id: res_shadow_map,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: if dsv_dxgi_format == DXGI_FORMAT_D24_UNORM_S8_UINT {
                3
            } else {
                1
            },
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: Vec::new(),
            dsv: Some(D3d12ExecRenderTarget::mip(res_shadow_map, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(res_vb_occ, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: pso_shadow_depth,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Transition DEPTH_WRITE -> PIXEL_SHADER_RESOURCE
        barrier_cmd(
            res_shadow_map,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            res_color_rt,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: res_color_rt,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(res_color_rt, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(res_vb_fs, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: pso_receiver,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: shadow_srv.spirv_binding,
                    kind: shadow_srv.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: res_shadow_map,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: srv_dxgi_format,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: shadow_samp.spirv_binding,
                    kind: shadow_samp.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::Sampler {
                        filter: D3D12_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT,
                        address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        mip_lod_bias: 0.0,
                        max_anisotropy: 1,
                        comparison_func: D3D12_COMPARISON_FUNC_LESS_EQUAL,
                        border_color: 0,
                        custom_border_rgba: None,
                        min_lod: 0.0,
                        max_lod: 0.0,
                    },
                },
            ],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            res_color_rt,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: res_rb_color,
            dst_offset: 0,
            row_pitch: pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: res_color_rt,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[(res_vb_occ, &occ_vb), (res_vb_fs, &fs_vb)],
            &[(res_rb_color, rb_size as usize)],
            &[shadow_pso, receiver_pso],
            &[],
            &cmds,
            None,
        )
        .unwrap_or_else(|e| panic!("entry878 shadow PCF ({tag}) batch failed: {e:?}"));

    let rb = find_rb(&out.readback_buffers, res_rb_color);
    let mut lit_count = 0u32;
    let mut shadow_count = 0u32;
    let mut edge_count = 0u32;
    let mut corner_count = 0u32;
    let mut max_diff = 0u8;

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let (vis, exp) = cpu_shadow_pcf_reference(x, y);
            let got = read_rgba8(rb, pitch, x, y);
            let diff = max_rgba_diff(got, exp);
            max_diff = max_diff.max(diff);
            assert!(
                diff <= 1,
                "shadow PCF ({tag}) mismatch at ({x},{y}) on `{}`: vis={vis} got={got:?} exp={exp:?} diff={diff}",
                caps.device_name
            );
            if vis == 1.0 {
                lit_count += 1;
            } else if vis == 0.0 {
                shadow_count += 1;
            } else if (vis - 0.5).abs() < 1e-4 {
                edge_count += 1;
            } else if (vis - 0.75).abs() < 1e-4 {
                corner_count += 1;
            }
        }
    }

    assert!(lit_count > 2000, "{tag}: expected lit pixels");
    assert!(
        shadow_count > 900,
        "{tag}: expected shadowed interior pixels"
    );
    assert_eq!(
        edge_count, 124,
        "{tag}: expected 4x31 soft penumbra edge pixels"
    );
    assert_eq!(
        corner_count, 4,
        "{tag}: expected 4 soft penumbra corner pixels"
    );

    eprintln!(
        "[entry878 PASS] shadow_pcf({tag}) on `{}`: pixels=4096/4096 max_diff={max_diff} LSB lit={lit_count} shadowed={shadow_count} edge_0.5={edge_count} corner_0.75={corner_count}",
        caps.device_name
    );

    cleanup_and_check_leaks(
        exec,
        &[
            res_vb_occ,
            res_vb_fs,
            res_shadow_map,
            res_color_rt,
            res_rb_color,
        ],
        tag,
    );
}

#[test]
fn entry878_shadow_map_pcf_sample_cmp_level_zero_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("shadow_pcf") else {
        return;
    };

    const OCC_VS_HLSL: &str = r#"
struct VSIn {
    float3 pos : POSITION;
};
float4 VSMain(VSIn input) : SV_Position {
    return float4(input.pos, 1.0);
}
"#;

    const RECEIVER_HLSL: &str = r#"
Texture2D<float> shadowMap : register(t0);
SamplerComparisonState shadowSamp : register(s0);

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
float4 PSMain(VSOut input) : SV_Target {
    float2 px = floor(input.pos.xy);
    float2 uv = (px + float2(1.0, 1.0)) / 64.0;
    float vis = shadowMap.SampleCmpLevelZero(shadowSamp, uv, 0.60);
    float3 shadowedCol = float3(0.15, 0.20, 0.35);
    float3 litCol = float3(0.95, 0.90, 0.75);
    return float4(lerp(shadowedCol, litCol, vis), 1.0);
}
"#;

    let (occ_vs_spv, occ_vs_b) = compile_hlsl_stage(
        "shadow_occ.hlsl",
        OCC_VS_HLSL,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (rcv_vs_spv, rcv_vs_b) = compile_hlsl_stage(
        "shadow_rcv.hlsl",
        RECEIVER_HLSL,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (rcv_ps_spv, rcv_ps_b) = compile_hlsl_stage(
        "shadow_rcv.hlsl",
        RECEIVER_HLSL,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    // Variant A: R32_TYPELESS resource with D32_FLOAT DSV and R32_FLOAT SRV
    run_shadow_pcf_variant(
        &mut exec,
        &caps,
        "shadow_pcf_d32_float",
        878200,
        DXGI_FORMAT_R32_TYPELESS,
        DXGI_FORMAT_D32_FLOAT,
        DXGI_FORMAT_R32_FLOAT,
        &occ_vs_spv,
        &occ_vs_b,
        &rcv_vs_spv,
        &rcv_vs_b,
        &rcv_ps_spv,
        &rcv_ps_b,
    );

    // Variant B: R24G8_TYPELESS resource with D24_UNORM_S8_UINT DSV and R24_UNORM_X8_TYPELESS SRV
    run_shadow_pcf_variant(
        &mut exec,
        &caps,
        "shadow_pcf_d24_unorm_s8",
        878250,
        DXGI_FORMAT_R24G8_TYPELESS,
        DXGI_FORMAT_D24_UNORM_S8_UINT,
        DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        &occ_vs_spv,
        &occ_vs_b,
        &rcv_vs_spv,
        &rcv_vs_b,
        &rcv_ps_spv,
        &rcv_ps_b,
    );

    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Geometry Shader (gs_5_0) Point-to-Quad Billboard Expansion
//         (PointList -> TriangleStream)
// ============================================================================

#[test]
fn entry878_geometry_shader_billboard_expansion_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("gs_billboard") else {
        return;
    };
    if !caps.geometry_shader {
        eprintln!(
            "[entry878 skip] gs_billboard: adapter `{}` lacks geometryShader",
            caps.device_name
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const BILLBOARD_HLSL: &str = r#"
struct VSIn {
    float3 pos : POSITION;
    float4 color : COLOR0;
    float2 halfSize : TEXCOORD0;
};
struct VSOut {
    float4 pos : SV_Position;
    float4 color : COLOR0;
    float2 halfSize : TEXCOORD0;
};
struct GSOut {
    float4 pos : SV_Position;
    float4 color : COLOR0;
};

VSOut VSMain(VSIn input) {
    VSOut o;
    o.pos = float4(input.pos, 1.0);
    o.color = input.color;
    o.halfSize = input.halfSize;
    return o;
}

[maxvertexcount(4)]
void GSMain(point VSOut input[1], inout TriangleStream<GSOut> stream) {
    float2 c = input[0].pos.xy;
    float2 h = input[0].halfSize;
    float4 col = input[0].color;

    GSOut v;
    v.color = col;

    v.pos = float4(c.x - h.x, c.y + h.y, 0.5, 1.0);
    stream.Append(v);
    v.pos = float4(c.x + h.x, c.y + h.y, 0.5, 1.0);
    stream.Append(v);
    v.pos = float4(c.x - h.x, c.y - h.y, 0.5, 1.0);
    stream.Append(v);
    v.pos = float4(c.x + h.x, c.y - h.y, 0.5, 1.0);
    stream.Append(v);
    stream.RestartStrip();
}

float4 PSMain(GSOut input) : SV_Target {
    return input.color;
}
"#;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "gs_billboard.hlsl",
        BILLBOARD_HLSL,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (gs_spv, gs_b) = compile_hlsl_stage(
        "gs_billboard.hlsl",
        BILLBOARD_HLSL,
        "GSMain",
        "gs_5_0",
        ShaderStage::Geometry,
        GS_SPIRV_BINDING_OFFSET,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "gs_billboard.hlsl",
        BILLBOARD_HLSL,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    // 4 point vertices expanding to 4 exact 16x16 pixel billboards:
    // NDC half-extent 0.25 -> 16 pixels wide and tall on a 64x64 target.
    // (-0.5, +0.5) -> x in [8..24), y in [8..24)
    // (+0.5, +0.5) -> x in [40..56), y in [8..24)
    // (-0.5, -0.5) -> x in [8..24), y in [40..56)
    // (+0.5, -0.5) -> x in [40..56), y in [40..56)
    #[derive(Clone, Copy)]
    struct BillboardSpec {
        pos: [f32; 3],
        col: [f32; 4],
        half: [f32; 2],
        rect: (u32, u32, u32, u32),
    }
    let billboards = [
        BillboardSpec {
            pos: [-0.5, 0.5, 0.5],
            col: [1.0, 0.20, 0.20, 1.0],
            half: [0.25, 0.25],
            rect: (8, 8, 24, 24),
        },
        BillboardSpec {
            pos: [0.5, 0.5, 0.5],
            col: [0.20, 1.0, 0.20, 1.0],
            half: [0.25, 0.25],
            rect: (40, 8, 56, 24),
        },
        BillboardSpec {
            pos: [-0.5, -0.5, 0.5],
            col: [0.20, 0.40, 1.0, 1.0],
            half: [0.25, 0.25],
            rect: (8, 40, 24, 56),
        },
        BillboardSpec {
            pos: [0.5, -0.5, 0.5],
            col: [1.0, 0.85, 0.15, 1.0],
            half: [0.25, 0.25],
            rect: (40, 40, 56, 56),
        },
    ];

    let mut pt_vb = Vec::new();
    for b in billboards {
        for f in b.pos {
            pt_vb.extend_from_slice(&f.to_le_bytes());
        }
        for f in b.col {
            pt_vb.extend_from_slice(&f.to_le_bytes());
        }
        for f in b.half {
            pt_vb.extend_from_slice(&f.to_le_bytes());
        }
    }

    const RES_VB_PTS: u64 = 878301;
    const RES_RT: u64 = 878302;
    const RES_RB: u64 = 878303;
    const PSO_GS_BILLBOARD: u64 = 878310;

    let pitch = aligned_pitch(IMG_W * 4);
    let rb_size = u64::from(pitch * IMG_H);

    let resources = vec![
        make_buffer_spec(RES_VB_PTS, pt_vb.len() as u64, true, false),
        make_tex2d_spec(
            RES_RT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RES_RB, rb_size, false, true),
    ];

    let mut pso = base_gfx_pso(
        PSO_GS_BILLBOARD,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &gs_b, &ps_b]),
        vec![
            ("POSITION".into(), 0, 0),
            ("COLOR".into(), 0, 1),
            ("TEXCOORD".into(), 0, 2),
        ],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".into(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "COLOR".into(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 12,
                input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "TEXCOORD".into(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 28,
                input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                instance_data_step_rate: 0,
            },
        ],
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    pso.gs_spirv = Some(gs_spv);

    let bg = [0.10f32, 0.12, 0.16, 1.0];
    let bg_u8 = [unorm8(bg[0]), unorm8(bg[1]), unorm8(bg[2]), 255];

    let cmds = vec![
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
            color: bg,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(RES_VB_PTS, 0, 36)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GS_BILLBOARD,
            bindings: Vec::new(),
            vertex_count: 4,
            instance_count: 1,
            first_vertex: 0,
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
            row_pitch: pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RES_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[(RES_VB_PTS, &pt_vb)],
            &[(RES_RB, rb_size as usize)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("entry878 GS billboard batch");

    let rb = find_rb(&out.readback_buffers, RES_RB);
    let mut max_diff = 0u8;
    let mut billboard_px = 0u32;

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let mut exp = bg_u8;
            for b in &billboards {
                let (x0, y0, x1, y1) = b.rect;
                if (x0..x1).contains(&x) && (y0..y1).contains(&y) {
                    exp = [unorm8(b.col[0]), unorm8(b.col[1]), unorm8(b.col[2]), 255];
                    billboard_px += 1;
                    break;
                }
            }
            let got = read_rgba8(rb, pitch, x, y);
            let diff = max_rgba_diff(got, exp);
            max_diff = max_diff.max(diff);
            assert!(
                diff <= 1,
                "GS billboard mismatch at ({x},{y}) on `{}`: got={got:?} exp={exp:?} diff={diff}",
                caps.device_name
            );
        }
    }
    assert_eq!(billboard_px, 4 * 16 * 16, "expected 4 16x16 billboards");

    eprintln!(
        "[entry878 PASS] gs_billboard on `{}`: pixels=4096/4096 billboard_px={billboard_px} max_diff={max_diff} LSB",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &[RES_VB_PTS, RES_RT, RES_RB], "gs_billboard");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: 3-Queue Timeline Frame Graph (Copy Upload -> Compute Procedural
//         Noise/Lighting -> Direct Graphics Composite)
// ============================================================================

fn cpu_hash_noise(x: u32, y: u32, seed: u32) -> f32 {
    let h = x.wrapping_mul(73_856_093) ^ y.wrapping_mul(19_349_663) ^ seed.wrapping_mul(83_492_791);
    let h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    let h = h ^ (h >> 16);
    0.85 + 0.15 * ((h & 0xFF) as f32 / 255.0)
}

fn cpu_three_queue_reference(x: u32, y: u32, light_cx: f32, light_cy: f32, seed: u32) -> [u8; 4] {
    // Albedo checkerboard + gradient uploaded by Copy queue
    let checker = (((x / 8) + (y / 8)) & 1) == 0;
    let ar = if checker {
        (0.25 + 0.65 * (x as f32 / 63.0)).clamp(0.0, 1.0)
    } else {
        (0.15 + 0.35 * (x as f32 / 63.0)).clamp(0.0, 1.0)
    };
    let ag = if checker {
        (0.30 + 0.55 * (y as f32 / 63.0)).clamp(0.0, 1.0)
    } else {
        (0.45 + 0.40 * (y as f32 / 63.0)).clamp(0.0, 1.0)
    };
    let ab = if checker { 0.35 } else { 0.70 };
    // Quantize albedo through R8G8B8A8_UNORM upload
    let alb = [
        unorm8(ar) as f32 / 255.0,
        unorm8(ag) as f32 / 255.0,
        unorm8(ab) as f32 / 255.0,
    ];

    // Procedural noise + radial falloff lightmap computed by Compute queue
    let dx = x as f32 - light_cx;
    let dy = y as f32 - light_cy;
    let dist = (dx * dx + dy * dy).sqrt();
    let atten = (1.0 - dist / 44.0).clamp(0.0, 1.0);
    let falloff = atten * atten;
    let noise = cpu_hash_noise(x, y, seed);
    let lr = (0.20 + 0.95 * falloff) * noise;
    let lg = (0.18 + 0.85 * falloff) * noise;
    let lb = (0.22 + 0.65 * falloff) * noise;

    // Composite by Direct queue
    let fr = (alb[0] * lr + 0.04).clamp(0.0, 1.0);
    let fg = (alb[1] * lg + 0.04).clamp(0.0, 1.0);
    let fb = (alb[2] * lb + 0.05).clamp(0.0, 1.0);
    [unorm8(fr), unorm8(fg), unorm8(fb), 255]
}

#[test]
fn entry878_three_queue_timeline_frame_graph_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("three_queue_framegraph") else {
        return;
    };

    const LIGHTMAP_CS_HLSL: &str = r#"
StructuredBuffer<uint> cfgBuf : register(t0);
RWTexture2D<float4> lightmapOut : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= 64 || dtid.y >= 64) {
        return;
    }
    uint cx = cfgBuf[0];
    uint cy = cfgBuf[1];
    uint seed = cfgBuf[2];

    uint h = (dtid.x * 73856093u) ^ (dtid.y * 19349663u) ^ (seed * 83492791u);
    h = (h ^ (h >> 13)) * 1274126177u;
    h = h ^ (h >> 16);
    float noise = 0.85 + 0.15 * ((float)(h & 255u) / 255.0);

    float dx = (float)dtid.x - (float)cx;
    float dy = (float)dtid.y - (float)cy;
    float dist = sqrt(dx * dx + dy * dy);
    float atten = saturate(1.0 - dist / 44.0);
    float falloff = atten * atten;

    float3 lightCol = float3(
        (0.20 + 0.95 * falloff) * noise,
        (0.18 + 0.85 * falloff) * noise,
        (0.22 + 0.65 * falloff) * noise
    );
    lightmapOut[dtid.xy] = float4(lightCol, 1.0);
}
"#;

    const COMPOSITE_HLSL: &str = r#"
Texture2D<float4> albedoTex : register(t0);
Texture2D<float4> lightmapTex : register(t1);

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
float4 PSMain(VSOut input) : SV_Target {
    int2 px = int2(input.pos.xy);
    float3 alb = albedoTex.Load(int3(px, 0)).rgb;
    float3 lightCol = lightmapTex.Load(int3(px, 0)).rgb;
    float3 finalCol = saturate(alb * lightCol + float3(0.04, 0.04, 0.05));
    return float4(finalCol, 1.0);
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_stage(
        "framegraph_cs.hlsl",
        LIGHTMAP_CS_HLSL,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "framegraph_gfx.hlsl",
        COMPOSITE_HLSL,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "framegraph_gfx.hlsl",
        COMPOSITE_HLSL,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_cfg_srv = find_binding(&cs_b, &[2], 0);
    let cs_lm_uav = find_binding(&cs_b, &[10], 0);
    let ps_alb_srv = find_binding(&ps_b, &[1], 0);
    let ps_lm_srv = find_binding(&ps_b, &[1], 1);

    const FENCE_ID: u64 = 878400;
    const RES_UPLOAD_CFG: u64 = 878401;
    const RES_DEV_CFG: u64 = 878402;
    const RES_UPLOAD_ALB: u64 = 878403;
    const RES_ALBEDO_TEX: u64 = 878404;
    const RES_LIGHTMAP_TEX: u64 = 878405;
    const RES_VB_FS: u64 = 878406;
    const RES_FINAL_RT: u64 = 878407;
    const RES_RB_FINAL: u64 = 878408;

    const PSO_LIGHTMAP_CS: u64 = 878410;
    const PSO_COMPOSITE_GFX: u64 = 878411;

    let light_cx = 28u32;
    let light_cy = 34u32;
    let noise_seed = 0x05A1_7878_u32;

    let mut cfg_bytes = Vec::new();
    for word in [light_cx, light_cy, noise_seed, 0u32] {
        cfg_bytes.extend_from_slice(&word.to_le_bytes());
    }

    let pitch = aligned_pitch(IMG_W * 4);
    let rb_size = u64::from(pitch * IMG_H);

    let mut alb_upload = vec![0u8; rb_size as usize];
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let checker = (((x / 8) + (y / 8)) & 1) == 0;
            let ar = if checker {
                (0.25 + 0.65 * (x as f32 / 63.0)).clamp(0.0, 1.0)
            } else {
                (0.15 + 0.35 * (x as f32 / 63.0)).clamp(0.0, 1.0)
            };
            let ag = if checker {
                (0.30 + 0.55 * (y as f32 / 63.0)).clamp(0.0, 1.0)
            } else {
                (0.45 + 0.40 * (y as f32 / 63.0)).clamp(0.0, 1.0)
            };
            let ab = if checker { 0.35 } else { 0.70 };
            let off = (y * pitch + x * 4) as usize;
            alb_upload[off] = unorm8(ar);
            alb_upload[off + 1] = unorm8(ag);
            alb_upload[off + 2] = unorm8(ab);
            alb_upload[off + 3] = 255;
        }
    }

    let mut fs_vb = Vec::new();
    push_fullscreen_pos3_quad(&mut fs_vb);

    let resources = vec![
        make_buffer_spec(RES_UPLOAD_CFG, 256, true, false),
        make_buffer_spec(RES_DEV_CFG, 256, false, false),
        make_buffer_spec(RES_UPLOAD_ALB, rb_size, true, false),
        make_tex2d_spec(
            RES_ALBEDO_TEX,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            RES_LIGHTMAP_TEX,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_buffer_spec(RES_VB_FS, fs_vb.len() as u64, true, false),
        make_tex2d_spec(
            RES_FINAL_RT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RES_RB_FINAL, rb_size, false, true),
    ];

    let cs_pso = D3d12ExecComputePsoSpec {
        id: PSO_LIGHTMAP_CS,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };

    let gfx_pso = base_gfx_pso(
        PSO_COMPOSITE_GFX,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        vec![("POSITION".into(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".into(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            instance_data_step_rate: 0,
        }],
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    exec.create_fence(FENCE_ID, 0)
        .expect("create timeline fence");

    // Queue 1 (Copy): upload config buffer + 64x64 albedo texture, signal timeline value 1
    exec.execute_batch_on_queue(
        D3d12ExecQueueKind::Copy,
        &resources,
        &[
            (RES_UPLOAD_CFG, &cfg_bytes),
            (RES_UPLOAD_ALB, &alb_upload),
            (RES_VB_FS, &fs_vb),
        ],
        &[],
        &[],
        &[],
        &[
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: RES_DEV_CFG,
                dst_offset: 0,
                src_id: RES_UPLOAD_CFG,
                src_offset: 0,
                num_bytes: cfg_bytes.len() as u64,
            },
            barrier_cmd(
                RES_ALBEDO_TEX,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
            D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: RES_ALBEDO_TEX,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: RES_UPLOAD_ALB,
                src_offset: 0,
                row_pitch: pitch,
                width: IMG_W,
                height: IMG_H,
                depth: 1,
            },
        ],
        &[],
        &[(FENCE_ID, 1)],
        false,
        None,
    )
    .expect("3-queue batch 1 (Copy) submit");

    // Queue 2 (Compute): wait timeline value 1, synthesize procedural lightmap, signal value 2
    exec.execute_batch_on_queue(
        D3d12ExecQueueKind::Compute,
        &[],
        &[],
        &[],
        &[],
        &[cs_pso],
        &[
            barrier_cmd(
                RES_LIGHTMAP_TEX,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
            D3d12ExecCommand::Dispatch {
                pso_id: PSO_LIGHTMAP_CS,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: cs_cfg_srv.spirv_binding,
                        kind: cs_cfg_srv.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: RES_DEV_CFG,
                            offset: 0,
                            size: 16,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: cs_lm_uav.spirv_binding,
                        kind: cs_lm_uav.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageImage {
                            resource_id: RES_LIGHTMAP_TEX,
                            mip_slice: 0,
                            first_array_slice: 0,
                            array_size: 1,
                            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        },
                    },
                ],
                x: IMG_W / 8,
                y: IMG_H / 8,
                z: 1,
            },
        ],
        &[(FENCE_ID, 1)],
        &[(FENCE_ID, 2)],
        false,
        None,
    )
    .expect("3-queue batch 2 (Compute) submit");

    // Queue 3 (Direct): wait timeline value 2, composite albedo * lightmap -> RT -> readback, signal 3
    let out = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[(RES_RB_FINAL, rb_size as usize)],
            &[gfx_pso],
            &[],
            &[
                barrier_cmd(
                    RES_ALBEDO_TEX,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                ),
                barrier_cmd(
                    RES_LIGHTMAP_TEX,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                ),
                barrier_cmd(
                    RES_FINAL_RT,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                ),
                D3d12ExecCommand::ClearRtv {
                    resource_id: RES_FINAL_RT,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [0.0, 0.0, 0.0, 1.0],
                    rects: Vec::new(),
                },
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget::mip(RES_FINAL_RT, 0)],
                    dsv: None,
                },
                D3d12ExecCommand::SetViewports(vec![[
                    0.0,
                    0.0,
                    IMG_W as f32,
                    IMG_H as f32,
                    0.0,
                    1.0,
                ]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
                D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
                D3d12ExecCommand::SetVertexBuffers {
                    start_slot: 0,
                    views: vec![(RES_VB_FS, 0, 12)],
                },
                D3d12ExecCommand::DrawInstanced {
                    pso_id: PSO_COMPOSITE_GFX,
                    bindings: vec![
                        D3d12ExecBoundSlot {
                            spirv_binding: ps_alb_srv.spirv_binding,
                            kind: ps_alb_srv.kind,
                            stages: SHADER_STAGE_FRAGMENT_BIT,
                            payload: D3d12ExecResolvedBinding::TextureSrv {
                                resource_id: RES_ALBEDO_TEX,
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
                            spirv_binding: ps_lm_srv.spirv_binding,
                            kind: ps_lm_srv.kind,
                            stages: SHADER_STAGE_FRAGMENT_BIT,
                            payload: D3d12ExecResolvedBinding::TextureSrv {
                                resource_id: RES_LIGHTMAP_TEX,
                                most_detailed_mip: 0,
                                mip_levels: 1,
                                dxgi_format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                                view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                                shader_4_component_mapping:
                                    D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                                first_array_slice: 0,
                                array_size: 1,
                            },
                        },
                    ],
                    vertex_count: 6,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                barrier_cmd(
                    RES_FINAL_RT,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                ),
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: RES_RB_FINAL,
                    dst_offset: 0,
                    row_pitch: pitch,
                    width: IMG_W,
                    height: IMG_H,
                    src_tex_id: RES_FINAL_RT,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ],
            &[(FENCE_ID, 2)],
            &[(FENCE_ID, 3)],
            true,
            None,
        )
        .expect("3-queue batch 3 (Direct) submit");

    let completed = exec
        .fence_completed_value(FENCE_ID)
        .expect("query timeline value");
    assert_eq!(completed, 3, "expected timeline fence value 3");

    let rb = find_rb(&out.readback_buffers, RES_RB_FINAL);
    let mut max_diff = 0u8;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let exp = cpu_three_queue_reference(x, y, light_cx as f32, light_cy as f32, noise_seed);
            let got = read_rgba8(rb, pitch, x, y);
            let diff = max_rgba_diff(got, exp);
            max_diff = max_diff.max(diff);
            assert!(
                diff <= 1,
                "3-queue framegraph mismatch at ({x},{y}) on `{}`: got={got:?} exp={exp:?} diff={diff}",
                caps.device_name
            );
        }
    }

    eprintln!(
        "[entry878 PASS] three_queue_framegraph on `{}`: fence={completed} pixels=4096/4096 max_diff={max_diff} LSB",
        caps.device_name
    );

    exec.destroy_fence(FENCE_ID);
    cleanup_and_check_leaks(
        &mut exec,
        &[
            RES_UPLOAD_CFG,
            RES_DEV_CFG,
            RES_UPLOAD_ALB,
            RES_ALBEDO_TEX,
            RES_LIGHTMAP_TEX,
            RES_VB_FS,
            RES_FINAL_RT,
            RES_RB_FINAL,
        ],
        "three_queue_framegraph",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
