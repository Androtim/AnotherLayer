//! Entry #933: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **6-Pass Compute Jump-Flooding SDF Ping-Pong
//!    (`entry933_jfa_6pass_sdf_pingpong_dual_adapter`):**
//!    - Compute Seed Pass seeds 3 distinct shapes (circle, box, diamond) into a `64x64`
//!      `R16G16_UINT` ping-pong UAV texture (`0xFFFF` sentinel for unseeded pixels).
//!    - Runs 6 Jump-Flooding Algorithm (JFA) compute passes with step sizes `32, 16, 8, 4, 2, 1`
//!      alternating `A -> B -> A -> B -> A -> B -> A` with explicit UAV barriers between passes.
//!    - Graphics pass samples the converged `R16G16_UINT` nearest-seed field to render a bright
//!      seed interior (`dist < 0.5`), crisp golden outline band (`0.5 <= dist <= 2.5`), and
//!      exponential outward glow (`dist > 2.5`).
//!    - Readback verifies exact zero distance inside all 3 shapes, all `4096/4096` nearest-seed
//!      coordinates, crisp outline band, strictly monotonic outward falloff, and strict zero-leak
//!      teardown.
//!
//! 2. **`D32_FLOAT_S8X24_UINT` Two-Sided Stencil Shadow-Volume
//!    (`entry933_d32s8_two_sided_stencil_shadow_volume_dual_adapter`):**
//!    - Renders a fullscreen scene receiver at `z = 0.5` into 64-bit `D32_FLOAT_S8X24_UINT` depth-
//!      stencil and `R8G8B8A8_UNORM` color target.
//!    - Shadow-volume pass uses `CULL_MODE_NONE` with independent `FrontFace` (`INCR_SAT`) and
//!      `BackFace` (`DECR_SAT`) stencil ops against the scene depth buffer (`depth_write = false`),
//!      covering single-shadow interior (`stencil = 1`), double-shadow umbra (`stencil = 2`),
//!      front-of-receiver cancelled volume (`1 -> 0`), and exterior saturated decrement (`0 -> 0`).
//!    - Final passes shade `stencil != 0` (shadow) and `stencil == 2` (deep umbra); readback
//!      verifies all `4096/4096` pixels cleanly on both adapters, plus strict zero-leak teardown.
//!
//! 3. **Odd-Dimension (`19x23` & `45x31`) `R16G16B16A16_UNORM` 256B-Pitch Roundtrip
//!    (`entry933_odd_dim_r16g16b16a16_unorm_256b_pitch_dual_adapter`):**
//!    - Uploads non-power-of-two `19x23` (152 B/row -> 256 B pitch) and `45x31` (360 B/row ->
//!      512 B pitch) `R16G16B16A16_UNORM` textures with unique per-texel 16-bit RGBA patterns and
//!      poison-filled row padding bytes.
//!    - Renders each through a graphics pass into a matching odd-dimension `R16G16B16A16_UNORM`
//!      render target and reads back via 256-byte-aligned `CopyTextureToBuffer`.
//!    - Readback verifies every single `(x, y)` pixel (`437/437` and `1395/1395`) matches exact
//!      16-bit expected RGBA with zero row skew, plus strict zero-leak teardown.
//!
//! 4. **3-Queue (`COPY` -> `COMPUTE` -> `DIRECT`) Streaming Sprite Atlas Indirect Draw
//!    (`entry933_3queue_streaming_sprite_atlas_indirect_dual_adapter`):**
//!    - `COPY` queue populates 4 distinct colored `32x32` tiles into a `64x64` `R8G8B8A8_UNORM`
//!      atlas via `CopyBufferToTexture` sub-rects (D3D12 `CopyTextureRegion`) and uploads the unit
//!      quad VB/IB, signaling timeline fence value `1`.
//!    - `COMPUTE` queue waits on fence `1`, builds 16 sprite instances in a `4x4` grid plus the
//!      20-byte `DrawIndexedInstanced` indirect arguments buffer, and signals fence value `2`.
//!    - `DIRECT` queue waits on fence `2`, renders all 16 sprites via `ExecuteIndirect` sampling
//!      the streamed atlas, and signals fence value `3`.
//!    - Readback verifies all 16 sprites sample their exact atlas tile cleanly and all `4096/4096`
//!      pixels match exact CPU references, plus strict zero-leak teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecIndirectArg, D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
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
const DXGI_FORMAT_R16G16B16A16_UNORM: u32 = 11;
const DXGI_FORMAT_D32_FLOAT_S8X24_UINT: u32 = 20;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R16G16_UINT: u32 = 36;
const DXGI_FORMAT_R32_UINT: u32 = 42;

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
const D3D12_COMPARISON_FUNC_NOT_EQUAL: u32 = 6;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_STENCIL_OP_INCR_SAT: u32 = 4;
const D3D12_STENCIL_OP_DECR_SAT: u32 = 5;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;
const D3D12_RESOURCE_STATE_INDEX_BUFFER: u32 = 0x0000_0002;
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
    let dir = std::env::temp_dir().join(format!("al_entry933_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry933 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry933] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry933 skip] {label}: executor init failed ({e:?})");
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

fn read_rg16u(bytes: &[u8], pitch: u32, x: u32, y: u32) -> [u16; 2] {
    let off = (y * pitch + x * 4) as usize;
    [
        u16::from_le_bytes([bytes[off], bytes[off + 1]]),
        u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]),
    ]
}

fn read_rgba16u(bytes: &[u8], pitch: u32, x: u32, y: u32) -> [u16; 4] {
    let off = (y * pitch + x * 8) as usize;
    [
        u16::from_le_bytes([bytes[off], bytes[off + 1]]),
        u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]),
        u16::from_le_bytes([bytes[off + 4], bytes[off + 5]]),
        u16::from_le_bytes([bytes[off + 6], bytes[off + 7]]),
    ]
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

fn unorm8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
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
        "[entry933 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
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

fn fullscreen_quad_pos_bytes() -> Vec<u8> {
    let verts: [[f32; 4]; 6] = [
        [-1.0, 1.0, 0.5, 1.0],
        [1.0, 1.0, 0.5, 1.0],
        [1.0, -1.0, 0.5, 1.0],
        [-1.0, 1.0, 0.5, 1.0],
        [1.0, -1.0, 0.5, 1.0],
        [-1.0, -1.0, 0.5, 1.0],
    ];
    let mut flat = Vec::with_capacity(24);
    for v in verts {
        flat.extend_from_slice(&v);
    }
    f32s_to_bytes(&flat)
}

/// Pushes a screen-space quad (`rect = [x0, y0, x1, y1]`) at depth `z`.
/// When `clockwise` is true, vertex order is clockwise in screen space (D3D12 front face
/// with `front_ccw = false`). When false, vertex order is counter-clockwise (back face).
fn push_pixel_quad_winding(
    out: &mut Vec<f32>,
    dims: [u32; 2],
    rect: [u32; 4],
    z: f32,
    clockwise: bool,
) {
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
    let verts = if clockwise {
        [tl, tr, br, tl, br, bl]
    } else {
        [tl, br, tr, tl, bl, br]
    };
    for pos in verts {
        out.extend_from_slice(&pos);
    }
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
// Test 1: 6-Pass Compute Jump-Flooding SDF Ping-Pong
// ============================================================================

const JFA_SEED_CS_HLSL: &str = r#"
RWTexture2D<uint2> gSeedOut : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= 64u || gid.y >= 64u) {
        return;
    }
    int x = int(gid.x);
    int y = int(gid.y);

    // Shape 1: circle centered at (18, 20), radius 6
    int cdx = x - 18;
    int cdy = y - 20;
    bool in_circle = (cdx * cdx + cdy * cdy) <= 36;

    // Shape 2: axis-aligned box [38..50, 12..24]
    bool in_box = (x >= 38 && x <= 50 && y >= 12 && y <= 24);

    // Shape 3: diamond centered at (32, 46), Manhattan radius 7
    int ddx = x >= 32 ? (x - 32) : (32 - x);
    int ddy = y >= 46 ? (y - 46) : (46 - y);
    bool in_diamond = (ddx + ddy) <= 7;

    if (in_circle || in_box || in_diamond) {
        gSeedOut[gid.xy] = uint2(gid.x, gid.y);
    } else {
        gSeedOut[gid.xy] = uint2(65535u, 65535u);
    }
}
"#;

const JFA_STEP_CS_HLSL: &str = r#"
cbuffer JfaStepParams : register(b0) {
    uint gStep;
    uint gWidth;
    uint gHeight;
    uint gPad;
};

RWTexture2D<uint2> gSrc : register(u0);
RWTexture2D<uint2> gDst : register(u1);

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= gWidth || gid.y >= gHeight) {
        return;
    }
    int x = int(gid.x);
    int y = int(gid.y);
    int step = int(gStep);

    uint2 best_seed = uint2(65535u, 65535u);
    uint best_dist2 = 0x7FFFFFFFu;

    for (int oy = -1; oy <= 1; ++oy) {
        int ny = y + oy * step;
        if (ny < 0 || ny >= int(gHeight)) {
            continue;
        }
        for (int ox = -1; ox <= 1; ++ox) {
            int nx = x + ox * step;
            if (nx < 0 || nx >= int(gWidth)) {
                continue;
            }
            uint2 cand = gSrc[uint2(uint(nx), uint(ny))];
            if (cand.x == 65535u) {
                continue;
            }
            int dx = int(cand.x) - x;
            int dy = int(cand.y) - y;
            uint dist2 = uint(dx * dx + dy * dy);
            bool better = (dist2 < best_dist2)
                || (dist2 == best_dist2 && (cand.y < best_seed.y || (cand.y == best_seed.y && cand.x < best_seed.x)));
            if (better) {
                best_dist2 = dist2;
                best_seed = cand;
            }
        }
    }

    gDst[gid.xy] = best_seed;
}
"#;

const JFA_VIS_PS_HLSL: &str = r#"
Texture2D<uint2> gJfa : register(t0);

struct PsIn {
    float4 pos : SV_Position;
};

float4 main(PsIn inp) : SV_Target0 {
    int2 p = int2(inp.pos.xy);
    uint2 seed = gJfa.Load(int3(p, 0));
    float2 d = float2(p) - float2(float(seed.x), float(seed.y));
    float dist = sqrt(dot(d, d));

    if (dist < 0.5) {
        return float4(0.15, 0.90, 0.85, 1.0);
    }
    if (dist <= 2.5) {
        return float4(1.0, 0.65, 0.10, 1.0);
    }
    float glow = exp(-(dist - 2.5) * 0.18);
    return float4(glow, glow * 0.70, glow * 0.35, 1.0);
}
"#;

fn jfa_is_seed(x: u32, y: u32) -> bool {
    let xi = x as i32;
    let yi = y as i32;
    let cdx = xi - 18;
    let cdy = yi - 20;
    let in_circle = (cdx * cdx + cdy * cdy) <= 36;
    let in_box = (38..=50).contains(&xi) && (12..=24).contains(&yi);
    let in_diamond = (xi - 32).abs() + (yi - 46).abs() <= 7;
    in_circle || in_box || in_diamond
}

fn cpu_jfa_6pass(w: u32, h: u32) -> Vec<[u16; 2]> {
    let mut src = vec![[0xFFFFu16, 0xFFFFu16]; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            if jfa_is_seed(x, y) {
                src[(y * w + x) as usize] = [x as u16, y as u16];
            }
        }
    }
    let mut dst = vec![[0xFFFFu16, 0xFFFFu16]; (w * h) as usize];
    for step in [32i32, 16, 8, 4, 2, 1] {
        for y in 0..h {
            for x in 0..w {
                let mut best = [0xFFFFu16, 0xFFFFu16];
                let mut best_d2 = 0x7FFF_FFFFu32;
                for oy in -1..=1 {
                    let ny = y as i32 + oy * step;
                    if ny < 0 || ny >= h as i32 {
                        continue;
                    }
                    for ox in -1..=1 {
                        let nx = x as i32 + ox * step;
                        if nx < 0 || nx >= w as i32 {
                            continue;
                        }
                        let cand = src[(ny as u32 * w + nx as u32) as usize];
                        if cand[0] == 0xFFFF {
                            continue;
                        }
                        let dx = i32::from(cand[0]) - x as i32;
                        let dy = i32::from(cand[1]) - y as i32;
                        let d2 = (dx * dx + dy * dy) as u32;
                        let better = d2 < best_d2
                            || (d2 == best_d2
                                && (cand[1] < best[1]
                                    || (cand[1] == best[1] && cand[0] < best[0])));
                        if better {
                            best_d2 = d2;
                            best = cand;
                        }
                    }
                }
                dst[(y * w + x) as usize] = best;
            }
        }
        std::mem::swap(&mut src, &mut dst);
    }
    src
}

fn cpu_jfa_vis_color(x: u32, y: u32, seed: [u16; 2]) -> [u8; 4] {
    let dx = x as f32 - f32::from(seed[0]);
    let dy = y as f32 - f32::from(seed[1]);
    let dist = (dx * dx + dy * dy).sqrt();
    if dist < 0.5 {
        [unorm8(0.15), unorm8(0.90), unorm8(0.85), 255]
    } else if dist <= 2.5 {
        [unorm8(1.0), unorm8(0.65), unorm8(0.10), 255]
    } else {
        let glow = (-(dist - 2.5) * 0.18).exp();
        [unorm8(glow), unorm8(glow * 0.70), unorm8(glow * 0.35), 255]
    }
}

#[test]
fn entry933_jfa_6pass_sdf_pingpong_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "jfa_6pass_sdf_pingpong";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH_4B: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (PITCH_4B * H) as usize;

    let fs_vb_bytes = fullscreen_quad_pos_bytes();

    const BUF_FS_VB: u64 = 933_1001;
    const TEX_JFA_A: u64 = 933_1002;
    const TEX_JFA_B: u64 = 933_1003;
    const TEX_FINAL: u64 = 933_1004;
    const BUF_RB_JFA: u64 = 933_1005;
    const BUF_RB_FINAL: u64 = 933_1006;

    const PSO_SEED: u64 = 933_1101;
    const PSO_JFA_STEP: u64 = 933_1102;
    const PSO_VIS: u64 = 933_1103;

    let (seed_cs_spv, seed_cs_b) = compile_hlsl_stage(
        "entry933_t1_jfa_seed_cs.hlsl",
        JFA_SEED_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (step_cs_spv, step_cs_b) = compile_hlsl_stage(
        "entry933_t1_jfa_step_cs.hlsl",
        JFA_STEP_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (vis_vs_spv, vis_vs_b) = compile_hlsl_stage(
        "entry933_t1_vis_vs.hlsl",
        POS_ONLY_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (vis_ps_spv, vis_ps_b) = compile_hlsl_stage(
        "entry933_t1_vis_ps.hlsl",
        JFA_VIS_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_seed_out = find_binding(&seed_cs_b, &[10], 0);
    let b_step_cbv = find_binding(&step_cs_b, &[0], 0);
    let b_step_src = find_binding(&step_cs_b, &[10], 0);
    let b_step_dst = find_binding(&step_cs_b, &[10], 1);
    let b_vis_jfa = find_binding(&vis_ps_b, &[1], 0);

    let resources = [
        make_buffer_spec(BUF_FS_VB, fs_vb_bytes.len() as u64, true, false),
        make_tex2d_spec(TEX_JFA_A, W, H, 1, DXGI_FORMAT_R16G16_UINT, false, false),
        make_tex2d_spec(TEX_JFA_B, W, H, 1, DXGI_FORMAT_R16G16_UINT, false, false),
        make_tex2d_spec(TEX_FINAL, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB_JFA, RB_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_FINAL, RB_BYTES as u64, false, true),
    ];

    let pso_seed = D3d12ExecComputePsoSpec {
        id: PSO_SEED,
        cs_spirv: seed_cs_spv,
        bindings: seed_cs_b,
    };
    let pso_step = D3d12ExecComputePsoSpec {
        id: PSO_JFA_STEP,
        cs_spirv: step_cs_spv,
        bindings: step_cs_b,
    };
    let pso_vis = base_gfx_pso(
        PSO_VIS,
        vis_vs_spv,
        Some(vis_ps_spv),
        merge_bindings(&[&vis_vs_b, &vis_ps_b]),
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

    let mut cmds = vec![
        barrier_cmd(
            TEX_JFA_A,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            TEX_JFA_B,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Seed pass -> TEX_JFA_A
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_SEED,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_seed_out.spirv_binding,
                kind: b_seed_out.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: TEX_JFA_A,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    view_dimension: 4,
                },
            }],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        barrier_cmd(
            TEX_JFA_A,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
    ];

    // 6 JFA ping-pong passes: 32, 16, 8, 4, 2, 1
    // Pass 0: A->B, 1: B->A, 2: A->B, 3: B->A, 4: A->B, 5: B->A (final in TEX_JFA_A)
    let mut ping_src = TEX_JFA_A;
    let mut ping_dst = TEX_JFA_B;
    for step in [32u32, 16, 8, 4, 2, 1] {
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_JFA_STEP,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_step_cbv.spirv_binding,
                    kind: b_step_cbv.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants {
                        words: vec![step, W, H, 0],
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_step_src.spirv_binding,
                    kind: b_step_src.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: ping_src,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        view_dimension: 4,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_step_dst.spirv_binding,
                    kind: b_step_dst.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: ping_dst,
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
            ping_dst,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ));
        std::mem::swap(&mut ping_src, &mut ping_dst);
    }
    assert_eq!(ping_src, TEX_JFA_A, "6 passes must end in TEX_JFA_A");

    // Graphics visualization pass
    cmds.extend([
        barrier_cmd(
            TEX_JFA_A,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_FINAL,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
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
            pso_id: PSO_VIS,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_vis_jfa.spirv_binding,
                kind: b_vis_jfa.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_JFA_A, 0, 1),
            }],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_JFA_A,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_FINAL,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_JFA,
            dst_offset: 0,
            row_pitch: PITCH_4B,
            width: W,
            height: H,
            src_tex_id: TEX_JFA_A,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_FINAL,
            dst_offset: 0,
            row_pitch: PITCH_4B,
            width: W,
            height: H,
            src_tex_id: TEX_FINAL,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let res = exec
        .execute_batch(
            &resources,
            &[(BUF_FS_VB, fs_vb_bytes.as_slice())],
            &[(BUF_RB_JFA, RB_BYTES), (BUF_RB_FINAL, RB_BYTES)],
            &[pso_vis],
            &[pso_seed, pso_step],
            &cmds,
            None,
        )
        .expect("entry933_t1 execute_batch");

    let jfa_rb = find_rb(&res.readback_buffers, BUF_RB_JFA);
    let final_rb = find_rb(&res.readback_buffers, BUF_RB_FINAL);

    let cpu_seeds = cpu_jfa_6pass(W, H);
    let mut seed_count = 0usize;
    let mut outline_count = 0usize;
    let mut glow_count = 0usize;
    let mut max_vis_diff = 0u8;

    for y in 0..H {
        for x in 0..W {
            let gpu_seed = read_rg16u(jfa_rb, PITCH_4B, x, y);
            let exp_seed = cpu_seeds[(y * W + x) as usize];
            assert_eq!(
                gpu_seed, exp_seed,
                "JFA nearest-seed mismatch at ({x},{y}) on `{}`: got={gpu_seed:?} exp={exp_seed:?}",
                caps.device_name
            );

            if jfa_is_seed(x, y) {
                assert_eq!(
                    gpu_seed,
                    [x as u16, y as u16],
                    "Seed pixel ({x},{y}) must have zero distance"
                );
                seed_count += 1;
            }

            let gpu_col = read_rgba8(final_rb, PITCH_4B, x, y);
            let exp_col = cpu_jfa_vis_color(x, y, exp_seed);
            let d = max_rgba_diff(gpu_col, exp_col);
            max_vis_diff = max_vis_diff.max(d);
            assert!(
                d <= 2,
                "JFA vis pixel ({x},{y}) mismatch on `{}`: got={gpu_col:?} exp={exp_col:?} diff={d}",
                caps.device_name
            );

            let dx = x as f32 - f32::from(exp_seed[0]);
            let dy = y as f32 - f32::from(exp_seed[1]);
            let dist = (dx * dx + dy * dy).sqrt();
            if (0.5..=2.5).contains(&dist) {
                outline_count += 1;
            } else if dist > 2.5 {
                glow_count += 1;
            }
        }
    }

    // Verify crisp outline band right outside the box (x=51, y=18 -> dist=1.0)
    let box_interior = read_rgba8(final_rb, PITCH_4B, 44, 18);
    let box_outline = read_rgba8(final_rb, PITCH_4B, 51, 18);
    assert!(
        max_rgba_diff(
            box_interior,
            [unorm8(0.15), unorm8(0.90), unorm8(0.85), 255]
        ) <= 1,
        "box interior mismatch: {box_interior:?}"
    );
    assert!(
        max_rgba_diff(box_outline, [255, unorm8(0.65), unorm8(0.10), 255]) <= 1,
        "box outline mismatch: {box_outline:?}"
    );

    // Verify strictly monotonic outward glow falloff along y=18 moving right from box (x=53..63)
    let mut prev_r = 255u8;
    for x in [53u32, 55, 57, 59, 61, 63] {
        let px = read_rgba8(final_rb, PITCH_4B, x, 18);
        assert!(
            px[0] < prev_r,
            "Glow must decrease strictly monotonically outward: x={x} r={} prev={prev_r}",
            px[0]
        );
        prev_r = px[0];
    }

    eprintln!(
        "[entry933 PASS] {label} on `{}`: 4096/4096 JFA seeds exact, seeds={seed_count} outline={outline_count} glow={glow_count} max_vis_diff={max_vis_diff} tail_r={prev_r}",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            BUF_FS_VB,
            TEX_JFA_A,
            TEX_JFA_B,
            TEX_FINAL,
            BUF_RB_JFA,
            BUF_RB_FINAL,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: D32_FLOAT_S8X24_UINT Two-Sided Stencil Shadow-Volume
// ============================================================================

#[test]
fn entry933_d32s8_two_sided_stencil_shadow_volume_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "d32s8_two_sided_stencil_shadow_volume";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH_RGBA8: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (PITCH_RGBA8 * H) as usize;

    let lit_rgba = [192u8, 216, 242, 255];
    let shadow_rgba = [32u8, 36, 60, 255];
    let umbra_rgba = [10u8, 14, 26, 255];
    let lit_col = [
        f32::from(lit_rgba[0]) / 255.0,
        f32::from(lit_rgba[1]) / 255.0,
        f32::from(lit_rgba[2]) / 255.0,
        1.0,
    ];
    let shadow_col = [
        f32::from(shadow_rgba[0]) / 255.0,
        f32::from(shadow_rgba[1]) / 255.0,
        f32::from(shadow_rgba[2]) / 255.0,
        1.0,
    ];
    let umbra_col = [
        f32::from(umbra_rgba[0]) / 255.0,
        f32::from(umbra_rgba[1]) / 255.0,
        f32::from(umbra_rgba[2]) / 255.0,
        1.0,
    ];

    // Fullscreen receiver plane at z = 0.5
    let mut recv_verts = Vec::new();
    push_pixel_quad_winding(&mut recv_verts, [W, H], [0, 0, W, H], 0.5, true);
    let recv_vb_bytes = f32s_to_bytes(&recv_verts);

    // Shadow volume triangles (CULL_MODE_NONE, front_ccw=false):
    // 1. Front face (CW, z=0.2 < 0.5): [12..52, 12..52] -> INCR_SAT (0 -> 1)
    // 2. Back face A (CCW, z=0.3 < 0.5): [34..52, 12..52] -> DECR_SAT (1 -> 0, cancelled in front of receiver)
    // 3. Back face B (CCW, z=0.8 > 0.5): [12..34, 12..52] -> fails depth test -> KEEP (stays 1)
    // 4. Overlap front face (CW, z=0.25 < 0.5): [16..28, 24..40] -> INCR_SAT (1 -> 2, deep umbra)
    // 5. Exterior back face (CCW, z=0.2 < 0.5): [4..10, 4..10] -> DECR_SAT (0 -> 0, clamps at 0)
    let mut vol_verts = Vec::new();
    push_pixel_quad_winding(&mut vol_verts, [W, H], [12, 12, 52, 52], 0.20, true);
    push_pixel_quad_winding(&mut vol_verts, [W, H], [34, 12, 52, 52], 0.30, false);
    push_pixel_quad_winding(&mut vol_verts, [W, H], [12, 12, 34, 52], 0.80, false);
    push_pixel_quad_winding(&mut vol_verts, [W, H], [16, 24, 28, 40], 0.25, true);
    push_pixel_quad_winding(&mut vol_verts, [W, H], [4, 4, 10, 10], 0.20, false);
    let vol_vb_bytes = f32s_to_bytes(&vol_verts);
    let vol_vert_count = (vol_verts.len() / 4) as u32;

    const BUF_RECV_VB: u64 = 933_2001;
    const BUF_VOL_VB: u64 = 933_2002;
    const TEX_COLOR: u64 = 933_2003;
    const TEX_DSV: u64 = 933_2004;
    const BUF_RB: u64 = 933_2005;

    const PSO_RECEIVER: u64 = 933_2101;
    const PSO_VOLUME: u64 = 933_2102;
    const PSO_SHADE_SHADOW: u64 = 933_2103;
    const PSO_SHADE_UMBRA: u64 = 933_2104;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry933_t2_vs.hlsl",
        POS_ONLY_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry933_t2_ps.hlsl",
        SOLID_COLOR_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let b_color_cbv = find_binding(&ps_b, &[0], 0);
    let merged_b = merge_bindings(&[&vs_b, &ps_b]);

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

    // Pass 1 PSO: scene receiver writes depth = 0.5 and lit daylight color
    let mut pso_recv = base_gfx_pso(
        PSO_RECEIVER,
        vs_spv.clone(),
        Some(ps_spv.clone()),
        merged_b.clone(),
        pos_inputs.clone(),
        pos_elems.clone(),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
    );
    pso_recv.depth_enable = true;
    pso_recv.depth_write = true;
    pso_recv.depth_func = D3D12_COMPARISON_FUNC_LESS;

    // Pass 2 PSO: two-sided stencil shadow volume (CULL_MODE_NONE, Front=INCR_SAT, Back=DECR_SAT)
    let mut pso_vol = base_gfx_pso(
        PSO_VOLUME,
        vs_spv.clone(),
        Some(ps_spv.clone()),
        merged_b.clone(),
        pos_inputs.clone(),
        pos_elems.clone(),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
    );
    pso_vol.cull_mode = D3D12_CULL_MODE_NONE;
    pso_vol.front_ccw = false;
    pso_vol.depth_enable = true;
    pso_vol.depth_write = false;
    pso_vol.depth_func = D3D12_COMPARISON_FUNC_LESS;
    pso_vol.write_mask = [0; 8];
    pso_vol.stencil_enable = true;
    pso_vol.stencil_read_mask = 0xFF;
    pso_vol.stencil_write_mask = 0xFF;
    pso_vol.front_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_INCR_SAT,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    };
    pso_vol.back_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_DECR_SAT,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    };

    // Pass 3 PSO: shade pixels with stencil != 0 (ref = 0, func = NOT_EQUAL)
    let mut pso_shadow = base_gfx_pso(
        PSO_SHADE_SHADOW,
        vs_spv.clone(),
        Some(ps_spv.clone()),
        merged_b.clone(),
        pos_inputs.clone(),
        pos_elems.clone(),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
    );
    pso_shadow.stencil_enable = true;
    pso_shadow.stencil_read_mask = 0xFF;
    pso_shadow.stencil_write_mask = 0x00;
    pso_shadow.front_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_NOT_EQUAL,
    };
    pso_shadow.back_stencil = pso_shadow.front_stencil;

    // Pass 4 PSO: shade pixels with stencil == 2 (ref = 2, func = EQUAL)
    let mut pso_umbra = base_gfx_pso(
        PSO_SHADE_UMBRA,
        vs_spv,
        Some(ps_spv),
        merged_b,
        pos_inputs,
        pos_elems,
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
    );
    pso_umbra.stencil_enable = true;
    pso_umbra.stencil_read_mask = 0xFF;
    pso_umbra.stencil_write_mask = 0x00;
    pso_umbra.front_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_EQUAL,
    };
    pso_umbra.back_stencil = pso_umbra.front_stencil;

    let resources = [
        make_buffer_spec(BUF_RECV_VB, recv_vb_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_VOL_VB, vol_vb_bytes.len() as u64, true, false),
        make_tex2d_spec(TEX_COLOR, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(
            TEX_DSV,
            W,
            H,
            1,
            DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
            true,
            false,
        ),
        make_buffer_spec(BUF_RB, RB_BYTES as u64, false, true),
    ];

    let color_words = |c: [f32; 4]| -> Vec<u32> { c.iter().map(|v| v.to_bits()).collect() };

    let cmds = vec![
        barrier_cmd(
            TEX_COLOR,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        barrier_cmd(
            TEX_DSV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_COLOR,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: vec![],
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: TEX_DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 3, // DEPTH | STENCIL
            depth: 1.0,
            stencil: 0,
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_COLOR, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(TEX_DSV, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        // Pass 1: scene receiver
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_RECV_VB, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_RECEIVER,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_color_cbv.spirv_binding,
                kind: b_color_cbv.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::InlineConstants {
                    words: color_words(lit_col),
                },
            }],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 2: two-sided stencil shadow volume
        D3d12ExecCommand::SetStencilRef(0),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_VOL_VB, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_VOLUME,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_color_cbv.spirv_binding,
                kind: b_color_cbv.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::InlineConstants {
                    words: color_words([1.0, 0.0, 1.0, 1.0]),
                },
            }],
            vertex_count: vol_vert_count,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 3: shade shadow interior (stencil != 0)
        D3d12ExecCommand::SetStencilRef(0),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_RECV_VB, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SHADE_SHADOW,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_color_cbv.spirv_binding,
                kind: b_color_cbv.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::InlineConstants {
                    words: color_words(shadow_col),
                },
            }],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 4: shade double-shadow umbra (stencil == 2)
        D3d12ExecCommand::SetStencilRef(2),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SHADE_UMBRA,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_color_cbv.spirv_binding,
                kind: b_color_cbv.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::InlineConstants {
                    words: color_words(umbra_col),
                },
            }],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_COLOR,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB,
            dst_offset: 0,
            row_pitch: PITCH_RGBA8,
            width: W,
            height: H,
            src_tex_id: TEX_COLOR,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[
                (BUF_RECV_VB, recv_vb_bytes.as_slice()),
                (BUF_VOL_VB, vol_vb_bytes.as_slice()),
            ],
            &[(BUF_RB, RB_BYTES)],
            &[pso_recv, pso_vol, pso_shadow, pso_umbra],
            &[],
            &cmds,
            None,
        )
        .expect("entry933_t2 execute_batch");

    let rb = find_rb(&res.readback_buffers, BUF_RB);
    let mut shadow_px = 0usize;
    let mut umbra_px = 0usize;
    let mut lit_px = 0usize;

    for y in 0..H {
        for x in 0..W {
            let in_shadow_box = (12..34).contains(&x) && (12..52).contains(&y);
            let in_umbra_box = (16..28).contains(&x) && (24..40).contains(&y);
            let exp = if in_umbra_box {
                umbra_px += 1;
                umbra_rgba
            } else if in_shadow_box {
                shadow_px += 1;
                shadow_rgba
            } else {
                lit_px += 1;
                lit_rgba
            };
            let got = read_rgba8(rb, PITCH_RGBA8, x, y);
            assert_eq!(
                got, exp,
                "Shadow-volume stencil mismatch at ({x},{y}) on `{}`: got={got:?} exp={exp:?}",
                caps.device_name
            );
        }
    }

    // Spot-check key regions explicitly:
    assert_eq!(read_rgba8(rb, PITCH_RGBA8, 22, 32), umbra_rgba); // stencil == 2
    assert_eq!(read_rgba8(rb, PITCH_RGBA8, 14, 14), shadow_rgba); // stencil == 1
    assert_eq!(read_rgba8(rb, PITCH_RGBA8, 42, 32), lit_rgba); // front+back cancelled -> 0
    assert_eq!(read_rgba8(rb, PITCH_RGBA8, 7, 7), lit_rgba); // exterior DECR_SAT clamped -> 0

    eprintln!(
        "[entry933 PASS] {label} on `{}`: 4096/4096 px exact (shadow={shadow_px} umbra={umbra_px} lit={lit_px})",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[BUF_RECV_VB, BUF_VOL_VB, TEX_COLOR, TEX_DSV, BUF_RB],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Odd-Dimension (19x23 & 45x31) R16G16B16A16_UNORM 256B-Pitch Roundtrip
// ============================================================================

const COPY_TEX_16UNORM_PS_HLSL: &str = r#"
Texture2D<float4> gSrc : register(t0);

struct PsIn {
    float4 pos : SV_Position;
};

float4 main(PsIn inp) : SV_Target0 {
    int2 p = int2(inp.pos.xy);
    return gSrc.Load(int3(p, 0));
}
"#;

fn expected_odd_rgba16(case_tag: u32, x: u32, y: u32) -> [u16; 4] {
    let r = ((x.wrapping_mul(1373) ^ y.wrapping_mul(293) ^ case_tag.wrapping_mul(4099)) & 0xFFFF)
        as u16;
    let g = ((y
        .wrapping_mul(1979)
        .wrapping_add(x.wrapping_mul(313))
        .wrapping_add(17))
        & 0xFFFF) as u16;
    let b = (((x.wrapping_mul(701)) ^ (y.wrapping_mul(1103)) ^ 0x5A3Cu32) & 0xFFFF) as u16;
    let a = ((x
        .wrapping_mul(997)
        .wrapping_add(y.wrapping_mul(521))
        .wrapping_add(0x8001))
        & 0xFFFF) as u16;
    [r, g, b, a]
}

#[test]
fn entry933_odd_dim_r16g16b16a16_unorm_256b_pitch_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "odd_dim_r16g16b16a16_unorm_256b_pitch";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    let fs_vb_bytes = fullscreen_quad_pos_bytes();

    const BUF_FS_VB: u64 = 933_3001;
    const PSO_COPY16: u64 = 933_3101;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry933_t3_vs.hlsl",
        POS_ONLY_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry933_t3_ps.hlsl",
        COPY_TEX_16UNORM_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let b_src_tex = find_binding(&ps_b, &[1], 0);

    let pso_copy = base_gfx_pso(
        PSO_COPY16,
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
        &[DXGI_FORMAT_R16G16B16A16_UNORM],
        0,
    );

    let cases: [(u32, u32, u32, u64); 2] = [(1, 19, 23, 933_3200), (2, 45, 31, 933_3300)];

    let mut all_res_ids = vec![BUF_FS_VB];
    let mut resources = vec![make_buffer_spec(
        BUF_FS_VB,
        fs_vb_bytes.len() as u64,
        true,
        false,
    )];
    let mut upload_blobs: Vec<(u64, Vec<u8>)> = vec![(BUF_FS_VB, fs_vb_bytes)];
    let mut cmds = Vec::new();

    for &(case_tag, w, h, base_id) in &cases {
        let row_bytes = w * 8;
        let pitch = aligned_pitch(row_bytes);
        assert_ne!(
            row_bytes, pitch,
            "odd dimension {w}x{h} must have non-zero 256B pitch padding"
        );
        let buf_bytes = (pitch * h) as usize;

        // Fill upload buffer with poison bytes in padding so any row-pitch bug is caught immediately.
        let mut upload_data = vec![0xA5u8; buf_bytes];
        for y in 0..h {
            for x in 0..w {
                let px = expected_odd_rgba16(case_tag, x, y);
                let off = (y * pitch + x * 8) as usize;
                upload_data[off..off + 2].copy_from_slice(&px[0].to_le_bytes());
                upload_data[off + 2..off + 4].copy_from_slice(&px[1].to_le_bytes());
                upload_data[off + 4..off + 6].copy_from_slice(&px[2].to_le_bytes());
                upload_data[off + 6..off + 8].copy_from_slice(&px[3].to_le_bytes());
            }
        }

        let buf_up = base_id + 1;
        let tex_src = base_id + 2;
        let tex_rt = base_id + 3;
        let buf_rb = base_id + 4;

        all_res_ids.extend_from_slice(&[buf_up, tex_src, tex_rt, buf_rb]);
        resources.extend([
            make_buffer_spec(buf_up, buf_bytes as u64, true, false),
            make_tex2d_spec(
                tex_src,
                w,
                h,
                1,
                DXGI_FORMAT_R16G16B16A16_UNORM,
                false,
                false,
            ),
            make_tex2d_spec(tex_rt, w, h, 1, DXGI_FORMAT_R16G16B16A16_UNORM, false, true),
            make_buffer_spec(buf_rb, buf_bytes as u64, false, true),
        ]);
        upload_blobs.push((buf_up, upload_data));

        cmds.extend([
            barrier_cmd(
                tex_src,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
            D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: tex_src,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: buf_up,
                src_offset: 0,
                row_pitch: pitch,
                width: w,
                height: h,
                depth: 1,
            },
            barrier_cmd(
                tex_src,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            ),
            barrier_cmd(
                tex_rt,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            ),
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(tex_rt, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(BUF_FS_VB, 0, 16)],
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_COPY16,
                bindings: vec![D3d12ExecBoundSlot {
                    spirv_binding: b_src_tex.spirv_binding,
                    kind: b_src_tex.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(tex_src, 0, 1),
                }],
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            barrier_cmd(
                tex_rt,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: buf_rb,
                dst_offset: 0,
                row_pitch: pitch,
                width: w,
                height: h,
                src_tex_id: tex_rt,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
    }

    let upload_refs: Vec<(u64, &[u8])> = upload_blobs
        .iter()
        .map(|(id, data)| (*id, data.as_slice()))
        .collect();

    let res = exec
        .execute_batch(
            &resources,
            &upload_refs,
            &[
                (933_3204, (aligned_pitch(19 * 8) * 23) as usize),
                (933_3304, (aligned_pitch(45 * 8) * 31) as usize),
            ],
            &[pso_copy],
            &[],
            &cmds,
            None,
        )
        .expect("entry933_t3 execute_batch");

    let mut max_lsb_diff = 0u16;
    for &(case_tag, w, h, base_id) in &cases {
        let pitch = aligned_pitch(w * 8);
        let rb = find_rb(&res.readback_buffers, base_id + 4);
        for y in 0..h {
            for x in 0..w {
                let got = read_rgba16u(rb, pitch, x, y);
                let exp = expected_odd_rgba16(case_tag, x, y);
                let d = got[0]
                    .abs_diff(exp[0])
                    .max(got[1].abs_diff(exp[1]))
                    .max(got[2].abs_diff(exp[2]))
                    .max(got[3].abs_diff(exp[3]));
                max_lsb_diff = max_lsb_diff.max(d);
                assert!(
                    d <= 1,
                    "R16G16B16A16_UNORM {w}x{h} mismatch at ({x},{y}) on `{}`: got={got:?} exp={exp:?} diff={d}",
                    caps.device_name
                );
            }
        }
    }

    eprintln!(
        "[entry933 PASS] {label} on `{}`: 19x23 (437/437 px, pitch=256) + 45x31 (1395/1395 px, pitch=512) exact, max_lsb_diff={max_lsb_diff}",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &all_res_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: 3-Queue (COPY -> COMPUTE -> DIRECT) Streaming Sprite Atlas Indirect Draw
// ============================================================================

const SPRITE_BUILD_CS_HLSL: &str = r#"
struct SpriteInstance {
    float4 rect_px;  // x0, y0, x1, y1 in pixel coordinates [0..64]
    float4 uv_rect;  // u0, v0, u1, v1 in normalized atlas UV [0..1]
};

RWStructuredBuffer<SpriteInstance> gSprites      : register(u0);
RWStructuredBuffer<uint>           gIndirectArgs : register(u1);

[numthreads(16, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint i = gid.x;
    if (i >= 16u) {
        return;
    }
    uint cx = i & 3u;
    uint cy = i >> 2u;

    float x0 = float(cx * 16u + 2u);
    float y0 = float(cy * 16u + 2u);
    float x1 = x0 + 12.0;
    float y1 = y0 + 12.0;

    // Non-trivial tile assignment across all 4 tiles
    uint tile_id = (i * 3u + cy) & 3u;
    float u0 = (tile_id & 1u) != 0u ? 0.5 : 0.0;
    float v0 = (tile_id & 2u) != 0u ? 0.5 : 0.0;

    SpriteInstance inst;
    inst.rect_px = float4(x0, y0, x1, y1);
    inst.uv_rect = float4(u0 + 0.0625, v0 + 0.0625, u0 + 0.4375, v0 + 0.4375);
    gSprites[i] = inst;

    if (i == 0u) {
        // D3D12_DRAW_INDEXED_ARGUMENTS: index_count, instance_count, first_index, vertex_offset, first_instance
        gIndirectArgs[0] = 6u;
        gIndirectArgs[1] = 16u;
        gIndirectArgs[2] = 0u;
        gIndirectArgs[3] = 0u;
        gIndirectArgs[4] = 0u;
    }
}
"#;

const SPRITE_ATLAS_VS_HLSL: &str = r#"
struct SpriteInstance {
    float4 rect_px;
    float4 uv_rect;
};

StructuredBuffer<SpriteInstance> gSprites : register(t0);

struct VsIn {
    float4 unit_pos : POSITION; // xy in [0, 1]
};

struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

VsOut main(VsIn inp, uint inst_id : SV_InstanceID) {
    SpriteInstance s = gSprites[inst_id];
    float px = lerp(s.rect_px.x, s.rect_px.z, inp.unit_pos.x);
    float py = lerp(s.rect_px.y, s.rect_px.w, inp.unit_pos.y);

    float ndc_x = (px / 64.0) * 2.0 - 1.0;
    float ndc_y = 1.0 - (py / 64.0) * 2.0;

    VsOut o;
    o.pos = float4(ndc_x, ndc_y, 0.5, 1.0);
    o.uv = float2(
        lerp(s.uv_rect.x, s.uv_rect.z, inp.unit_pos.x),
        lerp(s.uv_rect.y, s.uv_rect.w, inp.unit_pos.y)
    );
    return o;
}
"#;

const SPRITE_ATLAS_PS_HLSL: &str = r#"
Texture2D<float4> gAtlas : register(t0);
SamplerState      gSamp  : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 main(PsIn inp) : SV_Target0 {
    return gAtlas.SampleLevel(gSamp, inp.uv, 0.0);
}
"#;

#[test]
fn entry933_3queue_streaming_sprite_atlas_indirect_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "3queue_streaming_sprite_atlas_indirect";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const ATLAS_W: u32 = 64;
    const ATLAS_H: u32 = 64;
    const TILE_W: u32 = 32;
    const TILE_H: u32 = 32;
    const TILE_PITCH: u32 = aligned_pitch(TILE_W * 4);
    const TILE_BYTES: usize = (TILE_PITCH * TILE_H) as usize;

    const FINAL_W: u32 = 64;
    const FINAL_H: u32 = 64;
    const FINAL_PITCH: u32 = aligned_pitch(FINAL_W * 4);
    const FINAL_RB_BYTES: usize = (FINAL_PITCH * FINAL_H) as usize;

    let tile_colors: [[u8; 4]; 4] = [
        [230, 40, 50, 255],  // Tile 0 (0,0): Crimson
        [35, 210, 75, 255],  // Tile 1 (32,0): Emerald
        [40, 95, 235, 255],  // Tile 2 (0,32): Cobalt
        [245, 195, 30, 255], // Tile 3 (32,32): Amber
    ];
    let bg_f32 = [16.0 / 255.0, 20.0 / 255.0, 32.0 / 255.0, 1.0];
    let bg_rgba = [16u8, 20, 32, 255];

    // Pack all 4 tiles sequentially into one staging buffer for 4 CopyTextureRegion sub-rect uploads
    let mut tile_staging = vec![0u8; TILE_BYTES * 4];
    for (tile_idx, &col) in tile_colors.iter().enumerate() {
        let base = tile_idx * TILE_BYTES;
        for y in 0..TILE_H {
            for x in 0..TILE_W {
                let off = base + (y * TILE_PITCH + x * 4) as usize;
                tile_staging[off..off + 4].copy_from_slice(&col);
            }
        }
    }

    // Unit quad: 4 vertices (xy in [0,1]) + 6 u32 indices
    let quad_vb_bytes = f32s_to_bytes(&[
        0.0, 0.0, 0.0, 1.0, // 0: TL
        1.0, 0.0, 0.0, 1.0, // 1: TR
        1.0, 1.0, 0.0, 1.0, // 2: BR
        0.0, 1.0, 0.0, 1.0, // 3: BL
    ]);
    let quad_ib_bytes = u32s_to_bytes(&[0, 1, 2, 0, 2, 3]);

    const FENCE_ID: u64 = 933_4000;
    const BUF_TILE_UPLOAD: u64 = 933_4001;
    const BUF_VB_UPLOAD: u64 = 933_4002;
    const BUF_IB_UPLOAD: u64 = 933_4003;
    const BUF_VB_GPU: u64 = 933_4004;
    const BUF_IB_GPU: u64 = 933_4005;
    const TEX_ATLAS: u64 = 933_4006;
    const BUF_SPRITES: u64 = 933_4007;
    const BUF_INDIRECT_ARGS: u64 = 933_4008;
    const TEX_FINAL: u64 = 933_4009;
    const BUF_RB_FINAL: u64 = 933_4010;

    const PSO_BUILD_CS: u64 = 933_4101;
    const PSO_SPRITE_GFX: u64 = 933_4102;

    let (cs_spv, cs_b) = compile_hlsl_stage(
        "entry933_t4_sprite_build_cs.hlsl",
        SPRITE_BUILD_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry933_t4_sprite_vs.hlsl",
        SPRITE_ATLAS_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry933_t4_sprite_ps.hlsl",
        SPRITE_ATLAS_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_cs_sprites = find_binding(&cs_b, &[4], 0);
    let b_cs_args = find_binding(&cs_b, &[4], 1);
    let b_vs_sprites = find_binding(&vs_b, &[2], 0);
    let b_ps_atlas = find_binding(&ps_b, &[1], 0);
    let b_ps_samp = find_binding(&ps_b, &[3], 0);

    let sprite_buf_bytes = (16 * 32) as u64; // 16 * sizeof(SpriteInstance) = 512 bytes
    let indirect_args_bytes = 256u64;

    let resources = [
        make_buffer_spec(BUF_TILE_UPLOAD, tile_staging.len() as u64, true, false),
        make_buffer_spec(BUF_VB_UPLOAD, quad_vb_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_IB_UPLOAD, quad_ib_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_VB_GPU, quad_vb_bytes.len() as u64, false, false),
        make_buffer_spec(BUF_IB_GPU, quad_ib_bytes.len() as u64, false, false),
        make_tex2d_spec(
            TEX_ATLAS,
            ATLAS_W,
            ATLAS_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_buffer_spec(BUF_SPRITES, sprite_buf_bytes, false, false),
        make_buffer_spec(BUF_INDIRECT_ARGS, indirect_args_bytes, false, false),
        make_tex2d_spec(
            TEX_FINAL,
            FINAL_W,
            FINAL_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(BUF_RB_FINAL, FINAL_RB_BYTES as u64, false, true),
    ];

    let pso_cs = D3d12ExecComputePsoSpec {
        id: PSO_BUILD_CS,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };
    let pso_gfx = base_gfx_pso(
        PSO_SPRITE_GFX,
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

    // Queue 1: COPY queue populates 4 atlas tiles via CopyBufferToTexture sub-rects + VB/IB
    let tile_origins: [(u32, u32); 4] = [(0, 0), (32, 0), (0, 32), (32, 32)];
    let mut copy_cmds = vec![
        barrier_cmd(
            TEX_ATLAS,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_VB_GPU,
            dst_offset: 0,
            src_id: BUF_VB_UPLOAD,
            src_offset: 0,
            num_bytes: quad_vb_bytes.len() as u64,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_IB_GPU,
            dst_offset: 0,
            src_id: BUF_IB_UPLOAD,
            src_offset: 0,
            num_bytes: quad_ib_bytes.len() as u64,
        },
    ];
    for (tile_idx, &(dx, dy)) in tile_origins.iter().enumerate() {
        copy_cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_ATLAS,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: dx,
            dst_y: dy,
            dst_z: 0,
            src_buf_id: BUF_TILE_UPLOAD,
            src_offset: (tile_idx * TILE_BYTES) as u64,
            row_pitch: TILE_PITCH,
            width: TILE_W,
            height: TILE_H,
            depth: 1,
        });
    }
    copy_cmds.push(barrier_cmd(
        TEX_ATLAS,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_COMMON,
    ));

    exec.create_fence(FENCE_ID, 0)
        .expect("entry933_t4 create_fence");

    exec.execute_batch_on_queue(
        D3d12ExecQueueKind::Copy,
        &resources,
        &[
            (BUF_TILE_UPLOAD, tile_staging.as_slice()),
            (BUF_VB_UPLOAD, quad_vb_bytes.as_slice()),
            (BUF_IB_UPLOAD, quad_ib_bytes.as_slice()),
        ],
        &[],
        &[],
        &[],
        &copy_cmds,
        &[],
        &[(FENCE_ID, 1)],
        false,
        None,
    )
    .expect("entry933_t4 COPY queue submit");

    // Queue 2: COMPUTE queue waits on fence 1, builds 16 sprite instances + indirect draw args, signals fence 2
    let compute_cmds = vec![
        barrier_cmd(
            BUF_SPRITES,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            BUF_INDIRECT_ARGS,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_BUILD_CS,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_sprites.spirv_binding,
                    kind: b_cs_sprites.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_SPRITES,
                        offset: 0,
                        size: sprite_buf_bytes,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_args.spirv_binding,
                    kind: b_cs_args.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_INDIRECT_ARGS,
                        offset: 0,
                        size: 20,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            BUF_SPRITES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        ),
        barrier_cmd(
            BUF_INDIRECT_ARGS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        ),
    ];

    exec.execute_batch_on_queue(
        D3d12ExecQueueKind::Compute,
        &[],
        &[],
        &[],
        &[],
        &[pso_cs],
        &compute_cmds,
        &[(FENCE_ID, 1)],
        &[(FENCE_ID, 2)],
        false,
        None,
    )
    .expect("entry933_t4 COMPUTE queue submit");

    // Queue 3: DIRECT queue waits on fence 2, renders all 16 sprites via ExecuteIndirect, signals fence 3
    let direct_cmds = vec![
        barrier_cmd(
            TEX_ATLAS,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            BUF_SPRITES,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            BUF_INDIRECT_ARGS,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        barrier_cmd(
            BUF_VB_GPU,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        ),
        barrier_cmd(
            BUF_IB_GPU,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_INDEX_BUFFER,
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
            color: bg_f32,
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_FINAL, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, FINAL_W as f32, FINAL_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, FINAL_W as i32, FINAL_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_VB_GPU, 0, 16)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((BUF_IB_GPU, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::ExecuteIndirect {
            pso_id: PSO_SPRITE_GFX,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_vs_sprites.spirv_binding,
                    kind: b_vs_sprites.kind,
                    stages: SHADER_STAGE_VERTEX_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_SPRITES,
                        offset: 0,
                        size: sprite_buf_bytes,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_ps_atlas.spirv_binding,
                    kind: b_ps_atlas.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_ATLAS, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_ps_samp.spirv_binding,
                    kind: b_ps_samp.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::Sampler {
                        filter: 0,    // MIN_MAG_MIP_POINT
                        address_u: 3, // CLAMP
                        address_v: 3,
                        address_w: 3,
                        mip_lod_bias: 0.0,
                        max_anisotropy: 1,
                        comparison_func: 1,
                        border_color: 0,
                        custom_border_rgba: None,
                        min_lod: 0.0,
                        max_lod: 0.0,
                    },
                },
            ],
            args: vec![D3d12ExecIndirectArg::DrawIndexedInstanced],
            arg_buf_id: BUF_INDIRECT_ARGS,
            arg_offset: 0,
            count_buf_id: None,
            count_offset: 0,
            max_count: 1,
            stride: 20,
        },
        barrier_cmd(
            TEX_FINAL,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_FINAL,
            dst_offset: 0,
            row_pitch: FINAL_PITCH,
            width: FINAL_W,
            height: FINAL_H,
            src_tex_id: TEX_FINAL,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let direct_res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[(BUF_RB_FINAL, FINAL_RB_BYTES)],
            &[pso_gfx],
            &[],
            &direct_cmds,
            &[(FENCE_ID, 2)],
            &[(FENCE_ID, 3)],
            true,
            None,
        )
        .expect("entry933_t4 DIRECT queue submit");

    let rb = find_rb(&direct_res.readback_buffers, BUF_RB_FINAL);

    let mut sprite_px = 0usize;
    let mut bg_px = 0usize;
    for y in 0..FINAL_H {
        for x in 0..FINAL_W {
            let cx = x / 16;
            let cy = y / 16;
            let lx = x % 16;
            let ly = y % 16;
            let in_sprite = (2..14).contains(&lx) && (2..14).contains(&ly);
            let exp = if in_sprite {
                sprite_px += 1;
                let i = cy * 4 + cx;
                let tile_id = ((i * 3 + cy) & 3) as usize;
                tile_colors[tile_id]
            } else {
                bg_px += 1;
                bg_rgba
            };
            let got = read_rgba8(rb, FINAL_PITCH, x, y);
            assert_eq!(
                got, exp,
                "3-queue sprite atlas pixel mismatch at ({x},{y}) cell=({cx},{cy}) on `{}`: got={got:?} exp={exp:?}",
                caps.device_name
            );
        }
    }

    assert_eq!(sprite_px, 16 * 12 * 12);
    assert_eq!(bg_px, 64 * 64 - 16 * 12 * 12);

    eprintln!(
        "[entry933 PASS] {label} on `{}`: COPY->COMPUTE->DIRECT 16/16 sprites exact (sprite_px={sprite_px} bg_px={bg_px})",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            BUF_TILE_UPLOAD,
            BUF_VB_UPLOAD,
            BUF_IB_UPLOAD,
            BUF_VB_GPU,
            BUF_IB_GPU,
            TEX_ATLAS,
            BUF_SPRITES,
            BUF_INDIRECT_ARGS,
            TEX_FINAL,
            BUF_RB_FINAL,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
