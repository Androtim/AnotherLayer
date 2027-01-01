//! Entry #936: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **Variance Shadow Maps (VSM `R32G32_FLOAT` Moments + Gaussian Blur + Chebyshev Soft Shadow)
//!    (`entry936_vsm_r32g32_float_moments_blur_chebyshev_dual_adapter`):**
//!    - Pass 1 renders an occluder quad at `z = 0.25` into a `64x64` `R32G32_FLOAT` moments target
//!      (`depth`, `depth^2`) with `D32_FLOAT` depth testing (far background cleared to `(1.0, 1.0)`).
//!    - Pass 2 executes a separable 5x5 compute Gaussian blur (`[1, 4, 6, 4, 1] / 16`) on the
//!      `R32G32_FLOAT` moments texture (`raw -> tmp -> blur`) with explicit UAV barriers.
//!    - Pass 3 shades a receiver plane at `z = 0.85` via Chebyshev's upper-bound soft-shadow
//!      inequality into `R8G8B8A8_UNORM`.
//!    - Readback verifies the blurred `R32G32_FLOAT` moments, dark umbra interior, bright lit
//!      exterior, strictly monotonic penumbra transition across the occluder edge, all `4096/4096`
//!      shaded pixels against CPU reference, and strict zero-leak teardown.
//!
//! 2. **`R32_UINT` Integer Object-ID Picking + Compute Click Readback
//!    (`entry936_r32_uint_object_id_picking_compute_readback_dual_adapter`):**
//!    - Clears a `64x64` `R32_UINT` render target to `0` and renders 4 distinct objects writing
//!      exact 32-bit unsigned integer IDs (`0x0001000A`, `0x0002000B`, `0x0003000C`, `0x0004000D`).
//!    - Compute picking shader samples 5 click coordinates (each object center + background) via
//!      `Texture2D<uint>.Load()` into a structured UAV output buffer copied to readback memory.
//!    - Readback verifies bit-exact integer IDs for all 4 objects and `0` for background, plus all
//!      `4096/4096` pixels of the `R32_UINT` target, and strict zero-leak teardown.
//!
//! 3. **2-Pass Stencil Selection Outline (`REPLACE(1)` -> `NOT_EQUAL(1)`)
//!    (`entry936_2pass_stencil_selection_outline_dual_adapter`):**
//!    - Pass 1 draws an inner green square `[20..44, 20..44]` writing stencil value `1`
//!      (`STENCIL_OP_REPLACE`, `COMPARISON_FUNC_ALWAYS`) into `D32_FLOAT_S8X24_UINT`.
//!    - Pass 2 draws a slightly larger bright yellow shell `[16..48, 16..48]` with
//!      `STENCIL_FUNC_NOT_EQUAL` against ref `1` and depth testing disabled (`depth_enable = false`).
//!    - Readback verifies all `4096/4096` pixels exact: solid green center (`576` px), crisp yellow
//!      exterior border ring (`448` px), and clean dark background (`3072` px), plus strict
//!      zero-leak teardown.
//!
//! 4. **GPU-Counted `ExecuteIndirect` with `pCountBuffer` (`count = 3` out of `max = 4`)
//!    (`entry936_gpu_counted_execute_indirect_countbuf_dual_adapter`):**
//!    - Compute pass writes 4 valid 20-byte `DrawIndexedInstanced` indirect draw commands (tiles
//!      0..3) into the indirect args buffer AND writes `3` into a separate GPU count buffer.
//!    - Explicit `UAV -> INDIRECT_ARGUMENT` barriers transition both buffers before
//!      `ExecuteIndirect(..., max_count = 4, count_buf_id = Some(BUF_COUNT))`.
//!    - Readback verifies tiles 0, 1, 2 rendered their exact colors (`576` px each), tile 3
//!      remained untouched dark background (`0` magenta pixels), count buffer readback equals `3`,
//!      and strict zero-leak teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecIndirectArg, D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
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
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_D32_FLOAT_S8X24_UINT: u32 = 20;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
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
const D3D12_COMPARISON_FUNC_NOT_EQUAL: u32 = 6;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_STENCIL_OP_REPLACE: u32 = 3;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT: u32 = 0x0000_0200;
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
    let dir = std::env::temp_dir().join(format!("al_entry936_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry936 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry936] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry936 skip] {label}: executor init failed ({e:?})");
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

fn read_rg32f(bytes: &[u8], pitch: u32, x: u32, y: u32) -> [f32; 2] {
    let off = (y * pitch + x * 8) as usize;
    [
        f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]),
        f32::from_le_bytes([
            bytes[off + 4],
            bytes[off + 5],
            bytes[off + 6],
            bytes[off + 7],
        ]),
    ]
}

fn read_r32u(bytes: &[u8], pitch: u32, x: u32, y: u32) -> u32 {
    let off = (y * pitch + x * 4) as usize;
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_u32_at(bytes: &[u8], index: usize) -> u32 {
    let off = index * 4;
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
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
        "[entry936 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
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

fn fullscreen_quad_pos_bytes() -> Vec<u8> {
    let mut verts = Vec::with_capacity(24);
    push_pixel_quad(&mut verts, [64, 64], [0, 0, 64, 64], 0.5);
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
// Test 1: Variance Shadow Maps (VSM R32G32_FLOAT + Separable 5x5 Blur + Chebyshev)
// ============================================================================

const VSM_MOMENTS_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
};

float2 main(PsIn inp) : SV_Target0 {
    float d = inp.pos.z;
    return float2(d, d * d);
}
"#;

const VSM_BLUR_H_CS_HLSL: &str = r#"
Texture2D<float2>   gSrc : register(t0);
RWTexture2D<float2> gDst : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= 64u || gid.y >= 64u) {
        return;
    }
    int x = int(gid.x);
    int y = int(gid.y);
    float2 acc = float2(0.0, 0.0);
    acc += gSrc.Load(int3(clamp(x - 2, 0, 63), y, 0)) * 0.0625;
    acc += gSrc.Load(int3(clamp(x - 1, 0, 63), y, 0)) * 0.25;
    acc += gSrc.Load(int3(x, y, 0)) * 0.375;
    acc += gSrc.Load(int3(clamp(x + 1, 0, 63), y, 0)) * 0.25;
    acc += gSrc.Load(int3(clamp(x + 2, 0, 63), y, 0)) * 0.0625;
    gDst[gid.xy] = acc;
}
"#;

const VSM_BLUR_V_CS_HLSL: &str = r#"
RWTexture2D<float2> gSrc : register(u0);
RWTexture2D<float2> gDst : register(u1);

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= 64u || gid.y >= 64u) {
        return;
    }
    int x = int(gid.x);
    int y = int(gid.y);
    float2 acc = float2(0.0, 0.0);
    acc += gSrc[uint2(uint(x), uint(clamp(y - 2, 0, 63)))] * 0.0625;
    acc += gSrc[uint2(uint(x), uint(clamp(y - 1, 0, 63)))] * 0.25;
    acc += gSrc[uint2(uint(x), uint(y))] * 0.375;
    acc += gSrc[uint2(uint(x), uint(clamp(y + 1, 0, 63)))] * 0.25;
    acc += gSrc[uint2(uint(x), uint(clamp(y + 2, 0, 63)))] * 0.0625;
    gDst[gid.xy] = acc;
}
"#;

const VSM_SHADE_PS_HLSL: &str = r#"
Texture2D<float2> gVsmBlur : register(t0);

struct PsIn {
    float4 pos : SV_Position;
};

float4 main(PsIn inp) : SV_Target0 {
    int2 p = int2(inp.pos.xy);
    float2 m = gVsmBlur.Load(int3(p, 0));
    float recv_d = 0.85;
    float p_max = 1.0;
    if (recv_d > m.x) {
        float variance = max(m.y - m.x * m.x, 0.00002);
        float diff = recv_d - m.x;
        p_max = variance / (variance + diff * diff);
    }
    float shade = 0.12 + 0.88 * p_max;
    return float4(shade, shade * 0.95, shade * 0.88, 1.0);
}
"#;

fn cpu_vsm_blur_5x5(w: u32, h: u32) -> Vec<[f32; 2]> {
    let mut raw = vec![[1.0f32, 1.0f32]; (w * h) as usize];
    for y in 20..44 {
        for x in 20..44 {
            raw[(y * w + x) as usize] = [0.25, 0.0625];
        }
    }
    let weights = [0.0625f32, 0.25, 0.375, 0.25, 0.0625];
    let mut tmp = vec![[0.0f32, 0.0f32]; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0f32, 0.0f32];
            for (k, &wt) in weights.iter().enumerate() {
                let sx = (x as i32 + k as i32 - 2).clamp(0, w as i32 - 1) as u32;
                let s = raw[(y * w + sx) as usize];
                acc[0] += s[0] * wt;
                acc[1] += s[1] * wt;
            }
            tmp[(y * w + x) as usize] = acc;
        }
    }
    let mut out = vec![[0.0f32, 0.0f32]; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0f32, 0.0f32];
            for (k, &wt) in weights.iter().enumerate() {
                let sy = (y as i32 + k as i32 - 2).clamp(0, h as i32 - 1) as u32;
                let s = tmp[(sy * w + x) as usize];
                acc[0] += s[0] * wt;
                acc[1] += s[1] * wt;
            }
            out[(y * w + x) as usize] = acc;
        }
    }
    out
}

fn cpu_vsm_chebyshev_rgba(m: [f32; 2]) -> [u8; 4] {
    let recv_d = 0.85f32;
    let p_max = if recv_d > m[0] {
        let variance = (m[1] - m[0] * m[0]).max(0.00002);
        let diff = recv_d - m[0];
        variance / (variance + diff * diff)
    } else {
        1.0
    };
    let shade = 0.12 + 0.88 * p_max;
    [
        unorm8(shade),
        unorm8(shade * 0.95),
        unorm8(shade * 0.88),
        255,
    ]
}

#[test]
fn entry936_vsm_r32g32_float_moments_blur_chebyshev_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "vsm_r32g32_float_moments_blur_chebyshev";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH_RG32F: u32 = aligned_pitch(W * 8);
    const RB_VSM_BYTES: usize = (PITCH_RG32F * H) as usize;
    const PITCH_RGBA8: u32 = aligned_pitch(W * 4);
    const RB_FINAL_BYTES: usize = (PITCH_RGBA8 * H) as usize;

    let mut occ_verts = Vec::with_capacity(24);
    push_pixel_quad(&mut occ_verts, [W, H], [20, 20, 44, 44], 0.25);
    let occ_vb_bytes = f32s_to_bytes(&occ_verts);
    let fs_vb_bytes = fullscreen_quad_pos_bytes();

    const BUF_OCC_VB: u64 = 936_1001;
    const BUF_FS_VB: u64 = 936_1002;
    const TEX_VSM_RAW: u64 = 936_1003;
    const TEX_VSM_DSV: u64 = 936_1004;
    const TEX_VSM_TMP: u64 = 936_1005;
    const TEX_VSM_BLUR: u64 = 936_1006;
    const TEX_FINAL: u64 = 936_1007;
    const BUF_RB_VSM: u64 = 936_1008;
    const BUF_RB_FINAL: u64 = 936_1009;

    const PSO_MOMENTS: u64 = 936_1101;
    const PSO_BLUR_H: u64 = 936_1102;
    const PSO_BLUR_V: u64 = 936_1103;
    const PSO_SHADE: u64 = 936_1104;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry936_t1_vs.hlsl",
        POS_ONLY_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (moments_ps_spv, moments_ps_b) = compile_hlsl_stage(
        "entry936_t1_moments_ps.hlsl",
        VSM_MOMENTS_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (blur_h_cs_spv, blur_h_cs_b) = compile_hlsl_stage(
        "entry936_t1_blur_h_cs.hlsl",
        VSM_BLUR_H_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (blur_v_cs_spv, blur_v_cs_b) = compile_hlsl_stage(
        "entry936_t1_blur_v_cs.hlsl",
        VSM_BLUR_V_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (shade_ps_spv, shade_ps_b) = compile_hlsl_stage(
        "entry936_t1_shade_ps.hlsl",
        VSM_SHADE_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_bh_src = find_binding(&blur_h_cs_b, &[1], 0);
    let b_bh_dst = find_binding(&blur_h_cs_b, &[10], 0);
    let b_bv_src = find_binding(&blur_v_cs_b, &[10], 0);
    let b_bv_dst = find_binding(&blur_v_cs_b, &[10], 1);
    let b_shade_vsm = find_binding(&shade_ps_b, &[1], 0);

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

    let mut pso_moments = base_gfx_pso(
        PSO_MOMENTS,
        vs_spv.clone(),
        Some(moments_ps_spv),
        merge_bindings(&[&vs_b, &moments_ps_b]),
        pos_inputs.clone(),
        pos_elems.clone(),
        &[DXGI_FORMAT_R32G32_FLOAT],
        DXGI_FORMAT_D32_FLOAT,
    );
    pso_moments.depth_enable = true;
    pso_moments.depth_write = true;
    pso_moments.depth_func = D3D12_COMPARISON_FUNC_LESS;

    let pso_blur_h = D3d12ExecComputePsoSpec {
        id: PSO_BLUR_H,
        cs_spirv: blur_h_cs_spv,
        bindings: blur_h_cs_b,
    };
    let pso_blur_v = D3d12ExecComputePsoSpec {
        id: PSO_BLUR_V,
        cs_spirv: blur_v_cs_spv,
        bindings: blur_v_cs_b,
    };
    let pso_shade = base_gfx_pso(
        PSO_SHADE,
        vs_spv,
        Some(shade_ps_spv),
        merge_bindings(&[&vs_b, &shade_ps_b]),
        pos_inputs,
        pos_elems,
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );

    let resources = [
        make_buffer_spec(BUF_OCC_VB, occ_vb_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_FS_VB, fs_vb_bytes.len() as u64, true, false),
        make_tex2d_spec(TEX_VSM_RAW, W, H, 1, DXGI_FORMAT_R32G32_FLOAT, false, true),
        make_tex2d_spec(TEX_VSM_DSV, W, H, 1, DXGI_FORMAT_D32_FLOAT, true, false),
        make_tex2d_spec(TEX_VSM_TMP, W, H, 1, DXGI_FORMAT_R32G32_FLOAT, false, false),
        make_tex2d_spec(
            TEX_VSM_BLUR,
            W,
            H,
            1,
            DXGI_FORMAT_R32G32_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(TEX_FINAL, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB_VSM, RB_VSM_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_FINAL, RB_FINAL_BYTES as u64, false, true),
    ];

    let cmds = vec![
        // Pass 1: Render occluder depth + depth^2 moments into R32G32_FLOAT
        barrier_cmd(
            TEX_VSM_RAW,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        barrier_cmd(
            TEX_VSM_DSV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_VSM_RAW,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [1.0, 1.0, 0.0, 0.0],
            rects: vec![],
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: TEX_VSM_DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 1.0,
            stencil: 0,
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_VSM_RAW, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(TEX_VSM_DSV, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_OCC_VB, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_MOMENTS,
            bindings: vec![],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 2a: Horizontal 5-tap Gaussian blur (TEX_VSM_RAW -> TEX_VSM_TMP)
        barrier_cmd(
            TEX_VSM_RAW,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_VSM_TMP,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            TEX_VSM_BLUR,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_BLUR_H,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_bh_src.spirv_binding,
                    kind: b_bh_src.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_VSM_RAW, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_bh_dst.spirv_binding,
                    kind: b_bh_dst.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: TEX_VSM_TMP,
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
        barrier_cmd(
            TEX_VSM_TMP,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Pass 2b: Vertical 5-tap Gaussian blur (TEX_VSM_TMP -> TEX_VSM_BLUR)
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_BLUR_V,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_bv_src.spirv_binding,
                    kind: b_bv_src.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: TEX_VSM_TMP,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        view_dimension: 4,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_bv_dst.spirv_binding,
                    kind: b_bv_dst.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: TEX_VSM_BLUR,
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
        // Pass 3: Shade receiver plane via Chebyshev soft-shadow inequality
        barrier_cmd(
            TEX_VSM_BLUR,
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
            pso_id: PSO_SHADE,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_shade_vsm.spirv_binding,
                kind: b_shade_vsm.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_VSM_BLUR, 0, 1),
            }],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_VSM_BLUR,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_FINAL,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_VSM,
            dst_offset: 0,
            row_pitch: PITCH_RG32F,
            width: W,
            height: H,
            src_tex_id: TEX_VSM_BLUR,
            src_mip: 0,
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
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[
                (BUF_OCC_VB, occ_vb_bytes.as_slice()),
                (BUF_FS_VB, fs_vb_bytes.as_slice()),
            ],
            &[(BUF_RB_VSM, RB_VSM_BYTES), (BUF_RB_FINAL, RB_FINAL_BYTES)],
            &[pso_moments, pso_shade],
            &[pso_blur_h, pso_blur_v],
            &cmds,
            None,
        )
        .expect("entry936_t1 execute_batch");

    let vsm_rb = find_rb(&res.readback_buffers, BUF_RB_VSM);
    let final_rb = find_rb(&res.readback_buffers, BUF_RB_FINAL);
    let cpu_moments = cpu_vsm_blur_5x5(W, H);

    let mut max_moment_err = 0.0f32;
    let mut max_shade_diff = 0u8;
    for y in 0..H {
        for x in 0..W {
            let gpu_m = read_rg32f(vsm_rb, PITCH_RG32F, x, y);
            let exp_m = cpu_moments[(y * W + x) as usize];
            let err = (gpu_m[0] - exp_m[0]).abs().max((gpu_m[1] - exp_m[1]).abs());
            max_moment_err = max_moment_err.max(err);
            assert!(
                err < 1e-4,
                "VSM blurred moment mismatch at ({x},{y}) on `{}`: got={gpu_m:?} exp={exp_m:?} err={err}",
                caps.device_name
            );

            let gpu_col = read_rgba8(final_rb, PITCH_RGBA8, x, y);
            let exp_col = cpu_vsm_chebyshev_rgba(exp_m);
            let d = max_rgba_diff(gpu_col, exp_col);
            max_shade_diff = max_shade_diff.max(d);
            assert!(
                d <= 2,
                "VSM Chebyshev shaded pixel mismatch at ({x},{y}) on `{}`: got={gpu_col:?} exp={exp_col:?} diff={d}",
                caps.device_name
            );
        }
    }

    // Verify bright lit exterior, dark umbra interior, and strictly monotonic penumbra transition
    let lit_px = read_rgba8(final_rb, PITCH_RGBA8, 8, 32);
    let umbra_px = read_rgba8(final_rb, PITCH_RGBA8, 32, 32);
    assert_eq!(lit_px[0], 255, "lit exterior must be full brightness");
    assert!(
        umbra_px[0] <= 34,
        "umbra center must be dark, got r={}",
        umbra_px[0]
    );

    let edge_samples: Vec<u8> = [18u32, 19, 20, 21, 22]
        .iter()
        .map(|&x| read_rgba8(final_rb, PITCH_RGBA8, x, 32)[0])
        .collect();
    for pair in edge_samples.windows(2) {
        assert!(
            pair[0] > pair[1],
            "VSM penumbra must decrease strictly monotonically from lit to umbra: {edge_samples:?}"
        );
    }

    eprintln!(
        "[entry936 PASS] {label} on `{}`: 4096/4096 VSM moments & Chebyshev exact, lit_r={} penumbra={edge_samples:?} umbra_r={} max_moment_err={max_moment_err:.6} max_shade_diff={max_shade_diff}",
        caps.device_name, lit_px[0], umbra_px[0]
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            BUF_OCC_VB,
            BUF_FS_VB,
            TEX_VSM_RAW,
            TEX_VSM_DSV,
            TEX_VSM_TMP,
            TEX_VSM_BLUR,
            TEX_FINAL,
            BUF_RB_VSM,
            BUF_RB_FINAL,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: R32_UINT Integer Object-ID Picking + Compute Click Readback
// ============================================================================

const OBJ_ID_PS_HLSL: &str = r#"
cbuffer ObjIdParams : register(b0) {
    uint gObjectId;
    uint gPad0;
    uint gPad1;
    uint gPad2;
};

struct PsIn {
    float4 pos : SV_Position;
};

uint main(PsIn inp) : SV_Target0 {
    return gObjectId;
}
"#;

const PICK_READBACK_CS_HLSL: &str = r#"
StructuredBuffer<uint2>   gClickCoords : register(t0);
Texture2D<uint>           gObjectIds   : register(t1);
RWStructuredBuffer<uint>  gPickedOut   : register(u0);

[numthreads(8, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint idx = gid.x;
    if (idx >= 5u) {
        return;
    }
    uint2 coord = gClickCoords[idx];
    uint picked = gObjectIds.Load(int3(int(coord.x), int(coord.y), 0));
    gPickedOut[idx] = picked;
}
"#;

#[test]
fn entry936_r32_uint_object_id_picking_compute_readback_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "r32_uint_object_id_picking_compute_readback";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH_R32U: u32 = aligned_pitch(W * 4);
    const RB_TEX_BYTES: usize = (PITCH_R32U * H) as usize;

    let objects: [([u32; 4], u32); 4] = [
        ([6, 6, 26, 26], 0x0001_000A),
        ([38, 6, 58, 26], 0x0002_000B),
        ([6, 38, 26, 58], 0x0003_000C),
        ([38, 38, 58, 58], 0x0004_000D),
    ];

    let mut obj_verts = Vec::with_capacity(4 * 24);
    for &(rect, _) in &objects {
        push_pixel_quad(&mut obj_verts, [W, H], rect, 0.5);
    }
    let obj_vb_bytes = f32s_to_bytes(&obj_verts);

    let click_coords: [[u32; 2]; 5] = [[16, 16], [48, 16], [16, 48], [48, 48], [32, 32]];
    let mut click_flat = Vec::with_capacity(10);
    for c in click_coords {
        click_flat.extend_from_slice(&c);
    }
    let click_bytes = u32s_to_bytes(&click_flat);

    const BUF_OBJ_VB: u64 = 936_2001;
    const BUF_CLICKS: u64 = 936_2002;
    const TEX_OBJ_ID: u64 = 936_2003;
    const BUF_PICK_OUT: u64 = 936_2004;
    const BUF_RB_PICK: u64 = 936_2005;
    const BUF_RB_TEX: u64 = 936_2006;

    const PSO_OBJ_ID: u64 = 936_2101;
    const PSO_PICK_CS: u64 = 936_2102;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry936_t2_vs.hlsl",
        POS_ONLY_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry936_t2_objid_ps.hlsl",
        OBJ_ID_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (cs_spv, cs_b) = compile_hlsl_stage(
        "entry936_t2_pick_cs.hlsl",
        PICK_READBACK_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );

    let b_obj_cbv = find_binding(&ps_b, &[0], 0);
    let b_cs_clicks = find_binding(&cs_b, &[2], 0);
    let b_cs_tex = find_binding(&cs_b, &[1], 1);
    let b_cs_out = find_binding(&cs_b, &[4], 0);

    let pso_obj = base_gfx_pso(
        PSO_OBJ_ID,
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
        &[DXGI_FORMAT_R32_UINT],
        0,
    );
    let pso_pick = D3d12ExecComputePsoSpec {
        id: PSO_PICK_CS,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };

    let resources = [
        make_buffer_spec(BUF_OBJ_VB, obj_vb_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_CLICKS, 256, true, false),
        make_tex2d_spec(TEX_OBJ_ID, W, H, 1, DXGI_FORMAT_R32_UINT, false, true),
        make_buffer_spec(BUF_PICK_OUT, 256, false, false),
        make_buffer_spec(BUF_RB_PICK, 256, false, true),
        make_buffer_spec(BUF_RB_TEX, RB_TEX_BYTES as u64, false, true),
    ];

    let mut cmds = vec![
        barrier_cmd(
            TEX_OBJ_ID,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_OBJ_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_OBJ_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_OBJ_VB, 0, 16)],
        },
    ];

    for (idx, &(_, obj_id)) in objects.iter().enumerate() {
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_OBJ_ID,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_obj_cbv.spirv_binding,
                kind: b_obj_cbv.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::InlineConstants {
                    words: vec![obj_id, 0, 0, 0],
                },
            }],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: (idx as u32) * 6,
            first_instance: 0,
        });
    }

    cmds.extend([
        barrier_cmd(
            TEX_OBJ_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            BUF_PICK_OUT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_PICK_CS,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_clicks.spirv_binding,
                    kind: b_cs_clicks.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_CLICKS,
                        offset: 0,
                        size: 40,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_tex.spirv_binding,
                    kind: b_cs_tex.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_OBJ_ID, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_out.spirv_binding,
                    kind: b_cs_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_PICK_OUT,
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
            BUF_PICK_OUT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_OBJ_ID,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_RB_PICK,
            dst_offset: 0,
            src_id: BUF_PICK_OUT,
            src_offset: 0,
            num_bytes: 20,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_TEX,
            dst_offset: 0,
            row_pitch: PITCH_R32U,
            width: W,
            height: H,
            src_tex_id: TEX_OBJ_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let res = exec
        .execute_batch(
            &resources,
            &[
                (BUF_OBJ_VB, obj_vb_bytes.as_slice()),
                (BUF_CLICKS, click_bytes.as_slice()),
            ],
            &[(BUF_RB_PICK, 256), (BUF_RB_TEX, RB_TEX_BYTES)],
            &[pso_obj],
            &[pso_pick],
            &cmds,
            None,
        )
        .expect("entry936_t2 execute_batch");

    let pick_rb = find_rb(&res.readback_buffers, BUF_RB_PICK);
    let tex_rb = find_rb(&res.readback_buffers, BUF_RB_TEX);

    let expected_picks = [
        0x0001_000Au32,
        0x0002_000B,
        0x0003_000C,
        0x0004_000D,
        0x0000_0000,
    ];
    let got_picks: [u32; 5] = [
        read_u32_at(pick_rb, 0),
        read_u32_at(pick_rb, 1),
        read_u32_at(pick_rb, 2),
        read_u32_at(pick_rb, 3),
        read_u32_at(pick_rb, 4),
    ];
    assert_eq!(
        got_picks, expected_picks,
        "Compute pick IDs mismatch on `{}`: got={got_picks:#010X?} exp={expected_picks:#010X?}",
        caps.device_name
    );

    let mut obj_px_counts = [0usize; 4];
    let mut bg_px_count = 0usize;
    for y in 0..H {
        for x in 0..W {
            let mut exp_id = 0u32;
            for (idx, &(rect, id)) in objects.iter().enumerate() {
                if (rect[0]..rect[2]).contains(&x) && (rect[1]..rect[3]).contains(&y) {
                    exp_id = id;
                    obj_px_counts[idx] += 1;
                    break;
                }
            }
            if exp_id == 0 {
                bg_px_count += 1;
            }
            let got_id = read_r32u(tex_rb, PITCH_R32U, x, y);
            assert_eq!(
                got_id, exp_id,
                "R32_UINT object-ID texture mismatch at ({x},{y}) on `{}`: got=0x{got_id:08X} exp=0x{exp_id:08X}",
                caps.device_name
            );
        }
    }

    assert_eq!(obj_px_counts, [400, 400, 400, 400]);
    assert_eq!(bg_px_count, 4096 - 1600);

    eprintln!(
        "[entry936 PASS] {label} on `{}`: 5/5 compute picks bit-exact ({got_picks:#010X?}), 4096/4096 R32_UINT px exact",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            BUF_OBJ_VB,
            BUF_CLICKS,
            TEX_OBJ_ID,
            BUF_PICK_OUT,
            BUF_RB_PICK,
            BUF_RB_TEX,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: 2-Pass Stencil Selection Outline (REPLACE(1) -> NOT_EQUAL(1))
// ============================================================================

#[test]
fn entry936_2pass_stencil_selection_outline_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "2pass_stencil_selection_outline";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH_RGBA8: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (PITCH_RGBA8 * H) as usize;

    let bg_rgba = [18u8, 22, 34, 255];
    let green_rgba = [40u8, 220, 80, 255];
    let yellow_rgba = [250u8, 220, 30, 255];
    let to_f4 = |c: [u8; 4]| -> [f32; 4] {
        [
            f32::from(c[0]) / 255.0,
            f32::from(c[1]) / 255.0,
            f32::from(c[2]) / 255.0,
            1.0,
        ]
    };
    let color_words = |c: [u8; 4]| -> Vec<u32> { to_f4(c).iter().map(|v| v.to_bits()).collect() };

    let mut inner_verts = Vec::with_capacity(24);
    push_pixel_quad(&mut inner_verts, [W, H], [20, 20, 44, 44], 0.5);
    let inner_vb_bytes = f32s_to_bytes(&inner_verts);

    let mut shell_verts = Vec::with_capacity(24);
    push_pixel_quad(&mut shell_verts, [W, H], [16, 16, 48, 48], 0.5);
    let shell_vb_bytes = f32s_to_bytes(&shell_verts);

    const BUF_INNER_VB: u64 = 936_3001;
    const BUF_SHELL_VB: u64 = 936_3002;
    const TEX_COLOR: u64 = 936_3003;
    const TEX_DSV: u64 = 936_3004;
    const BUF_RB: u64 = 936_3005;

    const PSO_INNER: u64 = 936_3101;
    const PSO_OUTLINE: u64 = 936_3102;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry936_t3_vs.hlsl",
        POS_ONLY_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry936_t3_ps.hlsl",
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

    // Pass 1: Draw inner green square, writing stencil = 1 (REPLACE)
    let mut pso_inner = base_gfx_pso(
        PSO_INNER,
        vs_spv.clone(),
        Some(ps_spv.clone()),
        merged_b.clone(),
        pos_inputs.clone(),
        pos_elems.clone(),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
    );
    pso_inner.depth_enable = true;
    pso_inner.depth_write = true;
    pso_inner.depth_func = D3D12_COMPARISON_FUNC_LESS;
    pso_inner.stencil_enable = true;
    pso_inner.stencil_read_mask = 0xFF;
    pso_inner.stencil_write_mask = 0xFF;
    pso_inner.front_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_REPLACE,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    };
    pso_inner.back_stencil = pso_inner.front_stencil;

    // Pass 2: Draw larger bright yellow shell with STENCIL_FUNC_NOT_EQUAL(1) and depth-test OFF
    let mut pso_outline = base_gfx_pso(
        PSO_OUTLINE,
        vs_spv,
        Some(ps_spv),
        merged_b,
        pos_inputs,
        pos_elems,
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
    );
    pso_outline.depth_enable = false;
    pso_outline.depth_write = false;
    pso_outline.stencil_enable = true;
    pso_outline.stencil_read_mask = 0xFF;
    pso_outline.stencil_write_mask = 0x00;
    pso_outline.front_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_NOT_EQUAL,
    };
    pso_outline.back_stencil = pso_outline.front_stencil;

    let resources = [
        make_buffer_spec(BUF_INNER_VB, inner_vb_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_SHELL_VB, shell_vb_bytes.len() as u64, true, false),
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
            color: to_f4(bg_rgba),
            rects: vec![],
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: TEX_DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 3,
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
        // Pass 1: Inner green square writes stencil 1
        D3d12ExecCommand::SetStencilRef(1),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_INNER_VB, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_INNER,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_color_cbv.spirv_binding,
                kind: b_color_cbv.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::InlineConstants {
                    words: color_words(green_rgba),
                },
            }],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 2: Outer yellow shell draws only where stencil != 1 (depth test OFF)
        D3d12ExecCommand::SetStencilRef(1),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_SHELL_VB, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_OUTLINE,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_color_cbv.spirv_binding,
                kind: b_color_cbv.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::InlineConstants {
                    words: color_words(yellow_rgba),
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
                (BUF_INNER_VB, inner_vb_bytes.as_slice()),
                (BUF_SHELL_VB, shell_vb_bytes.as_slice()),
            ],
            &[(BUF_RB, RB_BYTES)],
            &[pso_inner, pso_outline],
            &[],
            &cmds,
            None,
        )
        .expect("entry936_t3 execute_batch");

    let rb = find_rb(&res.readback_buffers, BUF_RB);
    let mut green_px = 0usize;
    let mut yellow_px = 0usize;
    let mut bg_px = 0usize;

    for y in 0..H {
        for x in 0..W {
            let in_inner = (20..44).contains(&x) && (20..44).contains(&y);
            let in_shell = (16..48).contains(&x) && (16..48).contains(&y);
            let exp = if in_inner {
                green_px += 1;
                green_rgba
            } else if in_shell {
                yellow_px += 1;
                yellow_rgba
            } else {
                bg_px += 1;
                bg_rgba
            };
            let got = read_rgba8(rb, PITCH_RGBA8, x, y);
            assert_eq!(
                got, exp,
                "Stencil outline pixel mismatch at ({x},{y}) on `{}`: got={got:?} exp={exp:?}",
                caps.device_name
            );
        }
    }

    assert_eq!(green_px, 24 * 24);
    assert_eq!(yellow_px, 32 * 32 - 24 * 24);
    assert_eq!(bg_px, 64 * 64 - 32 * 32);

    eprintln!(
        "[entry936 PASS] {label} on `{}`: 4096/4096 px exact (green={green_px} yellow_ring={yellow_px} bg={bg_px})",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[BUF_INNER_VB, BUF_SHELL_VB, TEX_COLOR, TEX_DSV, BUF_RB],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: GPU-Counted ExecuteIndirect with pCountBuffer (3 out of MaxCommandCount 4)
// ============================================================================

const INDIRECT_COUNT_BUILD_CS_HLSL: &str = r#"
RWStructuredBuffer<uint> gIndirectArgs : register(u0);
RWStructuredBuffer<uint> gDrawCount    : register(u1);

[numthreads(4, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint i = gid.x;
    if (i >= 4u) {
        return;
    }
    // 20-byte D3D12_DRAW_INDEXED_ARGUMENTS per command:
    // index_count=6, instance_count=1, first_index=0, vertex_offset=i*4, first_instance=0
    uint base = i * 5u;
    gIndirectArgs[base + 0u] = 6u;
    gIndirectArgs[base + 1u] = 1u;
    gIndirectArgs[base + 2u] = 0u;
    gIndirectArgs[base + 3u] = i * 4u;
    gIndirectArgs[base + 4u] = 0u;

    if (i == 0u) {
        gDrawCount[0] = 3u;
    }
}
"#;

const VERTEX_COLOR_VS_HLSL: &str = r#"
struct VsIn {
    float4 pos   : POSITION;
    float4 color : COLOR0;
};

struct VsOut {
    float4 pos   : SV_Position;
    float4 color : COLOR0;
};

VsOut main(VsIn inp) {
    VsOut o;
    o.pos = inp.pos;
    o.color = inp.color;
    return o;
}
"#;

const VERTEX_COLOR_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos   : SV_Position;
    float4 color : COLOR0;
};

float4 main(PsIn inp) : SV_Target0 {
    return inp.color;
}
"#;

#[test]
fn entry936_gpu_counted_execute_indirect_countbuf_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "gpu_counted_execute_indirect_countbuf";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH_RGBA8: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (PITCH_RGBA8 * H) as usize;

    let bg_rgba = [20u8, 24, 36, 255];
    let bg_f4 = [
        f32::from(bg_rgba[0]) / 255.0,
        f32::from(bg_rgba[1]) / 255.0,
        f32::from(bg_rgba[2]) / 255.0,
        1.0,
    ];
    let tile_specs: [([u32; 4], [u8; 4]); 4] = [
        ([4, 4, 28, 28], [235, 50, 50, 255]),    // Tile 0: Red (drawn)
        ([36, 4, 60, 28], [45, 215, 75, 255]),   // Tile 1: Green (drawn)
        ([4, 36, 28, 60], [45, 110, 240, 255]),  // Tile 2: Blue (drawn)
        ([36, 36, 60, 60], [240, 40, 220, 255]), // Tile 3: Magenta (SKIPPED by count=3)
    ];

    // 4 quads * 4 vertices * (pos4 + color4) = 128 floats = 512 bytes
    let mut vb_floats = Vec::with_capacity(4 * 4 * 8);
    for &(rect, col) in &tile_specs {
        let [x0, y0, x1, y1] = rect;
        let nx0 = (x0 as f32 / W as f32) * 2.0 - 1.0;
        let nx1 = (x1 as f32 / W as f32) * 2.0 - 1.0;
        let ny0 = 1.0 - (y0 as f32 / H as f32) * 2.0;
        let ny1 = 1.0 - (y1 as f32 / H as f32) * 2.0;
        let cf = [
            f32::from(col[0]) / 255.0,
            f32::from(col[1]) / 255.0,
            f32::from(col[2]) / 255.0,
            1.0,
        ];
        for pos in [
            [nx0, ny0, 0.5, 1.0],
            [nx1, ny0, 0.5, 1.0],
            [nx1, ny1, 0.5, 1.0],
            [nx0, ny1, 0.5, 1.0],
        ] {
            vb_floats.extend_from_slice(&pos);
            vb_floats.extend_from_slice(&cf);
        }
    }
    let vb_bytes = f32s_to_bytes(&vb_floats);
    let ib_bytes = u32s_to_bytes(&[0, 1, 2, 0, 2, 3]);

    const BUF_VB: u64 = 936_4001;
    const BUF_IB: u64 = 936_4002;
    const BUF_INDIRECT_ARGS: u64 = 936_4003;
    const BUF_COUNT: u64 = 936_4004;
    const TEX_FINAL: u64 = 936_4005;
    const BUF_RB_FINAL: u64 = 936_4006;
    const BUF_RB_COUNT: u64 = 936_4007;

    const PSO_BUILD_CS: u64 = 936_4101;
    const PSO_TILE_GFX: u64 = 936_4102;

    let (cs_spv, cs_b) = compile_hlsl_stage(
        "entry936_t4_count_build_cs.hlsl",
        INDIRECT_COUNT_BUILD_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry936_t4_tile_vs.hlsl",
        VERTEX_COLOR_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry936_t4_tile_ps.hlsl",
        VERTEX_COLOR_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_cs_args = find_binding(&cs_b, &[4], 0);
    let b_cs_count = find_binding(&cs_b, &[4], 1);

    let pso_cs = D3d12ExecComputePsoSpec {
        id: PSO_BUILD_CS,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };
    let pso_gfx = base_gfx_pso(
        PSO_TILE_GFX,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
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
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );

    let resources = [
        make_buffer_spec(BUF_VB, vb_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_IB, 256, true, false),
        make_buffer_spec(BUF_INDIRECT_ARGS, 256, false, false),
        make_buffer_spec(BUF_COUNT, 256, false, false),
        make_tex2d_spec(TEX_FINAL, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB_FINAL, RB_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_COUNT, 256, false, true),
    ];

    let cmds = vec![
        // Compute pass writes 4 valid indirect draw commands AND count = 3
        barrier_cmd(
            BUF_INDIRECT_ARGS,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            BUF_COUNT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_BUILD_CS,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_args.spirv_binding,
                    kind: b_cs_args.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_INDIRECT_ARGS,
                        offset: 0,
                        size: 80,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_count.spirv_binding,
                    kind: b_cs_count.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_COUNT,
                        offset: 0,
                        size: 4,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        // UAV -> INDIRECT_ARGUMENT barriers on both args buffer and count buffer
        barrier_cmd(
            BUF_INDIRECT_ARGS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        barrier_cmd(
            BUF_COUNT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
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
            color: bg_f4,
            rects: vec![],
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
            views: vec![(BUF_VB, 0, 32)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((BUF_IB, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::ExecuteIndirect {
            pso_id: PSO_TILE_GFX,
            bindings: vec![],
            args: vec![D3d12ExecIndirectArg::DrawIndexedInstanced],
            arg_buf_id: BUF_INDIRECT_ARGS,
            arg_offset: 0,
            count_buf_id: Some(BUF_COUNT),
            count_offset: 0,
            max_count: 4,
            stride: 20,
        },
        barrier_cmd(
            TEX_FINAL,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            BUF_COUNT,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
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
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_RB_COUNT,
            dst_offset: 0,
            src_id: BUF_COUNT,
            src_offset: 0,
            num_bytes: 4,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[(BUF_VB, vb_bytes.as_slice()), (BUF_IB, ib_bytes.as_slice())],
            &[(BUF_RB_FINAL, RB_BYTES), (BUF_RB_COUNT, 256)],
            &[pso_gfx],
            &[pso_cs],
            &cmds,
            None,
        )
        .expect("entry936_t4 execute_batch");

    let rb_final = find_rb(&res.readback_buffers, BUF_RB_FINAL);
    let rb_count = find_rb(&res.readback_buffers, BUF_RB_COUNT);
    let gpu_count = read_u32_at(rb_count, 0);
    assert_eq!(
        gpu_count, 3,
        "GPU count buffer must equal 3 on `{}`",
        caps.device_name
    );

    let mut tile_px = [0usize; 3];
    let mut bg_px = 0usize;
    for y in 0..H {
        for x in 0..W {
            let mut exp = bg_rgba;
            for (i, &(rect, col)) in tile_specs.iter().take(3).enumerate() {
                if (rect[0]..rect[2]).contains(&x) && (rect[1]..rect[3]).contains(&y) {
                    exp = col;
                    tile_px[i] += 1;
                    break;
                }
            }
            if exp == bg_rgba {
                bg_px += 1;
            }
            let got = read_rgba8(rb_final, PITCH_RGBA8, x, y);
            assert_eq!(
                got, exp,
                "Counted ExecuteIndirect pixel mismatch at ({x},{y}) on `{}`: got={got:?} exp={exp:?}",
                caps.device_name
            );
        }
    }

    // Explicitly verify tile 3 center remained untouched background
    assert_eq!(
        read_rgba8(rb_final, PITCH_RGBA8, 48, 48),
        bg_rgba,
        "Tile 3 must be skipped when pCountBuffer=3"
    );
    assert_eq!(tile_px, [576, 576, 576]);
    assert_eq!(bg_px, 4096 - 3 * 576);

    eprintln!(
        "[entry936 PASS] {label} on `{}`: pCountBuffer={gpu_count}/4 drew tiles 0..2 ({tile_px:?} px), tile 3 untouched bg ({bg_px} total bg px)",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            BUF_VB,
            BUF_IB,
            BUF_INDIRECT_ARGS,
            BUF_COUNT,
            TEX_FINAL,
            BUF_RB_FINAL,
            BUF_RB_COUNT,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
