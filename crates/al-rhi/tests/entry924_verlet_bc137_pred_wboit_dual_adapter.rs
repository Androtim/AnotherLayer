//! Entry #924: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **Compute Verlet Particle Physics -> Dynamic VB Draw
//!    (`entry924_compute_verlet_particles_vb_draw_dual_adapter`):**
//!    - Runs 4 sequential compute Verlet integration passes updating 4 particles under gravity and
//!      floor bounce (`y >= -0.8`, restitution `0.75`), writing dynamic quad vertices into an
//!      `RWByteAddressBuffer`.
//!    - Issues `UNORDERED_ACCESS -> VERTEX_AND_CONSTANT_BUFFER` barrier and binds the dynamic
//!      vertex buffer directly in a graphics pass (`SetVertexBuffers`).
//!    - Readback verifies exact simulated final particle positions, floor-bounce counts, and
//!      rendered pixel colors at each particle's final screen position, plus strict zero-leak
//!      teardown.
//!
//! 2. **BC1 / BC3 / BC7 Compressed Textures + Explicit `SampleGrad` Material Quad
//!    (`entry924_bc1_bc3_bc7_sample_grad_quad_dual_adapter`):**
//!    - Uploads valid pre-encoded `BC1_UNORM` (2-color block-indexed), `BC3_UNORM` (4-step alpha
//!      gradient), and `BC7_UNORM` (Mode 6 8-bit exact RGBA) textures alongside an uncompressed
//!      `R8G8B8A8_UNORM` reference texture.
//!    - Renders 4 quadrants into a `64x64` RTV using explicit `Texture2D::SampleGrad` derivatives.
//!    - Readback verifies exact decoded RGB across all 4 quadrants and exact BC3 alpha ramp
//!      (`64, 128, 192, 255`), plus strict zero-leak teardown.
//!
//! 3. **Compute-Driven `SetPredication` (`EQUAL_ZERO` / `NOT_EQUAL_ZERO`)
//!    (`entry924_compute_set_predication_dual_adapter`):**
//!    - Compute shader writes 64-bit predicates into a GPU buffer: non-zero (`1`) at offset 0 and
//!      zero (`0`) at offset 8.
//!    - Issues `UNORDERED_ACCESS -> PREDICATION` barrier, then draws 4 quadrant objects:
//!      - Object A (`EQUAL_ZERO` @ 0, value=1): draws
//!      - Object B (`EQUAL_ZERO` @ 8, value=0): skipped
//!      - Object C (`NOT_EQUAL_ZERO` @ 8, value=0): draws
//!      - Object D (`NOT_EQUAL_ZERO` @ 0, value=1): skipped
//!    - Readback verifies A and C drew while B and D were completely skipped, plus strict
//!      zero-leak teardown.
//!
//! 4. **Weighted-Blended Order-Independent Transparency (WBOIT) 2-MRT Composite
//!    (`entry924_wboit_2mrt_order_independent_dual_adapter`):**
//!    - Pass 1 draws 3 overlapping translucent quads (R, G, B; depth-test ON, depth-write OFF)
//!      into `RT0` (`R16G16B16A16_FLOAT`, additive `ONE, ONE` blend) and `RT1` (`R8_UNORM`,
//!      multiplicative `ZERO, INV_SRC_COLOR` blend).
//!    - Pass 2 composites `Accum.rgb / max(Accum.a, 1e-4)` over background via `Reveal`.
//!    - Runs both forward (`R -> G -> B`) and reversed (`B -> G -> R`) draw orders and verifies
//!      both produce identical OIT pixel values matching the analytical CPU reference across all
//!      4096 pixels, plus strict zero-leak teardown.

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
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R8_UNORM: u32 = 61;
const DXGI_FORMAT_BC1_UNORM: u32 = 71;
const DXGI_FORMAT_BC3_UNORM: u32 = 77;
const DXGI_FORMAT_BC7_UNORM: u32 = 98;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_INV_SRC_COLOR: u32 = 4;
const D3D12_BLEND_INV_SRC_ALPHA: u32 = 6;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const D3D12_PREDICATION_OP_EQUAL_ZERO: u32 = 0;
const D3D12_PREDICATION_OP_NOT_EQUAL_ZERO: u32 = 1;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_DEPTH_READ: u32 = 0x0000_0020;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_PREDICATION: u32 = 0x0000_0200;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

struct AdapterCaps {
    device_name: String,
    vendor_id: u32,
    device_id: u32,
    conditional_rendering: bool,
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
    let dir = std::env::temp_dir().join(format!("al_entry924_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry924 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        vendor_id: info.vendor_id,
        device_id: info.device_id,
        conditional_rendering: vk_dev.supports_conditional_rendering(),
    };
    eprintln!(
        "[entry924] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} cond_render={}",
        caps.device_name, caps.vendor_id, caps.device_id, caps.conditional_rendering,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry924 skip] {label}: executor init failed ({e:?})");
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
        "[entry924 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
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

fn push_pixel_quad_pos_color(
    out: &mut Vec<f32>,
    dims: [u32; 2],
    rect: [u32; 4],
    z: f32,
    color: [f32; 4],
) {
    let [w, h] = dims;
    let [x0, y0, x1, y1] = rect;
    let nx0 = (x0 as f32 / w as f32) * 2.0 - 1.0;
    let nx1 = (x1 as f32 / w as f32) * 2.0 - 1.0;
    let ny0 = 1.0 - (y0 as f32 / h as f32) * 2.0;
    let ny1 = 1.0 - (y1 as f32 / h as f32) * 2.0;
    let verts = [
        [nx0, ny0, z, 1.0],
        [nx1, ny0, z, 1.0],
        [nx1, ny1, z, 1.0],
        [nx0, ny0, z, 1.0],
        [nx1, ny1, z, 1.0],
        [nx0, ny1, z, 1.0],
    ];
    for pos in verts {
        out.extend_from_slice(&pos);
        out.extend_from_slice(&color);
    }
}

// ============================================================================
// Test 1: Compute Verlet Particle Physics -> Dynamic VB Draw
// ============================================================================

const VERLET_SIM_CS_HLSL: &str = r#"
cbuffer VerletParams : register(b0) {
    float dt;
    float gravity;
    float floor_y;
    float half_size;
};

// Per particle (3 float4s):
//   [i*3 + 0] = (x, y, z, 1)
//   [i*3 + 1] = (prev_x, prev_y, bounce_count, restitution)
//   [i*3 + 2] = (r, g, b, a)
RWStructuredBuffer<float4> gParticles : register(u0);
RWByteAddressBuffer        gVerts     : register(u1);

void write_vert(uint vert_idx, float4 pos, float4 col) {
    uint base = vert_idx * 32u;
    gVerts.Store4(base, asuint(pos));
    gVerts.Store4(base + 16u, asuint(col));
}

[numthreads(4, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint pid = gid.x;
    if (pid >= 4u) {
        return;
    }

    float4 pos = gParticles[pid * 3u + 0u];
    float4 prev = gParticles[pid * 3u + 1u];
    float4 col = gParticles[pid * 3u + 2u];

    float vx = pos.x - prev.x;
    float vy = (pos.y - prev.y) + gravity * dt * dt;

    float next_x = pos.x + vx;
    float next_y = pos.y + vy;
    float new_prev_x = pos.x;
    float new_prev_y = pos.y;
    float bounces = prev.z;
    float restitution = prev.w;

    if (next_y < floor_y) {
        next_y = floor_y;
        new_prev_y = floor_y + vy * restitution;
        bounces += 1.0;
    }

    gParticles[pid * 3u + 0u] = float4(next_x, next_y, pos.z, 1.0);
    gParticles[pid * 3u + 1u] = float4(new_prev_x, new_prev_y, bounces, restitution);

    float x0 = next_x - half_size;
    float x1 = next_x + half_size;
    float y0 = next_y - half_size;
    float y1 = next_y + half_size;

    uint vbase = pid * 6u;
    write_vert(vbase + 0u, float4(x0, y1, 0.5, 1.0), col);
    write_vert(vbase + 1u, float4(x1, y1, 0.5, 1.0), col);
    write_vert(vbase + 2u, float4(x1, y0, 0.5, 1.0), col);
    write_vert(vbase + 3u, float4(x0, y1, 0.5, 1.0), col);
    write_vert(vbase + 4u, float4(x1, y0, 0.5, 1.0), col);
    write_vert(vbase + 5u, float4(x0, y0, 0.5, 1.0), col);
}
"#;

const COLOR_POS_VS_HLSL: &str = r#"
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

const COLOR_PASSTHROUGH_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

float4 main(PsIn inp) : SV_Target0 {
    return inp.col;
}
"#;

#[test]
fn entry924_compute_verlet_particles_vb_draw_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "compute_verlet_particles_vb_draw";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_IMG_BYTES: usize = (PITCH * H) as usize;
    const DT: f32 = 0.25;
    const GRAVITY: f32 = -2.0;
    const FLOOR_Y: f32 = -0.80;
    const HALF_SIZE: f32 = 0.12;
    const RESTITUTION: f32 = 0.75;
    const NUM_STEPS: usize = 4;

    // 4 particles:
    //   0 (Red):    free fall from high above floor (0 bounces)
    //   1 (Green):  falls hard into floor on step 1, bounces high upward (1 bounce, y > -0.80)
    //   2 (Blue):   starts near floor, bounces repeatedly and clamps at floor (3 bounces, y == -0.80)
    //   3 (Yellow): launches upward in parabolic arc (0 bounces)
    struct ParticleInit {
        pos: [f32; 2],
        prev: [f32; 2],
        color: [f32; 4],
    }
    let inits = [
        ParticleInit {
            pos: [-0.65, 0.60],
            prev: [-0.67, 0.60],
            color: [1.0, 0.15, 0.15, 1.0],
        },
        ParticleInit {
            pos: [-0.25, -0.55],
            prev: [-0.25, -0.25],
            color: [0.15, 1.0, 0.20, 1.0],
        },
        ParticleInit {
            pos: [0.20, -0.65],
            prev: [0.20, -0.55],
            color: [0.20, 0.45, 1.0, 1.0],
        },
        ParticleInit {
            pos: [0.65, 0.00],
            prev: [0.68, -0.35],
            color: [1.0, 0.90, 0.15, 1.0],
        },
    ];

    let mut init_floats = Vec::with_capacity(4 * 12);
    let mut cpu_pos = [[0.0f32; 2]; 4];
    let mut cpu_prev = [[0.0f32; 2]; 4];
    let mut cpu_bounces = [0.0f32; 4];
    for (i, p) in inits.iter().enumerate() {
        init_floats.extend_from_slice(&[p.pos[0], p.pos[1], 0.5, 1.0]);
        init_floats.extend_from_slice(&[p.prev[0], p.prev[1], 0.0, RESTITUTION]);
        init_floats.extend_from_slice(&p.color);
        cpu_pos[i] = p.pos;
        cpu_prev[i] = p.prev;
    }

    // CPU reference Verlet simulation (4 steps)
    for _step in 0..NUM_STEPS {
        for i in 0..4 {
            let vx = cpu_pos[i][0] - cpu_prev[i][0];
            let vy = (cpu_pos[i][1] - cpu_prev[i][1]) + GRAVITY * DT * DT;
            let next_x = cpu_pos[i][0] + vx;
            let mut next_y = cpu_pos[i][1] + vy;
            let new_prev_x = cpu_pos[i][0];
            let mut new_prev_y = cpu_pos[i][1];
            if next_y < FLOOR_Y {
                next_y = FLOOR_Y;
                new_prev_y = FLOOR_Y + vy * RESTITUTION;
                cpu_bounces[i] += 1.0;
            }
            cpu_pos[i] = [next_x, next_y];
            cpu_prev[i] = [new_prev_x, new_prev_y];
        }
    }
    assert!(cpu_bounces[1] >= 1.0 && cpu_pos[1][1] > FLOOR_Y + 0.10);
    assert!(cpu_bounces[2] >= 1.0 && (cpu_pos[2][1] - FLOOR_Y).abs() <= 1e-5);

    let init_bytes = f32s_to_bytes(&init_floats);
    let particles_bytes = init_bytes.len() as u64;
    let verts_bytes = (4 * 6 * 32) as u64;

    const BUF_PART_UP: u64 = 924_1001;
    const BUF_PART_GPU: u64 = 924_1002;
    const BUF_VERTS_GPU: u64 = 924_1003;
    const TEX_RTV: u64 = 924_1004;
    const BUF_RB_PART: u64 = 924_1005;
    const BUF_RB_IMG: u64 = 924_1006;

    const PSO_SIM: u64 = 924_1101;
    const PSO_DRAW: u64 = 924_1102;

    let (sim_cs_spv, sim_cs_b) = compile_hlsl_stage(
        "entry924_t1_verlet_cs.hlsl",
        VERLET_SIM_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry924_t1_vs.hlsl",
        COLOR_POS_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry924_t1_ps.hlsl",
        COLOR_PASSTHROUGH_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_cb = find_binding(&sim_cs_b, &[0], 0);
    let b_part = find_binding(&sim_cs_b, &[4], 0);
    let b_verts = find_binding(&sim_cs_b, &[4], 1);

    let resources = [
        make_buffer_spec(BUF_PART_UP, particles_bytes, true, false),
        make_buffer_spec(BUF_PART_GPU, particles_bytes, false, false),
        make_buffer_spec(BUF_VERTS_GPU, verts_bytes, false, false),
        make_tex2d_spec(TEX_RTV, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB_PART, particles_bytes, false, true),
        make_buffer_spec(BUF_RB_IMG, RB_IMG_BYTES as u64, false, true),
    ];

    let pso_draw = base_gfx_pso(
        PSO_DRAW,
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

    let compute_psos = [D3d12ExecComputePsoSpec {
        id: PSO_SIM,
        cs_spirv: sim_cs_spv,
        bindings: sim_cs_b,
    }];

    let clear_rgba = [0.05f32, 0.05, 0.10, 1.0];
    let params_words = vec![
        DT.to_bits(),
        GRAVITY.to_bits(),
        FLOOR_Y.to_bits(),
        HALF_SIZE.to_bits(),
    ];

    let mut cmds = vec![
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_PART_GPU,
            dst_offset: 0,
            src_id: BUF_PART_UP,
            src_offset: 0,
            num_bytes: particles_bytes,
        },
        barrier_cmd(
            BUF_PART_GPU,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            BUF_VERTS_GPU,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
    ];

    for step in 0..NUM_STEPS {
        if step > 0 {
            cmds.push(barrier_cmd(
                BUF_PART_GPU,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ));
            cmds.push(barrier_cmd(
                BUF_VERTS_GPU,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ));
        }
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_SIM,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_cb.spirv_binding,
                    kind: b_cb.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants {
                        words: params_words.clone(),
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_part.spirv_binding,
                    kind: b_part.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_PART_GPU,
                        offset: 0,
                        size: particles_bytes,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_verts.spirv_binding,
                    kind: b_verts.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_VERTS_GPU,
                        offset: 0,
                        size: verts_bytes,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        });
    }

    // UAV -> VERTEX_AND_CONSTANT_BUFFER barrier on dynamic VB, then draw updated particles
    cmds.extend([
        barrier_cmd(
            BUF_VERTS_GPU,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        ),
        barrier_cmd(
            TEX_RTV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_RTV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_rgba,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_RTV, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_VERTS_GPU, 0, 32)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DRAW,
            bindings: Vec::new(),
            vertex_count: 24,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            BUF_PART_GPU,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_RTV,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_RB_PART,
            dst_offset: 0,
            src_id: BUF_PART_GPU,
            src_offset: 0,
            num_bytes: particles_bytes,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_IMG,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: TEX_RTV,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let res = exec
        .execute_batch(
            &resources,
            &[(BUF_PART_UP, init_bytes.as_slice())],
            &[
                (BUF_RB_PART, particles_bytes as usize),
                (BUF_RB_IMG, RB_IMG_BYTES),
            ],
            &[pso_draw],
            &compute_psos,
            &cmds,
            None,
        )
        .expect("Compute Verlet -> Dynamic VB draw batch failed");

    let rb_part = find_rb(&res.readback_buffers, BUF_RB_PART);
    for i in 0..4 {
        let base = i * 48;
        let gx = f32::from_le_bytes(rb_part[base..base + 4].try_into().unwrap());
        let gy = f32::from_le_bytes(rb_part[base + 4..base + 8].try_into().unwrap());
        let gbounces = f32::from_le_bytes(rb_part[base + 24..base + 28].try_into().unwrap());
        assert!(
            gy >= FLOOR_Y - 1e-5,
            "[{}] particle {i} violated floor bound: y={gy} < {FLOOR_Y}",
            caps.device_name
        );
        assert!(
            (gx - cpu_pos[i][0]).abs() <= 1e-5 && (gy - cpu_pos[i][1]).abs() <= 1e-5,
            "[{}] particle {i} pos mismatch: got=({gx}, {gy}) expected=({}, {})",
            caps.device_name,
            cpu_pos[i][0],
            cpu_pos[i][1]
        );
        assert!(
            (gbounces - cpu_bounces[i]).abs() <= 1e-5,
            "[{}] particle {i} bounce count mismatch: got={gbounces} expected={}",
            caps.device_name,
            cpu_bounces[i]
        );
    }

    let rb_img = find_rb(&res.readback_buffers, BUF_RB_IMG);
    let exp_bg = [
        unorm8(clear_rgba[0]),
        unorm8(clear_rgba[1]),
        unorm8(clear_rgba[2]),
        255,
    ];
    for (i, p) in inits.iter().enumerate() {
        let px = (((cpu_pos[i][0] + 1.0) * 0.5) * W as f32).floor() as u32;
        let py = (((1.0 - cpu_pos[i][1]) * 0.5) * H as f32).floor() as u32;
        let got = read_rgba8(rb_img, PITCH, px, py);
        let exp = [
            unorm8(p.color[0]),
            unorm8(p.color[1]),
            unorm8(p.color[2]),
            255,
        ];
        assert!(
            max_rgba_diff(got, exp) <= 1,
            "[{}] particle {i} center pixel ({px},{py}) mismatch: got={got:?} exp={exp:?}",
            caps.device_name
        );
    }
    // Verify top-right corner remains background clear color
    let bg_got = read_rgba8(rb_img, PITCH, W - 2, 2);
    assert!(
        max_rgba_diff(bg_got, exp_bg) <= 1,
        "[{}] background pixel mismatch: got={bg_got:?} exp={exp_bg:?}",
        caps.device_name
    );

    eprintln!(
        "[entry924 PASS] {label} on `{}`: 4 Verlet steps verified (p1 bounced to y={:.4}, p2 clamped at y={:.4} after {} bounces)",
        caps.device_name, cpu_pos[1][1], cpu_pos[2][1], cpu_bounces[2] as u32
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            BUF_PART_UP,
            BUF_PART_GPU,
            BUF_VERTS_GPU,
            TEX_RTV,
            BUF_RB_PART,
            BUF_RB_IMG,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: BC1 / BC3 / BC7 Compressed + Explicit SampleGrad Material Quad
// ============================================================================

const FULLSCREEN_QUAD_VS_HLSL: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

VsOut main(uint vid : SV_VertexID) {
    float2 uv = float2((vid << 1u) & 2u, vid & 2u);
    VsOut o;
    o.pos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    o.uv = uv;
    return o;
}
"#;

const BC_SAMPLE_GRAD_PS_HLSL: &str = r#"
Texture2D<float4> gTexRef : register(t0);
Texture2D<float4> gTexBc1 : register(t1);
Texture2D<float4> gTexBc3 : register(t2);
Texture2D<float4> gTexBc7 : register(t3);
SamplerState      gSamp   : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 main(PsIn inp) : SV_Target0 {
    float2 ddx_uv = float2(1.0 / 32.0, 0.0);
    float2 ddy_uv = float2(0.0, 1.0 / 32.0);
    if (inp.uv.y < 0.5) {
        if (inp.uv.x < 0.5) {
            float2 luv = inp.uv * 2.0;
            return gTexRef.SampleGrad(gSamp, luv, ddx_uv, ddy_uv);
        } else {
            float2 luv = float2((inp.uv.x - 0.5) * 2.0, inp.uv.y * 2.0);
            return gTexBc1.SampleGrad(gSamp, luv, ddx_uv, ddy_uv);
        }
    } else {
        if (inp.uv.x < 0.5) {
            float2 luv = float2(inp.uv.x * 2.0, (inp.uv.y - 0.5) * 2.0);
            return gTexBc3.SampleGrad(gSamp, luv, ddx_uv, ddy_uv);
        } else {
            float2 luv = float2((inp.uv.x - 0.5) * 2.0, (inp.uv.y - 0.5) * 2.0);
            return gTexBc7.SampleGrad(gSamp, luv, ddx_uv, ddy_uv);
        }
    }
}
"#;

fn encode_bc1_solid(c0_565: u16, c1_565: u16, indices: u32) -> [u8; 8] {
    let mut blk = [0u8; 8];
    blk[0..2].copy_from_slice(&c0_565.to_le_bytes());
    blk[2..4].copy_from_slice(&c1_565.to_le_bytes());
    blk[4..8].copy_from_slice(&indices.to_le_bytes());
    blk
}

fn encode_bc3_block(alpha0: u8, c0_565: u16) -> [u8; 16] {
    let mut blk = [0u8; 16];
    // Alpha block: alpha0 at byte 0, alpha1 = 0 at byte 1, all 3-bit indices = 0 -> exact alpha0
    blk[0] = alpha0;
    blk[1] = 0;
    // Color block: c0 > c1 = 0, indices = 0 -> exact c0
    blk[8..10].copy_from_slice(&c0_565.to_le_bytes());
    blk
}

fn encode_bc7_mode6_solid(rgba: [u8; 4]) -> [u8; 16] {
    // BC7 Mode 6: 7 mode bits (0b100_0000), 8x 7-bit endpoints (R0,R1,G0,G1,B0,B1,A0,A1),
    // 2 P-bits (P0, P1), 63 index bits (all 0 -> selects endpoint 0).
    let p = u128::from(rgba[0] & 1);
    let r = u128::from(rgba[0] >> 1);
    let g = u128::from(rgba[1] >> 1);
    let b = u128::from(rgba[2] >> 1);
    let a = u128::from(rgba[3] >> 1);
    let mut bits: u128 = 0;
    bits |= 1u128 << 6;
    bits |= r << 7;
    bits |= r << 14;
    bits |= g << 21;
    bits |= g << 28;
    bits |= b << 35;
    bits |= b << 42;
    bits |= a << 49;
    bits |= a << 56;
    bits |= p << 63;
    bits |= p << 64;
    bits.to_le_bytes()
}

#[test]
fn entry924_bc1_bc3_bc7_sample_grad_quad_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "bc1_bc3_bc7_sample_grad_quad";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const TEX_DIM: u32 = 16; // 4x4 BC blocks
    const BLOCKS_X: u32 = TEX_DIM / 4;
    const BLOCKS_Y: u32 = TEX_DIM / 4;
    const OUT_W: u32 = 64;
    const OUT_H: u32 = 64;
    const OUT_PITCH: u32 = aligned_pitch(OUT_W * 4);
    const RB_BYTES: usize = (OUT_PITCH * OUT_H) as usize;

    // 1. Uncompressed reference (16x16 R8G8B8A8_UNORM): solid gold (240, 224, 32, 255)
    const REF_RGBA: [u8; 4] = [240, 224, 32, 255];
    let ref_pitch = aligned_pitch(TEX_DIM * 4);
    let mut ref_upload = vec![0u8; (ref_pitch * TEX_DIM) as usize];
    for y in 0..TEX_DIM {
        for x in 0..TEX_DIM {
            let off = (y * ref_pitch + x * 4) as usize;
            ref_upload[off..off + 4].copy_from_slice(&REF_RGBA);
        }
    }

    // 2. BC1 (16x16 BC1_UNORM, 8 B/block):
    //    Top half (by in 0..2): index 0 -> c0 = 0xF81F = Magenta (255, 0, 255, 255)
    //    Bottom half (by in 2..4): index 1 -> c1 = 0x07E0 = Green (0, 255, 0, 255)
    const BC1_TOP_RGBA: [u8; 4] = [255, 0, 255, 255];
    const BC1_BOT_RGBA: [u8; 4] = [0, 255, 0, 255];
    let bc1_pitch = aligned_pitch(BLOCKS_X * 8);
    let mut bc1_upload = vec![0u8; (bc1_pitch * BLOCKS_Y) as usize];
    for by in 0..BLOCKS_Y {
        let blk = if by < 2 {
            encode_bc1_solid(0xF81F, 0x07E0, 0x0000_0000)
        } else {
            encode_bc1_solid(0xF81F, 0x07E0, 0x5555_5555)
        };
        for bx in 0..BLOCKS_X {
            let off = (by * bc1_pitch + bx * 8) as usize;
            bc1_upload[off..off + 8].copy_from_slice(&blk);
        }
    }

    // 3. BC3 (16x16 BC3_UNORM, 16 B/block):
    //    Solid Cyan (0, 255, 255) RGB + 4-step horizontal alpha gradient (64, 128, 192, 255)
    const BC3_ALPHAS: [u8; 4] = [64, 128, 192, 255];
    let bc3_pitch = aligned_pitch(BLOCKS_X * 16);
    let mut bc3_upload = vec![0u8; (bc3_pitch * BLOCKS_Y) as usize];
    for by in 0..BLOCKS_Y {
        for bx in 0..BLOCKS_X {
            let blk = encode_bc3_block(BC3_ALPHAS[bx as usize], 0x07FF);
            let off = (by * bc3_pitch + bx * 16) as usize;
            bc3_upload[off..off + 16].copy_from_slice(&blk);
        }
    }

    // 4. BC7 Mode 6 (16x16 BC7_UNORM, 16 B/block):
    //    Exact 8-bit Orange (255, 129, 1, 255) (all channels odd -> P0 = P1 = 1)
    const BC7_RGBA: [u8; 4] = [255, 129, 1, 255];
    let bc7_pitch = aligned_pitch(BLOCKS_X * 16);
    let mut bc7_upload = vec![0u8; (bc7_pitch * BLOCKS_Y) as usize];
    let bc7_blk = encode_bc7_mode6_solid(BC7_RGBA);
    for by in 0..BLOCKS_Y {
        for bx in 0..BLOCKS_X {
            let off = (by * bc7_pitch + bx * 16) as usize;
            bc7_upload[off..off + 16].copy_from_slice(&bc7_blk);
        }
    }

    const BUF_REF_UP: u64 = 924_2001;
    const BUF_BC1_UP: u64 = 924_2002;
    const BUF_BC3_UP: u64 = 924_2003;
    const BUF_BC7_UP: u64 = 924_2004;
    const TEX_REF: u64 = 924_2005;
    const TEX_BC1: u64 = 924_2006;
    const TEX_BC3: u64 = 924_2007;
    const TEX_BC7: u64 = 924_2008;
    const TEX_RTV: u64 = 924_2009;
    const BUF_RB: u64 = 924_2010;
    const PSO_QUAD: u64 = 924_2101;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry924_t2_vs.hlsl",
        FULLSCREEN_QUAD_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry924_t2_ps.hlsl",
        BC_SAMPLE_GRAD_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_ref = find_binding(&ps_b, &[1], 0);
    let b_bc1 = find_binding(&ps_b, &[1], 1);
    let b_bc3 = find_binding(&ps_b, &[1], 2);
    let b_bc7 = find_binding(&ps_b, &[1], 3);
    let b_samp = find_binding(&ps_b, &[3], 0);

    let resources = [
        make_buffer_spec(BUF_REF_UP, ref_upload.len() as u64, true, false),
        make_buffer_spec(BUF_BC1_UP, bc1_upload.len() as u64, true, false),
        make_buffer_spec(BUF_BC3_UP, bc3_upload.len() as u64, true, false),
        make_buffer_spec(BUF_BC7_UP, bc7_upload.len() as u64, true, false),
        make_tex2d_spec(
            TEX_REF,
            TEX_DIM,
            TEX_DIM,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_BC1,
            TEX_DIM,
            TEX_DIM,
            1,
            DXGI_FORMAT_BC1_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_BC3,
            TEX_DIM,
            TEX_DIM,
            1,
            DXGI_FORMAT_BC3_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_BC7,
            TEX_DIM,
            TEX_DIM,
            1,
            DXGI_FORMAT_BC7_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_RTV,
            OUT_W,
            OUT_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(BUF_RB, RB_BYTES as u64, false, true),
    ];

    let pso = base_gfx_pso(
        PSO_QUAD,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        Vec::new(),
        Vec::new(),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );

    let cmds = vec![
        barrier_cmd(
            TEX_REF,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        barrier_cmd(
            TEX_BC1,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        barrier_cmd(
            TEX_BC3,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        barrier_cmd(
            TEX_BC7,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_REF,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: BUF_REF_UP,
            src_offset: 0,
            row_pitch: ref_pitch,
            width: TEX_DIM,
            height: TEX_DIM,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_BC1,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: BUF_BC1_UP,
            src_offset: 0,
            row_pitch: bc1_pitch,
            width: TEX_DIM,
            height: TEX_DIM,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_BC3,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: BUF_BC3_UP,
            src_offset: 0,
            row_pitch: bc3_pitch,
            width: TEX_DIM,
            height: TEX_DIM,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_BC7,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: BUF_BC7_UP,
            src_offset: 0,
            row_pitch: bc7_pitch,
            width: TEX_DIM,
            height: TEX_DIM,
            depth: 1,
        },
        barrier_cmd(
            TEX_REF,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_BC1,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_BC3,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_BC7,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_RTV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_RTV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_RTV, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, OUT_W as f32, OUT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, OUT_W as i32, OUT_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_QUAD,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_ref.spirv_binding,
                    kind: b_ref.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_REF, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_bc1.spirv_binding,
                    kind: b_bc1.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_BC1, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_bc3.spirv_binding,
                    kind: b_bc3.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_BC3, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_bc7.spirv_binding,
                    kind: b_bc7.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_BC7, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_samp.spirv_binding,
                    kind: b_samp.kind,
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
            TEX_RTV,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB,
            dst_offset: 0,
            row_pitch: OUT_PITCH,
            width: OUT_W,
            height: OUT_H,
            src_tex_id: TEX_RTV,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[
                (BUF_REF_UP, ref_upload.as_slice()),
                (BUF_BC1_UP, bc1_upload.as_slice()),
                (BUF_BC3_UP, bc3_upload.as_slice()),
                (BUF_BC7_UP, bc7_upload.as_slice()),
            ],
            &[(BUF_RB, RB_BYTES)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("BC1/BC3/BC7 SampleGrad quad batch failed");

    let rb = find_rb(&res.readback_buffers, BUF_RB);
    let mut verified_pixels = 0u32;
    for y in 0..OUT_H {
        for x in 0..OUT_W {
            let got = read_rgba8(rb, OUT_PITCH, x, y);
            let exp = if y < 32 {
                if x < 32 {
                    REF_RGBA
                } else if y < 16 {
                    BC1_TOP_RGBA
                } else {
                    BC1_BOT_RGBA
                }
            } else if x < 32 {
                let col_idx = (x / 8).min(3) as usize;
                [0, 255, 255, BC3_ALPHAS[col_idx]]
            } else {
                BC7_RGBA
            };
            assert!(
                max_rgba_diff(got, exp) <= 1,
                "[{}] pixel ({x},{y}) mismatch: got={got:?} exp={exp:?}",
                caps.device_name
            );
            verified_pixels += 1;
        }
    }
    assert_eq!(verified_pixels, OUT_W * OUT_H);

    eprintln!(
        "[entry924 PASS] {label} on `{}`: all {verified_pixels} pixels verified across Ref, BC1 (2-tone), BC3 (alpha 64/128/192/255), and BC7 Mode 6 via SampleGrad",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            BUF_REF_UP, BUF_BC1_UP, BUF_BC3_UP, BUF_BC7_UP, TEX_REF, TEX_BC1, TEX_BC3, TEX_BC7,
            TEX_RTV, BUF_RB,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Compute-Driven SetPredication (EQUAL_ZERO / NOT_EQUAL_ZERO)
// ============================================================================

const WRITE_PREDICATES_CS_HLSL: &str = r#"
RWByteAddressBuffer gPred : register(u0);

[numthreads(1, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    // 64-bit predicate at byte offset 0 = 1 (non-zero: passes EQUAL_ZERO, skipped by NOT_EQUAL_ZERO)
    gPred.Store2(0u, uint2(1u, 0u));
    // 64-bit predicate at byte offset 8 = 0 (zero: skipped by EQUAL_ZERO, passes NOT_EQUAL_ZERO)
    gPred.Store2(8u, uint2(0u, 0u));
}
"#;

#[test]
fn entry924_compute_set_predication_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "compute_set_predication";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };
    assert!(
        caps.conditional_rendering,
        "[{}] VK_EXT_conditional_rendering must be supported for SetPredication test",
        caps.device_name
    );

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (PITCH * H) as usize;

    let clear_rgba = [20.0 / 255.0, 20.0 / 255.0, 20.0 / 255.0, 1.0f32];
    let col_a = [1.0f32, 32.0 / 255.0, 32.0 / 255.0, 1.0]; // Top-Left: Red (DRAWS)
    let col_b = [32.0 / 255.0, 1.0, 32.0 / 255.0, 1.0]; // Top-Right: Green (SKIPPED)
    let col_c = [32.0 / 255.0, 96.0 / 255.0, 1.0, 1.0]; // Bottom-Left: Blue (DRAWS)
    let col_d = [1.0, 1.0, 32.0 / 255.0, 1.0]; // Bottom-Right: Yellow (SKIPPED)

    let mut vb_floats = Vec::with_capacity(4 * 6 * 8);
    push_pixel_quad_pos_color(&mut vb_floats, [W, H], [0, 0, 32, 32], 0.5, col_a);
    push_pixel_quad_pos_color(&mut vb_floats, [W, H], [32, 0, 64, 32], 0.5, col_b);
    push_pixel_quad_pos_color(&mut vb_floats, [W, H], [0, 32, 32, 64], 0.5, col_c);
    push_pixel_quad_pos_color(&mut vb_floats, [W, H], [32, 32, 64, 64], 0.5, col_d);
    let vb_bytes = f32s_to_bytes(&vb_floats);

    const BUF_VB: u64 = 924_3001;
    const BUF_PRED: u64 = 924_3002;
    const TEX_RTV: u64 = 924_3003;
    const BUF_RB: u64 = 924_3004;

    const PSO_PRED_CS: u64 = 924_3101;
    const PSO_DRAW: u64 = 924_3102;

    let (cs_spv, cs_b) = compile_hlsl_stage(
        "entry924_t3_pred_cs.hlsl",
        WRITE_PREDICATES_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry924_t3_vs.hlsl",
        COLOR_POS_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry924_t3_ps.hlsl",
        COLOR_PASSTHROUGH_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_pred = find_binding(&cs_b, &[4], 0);

    let resources = [
        make_buffer_spec(BUF_VB, vb_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_PRED, 256, false, false),
        make_tex2d_spec(TEX_RTV, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB, RB_BYTES as u64, false, true),
    ];

    let pso_draw = base_gfx_pso(
        PSO_DRAW,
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

    let compute_psos = [D3d12ExecComputePsoSpec {
        id: PSO_PRED_CS,
        cs_spirv: cs_spv,
        bindings: cs_b,
    }];

    let cmds = vec![
        barrier_cmd(
            BUF_PRED,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_PRED_CS,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_pred.spirv_binding,
                kind: b_pred.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: BUF_PRED,
                    offset: 0,
                    size: 256,
                },
            }],
            x: 1,
            y: 1,
            z: 1,
        },
        // UAV -> PREDICATION barrier
        barrier_cmd(
            BUF_PRED,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PREDICATION,
        ),
        barrier_cmd(
            TEX_RTV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_RTV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_rgba,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_RTV, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_VB, 0, 32)],
        },
        // Object A: EQUAL_ZERO @ offset 0 (val=1 != 0) -> DRAWS
        D3d12ExecCommand::SetPredication {
            buffer_res_id: BUF_PRED,
            offset: 0,
            op: D3D12_PREDICATION_OP_EQUAL_ZERO,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DRAW,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Object B: EQUAL_ZERO @ offset 8 (val=0 == 0) -> SKIPPED
        D3d12ExecCommand::SetPredication {
            buffer_res_id: BUF_PRED,
            offset: 8,
            op: D3D12_PREDICATION_OP_EQUAL_ZERO,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DRAW,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        // Object C: NOT_EQUAL_ZERO @ offset 8 (val=0 == 0) -> DRAWS
        D3d12ExecCommand::SetPredication {
            buffer_res_id: BUF_PRED,
            offset: 8,
            op: D3D12_PREDICATION_OP_NOT_EQUAL_ZERO,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DRAW,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 12,
            first_instance: 0,
        },
        // Object D: NOT_EQUAL_ZERO @ offset 0 (val=1 != 0) -> SKIPPED
        D3d12ExecCommand::SetPredication {
            buffer_res_id: BUF_PRED,
            offset: 0,
            op: D3D12_PREDICATION_OP_NOT_EQUAL_ZERO,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DRAW,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 18,
            first_instance: 0,
        },
        // Disable predication
        D3d12ExecCommand::SetPredication {
            buffer_res_id: 0,
            offset: 0,
            op: D3D12_PREDICATION_OP_EQUAL_ZERO,
        },
        barrier_cmd(
            TEX_RTV,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: TEX_RTV,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[(BUF_VB, vb_bytes.as_slice())],
            &[(BUF_RB, RB_BYTES)],
            &[pso_draw],
            &compute_psos,
            &cmds,
            None,
        )
        .expect("Compute-driven SetPredication batch failed");

    let rb = find_rb(&res.readback_buffers, BUF_RB);
    let exp_clear = [20u8, 20, 20, 255];
    let exp_a = [255u8, 32, 32, 255];
    let exp_c = [32u8, 96, 255, 255];

    for y in 0..H {
        for x in 0..W {
            let got = read_rgba8(rb, PITCH, x, y);
            let exp = if y < 32 {
                if x < 32 {
                    exp_a
                } else {
                    exp_clear
                }
            } else if x < 32 {
                exp_c
            } else {
                exp_clear
            };
            assert!(
                max_rgba_diff(got, exp) <= 1,
                "[{}] pixel ({x},{y}) predication mismatch: got={got:?} exp={exp:?}",
                caps.device_name
            );
        }
    }

    eprintln!(
        "[entry924 PASS] {label} on `{}`: Object A (EQUAL_ZERO@1) & Object C (NOT_EQUAL_ZERO@0) drew; Object B & D skipped cleanly",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &[BUF_VB, BUF_PRED, TEX_RTV, BUF_RB], label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: Weighted-Blended OIT (WBOIT) 2-MRT Composite (Order Independence)
// ============================================================================

const WBOIT_ACCUM_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

struct PsOut {
    float4 accum  : SV_Target0;
    float4 reveal : SV_Target1;
};

PsOut main(PsIn inp) {
    float z = inp.pos.z;
    float w = clamp(pow(1.0 - z, 3.0) * 10.0 + 0.1, 0.1, 10.0);
    PsOut o;
    o.accum = float4(inp.col.rgb * inp.col.a * w, inp.col.a * w);
    o.reveal = float4(inp.col.a, 0.0, 0.0, 1.0);
    return o;
}
"#;

const WBOIT_COMPOSITE_PS_HLSL: &str = r#"
Texture2D<float4> gAccum  : register(t0);
Texture2D<float>  gReveal : register(t1);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 main(PsIn inp) : SV_Target0 {
    int3 coord = int3(int2(inp.pos.xy), 0);
    float4 accum = gAccum.Load(coord);
    float reveal = gReveal.Load(coord);
    float3 bg = float3(0.10, 0.12, 0.16);
    float3 avg = accum.rgb / max(accum.a, 1e-4);
    float3 out_rgb = lerp(avg, bg, reveal);
    return float4(saturate(out_rgb), 1.0);
}
"#;

#[test]
fn entry924_wboit_2mrt_order_independent_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "wboit_2mrt_order_independent";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (PITCH * H) as usize;

    // 3 overlapping translucent quads (R, G, B) at distinct depths
    struct TranslucentQuad {
        rect: [u32; 4],
        z: f32,
        color: [f32; 4],
    }
    let quads = [
        TranslucentQuad {
            rect: [8, 8, 44, 44],
            z: 0.30,
            color: [1.0, 0.10, 0.10, 0.50],
        },
        TranslucentQuad {
            rect: [20, 8, 56, 44],
            z: 0.50,
            color: [0.10, 1.0, 0.10, 0.50],
        },
        TranslucentQuad {
            rect: [14, 20, 50, 56],
            z: 0.70,
            color: [0.10, 0.20, 1.0, 0.50],
        },
    ];

    let mut vb_floats = Vec::with_capacity(3 * 6 * 8);
    for q in &quads {
        push_pixel_quad_pos_color(&mut vb_floats, [W, H], q.rect, q.z, q.color);
    }
    let vb_bytes = f32s_to_bytes(&vb_floats);

    const BUF_VB: u64 = 924_4001;
    const TEX_DEPTH: u64 = 924_4002;
    const TEX_ACCUM: u64 = 924_4003;
    const TEX_REVEAL: u64 = 924_4004;
    const TEX_FINAL_FWD: u64 = 924_4005;
    const TEX_FINAL_REV: u64 = 924_4006;
    const BUF_RB_FWD: u64 = 924_4007;
    const BUF_RB_REV: u64 = 924_4008;

    const PSO_ACCUM: u64 = 924_4101;
    const PSO_COMPOSITE: u64 = 924_4102;

    let (accum_vs_spv, accum_vs_b) = compile_hlsl_stage(
        "entry924_t4_accum_vs.hlsl",
        COLOR_POS_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (accum_ps_spv, accum_ps_b) = compile_hlsl_stage(
        "entry924_t4_accum_ps.hlsl",
        WBOIT_ACCUM_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (comp_vs_spv, comp_vs_b) = compile_hlsl_stage(
        "entry924_t4_comp_vs.hlsl",
        FULLSCREEN_QUAD_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (comp_ps_spv, comp_ps_b) = compile_hlsl_stage(
        "entry924_t4_comp_ps.hlsl",
        WBOIT_COMPOSITE_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_accum = find_binding(&comp_ps_b, &[1], 0);
    let b_reveal = find_binding(&comp_ps_b, &[1], 1);

    let resources = [
        make_buffer_spec(BUF_VB, vb_bytes.len() as u64, true, false),
        make_tex2d_spec(TEX_DEPTH, W, H, 1, DXGI_FORMAT_D32_FLOAT, true, false),
        make_tex2d_spec(
            TEX_ACCUM,
            W,
            H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            true,
        ),
        make_tex2d_spec(TEX_REVEAL, W, H, 1, DXGI_FORMAT_R8_UNORM, false, true),
        make_tex2d_spec(
            TEX_FINAL_FWD,
            W,
            H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            TEX_FINAL_REV,
            W,
            H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(BUF_RB_FWD, RB_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_REV, RB_BYTES as u64, false, true),
    ];

    let mut pso_accum = base_gfx_pso(
        PSO_ACCUM,
        accum_vs_spv,
        Some(accum_ps_spv),
        merge_bindings(&[&accum_vs_b, &accum_ps_b]),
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
        &[DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R8_UNORM],
        DXGI_FORMAT_D32_FLOAT,
    );
    // Depth test ON, depth write OFF
    pso_accum.depth_enable = true;
    pso_accum.depth_write = false;
    pso_accum.depth_func = D3D12_COMPARISON_FUNC_LESS;
    // RT0 (Accum): additive ONE, ONE
    pso_accum.blend_enable[0] = true;
    pso_accum.src_blend[0] = D3D12_BLEND_ONE;
    pso_accum.dst_blend[0] = D3D12_BLEND_ONE;
    pso_accum.blend_op[0] = D3D12_BLEND_OP_ADD;
    pso_accum.src_blend_alpha[0] = D3D12_BLEND_ONE;
    pso_accum.dst_blend_alpha[0] = D3D12_BLEND_ONE;
    pso_accum.blend_op_alpha[0] = D3D12_BLEND_OP_ADD;
    // RT1 (Reveal): multiplicative ZERO, INV_SRC_COLOR
    pso_accum.blend_enable[1] = true;
    pso_accum.src_blend[1] = D3D12_BLEND_ZERO;
    pso_accum.dst_blend[1] = D3D12_BLEND_INV_SRC_COLOR;
    pso_accum.blend_op[1] = D3D12_BLEND_OP_ADD;
    pso_accum.src_blend_alpha[1] = D3D12_BLEND_ZERO;
    pso_accum.dst_blend_alpha[1] = D3D12_BLEND_INV_SRC_ALPHA;
    pso_accum.blend_op_alpha[1] = D3D12_BLEND_OP_ADD;

    let pso_comp = base_gfx_pso(
        PSO_COMPOSITE,
        comp_vs_spv,
        Some(comp_ps_spv),
        merge_bindings(&[&comp_vs_b, &comp_ps_b]),
        Vec::new(),
        Vec::new(),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );

    let mut cmds = vec![
        barrier_cmd(
            TEX_DEPTH,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        ),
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
        barrier_cmd(
            TEX_DEPTH,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_DEPTH_READ,
        ),
    ];

    let runs: [(&[u32; 3], u64, u64, u32); 2] = [
        (
            &[0, 6, 12],
            TEX_FINAL_FWD,
            BUF_RB_FWD,
            D3D12_RESOURCE_STATE_COMMON,
        ),
        (
            &[12, 6, 0],
            TEX_FINAL_REV,
            BUF_RB_REV,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
    ];

    for &(order, final_rtv, rb_buf, prev_mrt_state) in &runs {
        cmds.extend([
            barrier_cmd(
                TEX_ACCUM,
                prev_mrt_state,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            ),
            barrier_cmd(
                TEX_REVEAL,
                prev_mrt_state,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            ),
            D3d12ExecCommand::ClearRtv {
                resource_id: TEX_ACCUM,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 0.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: TEX_REVEAL,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [1.0, 1.0, 1.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![
                    D3d12ExecRenderTarget::mip(TEX_ACCUM, 0),
                    D3d12ExecRenderTarget::mip(TEX_REVEAL, 0),
                ],
                dsv: Some(D3d12ExecRenderTarget::mip(TEX_DEPTH, 0)),
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(BUF_VB, 0, 32)],
            },
        ]);
        for &first_vert in order {
            cmds.push(D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_ACCUM,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: first_vert,
                first_instance: 0,
            });
        }
        cmds.extend([
            barrier_cmd(
                TEX_ACCUM,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            ),
            barrier_cmd(
                TEX_REVEAL,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            ),
            barrier_cmd(
                final_rtv,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            ),
            D3d12ExecCommand::ClearRtv {
                resource_id: final_rtv,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(final_rtv, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_COMPOSITE,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: b_accum.spirv_binding,
                        kind: b_accum.kind,
                        stages: SHADER_STAGE_FRAGMENT_BIT,
                        payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_ACCUM, 0, 1),
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: b_reveal.spirv_binding,
                        kind: b_reveal.kind,
                        stages: SHADER_STAGE_FRAGMENT_BIT,
                        payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_REVEAL, 0, 1),
                    },
                ],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            barrier_cmd(
                final_rtv,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rb_buf,
                dst_offset: 0,
                row_pitch: PITCH,
                width: W,
                height: H,
                src_tex_id: final_rtv,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
    }

    let res = exec
        .execute_batch(
            &resources,
            &[(BUF_VB, vb_bytes.as_slice())],
            &[(BUF_RB_FWD, RB_BYTES), (BUF_RB_REV, RB_BYTES)],
            &[pso_accum, pso_comp],
            &[],
            &cmds,
            None,
        )
        .expect("WBOIT 2-MRT composite batch failed");

    let rb_fwd = find_rb(&res.readback_buffers, BUF_RB_FWD);
    let rb_rev = find_rb(&res.readback_buffers, BUF_RB_REV);

    let bg = [0.10f32, 0.12, 0.16];
    let mut max_order_diff = 0u8;
    let mut max_ref_diff = 0u8;

    for y in 0..H {
        for x in 0..W {
            let fwd = read_rgba8(rb_fwd, PITCH, x, y);
            let rev = read_rgba8(rb_rev, PITCH, x, y);
            let od = max_rgba_diff(fwd, rev);
            max_order_diff = max_order_diff.max(od);
            assert!(
                od <= 1,
                "[{}] WBOIT order mismatch at ({x},{y}): fwd={fwd:?} rev={rev:?} diff={od}",
                caps.device_name
            );

            // Analytical CPU WBOIT reference
            let mut accum = [0.0f32; 4];
            let mut reveal = 1.0f32;
            for q in &quads {
                if x >= q.rect[0] && x < q.rect[2] && y >= q.rect[1] && y < q.rect[3] {
                    let w = ((1.0 - q.z).powi(3) * 10.0 + 0.1).clamp(0.1, 10.0);
                    let a = q.color[3];
                    accum[0] += q.color[0] * a * w;
                    accum[1] += q.color[1] * a * w;
                    accum[2] += q.color[2] * a * w;
                    accum[3] += a * w;
                    reveal *= 1.0 - a;
                }
            }
            let denom = accum[3].max(1e-4);
            let exp = [
                unorm8((accum[0] / denom) * (1.0 - reveal) + bg[0] * reveal),
                unorm8((accum[1] / denom) * (1.0 - reveal) + bg[1] * reveal),
                unorm8((accum[2] / denom) * (1.0 - reveal) + bg[2] * reveal),
                255,
            ];
            let rd = max_rgba_diff(fwd, exp);
            max_ref_diff = max_ref_diff.max(rd);
            assert!(
                rd <= 2,
                "[{}] WBOIT reference mismatch at ({x},{y}): got={fwd:?} exp={exp:?} diff={rd}",
                caps.device_name
            );
        }
    }

    // Confirm triple-overlap center (32, 32) is distinct from background and single-quad colors
    let center = read_rgba8(rb_fwd, PITCH, 32, 32);
    let corner = read_rgba8(rb_fwd, PITCH, 2, 2);
    assert!(
        max_rgba_diff(center, corner) > 40,
        "[{}] WBOIT center {center:?} should differ significantly from background {corner:?}",
        caps.device_name
    );

    eprintln!(
        "[entry924 PASS] {label} on `{}`: 4096/4096 pixels order-independent (max_fwd_vs_rev_diff={max_order_diff}, max_ref_diff={max_ref_diff}, center={center:?})",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            BUF_VB,
            TEX_DEPTH,
            TEX_ACCUM,
            TEX_REVEAL,
            TEX_FINAL_FWD,
            TEX_FINAL_REV,
            BUF_RB_FWD,
            BUF_RB_REV,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
