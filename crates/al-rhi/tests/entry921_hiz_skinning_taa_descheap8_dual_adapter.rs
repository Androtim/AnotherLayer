//! Entry #921: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **Compute Hi-Z Depth Pyramid -> Occlusion Test
//!    (`entry921_compute_hiz_depth_pyramid_occlusion_dual_adapter`):**
//!    - Pass 1 renders a two-tier occluder wall (left half at `z = 0.25`, upper-middle shelf at
//!      `z = 0.50`, open space at clear depth `1.0`) into a `64x64` `D32_FLOAT` depth buffer.
//!    - Compute Passes 2..5 run 4 conservative MAX downsample passes building a 4-level `R32_FLOAT`
//!      Hi-Z depth pyramid (`32x32 -> 16x16 -> 8x8 -> 4x4`).
//!    - Compute Pass 6 runs a Hi-Z occlusion query over 8 screen-space AABBs (4 occluded behind the
//!      wall/shelf, 4 visible in front of the wall or in open space), writing per-AABB visibility
//!      and atomically assembling an 8-bit visibility mask via `InterlockedOr`.
//!    - Readback verifies the exact `4x4` coarse Hi-Z mip against the CPU reference and the exact
//!      interleaved 8-bit visibility mask (`0b1010_0101` = `0xA5`), plus strict zero-leak teardown.
//!
//! 2. **Compute GPU Skinning -> `VERTEX_AND_CONSTANT_BUFFER` Barrier -> 3D Draw
//!    (`entry921_compute_gpu_skinning_vb_barrier_draw_dual_adapter`):**
//!    - Compute Pass 1 transforms 18 rest-pose vertices (3 articulated quads: 100% Bone 0, 50/50
//!      Bone 0 + Bone 1 weighted blend, and 100% Bone 1) using 2-bone affine joint matrices and
//!      stores deformed `(float4 pos, float4 color)` records into an `RWByteAddressBuffer`.
//!    - Issues an explicit `UNORDERED_ACCESS -> VERTEX_AND_CONSTANT_BUFFER` barrier on the skinned
//!      buffer and binds it directly as a vertex buffer in Graphics Pass 2 (`SetVertexBuffers`).
//!    - Readback verifies both exact skinned vertex coordinates (`<= 1e-5`) and all `4096/4096`
//!      rendered pixels landing at exact deformed screen positions, plus strict zero-leak teardown.
//!
//! 3. **4-Frame Subpixel-Jittered TAA Ping-Pong Accumulation + Neighborhood Clamp
//!    (`entry921_taa_4frame_jitter_pingpong_clamp_dual_adapter`):**
//!    - Runs 4 subpixel-jittered frames (Halton(2, 3) offsets) rendering a tilted high-contrast
//!      triangle into `CurrentRTV`, resolving with `HistoryA <-> HistoryB` ping-pong in compute
//!      with a 3x3 neighborhood min/max AABB clamp.
//!    - Readback compares the single jittered `CurrentRTV` (binary foreground/background) against
//!      the 4-frame resolved `HistoryB`, verifying smooth antialiased intermediate edge pixels
//!      along the slanted edges, crisp interior/exterior stability, and strict zero-leak teardown.
//!
//! 4. **Single-Heap 8-Material `SetGraphicsRootDescriptorTable` Offset Mosaic
//!    (`entry921_single_heap_8material_desc_table_mosaic_dual_adapter`):**
//!    - Allocates ONE shader-visible `CBV_SRV_UAV` descriptor heap holding 16 contiguous slots
//!      (8 distinct `16x16` `R8G8B8A8_UNORM` textures + 8 distinct 256-byte-aligned CBVs).
//!    - Issues 8 draws in one render pass, switching the descriptor-table GPU handle offset per
//!      draw (`gpu_base + mat_idx * 2 * increment`) into a `64x64` 4x2 tile mosaic RTV.
//!    - Readback verifies all `4096/4096` pixels across all 8 distinct tiles match exact expected
//!      colors with zero cross-tile bleed, plus strict zero-leak teardown.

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
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;

const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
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
    let dir = std::env::temp_dir().join(format!("al_entry921_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry921 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry921] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry921 skip] {label}: executor init failed ({e:?})");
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
        "[entry921 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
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

fn push_pixel_quad_pos(out: &mut Vec<f32>, dims: [u32; 2], rect: [u32; 4], z: f32) {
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
    }
}

// ============================================================================
// Test 1: Compute Hi-Z Depth Pyramid -> Occlusion Test
// ============================================================================

const HIZ_OCCLUDER_VS_HLSL: &str = r#"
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

const HIZ_DOWN_FROM_DEPTH_CS_HLSL: &str = r#"
Texture2D<float>   gDepthSrc : register(t0);
RWTexture2D<float> gHizDst   : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= 32u || gid.y >= 32u) {
        return;
    }
    int2 base = int2(gid.xy) * 2;
    float d00 = gDepthSrc.Load(int3(base + int2(0, 0), 0));
    float d10 = gDepthSrc.Load(int3(base + int2(1, 0), 0));
    float d01 = gDepthSrc.Load(int3(base + int2(0, 1), 0));
    float d11 = gDepthSrc.Load(int3(base + int2(1, 1), 0));
    float max_d = max(max(d00, d10), max(d01, d11));
    gHizDst[gid.xy] = max_d;
}
"#;

const HIZ_DOWN_MIP_CS_HLSL: &str = r#"
cbuffer DownParams : register(b0) {
    uint dst_w;
    uint dst_h;
    uint pad0;
    uint pad1;
};

RWTexture2D<float> gHizSrc : register(u0);
RWTexture2D<float> gHizDst : register(u1);

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= dst_w || gid.y >= dst_h) {
        return;
    }
    uint2 base = gid.xy * 2u;
    float d00 = gHizSrc[base + uint2(0u, 0u)];
    float d10 = gHizSrc[base + uint2(1u, 0u)];
    float d01 = gHizSrc[base + uint2(0u, 1u)];
    float d11 = gHizSrc[base + uint2(1u, 1u)];
    float max_d = max(max(d00, d10), max(d01, d11));
    gHizDst[gid.xy] = max_d;
}
"#;

const HIZ_OCCLUSION_QUERY_CS_HLSL: &str = r#"
Texture2D<float>         gHiZ        : register(t0);
StructuredBuffer<float4> gAabbs      : register(t1);
RWStructuredBuffer<uint> gVisResults : register(u0);

[numthreads(8, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint id = gid.x;
    if (id >= 8u) {
        return;
    }
    // Each AABB is 2 float4s:
    //   rect = (min_x, min_y, max_x, max_y) in [0, 64) pixel coordinates
    //   info = (min_z, mip_level_in_32_16_8_4, 0, 0)
    float4 rect = gAabbs[id * 2u];
    float4 info = gAabbs[id * 2u + 1u];

    uint mip = uint(info.y);
    uint shift = mip + 1u; // mip 0 = 32x32 (shift 1), mip 1 = 16x16 (shift 2), mip 2 = 8x8 (shift 3), mip 3 = 4x4 (shift 4)
    int mip_dim = int(32u >> mip);

    int x0 = clamp(int(rect.x) >> int(shift), 0, mip_dim - 1);
    int y0 = clamp(int(rect.y) >> int(shift), 0, mip_dim - 1);
    int x1 = clamp(int(rect.z) >> int(shift), 0, mip_dim - 1);
    int y1 = clamp(int(rect.w) >> int(shift), 0, mip_dim - 1);

    float h00 = gHiZ.Load(int3(x0, y0, int(mip)));
    float h10 = gHiZ.Load(int3(x1, y0, int(mip)));
    float h01 = gHiZ.Load(int3(x0, y1, int(mip)));
    float h11 = gHiZ.Load(int3(x1, y1, int(mip)));
    float hiz_max = max(max(h00, h10), max(h01, h11));

    uint visible = (info.x <= hiz_max) ? 1u : 0u;
    gVisResults[id + 1u] = visible;
    if (visible != 0u) {
        InterlockedOr(gVisResults[0], 1u << id);
    }
}
"#;

#[test]
fn entry921_compute_hiz_depth_pyramid_occlusion_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "compute_hiz_depth_pyramid_occlusion";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const MIP3_DIM: u32 = 4;
    const MIP3_PITCH: u32 = aligned_pitch(MIP3_DIM * 4);
    const MIP3_RB_BYTES: usize = (MIP3_PITCH * MIP3_DIM) as usize;

    // Two-tier occluder wall in 64x64 D32_FLOAT:
    //   Left wall:   x in [0..32),  y in [0..64) at z = 0.25
    //   Mid shelf:   x in [32..48), y in [0..32) at z = 0.50
    //   Open space:  x in [48..64), y in [0..32) and x in [32..64), y in [32..64) at clear z = 1.0
    let mut wall_verts = Vec::with_capacity(12 * 4);
    push_pixel_quad_pos(&mut wall_verts, [W, H], [0, 0, 32, 64], 0.25);
    push_pixel_quad_pos(&mut wall_verts, [W, H], [32, 0, 48, 32], 0.50);
    let vb_bytes = f32s_to_bytes(&wall_verts);

    // 8 AABBs: 4 visible (bits 0, 2, 5, 7 -> mask 0b1010_0101 = 0xA5), 4 occluded (bits 1, 3, 4, 6).
    // Test all 4 mip levels (0 = 32x32, 1 = 16x16, 2 = 8x8, 3 = 4x4).
    let aabbs: [([f32; 4], [f32; 4], bool); 8] = [
        // 0: VISIBLE - in front of left wall (z=0.15 <= 0.25), mip 0 (32x32)
        ([4.0, 4.0, 12.0, 12.0], [0.15, 0.0, 0.0, 0.0], true),
        // 1: OCCLUDED - behind left wall (z=0.60 > 0.25), mip 0 (32x32)
        ([6.0, 20.0, 14.0, 28.0], [0.60, 0.0, 0.0, 0.0], false),
        // 2: VISIBLE - in open lower-right space (z=0.85 <= 1.0), mip 1 (16x16)
        ([36.0, 36.0, 56.0, 56.0], [0.85, 1.0, 0.0, 0.0], true),
        // 3: OCCLUDED - behind upper-mid shelf (z=0.75 > 0.50), mip 1 (16x16)
        ([34.0, 4.0, 44.0, 24.0], [0.75, 1.0, 0.0, 0.0], false),
        // 4: OCCLUDED - large AABB behind left wall (z=0.40 > 0.25), mip 2 (8x8)
        ([2.0, 34.0, 28.0, 60.0], [0.40, 2.0, 0.0, 0.0], false),
        // 5: VISIBLE - straddles left wall + open right so conservative MAX = 1.0 (z=0.80 <= 1.0), mip 2 (8x8)
        ([24.0, 40.0, 44.0, 56.0], [0.80, 2.0, 0.0, 0.0], true),
        // 6: OCCLUDED - coarse AABB entirely behind left wall (z=0.35 > 0.25), mip 3 (4x4)
        ([0.0, 0.0, 31.0, 63.0], [0.35, 3.0, 0.0, 0.0], false),
        // 7: VISIBLE - in front of upper-mid shelf (z=0.42 <= 0.50), mip 3 (4x4)
        ([32.0, 0.0, 47.0, 31.0], [0.42, 3.0, 0.0, 0.0], true),
    ];

    let mut aabb_floats = Vec::with_capacity(8 * 8);
    let mut expected_mask = 0u32;
    for (idx, (rect, info, vis)) in aabbs.iter().enumerate() {
        aabb_floats.extend_from_slice(rect);
        aabb_floats.extend_from_slice(info);
        if *vis {
            expected_mask |= 1u32 << idx;
        }
    }
    assert_eq!(expected_mask, 0b1010_0101);
    let aabb_bytes = f32s_to_bytes(&aabb_floats);
    let zero_vis_bytes = u32s_to_bytes(&[0u32; 16]);

    const BUF_VB: u64 = 921_1001;
    const TEX_DEPTH: u64 = 921_1002;
    const TEX_HIZ: u64 = 921_1003;
    const BUF_AABB_UP: u64 = 921_1004;
    const BUF_AABB_GPU: u64 = 921_1005;
    const BUF_VIS_UP: u64 = 921_1006;
    const BUF_VIS_GPU: u64 = 921_1007;
    const BUF_RB_VIS: u64 = 921_1008;
    const BUF_RB_MIP3: u64 = 921_1009;

    const PSO_OCCLUDER: u64 = 921_1101;
    const PSO_DOWN_DEPTH: u64 = 921_1102;
    const PSO_DOWN_MIP: u64 = 921_1103;
    const PSO_OCCLUSION: u64 = 921_1104;

    let (occ_vs_spv, occ_vs_b) = compile_hlsl_stage(
        "entry921_t1_occluder_vs.hlsl",
        HIZ_OCCLUDER_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (down0_cs_spv, down0_cs_b) = compile_hlsl_stage(
        "entry921_t1_down0_cs.hlsl",
        HIZ_DOWN_FROM_DEPTH_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (downm_cs_spv, downm_cs_b) = compile_hlsl_stage(
        "entry921_t1_downm_cs.hlsl",
        HIZ_DOWN_MIP_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (query_cs_spv, query_cs_b) = compile_hlsl_stage(
        "entry921_t1_query_cs.hlsl",
        HIZ_OCCLUSION_QUERY_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );

    let b_d0_depth = find_binding(&down0_cs_b, &[1], 0);
    let b_d0_dst = find_binding(&down0_cs_b, &[10], 0);

    let b_dm_cb = find_binding(&downm_cs_b, &[0], 0);
    let b_dm_src = find_binding(&downm_cs_b, &[10], 0);
    let b_dm_dst = find_binding(&downm_cs_b, &[10], 1);

    let b_q_hiz = find_binding(&query_cs_b, &[1], 0);
    let b_q_aabbs = find_binding(&query_cs_b, &[2], 1);
    let b_q_vis = find_binding(&query_cs_b, &[4], 0);

    let resources = [
        make_buffer_spec(BUF_VB, vb_bytes.len() as u64, true, false),
        make_tex2d_spec(TEX_DEPTH, W, H, 1, DXGI_FORMAT_D32_FLOAT, true, false),
        // 4 mip levels: mip 0 = 32x32, mip 1 = 16x16, mip 2 = 8x8, mip 3 = 4x4
        make_tex2d_spec(TEX_HIZ, 32, 32, 4, DXGI_FORMAT_R32_FLOAT, false, false),
        make_buffer_spec(BUF_AABB_UP, aabb_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_AABB_GPU, aabb_bytes.len() as u64, false, false),
        make_buffer_spec(BUF_VIS_UP, zero_vis_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_VIS_GPU, zero_vis_bytes.len() as u64, false, false),
        make_buffer_spec(BUF_RB_VIS, zero_vis_bytes.len() as u64, false, true),
        make_buffer_spec(BUF_RB_MIP3, MIP3_RB_BYTES as u64, false, true),
    ];

    let mut pso_occ = base_gfx_pso(
        PSO_OCCLUDER,
        occ_vs_spv,
        None,
        occ_vs_b,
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
    pso_occ.depth_enable = true;
    pso_occ.depth_write = true;
    pso_occ.depth_func = D3D12_COMPARISON_FUNC_LESS;

    let compute_psos = [
        D3d12ExecComputePsoSpec {
            id: PSO_DOWN_DEPTH,
            cs_spirv: down0_cs_spv,
            bindings: down0_cs_b,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_DOWN_MIP,
            cs_spirv: downm_cs_spv,
            bindings: downm_cs_b,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_OCCLUSION,
            cs_spirv: query_cs_spv,
            bindings: query_cs_b,
        },
    ];

    let mut cmds = vec![
        // Upload AABBs and zeroed visibility output buffer
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_AABB_GPU,
            dst_offset: 0,
            src_id: BUF_AABB_UP,
            src_offset: 0,
            num_bytes: aabb_bytes.len() as u64,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_VIS_GPU,
            dst_offset: 0,
            src_id: BUF_VIS_UP,
            src_offset: 0,
            num_bytes: zero_vis_bytes.len() as u64,
        },
        barrier_cmd(
            BUF_AABB_GPU,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            BUF_VIS_GPU,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Graphics Pass 1: Render occluder wall into 64x64 D32_FLOAT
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
        D3d12ExecCommand::SetRenderTargets {
            rtvs: Vec::new(),
            dsv: Some(D3d12ExecRenderTarget::mip(TEX_DEPTH, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_VB, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_OCCLUDER,
            bindings: Vec::new(),
            vertex_count: 12,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Compute Pass 2: Downsample 64x64 D32_FLOAT -> 32x32 Hi-Z mip 0
        barrier_cmd(
            TEX_DEPTH,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_HIZ,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_DOWN_DEPTH,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_d0_depth.spirv_binding,
                    kind: b_d0_depth.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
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
                    spirv_binding: b_d0_dst.spirv_binding,
                    kind: b_d0_dst.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: TEX_HIZ,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        view_dimension: 4,
                    },
                },
            ],
            x: 4,
            y: 4,
            z: 1,
        },
    ];

    // Compute Passes 3, 4, 5: Downsample 32->16, 16->8, 8->4
    for (src_mip, dst_mip, dst_dim) in [(0u32, 1u32, 16u32), (1, 2, 8), (2, 3, 4)] {
        cmds.push(barrier_cmd(
            TEX_HIZ,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ));
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_DOWN_MIP,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_dm_cb.spirv_binding,
                    kind: b_dm_cb.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants {
                        words: vec![dst_dim, dst_dim, 0, 0],
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_dm_src.spirv_binding,
                    kind: b_dm_src.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: TEX_HIZ,
                        mip_slice: src_mip,
                        first_array_slice: 0,
                        array_size: 1,
                        view_dimension: 4,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_dm_dst.spirv_binding,
                    kind: b_dm_dst.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: TEX_HIZ,
                        mip_slice: dst_mip,
                        first_array_slice: 0,
                        array_size: 1,
                        view_dimension: 4,
                    },
                },
            ],
            x: dst_dim.div_ceil(8),
            y: dst_dim.div_ceil(8),
            z: 1,
        });
    }

    // Compute Pass 6: Occlusion query over 8 AABBs against the 4-level Hi-Z pyramid
    cmds.push(barrier_cmd(
        TEX_HIZ,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    ));
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: PSO_OCCLUSION,
        bindings: vec![
            D3d12ExecBoundSlot {
                spirv_binding: b_q_hiz.spirv_binding,
                kind: b_q_hiz.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_HIZ, 0, 4),
            },
            D3d12ExecBoundSlot {
                spirv_binding: b_q_aabbs.spirv_binding,
                kind: b_q_aabbs.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: BUF_AABB_GPU,
                    offset: 0,
                    size: aabb_bytes.len() as u64,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: b_q_vis.spirv_binding,
                kind: b_q_vis.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: BUF_VIS_GPU,
                    offset: 0,
                    size: zero_vis_bytes.len() as u64,
                },
            },
        ],
        x: 1,
        y: 1,
        z: 1,
    });

    // Readback visibility mask + per-AABB flags + coarse 4x4 Hi-Z mip 3
    cmds.push(barrier_cmd(
        BUF_VIS_GPU,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(barrier_cmd(
        TEX_HIZ,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: BUF_RB_VIS,
        dst_offset: 0,
        src_id: BUF_VIS_GPU,
        src_offset: 0,
        num_bytes: 36,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: BUF_RB_MIP3,
        dst_offset: 0,
        row_pitch: MIP3_PITCH,
        width: MIP3_DIM,
        height: MIP3_DIM,
        src_tex_id: TEX_HIZ,
        src_mip: 3,
        src_array_slice: 0,
    });

    let res = exec
        .execute_batch(
            &resources,
            &[
                (BUF_VB, vb_bytes.as_slice()),
                (BUF_AABB_UP, aabb_bytes.as_slice()),
                (BUF_VIS_UP, zero_vis_bytes.as_slice()),
            ],
            &[(BUF_RB_VIS, 36), (BUF_RB_MIP3, MIP3_RB_BYTES)],
            &[pso_occ],
            &compute_psos,
            &cmds,
            None,
        )
        .expect("Hi-Z depth pyramid -> occlusion query batch failed");

    // Verify coarse 4x4 Hi-Z mip 3 conservative MAX depth values:
    //   x in {0, 1} -> left wall (0.25)
    //   x == 2, y in {0, 1} -> mid shelf (0.50)
    //   x == 3 or (x == 2, y in {2, 3}) -> open space (1.00)
    let rb_mip3 = find_rb(&res.readback_buffers, BUF_RB_MIP3);
    for y in 0..MIP3_DIM {
        for x in 0..MIP3_DIM {
            let off = (y * MIP3_PITCH + x * 4) as usize;
            let got = f32::from_le_bytes(rb_mip3[off..off + 4].try_into().unwrap());
            let exp = if x < 2 {
                0.25f32
            } else if x == 2 && y < 2 {
                0.50f32
            } else {
                1.00f32
            };
            assert!(
                (got - exp).abs() <= 1e-4,
                "[entry921 t1] adapter=`{}` Hi-Z mip3 ({x},{y}) got={got} expected={exp}",
                caps.device_name,
            );
        }
    }

    // Verify exact 8-bit visibility mask and individual per-AABB flags
    let rb_vis = find_rb(&res.readback_buffers, BUF_RB_VIS);
    let got_mask = u32::from_le_bytes(rb_vis[0..4].try_into().unwrap());
    let mut per_aabb = [0u32; 8];
    for (i, slot) in per_aabb.iter_mut().enumerate() {
        let base = (i + 1) * 4;
        *slot = u32::from_le_bytes(rb_vis[base..base + 4].try_into().unwrap());
        let exp = u32::from(aabbs[i].2);
        assert_eq!(
            *slot, exp,
            "[entry921 t1] adapter=`{}` AABB {i} visibility mismatch: got={} exp={exp}",
            caps.device_name, *slot
        );
    }
    assert_eq!(
        got_mask, expected_mask,
        "[entry921 t1] adapter=`{}` visibility mask mismatch: got=0x{got_mask:02x} expected=0x{expected_mask:02x}",
        caps.device_name,
    );

    eprintln!(
        "[entry921 PASS] {label} on `{}`: vis_mask=0x{got_mask:02x} (4 visible / 4 occluded), per_aabb={per_aabb:?}, mip3=4x4 exact",
        caps.device_name,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            BUF_VB,
            TEX_DEPTH,
            TEX_HIZ,
            BUF_AABB_UP,
            BUF_AABB_GPU,
            BUF_VIS_UP,
            BUF_VIS_GPU,
            BUF_RB_VIS,
            BUF_RB_MIP3,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Compute GPU Skinning -> VERTEX_AND_CONSTANT_BUFFER Barrier -> Draw
// ============================================================================

const GPU_SKINNING_CS_HLSL: &str = r#"
cbuffer SkinPalette : register(b0) {
    float4 bone0_row0;
    float4 bone0_row1;
    float4 bone0_row2;
    float4 bone1_row0;
    float4 bone1_row1;
    float4 bone1_row2;
    uint   vertex_count;
    uint   pad0;
    uint   pad1;
    uint   pad2;
};

StructuredBuffer<float4> gRestVerts : register(t0);
RWByteAddressBuffer      gSkinnedVb : register(u0);

[numthreads(32, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint vid = gid.x;
    if (vid >= vertex_count) {
        return;
    }
    float4 rest_pos = gRestVerts[vid * 3u + 0u];
    float4 rest_col = gRestVerts[vid * 3u + 1u];
    float4 weights  = gRestVerts[vid * 3u + 2u]; // (w0, w1, 0, 0)

    float3 p0 = float3(
        dot(bone0_row0, rest_pos),
        dot(bone0_row1, rest_pos),
        dot(bone0_row2, rest_pos)
    );
    float3 p1 = float3(
        dot(bone1_row0, rest_pos),
        dot(bone1_row1, rest_pos),
        dot(bone1_row2, rest_pos)
    );
    float4 skinned_pos = float4(p0 * weights.x + p1 * weights.y, 1.0);

    uint byte_off = vid * 32u;
    gSkinnedVb.Store4(byte_off,       asuint(skinned_pos));
    gSkinnedVb.Store4(byte_off + 16u, asuint(rest_col));
}
"#;

const SKINNED_DRAW_VS_HLSL: &str = r#"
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

const SKINNED_DRAW_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

float4 main(PsIn inp) : SV_Target0 {
    return inp.col;
}
"#;

#[test]
fn entry921_compute_gpu_skinning_vb_barrier_draw_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "compute_gpu_skinning_vb_barrier_draw";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_IMG_BYTES: usize = (PITCH * H) as usize;
    const VERT_COUNT: u32 = 18;
    const SKINNED_VB_BYTES: usize = (VERT_COUNT as usize) * 32;
    const BG_RGBA: [u8; 4] = [14, 18, 28, 255];

    // 2 affine joint matrices acting on rest-pose [-0.125, +0.125]^2 quads:
    //   Bone 0: scale (1.5, 1.0), translate (-0.5, +0.5), z = 0.20
    //     -> NDC x in [-0.6875, -0.3125] (px 10..22), y in [+0.375, +0.625] (px 12..20)
    //   50/50 blend (0.5 * Bone 0 + 0.5 * Bone 1): scale (1.25, 1.25), translate (0.0, 0.0), z = 0.35
    //     -> NDC x in [-0.15625, +0.15625] (px 27..37), y in [-0.15625, +0.15625] (px 27..37)
    //   Bone 1: scale (1.0, 1.5), translate (+0.5, -0.5), z = 0.50
    //     -> NDC x in [+0.375, +0.625] (px 44..52), y in [-0.6875, -0.3125] (px 42..54)
    let bone0_rows = [
        [1.5f32, 0.0, 0.0, -0.5],
        [0.0f32, 1.0, 0.0, 0.5],
        [0.0f32, 0.0, 1.0, 0.2],
    ];
    let bone1_rows = [
        [1.0f32, 0.0, 0.0, 0.5],
        [0.0f32, 1.5, 0.0, -0.5],
        [0.0f32, 0.0, 1.0, 0.5],
    ];

    let col_b0 = [0.92f32, 0.24, 0.20, 1.0];
    let col_mix = [0.22f32, 0.88, 0.34, 1.0];
    let col_b1 = [0.24f32, 0.48, 0.94, 1.0];

    let rest_quad = [
        [-0.125f32, 0.125, 0.0, 1.0],
        [0.125, 0.125, 0.0, 1.0],
        [0.125, -0.125, 0.0, 1.0],
        [-0.125, 0.125, 0.0, 1.0],
        [0.125, -0.125, 0.0, 1.0],
        [-0.125, -0.125, 0.0, 1.0],
    ];

    let mut rest_floats = Vec::with_capacity((VERT_COUNT as usize) * 12);
    let mut expected_skinned_pos = Vec::with_capacity(VERT_COUNT as usize);
    for (col, w0, w1) in [
        (col_b0, 1.0f32, 0.0f32),
        (col_mix, 0.5f32, 0.5f32),
        (col_b1, 0.0f32, 1.0f32),
    ] {
        for p in rest_quad {
            rest_floats.extend_from_slice(&p);
            rest_floats.extend_from_slice(&col);
            rest_floats.extend_from_slice(&[w0, w1, 0.0, 0.0]);

            let dot4 = |r: [f32; 4]| r[0] * p[0] + r[1] * p[1] + r[2] * p[2] + r[3] * p[3];
            let p0 = [
                dot4(bone0_rows[0]),
                dot4(bone0_rows[1]),
                dot4(bone0_rows[2]),
            ];
            let p1 = [
                dot4(bone1_rows[0]),
                dot4(bone1_rows[1]),
                dot4(bone1_rows[2]),
            ];
            expected_skinned_pos.push([
                p0[0] * w0 + p1[0] * w1,
                p0[1] * w0 + p1[1] * w1,
                p0[2] * w0 + p1[2] * w1,
                1.0f32,
            ]);
        }
    }
    let rest_bytes = f32s_to_bytes(&rest_floats);

    let mut cb_bytes = Vec::with_capacity(256);
    for row in bone0_rows.iter().chain(bone1_rows.iter()) {
        for &v in row {
            cb_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    cb_bytes.extend_from_slice(&VERT_COUNT.to_le_bytes());
    cb_bytes.resize(256, 0u8);

    const BUF_REST_UP: u64 = 921_2001;
    const BUF_REST_GPU: u64 = 921_2002;
    const BUF_CB: u64 = 921_2003;
    const BUF_SKINNED_VB: u64 = 921_2004;
    const TEX_OUT: u64 = 921_2005;
    const BUF_RB_IMG: u64 = 921_2006;
    const BUF_RB_VB: u64 = 921_2007;

    const PSO_SKIN_CS: u64 = 921_2101;
    const PSO_SKIN_DRAW: u64 = 921_2102;

    let (skin_cs_spv, skin_cs_b) = compile_hlsl_stage(
        "entry921_t2_skin_cs.hlsl",
        GPU_SKINNING_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (draw_vs_spv, draw_vs_b) = compile_hlsl_stage(
        "entry921_t2_draw_vs.hlsl",
        SKINNED_DRAW_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (draw_ps_spv, draw_ps_b) = compile_hlsl_stage(
        "entry921_t2_draw_ps.hlsl",
        SKINNED_DRAW_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_skin_cb = find_binding(&skin_cs_b, &[0], 0);
    let b_skin_rest = find_binding(&skin_cs_b, &[2], 0);
    let b_skin_out = find_binding(&skin_cs_b, &[4], 0);

    let resources = [
        make_buffer_spec(BUF_REST_UP, rest_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_REST_GPU, rest_bytes.len() as u64, false, false),
        make_buffer_spec(BUF_CB, cb_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_SKINNED_VB, SKINNED_VB_BYTES as u64, false, false),
        make_tex2d_spec(TEX_OUT, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB_IMG, RB_IMG_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_VB, SKINNED_VB_BYTES as u64, false, true),
    ];

    let pso_skin_cs = D3d12ExecComputePsoSpec {
        id: PSO_SKIN_CS,
        cs_spirv: skin_cs_spv,
        bindings: skin_cs_b,
    };
    let pso_draw = base_gfx_pso(
        PSO_SKIN_DRAW,
        draw_vs_spv,
        Some(draw_ps_spv),
        merge_bindings(&[&draw_vs_b, &draw_ps_b]),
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

    let cmds = vec![
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_REST_GPU,
            dst_offset: 0,
            src_id: BUF_REST_UP,
            src_offset: 0,
            num_bytes: rest_bytes.len() as u64,
        },
        barrier_cmd(
            BUF_REST_GPU,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            BUF_SKINNED_VB,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Compute Pass 1: 2-bone GPU skinning into RWByteAddressBuffer
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_SKIN_CS,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_skin_cb.spirv_binding,
                    kind: b_skin_cb.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: BUF_CB,
                        offset: 0,
                        size: cb_bytes.len() as u64,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_skin_rest.spirv_binding,
                    kind: b_skin_rest.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_REST_GPU,
                        offset: 0,
                        size: rest_bytes.len() as u64,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_skin_out.spirv_binding,
                    kind: b_skin_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_SKINNED_VB,
                        offset: 0,
                        size: SKINNED_VB_BYTES as u64,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        // Explicit UNORDERED_ACCESS -> VERTEX_AND_CONSTANT_BUFFER barrier
        barrier_cmd(
            BUF_SKINNED_VB,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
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
        // Bind the compute-skinned RWByteAddressBuffer directly as a real Vertex Buffer
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_SKINNED_VB, 0, 32)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SKIN_DRAW,
            bindings: Vec::new(),
            vertex_count: VERT_COUNT,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Readback both skinned VB and rendered target
        barrier_cmd(
            BUF_SKINNED_VB,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_OUT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_RB_VB,
            dst_offset: 0,
            src_id: BUF_SKINNED_VB,
            src_offset: 0,
            num_bytes: SKINNED_VB_BYTES as u64,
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
                (BUF_REST_UP, rest_bytes.as_slice()),
                (BUF_CB, cb_bytes.as_slice()),
            ],
            &[(BUF_RB_VB, SKINNED_VB_BYTES), (BUF_RB_IMG, RB_IMG_BYTES)],
            &[pso_draw],
            &[pso_skin_cs],
            &cmds,
            None,
        )
        .expect("compute GPU skinning -> VB barrier -> draw batch failed");

    // Verify all 18 skinned vertices written into RWByteAddressBuffer
    let rb_vb = find_rb(&res.readback_buffers, BUF_RB_VB);
    let mut max_pos_err = 0.0f32;
    for (vid, exp_pos) in expected_skinned_pos.iter().enumerate() {
        let base = vid * 32;
        for c in 0..4 {
            let got = f32::from_le_bytes(rb_vb[base + c * 4..base + c * 4 + 4].try_into().unwrap());
            let err = (got - exp_pos[c]).abs();
            max_pos_err = max_pos_err.max(err);
            assert!(
                err <= 1e-5,
                "[entry921 t2] adapter=`{}` skinned vertex {vid} comp {c}: got={got} exp={}",
                caps.device_name,
                exp_pos[c],
            );
        }
    }

    // Verify all 4096 pixels match exact deformed screen positions
    let rb_img = find_rb(&res.readback_buffers, BUF_RB_IMG);
    let exp_b0 = [unorm8(col_b0[0]), unorm8(col_b0[1]), unorm8(col_b0[2]), 255];
    let exp_mix = [
        unorm8(col_mix[0]),
        unorm8(col_mix[1]),
        unorm8(col_mix[2]),
        255,
    ];
    let exp_b1 = [unorm8(col_b1[0]), unorm8(col_b1[1]), unorm8(col_b1[2]), 255];

    let mut max_diff = 0u8;
    for y in 0..H {
        for x in 0..W {
            let exp = if (10..22).contains(&x) && (12..20).contains(&y) {
                exp_b0
            } else if (27..37).contains(&x) && (27..37).contains(&y) {
                exp_mix
            } else if (44..52).contains(&x) && (42..54).contains(&y) {
                exp_b1
            } else {
                BG_RGBA
            };
            let got = read_rgba8(rb_img, PITCH, x, y);
            let d = max_rgba_diff(got, exp);
            max_diff = max_diff.max(d);
            assert!(
                d <= 1,
                "[entry921 t2] adapter=`{}` ({x},{y}) got={got:?} expected={exp:?} diff={d}",
                caps.device_name,
            );
        }
    }

    eprintln!(
        "[entry921 PASS] {label} on `{}`: verts={VERT_COUNT}/{VERT_COUNT}, max_pos_err={max_pos_err:.6}, pixels={}/{}, max_diff={max_diff}",
        caps.device_name,
        W * H,
        W * H,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            BUF_REST_UP,
            BUF_REST_GPU,
            BUF_CB,
            BUF_SKINNED_VB,
            TEX_OUT,
            BUF_RB_IMG,
            BUF_RB_VB,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: 4-Frame Subpixel-Jittered TAA Ping-Pong Accumulation + 3x3 Clamp
// ============================================================================

const TAA_GEOM_VS_HLSL: &str = r#"
cbuffer JitterCb : register(b0) {
    float2 jitter_ndc;
    float2 pad;
};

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
    o.pos = float4(inp.pos.xy + jitter_ndc, inp.pos.z, 1.0);
    o.col = inp.col;
    return o;
}
"#;

const TAA_GEOM_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

float4 main(PsIn inp) : SV_Target0 {
    return inp.col;
}
"#;

const TAA_RESOLVE_CS_HLSL: &str = r#"
cbuffer TaaParams : register(b0) {
    uint  frame_index;
    float blend_alpha;
    uint  width;
    uint  height;
};

Texture2D<float4>   gCurrent : register(t0);
Texture2D<float4>   gHistory : register(t1);
RWTexture2D<float4> gOutHist : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= width || gid.y >= height) {
        return;
    }
    int2 p = int2(gid.xy);
    float4 curr = gCurrent.Load(int3(p, 0));

    if (frame_index == 0u) {
        gOutHist[gid.xy] = curr;
        return;
    }

    // 3x3 neighborhood min/max AABB clamp
    float3 nb_min = curr.rgb;
    float3 nb_max = curr.rgb;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            int2 q = clamp(p + int2(dx, dy), int2(0, 0), int2(int(width) - 1, int(height) - 1));
            float3 s = gCurrent.Load(int3(q, 0)).rgb;
            nb_min = min(nb_min, s);
            nb_max = max(nb_max, s);
        }
    }

    float3 hist = gHistory.Load(int3(p, 0)).rgb;
    float3 clamped_hist = clamp(hist, nb_min, nb_max);
    float3 resolved = lerp(clamped_hist, curr.rgb, blend_alpha);
    gOutHist[gid.xy] = float4(resolved, 1.0);
}
"#;

#[test]
fn entry921_taa_4frame_jitter_pingpong_clamp_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "taa_4frame_jitter_pingpong_clamp";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (PITCH * H) as usize;

    let bg_col = [0.10f32, 0.14, 0.24, 1.0];
    let fg_col = [0.92f32, 0.80, 0.24, 1.0];
    let exp_bg = [unorm8(bg_col[0]), unorm8(bg_col[1]), unorm8(bg_col[2]), 255];
    let exp_fg = [unorm8(fg_col[0]), unorm8(fg_col[1]), unorm8(fg_col[2]), 255];

    // Large angled triangle with 3 non-axis-aligned slanted edges spanning the 64x64 viewport.
    let tri_verts: [[f32; 4]; 3] = [
        [-0.72, 0.62, 0.0, 1.0],
        [0.74, 0.18, 0.0, 1.0],
        [-0.18, -0.74, 0.0, 1.0],
    ];
    let mut vb_floats = Vec::with_capacity(3 * 8);
    for p in tri_verts {
        vb_floats.extend_from_slice(&p);
        vb_floats.extend_from_slice(&fg_col);
    }
    let vb_bytes = f32s_to_bytes(&vb_floats);

    // 4-frame centered Halton(2, 3) subpixel jitter offsets in pixel units
    let jitters_px: [(f32, f32); 4] = [
        (-0.25, -0.166_666_7),
        (0.25, 0.166_666_7),
        (-0.125, 0.333_333_3),
        (0.375, -0.333_333_3),
    ];

    const BUF_VB: u64 = 921_3001;
    const TEX_CURR: u64 = 921_3002;
    const TEX_HIST_A: u64 = 921_3003;
    const TEX_HIST_B: u64 = 921_3004;
    const BUF_RB_CURR: u64 = 921_3005;
    const BUF_RB_TAA: u64 = 921_3006;

    const PSO_GEOM: u64 = 921_3101;
    const PSO_TAA: u64 = 921_3102;

    let (geom_vs_spv, geom_vs_b) = compile_hlsl_stage(
        "entry921_t3_geom_vs.hlsl",
        TAA_GEOM_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (geom_ps_spv, geom_ps_b) = compile_hlsl_stage(
        "entry921_t3_geom_ps.hlsl",
        TAA_GEOM_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (taa_cs_spv, taa_cs_b) = compile_hlsl_stage(
        "entry921_t3_taa_cs.hlsl",
        TAA_RESOLVE_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );

    let b_vs_jitter = find_binding(&geom_vs_b, &[0], 0);
    let b_taa_cb = find_binding(&taa_cs_b, &[0], 0);
    let b_taa_curr = find_binding(&taa_cs_b, &[1], 0);
    let b_taa_hist = find_binding(&taa_cs_b, &[1], 1);
    let b_taa_out = find_binding(&taa_cs_b, &[10], 0);

    let resources = [
        make_buffer_spec(BUF_VB, vb_bytes.len() as u64, true, false),
        make_tex2d_spec(TEX_CURR, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(TEX_HIST_A, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(TEX_HIST_B, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB_CURR, RB_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_TAA, RB_BYTES as u64, false, true),
    ];

    let pso_geom = base_gfx_pso(
        PSO_GEOM,
        geom_vs_spv,
        Some(geom_ps_spv),
        merge_bindings(&[&geom_vs_b, &geom_ps_b]),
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

    let pso_taa = D3d12ExecComputePsoSpec {
        id: PSO_TAA,
        cs_spirv: taa_cs_spv,
        bindings: taa_cs_b,
    };

    let mut cmds = Vec::new();
    // Initialize HistoryB to clear color so frame 0's unused SRV read has valid layout.
    cmds.push(barrier_cmd(
        TEX_HIST_B,
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
    ));
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: TEX_HIST_B,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: bg_col,
        rects: Vec::new(),
    });
    cmds.push(barrier_cmd(
        TEX_HIST_B,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    ));

    for (frame_idx, &(jx_px, jy_px)) in jitters_px.iter().enumerate() {
        let jx_ndc = (jx_px * 2.0) / (W as f32);
        let jy_ndc = -(jy_px * 2.0) / (H as f32);

        let curr_before = if frame_idx == 0 {
            D3D12_RESOURCE_STATE_COMMON
        } else {
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
        };
        cmds.push(barrier_cmd(
            TEX_CURR,
            curr_before,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ));
        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: TEX_CURR,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_col,
            rects: Vec::new(),
        });
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_CURR, 0)],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::SetViewports(vec![[
            0.0, 0.0, W as f32, H as f32, 0.0, 1.0,
        ]]));
        cmds.push(D3d12ExecCommand::SetScissors(vec![[
            0, 0, W as i32, H as i32,
        ]]));
        cmds.push(D3d12ExecCommand::SetTopology(
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
        ));
        cmds.push(D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_VB, 0, 32)],
        });
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GEOM,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_vs_jitter.spirv_binding,
                kind: b_vs_jitter.kind,
                stages: SHADER_STAGE_VERTEX_BIT,
                payload: D3d12ExecResolvedBinding::InlineConstants {
                    words: vec![jx_ndc.to_bits(), jy_ndc.to_bits(), 0, 0],
                },
            }],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });

        // Ping-pong: even frames read HistoryB -> write HistoryA; odd frames read HistoryA -> write HistoryB.
        let (src_hist, dst_hist, dst_before) = if frame_idx % 2 == 0 {
            let db = if frame_idx == 0 {
                D3D12_RESOURCE_STATE_COMMON
            } else {
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
            };
            (TEX_HIST_B, TEX_HIST_A, db)
        } else {
            (
                TEX_HIST_A,
                TEX_HIST_B,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )
        };

        cmds.push(barrier_cmd(
            TEX_CURR,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ));
        if frame_idx > 0 {
            cmds.push(barrier_cmd(
                src_hist,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            ));
        }
        cmds.push(barrier_cmd(
            dst_hist,
            dst_before,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ));

        let blend_alpha: f32 = 0.25;
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_TAA,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_taa_cb.spirv_binding,
                    kind: b_taa_cb.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants {
                        words: vec![frame_idx as u32, blend_alpha.to_bits(), W, H],
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_taa_curr.spirv_binding,
                    kind: b_taa_curr.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_CURR, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_taa_hist.spirv_binding,
                    kind: b_taa_hist.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(src_hist, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_taa_out.spirv_binding,
                    kind: b_taa_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: dst_hist,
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
    }

    // Frame 3 (odd) wrote final resolved TAA output into TEX_HIST_B.
    cmds.push(barrier_cmd(
        TEX_CURR,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(barrier_cmd(
        TEX_HIST_B,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: BUF_RB_CURR,
        dst_offset: 0,
        row_pitch: PITCH,
        width: W,
        height: H,
        src_tex_id: TEX_CURR,
        src_mip: 0,
        src_array_slice: 0,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: BUF_RB_TAA,
        dst_offset: 0,
        row_pitch: PITCH,
        width: W,
        height: H,
        src_tex_id: TEX_HIST_B,
        src_mip: 0,
        src_array_slice: 0,
    });

    let res = exec
        .execute_batch(
            &resources,
            &[(BUF_VB, vb_bytes.as_slice())],
            &[(BUF_RB_CURR, RB_BYTES), (BUF_RB_TAA, RB_BYTES)],
            &[pso_geom],
            &[pso_taa],
            &cmds,
            None,
        )
        .expect("4-frame jittered TAA ping-pong batch failed");

    let rb_curr = find_rb(&res.readback_buffers, BUF_RB_CURR);
    let rb_taa = find_rb(&res.readback_buffers, BUF_RB_TAA);

    // 1. Single jittered frame (CurrentRTV) must be strictly binary (aliased).
    let mut curr_fg_count = 0u32;
    let mut curr_bg_count = 0u32;
    for y in 0..H {
        for x in 0..W {
            let p = read_rgba8(rb_curr, PITCH, x, y);
            let is_fg = max_rgba_diff(p, exp_fg) <= 1;
            let is_bg = max_rgba_diff(p, exp_bg) <= 1;
            assert!(
                is_fg || is_bg,
                "[entry921 t3] CurrentRTV ({x},{y}) expected binary fg/bg, got {p:?}"
            );
            if is_fg {
                curr_fg_count += 1;
            } else {
                curr_bg_count += 1;
            }
        }
    }
    assert!(
        curr_fg_count > 500 && curr_bg_count > 1000,
        "unexpected triangle coverage: fg={curr_fg_count} bg={curr_bg_count}"
    );

    // 2. 4-frame TAA output (HistoryB) must have:
    //    - Crisp stable interior (center of triangle == exp_fg) and exterior (corners == exp_bg)
    //    - Smooth antialiased intermediate edge pixels strictly between bg and fg
    //    - Zero overshoot outside [min(bg, fg), max(bg, fg)] (3x3 neighborhood clamp invariant)
    let mut taa_fg_count = 0u32;
    let mut taa_bg_count = 0u32;
    let mut taa_aa_edge_count = 0u32;
    for y in 0..H {
        for x in 0..W {
            let p = read_rgba8(rb_taa, PITCH, x, y);
            // Clamp check: every channel must remain within [min(bg, fg) - 1, max(bg, fg) + 1]
            for ch in 0..3 {
                let lo = exp_bg[ch].min(exp_fg[ch]).saturating_sub(1);
                let hi = exp_bg[ch].max(exp_fg[ch]).saturating_add(1);
                assert!(
                    p[ch] >= lo && p[ch] <= hi,
                    "[entry921 t3] TAA overshoot at ({x},{y}) ch={ch}: got={} range=[{lo},{hi}]",
                    p[ch]
                );
            }
            if max_rgba_diff(p, exp_fg) <= 2 {
                taa_fg_count += 1;
            } else if max_rgba_diff(p, exp_bg) <= 2 {
                taa_bg_count += 1;
            } else {
                // Intermediate antialiased edge pixel: red channel strictly between bg and fg,
                // and must be within the 3x3 edge neighborhood of CurrentRTV.
                assert!(
                    p[0] > exp_bg[0] + 10 && p[0] < exp_fg[0] - 10,
                    "[entry921 t3] unexpected intermediate TAA pixel at ({x},{y}): {p:?}"
                );
                let mut has_edge_neighbor = false;
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let nx = (x as i32 + dx).clamp(0, (W - 1) as i32) as u32;
                        let ny = (y as i32 + dy).clamp(0, (H - 1) as i32) as u32;
                        let q = read_rgba8(rb_curr, PITCH, nx, ny);
                        let p0 = read_rgba8(rb_curr, PITCH, x, y);
                        if max_rgba_diff(q, p0) > 20 {
                            has_edge_neighbor = true;
                        }
                    }
                }
                assert!(
                    has_edge_neighbor,
                    "[entry921 t3] ghosting outside 3x3 edge neighborhood at ({x},{y}): taa={p:?}"
                );
                taa_aa_edge_count += 1;
            }
        }
    }

    // Verify crisp interior centroid (x=28, y=28) and exterior corner (x=4, y=4)
    let px_interior = read_rgba8(rb_taa, PITCH, 28, 28);
    let px_exterior = read_rgba8(rb_taa, PITCH, 4, 4);
    assert!(
        max_rgba_diff(px_interior, exp_fg) <= 2,
        "[entry921 t3] interior not crisp: got={px_interior:?} exp={exp_fg:?}"
    );
    assert!(
        max_rgba_diff(px_exterior, exp_bg) <= 2,
        "[entry921 t3] exterior not crisp: got={px_exterior:?} exp={exp_bg:?}"
    );
    assert!(
        taa_aa_edge_count >= 25,
        "[entry921 t3] expected >= 25 antialiased edge pixels, got {taa_aa_edge_count}"
    );

    eprintln!(
        "[entry921 PASS] {label} on `{}`: taa_fg={taa_fg_count}, taa_bg={taa_bg_count}, aa_edge_px={taa_aa_edge_count}, interior={px_interior:?}, exterior={px_exterior:?}",
        caps.device_name,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            BUF_VB,
            TEX_CURR,
            TEX_HIST_A,
            TEX_HIST_B,
            BUF_RB_CURR,
            BUF_RB_TAA,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: Single-Heap 8-Material SetGraphicsRootDescriptorTable Offset Mosaic
// ============================================================================

const MOSAIC_MAT_VS_HLSL: &str = r#"
cbuffer MaterialCb : register(b0) {
    float4 tile_rect_ndc; // (x0, y0, x1, y1)
    float4 tint_mul;
    float4 tint_add;
};

struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

static const float2 QUAD_UV[6] = {
    float2(0.0, 0.0),
    float2(1.0, 0.0),
    float2(1.0, 1.0),
    float2(0.0, 0.0),
    float2(1.0, 1.0),
    float2(0.0, 1.0)
};

VsOut main(uint vid : SV_VertexID) {
    float2 uv = QUAD_UV[vid];
    float x = lerp(tile_rect_ndc.x, tile_rect_ndc.z, uv.x);
    float y = lerp(tile_rect_ndc.y, tile_rect_ndc.w, uv.y);
    VsOut o;
    o.pos = float4(x, y, 0.0, 1.0);
    o.uv = uv;
    return o;
}
"#;

const MOSAIC_MAT_PS_HLSL: &str = r#"
cbuffer MaterialCb : register(b0) {
    float4 tile_rect_ndc;
    float4 tint_mul;
    float4 tint_add;
};

Texture2D<float4> gAlbedo : register(t0);
SamplerState      gPoint  : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 main(PsIn inp) : SV_Target0 {
    float3 tex = gAlbedo.SampleLevel(gPoint, inp.uv, 0.0).rgb;
    float3 col = saturate(tex * tint_mul.rgb + tint_add.rgb);
    return float4(col, 1.0);
}
"#;

/// Models ONE shader-visible `D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV` heap containing
/// contiguous SRV/CBV descriptors addressed by GPU descriptor handle offsets for
/// `SetGraphicsRootDescriptorTable`.
struct ShaderVisibleCbvSrvUavHeap {
    gpu_base_handle: u64,
    increment_bytes: u64,
    descriptors: Vec<D3d12ExecResolvedBinding>,
}

impl ShaderVisibleCbvSrvUavHeap {
    fn new(gpu_base_handle: u64, increment_bytes: u64, capacity: usize) -> Self {
        Self {
            gpu_base_handle,
            increment_bytes,
            descriptors: Vec::with_capacity(capacity),
        }
    }

    fn push_descriptor(&mut self, binding: D3d12ExecResolvedBinding) -> u64 {
        let index = self.descriptors.len() as u64;
        self.descriptors.push(binding);
        self.gpu_base_handle + index * self.increment_bytes
    }

    fn descriptor_at_gpu_handle(
        &self,
        gpu_handle: u64,
        table_offset: u64,
    ) -> D3d12ExecResolvedBinding {
        assert!(gpu_handle >= self.gpu_base_handle);
        let byte_off = gpu_handle - self.gpu_base_handle;
        assert_eq!(byte_off % self.increment_bytes, 0);
        let idx = (byte_off / self.increment_bytes + table_offset) as usize;
        self.descriptors[idx].clone()
    }
}

#[test]
fn entry921_single_heap_8material_desc_table_mosaic_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "single_heap_8material_desc_table_mosaic";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const TILE_W: u32 = 16; // 4 columns
    const TILE_H: u32 = 32; // 2 rows -> 8 tiles covering all 64x64 pixels
    const TEX_DIM: u32 = 16;
    const TEX_PITCH: u32 = aligned_pitch(TEX_DIM * 4);
    const TEX_UPLOAD_BYTES: usize = (TEX_PITCH * TEX_DIM) as usize;
    const OUT_PITCH: u32 = aligned_pitch(W * 4);
    const OUT_RB_BYTES: usize = (OUT_PITCH * H) as usize;

    // 8 distinct materials: each has a unique texture color + unique CBV tint_mul & tint_add
    struct MatDef {
        tex_rgba: [u8; 4],
        tint_mul: [f32; 3],
        tint_add: [f32; 3],
    }

    let materials: [MatDef; 8] = [
        MatDef {
            tex_rgba: [220, 40, 40, 255],
            tint_mul: [1.00, 0.80, 0.80],
            tint_add: [0.04, 0.02, 0.00],
        },
        MatDef {
            tex_rgba: [40, 210, 60, 255],
            tint_mul: [0.75, 1.00, 0.85],
            tint_add: [0.00, 0.05, 0.02],
        },
        MatDef {
            tex_rgba: [40, 90, 230, 255],
            tint_mul: [0.80, 0.90, 1.00],
            tint_add: [0.02, 0.00, 0.04],
        },
        MatDef {
            tex_rgba: [235, 200, 30, 255],
            tint_mul: [0.95, 0.92, 0.70],
            tint_add: [0.03, 0.02, 0.04],
        },
        MatDef {
            tex_rgba: [215, 50, 205, 255],
            tint_mul: [0.90, 0.85, 0.95],
            tint_add: [0.05, 0.04, 0.00],
        },
        MatDef {
            tex_rgba: [35, 205, 215, 255],
            tint_mul: [0.85, 0.95, 0.92],
            tint_add: [0.04, 0.00, 0.05],
        },
        MatDef {
            tex_rgba: [235, 125, 35, 255],
            tint_mul: [0.96, 0.88, 0.80],
            tint_add: [0.02, 0.04, 0.06],
        },
        MatDef {
            tex_rgba: [155, 210, 85, 255],
            tint_mul: [0.88, 0.94, 0.90],
            tint_add: [0.06, 0.02, 0.08],
        },
    ];

    // Build 8 texture upload payloads and 1 shared 2048-byte CBV buffer (8 x 256-byte slices)
    let mut tex_uploads: Vec<Vec<u8>> = Vec::with_capacity(8);
    let mut cbv_all = vec![0u8; 8 * 256];
    let mut expected_tile_rgba = [[0u8; 4]; 8];

    for (i, mat) in materials.iter().enumerate() {
        let mut buf = vec![0u8; TEX_UPLOAD_BYTES];
        for y in 0..TEX_DIM {
            for x in 0..TEX_DIM {
                let off = (y * TEX_PITCH + x * 4) as usize;
                buf[off..off + 4].copy_from_slice(&mat.tex_rgba);
            }
        }
        tex_uploads.push(buf);

        let col_idx = (i as u32) % 4;
        let row_idx = (i as u32) / 4;
        let x0 = col_idx * TILE_W;
        let x1 = x0 + TILE_W;
        let y0 = row_idx * TILE_H;
        let y1 = y0 + TILE_H;

        let nx0 = (x0 as f32 / W as f32) * 2.0 - 1.0;
        let nx1 = (x1 as f32 / W as f32) * 2.0 - 1.0;
        let ny0 = 1.0 - (y0 as f32 / H as f32) * 2.0;
        let ny1 = 1.0 - (y1 as f32 / H as f32) * 2.0;

        let cb_floats = [
            nx0,
            ny0,
            nx1,
            ny1,
            mat.tint_mul[0],
            mat.tint_mul[1],
            mat.tint_mul[2],
            1.0,
            mat.tint_add[0],
            mat.tint_add[1],
            mat.tint_add[2],
            0.0,
        ];
        let slice_bytes = f32s_to_bytes(&cb_floats);
        cbv_all[i * 256..i * 256 + slice_bytes.len()].copy_from_slice(&slice_bytes);

        expected_tile_rgba[i] = [
            unorm8((mat.tex_rgba[0] as f32 / 255.0) * mat.tint_mul[0] + mat.tint_add[0]),
            unorm8((mat.tex_rgba[1] as f32 / 255.0) * mat.tint_mul[1] + mat.tint_add[1]),
            unorm8((mat.tex_rgba[2] as f32 / 255.0) * mat.tint_mul[2] + mat.tint_add[2]),
            255,
        ];
    }

    // Confirm all 8 expected tile colors are mutually distinct (>= 25 channel delta)
    for i in 0..8 {
        for j in (i + 1)..8 {
            assert!(
                max_rgba_diff(expected_tile_rgba[i], expected_tile_rgba[j]) >= 25,
                "materials {i} and {j} are not sufficiently distinct"
            );
        }
    }

    const TEX_MAT_BASE: u64 = 921_4001; // 921_4001..=921_4008
    const BUF_TEX_UP_BASE: u64 = 921_4011; // 921_4011..=921_4018
    const BUF_CBV_ALL: u64 = 921_4020;
    const TEX_MOSAIC: u64 = 921_4021;
    const BUF_RB_OUT: u64 = 921_4022;
    const PSO_MOSAIC: u64 = 921_4101;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry921_t4_mosaic_vs.hlsl",
        MOSAIC_MAT_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry921_t4_mosaic_ps.hlsl",
        MOSAIC_MAT_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_vs_cb = find_binding(&vs_b, &[0], 0);
    let b_ps_cb = find_binding(&ps_b, &[0], 0);
    let b_ps_tex = find_binding(&ps_b, &[1], 0);
    let b_ps_samp = find_binding(&ps_b, &[3], 0);

    let mut resources = Vec::with_capacity(19);
    let mut all_res_ids = Vec::with_capacity(19);
    for i in 0..8u64 {
        resources.push(make_tex2d_spec(
            TEX_MAT_BASE + i,
            TEX_DIM,
            TEX_DIM,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ));
        resources.push(make_buffer_spec(
            BUF_TEX_UP_BASE + i,
            TEX_UPLOAD_BYTES as u64,
            true,
            false,
        ));
        all_res_ids.push(TEX_MAT_BASE + i);
        all_res_ids.push(BUF_TEX_UP_BASE + i);
    }
    resources.push(make_buffer_spec(
        BUF_CBV_ALL,
        cbv_all.len() as u64,
        true,
        false,
    ));
    resources.push(make_tex2d_spec(
        TEX_MOSAIC,
        W,
        H,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
        true,
    ));
    resources.push(make_buffer_spec(
        BUF_RB_OUT,
        OUT_RB_BYTES as u64,
        false,
        true,
    ));
    all_res_ids.extend_from_slice(&[BUF_CBV_ALL, TEX_MOSAIC, BUF_RB_OUT]);

    // Populate ONE shader-visible CBV_SRV_UAV descriptor heap with 8 (SRV, CBV) material tables.
    let mut cbv_srv_uav_heap = ShaderVisibleCbvSrvUavHeap::new(0x0000_0100_0000_0000, 32, 16);
    let mut mat_table_gpu_handles = [0u64; 8];
    for (i, handle_slot) in mat_table_gpu_handles.iter_mut().enumerate() {
        let srv_handle = cbv_srv_uav_heap.push_descriptor(
            D3d12ExecResolvedBinding::texture_srv_2d(TEX_MAT_BASE + i as u64, 0, 1),
        );
        let _cbv_handle =
            cbv_srv_uav_heap.push_descriptor(D3d12ExecResolvedBinding::UniformBuffer {
                resource_id: BUF_CBV_ALL,
                offset: (i as u64) * 256,
                size: 256,
            });
        *handle_slot = srv_handle;
    }
    assert_eq!(cbv_srv_uav_heap.descriptors.len(), 16);

    let pso_mosaic = base_gfx_pso(
        PSO_MOSAIC,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        Vec::new(),
        Vec::new(),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );

    let mut cmds = Vec::new();
    // Upload all 8 distinct textures and transition them to PIXEL_SHADER_RESOURCE
    for i in 0..8u64 {
        cmds.push(barrier_cmd(
            TEX_MAT_BASE + i,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ));
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_MAT_BASE + i,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: BUF_TEX_UP_BASE + i,
            src_offset: 0,
            row_pitch: TEX_PITCH,
            width: TEX_DIM,
            height: TEX_DIM,
            depth: 1,
        });
        cmds.push(barrier_cmd(
            TEX_MAT_BASE + i,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ));
    }

    cmds.push(barrier_cmd(
        TEX_MOSAIC,
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
    ));
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: TEX_MOSAIC,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 0.0, 0.0, 1.0],
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(TEX_MOSAIC, 0)],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0, 0.0, W as f32, H as f32, 0.0, 1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0, 0, W as i32, H as i32,
    ]]));
    cmds.push(D3d12ExecCommand::SetTopology(
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
    ));

    // Issue 8 draws switching SetGraphicsRootDescriptorTable GPU handle offset per draw
    for &gpu_handle in &mat_table_gpu_handles {
        let srv_binding = cbv_srv_uav_heap.descriptor_at_gpu_handle(gpu_handle, 0);
        let cbv_binding = cbv_srv_uav_heap.descriptor_at_gpu_handle(gpu_handle, 1);
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_MOSAIC,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_vs_cb.spirv_binding,
                    kind: b_vs_cb.kind,
                    stages: SHADER_STAGE_VERTEX_BIT,
                    payload: cbv_binding.clone(),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_ps_cb.spirv_binding,
                    kind: b_ps_cb.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: cbv_binding,
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_ps_tex.spirv_binding,
                    kind: b_ps_tex.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: srv_binding,
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_ps_samp.spirv_binding,
                    kind: b_ps_samp.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: point_clamp_sampler(),
                },
            ],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
    }

    cmds.push(barrier_cmd(
        TEX_MOSAIC,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: BUF_RB_OUT,
        dst_offset: 0,
        row_pitch: OUT_PITCH,
        width: W,
        height: H,
        src_tex_id: TEX_MOSAIC,
        src_mip: 0,
        src_array_slice: 0,
    });

    let mut uploads: Vec<(u64, &[u8])> = Vec::with_capacity(9);
    for (i, buf) in tex_uploads.iter().enumerate() {
        uploads.push((BUF_TEX_UP_BASE + i as u64, buf.as_slice()));
    }
    uploads.push((BUF_CBV_ALL, cbv_all.as_slice()));

    let res = exec
        .execute_batch(
            &resources,
            &uploads,
            &[(BUF_RB_OUT, OUT_RB_BYTES)],
            &[pso_mosaic],
            &[],
            &cmds,
            None,
        )
        .expect("single-heap 8-material descriptor-table mosaic batch failed");

    let rb = find_rb(&res.readback_buffers, BUF_RB_OUT);
    let mut max_diff = 0u8;
    for y in 0..H {
        for x in 0..W {
            let tile_col = x / TILE_W;
            let tile_row = y / TILE_H;
            let tile_idx = (tile_row * 4 + tile_col) as usize;
            let exp = expected_tile_rgba[tile_idx];
            let got = read_rgba8(rb, OUT_PITCH, x, y);
            let d = max_rgba_diff(got, exp);
            max_diff = max_diff.max(d);
            assert!(
                d <= 1,
                "[entry921 t4] adapter=`{}` tile={tile_idx} ({x},{y}) got={got:?} expected={exp:?} diff={d}",
                caps.device_name,
            );
        }
    }

    // Explicitly verify seam boundaries have zero cross-tile bleed
    for seam_x in [15u32, 31, 47] {
        let left = read_rgba8(rb, OUT_PITCH, seam_x, 16);
        let right = read_rgba8(rb, OUT_PITCH, seam_x + 1, 16);
        assert!(
            max_rgba_diff(left, right) >= 25,
            "[entry921 t4] vertical seam bleed at x={seam_x}: left={left:?} right={right:?}"
        );
    }
    for col in 0..4u32 {
        let cx = col * TILE_W + 8;
        let top = read_rgba8(rb, OUT_PITCH, cx, 31);
        let bot = read_rgba8(rb, OUT_PITCH, cx, 32);
        assert!(
            max_rgba_diff(top, bot) >= 25,
            "[entry921 t4] horizontal seam bleed at x={cx}: top={top:?} bot={bot:?}"
        );
    }

    eprintln!(
        "[entry921 PASS] {label} on `{}`: 8/8 distinct tiles verified ({}/{} pixels), max_diff={max_diff}, zero cross-tile bleed",
        caps.device_name,
        W * H,
        W * H,
    );

    cleanup_and_check_leaks(&mut exec, &all_res_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
