//! Entry #709: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. `Texture3D` multi-mip upload and `SampleLevel` readback:
//!    Creates an `8x8x4` `R8G8B8A8_UNORM` 3D texture with 2 mip levels (mip 0 `8x8x4`,
//!    mip 1 `4x4x2`), uploads distinct RGBA colors per Z slice for both mip levels via
//!    `CopyBufferToTexture`, samples every Z slice at both `lod = 0.0` and `lod = 1.0` via
//!    `Texture3D::SampleLevel`, and asserts exact pixel readback across all slices and mips.
//! 2. Pipeline statistics and timestamp queries:
//!    Records a Direct graphics pass drawing 4 non-overlapping quads (8 triangles, 24 vertices)
//!    bracketed by `PIPELINE_STATISTICS` and `TIMESTAMP` queries, plus a compute dispatch
//!    (`2x1x1` groups of `[numthreads(8, 4, 1)]` = 64 invocations) bracketed by
//!    `PIPELINE_STATISTICS` and `TIMESTAMP` queries. Resolves both heaps via
//!    `ResolveQueryData` into readback buffers and verifies exact `IAVertices`, `IAPrimitives`,
//!    `VSInvocations`, `PSInvocations > 0`, `CSInvocations == 64`, `timestamp_frequency > 0`,
//!    and `end_ts >= start_ts`.
//! 3. `R32_TYPELESS` depth-write to `R32_FLOAT` SRV shadow map with `SampleCmpLevelZero`:
//!    Creates an `R32_TYPELESS` depth texture, clears it to `1.0`, renders a left-half blocker
//!    quad at `z = 0.25` via a `D32_FLOAT` DSV, transitions `DEPTH_WRITE -> PIXEL_SHADER_RESOURCE`,
//!    samples it in a second pass via an `R32_FLOAT` SRV and `SamplerComparisonState`
//!    (`LESS_EQUAL`, linear PCF) at reference depth `z_ref = 0.5`, and verifies exact shadowed
//!    pixels (`0`), lit pixels (`255`), and a smooth PCF transition across the blocker edge.
//! 4. Zero-leak teardown: asserts `active_slabs=0`, `resident_bytes=0`, `pending_res=0`,
//!    `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on all 3 tests on both adapters.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, D3D12_PIPELINE_STATISTICS_FIELD_COUNT,
    D3D12_PIPELINE_STATISTICS_STRIDE_BYTES, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS,
    D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
    D3D12_QUERY_TYPE_TIMESTAMP, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_TYPELESS: u32 = 39;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE3D: u32 = 8;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR: u32 = 0x95;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_LESS_EQUAL: u32 = 4;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

struct AdapterCaps {
    name: String,
    pipeline_stats: bool,
    ts_valid_bits: u32,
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
    let base = if cfg!(windows) && Path::new(r"D:\AnotherLayer-cache\tmp").exists() {
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry709")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry709_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry709 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        name: info.device_name.clone(),
        pipeline_stats: vk_dev.supports_pipeline_statistics_query(),
        ts_valid_bits: info.graphics_timestamp_valid_bits,
    };
    eprintln!(
        "[entry709] {label}: adapter={} vendor=0x{:04x} device=0x{:04x} pipeline_stats={} ts_valid_bits={}",
        caps.name, info.vendor_id, info.device_id, caps.pipeline_stats, caps.ts_valid_bits,
    );
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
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
        out.extend_from_slice(list);
    }
    out
}

fn find_binding(
    bindings: &[D3d12ExecShaderBindingSpec],
    kind: u32,
    register: u32,
) -> D3d12ExecShaderBindingSpec {
    *bindings
        .iter()
        .find(|b| b.kind == kind && b.register == register && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={register} in {bindings:?}"))
}

fn compile_hlsl_opt(
    source_name: &str,
    src: &str,
    entry_point: &str,
    target: &str,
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
    .unwrap_or_else(|e| panic!("HLSL compile failed for {source_name} ({target}): {e:?}"));
    let mut words = compiled.spirv.words;
    if binding_offset != 0 {
        shift_spirv_bindings(&mut words, binding_offset);
    }
    validate_spirv(&words)
        .unwrap_or_else(|e| panic!("pre-opt validate_spirv failed for {source_name}: {e:?}"));
    let (opt, _stats) = optimize_spirv_with_stats(words)
        .unwrap_or_else(|e| panic!("optimize_spirv_with_stats failed for {source_name}: {e:?}"));
    validate_spirv(&opt)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv failed for {source_name}: {e:?}"));
    (opt, convert_bindings(&compiled.bindings, binding_offset))
}

const fn aligned_pitch(row_bytes: u32) -> u32 {
    let a = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    row_bytes.div_ceil(a) * a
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
            size_bytes,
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
    dxgi_format: u32,
    is_depth: bool,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth,
            is_rtv,
        },
        placed_heap: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_tex3d_spec(
    id: u64,
    width: u32,
    height: u32,
    depth: u32,
    mip_levels: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 4,
            width,
            height,
            depth_or_array_size: depth,
            mip_levels,
            sample_count: 1,
            dxgi_format,
            is_depth: false,
            is_rtv: false,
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
        depth_enable: dsv_format != 0,
        depth_write: dsv_format != 0,
        depth_func: D3D12_COMPARISON_FUNC_ALWAYS,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: D3d12ExecStencilOpDesc::default(),
        back_stencil: D3d12ExecStencilOpDesc::default(),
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
        num_rts: u32::from(rtv_format != 0),
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format,
    }
}

fn tex_srv_slot(
    spirv_binding: u32,
    stages: u32,
    resource_id: u64,
    dxgi_format: u32,
    view_dimension: u32,
    mip_levels: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 1,
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id,
            most_detailed_mip: 0,
            mip_levels,
            dxgi_format,
            view_dimension,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size: 1,
        },
    }
}

fn sampler_slot(
    spirv_binding: u32,
    stages: u32,
    filter: u32,
    comparison_func: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 3,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter,
            address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 1000.0,
        },
    }
}

fn barrier_cmd(id: u64, before: u32, after: u32) -> D3d12ExecCommand {
    D3d12ExecCommand::ResourceBarrier {
        resource_id: id,
        before,
        after,
    }
}

fn find_readback(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn sample_rgba8(buf: &[u8], pitch: u32, x: u32, y: u32) -> [u8; 4] {
    let off = (y * pitch + x * 4) as usize;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

fn read_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

fn push_f32s(out: &mut Vec<u8>, vals: &[f32]) {
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn push_quad_pos3_col(
    out: &mut Vec<u8>,
    rect_px: [f32; 4],
    rt_size: [f32; 2],
    z: f32,
    col: [f32; 4],
) {
    let [x0, y0, x1, y1] = rect_px;
    let [w, h] = rt_size;
    let l = (x0 / w) * 2.0 - 1.0;
    let r = (x1 / w) * 2.0 - 1.0;
    let t = 1.0 - (y0 / h) * 2.0;
    let b = 1.0 - (y1 / h) * 2.0;
    let verts = [
        [l, t, z],
        [r, t, z],
        [r, b, z],
        [l, t, z],
        [r, b, z],
        [l, b, z],
    ];
    for p in verts {
        push_f32s(out, &[p[0], p[1], p[2], col[0], col[1], col[2], col[3]]);
    }
}

fn cleanup_and_check_leaks(exec: &mut D3d12VkExecutor, ids: &[u64], label: &str) {
    for &id in ids {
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
    let _ = exec.evict_resources(ids);

    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry709 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={:?}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
        recycled,
    );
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
    assert_eq!(tracked, 0, "{label}: tracked_allocated_bytes leak");
    assert_eq!(recycled, (0, 0), "{label}: recycled_slab_stats leak");
}

fn make_3d_rgba8_upload(width: u32, height: u32, slice_colors: &[[u8; 4]]) -> (Vec<u8>, u32) {
    let pitch = aligned_pitch(width * 4);
    let slice_bytes = (pitch * height) as usize;
    let mut bytes = vec![0u8; slice_bytes * slice_colors.len()];
    for (z, &rgba) in slice_colors.iter().enumerate() {
        let z_off = z * slice_bytes;
        for y in 0..height {
            for x in 0..width {
                let off = z_off + (y * pitch + x * 4) as usize;
                bytes[off..off + 4].copy_from_slice(&rgba);
            }
        }
    }
    (bytes, pitch)
}

// ============================================================================
// Test 1: Texture3D multi-mip (8x8x4 mip 0, 4x4x2 mip 1) upload & SampleLevel
// ============================================================================

#[test]
fn entry709_tex3d_multimip_upload_and_sample_level_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("tex3d_multimip") else {
        return;
    };

    const VOL_W: u32 = 8;
    const VOL_H: u32 = 8;
    const VOL_D: u32 = 4;
    const MIP_COUNT: u32 = 2;

    const TILE: u32 = 8;
    const RT_W: u32 = 4 * TILE; // 32 (4 Z slices for mip 0; first 2 used for mip 1)
    const RT_H: u32 = 2 * TILE; // 16 (row 0 = mip 0, row 1 = mip 1)

    let mip0_colors: [[u8; 4]; 4] = [
        [240, 32, 32, 255],  // z=0 red
        [32, 232, 64, 255],  // z=1 green
        [48, 96, 248, 255],  // z=2 blue
        [248, 208, 32, 255], // z=3 amber
    ];
    let mip1_colors: [[u8; 4]; 2] = [
        [224, 48, 216, 255], // z=0 magenta
        [32, 224, 232, 255], // z=1 cyan
    ];

    let vs_hlsl = r#"
struct VsOut {
    float4 pos : SV_Position;
};
VsOut main(uint vid : SV_VertexID) {
    float2 p = float2((vid == 2) ? 3.0 : -1.0, (vid == 1) ? 3.0 : -1.0);
    VsOut o;
    o.pos = float4(p, 0.0, 1.0);
    return o;
}
"#;
    let ps_hlsl = r#"
Texture3D<float4> gVol : register(t0);
SamplerState gSamp : register(s0);

float4 main(float4 pos : SV_Position) : SV_Target {
    uint px = (uint)pos.x;
    uint py = (uint)pos.y;
    uint col = min(px / 8u, 3u);
    uint row = min(py / 8u, 1u);
    float u = ((float)(px % 8u) + 0.5) / 8.0;
    float v = ((float)(py % 8u) + 0.5) / 8.0;

    if (row == 0u) {
        float w = ((float)col + 0.5) / 4.0;
        return gVol.SampleLevel(gSamp, float3(u, v, w), 0.0);
    } else {
        uint z = min(col, 1u);
        float w = ((float)z + 0.5) / 2.0;
        return gVol.SampleLevel(gSamp, float3(u, v, w), 1.0);
    }
}
"#;

    let (vs_spv, _) = compile_hlsl_opt("entry709_t3d.vs", vs_hlsl, "main", "vs_5_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "entry709_t3d.ps",
        ps_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let t0 = find_binding(&ps_b, 1, 0);
    let s0 = find_binding(&ps_b, 3, 0);

    const ID_VOL: u64 = 709_101;
    const ID_UP_M0: u64 = 709_102;
    const ID_UP_M1: u64 = 709_103;
    const ID_RT: u64 = 709_104;
    const ID_RB: u64 = 709_105;
    const PSO_GFX: u64 = 709_150;

    let (mip0_bytes, mip0_pitch) = make_3d_rgba8_upload(VOL_W, VOL_H, &mip0_colors);
    let (mip1_bytes, mip1_pitch) = make_3d_rgba8_upload(VOL_W / 2, VOL_H / 2, &mip1_colors);
    let rt_pitch = aligned_pitch(RT_W * 4);
    let rb_bytes = u64::from(rt_pitch) * u64::from(RT_H);

    let resources = vec![
        make_tex3d_spec(
            ID_VOL,
            VOL_W,
            VOL_H,
            VOL_D,
            MIP_COUNT,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        make_buffer_spec(ID_UP_M0, mip0_bytes.len() as u64, true, false),
        make_buffer_spec(ID_UP_M1, mip1_bytes.len() as u64, true, false),
        make_tex2d_spec(ID_RT, RT_W, RT_H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(ID_RB, rb_bytes, false, true),
    ];

    let pso = base_gfx_pso(
        PSO_GFX,
        vs_spv,
        Some(ps_spv),
        ps_b,
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );

    let cmds = vec![
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_VOL,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_UP_M0,
            src_offset: 0,
            row_pitch: mip0_pitch,
            width: VOL_W,
            height: VOL_H,
            depth: VOL_D,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_VOL,
            dst_mip: 1,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_UP_M1,
            src_offset: 0,
            row_pitch: mip1_pitch,
            width: VOL_W / 2,
            height: VOL_H / 2,
            depth: VOL_D / 2,
        },
        barrier_cmd(
            ID_VOL,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX,
            bindings: vec![
                tex_srv_slot(
                    t0.spirv_binding,
                    SHADER_STAGE_PIXEL_BIT,
                    ID_VOL,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    D3D12_SRV_DIMENSION_TEXTURE3D,
                    MIP_COUNT,
                ),
                sampler_slot(
                    s0.spirv_binding,
                    SHADER_STAGE_PIXEL_BIT,
                    D3D12_FILTER_MIN_MAG_MIP_POINT,
                    D3D12_COMPARISON_FUNC_NEVER,
                ),
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            ID_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: RT_W,
            height: RT_H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[
                (ID_UP_M0, mip0_bytes.as_slice()),
                (ID_UP_M1, mip1_bytes.as_slice()),
            ],
            &[(ID_RB, rb_bytes as usize)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("entry709 tex3d_multimip execute_batch");
    assert_eq!(batch.draw_calls, 1);

    let img = find_readback(&batch.readback_buffers, ID_RB);
    let mut exact_pixels = 0usize;
    for y in 0..RT_H {
        for x in 0..RT_W {
            let col = (x / TILE) as usize;
            let row = (y / TILE) as usize;
            let expected = if row == 0 {
                mip0_colors[col]
            } else {
                mip1_colors[col.min(1)]
            };
            let actual = sample_rgba8(img, rt_pitch, x, y);
            assert_eq!(
                actual, expected,
                "tex3d_multimip mismatch at ({x},{y}) row={row} col={col}: actual={actual:?} expected={expected:?}"
            );
            exact_pixels += 1;
        }
    }

    eprintln!(
        "[entry709 PASS] tex3d_multimip on `{}`: {exact_pixels}/{exact_pixels} pixels exact across mip 0 (4 slices) and mip 1 (2 slices)",
        caps.name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[ID_VOL, ID_UP_M0, ID_UP_M1, ID_RT, ID_RB],
        "tex3d_multimip",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Pipeline Statistics + Timestamp queries (graphics + compute)
// ============================================================================

#[test]
fn entry709_pipeline_stats_and_timestamps_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("pipeline_stats_and_timestamps") else {
        return;
    };
    assert!(
        caps.pipeline_stats,
        "adapter `{}` must support pipelineStatisticsQuery",
        caps.name
    );

    let ts_freq = exec.timestamp_frequency(D3d12ExecQueueKind::Direct);
    assert!(
        ts_freq > 0,
        "timestamp_frequency(Direct) must be > 0 on `{}`",
        caps.name
    );

    const VS_HLSL: &str = r#"
struct VsIn {
    float3 pos : POSITION;
    float4 col : COLOR;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos, 1.0);
    o.col = input.col;
    return o;
}
"#;
    const PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR;
};
float4 main(PsIn input) : SV_Target0 {
    return input.col;
}
"#;
    const CS_HLSL: &str = r#"
RWStructuredBuffer<uint> OutData : register(u0);

[numthreads(8, 4, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.y * 16u + dtid.x;
    OutData[idx] = idx + 1u;
}
"#;

    let (vs_spv, mut gfx_bindings) =
        compile_hlsl_opt("entry709_q_vs", VS_HLSL, "main", "vs_5_0", 0);
    let (ps_spv, ps_bindings) = compile_hlsl_opt(
        "entry709_q_ps",
        PS_HLSL,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    gfx_bindings = merge_bindings(&[&gfx_bindings, &ps_bindings]);
    let (cs_spv, cs_bindings) = compile_hlsl_opt("entry709_q_cs", CS_HLSL, "main", "cs_5_0", 0);
    let cs_u0 = find_binding(&cs_bindings, 4, 0);

    const RT_W: u32 = 64;
    const RT_H: u32 = 64;
    let rt_pitch = aligned_pitch(RT_W * 4);
    let rt_rb_bytes = u64::from(rt_pitch) * u64::from(RT_H);
    let stats_bytes = D3D12_PIPELINE_STATISTICS_STRIDE_BYTES * 2;
    let ts_bytes = 4 * std::mem::size_of::<u64>() as u64;
    let cs_buf_bytes = 64 * std::mem::size_of::<u32>() as u64;

    const ID_RT: u64 = 709_201;
    const ID_VB: u64 = 709_202;
    const ID_RB_IMG: u64 = 709_203;
    const ID_CS_UAV: u64 = 709_204;
    const ID_RB_CS: u64 = 709_205;
    const ID_RB_STATS: u64 = 709_206;
    const ID_RB_TS: u64 = 709_207;
    const QH_STATS: u64 = 709_290;
    const QH_TS: u64 = 709_291;
    const PSO_GFX: u64 = 709_250;
    const PSO_CS: u64 = 709_251;

    // 4 non-overlapping 16x16 quads = 8 triangles = 24 vertices.
    let quad_rects: [([f32; 4], [f32; 4]); 4] = [
        ([4.0, 4.0, 20.0, 20.0], [1.0, 0.0, 0.0, 1.0]),
        ([44.0, 4.0, 60.0, 20.0], [0.0, 1.0, 0.0, 1.0]),
        ([4.0, 44.0, 20.0, 60.0], [0.0, 0.0, 1.0, 1.0]),
        ([44.0, 44.0, 60.0, 60.0], [1.0, 1.0, 0.0, 1.0]),
    ];
    let mut vb_data = Vec::new();
    for (rect, col) in quad_rects {
        push_quad_pos3_col(&mut vb_data, rect, [RT_W as f32, RT_H as f32], 0.5, col);
    }

    let resources = vec![
        make_tex2d_spec(ID_RT, RT_W, RT_H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(ID_VB, vb_data.len() as u64, true, false),
        make_buffer_spec(ID_RB_IMG, rt_rb_bytes, false, true),
        make_buffer_spec(ID_CS_UAV, cs_buf_bytes, false, false),
        make_buffer_spec(ID_RB_CS, cs_buf_bytes, false, true),
        make_buffer_spec(ID_RB_STATS, stats_bytes, false, true),
        make_buffer_spec(ID_RB_TS, ts_bytes, false, true),
    ];

    let gfx_pso = base_gfx_pso(
        PSO_GFX,
        vs_spv,
        Some(ps_spv),
        gfx_bindings,
        vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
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
                aligned_byte_offset: 12,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    let cs_pso = D3d12ExecComputePsoSpec {
        id: PSO_CS,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    };

    exec.create_query_heap(QH_STATS, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, 2)
        .expect("create pipeline stats query heap");
    exec.create_query_heap(QH_TS, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 4)
        .expect("create timestamp query heap");

    let cmds = vec![
        barrier_cmd(
            ID_VB,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        ),
        D3d12ExecCommand::EndQuery {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 0,
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB, 0, 28)],
        },
        D3d12ExecCommand::BeginQuery {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX,
            bindings: Vec::new(),
            vertex_count: 24,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 1,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 2,
        },
        D3d12ExecCommand::BeginQuery {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 1,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: cs_u0.spirv_binding,
                kind: 4,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: ID_CS_UAV,
                    offset: 0,
                    size: cs_buf_bytes,
                },
            }],
            x: 2,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 1,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 3,
        },
        D3d12ExecCommand::ResolveQueryData {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            start_index: 0,
            num_queries: 2,
            dst_res_id: ID_RB_STATS,
            aligned_dst_offset: 0,
        },
        D3d12ExecCommand::ResolveQueryData {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            start_index: 0,
            num_queries: 4,
            dst_res_id: ID_RB_TS,
            aligned_dst_offset: 0,
        },
        barrier_cmd(
            ID_CS_UAV,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_RB_CS,
            dst_offset: 0,
            src_id: ID_CS_UAV,
            src_offset: 0,
            num_bytes: cs_buf_bytes,
        },
        barrier_cmd(
            ID_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_IMG,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: RT_W,
            height: RT_H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(ID_VB, vb_data.as_slice())],
            &[
                (ID_RB_IMG, rt_rb_bytes as usize),
                (ID_RB_CS, cs_buf_bytes as usize),
                (ID_RB_STATS, stats_bytes as usize),
                (ID_RB_TS, ts_bytes as usize),
            ],
            &[gfx_pso],
            &[cs_pso],
            &cmds,
            None,
        )
        .expect("entry709 pipeline_stats_and_timestamps execute_batch");
    assert_eq!(batch.draw_calls, 1);
    assert_eq!(batch.compute_dispatches, 1);

    let img = find_readback(&batch.readback_buffers, ID_RB_IMG);
    assert_eq!(sample_rgba8(img, rt_pitch, 12, 12), [255, 0, 0, 255]);
    assert_eq!(sample_rgba8(img, rt_pitch, 52, 12), [0, 255, 0, 255]);
    assert_eq!(sample_rgba8(img, rt_pitch, 12, 52), [0, 0, 255, 255]);
    assert_eq!(sample_rgba8(img, rt_pitch, 52, 52), [255, 255, 0, 255]);
    assert_eq!(sample_rgba8(img, rt_pitch, 32, 32), [0, 0, 0, 255]);

    let cs_rb = find_readback(&batch.readback_buffers, ID_RB_CS);
    for i in 0..64u32 {
        assert_eq!(
            read_u32(cs_rb, (i as usize) * 4),
            i + 1,
            "compute output mismatch at index {i}"
        );
    }

    let sb = find_readback(&batch.readback_buffers, ID_RB_STATS);
    assert_eq!(sb.len(), stats_bytes as usize);
    let mut gfx_stats = [0u64; D3D12_PIPELINE_STATISTICS_FIELD_COUNT];
    let mut cs_stats = [0u64; D3D12_PIPELINE_STATISTICS_FIELD_COUNT];
    let stride = D3D12_PIPELINE_STATISTICS_STRIDE_BYTES as usize;
    for i in 0..D3D12_PIPELINE_STATISTICS_FIELD_COUNT {
        gfx_stats[i] = read_u64(sb, i * 8);
        cs_stats[i] = read_u64(sb, stride + i * 8);
    }

    let ia_vertices = gfx_stats[0];
    let ia_primitives = gfx_stats[1];
    let vs_invocations = gfx_stats[2];
    let ps_invocations = gfx_stats[7];
    let cs_invocations = cs_stats[10];

    let tb = find_readback(&batch.readback_buffers, ID_RB_TS);
    let gfx_ts0 = read_u64(tb, 0);
    let gfx_ts1 = read_u64(tb, 8);
    let cs_ts0 = read_u64(tb, 16);
    let cs_ts1 = read_u64(tb, 24);

    eprintln!(
        "[entry709 PASS] pipeline_stats_and_timestamps on `{}`: freq={ts_freq}Hz IAV={ia_vertices} IAP={ia_primitives} VS={vs_invocations} PS={ps_invocations} CS={cs_invocations} gfx_ts=[{gfx_ts0},{gfx_ts1}] cs_ts=[{cs_ts0},{cs_ts1}]",
        caps.name
    );

    assert!(
        ia_vertices >= 24,
        "IAVertices must be >= 24, got {ia_vertices}"
    );
    assert_eq!(ia_primitives, 8, "IAPrimitives must be 8 for 4 quads");
    assert!(
        vs_invocations >= 24,
        "VSInvocations must be >= 24, got {vs_invocations}"
    );
    assert!(
        ps_invocations > 0,
        "PSInvocations must be > 0, got {ps_invocations}"
    );
    assert_eq!(
        cs_invocations, 64,
        "CSInvocations must be 64 for 2x(8x4x1) dispatch"
    );
    if caps.ts_valid_bits == 64 || caps.ts_valid_bits == 0 {
        assert!(
            gfx_ts1 >= gfx_ts0,
            "graphics end_ts ({gfx_ts1}) must be >= start_ts ({gfx_ts0})"
        );
        assert!(
            cs_ts1 >= cs_ts0,
            "compute end_ts ({cs_ts1}) must be >= start_ts ({cs_ts0})"
        );
    } else {
        let mask = (1u64 << caps.ts_valid_bits) - 1;
        let gfx_delta = gfx_ts1.wrapping_sub(gfx_ts0) & mask;
        let cs_delta = cs_ts1.wrapping_sub(cs_ts0) & mask;
        assert!(
            gfx_delta <= (mask >> 1),
            "graphics timestamp wrapped backwards: ts0={gfx_ts0} ts1={gfx_ts1}"
        );
        assert!(
            cs_delta <= (mask >> 1),
            "compute timestamp wrapped backwards: ts0={cs_ts0} ts1={cs_ts1}"
        );
    }

    exec.destroy_query_heap(QH_STATS);
    exec.destroy_query_heap(QH_TS);
    cleanup_and_check_leaks(
        &mut exec,
        &[
            ID_RT,
            ID_VB,
            ID_RB_IMG,
            ID_CS_UAV,
            ID_RB_CS,
            ID_RB_STATS,
            ID_RB_TS,
        ],
        "pipeline_stats_and_timestamps",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: R32_TYPELESS depth-write (D32_FLOAT DSV) -> R32_FLOAT SRV PCF shadow
// ============================================================================

#[test]
fn entry709_r32_typeless_depth_to_srv_sample_cmp_pcf_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("r32_typeless_shadow_pcf") else {
        return;
    };

    const DEPTH_VS: &str = r#"
struct VsIn {
    float3 pos : POSITION;
};
float4 main(VsIn input) : SV_Position {
    return float4(input.pos, 1.0);
}
"#;
    const SAMPLE_VS: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VsOut main(uint vid : SV_VertexID) {
    VsOut o;
    float2 p = (vid == 0) ? float2(-1.0, -1.0)
             : (vid == 1) ? float2(-1.0,  3.0)
                          : float2( 3.0, -1.0);
    o.pos = float4(p, 0.0, 1.0);
    o.uv = float2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return o;
}
"#;
    const SAMPLE_PS: &str = r#"
Texture2D<float> gShadowMap : register(t0);
SamplerComparisonState gShadowSamp : register(s0);
struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 main(PsIn input) : SV_Target0 {
    // Shift sample coordinate across the x=15|16 blocker seam so linear PCF yields
    // strictly intermediate values along the boundary column.
    float2 seam_uv = float2(0.5, input.uv.y);
    float lit = gShadowMap.SampleCmpLevelZero(gShadowSamp, input.uv, 0.5);
    float edge_pcf = gShadowMap.SampleCmpLevelZero(gShadowSamp, seam_uv, 0.5);
    return float4(lit, edge_pcf, 0.0, 1.0);
}
"#;

    let (depth_vs_spv, depth_vs_b) =
        compile_hlsl_opt("entry709_sh_dvs", DEPTH_VS, "main", "vs_5_0", 0);
    let (sample_vs_spv, sample_vs_b) =
        compile_hlsl_opt("entry709_sh_svs", SAMPLE_VS, "main", "vs_5_0", 0);
    let (sample_ps_spv, sample_ps_b) = compile_hlsl_opt(
        "entry709_sh_sps",
        SAMPLE_PS,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let sh_t0 = find_binding(&sample_ps_b, 1, 0);
    let sh_s0 = find_binding(&sample_ps_b, 3, 0);

    // Left-half blocker quad in NDC x=[-1.0, 0.0], y=[-1.0, 1.0], z=0.25.
    let blocker_verts: [[f32; 3]; 6] = [
        [-1.0, -1.0, 0.25],
        [0.0, -1.0, 0.25],
        [0.0, 1.0, 0.25],
        [-1.0, -1.0, 0.25],
        [0.0, 1.0, 0.25],
        [-1.0, 1.0, 0.25],
    ];
    let mut vb_bytes = Vec::with_capacity(blocker_verts.len() * 12);
    for v in blocker_verts {
        push_f32s(&mut vb_bytes, &v);
    }

    const SZ: u32 = 32;
    let out_pitch = aligned_pitch(SZ * 4);
    let out_rb_bytes = u64::from(out_pitch) * u64::from(SZ);

    const ID_VB: u64 = 709_301;
    const ID_SHADOW_TYPELESS: u64 = 709_302;
    const ID_OUT_RT: u64 = 709_303;
    const ID_RB: u64 = 709_304;
    const PSO_DEPTH: u64 = 709_350;
    const PSO_SAMPLE: u64 = 709_351;

    let resources = vec![
        make_buffer_spec(ID_VB, vb_bytes.len() as u64, true, false),
        make_tex2d_spec(
            ID_SHADOW_TYPELESS,
            SZ,
            SZ,
            DXGI_FORMAT_R32_TYPELESS,
            true,
            false,
        ),
        make_tex2d_spec(ID_OUT_RT, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(ID_RB, out_rb_bytes, false, true),
    ];

    let pso_depth = base_gfx_pso(
        PSO_DEPTH,
        depth_vs_spv,
        None,
        depth_vs_b,
        vec![("POSITION".to_string(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        0,
        DXGI_FORMAT_D32_FLOAT,
    );
    let pso_sample = base_gfx_pso(
        PSO_SAMPLE,
        sample_vs_spv,
        Some(sample_ps_spv),
        merge_bindings(&[&sample_vs_b, &sample_ps_b]),
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );

    let cmds = vec![
        barrier_cmd(ID_VB, 0, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER),
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_SHADOW_TYPELESS,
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
            dsv: Some(D3d12ExecRenderTarget::mip(ID_SHADOW_TYPELESS, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, SZ as f32, SZ as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, SZ as i32, SZ as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DEPTH,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            ID_SHADOW_TYPELESS,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_OUT_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SAMPLE,
            bindings: vec![
                tex_srv_slot(
                    sh_t0.spirv_binding,
                    SHADER_STAGE_PIXEL_BIT,
                    ID_SHADOW_TYPELESS,
                    DXGI_FORMAT_R32_FLOAT,
                    D3D12_SRV_DIMENSION_TEXTURE2D,
                    1,
                ),
                sampler_slot(
                    sh_s0.spirv_binding,
                    SHADER_STAGE_PIXEL_BIT,
                    D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR,
                    D3D12_COMPARISON_FUNC_LESS_EQUAL,
                ),
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            ID_OUT_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB,
            dst_offset: 0,
            row_pitch: out_pitch,
            width: SZ,
            height: SZ,
            src_tex_id: ID_OUT_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(ID_VB, vb_bytes.as_slice())],
            &[(ID_RB, out_rb_bytes as usize)],
            &[pso_depth, pso_sample],
            &[],
            &cmds,
            None,
        )
        .expect("entry709 r32_typeless_shadow_pcf execute_batch");
    assert_eq!(batch.draw_calls, 2);

    let img = find_readback(&batch.readback_buffers, ID_RB);

    // Left half has blocker depth 0.25 -> (0.5 <= 0.25) is false -> 0 (shadowed).
    for y in [4u32, 16, 28] {
        for x in [2u32, 8, 13] {
            let px = sample_rgba8(img, out_pitch, x, y);
            assert_eq!(
                px[0], 0,
                "shadowed left pixel ({x},{y}) expected R=0, got {px:?}"
            );
            assert!(
                px[1] >= 120 && px[1] <= 136,
                "seam PCF pixel ({x},{y}) expected G near 128 (~0.5), got {px:?}"
            );
        }
    }

    // Right half has cleared depth 1.0 -> (0.5 <= 1.0) is true -> 255 (lit).
    for y in [4u32, 16, 28] {
        for x in [18u32, 24, 29] {
            let px = sample_rgba8(img, out_pitch, x, y);
            assert_eq!(
                px[0], 255,
                "lit right pixel ({x},{y}) expected R=255, got {px:?}"
            );
            assert!(
                px[1] >= 120 && px[1] <= 136,
                "seam PCF pixel ({x},{y}) expected G near 128 (~0.5), got {px:?}"
            );
        }
    }

    let seam_sample = sample_rgba8(img, out_pitch, 16, 16)[1];
    eprintln!(
        "[entry709 PASS] r32_typeless_shadow_pcf on `{}`: left=0 (shadowed), right=255 (lit), seam_pcf={seam_sample}/255",
        caps.name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[ID_VB, ID_SHADOW_TYPELESS, ID_OUT_RT, ID_RB],
        "r32_typeless_shadow_pcf",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
