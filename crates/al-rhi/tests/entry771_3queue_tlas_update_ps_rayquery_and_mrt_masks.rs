//! Entry #771: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. 3-Queue Async DMA Copy -> Compute -> Graphics Split-Timeline Pipeline:
//!    - Across 4 pipelined waves targeting 4 quadrants of a `64x64` `R8G8B8A8_UNORM` RT:
//!      * Copy queue (`D3d12ExecQueueKind::Copy`) uploads raw unit-quad vertex/color buffers and
//!        per-wave transform parameters via `CopyBufferRegion` and signals `FENCE_COPY_TO_CMP`.
//!      * Async Compute queue (`D3d12ExecQueueKind::Compute`) waits on `FENCE_COPY_TO_CMP`,
//!        transforms vertices into quadrant clip-space vertex buffers (`XFORM_VB`) and synthesizes
//!        a `16x16` procedural 2D texture (`PROC_TEX`), then signals `FENCE_CMP_TO_GFX`.
//!      * Direct Graphics queue (`D3d12ExecQueueKind::Direct`) waits on `FENCE_CMP_TO_GFX`,
//!        binds the compute-transformed vertex buffer and procedural 2D texture, draws the
//!        transformed geometry, and signals `FENCE_GFX_DONE`.
//!    - Verifies all `4096/4096` pixels bit-exact across all 3 queue families.
//! 2. Dynamic TLAS Update Across Frames + Pixel-Shader Inline `RayQuery` Hard Shadows:
//!    - Builds a floor receiver BLAS and a 3D occluder box BLAS, plus an updatable TLAS
//!      (`ALLOW_UPDATE | PREFER_FAST_TRACE`).
//!    - Frame 0: places the occluder box over the left half of the floor (`x=[4..28), y=[8..56)`),
//!      renders the floor with a `ps_6_5` pixel shader shooting inline `RayQuery` shadow rays
//!      toward a directional light (`+Z`), verifying exact left-half shadow / right-half lit.
//!    - Frame 1: updates the TLAS in place (`PERFORM_UPDATE`) moving the occluder box to the right
//!      half (`x=[36..60), y=[8..56)`), re-renders with the same pixel shader, and verifies the
//!      exact `4096/4096` pixel flip (left lit, right shadowed) with zero TLAS/scratch leaks.
//! 3. Large Dynamic CBV Ring (> 64 KiB offsets, 256B aligned) + `OMSetBlendFactor` + Independent
//!    Per-RT Color Write Masks (`0x1`/`0x2`/`0x4`/`0x8` across 4 MRTs) + Partial-Rect DSV Clears:
//!    - Allocates a 128 KiB (512 x 256B) upload CBV ring, populates slots at offsets `0`,
//!      `65_536` (64 KiB), `98_304` (96 KiB), and `130_816` (127.75 KiB) with distinct per-MRT
//!      colors and poisons all other slots.
//!    - Pre-fills 4 `64x64` `R8G8B8A8_UNORM` MRTs with sentinel colors, full-clears `D24_UNORM_S8_UINT`
//!      to `(depth=0.25, stencil=0x11)`, then issues a partial-rect `ClearDsv` on 4 inner rects to
//!      `(depth=0.90, stencil=0x5A)`.
//!    - Draws 4 quadrants with `depth_func=LESS` (`z=0.5`), `stencil_func=EQUAL` (`ref=0x5A`),
//!      `BLEND_FACTOR` / `INV_BLEND_FACTOR` blending, and independent per-RT color write masks
//!      (`RT0=R`, `RT1=G`, `RT2=B`, `RT3=A`), verifying all `16_384/16_384` pixels (`65_536`
//!      channels) bit-exact.
//! 4. Zero-Leak Teardown: asserts `active_slabs=0`, `resident_bytes=0`, `pending_res=0`,
//!    `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on all 3 tests on both adapters.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecRtAsInputs, D3d12ExecRtGeomSpec,
    D3d12ExecRtTriangleGeomSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc,
    D3d12VkExecutor, D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE, D3D12_RT_AS_BUILD_FLAG_PERFORM_UPDATE,
    D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE, PS_SPIRV_BINDING_OFFSET,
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
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D24_UNORM_S8_UINT: u32 = 45;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_BLEND_FACTOR: u32 = 14;
const D3D12_BLEND_INV_BLEND_FACTOR: u32 = 15;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_RED: u8 = 0x1;
const D3D12_COLOR_WRITE_ENABLE_GREEN: u8 = 0x2;
const D3D12_COLOR_WRITE_ENABLE_BLUE: u8 = 0x4;
const D3D12_COLOR_WRITE_ENABLE_ALPHA: u8 = 0x8;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_EQUAL: u32 = 3;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_CLEAR_FLAG_DEPTH_STENCIL: u8 = 3;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

struct AdapterCaps {
    device_name: String,
    ray_tracing_supported: bool,
    independent_blend_supported: bool,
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry771")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry771_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry771 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        ray_tracing_supported: vk_dev.supports_hardware_ray_query(),
        independent_blend_supported: vk_dev.supports_independent_blend(),
    };
    eprintln!(
        "[entry771] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} ray_query={} independent_blend={}",
        caps.device_name,
        info.vendor_id,
        info.device_id,
        caps.ray_tracing_supported,
        caps.independent_blend_supported,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry771 skip] {label}: executor init failed ({e:?})");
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

fn compile_hlsl(
    source_name: &str,
    source: &str,
    entry: &str,
    target: &str,
    shift_offset: u32,
) -> (Vec<u32>, Vec<D3d12ExecShaderBindingSpec>) {
    let compiled = compile_hlsl_to_spirv(
        source,
        &HlslCompileOptions {
            source_name,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("compile_hlsl({source_name}/{entry}/{target}) failed: {e:?}"));
    let mut words = compiled.spirv.words;
    if shift_offset != 0 {
        shift_spirv_bindings(&mut words, shift_offset);
    }
    validate_spirv(&words)
        .unwrap_or_else(|e| panic!("pre-opt validate_spirv({source_name}/{target}) failed: {e:?}"));
    let (opt_words, _) = optimize_spirv_with_stats(words)
        .unwrap_or_else(|e| panic!("optimize_spirv({source_name}/{target}) failed: {e:?}"));
    validate_spirv(&opt_words).unwrap_or_else(|e| {
        panic!("post-opt validate_spirv({source_name}/{target}) failed: {e:?}")
    });
    let bindings = convert_bindings(&compiled.bindings, shift_offset);
    (opt_words, bindings)
}

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, register: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == register && b.space == 0)
        .map(|b| b.spirv_binding)
        .unwrap_or_else(|| {
            panic!("missing shader binding kind={kind} register={register} in {bindings:?}")
        })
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

fn base_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spirv),
        bindings,
        vs_inputs: Vec::new(),
        input_elements: Vec::new(),
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: false,
        depth_write: false,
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
        num_rts: if rtv_format != 0 { 1 } else { 0 },
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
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
        max_lod: 16.0,
    }
}

fn find_rb(rbs: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    rbs.iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, bytes)| bytes.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn read_rgba8(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * pitch + x as usize * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn assert_zero_leak_teardown(exec: &mut D3d12VkExecutor, res_ids: &[u64], label: &str) {
    for &id in res_ids {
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
    let _ = exec.evict_resources(res_ids);

    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry771 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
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
}

// ============================================================================
// Test 1: 3-Queue Async DMA Copy -> Compute -> Graphics Split-Timeline Pipeline
// ============================================================================

#[test]
fn entry771_3queue_async_dma_compute_graphics_split_timeline_gpu_e2e() {
    let _lock = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("3queue_timeline") else {
        return;
    };

    const WAVES: u64 = 4;
    const FENCE_COPY_TO_CMP: u64 = 771_101;
    const FENCE_CMP_TO_GFX: u64 = 771_102;
    const FENCE_GFX_DONE: u64 = 771_103;

    const UP_VB_BASE: u64 = 771_110;
    const UP_PARAM_BASE: u64 = 771_120;
    const RAW_VB_BASE: u64 = 771_130;
    const PARAM_BUF_BASE: u64 = 771_140;
    const XFORM_VB_BASE: u64 = 771_150;
    const PROC_TEX_BASE: u64 = 771_160;
    const RT_ID: u64 = 771_180;
    const RB_ID: u64 = 771_181;

    // Compute Shader 1: transforms unit-quad vertices (pos_uv, color) into quadrant clip-space
    // and applies per-wave color bias, writing a real vertex buffer consumed by the Graphics queue.
    const XFORM_CS_HLSL: &str = r#"
struct RawVertex {
    float4 pos_uv;
    float4 color;
};

struct WaveParams {
    float4 rect_xform;  // (x_bias, y_top, x_scale, y_scale)
    float4 color_bias;  // added to vertex RGB (exact multiples of 2/255)
    uint4 tex_params;   // (wave_idx, 0, 0, 0)
};

StructuredBuffer<RawVertex> g_raw_vb : register(t0);
StructuredBuffer<WaveParams> g_params : register(t1);
RWStructuredBuffer<RawVertex> g_xform_vb : register(u0);

[numthreads(6, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint i = dtid.x;
    if (i >= 6u) {
        return;
    }
    RawVertex v = g_raw_vb[i];
    WaveParams p = g_params[0];
    float ux = v.pos_uv.x;
    float uy = v.pos_uv.y;
    float ndc_x = p.rect_xform.x + ux * p.rect_xform.z;
    float ndc_y = p.rect_xform.y - uy * p.rect_xform.w;
    RawVertex out_v;
    out_v.pos_uv = float4(ndc_x, ndc_y, ux, uy);
    out_v.color = float4(v.color.rgb + p.color_bias.rgb, 1.0f);
    g_xform_vb[i] = out_v;
}
"#;

    // Compute Shader 2: synthesizes a 16x16 procedural 2D checkerboard/gradient texture per wave.
    const PROCTEX_CS_HLSL: &str = r#"
struct WaveParams {
    float4 rect_xform;
    float4 color_bias;
    uint4 tex_params;
};

StructuredBuffer<WaveParams> g_params : register(t0);
RWTexture2D<float4> g_proc_tex : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint tx = dtid.x;
    uint ty = dtid.y;
    if (tx >= 16u || ty >= 16u) {
        return;
    }
    uint w = g_params[0].tex_params.x;
    uint checker = ((tx >> 2u) ^ (ty >> 2u)) & 1u;
    uint r_u8 = (checker == 0u) ? (40u + w * 20u + tx * 4u) : (160u + w * 16u - tx * 4u);
    uint g_u8 = 30u + w * 24u + ty * 6u;
    uint b_u8 = (checker == 0u) ? (60u + w * 30u) : (180u - w * 20u);
    g_proc_tex[uint2(tx, ty)] = float4(
        (float)r_u8 / 255.0f,
        (float)g_u8 / 255.0f,
        (float)b_u8 / 255.0f,
        1.0f
    );
}
"#;

    // Graphics Vertex Shader: consumes the compute-transformed vertex buffer via Input Assembler.
    const GFX_VS_HLSL: &str = r#"
struct VsIn {
    float2 pos : POSITION;
    float2 uv : TEXCOORD0;
    float4 color : COLOR0;
};

struct VsOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
    float4 color : COLOR0;
};

VsOut main(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos, 0.0f, 1.0f);
    o.uv = input.uv;
    o.color = input.color;
    return o;
}
"#;

    // Graphics Pixel Shader: samples the compute-synthesized procedural 2D texture and combines
    // with the transformed vertex color (exact average of two even u8 channels).
    const GFX_PS_HLSL: &str = r#"
Texture2D<float4> g_proc_tex : register(t0);
SamplerState g_samp : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
    float4 color : COLOR0;
};

float4 main(PsIn input) : SV_Target0 {
    float4 tex = g_proc_tex.SampleLevel(g_samp, input.uv, 0.0f);
    float3 combined = tex.rgb * 0.5f + input.color.rgb * 0.5f;
    return float4(combined, 1.0f);
}
"#;

    let (xform_cs_spv, xform_cs_bindings) =
        compile_hlsl("entry771_xform_cs", XFORM_CS_HLSL, "main", "cs_5_0", 0);
    let (proctex_cs_spv, proctex_cs_bindings) =
        compile_hlsl("entry771_proctex_cs", PROCTEX_CS_HLSL, "main", "cs_5_0", 0);
    let (gfx_vs_spv, _) = compile_hlsl("entry771_3q_vs", GFX_VS_HLSL, "main", "vs_5_0", 0);
    let (gfx_ps_spv, gfx_ps_bindings) = compile_hlsl(
        "entry771_3q_ps",
        GFX_PS_HLSL,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let xform_raw_slot = find_binding(&xform_cs_bindings, 2, 0);
    let xform_param_slot = find_binding(&xform_cs_bindings, 2, 1);
    let xform_out_slot = find_binding(&xform_cs_bindings, 4, 0);

    let proctex_param_slot = find_binding(&proctex_cs_bindings, 2, 0);
    let proctex_uav_slot = find_binding(&proctex_cs_bindings, 10, 0);

    let ps_tex_slot = find_binding(&gfx_ps_bindings, 1, 0);
    let ps_samp_slot = find_binding(&gfx_ps_bindings, 3, 0);

    let xform_pso = D3d12ExecComputePsoSpec {
        id: 771_010,
        cs_spirv: xform_cs_spv,
        bindings: xform_cs_bindings,
    };
    let proctex_pso = D3d12ExecComputePsoSpec {
        id: 771_011,
        cs_spirv: proctex_cs_spv,
        bindings: proctex_cs_bindings,
    };

    let mut gfx_pso = base_gfx_pso(
        771_012,
        gfx_vs_spv,
        gfx_ps_spv,
        gfx_ps_bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    gfx_pso.vs_inputs = vec![
        ("POSITION".to_string(), 0, 0),
        ("TEXCOORD".to_string(), 0, 1),
        ("COLOR".to_string(), 0, 2),
    ];
    gfx_pso.input_elements = vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "TEXCOORD".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 8,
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
    ];

    let rt_w = 64u32;
    let rt_h = 64u32;
    let pitch = aligned_pitch(rt_w * 4);
    let rb_bytes = (pitch * rt_h) as usize;

    let mut resources = Vec::new();
    let mut all_ids = Vec::new();
    for w in 0..WAVES {
        resources.push(make_buffer_spec(UP_VB_BASE + w, 256, true, false));
        resources.push(make_buffer_spec(UP_PARAM_BASE + w, 256, true, false));
        resources.push(make_buffer_spec(RAW_VB_BASE + w, 256, false, false));
        resources.push(make_buffer_spec(PARAM_BUF_BASE + w, 256, false, false));
        resources.push(make_buffer_spec(XFORM_VB_BASE + w, 256, false, false));
        resources.push(make_tex2d_spec(
            PROC_TEX_BASE + w,
            16,
            16,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ));
        all_ids.extend_from_slice(&[
            UP_VB_BASE + w,
            UP_PARAM_BASE + w,
            RAW_VB_BASE + w,
            PARAM_BUF_BASE + w,
            XFORM_VB_BASE + w,
            PROC_TEX_BASE + w,
        ]);
    }
    resources.push(make_tex2d_spec(
        RT_ID,
        rt_w,
        rt_h,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
        true,
    ));
    resources.push(make_buffer_spec(RB_ID, rb_bytes as u64, false, true));
    all_ids.extend_from_slice(&[RT_ID, RB_ID]);

    exec.create_fence(FENCE_COPY_TO_CMP, 0)
        .expect("create FENCE_COPY_TO_CMP");
    exec.create_fence(FENCE_CMP_TO_GFX, 0)
        .expect("create FENCE_CMP_TO_GFX");
    exec.create_fence(FENCE_GFX_DONE, 0)
        .expect("create FENCE_GFX_DONE");

    // Pre-create resources, pipelines, and clear RT synchronously.
    let init_cmds = vec![D3d12ExecCommand::ClearRtv {
        resource_id: RT_ID,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 0.0, 0.0, 1.0],
        rects: Vec::new(),
    }];
    exec.execute_batch(
        &resources,
        &[],
        &[],
        std::slice::from_ref(&gfx_pso),
        &[xform_pso.clone(), proctex_pso.clone()],
        &init_cmds,
        None,
    )
    .expect("initialize 3-queue resources");

    // Unit-quad 6 vertices (2 triangles covering [0,1]x[0,1]).
    let quad_uvs: [[f32; 2]; 6] = [
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
    ];
    // Per-wave even-integer base colors and compute-added biases so (tex + vcol) / 2 is exact.
    let base_cols: [[u8; 3]; 4] = [[20, 40, 60], [60, 20, 100], [100, 80, 20], [40, 120, 80]];
    let bias_cols: [[u8; 3]; 4] = [[20, 30, 10], [40, 50, 20], [10, 40, 60], [60, 20, 40]];

    for w in 0..WAVES {
        let wi = w as usize;
        let step = w + 1;
        let qx = (w % 2) as f32;
        let qy = (w / 2) as f32;

        // Pack 6 RawVertex structs (32 bytes each = 192 bytes).
        let mut vb_bytes = Vec::with_capacity(6 * 32);
        let bc = base_cols[wi];
        for [ux, uy] in quad_uvs {
            for f in [
                ux,
                uy,
                0.0f32,
                1.0f32,
                f32::from(bc[0]) / 255.0,
                f32::from(bc[1]) / 255.0,
                f32::from(bc[2]) / 255.0,
                1.0f32,
            ] {
                vb_bytes.extend_from_slice(&f.to_le_bytes());
            }
        }

        // Pack WaveParams struct (48 bytes).
        let bi = bias_cols[wi];
        let mut param_bytes = Vec::with_capacity(48);
        for f in [
            -1.0f32 + qx, // x_bias: -1.0 (left) or 0.0 (right)
            1.0f32 - qy,  // y_top: +1.0 (top) or 0.0 (bottom)
            1.0f32,       // x_scale
            1.0f32,       // y_scale
            f32::from(bi[0]) / 255.0,
            f32::from(bi[1]) / 255.0,
            f32::from(bi[2]) / 255.0,
            0.0f32,
        ] {
            param_bytes.extend_from_slice(&f.to_le_bytes());
        }
        for u in [w as u32, 0u32, 0u32, 0u32] {
            param_bytes.extend_from_slice(&u.to_le_bytes());
        }

        // Stage 1: Copy queue uploads source VB + WaveParams and signals FENCE_COPY_TO_CMP.
        let copy_cmds = vec![
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: RAW_VB_BASE + w,
                dst_offset: 0,
                src_id: UP_VB_BASE + w,
                src_offset: 0,
                num_bytes: vb_bytes.len() as u64,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: PARAM_BUF_BASE + w,
                dst_offset: 0,
                src_id: UP_PARAM_BASE + w,
                src_offset: 0,
                num_bytes: param_bytes.len() as u64,
            },
        ];
        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Copy,
            &[],
            &[
                (UP_VB_BASE + w, &vb_bytes),
                (UP_PARAM_BASE + w, &param_bytes),
            ],
            &[],
            &[],
            &[],
            &copy_cmds,
            &[],
            &[(FENCE_COPY_TO_CMP, step)],
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("wave {w} Copy queue submit failed: {e:?}"));

        // Stage 2: Async Compute queue waits on Copy fence, transforms vertices + synthesizes
        // procedural 2D texture, and signals FENCE_CMP_TO_GFX.
        let cmp_cmds = vec![
            D3d12ExecCommand::Dispatch {
                pso_id: xform_pso.id,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: xform_raw_slot,
                        kind: 2,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: RAW_VB_BASE + w,
                            offset: 0,
                            size: vb_bytes.len() as u64,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: xform_param_slot,
                        kind: 2,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: PARAM_BUF_BASE + w,
                            offset: 0,
                            size: param_bytes.len() as u64,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: xform_out_slot,
                        kind: 4,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: XFORM_VB_BASE + w,
                            offset: 0,
                            size: vb_bytes.len() as u64,
                        },
                    },
                ],
                x: 1,
                y: 1,
                z: 1,
            },
            barrier_cmd(
                PROC_TEX_BASE + w,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
            D3d12ExecCommand::Dispatch {
                pso_id: proctex_pso.id,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: proctex_param_slot,
                        kind: 2,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: PARAM_BUF_BASE + w,
                            offset: 0,
                            size: param_bytes.len() as u64,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: proctex_uav_slot,
                        kind: 10,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageImage {
                            resource_id: PROC_TEX_BASE + w,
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
            },
        ];
        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Compute,
            &[],
            &[],
            &[],
            &[],
            &[],
            &cmp_cmds,
            &[(FENCE_COPY_TO_CMP, step)],
            &[(FENCE_CMP_TO_GFX, step)],
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("wave {w} Compute queue submit failed: {e:?}"));

        // Stage 3: Direct Graphics queue waits on Compute fence, transitions VB + texture,
        // draws transformed geometry sampling the procedural texture, and signals FENCE_GFX_DONE.
        let gfx_cmds = vec![
            barrier_cmd(
                XFORM_VB_BASE + w,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
            ),
            barrier_cmd(
                PROC_TEX_BASE + w,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            ),
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, rt_w as f32, rt_h as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, rt_w as i32, rt_h as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(XFORM_VB_BASE + w, 0, 32)],
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: gfx_pso.id,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: ps_tex_slot,
                        kind: 1,
                        stages: SHADER_STAGE_PIXEL_BIT,
                        payload: D3d12ExecResolvedBinding::TextureSrv {
                            resource_id: PROC_TEX_BASE + w,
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
                        spirv_binding: ps_samp_slot,
                        kind: 3,
                        stages: SHADER_STAGE_PIXEL_BIT,
                        payload: point_clamp_sampler(),
                    },
                ],
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
        ];
        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[],
            &[],
            &[],
            &gfx_cmds,
            &[(FENCE_CMP_TO_GFX, step)],
            &[(FENCE_GFX_DONE, step)],
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("wave {w} Direct queue submit failed: {e:?}"));
    }

    // Final synchronous readback waiting on FENCE_GFX_DONE == WAVES.
    let rb_cmds = vec![
        barrier_cmd(
            RT_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_ID,
            dst_offset: 0,
            row_pitch: pitch,
            width: rt_w,
            height: rt_h,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];
    let res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[(RB_ID, rb_bytes)],
            &[],
            &[],
            &rb_cmds,
            &[(FENCE_GFX_DONE, WAVES)],
            &[],
            true,
            None,
        )
        .expect("final 3-queue readback failed");
    let data = find_rb(&res.readback_buffers, RB_ID);

    let mut verified = 0u32;
    for y in 0..rt_h {
        for x in 0..rt_w {
            let qx = x / 32;
            let qy = y / 32;
            let w = (qy * 2 + qx) as usize;
            let lx = x % 32;
            let ly = y % 32;
            let tx = lx / 2;
            let ty = ly / 2;
            let checker = ((tx >> 2) ^ (ty >> 2)) & 1;
            let tex_r = if checker == 0 {
                40 + (w as u32) * 20 + tx * 4
            } else {
                160 + (w as u32) * 16 - tx * 4
            };
            let tex_g = 30 + (w as u32) * 24 + ty * 6;
            let tex_b = if checker == 0 {
                60 + (w as u32) * 30
            } else {
                180 - (w as u32) * 20
            };
            let vr = u32::from(base_cols[w][0]) + u32::from(bias_cols[w][0]);
            let vg = u32::from(base_cols[w][1]) + u32::from(bias_cols[w][1]);
            let vb = u32::from(base_cols[w][2]) + u32::from(bias_cols[w][2]);
            let expected = [
                ((tex_r + vr) / 2) as u8,
                ((tex_g + vg) / 2) as u8,
                ((tex_b + vb) / 2) as u8,
                255u8,
            ];
            let actual = read_rgba8(data, pitch as usize, x, y);
            assert_eq!(
                actual, expected,
                "3-queue pixel mismatch at ({x},{y}) wave={w} tex=({tx},{ty}): actual={actual:?} expected={expected:?}"
            );
            verified += 1;
        }
    }
    assert_eq!(verified, rt_w * rt_h);
    eprintln!(
        "[entry771] 3queue_timeline PASS on `{}`: 4 waves across Copy->Compute->Direct, {verified}/{} bit-exact pixels",
        caps.device_name,
        rt_w * rt_h
    );

    assert_zero_leak_teardown(&mut exec, &all_ids, "3queue_timeline");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Dynamic TLAS Update Across Frames + Pixel-Shader Inline RayQuery
// ============================================================================

fn encode_tlas_instance_3d(
    scale: [f32; 3],
    translate: [f32; 3],
    instance_id: u32,
    mask: u8,
) -> [u8; 64] {
    let mut out = [0u8; 64];
    let mat: [f32; 12] = [
        scale[0],
        0.0,
        0.0,
        translate[0], // row 0
        0.0,
        scale[1],
        0.0,
        translate[1], // row 1
        0.0,
        0.0,
        scale[2],
        translate[2], // row 2
    ];
    for (i, f) in mat.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
    }
    let id_and_mask = (instance_id & 0x00FF_FFFF) | (u32::from(mask) << 24);
    out[48..52].copy_from_slice(&id_and_mask.to_le_bytes());
    out[52..56].copy_from_slice(&0u32.to_le_bytes());
    out[56..64].copy_from_slice(&0u64.to_le_bytes());
    out
}

fn unit_box_vertices() -> Vec<u8> {
    // 12 triangles (36 vertices) forming unit cube [0,1]^3.
    #[rustfmt::skip]
    let tris: &[[f32; 3]] = &[
        // Bottom face (z = 0)
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0],
        [0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
        // Top face (z = 1)
        [0.0, 0.0, 1.0], [1.0, 1.0, 1.0], [1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0],
        // Front face (y = 0)
        [0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 1.0],
        // Back face (y = 1)
        [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0],
        [0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
        // Left face (x = 0)
        [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 1.0],
        [0.0, 0.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0],
        // Right face (x = 1)
        [1.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1.0, 1.0, 0.0],
        [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0],
    ];
    let mut bytes = Vec::with_capacity(tris.len() * 12);
    for v in tris {
        for f in v {
            bytes.extend_from_slice(&f.to_le_bytes());
        }
    }
    bytes
}

#[test]
fn entry771_dynamic_tlas_update_ps_rayquery_hard_shadows_gpu_e2e() {
    let _lock = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("ps_rayquery_tlas_update") else {
        return;
    };

    const FLOOR_VB_ID: u64 = 771_201;
    const BOX_VB_ID: u64 = 771_202;
    const FLOOR_BLAS_ID: u64 = 771_203;
    const BOX_BLAS_ID: u64 = 771_204;
    const TLAS_ID: u64 = 771_205;
    const SCRATCH_ID: u64 = 771_206;
    const INST_ID: u64 = 771_207;
    const RT_ID: u64 = 771_208;
    const RB0_ID: u64 = 771_209;
    const RB1_ID: u64 = 771_210;

    // Floor receiver quad at z = 0 spanning [0,1]x[0,1].
    let floor_verts: [[f32; 3]; 6] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let mut floor_vb_bytes = Vec::with_capacity(6 * 12);
    for v in &floor_verts {
        for f in v {
            floor_vb_bytes.extend_from_slice(&f.to_le_bytes());
        }
    }
    let box_vb_bytes = unit_box_vertices();

    let build_flags =
        D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE | D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE;
    let floor_tri = [D3d12ExecRtTriangleGeomSpec {
        vertex_res_id: FLOOR_VB_ID,
        vertex_offset: 0,
        vertex_count: 6,
        vertex_stride: 12,
        vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
        index_res_id: None,
        index_offset: 0,
        index_count: 0,
        index_format: 0,
        opaque: true,
    }];
    let box_tri = [D3d12ExecRtTriangleGeomSpec {
        vertex_res_id: BOX_VB_ID,
        vertex_offset: 0,
        vertex_count: 36,
        vertex_stride: 12,
        vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
        index_res_id: None,
        index_offset: 0,
        index_count: 0,
        index_format: 0,
        opaque: true,
    }];

    if !caps.ray_tracing_supported {
        let probe_res = [
            make_buffer_spec(FLOOR_VB_ID, 256, true, false),
            make_buffer_spec(FLOOR_BLAS_ID, 4096, false, false),
            make_buffer_spec(SCRATCH_ID, 4096, false, false),
        ];
        let probe_cmds = vec![D3d12ExecCommand::BuildRaytracingAsEx {
            dst_res_id: FLOOR_BLAS_ID,
            dst_offset: 0,
            scratch_res_id: SCRATCH_ID,
            scratch_offset: 0,
            src_res_id: None,
            src_offset: 0,
            build_flags,
            inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(floor_tri.to_vec()),
        }];
        let err = exec
            .execute_batch(
                &probe_res,
                &[(FLOOR_VB_ID, &floor_vb_bytes)],
                &[],
                &[],
                &[],
                &probe_cmds,
                None,
            )
            .expect_err("BuildRaytracingAsEx should cleanly report Unsupported on non-RT adapter");
        assert_eq!(err.kind(), al_core::ErrorKind::Unsupported);
        eprintln!(
            "[entry771] ps_rayquery_tlas_update: adapter=`{}` lacks hardware ray_query; verified clean Unsupported path",
            caps.device_name
        );
        assert_zero_leak_teardown(
            &mut exec,
            &[FLOOR_VB_ID, FLOOR_BLAS_ID, SCRATCH_ID],
            "ps_rayquery_unsupported",
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    let floor_info = exec
        .query_rt_as_prebuild_info_geoms_with_flags(
            false,
            &[D3d12ExecRtGeomSpec::Triangles(floor_tri[0].clone())],
            0,
            build_flags,
        )
        .expect("query_rt_as_prebuild_info_geoms_with_flags(floor BLAS)");
    let box_info = exec
        .query_rt_as_prebuild_info_geoms_with_flags(
            false,
            &[D3d12ExecRtGeomSpec::Triangles(box_tri[0].clone())],
            0,
            build_flags,
        )
        .expect("query_rt_as_prebuild_info_geoms_with_flags(box BLAS)");
    let tlas_info = exec
        .query_rt_as_prebuild_info_geoms_with_flags(true, &[], 2, build_flags)
        .expect("query_rt_as_prebuild_info_geoms_with_flags(TLAS)");

    const SHADOW_VS_HLSL: &str = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 pos = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
    return float4(pos, 0.0f, 1.0f);
}
"#;

    // Pixel shader with inline RayQuery shooting directional shadow rays from floor pixels toward +Z.
    const SHADOW_PS_HLSL: &str = r#"
RaytracingAccelerationStructure g_scene : register(t0);

float4 main(float4 sv_pos : SV_Position) : SV_Target0 {
    float2 p = sv_pos.xy / 64.0f;
    RayDesc ray;
    ray.Origin = float3(p.x, p.y, 0.01f);
    ray.TMin = 0.001f;
    ray.Direction = float3(0.0f, 0.0f, 1.0f);
    ray.TMax = 10.0f;

    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(
        g_scene,
        RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH,
        0xFFu,
        ray
    );
    while (q.Proceed()) {}

    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        return float4(40.0f / 255.0f, 40.0f / 255.0f, 60.0f / 255.0f, 1.0f);
    }
    return float4(240.0f / 255.0f, 220.0f / 255.0f, 180.0f / 255.0f, 1.0f);
}
"#;

    let (vs_spv, _) = compile_hlsl("entry771_rq_vs", SHADOW_VS_HLSL, "main", "vs_5_0", 0);
    let (ps_spv, ps_bindings) = compile_hlsl(
        "entry771_rq_ps",
        SHADOW_PS_HLSL,
        "main",
        "ps_6_5",
        PS_SPIRV_BINDING_OFFSET,
    );
    let ps_tlas_slot = find_binding(&ps_bindings, 11, 0);

    let gfx_pso = base_gfx_pso(
        771_020,
        vs_spv,
        ps_spv,
        ps_bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let width = 64u32;
    let height = 64u32;
    let pitch = aligned_pitch(width * 4);
    let rb_bytes = (pitch * height) as usize;
    let scratch_sz = floor_info
        .scratch_data_size_bytes
        .max(box_info.scratch_data_size_bytes)
        .max(tlas_info.scratch_data_size_bytes)
        .max(tlas_info.update_scratch_data_size_bytes)
        .max(65_536);

    let resources = vec![
        make_buffer_spec(FLOOR_VB_ID, 256, true, false),
        make_buffer_spec(BOX_VB_ID, 1024, true, false),
        make_buffer_spec(
            FLOOR_BLAS_ID,
            floor_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        make_buffer_spec(
            BOX_BLAS_ID,
            box_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        make_buffer_spec(
            TLAS_ID,
            tlas_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        make_buffer_spec(SCRATCH_ID, scratch_sz, false, false),
        make_buffer_spec(INST_ID, 256, true, false),
        make_tex2d_spec(
            RT_ID,
            width,
            height,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RB0_ID, rb_bytes as u64, false, true),
        make_buffer_spec(RB1_ID, rb_bytes as u64, false, true),
    ];

    // Frame 0: Floor at identity (z=0), Occluder box over left half x=[4..28), y=[8..56), z=[0.5..1.0].
    let mut inst_frame0 = Vec::with_capacity(128);
    inst_frame0.extend_from_slice(&encode_tlas_instance_3d(
        [1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0],
        1,
        0x01,
    ));
    inst_frame0.extend_from_slice(&encode_tlas_instance_3d(
        [0.375, 0.75, 0.5],
        [0.0625, 0.125, 0.5],
        2,
        0x02,
    ));

    let ps_tlas_bindings = vec![D3d12ExecBoundSlot {
        spirv_binding: ps_tlas_slot,
        kind: 11,
        stages: SHADER_STAGE_PIXEL_BIT,
        payload: D3d12ExecResolvedBinding::AccelerationStructure {
            resource_id: TLAS_ID,
            offset: 0,
        },
    }];

    let frame0_cmds = vec![
        D3d12ExecCommand::BuildRaytracingAsEx {
            dst_res_id: FLOOR_BLAS_ID,
            dst_offset: 0,
            scratch_res_id: SCRATCH_ID,
            scratch_offset: 0,
            src_res_id: None,
            src_offset: 0,
            build_flags,
            inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(floor_tri.to_vec()),
        },
        D3d12ExecCommand::BuildRaytracingAsEx {
            dst_res_id: BOX_BLAS_ID,
            dst_offset: 0,
            scratch_res_id: SCRATCH_ID,
            scratch_offset: 0,
            src_res_id: None,
            src_offset: 0,
            build_flags,
            inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(box_tri.to_vec()),
        },
        D3d12ExecCommand::BuildRaytracingAsEx {
            dst_res_id: TLAS_ID,
            dst_offset: 0,
            scratch_res_id: SCRATCH_ID,
            scratch_offset: 0,
            src_res_id: None,
            src_offset: 0,
            build_flags,
            inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                instance_buf_id: INST_ID,
                instance_buf_offset: 0,
                instance_count: 2,
                instance_blas_targets: vec![(FLOOR_BLAS_ID, 0), (BOX_BLAS_ID, 0)],
            },
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, width as f32, height as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, width as i32, height as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: gfx_pso.id,
            bindings: ps_tlas_bindings.clone(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RT_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB0_ID,
            dst_offset: 0,
            row_pitch: pitch,
            width,
            height,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res0 = exec
        .execute_batch(
            &resources,
            &[
                (FLOOR_VB_ID, &floor_vb_bytes),
                (BOX_VB_ID, &box_vb_bytes),
                (INST_ID, &inst_frame0),
            ],
            &[(RB0_ID, rb_bytes)],
            std::slice::from_ref(&gfx_pso),
            &[],
            &frame0_cmds,
            None,
        )
        .expect("Frame 0 BLAS+TLAS build & PS RayQuery hard shadows failed");
    let data0 = find_rb(&res0.readback_buffers, RB0_ID);

    const SHADOW_PX: [u8; 4] = [40, 40, 60, 255];
    const LIT_PX: [u8; 4] = [240, 220, 180, 255];

    let mut f0_shadowed = 0u32;
    let mut f0_lit = 0u32;
    for y in 0..height {
        for x in 0..width {
            let actual = read_rgba8(data0, pitch as usize, x, y);
            let in_left_box = (4..28).contains(&x) && (8..56).contains(&y);
            if in_left_box {
                assert_eq!(
                    actual, SHADOW_PX,
                    "Frame 0 ({x},{y}) expected SHADOW, got {actual:?}"
                );
                f0_shadowed += 1;
            } else {
                assert_eq!(
                    actual, LIT_PX,
                    "Frame 0 ({x},{y}) expected LIT, got {actual:?}"
                );
                f0_lit += 1;
            }
        }
    }
    assert_eq!(f0_shadowed, 24 * 48);
    assert_eq!(f0_lit, width * height - 24 * 48);

    // Frame 1: In-place TLAS update (PERFORM_UPDATE) moving occluder box to right half
    // x=[36..60), y=[8..56), z=[0.5..1.0].
    let mut inst_frame1 = Vec::with_capacity(128);
    inst_frame1.extend_from_slice(&encode_tlas_instance_3d(
        [1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0],
        1,
        0x01,
    ));
    inst_frame1.extend_from_slice(&encode_tlas_instance_3d(
        [0.375, 0.75, 0.5],
        [0.5625, 0.125, 0.5],
        2,
        0x02,
    ));

    let frame1_cmds = vec![
        D3d12ExecCommand::BuildRaytracingAsEx {
            dst_res_id: TLAS_ID,
            dst_offset: 0,
            scratch_res_id: SCRATCH_ID,
            scratch_offset: 0,
            src_res_id: Some(TLAS_ID),
            src_offset: 0,
            build_flags: build_flags | D3D12_RT_AS_BUILD_FLAG_PERFORM_UPDATE,
            inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                instance_buf_id: INST_ID,
                instance_buf_offset: 0,
                instance_count: 2,
                instance_blas_targets: vec![(FLOOR_BLAS_ID, 0), (BOX_BLAS_ID, 0)],
            },
        },
        barrier_cmd(
            RT_ID,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, width as f32, height as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, width as i32, height as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: gfx_pso.id,
            bindings: ps_tlas_bindings,
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RT_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB1_ID,
            dst_offset: 0,
            row_pitch: pitch,
            width,
            height,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res1 = exec
        .execute_batch(
            &[],
            &[(INST_ID, &inst_frame1)],
            &[(RB1_ID, rb_bytes)],
            &[],
            &[],
            &frame1_cmds,
            None,
        )
        .expect("Frame 1 TLAS PERFORM_UPDATE & PS RayQuery hard shadows failed");
    let data1 = find_rb(&res1.readback_buffers, RB1_ID);

    let mut f1_shadowed = 0u32;
    let mut f1_lit = 0u32;
    for y in 0..height {
        for x in 0..width {
            let actual = read_rgba8(data1, pitch as usize, x, y);
            let in_right_box = (36..60).contains(&x) && (8..56).contains(&y);
            if in_right_box {
                assert_eq!(
                    actual, SHADOW_PX,
                    "Frame 1 ({x},{y}) expected SHADOW on moved right box, got {actual:?}"
                );
                f1_shadowed += 1;
            } else {
                assert_eq!(
                    actual, LIT_PX,
                    "Frame 1 ({x},{y}) expected LIT (old left shadow cleared), got {actual:?}"
                );
                f1_lit += 1;
            }
        }
    }
    assert_eq!(f1_shadowed, 24 * 48);
    assert_eq!(f1_lit, width * height - 24 * 48);

    eprintln!(
        "[entry771] ps_rayquery_tlas_update PASS on `{}`: frame0(shadow={f0_shadowed}, lit={f0_lit}) -> frame1_update(shadow={f1_shadowed}, lit={f1_lit})",
        caps.device_name
    );

    assert_zero_leak_teardown(
        &mut exec,
        &[
            FLOOR_VB_ID,
            BOX_VB_ID,
            FLOOR_BLAS_ID,
            BOX_BLAS_ID,
            TLAS_ID,
            SCRATCH_ID,
            INST_ID,
            RT_ID,
            RB0_ID,
            RB1_ID,
        ],
        "ps_rayquery_tlas_update",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Large Dynamic CBV Ring (> 64 KiB) + OMSetBlendFactor + Independent
//         Per-RT Color Write Masks (4 MRTs) + Partial-Rect Depth/Stencil Clears
// ============================================================================

#[test]
fn entry771_large_cbv_ring_blend_factor_mrt4_write_masks_and_rect_dsv_clear_gpu_e2e() {
    let _lock = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("cbv_ring_mrt4_masks_dsv_rect") else {
        return;
    };

    if !caps.independent_blend_supported {
        eprintln!(
            "[entry771 skip] cbv_ring_mrt4_masks_dsv_rect: adapter=`{}` lacks independentBlend",
            caps.device_name
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const CBV_RING_ID: u64 = 771_301;
    const DSV_ID: u64 = 771_302;
    const RT_IDS: [u64; 4] = [771_310, 771_311, 771_312, 771_313];
    const RB_IDS: [u64; 4] = [771_320, 771_321, 771_322, 771_323];

    const MRT_VS_HLSL: &str = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 pos = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
    return float4(pos, 0.5f, 1.0f);
}
"#;

    const MRT_PS_HLSL: &str = r#"
cbuffer DrawColors : register(b0) {
    float4 c_rt0;
    float4 c_rt1;
    float4 c_rt2;
    float4 c_rt3;
};

struct PsOut {
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    float4 rt2 : SV_Target2;
    float4 rt3 : SV_Target3;
};

PsOut main() {
    PsOut o;
    o.rt0 = c_rt0;
    o.rt1 = c_rt1;
    o.rt2 = c_rt2;
    o.rt3 = c_rt3;
    return o;
}
"#;

    let (vs_spv, _) = compile_hlsl("entry771_mrt_vs", MRT_VS_HLSL, "main", "vs_5_0", 0);
    let (ps_spv, ps_bindings) = compile_hlsl(
        "entry771_mrt_ps",
        MRT_PS_HLSL,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let ps_cbv_slot = find_binding(&ps_bindings, 0, 0);

    let mut pso = base_gfx_pso(
        771_030,
        vs_spv,
        ps_spv,
        ps_bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    pso.num_rts = 4;
    pso.rtv_formats = [
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
        0,
        0,
        0,
    ];
    pso.dsv_format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    pso.depth_enable = true;
    pso.depth_write = false;
    pso.depth_func = D3D12_COMPARISON_FUNC_LESS;
    pso.stencil_enable = true;
    pso.stencil_read_mask = 0xFF;
    pso.stencil_write_mask = 0x00;
    let stencil_eq_keep = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_EQUAL,
    };
    pso.front_stencil = stencil_eq_keep;
    pso.back_stencil = stencil_eq_keep;

    for i in 0..4 {
        pso.blend_enable[i] = true;
        pso.src_blend[i] = D3D12_BLEND_BLEND_FACTOR;
        pso.dst_blend[i] = D3D12_BLEND_INV_BLEND_FACTOR;
        pso.blend_op[i] = D3D12_BLEND_OP_ADD;
        pso.src_blend_alpha[i] = D3D12_BLEND_BLEND_FACTOR;
        pso.dst_blend_alpha[i] = D3D12_BLEND_INV_BLEND_FACTOR;
        pso.blend_op_alpha[i] = D3D12_BLEND_OP_ADD;
    }
    pso.write_mask[0] = D3D12_COLOR_WRITE_ENABLE_RED;
    pso.write_mask[1] = D3D12_COLOR_WRITE_ENABLE_GREEN;
    pso.write_mask[2] = D3D12_COLOR_WRITE_ENABLE_BLUE;
    pso.write_mask[3] = D3D12_COLOR_WRITE_ENABLE_ALPHA;

    let width = 64u32;
    let height = 64u32;
    let pitch = aligned_pitch(width * 4);
    let rb_bytes = (pitch * height) as usize;

    // 128 KiB dynamic CBV ring (512 x 256B aligned slots).
    const CBV_SLOT_STRIDE: usize = 256;
    const CBV_SLOT_COUNT: usize = 512;
    const CBV_RING_BYTES: usize = CBV_SLOT_STRIDE * CBV_SLOT_COUNT; // 131_072 bytes (128 KiB)

    // Pre-fill all 512 slots with poison values so any offset truncation/wrapping fails loudly.
    let mut cbv_ring_data = vec![0u8; CBV_RING_BYTES];
    for slot in 0..CBV_SLOT_COUNT {
        let base = slot * CBV_SLOT_STRIDE;
        let poison: [f32; 4] = [1.0, 0.0, 1.0, 0.0];
        for rt in 0..4 {
            for (c, &f) in poison.iter().enumerate() {
                let off = base + rt * 16 + c * 4;
                cbv_ring_data[off..off + 4].copy_from_slice(&f.to_le_bytes());
            }
        }
    }

    // 4 sentinel colors (multiples of 16 for exact dyadic blend math).
    let sentinels: [[u8; 4]; 4] = [
        [0x20, 0xA0, 0xB0, 0xC0], // RT0: R=32 blended, G/B/A preserved
        [0x30, 0x40, 0xD0, 0xE0], // RT1: G=64 blended, R/B/A preserved
        [0x50, 0x60, 0x20, 0xF0], // RT2: B=32 blended, R/G/A preserved
        [0x70, 0x80, 0x90, 0x40], // RT3: A=64 blended, R/G/B preserved
    ];

    // 4 quadrants using CBV ring slots spanning 0 .. > 64 KiB .. 127.75 KiB.
    let cbv_slots: [usize; 4] = [0, 256, 384, 511]; // offsets: 0, 65536, 98304, 130816
    let quad_scissors: [[i32; 4]; 4] = [
        [0, 0, 32, 32],
        [32, 0, 64, 32],
        [0, 32, 32, 64],
        [32, 32, 64, 64],
    ];
    let dsv_rects: [[i32; 4]; 4] = [
        [4, 4, 28, 28],
        [36, 4, 60, 28],
        [4, 36, 28, 60],
        [36, 36, 60, 60],
    ];
    let blend_factors: [[f32; 4]; 4] = [
        [0.25, 0.50, 0.75, 0.50],
        [0.50, 0.75, 0.25, 0.75],
        [0.75, 0.25, 0.50, 0.25],
        [0.50, 0.50, 0.50, 0.75],
    ];
    let src_colors: [[[u8; 4]; 4]; 4] = [
        [
            [0xE0, 0x10, 0x10, 0x10],
            [0x10, 0xC0, 0x10, 0x10],
            [0x10, 0x10, 0xA0, 0x10],
            [0x10, 0x10, 0x10, 0xC0],
        ],
        [
            [0xA0, 0x20, 0x20, 0x20],
            [0x20, 0xE0, 0x20, 0x20],
            [0x20, 0x20, 0xE0, 0x20],
            [0x20, 0x20, 0x20, 0x80],
        ],
        [
            [0x60, 0x30, 0x30, 0x30],
            [0x30, 0x80, 0x30, 0x30],
            [0x30, 0x30, 0x60, 0x30],
            [0x30, 0x30, 0x30, 0xE0],
        ],
        [
            [0xC0, 0x40, 0x40, 0x40],
            [0x40, 0xA0, 0x40, 0x40],
            [0x40, 0x40, 0xC0, 0x40],
            [0x40, 0x40, 0x40, 0xA0],
        ],
    ];

    for (q, &slot) in cbv_slots.iter().enumerate() {
        let base = slot * CBV_SLOT_STRIDE;
        for (rt, rt_color) in src_colors[q].iter().enumerate() {
            for (c, &chan) in rt_color.iter().enumerate() {
                let val = f32::from(chan) / 255.0;
                let off = base + rt * 16 + c * 4;
                cbv_ring_data[off..off + 4].copy_from_slice(&val.to_le_bytes());
            }
        }
    }

    let mut resources = vec![
        make_buffer_spec(CBV_RING_ID, CBV_RING_BYTES as u64, true, false),
        make_tex2d_spec(
            DSV_ID,
            width,
            height,
            DXGI_FORMAT_D24_UNORM_S8_UINT,
            true,
            false,
        ),
    ];
    let mut all_ids = vec![CBV_RING_ID, DSV_ID];
    for i in 0..4 {
        resources.push(make_tex2d_spec(
            RT_IDS[i],
            width,
            height,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ));
        resources.push(make_buffer_spec(RB_IDS[i], rb_bytes as u64, false, true));
        all_ids.push(RT_IDS[i]);
        all_ids.push(RB_IDS[i]);
    }

    let mut cmds = Vec::new();
    // Pre-fill all 4 MRTs with their distinct sentinel colors.
    for i in 0..4 {
        let s = sentinels[i];
        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: RT_IDS[i],
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [
                f32::from(s[0]) / 255.0,
                f32::from(s[1]) / 255.0,
                f32::from(s[2]) / 255.0,
                f32::from(s[3]) / 255.0,
            ],
            rects: Vec::new(),
        });
    }
    // Full-clear DSV to (depth=0.25, stencil=0x11) so z=0.5 / stencil=0x5A FAILS everywhere.
    cmds.push(D3d12ExecCommand::ClearDsv {
        resource_id: DSV_ID,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        clear_flags: D3D12_CLEAR_FLAG_DEPTH_STENCIL,
        depth: 0.25,
        stencil: 0x11,
        rects: Vec::new(),
    });
    // Partial-rect ClearDsv on the 4 inner rects to (depth=0.90, stencil=0x5A) so z=0.5 / ref=0x5A PASSES only inside.
    cmds.push(D3d12ExecCommand::ClearDsv {
        resource_id: DSV_ID,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        clear_flags: D3D12_CLEAR_FLAG_DEPTH_STENCIL,
        depth: 0.90,
        stencil: 0x5A,
        rects: dsv_rects.to_vec(),
    });

    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: RT_IDS
            .iter()
            .map(|&id| D3d12ExecRenderTarget::mip(id, 0))
            .collect(),
        dsv: Some(D3d12ExecRenderTarget::mip(DSV_ID, 0)),
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0,
        0.0,
        width as f32,
        height as f32,
        0.0,
        1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetTopology(
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
    ));
    cmds.push(D3d12ExecCommand::SetStencilRef(0x5A));

    for q in 0..4 {
        let cbv_offset = (cbv_slots[q] * CBV_SLOT_STRIDE) as u64;
        cmds.push(D3d12ExecCommand::SetScissors(vec![quad_scissors[q]]));
        cmds.push(D3d12ExecCommand::SetBlendFactor(blend_factors[q]));
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: pso.id,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: ps_cbv_slot,
                kind: 0,
                stages: SHADER_STAGE_PIXEL_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: CBV_RING_ID,
                    offset: cbv_offset,
                    size: CBV_SLOT_STRIDE as u64,
                },
            }],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
    }

    for i in 0..4 {
        cmds.push(barrier_cmd(
            RT_IDS[i],
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ));
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_IDS[i],
            dst_offset: 0,
            row_pitch: pitch,
            width,
            height,
            src_tex_id: RT_IDS[i],
            src_mip: 0,
            src_array_slice: 0,
        });
    }

    let rb_specs: Vec<(u64, usize)> = RB_IDS.iter().map(|&id| (id, rb_bytes)).collect();
    let res = exec
        .execute_batch(
            &resources,
            &[(CBV_RING_ID, &cbv_ring_data)],
            &rb_specs,
            std::slice::from_ref(&pso),
            &[],
            &cmds,
            None,
        )
        .expect("Large CBV ring + OMSetBlendFactor + 4-MRT masks + partial DSV clear failed");

    let mut total_pixels = 0u32;
    let mut blended_pixels = 0u32;
    for rt in 0..4 {
        let data = find_rb(&res.readback_buffers, RB_IDS[rt]);
        for y in 0..height {
            for x in 0..width {
                let actual = read_rgba8(data, pitch as usize, x, y);
                let xi = x as i32;
                let yi = y as i32;
                let hit_q = (0..4).find(|&q| {
                    let r = dsv_rects[q];
                    xi >= r[0] && xi < r[2] && yi >= r[1] && yi < r[3]
                });
                let mut expected = sentinels[rt];
                if let Some(q) = hit_q {
                    // Only channel `rt` is enabled by write_mask (RT0=R, RT1=G, RT2=B, RT3=A).
                    let bf = blend_factors[q][rt];
                    let src_c = f32::from(src_colors[q][rt][rt]);
                    let dst_c = f32::from(sentinels[rt][rt]);
                    expected[rt] = (src_c * bf + dst_c * (1.0 - bf)).round() as u8;
                    blended_pixels += 1;
                }
                assert_eq!(
                    actual, expected,
                    "MRT{rt} mismatch at ({x},{y}) hit_q={hit_q:?}: actual={actual:?} expected={expected:?}"
                );
                total_pixels += 1;
            }
        }
    }
    assert_eq!(total_pixels, 4 * width * height);
    assert_eq!(blended_pixels, 4 * 4 * 24 * 24);

    eprintln!(
        "[entry771] cbv_ring_mrt4_masks_dsv_rect PASS on `{}`: offsets=[0, 65536, 98304, 130816], {total_pixels}/16384 pixels ({blended_pixels} blended, {} masked-preserved) bit-exact",
        caps.device_name,
        total_pixels - blended_pixels
    );

    assert_zero_leak_teardown(&mut exec, &all_ids, "cbv_ring_mrt4_masks_dsv_rect");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
