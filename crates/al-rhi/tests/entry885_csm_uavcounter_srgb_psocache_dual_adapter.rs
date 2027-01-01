//! Entry #885: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **4-Cascade Shadow Map (`Texture2DArray` 4-Slice `R32_TYPELESS` / `D32_FLOAT` / `R32_FLOAT`),
//!    Per-Slice Depth Rendering, and Cascade-Selected PCF Sampling
//!    (`entry885_csm_4slice_texture2darray_depth_pcf_dual_adapter`):**
//!    - Creates a 4-slice `32x32` `Texture2DArray` depth target (`DXGI_FORMAT_R32_TYPELESS`,
//!      `is_depth: true`), clears each slice to `1.0`, and renders a distinct occluder quad at
//!      depth `0.25` into each of slices `0..4`.
//!    - Transitions `DEPTH_WRITE -> PIXEL_SHADER_RESOURCE`, binds the full 4-slice array as a
//!      `Texture2DArray<float>` (`DXGI_FORMAT_R32_FLOAT`, `D3D12_SRV_DIMENSION_TEXTURE2DARRAY`)
//!      paired with a hardware `SamplerComparisonState` (`COMPARISON_MIN_MAG_MIP_LINEAR`, `LESS`),
//!      and renders a `64x64` 2x2 quadrant receiver pass calling `SampleCmpLevelZero`.
//!    - Verifies exact `4096/4096` lit vs shadowed pixel parity across all 4 cascades
//!      (`3520` lit + `576` shadowed, `144` shadowed per cascade) + zero-leak teardown.
//!
//! 2. **Compute `AppendStructuredBuffer` Counter UAV Particle Compaction -> `CopyBufferRegion`
//!    into Indirect Draw Arg -> Graphics Render
//!    (`entry885_uav_counter_particle_compaction_indirect_draw_dual_adapter`):**
//!    - Uploads 32 deterministic particles arranged on an `8x4` grid where exactly 18 survive.
//!    - Dispatches a `cs_6_0` compute shader using `AppendStructuredBuffer<Particle>` (backed by
//!      a device-local `UavCounter` SSBO with atomic increment) to compact the 18 survivors.
//!    - Uses GPU `CopyBufferRegion` to patch the live atomic counter directly into
//!      `D3D12_DRAW_ARGUMENTS::InstanceCount` (byte offset `4`) and executes `DrawIndirect`
//!      to render one `4x4` colored quad per surviving particle.
//!    - Verifies exact readback surviving count (`18`) + `4096/4096` pixel parity + zero-leak
//!      teardown.
//!
//! 3. **`R8G8B8A8_UNORM_SRGB` Hardware sRGB-to-Linear Read + Linear-Space Alpha Blending +
//!    Linear-to-sRGB Write (`entry885_srgb_hw_linear_blend_parity_dual_adapter`):**
//!    - Uploads two `64x64` `DXGI_FORMAT_R8G8B8A8_UNORM_SRGB` textures (opaque base + 50%
//!      linear-alpha overlay with high-contrast quadrants) and renders both into a `64x64`
//!      `DXGI_FORMAT_R8G8B8A8_UNORM_SRGB` RTV (`SRC_ALPHA / INV_SRC_ALPHA`).
//!    - Verifies `4096/4096` pixels match the exact IEC 61966-2-1 linear-space blend reference
//!      (`<= 1 LSB`) while diverging by `>= 20 LSB` (up to `60 LSB`) from naive non-sRGB UNORM
//!      blending + zero-leak teardown.
//!
//! 4. **Persistent `D3d12VkExecutor` Pipeline Cache Cold-Save -> Warm-Reload Bit-Exact Parity
//!    (`entry885_pipeline_cache_cold_save_warm_reload_parity_dual_adapter`):**
//!    - Executes a multi-PSO compute + graphics frame in a fresh temporary cache directory,
//!      verifies cold cache miss + compiled pipeline count, cleans up resources, and drops the
//!      executor cleanly (persisting the `.alpc` `VkPipelineCache` blob to disk).
//!    - Confirms the persisted `.alpc` file exists on disk, constructs a second
//!      `D3d12VkExecutor` on the same cache directory, verifies `pipeline_cache_loaded_from_disk`,
//!      re-executes the exact frame, and verifies `4096/4096` bit-exact (`0 LSB`) cold vs warm
//!      pixel parity + analytical reference parity + zero-leak teardown.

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
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: u32 = 29;
const DXGI_FORMAT_R32_TYPELESS: u32 = 39;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_SRC_ALPHA: u32 = 5;
const D3D12_BLEND_INV_SRC_ALPHA: u32 = 6;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_CLEAR_FLAG_DEPTH: u8 = 0x1;

const D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA: u32 = 0;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR: u32 = 0x95;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT: u32 = 0x0000_0200;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

const IMG_W: u32 = 64;
const IMG_H: u32 = 64;
const CSM_W: u32 = 32;
const CSM_H: u32 = 32;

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
    let dir = std::env::temp_dir().join(format!("al_entry885_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor_in_dir(label: &str, cache_dir: &Path) -> Option<(D3d12VkExecutor, AdapterCaps)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry885 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry885] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry885 skip] {label}: executor init failed ({e:?})");
            return None;
        }
    };
    Some((exec, caps))
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let Some((exec, caps)) = open_executor_in_dir(label, &cache_dir) else {
        let _ = std::fs::remove_dir_all(&cache_dir);
        return None;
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
    let num_rts = if rtv_format != 0 {
        rtv_formats[0] = rtv_format;
        1
    } else {
        0
    };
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
        num_rts,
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

#[allow(clippy::too_many_arguments)]
fn push_px_rect_pos3_quad(
    out: &mut Vec<u8>,
    w: u32,
    h: u32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    z: f32,
) {
    let l = (x0 as f32 / w as f32) * 2.0 - 1.0;
    let r = (x1 as f32 / w as f32) * 2.0 - 1.0;
    let t = 1.0 - (y0 as f32 / h as f32) * 2.0;
    let b = 1.0 - (y1 as f32 / h as f32) * 2.0;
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
        "[entry885 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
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
    assert_eq!(tracked, 0, "{label}: tracked_allocated_bytes leaked");
    assert_eq!(recycled, (0, 0), "{label}: recycled slabs leaked");
}

// ============================================================================
// Test 1: 4-Cascade Shadow Map (Texture2DArray 4-Slice Depth + PCF Sampling)
// ============================================================================

const CSM_DEPTH_VS_HLSL: &str = r#"
struct VsIn {
    float3 pos : POSITION;
};

float4 main(VsIn input) : SV_Position {
    return float4(input.pos, 1.0);
}
"#;

const CSM_RECEIVER_VS_HLSL: &str = r#"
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

const CSM_RECEIVER_PS_HLSL: &str = r#"
Texture2DArray<float> g_csm : register(t0);
SamplerComparisonState g_pcf_samp : register(s0);

float4 main(float4 sv_pos : SV_Position) : SV_Target0 {
    uint px = (uint)sv_pos.x;
    uint py = (uint)sv_pos.y;
    uint qx = (px >= 32u) ? 1u : 0u;
    uint qy = (py >= 32u) ? 1u : 0u;
    uint cascade = qy * 2u + qx;

    float lx = (float)(px - qx * 32u);
    float ly = (float)(py - qy * 32u);
    float u = (lx + 0.5) / 32.0;
    float v = (ly + 0.5) / 32.0;

    float shadow = g_csm.SampleCmpLevelZero(g_pcf_samp, float3(u, v, (float)cascade), 0.5);
    float lit = 0.25 + 0.75 * shadow;

    float3 tint;
    if (cascade == 0u) {
        tint = float3(1.0, 0.4, 0.4);
    } else if (cascade == 1u) {
        tint = float3(0.4, 1.0, 0.4);
    } else if (cascade == 2u) {
        tint = float3(0.4, 0.6, 1.0);
    } else {
        tint = float3(1.0, 0.9, 0.3);
    }
    return float4(tint * lit, 1.0);
}
"#;

const CSM_OCCLUDERS: [(u32, u32, u32, u32); 4] = [
    (4, 4, 16, 16),   // Cascade 0: top-left 12x12 occluder
    (16, 4, 28, 16),  // Cascade 1: top-right 12x12 occluder
    (4, 16, 16, 28),  // Cascade 2: bottom-left 12x12 occluder
    (16, 16, 28, 28), // Cascade 3: bottom-right 12x12 occluder
];

fn expected_csm_pixel(x: u32, y: u32) -> ([u8; 4], bool) {
    let qx = u32::from(x >= 32);
    let qy = u32::from(y >= 32);
    let cascade = (qy * 2 + qx) as usize;
    let lx = x - qx * 32;
    let ly = y - qy * 32;
    let (ox0, oy0, ox1, oy1) = CSM_OCCLUDERS[cascade];
    let shadowed = lx >= ox0 && lx < ox1 && ly >= oy0 && ly < oy1;
    let lit = if shadowed { 0.25f32 } else { 1.0f32 };
    let tint = match cascade {
        0 => [1.0f32, 0.4, 0.4],
        1 => [0.4, 1.0, 0.4],
        2 => [0.4, 0.6, 1.0],
        _ => [1.0, 0.9, 0.3],
    };
    (
        [
            unorm8(tint[0] * lit),
            unorm8(tint[1] * lit),
            unorm8(tint[2] * lit),
            255,
        ],
        shadowed,
    )
}

#[test]
fn entry885_csm_4slice_texture2darray_depth_pcf_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "csm_4slice_pcf";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    let (depth_vs_spv, depth_vs_b) = compile_hlsl_stage(
        "entry885_csm_depth_vs",
        CSM_DEPTH_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (recv_vs_spv, recv_vs_b) = compile_hlsl_stage(
        "entry885_csm_recv_vs",
        CSM_RECEIVER_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (recv_ps_spv, recv_ps_b) = compile_hlsl_stage(
        "entry885_csm_recv_ps",
        CSM_RECEIVER_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let csm_srv_bind = find_binding(&recv_ps_b, &[1, 8], 0);
    let pcf_samp_bind = find_binding(&recv_ps_b, &[3], 0);

    let pos_inputs = vec![("POSITION".to_string(), 0, 0)];
    let pos_elems = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_string(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
        instance_data_step_rate: 0,
    }];

    let mut depth_pso = base_gfx_pso(
        885_101,
        depth_vs_spv,
        None,
        depth_vs_b,
        pos_inputs.clone(),
        pos_elems.clone(),
        0,
    );
    depth_pso.depth_enable = true;
    depth_pso.depth_write = true;
    depth_pso.depth_func = D3D12_COMPARISON_FUNC_LESS;
    depth_pso.dsv_format = DXGI_FORMAT_D32_FLOAT;

    let recv_pso = base_gfx_pso(
        885_102,
        recv_vs_spv,
        Some(recv_ps_spv),
        merge_bindings(&[&recv_vs_b, &recv_ps_b]),
        pos_inputs,
        pos_elems,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    // Vertex buffer: 4 occluder quads (6 verts each = 24 verts) + 1 fullscreen quad (6 verts).
    let mut vb_bytes = Vec::new();
    for &(x0, y0, x1, y1) in &CSM_OCCLUDERS {
        push_px_rect_pos3_quad(&mut vb_bytes, CSM_W, CSM_H, x0, y0, x1, y1, 0.25);
    }
    push_fullscreen_pos3_quad(&mut vb_bytes);

    let rb_pitch = aligned_pitch(IMG_W * 4);
    let rb_size = u64::from(rb_pitch * IMG_H);

    let vb_id = 885_1001;
    let csm_id = 885_1002;
    let rtv_id = 885_1003;
    let rb_id = 885_1004;

    let specs = vec![
        make_buffer_spec(vb_id, vb_bytes.len() as u64, true, false),
        D3d12ExecResourceSpec {
            id: csm_id,
            kind: D3d12ExecResourceKind::Texture {
                dimension: 3, // TEX2D
                width: CSM_W,
                height: CSM_H,
                depth_or_array_size: 4,
                mip_levels: 1,
                sample_count: 1,
                dxgi_format: DXGI_FORMAT_R32_TYPELESS,
                is_depth: true,
                is_rtv: false,
            },
            placed_heap: None,
        },
        make_tex2d_spec(
            rtv_id,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(rb_id, rb_size, false, true),
    ];

    let mut cmds = vec![
        barrier_cmd(
            csm_id,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        ),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(vb_id, 0, 12)],
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, CSM_W as f32, CSM_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, CSM_W as i32, CSM_H as i32]]),
    ];

    // Render distinct occluder into each of the 4 cascade slices.
    for slice in 0..4u32 {
        cmds.push(D3d12ExecCommand::ClearDsv {
            resource_id: csm_id,
            mip_slice: 0,
            first_array_slice: slice,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        });
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: Vec::new(),
            dsv: Some(D3d12ExecRenderTarget {
                resource_id: csm_id,
                mip_slice: 0,
                first_array_slice: slice,
                array_size: 1,
            }),
        });
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: depth_pso.id,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: slice * 6,
            first_instance: 0,
        });
    }

    // Transition CSM to PIXEL_SHADER_RESOURCE and render 2x2 quadrant receiver pass.
    cmds.extend([
        barrier_cmd(
            csm_id,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            rtv_id,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: rtv_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rtv_id, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: recv_pso.id,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: csm_srv_bind.spirv_binding,
                    kind: csm_srv_bind.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: csm_id,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R32_FLOAT,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 4,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: pcf_samp_bind.spirv_binding,
                    kind: pcf_samp_bind.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::Sampler {
                        filter: D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR,
                        address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        mip_lod_bias: 0.0,
                        max_anisotropy: 1,
                        comparison_func: D3D12_COMPARISON_FUNC_LESS,
                        border_color: 0,
                        custom_border_rgba: None,
                        min_lod: 0.0,
                        max_lod: 0.0,
                    },
                },
            ],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 24,
            first_instance: 0,
        },
        barrier_cmd(
            rtv_id,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch: rb_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: rtv_id,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let result = exec
        .execute_batch(
            &specs,
            &[(vb_id, vb_bytes.as_slice())],
            &[(rb_id, rb_size as usize)],
            &[depth_pso, recv_pso],
            &[],
            &cmds,
            None,
        )
        .expect("csm 4-slice batch");

    let img = find_rb(&result.readback_buffers, rb_id);
    let mut exact_pixels = 0u32;
    let mut max_diff = 0u8;
    let mut lit_count = 0u32;
    let mut shadowed_per_cascade = [0u32; 4];

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let got = read_rgba8(img, rb_pitch, x, y);
            let (exp, shadowed) = expected_csm_pixel(x, y);
            let d = max_rgba_diff(got, exp);
            max_diff = max_diff.max(d);
            assert!(
                d <= 1,
                "{label} ({}): pixel ({x},{y}) got={got:?} exp={exp:?} (shadowed={shadowed})",
                caps.device_name
            );
            exact_pixels += 1;
            if shadowed {
                let cascade = (u32::from(y >= 32) * 2 + u32::from(x >= 32)) as usize;
                shadowed_per_cascade[cascade] += 1;
            } else {
                lit_count += 1;
            }
        }
    }

    assert_eq!(exact_pixels, IMG_W * IMG_H);
    assert_eq!(shadowed_per_cascade, [144, 144, 144, 144]);
    assert_eq!(lit_count, IMG_W * IMG_H - 576);
    eprintln!(
        "[entry885 PASS] {label} ({}): pixels={exact_pixels}/4096 max_diff={max_diff} LSB lit={lit_count} shadowed_per_cascade={shadowed_per_cascade:?}",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &[vb_id, csm_id, rtv_id, rb_id], label);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Compute AppendStructuredBuffer UAV Counter Compaction -> Indirect Draw
// ============================================================================

const PARTICLE_COMPACT_CS_HLSL: &str = r#"
struct Particle {
    uint id;
    uint alive;
    float cx;
    float cy;
};

StructuredBuffer<Particle> g_in : register(t0);
AppendStructuredBuffer<Particle> g_out : register(u0);

[numthreads(32, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    if (idx < 32u) {
        Particle p = g_in[idx];
        if (p.alive != 0u) {
            g_out.Append(p);
        }
    }
}
"#;

const PARTICLE_DRAW_VS_HLSL: &str = r#"
struct Particle {
    uint id;
    uint alive;
    float cx;
    float cy;
};

StructuredBuffer<Particle> g_surv : register(t0);

struct VsOut {
    float4 pos : SV_Position;
    float4 color : COLOR0;
};

VsOut main(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    Particle p = g_surv[iid];

    float ox = 0.0;
    float oy = 0.0;
    if (vid == 0u) { ox = -2.0; oy = -2.0; }
    else if (vid == 1u) { ox = 2.0; oy = -2.0; }
    else if (vid == 2u) { ox = -2.0; oy = 2.0; }
    else if (vid == 3u) { ox = 2.0; oy = -2.0; }
    else if (vid == 4u) { ox = 2.0; oy = 2.0; }
    else { ox = -2.0; oy = 2.0; }

    float px = p.cx + ox;
    float py = p.cy + oy;
    float ndc_x = (px / 64.0) * 2.0 - 1.0;
    float ndc_y = 1.0 - (py / 64.0) * 2.0;

    float r = 0.25 + 0.70 * ((float)(p.id & 7u) / 7.0);
    float g = 0.30 + 0.65 * ((float)((p.id >> 3u) & 3u) / 3.0);
    float b = 0.90 - 0.55 * ((float)(p.id & 3u) / 3.0);

    VsOut o;
    o.pos = float4(ndc_x, ndc_y, 0.5, 1.0);
    o.color = float4(r, g, b, 1.0);
    return o;
}
"#;

const PARTICLE_DRAW_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 color : COLOR0;
};

float4 main(PsIn input) : SV_Target0 {
    return input.color;
}
"#;

#[derive(Clone, Copy)]
struct CpuParticle {
    id: u32,
    alive: u32,
    cx: f32,
    cy: f32,
}

fn build_particles() -> Vec<CpuParticle> {
    let mut out = Vec::with_capacity(32);
    for i in 0..32u32 {
        let col = i % 8;
        let row = i / 8;
        let cx = (col * 8 + 4) as f32;
        let cy = (row * 16 + 8) as f32;
        // gcd(7, 32) == 1 so ((i * 7 + 3) % 32) < 18 yields exactly 18 survivors.
        let alive = u32::from(((i * 7 + 3) % 32) < 18);
        out.push(CpuParticle {
            id: i,
            alive,
            cx,
            cy,
        });
    }
    out
}

fn particle_color(id: u32) -> [u8; 4] {
    let r = 0.25f32 + 0.70 * ((id & 7) as f32 / 7.0);
    let g = 0.30f32 + 0.65 * (((id >> 3) & 3) as f32 / 3.0);
    let b = 0.90f32 - 0.55 * ((id & 3) as f32 / 3.0);
    [unorm8(r), unorm8(g), unorm8(b), 255]
}

#[test]
fn entry885_uav_counter_particle_compaction_indirect_draw_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "uav_counter_indirect_draw";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    let (cs_spv, cs_b) = compile_hlsl_stage(
        "entry885_particle_compact_cs",
        PARTICLE_COMPACT_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry885_particle_draw_vs",
        PARTICLE_DRAW_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry885_particle_draw_ps",
        PARTICLE_DRAW_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_in_bind = find_binding(&cs_b, &[2], 0);
    let cs_out_bind = find_binding(&cs_b, &[4], 0);
    let cs_cnt_bind = find_binding(&cs_b, &[9], 0);
    let vs_surv_bind = find_binding(&vs_b, &[2], 0);

    let cs_pso = D3d12ExecComputePsoSpec {
        id: 885_201,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };
    let gfx_pso = base_gfx_pso(
        885_202,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let particles = build_particles();
    let expected_survivors: u32 = particles.iter().map(|p| p.alive).sum();
    assert_eq!(expected_survivors, 18);

    let mut in_bytes = Vec::with_capacity(32 * 16);
    for p in &particles {
        in_bytes.extend_from_slice(&p.id.to_le_bytes());
        in_bytes.extend_from_slice(&p.alive.to_le_bytes());
        in_bytes.extend_from_slice(&p.cx.to_le_bytes());
        in_bytes.extend_from_slice(&p.cy.to_le_bytes());
    }

    // D3D12_DRAW_ARGUMENTS: { VertexCountPerInstance=6, InstanceCount=0 (patched), StartVertex=0, StartInstance=0 }
    let mut init_indirect = Vec::with_capacity(16);
    init_indirect.extend_from_slice(&6u32.to_le_bytes());
    init_indirect.extend_from_slice(&0u32.to_le_bytes());
    init_indirect.extend_from_slice(&0u32.to_le_bytes());
    init_indirect.extend_from_slice(&0u32.to_le_bytes());

    let rb_pitch = aligned_pitch(IMG_W * 4);
    let rb_size = u64::from(rb_pitch * IMG_H);

    let in_upload_id = 885_2001;
    let indirect_upload_id = 885_2002;
    let compacted_buf_id = 885_2003;
    let counter_buf_id = 885_2004;
    let indirect_buf_id = 885_2005;
    let counter_rb_id = 885_2006;
    let rtv_id = 885_2007;
    let img_rb_id = 885_2008;

    let specs = vec![
        make_buffer_spec(in_upload_id, in_bytes.len() as u64, true, false),
        make_buffer_spec(indirect_upload_id, 256, true, false),
        make_buffer_spec(compacted_buf_id, 512, false, false),
        make_buffer_spec(counter_buf_id, 256, false, false),
        make_buffer_spec(indirect_buf_id, 256, false, false),
        make_buffer_spec(counter_rb_id, 256, false, true),
        make_tex2d_spec(
            rtv_id,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(img_rb_id, rb_size, false, true),
    ];

    let bg_color = [10u8, 12, 16, 255];
    let bg_clear = [
        bg_color[0] as f32 / 255.0,
        bg_color[1] as f32 / 255.0,
        bg_color[2] as f32 / 255.0,
        1.0,
    ];

    let cmds = vec![
        // Zero counter buffer and initialize indirect args buffer.
        barrier_cmd(
            counter_buf_id,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::FillBuffer {
            dst_id: counter_buf_id,
            dst_offset: 0,
            num_bytes: 16,
            pattern: vec![0, 0, 0, 0],
        },
        barrier_cmd(
            indirect_buf_id,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: indirect_buf_id,
            dst_offset: 0,
            src_id: indirect_upload_id,
            src_offset: 0,
            num_bytes: 16,
        },
        barrier_cmd(
            counter_buf_id,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            compacted_buf_id,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Compact surviving particles via AppendStructuredBuffer + atomic UavCounter.
        D3d12ExecCommand::Dispatch {
            pso_id: cs_pso.id,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cs_in_bind.spirv_binding,
                    kind: cs_in_bind.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: in_upload_id,
                        offset: 0,
                        size: in_bytes.len() as u64,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cs_out_bind.spirv_binding,
                    kind: cs_out_bind.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: compacted_buf_id,
                        offset: 0,
                        size: 512,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cs_cnt_bind.spirv_binding,
                    kind: cs_cnt_bind.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: counter_buf_id,
                        offset: 0,
                        size: 256,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        // Patch indirect InstanceCount (offset 4) directly from the GPU atomic counter.
        barrier_cmd(
            counter_buf_id,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            compacted_buf_id,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: indirect_buf_id,
            dst_offset: 4,
            src_id: counter_buf_id,
            src_offset: 0,
            num_bytes: 4,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: counter_rb_id,
            dst_offset: 0,
            src_id: counter_buf_id,
            src_offset: 0,
            num_bytes: 4,
        },
        barrier_cmd(
            indirect_buf_id,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        // Render surviving quads via DrawIndirect.
        barrier_cmd(
            rtv_id,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: rtv_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_clear,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rtv_id, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawIndirect {
            pso_id: gfx_pso.id,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: vs_surv_bind.spirv_binding,
                kind: vs_surv_bind.kind,
                stages: SHADER_STAGE_VERTEX_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: compacted_buf_id,
                    offset: 0,
                    size: 512,
                },
            }],
            arg_buf_id: indirect_buf_id,
            arg_offset: 0,
            count_buf_id: None,
            count_offset: 0,
            max_count: 1,
            stride: 16,
        },
        barrier_cmd(
            rtv_id,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: img_rb_id,
            dst_offset: 0,
            row_pitch: rb_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: rtv_id,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let result = exec
        .execute_batch(
            &specs,
            &[
                (in_upload_id, in_bytes.as_slice()),
                (indirect_upload_id, init_indirect.as_slice()),
            ],
            &[(counter_rb_id, 4), (img_rb_id, rb_size as usize)],
            &[gfx_pso],
            &[cs_pso],
            &cmds,
            None,
        )
        .expect("particle compaction + indirect draw batch");

    let cnt_bytes = find_rb(&result.readback_buffers, counter_rb_id);
    let gpu_surviving_count =
        u32::from_le_bytes([cnt_bytes[0], cnt_bytes[1], cnt_bytes[2], cnt_bytes[3]]);
    assert_eq!(
        gpu_surviving_count, expected_survivors,
        "{label} ({}): surviving counter mismatch",
        caps.device_name
    );

    // Build expected CPU reference image (order-independent disjoint 4x4 quads).
    let mut expected_img = vec![bg_color; (IMG_W * IMG_H) as usize];
    for p in &particles {
        if p.alive == 0 {
            continue;
        }
        let col = particle_color(p.id);
        let x0 = (p.cx as u32) - 2;
        let y0 = (p.cy as u32) - 2;
        for py in y0..(y0 + 4) {
            for px in x0..(x0 + 4) {
                expected_img[(py * IMG_W + px) as usize] = col;
            }
        }
    }

    let img = find_rb(&result.readback_buffers, img_rb_id);
    let mut exact_pixels = 0u32;
    let mut particle_pixels = 0u32;
    let mut max_diff = 0u8;

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let got = read_rgba8(img, rb_pitch, x, y);
            let exp = expected_img[(y * IMG_W + x) as usize];
            let d = max_rgba_diff(got, exp);
            max_diff = max_diff.max(d);
            assert!(
                d <= 1,
                "{label} ({}): pixel ({x},{y}) got={got:?} exp={exp:?}",
                caps.device_name
            );
            exact_pixels += 1;
            if exp != bg_color {
                particle_pixels += 1;
            }
        }
    }

    assert_eq!(exact_pixels, IMG_W * IMG_H);
    assert_eq!(particle_pixels, 18 * 16);
    eprintln!(
        "[entry885 PASS] {label} ({}): surviving={gpu_surviving_count}/32 pixels={exact_pixels}/4096 particle_px={particle_pixels} max_diff={max_diff} LSB",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            in_upload_id,
            indirect_upload_id,
            compacted_buf_id,
            counter_buf_id,
            indirect_buf_id,
            counter_rb_id,
            rtv_id,
            img_rb_id,
        ],
        label,
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: R8G8B8A8_UNORM_SRGB Hardware Linear-Space Blending Parity
// ============================================================================

const SRGB_VS_HLSL: &str = r#"
struct VsIn {
    float3 pos : POSITION;
};

struct VsOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};

VsOut main(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos, 1.0);
    o.uv = float2(input.pos.x * 0.5 + 0.5, 0.5 - input.pos.y * 0.5);
    return o;
}
"#;

const SRGB_PS_HLSL: &str = r#"
Texture2D<float4> g_tex : register(t0);
SamplerState g_samp : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};

float4 main(PsIn input) : SV_Target0 {
    return g_tex.Sample(g_samp, input.uv);
}
"#;

fn srgb_u8_to_linear(v: u8) -> f32 {
    let c = f32::from(v) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb_u8(l: f32) -> u8 {
    let c = l.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round() as u8
}

// 4 quadrants of (base_srgb, overlay_srgb) chosen to produce huge linear-vs-UNORM blend deltas.
const SRGB_BASE_QUADS: [[u8; 4]; 4] = [
    [0, 0, 0, 255], // Q0: black + white @ 50% -> linear sRGB=188 vs naive UNORM=128 (+60 LSB!)
    [240, 40, 12, 255], // Q1: bright warm red + cool cyan
    [32, 180, 64, 255], // Q2: mid green + deep magenta
    [200, 160, 220, 255], // Q3: soft lavender + dark navy
];

const SRGB_OVERLAY_QUADS: [[u8; 4]; 4] = [
    [255, 255, 255, 128], // Q0
    [20, 220, 245, 128],  // Q1
    [230, 24, 210, 160],  // Q2 (alpha ~0.627)
    [16, 32, 48, 96],     // Q3 (alpha ~0.376)
];

fn expected_srgb_blend(base: [u8; 4], over: [u8; 4]) -> ([u8; 4], [u8; 4]) {
    let a = f32::from(over[3]) / 255.0;
    let mut srgb_out = [0u8; 4];
    let mut naive_out = [0u8; 4];
    for ch in 0..3 {
        let lb = srgb_u8_to_linear(base[ch]);
        let lo = srgb_u8_to_linear(over[ch]);
        let lin_blend = a * lo + (1.0 - a) * lb;
        srgb_out[ch] = linear_to_srgb_u8(lin_blend);

        let nb = f32::from(base[ch]) / 255.0;
        let no = f32::from(over[ch]) / 255.0;
        naive_out[ch] = unorm8(a * no + (1.0 - a) * nb);
    }
    // Alpha channel is linear (src_blend_alpha=ONE, dst_blend_alpha=ZERO -> over.a).
    srgb_out[3] = over[3];
    naive_out[3] = over[3];
    (srgb_out, naive_out)
}

fn build_quad_tex_upload(quads: &[[u8; 4]; 4], pitch: u32) -> Vec<u8> {
    let mut buf = vec![0u8; (pitch * IMG_H) as usize];
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let q = (u32::from(y >= 32) * 2 + u32::from(x >= 32)) as usize;
            let px = quads[q];
            let off = (y * pitch + x * 4) as usize;
            buf[off..off + 4].copy_from_slice(&px);
        }
    }
    buf
}

#[test]
fn entry885_srgb_hw_linear_blend_parity_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "srgb_hw_linear_blend";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry885_srgb_vs",
        SRGB_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry885_srgb_ps",
        SRGB_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let tex_bind = find_binding(&ps_b, &[1], 0);
    let samp_bind = find_binding(&ps_b, &[3], 0);

    let pos_inputs = vec![("POSITION".to_string(), 0, 0)];
    let pos_elems = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_string(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
        instance_data_step_rate: 0,
    }];

    let merged = merge_bindings(&[&vs_b, &ps_b]);
    let opaque_pso = base_gfx_pso(
        885_301,
        vs_spv.clone(),
        Some(ps_spv.clone()),
        merged.clone(),
        pos_inputs.clone(),
        pos_elems.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
    );
    let mut blend_pso = base_gfx_pso(
        885_302,
        vs_spv,
        Some(ps_spv),
        merged,
        pos_inputs,
        pos_elems,
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
    );
    blend_pso.blend_enable[0] = true;
    blend_pso.src_blend[0] = D3D12_BLEND_SRC_ALPHA;
    blend_pso.dst_blend[0] = D3D12_BLEND_INV_SRC_ALPHA;
    blend_pso.blend_op[0] = D3D12_BLEND_OP_ADD;
    blend_pso.src_blend_alpha[0] = D3D12_BLEND_ONE;
    blend_pso.dst_blend_alpha[0] = D3D12_BLEND_ZERO;
    blend_pso.blend_op_alpha[0] = D3D12_BLEND_OP_ADD;

    let mut vb_bytes = Vec::new();
    push_fullscreen_pos3_quad(&mut vb_bytes);

    let pitch = aligned_pitch(IMG_W * 4);
    let tex_buf_size = u64::from(pitch * IMG_H);
    let base_upload = build_quad_tex_upload(&SRGB_BASE_QUADS, pitch);
    let over_upload = build_quad_tex_upload(&SRGB_OVERLAY_QUADS, pitch);

    let vb_id = 885_3001;
    let base_up_id = 885_3002;
    let over_up_id = 885_3003;
    let base_tex_id = 885_3004;
    let over_tex_id = 885_3005;
    let rtv_id = 885_3006;
    let rb_id = 885_3007;

    let specs = vec![
        make_buffer_spec(vb_id, vb_bytes.len() as u64, true, false),
        make_buffer_spec(base_up_id, tex_buf_size, true, false),
        make_buffer_spec(over_up_id, tex_buf_size, true, false),
        make_tex2d_spec(
            base_tex_id,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
            false,
            false,
        ),
        make_tex2d_spec(
            over_tex_id,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
            false,
            false,
        ),
        make_tex2d_spec(
            rtv_id,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
            false,
            true,
        ),
        make_buffer_spec(rb_id, tex_buf_size, false, true),
    ];

    let make_sampler_slot = || D3d12ExecBoundSlot {
        spirv_binding: samp_bind.spirv_binding,
        kind: samp_bind.kind,
        stages: SHADER_STAGE_FRAGMENT_BIT,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
            address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 1,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 0.0,
        },
    };

    let make_tex_slot = |res_id: u64| D3d12ExecBoundSlot {
        spirv_binding: tex_bind.spirv_binding,
        kind: tex_bind.kind,
        stages: SHADER_STAGE_FRAGMENT_BIT,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id: res_id,
            most_detailed_mip: 0,
            mip_levels: 1,
            dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size: 1,
        },
    };

    let cmds = vec![
        barrier_cmd(
            base_tex_id,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        barrier_cmd(
            over_tex_id,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: base_tex_id,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: base_up_id,
            src_offset: 0,
            row_pitch: pitch,
            width: IMG_W,
            height: IMG_H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: over_tex_id,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: over_up_id,
            src_offset: 0,
            row_pitch: pitch,
            width: IMG_W,
            height: IMG_H,
            depth: 1,
        },
        barrier_cmd(
            base_tex_id,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            over_tex_id,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            rtv_id,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: rtv_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rtv_id, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(vb_id, 0, 12)],
        },
        // Pass 1: opaque sRGB base texture -> sRGB RTV.
        D3d12ExecCommand::DrawInstanced {
            pso_id: opaque_pso.id,
            bindings: vec![make_tex_slot(base_tex_id), make_sampler_slot()],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 2: linear-space alpha blend of sRGB overlay over sRGB base.
        D3d12ExecCommand::DrawInstanced {
            pso_id: blend_pso.id,
            bindings: vec![make_tex_slot(over_tex_id), make_sampler_slot()],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            rtv_id,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch: pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: rtv_id,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let result = exec
        .execute_batch(
            &specs,
            &[
                (vb_id, vb_bytes.as_slice()),
                (base_up_id, base_upload.as_slice()),
                (over_up_id, over_upload.as_slice()),
            ],
            &[(rb_id, tex_buf_size as usize)],
            &[opaque_pso, blend_pso],
            &[],
            &cmds,
            None,
        )
        .expect("srgb linear blend batch");

    let img = find_rb(&result.readback_buffers, rb_id);
    let mut exact_pixels = 0u32;
    let mut max_diff = 0u8;
    let mut max_naive_gap = 0u8;

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let q = (u32::from(y >= 32) * 2 + u32::from(x >= 32)) as usize;
            let (exp_srgb, naive_unorm) =
                expected_srgb_blend(SRGB_BASE_QUADS[q], SRGB_OVERLAY_QUADS[q]);
            let got = read_rgba8(img, pitch, x, y);
            let d = max_rgba_diff(got, exp_srgb);
            let naive_gap = max_rgba_diff(got, naive_unorm);
            max_diff = max_diff.max(d);
            max_naive_gap = max_naive_gap.max(naive_gap);
            assert!(
                d <= 1,
                "{label} ({}): pixel ({x},{y}) q={q} got={got:?} exp_srgb={exp_srgb:?} (naive_unorm={naive_unorm:?})",
                caps.device_name
            );
            exact_pixels += 1;
        }
    }

    assert_eq!(exact_pixels, IMG_W * IMG_H);
    assert!(
        max_naive_gap >= 55,
        "{label} ({}): expected hardware sRGB blending to diverge strongly from naive UNORM blending, got max_naive_gap={max_naive_gap}",
        caps.device_name
    );
    eprintln!(
        "[entry885 PASS] {label} ({}): pixels={exact_pixels}/4096 max_srgb_diff={max_diff} LSB max_naive_unorm_gap={max_naive_gap} LSB",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            vb_id,
            base_up_id,
            over_up_id,
            base_tex_id,
            over_tex_id,
            rtv_id,
            rb_id,
        ],
        label,
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: Persistent VkPipelineCache Cold-Save -> Warm-Reload Bit-Exact Parity
// ============================================================================

const CACHE_GEN_CS_HLSL: &str = r#"
RWTexture2D<float4> g_out : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x < 64u && dtid.y < 64u) {
        float fx = (float)dtid.x / 63.0;
        float fy = (float)dtid.y / 63.0;
        float checker = (((dtid.x >> 3u) + (dtid.y >> 3u)) & 1u) != 0u ? 0.85 : 0.35;
        g_out[dtid.xy] = float4(fx * checker, fy * checker, 0.25 + 0.5 * (1.0 - fx), 1.0);
    }
}
"#;

const CACHE_POST_PS_HLSL: &str = r#"
Texture2D<float4> g_tex : register(t0);
SamplerState g_samp : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};

float4 main(PsIn input) : SV_Target0 {
    float4 c = g_tex.Sample(g_samp, input.uv);
    float2 d = input.uv - float2(0.5, 0.5);
    float vig = 1.0 - dot(d, d) * 0.8;
    return float4(saturate(c.rgb * vig + float3(0.05, 0.03, 0.08)), 1.0);
}
"#;

#[allow(clippy::too_many_arguments)]
fn run_cached_multi_pso_frame(
    exec: &mut D3d12VkExecutor,
    cs_spv: &[u32],
    cs_b: &[D3d12ExecShaderBindingSpec],
    vs_spv: &[u32],
    vs_b: &[D3d12ExecShaderBindingSpec],
    ps_spv: &[u32],
    ps_b: &[D3d12ExecShaderBindingSpec],
    label: &str,
) -> Vec<u8> {
    let cs_uav_bind = find_binding(cs_b, &[10], 0);
    let ps_tex_bind = find_binding(ps_b, &[1], 0);
    let ps_samp_bind = find_binding(ps_b, &[3], 0);

    let cs_pso = D3d12ExecComputePsoSpec {
        id: 885_401,
        cs_spirv: cs_spv.to_vec(),
        bindings: cs_b.to_vec(),
    };
    let gfx_pso = base_gfx_pso(
        885_402,
        vs_spv.to_vec(),
        Some(ps_spv.to_vec()),
        merge_bindings(&[vs_b, ps_b]),
        vec![("POSITION".to_string(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            instance_data_step_rate: 0,
        }],
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let mut vb_bytes = Vec::new();
    push_fullscreen_pos3_quad(&mut vb_bytes);

    let pitch = aligned_pitch(IMG_W * 4);
    let rb_size = u64::from(pitch * IMG_H);

    let vb_id = 885_4001;
    let uav_tex_id = 885_4002;
    let rtv_id = 885_4003;
    let rb_id = 885_4004;

    let specs = vec![
        make_buffer_spec(vb_id, vb_bytes.len() as u64, true, false),
        make_tex2d_spec(
            uav_tex_id,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            rtv_id,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(rb_id, rb_size, false, true),
    ];

    let cmds = vec![
        barrier_cmd(
            uav_tex_id,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: cs_pso.id,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: cs_uav_bind.spirv_binding,
                kind: cs_uav_bind.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: uav_tex_id,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                },
            }],
            x: IMG_W / 8,
            y: IMG_H / 8,
            z: 1,
        },
        barrier_cmd(
            uav_tex_id,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            rtv_id,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: rtv_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rtv_id, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(vb_id, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: gfx_pso.id,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: ps_tex_bind.spirv_binding,
                    kind: ps_tex_bind.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: uav_tex_id,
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
                    spirv_binding: ps_samp_bind.spirv_binding,
                    kind: ps_samp_bind.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::Sampler {
                        filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                        address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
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
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            rtv_id,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch: pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: rtv_id,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let result = exec
        .execute_batch(
            &specs,
            &[(vb_id, vb_bytes.as_slice())],
            &[(rb_id, rb_size as usize)],
            &[gfx_pso],
            &[cs_pso],
            &cmds,
            None,
        )
        .expect("cached multi-PSO frame");

    let img = find_rb(&result.readback_buffers, rb_id).to_vec();
    cleanup_and_check_leaks(exec, &[vb_id, uav_tex_id, rtv_id, rb_id], label);
    img
}

#[test]
fn entry885_pipeline_cache_cold_save_warm_reload_parity_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "pipeline_cache_cold_warm";
    let cache_dir = temp_cache_dir(label);

    let (cs_spv, cs_b) = compile_hlsl_stage(
        "entry885_cache_gen_cs",
        CACHE_GEN_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry885_cache_post_vs",
        SRGB_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry885_cache_post_ps",
        CACHE_POST_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    // 1) Cold executor: fresh cache dir -> cache miss -> executes compute + graphics -> Drop saves .alpc.
    let Some((mut exec1, caps)) = open_executor_in_dir("pipeline_cache_cold", &cache_dir) else {
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    };
    let stats_before_cold = exec1.cache_stats();
    assert!(
        !stats_before_cold.pipeline_cache_loaded_from_disk,
        "{label}: expected cold cache miss on fresh directory"
    );
    assert!(stats_before_cold.pipeline_cache_disk_misses >= 1);

    let cold_pixels = run_cached_multi_pso_frame(
        &mut exec1,
        &cs_spv,
        &cs_b,
        &vs_spv,
        &vs_b,
        &ps_spv,
        &ps_b,
        "pipeline_cache_cold",
    );
    let stats_after_cold = exec1.cache_stats();
    assert!(
        stats_after_cold.pipelines_compiled >= 2,
        "{label}: expected >= 2 compiled pipelines on cold run, got {}",
        stats_after_cold.pipelines_compiled
    );
    // Drop exec1 cleanly so Drop flushes VkPipelineCache to disk automatically.
    drop(exec1);

    // Verify persisted .alpc cache file exists and is non-empty.
    let pipe_dir = cache_dir.join("pipelines");
    let alpc_files: Vec<(PathBuf, u64)> = std::fs::read_dir(&pipe_dir)
        .expect("read pipelines cache dir")
        .filter_map(Result::ok)
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("alpc"))
        .map(|e| {
            let len = e.metadata().map(|m| m.len()).unwrap_or(0);
            (e.path(), len)
        })
        .collect();
    assert!(
        !alpc_files.is_empty(),
        "{label} ({}): expected persisted .alpc file in {}",
        caps.device_name,
        pipe_dir.display()
    );
    let cache_file_bytes = alpc_files[0].1;
    assert!(
        cache_file_bytes > 44,
        "{label} ({}): expected persisted .alpc payload > 44-byte header, got {cache_file_bytes}",
        caps.device_name
    );

    // 2) Warm executor: same cache dir -> loads persisted VkPipelineCache from disk -> bit-exact parity.
    let (mut exec2, _caps2) =
        open_executor_in_dir("pipeline_cache_warm", &cache_dir).expect("reopen warm executor");
    let stats_warm = exec2.cache_stats();
    assert!(
        stats_warm.pipeline_cache_loaded_from_disk,
        "{label} ({}): warm executor did not load persisted pipeline cache from disk",
        caps.device_name
    );
    assert!(
        stats_warm.pipeline_cache_loaded_bytes > 0,
        "{label} ({}): warm executor loaded 0 bytes from pipeline cache",
        caps.device_name
    );

    let warm_pixels = run_cached_multi_pso_frame(
        &mut exec2,
        &cs_spv,
        &cs_b,
        &vs_spv,
        &vs_b,
        &ps_spv,
        &ps_b,
        "pipeline_cache_warm",
    );
    drop(exec2);
    let _ = std::fs::remove_dir_all(&cache_dir);

    assert_eq!(
        cold_pixels, warm_pixels,
        "{label} ({}): warm pipeline-cache reload diverged from cold run!",
        caps.device_name
    );

    // Also verify against analytical CPU reference so both cold & warm are proven non-trivial.
    let pitch = aligned_pitch(IMG_W * 4);
    let mut ref_ok = 0u32;
    let mut max_ref_diff = 0u8;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let fx = x as f32 / 63.0;
            let fy = y as f32 / 63.0;
            let checker = if (((x >> 3) + (y >> 3)) & 1) != 0 {
                0.85f32
            } else {
                0.35f32
            };
            let cr = f32::from(unorm8(fx * checker)) / 255.0;
            let cg = f32::from(unorm8(fy * checker)) / 255.0;
            let cb = f32::from(unorm8(0.25 + 0.5 * (1.0 - fx))) / 255.0;
            let u = (x as f32 + 0.5) / 64.0;
            let v = (y as f32 + 0.5) / 64.0;
            let dx = u - 0.5;
            let dy = v - 0.5;
            let vig = 1.0 - (dx * dx + dy * dy) * 0.8;
            let exp = [
                unorm8((cr * vig + 0.05).clamp(0.0, 1.0)),
                unorm8((cg * vig + 0.03).clamp(0.0, 1.0)),
                unorm8((cb * vig + 0.08).clamp(0.0, 1.0)),
                255,
            ];
            let got = read_rgba8(&warm_pixels, pitch, x, y);
            let d = max_rgba_diff(got, exp);
            max_ref_diff = max_ref_diff.max(d);
            assert!(
                d <= 2,
                "{label} ({}): pixel ({x},{y}) got={got:?} exp={exp:?}",
                caps.device_name
            );
            ref_ok += 1;
        }
    }

    assert_eq!(ref_ok, IMG_W * IMG_H);
    eprintln!(
        "[entry885 PASS] {label} ({}): alpc_file_bytes={cache_file_bytes} warm_loaded_bytes={} cold_vs_warm=4096/4096 bit-exact (0 LSB) ref_max_diff={max_ref_diff} LSB",
        caps.device_name, stats_warm.pipeline_cache_loaded_bytes
    );
}
