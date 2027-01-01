//! Entry #893: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **Compute 4-Bit Stable Radix-Sort Multi-Pass (2 Passes Covering 8-Bit Keys over 256 Elements) (`entry893_compute_4bit_radix_sort_256_dual_adapter`):**
//!    - Uploads 256 deterministic `(key, payload)` pairs spanning 8-bit keys (`0..=255`) with
//!      deliberate duplicate keys and duplicate nibbles to exercise stability across passes.
//!    - Executes two 4-bit radix passes (`shift=0` for bits `0..3`, then `shift=4` for bits
//!      `4..7`), each dispatching histogram (`groupshared` `InterlockedAdd`) -> UAV barrier ->
//!      exclusive prefix sum -> UAV barrier -> stable scatter -> UAV barrier.
//!    - Verifies exact `256/256` stably sorted `(key, payload)` parity against CPU stable sort
//!      + zero-leak teardown.
//!
//! 2. **2-Pass Separable `R32G32B32A32_FLOAT` 7-Tap Gaussian Blur (`entry893_separable_fp32_gaussian_blur_dual_adapter`):**
//!    - Uploads a sharp impulse + step pattern (including HDR and negative float values) to a
//!      `64x64` `R32G32B32A32_FLOAT` texture.
//!    - Executes a horizontal 7-tap `cs_6_0` Gaussian pass into an intermediate FP32 texture,
//!      transitions UAV -> SRV, then executes a vertical 7-tap `cs_6_0` Gaussian pass into the
//!      output FP32 texture.
//!    - Verifies floating-point parity (`< 1e-4` max error across all `4096 * 4 = 16384` floats)
//!      against CPU separable reference + zero-leak teardown.
//!
//! 3. **Odd-Dimension (`13x17` and `37x29`) `CopyTextureRegion` Upload + GPU Pass + Readback 256-Byte Row Pitch Stress (`entry893_odd_dim_copy_texture_region_pitch_parity_dual_adapter`):**
//!    - Uploads odd-width `R8G8B8A8_UNORM` textures (`13x17` with 204B/row padding and `37x29`
//!      with 108B/row padding) using D3D12 256-byte row-pitch alignment with poison padding
//!      bytes (`0xDE, 0xAD, 0xBE, 0xEF`) in the staging slack.
//!    - Runs a `cs_6_0` channel-transform shader, reads back with 256-byte row pitch, and
//!      verifies exact `0 LSB` pixel parity across all `221 + 1073 = 1294` pixels with zero
//!      cross-row stride drift + zero-leak teardown.
//!
//! 4. **Rasterizer State Matrix (`CULL_MODE_NONE` / `FRONT` / `BACK` x `FrontCounterClockwise = false/true` + `FILL_MODE_WIREFRAME`) (`entry893_rasterizer_cull_winding_wireframe_matrix_dual_adapter`):**
//!    - Renders CW and CCW colored triangles across 4 quadrants of a `64x64` `R8G8B8A8_UNORM`
//!      render target under all 6 cull/winding combinations, plus a large centered wireframe
//!      triangle (skipping only the wireframe sub-check if the adapter lacks `fillModeNonSolid`).
//!    - Verifies exact cull/winding visibility across all 24 quadrant-state cells and wireframe
//!      hollow-interior + lit-edge parity + zero-leak teardown.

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

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILL_MODE_WIREFRAME: u32 = 2;
const D3D12_FILL_MODE_SOLID: u32 = 3;

const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CULL_MODE_FRONT: u32 = 2;
const D3D12_CULL_MODE_BACK: u32 = 3;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;

const D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA: u32 = 0;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

struct AdapterCaps {
    device_name: String,
    vendor_id: u32,
    device_id: u32,
    fill_mode_non_solid: bool,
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
    let dir = std::env::temp_dir().join(format!("al_entry893_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor_in_dir(label: &str, cache_dir: &Path) -> Option<(D3d12VkExecutor, AdapterCaps)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry893 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let fill_mode_non_solid = vk_dev.supports_fill_mode_non_solid();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        vendor_id: info.vendor_id,
        device_id: info.device_id,
        fill_mode_non_solid,
    };
    eprintln!(
        "[entry893] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} fillModeNonSolid={}",
        caps.device_name, caps.vendor_id, caps.device_id, caps.fill_mode_non_solid,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry893 skip] {label}: executor init failed ({e:?})");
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
fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_format: u32,
    fill_mode: u32,
    cull_mode: u32,
    front_ccw: bool,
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
        fill_mode,
        cull_mode,
        front_ccw,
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
        "[entry893 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
        mat_res.len(),
        mat_heaps.len(),
    );
    assert_eq!(ring.active_slab_count, 0, "{label}: leaked active slabs");
    assert_eq!(ring.resident_slab_bytes, 0, "{label}: leaked slab bytes");
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: leaked pending resources"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: leaked pending slabs"
    );
    assert_eq!(tracked, 0, "{label}: leaked tracked bytes");
    assert_eq!(recycled, (0, 0), "{label}: leaked recycled slabs");
    assert!(mat_res.is_empty(), "{label}: leaked materialized resources");
    assert!(mat_heaps.is_empty(), "{label}: leaked materialized heaps");
}

// =============================================================================
// Test 1: Compute 4-Bit Stable Radix-Sort Multi-Pass (2 Passes, 256 Elements)
// =============================================================================

#[test]
fn entry893_compute_4bit_radix_sort_256_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "radix_sort_256";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const HIST_CS_HLSL: &str = r#"
cbuffer SortParams : register(b0) {
    uint g_shift;
    uint g_pad0;
    uint g_pad1;
    uint g_pad2;
};
StructuredBuffer<uint> g_src : register(t0);
RWStructuredBuffer<uint> g_hist : register(u0);

groupshared uint s_hist[16];

[numthreads(256, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID) {
    if (gtid.x < 16u) {
        s_hist[gtid.x] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint key = g_src[tid.x * 2u];
    uint digit = (key >> g_shift) & 15u;
    InterlockedAdd(s_hist[digit], 1u);

    GroupMemoryBarrierWithGroupSync();

    if (gtid.x < 16u) {
        g_hist[gtid.x] = s_hist[gtid.x];
    }
}
"#;

    const PREFIX_CS_HLSL: &str = r#"
StructuredBuffer<uint> g_hist : register(t0);
RWStructuredBuffer<uint> g_offsets : register(u0);

groupshared uint s_scan[16];

[numthreads(16, 1, 1)]
void CSMain(uint3 gtid : SV_GroupThreadID) {
    uint idx = gtid.x;
    s_scan[idx] = g_hist[idx];
    GroupMemoryBarrierWithGroupSync();

    uint sum = 0u;
    for (uint i = 0u; i < idx; ++i) {
        sum += s_scan[i];
    }
    g_offsets[idx] = sum;
}
"#;

    const SCATTER_CS_HLSL: &str = r#"
cbuffer SortParams : register(b0) {
    uint g_shift;
    uint g_pad0;
    uint g_pad1;
    uint g_pad2;
};
StructuredBuffer<uint> g_src : register(t0);
StructuredBuffer<uint> g_offsets : register(t1);
RWStructuredBuffer<uint> g_dst : register(u0);

[numthreads(16, 1, 1)]
void CSMain(uint3 gtid : SV_GroupThreadID) {
    uint bucket = gtid.x;
    uint dst_idx = g_offsets[bucket];
    for (uint i = 0u; i < 256u; ++i) {
        uint key = g_src[i * 2u];
        uint digit = (key >> g_shift) & 15u;
        if (digit == bucket) {
            uint payload = g_src[i * 2u + 1u];
            g_dst[dst_idx * 2u] = key;
            g_dst[dst_idx * 2u + 1u] = payload;
            dst_idx += 1u;
        }
    }
}
"#;

    let (hist_spv, hist_bindings) = compile_hlsl_stage(
        "entry893_radix_hist_cs",
        HIST_CS_HLSL,
        "CSMain",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let b_hist_cb = find_binding(&hist_bindings, &[0], 0);
    let b_hist_src = find_binding(&hist_bindings, &[2], 0);
    let b_hist_out = find_binding(&hist_bindings, &[4], 0);

    let (prefix_spv, prefix_bindings) = compile_hlsl_stage(
        "entry893_radix_prefix_cs",
        PREFIX_CS_HLSL,
        "CSMain",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let b_pref_hist = find_binding(&prefix_bindings, &[2], 0);
    let b_pref_out = find_binding(&prefix_bindings, &[4], 0);

    let (scatter_spv, scatter_bindings) = compile_hlsl_stage(
        "entry893_radix_scatter_cs",
        SCATTER_CS_HLSL,
        "CSMain",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let b_scat_cb = find_binding(&scatter_bindings, &[0], 0);
    let b_scat_src = find_binding(&scatter_bindings, &[2], 0);
    let b_scat_off = find_binding(&scatter_bindings, &[2], 1);
    let b_scat_dst = find_binding(&scatter_bindings, &[4], 0);

    let pso_hist = D3d12ExecComputePsoSpec {
        id: 893_1001,
        cs_spirv: hist_spv,
        bindings: hist_bindings,
    };
    let pso_prefix = D3d12ExecComputePsoSpec {
        id: 893_1002,
        cs_spirv: prefix_spv,
        bindings: prefix_bindings,
    };
    let pso_scatter = D3d12ExecComputePsoSpec {
        id: 893_1003,
        cs_spirv: scatter_spv,
        bindings: scatter_bindings,
    };

    // Build 256 deterministic (key, payload) pairs spanning 0..=255 with deliberate duplicates
    // so both nibble passes and cross-pass stability are strictly exercised.
    const ELEM_COUNT: usize = 256;
    const DATA_BYTES: u64 = (ELEM_COUNT * 2 * 4) as u64; // 2048 bytes
    const HIST_BYTES: u64 = 256;

    let mut input_pairs: Vec<(u32, u32)> = Vec::with_capacity(ELEM_COUNT);
    for i in 0..ELEM_COUNT as u32 {
        let key = if i < 160 {
            ((i.wrapping_mul(73).wrapping_add(19)) ^ (i >> 2)) & 0xFF
        } else if i < 240 {
            // Deliberately duplicate earlier keys across different original indices.
            let src_i = (i - 160) * 2;
            ((src_i.wrapping_mul(73).wrapping_add(19)) ^ (src_i >> 2)) & 0xFF
        } else {
            // Cover extreme boundary keys (0x00, 0x0F, 0xF0, 0xFF) multiple times.
            match i % 4 {
                0 => 0x00,
                1 => 0x0F,
                2 => 0xF0,
                _ => 0xFF,
            }
        };
        let payload = 0xA000_0000 | (i << 8) | key;
        input_pairs.push((key, payload));
    }

    let mut upload_bytes = Vec::with_capacity(DATA_BYTES as usize);
    for &(k, p) in &input_pairs {
        upload_bytes.extend_from_slice(&k.to_le_bytes());
        upload_bytes.extend_from_slice(&p.to_le_bytes());
    }

    // CPU stable radix-sort reference (2 nibble passes matching GPU passes).
    let mut cpu_sorted = input_pairs.clone();
    for shift in [0u32, 4u32] {
        let mut buckets: [Vec<(u32, u32)>; 16] = std::array::from_fn(|_| Vec::new());
        for pair in cpu_sorted {
            let digit = ((pair.0 >> shift) & 0xF) as usize;
            buckets[digit].push(pair);
        }
        cpu_sorted = buckets.into_iter().flatten().collect();
    }
    let mut std_stable = input_pairs.clone();
    std_stable.sort_by_key(|&(k, _)| k);
    assert_eq!(
        cpu_sorted, std_stable,
        "CPU radix reference must match Rust stable sort"
    );

    let id_up = 893_1101;
    let id_buf_a = 893_1102;
    let id_buf_b = 893_1103;
    let id_hist = 893_1104;
    let id_offsets = 893_1105;
    let id_rb = 893_1106;

    let specs = vec![
        make_buffer_spec(id_up, DATA_BYTES, true, false),
        make_buffer_spec(id_buf_a, DATA_BYTES, false, false),
        make_buffer_spec(id_buf_b, DATA_BYTES, false, false),
        make_buffer_spec(id_hist, HIST_BYTES, false, false),
        make_buffer_spec(id_offsets, HIST_BYTES, false, false),
        make_buffer_spec(id_rb, DATA_BYTES, false, true),
    ];

    let mut cmds = vec![
        barrier_cmd(
            id_buf_a,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: id_buf_a,
            dst_offset: 0,
            src_id: id_up,
            src_offset: 0,
            num_bytes: DATA_BYTES,
        },
        barrier_cmd(
            id_buf_a,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            id_buf_b,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            id_hist,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            id_offsets,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
    ];

    // Two 4-bit radix passes:
    // Pass 0 (shift=0): buf_a (SRV) -> buf_b (UAV)
    // Pass 1 (shift=4): buf_b (SRV) -> buf_a (UAV)
    for (pass_idx, &(shift, src_id, dst_id)) in
        [(0u32, id_buf_a, id_buf_b), (4u32, id_buf_b, id_buf_a)]
            .iter()
            .enumerate()
    {
        if pass_idx > 0 {
            cmds.push(barrier_cmd(
                src_id,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            ));
            cmds.push(barrier_cmd(
                dst_id,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ));
            cmds.push(barrier_cmd(
                id_hist,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ));
            cmds.push(barrier_cmd(
                id_offsets,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ));
        }

        // Stage 1: Histogram
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: pso_hist.id,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_hist_cb.spirv_binding,
                    kind: b_hist_cb.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants {
                        words: vec![shift, 0, 0, 0],
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_hist_src.spirv_binding,
                    kind: b_hist_src.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: src_id,
                        offset: 0,
                        size: DATA_BYTES,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_hist_out.spirv_binding,
                    kind: b_hist_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: id_hist,
                        offset: 0,
                        size: HIST_BYTES,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        });

        cmds.push(barrier_cmd(
            id_hist,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ));

        // Stage 2: Exclusive Prefix Sum
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: pso_prefix.id,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_pref_hist.spirv_binding,
                    kind: b_pref_hist.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: id_hist,
                        offset: 0,
                        size: HIST_BYTES,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_pref_out.spirv_binding,
                    kind: b_pref_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: id_offsets,
                        offset: 0,
                        size: HIST_BYTES,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        });

        cmds.push(barrier_cmd(
            id_offsets,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ));

        // Stage 3: Stable Scatter
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: pso_scatter.id,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_scat_cb.spirv_binding,
                    kind: b_scat_cb.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants {
                        words: vec![shift, 0, 0, 0],
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_scat_src.spirv_binding,
                    kind: b_scat_src.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: src_id,
                        offset: 0,
                        size: DATA_BYTES,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_scat_off.spirv_binding,
                    kind: b_scat_off.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: id_offsets,
                        offset: 0,
                        size: HIST_BYTES,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_scat_dst.spirv_binding,
                    kind: b_scat_dst.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: dst_id,
                        offset: 0,
                        size: DATA_BYTES,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        });

        // Explicit UAV barrier on dst after scatter.
        cmds.push(barrier_cmd(
            dst_id,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ));
    }

    // Final sorted output is in id_buf_a.
    cmds.push(barrier_cmd(
        id_buf_a,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: id_rb,
        dst_offset: 0,
        src_id: id_buf_a,
        src_offset: 0,
        num_bytes: DATA_BYTES,
    });

    let report = exec
        .execute_batch(
            &specs,
            &[(id_up, upload_bytes.as_slice())],
            &[(id_rb, DATA_BYTES as usize)],
            &[],
            &[pso_hist, pso_prefix, pso_scatter],
            &cmds,
            None,
        )
        .expect("radix sort execute_batch failed");

    let rb = find_rb(&report.readback_buffers, id_rb);
    assert_eq!(rb.len(), DATA_BYTES as usize);

    let mut gpu_sorted = Vec::with_capacity(ELEM_COUNT);
    for i in 0..ELEM_COUNT {
        let base = i * 8;
        let k = u32::from_le_bytes(rb[base..base + 4].try_into().unwrap());
        let p = u32::from_le_bytes(rb[base + 4..base + 8].try_into().unwrap());
        gpu_sorted.push((k, p));
    }

    let mut exact_matches = 0usize;
    let mut duplicate_pairs_checked = 0usize;
    for i in 0..ELEM_COUNT {
        assert_eq!(
            gpu_sorted[i], cpu_sorted[i],
            "radix sort mismatch at index {i}: gpu={:?} cpu={:?}",
            gpu_sorted[i], cpu_sorted[i]
        );
        exact_matches += 1;
        if i > 0 {
            assert!(
                gpu_sorted[i - 1].0 <= gpu_sorted[i].0,
                "keys not monotonic at {i}"
            );
            if gpu_sorted[i - 1].0 == gpu_sorted[i].0 {
                let prev_orig = (gpu_sorted[i - 1].1 >> 8) & 0xFF;
                let curr_orig = (gpu_sorted[i].1 >> 8) & 0xFF;
                assert!(
                    prev_orig < curr_orig,
                    "stability violated at {i} for key {}: prev_orig={prev_orig} curr_orig={curr_orig}",
                    gpu_sorted[i].0
                );
                duplicate_pairs_checked += 1;
            }
        }
    }

    eprintln!(
        "[entry893 pass] {label} on `{}`: exact={exact_matches}/{ELEM_COUNT}, stable_dup_pairs={duplicate_pairs_checked}",
        caps.device_name,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[id_up, id_buf_a, id_buf_b, id_hist, id_offsets, id_rb],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// =============================================================================
// Test 2: 2-Pass Separable R32G32B32A32_FLOAT 7-Tap Gaussian Blur
// =============================================================================

#[test]
fn entry893_separable_fp32_gaussian_blur_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "separable_fp32_blur";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const BLUR_H_CS_HLSL: &str = r#"
Texture2D<float4> g_in : register(t0);
RWTexture2D<float4> g_out : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 64u || tid.y >= 64u) {
        return;
    }
    int2 c = int2(tid.xy);
    float4 sum = g_in.Load(int3(c, 0)) * 0.32044686;
    sum += g_in.Load(int3(clamp(c.x - 1, 0, 63), c.y, 0)) * 0.23269218;
    sum += g_in.Load(int3(clamp(c.x + 1, 0, 63), c.y, 0)) * 0.23269218;
    sum += g_in.Load(int3(clamp(c.x - 2, 0, 63), c.y, 0)) * 0.08909618;
    sum += g_in.Load(int3(clamp(c.x + 2, 0, 63), c.y, 0)) * 0.08909618;
    sum += g_in.Load(int3(clamp(c.x - 3, 0, 63), c.y, 0)) * 0.01798821;
    sum += g_in.Load(int3(clamp(c.x + 3, 0, 63), c.y, 0)) * 0.01798821;
    g_out[tid.xy] = sum;
}
"#;

    const BLUR_V_CS_HLSL: &str = r#"
Texture2D<float4> g_in : register(t0);
RWTexture2D<float4> g_out : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 64u || tid.y >= 64u) {
        return;
    }
    int2 c = int2(tid.xy);
    float4 sum = g_in.Load(int3(c, 0)) * 0.32044686;
    sum += g_in.Load(int3(c.x, clamp(c.y - 1, 0, 63), 0)) * 0.23269218;
    sum += g_in.Load(int3(c.x, clamp(c.y + 1, 0, 63), 0)) * 0.23269218;
    sum += g_in.Load(int3(c.x, clamp(c.y - 2, 0, 63), 0)) * 0.08909618;
    sum += g_in.Load(int3(c.x, clamp(c.y + 2, 0, 63), 0)) * 0.08909618;
    sum += g_in.Load(int3(c.x, clamp(c.y - 3, 0, 63), 0)) * 0.01798821;
    sum += g_in.Load(int3(c.x, clamp(c.y + 3, 0, 63), 0)) * 0.01798821;
    g_out[tid.xy] = sum;
}
"#;

    let (h_spv, h_bindings) = compile_hlsl_stage(
        "entry893_blur_h_cs",
        BLUR_H_CS_HLSL,
        "CSMain",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let b_h_in = find_binding(&h_bindings, &[1], 0);
    let b_h_out = find_binding(&h_bindings, &[10], 0);

    let (v_spv, v_bindings) = compile_hlsl_stage(
        "entry893_blur_v_cs",
        BLUR_V_CS_HLSL,
        "CSMain",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let b_v_in = find_binding(&v_bindings, &[1], 0);
    let b_v_out = find_binding(&v_bindings, &[10], 0);

    let pso_h = D3d12ExecComputePsoSpec {
        id: 893_2001,
        cs_spirv: h_spv,
        bindings: h_bindings,
    };
    let pso_v = D3d12ExecComputePsoSpec {
        id: 893_2002,
        cs_spirv: v_spv,
        bindings: v_bindings,
    };

    const W: u32 = 64;
    const H: u32 = 64;
    let row_pitch = aligned_pitch(W * 16);
    assert_eq!(row_pitch, 1024);
    let total_bytes = (row_pitch * H) as usize;

    // Build sharp impulse + step pattern across all 4 FP32 channels (HDR + negative values).
    let mut src_img = vec![[0.0f32; 4]; (W * H) as usize];
    let mut upload_bytes = vec![0u8; total_bytes];
    for y in 0..H {
        for x in 0..W {
            let r = if x == 32 && y == 32 {
                16.0f32
            } else if x == 16 && y == 48 {
                -8.0f32
            } else {
                0.25f32
            };
            let g = if x < 32 { 2.5f32 } else { -1.25f32 };
            let b = if y < 32 { -3.0f32 } else { 4.75f32 };
            let a = if (x + y) < 64 { 1.5f32 } else { 0.125f32 };
            let px = [r, g, b, a];
            src_img[(y * W + x) as usize] = px;

            let off = (y * row_pitch + x * 16) as usize;
            for (c, &val) in px.iter().enumerate() {
                upload_bytes[off + c * 4..off + (c + 1) * 4].copy_from_slice(&val.to_le_bytes());
            }
        }
    }

    // CPU 2-pass separable reference.
    const WEIGHTS: [(i32, f32); 7] = [
        (0, 0.32044686),
        (-1, 0.23269218),
        (1, 0.23269218),
        (-2, 0.08909618),
        (2, 0.08909618),
        (-3, 0.01798821),
        (3, 0.01798821),
    ];

    let mut cpu_tmp = vec![[0.0f32; 4]; (W * H) as usize];
    for y in 0..H as i32 {
        for x in 0..W as i32 {
            let mut acc = [0.0f32; 4];
            for &(dx, w) in &WEIGHTS {
                let sx = (x + dx).clamp(0, (W - 1) as i32) as u32;
                let s = src_img[(y as u32 * W + sx) as usize];
                for c in 0..4 {
                    acc[c] += s[c] * w;
                }
            }
            cpu_tmp[(y as u32 * W + x as u32) as usize] = acc;
        }
    }

    let mut cpu_out = vec![[0.0f32; 4]; (W * H) as usize];
    for y in 0..H as i32 {
        for x in 0..W as i32 {
            let mut acc = [0.0f32; 4];
            for &(dy, w) in &WEIGHTS {
                let sy = (y + dy).clamp(0, (H - 1) as i32) as u32;
                let s = cpu_tmp[(sy * W + x as u32) as usize];
                for c in 0..4 {
                    acc[c] += s[c] * w;
                }
            }
            cpu_out[(y as u32 * W + x as u32) as usize] = acc;
        }
    }

    let id_up = 893_2101;
    let id_tex_in = 893_2102;
    let id_tex_tmp = 893_2103;
    let id_tex_out = 893_2104;
    let id_rb = 893_2105;

    let specs = vec![
        make_buffer_spec(id_up, total_bytes as u64, true, false),
        make_tex2d_spec(
            id_tex_in,
            W,
            H,
            1,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            id_tex_tmp,
            W,
            H,
            1,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            id_tex_out,
            W,
            H,
            1,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            false,
        ),
        make_buffer_spec(id_rb, total_bytes as u64, false, true),
    ];

    let cmds = vec![
        barrier_cmd(
            id_tex_in,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: id_tex_in,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: id_up,
            src_offset: 0,
            row_pitch,
            width: W,
            height: H,
            depth: 1,
        },
        barrier_cmd(
            id_tex_in,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            id_tex_tmp,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Pass 1: Horizontal 7-tap Gaussian blur (id_tex_in -> id_tex_tmp)
        D3d12ExecCommand::Dispatch {
            pso_id: pso_h.id,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_h_in.spirv_binding,
                    kind: b_h_in.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: id_tex_in,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_h_out.spirv_binding,
                    kind: b_h_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: id_tex_tmp,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    },
                },
            ],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        // UAV -> SRV barrier on intermediate FP32 texture
        barrier_cmd(
            id_tex_tmp,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            id_tex_out,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Pass 2: Vertical 7-tap Gaussian blur (id_tex_tmp -> id_tex_out)
        D3d12ExecCommand::Dispatch {
            pso_id: pso_v.id,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_v_in.spirv_binding,
                    kind: b_v_in.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: id_tex_tmp,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_v_out.spirv_binding,
                    kind: b_v_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: id_tex_out,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    },
                },
            ],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        barrier_cmd(
            id_tex_out,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb,
            dst_offset: 0,
            row_pitch,
            width: W,
            height: H,
            src_tex_id: id_tex_out,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let report = exec
        .execute_batch(
            &specs,
            &[(id_up, upload_bytes.as_slice())],
            &[(id_rb, total_bytes)],
            &[],
            &[pso_h, pso_v],
            &cmds,
            None,
        )
        .expect("separable FP32 blur execute_batch failed");

    let rb = find_rb(&report.readback_buffers, id_rb);
    assert_eq!(rb.len(), total_bytes);

    let mut max_err = 0.0f32;
    let mut floats_checked = 0usize;
    for y in 0..H {
        for x in 0..W {
            let off = (y * row_pitch + x * 16) as usize;
            let exp = cpu_out[(y * W + x) as usize];
            for (c, &exp_val) in exp.iter().enumerate() {
                let got_val =
                    f32::from_le_bytes(rb[off + c * 4..off + (c + 1) * 4].try_into().unwrap());
                assert!(
                    got_val.is_finite(),
                    "non-finite float at ({x},{y}) ch={c}: {got_val}"
                );
                let err = (got_val - exp_val).abs();
                if err > max_err {
                    max_err = err;
                }
                assert!(
                    err < 1e-4,
                    "FP32 blur mismatch at ({x},{y}) ch={c}: got={got_val} exp={exp_val} err={err}"
                );
                floats_checked += 1;
            }
        }
    }

    // Sanity check that the impulse actually spread in both X and Y (proving both passes ran).
    let center_r = f32::from_le_bytes(
        rb[(32 * row_pitch + 32 * 16) as usize..(32 * row_pitch + 32 * 16 + 4) as usize]
            .try_into()
            .unwrap(),
    );
    let diag_r = f32::from_le_bytes(
        rb[(33 * row_pitch + 33 * 16) as usize..(33 * row_pitch + 33 * 16 + 4) as usize]
            .try_into()
            .unwrap(),
    );
    assert!(
        center_r > 1.5 && center_r < 2.5,
        "expected blurred center impulse ~1.86, got {center_r}"
    );
    assert!(
        diag_r > 0.9 && diag_r < 1.3,
        "expected 2D diagonal impulse spread ~1.10, got {diag_r}"
    );

    eprintln!(
        "[entry893 pass] {label} on `{}`: floats={floats_checked}/16384 max_err={max_err:.2e} center_r={center_r:.4} diag_r={diag_r:.4}",
        caps.device_name,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[id_up, id_tex_in, id_tex_tmp, id_tex_out, id_rb],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// =============================================================================
// Test 3: Odd-Dimension (13x17, 37x29) CopyTextureRegion 256B Pitch Stress
// =============================================================================

#[test]
fn entry893_odd_dim_copy_texture_region_pitch_parity_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "odd_dim_pitch_parity";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const TRANSFORM_CS_HLSL: &str = r#"
cbuffer DimParams : register(b0) {
    uint g_width;
    uint g_height;
    uint g_pad0;
    uint g_pad1;
};
Texture2D<float4> g_in : register(t0);
RWTexture2D<float4> g_out : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= g_width || tid.y >= g_height) {
        return;
    }
    float4 c = g_in.Load(int3(tid.xy, 0));
    g_out[tid.xy] = float4(1.0 - c.b, c.r, 1.0 - c.g, c.a);
}
"#;

    let (cs_spv, cs_bindings) = compile_hlsl_stage(
        "entry893_odd_dim_cs",
        TRANSFORM_CS_HLSL,
        "CSMain",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let b_cb = find_binding(&cs_bindings, &[0], 0);
    let b_in = find_binding(&cs_bindings, &[1], 0);
    let b_out = find_binding(&cs_bindings, &[10], 0);

    let cs_pso = D3d12ExecComputePsoSpec {
        id: 893_3001,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    };

    let cases: [(u32, u32, u64); 2] = [(13, 17, 893_3100), (37, 29, 893_3200)];
    let mut all_res_ids = Vec::new();
    let mut total_pixels_verified = 0usize;

    for (w, h, base_id) in cases {
        let row_bytes = w * 4;
        let pitch = aligned_pitch(row_bytes);
        assert_eq!(pitch, 256, "expected 256B pitch for width={w}");
        let buf_len = (pitch * h) as usize;

        // Fill entire upload buffer with poison bytes so any pitch/stride bug leaks visibly.
        let mut upload_bytes = vec![0u8; buf_len];
        for chunk in upload_bytes.chunks_exact_mut(4) {
            chunk.copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        }

        let mut cpu_expected = vec![[0u8; 4]; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 19 + y * 7 + 13) & 0xFF) as u8;
                let g = ((x * 5 + y * 23 + 41) & 0xFF) as u8;
                let b = ((x * 11 + y * 13 + 79) & 0xFF) as u8;
                let a = (0x80 | ((x + y) & 0x7F)) as u8;
                let off = (y * pitch + x * 4) as usize;
                upload_bytes[off] = r;
                upload_bytes[off + 1] = g;
                upload_bytes[off + 2] = b;
                upload_bytes[off + 3] = a;

                // Lossless exact 8-bit UNORM transform: (255 - b, r, 255 - g, a)
                cpu_expected[(y * w + x) as usize] = [255 - b, r, 255 - g, a];
            }
        }

        let id_up = base_id + 1;
        let id_tex_in = base_id + 2;
        let id_tex_out = base_id + 3;
        let id_rb = base_id + 4;
        all_res_ids.extend_from_slice(&[id_up, id_tex_in, id_tex_out, id_rb]);

        let specs = vec![
            make_buffer_spec(id_up, buf_len as u64, true, false),
            make_tex2d_spec(id_tex_in, w, h, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, false),
            make_tex2d_spec(
                id_tex_out,
                w,
                h,
                1,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                false,
                false,
            ),
            make_buffer_spec(id_rb, buf_len as u64, false, true),
        ];

        let cmds = vec![
            barrier_cmd(
                id_tex_in,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
            D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: id_tex_in,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: id_up,
                src_offset: 0,
                row_pitch: pitch,
                width: w,
                height: h,
                depth: 1,
            },
            barrier_cmd(
                id_tex_in,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            ),
            barrier_cmd(
                id_tex_out,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
            D3d12ExecCommand::Dispatch {
                pso_id: cs_pso.id,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: b_cb.spirv_binding,
                        kind: b_cb.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::InlineConstants {
                            words: vec![w, h, 0, 0],
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: b_in.spirv_binding,
                        kind: b_in.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::TextureSrv {
                            resource_id: id_tex_in,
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
                        spirv_binding: b_out.spirv_binding,
                        kind: b_out.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageImage {
                            resource_id: id_tex_out,
                            mip_slice: 0,
                            first_array_slice: 0,
                            array_size: 1,
                            view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                        },
                    },
                ],
                x: w.div_ceil(8),
                y: h.div_ceil(8),
                z: 1,
            },
            barrier_cmd(
                id_tex_out,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: id_rb,
                dst_offset: 0,
                row_pitch: pitch,
                width: w,
                height: h,
                src_tex_id: id_tex_out,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let report = exec
            .execute_batch(
                &specs,
                &[(id_up, upload_bytes.as_slice())],
                &[(id_rb, buf_len)],
                &[],
                std::slice::from_ref(&cs_pso),
                &cmds,
                None,
            )
            .unwrap_or_else(|e| panic!("odd-dim ({w}x{h}) execute_batch failed: {e:?}"));

        let rb = find_rb(&report.readback_buffers, id_rb);
        assert_eq!(rb.len(), buf_len);

        for y in 0..h {
            for x in 0..w {
                let got = read_rgba8(rb, pitch, x, y);
                let exp = cpu_expected[(y * w + x) as usize];
                assert_eq!(
                    got, exp,
                    "odd-dim ({w}x{h}) pixel mismatch at ({x},{y}): got={got:?} exp={exp:?}"
                );
                total_pixels_verified += 1;
            }
        }
    }

    eprintln!(
        "[entry893 pass] {label} on `{}`: 13x17 (221px) + 37x29 (1073px) = {total_pixels_verified}/1294 exact 0-LSB pixels",
        caps.device_name,
    );

    cleanup_and_check_leaks(&mut exec, &all_res_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// =============================================================================
// Test 4: Rasterizer State Matrix (Cull x Winding + Wireframe)
// =============================================================================

#[test]
fn entry893_rasterizer_cull_winding_wireframe_matrix_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "rasterizer_cull_wireframe";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const VS_HLSL: &str = r#"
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
"#;

    const PS_HLSL: &str = r#"
struct PSIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 PSMain(PSIn input) : SV_Target0 {
    return input.col;
}
"#;

    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "entry893_rast_vs",
        VS_HLSL,
        "VSMain",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "entry893_rast_ps",
        PS_HLSL,
        "PSMain",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let merged_bindings = merge_bindings(&[&vs_bindings, &ps_bindings]);

    let vs_inputs = vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)];
    let input_elements = vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "COLOR".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 12,
            input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            instance_data_step_rate: 0,
        },
    ];

    // Vertex buffer:
    // Vertices 0..12: 4 quadrant triangles (Q0=CW Red, Q1=CCW Green, Q2=CCW Blue, Q3=CW Yellow).
    // Vertices 12..15: 1 large centered Cyan triangle for wireframe testing.
    let mut vb_bytes = Vec::new();
    let mut push_vert = |pos: [f32; 3], col: [f32; 4]| {
        for f in pos {
            vb_bytes.extend_from_slice(&f.to_le_bytes());
        }
        for f in col {
            vb_bytes.extend_from_slice(&f.to_le_bytes());
        }
    };

    // Q0 (top-left): CW, Red
    let red = [1.0, 0.0, 0.0, 1.0];
    push_vert([-0.5, 0.85, 0.5], red);
    push_vert([-0.15, 0.15, 0.5], red);
    push_vert([-0.85, 0.15, 0.5], red);

    // Q1 (top-right): CCW, Green
    let green = [0.0, 1.0, 0.0, 1.0];
    push_vert([0.5, 0.85, 0.5], green);
    push_vert([0.15, 0.15, 0.5], green);
    push_vert([0.85, 0.15, 0.5], green);

    // Q2 (bottom-left): CCW, Blue
    let blue = [0.0, 0.0, 1.0, 1.0];
    push_vert([-0.5, -0.15, 0.5], blue);
    push_vert([-0.85, -0.85, 0.5], blue);
    push_vert([-0.15, -0.85, 0.5], blue);

    // Q3 (bottom-right): CW, Yellow
    let yellow = [1.0, 1.0, 0.0, 1.0];
    push_vert([0.5, -0.15, 0.5], yellow);
    push_vert([0.85, -0.85, 0.5], yellow);
    push_vert([0.15, -0.85, 0.5], yellow);

    // Large centered triangle for wireframe: Cyan
    let cyan = [0.0, 1.0, 1.0, 1.0];
    push_vert([0.0, 0.82, 0.5], cyan);
    push_vert([0.82, -0.82, 0.5], cyan);
    push_vert([-0.82, -0.82, 0.5], cyan);

    const W: u32 = 64;
    const H: u32 = 64;
    const VERT_STRIDE: u32 = 28; // float3 + float4
    let pitch = aligned_pitch(W * 4);
    let frame_bytes = (pitch * H) as usize;

    // 6 cull x winding combinations: (name, cull_mode, front_ccw, cw_visible, ccw_visible)
    let matrix: [(&str, u32, bool, bool, bool); 6] = [
        ("NONE_CW", D3D12_CULL_MODE_NONE, false, true, true),
        ("NONE_CCW", D3D12_CULL_MODE_NONE, true, true, true),
        ("FRONT_CW", D3D12_CULL_MODE_FRONT, false, false, true),
        ("FRONT_CCW", D3D12_CULL_MODE_FRONT, true, true, false),
        ("BACK_CW", D3D12_CULL_MODE_BACK, false, true, false),
        ("BACK_CCW", D3D12_CULL_MODE_BACK, true, false, true),
    ];

    let mut gfx_psos = Vec::new();
    for (idx, &(_, cull_mode, front_ccw, _, _)) in matrix.iter().enumerate() {
        gfx_psos.push(make_gfx_pso(
            893_4001 + idx as u64,
            vs_spv.clone(),
            Some(ps_spv.clone()),
            merged_bindings.clone(),
            vs_inputs.clone(),
            input_elements.clone(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_FILL_MODE_SOLID,
            cull_mode,
            front_ccw,
        ));
    }
    let wireframe_pso_id = 893_4010u64;
    if caps.fill_mode_non_solid {
        gfx_psos.push(make_gfx_pso(
            wireframe_pso_id,
            vs_spv,
            Some(ps_spv),
            merged_bindings,
            vs_inputs,
            input_elements,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_FILL_MODE_WIREFRAME,
            D3D12_CULL_MODE_NONE,
            false,
        ));
    }

    let id_vb = 893_4101;
    let id_rtv = 893_4102;
    let num_passes = if caps.fill_mode_non_solid { 7 } else { 6 };
    let mut rb_ids = Vec::with_capacity(num_passes);
    let mut specs = vec![
        make_buffer_spec(id_vb, vb_bytes.len() as u64, true, false),
        make_tex2d_spec(id_rtv, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
    ];
    let mut rb_reqs = Vec::with_capacity(num_passes);
    for i in 0..num_passes {
        let rb_id = 893_4200 + i as u64;
        rb_ids.push(rb_id);
        specs.push(make_buffer_spec(rb_id, frame_bytes as u64, false, true));
        rb_reqs.push((rb_id, frame_bytes));
    }

    let bg_f = [10.0 / 255.0, 20.0 / 255.0, 30.0 / 255.0, 1.0];
    let bg_u8 = [10u8, 20, 30, 255];

    let mut cmds = Vec::new();
    for (pass_idx, &rb_id) in rb_ids.iter().enumerate() {
        let prev_state = if pass_idx == 0 {
            D3D12_RESOURCE_STATE_COMMON
        } else {
            D3D12_RESOURCE_STATE_COPY_SOURCE
        };
        cmds.push(barrier_cmd(
            id_rtv,
            prev_state,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ));
        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: id_rtv,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f,
            rects: Vec::new(),
        });
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: id_rtv,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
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
            views: vec![(id_vb, 0, VERT_STRIDE)],
        });

        if pass_idx < 6 {
            cmds.push(D3d12ExecCommand::DrawInstanced {
                pso_id: 893_4001 + pass_idx as u64,
                bindings: Vec::new(),
                vertex_count: 12,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            });
        } else {
            cmds.push(D3d12ExecCommand::DrawInstanced {
                pso_id: wireframe_pso_id,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 12,
                first_instance: 0,
            });
        }

        cmds.push(barrier_cmd(
            id_rtv,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ));
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: id_rtv,
            src_mip: 0,
            src_array_slice: 0,
        });
    }

    let report = exec
        .execute_batch(
            &specs,
            &[(id_vb, vb_bytes.as_slice())],
            &rb_reqs,
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("rasterizer state matrix execute_batch failed");

    // Verify all 6 cull/winding passes across 4 quadrants each (24 cells).
    let quadrants: [(&str, u32, u32, bool, [u8; 4]); 4] = [
        ("Q0_CW_Red", 0, 0, true, [255, 0, 0, 255]),
        ("Q1_CCW_Green", 32, 0, false, [0, 255, 0, 255]),
        ("Q2_CCW_Blue", 0, 32, false, [0, 0, 255, 255]),
        ("Q3_CW_Yellow", 32, 32, true, [255, 255, 0, 255]),
    ];

    let mut verified_cells = 0usize;
    for (idx, &(case_name, _, _, cw_vis, ccw_vis)) in matrix.iter().enumerate() {
        let rb = find_rb(&report.readback_buffers, rb_ids[idx]);
        for &(qname, qx, qy, is_cw, exp_col) in &quadrants {
            let should_vis = if is_cw { cw_vis } else { ccw_vis };
            let mut lit_pixels = 0usize;
            for y in qy..(qy + 32) {
                for x in qx..(qx + 32) {
                    let px = read_rgba8(rb, pitch, x, y);
                    if px != bg_u8 {
                        assert_eq!(
                            px, exp_col,
                            "{case_name} {qname}: unexpected color at ({x},{y}): got={px:?} exp={exp_col:?}"
                        );
                        lit_pixels += 1;
                    }
                }
            }
            // Centroid of each quadrant triangle is at (qx + 16, qy + 20).
            let center_px = read_rgba8(rb, pitch, qx + 16, qy + 20);
            if should_vis {
                assert_eq!(
                    center_px, exp_col,
                    "{case_name} {qname}: expected visible triangle at centroid ({},{}), got {center_px:?}",
                    qx + 16,
                    qy + 20
                );
                assert!(
                    lit_pixels >= 150,
                    "{case_name} {qname}: expected >= 150 lit pixels, got {lit_pixels}"
                );
            } else {
                assert_eq!(
                    lit_pixels, 0,
                    "{case_name} {qname}: expected culled (0 lit pixels), got {lit_pixels}"
                );
                assert_eq!(
                    center_px, bg_u8,
                    "{case_name} {qname}: expected background at centroid, got {center_px:?}"
                );
            }
            verified_cells += 1;
        }
    }

    // Verify wireframe pass if fillModeNonSolid is supported.
    let mut wireframe_summary = "skipped (!fillModeNonSolid)".to_string();
    if caps.fill_mode_non_solid {
        let rb = find_rb(&report.readback_buffers, rb_ids[6]);
        let cyan_u8 = [0u8, 255, 255, 255];

        // 1. Hollow interior: 9x9 box around centroid (32, 40) must be 100% background.
        for y in 36..45 {
            for x in 28..37 {
                let px = read_rgba8(rb, pitch, x, y);
                assert_eq!(
                    px, bg_u8,
                    "wireframe interior at ({x},{y}) should be hollow background, got {px:?}"
                );
            }
        }

        // 2. Count total cyan edge pixels (must be non-trivial outline, far less than solid fill ~1350px).
        let mut cyan_pixels = 0usize;
        let mut bottom_edge_lit = 0usize;
        for y in 0..H {
            for x in 0..W {
                let px = read_rgba8(rb, pitch, x, y);
                if px == cyan_u8 {
                    cyan_pixels += 1;
                    if (57..=59).contains(&y) && (10..=54).contains(&x) {
                        bottom_edge_lit += 1;
                    }
                } else {
                    assert_eq!(px, bg_u8, "wireframe unexpected pixel at ({x},{y}): {px:?}");
                }
            }
        }
        assert!(
            (80..600).contains(&cyan_pixels),
            "wireframe expected 80..600 cyan edge pixels, got {cyan_pixels}"
        );
        assert!(
            bottom_edge_lit >= 30,
            "wireframe expected >= 30 lit pixels along bottom edge, got {bottom_edge_lit}"
        );
        wireframe_summary =
            format!("PASS (hollow_9x9=0px, edge_px={cyan_pixels}, bottom_edge={bottom_edge_lit})");
    }

    eprintln!(
        "[entry893 pass] {label} on `{}`: cull_winding={verified_cells}/24 cells, wireframe={wireframe_summary}",
        caps.device_name,
    );

    let mut all_ids = vec![id_vb, id_rtv];
    all_ids.extend_from_slice(&rb_ids);
    cleanup_and_check_leaks(&mut exec, &all_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
