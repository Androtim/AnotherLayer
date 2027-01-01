//! Entry #880: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **Compute Groupshared Bitonic Sort (256 Keys) + `RWByteAddressBuffer` Atomic 16-Bin
//!    Histogram (`entry880_bitonic_sort_groupshared_atomic_histogram_dual_adapter`):**
//!    - Uploads 256 deterministic pseudo-random `u32` keys and a zero-initialized 16-bucket
//!      `RWByteAddressBuffer` histogram.
//!    - Dispatches a single `[numthreads(256, 1, 1)]` compute shader that loads keys into
//!      `groupshared uint s_keys[256]`, atomically increments the 16-bin histogram via
//!      `InterlockedAdd`, performs a full 8-stage bitonic sort synchronized with
//!      `GroupMemoryBarrierWithGroupSync()`, and writes the sorted keys out.
//!    - Verifies exact `256/256` sorted key parity, monotonic non-decreasing order, exact
//!      `16/16` bin parity (`sum == 256`), and zero-leak teardown.
//!
//! 2. **Integer Render Target (`R32_UINT` and `R32G32B32A32_UINT` Object-ID Picking Buffer) +
//!    `Texture2D<uint>::Load` / `Texture2D<uint4>::Load` Edge-Highlight Pass
//!    (`entry880_integer_rtv_object_id_picking_edge_highlight_dual_adapter`):**
//!    - Renders 4 distinct integer object IDs (`0x1111_0001..0x4444_0004`, with Object 4
//!      overlapping Objects 1-3 so both object-to-background and object-to-object boundaries
//!      exist) into a `64x64` unblended integer RTV.
//!    - Transitions `RENDER_TARGET -> PIXEL_SHADER_RESOURCE`, reads exact integer IDs via
//!      `Texture2D<uint>::Load` (`R32_UINT`) and `Texture2D<uint4>::Load` (`R32G32B32A32_UINT`,
//!      validating all 4 lanes), colorizes each ID, and highlights 4-neighbor ID boundaries.
//!    - Verifies exact `4096/4096` pixel parity for both integer RTV formats + zero-leak teardown.
//!
//! 3. **Full 7-Level Compute Mip-Chain Generation (`64x64 -> 32x32 -> 16x16 -> 8x8 -> 4x4 ->
//!    2x2 -> 1x1`) (`entry880_compute_mip_chain_7level_64_to_1_dual_adapter`):**
//!    - Uploads a 4-quadrant color pattern with `+/-16` checkerboard modulation to mip 0 of a
//!      7-mip `R8G8B8A8_UNORM` texture.
//!    - Iteratively dispatches a `2x2` box-filter compute shader from mip `N` (single-mip SRV)
//!      into mip `N+1` (single-mip UAV) using per-subresource `EnhancedBarriers` transitions.
//!    - Reads back every mip level `0..7` (`5461` total texels) and verifies exact parity down
//!      to mip 6 (`1x1` = `[128, 128, 88, 255]`) + zero-leak teardown.
//!
//! 4. **8-Frame Pipelined Ring-Buffer CBV Stress (`256`-byte Aligned Dynamic CBV Offsets +
//!    Timeline Fences) (`entry880_ring_buffer_cbv_8frame_pipeline_stress_dual_adapter`):**
//!    - Runs 8 consecutive asynchronous (`sync_wait: false`) frames sharing a single 4-slot
//!      (`1024`-byte) upload ring-buffer with `256`-byte aligned CBV views and a single 4-slot
//!      readback ring-buffer, synchronized via a monotonic `VK_KHR_timeline_semaphore` fence.
//!    - Waits on `frame - 4` before reusing each ring slot, reads back via
//!      `readback_buffer_slice_nowait`, and verifies `8/8` unique animated frames (`4096/4096`
//!      pixels per frame, `32768/32768` total pixels) + zero-leak teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecEnhancedBarrier,
    D3d12ExecEnhancedTextureBarrier, D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement,
    D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc,
    D3d12ExecUploadSlice, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::enhanced_barriers::{
    D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_COPY_SOURCE,
    D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_COPY_DEST,
    D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
    D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
    D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_NONE,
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

const DXGI_FORMAT_R32G32B32A32_UINT: u32 = 3;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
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
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;

const D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA: u32 = 0;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

const IMG_W: u32 = 64;
const IMG_H: u32 = 64;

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
    let dir = std::env::temp_dir().join(format!("al_entry880_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry880 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry880] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry880 skip] {label}: executor init failed ({e:?})");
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

fn push_rect_pos3_id_quad(
    out: &mut Vec<u8>,
    x0_px: u32,
    y0_px: u32,
    x1_px: u32,
    y1_px: u32,
    obj_id: u32,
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
        out.extend_from_slice(&obj_id.to_le_bytes());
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
        "[entry880 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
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
// Test 1: Compute Groupshared Bitonic Sort (256 Keys) + RWByteAddressBuffer
//         Atomic 16-Bin Histogram
// ============================================================================

fn generate_deterministic_keys(count: usize) -> Vec<u32> {
    let mut state: u32 = 0x9E37_79B9;
    let mut keys = Vec::with_capacity(count);
    for i in 0..count {
        // xorshift32 mixed with index to guarantee full 32-bit spread across all 16 top-nibble bins
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let mixed = state.wrapping_add((i as u32).wrapping_mul(0x27D4_EB2D));
        keys.push(mixed);
    }
    keys
}

#[test]
fn entry880_bitonic_sort_groupshared_atomic_histogram_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("bitonic_sort_histogram") else {
        return;
    };

    const KEY_COUNT: usize = 256;
    const BIN_COUNT: usize = 16;
    const KEYS_BYTES: u64 = (KEY_COUNT * 4) as u64;
    const HIST_BYTES: u64 = 256; // >= 16 * 4 = 64 bytes

    let cs_hlsl = r#"
StructuredBuffer<uint> InKeys : register(t0);
RWStructuredBuffer<uint> OutKeys : register(u0);
RWByteAddressBuffer Histogram : register(u1);

groupshared uint s_keys[256];

[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint key = InKeys[tid];
    s_keys[tid] = key;

    uint bin = (key >> 28u) & 15u;
    uint prev_val = 0u;
    Histogram.InterlockedAdd(bin * 4u, 1u, prev_val);

    GroupMemoryBarrierWithGroupSync();

    for (uint k = 2u; k <= 256u; k = k << 1u) {
        for (uint j = k >> 1u; j > 0u; j = j >> 1u) {
            uint ixj = tid ^ j;
            if (ixj > tid) {
                uint a = s_keys[tid];
                uint b = s_keys[ixj];
                bool asc = ((tid & k) == 0u);
                if ((asc && a > b) || (!asc && a < b)) {
                    s_keys[tid] = b;
                    s_keys[ixj] = a;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    OutKeys[tid] = s_keys[tid];
}
"#;

    let (cs_spv, cs_bindings) = compile_hlsl_stage(
        "entry880_bitonic_sort_cs",
        cs_hlsl,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );

    let b_in = find_binding(&cs_bindings, &[2], 0);
    let b_out = find_binding(&cs_bindings, &[4], 0);
    let b_hist = find_binding(&cs_bindings, &[4], 1);

    let input_keys = generate_deterministic_keys(KEY_COUNT);
    let mut expected_sorted = input_keys.clone();
    expected_sorted.sort_unstable();
    let mut expected_hist = [0u32; BIN_COUNT];
    for &k in &input_keys {
        expected_hist[((k >> 28) & 15) as usize] += 1;
    }
    assert_eq!(expected_hist.iter().sum::<u32>(), KEY_COUNT as u32);

    let mut in_bytes = Vec::with_capacity(KEYS_BYTES as usize);
    for &k in &input_keys {
        in_bytes.extend_from_slice(&k.to_le_bytes());
    }
    let zero_hist = vec![0u8; HIST_BYTES as usize];

    const UP_KEYS_ID: u64 = 880_1001;
    const DEV_IN_KEYS_ID: u64 = 880_1002;
    const DEV_OUT_KEYS_ID: u64 = 880_1003;
    const UP_HIST_ZERO_ID: u64 = 880_1004;
    const DEV_HIST_ID: u64 = 880_1005;
    const RB_KEYS_ID: u64 = 880_1006;
    const RB_HIST_ID: u64 = 880_1007;
    const PSO_SORT_ID: u64 = 880_1100;

    let resources = vec![
        make_buffer_spec(UP_KEYS_ID, KEYS_BYTES, true, false),
        make_buffer_spec(DEV_IN_KEYS_ID, KEYS_BYTES, false, false),
        make_buffer_spec(DEV_OUT_KEYS_ID, KEYS_BYTES, false, false),
        make_buffer_spec(UP_HIST_ZERO_ID, HIST_BYTES, true, false),
        make_buffer_spec(DEV_HIST_ID, HIST_BYTES, false, false),
        make_buffer_spec(RB_KEYS_ID, KEYS_BYTES, false, true),
        make_buffer_spec(RB_HIST_ID, HIST_BYTES, false, true),
    ];

    let cmp_psos = vec![D3d12ExecComputePsoSpec {
        id: PSO_SORT_ID,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    }];

    let cmds = vec![
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: DEV_IN_KEYS_ID,
            dst_offset: 0,
            src_id: UP_KEYS_ID,
            src_offset: 0,
            num_bytes: KEYS_BYTES,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: DEV_HIST_ID,
            dst_offset: 0,
            src_id: UP_HIST_ZERO_ID,
            src_offset: 0,
            num_bytes: HIST_BYTES,
        },
        barrier_cmd(
            DEV_IN_KEYS_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            DEV_OUT_KEYS_ID,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            DEV_HIST_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_SORT_ID,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_in.spirv_binding,
                    kind: b_in.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: DEV_IN_KEYS_ID,
                        offset: 0,
                        size: KEYS_BYTES,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_out.spirv_binding,
                    kind: b_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: DEV_OUT_KEYS_ID,
                        offset: 0,
                        size: KEYS_BYTES,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_hist.spirv_binding,
                    kind: b_hist.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: DEV_HIST_ID,
                        offset: 0,
                        size: HIST_BYTES,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            DEV_OUT_KEYS_ID,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            DEV_HIST_ID,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_KEYS_ID,
            dst_offset: 0,
            src_id: DEV_OUT_KEYS_ID,
            src_offset: 0,
            num_bytes: KEYS_BYTES,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_HIST_ID,
            dst_offset: 0,
            src_id: DEV_HIST_ID,
            src_offset: 0,
            num_bytes: HIST_BYTES,
        },
    ];

    let res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[
                (UP_KEYS_ID, in_bytes.as_slice()),
                (UP_HIST_ZERO_ID, zero_hist.as_slice()),
            ],
            &[
                (RB_KEYS_ID, KEYS_BYTES as usize),
                (RB_HIST_ID, HIST_BYTES as usize),
            ],
            &[],
            &cmp_psos,
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("bitonic sort + histogram batch");

    let keys_rb = find_rb(&res.readback_buffers, RB_KEYS_ID);
    let hist_rb = find_rb(&res.readback_buffers, RB_HIST_ID);

    let mut gpu_keys = Vec::with_capacity(KEY_COUNT);
    for i in 0..KEY_COUNT {
        let off = i * 4;
        gpu_keys.push(u32::from_le_bytes([
            keys_rb[off],
            keys_rb[off + 1],
            keys_rb[off + 2],
            keys_rb[off + 3],
        ]));
    }
    let mut gpu_hist = [0u32; BIN_COUNT];
    for (i, slot) in gpu_hist.iter_mut().enumerate() {
        let off = i * 4;
        *slot = u32::from_le_bytes([
            hist_rb[off],
            hist_rb[off + 1],
            hist_rb[off + 2],
            hist_rb[off + 3],
        ]);
    }

    for i in 1..KEY_COUNT {
        assert!(
            gpu_keys[i - 1] <= gpu_keys[i],
            "not monotonic at index {i}: {} > {}",
            gpu_keys[i - 1],
            gpu_keys[i]
        );
    }
    assert_eq!(
        gpu_keys, expected_sorted,
        "bitonic sort output mismatch on `{}`",
        caps.device_name
    );
    let hist_sum: u32 = gpu_hist.iter().sum();
    assert_eq!(
        hist_sum, KEY_COUNT as u32,
        "histogram sum mismatch: got {hist_sum}, expected {KEY_COUNT}"
    );
    assert_eq!(
        gpu_hist, expected_hist,
        "histogram bin mismatch on `{}`",
        caps.device_name
    );

    eprintln!(
        "[entry880 PASS] bitonic_sort_histogram on `{}`: sorted={KEY_COUNT}/{KEY_COUNT} min=0x{:08x} max=0x{:08x} hist_sum={hist_sum} bins={gpu_hist:?}",
        caps.device_name,
        gpu_keys[0],
        gpu_keys[KEY_COUNT - 1],
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            UP_KEYS_ID,
            DEV_IN_KEYS_ID,
            DEV_OUT_KEYS_ID,
            UP_HIST_ZERO_ID,
            DEV_HIST_ID,
            RB_KEYS_ID,
            RB_HIST_ID,
        ],
        "bitonic_sort_histogram",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Integer Render Target (R32_UINT and R32G32B32A32_UINT Object-ID
//         Picking Buffer) + Texture2D<uint>::Load / Texture2D<uint4>::Load
//         Edge-Highlight Pass
// ============================================================================

const OBJ_ID_1: u32 = 0x1111_0001;
const OBJ_ID_2: u32 = 0x2222_0002;
const OBJ_ID_3: u32 = 0x3333_0003;
const OBJ_ID_4: u32 = 0x4444_0004;

fn cpu_object_id_at(x: u32, y: u32) -> u32 {
    // Painter's order: Object 4 overlaps the inner corners of Objects 1-3.
    let mut id = 0u32;
    if (6..28).contains(&x) && (6..28).contains(&y) {
        id = OBJ_ID_1;
    }
    if (36..58).contains(&x) && (6..28).contains(&y) {
        id = OBJ_ID_2;
    }
    if (6..28).contains(&x) && (36..58).contains(&y) {
        id = OBJ_ID_3;
    }
    if (24..48).contains(&x) && (24..48).contains(&y) {
        id = OBJ_ID_4;
    }
    id
}

fn cpu_object_id_edge_highlight_reference() -> (Vec<[u8; 4]>, usize) {
    let mut out = Vec::with_capacity((IMG_W * IMG_H) as usize);
    let mut edge_count = 0usize;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let c = cpu_object_id_at(x, y);
            let l = cpu_object_id_at(x.saturating_sub(1), y);
            let r = cpu_object_id_at((x + 1).min(IMG_W - 1), y);
            let u = cpu_object_id_at(x, y.saturating_sub(1));
            let d = cpu_object_id_at(x, (y + 1).min(IMG_H - 1));
            let is_edge = c != 0 && (l != c || r != c || u != c || d != c);
            let rgba = if is_edge {
                edge_count += 1;
                [1.0f32, 0.95, 0.25, 1.0]
            } else {
                match c {
                    OBJ_ID_1 => [0.85, 0.20, 0.20, 1.0],
                    OBJ_ID_2 => [0.20, 0.80, 0.30, 1.0],
                    OBJ_ID_3 => [0.20, 0.45, 0.90, 1.0],
                    OBJ_ID_4 => [0.80, 0.35, 0.85, 1.0],
                    _ => [0.08, 0.10, 0.14, 1.0],
                }
            };
            out.push([
                unorm8(rgba[0]),
                unorm8(rgba[1]),
                unorm8(rgba[2]),
                unorm8(rgba[3]),
            ]);
        }
    }
    (out, edge_count)
}

#[allow(clippy::too_many_lines)]
fn run_integer_rtv_picking_case(
    exec: &mut D3d12VkExecutor,
    caps: &AdapterCaps,
    base_id: u64,
    int_dxgi_format: u32,
    is_uint4: bool,
    tag: &str,
) {
    let id_vs_hlsl = r#"
struct VSIn {
    float3 pos : POSITION;
    uint obj_id : TEXCOORD0;
};
struct VSOut {
    float4 pos : SV_Position;
    nointerpolation uint obj_id : TEXCOORD0;
};
VSOut main(VSIn inp) {
    VSOut o;
    o.pos = float4(inp.pos, 1.0);
    o.obj_id = inp.obj_id;
    return o;
}
"#;

    let id_ps_hlsl = if is_uint4 {
        r#"
struct PSIn {
    float4 pos : SV_Position;
    nointerpolation uint obj_id : TEXCOORD0;
};
uint4 main(PSIn inp) : SV_Target0 {
    return uint4(
        inp.obj_id,
        inp.obj_id ^ 0x55AA55AAu,
        inp.obj_id & 0xFFFFu,
        0xCAFEBABEu
    );
}
"#
    } else {
        r#"
struct PSIn {
    float4 pos : SV_Position;
    nointerpolation uint obj_id : TEXCOORD0;
};
uint main(PSIn inp) : SV_Target0 {
    return inp.obj_id;
}
"#
    };

    let fs_vs_hlsl = r#"
struct VSIn {
    float3 pos : POSITION;
};
struct VSOut {
    float4 pos : SV_Position;
};
VSOut main(VSIn inp) {
    VSOut o;
    o.pos = float4(inp.pos, 1.0);
    return o;
}
"#;

    let colorize_ps_hlsl = if is_uint4 {
        r#"
Texture2D<uint4> IdTex : register(t0);

struct PSIn {
    float4 pos : SV_Position;
};

float4 main(PSIn inp) : SV_Target0 {
    int2 p = int2(inp.pos.xy);
    uint4 cv = IdTex.Load(int3(p, 0));
    uint c = cv.x;
    if (c != 0u) {
        if (cv.y != (c ^ 0x55AA55AAu) || cv.z != (c & 0xFFFFu) || cv.w != 0xCAFEBABEu) {
            return float4(1.0, 0.0, 1.0, 1.0);
        }
    }
    uint l = IdTex.Load(int3(max(p.x - 1, 0), p.y, 0)).x;
    uint r = IdTex.Load(int3(min(p.x + 1, 63), p.y, 0)).x;
    uint u = IdTex.Load(int3(p.x, max(p.y - 1, 0), 0)).x;
    uint d = IdTex.Load(int3(p.x, min(p.y + 1, 63), 0)).x;
    if (c != 0u && (l != c || r != c || u != c || d != c)) {
        return float4(1.0, 0.95, 0.25, 1.0);
    }
    if (c == 0x11110001u) return float4(0.85, 0.20, 0.20, 1.0);
    if (c == 0x22220002u) return float4(0.20, 0.80, 0.30, 1.0);
    if (c == 0x33330003u) return float4(0.20, 0.45, 0.90, 1.0);
    if (c == 0x44440004u) return float4(0.80, 0.35, 0.85, 1.0);
    if (c == 0u) return float4(0.08, 0.10, 0.14, 1.0);
    return float4(1.0, 0.0, 1.0, 1.0);
}
"#
    } else {
        r#"
Texture2D<uint> IdTex : register(t0);

struct PSIn {
    float4 pos : SV_Position;
};

float4 main(PSIn inp) : SV_Target0 {
    int2 p = int2(inp.pos.xy);
    uint c = IdTex.Load(int3(p, 0));
    uint l = IdTex.Load(int3(max(p.x - 1, 0), p.y, 0));
    uint r = IdTex.Load(int3(min(p.x + 1, 63), p.y, 0));
    uint u = IdTex.Load(int3(p.x, max(p.y - 1, 0), 0));
    uint d = IdTex.Load(int3(p.x, min(p.y + 1, 63), 0));
    if (c != 0u && (l != c || r != c || u != c || d != c)) {
        return float4(1.0, 0.95, 0.25, 1.0);
    }
    if (c == 0x11110001u) return float4(0.85, 0.20, 0.20, 1.0);
    if (c == 0x22220002u) return float4(0.20, 0.80, 0.30, 1.0);
    if (c == 0x33330003u) return float4(0.20, 0.45, 0.90, 1.0);
    if (c == 0x44440004u) return float4(0.80, 0.35, 0.85, 1.0);
    if (c == 0u) return float4(0.08, 0.10, 0.14, 1.0);
    return float4(1.0, 0.0, 1.0, 1.0);
}
"#
    };

    let (id_vs_spv, id_vs_b) = compile_hlsl_stage(
        "entry880_intrt_id_vs",
        id_vs_hlsl,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (id_ps_spv, id_ps_b) = compile_hlsl_stage(
        "entry880_intrt_id_ps",
        id_ps_hlsl,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (fs_vs_spv, fs_vs_b) = compile_hlsl_stage(
        "entry880_intrt_fs_vs",
        fs_vs_hlsl,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (col_ps_spv, col_ps_b) = compile_hlsl_stage(
        "entry880_intrt_col_ps",
        colorize_ps_hlsl,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_id_tex = find_binding(&col_ps_b, &[1], 0);

    let mut obj_vb = Vec::new();
    push_rect_pos3_id_quad(&mut obj_vb, 6, 6, 28, 28, OBJ_ID_1);
    push_rect_pos3_id_quad(&mut obj_vb, 36, 6, 58, 28, OBJ_ID_2);
    push_rect_pos3_id_quad(&mut obj_vb, 6, 36, 28, 58, OBJ_ID_3);
    push_rect_pos3_id_quad(&mut obj_vb, 24, 24, 48, 48, OBJ_ID_4);

    let mut fs_vb = Vec::new();
    push_fullscreen_pos3_quad(&mut fs_vb);

    let vb_obj_id = base_id + 1;
    let vb_fs_id = base_id + 2;
    let id_rtv_id = base_id + 3;
    let out_rtv_id = base_id + 4;
    let rb_out_id = base_id + 5;
    let pso_id_pass = base_id + 100;
    let pso_col_pass = base_id + 101;

    let pitch = aligned_pitch(IMG_W * 4);
    let rb_bytes = u64::from(pitch * IMG_H);

    let resources = vec![
        make_buffer_spec(vb_obj_id, obj_vb.len() as u64, true, false),
        make_buffer_spec(vb_fs_id, fs_vb.len() as u64, true, false),
        make_tex2d_spec(id_rtv_id, IMG_W, IMG_H, 1, int_dxgi_format, false, true),
        make_tex2d_spec(
            out_rtv_id,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(rb_out_id, rb_bytes, false, true),
    ];

    let gfx_psos = vec![
        base_gfx_pso(
            pso_id_pass,
            id_vs_spv,
            Some(id_ps_spv),
            merge_bindings(&[&id_vs_b, &id_ps_b]),
            vec![
                ("POSITION".to_string(), 0, 0),
                ("TEXCOORD".to_string(), 0, 1),
            ],
            vec![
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
                    semantic_name: "TEXCOORD".to_string(),
                    semantic_index: 0,
                    dxgi_format: DXGI_FORMAT_R32_UINT,
                    input_slot: 0,
                    aligned_byte_offset: 12,
                    input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                    instance_data_step_rate: 0,
                },
            ],
            int_dxgi_format,
        ),
        base_gfx_pso(
            pso_col_pass,
            fs_vs_spv,
            Some(col_ps_spv),
            merge_bindings(&[&fs_vs_b, &col_ps_b]),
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
        ),
    ];

    let cmds = vec![
        // Pass 1: Clear integer RTV to 0 and render 4 object IDs
        barrier_cmd(
            id_rtv_id,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rtv_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_rtv_id, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(vb_obj_id, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: pso_id_pass,
            bindings: Vec::new(),
            vertex_count: 24,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Transition integer RTV -> SRV, color output -> RTV
        barrier_cmd(
            id_rtv_id,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            out_rtv_id,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: out_rtv_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(out_rtv_id, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(vb_fs_id, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: pso_col_pass,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_id_tex.spirv_binding,
                kind: b_id_tex.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::TextureSrv {
                    resource_id: id_rtv_id,
                    most_detailed_mip: 0,
                    mip_levels: 1,
                    dxgi_format: int_dxgi_format,
                    view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    first_array_slice: 0,
                    array_size: 1,
                },
            }],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            out_rtv_id,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_out_id,
            dst_offset: 0,
            row_pitch: pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: out_rtv_id,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[(vb_obj_id, obj_vb.as_slice()), (vb_fs_id, fs_vb.as_slice())],
            &[(rb_out_id, rb_bytes as usize)],
            &gfx_psos,
            &[],
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .unwrap_or_else(|e| panic!("integer RTV picking batch ({tag}) failed: {e:?}"));

    let rb = find_rb(&res.readback_buffers, rb_out_id);
    let (expected, expected_edges) = cpu_object_id_edge_highlight_reference();

    let mut max_diff = 0u8;
    let mut mismatches = 0usize;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let got = read_rgba8(rb, pitch, x, y);
            let exp = expected[(y * IMG_W + x) as usize];
            let d = max_rgba_diff(got, exp);
            max_diff = max_diff.max(d);
            if d > 1 {
                if mismatches < 8 {
                    eprintln!("[entry880 {tag}] mismatch at ({x},{y}): got={got:?} exp={exp:?}");
                }
                mismatches += 1;
            }
        }
    }
    assert_eq!(
        mismatches,
        0,
        "{tag}: {mismatches}/{} pixel mismatches on `{}` (max_diff={max_diff})",
        IMG_W * IMG_H,
        caps.device_name
    );

    eprintln!(
        "[entry880 PASS] integer_rtv_picking ({tag}) on `{}`: pixels={}/{} edges={expected_edges} max_diff={max_diff} LSB",
        caps.device_name,
        IMG_W * IMG_H,
        IMG_W * IMG_H,
    );

    cleanup_and_check_leaks(
        exec,
        &[vb_obj_id, vb_fs_id, id_rtv_id, out_rtv_id, rb_out_id],
        tag,
    );
}

#[test]
fn entry880_integer_rtv_object_id_picking_edge_highlight_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("integer_rtv_picking") else {
        return;
    };

    run_integer_rtv_picking_case(
        &mut exec,
        &caps,
        880_2000,
        DXGI_FORMAT_R32_UINT,
        false,
        "R32_UINT",
    );
    run_integer_rtv_picking_case(
        &mut exec,
        &caps,
        880_2500,
        DXGI_FORMAT_R32G32B32A32_UINT,
        true,
        "R32G32B32A32_UINT",
    );

    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Full 7-Level Compute Mip-Chain Generation (64x64 -> 1x1)
// ============================================================================

fn build_mip0_quadrant_pattern() -> Vec<[u8; 4]> {
    let mut pixels = Vec::with_capacity((IMG_W * IMG_H) as usize);
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let base: [i16; 3] = match (x >= 32, y >= 32) {
                (false, false) => [208, 48, 32], // Top-left
                (true, false) => [48, 208, 64],  // Top-right
                (false, true) => [32, 64, 208],  // Bottom-left
                (true, true) => [224, 192, 48],  // Bottom-right
            };
            // Zero-mean +/-16 checkerboard so mip 0 -> mip 1 performs real 2x2 filtering
            let delta: i16 = if ((x ^ y) & 1) == 0 { 16 } else { -16 };
            pixels.push([
                (base[0] + delta) as u8,
                (base[1] + delta) as u8,
                (base[2] + delta) as u8,
                255u8,
            ]);
        }
    }
    pixels
}

fn cpu_build_mip_chain(mip0: &[[u8; 4]]) -> Vec<(u32, u32, Vec<[u8; 4]>)> {
    let mut chain = Vec::with_capacity(7);
    chain.push((IMG_W, IMG_H, mip0.to_vec()));
    for level in 1..7u32 {
        let (pw, ph, ref prev) = chain[(level - 1) as usize];
        let w = (pw / 2).max(1);
        let h = (ph / 2).max(1);
        let mut next = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let mut sum = [0f32; 4];
                for oy in 0..2 {
                    for ox in 0..2 {
                        let p = prev[((y * 2 + oy) * pw + (x * 2 + ox)) as usize];
                        for ch in 0..4 {
                            sum[ch] += f32::from(p[ch]) / 255.0;
                        }
                    }
                }
                next.push([
                    unorm8(sum[0] * 0.25),
                    unorm8(sum[1] * 0.25),
                    unorm8(sum[2] * 0.25),
                    unorm8(sum[3] * 0.25),
                ]);
            }
        }
        chain.push((w, h, next));
    }
    chain
}

#[test]
#[allow(clippy::too_many_lines)]
fn entry880_compute_mip_chain_7level_64_to_1_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("compute_mip_chain") else {
        return;
    };

    const MIP_LEVELS: u32 = 7;

    let cs_hlsl = r#"
cbuffer MipParams : register(b0) {
    uint DstWidth;
    uint DstHeight;
    uint Pad0;
    uint Pad1;
};
Texture2D<float4> SrcMip : register(t0);
RWTexture2D<float4> DstMip : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= DstWidth || dtid.y >= DstHeight) {
        return;
    }
    int2 base = int2(dtid.xy) * 2;
    float4 c00 = SrcMip.Load(int3(base + int2(0, 0), 0));
    float4 c10 = SrcMip.Load(int3(base + int2(1, 0), 0));
    float4 c01 = SrcMip.Load(int3(base + int2(0, 1), 0));
    float4 c11 = SrcMip.Load(int3(base + int2(1, 1), 0));
    DstMip[dtid.xy] = (c00 + c10 + c01 + c11) * 0.25;
}
"#;

    let (cs_spv, cs_bindings) = compile_hlsl_stage(
        "entry880_mipgen_cs",
        cs_hlsl,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );

    let b_cbv = find_binding(&cs_bindings, &[0], 0);
    let b_src = find_binding(&cs_bindings, &[1], 0);
    let b_dst = find_binding(&cs_bindings, &[10], 0);

    let mip0 = build_mip0_quadrant_pattern();
    let expected_chain = cpu_build_mip_chain(&mip0);
    assert_eq!(expected_chain[6].2[0], [128, 128, 88, 255]);

    let mip0_pitch = aligned_pitch(IMG_W * 4);
    let mut mip0_upload = vec![0u8; (mip0_pitch * IMG_H) as usize];
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let off = (y * mip0_pitch + x * 4) as usize;
            mip0_upload[off..off + 4].copy_from_slice(&mip0[(y * IMG_W + x) as usize]);
        }
    }

    // 6 CBV slots (one per downsample dispatch mip 1..=6), 256-byte aligned
    let mut cbv_upload = vec![0u8; 6 * 256];
    for dst_mip in 1..MIP_LEVELS {
        let w = (IMG_W >> dst_mip).max(1);
        let h = (IMG_H >> dst_mip).max(1);
        let off = ((dst_mip - 1) * 256) as usize;
        cbv_upload[off..off + 4].copy_from_slice(&w.to_le_bytes());
        cbv_upload[off + 4..off + 8].copy_from_slice(&h.to_le_bytes());
    }

    const UP_MIP0_ID: u64 = 880_3001;
    const UP_CBV_ID: u64 = 880_3002;
    const TEX_MIP_ID: u64 = 880_3003;
    const RB_BASE_ID: u64 = 880_3010; // 880_3010..880_3016 (7 readback buffers)
    const PSO_MIPGEN_ID: u64 = 880_3100;

    let mut resources = vec![
        make_buffer_spec(UP_MIP0_ID, mip0_upload.len() as u64, true, false),
        make_buffer_spec(UP_CBV_ID, cbv_upload.len() as u64, true, false),
        make_tex2d_spec(
            TEX_MIP_ID,
            IMG_W,
            IMG_H,
            MIP_LEVELS,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
    ];

    let mut readback_targets = Vec::with_capacity(MIP_LEVELS as usize);
    let mut rb_pitches = [0u32; MIP_LEVELS as usize];
    for mip in 0..MIP_LEVELS {
        let w = (IMG_W >> mip).max(1);
        let h = (IMG_H >> mip).max(1);
        let pitch = aligned_pitch(w * 4);
        rb_pitches[mip as usize] = pitch;
        let bytes = u64::from(pitch * h);
        let rb_id = RB_BASE_ID + u64::from(mip);
        resources.push(make_buffer_spec(rb_id, bytes, false, true));
        readback_targets.push((rb_id, bytes as usize));
    }

    let cmp_psos = vec![D3d12ExecComputePsoSpec {
        id: PSO_MIPGEN_ID,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    }];

    let mut cmds = Vec::new();
    // Transition mip 0 UNDEFINED -> COPY_DEST and upload mip 0
    cmds.push(D3d12ExecCommand::EnhancedBarriers(vec![
        D3d12ExecEnhancedBarrier::Texture(D3d12ExecEnhancedTextureBarrier {
            sync_before: D3D12_BARRIER_SYNC_NONE.0,
            sync_after: D3D12_BARRIER_SYNC_COPY.0,
            access_before: D3D12_BARRIER_ACCESS_NO_ACCESS.0,
            access_after: D3D12_BARRIER_ACCESS_COPY_DEST.0,
            layout_before: D3D12_BARRIER_LAYOUT_UNDEFINED.0,
            layout_after: D3D12_BARRIER_LAYOUT_COPY_DEST.0,
            resource_id: TEX_MIP_ID,
            subresources: [0, 1, 0, 1, 0, 1],
            flags: 0,
        }),
    ]));
    cmds.push(D3d12ExecCommand::CopyBufferToTexture {
        dst_tex_id: TEX_MIP_ID,
        dst_mip: 0,
        dst_array_slice: 0,
        dst_x: 0,
        dst_y: 0,
        dst_z: 0,
        src_buf_id: UP_MIP0_ID,
        src_offset: 0,
        row_pitch: mip0_pitch,
        width: IMG_W,
        height: IMG_H,
        depth: 1,
    });
    // Transition mip 0 COPY_DEST -> SHADER_RESOURCE
    cmds.push(D3d12ExecCommand::EnhancedBarriers(vec![
        D3d12ExecEnhancedBarrier::Texture(D3d12ExecEnhancedTextureBarrier {
            sync_before: D3D12_BARRIER_SYNC_COPY.0,
            sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
            access_before: D3D12_BARRIER_ACCESS_COPY_DEST.0,
            access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
            layout_before: D3D12_BARRIER_LAYOUT_COPY_DEST.0,
            layout_after: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0,
            resource_id: TEX_MIP_ID,
            subresources: [0, 1, 0, 1, 0, 1],
            flags: 0,
        }),
    ]));

    // Iteratively generate mips 1..=6 with per-subresource barriers
    for dst_mip in 1..MIP_LEVELS {
        let src_mip = dst_mip - 1;
        let dst_w = (IMG_W >> dst_mip).max(1);
        let dst_h = (IMG_H >> dst_mip).max(1);
        let cbv_offset = u64::from(src_mip) * 256;

        cmds.push(D3d12ExecCommand::EnhancedBarriers(vec![
            D3d12ExecEnhancedBarrier::Texture(D3d12ExecEnhancedTextureBarrier {
                sync_before: D3D12_BARRIER_SYNC_NONE.0,
                sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
                access_before: D3D12_BARRIER_ACCESS_NO_ACCESS.0,
                access_after: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
                layout_before: D3D12_BARRIER_LAYOUT_UNDEFINED.0,
                layout_after: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0,
                resource_id: TEX_MIP_ID,
                subresources: [dst_mip, 1, 0, 1, 0, 1],
                flags: 0,
            }),
        ]));

        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_MIPGEN_ID,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_cbv.spirv_binding,
                    kind: b_cbv.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: UP_CBV_ID,
                        offset: cbv_offset,
                        size: 256,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_src.spirv_binding,
                    kind: b_src.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: TEX_MIP_ID,
                        most_detailed_mip: src_mip,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_dst.spirv_binding,
                    kind: b_dst.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: TEX_MIP_ID,
                        mip_slice: dst_mip,
                        first_array_slice: 0,
                        array_size: 1,
                        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    },
                },
            ],
            x: dst_w.div_ceil(8),
            y: dst_h.div_ceil(8),
            z: 1,
        });

        cmds.push(D3d12ExecCommand::EnhancedBarriers(vec![
            D3d12ExecEnhancedBarrier::Texture(D3d12ExecEnhancedTextureBarrier {
                sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
                sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
                access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
                access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
                layout_before: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0,
                layout_after: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0,
                resource_id: TEX_MIP_ID,
                subresources: [dst_mip, 1, 0, 1, 0, 1],
                flags: 0,
            }),
        ]));
    }

    // Transition all 7 mips SHADER_RESOURCE -> COPY_SOURCE and read back each mip
    cmds.push(D3d12ExecCommand::EnhancedBarriers(vec![
        D3d12ExecEnhancedBarrier::Texture(D3d12ExecEnhancedTextureBarrier {
            sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
            sync_after: D3D12_BARRIER_SYNC_COPY.0,
            access_before: D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
            access_after: D3D12_BARRIER_ACCESS_COPY_SOURCE.0,
            layout_before: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0,
            layout_after: D3D12_BARRIER_LAYOUT_COPY_SOURCE.0,
            resource_id: TEX_MIP_ID,
            subresources: [0, MIP_LEVELS, 0, 1, 0, 1],
            flags: 0,
        }),
    ]));

    for mip in 0..MIP_LEVELS {
        let w = (IMG_W >> mip).max(1);
        let h = (IMG_H >> mip).max(1);
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_BASE_ID + u64::from(mip),
            dst_offset: 0,
            row_pitch: rb_pitches[mip as usize],
            width: w,
            height: h,
            src_tex_id: TEX_MIP_ID,
            src_mip: mip,
            src_array_slice: 0,
        });
    }

    let res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[
                (UP_MIP0_ID, mip0_upload.as_slice()),
                (UP_CBV_ID, cbv_upload.as_slice()),
            ],
            &readback_targets,
            &[],
            &cmp_psos,
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("compute 7-level mipgen batch");

    let mut total_texels = 0usize;
    let mut max_diff = 0u8;
    for mip in 0..MIP_LEVELS {
        let rb = find_rb(&res.readback_buffers, RB_BASE_ID + u64::from(mip));
        let (w, h, ref exp_pixels) = expected_chain[mip as usize];
        let pitch = rb_pitches[mip as usize];
        let mut mismatches = 0usize;
        for y in 0..h {
            for x in 0..w {
                let got = read_rgba8(rb, pitch, x, y);
                let exp = exp_pixels[(y * w + x) as usize];
                let d = max_rgba_diff(got, exp);
                max_diff = max_diff.max(d);
                if d > 1 {
                    if mismatches < 4 {
                        eprintln!(
                            "[entry880 mipgen] mip {mip} ({w}x{h}) mismatch at ({x},{y}): got={got:?} exp={exp:?}"
                        );
                    }
                    mismatches += 1;
                }
                total_texels += 1;
            }
        }
        assert_eq!(
            mismatches, 0,
            "mip {mip} ({w}x{h}) had {mismatches} mismatches on `{}`",
            caps.device_name
        );
    }

    let mip6_got = read_rgba8(
        find_rb(&res.readback_buffers, RB_BASE_ID + 6),
        rb_pitches[6],
        0,
        0,
    );
    assert_eq!(total_texels, 5461);
    eprintln!(
        "[entry880 PASS] compute_mip_chain on `{}`: mips=7/7 texels={total_texels}/{total_texels} mip6_1x1={mip6_got:?} max_diff={max_diff} LSB",
        caps.device_name,
    );

    let mut all_ids = vec![UP_MIP0_ID, UP_CBV_ID, TEX_MIP_ID];
    for mip in 0..MIP_LEVELS {
        all_ids.push(RB_BASE_ID + u64::from(mip));
    }
    cleanup_and_check_leaks(&mut exec, &all_ids, "compute_mip_chain");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: 8-Frame Pipelined Ring-Buffer CBV Stress (256-byte Aligned Dynamic
//         CBV Offsets + Timeline Fences)
// ============================================================================

struct FrameAnimParams {
    rect_x0: u32,
    rect_y0: u32,
    rect_x1: u32,
    rect_y1: u32,
    fg_rgba: [f32; 4],
    bg_rgba: [f32; 4],
}

fn frame_anim_params(frame_idx: u32) -> FrameAnimParams {
    let x0 = 4 + frame_idx * 5;
    let y0 = 6 + (frame_idx % 4) * 8;
    let x1 = x0 + 20;
    let y1 = y0 + 20;
    let fg_rgba = [
        0.20 + 0.10 * frame_idx as f32,
        0.90 - 0.08 * frame_idx as f32,
        0.25 + 0.09 * ((frame_idx * 3) % 8) as f32,
        1.0,
    ];
    let bg_rgba = [
        0.05 + 0.04 * frame_idx as f32,
        0.10 + 0.03 * (7 - frame_idx) as f32,
        0.15 + 0.05 * (frame_idx % 4) as f32,
        1.0,
    ];
    FrameAnimParams {
        rect_x0: x0,
        rect_y0: y0,
        rect_x1: x1,
        rect_y1: y1,
        fg_rgba,
        bg_rgba,
    }
}

fn pack_frame_cbv_256(p: &FrameAnimParams) -> [u8; 256] {
    let mut buf = [0u8; 256];
    let floats: [f32; 12] = [
        p.rect_x0 as f32,
        p.rect_y0 as f32,
        p.rect_x1 as f32,
        p.rect_y1 as f32,
        p.fg_rgba[0],
        p.fg_rgba[1],
        p.fg_rgba[2],
        p.fg_rgba[3],
        p.bg_rgba[0],
        p.bg_rgba[1],
        p.bg_rgba[2],
        p.bg_rgba[3],
    ];
    for (i, f) in floats.iter().enumerate() {
        buf[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
    }
    buf
}

fn verify_animated_frame(rb_slice: &[u8], pitch: u32, frame_idx: u32, device_name: &str) -> u8 {
    let p = frame_anim_params(frame_idx);
    let mut max_diff = 0u8;
    let mut mismatches = 0usize;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let inside = x >= p.rect_x0 && x < p.rect_x1 && y >= p.rect_y0 && y < p.rect_y1;
            let c = if inside { p.fg_rgba } else { p.bg_rgba };
            let exp = [unorm8(c[0]), unorm8(c[1]), unorm8(c[2]), unorm8(c[3])];
            let got = read_rgba8(rb_slice, pitch, x, y);
            let d = max_rgba_diff(got, exp);
            max_diff = max_diff.max(d);
            if d > 1 {
                if mismatches < 4 {
                    eprintln!(
                        "[entry880 ringframe] frame {frame_idx} mismatch at ({x},{y}): got={got:?} exp={exp:?}"
                    );
                }
                mismatches += 1;
            }
        }
    }
    assert_eq!(
        mismatches,
        0,
        "ringframe frame {frame_idx} had {mismatches}/{} mismatches on `{device_name}`",
        IMG_W * IMG_H
    );
    max_diff
}

#[test]
#[allow(clippy::too_many_lines)]
fn entry880_ring_buffer_cbv_8frame_pipeline_stress_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("ring_buffer_cbv_8frame") else {
        return;
    };

    const TOTAL_FRAMES: u32 = 8;
    const RING_SLOTS: u32 = 4;
    const CBV_STRIDE: u64 = 256;

    let vs_hlsl = r#"
struct VSIn {
    float3 pos : POSITION;
};
struct VSOut {
    float4 pos : SV_Position;
};
VSOut main(VSIn inp) {
    VSOut o;
    o.pos = float4(inp.pos, 1.0);
    return o;
}
"#;

    let ps_hlsl = r#"
cbuffer FrameParams : register(b0) {
    float4 RectBounds; // x0, y0, x1, y1 in pixel coords
    float4 FgColor;
    float4 BgColor;
};
struct PSIn {
    float4 pos : SV_Position;
};
float4 main(PSIn inp) : SV_Target0 {
    float2 p = floor(inp.pos.xy);
    bool inside = (p.x >= RectBounds.x && p.x < RectBounds.z &&
                   p.y >= RectBounds.y && p.y < RectBounds.w);
    return inside ? FgColor : BgColor;
}
"#;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry880_ring_vs",
        vs_hlsl,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry880_ring_ps",
        ps_hlsl,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let b_cbv = find_binding(&ps_b, &[0], 0);

    let mut fs_vb = Vec::new();
    push_fullscreen_pos3_quad(&mut fs_vb);

    let pitch = aligned_pitch(IMG_W * 4);
    let frame_rb_bytes = u64::from(pitch * IMG_H);

    const VB_FS_ID: u64 = 880_4001;
    const RING_CBV_ID: u64 = 880_4002;
    const RING_RB_ID: u64 = 880_4003;
    const RTV_BASE_ID: u64 = 880_4010; // 4 in-flight RTVs
    const PSO_RING_ID: u64 = 880_4100;
    const FENCE_ID: u64 = 880_4900;

    let mut resources = vec![
        make_buffer_spec(VB_FS_ID, fs_vb.len() as u64, true, false),
        make_buffer_spec(RING_CBV_ID, u64::from(RING_SLOTS) * CBV_STRIDE, true, false),
        make_buffer_spec(
            RING_RB_ID,
            u64::from(RING_SLOTS) * frame_rb_bytes,
            false,
            true,
        ),
    ];
    for slot in 0..RING_SLOTS {
        resources.push(make_tex2d_spec(
            RTV_BASE_ID + u64::from(slot),
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ));
    }

    let gfx_psos = vec![base_gfx_pso(
        PSO_RING_ID,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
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
    )];

    exec.create_fence(FENCE_ID, 0)
        .expect("create ring timeline fence");

    let mut max_diff_all = 0u8;
    let mut verified_frames = 0u32;

    for frame in 0..TOTAL_FRAMES {
        let slot = frame % RING_SLOTS;
        let cbv_offset = u64::from(slot) * CBV_STRIDE;
        let rb_offset = u64::from(slot) * frame_rb_bytes;
        let rtv_id = RTV_BASE_ID + u64::from(slot);

        // Before reusing a ring slot, wait for the previous frame that owned it and verify its output.
        if frame >= RING_SLOTS {
            let prev_frame = frame - RING_SLOTS;
            let prev_fence_val = u64::from(prev_frame + 1);
            exec.fence_wait_cpu(FENCE_ID, prev_fence_val)
                .unwrap_or_else(|e| panic!("fence_wait_cpu({prev_fence_val}) failed: {e:?}"));
            let rb_slice = exec
                .readback_buffer_slice_nowait(RING_RB_ID, rb_offset, frame_rb_bytes as usize)
                .expect("readback_buffer_slice_nowait");
            let d = verify_animated_frame(&rb_slice, pitch, prev_frame, &caps.device_name);
            max_diff_all = max_diff_all.max(d);
            verified_frames += 1;
        }

        let cbv_data = pack_frame_cbv_256(&frame_anim_params(frame));
        let mut uploads = Vec::new();
        if frame == 0 {
            uploads.push(D3d12ExecUploadSlice::full(VB_FS_ID, fs_vb.as_slice()));
        }
        uploads.push(D3d12ExecUploadSlice::new(
            RING_CBV_ID,
            cbv_offset,
            &cbv_data,
        ));

        let initial_rtv_state = if frame < RING_SLOTS {
            D3D12_RESOURCE_STATE_COMMON
        } else {
            D3D12_RESOURCE_STATE_COPY_SOURCE
        };

        let cmds = vec![
            barrier_cmd(
                rtv_id,
                initial_rtv_state,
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
                views: vec![(VB_FS_ID, 0, 12)],
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_RING_ID,
                bindings: vec![D3d12ExecBoundSlot {
                    spirv_binding: b_cbv.spirv_binding,
                    kind: b_cbv.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: RING_CBV_ID,
                        offset: cbv_offset,
                        size: CBV_STRIDE,
                    },
                }],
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
                dst_buf_id: RING_RB_ID,
                dst_offset: rb_offset,
                row_pitch: pitch,
                width: IMG_W,
                height: IMG_H,
                src_tex_id: rtv_id,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let signal_val = u64::from(frame + 1);
        let res_slice = if frame == 0 {
            resources.as_slice()
        } else {
            &[]
        };
        let pso_slice = if frame == 0 { gfx_psos.as_slice() } else { &[] };

        exec.execute_batch_on_queue_slices(
            D3d12ExecQueueKind::Direct,
            res_slice,
            &uploads,
            &[],
            pso_slice,
            &[],
            &cmds,
            &[],
            &[(FENCE_ID, signal_val)],
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("ringframe submit frame {frame} failed: {e:?}"));
    }

    // Drain and verify the final 4 in-flight frames
    for frame in (TOTAL_FRAMES - RING_SLOTS)..TOTAL_FRAMES {
        let slot = frame % RING_SLOTS;
        let rb_offset = u64::from(slot) * frame_rb_bytes;
        let fence_val = u64::from(frame + 1);
        exec.fence_wait_cpu(FENCE_ID, fence_val)
            .unwrap_or_else(|e| panic!("drain fence_wait_cpu({fence_val}) failed: {e:?}"));
        let rb_slice = exec
            .readback_buffer_slice_nowait(RING_RB_ID, rb_offset, frame_rb_bytes as usize)
            .expect("drain readback_buffer_slice_nowait");
        let d = verify_animated_frame(&rb_slice, pitch, frame, &caps.device_name);
        max_diff_all = max_diff_all.max(d);
        verified_frames += 1;
    }

    let final_fence = exec
        .fence_completed_value(FENCE_ID)
        .expect("fence_completed_value");
    assert_eq!(final_fence, u64::from(TOTAL_FRAMES));
    assert_eq!(verified_frames, TOTAL_FRAMES);

    eprintln!(
        "[entry880 PASS] ring_buffer_cbv_8frame on `{}`: frames={verified_frames}/{TOTAL_FRAMES} ring_slots={RING_SLOTS} fence={final_fence} pixels={}/{} max_diff={max_diff_all} LSB",
        caps.device_name,
        u64::from(TOTAL_FRAMES) * u64::from(IMG_W * IMG_H),
        u64::from(TOTAL_FRAMES) * u64::from(IMG_W * IMG_H),
    );

    exec.destroy_fence(FENCE_ID);
    let mut all_ids = vec![VB_FS_ID, RING_CBV_ID, RING_RB_ID];
    for slot in 0..RING_SLOTS {
        all_ids.push(RTV_BASE_ID + u64::from(slot));
    }
    cleanup_and_check_leaks(&mut exec, &all_ids, "ring_buffer_cbv_8frame");
    let _ = std::fs::remove_dir_all(&cache_dir);
}
