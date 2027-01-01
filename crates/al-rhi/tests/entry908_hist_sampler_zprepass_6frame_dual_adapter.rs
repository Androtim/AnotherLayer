//! Entry #908: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **Compute Atomic Histogram -> Indirect `DrawInstanced` Visualization
//!    (`entry908_compute_atomic_hist_indirect_draw_dual_adapter`):**
//!    - Compute Pass 1 builds a 16-bin atomic histogram (`InterlockedAdd`) over 4096 deterministic
//!      scattered values (12 active bins with distinct counts, 4 empty bins).
//!    - Compute Pass 2 compacts active bins into a `DrawInstanced` indirect argument buffer and
//!      atomically increments a GPU draw-count buffer.
//!    - Graphics Pass 3 renders proportional colored histogram bars via counted `DrawIndirect`
//!      (`vkCmdDrawIndirectCount`) using a per-instance bin-ID vertex buffer (`firstInstance = bin`).
//!    - Readback verifies exact 16-bin histogram counts, exact active draw count (12), exact bar
//!      heights, empty bins, zero bin bleed across 1px separators, and zero-leak teardown.
//!
//! 2. **4-Mip Address-Mode Sampler Matrix (`WRAP` / `MIRROR` / `CLAMP` / `BORDER`)
//!    (`entry908_mip4_sampler_address_modes_dual_adapter`):**
//!    - Uploads a 4-mip color-coded `Texture2D` (`32x32` mip 0 down to `4x4` mip 3) where each
//!      `(mip, horizontal_band)` has a distinct solid RGB color.
//!    - Binds 4 point samplers (`WRAP`, `MIRROR`, `CLAMP`, and `BORDER` with explicit border color)
//!      and samples across out-of-range UVs (`-0.5..1.5`) with explicit `SampleLevel` mips `0..3`.
//!    - Readback verifies every address mode and mip level across all 4096 pixels against a CPU
//!      reference with zero mismatches, plus zero-leak teardown.
//!
//! 3. **AAA Depth-Prepass -> `COMPARISON_FUNC_EQUAL` Zero-Overdraw Shading
//!    (`entry908_zprepass_equal_zero_overdraw_dual_adapter`):**
//!    - Pass 1 writes 3 overlapping triangles at distinct depths (`z = 0.80, 0.50, 0.20`) into a
//!      `D32_FLOAT` DSV with `RenderTargetWriteMask = 0` and a poison-magenta pixel shader.
//!    - Pass 2 shades the same geometry in reverse painter's order (Front, Middle, Back) with
//!      `DEPTH_WRITE_MASK_ZERO` (`depth_write = false`) and `D3D12_COMPARISON_FUNC_EQUAL`.
//!    - Readback verifies zero poison-magenta leaks, exact frontmost triangle colors across all
//!      overlap regions with zero Z-fighting or overdraw bleed, and zero-leak teardown.
//!
//! 4. **3-Queue (`COPY` -> `COMPUTE` -> `DIRECT`) 6-Frame Ring-Buffer Stress Soak
//!    (`entry908_3queue_6frame_ring_soak_dual_adapter`):**
//!    - Runs 6 frames (`frame 0..5`) over 2 recycled ring-buffer slots (`slot = frame % 2`).
//!    - Each frame chains `COPY` upload -> timeline fence -> `COMPUTE` vertex/color transform ->
//!      timeline fence -> `DIRECT` draw and readback -> CPU timeline fence wait before reusing
//!      the slot buffers on `frame + 2`.
//!    - Readback verifies every frame `0..5` matches its unique per-frame RGB signature and
//!      transformed quad position with zero stale frame bleed, plus zero-leak teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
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
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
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
const D3D12_COMPARISON_FUNC_EQUAL: u32 = 3;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_TEXTURE_ADDRESS_MODE_WRAP: u32 = 1;
const D3D12_TEXTURE_ADDRESS_MODE_MIRROR: u32 = 2;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_TEXTURE_ADDRESS_MODE_BORDER: u32 = 4;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_DEPTH_READ: u32 = 0x0000_0020;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT: u32 = 0x0000_0200;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

struct AdapterCaps {
    device_name: String,
    vendor_id: u32,
    device_id: u32,
    custom_border_color: bool,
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
    let dir = std::env::temp_dir().join(format!("al_entry908_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor_in_dir(label: &str, cache_dir: &Path) -> Option<(D3d12VkExecutor, AdapterCaps)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry908 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        vendor_id: info.vendor_id,
        device_id: info.device_id,
        custom_border_color: info.custom_border_color,
    };
    eprintln!(
        "[entry908] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} custom_border={}",
        caps.device_name, caps.vendor_id, caps.device_id, caps.custom_border_color,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry908 skip] {label}: executor init failed ({e:?})");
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
        "[entry908 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
        mat_res.len(),
        mat_heaps.len(),
    );
    assert_eq!(ring.active_slab_count, 0, "{label}: active slab leak");
    assert_eq!(ring.resident_slab_bytes, 0, "{label}: resident slab leak");
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: pending resource destroy leak"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending slab retire leak"
    );
    assert_eq!(tracked, 0, "{label}: tracked allocated bytes leak");
    assert_eq!(recycled, (0, 0), "{label}: recycled slab leak");
    assert!(
        mat_res.is_empty(),
        "{label}: materialized resource leak: {mat_res:?}"
    );
    assert!(
        mat_heaps.is_empty(),
        "{label}: materialized heap leak: {mat_heaps:?}"
    );
}

const FULLSCREEN_TRI_VS_HLSL: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
};

VsOut main(uint vid : SV_VertexID) {
    float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? -3.0 : 1.0);
    VsOut o;
    o.pos = float4(p, 0.0, 1.0);
    return o;
}
"#;

// ============================================================================
// Test 1: Compute Atomic Histogram -> Indirect DrawInstanced Visualization
// ============================================================================

const HIST_ACCUM_CS_HLSL: &str = r#"
StructuredBuffer<uint> gValues : register(t0);
RWStructuredBuffer<uint> gHist : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 4096u) {
        return;
    }
    uint bin = gValues[tid.x] & 15u;
    uint prev;
    InterlockedAdd(gHist[bin], 1u, prev);
}
"#;

const HIST_EMIT_ARGS_CS_HLSL: &str = r#"
StructuredBuffer<uint> gHist : register(t0);
RWStructuredBuffer<uint> gIndirectArgs : register(u0);
RWStructuredBuffer<uint> gDrawCount : register(u1);

[numthreads(16, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint bin = tid.x;
    if (bin >= 16u) {
        return;
    }
    uint count = gHist[bin];
    if (count > 0u) {
        uint slot;
        InterlockedAdd(gDrawCount[0], 1u, slot);
        // D3D12_DRAW_ARGUMENTS: (VertexCountPerInstance, InstanceCount, StartVertexLocation, StartInstanceLocation)
        gIndirectArgs[slot * 4u + 0u] = 6u;
        gIndirectArgs[slot * 4u + 1u] = 1u;
        gIndirectArgs[slot * 4u + 2u] = 0u;
        gIndirectArgs[slot * 4u + 3u] = bin;
    }
}
"#;

const HIST_BAR_VS_HLSL: &str = r#"
StructuredBuffer<uint> gHist : register(t0);

struct VsIn {
    float bin_id : TEXCOORD0;
    uint  vid    : SV_VertexID;
};

struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

VsOut main(VsIn input) {
    uint bin = (uint)(input.bin_id + 0.5);
    uint count = gHist[bin];

    // 128x64 RTV: 16 bins of 8px each; bar spans inner 6px [bin*8+1 .. bin*8+7] to leave
    // 1px background borders on each side for strict zero-bleed verification.
    float x0_px = float(bin * 8u) + 1.0;
    float x1_px = float(bin * 8u) + 7.0;
    float h_px = min(float(count) / 8.0, 64.0);

    float ndc_x0 = (x0_px / 128.0) * 2.0 - 1.0;
    float ndc_x1 = (x1_px / 128.0) * 2.0 - 1.0;
    float ndc_y0 = -1.0;
    float ndc_y1 = -1.0 + (h_px / 64.0) * 2.0;

    float2 corners[6] = {
        float2(ndc_x0, ndc_y0),
        float2(ndc_x1, ndc_y0),
        float2(ndc_x1, ndc_y1),
        float2(ndc_x0, ndc_y0),
        float2(ndc_x1, ndc_y1),
        float2(ndc_x0, ndc_y1)
    };

    float r = float(40u + ((bin * 53u) % 200u)) / 255.0;
    float g = float(50u + ((bin * 97u) % 190u)) / 255.0;
    float b = float(60u + ((bin * 131u) % 180u)) / 255.0;

    VsOut o;
    o.pos = float4(corners[input.vid], 0.0, 1.0);
    o.col = float4(r, g, b, 1.0);
    return o;
}
"#;

const HIST_BAR_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

float4 main(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

fn expected_hist_bin_color(bin: u32) -> [u8; 4] {
    [
        (40 + ((bin * 53) % 200)) as u8,
        (50 + ((bin * 97) % 190)) as u8,
        (60 + ((bin * 131) % 180)) as u8,
        255,
    ]
}

#[test]
fn entry908_compute_atomic_hist_indirect_draw_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "compute_atomic_hist_indirect_draw";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 128;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_IMG_BYTES: usize = (PITCH * H) as usize;
    const NUM_VALUES: usize = 4096;

    // 12 active bins + 4 empty bins (0, 5, 10, 15). Sum = 4096; every active count is a
    // multiple of 32 so bar height (count / 8) is an exact integer pixel height in [16..64].
    const EXPECTED_HIST: [u32; 16] = [
        0, 128, 192, 256, 320, 0, 384, 448, 512, 480, 0, 416, 352, 288, 320, 0,
    ];
    assert_eq!(EXPECTED_HIST.iter().sum::<u32>() as usize, NUM_VALUES);
    let expected_active_bins: u32 = EXPECTED_HIST.iter().filter(|&&c| c > 0).count() as u32;
    assert_eq!(expected_active_bins, 12);

    // Build flat array of 4096 values and scatter deterministically via coprime stride
    // (257 is odd -> gcd(257, 4096) == 1) so every workgroup hits all active bins.
    let mut flat_bins = Vec::with_capacity(NUM_VALUES);
    for (bin, &count) in EXPECTED_HIST.iter().enumerate() {
        for _ in 0..count {
            flat_bins.push(bin as u32);
        }
    }
    let mut scattered_bins = vec![0u32; NUM_VALUES];
    for (i, &bin_val) in flat_bins.iter().enumerate() {
        let dst = (i * 257 + 13) % NUM_VALUES;
        scattered_bins[dst] = bin_val;
    }
    let mut values_bytes = Vec::with_capacity(NUM_VALUES * 4);
    for &v in &scattered_bins {
        values_bytes.extend_from_slice(&v.to_le_bytes());
    }

    let mut bin_ids_bytes = Vec::with_capacity(256);
    for bin in 0..16u32 {
        bin_ids_bytes.extend_from_slice(&(bin as f32).to_le_bytes());
    }
    bin_ids_bytes.resize(256, 0);

    const RES_VALUES_UP: u64 = 908_1001;
    const RES_VALUES: u64 = 908_1002;
    const RES_HIST: u64 = 908_1003;
    const RES_INDIRECT_ARGS: u64 = 908_1004;
    const RES_DRAW_COUNT: u64 = 908_1005;
    const RES_BIN_IDS_UP: u64 = 908_1006;
    const RES_BIN_IDS_VB: u64 = 908_1007;
    const RES_RTV: u64 = 908_1008;
    const RES_RB_IMG: u64 = 908_1009;
    const RES_RB_HIST: u64 = 908_1010;
    const RES_RB_COUNT: u64 = 908_1011;

    const PSO_HIST_CS: u64 = 908_1101;
    const PSO_ARGS_CS: u64 = 908_1102;
    const PSO_BAR_GFX: u64 = 908_1103;

    let (hist_cs_spv, hist_cs_bindings) = compile_hlsl_stage(
        "entry908_t1_hist_cs.hlsl",
        HIST_ACCUM_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (args_cs_spv, args_cs_bindings) = compile_hlsl_stage(
        "entry908_t1_args_cs.hlsl",
        HIST_EMIT_ARGS_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (bar_vs_spv, bar_vs_bindings) = compile_hlsl_stage(
        "entry908_t1_bar_vs.hlsl",
        HIST_BAR_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (bar_ps_spv, bar_ps_bindings) = compile_hlsl_stage(
        "entry908_t1_bar_ps.hlsl",
        HIST_BAR_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_hist_vals = find_binding(&hist_cs_bindings, &[2], 0);
    let b_hist_out = find_binding(&hist_cs_bindings, &[4], 0);
    let b_args_hist = find_binding(&args_cs_bindings, &[2], 0);
    let b_args_out = find_binding(&args_cs_bindings, &[4], 0);
    let b_args_cnt = find_binding(&args_cs_bindings, &[4], 1);
    let b_vs_hist = find_binding(&bar_vs_bindings, &[2], 0);

    let resources = [
        make_buffer_spec(RES_VALUES_UP, (NUM_VALUES * 4) as u64, true, false),
        make_buffer_spec(RES_VALUES, (NUM_VALUES * 4) as u64, false, false),
        make_buffer_spec(RES_HIST, 256, false, false),
        make_buffer_spec(RES_INDIRECT_ARGS, 256, false, false),
        make_buffer_spec(RES_DRAW_COUNT, 256, false, false),
        make_buffer_spec(RES_BIN_IDS_UP, 256, true, false),
        make_buffer_spec(RES_BIN_IDS_VB, 256, false, false),
        make_tex2d_spec(RES_RTV, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RES_RB_IMG, RB_IMG_BYTES as u64, false, true),
        make_buffer_spec(RES_RB_HIST, 256, false, true),
        make_buffer_spec(RES_RB_COUNT, 256, false, true),
    ];

    let cmp_psos = [
        D3d12ExecComputePsoSpec {
            id: PSO_HIST_CS,
            cs_spirv: hist_cs_spv,
            bindings: hist_cs_bindings,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_ARGS_CS,
            cs_spirv: args_cs_spv,
            bindings: args_cs_bindings,
        },
    ];

    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let bar_pso = D3d12ExecGraphicsPsoSpec {
        id: PSO_BAR_GFX,
        vs_spirv: bar_vs_spv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(bar_ps_spv),
        bindings: merge_bindings(&[&bar_vs_bindings, &bar_ps_bindings]),
        vs_inputs: vec![("TEXCOORD".to_owned(), 0, 0)],
        input_elements: vec![D3d12ExecInputElement {
            semantic_name: "TEXCOORD".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 1, // PER_INSTANCE_DATA
            instance_data_step_rate: 1,
        }],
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
    };

    let bg_clear = [12.0f32 / 255.0, 16.0 / 255.0, 24.0 / 255.0, 1.0];
    let bg_ref = [12u8, 16, 24, 255];

    let cmds = vec![
        // Upload input values and per-instance bin IDs, zero-fill histogram + draw count.
        barrier_cmd(
            RES_VALUES,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        barrier_cmd(
            RES_BIN_IDS_VB,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        barrier_cmd(
            RES_HIST,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        barrier_cmd(
            RES_DRAW_COUNT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        barrier_cmd(
            RES_INDIRECT_ARGS,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RES_VALUES,
            dst_offset: 0,
            src_id: RES_VALUES_UP,
            src_offset: 0,
            num_bytes: (NUM_VALUES * 4) as u64,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RES_BIN_IDS_VB,
            dst_offset: 0,
            src_id: RES_BIN_IDS_UP,
            src_offset: 0,
            num_bytes: 64,
        },
        D3d12ExecCommand::FillBuffer {
            dst_id: RES_HIST,
            dst_offset: 0,
            num_bytes: 256,
            pattern: vec![0, 0, 0, 0],
        },
        D3d12ExecCommand::FillBuffer {
            dst_id: RES_DRAW_COUNT,
            dst_offset: 0,
            num_bytes: 256,
            pattern: vec![0, 0, 0, 0],
        },
        D3d12ExecCommand::FillBuffer {
            dst_id: RES_INDIRECT_ARGS,
            dst_offset: 0,
            num_bytes: 256,
            pattern: vec![0, 0, 0, 0],
        },
        // Compute Pass 1: 16-bin atomic histogram over 4096 values.
        barrier_cmd(
            RES_VALUES,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RES_HIST,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_HIST_CS,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_hist_vals.spirv_binding,
                    kind: b_hist_vals.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: RES_VALUES,
                        offset: 0,
                        size: (NUM_VALUES * 4) as u64,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_hist_out.spirv_binding,
                    kind: b_hist_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: RES_HIST,
                        offset: 0,
                        size: 256,
                    },
                },
            ],
            x: 64,
            y: 1,
            z: 1,
        },
        // Compute Pass 2: compact active bins into DrawInstanced indirect args + draw count.
        barrier_cmd(
            RES_HIST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RES_INDIRECT_ARGS,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            RES_DRAW_COUNT,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_ARGS_CS,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_args_hist.spirv_binding,
                    kind: b_args_hist.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: RES_HIST,
                        offset: 0,
                        size: 256,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_args_out.spirv_binding,
                    kind: b_args_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: RES_INDIRECT_ARGS,
                        offset: 0,
                        size: 256,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_args_cnt.spirv_binding,
                    kind: b_args_cnt.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: RES_DRAW_COUNT,
                        offset: 0,
                        size: 256,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        // Graphics Pass 3: counted DrawIndirect renders proportional colored bars.
        barrier_cmd(
            RES_INDIRECT_ARGS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        barrier_cmd(
            RES_DRAW_COUNT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        barrier_cmd(
            RES_BIN_IDS_VB,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        ),
        barrier_cmd(
            RES_RTV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_RTV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_clear,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_RTV, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(RES_BIN_IDS_VB, 0, 4)],
        },
        D3d12ExecCommand::DrawIndirect {
            pso_id: PSO_BAR_GFX,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_vs_hist.spirv_binding,
                kind: b_vs_hist.kind,
                stages: SHADER_STAGE_VERTEX_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: RES_HIST,
                    offset: 0,
                    size: 256,
                },
            }],
            arg_buf_id: RES_INDIRECT_ARGS,
            arg_offset: 0,
            count_buf_id: Some(RES_DRAW_COUNT),
            count_offset: 0,
            max_count: 16,
            stride: 16,
        },
        // Readbacks: rendered image, histogram counts, and GPU active draw count.
        barrier_cmd(
            RES_RTV,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            RES_HIST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            RES_DRAW_COUNT,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_IMG,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: RES_RTV,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RES_RB_HIST,
            dst_offset: 0,
            src_id: RES_HIST,
            src_offset: 0,
            num_bytes: 64,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RES_RB_COUNT,
            dst_offset: 0,
            src_id: RES_DRAW_COUNT,
            src_offset: 0,
            num_bytes: 4,
        },
    ];

    let batch = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[
                (RES_VALUES_UP, values_bytes.as_slice()),
                (RES_BIN_IDS_UP, bin_ids_bytes.as_slice()),
            ],
            &[
                (RES_RB_IMG, RB_IMG_BYTES),
                (RES_RB_HIST, 64),
                (RES_RB_COUNT, 4),
            ],
            &[bar_pso],
            &cmp_psos,
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("entry908 test 1 batch");

    let hist_rb = find_rb(&batch.readback_buffers, RES_RB_HIST);
    let count_rb = find_rb(&batch.readback_buffers, RES_RB_COUNT);
    let img_rb = find_rb(&batch.readback_buffers, RES_RB_IMG);

    let mut gpu_hist = [0u32; 16];
    for i in 0..16 {
        gpu_hist[i] = u32::from_le_bytes(hist_rb[i * 4..i * 4 + 4].try_into().unwrap());
    }
    let gpu_draw_count = u32::from_le_bytes(count_rb[0..4].try_into().unwrap());

    assert_eq!(
        gpu_hist, EXPECTED_HIST,
        "16-bin atomic histogram must match exact deterministic counts"
    );
    assert_eq!(
        gpu_draw_count, expected_active_bins,
        "indirect draw count must equal active bin count (12)"
    );

    let mut mismatches = 0usize;
    let mut active_bar_pixels = 0usize;
    let mut bg_pixels = 0usize;
    for y in 0..H {
        for x in 0..W {
            let bin = x / 8;
            let local_x = x % 8;
            let count = EXPECTED_HIST[bin as usize];
            let bar_h = count / 8;
            let in_bar_x = (1..=6).contains(&local_x);
            let in_bar_y = count > 0 && y >= H - bar_h;
            let expected = if in_bar_x && in_bar_y {
                active_bar_pixels += 1;
                expected_hist_bin_color(bin)
            } else {
                bg_pixels += 1;
                bg_ref
            };
            let got = read_rgba8(img_rb, PITCH, x, y);
            let diff = got[0]
                .abs_diff(expected[0])
                .max(got[1].abs_diff(expected[1]))
                .max(got[2].abs_diff(expected[2]));
            if diff > 1 {
                if mismatches < 12 {
                    eprintln!(
                        "[entry908 test 1 mismatch] ({x},{y}) bin={bin} bar_h={bar_h} got={got:?} expected={expected:?}"
                    );
                }
                mismatches += 1;
            }
        }
    }

    eprintln!(
        "[entry908 test 1] adapter=`{}` draw_count={gpu_draw_count} bar_px={active_bar_pixels} bg_px={bg_pixels} mismatches={mismatches}",
        caps.device_name,
    );
    assert_eq!(
        mismatches, 0,
        "indirect histogram visualization must have exact bar heights and zero bin bleed"
    );

    let all_ids = [
        RES_VALUES_UP,
        RES_VALUES,
        RES_HIST,
        RES_INDIRECT_ARGS,
        RES_DRAW_COUNT,
        RES_BIN_IDS_UP,
        RES_BIN_IDS_VB,
        RES_RTV,
        RES_RB_IMG,
        RES_RB_HIST,
        RES_RB_COUNT,
    ];
    cleanup_and_check_leaks(&mut exec, &all_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: 4-Mip Address-Mode Sampler Matrix (WRAP / MIRROR / CLAMP / BORDER)
// ============================================================================

const MIP_SAMPLER_PS_HLSL: &str = r#"
Texture2D<float4> gTex : register(t0);
SamplerState gWrap   : register(s0);
SamplerState gMirror : register(s1);
SamplerState gClamp  : register(s2);
SamplerState gBorder : register(s3);

float4 main(float4 pos : SV_Position) : SV_Target0 {
    uint px = (uint)pos.x;
    uint py = (uint)pos.y;
    uint col = px / 16u;
    uint row = py / 16u;
    float lx = float(px % 16u) + 0.5;
    float u = -0.5 + (lx / 16.0) * 2.0;
    float2 uv = float2(u, 0.5);
    float mip = float(row);

    if (col == 0u) {
        return gTex.SampleLevel(gWrap, uv, mip);
    } else if (col == 1u) {
        return gTex.SampleLevel(gMirror, uv, mip);
    } else if (col == 2u) {
        return gTex.SampleLevel(gClamp, uv, mip);
    } else {
        return gTex.SampleLevel(gBorder, uv, mip);
    }
}
"#;

fn mip_band_color(mip: u32, band: u32) -> [u8; 4] {
    let v = (32 + band * 48) as u8;
    match mip {
        0 => [240, v, 24, 255],
        1 => [24, 240, v, 255],
        2 => [v, 24, 240, 255],
        _ => [220, 200, v, 255],
    }
}

fn cpu_address_u(mode: u32, u: f32) -> Option<f32> {
    match mode {
        0 => {
            // WRAP
            Some(u.rem_euclid(1.0))
        }
        1 => {
            // MIRROR
            let t = u.rem_euclid(2.0);
            Some(if t <= 1.0 { t } else { 2.0 - t })
        }
        2 => {
            // CLAMP
            Some(u.clamp(0.0, 1.0))
        }
        _ => {
            // BORDER
            if (0.0..=1.0).contains(&u) {
                Some(u)
            } else {
                None
            }
        }
    }
}

fn make_point_sampler(
    address_mode: u32,
    border_color: u32,
    custom_border_rgba: Option<[f32; 4]>,
) -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
        filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        address_u: address_mode,
        address_v: address_mode,
        address_w: address_mode,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: D3D12_COMPARISON_FUNC_ALWAYS,
        border_color,
        custom_border_rgba,
        min_lod: 0.0,
        max_lod: 3.0,
    }
}

#[test]
fn entry908_mip4_sampler_address_modes_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "mip4_sampler_address_modes";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (PITCH * H) as usize;

    const CUSTOM_BORDER_F32: [f32; 4] = [0.50, 0.10, 0.75, 1.0];
    let expected_border: [u8; 4] = if caps.custom_border_color {
        [
            (CUSTOM_BORDER_F32[0] * 255.0).round() as u8,
            (CUSTOM_BORDER_F32[1] * 255.0).round() as u8,
            (CUSTOM_BORDER_F32[2] * 255.0).round() as u8,
            255,
        ]
    } else {
        [255, 255, 255, 255]
    };

    // Pack 4 mips (32x32, 16x16, 8x8, 4x4) into a single upload buffer with 512-byte aligned offsets.
    let mip_dims: [u32; 4] = [32, 16, 8, 4];
    let mut upload_bytes = Vec::new();
    let mut mip_offsets = [0u64; 4];
    let mut mip_pitches = [0u32; 4];

    for (mip, &dim) in mip_dims.iter().enumerate() {
        let off = upload_bytes.len().div_ceil(512) * 512;
        upload_bytes.resize(off, 0);
        mip_offsets[mip] = off as u64;
        let pitch = aligned_pitch(dim * 4);
        mip_pitches[mip] = pitch;

        let mut mip_buf = vec![0u8; (pitch * dim) as usize];
        for y in 0..dim {
            for x in 0..dim {
                let band = (x * 4) / dim;
                let c = mip_band_color(mip as u32, band);
                let idx = (y * pitch + x * 4) as usize;
                mip_buf[idx..idx + 4].copy_from_slice(&c);
            }
        }
        upload_bytes.extend_from_slice(&mip_buf);
    }

    const RES_MIP_UP: u64 = 908_2001;
    const RES_TEX: u64 = 908_2002;
    const RES_RTV: u64 = 908_2003;
    const RES_RB: u64 = 908_2004;
    const PSO_GFX: u64 = 908_2101;

    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "entry908_t2_vs.hlsl",
        FULLSCREEN_TRI_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "entry908_t2_ps.hlsl",
        MIP_SAMPLER_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_tex = find_binding(&ps_bindings, &[1], 0);
    let b_s0 = find_binding(&ps_bindings, &[3], 0);
    let b_s1 = find_binding(&ps_bindings, &[3], 1);
    let b_s2 = find_binding(&ps_bindings, &[3], 2);
    let b_s3 = find_binding(&ps_bindings, &[3], 3);

    let resources = [
        make_buffer_spec(RES_MIP_UP, upload_bytes.len() as u64, true, false),
        make_tex2d_spec(RES_TEX, 32, 32, 4, DXGI_FORMAT_R8G8B8A8_UNORM, false, false),
        make_tex2d_spec(RES_RTV, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RES_RB, RB_BYTES as u64, false, true),
    ];

    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let pso = D3d12ExecGraphicsPsoSpec {
        id: PSO_GFX,
        vs_spirv: vs_spv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spv),
        bindings: merge_bindings(&[&vs_bindings, &ps_bindings]),
        vs_inputs: Vec::new(),
        input_elements: Vec::new(),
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
    };

    let mut cmds = vec![barrier_cmd(
        RES_TEX,
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )];
    for (mip, &dim) in mip_dims.iter().enumerate() {
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: RES_TEX,
            dst_mip: mip as u32,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: RES_MIP_UP,
            src_offset: mip_offsets[mip],
            row_pitch: mip_pitches[mip],
            width: dim,
            height: dim,
            depth: 1,
        });
    }
    cmds.extend([
        barrier_cmd(
            RES_TEX,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RES_RTV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_RTV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_RTV, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_tex.spirv_binding,
                    kind: b_tex.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: RES_TEX,
                        most_detailed_mip: 0,
                        mip_levels: 4,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_s0.spirv_binding,
                    kind: b_s0.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: make_point_sampler(D3D12_TEXTURE_ADDRESS_MODE_WRAP, 0, None),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_s1.spirv_binding,
                    kind: b_s1.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: make_point_sampler(D3D12_TEXTURE_ADDRESS_MODE_MIRROR, 0, None),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_s2.spirv_binding,
                    kind: b_s2.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: make_point_sampler(D3D12_TEXTURE_ADDRESS_MODE_CLAMP, 0, None),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_s3.spirv_binding,
                    kind: b_s3.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: make_point_sampler(
                        D3D12_TEXTURE_ADDRESS_MODE_BORDER,
                        4,
                        Some(CUSTOM_BORDER_F32),
                    ),
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RES_RTV,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: RES_RTV,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let batch = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[(RES_MIP_UP, upload_bytes.as_slice())],
            &[(RES_RB, RB_BYTES)],
            &[pso],
            &[],
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("entry908 test 2 batch");

    let rb = find_rb(&batch.readback_buffers, RES_RB);
    let mut mismatches = 0usize;
    let mut border_hits = 0usize;
    for y in 0..H {
        let mip = y / 16;
        for x in 0..W {
            let mode = x / 16;
            let lx = (x % 16) as f32 + 0.5;
            let u = -0.5 + (lx / 16.0) * 2.0;
            let expected = match cpu_address_u(mode, u) {
                Some(au) => {
                    let band = ((au * 4.0).floor() as u32).min(3);
                    mip_band_color(mip, band)
                }
                None => {
                    border_hits += 1;
                    expected_border
                }
            };
            let got = read_rgba8(rb, PITCH, x, y);
            let diff = got[0]
                .abs_diff(expected[0])
                .max(got[1].abs_diff(expected[1]))
                .max(got[2].abs_diff(expected[2]));
            if diff > 1 {
                if mismatches < 12 {
                    eprintln!(
                        "[entry908 test 2 mismatch] ({x},{y}) mip={mip} mode={mode} u={u:.4} got={got:?} expected={expected:?}"
                    );
                }
                mismatches += 1;
            }
        }
    }

    // Spot-check that at u = -0.3125 (lx = 1.5 -> x%16 = 1), all 4 address modes return
    // 4 mutually distinct colors on mip 0.
    let c_wrap = read_rgba8(rb, PITCH, 1, 8);
    let c_mirror = read_rgba8(rb, PITCH, 17, 8);
    let c_clamp = read_rgba8(rb, PITCH, 33, 8);
    let c_border = read_rgba8(rb, PITCH, 49, 8);
    eprintln!(
        "[entry908 test 2] adapter=`{}` border_hits={border_hits} mismatches={mismatches} mip0@u=-0.3125 wrap={c_wrap:?} mirror={c_mirror:?} clamp={c_clamp:?} border={c_border:?}",
        caps.device_name,
    );
    assert_ne!(c_wrap, c_mirror, "WRAP and MIRROR must differ at u=-0.3125");
    assert_ne!(c_wrap, c_clamp, "WRAP and CLAMP must differ at u=-0.3125");
    assert_ne!(
        c_mirror, c_clamp,
        "MIRROR and CLAMP must differ at u=-0.3125"
    );
    assert_ne!(
        c_clamp, c_border,
        "CLAMP and BORDER must differ at u=-0.3125"
    );
    assert_eq!(
        mismatches, 0,
        "all 4096 pixels across 4 mips x 4 address modes must match CPU reference"
    );

    let all_ids = [RES_MIP_UP, RES_TEX, RES_RTV, RES_RB];
    cleanup_and_check_leaks(&mut exec, &all_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: AAA Depth-Prepass -> COMPARISON_FUNC_EQUAL Zero-Overdraw Shading
// ============================================================================

const ZPREPASS_VS_HLSL: &str = r#"
struct VsIn {
    float3 pos : POSITION;
    float4 col : COLOR0;
};

struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

VsOut main(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos, 1.0);
    o.col = input.col;
    return o;
}
"#;

const ZPREPASS_POISON_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

float4 main(PsIn input) : SV_Target0 {
    return float4(1.0, 0.0, 1.0, 1.0);
}
"#;

const ZPREPASS_SHADE_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

float4 main(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

#[test]
fn entry908_zprepass_equal_zero_overdraw_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "zprepass_equal_zero_overdraw";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (PITCH * H) as usize;

    // 3 overlapping axis-aligned rectangles (2 triangles each = 6 verts per layer) at distinct
    // depths so pixel ownership is 100% deterministic with zero diagonal edge ambiguity:
    // - Back   (z = 0.80, Blue):  covers x in [8..56),  y in [8..56)  -> NDC [-0.75, 0.75]
    // - Middle (z = 0.50, Green): covers x in [16..48), y in [16..48) -> NDC [-0.50, 0.50]
    // - Front  (z = 0.20, Red):   covers x in [24..40), y in [24..40) -> NDC [-0.25, 0.25]
    let back_col = [30.0f32 / 255.0, 80.0 / 255.0, 235.0 / 255.0, 1.0];
    let mid_col = [35.0f32 / 255.0, 220.0 / 255.0, 75.0 / 255.0, 1.0];
    let front_col = [235.0f32 / 255.0, 45.0 / 255.0, 40.0 / 255.0, 1.0];
    let bg_clear = [18.0f32 / 255.0, 22.0 / 255.0, 34.0 / 255.0, 1.0];

    let push_quad = |buf: &mut Vec<u8>, half: f32, z: f32, col: [f32; 4]| {
        let pts: [[f32; 2]; 6] = [
            [-half, -half],
            [half, -half],
            [half, half],
            [-half, -half],
            [half, half],
            [-half, half],
        ];
        for p in pts {
            for f in [p[0], p[1], z, col[0], col[1], col[2], col[3]] {
                buf.extend_from_slice(&f.to_le_bytes());
            }
        }
    };

    let mut vb_bytes = Vec::with_capacity(18 * 28);
    // Verts 0..6: Back (z = 0.80)
    push_quad(&mut vb_bytes, 0.75, 0.80, back_col);
    // Verts 6..12: Middle (z = 0.50)
    push_quad(&mut vb_bytes, 0.50, 0.50, mid_col);
    // Verts 12..18: Front (z = 0.20)
    push_quad(&mut vb_bytes, 0.25, 0.20, front_col);

    const RES_VB_UP: u64 = 908_3001;
    const RES_VB: u64 = 908_3002;
    const RES_RTV: u64 = 908_3003;
    const RES_DSV: u64 = 908_3004;
    const RES_RB: u64 = 908_3005;

    const PSO_ZPREPASS: u64 = 908_3101;
    const PSO_SHADE_EQ: u64 = 908_3102;

    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "entry908_t3_vs.hlsl",
        ZPREPASS_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (poison_ps_spv, poison_ps_bindings) = compile_hlsl_stage(
        "entry908_t3_poison_ps.hlsl",
        ZPREPASS_POISON_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (shade_ps_spv, shade_ps_bindings) = compile_hlsl_stage(
        "entry908_t3_shade_ps.hlsl",
        ZPREPASS_SHADE_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let resources = [
        make_buffer_spec(RES_VB_UP, vb_bytes.len() as u64, true, false),
        make_buffer_spec(RES_VB, vb_bytes.len() as u64, false, false),
        make_tex2d_spec(RES_RTV, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(RES_DSV, W, H, 1, DXGI_FORMAT_D32_FLOAT, true, false),
        make_buffer_spec(RES_RB, RB_BYTES as u64, false, true),
    ];

    let input_elements = vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "COLOR".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 12,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];
    let vs_inputs = vec![("POSITION".to_owned(), 0, 0), ("COLOR".to_owned(), 0, 1)];

    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;

    // Pass 1 PSO: depth write enabled (LESS), RenderTargetWriteMask = 0.
    let pso_zprepass = D3d12ExecGraphicsPsoSpec {
        id: PSO_ZPREPASS,
        vs_spirv: vs_spv.clone(),
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(poison_ps_spv),
        bindings: merge_bindings(&[&vs_bindings, &poison_ps_bindings]),
        vs_inputs: vs_inputs.clone(),
        input_elements: input_elements.clone(),
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: true,
        depth_write: true,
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
        write_mask: [0; 8], // RenderTargetWriteMask = 0
        num_rts: 1,
        rtv_formats,
        dsv_format: DXGI_FORMAT_D32_FLOAT,
    };

    // Pass 2 PSO: DEPTH_WRITE_MASK_ZERO + COMPARISON_FUNC_EQUAL, color write enabled.
    let pso_shade_eq = D3d12ExecGraphicsPsoSpec {
        id: PSO_SHADE_EQ,
        vs_spirv: vs_spv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(shade_ps_spv),
        bindings: merge_bindings(&[&vs_bindings, &shade_ps_bindings]),
        vs_inputs,
        input_elements,
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: true,
        depth_write: false, // DEPTH_WRITE_MASK_ZERO
        depth_func: D3D12_COMPARISON_FUNC_EQUAL,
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
        dsv_format: DXGI_FORMAT_D32_FLOAT,
    };

    let cmds = vec![
        barrier_cmd(
            RES_VB,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RES_VB,
            dst_offset: 0,
            src_id: RES_VB_UP,
            src_offset: 0,
            num_bytes: vb_bytes.len() as u64,
        },
        barrier_cmd(
            RES_VB,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        ),
        barrier_cmd(
            RES_RTV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        barrier_cmd(
            RES_DSV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_RTV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_clear,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: RES_DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_RTV, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(RES_DSV, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(RES_VB, 0, 28)],
        },
        // Pass 1 (Z-prepass): mixed order Middle -> Front -> Back, depth write ON, color mask 0.
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_ZPREPASS,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_ZPREPASS,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 12,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_ZPREPASS,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Transition depth from DEPTH_WRITE -> DEPTH_READ for zero-overdraw EQUAL shading pass.
        barrier_cmd(
            RES_DSV,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_DEPTH_READ,
        ),
        // Pass 2 (Shading): worst-case reverse painter's order Front -> Middle -> Back.
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SHADE_EQ,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 12,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SHADE_EQ,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SHADE_EQ,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RES_RTV,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: RES_RTV,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[(RES_VB_UP, vb_bytes.as_slice())],
            &[(RES_RB, RB_BYTES)],
            &[pso_zprepass, pso_shade_eq],
            &[],
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("entry908 test 3 batch");

    let rb = find_rb(&batch.readback_buffers, RES_RB);
    let ref_bg = [18u8, 22, 34, 255];
    let ref_back = [30u8, 80, 235, 255];
    let ref_mid = [35u8, 220, 75, 255];
    let ref_front = [235u8, 45, 40, 255];

    let mut mismatches = 0usize;
    let mut poison_hits = 0usize;
    let mut counts = [0usize; 4]; // bg, back, mid, front
    for y in 0..H {
        for x in 0..W {
            let (expected, bucket) = if (24..40).contains(&x) && (24..40).contains(&y) {
                (ref_front, 3)
            } else if (16..48).contains(&x) && (16..48).contains(&y) {
                (ref_mid, 2)
            } else if (8..56).contains(&x) && (8..56).contains(&y) {
                (ref_back, 1)
            } else {
                (ref_bg, 0)
            };
            counts[bucket] += 1;
            let got = read_rgba8(rb, PITCH, x, y);
            if got[0] > 240 && got[1] < 15 && got[2] > 240 {
                poison_hits += 1;
            }
            let diff = got[0]
                .abs_diff(expected[0])
                .max(got[1].abs_diff(expected[1]))
                .max(got[2].abs_diff(expected[2]));
            if diff > 1 {
                if mismatches < 12 {
                    eprintln!(
                        "[entry908 test 3 mismatch] ({x},{y}) got={got:?} expected={expected:?}"
                    );
                }
                mismatches += 1;
            }
        }
    }

    eprintln!(
        "[entry908 test 3] adapter=`{}` counts(bg,back,mid,front)={counts:?} poison_hits={poison_hits} mismatches={mismatches}",
        caps.device_name,
    );
    assert_eq!(
        poison_hits, 0,
        "Pass 1 RenderTargetWriteMask=0 must never leak poison magenta"
    );
    assert_eq!(
        mismatches, 0,
        "Z-prepass + COMPARISON_FUNC_EQUAL shading must match all 4096 pixels with zero Z-fighting or overdraw bleed"
    );

    let all_ids = [RES_VB_UP, RES_VB, RES_RTV, RES_DSV, RES_RB];
    cleanup_and_check_leaks(&mut exec, &all_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: 3-Queue (COPY -> COMPUTE -> DIRECT) 6-Frame Ring-Buffer Stress Soak
// ============================================================================

const RING_XFORM_CS_HLSL: &str = r#"
struct RawVert {
    float2 pos;
    float2 offset;
    float4 base_col;
};

struct XformVert {
    float2 pos;
    float4 col;
};

StructuredBuffer<RawVert> gIn : register(t0);
RWStructuredBuffer<XformVert> gOut : register(u0);

[numthreads(6, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 6u) {
        return;
    }
    RawVert v = gIn[tid.x];
    XformVert o;
    o.pos = v.pos + v.offset;
    o.col = float4(saturate(v.base_col.rgb + float3(0.08, 0.04, 0.02)), 1.0);
    gOut[tid.x] = o;
}
"#;

const RING_DRAW_VS_HLSL: &str = r#"
struct VsIn {
    float2 pos : POSITION;
    float4 col : COLOR0;
};

struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

VsOut main(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos, 0.0, 1.0);
    o.col = input.col;
    return o;
}
"#;

const RING_DRAW_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

float4 main(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

#[test]
fn entry908_3queue_6frame_ring_soak_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "3queue_6frame_ring_soak";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (PITCH * H) as usize;
    const NUM_FRAMES: usize = 6;
    const NUM_SLOTS: usize = 2;

    const FENCE_ID: u64 = 908_4901;
    const RES_UP: [u64; NUM_SLOTS] = [908_4001, 908_4101];
    const RES_IN: [u64; NUM_SLOTS] = [908_4002, 908_4102];
    const RES_XFORM: [u64; NUM_SLOTS] = [908_4003, 908_4103];
    const RES_RTV: [u64; NUM_SLOTS] = [908_4004, 908_4104];
    const RES_RB: [u64; NUM_SLOTS] = [908_4005, 908_4105];

    const PSO_CS: u64 = 908_4201;
    const PSO_GFX: u64 = 908_4202;

    let (cs_spv, cs_bindings) = compile_hlsl_stage(
        "entry908_t4_xform_cs.hlsl",
        RING_XFORM_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "entry908_t4_draw_vs.hlsl",
        RING_DRAW_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "entry908_t4_draw_ps.hlsl",
        RING_DRAW_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_cs_in = find_binding(&cs_bindings, &[2], 0);
    let b_cs_out = find_binding(&cs_bindings, &[4], 0);

    let mut resources = Vec::with_capacity(NUM_SLOTS * 5);
    for slot in 0..NUM_SLOTS {
        resources.push(make_buffer_spec(RES_UP[slot], 512, true, false));
        resources.push(make_buffer_spec(RES_IN[slot], 512, false, false));
        resources.push(make_buffer_spec(RES_XFORM[slot], 512, false, false));
        resources.push(make_tex2d_spec(
            RES_RTV[slot],
            W,
            H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ));
        resources.push(make_buffer_spec(RES_RB[slot], RB_BYTES as u64, false, true));
    }

    let cmp_pso = D3d12ExecComputePsoSpec {
        id: PSO_CS,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    };

    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let gfx_pso = D3d12ExecGraphicsPsoSpec {
        id: PSO_GFX,
        vs_spirv: vs_spv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spv),
        bindings: merge_bindings(&[&vs_bindings, &ps_bindings]),
        vs_inputs: vec![("POSITION".to_owned(), 0, 0), ("COLOR".to_owned(), 0, 1)],
        input_elements: vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_owned(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "COLOR".to_owned(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 8,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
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
    };

    // Unique per-frame (offset_ndc, base_rgb, bg_rgb) signatures across all 6 frames.
    let frame_specs: [([f32; 2], [f32; 3], [f32; 3]); NUM_FRAMES] = [
        ([-0.375, 0.25], [0.80, 0.15, 0.10], [0.06, 0.08, 0.14]),
        ([0.375, 0.25], [0.12, 0.78, 0.18], [0.12, 0.06, 0.14]),
        ([-0.375, -0.25], [0.14, 0.20, 0.82], [0.06, 0.14, 0.10]),
        ([0.375, -0.25], [0.76, 0.68, 0.10], [0.14, 0.10, 0.06]),
        ([0.0, 0.375], [0.72, 0.14, 0.74], [0.08, 0.12, 0.16]),
        ([0.0, -0.375], [0.10, 0.72, 0.76], [0.16, 0.08, 0.12]),
    ];

    exec.create_fence(FENCE_ID, 0).expect("create_fence");
    let mut slot_last_fence = [0u64; NUM_SLOTS];
    let mut slot_initialized = [false; NUM_SLOTS];
    let mut fence_cursor = 0u64;
    let mut registered_initial = false;

    for (frame, &(offset, base_rgb, bg_rgb)) in frame_specs.iter().enumerate() {
        let slot = frame % NUM_SLOTS;
        if slot_last_fence[slot] > 0 {
            exec.fence_wait_cpu(FENCE_ID, slot_last_fence[slot])
                .expect("fence_wait_cpu before ring slot reuse");
        }

        // Base quad centered at (0,0) with half-extent 0.25 (16x16 px); compute adds `offset`
        // and shifts color by +(0.08, 0.04, 0.02).
        let half = 0.25f32;
        let pts: [[f32; 2]; 6] = [
            [-half, -half],
            [half, -half],
            [half, half],
            [-half, -half],
            [half, half],
            [-half, half],
        ];
        let mut up_bytes = Vec::with_capacity(6 * 32);
        for p in pts {
            for f in [
                p[0],
                p[1],
                offset[0],
                offset[1],
                base_rgb[0],
                base_rgb[1],
                base_rgb[2],
                1.0f32,
            ] {
                up_bytes.extend_from_slice(&f.to_le_bytes());
            }
        }

        let f_copy = fence_cursor + 1;
        let f_comp = fence_cursor + 2;
        let f_direct = fence_cursor + 3;
        fence_cursor = f_direct;

        // Stage 1: COPY queue uploads RawVerts into RES_IN[slot] and signals f_copy.
        let copy_cmds = vec![
            barrier_cmd(
                RES_IN[slot],
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: RES_IN[slot],
                dst_offset: 0,
                src_id: RES_UP[slot],
                src_offset: 0,
                num_bytes: up_bytes.len() as u64,
            },
            barrier_cmd(
                RES_IN[slot],
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COMMON,
            ),
        ];

        let init_res = if !registered_initial {
            resources.as_slice()
        } else {
            &[]
        };
        let init_gfx = if !registered_initial {
            std::slice::from_ref(&gfx_pso)
        } else {
            &[]
        };
        let init_cmp = if !registered_initial {
            std::slice::from_ref(&cmp_pso)
        } else {
            &[]
        };
        registered_initial = true;

        let s_copy = exec
            .execute_batch_on_queue(
                D3d12ExecQueueKind::Copy,
                init_res,
                &[(RES_UP[slot], up_bytes.as_slice())],
                &[],
                init_gfx,
                init_cmp,
                &copy_cmds,
                &[],
                &[(FENCE_ID, f_copy)],
                false,
                None,
            )
            .unwrap_or_else(|e| panic!("frame {frame} COPY failed: {e:?}"));

        // Stage 2: COMPUTE queue waits on f_copy, transforms RES_IN -> RES_XFORM, signals f_comp.
        let comp_cmds = vec![
            barrier_cmd(
                RES_IN[slot],
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            ),
            barrier_cmd(
                RES_XFORM[slot],
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
            D3d12ExecCommand::Dispatch {
                pso_id: PSO_CS,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: b_cs_in.spirv_binding,
                        kind: b_cs_in.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: RES_IN[slot],
                            offset: 0,
                            size: 192,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: b_cs_out.spirv_binding,
                        kind: b_cs_out.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: RES_XFORM[slot],
                            offset: 0,
                            size: 144,
                        },
                    },
                ],
                x: 1,
                y: 1,
                z: 1,
            },
            barrier_cmd(
                RES_IN[slot],
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            ),
            barrier_cmd(
                RES_XFORM[slot],
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            ),
        ];

        let s_comp = exec
            .execute_batch_on_queue(
                D3d12ExecQueueKind::Compute,
                &[],
                &[],
                &[],
                &[],
                &[],
                &comp_cmds,
                &[(FENCE_ID, f_copy)],
                &[(FENCE_ID, f_comp)],
                false,
                None,
            )
            .unwrap_or_else(|e| panic!("frame {frame} COMPUTE failed: {e:?}"));

        // Stage 3: DIRECT queue waits on f_comp, draws RES_XFORM -> RES_RTV, copies to RES_RB,
        // signals f_direct.
        let rtv_before = if slot_initialized[slot] {
            D3D12_RESOURCE_STATE_COPY_SOURCE
        } else {
            D3D12_RESOURCE_STATE_COMMON
        };
        slot_initialized[slot] = true;

        let direct_cmds = vec![
            barrier_cmd(
                RES_XFORM[slot],
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
            ),
            barrier_cmd(
                RES_RTV[slot],
                rtv_before,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            ),
            D3d12ExecCommand::ClearRtv {
                resource_id: RES_RTV[slot],
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [bg_rgb[0], bg_rgb[1], bg_rgb[2], 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(RES_RTV[slot], 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(RES_XFORM[slot], 0, 24)],
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_GFX,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            barrier_cmd(
                RES_XFORM[slot],
                D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
                D3D12_RESOURCE_STATE_COMMON,
            ),
            barrier_cmd(
                RES_RTV[slot],
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RES_RB[slot],
                dst_offset: 0,
                row_pitch: PITCH,
                width: W,
                height: H,
                src_tex_id: RES_RTV[slot],
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let s_direct = exec
            .execute_batch_on_queue(
                D3d12ExecQueueKind::Direct,
                &[],
                &[],
                &[(RES_RB[slot], RB_BYTES)],
                &[],
                &[],
                &direct_cmds,
                &[(FENCE_ID, f_comp)],
                &[(FENCE_ID, f_direct)],
                true,
                None,
            )
            .unwrap_or_else(|e| panic!("frame {frame} DIRECT failed: {e:?}"));

        slot_last_fence[slot] = f_direct;

        let completed = exec
            .fence_completed_value(FENCE_ID)
            .expect("fence_completed_value");
        assert!(
            completed >= f_direct,
            "frame {frame}: timeline fence must reach >= {f_direct}, got {completed}"
        );

        let rb = find_rb(&s_direct.readback_buffers, RES_RB[slot]);
        // Expected quad pixel bounds in 64x64:
        // x_px = (ndc_x * 0.5 + 0.5) * 64, y_px = (0.5 - ndc_y * 0.5) * 64
        let x0 = (((offset[0] - half) * 0.5 + 0.5) * W as f32).round() as u32;
        let x1 = (((offset[0] + half) * 0.5 + 0.5) * W as f32).round() as u32;
        let y0 = ((0.5 - (offset[1] + half) * 0.5) * H as f32).round() as u32;
        let y1 = ((0.5 - (offset[1] - half) * 0.5) * H as f32).round() as u32;

        let expected_fg = [
            ((base_rgb[0] + 0.08).clamp(0.0, 1.0) * 255.0).round() as u8,
            ((base_rgb[1] + 0.04).clamp(0.0, 1.0) * 255.0).round() as u8,
            ((base_rgb[2] + 0.02).clamp(0.0, 1.0) * 255.0).round() as u8,
            255,
        ];
        let expected_bg = [
            (bg_rgb[0] * 255.0).round() as u8,
            (bg_rgb[1] * 255.0).round() as u8,
            (bg_rgb[2] * 255.0).round() as u8,
            255,
        ];

        let mut mismatches = 0usize;
        let mut fg_count = 0usize;
        for y in 0..H {
            for x in 0..W {
                let in_quad = (x0..x1).contains(&x) && (y0..y1).contains(&y);
                let expected = if in_quad {
                    fg_count += 1;
                    expected_fg
                } else {
                    expected_bg
                };
                let got = read_rgba8(rb, PITCH, x, y);
                let diff = got[0]
                    .abs_diff(expected[0])
                    .max(got[1].abs_diff(expected[1]))
                    .max(got[2].abs_diff(expected[2]));
                if diff > 1 {
                    if mismatches < 8 {
                        eprintln!(
                            "[entry908 test 4 frame {frame} slot {slot} mismatch] ({x},{y}) got={got:?} expected={expected:?}"
                        );
                    }
                    mismatches += 1;
                }
            }
        }
        eprintln!(
            "[entry908 test 4] adapter=`{}` frame={frame} slot={slot} queues=({},{},{}) fence={completed} fg_px={fg_count} fg={expected_fg:?} mismatches={mismatches}",
            caps.device_name,
            s_copy.submitted_queue_slot,
            s_comp.submitted_queue_slot,
            s_direct.submitted_queue_slot,
        );
        assert_eq!(
            fg_count, 256,
            "frame {frame}: transformed quad must cover exact 16x16=256 pixels"
        );
        assert_eq!(
            mismatches, 0,
            "frame {frame} (slot {slot}) must match unique per-frame RGB signature with zero stale bleed"
        );
    }

    exec.destroy_fence(FENCE_ID);
    let all_ids = [
        RES_UP[0],
        RES_IN[0],
        RES_XFORM[0],
        RES_RTV[0],
        RES_RB[0],
        RES_UP[1],
        RES_IN[1],
        RES_XFORM[1],
        RES_RTV[1],
        RES_RB[1],
    ];
    cleanup_and_check_leaks(&mut exec, &all_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
