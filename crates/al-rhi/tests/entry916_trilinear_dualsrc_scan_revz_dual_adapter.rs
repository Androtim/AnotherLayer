//! Entry #916: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **Fractional-LOD Trilinear Mip Blending (`MIN_MAG_MIP_LINEAR`)
//!    (`entry916_trilinear_fractional_lod_mip_blending_dual_adapter`):**
//!    - Uploads a 4-mip color-coded `32x32` `R8G8B8A8_UNORM` `Texture2D` (mip 0 red, mip 1 green,
//!      mip 2 blue, mip 3 yellow) via `CopyBufferToTexture` across mips `0..4`.
//!    - Samples the mip chain with `D3D12_FILTER_MIN_MAG_MIP_LINEAR` (`0x15`) at explicit
//!      fractional LODs (`0.0`, `0.5`, `1.0`, `1.5`, `2.0`, `2.5`) across 6 vertical strips in a
//!      `96x16` RTV.
//!    - Readback verifies all `1536/1536` pixels match exact integer-mip colors and exact 50/50
//!      linear blending between adjacent mips, plus strict zero-leak teardown.
//!
//! 2. **Dual-Source Color Blending (`SV_Target0` + `SV_Target1`, `ONE`/`SRC1_COLOR` +
//!    `INV_SRC1_COLOR`) (`entry916_dual_source_color_blending_per_channel_dual_adapter`):**
//!    - Clears a `32x32` `R8G8B8A8_UNORM` RTV to a known non-uniform background
//!      `[0.80, 0.60, 0.40, 1.0]`.
//!    - Compiles a real HLSL `ps_6_0` shader outputting `SV_Target0` (source color) and
//!      `SV_Target1` (per-channel RGB coverage `[0.25, 0.50, 0.75, 1.0]`), exercising `al-rhi`
//!      SPIR-V dual-source output patching (`Location 0, Index 0/1`).
//!    - Renders the left half with `SrcBlend = ONE, DestBlend = INV_SRC1_COLOR` and the right
//!      half with `SrcBlend = SRC1_COLOR, DestBlend = INV_SRC1_COLOR`.
//!    - Readback verifies all `1024/1024` pixels match exact independent per-channel blended
//!      R/G/B values, plus strict zero-leak teardown.
//!
//! 3. **Two-Pass Parallel Exclusive Prefix-Sum Scan (`groupshared`) -> Scatter Compaction ->
//!    Graphics Visualization (`entry916_prefix_sum_scan_scatter_compaction_gfx_dual_adapter`):**
//!    - Uploads 128 deterministic `uint` items (mix of active non-zero values and inactive zeros).
//!    - Compute Pass 1 (`cs_6_0`, `[numthreads(128, 1, 1)]`) computes an exclusive Blelloch
//!      prefix-sum scan in `groupshared uint s_scan[128]` with `GroupMemoryBarrierWithGroupSync()`,
//!      emitting 128 exclusive offsets plus the total compacted count at index 128.
//!    - Compute Pass 2 (`cs_6_0`) scatters active items into dense compacted positions using the
//!      scanned offsets.
//!    - Graphics Pass 3 (`vs_6_0` + `ps_6_0`) visualizes the compacted buffer into a `128x8`
//!      `R8G8B8A8_UNORM` RTV.
//!    - Readback verifies all 129 scanned offsets/total, all 128 compacted buffer slots, and all
//!      `1024/1024` visualization pixels match the CPU reference exactly, plus strict zero-leak
//!      teardown.
//!
//! 4. **Reverse-Z Depth Testing (`D32_FLOAT` Clear `0.0`, `COMPARISON_FUNC_GREATER`) +
//!    Timeline-Fence Handoff to `COPY` Queue Readback
//!    (`entry916_reverse_z_depth_greater_copy_queue_readback_dual_adapter`):**
//!    - Clears a `64x64` `R8G8B8A8_UNORM` RTV and a `64x64` `D32_FLOAT` DSV (`depth = 0.0`).
//!    - Draws 3 overlapping depth layers (`z = 0.001` far, `z = 0.25` mid, `z = 0.5` near) in
//!      scrambled order (`mid -> near -> far`) with `D3D12_COMPARISON_FUNC_GREATER` on the
//!      `Direct` queue and signals timeline fence value `1`.
//!    - Hands off via timeline fence wait `(fence, 1)` to `D3d12ExecQueueKind::Copy` to execute
//!      `CopyTextureToBuffer` readback and signal `(fence, 2)`.
//!    - Readback verifies all `4096/4096` pixels reflect clean near > mid > far occlusion and
//!      confirmed `COPY` queue execution, plus strict zero-leak teardown.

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
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_SRC1_COLOR: u32 = 16;
const D3D12_BLEND_INV_SRC1_COLOR: u32 = 17;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_GREATER: u32 = 5;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;

const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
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
    dual_src_blend: bool,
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
    let dir = std::env::temp_dir().join(format!("al_entry916_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry916 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        vendor_id: info.vendor_id,
        device_id: info.device_id,
        dual_src_blend: vk_dev.supports_dual_src_blend(),
    };
    eprintln!(
        "[entry916] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} dual_src={}",
        caps.device_name, caps.vendor_id, caps.device_id, caps.dual_src_blend,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry916 skip] {label}: executor init failed ({e:?})");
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
    dsv_format: u32,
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
        "[entry916 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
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
// Test 1: Fractional-LOD Trilinear Mip Blending (MIN_MAG_MIP_LINEAR)
// ============================================================================

const TRILINEAR_PS_HLSL: &str = r#"
Texture2D<float4> gMipTex : register(t0);
SamplerState gTrilinear : register(s0);

struct PsIn {
    float4 pos : SV_Position;
};

float4 main(PsIn inp) : SV_Target0 {
    uint strip = min(uint(inp.pos.x) / 16u, 5u);
    float lod = float(strip) * 0.5;
    return gMipTex.SampleLevel(gTrilinear, float2(0.5, 0.5), lod);
}
"#;

fn fill_solid_mip(width: u32, height: u32, rgba: [u8; 4]) -> (Vec<u8>, u32) {
    let pitch = aligned_pitch(width * 4);
    let mut data = vec![0u8; (pitch * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let off = (y * pitch + x * 4) as usize;
            data[off..off + 4].copy_from_slice(&rgba);
        }
    }
    (data, pitch)
}

#[test]
fn entry916_trilinear_fractional_lod_mip_blending_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "trilinear_fractional_lod_mip_blending";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const TEX_W: u32 = 32;
    const TEX_H: u32 = 32;
    const MIP_LEVELS: u32 = 4;

    const OUT_W: u32 = 96; // 6 vertical strips of 16px each
    const OUT_H: u32 = 16;
    const OUT_PITCH: u32 = aligned_pitch(OUT_W * 4);
    const OUT_BYTES: usize = (OUT_PITCH * OUT_H) as usize;

    let mip_colors: [[u8; 4]; 4] = [
        [240, 20, 20, 255],  // Mip 0 (32x32): red
        [20, 240, 20, 255],  // Mip 1 (16x16): green
        [20, 20, 240, 255],  // Mip 2 (8x8):   blue
        [240, 240, 20, 255], // Mip 3 (4x4):   yellow
    ];
    let expected_strips: [[u8; 4]; 6] = [
        [240, 20, 20, 255],   // LOD 0.0: mip 0
        [130, 130, 20, 255],  // LOD 0.5: 50/50 mip 0 + mip 1
        [20, 240, 20, 255],   // LOD 1.0: mip 1
        [20, 130, 130, 255],  // LOD 1.5: 50/50 mip 1 + mip 2
        [20, 20, 240, 255],   // LOD 2.0: mip 2
        [130, 130, 130, 255], // LOD 2.5: 50/50 mip 2 + mip 3
    ];

    let (mip0_bytes, mip0_pitch) = fill_solid_mip(32, 32, mip_colors[0]);
    let (mip1_bytes, mip1_pitch) = fill_solid_mip(16, 16, mip_colors[1]);
    let (mip2_bytes, mip2_pitch) = fill_solid_mip(8, 8, mip_colors[2]);
    let (mip3_bytes, mip3_pitch) = fill_solid_mip(4, 4, mip_colors[3]);

    const BUF_MIP0: u64 = 916_1001;
    const BUF_MIP1: u64 = 916_1002;
    const BUF_MIP2: u64 = 916_1003;
    const BUF_MIP3: u64 = 916_1004;
    const TEX_MIP: u64 = 916_1005;
    const TEX_OUT: u64 = 916_1006;
    const BUF_RB: u64 = 916_1007;
    const PSO_TRILINEAR: u64 = 916_1101;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry916_t1_vs.hlsl",
        FULLSCREEN_TRI_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry916_t1_ps.hlsl",
        TRILINEAR_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_tex = find_binding(&ps_b, &[1], 0);
    let b_samp = find_binding(&ps_b, &[3], 0);

    let resources = [
        make_buffer_spec(BUF_MIP0, mip0_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_MIP1, mip1_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_MIP2, mip2_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_MIP3, mip3_bytes.len() as u64, true, false),
        make_tex2d_spec(
            TEX_MIP,
            TEX_W,
            TEX_H,
            MIP_LEVELS,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_OUT,
            OUT_W,
            OUT_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(BUF_RB, OUT_BYTES as u64, false, true),
    ];

    let gfx_psos = [base_gfx_pso(
        PSO_TRILINEAR,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    )];

    let cmds = vec![
        barrier_cmd(
            TEX_MIP,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_MIP,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: BUF_MIP0,
            src_offset: 0,
            row_pitch: mip0_pitch,
            width: 32,
            height: 32,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_MIP,
            dst_mip: 1,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: BUF_MIP1,
            src_offset: 0,
            row_pitch: mip1_pitch,
            width: 16,
            height: 16,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_MIP,
            dst_mip: 2,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: BUF_MIP2,
            src_offset: 0,
            row_pitch: mip2_pitch,
            width: 8,
            height: 8,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_MIP,
            dst_mip: 3,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: BUF_MIP3,
            src_offset: 0,
            row_pitch: mip3_pitch,
            width: 4,
            height: 4,
            depth: 1,
        },
        barrier_cmd(
            TEX_MIP,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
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
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_OUT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, OUT_W as f32, OUT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, OUT_W as i32, OUT_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_TRILINEAR,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_tex.spirv_binding,
                    kind: b_tex.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_MIP, 0, MIP_LEVELS),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_samp.spirv_binding,
                    kind: b_samp.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::Sampler {
                        filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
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
                    },
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_OUT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB,
            dst_offset: 0,
            row_pitch: OUT_PITCH,
            width: OUT_W,
            height: OUT_H,
            src_tex_id: TEX_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[
                (BUF_MIP0, mip0_bytes.as_slice()),
                (BUF_MIP1, mip1_bytes.as_slice()),
                (BUF_MIP2, mip2_bytes.as_slice()),
                (BUF_MIP3, mip3_bytes.as_slice()),
            ],
            &[(BUF_RB, OUT_BYTES)],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("trilinear fractional-LOD batch failed");

    let rb = find_rb(&res.readback_buffers, BUF_RB);
    let mut max_diff = 0u8;
    let mut strip_samples = [[0u8; 4]; 6];
    for y in 0..OUT_H {
        for x in 0..OUT_W {
            let strip = (x / 16).min(5) as usize;
            let got = read_rgba8(rb, OUT_PITCH, x, y);
            if y == OUT_H / 2 && x == (strip as u32) * 16 + 8 {
                strip_samples[strip] = got;
            }
            let exp = expected_strips[strip];
            let d = max_rgba_diff(got, exp);
            max_diff = max_diff.max(d);
            assert!(
                d <= 2,
                "[entry916 t1] adapter=`{}` strip={strip} lod={:.1} ({x},{y}) got={got:?} expected={exp:?} diff={d}",
                caps.device_name,
                strip as f32 * 0.5,
            );
        }
    }

    eprintln!(
        "[entry916 PASS] {label} on `{}`: pixels={}/{}, max_diff={max_diff}, strips={strip_samples:?}",
        caps.device_name,
        OUT_W * OUT_H,
        OUT_W * OUT_H,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            BUF_MIP0, BUF_MIP1, BUF_MIP2, BUF_MIP3, TEX_MIP, TEX_OUT, BUF_RB,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Dual-Source Color Blending (ONE / SRC1_COLOR + INV_SRC1_COLOR)
// ============================================================================

const DUAL_SRC_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
};

struct PsOut {
    float4 color0 : SV_Target0;
    float4 color1 : SV_Target1;
};

PsOut main(PsIn inp) {
    PsOut o;
    o.color0 = float4(0.20, 0.10, 0.05, 1.0);
    o.color1 = float4(0.25, 0.50, 0.75, 1.0);
    return o;
}
"#;

#[test]
fn entry916_dual_source_color_blending_per_channel_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "dual_source_color_blending_per_channel";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };
    if !caps.dual_src_blend {
        eprintln!(
            "[entry916 skip] {label}: adapter `{}` lacks dualSrcBlend",
            caps.device_name
        );
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const W: u32 = 32;
    const H: u32 = 32;
    const PITCH: u32 = aligned_pitch(W * 4);
    const OUT_BYTES: usize = (PITCH * H) as usize;

    const TEX_OUT: u64 = 916_2001;
    const BUF_RB: u64 = 916_2002;
    const PSO_ONE_INV_SRC1: u64 = 916_2101;
    const PSO_SRC1_INV_SRC1: u64 = 916_2102;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry916_t2_vs.hlsl",
        FULLSCREEN_TRI_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry916_t2_ps.hlsl",
        DUAL_SRC_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let merged_b = merge_bindings(&[&vs_b, &ps_b]);

    // Left half: SrcBlend = ONE, DestBlend = INV_SRC1_COLOR
    // bg = [0.80, 0.60, 0.40, 1.0], src0 = [0.20, 0.10, 0.05, 1.0], src1 = [0.25, 0.50, 0.75, 1.0]
    // R = 1.0*0.20 + (1-0.25)*0.80 = 0.80 -> 204
    // G = 1.0*0.10 + (1-0.50)*0.60 = 0.40 -> 102
    // B = 1.0*0.05 + (1-0.75)*0.40 = 0.15 -> 38
    let mut pso_left = base_gfx_pso(
        PSO_ONE_INV_SRC1,
        vs_spv.clone(),
        Some(ps_spv.clone()),
        merged_b.clone(),
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    pso_left.blend_enable[0] = true;
    pso_left.src_blend[0] = D3D12_BLEND_ONE;
    pso_left.dst_blend[0] = D3D12_BLEND_INV_SRC1_COLOR;
    pso_left.blend_op[0] = D3D12_BLEND_OP_ADD;
    pso_left.src_blend_alpha[0] = D3D12_BLEND_ONE;
    pso_left.dst_blend_alpha[0] = D3D12_BLEND_ZERO;
    pso_left.blend_op_alpha[0] = D3D12_BLEND_OP_ADD;

    // Right half: SrcBlend = SRC1_COLOR, DestBlend = INV_SRC1_COLOR
    // R = 0.25*0.20 + 0.75*0.80 = 0.65 -> 166
    // G = 0.50*0.10 + 0.50*0.60 = 0.35 -> 89
    // B = 0.75*0.05 + 0.25*0.40 = 0.1375 -> 35
    let mut pso_right = base_gfx_pso(
        PSO_SRC1_INV_SRC1,
        vs_spv,
        Some(ps_spv),
        merged_b,
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    pso_right.blend_enable[0] = true;
    pso_right.src_blend[0] = D3D12_BLEND_SRC1_COLOR;
    pso_right.dst_blend[0] = D3D12_BLEND_INV_SRC1_COLOR;
    pso_right.blend_op[0] = D3D12_BLEND_OP_ADD;
    pso_right.src_blend_alpha[0] = D3D12_BLEND_ONE;
    pso_right.dst_blend_alpha[0] = D3D12_BLEND_ZERO;
    pso_right.blend_op_alpha[0] = D3D12_BLEND_OP_ADD;

    let resources = [
        make_tex2d_spec(TEX_OUT, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB, OUT_BYTES as u64, false, true),
    ];

    let cmds = vec![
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
            color: [0.80, 0.60, 0.40, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_OUT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        // Left half: ONE / INV_SRC1_COLOR
        D3d12ExecCommand::SetScissors(vec![[0, 0, (W / 2) as i32, H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_ONE_INV_SRC1,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Right half: SRC1_COLOR / INV_SRC1_COLOR
        D3d12ExecCommand::SetScissors(vec![[(W / 2) as i32, 0, W as i32, H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SRC1_INV_SRC1,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_OUT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB,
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
            &[],
            &[(BUF_RB, OUT_BYTES)],
            &[pso_left, pso_right],
            &[],
            &cmds,
            None,
        )
        .expect("dual-source blend batch failed");

    let rb = find_rb(&res.readback_buffers, BUF_RB);
    let exp_left: [u8; 4] = [204, 102, 38, 255];
    let exp_right: [u8; 4] = [166, 89, 35, 255];
    let mut max_diff = 0u8;
    for y in 0..H {
        for x in 0..W {
            let got = read_rgba8(rb, PITCH, x, y);
            let exp = if x < W / 2 { exp_left } else { exp_right };
            let d = max_rgba_diff(got, exp);
            max_diff = max_diff.max(d);
            assert!(
                d <= 2,
                "[entry916 t2] adapter=`{}` ({x},{y}) got={got:?} expected={exp:?} diff={d}",
                caps.device_name,
            );
        }
    }

    let sample_left = read_rgba8(rb, PITCH, 8, 16);
    let sample_right = read_rgba8(rb, PITCH, 24, 16);
    eprintln!(
        "[entry916 PASS] {label} on `{}`: pixels={}/{}, max_diff={max_diff}, left_one_invsrc1={sample_left:?}, right_src1_invsrc1={sample_right:?}",
        caps.device_name,
        W * H,
        W * H,
    );

    cleanup_and_check_leaks(&mut exec, &[TEX_OUT, BUF_RB], label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Parallel Exclusive Prefix-Sum Scan (groupshared) -> Scatter -> Gfx
// ============================================================================

const SCAN_PREFIX_CS_HLSL: &str = r#"
StructuredBuffer<uint> gInput : register(t0);
RWStructuredBuffer<uint> gOffsets : register(u0);

groupshared uint s_scan[128];

[numthreads(128, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID) {
    uint i = gtid.x;
    uint pred = (gInput[i] != 0u) ? 1u : 0u;
    s_scan[i] = pred;
    GroupMemoryBarrierWithGroupSync();

    // Up-sweep (reduction) phase over 128 elements.
    [unroll]
    for (uint stride = 1u; stride < 128u; stride <<= 1u) {
        uint step = stride << 1u;
        if (((i + 1u) % step) == 0u) {
            s_scan[i] += s_scan[i - stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    uint total = 0u;
    if (i == 127u) {
        total = s_scan[127];
        s_scan[127] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    // Down-sweep phase to produce exclusive prefix sums.
    [unroll]
    for (uint d = 64u; d >= 1u; d >>= 1u) {
        uint step = d << 1u;
        if (((i + 1u) % step) == 0u) {
            uint t = s_scan[i - d];
            s_scan[i - d] = s_scan[i];
            s_scan[i] += t;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    gOffsets[i] = s_scan[i];
    if (i == 127u) {
        gOffsets[128] = total;
    }
}
"#;

const SCATTER_COMPACT_CS_HLSL: &str = r#"
StructuredBuffer<uint> gInput : register(t0);
StructuredBuffer<uint> gOffsets : register(t1);
RWStructuredBuffer<uint> gCompacted : register(u0);

[numthreads(128, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint i = gid.x;
    if (i >= 128u) {
        return;
    }
    uint val = gInput[i];
    if (val != 0u) {
        uint dst = gOffsets[i];
        gCompacted[dst] = val;
    }
}
"#;

const COMPACT_VIS_PS_HLSL: &str = r#"
StructuredBuffer<uint> gOffsets : register(t0);
StructuredBuffer<uint> gCompacted : register(t1);

struct PsIn {
    float4 pos : SV_Position;
};

float4 main(PsIn inp) : SV_Target0 {
    uint x = uint(inp.pos.x);
    uint count = gOffsets[128];
    if (x < count) {
        uint v = gCompacted[x];
        float r = float(v & 255u) / 255.0;
        float g = float((v >> 8u) & 255u) / 255.0;
        return float4(r, g, 200.0 / 255.0, 1.0);
    }
    return float4(16.0 / 255.0, 20.0 / 255.0, 28.0 / 255.0, 1.0);
}
"#;

#[test]
fn entry916_prefix_sum_scan_scatter_compaction_gfx_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "prefix_sum_scan_scatter_compaction_gfx";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const N: usize = 128;
    const OFFSETS_LEN: usize = N + 1;
    const IN_BYTES: usize = N * 4;
    const OFFSETS_BYTES: usize = OFFSETS_LEN * 4;
    const COMPACTED_BYTES: usize = N * 4;

    const VIS_W: u32 = 128;
    const VIS_H: u32 = 8;
    const VIS_PITCH: u32 = aligned_pitch(VIS_W * 4);
    const VIS_BYTES: usize = (VIS_PITCH * VIS_H) as usize;

    // Build deterministic 128-element input and CPU reference scan + compaction.
    let mut input_u32 = vec![0u32; N];
    let mut cpu_offsets = vec![0u32; OFFSETS_LEN];
    let mut cpu_compacted = vec![0u32; N];
    let mut running = 0u32;
    for i in 0..N {
        let active = (i * 7 + 3) % 5 < 2;
        if active {
            // Encode both low byte and second byte distinctly for graphics verification.
            let val =
                ((i as u32 & 0x3F) << 8) | ((i as u32).wrapping_mul(3).wrapping_add(17) & 0xFF);
            input_u32[i] = val.max(1);
            cpu_offsets[i] = running;
            cpu_compacted[running as usize] = input_u32[i];
            running += 1;
        } else {
            input_u32[i] = 0;
            cpu_offsets[i] = running;
        }
    }
    cpu_offsets[N] = running;
    let expected_count = running;

    let mut input_bytes = Vec::with_capacity(IN_BYTES);
    for &v in &input_u32 {
        input_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let zero_compacted = vec![0u8; COMPACTED_BYTES];

    const BUF_UPLOAD_IN: u64 = 916_3001;
    const BUF_UPLOAD_ZERO: u64 = 916_3002;
    const BUF_INPUT: u64 = 916_3003;
    const BUF_OFFSETS: u64 = 916_3004;
    const BUF_COMPACTED: u64 = 916_3005;
    const TEX_VIS: u64 = 916_3006;
    const BUF_RB_OFFSETS: u64 = 916_3007;
    const BUF_RB_COMPACTED: u64 = 916_3008;
    const BUF_RB_VIS: u64 = 916_3009;

    const PSO_SCAN: u64 = 916_3101;
    const PSO_SCATTER: u64 = 916_3102;
    const PSO_VIS: u64 = 916_3103;

    let (scan_spv, scan_b) = compile_hlsl_stage(
        "entry916_t3_scan.hlsl",
        SCAN_PREFIX_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (scatter_spv, scatter_b) = compile_hlsl_stage(
        "entry916_t3_scatter.hlsl",
        SCATTER_COMPACT_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry916_t3_vs.hlsl",
        FULLSCREEN_TRI_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry916_t3_ps.hlsl",
        COMPACT_VIS_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_scan_in = find_binding(&scan_b, &[2], 0);
    let b_scan_out = find_binding(&scan_b, &[4], 0);
    let b_scat_in = find_binding(&scatter_b, &[2], 0);
    let b_scat_off = find_binding(&scatter_b, &[2], 1);
    let b_scat_out = find_binding(&scatter_b, &[4], 0);
    let b_vis_off = find_binding(&ps_b, &[2], 0);
    let b_vis_cmp = find_binding(&ps_b, &[2], 1);

    let resources = [
        make_buffer_spec(BUF_UPLOAD_IN, IN_BYTES as u64, true, false),
        make_buffer_spec(BUF_UPLOAD_ZERO, COMPACTED_BYTES as u64, true, false),
        make_buffer_spec(BUF_INPUT, IN_BYTES as u64, false, false),
        make_buffer_spec(BUF_OFFSETS, OFFSETS_BYTES as u64, false, false),
        make_buffer_spec(BUF_COMPACTED, COMPACTED_BYTES as u64, false, false),
        make_tex2d_spec(
            TEX_VIS,
            VIS_W,
            VIS_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(BUF_RB_OFFSETS, OFFSETS_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_COMPACTED, COMPACTED_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_VIS, VIS_BYTES as u64, false, true),
    ];

    let compute_psos = [
        D3d12ExecComputePsoSpec {
            id: PSO_SCAN,
            cs_spirv: scan_spv,
            bindings: scan_b,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_SCATTER,
            cs_spirv: scatter_spv,
            bindings: scatter_b,
        },
    ];
    let gfx_psos = [base_gfx_pso(
        PSO_VIS,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    )];

    let cmds = vec![
        // Upload input items and zero-initialize BUF_COMPACTED.
        barrier_cmd(
            BUF_INPUT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_INPUT,
            dst_offset: 0,
            src_id: BUF_UPLOAD_IN,
            src_offset: 0,
            num_bytes: IN_BYTES as u64,
        },
        barrier_cmd(
            BUF_INPUT,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            BUF_COMPACTED,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_COMPACTED,
            dst_offset: 0,
            src_id: BUF_UPLOAD_ZERO,
            src_offset: 0,
            num_bytes: COMPACTED_BYTES as u64,
        },
        barrier_cmd(
            BUF_COMPACTED,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            BUF_OFFSETS,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Pass 1: Parallel exclusive prefix-sum scan in groupshared memory.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_SCAN,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_scan_in.spirv_binding,
                    kind: b_scan_in.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_INPUT,
                        offset: 0,
                        size: IN_BYTES as u64,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_scan_out.spirv_binding,
                    kind: b_scan_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_OFFSETS,
                        offset: 0,
                        size: OFFSETS_BYTES as u64,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            BUF_OFFSETS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        // Pass 2: Scatter compaction into BUF_COMPACTED.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_SCATTER,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_scat_in.spirv_binding,
                    kind: b_scat_in.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_INPUT,
                        offset: 0,
                        size: IN_BYTES as u64,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_scat_off.spirv_binding,
                    kind: b_scat_off.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_OFFSETS,
                        offset: 0,
                        size: OFFSETS_BYTES as u64,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_scat_out.spirv_binding,
                    kind: b_scat_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_COMPACTED,
                        offset: 0,
                        size: COMPACTED_BYTES as u64,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            BUF_OFFSETS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            BUF_COMPACTED,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_VIS,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        // Pass 3: Graphics visualization pass reading scanned count + compacted values.
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_VIS,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_VIS, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, VIS_W as f32, VIS_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, VIS_W as i32, VIS_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_VIS,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_vis_off.spirv_binding,
                    kind: b_vis_off.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_OFFSETS,
                        offset: 0,
                        size: OFFSETS_BYTES as u64,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_vis_cmp.spirv_binding,
                    kind: b_vis_cmp.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_COMPACTED,
                        offset: 0,
                        size: COMPACTED_BYTES as u64,
                    },
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Readback offsets, compacted buffer, and graphics visualization image.
        barrier_cmd(
            BUF_OFFSETS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_RB_OFFSETS,
            dst_offset: 0,
            src_id: BUF_OFFSETS,
            src_offset: 0,
            num_bytes: OFFSETS_BYTES as u64,
        },
        barrier_cmd(
            BUF_COMPACTED,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_RB_COMPACTED,
            dst_offset: 0,
            src_id: BUF_COMPACTED,
            src_offset: 0,
            num_bytes: COMPACTED_BYTES as u64,
        },
        barrier_cmd(
            TEX_VIS,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_VIS,
            dst_offset: 0,
            row_pitch: VIS_PITCH,
            width: VIS_W,
            height: VIS_H,
            src_tex_id: TEX_VIS,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[
                (BUF_UPLOAD_IN, input_bytes.as_slice()),
                (BUF_UPLOAD_ZERO, zero_compacted.as_slice()),
            ],
            &[
                (BUF_RB_OFFSETS, OFFSETS_BYTES),
                (BUF_RB_COMPACTED, COMPACTED_BYTES),
                (BUF_RB_VIS, VIS_BYTES),
            ],
            &gfx_psos,
            &compute_psos,
            &cmds,
            None,
        )
        .expect("prefix-sum scan + scatter + gfx batch failed");

    let rb_off = find_rb(&res.readback_buffers, BUF_RB_OFFSETS);
    for (i, &exp) in cpu_offsets.iter().enumerate() {
        let got = u32::from_le_bytes(rb_off[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!(
            got, exp,
            "[entry916 t3] adapter=`{}` offset[{i}] mismatch: got={got} expected={exp}",
            caps.device_name,
        );
    }

    let rb_cmp = find_rb(&res.readback_buffers, BUF_RB_COMPACTED);
    for (i, &exp) in cpu_compacted.iter().enumerate() {
        let got = u32::from_le_bytes(rb_cmp[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!(
            got, exp,
            "[entry916 t3] adapter=`{}` compacted[{i}] mismatch: got={got} expected={exp}",
            caps.device_name,
        );
    }

    let rb_vis = find_rb(&res.readback_buffers, BUF_RB_VIS);
    let mut vis_max_diff = 0u8;
    for y in 0..VIS_H {
        for x in 0..VIS_W {
            let got = read_rgba8(rb_vis, VIS_PITCH, x, y);
            let exp = if x < expected_count {
                let v = cpu_compacted[x as usize];
                [(v & 0xFF) as u8, ((v >> 8) & 0xFF) as u8, 200, 255]
            } else {
                [16, 20, 28, 255]
            };
            let d = max_rgba_diff(got, exp);
            vis_max_diff = vis_max_diff.max(d);
            assert!(
                d <= 1,
                "[entry916 t3] adapter=`{}` vis({x},{y}) got={got:?} expected={exp:?} diff={d}",
                caps.device_name,
            );
        }
    }

    eprintln!(
        "[entry916 PASS] {label} on `{}`: scanned={N}, compacted={expected_count}, vis_pixels={}/{}, vis_max_diff={vis_max_diff}",
        caps.device_name,
        VIS_W * VIS_H,
        VIS_W * VIS_H,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            BUF_UPLOAD_IN,
            BUF_UPLOAD_ZERO,
            BUF_INPUT,
            BUF_OFFSETS,
            BUF_COMPACTED,
            TEX_VIS,
            BUF_RB_OFFSETS,
            BUF_RB_COMPACTED,
            BUF_RB_VIS,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: Reverse-Z (D32_FLOAT Clear 0.0, GREATER) + COPY-Queue Readback
// ============================================================================

const REVZ_VS_HLSL: &str = r#"
struct VsIn {
    float4 pos   : POSITION0;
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

const REVZ_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos   : SV_Position;
    float4 color : COLOR0;
};

float4 main(PsIn inp) : SV_Target0 {
    return inp.color;
}
"#;

fn push_quad_vertices(
    out: &mut Vec<u8>,
    rect_px: [f32; 4],
    vp_size: [f32; 2],
    z: f32,
    color: [f32; 4],
) {
    let [x0_px, y0_px, x1_px, y1_px] = rect_px;
    let [w, h] = vp_size;
    let ndc_x0 = (x0_px / w) * 2.0 - 1.0;
    let ndc_x1 = (x1_px / w) * 2.0 - 1.0;
    // D3D12 NDC Y is +1 at top (y=0) and -1 at bottom (y=h).
    let ndc_y0 = 1.0 - (y0_px / h) * 2.0;
    let ndc_y1 = 1.0 - (y1_px / h) * 2.0;

    let verts: [[f32; 4]; 6] = [
        [ndc_x0, ndc_y0, z, 1.0],
        [ndc_x1, ndc_y0, z, 1.0],
        [ndc_x1, ndc_y1, z, 1.0],
        [ndc_x0, ndc_y0, z, 1.0],
        [ndc_x1, ndc_y1, z, 1.0],
        [ndc_x0, ndc_y1, z, 1.0],
    ];
    for pos in verts {
        for f in pos {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for c in color {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
}

#[test]
fn entry916_reverse_z_depth_greater_copy_queue_readback_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "reverse_z_depth_greater_copy_queue_readback";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const IMG_BYTES: usize = (PITCH * H) as usize;
    const VB_STRIDE: u32 = 32; // float4 pos + float4 color

    let bg_rgba: [u8; 4] = [10, 15, 25, 255];
    let far_rgba: [u8; 4] = [30, 100, 230, 255];
    let mid_rgba: [u8; 4] = [40, 210, 90, 255];
    let near_rgba: [u8; 4] = [235, 55, 45, 255];

    let to_f4 = |c: [u8; 4]| {
        [
            c[0] as f32 / 255.0,
            c[1] as f32 / 255.0,
            c[2] as f32 / 255.0,
            1.0,
        ]
    };

    // Scrambled draw order:
    //   1) Mid  (z = 0.25)  on [16..48) x [16..48)
    //   2) Near (z = 0.50)  on [24..40) x [24..40)  (must overwrite Mid: 0.50 > 0.25)
    //   3) Far  (z = 0.001) on [8..56)  x [8..56)   (must pass empty 0.0, fail against Mid & Near)
    let mut vb_bytes = Vec::with_capacity(18 * VB_STRIDE as usize);
    let vp = [W as f32, H as f32];
    push_quad_vertices(
        &mut vb_bytes,
        [16.0, 16.0, 48.0, 48.0],
        vp,
        0.25,
        to_f4(mid_rgba),
    );
    push_quad_vertices(
        &mut vb_bytes,
        [24.0, 24.0, 40.0, 40.0],
        vp,
        0.50,
        to_f4(near_rgba),
    );
    push_quad_vertices(
        &mut vb_bytes,
        [8.0, 8.0, 56.0, 56.0],
        vp,
        0.001,
        to_f4(far_rgba),
    );

    const BUF_VB: u64 = 916_4001;
    const TEX_COLOR: u64 = 916_4002;
    const TEX_DEPTH: u64 = 916_4003;
    const BUF_RB: u64 = 916_4004;
    const PSO_REVZ: u64 = 916_4101;
    const FENCE_HANDOFF: u64 = 916_4201;

    exec.create_fence(FENCE_HANDOFF, 0)
        .expect("create timeline fence");

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry916_t4_vs.hlsl",
        REVZ_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry916_t4_ps.hlsl",
        REVZ_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let mut pso = base_gfx_pso(
        PSO_REVZ,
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
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
    );
    pso.depth_enable = true;
    pso.depth_write = true;
    pso.depth_func = D3D12_COMPARISON_FUNC_GREATER;

    let resources = [
        make_buffer_spec(BUF_VB, vb_bytes.len() as u64, true, false),
        make_tex2d_spec(TEX_COLOR, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(TEX_DEPTH, W, H, 1, DXGI_FORMAT_D32_FLOAT, true, false),
        make_buffer_spec(BUF_RB, IMG_BYTES as u64, false, true),
    ];

    // Batch 1 (DIRECT queue): Reverse-Z rendering + signal timeline fence value 1.
    let direct_cmds = vec![
        barrier_cmd(
            TEX_COLOR,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        barrier_cmd(
            TEX_DEPTH,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_COLOR,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: to_f4(bg_rgba),
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: TEX_DEPTH,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 0.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_COLOR, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(TEX_DEPTH, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_VB, 0, VB_STRIDE)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_REVZ,
            bindings: Vec::new(),
            vertex_count: 18,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_COLOR,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COMMON,
        ),
    ];

    let direct_res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[(BUF_VB, vb_bytes.as_slice())],
            &[],
            &[pso],
            &[],
            &direct_cmds,
            &[],
            &[(FENCE_HANDOFF, 1)],
            false,
            None,
        )
        .expect("Direct queue Reverse-Z batch failed");
    assert_eq!(
        direct_res.submitted_queue_slot, 0,
        "expected Direct queue slot"
    );

    // Batch 2 (COPY queue): Wait on timeline fence 1, copy color image to readback buffer, signal 2.
    let copy_cmds = vec![D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: BUF_RB,
        dst_offset: 0,
        row_pitch: PITCH,
        width: W,
        height: H,
        src_tex_id: TEX_COLOR,
        src_mip: 0,
        src_array_slice: 0,
    }];

    let copy_res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Copy,
            &[],
            &[],
            &[(BUF_RB, IMG_BYTES)],
            &[],
            &[],
            &copy_cmds,
            &[(FENCE_HANDOFF, 1)],
            &[(FENCE_HANDOFF, 2)],
            true,
            None,
        )
        .expect("Copy queue readback batch failed");
    assert_eq!(copy_res.submitted_queue_slot, 2, "expected Copy queue slot");
    assert_eq!(
        exec.fence_completed_value(FENCE_HANDOFF)
            .expect("fence_completed_value"),
        2,
        "timeline fence should reach value 2 after Copy queue completion"
    );

    let rb = find_rb(&copy_res.readback_buffers, BUF_RB);
    let mut near_px = 0u32;
    let mut mid_px = 0u32;
    let mut far_px = 0u32;
    let mut bg_px = 0u32;
    let mut max_diff = 0u8;

    for y in 0..H {
        for x in 0..W {
            let in_near = (24..40).contains(&x) && (24..40).contains(&y);
            let in_mid = (16..48).contains(&x) && (16..48).contains(&y);
            let in_far = (8..56).contains(&x) && (8..56).contains(&y);
            let exp = if in_near {
                near_px += 1;
                near_rgba
            } else if in_mid {
                mid_px += 1;
                mid_rgba
            } else if in_far {
                far_px += 1;
                far_rgba
            } else {
                bg_px += 1;
                bg_rgba
            };
            let got = read_rgba8(rb, PITCH, x, y);
            let d = max_rgba_diff(got, exp);
            max_diff = max_diff.max(d);
            assert!(
                d <= 1,
                "[entry916 t4] adapter=`{}` ({x},{y}) got={got:?} expected={exp:?} diff={d}",
                caps.device_name,
            );
        }
    }

    assert_eq!(near_px, 256);
    assert_eq!(mid_px, 768);
    assert_eq!(far_px, 1280);
    assert_eq!(bg_px, 1792);

    eprintln!(
        "[entry916 PASS] {label} on `{}`: pixels={}/{}, near={near_px}, mid={mid_px}, far={far_px}, bg={bg_px}, copy_slot={}, fence=2, max_diff={max_diff}",
        caps.device_name,
        W * H,
        W * H,
        copy_res.submitted_queue_slot,
    );

    exec.destroy_fence(FENCE_HANDOFF);
    cleanup_and_check_leaks(&mut exec, &[BUF_VB, TEX_COLOR, TEX_DEPTH, BUF_RB], label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
