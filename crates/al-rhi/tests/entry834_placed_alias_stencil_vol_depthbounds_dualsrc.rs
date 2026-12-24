//! Entry #834: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//!
//! 1. **Placed-Resource Heap Aliasing & Transient Reuse
//!    (`entry834_placed_resource_heap_aliasing_and_transient_reuse_dual_adapter`):**
//!    - Allocates a single device-local `VkDeviceMemory` heap (`CreateHeap`) and places three
//!      transient resources at the exact same heap offset `0`:
//!      - `TEX_A`: `64x64` `R8G8B8A8_UNORM` render target
//!      - `TEX_B`: `64x64` `R32_FLOAT` compute UAV / pixel SRV texture
//!      - `BUF_C`: `64*64*4` byte `RWStructuredBuffer<uint>` device-local compute buffer
//!    - Executes a 4-phase transient render-graph reuse pipeline in a single batch:
//!      - Phase 1: Graphics render into `TEX_A` -> readback `RB_A1`.
//!      - Phase 2: Explicit `AliasingBarrier(TEX_A -> TEX_B)` -> Compute UAV fills `TEX_B` ->
//!        readback `RB_B` AND Graphics pass samples `TEX_B` into persistent `TEX_OUT` -> readback
//!        `RB_OUT`.
//!      - Phase 3: Explicit `AliasingBarrier(TEX_B -> BUF_C)` -> Compute UAV fills `BUF_C` with
//!        packed hashes -> readback `RB_C`.
//!      - Phase 4: Explicit `AliasingBarrier(BUF_C -> TEX_A)` -> Clear + Graphics render a new
//!        distinct pattern into `TEX_A` -> readback `RB_A2`.
//!    - Verifies all 5 readbacks against exact CPU reference oracles, confirms `RB_A1 != RB_A2`
//!      (zero stale memory corruption), and asserts strict zero-leak teardown (including heap).
//!
//! 2. **Two-Sided Stencil Shadow Volumes & Hardware Depth Bounds Slab
//!    (`entry834_two_sided_stencil_shadow_volumes_and_depth_bounds_slab_dual_adapter`):**
//!    - Renders a 3-terrace depth scene (`z = 0.20` near, `z = 0.50` mid, `z = 0.80` far) into a
//!      `64x64` `R8G8B8A8_UNORM` color target + `D32_FLOAT_S8X24_UINT` depth-stencil target.
//!    - Extrudes two overlapping Z-pass shadow volumes with `CullMode::None`, `DepthWriteMask::Zero`,
//!      color writes disabled (`write_mask = 0`), and two-sided stencil (`FrontFace` `INCR_WRAP`,
//!      `BackFace` `DECR_WRAP`). Volume 1 enters at `z = 0.35` and exits at `z = 0.65` (so near
//!      stays `0`, mid increments to `1`, far cancels back to `0`). Volume 2 enters at `z = 0.30`
//!      and exits at `z = 0.90` (producing `stencil = 1` on mid/far and `stencil = 2` in the
//!      overlap with Volume 1).
//!    - Shades `stencil == 0` (lit), `stencil == 1` (single shadow), and `stencil == 2` (double
//!      umbra overlap) in three stencil-tested passes.
//!    - Overlays a full-height vertical accent stripe (`x in [44, 60)`) gated by hardware depth
//!      bounds testing (`SetDepthBounds { min: 0.40, max: 0.60 }`), accepting only the mid terrace
//!      (`z = 0.50`) and rejecting near (`0.20`) and far (`0.80`) terraces when supported (with
//!      graceful fallback check if a software adapter lacks `depthBounds`).
//!    - Verifies all `4096/4096` pixels against the CPU oracle and strict zero-leak teardown.
//!
//! 3. **Dual-Source Subpixel Blending, Selective Color Write Masks & Multi-Scissor UI Quadrants
//!    (`entry834_dual_source_subpixel_blend_color_masks_and_multi_scissor_dual_adapter`):**
//!    - Clears a `64x64` `R8G8B8A8_UNORM` target to a non-trivial RGBA backdrop.
//!    - Pass 1 draws 4 vertical bands using dual-source subpixel blending (`SV_Target0` foreground
//!      color + `SV_Target1` per-channel RGB/A coverage weights with `SRC1_COLOR` /
//!      `INV_SRC1_COLOR` and `SRC1_ALPHA` / `INV_SRC1_ALPHA`).
//!    - Pass 2 draws 4 fullscreen quads with per-draw `SetScissors` quadrant rectangles and
//!      distinct selective RGBA `write_mask` configurations (`R|G`, `G|B`, `R|A`, `B`), proving
//!      zero bleed across scissor boundaries and exact preservation of unmasked channels.
//!    - Verifies all `4096/4096` RGBA pixels against the CPU oracle and strict zero-leak teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecHeapSpec, D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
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
const DXGI_FORMAT_D32_FLOAT_S8X24_UINT: u32 = 20;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_SRC1_COLOR: u32 = 16;
const D3D12_BLEND_INV_SRC1_COLOR: u32 = 17;
const D3D12_BLEND_SRC1_ALPHA: u32 = 18;
const D3D12_BLEND_INV_SRC1_ALPHA: u32 = 19;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_RED: u8 = 0x1;
const D3D12_COLOR_WRITE_ENABLE_GREEN: u8 = 0x2;
const D3D12_COLOR_WRITE_ENABLE_BLUE: u8 = 0x4;
const D3D12_COLOR_WRITE_ENABLE_ALPHA: u8 = 0x8;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_EQUAL: u32 = 3;
const D3D12_COMPARISON_FUNC_LESS_EQUAL: u32 = 4;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_STENCIL_OP_INCR_WRAP: u32 = 7;
const D3D12_STENCIL_OP_DECR_WRAP: u32 = 8;

const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;
const D3D12_CLEAR_FLAG_STENCIL: u8 = 2;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

const IMG_W: u32 = 64;
const IMG_H: u32 = 64;

struct AdapterCaps {
    device_name: String,
    vendor_id: u32,
    device_id: u32,
    depth_bounds: bool,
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
    let base = if cfg!(windows) && Path::new(r"D:\AnotherLayer-cache\tmp").exists() {
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry834")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry834_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry834 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        vendor_id: info.vendor_id,
        device_id: info.device_id,
        depth_bounds: vk_dev.supports_depth_bounds(),
        dual_src_blend: vk_dev.supports_dual_src_blend(),
    };
    eprintln!(
        "[entry834] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} depth_bounds={} dual_src_blend={}",
        caps.device_name, caps.vendor_id, caps.device_id, caps.depth_bounds, caps.dual_src_blend,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry834 skip] {label}: executor init failed ({e:?})");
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

const fn align_up(v: u64, align: u64) -> u64 {
    let a = if align == 0 { 1 } else { align };
    v.div_ceil(a) * a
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
    rtv_formats: [u32; 8],
    num_rts: u32,
    dsv_format: u32,
    depth_enable: bool,
    depth_write: bool,
    depth_func: u32,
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
        depth_enable,
        depth_write,
        depth_func,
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
        num_rts,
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

fn tex2d_srv_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    resource_id: u64,
    dxgi_format: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id,
            most_detailed_mip: 0,
            mip_levels: 1,
            dxgi_format,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size: 1,
        },
    }
}

fn tex2d_uav_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    resource_id: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageImage {
            resource_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        },
    }
}

fn storage_buf_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    resource_id: u64,
    offset: u64,
    size: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id,
            offset,
            size,
        },
    }
}

fn sampler_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    filter: u32,
    address_mode: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter,
            address_u: address_mode,
            address_v: address_mode,
            address_w: address_mode,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: D3D12_COMPARISON_FUNC_NEVER,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 16.0,
        },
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

fn read_f32_tex(bytes: &[u8], pitch: u32, x: u32, y: u32) -> f32 {
    let off = (y * pitch + x * 4) as usize;
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn quantize_unorm8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8
}

fn rgba_f32_to_u8(c: [f32; 4]) -> [u8; 4] {
    [
        quantize_unorm8(c[0]),
        quantize_unorm8(c[1]),
        quantize_unorm8(c[2]),
        quantize_unorm8(c[3]),
    ]
}

fn max_rgba_diff(a: [u8; 4], b: [u8; 4]) -> u8 {
    a[0].abs_diff(b[0])
        .max(a[1].abs_diff(b[1]))
        .max(a[2].abs_diff(b[2]))
        .max(a[3].abs_diff(b[3]))
}

fn cleanup_and_check_leaks(
    exec: &mut D3d12VkExecutor,
    resource_ids: &[u64],
    heap_ids: &[u64],
    label: &str,
) {
    for &id in resource_ids {
        exec.destroy_resource(id);
    }
    for &hid in heap_ids {
        exec.destroy_heap(hid);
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

    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry834 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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
// Test 1: Placed-Resource Heap Aliasing & Transient Reuse
// ============================================================================

const FULLSCREEN_VS: &str = r#"
struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VSOut VSMain(uint vid : SV_VertexID) {
    float2 p[6] = {
        float2(-1.0, -1.0), float2( 1.0, -1.0), float2( 1.0,  1.0),
        float2(-1.0, -1.0), float2( 1.0,  1.0), float2(-1.0,  1.0),
    };
    float2 u[6] = {
        float2(0.0, 1.0), float2(1.0, 1.0), float2(1.0, 0.0),
        float2(0.0, 1.0), float2(1.0, 0.0), float2(0.0, 0.0),
    };
    VSOut o;
    o.pos = float4(p[vid], 0.0, 1.0);
    o.uv = u[vid];
    return o;
}
"#;

const ALIAS_A1_PS: &str = r#"
struct PSIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 PSMain(PSIn input) : SV_Target {
    uint px = (uint)input.pos.x;
    uint py = (uint)input.pos.y;
    uint tile = ((px / 8u) + (py / 8u)) & 1u;
    float r = (tile == 0u) ? 0.85 : 0.15;
    float g = (float)px / 63.0;
    float b = (float)py / 63.0;
    return float4(r, g, b, 1.0);
}
"#;

const ALIAS_B_CS: &str = r#"
RWTexture2D<float> g_field : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= 64u || dtid.y >= 64u) {
        return;
    }
    float fx = ((float)dtid.x + 0.5) / 64.0;
    float fy = ((float)dtid.y + 0.5) / 64.0;
    float dx = fx - 0.5;
    float dy = fy - 0.5;
    float dist = sqrt(dx * dx + dy * dy);
    float val = 0.5 + 0.45 * cos(dist * 12.5663706) * (1.0 - 0.5 * dist);
    g_field[dtid.xy] = saturate(val);
}
"#;

const ALIAS_CONSUME_B_PS: &str = r#"
Texture2D<float> g_field : register(t0);
SamplerState g_samp : register(s0);

struct PSIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 PSMain(PSIn input) : SV_Target {
    float v = g_field.Sample(g_samp, input.uv);
    float r = saturate(v * 1.15);
    float g = saturate(1.0 - abs(v - 0.5) * 2.0);
    float b = saturate(1.0 - v * 0.85);
    return float4(r, g, b, 1.0);
}
"#;

const ALIAS_C_CS: &str = r#"
RWStructuredBuffer<uint> g_hashes : register(u0);

[numthreads(64, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    if (idx >= 4096u) {
        return;
    }
    uint h = (idx * 2654435761u) ^ 0xA5A55A5Au;
    h = ((h << 7u) | (h >> 25u)) ^ (idx * 0x9E3779B9u);
    g_hashes[idx] = h;
}
"#;

const ALIAS_A2_PS: &str = r#"
struct PSIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 PSMain(PSIn input) : SV_Target {
    uint px = (uint)input.pos.x;
    uint py = (uint)input.pos.y;
    uint stripe = (px / 4u) & 1u;
    float r = (float)(63u - py) / 63.0;
    float g = (stripe == 0u) ? 0.90 : 0.20;
    float b = (float)(63u - px) / 63.0;
    return float4(r, g, b, 1.0);
}
"#;

fn cpu_alias_a1_pixel(x: u32, y: u32) -> [u8; 4] {
    let tile = ((x / 8) + (y / 8)) & 1;
    let r = if tile == 0 { 0.85 } else { 0.15 };
    let g = x as f32 / 63.0;
    let b = y as f32 / 63.0;
    rgba_f32_to_u8([r, g, b, 1.0])
}

fn cpu_alias_b_texel(x: u32, y: u32) -> f32 {
    let fx = (x as f32 + 0.5) / 64.0;
    let fy = (y as f32 + 0.5) / 64.0;
    let dx = fx - 0.5;
    let dy = fy - 0.5;
    let dist = (dx * dx + dy * dy).sqrt();
    let val = 0.5 + 0.45 * (dist * 12.566_371_f32).cos() * (1.0 - 0.5 * dist);
    val.clamp(0.0, 1.0)
}

fn cpu_alias_out_pixel(v: f32) -> [u8; 4] {
    let r = (v * 1.15).clamp(0.0, 1.0);
    let g = (1.0 - (v - 0.5).abs() * 2.0).clamp(0.0, 1.0);
    let b = (1.0 - v * 0.85).clamp(0.0, 1.0);
    rgba_f32_to_u8([r, g, b, 1.0])
}

fn cpu_alias_c_hash(idx: u32) -> u32 {
    let h = idx.wrapping_mul(2_654_435_761) ^ 0xA5A5_5A5A;
    h.rotate_left(7) ^ idx.wrapping_mul(0x9E37_79B9)
}

fn cpu_alias_a2_pixel(x: u32, y: u32) -> [u8; 4] {
    let stripe = (x / 4) & 1;
    let r = (63 - y) as f32 / 63.0;
    let g = if stripe == 0 { 0.90 } else { 0.20 };
    let b = (63 - x) as f32 / 63.0;
    rgba_f32_to_u8([r, g, b, 1.0])
}

#[test]
fn entry834_placed_resource_heap_aliasing_and_transient_reuse_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("placed_aliasing") else {
        return;
    };

    let (fs_vs, fs_vs_b) = compile_hlsl_stage(
        "e834_fs_vs",
        FULLSCREEN_VS,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (a1_ps, a1_ps_b) = compile_hlsl_stage(
        "e834_alias_a1_ps",
        ALIAS_A1_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (b_cs, b_cs_b) = compile_hlsl_stage(
        "e834_alias_b_cs",
        ALIAS_B_CS,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (consume_ps, consume_ps_b) = compile_hlsl_stage(
        "e834_alias_consume_ps",
        ALIAS_CONSUME_B_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (c_cs, c_cs_b) = compile_hlsl_stage(
        "e834_alias_c_cs",
        ALIAS_C_CS,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (a2_ps, a2_ps_b) = compile_hlsl_stage(
        "e834_alias_a2_ps",
        ALIAS_A2_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let tex_a_kind = D3d12ExecResourceKind::Texture2D {
        width: IMG_W,
        height: IMG_H,
        mip_levels: 1,
        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
        is_depth: false,
        is_rtv: true,
    };
    let tex_b_kind = D3d12ExecResourceKind::Texture2D {
        width: IMG_W,
        height: IMG_H,
        mip_levels: 1,
        dxgi_format: DXGI_FORMAT_R32_FLOAT,
        is_depth: false,
        is_rtv: false,
    };
    let buf_c_bytes = u64::from(IMG_W * IMG_H * 4);
    let buf_c_kind = D3d12ExecResourceKind::Buffer {
        size_bytes: buf_c_bytes,
        is_upload: false,
        is_readback: false,
    };

    let (sz_a, al_a) = exec
        .query_resource_allocation_info(&tex_a_kind)
        .expect("query TEX_A allocation info");
    let (sz_b, al_b) = exec
        .query_resource_allocation_info(&tex_b_kind)
        .expect("query TEX_B allocation info");
    let (sz_c, al_c) = exec
        .query_resource_allocation_info(&buf_c_kind)
        .expect("query BUF_C allocation info");
    let heap_size = align_up(
        sz_a.max(sz_b).max(sz_c),
        al_a.max(al_b).max(al_c).max(65_536),
    );

    const HEAP_ID: u64 = 834_100;
    const TEX_A: u64 = 834_101;
    const TEX_B: u64 = 834_102;
    const BUF_C: u64 = 834_103;
    const TEX_OUT: u64 = 834_104;
    const RB_A1: u64 = 834_105;
    const RB_B: u64 = 834_106;
    const RB_OUT: u64 = 834_107;
    const RB_C: u64 = 834_108;
    const RB_A2: u64 = 834_109;

    const PSO_A1: u64 = 834_120;
    const PSO_B_CS: u64 = 834_121;
    const PSO_CONSUME: u64 = 834_122;
    const PSO_C_CS: u64 = 834_123;
    const PSO_A2: u64 = 834_124;

    exec.create_heap(D3d12ExecHeapSpec {
        id: HEAP_ID,
        size_bytes: heap_size,
        host_visible: false,
    })
    .expect("create device-local aliasing heap");

    let pitch_rgba = aligned_pitch(IMG_W * 4);
    let bytes_rgba = u64::from(pitch_rgba * IMG_H);
    let pitch_r32 = aligned_pitch(IMG_W * 4);
    let bytes_r32 = u64::from(pitch_r32 * IMG_H);

    let resources = vec![
        D3d12ExecResourceSpec {
            id: TEX_A,
            kind: tex_a_kind,
            placed_heap: Some((HEAP_ID, 0)),
        },
        D3d12ExecResourceSpec {
            id: TEX_B,
            kind: tex_b_kind,
            placed_heap: Some((HEAP_ID, 0)),
        },
        D3d12ExecResourceSpec {
            id: BUF_C,
            kind: buf_c_kind,
            placed_heap: Some((HEAP_ID, 0)),
        },
        make_tex2d_spec(
            TEX_OUT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RB_A1, bytes_rgba, false, true),
        make_buffer_spec(RB_B, bytes_r32, false, true),
        make_buffer_spec(RB_OUT, bytes_rgba, false, true),
        make_buffer_spec(RB_C, buf_c_bytes, false, true),
        make_buffer_spec(RB_A2, bytes_rgba, false, true),
    ];

    let mut rtv_rgba = [0u32; 8];
    rtv_rgba[0] = DXGI_FORMAT_R8G8B8A8_UNORM;

    let gfx_psos = vec![
        make_gfx_pso(
            PSO_A1,
            fs_vs.clone(),
            Some(a1_ps),
            merge_bindings(&[&fs_vs_b, &a1_ps_b]),
            Vec::new(),
            Vec::new(),
            rtv_rgba,
            1,
            0,
            false,
            false,
            D3D12_COMPARISON_FUNC_ALWAYS,
        ),
        make_gfx_pso(
            PSO_CONSUME,
            fs_vs.clone(),
            Some(consume_ps),
            merge_bindings(&[&fs_vs_b, &consume_ps_b]),
            Vec::new(),
            Vec::new(),
            rtv_rgba,
            1,
            0,
            false,
            false,
            D3D12_COMPARISON_FUNC_ALWAYS,
        ),
        make_gfx_pso(
            PSO_A2,
            fs_vs,
            Some(a2_ps),
            merge_bindings(&[&fs_vs_b, &a2_ps_b]),
            Vec::new(),
            Vec::new(),
            rtv_rgba,
            1,
            0,
            false,
            false,
            D3D12_COMPARISON_FUNC_ALWAYS,
        ),
    ];

    let cmp_psos = vec![
        D3d12ExecComputePsoSpec {
            id: PSO_B_CS,
            cs_spirv: b_cs,
            bindings: b_cs_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_C_CS,
            cs_spirv: c_cs,
            bindings: c_cs_b.clone(),
        },
    ];

    let b_uav = find_binding(&b_cs_b, &[10], 0);
    let consume_srv = find_binding(&consume_ps_b, &[1], 0);
    let consume_samp = find_binding(&consume_ps_b, &[3], 0);
    let c_uav = find_binding(&c_cs_b, &[4], 0);

    let cmds = vec![
        // Phase 1: Render checker gradient into placed TEX_A (heap offset 0) and read back.
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_A,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_A, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_A1,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_A,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_A1,
            dst_offset: 0,
            row_pitch: pitch_rgba,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: TEX_A,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Phase 2: Alias TEX_A -> TEX_B (same heap offset 0), fill via Compute UAV, read back,
        // and consume TEX_B in Graphics pass into persistent TEX_OUT.
        D3d12ExecCommand::AliasingBarrier {
            before_id: TEX_A,
            after_id: TEX_B,
        },
        barrier_cmd(
            TEX_B,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_B_CS,
            bindings: vec![tex2d_uav_slot(b_uav, SHADER_STAGE_COMPUTE_BIT, TEX_B)],
            x: IMG_W / 8,
            y: IMG_H / 8,
            z: 1,
        },
        barrier_cmd(
            TEX_B,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_B,
            dst_offset: 0,
            row_pitch: pitch_r32,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: TEX_B,
            src_mip: 0,
            src_array_slice: 0,
        },
        barrier_cmd(
            TEX_B,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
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
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_CONSUME,
            bindings: vec![
                tex2d_srv_slot(
                    consume_srv,
                    SHADER_STAGE_FRAGMENT_BIT,
                    TEX_B,
                    DXGI_FORMAT_R32_FLOAT,
                ),
                sampler_slot(
                    consume_samp,
                    SHADER_STAGE_FRAGMENT_BIT,
                    D3D12_FILTER_MIN_MAG_MIP_POINT,
                    D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                ),
            ],
            vertex_count: 6,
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
            dst_buf_id: RB_OUT,
            dst_offset: 0,
            row_pitch: pitch_rgba,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: TEX_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Phase 3: Alias TEX_B -> BUF_C (same heap offset 0), fill via Compute UAV, read back.
        D3d12ExecCommand::AliasingBarrier {
            before_id: TEX_B,
            after_id: BUF_C,
        },
        barrier_cmd(
            BUF_C,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_C_CS,
            bindings: vec![storage_buf_slot(
                c_uav,
                SHADER_STAGE_COMPUTE_BIT,
                BUF_C,
                0,
                buf_c_bytes,
            )],
            x: (IMG_W * IMG_H) / 64,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            BUF_C,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_C,
            dst_offset: 0,
            src_id: BUF_C,
            src_offset: 0,
            num_bytes: buf_c_bytes,
        },
        // Phase 4: Alias BUF_C -> TEX_A (same heap offset 0), clear + render new stripe pattern.
        D3d12ExecCommand::AliasingBarrier {
            before_id: BUF_C,
            after_id: TEX_A,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_A,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.1, 0.2, 0.3, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_A, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_A2,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_A,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_A2,
            dst_offset: 0,
            row_pitch: pitch_rgba,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: TEX_A,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[],
            &[
                (RB_A1, bytes_rgba as usize),
                (RB_B, bytes_r32 as usize),
                (RB_OUT, bytes_rgba as usize),
                (RB_C, buf_c_bytes as usize),
                (RB_A2, bytes_rgba as usize),
            ],
            &gfx_psos,
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("execute placed-resource aliasing batch");

    let raw_a1 = find_rb(&out.readback_buffers, RB_A1);
    let raw_b = find_rb(&out.readback_buffers, RB_B);
    let raw_out = find_rb(&out.readback_buffers, RB_OUT);
    let raw_c = find_rb(&out.readback_buffers, RB_C);
    let raw_a2 = find_rb(&out.readback_buffers, RB_A2);

    let mut max_a1_lsb = 0u8;
    let mut max_b_err = 0.0f32;
    let mut max_out_lsb = 0u8;
    let mut max_a2_lsb = 0u8;
    let mut a1_vs_a2_diffs = 0u32;

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let got_a1 = read_rgba8(raw_a1, pitch_rgba, x, y);
            let exp_a1 = cpu_alias_a1_pixel(x, y);
            let da1 = max_rgba_diff(got_a1, exp_a1);
            max_a1_lsb = max_a1_lsb.max(da1);
            assert!(
                da1 <= 1,
                "Phase 1 TEX_A mismatch at ({x},{y}): got={got_a1:?} exp={exp_a1:?}"
            );

            let got_b = read_f32_tex(raw_b, pitch_r32, x, y);
            let exp_b = cpu_alias_b_texel(x, y);
            let err_b = (got_b - exp_b).abs();
            max_b_err = max_b_err.max(err_b);
            assert!(
                err_b <= 1e-5,
                "Phase 2 TEX_B mismatch at ({x},{y}): got={got_b} exp={exp_b} err={err_b}"
            );

            let got_out = read_rgba8(raw_out, pitch_rgba, x, y);
            let exp_out = cpu_alias_out_pixel(exp_b);
            let dout = max_rgba_diff(got_out, exp_out);
            max_out_lsb = max_out_lsb.max(dout);
            assert!(
                dout <= 1,
                "Phase 2 TEX_OUT mismatch at ({x},{y}): got={got_out:?} exp={exp_out:?}"
            );

            let got_a2 = read_rgba8(raw_a2, pitch_rgba, x, y);
            let exp_a2 = cpu_alias_a2_pixel(x, y);
            let da2 = max_rgba_diff(got_a2, exp_a2);
            max_a2_lsb = max_a2_lsb.max(da2);
            assert!(
                da2 <= 1,
                "Phase 4 TEX_A mismatch at ({x},{y}): got={got_a2:?} exp={exp_a2:?}"
            );
            if got_a1 != got_a2 {
                a1_vs_a2_diffs += 1;
            }
        }
    }

    for idx in 0..(IMG_W * IMG_H) {
        let off = (idx * 4) as usize;
        let got_h =
            u32::from_le_bytes([raw_c[off], raw_c[off + 1], raw_c[off + 2], raw_c[off + 3]]);
        let exp_h = cpu_alias_c_hash(idx);
        assert_eq!(
            got_h, exp_h,
            "Phase 3 BUF_C hash mismatch at idx={idx}: got=0x{got_h:08x} exp=0x{exp_h:08x}"
        );
    }
    assert!(
        a1_vs_a2_diffs > 3900,
        "expected Phase 4 TEX_A to overwrite Phase 1 data, diffs={a1_vs_a2_diffs}"
    );

    eprintln!(
        "[entry834 pass] placed_aliasing on {}: heap_size={heap_size} phase1_A=4096/4096(lsb<={max_a1_lsb}) phase2_B=4096/4096(err={max_b_err:.2e}) phase2_out=4096/4096(lsb<={max_out_lsb}) phase3_C=4096/4096(exact) phase4_A2=4096/4096(lsb<={max_a2_lsb}) a1_vs_a2_diffs={a1_vs_a2_diffs}",
        caps.device_name,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            TEX_A, TEX_B, BUF_C, TEX_OUT, RB_A1, RB_B, RB_OUT, RB_C, RB_A2,
        ],
        &[HEAP_ID],
        "placed_aliasing",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Two-Sided Stencil Shadow Volumes & Hardware Depth Bounds Slab
// ============================================================================

const POS_COL_VS: &str = r#"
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

const POS_COL_PS: &str = r#"
struct PSIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 PSMain(PSIn input) : SV_Target {
    return input.col;
}
"#;

const TERRACE_NEAR_COL: [f32; 4] = [0.72, 0.36, 0.24, 1.0];
const TERRACE_MID_COL: [f32; 4] = [0.46, 0.50, 0.54, 1.0];
const TERRACE_FAR_COL: [f32; 4] = [0.24, 0.34, 0.52, 1.0];

const LIT_COL: [f32; 4] = [0.92, 0.84, 0.42, 1.0];
const SHADOW1_COL: [f32; 4] = [0.18, 0.22, 0.38, 1.0];
const SHADOW2_COL: [f32; 4] = [0.07, 0.08, 0.16, 1.0];
const DEPTH_BOUNDS_ACCENT_COL: [f32; 4] = [0.10, 0.90, 0.85, 1.0];

fn push_vertex_pos3_col4(out: &mut Vec<u8>, pos: [f32; 3], col: [f32; 4]) {
    for v in pos {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in col {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

/// Pushes a pixel-aligned rectangle `[x0, x1) x [y0, y1)` at depth `z`.
/// When `clockwise == true`, emits CW winding in screen space (front-facing with `front_ccw = false`).
/// When `clockwise == false`, emits CCW winding in screen space (back-facing with `front_ccw = false`).
#[allow(clippy::too_many_arguments)]
fn push_px_quad_z(
    out: &mut Vec<u8>,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    z: f32,
    col: [f32; 4],
    clockwise: bool,
) {
    let nx0 = (x0 as f32 / IMG_W as f32) * 2.0 - 1.0;
    let nx1 = (x1 as f32 / IMG_W as f32) * 2.0 - 1.0;
    let ny_top = 1.0 - (y0 as f32 / IMG_H as f32) * 2.0;
    let ny_bot = 1.0 - (y1 as f32 / IMG_H as f32) * 2.0;

    let tl = [nx0, ny_top, z];
    let tr = [nx1, ny_top, z];
    let br = [nx1, ny_bot, z];
    let bl = [nx0, ny_bot, z];

    if clockwise {
        // Screen-space CW: tl -> tr -> br, tl -> br -> bl.
        for v in [tl, tr, br, tl, br, bl] {
            push_vertex_pos3_col4(out, v, col);
        }
    } else {
        // Screen-space CCW: tl -> br -> tr, tl -> bl -> br.
        for v in [tl, br, tr, tl, bl, br] {
            push_vertex_pos3_col4(out, v, col);
        }
    }
}

fn cpu_shadow_volume_pixel(x: u32, y: u32, depth_bounds_supported: bool) -> ([u8; 4], u8, bool) {
    let scene_z = if y < 20 {
        0.20f32
    } else if y < 44 {
        0.50f32
    } else {
        0.80f32
    };

    let mut stencil = 0u8;
    // Shadow Volume 1: x in [8, 36), y in [8, 56), front z=0.35 (IncrWrap), back z=0.65 (DecrWrap).
    if (8..36).contains(&x) && (8..56).contains(&y) {
        if 0.35 < scene_z {
            stencil = stencil.wrapping_add(1);
        }
        if 0.65 < scene_z {
            stencil = stencil.wrapping_sub(1);
        }
    }
    // Shadow Volume 2: x in [28, 56), y in [24, 60), front z=0.30 (IncrWrap), back z=0.90 (DecrWrap).
    if (28..56).contains(&x) && (24..60).contains(&y) {
        if 0.30 < scene_z {
            stencil = stencil.wrapping_add(1);
        }
        if 0.90 < scene_z {
            stencil = stencil.wrapping_sub(1);
        }
    }

    let mut col = match stencil {
        0 => LIT_COL,
        1 => SHADOW1_COL,
        2 => SHADOW2_COL,
        _ => [1.0, 0.0, 1.0, 1.0],
    };

    // Depth bounds accent stripe: x in [44, 60), y in [4, 60), bounds [0.40, 0.60].
    let in_stripe = (44..60).contains(&x) && (4..60).contains(&y);
    let db_accepted = in_stripe && (!depth_bounds_supported || (0.40..=0.60).contains(&scene_z));
    if db_accepted {
        col = DEPTH_BOUNDS_ACCENT_COL;
    }

    (rgba_f32_to_u8(col), stencil, db_accepted)
}

#[test]
fn entry834_two_sided_stencil_shadow_volumes_and_depth_bounds_slab_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("stencil_vol_depthbounds") else {
        return;
    };

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e834_sv_vs",
        POS_COL_VS,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e834_sv_ps",
        POS_COL_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let merged_b = merge_bindings(&[&vs_b, &ps_b]);

    let vs_inputs = vec![("POSITION".to_owned(), 0, 0), ("COLOR".to_owned(), 0, 1)];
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

    // Vertex buffer layout (stride = 28 bytes):
    // - [0..18):   3 scene depth terraces (near z=0.20, mid z=0.50, far z=0.80)
    // - [18..42):  4 shadow volume quads (Vol1 front CW z=0.35, Vol1 back CCW z=0.65,
    //              Vol2 front CW z=0.30, Vol2 back CCW z=0.90)
    // - [42..48):  fullscreen quad for stencil == 0 (lit)
    // - [48..54):  fullscreen quad for stencil == 1 (single shadow)
    // - [54..60):  fullscreen quad for stencil == 2 (double shadow overlap)
    // - [60..66):  vertical accent stripe x in [44, 60), y in [4, 60) for depth bounds test
    let mut vb_data = Vec::with_capacity(66 * 28);
    push_px_quad_z(&mut vb_data, 0, 0, 64, 20, 0.20, TERRACE_NEAR_COL, true);
    push_px_quad_z(&mut vb_data, 0, 20, 64, 44, 0.50, TERRACE_MID_COL, true);
    push_px_quad_z(&mut vb_data, 0, 44, 64, 64, 0.80, TERRACE_FAR_COL, true);

    push_px_quad_z(&mut vb_data, 8, 8, 36, 56, 0.35, [0.0; 4], true);
    push_px_quad_z(&mut vb_data, 8, 8, 36, 56, 0.65, [0.0; 4], false);
    push_px_quad_z(&mut vb_data, 28, 24, 56, 60, 0.30, [0.0; 4], true);
    push_px_quad_z(&mut vb_data, 28, 24, 56, 60, 0.90, [0.0; 4], false);

    push_px_quad_z(&mut vb_data, 0, 0, 64, 64, 0.0, LIT_COL, true);
    push_px_quad_z(&mut vb_data, 0, 0, 64, 64, 0.0, SHADOW1_COL, true);
    push_px_quad_z(&mut vb_data, 0, 0, 64, 64, 0.0, SHADOW2_COL, true);

    push_px_quad_z(
        &mut vb_data,
        44,
        4,
        60,
        60,
        0.0,
        DEPTH_BOUNDS_ACCENT_COL,
        true,
    );

    const VB_ID: u64 = 834_201;
    const RT_ID: u64 = 834_202;
    const DS_ID: u64 = 834_203;
    const RB_ID: u64 = 834_204;

    const PSO_SCENE: u64 = 834_210;
    const PSO_SHADOW_VOL: u64 = 834_211;
    const PSO_STENCIL_EQ: u64 = 834_212;
    const PSO_DEPTH_BOUNDS: u64 = 834_213;

    let pitch = aligned_pitch(IMG_W * 4);
    let rb_bytes = u64::from(pitch * IMG_H);

    let resources = vec![
        make_buffer_spec(VB_ID, vb_data.len() as u64, true, false),
        make_tex2d_spec(
            RT_ID,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            DS_ID,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
            true,
            false,
        ),
        make_buffer_spec(RB_ID, rb_bytes, false, true),
    ];

    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;

    // PSO 1: Scene geometry (writes depth + base albedo).
    let pso_scene = make_gfx_pso(
        PSO_SCENE,
        vs_spv.clone(),
        Some(ps_spv.clone()),
        merged_b.clone(),
        vs_inputs.clone(),
        input_elements.clone(),
        rtv_formats,
        1,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
        true,
        true,
        D3D12_COMPARISON_FUNC_LESS_EQUAL,
    );

    // PSO 2: Two-sided stencil shadow volume Z-pass (CullMode::None, DepthWriteMask::Zero,
    // FrontFace INCR_WRAP, BackFace DECR_WRAP, color writes masked off).
    let mut pso_shadow_vol = make_gfx_pso(
        PSO_SHADOW_VOL,
        vs_spv.clone(),
        Some(ps_spv.clone()),
        merged_b.clone(),
        vs_inputs.clone(),
        input_elements.clone(),
        rtv_formats,
        1,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
        true,
        false,
        D3D12_COMPARISON_FUNC_LESS,
    );
    pso_shadow_vol.cull_mode = D3D12_CULL_MODE_NONE;
    pso_shadow_vol.front_ccw = false;
    pso_shadow_vol.write_mask[0] = 0;
    pso_shadow_vol.stencil_enable = true;
    pso_shadow_vol.stencil_read_mask = 0xFF;
    pso_shadow_vol.stencil_write_mask = 0xFF;
    pso_shadow_vol.front_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_INCR_WRAP,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    };
    pso_shadow_vol.back_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_DECR_WRAP,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    };

    // PSO 3: Stencil-tested shading pass (stencil == ref, depth test off).
    let mut pso_stencil_eq = make_gfx_pso(
        PSO_STENCIL_EQ,
        vs_spv.clone(),
        Some(ps_spv.clone()),
        merged_b.clone(),
        vs_inputs.clone(),
        input_elements.clone(),
        rtv_formats,
        1,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
        false,
        false,
        D3D12_COMPARISON_FUNC_ALWAYS,
    );
    pso_stencil_eq.stencil_enable = true;
    pso_stencil_eq.stencil_read_mask = 0xFF;
    pso_stencil_eq.stencil_write_mask = 0x00;
    let stencil_eq_op = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_EQUAL,
    };
    pso_stencil_eq.front_stencil = stencil_eq_op;
    pso_stencil_eq.back_stencil = stencil_eq_op;

    // PSO 4: Hardware depth bounds slab overlay (depth_bounds_test_enable = true).
    let pso_depth_bounds = make_gfx_pso(
        PSO_DEPTH_BOUNDS,
        vs_spv,
        Some(ps_spv),
        merged_b,
        vs_inputs,
        input_elements,
        rtv_formats,
        1,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
        false,
        false,
        D3D12_COMPARISON_FUNC_ALWAYS,
    )
    .with_depth_bounds_test(true);

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.06, 0.08, 0.12, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: DS_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(DS_ID, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_ID, 0, 28)],
        },
        // Pass 1: Scene depth terraces.
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SCENE,
            bindings: Vec::new(),
            vertex_count: 18,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 2: Two-sided stencil shadow volumes (4 quads = 24 vertices).
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SHADOW_VOL,
            bindings: Vec::new(),
            vertex_count: 24,
            instance_count: 1,
            first_vertex: 18,
            first_instance: 0,
        },
        // Pass 3a: Lit pixels (stencil == 0).
        D3d12ExecCommand::SetStencilRef(0),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_STENCIL_EQ,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 42,
            first_instance: 0,
        },
        // Pass 3b: Single-shadow pixels (stencil == 1).
        D3d12ExecCommand::SetStencilRef(1),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_STENCIL_EQ,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 48,
            first_instance: 0,
        },
        // Pass 3c: Double-shadow overlap pixels (stencil == 2).
        D3d12ExecCommand::SetStencilRef(2),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_STENCIL_EQ,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 54,
            first_instance: 0,
        },
        // Pass 4: Mid-depth hardware depth-bounds accent stripe ([0.40, 0.60]).
        D3d12ExecCommand::SetDepthBounds {
            min: 0.40,
            max: 0.60,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DEPTH_BOUNDS,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 60,
            first_instance: 0,
        },
        barrier_cmd(
            RT_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_ID,
            dst_offset: 0,
            row_pitch: pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[(VB_ID, &vb_data)],
            &[(RB_ID, rb_bytes as usize)],
            &[pso_scene, pso_shadow_vol, pso_stencil_eq, pso_depth_bounds],
            &[],
            &cmds,
            None,
        )
        .expect("execute two-sided stencil + depth bounds batch");

    let raw = find_rb(&out.readback_buffers, RB_ID);
    let mut max_lsb = 0u8;
    let mut lit_count = 0u32;
    let mut shadow1_count = 0u32;
    let mut shadow2_count = 0u32;
    let mut db_accepted_count = 0u32;
    let mut db_rejected_count = 0u32;

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let got = read_rgba8(raw, pitch, x, y);
            let (exp, stencil, db_accepted) = cpu_shadow_volume_pixel(x, y, caps.depth_bounds);
            let diff = max_rgba_diff(got, exp);
            max_lsb = max_lsb.max(diff);
            assert!(
                diff <= 1,
                "stencil/depthbounds mismatch at ({x},{y}) stencil={stencil} db_accepted={db_accepted}: got={got:?} exp={exp:?}"
            );
            match stencil {
                0 => lit_count += 1,
                1 => shadow1_count += 1,
                2 => shadow2_count += 1,
                _ => {}
            }
            if (44..60).contains(&x) && (4..60).contains(&y) {
                if db_accepted {
                    db_accepted_count += 1;
                } else {
                    db_rejected_count += 1;
                }
            }
        }
    }

    assert!(lit_count > 2000, "expected lit region, got {lit_count}");
    assert!(
        shadow1_count > 1000,
        "expected single-shadow region, got {shadow1_count}"
    );
    assert_eq!(
        shadow2_count,
        8 * 20,
        "expected exact 8x20=160 double-shadow overlap pixels"
    );
    if caps.depth_bounds {
        assert_eq!(
            db_accepted_count,
            16 * 24,
            "expected exact 16x24=384 depth-bounds accepted mid-terrace pixels"
        );
        assert_eq!(
            db_rejected_count,
            16 * 32,
            "expected exact 16x32=512 depth-bounds rejected near+far pixels"
        );
    }

    eprintln!(
        "[entry834 pass] stencil_vol_depthbounds on {}: depth_bounds={} lit={lit_count} shadow1={shadow1_count} shadow2={shadow2_count} db_accepted={db_accepted_count} db_rejected={db_rejected_count} pixels=4096/4096(lsb<={max_lsb})",
        caps.device_name, caps.depth_bounds,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[VB_ID, RT_ID, DS_ID, RB_ID],
        &[],
        "stencil_vol_depthbounds",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Dual-Source Subpixel Blending, Color Write Masks & Multi-Scissor
// ============================================================================

const DUALSRC_SUBPIXEL_PS: &str = r#"
struct PSIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
struct PSOut {
    float4 col0 : SV_Target0;
    float4 col1 : SV_Target1;
};
PSOut PSMain(PSIn input) {
    uint px = (uint)input.pos.x;
    uint band = px / 16u;
    PSOut o;
    if (band == 0u) {
        o.col0 = float4(0.90, 0.30, 0.10, 0.80);
        o.col1 = float4(0.80, 0.40, 0.10, 0.75);
    } else if (band == 1u) {
        o.col0 = float4(0.20, 0.90, 0.40, 0.60);
        o.col1 = float4(0.15, 0.85, 0.50, 0.50);
    } else if (band == 2u) {
        o.col0 = float4(0.30, 0.25, 0.95, 0.90);
        o.col1 = float4(0.60, 0.20, 0.90, 0.25);
    } else {
        o.col0 = float4(0.95, 0.80, 0.20, 0.40);
        o.col1 = float4(0.90, 0.60, 0.30, 1.00);
    }
    return o;
}
"#;

const QUAD_MASK_PS_0: &str = r#"
float4 PSMain(float4 pos : SV_Position) : SV_Target {
    return float4(0.95, 0.15, 0.85, 0.90);
}
"#;

const QUAD_MASK_PS_1: &str = r#"
float4 PSMain(float4 pos : SV_Position) : SV_Target {
    return float4(0.10, 0.92, 0.25, 0.80);
}
"#;

const QUAD_MASK_PS_2: &str = r#"
float4 PSMain(float4 pos : SV_Position) : SV_Target {
    return float4(0.88, 0.77, 0.66, 0.20);
}
"#;

const QUAD_MASK_PS_3: &str = r#"
float4 PSMain(float4 pos : SV_Position) : SV_Target {
    return float4(0.50, 0.50, 0.96, 0.10);
}
"#;

const DUALSRC_BG: [f32; 4] = [0.20, 0.40, 0.60, 0.50];

const SCISSOR_QUADS: [([i32; 4], u8, [f32; 4]); 4] = [
    (
        [4, 4, 28, 28],
        D3D12_COLOR_WRITE_ENABLE_RED | D3D12_COLOR_WRITE_ENABLE_GREEN,
        [0.95, 0.15, 0.85, 0.90],
    ),
    (
        [36, 4, 60, 28],
        D3D12_COLOR_WRITE_ENABLE_GREEN | D3D12_COLOR_WRITE_ENABLE_BLUE,
        [0.10, 0.92, 0.25, 0.80],
    ),
    (
        [4, 36, 28, 60],
        D3D12_COLOR_WRITE_ENABLE_RED | D3D12_COLOR_WRITE_ENABLE_ALPHA,
        [0.88, 0.77, 0.66, 0.20],
    ),
    (
        [36, 36, 60, 60],
        D3D12_COLOR_WRITE_ENABLE_BLUE,
        [0.50, 0.50, 0.96, 0.10],
    ),
];

fn cpu_dualsrc_scissor_pixel(x: u32, y: u32, dual_src_supported: bool) -> [u8; 4] {
    let (src0, src1) = match x / 16 {
        0 => ([0.90, 0.30, 0.10, 0.80], [0.80, 0.40, 0.10, 0.75]),
        1 => ([0.20, 0.90, 0.40, 0.60], [0.15, 0.85, 0.50, 0.50]),
        2 => ([0.30, 0.25, 0.95, 0.90], [0.60, 0.20, 0.90, 0.25]),
        _ => ([0.95, 0.80, 0.20, 0.40], [0.90, 0.60, 0.30, 1.00]),
    };

    let factor = if dual_src_supported { src1 } else { src0 };
    let mut rgba = [0u8; 4];
    for c in 0..4 {
        let blended = src0[c] * factor[c] + DUALSRC_BG[c] * (1.0 - factor[c]);
        rgba[c] = quantize_unorm8(blended);
    }

    let ix = x as i32;
    let iy = y as i32;
    for &(rect, mask, overlay) in &SCISSOR_QUADS {
        if ix >= rect[0] && ix < rect[2] && iy >= rect[1] && iy < rect[3] {
            let ov = rgba_f32_to_u8(overlay);
            if (mask & D3D12_COLOR_WRITE_ENABLE_RED) != 0 {
                rgba[0] = ov[0];
            }
            if (mask & D3D12_COLOR_WRITE_ENABLE_GREEN) != 0 {
                rgba[1] = ov[1];
            }
            if (mask & D3D12_COLOR_WRITE_ENABLE_BLUE) != 0 {
                rgba[2] = ov[2];
            }
            if (mask & D3D12_COLOR_WRITE_ENABLE_ALPHA) != 0 {
                rgba[3] = ov[3];
            }
        }
    }

    rgba
}

#[test]
fn entry834_dual_source_subpixel_blend_color_masks_and_multi_scissor_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("dualsrc_masks_scissor") else {
        return;
    };

    let (fs_vs, fs_vs_b) = compile_hlsl_stage(
        "e834_ds_fs_vs",
        FULLSCREEN_VS,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ds_ps, ds_ps_b) = compile_hlsl_stage(
        "e834_ds_subpixel_ps",
        DUALSRC_SUBPIXEL_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (q0_ps, q0_ps_b) = compile_hlsl_stage(
        "e834_q0_ps",
        QUAD_MASK_PS_0,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (q1_ps, q1_ps_b) = compile_hlsl_stage(
        "e834_q1_ps",
        QUAD_MASK_PS_1,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (q2_ps, q2_ps_b) = compile_hlsl_stage(
        "e834_q2_ps",
        QUAD_MASK_PS_2,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (q3_ps, q3_ps_b) = compile_hlsl_stage(
        "e834_q3_ps",
        QUAD_MASK_PS_3,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const RT_ID: u64 = 834_301;
    const RB_ID: u64 = 834_302;

    const PSO_DUALSRC: u64 = 834_310;
    const PSO_Q0: u64 = 834_311;
    const PSO_Q1: u64 = 834_312;
    const PSO_Q2: u64 = 834_313;
    const PSO_Q3: u64 = 834_314;

    let pitch = aligned_pitch(IMG_W * 4);
    let rb_bytes = u64::from(pitch * IMG_H);

    let resources = vec![
        make_tex2d_spec(
            RT_ID,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RB_ID, rb_bytes, false, true),
    ];

    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;

    let mut pso_ds = make_gfx_pso(
        PSO_DUALSRC,
        fs_vs.clone(),
        Some(ds_ps),
        merge_bindings(&[&fs_vs_b, &ds_ps_b]),
        Vec::new(),
        Vec::new(),
        rtv_formats,
        1,
        0,
        false,
        false,
        D3D12_COMPARISON_FUNC_ALWAYS,
    );
    pso_ds.blend_enable[0] = true;
    pso_ds.src_blend[0] = D3D12_BLEND_SRC1_COLOR;
    pso_ds.dst_blend[0] = D3D12_BLEND_INV_SRC1_COLOR;
    pso_ds.blend_op[0] = D3D12_BLEND_OP_ADD;
    pso_ds.src_blend_alpha[0] = D3D12_BLEND_SRC1_ALPHA;
    pso_ds.dst_blend_alpha[0] = D3D12_BLEND_INV_SRC1_ALPHA;
    pso_ds.blend_op_alpha[0] = D3D12_BLEND_OP_ADD;

    let make_masked_pso = |id: u64,
                           ps: Vec<u32>,
                           ps_b: Vec<D3d12ExecShaderBindingSpec>,
                           mask: u8|
     -> D3d12ExecGraphicsPsoSpec {
        let mut pso = make_gfx_pso(
            id,
            fs_vs.clone(),
            Some(ps),
            merge_bindings(&[&fs_vs_b, &ps_b]),
            Vec::new(),
            Vec::new(),
            rtv_formats,
            1,
            0,
            false,
            false,
            D3D12_COMPARISON_FUNC_ALWAYS,
        );
        pso.write_mask[0] = mask;
        pso
    };

    let pso_q0 = make_masked_pso(PSO_Q0, q0_ps, q0_ps_b, SCISSOR_QUADS[0].1);
    let pso_q1 = make_masked_pso(PSO_Q1, q1_ps, q1_ps_b, SCISSOR_QUADS[1].1);
    let pso_q2 = make_masked_pso(PSO_Q2, q2_ps, q2_ps_b, SCISSOR_QUADS[2].1);
    let pso_q3 = make_masked_pso(PSO_Q3, q3_ps, q3_ps_b, SCISSOR_QUADS[3].1);

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: DUALSRC_BG,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        // Pass 1: Dual-source RGB subpixel blending across full 64x64 canvas.
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DUALSRC,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 2: Four fullscreen draws clipped by distinct scissor rects with selective RGBA masks.
        D3d12ExecCommand::SetScissors(vec![SCISSOR_QUADS[0].0]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_Q0,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::SetScissors(vec![SCISSOR_QUADS[1].0]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_Q1,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::SetScissors(vec![SCISSOR_QUADS[2].0]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_Q2,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::SetScissors(vec![SCISSOR_QUADS[3].0]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_Q3,
            bindings: Vec::new(),
            vertex_count: 6,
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
            dst_buf_id: RB_ID,
            dst_offset: 0,
            row_pitch: pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[],
            &[(RB_ID, rb_bytes as usize)],
            &[pso_ds, pso_q0, pso_q1, pso_q2, pso_q3],
            &[],
            &cmds,
            None,
        )
        .expect("execute dual-source + write-mask + multi-scissor batch");

    let raw = find_rb(&out.readback_buffers, RB_ID);
    let mut max_lsb = 0u8;
    let mut unclipped_dualsrc_pixels = 0u32;
    let mut masked_quad_pixels = 0u32;

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let got = read_rgba8(raw, pitch, x, y);
            let exp = cpu_dualsrc_scissor_pixel(x, y, caps.dual_src_blend);
            let diff = max_rgba_diff(got, exp);
            max_lsb = max_lsb.max(diff);
            assert!(
                diff <= 1,
                "dualsrc/scissor/mask mismatch at ({x},{y}): got={got:?} exp={exp:?}"
            );
            let ix = x as i32;
            let iy = y as i32;
            let in_any_quad = SCISSOR_QUADS
                .iter()
                .any(|(r, _, _)| ix >= r[0] && ix < r[2] && iy >= r[1] && iy < r[3]);
            if in_any_quad {
                masked_quad_pixels += 1;
            } else {
                unclipped_dualsrc_pixels += 1;
            }
        }
    }

    assert_eq!(
        masked_quad_pixels,
        4 * 24 * 24,
        "expected 4x 24x24 quadrants"
    );
    assert_eq!(
        unclipped_dualsrc_pixels,
        4096 - 4 * 24 * 24,
        "expected unclipped dual-source margin pixels"
    );

    eprintln!(
        "[entry834 pass] dualsrc_masks_scissor on {}: dual_src_blend={} unclipped_dualsrc={unclipped_dualsrc_pixels} masked_quads={masked_quad_pixels} pixels=4096/4096(lsb<={max_lsb})",
        caps.device_name, caps.dual_src_blend,
    );

    cleanup_and_check_leaks(&mut exec, &[RT_ID, RB_ID], &[], "dualsrc_masks_scissor");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
