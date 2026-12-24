//! Entry #831: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//!
//! 1. **4x MSAA + Alpha-to-Coverage Gradient Grate + Hardware `ResolveSubresource` + Composite
//!    (`entry831_msaa4_alpha_to_coverage_and_resolve_subresource_dual_adapter`):**
//!    - Graphics Pass 1a (`vs_5_0` + `ps_5_0`, `sample_count = 4`, depth test/write enabled) renders
//!      two overlapping angled triangles at distinct depths (`z = 0.6` orange back triangle and
//!      `z = 0.3` cyan front triangle) into a `64x64` 4x MSAA `R8G8B8A8_UNORM` color target +
//!      4x MSAA `D32_FLOAT` depth buffer.
//!    - Graphics Pass 1b (`vs_5_0` + `ps_5_0`, `sample_count = 4`, `alpha_to_coverage_enable = true`)
//!      renders a 5-band alpha-to-coverage gradient grate (`alpha = 0.00, 0.25, 0.50, 0.75, 1.00`)
//!      with vertical bar gaps into the right half of the 4x MSAA target.
//!    - Executes hardware `ResolveSubresource` from the 4x MSAA target into a 1x `64x64`
//!      `R8G8B8A8_UNORM` target, followed by Graphics Pass 2 (`sample_count = 1`) compositing the
//!      resolved image with a color grade and 2-pixel border frame.
//!    - Verifies smooth intermediate MSAA edge coverage along angled edges, monotonic quantized
//!      alpha-to-coverage bands, depth occlusion, exact composite pass match (`4096/4096` pixels),
//!      CPU oracle parity, and strict zero-leak teardown.
//!
//! 2. **Multi-Queue Compute Wave Equation Simulation + Timeline Fence Sync + Water Shading
//!    (`entry831_multiqueue_compute_wave_sim_timeline_sync_and_water_shade_dual_adapter`):**
//!    - Uploads a Gaussian droplet impulse into `64x64` `R32_FLOAT` ping-pong heightfield textures
//!      on the Direct queue and signals a Vulkan timeline fence (`value = 1`).
//!    - Executes an 8-step damped 2D shallow-water wave equation simulation across two Compute
//!      queue batches (`D3d12ExecQueueKind::Compute`, 4 steps each) synchronized via timeline
//!      fence waits/signals (`1 -> 2 -> 3`).
//!    - Direct/Graphics queue waits on timeline fence value `3`, transitions the final heightfield
//!      to SRV, and renders normal-mapped specular Fresnel water shading into `64x64`
//!      `R8G8B8A8_UNORM` (`3 -> 4`).
//!    - Verifies wave ring propagation, peak height accuracy (`4096/4096` heightfield texels),
//!      all `4096/4096` water-shaded pixels against the CPU oracle, and strict zero-leak teardown.
//!
//! 3. **Bindless 64-Texture Descriptor Table + Single-Pass 8x8 Material Grid
//!    (`entry831_bindless_64_texture_table_and_8x8_material_grid_dual_adapter`):**
//!    - Creates 64 distinct procedural `8x8` `R8G8B8A8_UNORM` `Texture2D` SRVs (unique checker
//!      palettes and ID markers) bound in a single 64-entry descriptor table (`DescriptorArray`).
//!    - Draws an `8x8` tile grid (`64` instances, `8x8` pixels per tile) in a single graphics pass
//!      dynamically indexing `g_materials[NonUniformResourceIndex(mat_id)]` via a permuted
//!      per-tile material ID table.
//!    - Verifies every single one of the 64 tiles (`4096/4096` pixels, `64/64` unique tiles)
//!      matches its exact source texture against the CPU oracle and strict zero-leak teardown.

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
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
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
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_LESS_EQUAL: u32 = 4;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;
const D3D12_RESOURCE_STATE_RESOLVE_DEST: u32 = 0x0000_1000;
const D3D12_RESOURCE_STATE_RESOLVE_SOURCE: u32 = 0x0000_2000;

const IMG_W: u32 = 64;
const IMG_H: u32 = 64;

struct AdapterCaps {
    device_name: String,
    vendor_id: u32,
    device_id: u32,
    descriptor_indexing: bool,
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry831")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry831_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry831 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        vendor_id: info.vendor_id,
        device_id: info.device_id,
        descriptor_indexing: info.capabilities.descriptor_indexing,
    };
    eprintln!(
        "[entry831] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} descriptor_indexing={}",
        caps.device_name, caps.vendor_id, caps.device_id, caps.descriptor_indexing,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry831 skip] {label}: executor init failed ({e:?})");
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
fn make_tex2d_msaa_spec(
    id: u64,
    width: u32,
    height: u32,
    sample_count: u32,
    dxgi_format: u32,
    is_depth: bool,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2DMsaa {
            width,
            height,
            mip_levels: 1,
            sample_count,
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

    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry831 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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
// Test 1: 4x MSAA + Alpha-to-Coverage Gradient Grate + ResolveSubresource + Composite
// ============================================================================

const MSAA_BG: [f32; 4] = [0.08, 0.12, 0.16, 1.0];
const TRI_BACK_COLOR: [f32; 4] = [0.95, 0.45, 0.10, 1.0];
const TRI_FRONT_COLOR: [f32; 4] = [0.12, 0.82, 0.96, 1.0];
const GRATE_COLOR: [f32; 3] = [0.15, 0.90, 0.35];

// Angled triangles in NDC covering left half of 64x64 canvas.
const TRI_BACK_NDC: [[f32; 3]; 3] = [
    [-0.92, -0.78, 0.60],
    [-0.08, -0.52, 0.60],
    [-0.55, 0.84, 0.60],
];
const TRI_FRONT_NDC: [[f32; 3]; 3] = [
    [-0.82, 0.62, 0.30],
    [-0.12, 0.28, 0.30],
    [-0.62, -0.70, 0.30],
];

const MSAA_TRI_VS: &str = r#"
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

const MSAA_TRI_PS: &str = r#"
struct PSIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 PSMain(PSIn input) : SV_Target {
    return input.col;
}
"#;

const MSAA_GRATE_VS: &str = r#"
float4 VSMain(uint vid : SV_VertexID) : SV_Position {
    // Quad covering right half: x in [34, 62] (NDC +0.0625..+0.9375), y in [4, 60] (NDC +0.875..-0.875).
    float2 p[6] = {
        float2(0.0625, -0.875), float2(0.9375, -0.875), float2(0.9375,  0.875),
        float2(0.0625, -0.875), float2(0.9375,  0.875), float2(0.0625,  0.875),
    };
    return float4(p[vid], 0.40, 1.0);
}
"#;

const MSAA_GRATE_PS: &str = r#"
float4 PSMain(float4 pos : SV_Position) : SV_Target {
    uint px = (uint)pos.x;
    uint py = (uint)pos.y;
    uint col_in_grate = (px >= 34u) ? (px - 34u) : 0u;
    bool is_bar = (col_in_grate % 4u) < 3u;
    float a = 0.0;
    if (is_bar) {
        if (py >= 4u && py < 14u) {
            a = 0.00;
        } else if (py >= 16u && py < 24u) {
            a = 0.25;
        } else if (py >= 26u && py < 36u) {
            a = 0.50;
        } else if (py >= 38u && py < 48u) {
            a = 0.75;
        } else if (py >= 50u && py < 60u) {
            a = 1.00;
        }
    }
    return float4(0.15, 0.90, 0.35, a);
}
"#;

const COMPOSITE_VS: &str = r#"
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

const COMPOSITE_PS: &str = r#"
Texture2D<float4> g_resolved : register(t0);
SamplerState g_samp : register(s0);

struct PSIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 PSMain(PSIn input) : SV_Target {
    uint px = (uint)input.pos.x;
    uint py = (uint)input.pos.y;
    if (px < 2u || px >= 62u || py < 2u || py >= 62u) {
        return float4(0.10, 0.75, 0.90, 1.0);
    }
    float4 c = g_resolved.Sample(g_samp, input.uv);
    float3 graded = saturate(c.rgb * float3(0.90, 0.95, 1.00) + float3(0.04, 0.02, 0.03));
    return float4(graded, 1.0);
}
"#;

fn ndc_to_screen(ndc: [f32; 3]) -> [f32; 2] {
    [
        (ndc[0] * 0.5 + 0.5) * IMG_W as f32,
        (0.5 - ndc[1] * 0.5) * IMG_H as f32,
    ]
}

fn edge_fn(a: [f32; 2], b: [f32; 2], p: [f32; 2]) -> f32 {
    (p[0] - a[0]) * (b[1] - a[1]) - (p[1] - a[1]) * (b[0] - a[0])
}

fn point_in_tri(p: [f32; 2], v0: [f32; 2], v1: [f32; 2], v2: [f32; 2]) -> bool {
    let e0 = edge_fn(v0, v1, p);
    let e1 = edge_fn(v1, v2, p);
    let e2 = edge_fn(v2, v0, p);
    let has_neg = e0 < 0.0 || e1 < 0.0 || e2 < 0.0;
    let has_pos = e0 > 0.0 || e1 > 0.0 || e2 > 0.0;
    !(has_neg && has_pos)
}

fn dist_to_segment(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len2 = abx * abx + aby * aby;
    let t = if len2 > 0.0 {
        (((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = p[0] - (a[0] + t * abx);
    let dy = p[1] - (a[1] + t * aby);
    (dx * dx + dy * dy).sqrt()
}

fn min_dist_to_tri_edges(p: [f32; 2], v: [[f32; 2]; 3]) -> f32 {
    dist_to_segment(p, v[0], v[1])
        .min(dist_to_segment(p, v[1], v[2]))
        .min(dist_to_segment(p, v[2], v[0]))
}

fn cpu_composite_pixel(resolved_rgba: [u8; 4], x: u32, y: u32) -> [u8; 4] {
    if !(2..IMG_W - 2).contains(&x) || !(2..IMG_H - 2).contains(&y) {
        return [
            quantize_unorm8(0.10),
            quantize_unorm8(0.75),
            quantize_unorm8(0.90),
            255,
        ];
    }
    let r = f32::from(resolved_rgba[0]) / 255.0;
    let g = f32::from(resolved_rgba[1]) / 255.0;
    let b = f32::from(resolved_rgba[2]) / 255.0;
    [
        quantize_unorm8((r * 0.90 + 0.04).clamp(0.0, 1.0)),
        quantize_unorm8((g * 0.95 + 0.02).clamp(0.0, 1.0)),
        quantize_unorm8((b * 1.00 + 0.03).clamp(0.0, 1.0)),
        255,
    ]
}

fn color_dist_l1(a: [u8; 4], b: [u8; 4]) -> u32 {
    u32::from(a[0].abs_diff(b[0])) + u32::from(a[1].abs_diff(b[1])) + u32::from(a[2].abs_diff(b[2]))
}

#[test]
fn entry831_msaa4_alpha_to_coverage_and_resolve_subresource_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("msaa4_a2c_resolve") else {
        return;
    };

    let (tri_vs, tri_vs_b) = compile_hlsl_stage(
        "e831_msaa_tri_vs",
        MSAA_TRI_VS,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (tri_ps, tri_ps_b) = compile_hlsl_stage(
        "e831_msaa_tri_ps",
        MSAA_TRI_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (grate_vs, grate_vs_b) = compile_hlsl_stage(
        "e831_msaa_grate_vs",
        MSAA_GRATE_VS,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (grate_ps, grate_ps_b) = compile_hlsl_stage(
        "e831_msaa_grate_ps",
        MSAA_GRATE_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (comp_vs, comp_vs_b) = compile_hlsl_stage(
        "e831_comp_vs",
        COMPOSITE_VS,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (comp_ps, comp_ps_b) = compile_hlsl_stage(
        "e831_comp_ps",
        COMPOSITE_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let comp_srv = find_binding(&comp_ps_b, &[1], 0);
    let comp_samp = find_binding(&comp_ps_b, &[3], 0);

    let mut tri_pso = make_gfx_pso(
        831_101,
        tri_vs,
        Some(tri_ps),
        merge_bindings(&[&tri_vs_b, &tri_ps_b]),
        vec![("POSITION".into(), 0, 0), ("COLOR".into(), 0, 1)],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".into(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "COLOR".into(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 12,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        [DXGI_FORMAT_R8G8B8A8_UNORM; 8],
        1,
        DXGI_FORMAT_D32_FLOAT,
        true,
        true,
        D3D12_COMPARISON_FUNC_LESS_EQUAL,
    );
    tri_pso.sample_count = 4;

    let mut grate_pso = make_gfx_pso(
        831_102,
        grate_vs,
        Some(grate_ps),
        merge_bindings(&[&grate_vs_b, &grate_ps_b]),
        Vec::new(),
        Vec::new(),
        [DXGI_FORMAT_R8G8B8A8_UNORM; 8],
        1,
        DXGI_FORMAT_D32_FLOAT,
        true,
        true,
        D3D12_COMPARISON_FUNC_LESS_EQUAL,
    );
    grate_pso.sample_count = 4;
    grate_pso.alpha_to_coverage_enable = true;

    let comp_pso = make_gfx_pso(
        831_103,
        comp_vs,
        Some(comp_ps),
        merge_bindings(&[&comp_vs_b, &comp_ps_b]),
        Vec::new(),
        Vec::new(),
        [DXGI_FORMAT_R8G8B8A8_UNORM; 8],
        1,
        0,
        false,
        false,
        D3D12_COMPARISON_FUNC_ALWAYS,
    );

    // Build vertex buffer: 6 vertices (back orange triangle at z=0.6, front cyan triangle at z=0.3).
    // Draw front triangle FIRST, then back triangle SECOND so depth test actively occludes back behind front!
    let mut vb_floats = Vec::with_capacity(6 * 7);
    for p in TRI_FRONT_NDC {
        vb_floats.extend_from_slice(&p);
        vb_floats.extend_from_slice(&TRI_FRONT_COLOR);
    }
    for p in TRI_BACK_NDC {
        vb_floats.extend_from_slice(&p);
        vb_floats.extend_from_slice(&TRI_BACK_COLOR);
    }
    let vb_bytes = f32s_to_bytes(&vb_floats);

    let row_pitch = aligned_pitch(IMG_W * 4);
    let rb_bytes = (row_pitch * IMG_H) as usize;

    const VB_ID: u64 = 1001;
    const MSAA_COLOR_ID: u64 = 1002;
    const MSAA_DEPTH_ID: u64 = 1003;
    const RESOLVED_ID: u64 = 1004;
    const COMPOSITE_ID: u64 = 1005;
    const RB_RESOLVED_ID: u64 = 1006;
    const RB_COMPOSITE_ID: u64 = 1007;

    let resources = vec![
        make_buffer_spec(VB_ID, vb_bytes.len() as u64, true, false),
        make_tex2d_msaa_spec(
            MSAA_COLOR_ID,
            IMG_W,
            IMG_H,
            4,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_msaa_spec(
            MSAA_DEPTH_ID,
            IMG_W,
            IMG_H,
            4,
            DXGI_FORMAT_D32_FLOAT,
            true,
            false,
        ),
        make_tex2d_spec(
            RESOLVED_ID,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            COMPOSITE_ID,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RB_RESOLVED_ID, rb_bytes as u64, false, true),
        make_buffer_spec(RB_COMPOSITE_ID, rb_bytes as u64, false, true),
    ];
    let res_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: MSAA_COLOR_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: MSAA_BG,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: MSAA_DEPTH_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(MSAA_COLOR_ID, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(MSAA_DEPTH_ID, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_ID, 0, 28)],
        },
        // Pass 1a: Angled overlapping triangles with 4x MSAA + depth test.
        D3d12ExecCommand::DrawInstanced {
            pso_id: 831_101,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 1b: 4x MSAA Alpha-to-Coverage gradient grate.
        D3d12ExecCommand::DrawInstanced {
            pso_id: 831_102,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Hardware ResolveSubresource 4x -> 1x.
        barrier_cmd(
            MSAA_COLOR_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_RESOLVE_SOURCE,
        ),
        barrier_cmd(
            RESOLVED_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_RESOLVE_DEST,
        ),
        D3d12ExecCommand::ResolveSubresource {
            dst_id: RESOLVED_ID,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: MSAA_COLOR_ID,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [IMG_W, IMG_H],
        },
        // Copy resolved 1x target to readback.
        barrier_cmd(
            RESOLVED_ID,
            D3D12_RESOURCE_STATE_RESOLVE_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_RESOLVED_ID,
            dst_offset: 0,
            row_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RESOLVED_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Pass 2: Composite pass reading resolved 1x target via SRV.
        barrier_cmd(
            RESOLVED_ID,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: COMPOSITE_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(COMPOSITE_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 831_103,
            bindings: vec![
                tex2d_srv_slot(
                    comp_srv,
                    SHADER_STAGE_FRAGMENT_BIT,
                    RESOLVED_ID,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                ),
                sampler_slot(
                    comp_samp,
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
            COMPOSITE_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_COMPOSITE_ID,
            dst_offset: 0,
            row_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: COMPOSITE_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[(VB_ID, vb_bytes.as_slice())],
            &[(RB_RESOLVED_ID, rb_bytes), (RB_COMPOSITE_ID, rb_bytes)],
            &[tri_pso, grate_pso, comp_pso],
            &[],
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("msaa4 a2c resolve batch");

    let resolved_rb = find_rb(&batch.readback_buffers, RB_RESOLVED_ID);
    let composite_rb = find_rb(&batch.readback_buffers, RB_COMPOSITE_ID);

    let bg_u8 = [
        quantize_unorm8(MSAA_BG[0]),
        quantize_unorm8(MSAA_BG[1]),
        quantize_unorm8(MSAA_BG[2]),
        255,
    ];
    let back_u8 = [
        quantize_unorm8(TRI_BACK_COLOR[0]),
        quantize_unorm8(TRI_BACK_COLOR[1]),
        quantize_unorm8(TRI_BACK_COLOR[2]),
        255,
    ];
    let front_u8 = [
        quantize_unorm8(TRI_FRONT_COLOR[0]),
        quantize_unorm8(TRI_FRONT_COLOR[1]),
        quantize_unorm8(TRI_FRONT_COLOR[2]),
        255,
    ];
    let grate_u8 = [
        quantize_unorm8(GRATE_COLOR[0]),
        quantize_unorm8(GRATE_COLOR[1]),
        quantize_unorm8(GRATE_COLOR[2]),
        255,
    ];

    let v_back = [
        ndc_to_screen(TRI_BACK_NDC[0]),
        ndc_to_screen(TRI_BACK_NDC[1]),
        ndc_to_screen(TRI_BACK_NDC[2]),
    ];
    let v_front = [
        ndc_to_screen(TRI_FRONT_NDC[0]),
        ndc_to_screen(TRI_FRONT_NDC[1]),
        ndc_to_screen(TRI_FRONT_NDC[2]),
    ];

    // 1. Verify left-half angled triangles: interior pixels match exact CPU oracle + smooth MSAA edges.
    let mut interior_total = 0u32;
    let mut interior_matched = 0u32;
    let mut front_interior = 0u32;
    let mut back_interior = 0u32;
    let mut overlap_front_won = 0u32;
    let mut smooth_edge_pixels = 0u32;

    for y in 0..IMG_H {
        for x in 0..32u32 {
            let p = [x as f32 + 0.5, y as f32 + 0.5];
            let got = read_rgba8(resolved_rb, row_pitch, x, y);
            let in_front = point_in_tri(p, v_front[0], v_front[1], v_front[2]);
            let in_back = point_in_tri(p, v_back[0], v_back[1], v_back[2]);
            let d_front = min_dist_to_tri_edges(p, v_front);
            let d_back = min_dist_to_tri_edges(p, v_back);

            if d_front > 1.25 && d_back > 1.25 {
                interior_total += 1;
                let expected = if in_front {
                    front_interior += 1;
                    if in_back {
                        overlap_front_won += 1;
                    }
                    front_u8
                } else if in_back {
                    back_interior += 1;
                    back_u8
                } else {
                    bg_u8
                };
                let max_err = (0..3)
                    .map(|c| got[c].abs_diff(expected[c]))
                    .max()
                    .unwrap_or(0);
                if max_err <= 2 {
                    interior_matched += 1;
                }
            } else {
                // Edge neighborhood: count pixels that have genuine intermediate MSAA coverage
                // (distinct from all 3 pure solid colors).
                if color_dist_l1(got, bg_u8) > 12
                    && color_dist_l1(got, back_u8) > 12
                    && color_dist_l1(got, front_u8) > 12
                {
                    smooth_edge_pixels += 1;
                }
            }
        }
    }

    assert_eq!(
        interior_matched, interior_total,
        "MSAA left-half interior mismatch: {interior_matched}/{interior_total}"
    );
    assert!(
        front_interior >= 100 && back_interior >= 100 && overlap_front_won >= 40,
        "expected substantial front/back/overlap triangle coverage: front={front_interior}, back={back_interior}, overlap={overlap_front_won}"
    );
    assert!(
        smooth_edge_pixels >= 30,
        "expected >= 30 smooth intermediate 4x MSAA edge pixels, got {smooth_edge_pixels}"
    );

    // 2. Verify right-half alpha-to-coverage gradient grate bands and vertical bar gaps.
    let bands: [(u32, u32, f32); 5] = [
        (5, 13, 0.00),
        (17, 23, 0.25),
        (27, 35, 0.50),
        (39, 47, 0.75),
        (51, 59, 1.00),
    ];
    let mut band_avg_g = [0.0f32; 5];
    let mut gap_pixels = 0u32;
    let mut gap_matched = 0u32;

    for (bi, &(y0, y1, expected_alpha)) in bands.iter().enumerate() {
        let mut g_sum = 0.0f32;
        let mut bar_cnt = 0u32;
        for y in y0..y1 {
            for x in 34..62u32 {
                let got = read_rgba8(resolved_rb, row_pitch, x, y);
                let is_bar = ((x - 34) % 4) < 3;
                if is_bar {
                    g_sum += f32::from(got[1]) / 255.0;
                    bar_cnt += 1;
                    // Every A2C pixel must match one of the 5 quantized 4x MSAA coverage steps k/4 (k=0..=4).
                    let min_q_err = (0..=4)
                        .map(|k| {
                            let cov = k as f32 * 0.25;
                            let exp_r =
                                quantize_unorm8(MSAA_BG[0] * (1.0 - cov) + GRATE_COLOR[0] * cov);
                            let exp_g =
                                quantize_unorm8(MSAA_BG[1] * (1.0 - cov) + GRATE_COLOR[1] * cov);
                            let exp_b =
                                quantize_unorm8(MSAA_BG[2] * (1.0 - cov) + GRATE_COLOR[2] * cov);
                            got[0]
                                .abs_diff(exp_r)
                                .max(got[1].abs_diff(exp_g))
                                .max(got[2].abs_diff(exp_b))
                        })
                        .min()
                        .unwrap_or(255);
                    assert!(
                        min_q_err <= 3,
                        "A2C bar pixel ({x},{y}) band {bi} ({expected_alpha}) not on 4x quantized grid: got={got:?}"
                    );
                } else {
                    gap_pixels += 1;
                    if color_dist_l1(got, bg_u8) <= 3 {
                        gap_matched += 1;
                    }
                }
            }
        }
        band_avg_g[bi] = g_sum / bar_cnt.max(1) as f32;
        let expected_g = MSAA_BG[1] * (1.0 - expected_alpha) + GRATE_COLOR[1] * expected_alpha;
        assert!(
            (band_avg_g[bi] - expected_g).abs() <= 0.12,
            "A2C band {bi} (alpha={expected_alpha}) avg_g={:.4} vs expected={expected_g:.4}",
            band_avg_g[bi]
        );
    }

    for bi in 0..4 {
        assert!(
            band_avg_g[bi] + 0.08 < band_avg_g[bi + 1],
            "A2C bands must increase monotonically: {band_avg_g:?}"
        );
    }
    assert_eq!(
        gap_matched, gap_pixels,
        "A2C grate gap pixels must remain pure background: {gap_matched}/{gap_pixels}"
    );
    // Verify pure band 0 and band 4 extremes.
    let b0_px = read_rgba8(resolved_rb, row_pitch, 35, 8);
    let b4_px = read_rgba8(resolved_rb, row_pitch, 35, 55);
    assert!(
        color_dist_l1(b0_px, bg_u8) <= 3,
        "band 0 bar expected bg {bg_u8:?}, got {b0_px:?}"
    );
    assert!(
        color_dist_l1(b4_px, grate_u8) <= 3,
        "band 4 bar expected grate {grate_u8:?}, got {b4_px:?}"
    );

    // 3. Verify composite pass matches exact CPU oracle across all 4096/4096 pixels.
    let mut comp_matched = 0u32;
    let mut comp_max_lsb = 0u8;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let res_px = read_rgba8(resolved_rb, row_pitch, x, y);
            let got_comp = read_rgba8(composite_rb, row_pitch, x, y);
            let exp_comp = cpu_composite_pixel(res_px, x, y);
            let err = (0..4)
                .map(|c| got_comp[c].abs_diff(exp_comp[c]))
                .max()
                .unwrap_or(0);
            comp_max_lsb = comp_max_lsb.max(err);
            if err <= 1 {
                comp_matched += 1;
            }
        }
    }
    assert_eq!(
        comp_matched,
        IMG_W * IMG_H,
        "composite pass mismatch: {comp_matched}/{} (max_lsb={comp_max_lsb})",
        IMG_W * IMG_H
    );

    eprintln!(
        "[entry831 PASS] msaa4_a2c_resolve adapter=`{}` interior={interior_matched}/{interior_total} overlap={overlap_front_won} smooth_edges={smooth_edge_pixels} a2c_bands=[{:.3},{:.3},{:.3},{:.3},{:.3}] gaps={gap_matched}/{gap_pixels} composite={comp_matched}/4096 max_lsb={comp_max_lsb}",
        caps.device_name,
        band_avg_g[0],
        band_avg_g[1],
        band_avg_g[2],
        band_avg_g[3],
        band_avg_g[4],
    );

    cleanup_and_check_leaks(&mut exec, &res_ids, "msaa4_a2c_resolve");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Multi-Queue Compute Wave Sim + Timeline Fence Sync + Water Shading
// ============================================================================

const WAVE_STEPS: usize = 8;
const WAVE_C2: f32 = 0.22;
const WAVE_DAMPING: f32 = 0.985;

const WAVE_SIM_CS: &str = r#"
Texture2D<float> g_prev : register(t0);
Texture2D<float> g_curr : register(t1);
RWTexture2D<float> g_next : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    int x = (int)tid.x;
    int y = (int)tid.y;
    if (x >= 64 || y >= 64) {
        return;
    }
    int xm = max(x - 1, 0);
    int xp = min(x + 1, 63);
    int ym = max(y - 1, 0);
    int yp = min(y + 1, 63);

    float hc = g_curr.Load(int3(x, y, 0));
    float hp = g_prev.Load(int3(x, y, 0));
    float hl = g_curr.Load(int3(xm, y, 0));
    float hr = g_curr.Load(int3(xp, y, 0));
    float hu = g_curr.Load(int3(x, ym, 0));
    float hd = g_curr.Load(int3(x, yp, 0));

    float lap = (hl + hr + hu + hd) - 4.0 * hc;
    float hn = 0.985 * (2.0 * hc - hp + 0.22 * lap);
    g_next[uint2(x, y)] = hn;
}
"#;

const WATER_SHADE_VS: &str = r#"
float4 VSMain(uint vid : SV_VertexID) : SV_Position {
    float2 p[6] = {
        float2(-1.0, -1.0), float2( 1.0, -1.0), float2( 1.0,  1.0),
        float2(-1.0, -1.0), float2( 1.0,  1.0), float2(-1.0,  1.0),
    };
    return float4(p[vid], 0.0, 1.0);
}
"#;

const WATER_SHADE_PS: &str = r#"
Texture2D<float> g_height : register(t0);

float4 PSMain(float4 pos : SV_Position) : SV_Target {
    int x = clamp((int)pos.x, 0, 63);
    int y = clamp((int)pos.y, 0, 63);
    int xm = max(x - 1, 0);
    int xp = min(x + 1, 63);
    int ym = max(y - 1, 0);
    int yp = min(y + 1, 63);

    float h_c = g_height.Load(int3(x, y, 0));
    float h_l = g_height.Load(int3(xm, y, 0));
    float h_r = g_height.Load(int3(xp, y, 0));
    float h_u = g_height.Load(int3(x, ym, 0));
    float h_d = g_height.Load(int3(x, yp, 0));

    float dhdx = (h_r - h_l) * 3.5;
    float dhdy = (h_d - h_u) * 3.5;
    float3 N = normalize(float3(-dhdx, -dhdy, 1.0));
    float3 V = normalize(float3(0.0, -0.35, 0.93675));
    float3 L = normalize(float3(0.45, -0.40, 0.79844));
    float3 H = normalize(L + V);

    float ndotl = max(dot(N, L), 0.0);
    float ndotv = max(dot(N, V), 0.0);
    float ndoth = max(dot(N, H), 0.0);

    float fresnel = 0.04 + 0.96 * pow(1.0 - ndotv, 5.0);
    float spec = pow(ndoth, 32.0) * 0.85;

    float3 deep_water = float3(0.03, 0.16, 0.30);
    float3 shallow_tint = float3(0.08, 0.42, 0.56);
    float3 sky_color = float3(0.62, 0.82, 0.98);

    float crest = saturate(h_c * 2.5 + 0.5);
    float3 base_col = lerp(deep_water, shallow_tint, crest) * (0.35 + 0.65 * ndotl);
    float3 rgb = saturate(lerp(base_col, sky_color, fresnel) + float3(spec, spec, spec));
    return float4(rgb, 1.0);
}
"#;

fn vec3_norm(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / len, v[1] / len, v[2] / len]
}

fn vec3_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cpu_wave_initial_field() -> Vec<f32> {
    let mut h = vec![0.0f32; (IMG_W * IMG_H) as usize];
    let sigma2 = 3.5f32 * 3.5f32;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let dx = x as f32 - 32.0;
            let dy = y as f32 - 32.0;
            let r2 = dx * dx + dy * dy;
            h[(y * IMG_W + x) as usize] = (-r2 / (2.0 * sigma2)).exp();
        }
    }
    h
}

fn cpu_wave_step(prev: &[f32], curr: &[f32]) -> Vec<f32> {
    let w = IMG_W as usize;
    let h = IMG_H as usize;
    let mut next = vec![0.0f32; w * h];
    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let hc = curr[y * w + x];
            let hp = prev[y * w + x];
            let lap = (curr[y * w + xm] + curr[y * w + xp] + curr[ym * w + x] + curr[yp * w + x])
                - 4.0 * hc;
            next[y * w + x] = WAVE_DAMPING * (2.0 * hc - hp + WAVE_C2 * lap);
        }
    }
    next
}

fn cpu_water_shade_pixel(field: &[f32], x: usize, y: usize) -> [u8; 4] {
    let w = IMG_W as usize;
    let h = IMG_H as usize;
    let xm = x.saturating_sub(1);
    let xp = (x + 1).min(w - 1);
    let ym = y.saturating_sub(1);
    let yp = (y + 1).min(h - 1);

    let h_c = field[y * w + x];
    let h_l = field[y * w + xm];
    let h_r = field[y * w + xp];
    let h_u = field[ym * w + x];
    let h_d = field[yp * w + x];

    let dhdx = (h_r - h_l) * 3.5;
    let dhdy = (h_d - h_u) * 3.5;
    let n = vec3_norm([-dhdx, -dhdy, 1.0]);
    let v = vec3_norm([0.0, -0.35, 0.93675]);
    let l = vec3_norm([0.45, -0.40, 0.79844]);
    let half = vec3_norm([l[0] + v[0], l[1] + v[1], l[2] + v[2]]);

    let ndotl = vec3_dot(n, l).max(0.0);
    let ndotv = vec3_dot(n, v).max(0.0);
    let ndoth = vec3_dot(n, half).max(0.0);

    let fresnel = 0.04 + 0.96 * (1.0 - ndotv).powi(5);
    let spec = ndoth.powf(32.0) * 0.85;

    let deep = [0.03f32, 0.16, 0.30];
    let shallow = [0.08f32, 0.42, 0.56];
    let sky = [0.62f32, 0.82, 0.98];

    let crest = (h_c * 2.5 + 0.5).clamp(0.0, 1.0);
    let mut rgb = [0u8; 4];
    for c in 0..3 {
        let base = (deep[c] * (1.0 - crest) + shallow[c] * crest) * (0.35 + 0.65 * ndotl);
        let shaded = (base * (1.0 - fresnel) + sky[c] * fresnel + spec).clamp(0.0, 1.0);
        rgb[c] = quantize_unorm8(shaded);
    }
    rgb[3] = 255;
    rgb
}

#[test]
fn entry831_multiqueue_compute_wave_sim_timeline_sync_and_water_shade_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("multiqueue_wave_water") else {
        return;
    };

    let (wave_cs, wave_cs_b) = compile_hlsl_stage(
        "e831_wave_cs",
        WAVE_SIM_CS,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (water_vs, water_vs_b) = compile_hlsl_stage(
        "e831_water_vs",
        WATER_SHADE_VS,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (water_ps, water_ps_b) = compile_hlsl_stage(
        "e831_water_ps",
        WATER_SHADE_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_prev_b = find_binding(&wave_cs_b, &[1], 0);
    let cs_curr_b = find_binding(&wave_cs_b, &[1], 1);
    let cs_next_b = find_binding(&wave_cs_b, &[10], 0);
    let ps_height_b = find_binding(&water_ps_b, &[1], 0);

    let wave_pso = D3d12ExecComputePsoSpec {
        id: 831_201,
        cs_spirv: wave_cs,
        bindings: wave_cs_b,
    };
    let water_pso = make_gfx_pso(
        831_202,
        water_vs,
        Some(water_ps),
        merge_bindings(&[&water_vs_b, &water_ps_b]),
        Vec::new(),
        Vec::new(),
        [DXGI_FORMAT_R8G8B8A8_UNORM; 8],
        1,
        0,
        false,
        false,
        D3D12_COMPARISON_FUNC_ALWAYS,
    );

    // Prepare initial Gaussian droplet heightfield and padded upload buffer.
    let init_field = cpu_wave_initial_field();
    let row_pitch = aligned_pitch(IMG_W * 4);
    let rb_bytes = (row_pitch * IMG_H) as usize;
    let mut init_upload = vec![0u8; rb_bytes];
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let v = init_field[(y * IMG_W + x) as usize];
            let off = (y * row_pitch + x * 4) as usize;
            init_upload[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
    }

    const FENCE_ID: u64 = 831_9001;
    const UP_INIT_ID: u64 = 2001;
    const H_TEX_IDS: [u64; 3] = [2002, 2003, 2004];
    const WATER_RT_ID: u64 = 2005;
    const RB_HEIGHT_ID: u64 = 2006;
    const RB_WATER_ID: u64 = 2007;

    let resources = vec![
        make_buffer_spec(UP_INIT_ID, init_upload.len() as u64, true, false),
        make_tex2d_spec(
            H_TEX_IDS[0],
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R32_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            H_TEX_IDS[1],
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R32_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            H_TEX_IDS[2],
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R32_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            WATER_RT_ID,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RB_HEIGHT_ID, rb_bytes as u64, false, true),
        make_buffer_spec(RB_WATER_ID, rb_bytes as u64, false, true),
    ];
    let res_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();

    exec.create_fence(FENCE_ID, 0)
        .expect("create timeline fence");

    // Batch 1 (Direct queue): upload initial heightfield into h0 (prev) and h1 (curr),
    // transition h0/h1 -> NON_PIXEL_SHADER_RESOURCE and h2 -> UNORDERED_ACCESS, signal fence=1.
    let init_cmds = vec![
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: H_TEX_IDS[0],
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: UP_INIT_ID,
            src_offset: 0,
            row_pitch,
            width: IMG_W,
            height: IMG_H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: H_TEX_IDS[1],
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: UP_INIT_ID,
            src_offset: 0,
            row_pitch,
            width: IMG_W,
            height: IMG_H,
            depth: 1,
        },
        barrier_cmd(
            H_TEX_IDS[0],
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            H_TEX_IDS[1],
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(H_TEX_IDS[2], 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
    ];

    exec.execute_batch_on_queue(
        D3d12ExecQueueKind::Direct,
        &resources,
        &[(UP_INIT_ID, init_upload.as_slice())],
        &[],
        &[water_pso],
        &[wave_pso],
        &init_cmds,
        &[],
        &[(FENCE_ID, 1)],
        false,
        None,
    )
    .expect("direct init upload batch");

    // Helper to build 4 ping-pong compute wave simulation steps.
    let build_wave_steps = |start_step: usize, count: usize| -> Vec<D3d12ExecCommand> {
        let mut cmds = Vec::new();
        for s in start_step..(start_step + count) {
            let prev_id = H_TEX_IDS[s % 3];
            let curr_id = H_TEX_IDS[(s + 1) % 3];
            let next_id = H_TEX_IDS[(s + 2) % 3];
            cmds.push(D3d12ExecCommand::Dispatch {
                pso_id: 831_201,
                bindings: vec![
                    tex2d_srv_slot(
                        cs_prev_b,
                        SHADER_STAGE_COMPUTE_BIT,
                        prev_id,
                        DXGI_FORMAT_R32_FLOAT,
                    ),
                    tex2d_srv_slot(
                        cs_curr_b,
                        SHADER_STAGE_COMPUTE_BIT,
                        curr_id,
                        DXGI_FORMAT_R32_FLOAT,
                    ),
                    tex2d_uav_slot(cs_next_b, SHADER_STAGE_COMPUTE_BIT, next_id),
                ],
                x: IMG_W / 8,
                y: IMG_H / 8,
                z: 1,
            });
            // Prepare next ping-pong state: `next_id` becomes SRV, `prev_id` becomes UAV.
            cmds.push(barrier_cmd(
                next_id,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            ));
            if s + 1 < WAVE_STEPS {
                cmds.push(barrier_cmd(
                    prev_id,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ));
            }
        }
        cmds
    };

    // Batch 2 (Compute queue): steps 0..4, waits on fence=1, signals fence=2.
    let cmp_cmds_1 = build_wave_steps(0, 4);
    let cmp_res_1 = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Compute,
            &[],
            &[],
            &[],
            &[],
            &[],
            &cmp_cmds_1,
            &[(FENCE_ID, 1)],
            &[(FENCE_ID, 2)],
            false,
            None,
        )
        .expect("compute wave sim batch 1");

    // Batch 3 (Compute queue): steps 4..8, waits on fence=2, signals fence=3.
    let cmp_cmds_2 = build_wave_steps(4, 4);
    let cmp_res_2 = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Compute,
            &[],
            &[],
            &[],
            &[],
            &[],
            &cmp_cmds_2,
            &[(FENCE_ID, 2)],
            &[(FENCE_ID, 3)],
            false,
            None,
        )
        .expect("compute wave sim batch 2");

    // After WAVE_STEPS=8 steps (s=0..7), the final written texture is H_TEX_IDS[(7 + 2) % 3] = H_TEX_IDS[0].
    let final_h_id = H_TEX_IDS[(WAVE_STEPS + 1) % 3];

    // Batch 4 (Direct/Graphics queue): waits on fence=3, renders Fresnel specular water shading,
    // reads back both final heightfield and shaded water image, signals fence=4.
    let gfx_cmds = vec![
        barrier_cmd(
            final_h_id,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: WATER_RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(WATER_RT_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 831_202,
            bindings: vec![tex2d_srv_slot(
                ps_height_b,
                SHADER_STAGE_FRAGMENT_BIT,
                final_h_id,
                DXGI_FORMAT_R32_FLOAT,
            )],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            final_h_id,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            WATER_RT_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_HEIGHT_ID,
            dst_offset: 0,
            row_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: final_h_id,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_WATER_ID,
            dst_offset: 0,
            row_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: WATER_RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let gfx_res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[(RB_HEIGHT_ID, rb_bytes), (RB_WATER_ID, rb_bytes)],
            &[],
            &[],
            &gfx_cmds,
            &[(FENCE_ID, 3)],
            &[(FENCE_ID, 4)],
            true,
            None,
        )
        .expect("direct water shade batch");

    exec.fence_wait_cpu(FENCE_ID, 4)
        .expect("wait timeline fence 4");
    assert_eq!(
        exec.fence_completed_value(FENCE_ID)
            .expect("fence_completed_value"),
        4,
        "timeline fence must reach value 4 after Direct->Compute->Compute->Direct chain"
    );
    assert_eq!(cmp_res_1.compute_dispatches, 4);
    assert_eq!(cmp_res_2.compute_dispatches, 4);

    // Run CPU 8-step wave simulation oracle.
    let mut cpu_prev = init_field.clone();
    let mut cpu_curr = init_field;
    for _ in 0..WAVE_STEPS {
        let cpu_next = cpu_wave_step(&cpu_prev, &cpu_curr);
        cpu_prev = cpu_curr;
        cpu_curr = cpu_next;
    }

    let height_rb = find_rb(&gfx_res.readback_buffers, RB_HEIGHT_ID);
    let water_rb = find_rb(&gfx_res.readback_buffers, RB_WATER_ID);

    let mut max_h_err = 0.0f32;
    let mut gpu_ring_peak = f32::NEG_INFINITY;
    let mut cpu_ring_peak = f32::NEG_INFINITY;
    let mut height_matched = 0u32;

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let gpu_h = read_f32_tex(height_rb, row_pitch, x, y);
            let cpu_h = cpu_curr[(y * IMG_W + x) as usize];
            let err = (gpu_h - cpu_h).abs();
            max_h_err = max_h_err.max(err);
            if err <= 1e-4 {
                height_matched += 1;
            }
            let r = (x as f32 - 32.0).hypot(y as f32 - 32.0);
            if (3.0..=9.0).contains(&r) {
                gpu_ring_peak = gpu_ring_peak.max(gpu_h);
                cpu_ring_peak = cpu_ring_peak.max(cpu_h);
            }
        }
    }

    let gpu_center = read_f32_tex(height_rb, row_pitch, 32, 32);
    let gpu_corner = read_f32_tex(height_rb, row_pitch, 2, 2);
    assert_eq!(
        height_matched,
        IMG_W * IMG_H,
        "heightfield mismatch: {height_matched}/4096 (max_err={max_h_err:.6})"
    );
    assert!(
        gpu_center < 0.25 && gpu_ring_peak > 0.15 && gpu_ring_peak > gpu_center + 0.15,
        "wave ring did not propagate outward: center={gpu_center:.4}, ring_peak={gpu_ring_peak:.4}"
    );
    assert!(
        gpu_corner.abs() < 1e-3,
        "far corner should remain calm: corner={gpu_corner:.6}"
    );

    // Verify all 4096/4096 water-shaded pixels against CPU oracle.
    let mut water_matched = 0u32;
    let mut water_max_lsb = 0u8;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let got = read_rgba8(water_rb, row_pitch, x, y);
            let exp = cpu_water_shade_pixel(&cpu_curr, x as usize, y as usize);
            let err = (0..4).map(|c| got[c].abs_diff(exp[c])).max().unwrap_or(0);
            water_max_lsb = water_max_lsb.max(err);
            if err <= 2 {
                water_matched += 1;
            }
        }
    }
    assert_eq!(
        water_matched,
        IMG_W * IMG_H,
        "water shading mismatch: {water_matched}/4096 (max_lsb={water_max_lsb})"
    );

    eprintln!(
        "[entry831 PASS] multiqueue_wave_water adapter=`{}` queues=(cmp_slot={}, gfx_slot={}) fence=4 center={gpu_center:.4} ring_peak={gpu_ring_peak:.4} (cpu={cpu_ring_peak:.4}) max_h_err={max_h_err:.2e} height={height_matched}/4096 water={water_matched}/4096 max_lsb={water_max_lsb}",
        caps.device_name,
        cmp_res_1.submitted_queue_slot,
        gfx_res.submitted_queue_slot,
    );

    cleanup_and_check_leaks(&mut exec, &res_ids, "multiqueue_wave_water");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Bindless 64-Texture Descriptor Table + 8x8 Material Grid
// ============================================================================

const BINDLESS_COUNT: usize = 64;
const TILE_SIZE: u32 = 8;

const BINDLESS_GRID_VS: &str = r#"
StructuredBuffer<uint> g_tile_mat : register(t0);

struct VSOut {
    float4 pos    : SV_Position;
    float2 uv     : TEXCOORD0;
    nointerpolation uint mat_id : TEXCOORD1;
};

VSOut VSMain(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    uint tile_x = iid & 7u;
    uint tile_y = iid >> 3u;

    float2 corner[6] = {
        float2(0.0, 0.0), float2(1.0, 0.0), float2(1.0, 1.0),
        float2(0.0, 0.0), float2(1.0, 1.0), float2(0.0, 1.0),
    };
    float2 c = corner[vid];
    float px = ((float)tile_x + c.x) * 8.0;
    float py = ((float)tile_y + c.y) * 8.0;
    float ndc_x = (px / 64.0) * 2.0 - 1.0;
    float ndc_y = 1.0 - (py / 64.0) * 2.0;

    VSOut o;
    o.pos = float4(ndc_x, ndc_y, 0.0, 1.0);
    o.uv = c;
    o.mat_id = g_tile_mat[iid];
    return o;
}
"#;

const BINDLESS_GRID_PS: &str = r#"
Texture2D<float4> g_materials[64] : register(t0);
SamplerState g_samp : register(s0);

struct PSIn {
    float4 pos    : SV_Position;
    float2 uv     : TEXCOORD0;
    nointerpolation uint mat_id : TEXCOORD1;
};

float4 PSMain(PSIn input) : SV_Target {
    return g_materials[NonUniformResourceIndex(input.mat_id)].Sample(g_samp, input.uv);
}
"#;

/// Generates a unique deterministic 8x8 RGBA8 procedural checker texture for material `mat_id` in `0..64`.
fn make_procedural_material_8x8(mat_id: usize) -> Vec<u8> {
    let r_a = ((mat_id * 37 + 23) % 220 + 20) as u8;
    let g_a = ((mat_id * 73 + 59) % 220 + 20) as u8;
    let b_a = ((mat_id * 113 + 97) % 220 + 20) as u8;
    let r_b = (255u16.saturating_sub(u16::from(r_a) / 2)) as u8;
    let g_b = ((mat_id * 41 + 17) % 200 + 30) as u8;
    let b_b = (255u16.saturating_sub(u16::from(b_a) / 2)) as u8;
    let checker_shift = (mat_id % 3) + 1;

    let mut tex = Vec::with_capacity((TILE_SIZE * TILE_SIZE * 4) as usize);
    for y in 0..TILE_SIZE {
        for x in 0..TILE_SIZE {
            let px = if x == 0 && y == 0 {
                // Unique top-left ID marker encoding mat_id directly.
                [(mat_id * 4) as u8, ((63 - mat_id) * 4) as u8, 255, 255]
            } else if (((x as usize) / checker_shift) + ((y as usize) / checker_shift)) % 2 == 0 {
                [r_a, g_a, b_a, 255]
            } else {
                [r_b, g_b, b_b, 255]
            };
            tex.extend_from_slice(&px);
        }
    }
    tex
}

#[test]
fn entry831_bindless_64_texture_table_and_8x8_material_grid_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("bindless_64_grid") else {
        return;
    };

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e831_bindless64_vs",
        BINDLESS_GRID_VS,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e831_bindless64_ps",
        BINDLESS_GRID_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let vs_mat_buf_b = find_binding(&vs_b, &[2], 0);
    let ps_tex_arr_b = find_binding(&ps_b, &[5, 8], 0);
    let ps_samp_b = find_binding(&ps_b, &[3], 0);

    let pso = make_gfx_pso(
        831_301,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        Vec::new(),
        Vec::new(),
        [DXGI_FORMAT_R8G8B8A8_UNORM; 8],
        1,
        0,
        false,
        false,
        D3D12_COMPARISON_FUNC_ALWAYS,
    );

    // Non-trivial bijection mapping each of the 64 grid tiles to a material ID in 0..64.
    let tile_mat_ids: Vec<u32> = (0..BINDLESS_COUNT as u32)
        .map(|tile| (tile * 17 + 5) % (BINDLESS_COUNT as u32))
        .collect();
    let mat_table_bytes = u32s_to_bytes(&tile_mat_ids);

    let tile_pitch = aligned_pitch(TILE_SIZE * 4);
    let tile_upload_bytes = (tile_pitch * TILE_SIZE) as usize;
    let out_pitch = aligned_pitch(IMG_W * 4);
    let out_rb_bytes = (out_pitch * IMG_H) as usize;

    const MAT_BUF_ID: u64 = 3001;
    const OUT_RT_ID: u64 = 3002;
    const RB_OUT_ID: u64 = 3003;
    const TEX_BASE_ID: u64 = 3100;
    const UP_BASE_ID: u64 = 3200;

    let mut resources = vec![
        make_buffer_spec(MAT_BUF_ID, mat_table_bytes.len() as u64, true, false),
        make_tex2d_spec(
            OUT_RT_ID,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RB_OUT_ID, out_rb_bytes as u64, false, true),
    ];

    let mut textures_cpu: Vec<Vec<u8>> = Vec::with_capacity(BINDLESS_COUNT);
    let mut upload_blobs: Vec<(u64, Vec<u8>)> = Vec::with_capacity(BINDLESS_COUNT + 1);
    upload_blobs.push((MAT_BUF_ID, mat_table_bytes));

    let mut cmds = Vec::new();
    let mut descriptor_entries = Vec::with_capacity(BINDLESS_COUNT);

    for m in 0..BINDLESS_COUNT {
        let tex_id = TEX_BASE_ID + m as u64;
        let up_id = UP_BASE_ID + m as u64;
        let raw = make_procedural_material_8x8(m);
        let mut padded = vec![0u8; tile_upload_bytes];
        for y in 0..TILE_SIZE as usize {
            let src_off = y * (TILE_SIZE as usize) * 4;
            let dst_off = y * (tile_pitch as usize);
            padded[dst_off..dst_off + (TILE_SIZE as usize) * 4]
                .copy_from_slice(&raw[src_off..src_off + (TILE_SIZE as usize) * 4]);
        }
        textures_cpu.push(raw);

        resources.push(make_tex2d_spec(
            tex_id,
            TILE_SIZE,
            TILE_SIZE,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ));
        resources.push(make_buffer_spec(
            up_id,
            tile_upload_bytes as u64,
            true,
            false,
        ));
        upload_blobs.push((up_id, padded));

        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: tex_id,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: up_id,
            src_offset: 0,
            row_pitch: tile_pitch,
            width: TILE_SIZE,
            height: TILE_SIZE,
            depth: 1,
        });
        cmds.push(barrier_cmd(
            tex_id,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ));
        descriptor_entries.push((
            m as u32,
            D3d12ExecResolvedBinding::texture_srv_2d(tex_id, 0, 1),
        ));
    }

    let res_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();

    cmds.extend([
        D3d12ExecCommand::ClearRtv {
            resource_id: OUT_RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(OUT_RT_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 831_301,
            bindings: vec![
                storage_buf_slot(
                    vs_mat_buf_b,
                    SHADER_STAGE_VERTEX_BIT,
                    MAT_BUF_ID,
                    0,
                    (BINDLESS_COUNT * 4) as u64,
                ),
                D3d12ExecBoundSlot {
                    spirv_binding: ps_tex_arr_b.spirv_binding,
                    kind: ps_tex_arr_b.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::DescriptorArray(descriptor_entries),
                },
                sampler_slot(
                    ps_samp_b,
                    SHADER_STAGE_FRAGMENT_BIT,
                    D3D12_FILTER_MIN_MAG_MIP_POINT,
                    D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                ),
            ],
            vertex_count: 6,
            instance_count: BINDLESS_COUNT as u32,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            OUT_RT_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_OUT_ID,
            dst_offset: 0,
            row_pitch: out_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: OUT_RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let upload_refs: Vec<(u64, &[u8])> = upload_blobs
        .iter()
        .map(|(id, bytes)| (*id, bytes.as_slice()))
        .collect();

    let batch = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &upload_refs,
            &[(RB_OUT_ID, out_rb_bytes)],
            &[pso],
            &[],
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("bindless 64 grid batch");

    let out_rb = find_rb(&batch.readback_buffers, RB_OUT_ID);
    assert_eq!(
        batch.draw_calls, 1,
        "must render all 64 tiles in 1 draw call"
    );

    let mut matched_pixels = 0u32;
    let mut matched_tiles = 0u32;
    let mut max_lsb = 0u8;
    let mut unique_tile_sigs: HashSet<Vec<u8>> = HashSet::new();

    for (tile, &mat_id_u32) in tile_mat_ids.iter().enumerate().take(BINDLESS_COUNT) {
        let tile_x = (tile & 7) as u32;
        let tile_y = (tile >> 3) as u32;
        let mat_id = mat_id_u32 as usize;
        let src_tex = &textures_cpu[mat_id];

        let mut tile_ok = true;
        let mut tile_sig = Vec::with_capacity((TILE_SIZE * TILE_SIZE * 4) as usize);
        for ly in 0..TILE_SIZE {
            for lx in 0..TILE_SIZE {
                let gx = tile_x * TILE_SIZE + lx;
                let gy = tile_y * TILE_SIZE + ly;
                let got = read_rgba8(out_rb, out_pitch, gx, gy);
                tile_sig.extend_from_slice(&got);
                let off = ((ly * TILE_SIZE + lx) * 4) as usize;
                let exp = [
                    src_tex[off],
                    src_tex[off + 1],
                    src_tex[off + 2],
                    src_tex[off + 3],
                ];
                let err = (0..4).map(|c| got[c].abs_diff(exp[c])).max().unwrap_or(0);
                max_lsb = max_lsb.max(err);
                if err == 0 {
                    matched_pixels += 1;
                } else {
                    tile_ok = false;
                }
            }
        }
        if tile_ok {
            matched_tiles += 1;
        }
        unique_tile_sigs.insert(tile_sig);
    }

    assert_eq!(
        matched_tiles, BINDLESS_COUNT as u32,
        "bindless 64-texture tile mismatch: {matched_tiles}/64"
    );
    assert_eq!(
        matched_pixels,
        IMG_W * IMG_H,
        "bindless 64-texture pixel mismatch: {matched_pixels}/4096 (max_lsb={max_lsb})"
    );
    assert_eq!(
        unique_tile_sigs.len(),
        BINDLESS_COUNT,
        "expected 64 unique tile signatures, got {}",
        unique_tile_sigs.len()
    );

    eprintln!(
        "[entry831 PASS] bindless_64_grid adapter=`{}` draw_calls={} tiles={matched_tiles}/64 unique_tiles={} pixels={matched_pixels}/4096 max_lsb={max_lsb}",
        caps.device_name,
        batch.draw_calls,
        unique_tile_sigs.len(),
    );

    cleanup_and_check_leaks(&mut exec, &res_ids, "bindless_64_grid");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
