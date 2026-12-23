//! Entry #739: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. Full Amplification + Mesh Shader pipeline (`AS -> MS -> PS`):
//!    compiles `as_6_5` + `ms_6_5` + `ps_6_5` via `al-shader`, runs parallel payload culling in
//!    the Amplification Shader over 8 candidate meshlets (5 surviving, 3 culled), compacts a
//!    non-trivial payload struct (`bounds`, `colors`, `meshlet_ids`, `surviving_count`) and
//!    calls `DispatchMesh(surviving_count, 1, 1, s_payload)`. The Mesh Shader emits quads from
//!    the payload and passes both vertex colors and `meshlet_ids` to the Pixel Shader. Verifies
//!    all `4096/4096` pixels (exact surviving meshlet colors + ID-encoded alpha, and exact
//!    untouched clear color in all 3 culled regions) on both adapters.
//! 2. `D32_FLOAT_S8X24_UINT` Depth-Stencil Target + Two-Sided Stencil Ops + Dynamic
//!    `OMSetStencilRef` + Selective `ClearDepthStencilView` + PS `SV_Depth` Export:
//!    - Renders front-facing and back-facing quads with two-sided stencil ops (`FrontFace
//!      INCR_SAT` vs `BackFace DECR_SAT` and `BackFace REPLACE`), then verifies all 4 distinct
//!      quadrant stencil values via dynamic `SetStencilRef` switching inside a single render pass.
//!    - Executes a depth-only `ClearDsv` (flag `1`, preserving stencil), runs a Pixel Shader
//!      exporting `SV_Depth` (`0.25` on the left half passing `< 0.8`, `0.95` on the right half
//!      failing `< 0.8` leaving `0.8`), and verifies both the exported depth and preserved stencil
//!      across all `4096/4096` pixels.
//!    - Executes a stencil-only `ClearDsv` (flag `2`, preserving depth) to `0x55` and verifies
//!      both the updated stencil and preserved `0.25` / `0.8` depths across all `4096/4096` pixels.
//! 3. GPU `ClearUnorderedAccessViewUint` + `ClearUnorderedAccessViewFloat` on Buffer, `Texture2D`,
//!    and `Texture2DArray` UAVs + `Texture1D` / `Texture1DArray` SRV sampling & UAV read-write:
//!    - Exercises `FillBuffer` (uint uniform + non-uniform 16-byte uint4 + float4 patterns) and
//!      `ClearTextureRegion` (full + sub-box uint4 and float4 clears on `Texture2D` and multi-slice
//!      `Texture2DArray`), verifying every byte and texel on readback.
//!    - Clears `Texture1D` and `Texture1DArray` UAVs, updates them in a compute shader via
//!      `RWTexture1D<float4>` / `RWTexture1DArray<float4>` (read-modify-write), transitions them
//!      to `PIXEL_SHADER_RESOURCE`, and samples them in a Pixel Shader (1D LUT lookup on top half,
//!      4-slice array lookup on bottom half), verifying all `2048/2048` RGBA32F pixels.
//! 4. Zero-Leak Teardown: asserts `active_slabs == 0`, `resident_bytes == 0`,
//!    `pending_res == 0`, `pending_slabs == 0`, `tracked == 0`, and `recycled == (0, 0)` on all
//!    3 tests on both adapters.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, AS_SPIRV_BINDING_OFFSET,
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
const DXGI_FORMAT_R32G32B32A32_UINT: u32 = 3;
const DXGI_FORMAT_D32_FLOAT_S8X24_UINT: u32 = 20;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_EQUAL: u32 = 3;
const D3D12_COMPARISON_FUNC_LESS_EQUAL: u32 = 4;
const D3D12_COMPARISON_FUNC_GREATER: u32 = 5;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_STENCIL_OP_REPLACE: u32 = 3;
const D3D12_STENCIL_OP_INCR_SAT: u32 = 4;
const D3D12_STENCIL_OP_DECR_SAT: u32 = 5;

const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;
const D3D12_CLEAR_FLAG_STENCIL: u8 = 2;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_ADDR_CLAMP: u32 = 3;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_SRV_DIMENSION_TEXTURE1D: u32 = 2;
const D3D12_SRV_DIMENSION_TEXTURE1DARRAY: u32 = 3;
const D3D12_UAV_DIMENSION_TEXTURE1D: u32 = 2;
const D3D12_UAV_DIMENSION_TEXTURE1DARRAY: u32 = 3;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_TASK_BIT_EXT: u32 = 0x40;
const SHADER_STAGE_MESH_BIT_EXT: u32 = 0x80;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

struct AdapterCaps {
    device_name: String,
    mesh_shader_supported: bool,
    task_shader_supported: bool,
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry739")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry739_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry739 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        mesh_shader_supported: vk_dev.supports_mesh_shader(),
        task_shader_supported: vk_dev.supports_task_shader(),
    };
    eprintln!(
        "[entry739] {label}: adapter={} vendor=0x{:04x} device=0x{:04x} mesh_shader={} task_shader={}",
        caps.device_name,
        info.vendor_id,
        info.device_id,
        caps.mesh_shader_supported,
        caps.task_shader_supported,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry739 skip] {label}: executor init failed ({e:?})");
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

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, register: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == register && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={register} in {bindings:?}"))
        .spirv_binding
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
fn make_tex_spec(
    id: u64,
    dimension: u32,
    width: u32,
    height: u32,
    depth_or_array_size: u32,
    dxgi_format: u32,
    is_depth: bool,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension,
            width,
            height,
            depth_or_array_size,
            mip_levels: 1,
            sample_count: 1,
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
    as_spirv: Option<Vec<u32>>,
    ms_spirv: Option<Vec<u32>>,
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
    dsv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv,
        ms_spirv,
        ps_spirv,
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
        num_rts: u32::from(rtv_format != 0),
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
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

fn point_clamp_sampler() -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
        filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        address_u: D3D12_ADDR_CLAMP,
        address_v: D3D12_ADDR_CLAMP,
        address_w: D3D12_ADDR_CLAMP,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: 1,
        border_color: 0,
        custom_border_rgba: None,
        min_lod: 0.0,
        max_lod: 16.0,
    }
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn read_rgba8(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * pitch + x as usize * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn read_rgba32f(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [f32; 4] {
    let off = y as usize * pitch + x as usize * 16;
    [
        f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()),
        f32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()),
        f32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap()),
        f32::from_le_bytes(bytes[off + 12..off + 16].try_into().unwrap()),
    ]
}

fn read_rgba32u(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [u32; 4] {
    let off = y as usize * pitch + x as usize * 16;
    [
        u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()),
        u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()),
        u32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap()),
        u32::from_le_bytes(bytes[off + 12..off + 16].try_into().unwrap()),
    ]
}

fn assert_rgba8_near(actual: [u8; 4], expected: [u8; 4], tol: u8, ctx: &str) {
    for c in 0..4 {
        let diff = actual[c].abs_diff(expected[c]);
        assert!(
            diff <= tol,
            "{ctx}: channel {c} mismatch actual={actual:?} expected={expected:?} (diff={diff} > tol={tol})"
        );
    }
}

fn assert_rgba32f_near(actual: [f32; 4], expected: [f32; 4], tol: f32, ctx: &str) {
    for c in 0..4 {
        let diff = (actual[c] - expected[c]).abs();
        assert!(
            actual[c].is_finite() && diff <= tol,
            "{ctx}: channel {c} mismatch actual={actual:?} expected={expected:?} (diff={diff} > tol={tol})"
        );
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

    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry739 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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
// Test 1: Full Amplification + Mesh Shader Pipeline (AS -> MS -> PS)
// ============================================================================

#[test]
fn entry739_as_ms_ps_payload_culling_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("as_ms_ps_culling") else {
        return;
    };
    if !caps.mesh_shader_supported || !caps.task_shader_supported {
        eprintln!(
            "[entry739 skip] as_ms_ps_culling: adapter={} lacks mesh({}) or task({}) shader",
            caps.device_name, caps.mesh_shader_supported, caps.task_shader_supported
        );
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    // 8 candidate meshlets arranged in a 4x2 grid over a 64x64 target (each tile is 16x32 px).
    // Amplification Shader evaluates culling in parallel across 8 threads, compacts the 5
    // surviving meshlets into a non-trivial MeshletPayload struct (bounds, colors, meshlet_ids,
    // surviving_count), and invokes DispatchMesh(surviving_count, 1, 1, s_payload).
    // Mesh Shader consumes the payload and emits a 2-triangle quad per surviving meshlet.
    // Pixel Shader writes (color.rgb, (meshlet_id + 1) / 16.0) to prove every payload field
    // arrived intact through AS -> MS -> PS.
    let as_hlsl = r#"
        cbuffer CullCB : register(b0) {
            float4 u_bounds[8];
            float4 u_colors[8];
            uint4 u_meta[8]; // x = meshlet_id, y = visible (1=keep, 0=cull)
        };

        struct MeshletPayload {
            float4 bounds[8];
            float4 colors[8];
            uint meshlet_ids[8];
            uint surviving_count;
        };

        groupshared uint s_keep[8];
        groupshared MeshletPayload s_payload;

        [numthreads(8, 1, 1)]
        void AS_Main(uint gtid : SV_GroupThreadID) {
            uint vis = u_meta[gtid].y;
            float4 b = u_bounds[gtid];
            bool non_empty = (b.z > b.x) && (b.w > b.y);
            s_keep[gtid] = (vis != 0u && non_empty) ? 1u : 0u;
            GroupMemoryBarrierWithGroupSync();

            if (gtid == 0u) {
                uint out_idx = 0u;
                for (uint i = 0u; i < 8u; ++i) {
                    if (s_keep[i] != 0u) {
                        s_payload.bounds[out_idx] = u_bounds[i];
                        s_payload.colors[out_idx] = u_colors[i];
                        s_payload.meshlet_ids[out_idx] = u_meta[i].x;
                        out_idx += 1u;
                    }
                }
                s_payload.surviving_count = out_idx;
            }
            GroupMemoryBarrierWithGroupSync();

            DispatchMesh(s_payload.surviving_count, 1u, 1u, s_payload);
        }
    "#;

    let ms_hlsl = r#"
        struct MeshletPayload {
            float4 bounds[8];
            float4 colors[8];
            uint meshlet_ids[8];
            uint surviving_count;
        };

        struct VertOut {
            float4 pos : SV_Position;
            float4 color : COLOR0;
            nointerpolation uint meshlet_id : TEXCOORD0;
        };

        [outputtopology("triangle")]
        [numthreads(4, 1, 1)]
        void MS_Main(
            uint gid : SV_GroupID,
            uint gtid : SV_GroupThreadID,
            in payload MeshletPayload payload,
            out vertices VertOut verts[4],
            out indices uint3 tris[2]
        ) {
            SetMeshOutputCounts(4u, 2u);
            float4 b = payload.bounds[gid];
            float4 c = payload.colors[gid];
            uint mid = payload.meshlet_ids[gid];

            float2 corner = float2(
                ((gtid & 1u) != 0u) ? b.z : b.x,
                ((gtid & 2u) != 0u) ? b.w : b.y
            );
            VertOut v;
            v.pos = float4(corner.x, corner.y, 0.0f, 1.0f);
            v.color = c;
            v.meshlet_id = mid;
            verts[gtid] = v;

            if (gtid == 0u) {
                tris[0] = uint3(0u, 1u, 3u);
                tris[1] = uint3(0u, 3u, 2u);
            }
        }
    "#;

    let ps_hlsl = r#"
        struct PsIn {
            float4 pos : SV_Position;
            float4 color : COLOR0;
            nointerpolation uint meshlet_id : TEXCOORD0;
        };

        float4 PS_Main(PsIn i) : SV_Target0 {
            float alpha = float(i.meshlet_id + 1u) / 16.0f;
            return float4(i.color.rgb, alpha);
        }
    "#;

    let (as_spv, as_binds) = compile_hlsl_stage(
        "entry739_as.hlsl",
        as_hlsl,
        "AS_Main",
        "as_6_5",
        ShaderStage::Amplification,
        AS_SPIRV_BINDING_OFFSET,
    );
    let (ms_spv, ms_binds) = compile_hlsl_stage(
        "entry739_ms.hlsl",
        ms_hlsl,
        "MS_Main",
        "ms_6_5",
        ShaderStage::Mesh,
        0,
    );
    let (ps_spv, ps_binds) = compile_hlsl_stage(
        "entry739_as_ms_ps.hlsl",
        ps_hlsl,
        "PS_Main",
        "ps_6_5",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let as_cb_binding = find_binding(&as_binds, 0, 0);
    let mut all_binds = Vec::new();
    all_binds.extend_from_slice(&as_binds);
    all_binds.extend_from_slice(&ms_binds);
    all_binds.extend_from_slice(&ps_binds);

    const W: u32 = 64;
    const H: u32 = 64;
    let pitch = aligned_pitch(W * 4);
    let rb_size = u64::from(pitch * H);

    // Build CullCB: 8*16 (bounds) + 8*16 (colors) + 8*16 (meta) = 384 bytes -> pad to 512 bytes.
    // Tile layout in screen space (y=0 top -> NDC y=+1, y=64 bottom -> NDC y=-1):
    //   row 0 (top half, y in 0..32):    NDC y in [0.0, 1.0]
    //   row 1 (bottom half, y in 32..64): NDC y in [-1.0, 0.0]
    //   col c (x in c*16..(c+1)*16):      NDC x in [-1.0 + c*0.5, -0.5 + c*0.5]
    struct Candidate {
        col: u32,
        row: u32,
        rgb: [f32; 3],
        meshlet_id: u32,
        visible: bool,
    }
    let candidates = [
        Candidate {
            col: 0,
            row: 0,
            rgb: [1.0, 0.0, 0.0],
            meshlet_id: 1,
            visible: true,
        },
        Candidate {
            col: 1,
            row: 0,
            rgb: [0.0, 1.0, 0.0],
            meshlet_id: 2,
            visible: false,
        },
        Candidate {
            col: 2,
            row: 0,
            rgb: [0.0, 0.5, 1.0],
            meshlet_id: 4,
            visible: true,
        },
        Candidate {
            col: 3,
            row: 0,
            rgb: [1.0, 1.0, 0.0],
            meshlet_id: 6,
            visible: true,
        },
        Candidate {
            col: 0,
            row: 1,
            rgb: [1.0, 0.0, 1.0],
            meshlet_id: 7,
            visible: false,
        },
        Candidate {
            col: 1,
            row: 1,
            rgb: [0.0, 1.0, 0.5],
            meshlet_id: 9,
            visible: true,
        },
        Candidate {
            col: 2,
            row: 1,
            rgb: [0.5, 0.25, 1.0],
            meshlet_id: 11,
            visible: false,
        },
        Candidate {
            col: 3,
            row: 1,
            rgb: [1.0, 0.5, 0.25],
            meshlet_id: 14,
            visible: true,
        },
    ];

    let mut cb_bytes = Vec::with_capacity(512);
    for cand in &candidates {
        let x0 = -1.0f32 + 0.5 * cand.col as f32;
        let x1 = x0 + 0.5;
        let (y0, y1) = if cand.row == 0 {
            (0.0f32, 1.0f32)
        } else {
            (-1.0f32, 0.0f32)
        };
        for f in [x0, y0, x1, y1] {
            cb_bytes.extend_from_slice(&f.to_le_bytes());
        }
    }
    for cand in &candidates {
        for f in [cand.rgb[0], cand.rgb[1], cand.rgb[2], 1.0f32] {
            cb_bytes.extend_from_slice(&f.to_le_bytes());
        }
    }
    for cand in &candidates {
        let vis = u32::from(cand.visible);
        for u in [cand.meshlet_id, vis, 0u32, 0u32] {
            cb_bytes.extend_from_slice(&u.to_le_bytes());
        }
    }
    cb_bytes.resize(512, 0);

    let rt_id = 739_001u64;
    let cb_id = 739_002u64;
    let rb_id = 739_003u64;
    let pso_id = 739_101u64;

    let pso = base_gfx_pso(
        pso_id,
        Vec::new(),
        Some(as_spv),
        Some(ms_spv),
        Some(ps_spv),
        all_binds,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );

    let clear_rgba = [16.0f32 / 255.0, 24.0 / 255.0, 48.0 / 255.0, 1.0];
    let clear_u8 = [16u8, 24, 48, 255];

    let resources = vec![
        make_tex2d_spec(rt_id, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(cb_id, 512, true, false),
        make_buffer_spec(rb_id, rb_size, false, true),
    ];

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_rgba,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::DispatchMesh {
            pso_id,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: as_cb_binding,
                kind: 0,
                stages: SHADER_STAGE_TASK_BIT_EXT
                    | SHADER_STAGE_MESH_BIT_EXT
                    | SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: cb_id,
                    offset: 0,
                    size: 512,
                },
            }],
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            rt_id,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: rt_id,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[(cb_id, cb_bytes.as_slice())],
            &[(rb_id, rb_size as usize)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("entry739 AS->MS->PS execute_batch");

    let rb = find_rb(&res.readback_buffers, rb_id);
    let mut surviving_px = 0u32;
    let mut culled_px = 0u32;

    for y in 0..H {
        let row = y / 32;
        for x in 0..W {
            let col = x / 16;
            let idx = (row * 4 + col) as usize;
            let cand = &candidates[idx];
            let got = read_rgba8(rb, pitch as usize, x, y);
            if cand.visible {
                let exp = [
                    (cand.rgb[0] * 255.0).round() as u8,
                    (cand.rgb[1] * 255.0).round() as u8,
                    (cand.rgb[2] * 255.0).round() as u8,
                    (((cand.meshlet_id + 1) as f32 / 16.0) * 255.0).round() as u8,
                ];
                assert_rgba8_near(
                    got,
                    exp,
                    1,
                    &format!(
                        "surviving meshlet idx={idx} id={} at ({x},{y}) on {}",
                        cand.meshlet_id, caps.device_name
                    ),
                );
                surviving_px += 1;
            } else {
                assert_rgba8_near(
                    got,
                    clear_u8,
                    0,
                    &format!(
                        "culled meshlet idx={idx} at ({x},{y}) on {}",
                        caps.device_name
                    ),
                );
                culled_px += 1;
            }
        }
    }

    assert_eq!(
        surviving_px,
        5 * 16 * 32,
        "expected 5 surviving 16x32 tiles"
    );
    assert_eq!(culled_px, 3 * 16 * 32, "expected 3 culled 16x32 tiles");
    eprintln!(
        "[entry739 PASS] as_ms_ps_culling ({}): surviving_px={surviving_px} culled_px={culled_px} (4096/4096 verified)",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &[rt_id, cb_id, rb_id], "as_ms_ps_culling");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: D32_FLOAT_S8X24_UINT + Two-Sided Stencil + Dynamic OMSetStencilRef +
//         Selective ClearDsv (Depth-Only / Stencil-Only) + PS SV_Depth Export
// ============================================================================

#[test]
fn entry739_d32s8_two_sided_stencil_selective_clear_and_sv_depth() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("d32s8_stencil_svdepth") else {
        return;
    };

    // Vertex shader generates a quad from cbuffer (bounds + z + winding).
    // winding = 0 -> front-facing (CW in screen space with front_ccw=false)
    // winding = 1 -> back-facing  (CCW in screen space with front_ccw=false)
    // Note: Vulkan viewport Y-flip maps NDC (+1) to screen top (y=0), so in NDC:
    //   (-1, +1) is top-left, (+1, +1) is top-right, (+1, -1) is bottom-right, (-1, -1) is bottom-left.
    //   Screen-space CW triangle: TL -> TR -> BR -> (-1,+1) -> (+1,+1) -> (+1,-1).
    let quad_vs_hlsl = r#"
        cbuffer QuadCB : register(b0) {
            float4 u_bounds; // x0, y0, x1, y1 in NDC
            float4 u_color;
            float u_z;
            uint u_backface;
            uint2 u_pad;
        };

        struct VsOut {
            float4 pos : SV_Position;
            float4 color : COLOR0;
        };

        VsOut main(uint vid : SV_VertexID) {
            // 6 vertices = 2 triangles.
            // Front-facing (CW in screen space):
            //   tri0: TL(x0,y1), TR(x1,y1), BR(x1,y0)
            //   tri1: TL(x0,y1), BR(x1,y0), BL(x0,y0)
            // Back-facing (CCW in screen space): swap vertices 1 and 2 of each triangle.
            uint idx = vid;
            if (u_backface != 0u) {
                if (vid == 1u) idx = 2u;
                else if (vid == 2u) idx = 1u;
                else if (vid == 4u) idx = 5u;
                else if (vid == 5u) idx = 4u;
            }
            float2 p;
            if (idx == 0u || idx == 3u) p = float2(u_bounds.x, u_bounds.w);      // TL
            else if (idx == 1u) p = float2(u_bounds.z, u_bounds.w);              // TR
            else if (idx == 2u || idx == 4u) p = float2(u_bounds.z, u_bounds.y); // BR
            else p = float2(u_bounds.x, u_bounds.y);                             // BL

            VsOut o;
            o.pos = float4(p.x, p.y, u_z, 1.0f);
            o.color = u_color;
            return o;
        }
    "#;

    let color_ps_hlsl = r#"
        struct PsIn {
            float4 pos : SV_Position;
            float4 color : COLOR0;
        };

        float4 main(PsIn i) : SV_Target0 {
            return i.color;
        }
    "#;

    // Pixel shader exporting SV_Depth:
    //   left half (x < 32):  outDepth = 0.25 (passes LESS against 0.8 and writes 0.25)
    //   right half (x >= 32): outDepth = 0.95 (fails LESS against 0.8, leaving 0.8 intact)
    let sv_depth_ps_hlsl = r#"
        struct PsIn {
            float4 pos : SV_Position;
            float4 color : COLOR0;
        };

        struct PsOut {
            float4 color : SV_Target0;
            float depth : SV_Depth;
        };

        PsOut main(PsIn i) {
            PsOut o;
            o.color = i.color;
            o.depth = (i.pos.x < 32.0f) ? 0.25f : 0.95f;
            return o;
        }
    "#;

    let (vs_spv, vs_binds) = compile_hlsl_stage(
        "entry739_quad_vs.hlsl",
        quad_vs_hlsl,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_color_spv, _) = compile_hlsl_stage(
        "entry739_color_ps.hlsl",
        color_ps_hlsl,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_depth_spv, _) = compile_hlsl_stage(
        "entry739_svdepth_ps.hlsl",
        sv_depth_ps_hlsl,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let vs_cb_binding = find_binding(&vs_binds, 0, 0);

    const W: u32 = 64;
    const H: u32 = 64;
    let pitch = aligned_pitch(W * 4);
    let rb_size = u64::from(pitch * H);

    // Helper to pack QuadCB (48 bytes -> 256-byte aligned UBO)
    let pack_quad_cb = |bounds: [f32; 4], color: [f32; 4], z: f32, backface: u32| -> Vec<u8> {
        let mut out = Vec::with_capacity(256);
        for f in bounds {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for f in color {
            out.extend_from_slice(&f.to_le_bytes());
        }
        out.extend_from_slice(&z.to_le_bytes());
        out.extend_from_slice(&backface.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.resize(256, 0);
        out
    };

    // PSO 1: Two-sided stencil (FrontFace = INCR_SAT, BackFace = DECR_SAT), depth write ON.
    let mut pso_incr_decr = base_gfx_pso(
        739_201,
        vs_spv.clone(),
        None,
        None,
        Some(ps_color_spv.clone()),
        vs_binds.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
    );
    pso_incr_decr.depth_enable = true;
    pso_incr_decr.depth_write = true;
    pso_incr_decr.depth_func = D3D12_COMPARISON_FUNC_LESS_EQUAL;
    pso_incr_decr.stencil_enable = true;
    pso_incr_decr.front_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_INCR_SAT,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    };
    pso_incr_decr.back_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_DECR_SAT,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    };

    // PSO 2: Two-sided stencil (FrontFace = INCR_SAT, BackFace = REPLACE), depth write ON.
    let mut pso_incr_repl = pso_incr_decr.clone();
    pso_incr_repl.id = 739_202;
    pso_incr_repl.back_stencil.pass_op = D3D12_STENCIL_OP_REPLACE;

    // PSO 3: Stencil EQUAL test (depth test OFF), used to visualize stencil with dynamic SetStencilRef.
    let mut pso_stencil_eq = base_gfx_pso(
        739_203,
        vs_spv.clone(),
        None,
        None,
        Some(ps_color_spv.clone()),
        vs_binds.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
    );
    pso_stencil_eq.stencil_enable = true;
    pso_stencil_eq.stencil_write_mask = 0;
    pso_stencil_eq.front_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_EQUAL,
    };
    pso_stencil_eq.back_stencil = pso_stencil_eq.front_stencil;

    // PSO 4: PS SV_Depth export with depth LESS + depth write ON, stencil OFF.
    let mut pso_sv_depth = base_gfx_pso(
        739_204,
        vs_spv.clone(),
        None,
        None,
        Some(ps_depth_spv),
        vs_binds.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
    );
    pso_sv_depth.depth_enable = true;
    pso_sv_depth.depth_write = true;
    pso_sv_depth.depth_func = D3D12_COMPARISON_FUNC_LESS;

    // PSO 5: Depth LESS + Stencil EQUAL (both read-only).
    let mut pso_depth_less_stencil_eq = pso_stencil_eq.clone();
    pso_depth_less_stencil_eq.id = 739_205;
    pso_depth_less_stencil_eq.depth_enable = true;
    pso_depth_less_stencil_eq.depth_write = false;
    pso_depth_less_stencil_eq.depth_func = D3D12_COMPARISON_FUNC_LESS;

    // PSO 6: Depth GREATER + Stencil EQUAL (both read-only).
    let mut pso_depth_greater_stencil_eq = pso_depth_less_stencil_eq.clone();
    pso_depth_greater_stencil_eq.id = 739_206;
    pso_depth_greater_stencil_eq.depth_func = D3D12_COMPARISON_FUNC_GREATER;

    let dsv_id = 739_210u64;
    let rt1_id = 739_211u64;
    let rt2_id = 739_212u64;
    let rt3_id = 739_213u64;
    let rb1_id = 739_214u64;
    let rb2_id = 739_215u64;
    let rb3_id = 739_216u64;

    // Inline upload CBs for each draw (packed into one 4096-byte UBO at 256-byte offsets).
    let cb_id = 739_217u64;
    let cb_entries: Vec<Vec<u8>> = vec![
        // 0: Top-left front-facing quad (NDC x[-1,0], y[0,1], z=0.5)
        pack_quad_cb([-1.0, 0.0, 0.0, 1.0], [0.2, 0.2, 0.2, 1.0], 0.5, 0),
        // 1: Top-right back-facing quad (NDC x[0,1], y[0,1], z=0.5)
        pack_quad_cb([0.0, 0.0, 1.0, 1.0], [0.2, 0.2, 0.2, 1.0], 0.5, 1),
        // 2: Bottom-left front-facing quad (NDC x[-1,0], y[-1,0], z=0.5)
        pack_quad_cb([-1.0, -1.0, 0.0, 0.0], [0.2, 0.2, 0.2, 1.0], 0.5, 0),
        // 3: Bottom-right back-facing quad (NDC x[0,1], y[-1,0], z=0.5)
        pack_quad_cb([0.0, -1.0, 1.0, 0.0], [0.2, 0.2, 0.2, 1.0], 0.5, 1),
        // 4: Fullscreen Red (for ref 0x0C)
        pack_quad_cb([-1.0, -1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0], 0.5, 0),
        // 5: Fullscreen Green (for ref 0x07)
        pack_quad_cb([-1.0, -1.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0], 0.5, 0),
        // 6: Fullscreen Blue (for ref 0x0B)
        pack_quad_cb([-1.0, -1.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0], 0.5, 0),
        // 7: Fullscreen Yellow (for ref 0x2A)
        pack_quad_cb([-1.0, -1.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0], 0.5, 0),
        // 8: Fullscreen for PS SV_Depth export (VS z=0.9, overridden by PS outDepth=0.25/0.95)
        pack_quad_cb([-1.0, -1.0, 1.0, 1.0], [0.5, 0.5, 0.5, 1.0], 0.9, 0),
        // 9: Fullscreen z=0.5 Cyan (passes LESS on right depth=0.8, stencil 0x07)
        pack_quad_cb([-1.0, -1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0], 0.5, 0),
        // 10: Fullscreen z=0.5 Magenta (passes LESS on right depth=0.8, stencil 0x2A)
        pack_quad_cb([-1.0, -1.0, 1.0, 1.0], [1.0, 0.0, 1.0, 1.0], 0.5, 0),
        // 11: Fullscreen z=0.1 White (passes LESS on left depth=0.25, stencil 0x0C)
        pack_quad_cb([-1.0, -1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], 0.1, 0),
        // 12: Fullscreen z=0.1 Orange (passes LESS on left depth=0.25, stencil 0x0B)
        pack_quad_cb([-1.0, -1.0, 1.0, 1.0], [1.0, 0.5, 0.0, 1.0], 0.1, 0),
        // 13: Fullscreen z=0.5 Teal (stage 3: LESS against 0.8 on right, stencil 0x55)
        pack_quad_cb(
            [-1.0, -1.0, 1.0, 1.0],
            [64.0 / 255.0, 200.0 / 255.0, 128.0 / 255.0, 1.0],
            0.5,
            0,
        ),
        // 14: Fullscreen z=0.3 Rose (stage 3: GREATER against 0.25 on left, stencil 0x55)
        pack_quad_cb(
            [-1.0, -1.0, 1.0, 1.0],
            [200.0 / 255.0, 64.0 / 255.0, 128.0 / 255.0, 1.0],
            0.3,
            0,
        ),
    ];
    let mut cb_blob = Vec::with_capacity(cb_entries.len() * 256);
    for entry in &cb_entries {
        cb_blob.extend_from_slice(entry);
    }

    let draw_cb = |pso_id: u64, cb_index: u64| -> D3d12ExecCommand {
        D3d12ExecCommand::DrawInstanced {
            pso_id,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: vs_cb_binding,
                kind: 0,
                stages: SHADER_STAGE_VERTEX_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: cb_id,
                    offset: cb_index * 256,
                    size: 256,
                },
            }],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        }
    };

    let resources = vec![
        make_tex2d_spec(dsv_id, W, H, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, true, false),
        make_tex2d_spec(rt1_id, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(rt2_id, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(rt3_id, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(rb1_id, rb_size, false, true),
        make_buffer_spec(rb2_id, rb_size, false, true),
        make_buffer_spec(rb3_id, rb_size, false, true),
        make_buffer_spec(cb_id, cb_blob.len() as u64, true, false),
    ];

    let cmds = vec![
        // --- Stage 1: Two-sided stencil ops + dynamic OMSetStencilRef ---
        D3d12ExecCommand::ClearDsv {
            resource_id: dsv_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL,
            depth: 1.0,
            stencil: 10,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: rt1_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rt1_id, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(dsv_id, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        // Top-left front-facing x2: 10 -> 12 (0x0C)
        draw_cb(739_201, 0),
        draw_cb(739_201, 0),
        // Top-right back-facing x3: 10 -> 7 (0x07)
        draw_cb(739_201, 1),
        draw_cb(739_201, 1),
        draw_cb(739_201, 1),
        // Bottom-left front-facing x1: 10 -> 11 (0x0B), Bottom-right back-facing x1: REPLACE -> 0x2A
        D3d12ExecCommand::SetStencilRef(0x2A),
        draw_cb(739_202, 2),
        draw_cb(739_202, 3),
        // Clear RT1 and read out all 4 quadrants using dynamic SetStencilRef switching in one pass
        D3d12ExecCommand::ClearRtv {
            resource_id: rt1_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rt1_id, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(dsv_id, 0)),
        },
        D3d12ExecCommand::SetStencilRef(0x0C),
        draw_cb(739_203, 4),
        D3d12ExecCommand::SetStencilRef(0x07),
        draw_cb(739_203, 5),
        D3d12ExecCommand::SetStencilRef(0x0B),
        draw_cb(739_203, 6),
        D3d12ExecCommand::SetStencilRef(0x2A),
        draw_cb(739_203, 7),
        barrier_cmd(
            rt1_id,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb1_id,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: rt1_id,
            src_mip: 0,
            src_array_slice: 0,
        },
        // --- Stage 2: Depth-only ClearDsv (preserving stencil) + PS SV_Depth export ---
        D3d12ExecCommand::ClearDsv {
            resource_id: dsv_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 0.8,
            stencil: 0xFF, // MUST be ignored by depth-only clear
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: rt2_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rt2_id, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(dsv_id, 0)),
        },
        // Export SV_Depth = 0.25 on left (< 0.8, passes & writes 0.25), 0.95 on right (fails, stays 0.8)
        draw_cb(739_204, 8),
        // Clear RT2 and test BOTH exported depth AND preserved stencil
        D3d12ExecCommand::ClearRtv {
            resource_id: rt2_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rt2_id, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(dsv_id, 0)),
        },
        D3d12ExecCommand::SetStencilRef(0x07),
        draw_cb(739_205, 9), // z=0.5 < 0.8 -> Top-right Cyan
        D3d12ExecCommand::SetStencilRef(0x2A),
        draw_cb(739_205, 10), // z=0.5 < 0.8 -> Bottom-right Magenta
        D3d12ExecCommand::SetStencilRef(0x0C),
        draw_cb(739_205, 11), // z=0.1 < 0.25 -> Top-left White
        D3d12ExecCommand::SetStencilRef(0x0B),
        draw_cb(739_205, 12), // z=0.1 < 0.25 -> Bottom-left Orange
        barrier_cmd(
            rt2_id,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb2_id,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: rt2_id,
            src_mip: 0,
            src_array_slice: 0,
        },
        // --- Stage 3: Stencil-only ClearDsv (preserving depth 0.25 / 0.8) ---
        D3d12ExecCommand::ClearDsv {
            resource_id: dsv_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_STENCIL,
            depth: 0.0, // MUST be ignored by stencil-only clear
            stencil: 0x55,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: rt3_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rt3_id, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(dsv_id, 0)),
        },
        D3d12ExecCommand::SetStencilRef(0x55),
        // z=0.5 with LESS: passes ONLY on right half (depth=0.8) -> Teal [64, 200, 128, 255]
        draw_cb(739_205, 13),
        // z=0.3 with GREATER: passes ONLY on left half (depth=0.25) -> Rose [200, 64, 128, 255]
        draw_cb(739_206, 14),
        barrier_cmd(
            dsv_id,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        ),
        barrier_cmd(
            rt3_id,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb3_id,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: rt3_id,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let psos = vec![
        pso_incr_decr,
        pso_incr_repl,
        pso_stencil_eq,
        pso_sv_depth,
        pso_depth_less_stencil_eq,
        pso_depth_greater_stencil_eq,
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[(cb_id, cb_blob.as_slice())],
            &[
                (rb1_id, rb_size as usize),
                (rb2_id, rb_size as usize),
                (rb3_id, rb_size as usize),
            ],
            &psos,
            &[],
            &cmds,
            None,
        )
        .expect("entry739 D32S8 two-sided stencil + selective clear + SV_Depth batch");

    let rb1 = find_rb(&res.readback_buffers, rb1_id);
    let rb2 = find_rb(&res.readback_buffers, rb2_id);
    let rb3 = find_rb(&res.readback_buffers, rb3_id);

    for y in 0..H {
        let bottom = y >= 32;
        for x in 0..W {
            let right = x >= 32;

            // Stage 1: Two-sided stencil + dynamic SetStencilRef
            let exp1 = match (right, bottom) {
                (false, false) => [255, 0, 0, 255], // TL: Front INCR_SAT x2 = 0x0C
                (true, false) => [0, 255, 0, 255],  // TR: Back DECR_SAT x3  = 0x07
                (false, true) => [0, 0, 255, 255],  // BL: Front INCR_SAT x1 = 0x0B
                (true, true) => [255, 255, 0, 255], // BR: Back REPLACE      = 0x2A
            };
            assert_rgba8_near(
                read_rgba8(rb1, pitch as usize, x, y),
                exp1,
                0,
                &format!("stage1 stencil at ({x},{y}) on {}", caps.device_name),
            );

            // Stage 2: Depth-only clear (preserving stencil) + PS SV_Depth export
            let exp2 = match (right, bottom) {
                (false, false) => [255, 255, 255, 255], // TL: depth=0.25, stencil=0x0C
                (true, false) => [0, 255, 255, 255],    // TR: depth=0.80, stencil=0x07
                (false, true) => [255, 128, 0, 255],    // BL: depth=0.25, stencil=0x0B
                (true, true) => [255, 0, 255, 255],     // BR: depth=0.80, stencil=0x2A
            };
            assert_rgba8_near(
                read_rgba8(rb2, pitch as usize, x, y),
                exp2,
                1,
                &format!(
                    "stage2 depth-only clear + SV_Depth at ({x},{y}) on {}",
                    caps.device_name
                ),
            );

            // Stage 3: Stencil-only clear to 0x55 (preserving depth 0.25 left / 0.80 right)
            let exp3 = if right {
                [64, 200, 128, 255]
            } else {
                [200, 64, 128, 255]
            };
            assert_rgba8_near(
                read_rgba8(rb3, pitch as usize, x, y),
                exp3,
                1,
                &format!(
                    "stage3 stencil-only clear at ({x},{y}) on {}",
                    caps.device_name
                ),
            );
        }
    }

    eprintln!(
        "[entry739 PASS] d32s8_stencil_svdepth ({}): stage1=4096/4096 stage2=4096/4096 stage3=4096/4096 exact",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            dsv_id, rt1_id, rt2_id, rt3_id, rb1_id, rb2_id, rb3_id, cb_id,
        ],
        "d32s8_stencil_svdepth",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: GPU ClearUnorderedAccessViewUint/Float (Buffer, Texture2D,
//         Texture2DArray) + Texture1D / Texture1DArray SRV & UAV Read-Write
// ============================================================================

#[test]
fn entry739_uav_clear_uint_float_and_tex1d_1darray_srv_uav() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("uavclear_and_tex1d") else {
        return;
    };

    // Compute shader reads cleared RWTexture1D<float4> (u0) and RWTexture1DArray<float4> (u1),
    // verifies the cleared sentinel values by adding deterministic LUT offsets to them, and
    // writes the updated 1D LUT & 4-slice 1DArray back in-place (testing UAV read-write on both).
    let cs_1d_hlsl = r#"
        RWTexture1D<float4> g_lut1d : register(u0);
        RWTexture1DArray<float4> g_lut1d_arr : register(u1);

        [numthreads(16, 1, 1)]
        void main(uint3 dtid : SV_DispatchThreadID) {
            uint x = dtid.x;
            // Read cleared base from RWTexture1D (cleared to (0.125, 0.25, 0.5, 1.0))
            float4 base1d = g_lut1d[x];
            g_lut1d[x] = base1d + float4(float(x) * 0.0625f, float(15u - x) * 0.0625f, 0.25f, 0.0f);

            // Read-modify-write all 4 slices of RWTexture1DArray
            for (uint s = 0u; s < 4u; ++s) {
                float4 base_arr = g_lut1d_arr[uint2(x, s)];
                g_lut1d_arr[uint2(x, s)] = base_arr + float4(float(x) * 0.1f, float(s) * 0.5f, float(x + s), 1.0f);
            }
        }
    "#;

    let fs_vs_hlsl = r#"
        struct VsOut {
            float4 pos : SV_Position;
        };

        VsOut main(uint vid : SV_VertexID) {
            float2 p = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
            VsOut o;
            o.pos = float4(p, 0.0f, 1.0f);
            return o;
        }
    "#;

    // Pixel shader samples Texture1D on top half (y < 16) and Texture1DArray on bottom half (y >= 16).
    let sample_1d_ps_hlsl = r#"
        Texture1D<float4> t_lut1d : register(t0);
        Texture1DArray<float4> t_lut1d_arr : register(t1);
        SamplerState s_point : register(s0);

        struct PsIn {
            float4 pos : SV_Position;
        };

        float4 main(PsIn i) : SV_Target0 {
            int ix = int(floor(i.pos.x));
            int iy = int(floor(i.pos.y));
            int bucket = ix / 4; // 0..15 across 64px width
            float u = (float(bucket) + 0.5f) / 16.0f;
            if (iy < 16) {
                return t_lut1d.SampleLevel(s_point, u, 0.0f);
            } else {
                int slice = (iy - 16) / 4; // 0..3 across bottom 16px
                return t_lut1d_arr.SampleLevel(s_point, float2(u, float(slice)), 0.0f);
            }
        }
    "#;

    let (cs_spv, cs_binds) = compile_hlsl_stage(
        "entry739_1d_rw_cs.hlsl",
        cs_1d_hlsl,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, _) = compile_hlsl_stage(
        "entry739_fs_vs.hlsl",
        fs_vs_hlsl,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_binds) = compile_hlsl_stage(
        "entry739_1d_sample_ps.hlsl",
        sample_1d_ps_hlsl,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_u0 = find_binding(&cs_binds, 10, 0);
    let cs_u1 = find_binding(&cs_binds, 10, 1);
    let ps_t0 = find_binding(&ps_binds, 1, 0);
    let ps_t1 = find_binding(&ps_binds, 1, 1);
    let ps_s0 = find_binding(&ps_binds, 3, 0);

    let cs_pso = D3d12ExecComputePsoSpec {
        id: 739_301,
        cs_spirv: cs_spv,
        bindings: cs_binds,
    };
    let gfx_pso = base_gfx_pso(
        739_302,
        vs_spv,
        None,
        None,
        Some(ps_spv),
        ps_binds,
        DXGI_FORMAT_R32G32B32A32_FLOAT,
        0,
    );

    // Resource IDs
    let buf_u32_id = 739_310u64;
    let buf_u32_rb = 739_311u64;
    let buf_f32_id = 739_312u64;
    let buf_f32_rb = 739_313u64;

    let tex2d_u32_id = 739_314u64;
    let tex2d_u32_rb = 739_315u64;
    let tex2d_f32_id = 739_316u64;
    let tex2d_f32_rb = 739_317u64;

    let tex2darr_u32_id = 739_318u64;
    let tex2darr_u32_rb = 739_319u64;
    let tex2darr_f32_id = 739_320u64;
    let tex2darr_f32_rb = 739_321u64;

    let tex1d_id = 739_322u64;
    let tex1darr_id = 739_323u64;
    let rt_1d_id = 739_324u64;
    let rt_1d_rb = 739_325u64;

    // Dimensions & pitches
    const BUF_BYTES: u64 = 256;
    const T2_W: u32 = 16;
    const T2_H: u32 = 16;
    let t2_pitch = aligned_pitch(T2_W * 16);
    let t2_rb_bytes = u64::from(t2_pitch * T2_H);

    const TA_W: u32 = 8;
    const TA_H: u32 = 8;
    const TA_SLICES: u32 = 4;
    let ta_pitch = aligned_pitch(TA_W * 16);
    let ta_slice_bytes = u64::from(ta_pitch * TA_H);
    let ta_rb_bytes = ta_slice_bytes * u64::from(TA_SLICES);

    const RT_W: u32 = 64;
    const RT_H: u32 = 32;
    let rt_pitch = aligned_pitch(RT_W * 16);
    let rt_rb_bytes = u64::from(rt_pitch * RT_H);

    // Clear patterns
    let u32_uniform_word: u32 = 0xDEAD_BEEF;
    let u32_vec4_pat: [u32; 4] = [0x1111_2222, 0x3333_4444, 0x5555_6666, 0x7777_8888];
    let mut u32_vec4_bytes = Vec::with_capacity(16);
    for w in u32_vec4_pat {
        u32_vec4_bytes.extend_from_slice(&w.to_le_bytes());
    }

    let f32_vec4_pat: [f32; 4] = [0.25, -1.5, 3.75, 42.0];
    let mut f32_vec4_bytes = Vec::with_capacity(16);
    for f in f32_vec4_pat {
        f32_vec4_bytes.extend_from_slice(&f.to_le_bytes());
    }

    let t2_u_full: [u32; 4] = [101, 202, 303, 404];
    let t2_u_sub: [u32; 4] = [901, 902, 903, 904];
    let t2_f_full: [f32; 4] = [0.25, 0.5, 0.75, 1.0];
    let t2_f_sub: [f32; 4] = [2.5, -1.25, 0.125, 8.0];

    let ta_u_slice_vals: [[u32; 4]; 4] = [
        [10, 20, 30, 40],
        [50, 60, 70, 80],
        [90, 100, 110, 120],
        [130, 140, 150, 160],
    ];
    let ta_u_sub: [u32; 4] = [777, 888, 999, 1111];

    let ta_f_slice_vals: [[f32; 4]; 4] = [
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [-1.0, -2.0, -3.0, -4.0],
        [0.5, 1.5, 2.5, 3.5],
    ];
    let ta_f_sub: [f32; 4] = [9.25, -4.5, 16.0, 0.75];

    let tex1d_clear: [f32; 4] = [0.125, 0.25, 0.5, 1.0];
    let tex1darr_clears: [[f32; 4]; 4] = [
        [0.5, 0.0, 10.0, 0.0],
        [1.0, 0.25, 20.0, 0.0],
        [1.5, 0.5, 30.0, 0.0],
        [2.0, 0.75, 40.0, 0.0],
    ];

    let f4_bits = |v: [f32; 4]| {
        [
            v[0].to_bits(),
            v[1].to_bits(),
            v[2].to_bits(),
            v[3].to_bits(),
        ]
    };

    let resources = vec![
        make_buffer_spec(buf_u32_id, BUF_BYTES, false, false),
        make_buffer_spec(buf_u32_rb, BUF_BYTES, false, true),
        make_buffer_spec(buf_f32_id, BUF_BYTES, false, false),
        make_buffer_spec(buf_f32_rb, BUF_BYTES, false, true),
        make_tex2d_spec(
            tex2d_u32_id,
            T2_W,
            T2_H,
            DXGI_FORMAT_R32G32B32A32_UINT,
            false,
            false,
        ),
        make_buffer_spec(tex2d_u32_rb, t2_rb_bytes, false, true),
        make_tex2d_spec(
            tex2d_f32_id,
            T2_W,
            T2_H,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            false,
        ),
        make_buffer_spec(tex2d_f32_rb, t2_rb_bytes, false, true),
        make_tex_spec(
            tex2darr_u32_id,
            3,
            TA_W,
            TA_H,
            TA_SLICES,
            DXGI_FORMAT_R32G32B32A32_UINT,
            false,
            false,
        ),
        make_buffer_spec(tex2darr_u32_rb, ta_rb_bytes, false, true),
        make_tex_spec(
            tex2darr_f32_id,
            3,
            TA_W,
            TA_H,
            TA_SLICES,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            false,
        ),
        make_buffer_spec(tex2darr_f32_rb, ta_rb_bytes, false, true),
        make_tex_spec(
            tex1d_id,
            2,
            16,
            1,
            1,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            false,
        ),
        make_tex_spec(
            tex1darr_id,
            2,
            16,
            1,
            4,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            rt_1d_id,
            RT_W,
            RT_H,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            true,
        ),
        make_buffer_spec(rt_1d_rb, rt_rb_bytes, false, true),
    ];

    let mut cmds = vec![
        // 1. Buffer UAV clears (uint uniform + uint4 non-uniform + float4)
        D3d12ExecCommand::FillBuffer {
            dst_id: buf_u32_id,
            dst_offset: 0,
            num_bytes: 128,
            pattern: u32_uniform_word.to_le_bytes().to_vec(),
        },
        D3d12ExecCommand::FillBuffer {
            dst_id: buf_u32_id,
            dst_offset: 128,
            num_bytes: 128,
            pattern: u32_vec4_bytes,
        },
        D3d12ExecCommand::FillBuffer {
            dst_id: buf_f32_id,
            dst_offset: 0,
            num_bytes: BUF_BYTES,
            pattern: f32_vec4_bytes,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: buf_u32_rb,
            dst_offset: 0,
            src_id: buf_u32_id,
            src_offset: 0,
            num_bytes: BUF_BYTES,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: buf_f32_rb,
            dst_offset: 0,
            src_id: buf_f32_id,
            src_offset: 0,
            num_bytes: BUF_BYTES,
        },
        // 2. Texture2D UAV clears (uint full + sub-box, float full + sub-box)
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: tex2d_u32_id,
            mip_slice: 0,
            array_slice: 0,
            color_bits: t2_u_full,
            dst_box: None,
        },
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: tex2d_u32_id,
            mip_slice: 0,
            array_slice: 0,
            color_bits: t2_u_sub,
            dst_box: Some([4, 4, 0, 8, 8, 1]),
        },
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: tex2d_f32_id,
            mip_slice: 0,
            array_slice: 0,
            color_bits: f4_bits(t2_f_full),
            dst_box: None,
        },
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: tex2d_f32_id,
            mip_slice: 0,
            array_slice: 0,
            color_bits: f4_bits(t2_f_sub),
            dst_box: Some([2, 6, 0, 10, 4, 1]),
        },
        barrier_cmd(
            tex2d_u32_id,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            tex2d_f32_id,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: tex2d_u32_rb,
            dst_offset: 0,
            row_pitch: t2_pitch,
            width: T2_W,
            height: T2_H,
            src_tex_id: tex2d_u32_id,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: tex2d_f32_rb,
            dst_offset: 0,
            row_pitch: t2_pitch,
            width: T2_W,
            height: T2_H,
            src_tex_id: tex2d_f32_id,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    // 3. Texture2DArray UAV clears (4 slices uint + 4 slices float, plus sub-box overrides)
    for s in 0..TA_SLICES {
        cmds.push(D3d12ExecCommand::ClearTextureRegion {
            dst_id: tex2darr_u32_id,
            mip_slice: 0,
            array_slice: s,
            color_bits: ta_u_slice_vals[s as usize],
            dst_box: None,
        });
        cmds.push(D3d12ExecCommand::ClearTextureRegion {
            dst_id: tex2darr_f32_id,
            mip_slice: 0,
            array_slice: s,
            color_bits: f4_bits(ta_f_slice_vals[s as usize]),
            dst_box: None,
        });
    }
    cmds.push(D3d12ExecCommand::ClearTextureRegion {
        dst_id: tex2darr_u32_id,
        mip_slice: 0,
        array_slice: 3,
        color_bits: ta_u_sub,
        dst_box: Some([1, 2, 0, 4, 3, 1]),
    });
    cmds.push(D3d12ExecCommand::ClearTextureRegion {
        dst_id: tex2darr_f32_id,
        mip_slice: 0,
        array_slice: 2,
        color_bits: f4_bits(ta_f_sub),
        dst_box: Some([2, 2, 0, 4, 4, 1]),
    });
    cmds.push(barrier_cmd(
        tex2darr_u32_id,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(barrier_cmd(
        tex2darr_f32_id,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    for s in 0..TA_SLICES {
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: tex2darr_u32_rb,
            dst_offset: u64::from(s) * ta_slice_bytes,
            row_pitch: ta_pitch,
            width: TA_W,
            height: TA_H,
            src_tex_id: tex2darr_u32_id,
            src_mip: 0,
            src_array_slice: s,
        });
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: tex2darr_f32_rb,
            dst_offset: u64::from(s) * ta_slice_bytes,
            row_pitch: ta_pitch,
            width: TA_W,
            height: TA_H,
            src_tex_id: tex2darr_f32_id,
            src_mip: 0,
            src_array_slice: s,
        });
    }

    // 4. Texture1D + Texture1DArray UAV clear -> Compute RWTexture1D/1DArray RMW -> PS SRV sample
    cmds.push(D3d12ExecCommand::ClearTextureRegion {
        dst_id: tex1d_id,
        mip_slice: 0,
        array_slice: 0,
        color_bits: f4_bits(tex1d_clear),
        dst_box: None,
    });
    for (s, clear_val) in tex1darr_clears.iter().enumerate() {
        cmds.push(D3d12ExecCommand::ClearTextureRegion {
            dst_id: tex1darr_id,
            mip_slice: 0,
            array_slice: s as u32,
            color_bits: f4_bits(*clear_val),
            dst_box: None,
        });
    }
    cmds.push(barrier_cmd(
        tex1d_id,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    ));
    cmds.push(barrier_cmd(
        tex1darr_id,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    ));
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: cs_pso.id,
        bindings: vec![
            D3d12ExecBoundSlot {
                spirv_binding: cs_u0,
                kind: 10,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: tex1d_id,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    view_dimension: D3D12_UAV_DIMENSION_TEXTURE1D,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: cs_u1,
                kind: 10,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: tex1darr_id,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 4,
                    view_dimension: D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
                },
            },
        ],
        x: 1,
        y: 1,
        z: 1,
    });
    cmds.push(barrier_cmd(
        tex1d_id,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    ));
    cmds.push(barrier_cmd(
        tex1darr_id,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    ));
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: rt_1d_id,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 0.0, 0.0, 0.0],
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(rt_1d_id, 0)],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0,
        0.0,
        RT_W as f32,
        RT_H as f32,
        0.0,
        1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0,
        0,
        RT_W as i32,
        RT_H as i32,
    ]]));
    cmds.push(D3d12ExecCommand::SetTopology(
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
    ));
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: gfx_pso.id,
        bindings: vec![
            D3d12ExecBoundSlot {
                spirv_binding: ps_t0,
                kind: 1,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::TextureSrv {
                    resource_id: tex1d_id,
                    most_detailed_mip: 0,
                    mip_levels: 1,
                    dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                    view_dimension: D3D12_SRV_DIMENSION_TEXTURE1D,
                    shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    first_array_slice: 0,
                    array_size: 1,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: ps_t1,
                kind: 1,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::TextureSrv {
                    resource_id: tex1darr_id,
                    most_detailed_mip: 0,
                    mip_levels: 1,
                    dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                    view_dimension: D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
                    shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    first_array_slice: 0,
                    array_size: 4,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: ps_s0,
                kind: 3,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: point_clamp_sampler(),
            },
        ],
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    cmds.push(barrier_cmd(
        rt_1d_id,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: rt_1d_rb,
        dst_offset: 0,
        row_pitch: rt_pitch,
        width: RT_W,
        height: RT_H,
        src_tex_id: rt_1d_id,
        src_mip: 0,
        src_array_slice: 0,
    });

    let res = exec
        .execute_batch(
            &resources,
            &[],
            &[
                (buf_u32_rb, BUF_BYTES as usize),
                (buf_f32_rb, BUF_BYTES as usize),
                (tex2d_u32_rb, t2_rb_bytes as usize),
                (tex2d_f32_rb, t2_rb_bytes as usize),
                (tex2darr_u32_rb, ta_rb_bytes as usize),
                (tex2darr_f32_rb, ta_rb_bytes as usize),
                (rt_1d_rb, rt_rb_bytes as usize),
            ],
            &[gfx_pso],
            &[cs_pso],
            &cmds,
            None,
        )
        .expect("entry739 UAV clear + Texture1D/1DArray batch");

    // Verify Buffer UAV clears
    let u32_rb = find_rb(&res.readback_buffers, buf_u32_rb);
    for i in 0..64usize {
        let got = u32::from_le_bytes(u32_rb[i * 4..i * 4 + 4].try_into().unwrap());
        let exp = if i < 32 {
            u32_uniform_word
        } else {
            u32_vec4_pat[(i - 32) % 4]
        };
        assert_eq!(
            got, exp,
            "buf_u32 word {i} mismatch on {}",
            caps.device_name
        );
    }

    let f32_rb = find_rb(&res.readback_buffers, buf_f32_rb);
    for i in 0..64usize {
        let got = f32::from_le_bytes(f32_rb[i * 4..i * 4 + 4].try_into().unwrap());
        let exp = f32_vec4_pat[i % 4];
        assert_eq!(
            got.to_bits(),
            exp.to_bits(),
            "buf_f32 float {i} mismatch on {}",
            caps.device_name
        );
    }

    // Verify Texture2D UAV clears (uint + float, full + sub-box)
    let t2u_rb = find_rb(&res.readback_buffers, tex2d_u32_rb);
    let t2f_rb = find_rb(&res.readback_buffers, tex2d_f32_rb);
    for y in 0..T2_H {
        for x in 0..T2_W {
            let in_u_sub = (4..12).contains(&x) && (4..12).contains(&y);
            let exp_u = if in_u_sub { t2_u_sub } else { t2_u_full };
            assert_eq!(
                read_rgba32u(t2u_rb, t2_pitch as usize, x, y),
                exp_u,
                "tex2d_u32 ({x},{y}) mismatch on {}",
                caps.device_name
            );

            let in_f_sub = (2..12).contains(&x) && (6..10).contains(&y);
            let exp_f = if in_f_sub { t2_f_sub } else { t2_f_full };
            assert_rgba32f_near(
                read_rgba32f(t2f_rb, t2_pitch as usize, x, y),
                exp_f,
                1e-6,
                &format!("tex2d_f32 ({x},{y}) on {}", caps.device_name),
            );
        }
    }

    // Verify Texture2DArray UAV clears (4 slices uint + 4 slices float, plus sub-box overrides)
    let tau_rb = find_rb(&res.readback_buffers, tex2darr_u32_rb);
    let taf_rb = find_rb(&res.readback_buffers, tex2darr_f32_rb);
    for s in 0..TA_SLICES {
        let slice_off = (u64::from(s) * ta_slice_bytes) as usize;
        let u_slice = &tau_rb[slice_off..slice_off + ta_slice_bytes as usize];
        let f_slice = &taf_rb[slice_off..slice_off + ta_slice_bytes as usize];
        for y in 0..TA_H {
            for x in 0..TA_W {
                let exp_u = if s == 3 && (1..5).contains(&x) && (2..5).contains(&y) {
                    ta_u_sub
                } else {
                    ta_u_slice_vals[s as usize]
                };
                assert_eq!(
                    read_rgba32u(u_slice, ta_pitch as usize, x, y),
                    exp_u,
                    "tex2darr_u32 slice={s} ({x},{y}) mismatch on {}",
                    caps.device_name
                );

                let exp_f = if s == 2 && (2..6).contains(&x) && (2..6).contains(&y) {
                    ta_f_sub
                } else {
                    ta_f_slice_vals[s as usize]
                };
                assert_rgba32f_near(
                    read_rgba32f(f_slice, ta_pitch as usize, x, y),
                    exp_f,
                    1e-6,
                    &format!("tex2darr_f32 slice={s} ({x},{y}) on {}", caps.device_name),
                );
            }
        }
    }

    // Verify Texture1D LUT lookup (top half) + Texture1DArray slice select (bottom half)
    let rt1d_rb = find_rb(&res.readback_buffers, rt_1d_rb);
    for y in 0..RT_H {
        for x in 0..RT_W {
            let bucket = x / 4;
            let got = read_rgba32f(rt1d_rb, rt_pitch as usize, x, y);
            if y < 16 {
                let exp = [
                    tex1d_clear[0] + bucket as f32 * 0.0625,
                    tex1d_clear[1] + (15 - bucket) as f32 * 0.0625,
                    tex1d_clear[2] + 0.25,
                    tex1d_clear[3],
                ];
                assert_rgba32f_near(
                    got,
                    exp,
                    1e-5,
                    &format!(
                        "tex1d LUT lookup ({x},{y}) bucket={bucket} on {}",
                        caps.device_name
                    ),
                );
            } else {
                let slice = (y - 16) / 4;
                let base = tex1darr_clears[slice as usize];
                let exp = [
                    base[0] + bucket as f32 * 0.1,
                    base[1] + slice as f32 * 0.5,
                    base[2] + (bucket + slice) as f32,
                    base[3] + 1.0,
                ];
                assert_rgba32f_near(
                    got,
                    exp,
                    1e-5,
                    &format!(
                        "tex1darr slice={slice} ({x},{y}) bucket={bucket} on {}",
                        caps.device_name
                    ),
                );
            }
        }
    }

    eprintln!(
        "[entry739 PASS] uavclear_and_tex1d ({}): bufs=128/128 tex2d=512/512 tex2darr=512/512 tex1d+1darr=2048/2048 exact",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            buf_u32_id,
            buf_u32_rb,
            buf_f32_id,
            buf_f32_rb,
            tex2d_u32_id,
            tex2d_u32_rb,
            tex2d_f32_id,
            tex2d_f32_rb,
            tex2darr_u32_id,
            tex2darr_u32_rb,
            tex2darr_f32_id,
            tex2darr_f32_rb,
            tex1d_id,
            tex1darr_id,
            rt_1d_id,
            rt_1d_rb,
        ],
        "uavclear_and_tex1d",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
