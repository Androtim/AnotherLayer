//! Entry #775: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. HDR & Packed/Signed Formats (`R32G32B32A32_FLOAT`, `R16G16B16A16_FLOAT`, `R11G11B10_FLOAT`,
//!    `R10G10B10A2_UNORM`, `R16G16_SNORM`, `R8G8_SNORM`) + All 5 Blend Ops (`ADD`, `SUBTRACT`,
//!    `REV_SUBTRACT`, `MIN`, `MAX`):
//!    - Renders 4-quadrant test patterns into `R11G11B10_FLOAT` (HDR >1.0 values up to 15.0),
//!      `R10G10B10A2_UNORM` (10-bit RGB precision + all four 2-bit alpha steps `0/3..3/3`),
//!      `R16G16_SNORM` and `R8G8_SNORM` (negative and positive signed values including `-0.75`,
//!      `+0.50`, `-1.0`, `+1.0`), then samples all 4 targets back into a `128x32` `RGBA32F`
//!      verification RT and checks all `4096/4096` pixels.
//!    - Exercises all 5 D3D12 blend ops (`ADD`, `SUBTRACT`, `REV_SUBTRACT`, `MIN`, `MAX`) on both
//!      `R32G32B32A32_FLOAT` and `R16G16B16A16_FLOAT` with HDR and signed destination/source values,
//!      verifying all `1280/1280` pixels on `RGBA32F` and `1280/1280` pixels on `RGBA16F`.
//! 2. GPU-Driven `AS -> MS -> PS` Meshlet Pipeline with Per-Primitive `SV_CullPrimitive`,
//!    Per-Primitive Attributes, and Indirect Multi-Group Dispatch:
//!    - Populates an indirect mesh argument buffer `[4, 1, 1]` and executes `DispatchMeshIndirect`
//!      spawning 4 Amplification Shader workgroups, each compacting a row of 4 meshlets into a
//!      `RowPayload` and calling `DispatchMesh(4, 1, 1, s_payload)` (16 meshlet workgroups total).
//!    - Each meshlet emits two `8x16` half-tiles (4 triangles, 8 vertices) with per-primitive
//!      `SV_CullPrimitive`, per-primitive `float4 color`, and per-primitive `uint prim_id`, covering
//!      all 4 cull masks (`0b00`, `0b01`, `0b10`, `0b11`) with poison magenta on culled primitives.
//!    - Verifies all `4096/4096` pixels on both adapters (culled primitives never rasterize;
//!      surviving primitives match exact per-primitive color and ID-encoded alpha).
//! 3. 16-Frame Streaming Upload Ring & Deferred Destruction Endurance Stress:
//!    - Runs 16 consecutive frames with a triple-buffered (`RING_DEPTH = 3`) in-flight pipeline
//!      synchronized via a Vulkan timeline fence (`sync_wait = false`).
//!    - Each frame allocates 8 transient resources (upload buffer, structured SRV buffer, compute
//!      UAV texture, graphics RTV texture, auxiliary `RGBA16F` texture, 64 KiB upload + default
//!      churn buffers, and readback buffer -> 128 transient resources total), executes compute +
//!      graphics work, retires completed frames via `fence_wait_cpu`, verifies all `16_384/16_384`
//!      pixels bit-exact, destroys retired resources, and calls `retire_completed()`.
//!    - Proves bounded slab/memory reuse (no monotonic growth across the 16 frames) and zero leaks
//!      on teardown (`active_slabs=0`, `resident_bytes=0`, `pending_res=0`, `pending_slabs=0`,
//!      `tracked=0`, `recycled=(0, 0)`) on all 3 tests on both adapters.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    AS_SPIRV_BINDING_OFFSET, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, ShaderStage,
};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R10G10B10A2_UNORM: u32 = 24;
const DXGI_FORMAT_R11G11B10_FLOAT: u32 = 26;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R16G16_SNORM: u32 = 37;
const DXGI_FORMAT_R8G8_SNORM: u32 = 51;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;

const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_BLEND_OP_SUBTRACT: u32 = 2;
const D3D12_BLEND_OP_REV_SUBTRACT: u32 = 3;
const D3D12_BLEND_OP_MIN: u32 = 4;
const D3D12_BLEND_OP_MAX: u32 = 5;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_TASK_BIT_EXT: u32 = 0x40;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT: u32 = 0x0000_0200;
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry775")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry775_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry775 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry775] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} mesh_shader={} task_shader={}",
        caps.device_name,
        info.vendor_id,
        info.device_id,
        caps.mesh_shader_supported,
        caps.task_shader_supported,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry775 skip] {label}: executor init failed ({e:?})");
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
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth: false,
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
        num_rts: 1,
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
        comparison_func: D3D12_COMPARISON_FUNC_NEVER,
        border_color: 0,
        custom_border_rgba: None,
        min_lod: 0.0,
        max_lod: 0.0,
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
        "[entry775 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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

fn pack_f32_slice(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn pack_u32_slice(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

// ============================================================================
// Test 1: HDR & Packed/Signed Formats (R32G32B32A32F, R16G16B16A16F,
//         R11G11B10F, R10G10B10A2_UNORM, R16G16_SNORM, R8G8_SNORM)
//         + All 5 Blend Ops (ADD, SUBTRACT, REV_SUBTRACT, MIN, MAX)
// ============================================================================

#[test]
fn entry775_hdr_packed_snorm_and_blend_ops_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("hdr_snorm_blendops") else {
        return;
    };

    let vs_hlsl = r#"
        struct VsOut {
            float4 pos : SV_Position;
            float2 uv  : TEXCOORD0;
        };

        VsOut vs_main(uint vid : SV_VertexID) {
            VsOut o;
            float2 p = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
            o.pos = float4(p, 0.0f, 1.0f);
            o.uv = float2(p.x * 0.5f + 0.5f, 0.5f - p.y * 0.5f);
            return o;
        }
    "#;

    let ps_quad_hlsl = r#"
        cbuffer QuadCB : register(b0) {
            float4 u_q[4];
        };

        struct PsIn {
            float4 pos : SV_Position;
            float2 uv  : TEXCOORD0;
        };

        float4 ps_main(PsIn inp) : SV_Target0 {
            uint qx = (inp.uv.x >= 0.5f) ? 1u : 0u;
            uint qy = (inp.uv.y >= 0.5f) ? 1u : 0u;
            return u_q[qy * 2u + qx];
        }
    "#;

    let ps_sample_4fmt_hlsl = r#"
        Texture2D<float4> TexR11 : register(t0);
        Texture2D<float4> TexR10 : register(t1);
        Texture2D<float4> TexS16 : register(t2);
        Texture2D<float4> TexS8  : register(t3);
        SamplerState PointSamp : register(s0);

        struct PsIn {
            float4 pos : SV_Position;
            float2 uv  : TEXCOORD0;
        };

        float4 ps_main(PsIn inp) : SV_Target0 {
            float sx = inp.uv.x * 4.0f;
            float2 luv = float2(frac(sx), inp.uv.y);
            if (sx < 1.0f) {
                return TexR11.SampleLevel(PointSamp, luv, 0.0f);
            } else if (sx < 2.0f) {
                return TexR10.SampleLevel(PointSamp, luv, 0.0f);
            } else if (sx < 3.0f) {
                return TexS16.SampleLevel(PointSamp, luv, 0.0f);
            } else {
                return TexS8.SampleLevel(PointSamp, luv, 0.0f);
            }
        }
    "#;

    let ps_blend_src_hlsl = r#"
        cbuffer BlendSrcCB : register(b0) {
            float4 u_src;
        };

        struct PsIn {
            float4 pos : SV_Position;
            float2 uv  : TEXCOORD0;
        };

        float4 ps_main(PsIn inp) : SV_Target0 {
            return u_src;
        }
    "#;

    let ps_sample_1tex_hlsl = r#"
        Texture2D<float4> SrcTex : register(t0);
        SamplerState PointSamp : register(s0);

        struct PsIn {
            float4 pos : SV_Position;
            float2 uv  : TEXCOORD0;
        };

        float4 ps_main(PsIn inp) : SV_Target0 {
            return SrcTex.SampleLevel(PointSamp, inp.uv, 0.0f);
        }
    "#;

    let (vs_spv, _) = compile_hlsl_stage(
        "entry775_vs.hlsl",
        vs_hlsl,
        "vs_main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_quad_spv, ps_quad_binds) = compile_hlsl_stage(
        "entry775_quad_ps.hlsl",
        ps_quad_hlsl,
        "ps_main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_sample4_spv, ps_sample4_binds) = compile_hlsl_stage(
        "entry775_sample4_ps.hlsl",
        ps_sample_4fmt_hlsl,
        "ps_main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_blend_spv, ps_blend_binds) = compile_hlsl_stage(
        "entry775_blend_ps.hlsl",
        ps_blend_src_hlsl,
        "ps_main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_sample1_spv, ps_sample1_binds) = compile_hlsl_stage(
        "entry775_sample1_ps.hlsl",
        ps_sample_1tex_hlsl,
        "ps_main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    // Part 1A dimensions: 4 format targets (32x32 each) sampled into 128x32 RGBA32F.
    const FMT_W: u32 = 32;
    const FMT_H: u32 = 32;
    const VERIFY_W: u32 = FMT_W * 4;
    const VERIFY_H: u32 = FMT_H;
    let verify_pitch = aligned_pitch(VERIFY_W * 16);
    let verify_rb_bytes = u64::from(verify_pitch) * u64::from(VERIFY_H);

    // Part 1B dimensions: 5 blend-op tiles of 16x16 = 80x16 on RGBA32F and RGBA16F.
    const TILE_W: u32 = 16;
    const BLEND_W: u32 = TILE_W * 5;
    const BLEND_H: u32 = 16;
    let blend_pitch = aligned_pitch(BLEND_W * 16);
    let blend_rb_bytes = u64::from(blend_pitch) * u64::from(BLEND_H);

    // Quadrant values for each of the 4 formats.
    let q_r11: [[f32; 4]; 4] = [
        [4.0, 2.5, 1.25, 1.0],
        [0.5, 8.0, 3.0, 1.0],
        [12.0, 0.25, 6.5, 1.0],
        [1.75, 0.0, 15.0, 1.0],
    ];
    let q_r10: [[f32; 4]; 4] = [
        [100.0 / 1023.0, 250.0 / 1023.0, 700.0 / 1023.0, 0.0],
        [511.0 / 1023.0, 512.0 / 1023.0, 1022.0 / 1023.0, 1.0 / 3.0],
        [900.0 / 1023.0, 1.0 / 1023.0, 333.0 / 1023.0, 2.0 / 3.0],
        [1.0, 768.0 / 1023.0, 0.0, 1.0],
    ];
    let q_s16: [[f32; 4]; 4] = [
        [-0.75, 0.50, 0.0, 1.0],
        [0.50, -0.75, 0.0, 1.0],
        [-1.0, 1.0, 0.0, 1.0],
        [-0.25, -0.50, 0.0, 1.0],
    ];
    let q_s8: [[f32; 4]; 4] = [
        [-0.75, 0.50, 0.0, 1.0],
        [0.75, -0.50, 0.0, 1.0],
        [-1.0, 1.0, 0.0, 1.0],
        [0.25, -0.25, 0.0, 1.0],
    ];

    // Pack 5 CBV slots (256-byte aligned) into one upload CBV buffer:
    // slots 0..4 = q_r11, q_r10, q_s16, q_s8; slot 4 = blend src color.
    let blend_dst: [f32; 4] = [1.5, 4.0, -2.0, 3.0];
    let blend_src: [f32; 4] = [2.25, 1.25, 0.5, 1.0];
    let mut cbv_data = vec![0u8; 5 * 256];
    let slot_quads: [&[[f32; 4]; 4]; 4] = [&q_r11, &q_r10, &q_s16, &q_s8];
    for (slot, quads) in slot_quads.iter().enumerate() {
        let mut flat = Vec::with_capacity(16);
        for q in *quads {
            flat.extend_from_slice(q);
        }
        let bytes = pack_f32_slice(&flat);
        cbv_data[slot * 256..slot * 256 + bytes.len()].copy_from_slice(&bytes);
    }
    let blend_src_bytes = pack_f32_slice(&blend_src);
    cbv_data[4 * 256..4 * 256 + blend_src_bytes.len()].copy_from_slice(&blend_src_bytes);

    const ID_CBV: u64 = 775_101;
    const ID_RT_R11: u64 = 775_102;
    const ID_RT_R10: u64 = 775_103;
    const ID_RT_S16: u64 = 775_104;
    const ID_RT_S8: u64 = 775_105;
    const ID_RT_VERIFY_FMT: u64 = 775_106;
    const ID_RB_VERIFY_FMT: u64 = 775_107;
    const ID_RT_BLEND32: u64 = 775_108;
    const ID_RB_BLEND32: u64 = 775_109;
    const ID_RT_BLEND16: u64 = 775_110;
    const ID_RT_BLEND16_VERIFY: u64 = 775_111;
    const ID_RB_BLEND16_VERIFY: u64 = 775_112;

    let res_ids = [
        ID_CBV,
        ID_RT_R11,
        ID_RT_R10,
        ID_RT_S16,
        ID_RT_S8,
        ID_RT_VERIFY_FMT,
        ID_RB_VERIFY_FMT,
        ID_RT_BLEND32,
        ID_RB_BLEND32,
        ID_RT_BLEND16,
        ID_RT_BLEND16_VERIFY,
        ID_RB_BLEND16_VERIFY,
    ];

    let resources = vec![
        make_buffer_spec(ID_CBV, cbv_data.len() as u64, true, false),
        make_tex2d_spec(ID_RT_R11, FMT_W, FMT_H, DXGI_FORMAT_R11G11B10_FLOAT, true),
        make_tex2d_spec(ID_RT_R10, FMT_W, FMT_H, DXGI_FORMAT_R10G10B10A2_UNORM, true),
        make_tex2d_spec(ID_RT_S16, FMT_W, FMT_H, DXGI_FORMAT_R16G16_SNORM, true),
        make_tex2d_spec(ID_RT_S8, FMT_W, FMT_H, DXGI_FORMAT_R8G8_SNORM, true),
        make_tex2d_spec(
            ID_RT_VERIFY_FMT,
            VERIFY_W,
            VERIFY_H,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            true,
        ),
        make_buffer_spec(ID_RB_VERIFY_FMT, verify_rb_bytes, false, true),
        make_tex2d_spec(
            ID_RT_BLEND32,
            BLEND_W,
            BLEND_H,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            true,
        ),
        make_buffer_spec(ID_RB_BLEND32, blend_rb_bytes, false, true),
        make_tex2d_spec(
            ID_RT_BLEND16,
            BLEND_W,
            BLEND_H,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            true,
        ),
        make_tex2d_spec(
            ID_RT_BLEND16_VERIFY,
            BLEND_W,
            BLEND_H,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            true,
        ),
        make_buffer_spec(ID_RB_BLEND16_VERIFY, blend_rb_bytes, false, true),
    ];

    const PSO_R11: u64 = 775_150;
    const PSO_R10: u64 = 775_151;
    const PSO_S16: u64 = 775_152;
    const PSO_S8: u64 = 775_153;
    const PSO_SAMPLE4: u64 = 775_154;
    const PSO_SAMPLE1: u64 = 775_155;
    const PSO_BLEND32_BASE: u64 = 775_160;
    const PSO_BLEND16_BASE: u64 = 775_170;

    let blend_ops = [
        D3D12_BLEND_OP_ADD,
        D3D12_BLEND_OP_SUBTRACT,
        D3D12_BLEND_OP_REV_SUBTRACT,
        D3D12_BLEND_OP_MIN,
        D3D12_BLEND_OP_MAX,
    ];

    let mut gfx_psos = vec![
        base_gfx_pso(
            PSO_R11,
            vs_spv.clone(),
            ps_quad_spv.clone(),
            ps_quad_binds.clone(),
            DXGI_FORMAT_R11G11B10_FLOAT,
        ),
        base_gfx_pso(
            PSO_R10,
            vs_spv.clone(),
            ps_quad_spv.clone(),
            ps_quad_binds.clone(),
            DXGI_FORMAT_R10G10B10A2_UNORM,
        ),
        base_gfx_pso(
            PSO_S16,
            vs_spv.clone(),
            ps_quad_spv.clone(),
            ps_quad_binds.clone(),
            DXGI_FORMAT_R16G16_SNORM,
        ),
        base_gfx_pso(
            PSO_S8,
            vs_spv.clone(),
            ps_quad_spv.clone(),
            ps_quad_binds.clone(),
            DXGI_FORMAT_R8G8_SNORM,
        ),
        base_gfx_pso(
            PSO_SAMPLE4,
            vs_spv.clone(),
            ps_sample4_spv,
            ps_sample4_binds.clone(),
            DXGI_FORMAT_R32G32B32A32_FLOAT,
        ),
        base_gfx_pso(
            PSO_SAMPLE1,
            vs_spv.clone(),
            ps_sample1_spv,
            ps_sample1_binds.clone(),
            DXGI_FORMAT_R32G32B32A32_FLOAT,
        ),
    ];

    for (i, &op) in blend_ops.iter().enumerate() {
        let mut p32 = base_gfx_pso(
            PSO_BLEND32_BASE + i as u64,
            vs_spv.clone(),
            ps_blend_spv.clone(),
            ps_blend_binds.clone(),
            DXGI_FORMAT_R32G32B32A32_FLOAT,
        );
        p32.blend_enable[0] = true;
        p32.src_blend[0] = D3D12_BLEND_ONE;
        p32.dst_blend[0] = D3D12_BLEND_ONE;
        p32.blend_op[0] = op;
        p32.src_blend_alpha[0] = D3D12_BLEND_ONE;
        p32.dst_blend_alpha[0] = D3D12_BLEND_ONE;
        p32.blend_op_alpha[0] = op;
        gfx_psos.push(p32);

        let mut p16 = base_gfx_pso(
            PSO_BLEND16_BASE + i as u64,
            vs_spv.clone(),
            ps_blend_spv.clone(),
            ps_blend_binds.clone(),
            DXGI_FORMAT_R16G16B16A16_FLOAT,
        );
        p16.blend_enable[0] = true;
        p16.src_blend[0] = D3D12_BLEND_ONE;
        p16.dst_blend[0] = D3D12_BLEND_ONE;
        p16.blend_op[0] = op;
        p16.src_blend_alpha[0] = D3D12_BLEND_ONE;
        p16.dst_blend_alpha[0] = D3D12_BLEND_ONE;
        p16.blend_op_alpha[0] = op;
        gfx_psos.push(p16);
    }

    let quad_cb_binding = find_binding(&ps_quad_binds, 0, 0);
    let blend_cb_binding = find_binding(&ps_blend_binds, 0, 0);

    let mut cmds = Vec::new();

    // Part 1A: render into all 4 packed/HDR/signed formats.
    let fmt_passes = [
        (ID_RT_R11, PSO_R11, 0u64),
        (ID_RT_R10, PSO_R10, 256u64),
        (ID_RT_S16, PSO_S16, 512u64),
        (ID_RT_S8, PSO_S8, 768u64),
    ];
    for &(rt_id, pso_id, cb_off) in &fmt_passes {
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        });
        cmds.push(D3d12ExecCommand::SetTopology(
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
        ));
        cmds.push(D3d12ExecCommand::SetViewports(vec![[
            0.0,
            0.0,
            FMT_W as f32,
            FMT_H as f32,
            0.0,
            1.0,
        ]]));
        cmds.push(D3d12ExecCommand::SetScissors(vec![[
            0,
            0,
            FMT_W as i32,
            FMT_H as i32,
        ]]));
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: quad_cb_binding,
                kind: 0,
                stages: SHADER_STAGE_PIXEL_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: ID_CBV,
                    offset: cb_off,
                    size: 256,
                },
            }],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
        cmds.push(barrier_cmd(
            rt_id,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ));
    }

    // Sample all 4 format targets back into 128x32 RGBA32F verification target.
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT_VERIFY_FMT, 0)],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: ID_RT_VERIFY_FMT,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 0.0, 0.0, 0.0],
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0,
        0.0,
        VERIFY_W as f32,
        VERIFY_H as f32,
        0.0,
        1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0,
        0,
        VERIFY_W as i32,
        VERIFY_H as i32,
    ]]));
    let sample4_slots = vec![
        D3d12ExecBoundSlot {
            spirv_binding: find_binding(&ps_sample4_binds, 1, 0),
            kind: 1,
            stages: SHADER_STAGE_PIXEL_BIT,
            payload: D3d12ExecResolvedBinding::TextureSrv {
                resource_id: ID_RT_R11,
                dxgi_format: DXGI_FORMAT_R11G11B10_FLOAT,
                view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                most_detailed_mip: 0,
                mip_levels: 1,
                first_array_slice: 0,
                array_size: 1,
                shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: find_binding(&ps_sample4_binds, 1, 1),
            kind: 1,
            stages: SHADER_STAGE_PIXEL_BIT,
            payload: D3d12ExecResolvedBinding::TextureSrv {
                resource_id: ID_RT_R10,
                dxgi_format: DXGI_FORMAT_R10G10B10A2_UNORM,
                view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                most_detailed_mip: 0,
                mip_levels: 1,
                first_array_slice: 0,
                array_size: 1,
                shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: find_binding(&ps_sample4_binds, 1, 2),
            kind: 1,
            stages: SHADER_STAGE_PIXEL_BIT,
            payload: D3d12ExecResolvedBinding::TextureSrv {
                resource_id: ID_RT_S16,
                dxgi_format: DXGI_FORMAT_R16G16_SNORM,
                view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                most_detailed_mip: 0,
                mip_levels: 1,
                first_array_slice: 0,
                array_size: 1,
                shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: find_binding(&ps_sample4_binds, 1, 3),
            kind: 1,
            stages: SHADER_STAGE_PIXEL_BIT,
            payload: D3d12ExecResolvedBinding::TextureSrv {
                resource_id: ID_RT_S8,
                dxgi_format: DXGI_FORMAT_R8G8_SNORM,
                view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                most_detailed_mip: 0,
                mip_levels: 1,
                first_array_slice: 0,
                array_size: 1,
                shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: find_binding(&ps_sample4_binds, 3, 0),
            kind: 3,
            stages: SHADER_STAGE_PIXEL_BIT,
            payload: point_clamp_sampler(),
        },
    ];
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: PSO_SAMPLE4,
        bindings: sample4_slots,
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    cmds.push(barrier_cmd(
        ID_RT_VERIFY_FMT,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: ID_RB_VERIFY_FMT,
        dst_offset: 0,
        row_pitch: verify_pitch,
        width: VERIFY_W,
        height: VERIFY_H,
        src_tex_id: ID_RT_VERIFY_FMT,
        src_mip: 0,
        src_array_slice: 0,
    });

    // Part 1B: All 5 blend ops on RGBA32F and RGBA16F.
    let blend_slot = vec![D3d12ExecBoundSlot {
        spirv_binding: blend_cb_binding,
        kind: 0,
        stages: SHADER_STAGE_PIXEL_BIT,
        payload: D3d12ExecResolvedBinding::UniformBuffer {
            resource_id: ID_CBV,
            offset: 4 * 256,
            size: 256,
        },
    }];
    for &(rt_id, pso_base) in &[
        (ID_RT_BLEND32, PSO_BLEND32_BASE),
        (ID_RT_BLEND16, PSO_BLEND16_BASE),
    ] {
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: blend_dst,
            rects: Vec::new(),
        });
        for i in 0..5u32 {
            let x0 = i * TILE_W;
            cmds.push(D3d12ExecCommand::SetViewports(vec![[
                x0 as f32,
                0.0,
                TILE_W as f32,
                BLEND_H as f32,
                0.0,
                1.0,
            ]]));
            cmds.push(D3d12ExecCommand::SetScissors(vec![[
                x0 as i32,
                0,
                (x0 + TILE_W) as i32,
                BLEND_H as i32,
            ]]));
            cmds.push(D3d12ExecCommand::DrawInstanced {
                pso_id: pso_base + u64::from(i),
                bindings: blend_slot.clone(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            });
        }
    }

    cmds.push(barrier_cmd(
        ID_RT_BLEND32,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: ID_RB_BLEND32,
        dst_offset: 0,
        row_pitch: blend_pitch,
        width: BLEND_W,
        height: BLEND_H,
        src_tex_id: ID_RT_BLEND32,
        src_mip: 0,
        src_array_slice: 0,
    });

    // Sample RGBA16F blend target back into RGBA32F for uniform float32 verification.
    cmds.push(barrier_cmd(
        ID_RT_BLEND16,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    ));
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT_BLEND16_VERIFY, 0)],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: ID_RT_BLEND16_VERIFY,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 0.0, 0.0, 0.0],
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0,
        0.0,
        BLEND_W as f32,
        BLEND_H as f32,
        0.0,
        1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0,
        0,
        BLEND_W as i32,
        BLEND_H as i32,
    ]]));
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: PSO_SAMPLE1,
        bindings: vec![
            D3d12ExecBoundSlot {
                spirv_binding: find_binding(&ps_sample1_binds, 1, 0),
                kind: 1,
                stages: SHADER_STAGE_PIXEL_BIT,
                payload: D3d12ExecResolvedBinding::TextureSrv {
                    resource_id: ID_RT_BLEND16,
                    dxgi_format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                    view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    most_detailed_mip: 0,
                    mip_levels: 1,
                    first_array_slice: 0,
                    array_size: 1,
                    shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: find_binding(&ps_sample1_binds, 3, 0),
                kind: 3,
                stages: SHADER_STAGE_PIXEL_BIT,
                payload: point_clamp_sampler(),
            },
        ],
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    cmds.push(barrier_cmd(
        ID_RT_BLEND16_VERIFY,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: ID_RB_BLEND16_VERIFY,
        dst_offset: 0,
        row_pitch: blend_pitch,
        width: BLEND_W,
        height: BLEND_H,
        src_tex_id: ID_RT_BLEND16_VERIFY,
        src_mip: 0,
        src_array_slice: 0,
    });

    let res = exec
        .execute_batch(
            &resources,
            &[(ID_CBV, &cbv_data)],
            &[
                (ID_RB_VERIFY_FMT, verify_rb_bytes as usize),
                (ID_RB_BLEND32, blend_rb_bytes as usize),
                (ID_RB_BLEND16_VERIFY, blend_rb_bytes as usize),
            ],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("entry775 Test 1 execute_batch");

    // Verify Part 1A (4096/4096 pixels across 4 formats).
    let fmt_bytes = find_rb(&res.readback_buffers, ID_RB_VERIFY_FMT);
    let mut fmt_verified = 0u32;
    for y in 0..VERIFY_H {
        let qy = usize::from(y >= FMT_H / 2);
        for x in 0..VERIFY_W {
            let col = x / FMT_W;
            let lx = x % FMT_W;
            let qx = usize::from(lx >= FMT_W / 2);
            let qi = qy * 2 + qx;
            let got = read_rgba32f(fmt_bytes, verify_pitch as usize, x, y);
            let (exp, tol, tag) = match col {
                0 => (q_r11[qi], 0.01f32, "R11G11B10F"),
                1 => (q_r10[qi], 0.005f32, "R10G10B10A2_UNORM"),
                2 => (q_s16[qi], 0.001f32, "R16G16_SNORM"),
                _ => (q_s8[qi], 0.01f32, "R8G8_SNORM"),
            };
            assert_rgba32f_near(got, exp, tol, &format!("{tag} ({x},{y}) q={qi}"));
            fmt_verified += 1;
        }
    }
    assert_eq!(fmt_verified, VERIFY_W * VERIFY_H);

    // Verify Part 1B (5 blend ops on RGBA32F and RGBA16F).
    let expected_blend: [[f32; 4]; 5] = [
        // ADD: src + dst
        [
            blend_src[0] + blend_dst[0],
            blend_src[1] + blend_dst[1],
            blend_src[2] + blend_dst[2],
            blend_src[3] + blend_dst[3],
        ],
        // SUBTRACT: src - dst
        [
            blend_src[0] - blend_dst[0],
            blend_src[1] - blend_dst[1],
            blend_src[2] - blend_dst[2],
            blend_src[3] - blend_dst[3],
        ],
        // REV_SUBTRACT: dst - src
        [
            blend_dst[0] - blend_src[0],
            blend_dst[1] - blend_src[1],
            blend_dst[2] - blend_src[2],
            blend_dst[3] - blend_src[3],
        ],
        // MIN: min(src, dst)
        [
            blend_src[0].min(blend_dst[0]),
            blend_src[1].min(blend_dst[1]),
            blend_src[2].min(blend_dst[2]),
            blend_src[3].min(blend_dst[3]),
        ],
        // MAX: max(src, dst)
        [
            blend_src[0].max(blend_dst[0]),
            blend_src[1].max(blend_dst[1]),
            blend_src[2].max(blend_dst[2]),
            blend_src[3].max(blend_dst[3]),
        ],
    ];
    let op_names = ["ADD", "SUBTRACT", "REV_SUBTRACT", "MIN", "MAX"];

    let b32_bytes = find_rb(&res.readback_buffers, ID_RB_BLEND32);
    let b16_bytes = find_rb(&res.readback_buffers, ID_RB_BLEND16_VERIFY);
    let mut blend32_verified = 0u32;
    let mut blend16_verified = 0u32;
    for y in 0..BLEND_H {
        for x in 0..BLEND_W {
            let op_idx = (x / TILE_W) as usize;
            let exp = expected_blend[op_idx];
            let g32 = read_rgba32f(b32_bytes, blend_pitch as usize, x, y);
            let g16 = read_rgba32f(b16_bytes, blend_pitch as usize, x, y);
            assert_rgba32f_near(
                g32,
                exp,
                1e-4,
                &format!("RGBA32F blend {} ({x},{y})", op_names[op_idx]),
            );
            assert_rgba32f_near(
                g16,
                exp,
                1e-3,
                &format!("RGBA16F blend {} ({x},{y})", op_names[op_idx]),
            );
            blend32_verified += 1;
            blend16_verified += 1;
        }
    }
    assert_eq!(blend32_verified, BLEND_W * BLEND_H);
    assert_eq!(blend16_verified, BLEND_W * BLEND_H);

    eprintln!(
        "[entry775] hdr_snorm_blendops PASS on `{}`: formats={fmt_verified}/4096 blend32={blend32_verified}/1280 blend16={blend16_verified}/1280",
        caps.device_name,
    );

    cleanup_and_check_leaks(&mut exec, &res_ids, "hdr_snorm_blendops");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: GPU-Driven AS -> MS -> PS Meshlet Pipeline with Per-Primitive
//         SV_CullPrimitive, Per-Primitive Attributes, & Indirect Multi-Group
// ============================================================================

#[test]
fn entry775_as_ms_ps_per_primitive_cull_and_indirect_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("as_ms_perprim_cull") else {
        return;
    };
    if !caps.mesh_shader_supported || !caps.task_shader_supported {
        eprintln!(
            "[entry775 skip] as_ms_perprim_cull: adapter=`{}` lacks mesh({}) or task({}) shader",
            caps.device_name, caps.mesh_shader_supported, caps.task_shader_supported
        );
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    let as_hlsl = r#"
        cbuffer RowCB : register(b0) {
            float4 u_bounds[16];
            float4 u_left_color[16];
            float4 u_right_color[16];
            uint4 u_meta[16]; // x = tile_id, y = cull_mask (bit0=left, bit1=right)
        };

        struct RowPayload {
            float4 bounds[4];
            float4 left_color[4];
            float4 right_color[4];
            uint tile_id[4];
            uint cull_mask[4];
        };

        groupshared RowPayload s_payload;

        [numthreads(4, 1, 1)]
        void AS_Main(uint gid : SV_GroupID, uint gtid : SV_GroupThreadID) {
            uint idx = gid * 4u + gtid;
            s_payload.bounds[gtid] = u_bounds[idx];
            s_payload.left_color[gtid] = u_left_color[idx];
            s_payload.right_color[gtid] = u_right_color[idx];
            s_payload.tile_id[gtid] = u_meta[idx].x;
            s_payload.cull_mask[gtid] = u_meta[idx].y;
            GroupMemoryBarrierWithGroupSync();
            DispatchMesh(4u, 1u, 1u, s_payload);
        }
    "#;

    let ms_hlsl = r#"
        struct RowPayload {
            float4 bounds[4];
            float4 left_color[4];
            float4 right_color[4];
            uint tile_id[4];
            uint cull_mask[4];
        };

        struct VertOut {
            float4 pos : SV_Position;
        };

        struct PrimOut {
            bool cull : SV_CullPrimitive;
            float4 color : COLOR0;
            uint prim_id : TEXCOORD0;
        };

        [outputtopology("triangle")]
        [numthreads(1, 1, 1)]
        void MS_Main(
            uint gid : SV_GroupID,
            uint gtid : SV_GroupThreadID,
            in payload RowPayload payload,
            out vertices VertOut verts[8],
            out indices uint3 tris[4],
            out primitives PrimOut prims[4]
        ) {
            SetMeshOutputCounts(8u, 4u);
            if (gtid == 0u) {
                float4 b = payload.bounds[gid];
                float mid_x = 0.5f * (b.x + b.z);
                uint mask = payload.cull_mask[gid];
                uint tid = payload.tile_id[gid];
                bool cull_l = (mask & 1u) != 0u;
                bool cull_r = (mask & 2u) != 0u;
                float4 poison = float4(1.0f, 0.0f, 1.0f, 1.0f);

                // Left half-tile [b.x, mid_x] x [b.y, b.w]
                verts[0].pos = float4(b.x,   b.y, 0.0f, 1.0f);
                verts[1].pos = float4(mid_x, b.y, 0.0f, 1.0f);
                verts[2].pos = float4(mid_x, b.w, 0.0f, 1.0f);
                verts[3].pos = float4(b.x,   b.w, 0.0f, 1.0f);

                // Right half-tile [mid_x, b.z] x [b.y, b.w]
                verts[4].pos = float4(mid_x, b.y, 0.0f, 1.0f);
                verts[5].pos = float4(b.z,   b.y, 0.0f, 1.0f);
                verts[6].pos = float4(b.z,   b.w, 0.0f, 1.0f);
                verts[7].pos = float4(mid_x, b.w, 0.0f, 1.0f);

                tris[0] = uint3(0u, 1u, 2u);
                tris[1] = uint3(0u, 2u, 3u);
                tris[2] = uint3(4u, 5u, 6u);
                tris[3] = uint3(4u, 6u, 7u);

                float4 col_l = cull_l ? poison : payload.left_color[gid];
                float4 col_r = cull_r ? poison : payload.right_color[gid];

                prims[0].cull = cull_l;
                prims[0].color = col_l;
                prims[0].prim_id = tid * 2u;
                prims[1].cull = cull_l;
                prims[1].color = col_l;
                prims[1].prim_id = tid * 2u;

                prims[2].cull = cull_r;
                prims[2].color = col_r;
                prims[2].prim_id = tid * 2u + 1u;
                prims[3].cull = cull_r;
                prims[3].color = col_r;
                prims[3].prim_id = tid * 2u + 1u;
            }
        }
    "#;

    let ps_hlsl = r#"
        struct PsIn {
            float4 pos : SV_Position;
            perprimitive float4 color : COLOR0;
            [PerPrimitive] uint prim_id : TEXCOORD0;
        };

        float4 PS_Main(PsIn i) : SV_Target0 {
            float alpha = float(i.prim_id + 1u) / 64.0f;
            return float4(i.color.rgb, alpha);
        }
    "#;

    let (as_spv, as_binds) = compile_hlsl_stage(
        "entry775_mesh_as.hlsl",
        as_hlsl,
        "AS_Main",
        "as_6_5",
        ShaderStage::Amplification,
        AS_SPIRV_BINDING_OFFSET,
    );
    let (ms_spv, ms_binds) = compile_hlsl_stage(
        "entry775_mesh_ms.hlsl",
        ms_hlsl,
        "MS_Main",
        "ms_6_5",
        ShaderStage::Mesh,
        0,
    );
    let (ps_spv, ps_binds) = compile_hlsl_stage(
        "entry775_mesh_ps.hlsl",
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
    let rb_bytes = u64::from(pitch) * u64::from(H);

    // 4x4 grid of 16x16 tiles, each split into two 8x16 half-tiles with per-primitive cull masks.
    // Cull masks cover all 4 patterns: 0=both survive, 1=left culled, 2=right culled, 3=both culled.
    let mut bounds_f32 = Vec::with_capacity(16 * 4);
    let mut left_col_f32 = Vec::with_capacity(16 * 4);
    let mut right_col_f32 = Vec::with_capacity(16 * 4);
    let mut meta_u32 = Vec::with_capacity(16 * 4);

    let mut expected_left: [[f32; 3]; 16] = [[0.0; 3]; 16];
    let mut expected_right: [[f32; 3]; 16] = [[0.0; 3]; 16];
    let mut expected_mask: [u32; 16] = [0; 16];

    for row in 0..4u32 {
        for col in 0..4u32 {
            let tid = (row * 4 + col) as usize;
            let x0 = -1.0f32 + col as f32 * 0.5f32;
            let x1 = x0 + 0.5f32;
            // Screen y=0 is top (NDC y=+1), screen y=64 is bottom (NDC y=-1).
            let y1 = 1.0f32 - row as f32 * 0.5f32;
            let y0 = y1 - 0.5f32;
            bounds_f32.extend_from_slice(&[x0, y0, x1, y1]);

            let lc = [
                (32 + tid * 13) as f32 / 255.0,
                (200 - tid * 9) as f32 / 255.0,
                (48 + (tid % 4) * 48) as f32 / 255.0,
            ];
            let rc = [
                (220 - tid * 11) as f32 / 255.0,
                (40 + tid * 12) as f32 / 255.0,
                (208 - (tid % 4) * 40) as f32 / 255.0,
            ];
            let mask = (row + col) % 4;
            expected_left[tid] = lc;
            expected_right[tid] = rc;
            expected_mask[tid] = mask;

            left_col_f32.extend_from_slice(&[lc[0], lc[1], lc[2], 1.0]);
            right_col_f32.extend_from_slice(&[rc[0], rc[1], rc[2], 1.0]);
            meta_u32.extend_from_slice(&[tid as u32, mask, 0, 0]);
        }
    }

    let mut cbv_bytes = Vec::with_capacity(1024);
    cbv_bytes.extend_from_slice(&pack_f32_slice(&bounds_f32));
    cbv_bytes.extend_from_slice(&pack_f32_slice(&left_col_f32));
    cbv_bytes.extend_from_slice(&pack_f32_slice(&right_col_f32));
    cbv_bytes.extend_from_slice(&pack_u32_slice(&meta_u32));
    cbv_bytes.resize(1024, 0);

    // Indirect mesh dispatch arguments: 4 AS groups (4 rows), 1, 1.
    let mut indirect_upload = pack_u32_slice(&[4u32, 1u32, 1u32]);
    indirect_upload.resize(256, 0);

    const ID_CBV: u64 = 775_201;
    const ID_ARG_UP: u64 = 775_202;
    const ID_ARG_DEV: u64 = 775_203;
    const ID_RT: u64 = 775_204;
    const ID_RB: u64 = 775_205;
    const PSO_MESH: u64 = 775_250;

    let res_ids = [ID_CBV, ID_ARG_UP, ID_ARG_DEV, ID_RT, ID_RB];
    let resources = vec![
        make_buffer_spec(ID_CBV, cbv_bytes.len() as u64, true, false),
        make_buffer_spec(ID_ARG_UP, 256, true, false),
        make_buffer_spec(ID_ARG_DEV, 256, false, false),
        make_tex2d_spec(ID_RT, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        make_buffer_spec(ID_RB, rb_bytes, false, true),
    ];

    let mut mesh_pso = base_gfx_pso(
        PSO_MESH,
        Vec::new(),
        ps_spv,
        all_binds,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    mesh_pso.as_spirv = Some(as_spv);
    mesh_pso.ms_spirv = Some(ms_spv);

    let clear_u8: [u8; 4] = [16, 24, 40, 255];
    let clear_f32 = [
        clear_u8[0] as f32 / 255.0,
        clear_u8[1] as f32 / 255.0,
        clear_u8[2] as f32 / 255.0,
        1.0,
    ];

    let cmds = vec![
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_ARG_DEV,
            dst_offset: 0,
            src_id: ID_ARG_UP,
            src_offset: 0,
            num_bytes: 12,
        },
        barrier_cmd(
            ID_ARG_DEV,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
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
            color: clear_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::DispatchMeshIndirect {
            pso_id: PSO_MESH,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: as_cb_binding,
                kind: 0,
                stages: SHADER_STAGE_TASK_BIT_EXT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: ID_CBV,
                    offset: 0,
                    size: 1024,
                },
            }],
            arg_buf_id: ID_ARG_DEV,
            arg_offset: 0,
            count_buf_id: None,
            count_offset: 0,
            draw_count: 1,
            stride: 12,
        },
        barrier_cmd(
            ID_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[(ID_CBV, &cbv_bytes), (ID_ARG_UP, &indirect_upload)],
            &[(ID_RB, rb_bytes as usize)],
            &[mesh_pso],
            &[],
            &cmds,
            None,
        )
        .expect("entry775 Test 2 execute_batch");

    let out = find_rb(&res.readback_buffers, ID_RB);
    let mut surviving_px = 0u32;
    let mut culled_px = 0u32;

    for y in 0..H {
        let row = y / 16;
        for x in 0..W {
            let col = x / 16;
            let lx = x % 16;
            let is_right = lx >= 8;
            let tid = (row * 4 + col) as usize;
            let mask = expected_mask[tid];
            let is_culled = if is_right {
                (mask & 2) != 0
            } else {
                (mask & 1) != 0
            };
            let got = read_rgba8(out, pitch as usize, x, y);
            if is_culled {
                assert_rgba8_near(
                    got,
                    clear_u8,
                    0,
                    &format!("culled tile={tid} right={is_right} ({x},{y})"),
                );
                culled_px += 1;
            } else {
                let rgb = if is_right {
                    expected_right[tid]
                } else {
                    expected_left[tid]
                };
                let prim_id = tid * 2 + usize::from(is_right);
                let exp = [
                    (rgb[0] * 255.0).round() as u8,
                    (rgb[1] * 255.0).round() as u8,
                    (rgb[2] * 255.0).round() as u8,
                    (((prim_id + 1) as f32 / 64.0) * 255.0).round() as u8,
                ];
                assert_rgba8_near(
                    got,
                    exp,
                    1,
                    &format!("surviving tile={tid} right={is_right} prim_id={prim_id} ({x},{y})"),
                );
                surviving_px += 1;
            }
        }
    }

    assert_eq!(surviving_px, 2048);
    assert_eq!(culled_px, 2048);

    eprintln!(
        "[entry775] as_ms_perprim_cull PASS on `{}`: surviving_px={surviving_px}/2048 culled_px={culled_px}/2048 total=4096/4096",
        caps.device_name,
    );

    cleanup_and_check_leaks(&mut exec, &res_ids, "as_ms_perprim_cull");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: 16-Frame Streaming Upload Ring & Deferred Destruction Endurance
// ============================================================================

#[test]
fn entry775_16frame_streaming_upload_ring_endurance_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("16frame_streaming_ring") else {
        return;
    };

    const FRAMES: u32 = 16;
    const RING_DEPTH: usize = 3;
    const RT_W: u32 = 32;
    const RT_H: u32 = 32;
    const FENCE_RING: u64 = 775_900;

    let cs_hlsl = r#"
        StructuredBuffer<uint> ParamsIn : register(t0);
        RWTexture2D<float4> UavOut : register(u0);

        [numthreads(8, 8, 1)]
        void cs_main(uint3 tid : SV_DispatchThreadID) {
            if (tid.x < 32u && tid.y < 32u) {
                uint seed = ParamsIn[0];
                uint salt = ParamsIn[1];
                uint r = (seed * 19u + tid.x * 5u + salt) & 255u;
                uint g = (seed * 37u + tid.y * 7u + 13u) & 255u;
                uint b = (seed * 53u + ((tid.x ^ tid.y) * 3u) + 29u) & 255u;
                UavOut[tid.xy] = float4(float(r) / 255.0f, float(g) / 255.0f, float(b) / 255.0f, 1.0f);
            }
        }
    "#;

    let vs_hlsl = r#"
        struct VsOut {
            float4 pos : SV_Position;
            float2 uv  : TEXCOORD0;
        };

        VsOut vs_main(uint vid : SV_VertexID) {
            VsOut o;
            float2 p = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
            o.pos = float4(p, 0.0f, 1.0f);
            o.uv = float2(p.x * 0.5f + 0.5f, 0.5f - p.y * 0.5f);
            return o;
        }
    "#;

    let ps_hlsl = r#"
        Texture2D<float4> SrcTex : register(t0);
        SamplerState PointSamp : register(s0);

        struct PsIn {
            float4 pos : SV_Position;
            float2 uv  : TEXCOORD0;
        };

        float4 ps_main(PsIn inp) : SV_Target0 {
            return SrcTex.SampleLevel(PointSamp, inp.uv, 0.0f);
        }
    "#;

    let (cs_spv, cs_binds) = compile_hlsl_stage(
        "entry775_ring_cs.hlsl",
        cs_hlsl,
        "cs_main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, _) = compile_hlsl_stage(
        "entry775_ring_vs.hlsl",
        vs_hlsl,
        "vs_main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_binds) = compile_hlsl_stage(
        "entry775_ring_ps.hlsl",
        ps_hlsl,
        "ps_main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const PSO_CS: u64 = 775_310;
    const PSO_GFX: u64 = 775_311;

    let cs_pso = D3d12ExecComputePsoSpec {
        id: PSO_CS,
        cs_spirv: cs_spv,
        bindings: cs_binds.clone(),
    };
    let gfx_pso = base_gfx_pso(
        PSO_GFX,
        vs_spv,
        ps_spv,
        ps_binds.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    exec.create_fence(FENCE_RING, 0)
        .expect("create timeline fence FENCE_RING");

    let rt_pitch = aligned_pitch(RT_W * 4);
    let rb_bytes = u64::from(rt_pitch) * u64::from(RT_H);

    struct InFlightFrame {
        frame_idx: u32,
        fence_val: u64,
        rb_id: u64,
        res_ids: Vec<u64>,
    }

    let verify_and_retire =
        |exec: &mut D3d12VkExecutor, item: InFlightFrame, frames_verified: &mut u32| {
            exec.fence_wait_cpu(FENCE_RING, item.fence_val)
                .unwrap_or_else(|e| {
                    panic!(
                        "fence_wait_cpu frame {} val {} failed: {e:?}",
                        item.frame_idx, item.fence_val
                    )
                });
            let out_bytes = exec
                .readback_buffer_slice_nowait(item.rb_id, 0, rb_bytes as usize)
                .unwrap_or_else(|e| {
                    panic!(
                        "readback_buffer_slice_nowait frame {} failed: {e:?}",
                        item.frame_idx
                    )
                });
            let seed = item.frame_idx + 1;
            let salt = (item.frame_idx * 11 + 7) & 255;
            for y in 0..RT_H {
                for x in 0..RT_W {
                    let got = read_rgba8(&out_bytes, rt_pitch as usize, x, y);
                    let exp = [
                        ((seed * 19 + x * 5 + salt) & 255) as u8,
                        ((seed * 37 + y * 7 + 13) & 255) as u8,
                        ((seed * 53 + ((x ^ y) * 3) + 29) & 255) as u8,
                        255u8,
                    ];
                    assert_eq!(
                        got, exp,
                        "16-frame ring frame {} pixel ({x},{y}): got={got:?} exp={exp:?}",
                        item.frame_idx
                    );
                }
            }
            *frames_verified += 1;
            for &rid in &item.res_ids {
                exec.destroy_resource(rid);
            }
            exec.retire_completed();
        };

    let mut in_flight: VecDeque<InFlightFrame> = VecDeque::with_capacity(RING_DEPTH + 1);
    let mut frames_verified = 0u32;
    let mut total_transients = 0usize;
    let mut peak_slabs_first_half = 0usize;
    let mut peak_slabs_second_half = 0usize;
    let mut peak_resident_first_half = 0u64;
    let mut peak_resident_second_half = 0u64;
    let mut peak_recycled_count = 0usize;
    let mut peak_recycled_bytes = 0u64;

    let cs_srv_bind = find_binding(&cs_binds, 2, 0);
    let cs_uav_bind = find_binding(&cs_binds, 10, 0);
    let ps_srv_bind = find_binding(&ps_binds, 1, 0);
    let ps_smp_bind = find_binding(&ps_binds, 3, 0);

    for frame in 0..FRAMES {
        if in_flight.len() >= RING_DEPTH {
            if let Some(old) = in_flight.pop_front() {
                verify_and_retire(&mut exec, old, &mut frames_verified);
            }
        }

        let base_id = 775_400 + u64::from(frame) * 32;
        let id_upload = base_id + 1;
        let id_param_srv = base_id + 2;
        let id_uav_tex = base_id + 3;
        let id_rtv_tex = base_id + 4;
        let id_aux_tex = base_id + 5;
        let id_churn_up = base_id + 6;
        let id_churn_dst = base_id + 7;
        let id_rb = base_id + 8;

        let frame_res_ids = vec![
            id_upload,
            id_param_srv,
            id_uav_tex,
            id_rtv_tex,
            id_aux_tex,
            id_churn_up,
            id_churn_dst,
            id_rb,
        ];
        total_transients += frame_res_ids.len();

        let resources = vec![
            make_buffer_spec(id_upload, 4096, true, false),
            make_buffer_spec(id_param_srv, 4096, false, false),
            make_tex2d_spec(id_uav_tex, RT_W, RT_H, DXGI_FORMAT_R8G8B8A8_UNORM, false),
            make_tex2d_spec(id_rtv_tex, RT_W, RT_H, DXGI_FORMAT_R8G8B8A8_UNORM, true),
            make_tex2d_spec(id_aux_tex, RT_W, RT_H, DXGI_FORMAT_R16G16B16A16_FLOAT, true),
            make_buffer_spec(id_churn_up, 64 * 1024, true, false),
            make_buffer_spec(id_churn_dst, 64 * 1024, false, false),
            make_buffer_spec(id_rb, rb_bytes, false, true),
        ];

        let seed = frame + 1;
        let salt = (frame * 11 + 7) & 255;
        let param_bytes = pack_u32_slice(&[seed, salt, 0, 0]);
        let churn_bytes = vec![(frame & 0xFF) as u8; 4096];

        let cmds = vec![
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: id_param_srv,
                dst_offset: 0,
                src_id: id_upload,
                src_offset: 0,
                num_bytes: 16,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: id_churn_dst,
                dst_offset: 0,
                src_id: id_churn_up,
                src_offset: 0,
                num_bytes: 4096,
            },
            barrier_cmd(
                id_param_srv,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            ),
            D3d12ExecCommand::Dispatch {
                pso_id: PSO_CS,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: cs_srv_bind,
                        kind: 2,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: id_param_srv,
                            offset: 0,
                            size: 16,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: cs_uav_bind,
                        kind: 10,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageImage {
                            resource_id: id_uav_tex,
                            mip_slice: 0,
                            first_array_slice: 0,
                            array_size: 1,
                            view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                        },
                    },
                ],
                x: RT_W / 8,
                y: RT_H / 8,
                z: 1,
            },
            barrier_cmd(
                id_uav_tex,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            ),
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(id_rtv_tex, 0)],
                dsv: None,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: id_rtv_tex,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 0.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_GFX,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: ps_srv_bind,
                        kind: 1,
                        stages: SHADER_STAGE_PIXEL_BIT,
                        payload: D3d12ExecResolvedBinding::TextureSrv {
                            resource_id: id_uav_tex,
                            dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                            most_detailed_mip: 0,
                            mip_levels: 1,
                            first_array_slice: 0,
                            array_size: 1,
                            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: ps_smp_bind,
                        kind: 3,
                        stages: SHADER_STAGE_PIXEL_BIT,
                        payload: point_clamp_sampler(),
                    },
                ],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            barrier_cmd(
                id_rtv_tex,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: id_rb,
                dst_offset: 0,
                row_pitch: rt_pitch,
                width: RT_W,
                height: RT_H,
                src_tex_id: id_rtv_tex,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let fence_val = u64::from(frame + 1);
        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[(id_upload, &param_bytes), (id_churn_up, &churn_bytes)],
            &[],
            std::slice::from_ref(&gfx_pso),
            std::slice::from_ref(&cs_pso),
            &cmds,
            &[],
            &[(FENCE_RING, fence_val)],
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("16-frame ring frame {frame} submit failed: {e:?}"));

        let stats = exec.ring_retirement_stats();
        let rec = exec.recycled_slab_stats();
        peak_recycled_count = peak_recycled_count.max(rec.0);
        peak_recycled_bytes = peak_recycled_bytes.max(rec.1);

        if frame < FRAMES / 2 {
            peak_slabs_first_half = peak_slabs_first_half.max(stats.active_slab_count);
            peak_resident_first_half = peak_resident_first_half.max(stats.resident_slab_bytes);
        } else {
            peak_slabs_second_half = peak_slabs_second_half.max(stats.active_slab_count);
            peak_resident_second_half = peak_resident_second_half.max(stats.resident_slab_bytes);
        }

        in_flight.push_back(InFlightFrame {
            frame_idx: frame,
            fence_val,
            rb_id: id_rb,
            res_ids: frame_res_ids,
        });
    }

    while let Some(item) = in_flight.pop_front() {
        verify_and_retire(&mut exec, item, &mut frames_verified);
    }

    assert_eq!(frames_verified, FRAMES);
    assert_eq!(total_transients, FRAMES as usize * 8);
    assert!(
        peak_slabs_second_half <= peak_slabs_first_half.saturating_add(2),
        "slab count grew monotonically across 16 frames: first_half={peak_slabs_first_half} second_half={peak_slabs_second_half}"
    );
    assert!(
        peak_resident_second_half <= peak_resident_first_half.saturating_add(32 * 1024 * 1024),
        "resident slab bytes grew monotonically across 16 frames: first_half={peak_resident_first_half} second_half={peak_resident_second_half}"
    );

    exec.destroy_fence(FENCE_RING);
    cleanup_and_check_leaks(&mut exec, &[], "16frame_streaming_ring");

    eprintln!(
        "[entry775] 16frame_streaming_ring PASS on `{}`: frames={frames_verified}/{FRAMES} transients={total_transients} slabs_h1={peak_slabs_first_half} slabs_h2={peak_slabs_second_half} res_h1={peak_resident_first_half}B res_h2={peak_resident_second_half}B peak_recycled=({peak_recycled_count}, {peak_recycled_bytes}B)",
        caps.device_name,
    );

    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
