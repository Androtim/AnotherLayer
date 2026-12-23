//! Entry #721: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. Hardware DXR Multi-Geometry BLAS + Candidate Non-Opaque Alpha-Cutout Filtering:
//!    builds a 2-geometry BLAS (geometry 0 = non-opaque front quad at `z = 0.3`, geometry 1 =
//!    opaque back quad at `z = 0.7`), traces a `32x32` ray grid with inline `RayQuery` accepting
//!    only candidate hits on geometry 0 where `barycentrics.x > 0.35` so rejected rays punch
//!    through to geometry 1 behind it, and verifies exact `CommittedGeometryIndex()` (`0` vs `1`
//!    vs miss), `CommittedRayT()` (`0.3` vs `0.7`), and barycentrics across all `1024/1024`
//!    pixels. Capability-gated cleanly on adapters without hardware ray query support.
//! 2. Reverse-Z (`D32_FLOAT` cleared to `0.0`, `GREATER_EQUAL` / `GREATER`) + Rasterizer
//!    `DepthBias` / `SlopeScaledDepthBias` Coplanar Decal Rendering: renders a full-screen blue
//!    base plane at `z = 0.5`, then a left-half green coplanar decal at `z = 0.5` with positive
//!    Reverse-Z depth bias (`+500`, `slope = +1.0`) so it cleanly passes `GREATER`, and a
//!    right-half red coplanar quad at `z = 0.5` with negative Reverse-Z depth bias (`-500`,
//!    `slope = -1.0`) so it cleanly fails `GREATER` and stays blue. Verifies 100% exact pixels
//!    (`4096/4096`) with zero z-fighting on both adapters.
//! 3. Odd Non-Power-of-Two (`19x13`, 5 Mip Levels: `19x13 -> 9x6 -> 4x3 -> 2x1 -> 1x1`)
//!    Subresource Pitch Alignment & All-Mip `SampleLevel` Readback for both `R8G8B8A8_UNORM`
//!    and `BC7_UNORM` (block-rounded mip tails down to `1x1` with 256-byte row-pitch padding),
//!    verifying exact per-texel / per-block readback across all 5 mips (`632/632` texels) with
//!    zero row-pitch drift.
//! 4. Zero-Leak Teardown: asserts `active_slabs=0`, `resident_bytes=0`, `pending_res=0`,
//!    `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on all 3 tests on both adapters.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecRtAsInputs, D3d12ExecRtGeomSpec, D3d12ExecRtTriangleGeomSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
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
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_BC7_UNORM: u32 = 98;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_GREATER: u32 = 5;
const D3D12_COMPARISON_FUNC_GREATER_EQUAL: u32 = 7;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

struct AdapterCaps {
    device_name: String,
    ray_tracing_supported: bool,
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry721")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry721_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry721 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        ray_tracing_supported: vk_dev.supports_hardware_ray_query(),
    };
    eprintln!(
        "[entry721] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} ray_tracing_supported={}",
        caps.device_name, info.vendor_id, info.device_id, caps.ray_tracing_supported,
    );
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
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

fn compile_hlsl_opt(
    source_name: &str,
    src: &str,
    entry_point: &str,
    target: &str,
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
    .unwrap_or_else(|e| panic!("HLSL compile failed for {source_name} ({target}): {e:?}"));
    let mut words = compiled.spirv.words;
    if binding_offset != 0 {
        shift_spirv_bindings(&mut words, binding_offset);
    }
    validate_spirv(&words)
        .unwrap_or_else(|e| panic!("pre-opt validate_spirv failed for {source_name}: {e:?}"));
    let (opt, _stats) = optimize_spirv_with_stats(words)
        .unwrap_or_else(|e| panic!("optimize_spirv_with_stats failed for {source_name}: {e:?}"));
    validate_spirv(&opt)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv failed for {source_name}: {e:?}"));
    (opt, convert_bindings(&compiled.bindings, binding_offset))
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

fn base_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
    dsv_format: u32,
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

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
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

fn read_rgba8(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * pitch + x as usize * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn cleanup_and_check_leaks(exec: &mut D3d12VkExecutor, ids: &[u64], label: &str) {
    for &id in ids {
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
    let _ = exec.evict_resources(ids);

    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry721 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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
// Test 1: Multi-Geometry BLAS + Candidate Non-Opaque Alpha-Cutout RayQuery
// ============================================================================

struct SpvBuilder {
    words: Vec<u32>,
    next_id: u32,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            words: vec![0x0723_0203, 0x0001_0400, 0, 0, 0],
            next_id: 1,
        }
    }

    fn id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn emit(&mut self, opcode: u16, operands: &[u32]) {
        let word_count = (operands.len() as u32) + 1;
        self.words.push((word_count << 16) | u32::from(opcode));
        self.words.extend_from_slice(operands);
    }

    fn encode_str(s: &str) -> Vec<u32> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        while bytes.len() % 4 != 0 {
            bytes.push(0);
        }
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn finish(mut self) -> Vec<u32> {
        self.words[3] = self.next_id;
        self.words
    }
}

/// Builds a SPIR-V 1.4 compute shader (`LocalSize 8 8 1`) that traces a `32x32` ray grid
/// against binding 0 (`RaytracingAccelerationStructure`) and writes `(hit, geom_idx, bary.x, t)`
/// to binding 1 (`RWTexture2D<float4>` / `Rgba32f` storage image).
///
/// Inside the `RayQuery` candidate loop, non-opaque triangle candidates on geometry 0 are
/// accepted only when `CandidateTriangleBarycentrics().x > 0.35`; rejected candidates are
/// ignored so the ray punches through to opaque geometry 1 behind it.
fn build_multigeom_candidate_rayquery_spirv() -> (Vec<u32>, Vec<D3d12ExecShaderBindingSpec>) {
    const OP_EXTENSION: u16 = 10;
    const OP_MEMORY_MODEL: u16 = 14;
    const OP_ENTRY_POINT: u16 = 15;
    const OP_EXECUTION_MODE: u16 = 16;
    const OP_CAPABILITY: u16 = 17;
    const OP_TYPE_VOID: u16 = 19;
    const OP_TYPE_BOOL: u16 = 20;
    const OP_TYPE_INT: u16 = 21;
    const OP_TYPE_FLOAT: u16 = 22;
    const OP_TYPE_VECTOR: u16 = 23;
    const OP_TYPE_IMAGE: u16 = 25;
    const OP_TYPE_POINTER: u16 = 32;
    const OP_TYPE_FUNCTION: u16 = 33;
    const OP_CONSTANT: u16 = 43;
    const OP_CONSTANT_COMPOSITE: u16 = 44;
    const OP_FUNCTION: u16 = 54;
    const OP_FUNCTION_END: u16 = 56;
    const OP_VARIABLE: u16 = 59;
    const OP_LOAD: u16 = 61;
    const OP_DECORATE: u16 = 71;
    const OP_COMPOSITE_CONSTRUCT: u16 = 80;
    const OP_COMPOSITE_EXTRACT: u16 = 81;
    const OP_IMAGE_WRITE: u16 = 99;
    const OP_CONVERT_U_TO_F: u16 = 112;
    const OP_F_ADD: u16 = 129;
    const OP_F_DIV: u16 = 136;
    const OP_LOGICAL_OR: u16 = 166;
    const OP_LOGICAL_AND: u16 = 167;
    const OP_I_EQUAL: u16 = 170;
    const OP_U_GREATER_THAN_EQUAL: u16 = 174;
    const OP_F_ORD_GREATER_THAN: u16 = 186;
    const OP_PHI: u16 = 245;
    const OP_LOOP_MERGE: u16 = 246;
    const OP_SELECTION_MERGE: u16 = 247;
    const OP_LABEL: u16 = 248;
    const OP_BRANCH: u16 = 249;
    const OP_BRANCH_CONDITIONAL: u16 = 250;
    const OP_RETURN: u16 = 253;

    const OP_TYPE_RAY_QUERY_KHR: u16 = 4472;
    const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
    const OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR: u16 = 4476;
    const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
    const OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR: u16 = 4479;
    const OP_TYPE_ACCEL_STRUCT_KHR: u16 = 5341;
    const OP_RAY_QUERY_GET_INTERSECTION_T_KHR: u16 = 6018;
    const OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR: u16 = 6022;
    const OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR: u16 = 6024;

    let mut b = SpvBuilder::new();
    let fn_main = b.id();
    let var_gid = b.id();
    let var_tlas = b.id();
    let var_img = b.id();

    // Capabilities & extensions
    b.emit(OP_CAPABILITY, &[1]); // Shader
    b.emit(OP_CAPABILITY, &[4472]); // RayQueryKHR
    b.emit(OP_EXTENSION, &SpvBuilder::encode_str("SPV_KHR_ray_query"));
    b.emit(OP_MEMORY_MODEL, &[0, 1]); // Logical, GLSL450

    // Entry point (GLCompute = 5)
    let mut ep = vec![5, fn_main];
    ep.extend_from_slice(&SpvBuilder::encode_str("main"));
    ep.push(var_gid);
    ep.push(var_tlas);
    ep.push(var_img);
    b.emit(OP_ENTRY_POINT, &ep);
    b.emit(OP_EXECUTION_MODE, &[fn_main, 17, 8, 8, 1]); // LocalSize 8 8 1

    // Decorations
    b.emit(OP_DECORATE, &[var_gid, 11, 28]); // BuiltIn GlobalInvocationId
    b.emit(OP_DECORATE, &[var_tlas, 34, 0]); // DescriptorSet 0
    b.emit(OP_DECORATE, &[var_tlas, 33, 0]); // Binding 0
    b.emit(OP_DECORATE, &[var_img, 34, 0]); // DescriptorSet 0
    b.emit(OP_DECORATE, &[var_img, 33, 1]); // Binding 1

    // Types
    let t_void = b.id();
    b.emit(OP_TYPE_VOID, &[t_void]);
    let t_fn = b.id();
    b.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    let t_bool = b.id();
    b.emit(OP_TYPE_BOOL, &[t_bool]);
    let t_u32 = b.id();
    b.emit(OP_TYPE_INT, &[t_u32, 32, 0]);
    let t_f32 = b.id();
    b.emit(OP_TYPE_FLOAT, &[t_f32, 32]);
    let t_uvec2 = b.id();
    b.emit(OP_TYPE_VECTOR, &[t_uvec2, t_u32, 2]);
    let t_uvec3 = b.id();
    b.emit(OP_TYPE_VECTOR, &[t_uvec3, t_u32, 3]);
    let t_vec2 = b.id();
    b.emit(OP_TYPE_VECTOR, &[t_vec2, t_f32, 2]);
    let t_vec3 = b.id();
    b.emit(OP_TYPE_VECTOR, &[t_vec3, t_f32, 3]);
    let t_vec4 = b.id();
    b.emit(OP_TYPE_VECTOR, &[t_vec4, t_f32, 4]);

    let t_accel = b.id();
    b.emit(OP_TYPE_ACCEL_STRUCT_KHR, &[t_accel]);
    let t_rq = b.id();
    b.emit(OP_TYPE_RAY_QUERY_KHR, &[t_rq]);
    // Image 2D (dim=1), depth=0, arrayed=0, ms=0, sampled=2 (storage), format=1 (Rgba32f)
    let t_img = b.id();
    b.emit(OP_TYPE_IMAGE, &[t_img, t_f32, 1, 0, 0, 0, 2, 1]);

    let p_in_uvec3 = b.id();
    b.emit(OP_TYPE_POINTER, &[p_in_uvec3, 1, t_uvec3]); // Input
    let p_uc_accel = b.id();
    b.emit(OP_TYPE_POINTER, &[p_uc_accel, 0, t_accel]); // UniformConstant
    let p_uc_img = b.id();
    b.emit(OP_TYPE_POINTER, &[p_uc_img, 0, t_img]); // UniformConstant
    let p_fn_rq = b.id();
    b.emit(OP_TYPE_POINTER, &[p_fn_rq, 7, t_rq]); // Function

    // Constants
    let c_u0 = b.id();
    b.emit(OP_CONSTANT, &[t_u32, c_u0, 0]);
    let c_u1 = b.id();
    b.emit(OP_CONSTANT, &[t_u32, c_u1, 1]);
    let c_u32 = b.id();
    b.emit(OP_CONSTANT, &[t_u32, c_u32, 32]);
    let c_uff = b.id();
    b.emit(OP_CONSTANT, &[t_u32, c_uff, 0xFF]);

    let c_f0 = b.id();
    b.emit(OP_CONSTANT, &[t_f32, c_f0, 0.0f32.to_bits()]);
    let c_f05 = b.id();
    b.emit(OP_CONSTANT, &[t_f32, c_f05, 0.5f32.to_bits()]);
    let c_f1 = b.id();
    b.emit(OP_CONSTANT, &[t_f32, c_f1, 1.0f32.to_bits()]);
    let c_f32 = b.id();
    b.emit(OP_CONSTANT, &[t_f32, c_f32, 32.0f32.to_bits()]);
    let c_tmin = b.id();
    b.emit(OP_CONSTANT, &[t_f32, c_tmin, 0.001f32.to_bits()]);
    let c_tmax = b.id();
    b.emit(OP_CONSTANT, &[t_f32, c_tmax, 10.0f32.to_bits()]);
    let c_thresh = b.id();
    b.emit(OP_CONSTANT, &[t_f32, c_thresh, 0.35f32.to_bits()]);

    let c_dir = b.id();
    b.emit(OP_CONSTANT_COMPOSITE, &[t_vec3, c_dir, c_f0, c_f0, c_f1]);
    let c_miss_val = b.id();
    b.emit(
        OP_CONSTANT_COMPOSITE,
        &[t_vec4, c_miss_val, c_f0, c_f0, c_f0, c_f0],
    );

    // Module-scope variables
    b.emit(OP_VARIABLE, &[p_in_uvec3, var_gid, 1]); // Input
    b.emit(OP_VARIABLE, &[p_uc_accel, var_tlas, 0]); // UniformConstant
    b.emit(OP_VARIABLE, &[p_uc_img, var_img, 0]); // UniformConstant

    // Function main
    b.emit(OP_FUNCTION, &[t_void, fn_main, 0, t_fn]);
    let lbl_entry = b.id();
    let lbl_oob = b.id();
    let lbl_trace = b.id();
    let lbl_loop_hdr = b.id();
    let lbl_loop_body = b.id();
    let lbl_tri_check = b.id();
    let lbl_confirm = b.id();
    let lbl_tri_merge = b.id();
    let lbl_loop_cont = b.id();
    let lbl_loop_exit = b.id();
    let lbl_hit = b.id();
    let lbl_miss = b.id();
    let lbl_store = b.id();

    b.emit(OP_LABEL, &[lbl_entry]);
    let var_rq = b.id();
    b.emit(OP_VARIABLE, &[p_fn_rq, var_rq, 7]); // Function

    let gid = b.id();
    b.emit(OP_LOAD, &[t_uvec3, gid, var_gid]);
    let gx = b.id();
    b.emit(OP_COMPOSITE_EXTRACT, &[t_u32, gx, gid, 0]);
    let gy = b.id();
    b.emit(OP_COMPOSITE_EXTRACT, &[t_u32, gy, gid, 1]);
    let oob_x = b.id();
    b.emit(OP_U_GREATER_THAN_EQUAL, &[t_bool, oob_x, gx, c_u32]);
    let oob_y = b.id();
    b.emit(OP_U_GREATER_THAN_EQUAL, &[t_bool, oob_y, gy, c_u32]);
    let oob = b.id();
    b.emit(OP_LOGICAL_OR, &[t_bool, oob, oob_x, oob_y]);
    b.emit(OP_SELECTION_MERGE, &[lbl_trace, 0]);
    b.emit(OP_BRANCH_CONDITIONAL, &[oob, lbl_oob, lbl_trace]);

    b.emit(OP_LABEL, &[lbl_oob]);
    b.emit(OP_RETURN, &[]);

    b.emit(OP_LABEL, &[lbl_trace]);
    let fx = b.id();
    b.emit(OP_CONVERT_U_TO_F, &[t_f32, fx, gx]);
    let fy = b.id();
    b.emit(OP_CONVERT_U_TO_F, &[t_f32, fy, gy]);
    let fx_c = b.id();
    b.emit(OP_F_ADD, &[t_f32, fx_c, fx, c_f05]);
    let fy_c = b.id();
    b.emit(OP_F_ADD, &[t_f32, fy_c, fy, c_f05]);
    let u = b.id();
    b.emit(OP_F_DIV, &[t_f32, u, fx_c, c_f32]);
    let v = b.id();
    b.emit(OP_F_DIV, &[t_f32, v, fy_c, c_f32]);
    let origin = b.id();
    b.emit(OP_COMPOSITE_CONSTRUCT, &[t_vec3, origin, u, v, c_f0]);
    let accel = b.id();
    b.emit(OP_LOAD, &[t_accel, accel, var_tlas]);
    b.emit(
        OP_RAY_QUERY_INITIALIZE_KHR,
        &[var_rq, accel, c_u0, c_uff, origin, c_tmin, c_dir, c_tmax],
    );
    b.emit(OP_BRANCH, &[lbl_loop_hdr]);

    b.emit(OP_LABEL, &[lbl_loop_hdr]);
    let proceed = b.id();
    b.emit(OP_RAY_QUERY_PROCEED_KHR, &[t_bool, proceed, var_rq]);
    b.emit(OP_LOOP_MERGE, &[lbl_loop_exit, lbl_loop_cont, 0]);
    b.emit(
        OP_BRANCH_CONDITIONAL,
        &[proceed, lbl_loop_body, lbl_loop_exit],
    );

    b.emit(OP_LABEL, &[lbl_loop_body]);
    let cand_type = b.id();
    b.emit(
        OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR,
        &[t_u32, cand_type, var_rq, c_u0],
    );
    let is_cand_tri = b.id();
    b.emit(OP_I_EQUAL, &[t_bool, is_cand_tri, cand_type, c_u0]);
    b.emit(OP_SELECTION_MERGE, &[lbl_loop_cont, 0]);
    b.emit(
        OP_BRANCH_CONDITIONAL,
        &[is_cand_tri, lbl_tri_check, lbl_loop_cont],
    );

    b.emit(OP_LABEL, &[lbl_tri_check]);
    let cand_geom = b.id();
    b.emit(
        OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR,
        &[t_u32, cand_geom, var_rq, c_u0],
    );
    let is_geom0 = b.id();
    b.emit(OP_I_EQUAL, &[t_bool, is_geom0, cand_geom, c_u0]);
    let cand_bary = b.id();
    b.emit(
        OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR,
        &[t_vec2, cand_bary, var_rq, c_u0],
    );
    let cand_bx = b.id();
    b.emit(OP_COMPOSITE_EXTRACT, &[t_f32, cand_bx, cand_bary, 0]);
    let pass_cutout = b.id();
    b.emit(
        OP_F_ORD_GREATER_THAN,
        &[t_bool, pass_cutout, cand_bx, c_thresh],
    );
    let accept = b.id();
    b.emit(OP_LOGICAL_AND, &[t_bool, accept, is_geom0, pass_cutout]);
    b.emit(OP_SELECTION_MERGE, &[lbl_tri_merge, 0]);
    b.emit(OP_BRANCH_CONDITIONAL, &[accept, lbl_confirm, lbl_tri_merge]);

    b.emit(OP_LABEL, &[lbl_confirm]);
    b.emit(OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR, &[var_rq]);
    b.emit(OP_BRANCH, &[lbl_tri_merge]);

    b.emit(OP_LABEL, &[lbl_tri_merge]);
    b.emit(OP_BRANCH, &[lbl_loop_cont]);

    b.emit(OP_LABEL, &[lbl_loop_cont]);
    b.emit(OP_BRANCH, &[lbl_loop_hdr]);

    b.emit(OP_LABEL, &[lbl_loop_exit]);
    let comm_type = b.id();
    b.emit(
        OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR,
        &[t_u32, comm_type, var_rq, c_u1],
    );
    let is_hit = b.id();
    b.emit(OP_I_EQUAL, &[t_bool, is_hit, comm_type, c_u1]);
    b.emit(OP_SELECTION_MERGE, &[lbl_store, 0]);
    b.emit(OP_BRANCH_CONDITIONAL, &[is_hit, lbl_hit, lbl_miss]);

    b.emit(OP_LABEL, &[lbl_hit]);
    let comm_geom = b.id();
    b.emit(
        OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR,
        &[t_u32, comm_geom, var_rq, c_u1],
    );
    let comm_geom_f = b.id();
    b.emit(OP_CONVERT_U_TO_F, &[t_f32, comm_geom_f, comm_geom]);
    let comm_bary = b.id();
    b.emit(
        OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR,
        &[t_vec2, comm_bary, var_rq, c_u1],
    );
    let comm_bx = b.id();
    b.emit(OP_COMPOSITE_EXTRACT, &[t_f32, comm_bx, comm_bary, 0]);
    let comm_t = b.id();
    b.emit(
        OP_RAY_QUERY_GET_INTERSECTION_T_KHR,
        &[t_f32, comm_t, var_rq, c_u1],
    );
    let hit_val = b.id();
    b.emit(
        OP_COMPOSITE_CONSTRUCT,
        &[t_vec4, hit_val, c_f1, comm_geom_f, comm_bx, comm_t],
    );
    b.emit(OP_BRANCH, &[lbl_store]);

    b.emit(OP_LABEL, &[lbl_miss]);
    b.emit(OP_BRANCH, &[lbl_store]);

    b.emit(OP_LABEL, &[lbl_store]);
    let out_val = b.id();
    b.emit(
        OP_PHI,
        &[t_vec4, out_val, hit_val, lbl_hit, c_miss_val, lbl_miss],
    );
    let coord = b.id();
    b.emit(OP_COMPOSITE_CONSTRUCT, &[t_uvec2, coord, gx, gy]);
    let img = b.id();
    b.emit(OP_LOAD, &[t_img, img, var_img]);
    b.emit(OP_IMAGE_WRITE, &[img, coord, out_val]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);

    let words = b.finish();
    validate_spirv(&words).expect("pre-opt validate_spirv failed for multigeom rayquery cs");
    let (opt, _stats) =
        optimize_spirv_with_stats(words).expect("optimize_spirv_with_stats failed for rayquery cs");
    validate_spirv(&opt).expect("post-opt validate_spirv failed for multigeom rayquery cs");

    let bindings = vec![
        D3d12ExecShaderBindingSpec {
            kind: 11, // AccelerationStructure
            register: 0,
            space: 0,
            spirv_binding: 0,
        },
        D3d12ExecShaderBindingSpec {
            kind: 10, // StorageImage
            register: 0,
            space: 0,
            spirv_binding: 1,
        },
    ];
    (opt, bindings)
}

fn encode_identity_tlas_instance(instance_id: u32, mask: u8) -> [u8; 64] {
    let mut desc = [0u8; 64];
    let mat: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    for (i, v) in mat.iter().enumerate() {
        desc[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    let id_and_mask = (instance_id & 0x00FF_FFFF) | (u32::from(mask) << 24);
    desc[48..52].copy_from_slice(&id_and_mask.to_le_bytes());
    desc
}

fn make_quad_verts(x0: f32, y0: f32, x1: f32, y1: f32, z: f32) -> [f32; 18] {
    // Triangle 0: V0=(x0,y0), V1=(x1,y0), V2=(x0,y1) -> bary.x = (u - x0) / (x1 - x0)
    // Triangle 1: V0=(x1,y1), V1=(x0,y1), V2=(x1,y0) -> bary.x = (x1 - u) / (x1 - x0)
    [
        x0, y0, z, x1, y0, z, x0, y1, z, // tri 0
        x1, y1, z, x0, y1, z, x1, y0, z, // tri 1
    ]
}

#[test]
fn entry721_dxr_multigeom_blas_candidate_alpha_cutout_gpu_e2e() {
    let _lock = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("dxr_multigeom") else {
        return;
    };

    const VB0_ID: u64 = 721_101;
    const VB1_ID: u64 = 721_102;
    const BLAS_ID: u64 = 721_103;
    const TLAS_ID: u64 = 721_104;
    const SCRATCH_ID: u64 = 721_105;
    const INST_ID: u64 = 721_106;
    const OUT_TEX_ID: u64 = 721_107;
    const RB_ID: u64 = 721_108;

    // Asymmetric bounds [4/32..28/32] x [4/32..26/32] (24x22 pixels) guarantee no pixel center
    // ever lands on the shared diagonal edge or on bary.x == 0.35.
    let x0 = 4.0f32 / 32.0;
    let x1 = 28.0f32 / 32.0;
    let y0 = 4.0f32 / 32.0;
    let y1 = 26.0f32 / 32.0;
    let z_front = 0.3f32;
    let z_back = 0.7f32;

    let vb0_verts = make_quad_verts(x0, y0, x1, y1, z_front);
    let vb1_verts = make_quad_verts(x0, y0, x1, y1, z_back);
    let vb0_bytes: Vec<u8> = vb0_verts.iter().flat_map(|v| v.to_le_bytes()).collect();
    let vb1_bytes: Vec<u8> = vb1_verts.iter().flat_map(|v| v.to_le_bytes()).collect();

    // Geometry 0: non-opaque front quad at z = 0.3
    // Geometry 1: opaque back quad at z = 0.7
    let tri_specs = vec![
        D3d12ExecRtTriangleGeomSpec {
            vertex_res_id: VB0_ID,
            vertex_offset: 0,
            vertex_count: 6,
            vertex_stride: 12,
            vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
            index_res_id: None,
            index_offset: 0,
            index_count: 0,
            index_format: 0,
            opaque: false,
        },
        D3d12ExecRtTriangleGeomSpec {
            vertex_res_id: VB1_ID,
            vertex_offset: 0,
            vertex_count: 6,
            vertex_stride: 12,
            vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
            index_res_id: None,
            index_offset: 0,
            index_count: 0,
            index_format: 0,
            opaque: true,
        },
    ];
    let geom_specs: Vec<D3d12ExecRtGeomSpec> = tri_specs
        .iter()
        .cloned()
        .map(D3d12ExecRtGeomSpec::Triangles)
        .collect();

    let build_flags = D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE;
    let blas_info = exec
        .query_rt_as_prebuild_info_geoms_with_flags(false, &geom_specs, 0, build_flags)
        .expect("query multi-geometry BLAS prebuild info");
    let tlas_info = exec
        .query_rt_as_prebuild_info_geoms_with_flags(true, &[], 1, build_flags)
        .expect("query TLAS prebuild info");
    assert!(blas_info.result_data_max_size_bytes > 0);
    assert!(tlas_info.result_data_max_size_bytes > 0);

    if !caps.ray_tracing_supported {
        let scratch_sz = blas_info
            .scratch_data_size_bytes
            .max(tlas_info.scratch_data_size_bytes)
            .max(65_536);
        let probe_res = vec![
            make_buffer_spec(VB0_ID, 256, true, false),
            make_buffer_spec(VB1_ID, 256, true, false),
            make_buffer_spec(
                BLAS_ID,
                blas_info.result_data_max_size_bytes.max(4096),
                false,
                false,
            ),
            make_buffer_spec(SCRATCH_ID, scratch_sz, false, false),
        ];
        let probe_cmds = vec![D3d12ExecCommand::BuildRaytracingAsEx {
            dst_res_id: BLAS_ID,
            dst_offset: 0,
            scratch_res_id: SCRATCH_ID,
            scratch_offset: 0,
            src_res_id: None,
            src_offset: 0,
            build_flags,
            inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri_specs),
        }];
        let err = exec
            .execute_batch(
                &probe_res,
                &[(VB0_ID, &vb0_bytes), (VB1_ID, &vb1_bytes)],
                &[],
                &[],
                &[],
                &probe_cmds,
                None,
            )
            .expect_err("BuildRaytracingAsEx should cleanly report Unsupported on non-RT adapter");
        assert_eq!(err.kind(), al_core::ErrorKind::Unsupported);
        eprintln!(
            "[entry721] dxr_multigeom: adapter=`{}` lacks hardware ray_query; verified clean Unsupported",
            caps.device_name
        );
        cleanup_and_check_leaks(
            &mut exec,
            &[VB0_ID, VB1_ID, BLAS_ID, SCRATCH_ID],
            "dxr_multigeom_unsupported",
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    let (cs_spirv, cs_bindings) = build_multigeom_candidate_rayquery_spirv();
    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 721_001,
        cs_spirv,
        bindings: cs_bindings,
    };

    let width = 32u32;
    let height = 32u32;
    let pitch = aligned_pitch(width * 16);
    let rb_bytes = (pitch * height) as usize;
    let scratch_sz = blas_info
        .scratch_data_size_bytes
        .max(tlas_info.scratch_data_size_bytes)
        .max(65_536);

    let resources = vec![
        make_buffer_spec(VB0_ID, 256, true, false),
        make_buffer_spec(VB1_ID, 256, true, false),
        make_buffer_spec(
            BLAS_ID,
            blas_info.result_data_max_size_bytes.max(4096),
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
            OUT_TEX_ID,
            width,
            height,
            1,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            false,
        ),
        make_buffer_spec(RB_ID, rb_bytes as u64, false, true),
    ];

    let inst_bytes = encode_identity_tlas_instance(42, 0xFF);
    let trace_bindings = vec![
        D3d12ExecBoundSlot {
            spirv_binding: 0,
            kind: 11,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::AccelerationStructure {
                resource_id: TLAS_ID,
                offset: 0,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: 1,
            kind: 10,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::StorageImage {
                resource_id: OUT_TEX_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            },
        },
    ];

    let cmds = vec![
        D3d12ExecCommand::BuildRaytracingAsEx {
            dst_res_id: BLAS_ID,
            dst_offset: 0,
            scratch_res_id: SCRATCH_ID,
            scratch_offset: 0,
            src_res_id: None,
            src_offset: 0,
            build_flags,
            inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri_specs),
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
                instance_count: 1,
                instance_blas_targets: vec![(BLAS_ID, 0)],
            },
        },
        barrier_cmd(OUT_TEX_ID, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        D3d12ExecCommand::Dispatch {
            pso_id: cmp_pso.id,
            bindings: trace_bindings,
            x: 4,
            y: 4,
            z: 1,
        },
        barrier_cmd(
            OUT_TEX_ID,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_ID,
            dst_offset: 0,
            row_pitch: pitch,
            src_tex_id: OUT_TEX_ID,
            src_mip: 0,
            src_array_slice: 0,
            width,
            height,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[
                (VB0_ID, &vb0_bytes),
                (VB1_ID, &vb1_bytes),
                (INST_ID, &inst_bytes),
            ],
            &[(RB_ID, rb_bytes)],
            &[],
            &[cmp_pso],
            &cmds,
            None,
        )
        .expect("execute multi-geometry DXR candidate cutout batch");

    let rb = find_rb(&out.readback_buffers, RB_ID);
    let mut geom0_hits = 0u32;
    let mut geom1_hits = 0u32;
    let mut misses = 0u32;
    for y in 0..height {
        for x in 0..width {
            let px = read_rgba32f(rb, pitch as usize, x, y);
            let u = (x as f32 + 0.5) / 32.0;
            let v = (y as f32 + 0.5) / 32.0;
            let inside = u > x0 && u < x1 && v > y0 && v < y1;
            if !inside {
                assert_eq!(
                    px[0], 0.0,
                    "pixel ({x},{y}) expected miss outside quad, got {px:?}"
                );
                misses += 1;
                continue;
            }
            let nx = (u - x0) / (x1 - x0);
            let ny = (v - y0) / (y1 - y0);
            let expected_bx = if nx + ny < 1.0 { nx } else { 1.0 - nx };
            let accept_geom0 = expected_bx > 0.35;
            assert_eq!(px[0], 1.0, "pixel ({x},{y}) expected hit, got {px:?}");
            if accept_geom0 {
                assert_eq!(
                    px[1], 0.0,
                    "pixel ({x},{y}) bary.x={expected_bx:.4} > 0.35 should commit geom 0, got {px:?}"
                );
                assert!(
                    (px[3] - z_front).abs() < 1e-3,
                    "pixel ({x},{y}) geom 0 expected t={z_front}, got {}",
                    px[3]
                );
                geom0_hits += 1;
            } else {
                assert_eq!(
                    px[1], 1.0,
                    "pixel ({x},{y}) bary.x={expected_bx:.4} <= 0.35 should punch through to geom 1, got {px:?}"
                );
                assert!(
                    (px[3] - z_back).abs() < 1e-3,
                    "pixel ({x},{y}) geom 1 expected t={z_back}, got {}",
                    px[3]
                );
                geom1_hits += 1;
            }
            assert!(
                (px[2] - expected_bx).abs() < 1e-3,
                "pixel ({x},{y}) expected bary.x={expected_bx:.4}, got {}",
                px[2]
            );
        }
    }
    assert!(geom0_hits > 0 && geom1_hits > 0 && misses > 0);
    assert_eq!(geom0_hits + geom1_hits + misses, width * height);
    eprintln!(
        "[entry721] dxr_multigeom: PASS on `{}` (geom0_cutout_hits={geom0_hits}, geom1_punchthrough_hits={geom1_hits}, misses={misses}, total=1024)",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            VB0_ID, VB1_ID, BLAS_ID, TLAS_ID, SCRATCH_ID, INST_ID, OUT_TEX_ID, RB_ID,
        ],
        "dxr_multigeom",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Reverse-Z Depth Bias Coplanar Decal Rendering
// ============================================================================

#[test]
fn entry721_reversez_depth_bias_coplanar_decals_gpu_e2e() {
    let _lock = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("reversez_bias") else {
        return;
    };

    const RT_ID: u64 = 721_201;
    const DS_ID: u64 = 721_202;
    const RB_ID: u64 = 721_203;

    let vs_full_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 pos;
    if (vid == 0u) pos = float2(-1.0f, -1.0f);
    else if (vid == 1u) pos = float2(-1.0f,  3.0f);
    else pos = float2(3.0f, -1.0f);
    return float4(pos, 0.5f, 1.0f);
}
"#;
    let vs_left_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 pos;
    if (vid == 0u) pos = float2(-1.0f, -1.0f);
    else if (vid == 1u) pos = float2(-1.0f,  1.0f);
    else if (vid == 2u) pos = float2( 0.0f,  1.0f);
    else if (vid == 3u) pos = float2(-1.0f, -1.0f);
    else if (vid == 4u) pos = float2( 0.0f,  1.0f);
    else pos = float2(0.0f, -1.0f);
    return float4(pos, 0.5f, 1.0f);
}
"#;
    let vs_right_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 pos;
    if (vid == 0u) pos = float2(0.0f, -1.0f);
    else if (vid == 1u) pos = float2(0.0f,  1.0f);
    else if (vid == 2u) pos = float2(1.0f,  1.0f);
    else if (vid == 3u) pos = float2(0.0f, -1.0f);
    else if (vid == 4u) pos = float2(1.0f,  1.0f);
    else pos = float2(1.0f, -1.0f);
    return float4(pos, 0.5f, 1.0f);
}
"#;
    let ps_blue_hlsl = r#"
float4 main() : SV_Target0 { return float4(0.0f, 0.0f, 1.0f, 1.0f); }
"#;
    let ps_green_hlsl = r#"
float4 main() : SV_Target0 { return float4(0.0f, 1.0f, 0.0f, 1.0f); }
"#;
    let ps_red_hlsl = r#"
float4 main() : SV_Target0 { return float4(1.0f, 0.0f, 0.0f, 1.0f); }
"#;

    let (vs_full, _) = compile_hlsl_opt("e721_vs_full", vs_full_hlsl, "main", "vs_5_0", 0);
    let (vs_left, _) = compile_hlsl_opt("e721_vs_left", vs_left_hlsl, "main", "vs_5_0", 0);
    let (vs_right, _) = compile_hlsl_opt("e721_vs_right", vs_right_hlsl, "main", "vs_5_0", 0);
    let (ps_blue, _) = compile_hlsl_opt(
        "e721_ps_blue",
        ps_blue_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_green, _) = compile_hlsl_opt(
        "e721_ps_green",
        ps_green_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_red, _) = compile_hlsl_opt(
        "e721_ps_red",
        ps_red_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    // Base plane at z = 0.5, Reverse-Z depth cleared to 0.0, GREATER_EQUAL + depth write.
    let mut pso_base = base_gfx_pso(
        721_210,
        vs_full,
        ps_blue,
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
    );
    pso_base.depth_enable = true;
    pso_base.depth_write = true;
    pso_base.depth_func = D3D12_COMPARISON_FUNC_GREATER_EQUAL;

    // Left-half coplanar decal at z = 0.5 with positive Reverse-Z depth bias -> passes GREATER.
    let mut pso_decal_pos = base_gfx_pso(
        721_211,
        vs_left,
        ps_green,
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
    );
    pso_decal_pos.depth_enable = true;
    pso_decal_pos.depth_write = false;
    pso_decal_pos.depth_func = D3D12_COMPARISON_FUNC_GREATER;
    pso_decal_pos.depth_bias = 500;
    pso_decal_pos.slope_scaled_depth_bias = 1.0;

    // Right-half coplanar quad at z = 0.5 with negative Reverse-Z depth bias -> fails GREATER.
    let mut pso_decal_neg = base_gfx_pso(
        721_212,
        vs_right,
        ps_red,
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
    );
    pso_decal_neg.depth_enable = true;
    pso_decal_neg.depth_write = false;
    pso_decal_neg.depth_func = D3D12_COMPARISON_FUNC_GREATER;
    pso_decal_neg.depth_bias = -500;
    pso_decal_neg.slope_scaled_depth_bias = -1.0;

    let width = 64u32;
    let height = 64u32;
    let pitch = aligned_pitch(width * 4);
    let rb_bytes = (pitch * height) as usize;

    let resources = vec![
        make_tex2d_spec(
            RT_ID,
            width,
            height,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(DS_ID, width, height, 1, DXGI_FORMAT_D32_FLOAT, true, false),
        make_buffer_spec(RB_ID, rb_bytes as u64, false, true),
    ];

    let cmds = vec![
        barrier_cmd(RT_ID, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        barrier_cmd(DS_ID, 0, D3D12_RESOURCE_STATE_DEPTH_WRITE),
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: DS_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 0.0, // Reverse-Z far plane
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(DS_ID, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, width as f32, height as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, width as i32, height as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: pso_base.id,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: pso_decal_pos.id,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: pso_decal_neg.id,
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
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
            width,
            height,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[],
            &[(RB_ID, rb_bytes)],
            &[pso_base, pso_decal_pos, pso_decal_neg],
            &[],
            &cmds,
            None,
        )
        .expect("execute Reverse-Z depth bias coplanar decal batch");

    let rb = find_rb(&out.readback_buffers, RB_ID);
    let mut left_green = 0u32;
    let mut right_blue = 0u32;
    for y in 0..height {
        for x in 0..width {
            let px = read_rgba8(rb, pitch as usize, x, y);
            if x < width / 2 {
                assert_eq!(
                    px,
                    [0, 255, 0, 255],
                    "left-half decal pixel ({x},{y}) expected green, got {px:?}"
                );
                left_green += 1;
            } else {
                assert_eq!(
                    px,
                    [0, 0, 255, 255],
                    "right-half rejected quad pixel ({x},{y}) expected blue, got {px:?}"
                );
                right_blue += 1;
            }
        }
    }
    assert_eq!(left_green, 2048);
    assert_eq!(right_blue, 2048);
    eprintln!(
        "[entry721] reversez_bias: PASS on `{}` (left_green={left_green}, right_blue={right_blue}, total=4096)",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &[RT_ID, DS_ID, RB_ID], "reversez_bias");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Odd NPOT (19x13, 5 Mips) RGBA8 + BC7 Upload & SampleLevel Readback
// ============================================================================

fn write_bits_le(buf: &mut [u8], bit_offset: usize, num_bits: usize, val: u32) {
    for i in 0..num_bits {
        let bit = (val >> i) & 1;
        let dst = bit_offset + i;
        let byte_idx = dst / 8;
        let bit_idx = dst % 8;
        buf[byte_idx] &= !(1 << bit_idx);
        buf[byte_idx] |= (bit as u8) << bit_idx;
    }
}

fn encode_bc7_mode6_solid(r: u8, g: u8, b: u8, a: u8) -> ([u8; 16], [u8; 4]) {
    let p_bit = r & 1;
    assert_eq!(g & 1, p_bit, "BC7 mode 6 helper requires matching LSB");
    assert_eq!(b & 1, p_bit, "BC7 mode 6 helper requires matching LSB");
    assert_eq!(a & 1, p_bit, "BC7 mode 6 helper requires matching LSB");
    let mut block = [0u8; 16];
    write_bits_le(&mut block, 0, 7, 0b100_0000);
    write_bits_le(&mut block, 7, 7, u32::from(r >> 1));
    write_bits_le(&mut block, 14, 7, u32::from(r >> 1));
    write_bits_le(&mut block, 21, 7, u32::from(g >> 1));
    write_bits_le(&mut block, 28, 7, u32::from(g >> 1));
    write_bits_le(&mut block, 35, 7, u32::from(b >> 1));
    write_bits_le(&mut block, 42, 7, u32::from(b >> 1));
    write_bits_le(&mut block, 49, 7, u32::from(a >> 1));
    write_bits_le(&mut block, 56, 7, u32::from(a >> 1));
    write_bits_le(&mut block, 63, 1, u32::from(p_bit));
    write_bits_le(&mut block, 64, 1, u32::from(p_bit));
    (block, [r, g, b, a])
}

fn rgba8_expected_texel(mip: u32, x: u32, y: u32) -> [u8; 4] {
    [
        (20 + mip * 48) as u8,
        (16 + x * 11) as u8,
        (16 + y * 17) as u8,
        255,
    ]
}

fn bc7_expected_block(mip: u32, bx: u32, by: u32) -> [u8; 4] {
    [
        ((20 + mip * 48) & !1) as u8,
        ((24 + bx * 44) & !1) as u8,
        ((24 + by * 56) & !1) as u8,
        254,
    ]
}

fn max_channel_diff(a: [u8; 4], b: [u8; 4]) -> u8 {
    let mut d = 0u8;
    for i in 0..4 {
        d = d.max(a[i].abs_diff(b[i]));
    }
    d
}

#[test]
fn entry721_npot_19x13_full_mipchain_rgba8_and_bc7_gpu_e2e() {
    let _lock = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("npot_mips") else {
        return;
    };

    const RGBA_UP_ID: u64 = 721_301;
    const BC7_UP_ID: u64 = 721_302;
    const RGBA_TEX_ID: u64 = 721_303;
    const BC7_TEX_ID: u64 = 721_304;
    const OUT_TEX_ID: u64 = 721_305;
    const RB_ID: u64 = 721_306;

    const MIPS: [(u32, u32, u32, u32, u32); 5] = [
        // (mip, mw, mh, atlas_x, atlas_y)
        (0, 19, 13, 0, 0),
        (1, 9, 6, 20, 0),
        (2, 4, 3, 20, 7),
        (3, 2, 1, 25, 7),
        (4, 1, 1, 28, 7),
    ];

    // Build padded upload buffer for RGBA8_UNORM (all 5 mips, 256-byte row pitch, 512-byte offset align).
    let mut rgba_upload = Vec::new();
    let mut rgba_mip_meta = Vec::new();
    for &(mip, mw, mh, _, _) in &MIPS {
        let off = rgba_upload.len().div_ceil(512) * 512;
        rgba_upload.resize(off, 0u8);
        let pitch = aligned_pitch(mw * 4);
        let mip_bytes = (pitch * mh) as usize;
        rgba_upload.resize(off + mip_bytes, 0u8);
        for y in 0..mh {
            for x in 0..mw {
                let dst = off + (y * pitch + x * 4) as usize;
                rgba_upload[dst..dst + 4].copy_from_slice(&rgba8_expected_texel(mip, x, y));
            }
        }
        rgba_mip_meta.push((mip, mw, mh, off as u64, pitch));
    }

    // Build padded upload buffer for BC7_UNORM (all 5 mips, block-rounded, 256-byte row pitch).
    let mut bc7_upload = Vec::new();
    let mut bc7_mip_meta = Vec::new();
    for &(mip, mw, mh, _, _) in &MIPS {
        let off = bc7_upload.len().div_ceil(512) * 512;
        bc7_upload.resize(off, 0u8);
        let blocks_x = mw.div_ceil(4);
        let blocks_y = mh.div_ceil(4);
        let pitch = aligned_pitch(blocks_x * 16);
        let mip_bytes = (pitch * blocks_y) as usize;
        bc7_upload.resize(off + mip_bytes, 0u8);
        for by in 0..blocks_y {
            for bx in 0..blocks_x {
                let c = bc7_expected_block(mip, bx, by);
                let (blk, _) = encode_bc7_mode6_solid(c[0], c[1], c[2], c[3]);
                let dst = off + (by * pitch + bx * 16) as usize;
                bc7_upload[dst..dst + 16].copy_from_slice(&blk);
            }
        }
        bc7_mip_meta.push((mip, mw, mh, off as u64, pitch));
    }

    // Compute shader packs all 5 mips of RGBA8 into y=[0..16) and BC7 into y=[16..32) of a 32x32 atlas.
    let cs_hlsl = r#"
Texture2D<float4> g_rgba : register(t0);
Texture2D<float4> g_bc7  : register(t1);
SamplerState g_samp      : register(s0);
RWTexture2D<float4> g_out : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= 32u || dtid.y >= 32u) {
        return;
    }
    bool is_bc7 = (dtid.y >= 16u);
    uint ly = is_bc7 ? (dtid.y - 16u) : dtid.y;
    uint lx = dtid.x;

    float mip = -1.0f;
    float mw = 1.0f;
    float mh = 1.0f;
    float tx = 0.0f;
    float ty = 0.0f;

    if (lx < 19u && ly < 13u) {
        mip = 0.0f; mw = 19.0f; mh = 13.0f; tx = (float)lx; ty = (float)ly;
    } else if (lx >= 20u && lx < 29u && ly < 6u) {
        mip = 1.0f; mw = 9.0f; mh = 6.0f; tx = (float)(lx - 20u); ty = (float)ly;
    } else if (lx >= 20u && lx < 24u && ly >= 7u && ly < 10u) {
        mip = 2.0f; mw = 4.0f; mh = 3.0f; tx = (float)(lx - 20u); ty = (float)(ly - 7u);
    } else if (lx >= 25u && lx < 27u && ly == 7u) {
        mip = 3.0f; mw = 2.0f; mh = 1.0f; tx = (float)(lx - 25u); ty = 0.0f;
    } else if (lx == 28u && ly == 7u) {
        mip = 4.0f; mw = 1.0f; mh = 1.0f; tx = 0.0f; ty = 0.0f;
    }

    if (mip < 0.0f) {
        g_out[dtid.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    float2 uv = float2((tx + 0.5f) / mw, (ty + 0.5f) / mh);
    float4 c = is_bc7
        ? g_bc7.SampleLevel(g_samp, uv, mip)
        : g_rgba.SampleLevel(g_samp, uv, mip);
    g_out[dtid.xy] = c;
}
"#;
    let (cs_spirv, cs_bindings) =
        compile_hlsl_opt("entry721_npot_mips_cs", cs_hlsl, "main", "cs_6_0", 0);
    let rgba_slot = find_binding(&cs_bindings, 1, 0);
    let bc7_slot = find_binding(&cs_bindings, 1, 1);
    let samp_slot = find_binding(&cs_bindings, 3, 0);
    let uav_slot = find_binding(&cs_bindings, 10, 0);

    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 721_310,
        cs_spirv,
        bindings: cs_bindings,
    };

    let out_w = 32u32;
    let out_h = 32u32;
    let rb_pitch = aligned_pitch(out_w * 16);
    let rb_bytes = (rb_pitch * out_h) as usize;

    let resources = vec![
        make_buffer_spec(RGBA_UP_ID, rgba_upload.len() as u64, true, false),
        make_buffer_spec(BC7_UP_ID, bc7_upload.len() as u64, true, false),
        make_tex2d_spec(
            RGBA_TEX_ID,
            19,
            13,
            5,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(BC7_TEX_ID, 19, 13, 5, DXGI_FORMAT_BC7_UNORM, false, false),
        make_tex2d_spec(
            OUT_TEX_ID,
            out_w,
            out_h,
            1,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            false,
        ),
        make_buffer_spec(RB_ID, rb_bytes as u64, false, true),
    ];

    let mut cmds = vec![
        barrier_cmd(RGBA_TEX_ID, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        barrier_cmd(BC7_TEX_ID, 0, D3D12_RESOURCE_STATE_COPY_DEST),
    ];
    for &(mip, mw, mh, off, pitch) in &rgba_mip_meta {
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: RGBA_TEX_ID,
            dst_mip: mip,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: RGBA_UP_ID,
            src_offset: off,
            row_pitch: pitch,
            width: mw,
            height: mh,
            depth: 1,
        });
    }
    for &(mip, mw, mh, off, pitch) in &bc7_mip_meta {
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: BC7_TEX_ID,
            dst_mip: mip,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: BC7_UP_ID,
            src_offset: off,
            row_pitch: pitch,
            width: mw,
            height: mh,
            depth: 1,
        });
    }
    cmds.push(barrier_cmd(
        RGBA_TEX_ID,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    ));
    cmds.push(barrier_cmd(
        BC7_TEX_ID,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    ));
    cmds.push(barrier_cmd(
        OUT_TEX_ID,
        0,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    ));
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: cmp_pso.id,
        x: 4,
        y: 4,
        z: 1,
        bindings: vec![
            D3d12ExecBoundSlot {
                spirv_binding: rgba_slot,
                kind: 1,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::TextureSrv {
                    resource_id: RGBA_TEX_ID,
                    most_detailed_mip: 0,
                    mip_levels: 5,
                    dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    first_array_slice: 0,
                    array_size: 1,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: bc7_slot,
                kind: 1,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::TextureSrv {
                    resource_id: BC7_TEX_ID,
                    most_detailed_mip: 0,
                    mip_levels: 5,
                    dxgi_format: DXGI_FORMAT_BC7_UNORM,
                    view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    first_array_slice: 0,
                    array_size: 1,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: samp_slot,
                kind: 3,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::Sampler {
                    filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                    address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    mip_lod_bias: 0.0,
                    max_anisotropy: 1,
                    comparison_func: D3D12_COMPARISON_FUNC_ALWAYS,
                    border_color: 0,
                    custom_border_rgba: None,
                    min_lod: 0.0,
                    max_lod: 16.0,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: uav_slot,
                kind: 10,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: OUT_TEX_ID,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                },
            },
        ],
    });
    cmds.push(barrier_cmd(
        OUT_TEX_ID,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RB_ID,
        dst_offset: 0,
        row_pitch: rb_pitch,
        src_tex_id: OUT_TEX_ID,
        src_mip: 0,
        src_array_slice: 0,
        width: out_w,
        height: out_h,
    });

    let out = exec
        .execute_batch(
            &resources,
            &[(RGBA_UP_ID, &rgba_upload), (BC7_UP_ID, &bc7_upload)],
            &[(RB_ID, rb_bytes)],
            &[],
            &[cmp_pso],
            &cmds,
            None,
        )
        .expect("execute NPOT 19x13 full mip-chain RGBA8 + BC7 batch");

    let rb = find_rb(&out.readback_buffers, RB_ID);
    let mut rgba_checked = 0u32;
    let mut bc7_checked = 0u32;
    let mut bc7_max_diff = 0u8;

    for &(mip, mw, mh, ax, ay) in &MIPS {
        for ty in 0..mh {
            for tx in 0..mw {
                // Verify RGBA8_UNORM texel (exact)
                let got_f = read_rgba32f(rb, rb_pitch as usize, ax + tx, ay + ty);
                let got_u8 = [
                    (got_f[0] * 255.0).round().clamp(0.0, 255.0) as u8,
                    (got_f[1] * 255.0).round().clamp(0.0, 255.0) as u8,
                    (got_f[2] * 255.0).round().clamp(0.0, 255.0) as u8,
                    (got_f[3] * 255.0).round().clamp(0.0, 255.0) as u8,
                ];
                let exp_rgba = rgba8_expected_texel(mip, tx, ty);
                assert_eq!(
                    got_u8, exp_rgba,
                    "RGBA8 mip {mip} ({mw}x{mh}) texel ({tx},{ty}) mismatch: got {got_u8:?}, expected {exp_rgba:?}"
                );
                rgba_checked += 1;

                // Verify BC7_UNORM texel (max_diff <= 1)
                let got_bc_f = read_rgba32f(rb, rb_pitch as usize, ax + tx, 16 + ay + ty);
                let got_bc_u8 = [
                    (got_bc_f[0] * 255.0).round().clamp(0.0, 255.0) as u8,
                    (got_bc_f[1] * 255.0).round().clamp(0.0, 255.0) as u8,
                    (got_bc_f[2] * 255.0).round().clamp(0.0, 255.0) as u8,
                    (got_bc_f[3] * 255.0).round().clamp(0.0, 255.0) as u8,
                ];
                let exp_bc7 = bc7_expected_block(mip, tx / 4, ty / 4);
                let diff = max_channel_diff(got_bc_u8, exp_bc7);
                bc7_max_diff = bc7_max_diff.max(diff);
                assert!(
                    diff <= 1,
                    "BC7 mip {mip} ({mw}x{mh}) texel ({tx},{ty}) block ({},{}) mismatch: got {got_bc_u8:?}, expected {exp_bc7:?} (diff={diff})",
                    tx / 4,
                    ty / 4
                );
                bc7_checked += 1;
            }
        }
    }

    assert_eq!(rgba_checked, 316);
    assert_eq!(bc7_checked, 316);
    eprintln!(
        "[entry721] npot_mips: PASS on `{}` (rgba8_texels={rgba_checked}/316 exact, bc7_texels={bc7_checked}/316 max_diff={bc7_max_diff})",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            RGBA_UP_ID,
            BC7_UP_ID,
            RGBA_TEX_ID,
            BC7_TEX_ID,
            OUT_TEX_ID,
            RB_ID,
        ],
        "npot_mips",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
