//! Entry #759: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. Advanced Hardware DXR `DispatchRays` (`VK_KHR_ray_tracing_pipeline`):
//!    - 2-bounce recursive `TraceRay` (`max_recursion_depth = 2`): primary rays hitting a mirror
//!      quad in `ClosestHitMirror` trace a secondary reflection ray along `+X` toward a vertical
//!      target quad (or secondary reflection miss sky).
//!    - Procedural AABB geometry (`D3d12ExecRtGeomSpec::Aabbs`, `group_type = 1`) with an
//!      `IntersectionKHR` shader computing an analytic sphere test, writing a custom
//!      `HitAttributeKHR` (core vs ring), and invoking `OpReportIntersectionKHR` (with AABB
//!      corners cleanly missing to sky).
//!    - `CallableKHR` shaders (`OpExecuteCallableKHR`) in the SBT called from both
//!      `ClosestHitReflectTarget` (callable 0) and `ClosestHitProcedural` (callable 1).
//! 2. Hardware sRGB & Extended BC Formats:
//!    - Samples `R8G8B8A8_UNORM_SRGB`, `BC1_UNORM_SRGB`, `BC3_UNORM_SRGB`, and `BC7_UNORM_SRGB`,
//!      verifying hardware sRGB-to-linear decode in an FP32 pass and linear math + hardware
//!      linear-to-sRGB encode into an `R8G8B8A8_UNORM_SRGB` RTV (with linear alpha passthrough).
//!    - Samples `BC2_UNORM` (explicit 4-bit per-texel alpha + RGB565 color) and signed HDR
//!      `BC6H_SF16` (both negative and positive HDR floating-point values) into an FP32 RTV.
//! 3. 3-Frames-In-Flight Multi-Queue Async Pipelining:
//!    - Over 12 consecutive frames with a 3-slot ring buffer (distinct per-slot staging, CB,
//!      GPU input, UAV, RT, and readback resources) and monotonic cross-queue timeline fences
//!      (`Copy` uploads frame N -> `Compute` transforms frame N -> `Direct` renders frame N while
//!      earlier frames finish in flight), verifies every single frame produces bit-exact unique
//!      output with zero data races and zero teardown leaks.

use al_rhi::d3d12_vk_exec::{
    pack_sbt_buffer, D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec,
    D3d12ExecGraphicsPsoSpec, D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecRtAabbGeomSpec, D3d12ExecRtAsInputs,
    D3d12ExecRtGeomSpec, D3d12ExecRtHitGroupSpec, D3d12ExecRtPsoSpec, D3d12ExecRtShaderSpec,
    D3d12ExecRtShaderStage, D3d12ExecRtTriangleGeomSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, SbtAlignment, SbtRecord, PS_SPIRV_BINDING_OFFSET,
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
const DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: u32 = 29;
const DXGI_FORMAT_BC1_UNORM_SRGB: u32 = 72;
const DXGI_FORMAT_BC2_UNORM: u32 = 74;
const DXGI_FORMAT_BC3_UNORM_SRGB: u32 = 78;
const DXGI_FORMAT_BC6H_SF16: u32 = 96;
const DXGI_FORMAT_BC7_UNORM_SRGB: u32 = 99;

const D3D_SRV_DIMENSION_TEXTURE2D: u32 = 4;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_RT_ALL_BITS: u32 = 0x0000_3F00;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

struct AdapterCaps {
    device_name: String,
    ray_tracing_pipeline_supported: bool,
    rt_max_ray_recursion_depth: u32,
    rt_shader_group_handle_size: u32,
    rt_shader_group_handle_alignment: u32,
    rt_shader_group_base_alignment: u32,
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry759")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry759_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry759 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        ray_tracing_pipeline_supported: info.capabilities.ray_tracing_pipeline,
        rt_max_ray_recursion_depth: info.rt_max_ray_recursion_depth,
        rt_shader_group_handle_size: info.rt_shader_group_handle_size,
        rt_shader_group_handle_alignment: info.rt_shader_group_handle_alignment,
        rt_shader_group_base_alignment: info.rt_shader_group_base_alignment,
    };
    eprintln!(
        "[entry759] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} rt_pipeline={} max_rec={}",
        caps.device_name,
        info.vendor_id,
        info.device_id,
        caps.ray_tracing_pipeline_supported,
        caps.rt_max_ray_recursion_depth,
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
        .find(|b| b.kind == kind && b.register == register)
        .unwrap_or_else(|| {
            panic!("missing binding kind={kind} register={register} in {bindings:?}")
        })
        .spirv_binding
}

fn compile_hlsl(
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
    .unwrap_or_else(|e| panic!("compile_hlsl({source_name}, {target}) failed: {e:?}"));
    let mut words = compiled.spirv.words;
    if binding_offset > 0 {
        shift_spirv_bindings(&mut words, binding_offset);
    }
    validate_spirv(&words)
        .unwrap_or_else(|e| panic!("pre-opt validate_spirv({source_name}) failed: {e:?}"));
    let (opt, _stats) = optimize_spirv_with_stats(words)
        .unwrap_or_else(|e| panic!("optimize_spirv_with_stats({source_name}) failed: {e:?}"));
    validate_spirv(&opt)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv({source_name}) failed: {e:?}"));
    (opt, convert_bindings(&compiled.bindings, binding_offset))
}

fn align_up(val: u32, align: u32) -> u32 {
    (val + align - 1) & !(align - 1)
}

fn barrier_cmd(resource_id: u64, before: u32, after: u32) -> D3d12ExecCommand {
    D3d12ExecCommand::ResourceBarrier {
        resource_id,
        before,
        after,
    }
}

fn make_buf_spec(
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

fn find_rb(rbs: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    rbs.iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, bytes)| bytes.as_slice())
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
        "[entry759 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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
// Test 1: Advanced Hardware DXR DispatchRays:
//         2-Bounce Recursive TraceRay + Procedural AABB Intersection + Callable SBT
// ============================================================================

const SPV_MAGIC: u32 = 0x0723_0203;
const SPV_VERSION_1_4: u32 = 0x0001_0400;

const OP_EXTENSION: u16 = 10;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_I_ADD: u16 = 128;
const OP_F_ADD: u16 = 129;
const OP_F_SUB: u16 = 131;
const OP_I_MUL: u16 = 132;
const OP_F_MUL: u16 = 133;
const OP_SELECT: u16 = 169;
const OP_I_EQUAL: u16 = 170;
const OP_F_ORD_LESS_THAN: u16 = 184;
const OP_BITWISE_XOR: u16 = 198;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_EXECUTE_CALLABLE_KHR: u16 = 4446;
const OP_REPORT_INTERSECTION_KHR: u16 = 5334;
const OP_TYPE_ACCEL_STRUCT_KHR: u16 = 5341;

const CAP_SHADER: u32 = 1;
const CAP_RAY_TRACING_KHR: u32 = 4479;
const ADDR_LOGICAL: u32 = 0;
const MEM_GLSL450: u32 = 1;
const EXEC_RAY_GEN_KHR: u32 = 5313;
const EXEC_INTERSECTION_KHR: u32 = 5314;
const EXEC_CLOSEST_HIT_KHR: u32 = 5316;
const EXEC_MISS_KHR: u32 = 5317;
const EXEC_CALLABLE_KHR: u32 = 5318;
const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_STORAGE_BUFFER: u32 = 12;
const SC_CALLABLE_DATA_KHR: u32 = 5328;
const SC_INCOMING_CALLABLE_DATA_KHR: u32 = 5329;
const SC_RAY_PAYLOAD_KHR: u32 = 5338;
const SC_HIT_ATTRIBUTE_KHR: u32 = 5339;
const SC_INCOMING_RAY_PAYLOAD_KHR: u32 = 5342;
const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;
const BUILTIN_LAUNCH_ID_KHR: u32 = 5319;
const BUILTIN_LAUNCH_SIZE_KHR: u32 = 5320;
const BUILTIN_WORLD_RAY_ORIGIN_KHR: u32 = 5321;

const MIRROR_XOR_TAG: u32 = 0x0010_0000;
const CALLABLE_REFLECT_BASE: u32 = 0xFF00_CCAA;
const MISS_SKY_COLOR: u32 = 0xFF22_4488;
const MISS_REFLECT_COLOR: u32 = 0xFF88_3311;
const PROC_CORE_COLOR: u32 = 0xFF00_FF66;
const PROC_RING_COLOR: u32 = 0xFFFF_AA00;
const SENTINEL_INIT: u32 = 0xDEAD_BEEF;
const PAYLOAD_INIT: u32 = 0xBAD0_0000;

struct SpvBuilder {
    words: Vec<u32>,
    next_id: u32,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            words: vec![SPV_MAGIC, SPV_VERSION_1_4, 0, 0, 0],
            next_id: 1,
        }
    }

    fn alloc_id(&mut self) -> u32 {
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

    fn emit_extension(&mut self, name: &str) {
        let ops = Self::encode_str(name);
        self.emit(OP_EXTENSION, &ops);
    }

    fn emit_entry_point(&mut self, exec_model: u32, func_id: u32, name: &str, interface: &[u32]) {
        let mut ops = Vec::with_capacity(2 + name.len() / 4 + 2 + interface.len());
        ops.push(exec_model);
        ops.push(func_id);
        ops.extend(Self::encode_str(name));
        ops.extend_from_slice(interface);
        self.emit(OP_ENTRY_POINT, &ops);
    }

    fn finish(mut self) -> Vec<u32> {
        self.words[3] = self.next_id;
        self.words
    }
}

/// SPIR-V 1.4 `RayGenerationKHR`: traces one ray per pixel `(x + 0.5, y + 0.5, 0.0)`
/// along `(0, 0, 1)` with `miss_index = 0` and stores the resulting `u32` payload color
/// to `out_buf[y * width + x]`.
fn build_raygen_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_CAPABILITY, &[CAP_RAY_TRACING_KHR]);
    b.emit_extension("SPV_KHR_ray_tracing");
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);

    let main_fn = b.alloc_id();
    let var_launch_id = b.alloc_id();
    let var_launch_size = b.alloc_id();
    let var_payload = b.alloc_id();
    let var_tlas = b.alloc_id();
    let var_out_buf = b.alloc_id();

    b.emit_entry_point(
        EXEC_RAY_GEN_KHR,
        main_fn,
        "main",
        &[
            var_launch_id,
            var_launch_size,
            var_payload,
            var_tlas,
            var_out_buf,
        ],
    );

    let ty_void = b.alloc_id();
    let ty_fn = b.alloc_id();
    let ty_u32 = b.alloc_id();
    let ty_f32 = b.alloc_id();
    let ty_uvec3 = b.alloc_id();
    let ty_vec3 = b.alloc_id();
    let ty_as = b.alloc_id();
    let ty_rta_u32 = b.alloc_id();
    let ty_ssbo = b.alloc_id();

    let ptr_in_uvec3 = b.alloc_id();
    let ptr_payload = b.alloc_id();
    let ptr_uc_as = b.alloc_id();
    let ptr_ssbo = b.alloc_id();
    let ptr_ssbo_u32 = b.alloc_id();

    b.emit(
        OP_DECORATE,
        &[var_launch_id, DEC_BUILTIN, BUILTIN_LAUNCH_ID_KHR],
    );
    b.emit(
        OP_DECORATE,
        &[var_launch_size, DEC_BUILTIN, BUILTIN_LAUNCH_SIZE_KHR],
    );
    b.emit(OP_DECORATE, &[var_payload, DEC_LOCATION, 0]);
    b.emit(OP_DECORATE, &[var_tlas, DEC_DESCRIPTOR_SET, 0]);
    b.emit(OP_DECORATE, &[var_tlas, DEC_BINDING, 0]);
    b.emit(OP_DECORATE, &[ty_rta_u32, DEC_ARRAY_STRIDE, 4]);
    b.emit(OP_DECORATE, &[ty_ssbo, DEC_BLOCK]);
    b.emit(OP_MEMBER_DECORATE, &[ty_ssbo, 0, DEC_OFFSET, 0]);
    b.emit(OP_DECORATE, &[var_out_buf, DEC_DESCRIPTOR_SET, 0]);
    b.emit(OP_DECORATE, &[var_out_buf, DEC_BINDING, 1]);

    b.emit(OP_TYPE_VOID, &[ty_void]);
    b.emit(OP_TYPE_FUNCTION, &[ty_fn, ty_void]);
    b.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
    b.emit(OP_TYPE_FLOAT, &[ty_f32, 32]);
    b.emit(OP_TYPE_VECTOR, &[ty_uvec3, ty_u32, 3]);
    b.emit(OP_TYPE_VECTOR, &[ty_vec3, ty_f32, 3]);
    b.emit(OP_TYPE_ACCEL_STRUCT_KHR, &[ty_as]);
    b.emit(OP_TYPE_RUNTIME_ARRAY, &[ty_rta_u32, ty_u32]);
    b.emit(OP_TYPE_STRUCT, &[ty_ssbo, ty_rta_u32]);
    b.emit(OP_TYPE_POINTER, &[ptr_in_uvec3, SC_INPUT, ty_uvec3]);
    b.emit(OP_TYPE_POINTER, &[ptr_payload, SC_RAY_PAYLOAD_KHR, ty_u32]);
    b.emit(OP_TYPE_POINTER, &[ptr_uc_as, SC_UNIFORM_CONSTANT, ty_as]);
    b.emit(OP_TYPE_POINTER, &[ptr_ssbo, SC_STORAGE_BUFFER, ty_ssbo]);
    b.emit(OP_TYPE_POINTER, &[ptr_ssbo_u32, SC_STORAGE_BUFFER, ty_u32]);

    let c_u32_0 = b.alloc_id();
    let c_u32_mask = b.alloc_id();
    let c_payload_init = b.alloc_id();
    let c_f32_0 = b.alloc_id();
    let c_f32_05 = b.alloc_id();
    let c_f32_0001 = b.alloc_id();
    let c_f32_1 = b.alloc_id();
    let c_f32_100 = b.alloc_id();
    let c_ray_dir = b.alloc_id();

    b.emit(OP_CONSTANT, &[ty_u32, c_u32_0, 0]);
    b.emit(OP_CONSTANT, &[ty_u32, c_u32_mask, 0xFF]);
    b.emit(OP_CONSTANT, &[ty_u32, c_payload_init, PAYLOAD_INIT]);
    b.emit(OP_CONSTANT, &[ty_f32, c_f32_0, 0.0f32.to_bits()]);
    b.emit(OP_CONSTANT, &[ty_f32, c_f32_05, 0.5f32.to_bits()]);
    b.emit(OP_CONSTANT, &[ty_f32, c_f32_0001, 0.001f32.to_bits()]);
    b.emit(OP_CONSTANT, &[ty_f32, c_f32_1, 1.0f32.to_bits()]);
    b.emit(OP_CONSTANT, &[ty_f32, c_f32_100, 100.0f32.to_bits()]);
    b.emit(
        OP_CONSTANT_COMPOSITE,
        &[ty_vec3, c_ray_dir, c_f32_0, c_f32_0, c_f32_1],
    );

    b.emit(OP_VARIABLE, &[ptr_in_uvec3, var_launch_id, SC_INPUT]);
    b.emit(OP_VARIABLE, &[ptr_in_uvec3, var_launch_size, SC_INPUT]);
    b.emit(OP_VARIABLE, &[ptr_payload, var_payload, SC_RAY_PAYLOAD_KHR]);
    b.emit(OP_VARIABLE, &[ptr_uc_as, var_tlas, SC_UNIFORM_CONSTANT]);
    b.emit(OP_VARIABLE, &[ptr_ssbo, var_out_buf, SC_STORAGE_BUFFER]);

    let entry_lbl = b.alloc_id();
    let lid = b.alloc_id();
    let lsz = b.alloc_id();
    let lid_x = b.alloc_id();
    let lid_y = b.alloc_id();
    let lsz_x = b.alloc_id();
    let fx = b.alloc_id();
    let fy = b.alloc_id();
    let ox = b.alloc_id();
    let oy = b.alloc_id();
    let origin = b.alloc_id();
    let tlas_val = b.alloc_id();
    let result_payload = b.alloc_id();
    let row_off = b.alloc_id();
    let lin_idx = b.alloc_id();
    let dst_ptr = b.alloc_id();

    b.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
    b.emit(OP_LABEL, &[entry_lbl]);
    b.emit(OP_LOAD, &[ty_uvec3, lid, var_launch_id]);
    b.emit(OP_LOAD, &[ty_uvec3, lsz, var_launch_size]);
    b.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, lid_x, lid, 0]);
    b.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, lid_y, lid, 1]);
    b.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, lsz_x, lsz, 0]);
    b.emit(OP_CONVERT_U_TO_F, &[ty_f32, fx, lid_x]);
    b.emit(OP_CONVERT_U_TO_F, &[ty_f32, fy, lid_y]);
    b.emit(OP_F_ADD, &[ty_f32, ox, fx, c_f32_05]);
    b.emit(OP_F_ADD, &[ty_f32, oy, fy, c_f32_05]);
    b.emit(OP_COMPOSITE_CONSTRUCT, &[ty_vec3, origin, ox, oy, c_f32_0]);
    b.emit(OP_STORE, &[var_payload, c_payload_init]);
    b.emit(OP_LOAD, &[ty_as, tlas_val, var_tlas]);
    b.emit(
        OP_TRACE_RAY_KHR,
        &[
            tlas_val,
            c_u32_0,
            c_u32_mask,
            c_u32_0,
            c_u32_0,
            c_u32_0, // miss_index = 0 (MissSky)
            origin,
            c_f32_0001,
            c_ray_dir,
            c_f32_100,
            var_payload,
        ],
    );
    b.emit(OP_LOAD, &[ty_u32, result_payload, var_payload]);
    b.emit(OP_I_MUL, &[ty_u32, row_off, lid_y, lsz_x]);
    b.emit(OP_I_ADD, &[ty_u32, lin_idx, row_off, lid_x]);
    b.emit(
        OP_ACCESS_CHAIN,
        &[ptr_ssbo_u32, dst_ptr, var_out_buf, c_u32_0, lin_idx],
    );
    b.emit(OP_STORE, &[dst_ptr, result_payload]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    let words = b.finish();
    validate_spirv(&words).expect("validate build_raygen_spirv");
    words
}

/// SPIR-V 1.4 `ClosestHitKHR` for the mirror quad at `z = 2.0`:
/// traces a 2nd-bounce reflection ray from `(x + 0.5, y + 0.5, 2.0)` along `(+1, 0, 0)`
/// with `miss_index = 1` (`MissReflect`), then XORs the secondary payload with `MIRROR_XOR_TAG`
/// and writes it into the incoming primary ray payload.
fn build_mirror_closest_hit_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_CAPABILITY, &[CAP_RAY_TRACING_KHR]);
    b.emit_extension("SPV_KHR_ray_tracing");
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);

    let main_fn = b.alloc_id();
    let var_launch_id = b.alloc_id();
    let var_in_payload = b.alloc_id();
    let var_sec_payload = b.alloc_id();
    let var_tlas = b.alloc_id();

    b.emit_entry_point(
        EXEC_CLOSEST_HIT_KHR,
        main_fn,
        "main",
        &[var_launch_id, var_in_payload, var_sec_payload, var_tlas],
    );

    let ty_void = b.alloc_id();
    let ty_fn = b.alloc_id();
    let ty_u32 = b.alloc_id();
    let ty_f32 = b.alloc_id();
    let ty_uvec3 = b.alloc_id();
    let ty_vec3 = b.alloc_id();
    let ty_as = b.alloc_id();

    let ptr_in_uvec3 = b.alloc_id();
    let ptr_in_payload = b.alloc_id();
    let ptr_sec_payload = b.alloc_id();
    let ptr_uc_as = b.alloc_id();

    b.emit(
        OP_DECORATE,
        &[var_launch_id, DEC_BUILTIN, BUILTIN_LAUNCH_ID_KHR],
    );
    b.emit(OP_DECORATE, &[var_sec_payload, DEC_LOCATION, 1]);
    b.emit(OP_DECORATE, &[var_tlas, DEC_DESCRIPTOR_SET, 0]);
    b.emit(OP_DECORATE, &[var_tlas, DEC_BINDING, 0]);

    b.emit(OP_TYPE_VOID, &[ty_void]);
    b.emit(OP_TYPE_FUNCTION, &[ty_fn, ty_void]);
    b.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
    b.emit(OP_TYPE_FLOAT, &[ty_f32, 32]);
    b.emit(OP_TYPE_VECTOR, &[ty_uvec3, ty_u32, 3]);
    b.emit(OP_TYPE_VECTOR, &[ty_vec3, ty_f32, 3]);
    b.emit(OP_TYPE_ACCEL_STRUCT_KHR, &[ty_as]);
    b.emit(OP_TYPE_POINTER, &[ptr_in_uvec3, SC_INPUT, ty_uvec3]);
    b.emit(
        OP_TYPE_POINTER,
        &[ptr_in_payload, SC_INCOMING_RAY_PAYLOAD_KHR, ty_u32],
    );
    b.emit(
        OP_TYPE_POINTER,
        &[ptr_sec_payload, SC_RAY_PAYLOAD_KHR, ty_u32],
    );
    b.emit(OP_TYPE_POINTER, &[ptr_uc_as, SC_UNIFORM_CONSTANT, ty_as]);

    let c_u32_0 = b.alloc_id();
    let c_u32_1 = b.alloc_id();
    let c_u32_mask = b.alloc_id();
    let c_payload_init = b.alloc_id();
    let c_xor_tag = b.alloc_id();
    let c_f32_0 = b.alloc_id();
    let c_f32_05 = b.alloc_id();
    let c_f32_0001 = b.alloc_id();
    let c_f32_1 = b.alloc_id();
    let c_f32_2 = b.alloc_id();
    let c_f32_100 = b.alloc_id();
    let c_refl_dir = b.alloc_id();

    b.emit(OP_CONSTANT, &[ty_u32, c_u32_0, 0]);
    b.emit(OP_CONSTANT, &[ty_u32, c_u32_1, 1]);
    b.emit(OP_CONSTANT, &[ty_u32, c_u32_mask, 0xFF]);
    b.emit(OP_CONSTANT, &[ty_u32, c_payload_init, PAYLOAD_INIT]);
    b.emit(OP_CONSTANT, &[ty_u32, c_xor_tag, MIRROR_XOR_TAG]);
    b.emit(OP_CONSTANT, &[ty_f32, c_f32_0, 0.0f32.to_bits()]);
    b.emit(OP_CONSTANT, &[ty_f32, c_f32_05, 0.5f32.to_bits()]);
    b.emit(OP_CONSTANT, &[ty_f32, c_f32_0001, 0.001f32.to_bits()]);
    b.emit(OP_CONSTANT, &[ty_f32, c_f32_1, 1.0f32.to_bits()]);
    b.emit(OP_CONSTANT, &[ty_f32, c_f32_2, 2.0f32.to_bits()]);
    b.emit(OP_CONSTANT, &[ty_f32, c_f32_100, 100.0f32.to_bits()]);
    b.emit(
        OP_CONSTANT_COMPOSITE,
        &[ty_vec3, c_refl_dir, c_f32_1, c_f32_0, c_f32_0],
    );

    b.emit(OP_VARIABLE, &[ptr_in_uvec3, var_launch_id, SC_INPUT]);
    b.emit(
        OP_VARIABLE,
        &[ptr_in_payload, var_in_payload, SC_INCOMING_RAY_PAYLOAD_KHR],
    );
    b.emit(
        OP_VARIABLE,
        &[ptr_sec_payload, var_sec_payload, SC_RAY_PAYLOAD_KHR],
    );
    b.emit(OP_VARIABLE, &[ptr_uc_as, var_tlas, SC_UNIFORM_CONSTANT]);

    let entry_lbl = b.alloc_id();
    let lid = b.alloc_id();
    let lid_x = b.alloc_id();
    let lid_y = b.alloc_id();
    let fx = b.alloc_id();
    let fy = b.alloc_id();
    let ox = b.alloc_id();
    let oy = b.alloc_id();
    let origin = b.alloc_id();
    let tlas_val = b.alloc_id();
    let sec_val = b.alloc_id();
    let tagged = b.alloc_id();

    b.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
    b.emit(OP_LABEL, &[entry_lbl]);
    b.emit(OP_LOAD, &[ty_uvec3, lid, var_launch_id]);
    b.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, lid_x, lid, 0]);
    b.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, lid_y, lid, 1]);
    b.emit(OP_CONVERT_U_TO_F, &[ty_f32, fx, lid_x]);
    b.emit(OP_CONVERT_U_TO_F, &[ty_f32, fy, lid_y]);
    b.emit(OP_F_ADD, &[ty_f32, ox, fx, c_f32_05]);
    b.emit(OP_F_ADD, &[ty_f32, oy, fy, c_f32_05]);
    b.emit(OP_COMPOSITE_CONSTRUCT, &[ty_vec3, origin, ox, oy, c_f32_2]);
    b.emit(OP_STORE, &[var_sec_payload, c_payload_init]);
    b.emit(OP_LOAD, &[ty_as, tlas_val, var_tlas]);
    b.emit(
        OP_TRACE_RAY_KHR,
        &[
            tlas_val,
            c_u32_0,
            c_u32_mask,
            c_u32_0,
            c_u32_0,
            c_u32_1, // miss_index = 1 (MissReflect)
            origin,
            c_f32_0001,
            c_refl_dir,
            c_f32_100,
            var_sec_payload,
        ],
    );
    b.emit(OP_LOAD, &[ty_u32, sec_val, var_sec_payload]);
    b.emit(OP_BITWISE_XOR, &[ty_u32, tagged, sec_val, c_xor_tag]);
    b.emit(OP_STORE, &[var_in_payload, tagged]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    let words = b.finish();
    validate_spirv(&words).expect("validate build_mirror_closest_hit_spirv");
    words
}

/// SPIR-V 1.4 `ClosestHitKHR` for the vertical reflection target quad:
/// invokes Callable Shader 0 (`OpExecuteCallableKHR`) to shade the reflection material and
/// stores the callable result into the incoming ray payload.
fn build_reflect_target_closest_hit_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_CAPABILITY, &[CAP_RAY_TRACING_KHR]);
    b.emit_extension("SPV_KHR_ray_tracing");
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);

    let main_fn = b.alloc_id();
    let var_in_payload = b.alloc_id();
    let var_call_data = b.alloc_id();
    b.emit_entry_point(
        EXEC_CLOSEST_HIT_KHR,
        main_fn,
        "main",
        &[var_in_payload, var_call_data],
    );

    let ty_void = b.alloc_id();
    let ty_fn = b.alloc_id();
    let ty_u32 = b.alloc_id();
    let ptr_in_payload = b.alloc_id();
    let ptr_call_data = b.alloc_id();

    b.emit(OP_DECORATE, &[var_call_data, DEC_LOCATION, 0]);

    b.emit(OP_TYPE_VOID, &[ty_void]);
    b.emit(OP_TYPE_FUNCTION, &[ty_fn, ty_void]);
    b.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
    b.emit(
        OP_TYPE_POINTER,
        &[ptr_in_payload, SC_INCOMING_RAY_PAYLOAD_KHR, ty_u32],
    );
    b.emit(
        OP_TYPE_POINTER,
        &[ptr_call_data, SC_CALLABLE_DATA_KHR, ty_u32],
    );

    let c_0 = b.alloc_id();
    b.emit(OP_CONSTANT, &[ty_u32, c_0, 0]);
    b.emit(
        OP_VARIABLE,
        &[ptr_in_payload, var_in_payload, SC_INCOMING_RAY_PAYLOAD_KHR],
    );
    b.emit(
        OP_VARIABLE,
        &[ptr_call_data, var_call_data, SC_CALLABLE_DATA_KHR],
    );

    let entry_lbl = b.alloc_id();
    let shaded = b.alloc_id();

    b.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
    b.emit(OP_LABEL, &[entry_lbl]);
    b.emit(OP_STORE, &[var_call_data, c_0]);
    b.emit(OP_EXECUTE_CALLABLE_KHR, &[c_0, var_call_data]);
    b.emit(OP_LOAD, &[ty_u32, shaded, var_call_data]);
    b.emit(OP_STORE, &[var_in_payload, shaded]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    let words = b.finish();
    validate_spirv(&words).expect("validate build_reflect_target_closest_hit_spirv");
    words
}

/// SPIR-V 1.4 `IntersectionKHR` for a procedural sphere centered at `(9.0, 4.0, 6.0)` with
/// radius `1.8` (`r^2 = 3.24`) inside AABB `[7..11, 2..6, 4..8]`.
/// For rays with `dx^2 + dy^2 < 3.24`, writes custom `HitAttributeKHR` (`1` for inner core
/// `d2 < 1.0`, `2` for outer ring `1.0 <= d2 < 3.24`) and calls `OpReportIntersectionKHR(5.0, 0)`.
fn build_procedural_sphere_intersection_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_CAPABILITY, &[CAP_RAY_TRACING_KHR]);
    b.emit_extension("SPV_KHR_ray_tracing");
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);

    let main_fn = b.alloc_id();
    let var_ray_orig = b.alloc_id();
    let var_hit_attr = b.alloc_id();

    b.emit_entry_point(
        EXEC_INTERSECTION_KHR,
        main_fn,
        "main",
        &[var_ray_orig, var_hit_attr],
    );

    let ty_void = b.alloc_id();
    let ty_bool = b.alloc_id();
    let ty_u32 = b.alloc_id();
    let ty_f32 = b.alloc_id();
    let ty_vec3 = b.alloc_id();
    let ty_fn = b.alloc_id();
    let ptr_in_vec3 = b.alloc_id();
    let ptr_hit_attr = b.alloc_id();

    b.emit(
        OP_DECORATE,
        &[var_ray_orig, DEC_BUILTIN, BUILTIN_WORLD_RAY_ORIGIN_KHR],
    );

    b.emit(OP_TYPE_VOID, &[ty_void]);
    b.emit(OP_TYPE_BOOL, &[ty_bool]);
    b.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
    b.emit(OP_TYPE_FLOAT, &[ty_f32, 32]);
    b.emit(OP_TYPE_VECTOR, &[ty_vec3, ty_f32, 3]);
    b.emit(OP_TYPE_FUNCTION, &[ty_fn, ty_void]);
    b.emit(OP_TYPE_POINTER, &[ptr_in_vec3, SC_INPUT, ty_vec3]);
    b.emit(
        OP_TYPE_POINTER,
        &[ptr_hit_attr, SC_HIT_ATTRIBUTE_KHR, ty_u32],
    );

    let c_u0 = b.alloc_id();
    let c_u1 = b.alloc_id();
    let c_u2 = b.alloc_id();
    let c_cx = b.alloc_id();
    let c_cy = b.alloc_id();
    let c_r2_outer = b.alloc_id();
    let c_r2_core = b.alloc_id();
    let c_t_hit = b.alloc_id();

    b.emit(OP_CONSTANT, &[ty_u32, c_u0, 0]);
    b.emit(OP_CONSTANT, &[ty_u32, c_u1, 1]);
    b.emit(OP_CONSTANT, &[ty_u32, c_u2, 2]);
    b.emit(OP_CONSTANT, &[ty_f32, c_cx, 9.0f32.to_bits()]);
    b.emit(OP_CONSTANT, &[ty_f32, c_cy, 4.0f32.to_bits()]);
    b.emit(OP_CONSTANT, &[ty_f32, c_r2_outer, 3.24f32.to_bits()]);
    b.emit(OP_CONSTANT, &[ty_f32, c_r2_core, 1.0f32.to_bits()]);
    b.emit(OP_CONSTANT, &[ty_f32, c_t_hit, 5.0f32.to_bits()]);

    b.emit(OP_VARIABLE, &[ptr_in_vec3, var_ray_orig, SC_INPUT]);
    b.emit(
        OP_VARIABLE,
        &[ptr_hit_attr, var_hit_attr, SC_HIT_ATTRIBUTE_KHR],
    );

    let entry_lbl = b.alloc_id();
    let hit_lbl = b.alloc_id();
    let merge_lbl = b.alloc_id();

    let orig = b.alloc_id();
    let ox = b.alloc_id();
    let oy = b.alloc_id();
    let dx = b.alloc_id();
    let dy = b.alloc_id();
    let dx2 = b.alloc_id();
    let dy2 = b.alloc_id();
    let d2 = b.alloc_id();
    let is_hit = b.alloc_id();
    let is_core = b.alloc_id();
    let attr_val = b.alloc_id();
    let reported = b.alloc_id();

    b.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
    b.emit(OP_LABEL, &[entry_lbl]);
    b.emit(OP_LOAD, &[ty_vec3, orig, var_ray_orig]);
    b.emit(OP_COMPOSITE_EXTRACT, &[ty_f32, ox, orig, 0]);
    b.emit(OP_COMPOSITE_EXTRACT, &[ty_f32, oy, orig, 1]);
    b.emit(OP_F_SUB, &[ty_f32, dx, ox, c_cx]);
    b.emit(OP_F_SUB, &[ty_f32, dy, oy, c_cy]);
    b.emit(OP_F_MUL, &[ty_f32, dx2, dx, dx]);
    b.emit(OP_F_MUL, &[ty_f32, dy2, dy, dy]);
    b.emit(OP_F_ADD, &[ty_f32, d2, dx2, dy2]);
    b.emit(OP_F_ORD_LESS_THAN, &[ty_bool, is_hit, d2, c_r2_outer]);
    b.emit(OP_SELECTION_MERGE, &[merge_lbl, 0]);
    b.emit(OP_BRANCH_CONDITIONAL, &[is_hit, hit_lbl, merge_lbl]);

    b.emit(OP_LABEL, &[hit_lbl]);
    b.emit(OP_F_ORD_LESS_THAN, &[ty_bool, is_core, d2, c_r2_core]);
    b.emit(OP_SELECT, &[ty_u32, attr_val, is_core, c_u1, c_u2]);
    b.emit(OP_STORE, &[var_hit_attr, attr_val]);
    b.emit(
        OP_REPORT_INTERSECTION_KHR,
        &[ty_bool, reported, c_t_hit, c_u0],
    );
    b.emit(OP_BRANCH, &[merge_lbl]);

    b.emit(OP_LABEL, &[merge_lbl]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    let words = b.finish();
    validate_spirv(&words).expect("validate build_procedural_sphere_intersection_spirv");
    words
}

/// SPIR-V 1.4 `ClosestHitKHR` for the procedural AABB sphere:
/// reads the custom `HitAttributeKHR` (`1` = core, `2` = ring), passes it into Callable Shader 1
/// via `CallableDataKHR`, and stores the shaded color in `IncomingRayPayloadKHR`.
fn build_procedural_closest_hit_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_CAPABILITY, &[CAP_RAY_TRACING_KHR]);
    b.emit_extension("SPV_KHR_ray_tracing");
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);

    let main_fn = b.alloc_id();
    let var_in_payload = b.alloc_id();
    let var_hit_attr = b.alloc_id();
    let var_call_data = b.alloc_id();
    b.emit_entry_point(
        EXEC_CLOSEST_HIT_KHR,
        main_fn,
        "main",
        &[var_in_payload, var_hit_attr, var_call_data],
    );

    let ty_void = b.alloc_id();
    let ty_fn = b.alloc_id();
    let ty_u32 = b.alloc_id();
    let ptr_in_payload = b.alloc_id();
    let ptr_hit_attr = b.alloc_id();
    let ptr_call_data = b.alloc_id();

    b.emit(OP_DECORATE, &[var_call_data, DEC_LOCATION, 0]);

    b.emit(OP_TYPE_VOID, &[ty_void]);
    b.emit(OP_TYPE_FUNCTION, &[ty_fn, ty_void]);
    b.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
    b.emit(
        OP_TYPE_POINTER,
        &[ptr_in_payload, SC_INCOMING_RAY_PAYLOAD_KHR, ty_u32],
    );
    b.emit(
        OP_TYPE_POINTER,
        &[ptr_hit_attr, SC_HIT_ATTRIBUTE_KHR, ty_u32],
    );
    b.emit(
        OP_TYPE_POINTER,
        &[ptr_call_data, SC_CALLABLE_DATA_KHR, ty_u32],
    );

    let c_u1 = b.alloc_id();
    b.emit(OP_CONSTANT, &[ty_u32, c_u1, 1]);

    b.emit(
        OP_VARIABLE,
        &[ptr_in_payload, var_in_payload, SC_INCOMING_RAY_PAYLOAD_KHR],
    );
    b.emit(
        OP_VARIABLE,
        &[ptr_hit_attr, var_hit_attr, SC_HIT_ATTRIBUTE_KHR],
    );
    b.emit(
        OP_VARIABLE,
        &[ptr_call_data, var_call_data, SC_CALLABLE_DATA_KHR],
    );

    let entry_lbl = b.alloc_id();
    let attr_val = b.alloc_id();
    let shaded = b.alloc_id();

    b.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
    b.emit(OP_LABEL, &[entry_lbl]);
    b.emit(OP_LOAD, &[ty_u32, attr_val, var_hit_attr]);
    b.emit(OP_STORE, &[var_call_data, attr_val]);
    b.emit(OP_EXECUTE_CALLABLE_KHR, &[c_u1, var_call_data]);
    b.emit(OP_LOAD, &[ty_u32, shaded, var_call_data]);
    b.emit(OP_STORE, &[var_in_payload, shaded]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    let words = b.finish();
    validate_spirv(&words).expect("validate build_procedural_closest_hit_spirv");
    words
}

/// SPIR-V 1.4 `CallableKHR` 0: writes `CALLABLE_REFLECT_BASE` into `IncomingCallableDataKHR`.
fn build_callable_reflect_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_CAPABILITY, &[CAP_RAY_TRACING_KHR]);
    b.emit_extension("SPV_KHR_ray_tracing");
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);

    let main_fn = b.alloc_id();
    let var_call_data = b.alloc_id();
    b.emit_entry_point(EXEC_CALLABLE_KHR, main_fn, "main", &[var_call_data]);

    let ty_void = b.alloc_id();
    let ty_fn = b.alloc_id();
    let ty_u32 = b.alloc_id();
    let ptr_call_data = b.alloc_id();
    let c_color = b.alloc_id();

    b.emit(OP_TYPE_VOID, &[ty_void]);
    b.emit(OP_TYPE_FUNCTION, &[ty_fn, ty_void]);
    b.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
    b.emit(
        OP_TYPE_POINTER,
        &[ptr_call_data, SC_INCOMING_CALLABLE_DATA_KHR, ty_u32],
    );
    b.emit(OP_CONSTANT, &[ty_u32, c_color, CALLABLE_REFLECT_BASE]);
    b.emit(
        OP_VARIABLE,
        &[ptr_call_data, var_call_data, SC_INCOMING_CALLABLE_DATA_KHR],
    );

    let entry_lbl = b.alloc_id();
    b.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
    b.emit(OP_LABEL, &[entry_lbl]);
    b.emit(OP_STORE, &[var_call_data, c_color]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    let words = b.finish();
    validate_spirv(&words).expect("validate build_callable_reflect_spirv");
    words
}

/// SPIR-V 1.4 `CallableKHR` 1: reads the custom hit attribute (`1` = core, `2` = ring) from
/// `IncomingCallableDataKHR` and writes `PROC_CORE_COLOR` or `PROC_RING_COLOR` back into it.
fn build_callable_procedural_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_CAPABILITY, &[CAP_RAY_TRACING_KHR]);
    b.emit_extension("SPV_KHR_ray_tracing");
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);

    let main_fn = b.alloc_id();
    let var_call_data = b.alloc_id();
    b.emit_entry_point(EXEC_CALLABLE_KHR, main_fn, "main", &[var_call_data]);

    let ty_void = b.alloc_id();
    let ty_bool = b.alloc_id();
    let ty_u32 = b.alloc_id();
    let ty_fn = b.alloc_id();
    let ptr_call_data = b.alloc_id();

    b.emit(OP_TYPE_VOID, &[ty_void]);
    b.emit(OP_TYPE_BOOL, &[ty_bool]);
    b.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
    b.emit(OP_TYPE_FUNCTION, &[ty_fn, ty_void]);
    b.emit(
        OP_TYPE_POINTER,
        &[ptr_call_data, SC_INCOMING_CALLABLE_DATA_KHR, ty_u32],
    );

    let c_u1 = b.alloc_id();
    let c_core = b.alloc_id();
    let c_ring = b.alloc_id();
    b.emit(OP_CONSTANT, &[ty_u32, c_u1, 1]);
    b.emit(OP_CONSTANT, &[ty_u32, c_core, PROC_CORE_COLOR]);
    b.emit(OP_CONSTANT, &[ty_u32, c_ring, PROC_RING_COLOR]);
    b.emit(
        OP_VARIABLE,
        &[ptr_call_data, var_call_data, SC_INCOMING_CALLABLE_DATA_KHR],
    );

    let entry_lbl = b.alloc_id();
    let tag = b.alloc_id();
    let is_core = b.alloc_id();
    let color = b.alloc_id();

    b.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
    b.emit(OP_LABEL, &[entry_lbl]);
    b.emit(OP_LOAD, &[ty_u32, tag, var_call_data]);
    b.emit(OP_I_EQUAL, &[ty_bool, is_core, tag, c_u1]);
    b.emit(OP_SELECT, &[ty_u32, color, is_core, c_core, c_ring]);
    b.emit(OP_STORE, &[var_call_data, color]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    let words = b.finish();
    validate_spirv(&words).expect("validate build_callable_procedural_spirv");
    words
}

/// SPIR-V 1.4 `MissKHR` writing a constant `u32` color into `IncomingRayPayloadKHR`.
fn build_miss_spirv(color: u32) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_CAPABILITY, &[CAP_RAY_TRACING_KHR]);
    b.emit_extension("SPV_KHR_ray_tracing");
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);

    let main_fn = b.alloc_id();
    let var_payload = b.alloc_id();
    b.emit_entry_point(EXEC_MISS_KHR, main_fn, "main", &[var_payload]);

    let ty_void = b.alloc_id();
    let ty_fn = b.alloc_id();
    let ty_u32 = b.alloc_id();
    let ptr_payload = b.alloc_id();
    let c_color = b.alloc_id();

    b.emit(OP_TYPE_VOID, &[ty_void]);
    b.emit(OP_TYPE_FUNCTION, &[ty_fn, ty_void]);
    b.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
    b.emit(
        OP_TYPE_POINTER,
        &[ptr_payload, SC_INCOMING_RAY_PAYLOAD_KHR, ty_u32],
    );
    b.emit(OP_CONSTANT, &[ty_u32, c_color, color]);
    b.emit(
        OP_VARIABLE,
        &[ptr_payload, var_payload, SC_INCOMING_RAY_PAYLOAD_KHR],
    );

    let entry_lbl = b.alloc_id();
    b.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
    b.emit(OP_LABEL, &[entry_lbl]);
    b.emit(OP_STORE, &[var_payload, c_color]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    let words = b.finish();
    validate_spirv(&words).expect("validate build_miss_spirv");
    words
}

fn build_tlas_instance_desc(
    instance_id: u32,
    mask: u8,
    sbt_record_offset: u32,
    flags: u8,
) -> [u8; 64] {
    let mut inst = [0u8; 64];
    let ident: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    for (i, val) in ident.iter().enumerate() {
        inst[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
    }
    let id_mask = (instance_id & 0x00FF_FFFF) | (u32::from(mask) << 24);
    let sbt_flags = (sbt_record_offset & 0x00FF_FFFF) | (u32::from(flags) << 24);
    inst[48..52].copy_from_slice(&id_mask.to_le_bytes());
    inst[52..56].copy_from_slice(&sbt_flags.to_le_bytes());
    inst
}

#[test]
fn entry759_dxr_recursive_2bounce_procedural_aabb_and_callable_sbt_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("dxr_recursive_aabb_callable") else {
        return;
    };
    if !caps.ray_tracing_pipeline_supported || caps.rt_max_ray_recursion_depth < 2 {
        eprintln!(
            "[entry759 skip] dxr_recursive_aabb_callable: `{}` rt_pipeline={} max_rec={}",
            caps.device_name, caps.ray_tracing_pipeline_supported, caps.rt_max_ray_recursion_depth
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const W: u32 = 12;
    const H: u32 = 12;
    const PSO_RT: u64 = 759_100;

    let rt_tlas_binding = D3d12ExecShaderBindingSpec {
        kind: 11, // AccelerationStructure
        register: 0,
        space: 0,
        spirv_binding: 0,
    };
    let rt_out_binding = D3d12ExecShaderBindingSpec {
        kind: 4, // StructuredUav (StorageBuffer)
        register: 0,
        space: 0,
        spirv_binding: 1,
    };

    let pso_spec = D3d12ExecRtPsoSpec {
        id: PSO_RT,
        shaders: vec![
            D3d12ExecRtShaderSpec {
                export_name: "RayGen".to_owned(),
                stage: D3d12ExecRtShaderStage::RayGeneration,
                spirv: build_raygen_spirv(),
                bindings: vec![rt_tlas_binding, rt_out_binding],
            },
            D3d12ExecRtShaderSpec {
                export_name: "MissSky".to_owned(),
                stage: D3d12ExecRtShaderStage::Miss,
                spirv: build_miss_spirv(MISS_SKY_COLOR),
                bindings: Vec::new(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "MissReflect".to_owned(),
                stage: D3d12ExecRtShaderStage::Miss,
                spirv: build_miss_spirv(MISS_REFLECT_COLOR),
                bindings: Vec::new(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "ClosestHitMirror".to_owned(),
                stage: D3d12ExecRtShaderStage::ClosestHit,
                spirv: build_mirror_closest_hit_spirv(),
                bindings: vec![rt_tlas_binding],
            },
            D3d12ExecRtShaderSpec {
                export_name: "ClosestHitReflectTarget".to_owned(),
                stage: D3d12ExecRtShaderStage::ClosestHit,
                spirv: build_reflect_target_closest_hit_spirv(),
                bindings: Vec::new(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "IntersectSphere".to_owned(),
                stage: D3d12ExecRtShaderStage::Intersection,
                spirv: build_procedural_sphere_intersection_spirv(),
                bindings: Vec::new(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "ClosestHitProcedural".to_owned(),
                stage: D3d12ExecRtShaderStage::ClosestHit,
                spirv: build_procedural_closest_hit_spirv(),
                bindings: Vec::new(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "CallableReflect".to_owned(),
                stage: D3d12ExecRtShaderStage::Callable,
                spirv: build_callable_reflect_spirv(),
                bindings: Vec::new(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "CallableProcedural".to_owned(),
                stage: D3d12ExecRtShaderStage::Callable,
                spirv: build_callable_procedural_spirv(),
                bindings: Vec::new(),
            },
        ],
        hit_groups: vec![
            D3d12ExecRtHitGroupSpec {
                name: "MirrorHitGroup".to_owned(),
                group_type: 0, // Triangles
                closest_hit_export: Some("ClosestHitMirror".to_owned()),
                any_hit_export: None,
                intersection_export: None,
            },
            D3d12ExecRtHitGroupSpec {
                name: "ReflectTargetHitGroup".to_owned(),
                group_type: 0, // Triangles
                closest_hit_export: Some("ClosestHitReflectTarget".to_owned()),
                any_hit_export: None,
                intersection_export: None,
            },
            D3d12ExecRtHitGroupSpec {
                name: "ProceduralSphereHitGroup".to_owned(),
                group_type: 1, // Procedural AABB
                closest_hit_export: Some("ClosestHitProcedural".to_owned()),
                any_hit_export: None,
                intersection_export: Some("IntersectSphere".to_owned()),
            },
        ],
        max_recursion_depth: 2,
    };

    let handles = exec
        .ensure_rt_pso(&pso_spec)
        .expect("ensure_rt_pso (2-bounce recursive + procedural AABB + callable)");
    let align = SbtAlignment::from_adapter_props(
        caps.rt_shader_group_handle_size,
        caps.rt_shader_group_handle_alignment,
        caps.rt_shader_group_base_alignment,
    );
    let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
        align,
        SbtRecord::handle_only(&handles["RayGen"]),
        &[
            SbtRecord::handle_only(&handles["MissSky"]),
            SbtRecord::handle_only(&handles["MissReflect"]),
        ],
        &[
            SbtRecord::handle_only(&handles["MirrorHitGroup"]),
            SbtRecord::handle_only(&handles["ReflectTargetHitGroup"]),
            SbtRecord::handle_only(&handles["ProceduralSphereHitGroup"]),
        ],
        &[
            SbtRecord::handle_only(&handles["CallableReflect"]),
            SbtRecord::handle_only(&handles["CallableProcedural"]),
        ],
    )
    .expect("pack SBT with raygen, 2 miss, 3 hit groups, 2 callable");

    // Mirror quad: x in [0..6], y in [0..12], z = 2.0.
    let mirror_verts: [f32; 18] = [
        0.0, 0.0, 2.0, 6.0, 0.0, 2.0, 6.0, 12.0, 2.0, 0.0, 0.0, 2.0, 6.0, 12.0, 2.0, 0.0, 12.0, 2.0,
    ];
    let mirror_vb: Vec<u8> = mirror_verts.iter().flat_map(|v| v.to_le_bytes()).collect();

    // Vertical reflection target quad at x = 8.0, y in [0..6], z in [1..3].
    // Primary rays at x + 0.5 never intersect x = 8.0; secondary reflection rays from the mirror
    // along (+1, 0, 0) at z = 2.0 hit this quad for y in [0..6] and miss it for y in [6..12].
    let target_verts: [f32; 18] = [
        8.0, 0.0, 1.0, 8.0, 6.0, 1.0, 8.0, 6.0, 3.0, 8.0, 0.0, 1.0, 8.0, 6.0, 3.0, 8.0, 0.0, 3.0,
    ];
    let target_vb: Vec<u8> = target_verts.iter().flat_map(|v| v.to_le_bytes()).collect();

    // Procedural AABB: min=(7.0, 2.0, 4.0), max=(11.0, 6.0, 8.0) (24 bytes = 6 f32s).
    let aabb_floats: [f32; 6] = [7.0, 2.0, 4.0, 11.0, 6.0, 8.0];
    let aabb_bytes: Vec<u8> = aabb_floats.iter().flat_map(|v| v.to_le_bytes()).collect();

    const ID_VB_MIRROR: u64 = 759_101;
    const ID_VB_TARGET: u64 = 759_102;
    const ID_AABB_SPHERE: u64 = 759_103;
    const ID_BLAS_MIRROR: u64 = 759_104;
    const ID_BLAS_TARGET: u64 = 759_105;
    const ID_BLAS_SPHERE: u64 = 759_106;
    const ID_TLAS: u64 = 759_107;
    const ID_SCRATCH: u64 = 759_108;
    const ID_INSTANCES: u64 = 759_109;
    const ID_SBT: u64 = 759_110;
    const ID_OUT: u64 = 759_111;

    let mirror_tri = [D3d12ExecRtTriangleGeomSpec {
        vertex_res_id: ID_VB_MIRROR,
        vertex_offset: 0,
        vertex_count: 6,
        vertex_stride: 12,
        vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
        index_res_id: None,
        index_offset: 0,
        index_count: 0,
        index_format: 0,
        opaque: true,
    }];
    let target_tri = [D3d12ExecRtTriangleGeomSpec {
        vertex_res_id: ID_VB_TARGET,
        vertex_offset: 0,
        vertex_count: 6,
        vertex_stride: 12,
        vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
        index_res_id: None,
        index_offset: 0,
        index_count: 0,
        index_format: 0,
        opaque: true,
    }];
    let sphere_geom = [D3d12ExecRtGeomSpec::Aabbs(D3d12ExecRtAabbGeomSpec {
        aabb_res_id: ID_AABB_SPHERE,
        aabb_offset: 0,
        aabb_count: 1,
        aabb_stride: 24,
        opaque: true,
    })];

    let blas_mirror_info = exec
        .query_rt_as_prebuild_info(false, &mirror_tri, 0)
        .expect("BLAS mirror prebuild info");
    let blas_target_info = exec
        .query_rt_as_prebuild_info(false, &target_tri, 0)
        .expect("BLAS target prebuild info");
    let blas_sphere_info = exec
        .query_rt_as_prebuild_info_geoms(false, &sphere_geom, 0)
        .expect("BLAS procedural AABB prebuild info");
    let tlas_info = exec
        .query_rt_as_prebuild_info(true, &[], 3)
        .expect("TLAS prebuild info");

    let scratch_size = blas_mirror_info
        .scratch_data_size_bytes
        .max(blas_target_info.scratch_data_size_bytes)
        .max(blas_sphere_info.scratch_data_size_bytes)
        .max(tlas_info.scratch_data_size_bytes)
        .max(65536);

    let mut inst_bytes = Vec::with_capacity(192);
    inst_bytes.extend_from_slice(&build_tlas_instance_desc(0, 0xFF, 0, 0));
    inst_bytes.extend_from_slice(&build_tlas_instance_desc(1, 0xFF, 1, 0));
    inst_bytes.extend_from_slice(&build_tlas_instance_desc(2, 0xFF, 2, 0));

    let out_count = (W * H) as usize;
    let out_bytes_len = (out_count * 4) as u64;
    let init_out: Vec<u8> = vec![SENTINEL_INIT; out_count]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();

    let resources = vec![
        make_buf_spec(ID_VB_MIRROR, 256, true, false),
        make_buf_spec(ID_VB_TARGET, 256, true, false),
        make_buf_spec(ID_AABB_SPHERE, 256, true, false),
        make_buf_spec(
            ID_BLAS_MIRROR,
            blas_mirror_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        make_buf_spec(
            ID_BLAS_TARGET,
            blas_target_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        make_buf_spec(
            ID_BLAS_SPHERE,
            blas_sphere_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        make_buf_spec(
            ID_TLAS,
            tlas_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        make_buf_spec(ID_SCRATCH, scratch_size, false, false),
        make_buf_spec(ID_INSTANCES, 256, true, false),
        make_buf_spec(ID_SBT, sbt_layout.total_bytes.max(256), true, false),
        make_buf_spec(ID_OUT, out_bytes_len.max(1024), true, true),
    ];

    let bindings = vec![
        D3d12ExecBoundSlot {
            spirv_binding: 0,
            kind: 11,
            stages: SHADER_STAGE_RT_ALL_BITS,
            payload: D3d12ExecResolvedBinding::AccelerationStructure {
                resource_id: ID_TLAS,
                offset: 0,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: 1,
            kind: 4,
            stages: SHADER_STAGE_RT_ALL_BITS,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: ID_OUT,
                offset: 0,
                size: out_bytes_len,
            },
        },
    ];

    let cmds = vec![
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: ID_BLAS_MIRROR,
            dst_offset: 0,
            scratch_res_id: ID_SCRATCH,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(mirror_tri.to_vec()),
        },
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: ID_BLAS_TARGET,
            dst_offset: 0,
            scratch_res_id: ID_SCRATCH,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(target_tri.to_vec()),
        },
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: ID_BLAS_SPHERE,
            dst_offset: 0,
            scratch_res_id: ID_SCRATCH,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::BottomLevelGeometries(sphere_geom.to_vec()),
        },
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: ID_TLAS,
            dst_offset: 0,
            scratch_res_id: ID_SCRATCH,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                instance_buf_id: ID_INSTANCES,
                instance_buf_offset: 0,
                instance_count: 3,
                instance_blas_targets: vec![
                    (ID_BLAS_MIRROR, 0),
                    (ID_BLAS_TARGET, 0),
                    (ID_BLAS_SPHERE, 0),
                ],
            },
        },
        D3d12ExecCommand::TraceRays {
            pso_id: PSO_RT,
            bindings,
            raygen: sbt_layout.raygen.to_dispatch_region(ID_SBT),
            miss: sbt_layout.miss.to_dispatch_region(ID_SBT),
            hit_group: sbt_layout.hit_group.to_dispatch_region(ID_SBT),
            callable: sbt_layout.callable.to_dispatch_region(ID_SBT),
            width: W,
            height: H,
            depth: 1,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[
                (ID_VB_MIRROR, &mirror_vb),
                (ID_VB_TARGET, &target_vb),
                (ID_AABB_SPHERE, &aabb_bytes),
                (ID_INSTANCES, &inst_bytes),
                (ID_SBT, &sbt_bytes),
                (ID_OUT, &init_out),
            ],
            &[(ID_OUT, out_bytes_len as usize)],
            &[],
            &[],
            &cmds,
            None,
        )
        .expect("DXR recursive + procedural AABB + callable execute_batch");

    let out_raw = find_rb(&res.readback_buffers, ID_OUT);
    let mut mirror_hit_reflect = 0u32;
    let mut mirror_miss_reflect = 0u32;
    let mut proc_core = 0u32;
    let mut proc_ring = 0u32;
    let mut aabb_corner_miss = 0u32;
    let mut outer_sky = 0u32;

    let exp_mirror_reflect_hit = CALLABLE_REFLECT_BASE ^ MIRROR_XOR_TAG;
    let exp_mirror_reflect_miss = MISS_REFLECT_COLOR ^ MIRROR_XOR_TAG;

    for y in 0..H {
        for x in 0..W {
            let idx = (y * W + x) as usize;
            let got = u32::from_le_bytes(out_raw[idx * 4..idx * 4 + 4].try_into().unwrap());
            let exp = if x < 6 {
                if y < 6 {
                    mirror_hit_reflect += 1;
                    exp_mirror_reflect_hit
                } else {
                    mirror_miss_reflect += 1;
                    exp_mirror_reflect_miss
                }
            } else if (7..11).contains(&x) && (2..6).contains(&y) {
                let dx = (x as f32 + 0.5) - 9.0;
                let dy = (y as f32 + 0.5) - 4.0;
                let d2 = dx * dx + dy * dy;
                if d2 < 1.0 {
                    proc_core += 1;
                    PROC_CORE_COLOR
                } else if d2 < 3.24 {
                    proc_ring += 1;
                    PROC_RING_COLOR
                } else {
                    aabb_corner_miss += 1;
                    MISS_SKY_COLOR
                }
            } else {
                outer_sky += 1;
                MISS_SKY_COLOR
            };

            assert_eq!(
                got, exp,
                "DXR pixel ({x},{y}): got=0x{got:08X} exp=0x{exp:08X}"
            );
        }
    }

    assert_eq!(mirror_hit_reflect, 36);
    assert_eq!(mirror_miss_reflect, 36);
    assert_eq!(proc_core, 4);
    assert_eq!(proc_ring, 8);
    assert_eq!(aabb_corner_miss, 4);
    assert_eq!(outer_sky, 56);
    eprintln!(
        "[entry759] dxr_recursive_aabb_callable PASS on `{}`: refl_hit={mirror_hit_reflect} refl_miss={mirror_miss_reflect} proc_core={proc_core} proc_ring={proc_ring} aabb_corner_miss={aabb_corner_miss} sky={outer_sky}",
        caps.device_name
    );

    let all_ids = [
        ID_VB_MIRROR,
        ID_VB_TARGET,
        ID_AABB_SPHERE,
        ID_BLAS_MIRROR,
        ID_BLAS_TARGET,
        ID_BLAS_SPHERE,
        ID_TLAS,
        ID_SCRATCH,
        ID_INSTANCES,
        ID_SBT,
        ID_OUT,
    ];
    cleanup_and_check_leaks(&mut exec, &all_ids, "dxr_recursive_aabb_callable");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Hardware sRGB Pipeline (R8G8B8A8_SRGB, BC1_SRGB, BC3_SRGB, BC7_SRGB
//         -> Linear PS Math -> R8G8B8A8_SRGB RTV) + BC2_UNORM + BC6H_SF16
// ============================================================================

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(c: f32) -> f32 {
    let clamped = c.clamp(0.0, 1.0);
    if clamped <= 0.0031308 {
        clamped * 12.92
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    }
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = (h & 0x3FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign << 31)
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            let bits = (sign << 31) | (((e + 127) as u32) << 23) | (m << 13);
            f32::from_bits(bits)
        }
    } else if exp == 31 {
        let bits = (sign << 31) | (0xFF << 23) | (mant << 13);
        f32::from_bits(bits)
    } else {
        let bits = (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (mant << 13);
        f32::from_bits(bits)
    }
}

fn write_bits_le(buf: &mut [u8], bit_offset: usize, num_bits: usize, value: u32) {
    for i in 0..num_bits {
        let bit = (value >> i) & 1;
        let pos = bit_offset + i;
        if bit != 0 {
            buf[pos / 8] |= 1 << (pos % 8);
        }
    }
}

fn pack_rgb565(r5: u16, g6: u16, b5: u16) -> u16 {
    ((r5 & 0x1F) << 11) | ((g6 & 0x3F) << 5) | (b5 & 0x1F)
}

fn rgb565_to_f32(c: u16) -> [f32; 3] {
    let r = ((c >> 11) & 0x1F) as f32 / 31.0;
    let g = ((c >> 5) & 0x3F) as f32 / 63.0;
    let b = (c & 0x1F) as f32 / 31.0;
    [r, g, b]
}

fn encode_bc1_solid(r5: u16, g6: u16, b5: u16) -> ([u8; 8], [f32; 4]) {
    let c0 = pack_rgb565(r5, g6, b5);
    assert!(c0 > 0);
    let c1 = 0u16;
    let mut block = [0u8; 8];
    block[0..2].copy_from_slice(&c0.to_le_bytes());
    block[2..4].copy_from_slice(&c1.to_le_bytes());
    let rgb = rgb565_to_f32(c0);
    (block, [rgb[0], rgb[1], rgb[2], 1.0])
}

/// Encodes a 4x4 BC2 block with explicit 4-bit alpha per row (`row_alpha[y] in 0..=15`)
/// and solid RGB565 color.
fn encode_bc2_row_alpha(r5: u16, g6: u16, b5: u16, row_alpha: [u8; 4]) -> ([u8; 16], [f32; 3]) {
    let mut block = [0u8; 16];
    for (y, &a4) in row_alpha.iter().enumerate() {
        let nibble = u16::from(a4 & 0xF);
        let row_word = nibble | (nibble << 4) | (nibble << 8) | (nibble << 12);
        block[y * 2..y * 2 + 2].copy_from_slice(&row_word.to_le_bytes());
    }
    let (bc1, rgba) = encode_bc1_solid(r5, g6, b5);
    block[8..16].copy_from_slice(&bc1);
    (block, [rgba[0], rgba[1], rgba[2]])
}

fn encode_bc3_solid(r5: u16, g6: u16, b5: u16, a0: u8) -> ([u8; 16], [f32; 4]) {
    let mut block = [0u8; 16];
    block[0] = a0;
    block[1] = 0;
    let (bc1, rgb) = encode_bc1_solid(r5, g6, b5);
    block[8..16].copy_from_slice(&bc1);
    (block, [rgb[0], rgb[1], rgb[2], a0 as f32 / 255.0])
}

fn encode_bc7_mode6_solid(r: u8, g: u8, b: u8, a: u8) -> ([u8; 16], [f32; 4]) {
    let p_bit = r & 1;
    assert_eq!(g & 1, p_bit);
    assert_eq!(b & 1, p_bit);
    assert_eq!(a & 1, p_bit);
    let mut block = [0u8; 16];
    write_bits_le(&mut block, 0, 7, 0b100_0000); // Mode 6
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
    (
        block,
        [
            r as f32 / 255.0,
            g as f32 / 255.0,
            b as f32 / 255.0,
            a as f32 / 255.0,
        ],
    )
}

/// Unquantizes a 10-bit signed BC6H_SF16 Mode 11 endpoint (`-511..=511`) into IEEE FP16 -> f32.
fn bc6h_sf16_unquant10(val: i32) -> f32 {
    assert!((-511..=511).contains(&val));
    let neg = val < 0;
    let mag = val.unsigned_abs();
    let unq = if mag == 0 {
        0u32
    } else if mag >= 511 {
        0x7FFF
    } else {
        (mag << 6) + 0x20
    };
    let finished = ((unq * 31) >> 5) as u16;
    let f16_bits = if neg && finished != 0 {
        0x8000 | finished
    } else {
        finished
    };
    f16_bits_to_f32(f16_bits)
}

/// Encodes a solid 4x4 BC6H_SF16 block using Mode 11 (direct 10-bit signed endpoints, no delta).
fn encode_bc6h_sf16_solid(r10: i32, g10: i32, b10: i32) -> ([u8; 16], [f32; 4]) {
    let to_u10 = |v: i32| -> u32 { (v as u32) & 0x3FF };
    let mut block = [0u8; 16];
    write_bits_le(&mut block, 0, 5, 0b00011); // Mode 11
    write_bits_le(&mut block, 5, 10, to_u10(r10));
    write_bits_le(&mut block, 15, 10, to_u10(g10));
    write_bits_le(&mut block, 25, 10, to_u10(b10));
    write_bits_le(&mut block, 35, 10, to_u10(r10));
    write_bits_le(&mut block, 45, 10, to_u10(g10));
    write_bits_le(&mut block, 55, 10, to_u10(b10));
    let expected = [
        bc6h_sf16_unquant10(r10),
        bc6h_sf16_unquant10(g10),
        bc6h_sf16_unquant10(b10),
        1.0,
    ];
    (block, expected)
}

const FULLSCREEN_VS_HLSL: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
};
VsOut VSMain(uint vid : SV_VertexID) {
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    VsOut o;
    o.pos = float4(p, 0.0, 1.0);
    return o;
}
"#;

const SRGB_SAMPLE_LINEAR_PS_HLSL: &str = r#"
Texture2D<float4> tRgba8Srgb : register(t0);
Texture2D<float4> tBc1Srgb   : register(t1);
Texture2D<float4> tBc3Srgb   : register(t2);
Texture2D<float4> tBc7Srgb   : register(t3);
SamplerState sPoint          : register(s0);

float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    uint col = (uint)pos.x;
    float2 uv = float2(0.5, 0.5);
    if (col == 0) return tRgba8Srgb.SampleLevel(sPoint, uv, 0);
    if (col == 1) return tBc1Srgb.SampleLevel(sPoint, uv, 0);
    if (col == 2) return tBc3Srgb.SampleLevel(sPoint, uv, 0);
    return tBc7Srgb.SampleLevel(sPoint, uv, 0);
}
"#;

const SRGB_MATH_ENCODE_PS_HLSL: &str = r#"
Texture2D<float4> tRgba8Srgb : register(t0);
Texture2D<float4> tBc1Srgb   : register(t1);
Texture2D<float4> tBc3Srgb   : register(t2);
Texture2D<float4> tBc7Srgb   : register(t3);
SamplerState sPoint          : register(s0);

float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    uint col = (uint)pos.x;
    float2 uv = float2(0.5, 0.5);
    float4 c;
    if (col == 0) c = tRgba8Srgb.SampleLevel(sPoint, uv, 0);
    else if (col == 1) c = tBc1Srgb.SampleLevel(sPoint, uv, 0);
    else if (col == 2) c = tBc3Srgb.SampleLevel(sPoint, uv, 0);
    else c = tBc7Srgb.SampleLevel(sPoint, uv, 0);
    return float4(c.rgb * 0.5 + 0.05, c.a);
}
"#;

const BC2_BC6H_PS_HLSL: &str = r#"
Texture2D<float4> tBc2      : register(t0);
Texture2D<float4> tBc6hSf16 : register(t1);
SamplerState sPoint         : register(s0);

float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    uint x = (uint)pos.x;
    uint y = (uint)pos.y;
    if (x < 4) {
        float2 uv = float2((x + 0.5) / 4.0, (y + 0.5) / 4.0);
        return tBc2.SampleLevel(sPoint, uv, 0);
    }
    float2 uv = float2(((x - 4) + 0.5) / 8.0, (y + 0.5) / 4.0);
    return tBc6hSf16.SampleLevel(sPoint, uv, 0);
}
"#;

#[test]
fn entry759_hardware_srgb_pipeline_and_bc2_bc6h_sf16_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("srgb_bc2_bc6h_sf16") else {
        return;
    };

    let (vs_spv, _) = compile_hlsl("fs_vs.hlsl", FULLSCREEN_VS_HLSL, "VSMain", "vs_5_0", 0);
    let (ps_lin_spv, ps_lin_b) = compile_hlsl(
        "srgb_lin_ps.hlsl",
        SRGB_SAMPLE_LINEAR_PS_HLSL,
        "PSMain",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_enc_spv, ps_enc_b) = compile_hlsl(
        "srgb_enc_ps.hlsl",
        SRGB_MATH_ENCODE_PS_HLSL,
        "PSMain",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_ext_spv, ps_ext_b) = compile_hlsl(
        "bc2_bc6h_ps.hlsl",
        BC2_BC6H_PS_HLSL,
        "PSMain",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    const PSO_SRGB_LIN: u64 = 759_200;
    const PSO_SRGB_ENC: u64 = 759_201;
    const PSO_EXT_BC: u64 = 759_202;

    let gfx_psos = vec![
        base_gfx_pso(
            PSO_SRGB_LIN,
            vs_spv.clone(),
            ps_lin_spv,
            ps_lin_b.clone(),
            DXGI_FORMAT_R32G32B32A32_FLOAT,
        ),
        base_gfx_pso(
            PSO_SRGB_ENC,
            vs_spv.clone(),
            ps_enc_spv,
            ps_enc_b.clone(),
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        ),
        base_gfx_pso(
            PSO_EXT_BC,
            vs_spv,
            ps_ext_spv,
            ps_ext_b.clone(),
            DXGI_FORMAT_R32G32B32A32_FLOAT,
        ),
    ];

    // 1. RGBA8_UNORM_SRGB 4x4 texture: [188, 128, 64, 200]
    let rgba8_srgb_px: [u8; 4] = [188, 128, 64, 200];
    let mut rgba8_upload = vec![0u8; D3D12_TEXTURE_DATA_PITCH_ALIGNMENT as usize * 4];
    for y in 0..4usize {
        for x in 0..4usize {
            let off = y * D3D12_TEXTURE_DATA_PITCH_ALIGNMENT as usize + x * 4;
            rgba8_upload[off..off + 4].copy_from_slice(&rgba8_srgb_px);
        }
    }
    let exp_rgba8_srgb_raw = [
        rgba8_srgb_px[0] as f32 / 255.0,
        rgba8_srgb_px[1] as f32 / 255.0,
        rgba8_srgb_px[2] as f32 / 255.0,
        rgba8_srgb_px[3] as f32 / 255.0,
    ];

    // 2. BC1_UNORM_SRGB 4x4 block (8 bytes, padded to 256)
    let (bc1_blk, exp_bc1_srgb_raw) = encode_bc1_solid(23, 32, 8);
    let mut bc1_upload = vec![0u8; 256];
    bc1_upload[0..8].copy_from_slice(&bc1_blk);

    // 3. BC3_UNORM_SRGB 4x4 block (16 bytes, padded to 256)
    let (bc3_blk, exp_bc3_srgb_raw) = encode_bc3_solid(15, 48, 24, 160);
    let mut bc3_upload = vec![0u8; 256];
    bc3_upload[0..16].copy_from_slice(&bc3_blk);

    // 4. BC7_UNORM_SRGB 4x4 block (16 bytes, padded to 256)
    let (bc7_blk, exp_bc7_srgb_raw) = encode_bc7_mode6_solid(210, 140, 70, 180);
    let mut bc7_upload = vec![0u8; 256];
    bc7_upload[0..16].copy_from_slice(&bc7_blk);

    // 5. BC2_UNORM 4x4 block (explicit 4-bit alpha per row + RGB565)
    let bc2_row_alphas: [u8; 4] = [15, 10, 5, 0];
    let (bc2_blk, exp_bc2_rgb) = encode_bc2_row_alpha(25, 40, 12, bc2_row_alphas);
    let mut bc2_upload = vec![0u8; 256];
    bc2_upload[0..16].copy_from_slice(&bc2_blk);

    // 6. BC6H_SF16 8x4 texture (2 blocks side-by-side = 32 bytes, padded to 256):
    //    Block 0: negative + positive HDR floats (-320, +256, -224)
    //    Block 1: large positive + negative + zero (+384, -256, 0)
    let (bc6_blk0, exp_bc6_0) = encode_bc6h_sf16_solid(-320, 256, -224);
    let (bc6_blk1, exp_bc6_1) = encode_bc6h_sf16_solid(384, -256, 0);
    let mut bc6_upload = vec![0u8; 256];
    bc6_upload[0..16].copy_from_slice(&bc6_blk0);
    bc6_upload[16..32].copy_from_slice(&bc6_blk1);

    assert!(exp_bc6_0[0] < -20.0 && exp_bc6_0[1] > 1.0 && exp_bc6_0[2] < -0.25);
    assert!(exp_bc6_1[0] > 300.0 && exp_bc6_1[1] < -1.0 && exp_bc6_1[2] == 0.0);

    const ID_UP_RGBA8: u64 = 759_210;
    const ID_UP_BC1: u64 = 759_211;
    const ID_UP_BC3: u64 = 759_212;
    const ID_UP_BC7: u64 = 759_213;
    const ID_UP_BC2: u64 = 759_214;
    const ID_UP_BC6: u64 = 759_215;

    const ID_TEX_RGBA8_SRGB: u64 = 759_220;
    const ID_TEX_BC1_SRGB: u64 = 759_221;
    const ID_TEX_BC3_SRGB: u64 = 759_222;
    const ID_TEX_BC7_SRGB: u64 = 759_223;
    const ID_TEX_BC2: u64 = 759_224;
    const ID_TEX_BC6H_SF16: u64 = 759_225;

    const ID_RT_SRGB_LIN: u64 = 759_230;
    const ID_RT_SRGB_ENC: u64 = 759_231;
    const ID_RT_EXT_BC: u64 = 759_232;

    const ID_RB_SRGB_LIN: u64 = 759_240;
    const ID_RB_SRGB_ENC: u64 = 759_241;
    const ID_RB_EXT_BC: u64 = 759_242;

    let pitch_4_f32 = align_up(4 * 16, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let pitch_4_u8 = align_up(4 * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let pitch_12_f32 = align_up(12 * 16, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);

    let resources = vec![
        make_buf_spec(ID_UP_RGBA8, rgba8_upload.len() as u64, true, false),
        make_buf_spec(ID_UP_BC1, 256, true, false),
        make_buf_spec(ID_UP_BC3, 256, true, false),
        make_buf_spec(ID_UP_BC7, 256, true, false),
        make_buf_spec(ID_UP_BC2, 256, true, false),
        make_buf_spec(ID_UP_BC6, 256, true, false),
        make_tex2d_spec(
            ID_TEX_RGBA8_SRGB,
            4,
            4,
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
            false,
        ),
        make_tex2d_spec(ID_TEX_BC1_SRGB, 4, 4, DXGI_FORMAT_BC1_UNORM_SRGB, false),
        make_tex2d_spec(ID_TEX_BC3_SRGB, 4, 4, DXGI_FORMAT_BC3_UNORM_SRGB, false),
        make_tex2d_spec(ID_TEX_BC7_SRGB, 4, 4, DXGI_FORMAT_BC7_UNORM_SRGB, false),
        make_tex2d_spec(ID_TEX_BC2, 4, 4, DXGI_FORMAT_BC2_UNORM, false),
        make_tex2d_spec(ID_TEX_BC6H_SF16, 8, 4, DXGI_FORMAT_BC6H_SF16, false),
        make_tex2d_spec(ID_RT_SRGB_LIN, 4, 1, DXGI_FORMAT_R32G32B32A32_FLOAT, true),
        make_tex2d_spec(ID_RT_SRGB_ENC, 4, 1, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, true),
        make_tex2d_spec(ID_RT_EXT_BC, 12, 4, DXGI_FORMAT_R32G32B32A32_FLOAT, true),
        make_buf_spec(ID_RB_SRGB_LIN, pitch_4_f32 as u64, false, true),
        make_buf_spec(ID_RB_SRGB_ENC, pitch_4_u8 as u64, false, true),
        make_buf_spec(ID_RB_EXT_BC, (pitch_12_f32 * 4) as u64, false, true),
    ];

    let point_sampler = D3d12ExecResolvedBinding::Sampler {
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
    };

    let srv_slot = |bindings: &[D3d12ExecShaderBindingSpec], reg: u32, res_id: u64, fmt: u32| {
        D3d12ExecBoundSlot {
            spirv_binding: find_binding(bindings, 1, reg),
            kind: 1,
            stages: SHADER_STAGE_PIXEL_BIT,
            payload: D3d12ExecResolvedBinding::TextureSrv {
                resource_id: res_id,
                dxgi_format: fmt,
                view_dimension: D3D_SRV_DIMENSION_TEXTURE2D,
                most_detailed_mip: 0,
                mip_levels: 1,
                first_array_slice: 0,
                array_size: 1,
                shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            },
        }
    };
    let smp_slot = |bindings: &[D3d12ExecShaderBindingSpec]| D3d12ExecBoundSlot {
        spirv_binding: find_binding(bindings, 3, 0),
        kind: 3,
        stages: SHADER_STAGE_PIXEL_BIT,
        payload: point_sampler.clone(),
    };

    let srgb_lin_slots = vec![
        srv_slot(
            &ps_lin_b,
            0,
            ID_TEX_RGBA8_SRGB,
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        ),
        srv_slot(&ps_lin_b, 1, ID_TEX_BC1_SRGB, DXGI_FORMAT_BC1_UNORM_SRGB),
        srv_slot(&ps_lin_b, 2, ID_TEX_BC3_SRGB, DXGI_FORMAT_BC3_UNORM_SRGB),
        srv_slot(&ps_lin_b, 3, ID_TEX_BC7_SRGB, DXGI_FORMAT_BC7_UNORM_SRGB),
        smp_slot(&ps_lin_b),
    ];
    let srgb_enc_slots = vec![
        srv_slot(
            &ps_enc_b,
            0,
            ID_TEX_RGBA8_SRGB,
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        ),
        srv_slot(&ps_enc_b, 1, ID_TEX_BC1_SRGB, DXGI_FORMAT_BC1_UNORM_SRGB),
        srv_slot(&ps_enc_b, 2, ID_TEX_BC3_SRGB, DXGI_FORMAT_BC3_UNORM_SRGB),
        srv_slot(&ps_enc_b, 3, ID_TEX_BC7_SRGB, DXGI_FORMAT_BC7_UNORM_SRGB),
        smp_slot(&ps_enc_b),
    ];
    let ext_bc_slots = vec![
        srv_slot(&ps_ext_b, 0, ID_TEX_BC2, DXGI_FORMAT_BC2_UNORM),
        srv_slot(&ps_ext_b, 1, ID_TEX_BC6H_SF16, DXGI_FORMAT_BC6H_SF16),
        smp_slot(&ps_ext_b),
    ];

    let cmds = vec![
        // Upload all 6 textures.
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX_RGBA8_SRGB,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_UP_RGBA8,
            src_offset: 0,
            row_pitch: D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
            width: 4,
            height: 4,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX_BC1_SRGB,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_UP_BC1,
            src_offset: 0,
            row_pitch: 256,
            width: 4,
            height: 4,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX_BC3_SRGB,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_UP_BC3,
            src_offset: 0,
            row_pitch: 256,
            width: 4,
            height: 4,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX_BC7_SRGB,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_UP_BC7,
            src_offset: 0,
            row_pitch: 256,
            width: 4,
            height: 4,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX_BC2,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_UP_BC2,
            src_offset: 0,
            row_pitch: 256,
            width: 4,
            height: 4,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX_BC6H_SF16,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_UP_BC6,
            src_offset: 0,
            row_pitch: 256,
            width: 8,
            height: 4,
            depth: 1,
        },
        barrier_cmd(
            ID_TEX_RGBA8_SRGB,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_TEX_BC1_SRGB,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_TEX_BC3_SRGB,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_TEX_BC7_SRGB,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_TEX_BC2,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_TEX_BC6H_SF16,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        // Pass 1A: Sample sRGB textures -> FP32 RTV (verifies hardware sRGB->linear decode).
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT_SRGB_LIN, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 1.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 1]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SRGB_LIN,
            bindings: srgb_lin_slots,
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            ID_RT_SRGB_LIN,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_SRGB_LIN,
            dst_offset: 0,
            row_pitch: pitch_4_f32,
            width: 4,
            height: 1,
            src_tex_id: ID_RT_SRGB_LIN,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Pass 1B: Sample sRGB textures -> linear math -> R8G8B8A8_UNORM_SRGB RTV.
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT_SRGB_ENC, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 1.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 1]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SRGB_ENC,
            bindings: srgb_enc_slots,
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            ID_RT_SRGB_ENC,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_SRGB_ENC,
            dst_offset: 0,
            row_pitch: pitch_4_u8,
            width: 4,
            height: 1,
            src_tex_id: ID_RT_SRGB_ENC,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Pass 2: Sample BC2_UNORM + BC6H_SF16 -> FP32 RTV.
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT_EXT_BC, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 12.0, 4.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 12, 4]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_EXT_BC,
            bindings: ext_bc_slots,
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            ID_RT_EXT_BC,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_EXT_BC,
            dst_offset: 0,
            row_pitch: pitch_12_f32,
            width: 12,
            height: 4,
            src_tex_id: ID_RT_EXT_BC,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[
                (ID_UP_RGBA8, &rgba8_upload),
                (ID_UP_BC1, &bc1_upload),
                (ID_UP_BC3, &bc3_upload),
                (ID_UP_BC7, &bc7_upload),
                (ID_UP_BC2, &bc2_upload),
                (ID_UP_BC6, &bc6_upload),
            ],
            &[
                (ID_RB_SRGB_LIN, pitch_4_f32 as usize),
                (ID_RB_SRGB_ENC, pitch_4_u8 as usize),
                (ID_RB_EXT_BC, (pitch_12_f32 * 4) as usize),
            ],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("sRGB + BC2 + BC6H_SF16 execute_batch");

    // Verify Pass 1A (hardware sRGB -> linear decode) and Pass 1B (linear math -> hardware sRGB RTV).
    let rb_lin = find_rb(&res.readback_buffers, ID_RB_SRGB_LIN);
    let rb_enc = find_rb(&res.readback_buffers, ID_RB_SRGB_ENC);
    let srgb_cases: [(&str, [f32; 4]); 4] = [
        ("R8G8B8A8_UNORM_SRGB", exp_rgba8_srgb_raw),
        ("BC1_UNORM_SRGB", exp_bc1_srgb_raw),
        ("BC3_UNORM_SRGB", exp_bc3_srgb_raw),
        ("BC7_UNORM_SRGB", exp_bc7_srgb_raw),
    ];

    for (col, (name, raw_srgb)) in srgb_cases.iter().enumerate() {
        let exp_lin = [
            srgb_to_linear(raw_srgb[0]),
            srgb_to_linear(raw_srgb[1]),
            srgb_to_linear(raw_srgb[2]),
            raw_srgb[3],
        ];
        let got_lin = read_rgba32f(rb_lin, pitch_4_f32 as usize, col as u32, 0);
        for c in 0..4 {
            assert!(
                (got_lin[c] - exp_lin[c]).abs() < 0.01,
                "{name} linear decode ch={c}: got={:.5} exp={:.5} (raw_srgb={:.5})",
                got_lin[c],
                exp_lin[c],
                raw_srgb[c]
            );
        }

        let got_enc = read_rgba8(rb_enc, pitch_4_u8 as usize, col as u32, 0);
        let exp_enc = [
            (linear_to_srgb(exp_lin[0] * 0.5 + 0.05) * 255.0).round() as u8,
            (linear_to_srgb(exp_lin[1] * 0.5 + 0.05) * 255.0).round() as u8,
            (linear_to_srgb(exp_lin[2] * 0.5 + 0.05) * 255.0).round() as u8,
            (exp_lin[3] * 255.0).round() as u8,
        ];
        for c in 0..4 {
            let diff = got_enc[c].abs_diff(exp_enc[c]);
            assert!(
                diff <= 2,
                "{name} sRGB RTV encode ch={c}: got={} exp={} diff={diff}",
                got_enc[c],
                exp_enc[c]
            );
        }
    }

    // Verify Pass 2: BC2_UNORM (explicit 4-bit row alphas) + BC6H_SF16 (negative & positive HDR).
    let rb_ext = find_rb(&res.readback_buffers, ID_RB_EXT_BC);
    for y in 0..4u32 {
        let exp_a = bc2_row_alphas[y as usize] as f32 / 15.0;
        for x in 0..4u32 {
            let got = read_rgba32f(rb_ext, pitch_12_f32 as usize, x, y);
            for c in 0..3 {
                assert!(
                    (got[c] - exp_bc2_rgb[c]).abs() < 0.01,
                    "BC2_UNORM ({x},{y}) ch={c}: got={:.5} exp={:.5}",
                    got[c],
                    exp_bc2_rgb[c]
                );
            }
            assert!(
                (got[3] - exp_a).abs() < 0.01,
                "BC2_UNORM ({x},{y}) alpha: got={:.5} exp={:.5}",
                got[3],
                exp_a
            );
        }
        for x in 4..12u32 {
            let got = read_rgba32f(rb_ext, pitch_12_f32 as usize, x, y);
            let exp = if x < 8 { exp_bc6_0 } else { exp_bc6_1 };
            for c in 0..4 {
                let tol = (exp[c].abs() * 0.01).max(0.01);
                assert!(
                    (got[c] - exp[c]).abs() <= tol,
                    "BC6H_SF16 ({x},{y}) ch={c}: got={:.5} exp={:.5} tol={:.5}",
                    got[c],
                    exp[c],
                    tol
                );
            }
        }
    }

    eprintln!(
        "[entry759] srgb_bc2_bc6h_sf16 PASS on `{}`: 4 sRGB formats (decode+linear math+sRGB RTV) + BC2_UNORM + BC6H_SF16 ({:.2}/{:.2}/{:.2}, {:.2}/{:.2}/{:.2})",
        caps.device_name,
        exp_bc6_0[0], exp_bc6_0[1], exp_bc6_0[2],
        exp_bc6_1[0], exp_bc6_1[1], exp_bc6_1[2],
    );

    let all_ids = [
        ID_UP_RGBA8,
        ID_UP_BC1,
        ID_UP_BC3,
        ID_UP_BC7,
        ID_UP_BC2,
        ID_UP_BC6,
        ID_TEX_RGBA8_SRGB,
        ID_TEX_BC1_SRGB,
        ID_TEX_BC3_SRGB,
        ID_TEX_BC7_SRGB,
        ID_TEX_BC2,
        ID_TEX_BC6H_SF16,
        ID_RT_SRGB_LIN,
        ID_RT_SRGB_ENC,
        ID_RT_EXT_BC,
        ID_RB_SRGB_LIN,
        ID_RB_SRGB_ENC,
        ID_RB_EXT_BC,
    ];
    cleanup_and_check_leaks(&mut exec, &all_ids, "srgb_bc2_bc6h_sf16");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: 3-Frames-In-Flight Multi-Queue Async Pipelining (12 Frames, 3 Slots)
// ============================================================================

const ASYNC_TRANSFORM_CS_HLSL: &str = r#"
cbuffer FrameParams : register(b0) {
    uint4 params; // (add_r, add_g, add_b, frame_tag)
};
StructuredBuffer<uint> gIn   : register(t0);
RWStructuredBuffer<uint> gOut : register(u0);

[numthreads(1, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    uint r = (gIn[0] + params.x) & 0xFF;
    uint g = (gIn[1] + params.y) & 0xFF;
    uint b = (gIn[2] + params.z) & 0xFF;
    uint a = (gIn[3] ^ params.w) & 0xFF;
    gOut[0] = r;
    gOut[1] = g;
    gOut[2] = b;
    gOut[3] = a;
}
"#;

const ASYNC_RENDER_PS_HLSL: &str = r#"
StructuredBuffer<uint> gColor : register(t0);

float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    return float4(
        gColor[0] / 255.0,
        gColor[1] / 255.0,
        gColor[2] / 255.0,
        gColor[3] / 255.0
    );
}
"#;

fn frame_inputs_and_expected(frame: usize) -> ([u32; 4], [u32; 4], [u8; 4]) {
    let f = frame as u32;
    let in_words = [
        (17 + f * 13) & 0xFF,
        (43 + f * 19) & 0xFF,
        (91 + f * 11) & 0xFF,
        (200 + f * 3) & 0xFF,
    ];
    let cb_params = [
        (5 + f * 7) & 0xFF,
        (11 + f * 3) & 0xFF,
        (23 + f * 5) & 0xFF,
        (0x10 + f) & 0xFF,
    ];
    let expected = [
        ((in_words[0] + cb_params[0]) & 0xFF) as u8,
        ((in_words[1] + cb_params[1]) & 0xFF) as u8,
        ((in_words[2] + cb_params[2]) & 0xFF) as u8,
        ((in_words[3] ^ cb_params[3]) & 0xFF) as u8,
    ];
    (in_words, cb_params, expected)
}

#[test]
fn entry759_3frames_in_flight_multi_queue_async_pipelining_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("async_3frame_multiqueue") else {
        return;
    };

    const SLOTS: usize = 3;
    const FRAMES: usize = 12;
    const RT_W: u32 = 8;
    const RT_H: u32 = 8;
    const FENCE_ID: u64 = 759_300;
    const PSO_CS: u64 = 759_301;
    const PSO_GFX: u64 = 759_302;

    let (cs_spv, cs_b) = compile_hlsl(
        "async_cs.hlsl",
        ASYNC_TRANSFORM_CS_HLSL,
        "CSMain",
        "cs_5_0",
        0,
    );
    let (vs_spv, _) = compile_hlsl("async_vs.hlsl", FULLSCREEN_VS_HLSL, "VSMain", "vs_5_0", 0);
    let (ps_spv, ps_b) = compile_hlsl(
        "async_ps.hlsl",
        ASYNC_RENDER_PS_HLSL,
        "PSMain",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_pso = D3d12ExecComputePsoSpec {
        id: PSO_CS,
        cs_spirv: cs_spv,
        bindings: cs_b.clone(),
    };
    let gfx_pso = base_gfx_pso(
        PSO_GFX,
        vs_spv,
        ps_spv,
        ps_b.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let rb_pitch = align_up(RT_W * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rb_bytes = (rb_pitch * RT_H) as usize;

    // Allocate 3 completely disjoint resource slots (staging, CB, gpu_in, uav, rt, rb).
    struct SlotRes {
        staging: u64,
        cb: u64,
        gpu_in: u64,
        uav: u64,
        rt: u64,
        rb: u64,
    }
    let slots: [SlotRes; SLOTS] = std::array::from_fn(|s| {
        let base = 759_310 + (s as u64) * 10;
        SlotRes {
            staging: base,
            cb: base + 1,
            gpu_in: base + 2,
            uav: base + 3,
            rt: base + 4,
            rb: base + 5,
        }
    });

    let mut all_res_specs = Vec::with_capacity(SLOTS * 6);
    let mut all_res_ids = Vec::with_capacity(SLOTS * 6);
    for s in &slots {
        all_res_specs.push(make_buf_spec(s.staging, 256, true, false));
        all_res_specs.push(make_buf_spec(s.cb, 256, true, false));
        all_res_specs.push(make_buf_spec(s.gpu_in, 256, false, false));
        all_res_specs.push(make_buf_spec(s.uav, 256, false, false));
        all_res_specs.push(make_tex2d_spec(
            s.rt,
            RT_W,
            RT_H,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            true,
        ));
        all_res_specs.push(make_buf_spec(s.rb, rb_bytes as u64, false, true));
        all_res_ids.extend_from_slice(&[s.staging, s.cb, s.gpu_in, s.uav, s.rt, s.rb]);
    }

    exec.create_fence(FENCE_ID, 0)
        .expect("create timeline fence");

    let cs_cb_bind = find_binding(&cs_b, 0, 0);
    let cs_srv_bind = find_binding(&cs_b, 2, 0);
    let cs_uav_bind = find_binding(&cs_b, 4, 0);
    let ps_srv_bind = find_binding(&ps_b, 2, 0);

    let mut slot_in_flight: [Option<(usize, u64)>; SLOTS] = [None; SLOTS];
    let mut verified_frames = Vec::with_capacity(FRAMES);
    let mut verified_colors = Vec::with_capacity(FRAMES);

    let verify_slot = |exec: &mut D3d12VkExecutor,
                       slot_res: &SlotRes,
                       frame: usize,
                       done_val: u64,
                       verified_frames: &mut Vec<usize>,
                       verified_colors: &mut Vec<[u8; 4]>| {
        exec.fence_wait_cpu(FENCE_ID, done_val).unwrap_or_else(|e| {
            panic!("fence_wait_cpu frame {frame} val {done_val} failed: {e:?}")
        });
        let raw = exec
            .readback_buffer_slice_nowait(slot_res.rb, 0, rb_bytes)
            .unwrap_or_else(|e| panic!("readback_buffer_slice_nowait frame {frame} failed: {e:?}"));
        assert_eq!(raw.len(), rb_bytes);
        let (_, _, expected) = frame_inputs_and_expected(frame);
        for y in 0..RT_H {
            for x in 0..RT_W {
                let got = read_rgba8(&raw, rb_pitch as usize, x, y);
                assert_eq!(
                    got, expected,
                    "3-frame async pipeline frame {frame} px ({x},{y}): got={got:?} exp={expected:?}"
                );
            }
        }
        verified_frames.push(frame);
        verified_colors.push(expected);
    };

    for frame in 0..FRAMES {
        let slot_idx = frame % SLOTS;
        let slot_res = &slots[slot_idx];

        // Before reusing this ring slot, retire and verify the frame from 3 frames ago
        // while the other 2 slots remain in flight on the GPU!
        if let Some((prev_frame, prev_done_val)) = slot_in_flight[slot_idx].take() {
            verify_slot(
                &mut exec,
                slot_res,
                prev_frame,
                prev_done_val,
                &mut verified_frames,
                &mut verified_colors,
            );
        }

        let (in_words, cb_params, _) = frame_inputs_and_expected(frame);
        let staging_bytes: Vec<u8> = in_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let cb_bytes: Vec<u8> = cb_params.iter().flat_map(|w| w.to_le_bytes()).collect();

        let val_copy = (frame as u64) * 3 + 1;
        let val_comp = (frame as u64) * 3 + 2;
        let val_direct = (frame as u64) * 3 + 3;

        // Stage 1 (Copy Queue): upload staging + CB and copy staging -> gpu_in, signal val_copy.
        let init_res: &[D3d12ExecResourceSpec] = if frame == 0 { &all_res_specs } else { &[] };
        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Copy,
            init_res,
            &[(slot_res.staging, &staging_bytes), (slot_res.cb, &cb_bytes)],
            &[],
            &[],
            &[],
            &[D3d12ExecCommand::CopyBufferRegion {
                dst_id: slot_res.gpu_in,
                dst_offset: 0,
                src_id: slot_res.staging,
                src_offset: 0,
                num_bytes: 16,
            }],
            &[],
            &[(FENCE_ID, val_copy)],
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("frame {frame} Copy submit failed: {e:?}"));

        // Stage 2 (Async Compute Queue): wait val_copy, transform gpu_in + CB -> uav, signal val_comp.
        let cs_pso_slice: &[D3d12ExecComputePsoSpec] = if frame == 0 {
            std::slice::from_ref(&cs_pso)
        } else {
            &[]
        };
        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Compute,
            &[],
            &[],
            &[],
            &[],
            cs_pso_slice,
            &[D3d12ExecCommand::Dispatch {
                pso_id: PSO_CS,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: cs_cb_bind,
                        kind: 0,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::UniformBuffer {
                            resource_id: slot_res.cb,
                            offset: 0,
                            size: 256,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: cs_srv_bind,
                        kind: 2,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: slot_res.gpu_in,
                            offset: 0,
                            size: 16,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: cs_uav_bind,
                        kind: 4,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: slot_res.uav,
                            offset: 0,
                            size: 16,
                        },
                    },
                ],
                x: 1,
                y: 1,
                z: 1,
            }],
            &[(FENCE_ID, val_copy)],
            &[(FENCE_ID, val_comp)],
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("frame {frame} Compute submit failed: {e:?}"));

        // Stage 3 (Direct Queue): wait val_comp, render uav -> rt -> rb, signal val_direct.
        let gfx_pso_slice: &[D3d12ExecGraphicsPsoSpec] = if frame == 0 {
            std::slice::from_ref(&gfx_pso)
        } else {
            &[]
        };
        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[],
            gfx_pso_slice,
            &[],
            &[
                D3d12ExecCommand::ClearRtv {
                    resource_id: slot_res.rt,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [0.0, 0.0, 0.0, 0.0],
                    rects: Vec::new(),
                },
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget::mip(slot_res.rt, 0)],
                    dsv: None,
                },
                D3d12ExecCommand::SetViewports(vec![[
                    0.0,
                    0.0,
                    RT_W as f32,
                    RT_H as f32,
                    0.0,
                    1.0,
                ]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
                D3d12ExecCommand::DrawInstanced {
                    pso_id: PSO_GFX,
                    bindings: vec![D3d12ExecBoundSlot {
                        spirv_binding: ps_srv_bind,
                        kind: 2,
                        stages: SHADER_STAGE_PIXEL_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: slot_res.uav,
                            offset: 0,
                            size: 16,
                        },
                    }],
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: slot_res.rb,
                    dst_offset: 0,
                    row_pitch: rb_pitch,
                    width: RT_W,
                    height: RT_H,
                    src_tex_id: slot_res.rt,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ],
            &[(FENCE_ID, val_comp)],
            &[(FENCE_ID, val_direct)],
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("frame {frame} Direct submit failed: {e:?}"));

        slot_in_flight[slot_idx] = Some((frame, val_direct));
    }

    // Drain and verify the final 3 in-flight frames in submission order.
    let mut remaining: Vec<(usize, usize, u64)> = slot_in_flight
        .iter()
        .enumerate()
        .filter_map(|(s, opt)| opt.map(|(f, v)| (f, s, v)))
        .collect();
    remaining.sort_by_key(|&(f, _, _)| f);
    for (frame, slot_idx, done_val) in remaining {
        verify_slot(
            &mut exec,
            &slots[slot_idx],
            frame,
            done_val,
            &mut verified_frames,
            &mut verified_colors,
        );
    }

    assert_eq!(verified_frames, (0..FRAMES).collect::<Vec<_>>());
    // Confirm every frame produced a unique RGBA color.
    let mut unique = verified_colors.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(
        unique.len(),
        FRAMES,
        "all {FRAMES} frames must have distinct output colors"
    );
    assert_eq!(
        exec.fence_completed_value(FENCE_ID).unwrap(),
        (FRAMES as u64) * 3
    );

    eprintln!(
        "[entry759] async_3frame_multiqueue PASS on `{}`: {FRAMES} frames across {SLOTS} ring slots (Copy->Compute->Direct, timeline={})",
        caps.device_name,
        FRAMES * 3
    );

    exec.destroy_fence(FENCE_ID);
    cleanup_and_check_leaks(&mut exec, &all_res_ids, "async_3frame_multiqueue");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
