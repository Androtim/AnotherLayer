//! Entry #755: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. Hardware DXR `DispatchRays` (`VK_KHR_ray_tracing_pipeline`) + Multi-Hit-Group SBT +
//!    `AnyHitKHR` Cutout (`OpIgnoreIntersectionKHR`): builds two BLASes (a non-opaque front quad
//!    and an opaque back quad), a 2-instance TLAS selecting hit group 0 (`CutoutHitGroup`:
//!    `AnyHit` + `ClosestHitFront`) vs hit group 1 (`BackHitGroup`: `ClosestHitBack`), packs the
//!    SBT using the live device alignment properties, dispatches a 10x10 `TraceRays` grid (plus a
//!    0x0x0 no-op guard), and verifies all 100 pixels across front hit, AnyHit cutout -> back hit,
//!    AnyHit cutout -> miss sky, and outer miss sky on both RTX 4060 Ti and Lavapipe.
//! 2. Volumetric `RWTexture3D<float4>` Compute Injection + 3D Sub-Box `CopyTextureToTextureRegion`
//!    (`src_offset=[2,2,2]`, `dst_offset=[4,4,4]`, `extent=[8,8,8]`) + `Texture3D` Trilinear
//!    Ray-Marching PS: populates two `16x16x16` `R16G16B16A16_FLOAT` volumes in compute, patches
//!    the interior `8x8x8` box across Z-slices via `CopyTextureToTextureRegion`, samples 4 Z-slices
//!    (`z=2, 6, 10, 14`), a 16-step front-to-back trilinear ray-march, and a Z-boundary midpoint
//!    (`z=3.5`) in PS, and verifies every pixel on both adapters.
//! 3. Dynamic Transient Resource & Slab Sub-Allocator Churn Stress: across 8 frames, creates,
//!    uploads, computes, renders, reads back, and destroys 176 transient buffers and textures of
//!    varied sizes (256 B to 512 KiB buffers, 16x16 to 128x64 textures, plus `PlacedResource` heap
//!    reuse every frame), verifies every frame's output bit-exact, verifies slab recycling actually
//!    occurred with bounded active slabs, and verifies zero leaks on teardown (`active_slabs=0`,
//!    `resident_bytes=0`, `pending_res=0`, `pending_slabs=0`, `tracked=0`, `recycled=(0, 0)`) on
//!    both RTX 4060 Ti and Lavapipe.

use al_rhi::d3d12_vk_exec::{
    pack_sbt_buffer, D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec,
    D3d12ExecGraphicsPsoSpec, D3d12ExecHeapSpec, D3d12ExecInputElement, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecRtAsInputs,
    D3d12ExecRtHitGroupSpec, D3d12ExecRtPsoSpec, D3d12ExecRtShaderSpec, D3d12ExecRtShaderStage,
    D3d12ExecRtTriangleGeomSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc,
    D3d12VkExecutor, SbtAlignment, SbtRecord, PS_SPIRV_BINDING_OFFSET,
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
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D_SRV_DIMENSION_TEXTURE3D: u32 = 8;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE3D: u32 = 8;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_RT_ALL_BITS: u32 = 0x0000_3F00;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

struct AdapterCaps {
    device_name: String,
    ray_tracing_pipeline_supported: bool,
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry755")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry755_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry755 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        ray_tracing_pipeline_supported: info.capabilities.ray_tracing_pipeline,
        rt_shader_group_handle_size: info.rt_shader_group_handle_size,
        rt_shader_group_handle_alignment: info.rt_shader_group_handle_alignment,
        rt_shader_group_base_alignment: info.rt_shader_group_base_alignment,
    };
    eprintln!(
        "[entry755] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} rt_pipeline={}",
        caps.device_name, info.vendor_id, info.device_id, caps.ray_tracing_pipeline_supported,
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

fn make_tex3d_spec(
    id: u64,
    width: u32,
    height: u32,
    depth: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 4, // D3D12_RESOURCE_DIMENSION_TEXTURE3D
            width,
            height,
            depth_or_array_size: depth,
            mip_levels: 1,
            sample_count: 1,
            dxgi_format,
            is_depth: false,
            is_rtv: false,
        },
        placed_heap: None,
    }
}

fn base_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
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
        vs_inputs,
        input_elements,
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
        "[entry755 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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
// Test 1: Hardware DXR DispatchRays (VK_KHR_ray_tracing_pipeline) +
//         Multi-Hit-Group SBT + AnyHit Cutout (OpIgnoreIntersectionKHR)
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
const OP_I_MUL: u16 = 132;
const OP_LOGICAL_AND: u16 = 167;
const OP_I_EQUAL: u16 = 170;
const OP_U_GREATER_THAN_EQUAL: u16 = 175;
const OP_U_LESS_THAN: u16 = 177;
const OP_BITWISE_AND: u16 = 199;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_IGNORE_INTERSECTION_KHR: u16 = 4448;
const OP_TYPE_ACCEL_STRUCT_KHR: u16 = 5341;

const CAP_SHADER: u32 = 1;
const CAP_RAY_TRACING_KHR: u32 = 4479;
const ADDR_LOGICAL: u32 = 0;
const MEM_GLSL450: u32 = 1;
const EXEC_RAY_GEN_KHR: u32 = 5313;
const EXEC_ANY_HIT_KHR: u32 = 5315;
const EXEC_CLOSEST_HIT_KHR: u32 = 5316;
const EXEC_MISS_KHR: u32 = 5317;
const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_STORAGE_BUFFER: u32 = 12;
const SC_RAY_PAYLOAD_KHR: u32 = 5338;
const SC_INCOMING_RAY_PAYLOAD_KHR: u32 = 5342;
const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;
const BUILTIN_LAUNCH_ID_KHR: u32 = 5319;
const BUILTIN_LAUNCH_SIZE_KHR: u32 = 5320;

const FRONT_HIT_COLOR: u32 = 0xFF20_E040;
const BACK_HIT_COLOR: u32 = 0xFF33_88FF;
const MISS_SKY_COLOR: u32 = 0xFFCC_4411;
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
/// along `(0, 0, 1)` with `ray_flags = 0` (non-opaque so AnyHit runs) and writes the
/// resulting `u32` payload color to `out_buf[y * width + x]`.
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
            c_u32_0,    // ray_flags = 0 (allow AnyHit)
            c_u32_mask, // cull_mask = 0xFF
            c_u32_0,    // sbt_offset = 0
            c_u32_0,    // sbt_stride = 0
            c_u32_0,    // miss_index = 0
            origin,
            c_f32_0001, // tmin
            c_ray_dir,
            c_f32_100, // tmax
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
    b.finish()
}

/// SPIR-V 1.4 `AnyHitKHR`: punches a checkerboard cutout inside `x in [2, 6), y in [2, 6)`
/// whenever `(x + y) & 1 == 0` by invoking `OpIgnoreIntersectionKHR`.
fn build_anyhit_cutout_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_CAPABILITY, &[CAP_RAY_TRACING_KHR]);
    b.emit_extension("SPV_KHR_ray_tracing");
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);

    let main_fn = b.alloc_id();
    let var_launch_id = b.alloc_id();

    b.emit_entry_point(EXEC_ANY_HIT_KHR, main_fn, "main", &[var_launch_id]);

    let ty_void = b.alloc_id();
    let ty_fn = b.alloc_id();
    let ty_bool = b.alloc_id();
    let ty_u32 = b.alloc_id();
    let ty_uvec3 = b.alloc_id();
    let ptr_in_uvec3 = b.alloc_id();

    b.emit(
        OP_DECORATE,
        &[var_launch_id, DEC_BUILTIN, BUILTIN_LAUNCH_ID_KHR],
    );

    b.emit(OP_TYPE_VOID, &[ty_void]);
    b.emit(OP_TYPE_FUNCTION, &[ty_fn, ty_void]);
    b.emit(OP_TYPE_BOOL, &[ty_bool]);
    b.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
    b.emit(OP_TYPE_VECTOR, &[ty_uvec3, ty_u32, 3]);
    b.emit(OP_TYPE_POINTER, &[ptr_in_uvec3, SC_INPUT, ty_uvec3]);

    let c_0 = b.alloc_id();
    let c_1 = b.alloc_id();
    let c_2 = b.alloc_id();
    let c_6 = b.alloc_id();
    b.emit(OP_CONSTANT, &[ty_u32, c_0, 0]);
    b.emit(OP_CONSTANT, &[ty_u32, c_1, 1]);
    b.emit(OP_CONSTANT, &[ty_u32, c_2, 2]);
    b.emit(OP_CONSTANT, &[ty_u32, c_6, 6]);

    b.emit(OP_VARIABLE, &[ptr_in_uvec3, var_launch_id, SC_INPUT]);

    let entry_lbl = b.alloc_id();
    let ignore_lbl = b.alloc_id();
    let accept_lbl = b.alloc_id();
    let merge_lbl = b.alloc_id();

    let lid = b.alloc_id();
    let x = b.alloc_id();
    let y = b.alloc_id();
    let ge_x2 = b.alloc_id();
    let lt_x6 = b.alloc_id();
    let ge_y2 = b.alloc_id();
    let lt_y6 = b.alloc_id();
    let in_x = b.alloc_id();
    let in_y = b.alloc_id();
    let in_win = b.alloc_id();
    let sum_xy = b.alloc_id();
    let parity = b.alloc_id();
    let is_even = b.alloc_id();
    let should_ignore = b.alloc_id();

    b.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
    b.emit(OP_LABEL, &[entry_lbl]);
    b.emit(OP_LOAD, &[ty_uvec3, lid, var_launch_id]);
    b.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, x, lid, 0]);
    b.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, y, lid, 1]);
    b.emit(OP_U_GREATER_THAN_EQUAL, &[ty_bool, ge_x2, x, c_2]);
    b.emit(OP_U_LESS_THAN, &[ty_bool, lt_x6, x, c_6]);
    b.emit(OP_U_GREATER_THAN_EQUAL, &[ty_bool, ge_y2, y, c_2]);
    b.emit(OP_U_LESS_THAN, &[ty_bool, lt_y6, y, c_6]);
    b.emit(OP_LOGICAL_AND, &[ty_bool, in_x, ge_x2, lt_x6]);
    b.emit(OP_LOGICAL_AND, &[ty_bool, in_y, ge_y2, lt_y6]);
    b.emit(OP_LOGICAL_AND, &[ty_bool, in_win, in_x, in_y]);
    b.emit(OP_I_ADD, &[ty_u32, sum_xy, x, y]);
    b.emit(OP_BITWISE_AND, &[ty_u32, parity, sum_xy, c_1]);
    b.emit(OP_I_EQUAL, &[ty_bool, is_even, parity, c_0]);
    b.emit(OP_LOGICAL_AND, &[ty_bool, should_ignore, in_win, is_even]);
    b.emit(OP_SELECTION_MERGE, &[merge_lbl, 0]);
    b.emit(
        OP_BRANCH_CONDITIONAL,
        &[should_ignore, ignore_lbl, accept_lbl],
    );
    b.emit(OP_LABEL, &[ignore_lbl]);
    b.emit(OP_IGNORE_INTERSECTION_KHR, &[]);
    b.emit(OP_LABEL, &[accept_lbl]);
    b.emit(OP_BRANCH, &[merge_lbl]);
    b.emit(OP_LABEL, &[merge_lbl]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    b.finish()
}

/// SPIR-V 1.4 `ClosestHitKHR` or `MissKHR` that writes a constant `u32` color into the
/// incoming ray payload.
fn build_payload_writer_spirv(exec_model: u32, color: u32) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_CAPABILITY, &[CAP_RAY_TRACING_KHR]);
    b.emit_extension("SPV_KHR_ray_tracing");
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);

    let main_fn = b.alloc_id();
    let var_payload = b.alloc_id();
    b.emit_entry_point(exec_model, main_fn, "main", &[var_payload]);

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
    b.finish()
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
fn entry755_dxr_dispatch_rays_anyhit_cutout_sbt_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("dxr_dispatch_rays_anyhit_sbt") else {
        return;
    };
    if !caps.ray_tracing_pipeline_supported {
        eprintln!(
            "[entry755 skip] dxr_dispatch_rays_anyhit_sbt: `{}` lacks VK_KHR_ray_tracing_pipeline",
            caps.device_name
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const W: u32 = 10;
    const H: u32 = 10;
    const PSO_RT: u64 = 755_100;

    let rg_bindings = vec![
        D3d12ExecShaderBindingSpec {
            kind: 11, // AccelerationStructure
            register: 0,
            space: 0,
            spirv_binding: 0,
        },
        D3d12ExecShaderBindingSpec {
            kind: 4, // StructuredUav (StorageBuffer)
            register: 0,
            space: 0,
            spirv_binding: 1,
        },
    ];

    let pso_spec = D3d12ExecRtPsoSpec {
        id: PSO_RT,
        shaders: vec![
            D3d12ExecRtShaderSpec {
                export_name: "RayGen".to_owned(),
                stage: D3d12ExecRtShaderStage::RayGeneration,
                spirv: build_raygen_spirv(),
                bindings: rg_bindings.clone(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "MissSky".to_owned(),
                stage: D3d12ExecRtShaderStage::Miss,
                spirv: build_payload_writer_spirv(EXEC_MISS_KHR, MISS_SKY_COLOR),
                bindings: Vec::new(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "AnyHitCutout".to_owned(),
                stage: D3d12ExecRtShaderStage::AnyHit,
                spirv: build_anyhit_cutout_spirv(),
                bindings: Vec::new(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "ClosestHitFront".to_owned(),
                stage: D3d12ExecRtShaderStage::ClosestHit,
                spirv: build_payload_writer_spirv(EXEC_CLOSEST_HIT_KHR, FRONT_HIT_COLOR),
                bindings: Vec::new(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "ClosestHitBack".to_owned(),
                stage: D3d12ExecRtShaderStage::ClosestHit,
                spirv: build_payload_writer_spirv(EXEC_CLOSEST_HIT_KHR, BACK_HIT_COLOR),
                bindings: Vec::new(),
            },
        ],
        hit_groups: vec![
            D3d12ExecRtHitGroupSpec {
                name: "CutoutHitGroup".to_owned(),
                group_type: 0,
                closest_hit_export: Some("ClosestHitFront".to_owned()),
                any_hit_export: Some("AnyHitCutout".to_owned()),
                intersection_export: None,
            },
            D3d12ExecRtHitGroupSpec {
                name: "BackHitGroup".to_owned(),
                group_type: 0,
                closest_hit_export: Some("ClosestHitBack".to_owned()),
                any_hit_export: None,
                intersection_export: None,
            },
        ],
        max_recursion_depth: 1,
    };

    let handles = exec
        .ensure_rt_pso(&pso_spec)
        .expect("ensure_rt_pso (RayGen + AnyHit + 2 ClosestHit + Miss)");
    let align = SbtAlignment::from_adapter_props(
        caps.rt_shader_group_handle_size,
        caps.rt_shader_group_handle_alignment,
        caps.rt_shader_group_base_alignment,
    );
    let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
        align,
        SbtRecord::handle_only(&handles["RayGen"]),
        &[SbtRecord::handle_only(&handles["MissSky"])],
        &[
            SbtRecord::handle_only(&handles["CutoutHitGroup"]),
            SbtRecord::handle_only(&handles["BackHitGroup"]),
        ],
        &[],
    )
    .expect("pack multi-hit-group SBT");

    // Front quad: [0..8, 0..8] at z = 1.0 (non-opaque -> runs AnyHitCutout).
    let front_verts: [f32; 18] = [
        0.0, 0.0, 1.0, 8.0, 0.0, 1.0, 8.0, 8.0, 1.0, 0.0, 0.0, 1.0, 8.0, 8.0, 1.0, 0.0, 8.0, 1.0,
    ];
    let front_vb: Vec<u8> = front_verts.iter().flat_map(|v| v.to_le_bytes()).collect();

    // Back quad: [2..4, 2..6] at z = 2.0 (opaque -> catches cutout rays on left half).
    let back_verts: [f32; 18] = [
        2.0, 2.0, 2.0, 4.0, 2.0, 2.0, 4.0, 6.0, 2.0, 2.0, 2.0, 2.0, 4.0, 6.0, 2.0, 2.0, 6.0, 2.0,
    ];
    let back_vb: Vec<u8> = back_verts.iter().flat_map(|v| v.to_le_bytes()).collect();

    const ID_VB_FRONT: u64 = 755_101;
    const ID_VB_BACK: u64 = 755_102;
    const ID_BLAS_FRONT: u64 = 755_103;
    const ID_BLAS_BACK: u64 = 755_104;
    const ID_TLAS: u64 = 755_105;
    const ID_SCRATCH: u64 = 755_106;
    const ID_INSTANCES: u64 = 755_107;
    const ID_SBT: u64 = 755_108;
    const ID_OUT: u64 = 755_109;

    let front_tri = [D3d12ExecRtTriangleGeomSpec {
        vertex_res_id: ID_VB_FRONT,
        vertex_offset: 0,
        vertex_count: 6,
        vertex_stride: 12,
        vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
        index_res_id: None,
        index_offset: 0,
        index_count: 0,
        index_format: 0,
        opaque: false,
    }];
    let back_tri = [D3d12ExecRtTriangleGeomSpec {
        vertex_res_id: ID_VB_BACK,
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

    let blas_front_info = exec
        .query_rt_as_prebuild_info(false, &front_tri, 0)
        .expect("BLAS front prebuild info");
    let blas_back_info = exec
        .query_rt_as_prebuild_info(false, &back_tri, 0)
        .expect("BLAS back prebuild info");
    let tlas_info = exec
        .query_rt_as_prebuild_info(true, &[], 2)
        .expect("TLAS prebuild info");

    let scratch_size = blas_front_info
        .scratch_data_size_bytes
        .max(blas_back_info.scratch_data_size_bytes)
        .max(tlas_info.scratch_data_size_bytes)
        .max(65536);

    let mut inst_bytes = Vec::with_capacity(128);
    inst_bytes.extend_from_slice(&build_tlas_instance_desc(0, 0xFF, 0, 0));
    inst_bytes.extend_from_slice(&build_tlas_instance_desc(1, 0xFF, 1, 0));

    let out_count = (W * H) as usize;
    let out_bytes_len = (out_count * 4) as u64;
    let init_out: Vec<u8> = vec![SENTINEL_INIT; out_count]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();

    let resources = vec![
        make_buf_spec(ID_VB_FRONT, 256, true, false),
        make_buf_spec(ID_VB_BACK, 256, true, false),
        make_buf_spec(
            ID_BLAS_FRONT,
            blas_front_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        make_buf_spec(
            ID_BLAS_BACK,
            blas_back_info.result_data_max_size_bytes.max(4096),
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
        make_buf_spec(ID_OUT, out_bytes_len.max(512), true, true),
    ];

    let bindings = vec![
        D3d12ExecBoundSlot {
            spirv_binding: rg_bindings[0].spirv_binding,
            kind: 11,
            stages: SHADER_STAGE_RT_ALL_BITS,
            payload: D3d12ExecResolvedBinding::AccelerationStructure {
                resource_id: ID_TLAS,
                offset: 0,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: rg_bindings[1].spirv_binding,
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
            dst_res_id: ID_BLAS_FRONT,
            dst_offset: 0,
            scratch_res_id: ID_SCRATCH,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(front_tri.to_vec()),
        },
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: ID_BLAS_BACK,
            dst_offset: 0,
            scratch_res_id: ID_SCRATCH,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(back_tri.to_vec()),
        },
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: ID_TLAS,
            dst_offset: 0,
            scratch_res_id: ID_SCRATCH,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                instance_buf_id: ID_INSTANCES,
                instance_buf_offset: 0,
                instance_count: 2,
                instance_blas_targets: vec![(ID_BLAS_FRONT, 0), (ID_BLAS_BACK, 0)],
            },
        },
        D3d12ExecCommand::TraceRays {
            pso_id: PSO_RT,
            bindings: bindings.clone(),
            raygen: sbt_layout.raygen.to_dispatch_region(ID_SBT),
            miss: sbt_layout.miss.to_dispatch_region(ID_SBT),
            hit_group: sbt_layout.hit_group.to_dispatch_region(ID_SBT),
            callable: sbt_layout.callable.to_dispatch_region(ID_SBT),
            width: W,
            height: H,
            depth: 1,
        },
        // Zero-dimension dispatch must be a safe no-op.
        D3d12ExecCommand::TraceRays {
            pso_id: PSO_RT,
            bindings,
            raygen: sbt_layout.raygen.to_dispatch_region(ID_SBT),
            miss: sbt_layout.miss.to_dispatch_region(ID_SBT),
            hit_group: sbt_layout.hit_group.to_dispatch_region(ID_SBT),
            callable: sbt_layout.callable.to_dispatch_region(ID_SBT),
            width: 0,
            height: 0,
            depth: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[
                (ID_VB_FRONT, &front_vb),
                (ID_VB_BACK, &back_vb),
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
        .expect("DXR DispatchRays execute_batch");

    let out_raw = find_rb(&res.readback_buffers, ID_OUT);
    let mut front_hits = 0u32;
    let mut back_hits = 0u32;
    let mut cutout_misses = 0u32;
    let mut outer_misses = 0u32;

    for y in 0..H {
        for x in 0..W {
            let idx = (y * W + x) as usize;
            let got = u32::from_le_bytes(out_raw[idx * 4..idx * 4 + 4].try_into().unwrap());
            let in_front = x < 8 && y < 8;
            let in_cutout_win = (2..6).contains(&x) && (2..6).contains(&y);
            let ignored = in_cutout_win && ((x + y) & 1) == 0;
            let in_back = (2..4).contains(&x) && (2..6).contains(&y);

            let exp = if !in_front {
                outer_misses += 1;
                MISS_SKY_COLOR
            } else if !ignored {
                front_hits += 1;
                FRONT_HIT_COLOR
            } else if in_back {
                back_hits += 1;
                BACK_HIT_COLOR
            } else {
                cutout_misses += 1;
                MISS_SKY_COLOR
            };

            assert_eq!(
                got, exp,
                "DXR DispatchRays pixel ({x},{y}): got=0x{got:08X} exp=0x{exp:08X}"
            );
        }
    }

    assert_eq!(front_hits, 56);
    assert_eq!(back_hits, 4);
    assert_eq!(cutout_misses, 4);
    assert_eq!(outer_misses, 36);

    eprintln!(
        "[entry755] dxr_dispatch_rays_anyhit_sbt PASS on `{}`: front_hits={front_hits} back_hits={back_hits} cutout_misses={cutout_misses} outer_misses={outer_misses} (100/100 exact)",
        caps.device_name,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            ID_VB_FRONT,
            ID_VB_BACK,
            ID_BLAS_FRONT,
            ID_BLAS_BACK,
            ID_TLAS,
            ID_SCRATCH,
            ID_INSTANCES,
            ID_SBT,
            ID_OUT,
        ],
        "dxr_dispatch_rays_anyhit_sbt",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Volumetric RWTexture3D<float4> Compute Injection + 3D Sub-Box
//         CopyTextureRegion + Texture3D Trilinear Ray-Marching PS
// ============================================================================

#[test]
fn entry755_rwtex3d_volumetric_subbox_copy_raymarch_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("rwtex3d_subbox_copy_raymarch") else {
        return;
    };

    const VOL_DIM: u32 = 16;
    const OUT_W: u32 = 64;
    const OUT_H: u32 = 32;

    let cs_base_hlsl = r#"
RWTexture3D<float4> VolMain : register(u0);

[numthreads(4, 4, 4)]
void cs_main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < 16 && tid.y < 16 && tid.z < 16) {
        float3 uvw = (float3(tid) + 0.5) / 16.0;
        VolMain[tid] = float4(uvw.x, uvw.y, uvw.z, 0.25);
    }
}
"#;

    let cs_patch_hlsl = r#"
RWTexture3D<float4> VolPatch : register(u0);

[numthreads(4, 4, 4)]
void cs_main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < 16 && tid.y < 16 && tid.z < 16) {
        float3 uvw = (float3(tid) + 0.5) / 16.0;
        VolPatch[tid] = float4(1.0 - uvw.x, 0.75, uvw.z, 1.0);
    }
}
"#;

    let vs_hlsl = r#"
struct VsOut {
    float4 pos : SV_Position;
};

VsOut vs_main(uint vid : SV_VertexID) {
    VsOut o;
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    o.pos = float4(p, 0.0, 1.0);
    return o;
}
"#;

    let ps_hlsl = r#"
Texture3D<float4> VolTex : register(t0);
SamplerState LinearSamp : register(s0);

float4 ps_main(float4 pos : SV_Position) : SV_Target0 {
    uint px = (uint)pos.x;
    uint py = (uint)pos.y;
    uint tile_x = px / 16u;
    uint lx = px % 16u;
    uint ly = py % 16u;
    float u = (float(lx) + 0.5) / 16.0;
    float v = (float(ly) + 0.5) / 16.0;

    if (py < 16u) {
        // Top row: 4 exact Z-slices (z = 2, 6, 10, 14)
        float z_slice = 2.0 + float(tile_x) * 4.0;
        float w = (z_slice + 0.5) / 16.0;
        return VolTex.SampleLevel(LinearSamp, float3(u, v, w), 0.0);
    } else if (tile_x == 0u) {
        // Bottom-left tile: 16-step front-to-back trilinear ray-march along Z
        float4 acc = float4(0.0, 0.0, 0.0, 0.0);
        for (uint s = 0u; s < 16u; s++) {
            float w = (float(s) + 0.5) / 16.0;
            acc += VolTex.SampleLevel(LinearSamp, float3(u, v, w), 0.0);
        }
        return acc / 16.0;
    } else if (tile_x == 1u) {
        // Bottom tile 1: Z-seam midpoint z = 3.5 (between unpatched z=3 and patched z=4)
        float w = 4.0 / 16.0;
        return VolTex.SampleLevel(LinearSamp, float3(u, v, w), 0.0);
    } else {
        // Bottom tiles 2 & 3: Z-seam exit midpoint z = 11.5 (between patched z=11 and unpatched z=12)
        float w = 12.0 / 16.0;
        return VolTex.SampleLevel(LinearSamp, float3(u, v, w), 0.0);
    }
}
"#;

    let (cs_base_spv, cs_base_binds) = compile_hlsl(
        "entry755_vol_base.hlsl",
        cs_base_hlsl,
        "cs_main",
        "cs_5_0",
        0,
    );
    let (cs_patch_spv, cs_patch_binds) = compile_hlsl(
        "entry755_vol_patch.hlsl",
        cs_patch_hlsl,
        "cs_main",
        "cs_5_0",
        0,
    );
    let (vs_spv, _) = compile_hlsl("entry755_vol_vs.hlsl", vs_hlsl, "vs_main", "vs_5_0", 0);
    let (ps_spv, ps_binds) = compile_hlsl(
        "entry755_vol_ps.hlsl",
        ps_hlsl,
        "ps_main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    const ID_VOL_MAIN: u64 = 755_201;
    const ID_VOL_PATCH: u64 = 755_202;
    const ID_OUT_RT: u64 = 755_203;
    const ID_RB: u64 = 755_204;

    const PSO_CS_BASE: u64 = 755_210;
    const PSO_CS_PATCH: u64 = 755_211;
    const PSO_GFX_RAYMARCH: u64 = 755_212;

    let out_pitch = align_up(OUT_W * 16, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rb_bytes = u64::from(out_pitch) * u64::from(OUT_H);

    let resources = vec![
        make_tex3d_spec(
            ID_VOL_MAIN,
            VOL_DIM,
            VOL_DIM,
            VOL_DIM,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
        ),
        make_tex3d_spec(
            ID_VOL_PATCH,
            VOL_DIM,
            VOL_DIM,
            VOL_DIM,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
        ),
        make_tex2d_spec(
            ID_OUT_RT,
            OUT_W,
            OUT_H,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            true,
        ),
        make_buf_spec(ID_RB, rb_bytes, false, true),
    ];

    let cs_base_pso = D3d12ExecComputePsoSpec {
        id: PSO_CS_BASE,
        cs_spirv: cs_base_spv,
        bindings: cs_base_binds.clone(),
    };
    let cs_patch_pso = D3d12ExecComputePsoSpec {
        id: PSO_CS_PATCH,
        cs_spirv: cs_patch_spv,
        bindings: cs_patch_binds.clone(),
    };
    let gfx_pso = base_gfx_pso(
        PSO_GFX_RAYMARCH,
        vs_spv,
        ps_spv,
        ps_binds.clone(),
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R32G32B32A32_FLOAT,
    );

    let uav_base_bind = vec![D3d12ExecBoundSlot {
        spirv_binding: find_binding(&cs_base_binds, 10, 0),
        kind: 10, // StorageImage
        stages: SHADER_STAGE_COMPUTE_BIT,
        payload: D3d12ExecResolvedBinding::StorageImage {
            resource_id: ID_VOL_MAIN,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: VOL_DIM,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE3D,
        },
    }];
    let uav_patch_bind = vec![D3d12ExecBoundSlot {
        spirv_binding: find_binding(&cs_patch_binds, 10, 0),
        kind: 10, // StorageImage
        stages: SHADER_STAGE_COMPUTE_BIT,
        payload: D3d12ExecResolvedBinding::StorageImage {
            resource_id: ID_VOL_PATCH,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: VOL_DIM,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE3D,
        },
    }];

    let ps_bound = vec![
        D3d12ExecBoundSlot {
            spirv_binding: find_binding(&ps_binds, 1, 0),
            kind: 1, // TextureSrv
            stages: SHADER_STAGE_PIXEL_BIT,
            payload: D3d12ExecResolvedBinding::TextureSrv {
                resource_id: ID_VOL_MAIN,
                dxgi_format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                view_dimension: D3D_SRV_DIMENSION_TEXTURE3D,
                most_detailed_mip: 0,
                mip_levels: 1,
                first_array_slice: 0,
                array_size: VOL_DIM,
                shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: find_binding(&ps_binds, 3, 0),
            kind: 3, // Sampler
            stages: SHADER_STAGE_PIXEL_BIT,
            payload: D3d12ExecResolvedBinding::Sampler {
                filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                mip_lod_bias: 0.0,
                max_anisotropy: 1,
                comparison_func: D3D12_COMPARISON_FUNC_NEVER,
                border_color: 0,
                custom_border_rgba: None,
                min_lod: 0.0,
                max_lod: 16.0,
            },
        },
    ];

    let cmds = vec![
        // 1. Compute injection into both 16x16x16 3D volumes
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_BASE,
            bindings: uav_base_bind,
            x: 4,
            y: 4,
            z: 4,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_PATCH,
            bindings: uav_patch_bind,
            x: 4,
            y: 4,
            z: 4,
        },
        // 2. 3D sub-box CopyTextureToTextureRegion: src [2..10]^3 -> dst [4..12]^3
        barrier_cmd(
            ID_VOL_PATCH,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            ID_VOL_MAIN,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: ID_VOL_MAIN,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [4, 4, 4],
            src_id: ID_VOL_PATCH,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [2, 2, 2],
            extent: [8, 8, 8],
        },
        // 3. Transition patched volume to Texture3D SRV and ray-march in PS
        barrier_cmd(
            ID_VOL_MAIN,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_OUT_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_OUT_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, OUT_W as f32, OUT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, OUT_W as i32, OUT_H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX_RAYMARCH,
            bindings: ps_bound,
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            ID_OUT_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB,
            dst_offset: 0,
            row_pitch: out_pitch,
            width: OUT_W,
            height: OUT_H,
            src_tex_id: ID_OUT_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[],
            &[(ID_RB, rb_bytes as usize)],
            &[gfx_pso],
            &[cs_base_pso, cs_patch_pso],
            &cmds,
            None,
        )
        .expect("RWTexture3D + 3D sub-box copy + raymarch execute_batch");

    let out_bytes = find_rb(&res.readback_buffers, ID_RB);

    let expected_voxel = |x: u32, y: u32, z: u32| -> [f32; 4] {
        if (4..12).contains(&x) && (4..12).contains(&y) && (4..12).contains(&z) {
            let sx = x - 2;
            let sz = z - 2;
            [
                1.0 - (sx as f32 + 0.5) / 16.0,
                0.75,
                (sz as f32 + 0.5) / 16.0,
                1.0,
            ]
        } else {
            [
                (x as f32 + 0.5) / 16.0,
                (y as f32 + 0.5) / 16.0,
                (z as f32 + 0.5) / 16.0,
                0.25,
            ]
        }
    };

    let eps = 2e-3_f32;
    let mut slice_ok = 0u32;
    let mut march_ok = 0u32;
    let mut seam_ok = 0u32;

    for py in 0..OUT_H {
        for px in 0..OUT_W {
            let tile_x = px / 16;
            let lx = px % 16;
            let ly = py % 16;
            let got = read_rgba32f(out_bytes, out_pitch as usize, px, py);

            let exp = if py < 16 {
                let z = 2 + tile_x * 4;
                slice_ok += 1;
                expected_voxel(lx, ly, z)
            } else if tile_x == 0 {
                let mut acc = [0.0f32; 4];
                for s in 0..16 {
                    let v = expected_voxel(lx, ly, s);
                    for c in 0..4 {
                        acc[c] += v[c];
                    }
                }
                for val in &mut acc {
                    *val /= 16.0;
                }
                march_ok += 1;
                acc
            } else if tile_x == 1 {
                let a = expected_voxel(lx, ly, 3);
                let b = expected_voxel(lx, ly, 4);
                seam_ok += 1;
                [
                    0.5 * (a[0] + b[0]),
                    0.5 * (a[1] + b[1]),
                    0.5 * (a[2] + b[2]),
                    0.5 * (a[3] + b[3]),
                ]
            } else {
                let a = expected_voxel(lx, ly, 11);
                let b = expected_voxel(lx, ly, 12);
                seam_ok += 1;
                [
                    0.5 * (a[0] + b[0]),
                    0.5 * (a[1] + b[1]),
                    0.5 * (a[2] + b[2]),
                    0.5 * (a[3] + b[3]),
                ]
            };

            for c in 0..4 {
                assert!(
                    (got[c] - exp[c]).abs() <= eps,
                    "vol3d pixel ({px},{py}) tile={tile_x} ch={c}: got={got:?} exp={exp:?}"
                );
            }
        }
    }

    assert_eq!(slice_ok, 1024);
    assert_eq!(march_ok, 256);
    assert_eq!(seam_ok, 768);

    eprintln!(
        "[entry755] rwtex3d_subbox_copy_raymarch PASS on `{}`: slices={slice_ok}/1024 raymarch={march_ok}/256 z_seams={seam_ok}/768",
        caps.device_name,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[ID_VOL_MAIN, ID_VOL_PATCH, ID_OUT_RT, ID_RB],
        "rwtex3d_subbox_copy_raymarch",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Dynamic Transient Resource & Slab Sub-Allocator Churn Stress
//         (8 frames, 176 transient resources + PlacedResource heap reuse)
// ============================================================================

#[test]
fn entry755_transient_slab_allocator_churn_stress_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("transient_slab_churn_stress") else {
        return;
    };

    const FRAMES: u32 = 8;
    const RT_W: u32 = 32;
    const RT_H: u32 = 32;

    let cs_hlsl = r#"
StructuredBuffer<uint> SeedIn : register(t0);
RWTexture2D<float4> TexOut : register(u0);

[numthreads(8, 8, 1)]
void cs_main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < 32 && tid.y < 32) {
        uint seed = SeedIn[0];
        uint r = (seed * 29u + tid.x * 5u + 17u) & 255u;
        uint g = (seed * 47u + tid.y * 7u + 31u) & 255u;
        uint b = (seed * 71u + (tid.x ^ tid.y) * 3u + 53u) & 255u;
        TexOut[tid.xy] = float4(r / 255.0, g / 255.0, b / 255.0, 1.0);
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
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    o.pos = float4(p, 0.0, 1.0);
    o.uv = float2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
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
    return SrcTex.SampleLevel(PointSamp, inp.uv, 0.0);
}
"#;

    let (cs_spv, cs_binds) =
        compile_hlsl("entry755_churn_cs.hlsl", cs_hlsl, "cs_main", "cs_5_0", 0);
    let (vs_spv, _) = compile_hlsl("entry755_churn_vs.hlsl", vs_hlsl, "vs_main", "vs_5_0", 0);
    let (ps_spv, ps_binds) = compile_hlsl(
        "entry755_churn_ps.hlsl",
        ps_hlsl,
        "ps_main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    const PSO_CS: u64 = 755_310;
    const PSO_GFX: u64 = 755_311;
    const PLACED_HEAP_ID: u64 = 755_300;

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
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let placed_rt_kind = D3d12ExecResourceKind::Texture2D {
        width: RT_W,
        height: RT_H,
        mip_levels: 1,
        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
        is_depth: false,
        is_rtv: true,
    };
    let alloc_info = exec
        .query_resource_allocation_info(&placed_rt_kind)
        .expect("query placed RT allocation info");
    let heap_size = alloc_info.0.max(64 * 1024);

    exec.create_heap(D3d12ExecHeapSpec {
        id: PLACED_HEAP_ID,
        size_bytes: heap_size,
        host_visible: false,
    })
    .expect("create reusable placed heap");

    let rt_pitch = align_up(RT_W * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rb_bytes = u64::from(rt_pitch) * u64::from(RT_H);

    let mut total_transient_resources = 0usize;
    let mut peak_active_slabs = 0usize;
    let mut peak_recycled_count = 0usize;
    let mut peak_recycled_bytes = 0u64;
    let mut frames_verified = 0u32;

    // Varied transient buffer & texture sizes allocated and churned each frame.
    let extra_buf_sizes: [u64; 10] = [
        256,
        1024,
        4096,
        16 * 1024,
        32 * 1024,
        64 * 1024,
        128 * 1024,
        256 * 1024,
        512 * 1024,
        8192,
    ];
    let extra_tex_dims: [(u32, u32, u32); 6] = [
        (16, 16, DXGI_FORMAT_R8G8B8A8_UNORM),
        (32, 32, DXGI_FORMAT_R8G8B8A8_UNORM),
        (64, 64, DXGI_FORMAT_R8G8B8A8_UNORM),
        (128, 64, DXGI_FORMAT_R8G8B8A8_UNORM),
        (32, 32, DXGI_FORMAT_R32G32B32A32_FLOAT),
        (64, 32, DXGI_FORMAT_R16G16B16A16_FLOAT),
    ];

    for frame in 0..FRAMES {
        let base_id = 755_400 + u64::from(frame) * 100;
        let id_upload = base_id + 1;
        let id_seed_buf = base_id + 2;
        let id_uav_tex = base_id + 3;
        let id_placed_rt = base_id + 4;
        let id_rb = base_id + 5;
        let id_scratch_copy_dst = base_id + 6;

        let mut frame_ids = vec![
            id_upload,
            id_seed_buf,
            id_uav_tex,
            id_placed_rt,
            id_rb,
            id_scratch_copy_dst,
        ];
        let mut resources = vec![
            make_buf_spec(id_upload, 256, true, false),
            make_buf_spec(id_seed_buf, 256, false, false),
            make_tex2d_spec(id_uav_tex, RT_W, RT_H, DXGI_FORMAT_R8G8B8A8_UNORM, false),
            D3d12ExecResourceSpec {
                id: id_placed_rt,
                kind: placed_rt_kind.clone(),
                placed_heap: Some((PLACED_HEAP_ID, 0)),
            },
            make_buf_spec(id_rb, rb_bytes, false, true),
            make_buf_spec(id_scratch_copy_dst, 64 * 1024, false, false),
        ];

        // 10 extra varied-size transient buffers (mix of upload & default)
        for (i, &sz) in extra_buf_sizes.iter().enumerate() {
            let rid = base_id + 10 + i as u64;
            frame_ids.push(rid);
            resources.push(make_buf_spec(rid, sz, i % 3 == 0, false));
        }

        // 6 extra varied-size transient textures
        for (i, &(w, h, fmt)) in extra_tex_dims.iter().enumerate() {
            let rid = base_id + 30 + i as u64;
            frame_ids.push(rid);
            resources.push(make_tex2d_spec(rid, w, h, fmt, i % 2 == 0));
        }

        // 6 core + 10 extra bufs + 6 extra textures = 22 transient resources per frame -> 176 total!
        total_transient_resources += frame_ids.len();

        let seed_val = frame + 1;
        let seed_bytes = seed_val.to_le_bytes().to_vec();

        let cs_bound = vec![
            D3d12ExecBoundSlot {
                spirv_binding: find_binding(&cs_binds, 2, 0),
                kind: 2, // StructuredSrv
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: id_seed_buf,
                    offset: 0,
                    size: 16,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: find_binding(&cs_binds, 10, 0),
                kind: 10, // StorageImage
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: id_uav_tex,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                },
            },
        ];

        let ps_bound = vec![
            D3d12ExecBoundSlot {
                spirv_binding: find_binding(&ps_binds, 1, 0),
                kind: 1, // TextureSrv
                stages: SHADER_STAGE_PIXEL_BIT,
                payload: D3d12ExecResolvedBinding::TextureSrv {
                    resource_id: id_uav_tex,
                    dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    view_dimension: D3D_SRV_DIMENSION_TEXTURE2D,
                    most_detailed_mip: 0,
                    mip_levels: 1,
                    first_array_slice: 0,
                    array_size: 1,
                    shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: find_binding(&ps_binds, 3, 0),
                kind: 3, // Sampler
                stages: SHADER_STAGE_PIXEL_BIT,
                payload: D3d12ExecResolvedBinding::Sampler {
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
                },
            },
        ];

        let cmds = vec![
            // Upload seed -> device-local seed buffer + exercise extra transient copy
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: id_seed_buf,
                dst_offset: 0,
                src_id: id_upload,
                src_offset: 0,
                num_bytes: 16,
            },
            D3d12ExecCommand::FillBuffer {
                dst_id: id_scratch_copy_dst,
                dst_offset: 0,
                num_bytes: 4096,
                pattern: vec![(frame & 0xFF) as u8; 4],
            },
            barrier_cmd(
                id_seed_buf,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            ),
            D3d12ExecCommand::Dispatch {
                pso_id: PSO_CS,
                bindings: cs_bound,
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
                rtvs: vec![D3d12ExecRenderTarget::mip(id_placed_rt, 0)],
                dsv: None,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: id_placed_rt,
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
                bindings: ps_bound,
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            barrier_cmd(
                id_placed_rt,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: id_rb,
                dst_offset: 0,
                row_pitch: rt_pitch,
                width: RT_W,
                height: RT_H,
                src_tex_id: id_placed_rt,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let res = exec
            .execute_batch(
                &resources,
                &[(id_upload, &seed_bytes)],
                &[(id_rb, rb_bytes as usize)],
                std::slice::from_ref(&gfx_pso),
                std::slice::from_ref(&cs_pso),
                &cmds,
                None,
            )
            .unwrap_or_else(|e| panic!("churn stress frame {frame} execute_batch failed: {e:?}"));

        let ring_live = exec.ring_retirement_stats();
        peak_active_slabs = peak_active_slabs.max(ring_live.active_slab_count);

        // Verify every pixel of this frame bit-exact
        let out_bytes = find_rb(&res.readback_buffers, id_rb);
        for y in 0..RT_H {
            for x in 0..RT_W {
                let got = read_rgba8(out_bytes, rt_pitch as usize, x, y);
                let exp = [
                    ((seed_val * 29 + x * 5 + 17) & 255) as u8,
                    ((seed_val * 47 + y * 7 + 31) & 255) as u8,
                    ((seed_val * 71 + (x ^ y) * 3 + 53) & 255) as u8,
                    255u8,
                ];
                assert_eq!(
                    got, exp,
                    "churn frame {frame} pixel ({x},{y}): got={got:?} exp={exp:?}"
                );
            }
        }
        frames_verified += 1;

        // Destroy all transient resources for this frame and retire so slabs recycle for next frame
        for &rid in &frame_ids {
            exec.destroy_resource(rid);
        }
        exec.wait_all_pending_submissions()
            .expect("wait_all_pending_submissions after frame");
        exec.retire_completed();

        let rec = exec.recycled_slab_stats();
        peak_recycled_count = peak_recycled_count.max(rec.0);
        peak_recycled_bytes = peak_recycled_bytes.max(rec.1);
    }

    assert!(
        total_transient_resources >= 160,
        "expected >= 160 transient resources, got {total_transient_resources}"
    );
    assert_eq!(frames_verified, FRAMES);
    assert!(
        peak_recycled_count > 0 || peak_recycled_bytes > 0,
        "expected slab recycling to occur across 8 frames, got peak_recycled=({peak_recycled_count}, {peak_recycled_bytes})"
    );
    assert!(
        peak_active_slabs <= 16,
        "peak active slabs unexpectedly unbounded: {peak_active_slabs}"
    );

    // Destroy reusable placed heap and verify zero leaks on full teardown
    exec.destroy_heap(PLACED_HEAP_ID);
    cleanup_and_check_leaks(&mut exec, &[], "transient_slab_churn_stress");

    eprintln!(
        "[entry755] transient_slab_churn_stress PASS on `{}`: frames={frames_verified}/{FRAMES} transients={total_transient_resources} peak_active_slabs={peak_active_slabs} peak_recycled=({peak_recycled_count}, {peak_recycled_bytes} B)",
        caps.device_name,
    );

    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
