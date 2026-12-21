//! Entry #552: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E verification for:
//! 1. 64-bit integer arithmetic (`uint64_t` add/mul/shift/bit-ops exceeding 32-bit range) and
//!    IEEE-754 `double` (`f64`) precision math across 64 lanes via `cs_6_6`, plus direct SPIR-V
//!    64-bit buffer atomics (`OpAtomicIAdd`, `OpAtomicUMin`, `OpAtomicUMax`,
//!    `OpAtomicCompareExchange`) when the adapter supports `shaderBufferInt64Atomics`.
//! 2. 32-frame dynamic chunk streaming with fresh vertex/index/constant/texture chunks
//!    (`64x64 RGBA8_UNORM` + `D32_FLOAT` depth testing), per-frame corner/center readbacks,
//!    deferred retirement of chunks from 4 frames earlier, standby slab recycling,
//!    0 bytes steady-state VRAM growth between frame 8 and frame 31, empty `materialized_ids()`,
//!    and strict zero-leak teardown.
//! 3. `D24_UNORM_S8_UINT` (DXGI 45) and `D32_FLOAT_S8X24_UINT` (DXGI 20) selective
//!    `ClearDepthStencilView` (depth+stencil, depth-only preserving stencil, stencil-only
//!    preserving depth, both full-target and partial-rect paths, plus pending clear merging),
//!    and `D32_FLOAT_S8X24_UINT` transition to `SHADER_RESOURCE` sampled via
//!    `R32_FLOAT_X8X24_TYPELESS` (DXGI 21) in both `ps_6_6` and `cs_6_6`.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc,
    D3d12ExecUploadSlice, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_D32_FLOAT_S8X24_UINT: u32 = 20;
const DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS: u32 = 21;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_D24_UNORM_S8_UINT: u32 = 45;
const DXGI_FORMAT_R16_UINT: u32 = 57;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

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
const D3D12_STENCIL_OP_REPLACE: u32 = 3;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_QUEUE_DIRECT: al_rhi::d3d12_vk_exec::D3d12ExecQueueKind =
    al_rhi::d3d12_vk_exec::D3d12ExecQueueKind::Direct;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let base = if cfg!(windows) && std::path::Path::new(r"D:\AnotherLayer-cache\tmp").exists() {
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry552")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry552_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct AdapterCaps {
    name: String,
    int64: bool,
    float64: bool,
    buf_atomic64: bool,
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry552 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        name: info.device_name.clone(),
        int64: vk_dev.supports_shader_int64(),
        float64: vk_dev.supports_shader_float64(),
        buf_atomic64: vk_dev.supports_shader_buffer_int64_atomics(),
    };
    eprintln!(
        "[entry552] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} discrete={} i64={} f64={} buf_atomic64={}",
        caps.name,
        info.vendor_id,
        info.device_id,
        info.is_discrete,
        caps.int64,
        caps.float64,
        caps.buf_atomic64,
    );
    let cache_dir = temp_cache_dir(label);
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
    let (opt1, _stats) = optimize_spirv_with_stats(words)
        .unwrap_or_else(|e| panic!("optimize_spirv_with_stats failed for {source_name}: {e:?}"));
    validate_spirv(&opt1)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv failed for {source_name}: {e:?}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone()).unwrap_or_else(|e| {
        panic!("second optimize_spirv_with_stats failed for {source_name}: {e:?}")
    });
    assert_eq!(opt1, opt2, "{source_name}: optimizer must be idempotent");
    let bindings = convert_bindings(&compiled.bindings, binding_offset);
    (opt1, bindings)
}

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, reg: u32, space: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg && b.space == space)
        .unwrap_or_else(|| {
            panic!("missing binding kind={kind} reg={reg} space={space} in {bindings:?}")
        })
        .spirv_binding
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

fn ubo_slot(stages: u32, spirv_binding: u32, resource_id: u64, size: u64) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: binding_kind_code(DxbcBindingKind::ConstantBuffer),
        stages,
        payload: D3d12ExecResolvedBinding::UniformBuffer {
            resource_id,
            offset: 0,
            size,
        },
    }
}

fn srv_buf_slot(stages: u32, spirv_binding: u32, res_id: u64, size: u64) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: binding_kind_code(DxbcBindingKind::StructuredSrv),
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: res_id,
            offset: 0,
            size,
        },
    }
}

fn uav_buf_slot(stages: u32, spirv_binding: u32, res_id: u64, size: u64) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: binding_kind_code(DxbcBindingKind::StructuredUav),
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: res_id,
            offset: 0,
            size,
        },
    }
}

fn srv_tex2d_slot(
    stages: u32,
    spirv_binding: u32,
    resource_id: u64,
    mip_levels: u32,
    dxgi_format: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: binding_kind_code(DxbcBindingKind::TextureSrv),
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id,
            most_detailed_mip: 0,
            mip_levels,
            dxgi_format,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size: 1,
        },
    }
}

fn sampler_point_slot(stages: u32, spirv_binding: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: binding_kind_code(DxbcBindingKind::Sampler),
        stages,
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
            max_lod: 0.0,
        },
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
        num_rts: 1,
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format,
    }
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    &readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
        .1
}

fn bytes_to_u64_vec(bytes: &[u8]) -> Vec<u64> {
    assert_eq!(bytes.len() % 8, 0, "u64 readback length must be 8-aligned");
    bytes
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}

fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(bytes.len() % 4, 0, "f32 readback length must be 4-aligned");
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_rgba8_pixel(rb: &[u8], pitch: usize, x: usize, y: usize) -> [u8; 4] {
    let o = y * pitch + x * 4;
    [rb[o], rb[o + 1], rb[o + 2], rb[o + 3]]
}

fn assert_zero_leaks(exec: &mut D3d12VkExecutor, ids: &[u64], check_materialized_empty: bool) {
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

    if check_materialized_empty {
        let (mat_res, mat_heaps) = exec.materialized_ids();
        assert!(
            mat_res.is_empty() && mat_heaps.is_empty(),
            "expected empty materialized_ids() after teardown, got res={mat_res:?} heaps={mat_heaps:?}"
        );
    }
    assert_eq!(exec.recycled_slab_stats(), (0, 0));
    assert_eq!(exec.tracked_allocated_bytes(), 0);
    let ring = exec.ring_retirement_stats();
    assert_eq!(ring.active_slab_count, 0);
    assert_eq!(ring.resident_slab_bytes, 0);
    assert_eq!(ring.pending_res_destroys, 0);
    assert_eq!(ring.pending_slab_retires, 0);
}

// ============================================================================
// Direct SPIR-V builder for 64-bit buffer atomics compute shader
// ============================================================================

fn spv_inst(out: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    let wc = (operands.len() as u32) + 1;
    out.push((wc << 16) | u32::from(opcode));
    out.extend_from_slice(operands);
}

fn spv_str_words(s: &str) -> Vec<u32> {
    let bytes = s.as_bytes();
    let mut words = Vec::with_capacity((bytes.len() + 4) / 4);
    let mut i = 0;
    while i < bytes.len() {
        let mut w = [0u8; 4];
        for b in &mut w {
            if i < bytes.len() {
                *b = bytes[i];
                i += 1;
            }
        }
        words.push(u32::from_le_bytes(w));
    }
    if bytes.len() % 4 == 0 {
        words.push(0);
    }
    words
}

/// Builds a SPIR-V 1.5 compute shader (`local_size_x = 64`) executing 64-bit
/// `OpAtomicIAdd`, `OpAtomicUMin`, `OpAtomicUMax`, and `OpAtomicCompareExchange`
/// (both winning CAS and high-word-mismatch negative CAS) on `set=0, binding=0`
/// `StorageBuffer` of `uint64_t`:
/// - `buf[0]`: `OpAtomicIAdd` accumulator (returned old stored at `buf[8 + tid]`)
/// - `buf[1]`: `OpAtomicUMin` accumulator
/// - `buf[2]`: `OpAtomicUMax` accumulator
/// - `buf[3]`: `OpAtomicCompareExchange` winning slot (returned old stored at `buf[72 + tid]`)
/// - `buf[4]`: `OpAtomicCompareExchange` high-word mismatch negative slot
fn build_atomic64_compute_spirv() -> Vec<u32> {
    // IDs
    const ID_VOID: u32 = 1;
    const ID_FN_VOID: u32 = 2;
    const ID_U32: u32 = 3;
    const ID_U64: u32 = 4;
    const ID_UVEC3: u32 = 5;
    const ID_RARR_U64: u32 = 6;
    const ID_STRUCT: u32 = 7;
    const ID_PTR_INPUT_UVEC3: u32 = 8;
    const ID_PTR_INPUT_U32: u32 = 9;
    const ID_PTR_SSBO_STRUCT: u32 = 10;
    const ID_PTR_SSBO_U64: u32 = 11;
    const ID_BOOL: u32 = 12;

    const ID_VAR_GID: u32 = 13;
    const ID_VAR_SSBO: u32 = 14;
    const ID_MAIN: u32 = 15;
    const ID_ENTRY: u32 = 16;

    // u32 constants
    const C_U32_0: u32 = 20;
    const C_U32_1: u32 = 21; // Device scope = 1, also index 1
    const C_U32_2: u32 = 22;
    const C_U32_3: u32 = 23;
    const C_U32_4: u32 = 24;
    const C_U32_8: u32 = 25;
    const C_U32_72: u32 = 26;
    const C_U32_19: u32 = 27;
    const C_U32_37: u32 = 28;

    // u64 constants
    const C_U64_ADD_BASE: u32 = 30; // 0x0000_0001_0000_0003
    const C_U64_MIN_SPECIAL: u32 = 31; // 0x0000_0002_FFFF_FFF0 (lane 37)
    const C_U64_MIN_BASE: u32 = 32; // 0x0000_0003_0000_0001
    const C_U64_MAX_SPECIAL: u32 = 33; // 0x0000_0005_0000_0002 (lane 19)
    const C_U64_MAX_BASE: u32 = 34; // 0x0000_0004_FFFF_FFF0
    const C_U64_CAS_EXP: u32 = 35; // 0x0000_000A_0000_0011
    const C_U64_CAS_DES_BASE: u32 = 36; // 0x0000_000B_0000_1000
    const C_U64_CAS_BAD_EXP: u32 = 37; // 0x0000_000D_1234_5678
    const C_U64_CAS_BAD_DES: u32 = 38; // 0xDEAD_BEEF_CAFE_BABE

    // Function body IDs
    const V_GID_X_PTR: u32 = 40;
    const V_TID: u32 = 41;
    const V_TID64: u32 = 42;
    const V_PTR_0: u32 = 43;
    const V_ADD_VAL: u32 = 44;
    const V_ADD_OLD: u32 = 45;
    const V_ADD_OUT_IDX: u32 = 46;
    const V_PTR_ADD_OUT: u32 = 47;

    const V_IS_37: u32 = 48;
    const V_MIN_OTHER: u32 = 49;
    const V_MIN_CAND: u32 = 50;
    const V_PTR_1: u32 = 51;
    const V_MIN_OLD: u32 = 52;

    const V_IS_19: u32 = 53;
    const V_MAX_OTHER: u32 = 54;
    const V_MAX_CAND: u32 = 55;
    const V_PTR_2: u32 = 56;
    const V_MAX_OLD: u32 = 57;

    const V_CAS_DES: u32 = 58;
    const V_PTR_3: u32 = 59;
    const V_CAS_OLD: u32 = 60;
    const V_CAS_OUT_IDX: u32 = 61;
    const V_PTR_CAS_OUT: u32 = 62;

    const V_PTR_4: u32 = 63;
    const V_CAS_BAD_OLD: u32 = 64;

    const BOUND: u32 = 65;

    let mut w = Vec::with_capacity(256);
    w.extend_from_slice(&[0x0723_0203, 0x0001_0500, 0, BOUND, 0]);

    // Capabilities
    spv_inst(&mut w, 17, &[1]); // Shader
    spv_inst(&mut w, 17, &[11]); // Int64
    spv_inst(&mut w, 17, &[12]); // Int64Atomics

    // MemoryModel Logical GLSL450
    spv_inst(&mut w, 14, &[0, 1]);

    // EntryPoint GLCompute main
    let mut ep = vec![5, ID_MAIN];
    ep.extend(spv_str_words("main"));
    ep.extend_from_slice(&[ID_VAR_GID, ID_VAR_SSBO]);
    spv_inst(&mut w, 15, &ep);

    // ExecutionMode LocalSize 64 1 1
    spv_inst(&mut w, 16, &[ID_MAIN, 17, 64, 1, 1]);

    // Decorations
    spv_inst(&mut w, 71, &[ID_VAR_GID, 11, 28]); // BuiltIn GlobalInvocationId
    spv_inst(&mut w, 71, &[ID_RARR_U64, 6, 8]); // ArrayStride 8
    spv_inst(&mut w, 71, &[ID_STRUCT, 2]); // Block
    spv_inst(&mut w, 72, &[ID_STRUCT, 0, 35, 0]); // MemberDecorate Offset 0
    spv_inst(&mut w, 71, &[ID_VAR_SSBO, 34, 0]); // DescriptorSet 0
    spv_inst(&mut w, 71, &[ID_VAR_SSBO, 33, 0]); // Binding 0

    // Types
    spv_inst(&mut w, 19, &[ID_VOID]);
    spv_inst(&mut w, 33, &[ID_FN_VOID, ID_VOID]);
    spv_inst(&mut w, 20, &[ID_BOOL]);
    spv_inst(&mut w, 21, &[ID_U32, 32, 0]);
    spv_inst(&mut w, 21, &[ID_U64, 64, 0]);
    spv_inst(&mut w, 23, &[ID_UVEC3, ID_U32, 3]);
    spv_inst(&mut w, 29, &[ID_RARR_U64, ID_U64]);
    spv_inst(&mut w, 30, &[ID_STRUCT, ID_RARR_U64]);
    spv_inst(&mut w, 32, &[ID_PTR_INPUT_UVEC3, 1, ID_UVEC3]);
    spv_inst(&mut w, 32, &[ID_PTR_INPUT_U32, 1, ID_U32]);
    spv_inst(&mut w, 32, &[ID_PTR_SSBO_STRUCT, 12, ID_STRUCT]);
    spv_inst(&mut w, 32, &[ID_PTR_SSBO_U64, 12, ID_U64]);

    // u32 constants
    for (id, val) in [
        (C_U32_0, 0u32),
        (C_U32_1, 1),
        (C_U32_2, 2),
        (C_U32_3, 3),
        (C_U32_4, 4),
        (C_U32_8, 8),
        (C_U32_72, 72),
        (C_U32_19, 19),
        (C_U32_37, 37),
    ] {
        spv_inst(&mut w, 43, &[ID_U32, id, val]);
    }

    // u64 constants (lo, hi)
    for (id, val) in [
        (C_U64_ADD_BASE, 0x0000_0001_0000_0003u64),
        (C_U64_MIN_SPECIAL, 0x0000_0002_FFFF_FFF0u64),
        (C_U64_MIN_BASE, 0x0000_0003_0000_0001u64),
        (C_U64_MAX_SPECIAL, 0x0000_0005_0000_0002u64),
        (C_U64_MAX_BASE, 0x0000_0004_FFFF_FFF0u64),
        (C_U64_CAS_EXP, 0x0000_000A_0000_0011u64),
        (C_U64_CAS_DES_BASE, 0x0000_000B_0000_1000u64),
        (C_U64_CAS_BAD_EXP, 0x0000_000D_1234_5678u64),
        (C_U64_CAS_BAD_DES, 0xDEAD_BEEF_CAFE_BABEu64),
    ] {
        let lo = (val & 0xFFFF_FFFF) as u32;
        let hi = (val >> 32) as u32;
        spv_inst(&mut w, 43, &[ID_U64, id, lo, hi]);
    }

    // Global variables
    spv_inst(&mut w, 59, &[ID_PTR_INPUT_UVEC3, ID_VAR_GID, 1]);
    spv_inst(&mut w, 59, &[ID_PTR_SSBO_STRUCT, ID_VAR_SSBO, 12]);

    // Function main
    spv_inst(&mut w, 54, &[ID_VOID, ID_MAIN, 0, ID_FN_VOID]);
    spv_inst(&mut w, 248, &[ID_ENTRY]);

    // tid = GlobalInvocationId.x; tid64 = u64(tid)
    spv_inst(
        &mut w,
        65,
        &[ID_PTR_INPUT_U32, V_GID_X_PTR, ID_VAR_GID, C_U32_0],
    );
    spv_inst(&mut w, 61, &[ID_U32, V_TID, V_GID_X_PTR]);
    spv_inst(&mut w, 113, &[ID_U64, V_TID64, V_TID]); // OpUConvert

    // OpAtomicIAdd on buf[0]
    spv_inst(
        &mut w,
        65,
        &[ID_PTR_SSBO_U64, V_PTR_0, ID_VAR_SSBO, C_U32_0, C_U32_0],
    );
    spv_inst(&mut w, 128, &[ID_U64, V_ADD_VAL, C_U64_ADD_BASE, V_TID64]);
    spv_inst(
        &mut w,
        234,
        &[ID_U64, V_ADD_OLD, V_PTR_0, C_U32_1, C_U32_0, V_ADD_VAL],
    );
    spv_inst(&mut w, 128, &[ID_U32, V_ADD_OUT_IDX, C_U32_8, V_TID]);
    spv_inst(
        &mut w,
        65,
        &[
            ID_PTR_SSBO_U64,
            V_PTR_ADD_OUT,
            ID_VAR_SSBO,
            C_U32_0,
            V_ADD_OUT_IDX,
        ],
    );
    spv_inst(&mut w, 62, &[V_PTR_ADD_OUT, V_ADD_OLD]);

    // OpAtomicUMin on buf[1]
    spv_inst(&mut w, 170, &[ID_BOOL, V_IS_37, V_TID, C_U32_37]);
    spv_inst(&mut w, 128, &[ID_U64, V_MIN_OTHER, C_U64_MIN_BASE, V_TID64]);
    spv_inst(
        &mut w,
        169,
        &[ID_U64, V_MIN_CAND, V_IS_37, C_U64_MIN_SPECIAL, V_MIN_OTHER],
    );
    spv_inst(
        &mut w,
        65,
        &[ID_PTR_SSBO_U64, V_PTR_1, ID_VAR_SSBO, C_U32_0, C_U32_1],
    );
    spv_inst(
        &mut w,
        236,
        &[ID_U64, V_MIN_OLD, V_PTR_1, C_U32_1, C_U32_0, V_MIN_CAND],
    );

    // OpAtomicUMax on buf[2]
    spv_inst(&mut w, 170, &[ID_BOOL, V_IS_19, V_TID, C_U32_19]);
    spv_inst(&mut w, 130, &[ID_U64, V_MAX_OTHER, C_U64_MAX_BASE, V_TID64]); // OpISub
    spv_inst(
        &mut w,
        169,
        &[ID_U64, V_MAX_CAND, V_IS_19, C_U64_MAX_SPECIAL, V_MAX_OTHER],
    );
    spv_inst(
        &mut w,
        65,
        &[ID_PTR_SSBO_U64, V_PTR_2, ID_VAR_SSBO, C_U32_0, C_U32_2],
    );
    spv_inst(
        &mut w,
        238,
        &[ID_U64, V_MAX_OLD, V_PTR_2, C_U32_1, C_U32_0, V_MAX_CAND],
    );

    // OpAtomicCompareExchange winning race on buf[3]
    spv_inst(
        &mut w,
        128,
        &[ID_U64, V_CAS_DES, C_U64_CAS_DES_BASE, V_TID64],
    );
    spv_inst(
        &mut w,
        65,
        &[ID_PTR_SSBO_U64, V_PTR_3, ID_VAR_SSBO, C_U32_0, C_U32_3],
    );
    spv_inst(
        &mut w,
        230,
        &[
            ID_U64,
            V_CAS_OLD,
            V_PTR_3,
            C_U32_1,
            C_U32_0,
            C_U32_0,
            V_CAS_DES,
            C_U64_CAS_EXP,
        ],
    );
    spv_inst(&mut w, 128, &[ID_U32, V_CAS_OUT_IDX, C_U32_72, V_TID]);
    spv_inst(
        &mut w,
        65,
        &[
            ID_PTR_SSBO_U64,
            V_PTR_CAS_OUT,
            ID_VAR_SSBO,
            C_U32_0,
            V_CAS_OUT_IDX,
        ],
    );
    spv_inst(&mut w, 62, &[V_PTR_CAS_OUT, V_CAS_OLD]);

    // OpAtomicCompareExchange high-word mismatch negative check on buf[4]
    spv_inst(
        &mut w,
        65,
        &[ID_PTR_SSBO_U64, V_PTR_4, ID_VAR_SSBO, C_U32_0, C_U32_4],
    );
    spv_inst(
        &mut w,
        230,
        &[
            ID_U64,
            V_CAS_BAD_OLD,
            V_PTR_4,
            C_U32_1,
            C_U32_0,
            C_U32_0,
            C_U64_CAS_BAD_DES,
            C_U64_CAS_BAD_EXP,
        ],
    );

    spv_inst(&mut w, 253, &[]); // OpReturn
    spv_inst(&mut w, 56, &[]); // OpFunctionEnd
    w
}

// ============================================================================
// Test 1: uint64_t arithmetic + f64 precision math + 64-bit buffer atomics
// ============================================================================

#[test]
fn entry552_u64_and_f64_compute_and_atomics_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("u64_f64_atomics") else {
        return;
    };
    if !caps.int64 || !caps.float64 {
        eprintln!(
            "[entry552 skip] u64_f64_atomics: adapter `{}` lacks int64={} or float64={}",
            caps.name, caps.int64, caps.float64
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const LANES: usize = 64;
    const U64_IN_BYTES: u64 = (LANES * 8) as u64;
    const F64_SEED_BYTES: u64 = (LANES * 16) as u64; // uint4 per lane: (da_lo, da_hi, db_lo, db_hi)
    const OUT_ARITH_BYTES: u64 = (LANES * 8 * 8) as u64; // 8 u64 words per lane

    const ID_U64_A: u64 = 552_001;
    const ID_U64_B: u64 = 552_002;
    const ID_F64_IN: u64 = 552_003;
    const ID_OUT_ARITH: u64 = 552_004;
    const ID_ATOMIC_BUF: u64 = 552_005;
    const ATOMIC_SLOTS: usize = 136; // [0..5] accumulators, [8..72] add_old, [72..136] cas_old
    const ATOMIC_BYTES: u64 = (ATOMIC_SLOTS * 8) as u64;

    let mut in_a = Vec::with_capacity(LANES);
    let mut in_b = Vec::with_capacity(LANES);
    let mut in_da = Vec::with_capacity(LANES);
    let mut in_db = Vec::with_capacity(LANES);

    let mut bytes_a = Vec::with_capacity(U64_IN_BYTES as usize);
    let mut bytes_b = Vec::with_capacity(U64_IN_BYTES as usize);
    let mut bytes_f64 = Vec::with_capacity(F64_SEED_BYTES as usize);

    for i in 0..LANES {
        let idx = i as u64;
        let a = 0x0000_0003_8000_0000u64.wrapping_add(idx.wrapping_mul(0x0000_0001_0000_0111u64));
        let b = 0x0000_0002_9000_0007u64.wrapping_add(idx.wrapping_mul(0x0000_0000_0001_0003u64));
        in_a.push(a);
        in_b.push(b);
        bytes_a.extend_from_slice(&a.to_le_bytes());
        bytes_b.extend_from_slice(&b.to_le_bytes());

        // Precision beyond f32's 23-bit mantissa (bit -40 and bit -38 relative to 1.0).
        let da = 1.0f64 + ((i as f64) + 1.0) * 2.0f64.powi(-40);
        let db = 1.0f64 + ((i as f64) * 3.0 + 5.0) * 2.0f64.powi(-38);
        in_da.push(da);
        in_db.push(db);
        bytes_f64.extend_from_slice(&da.to_bits().to_le_bytes());
        bytes_f64.extend_from_slice(&db.to_bits().to_le_bytes());
    }

    let arith_hlsl = r#"
        StructuredBuffer<uint64_t> g_a : register(t0);
        StructuredBuffer<uint64_t> g_b : register(t1);
        StructuredBuffer<uint4> g_f64 : register(t2);
        RWStructuredBuffer<uint64_t> g_out : register(u0);

        [numthreads(64, 1, 1)]
        void CS_Arith64(uint tid : SV_DispatchThreadID) {
            uint64_t a = g_a[tid];
            uint64_t b = g_b[tid];

            uint64_t r_add = a + b;
            uint64_t r_mul = a * b;
            uint shl_amt = (tid % 29u) + 5u;
            uint shr_amt = (tid % 27u) + 7u;
            uint64_t r_shl = a << shl_amt;
            uint64_t r_shr = r_mul >> shr_amt;
            uint64_t r_mix = (r_add ^ r_shl) | (r_shr & 0xFFFF000000FF00FFULL);

            uint4 s = g_f64[tid];
            double da = asdouble(s.x, s.y);
            double db = asdouble(s.z, s.w);
            double d_sum = da + db;
            // Shift by 2^12 (ULP = 2^-40 in f64, 2^-11 in f32) loaded dynamically from cbuffer
            // via g_f64 so neither optimizer folds away the cancellation check.
            double c_shift = asdouble(0u, 0x40B00000u) + double(tid & 0u) + (da - da);
            double d_cancel = (da + c_shift) - c_shift;
            double d_prod = da * db;

            uint lo = 0u;
            uint hi = 0u;
            asuint(d_sum, lo, hi);
            uint64_t b_sum = (uint64_t(hi) << 32) | uint64_t(lo);

            asuint(d_cancel, lo, hi);
            uint64_t b_cancel = (uint64_t(hi) << 32) | uint64_t(lo);

            asuint(d_prod, lo, hi);
            uint64_t b_prod = (uint64_t(hi) << 32) | uint64_t(lo);

            uint base = tid * 8u;
            g_out[base + 0u] = r_add;
            g_out[base + 1u] = r_mul;
            g_out[base + 2u] = r_shl;
            g_out[base + 3u] = r_shr;
            g_out[base + 4u] = r_mix;
            g_out[base + 5u] = b_sum;
            g_out[base + 6u] = b_cancel;
            g_out[base + 7u] = b_prod;
        }
    "#;
    let (arith_spv, arith_b) = compile_hlsl_opt(
        "entry552_arith64.hlsl",
        arith_hlsl,
        "CS_Arith64",
        "cs_6_6",
        0,
    );

    let mut cmp_psos = vec![D3d12ExecComputePsoSpec {
        id: 552_100,
        cs_spirv: arith_spv,
        bindings: arith_b.clone(),
    }];

    let k_srv = binding_kind_code(DxbcBindingKind::StructuredSrv);
    let k_uav = binding_kind_code(DxbcBindingKind::StructuredUav);

    let arith_slots = vec![
        srv_buf_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&arith_b, k_srv, 0, 0),
            ID_U64_A,
            U64_IN_BYTES,
        ),
        srv_buf_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&arith_b, k_srv, 1, 0),
            ID_U64_B,
            U64_IN_BYTES,
        ),
        srv_buf_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&arith_b, k_srv, 2, 0),
            ID_F64_IN,
            F64_SEED_BYTES,
        ),
        uav_buf_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&arith_b, k_uav, 0, 0),
            ID_OUT_ARITH,
            OUT_ARITH_BYTES,
        ),
    ];

    let mut resources = vec![
        make_buffer_spec(ID_U64_A, U64_IN_BYTES, true, false),
        make_buffer_spec(ID_U64_B, U64_IN_BYTES, true, false),
        make_buffer_spec(ID_F64_IN, F64_SEED_BYTES, true, false),
        make_buffer_spec(ID_OUT_ARITH, OUT_ARITH_BYTES, false, true),
    ];
    let mut cmds = vec![
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_OUT_ARITH,
            dst_offset: 0,
            num_bytes: OUT_ARITH_BYTES,
            pattern: vec![0xAA; 4],
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 552_100,
            bindings: arith_slots,
            x: 1,
            y: 1,
            z: 1,
        },
    ];

    const INIT_ADD: u64 = 0x0000_0005_FFFF_FFF0;
    const INIT_MIN: u64 = 0x0000_0004_0000_0000;
    const INIT_MAX: u64 = 0x0000_0001_FFFF_FFFF;
    const INIT_CAS: u64 = 0x0000_000A_0000_0011;
    const INIT_CAS_BAD: u64 = 0x0000_000C_1234_5678;

    let mut atomic_init_bytes = vec![0u8; ATOMIC_BYTES as usize];
    let mut readbacks: Vec<(u64, usize)> = vec![(ID_OUT_ARITH, OUT_ARITH_BYTES as usize)];
    let mut all_ids = vec![ID_U64_A, ID_U64_B, ID_F64_IN, ID_OUT_ARITH];

    if caps.buf_atomic64 {
        let atomic_spv = build_atomic64_compute_spirv();
        validate_spirv(&atomic_spv).expect("validate direct Int64Atomics SPIR-V");
        cmp_psos.push(D3d12ExecComputePsoSpec {
            id: 552_101,
            cs_spirv: atomic_spv,
            bindings: vec![D3d12ExecShaderBindingSpec {
                kind: k_uav,
                register: 0,
                space: 0,
                spirv_binding: 0,
            }],
        });

        for (slot, val) in [
            (0usize, INIT_ADD),
            (1, INIT_MIN),
            (2, INIT_MAX),
            (3, INIT_CAS),
            (4, INIT_CAS_BAD),
        ] {
            let o = slot * 8;
            atomic_init_bytes[o..o + 8].copy_from_slice(&val.to_le_bytes());
        }
        resources.push(make_buffer_spec(ID_ATOMIC_BUF, ATOMIC_BYTES, false, true));
        all_ids.push(ID_ATOMIC_BUF);
        readbacks.push((ID_ATOMIC_BUF, ATOMIC_BYTES as usize));
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: 552_101,
            bindings: vec![uav_buf_slot(
                SHADER_STAGE_COMPUTE_BIT,
                0,
                ID_ATOMIC_BUF,
                ATOMIC_BYTES,
            )],
            x: 1,
            y: 1,
            z: 1,
        });
    }

    let mut uploads: Vec<(u64, &[u8])> = vec![
        (ID_U64_A, &bytes_a),
        (ID_U64_B, &bytes_b),
        (ID_F64_IN, &bytes_f64),
    ];
    let id_atomic_stage = 552_006u64;
    if caps.buf_atomic64 {
        resources.push(make_buffer_spec(id_atomic_stage, ATOMIC_BYTES, true, false));
        all_ids.push(id_atomic_stage);
        uploads.push((id_atomic_stage, &atomic_init_bytes));
        // Insert atomic init copy right before the atomic dispatch.
        let copy_cmd = D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_ATOMIC_BUF,
            dst_offset: 0,
            src_id: id_atomic_stage,
            src_offset: 0,
            num_bytes: ATOMIC_BYTES,
        };
        let insert_idx = cmds.len() - 1;
        cmds.insert(insert_idx, copy_cmd);
    }

    let slices: Vec<D3d12ExecUploadSlice<'_>> = uploads
        .iter()
        .map(|&(res_id, bytes)| D3d12ExecUploadSlice {
            res_id,
            offset: 0,
            bytes,
        })
        .collect();

    let res = exec
        .execute_batch_on_queue_slices(
            D3D12_QUEUE_DIRECT,
            &resources,
            &slices,
            &readbacks,
            &[],
            &cmp_psos,
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("execute entry552 u64/f64/atomics batch");

    let got_arith = bytes_to_u64_vec(find_rb(&res.readback_buffers, ID_OUT_ARITH));
    assert_eq!(got_arith.len(), LANES * 8);

    for i in 0..LANES {
        let a = in_a[i];
        let b = in_b[i];
        let exp_add = a.wrapping_add(b);
        let exp_mul = a.wrapping_mul(b);
        let shl_amt = ((i % 29) + 5) as u32;
        let shr_amt = ((i % 27) + 7) as u32;
        let exp_shl = a << shl_amt;
        let exp_shr = exp_mul >> shr_amt;
        let exp_mix = (exp_add ^ exp_shl) | (exp_shr & 0xFFFF_0000_00FF_00FFu64);

        let da = in_da[i];
        let db = in_db[i];
        let exp_sum = (da + db).to_bits();
        let exp_cancel = ((da + 4096.0f64) - 4096.0f64).to_bits();
        let exp_prod = (da * db).to_bits();

        let base = i * 8;
        assert_eq!(got_arith[base], exp_add, "{} lane {i} u64 add", caps.name);
        assert_eq!(
            got_arith[base + 1],
            exp_mul,
            "{} lane {i} u64 mul",
            caps.name
        );
        assert_eq!(
            got_arith[base + 2],
            exp_shl,
            "{} lane {i} u64 shl",
            caps.name
        );
        assert_eq!(
            got_arith[base + 3],
            exp_shr,
            "{} lane {i} u64 shr",
            caps.name
        );
        assert_eq!(
            got_arith[base + 4],
            exp_mix,
            "{} lane {i} u64 bitmix",
            caps.name
        );
        assert_eq!(
            got_arith[base + 5],
            exp_sum,
            "{} lane {i} f64 sum bits got=0x{:016x} exp=0x{:016x}",
            caps.name,
            got_arith[base + 5],
            exp_sum
        );
        assert_eq!(
            got_arith[base + 6],
            exp_cancel,
            "{} lane {i} f64 cancel bits got=0x{:016x} exp=0x{:016x}",
            caps.name,
            got_arith[base + 6],
            exp_cancel
        );
        assert_eq!(
            got_arith[base + 7],
            exp_prod,
            "{} lane {i} f64 prod bits got=0x{:016x} exp=0x{:016x}",
            caps.name,
            got_arith[base + 7],
            exp_prod
        );
    }

    if caps.buf_atomic64 {
        let got_at = bytes_to_u64_vec(find_rb(&res.readback_buffers, ID_ATOMIC_BUF));
        assert_eq!(got_at.len(), ATOMIC_SLOTS);

        let mut exp_add_total = INIT_ADD;
        for i in 0..LANES {
            exp_add_total = exp_add_total.wrapping_add(0x0000_0001_0000_0003u64 + i as u64);
        }
        assert_eq!(
            got_at[0], exp_add_total,
            "{} OpAtomicIAdd final mismatch: got=0x{:016x} exp=0x{:016x}",
            caps.name, got_at[0], exp_add_total
        );
        assert_eq!(
            got_at[1], 0x0000_0002_FFFF_FFF0u64,
            "{} OpAtomicUMin mismatch: got=0x{:016x}",
            caps.name, got_at[1]
        );
        assert_eq!(
            got_at[2], 0x0000_0005_0000_0002u64,
            "{} OpAtomicUMax mismatch: got=0x{:016x}",
            caps.name, got_at[2]
        );

        let cas_final = got_at[3];
        assert!(
            (0x0000_000B_0000_1000u64..(0x0000_000B_0000_1000u64 + LANES as u64))
                .contains(&cas_final),
            "{} OpAtomicCompareExchange unexpected final=0x{:016x}",
            caps.name,
            cas_final
        );
        let mut winners = 0usize;
        let mut losers = 0usize;
        for i in 0..LANES {
            let old = got_at[72 + i];
            if old == INIT_CAS {
                winners += 1;
            } else if old == cas_final {
                losers += 1;
            } else {
                panic!(
                    "{} OpAtomicCompareExchange lane {i} invalid old=0x{:016x} (cas_final=0x{:016x})",
                    caps.name, old, cas_final
                );
            }
        }
        assert_eq!(winners, 1, "{} expected exactly 1 CAS winner", caps.name);
        assert_eq!(losers, LANES - 1, "{} expected 63 CAS losers", caps.name);
        assert_eq!(
            got_at[4], INIT_CAS_BAD,
            "{} high-word-mismatch CAS must not overwrite slot 4",
            caps.name
        );

        // Verify all 64 atomic add old values are distinct and cover [INIT_ADD, exp_add_total).
        let add_olds: BTreeSet<u64> = got_at[8..72].iter().copied().collect();
        assert_eq!(
            add_olds.len(),
            LANES,
            "{} OpAtomicIAdd old values must be 64 distinct",
            caps.name
        );
        assert!(add_olds.contains(&INIT_ADD));
    }

    eprintln!(
        "[entry552::u64_f64_atomics] PASS on `{}`: 64-lane uint64/double bit-exact + atomic64={}",
        caps.name, caps.buf_atomic64
    );

    assert_zero_leaks(&mut exec, &all_ids, true);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: 32-frame dynamic chunk streaming, deferred retirement & slab reuse
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy)]
struct StreamVertex {
    pos: [f32; 3],
    uv: [f32; 2],
}

fn pack_stream_quad_vb(x0: f32, y0: f32, x1: f32, y1: f32, z: f32, pad_bytes: usize) -> Vec<u8> {
    let verts = [
        StreamVertex {
            pos: [x0, y0, z],
            uv: [0.0, 0.0],
        },
        StreamVertex {
            pos: [x1, y0, z],
            uv: [1.0, 0.0],
        },
        StreamVertex {
            pos: [x1, y1, z],
            uv: [1.0, 1.0],
        },
        StreamVertex {
            pos: [x0, y1, z],
            uv: [0.0, 1.0],
        },
    ];
    let mut bytes = vec![0u8; pad_bytes];
    for (i, v) in verts.iter().enumerate() {
        let base = i * 20;
        bytes[base..base + 4].copy_from_slice(&v.pos[0].to_le_bytes());
        bytes[base + 4..base + 8].copy_from_slice(&v.pos[1].to_le_bytes());
        bytes[base + 8..base + 12].copy_from_slice(&v.pos[2].to_le_bytes());
        bytes[base + 12..base + 16].copy_from_slice(&v.uv[0].to_le_bytes());
        bytes[base + 16..base + 20].copy_from_slice(&v.uv[1].to_le_bytes());
    }
    bytes
}

fn pack_rgba8_tex_64(rgba: [u8; 4]) -> Vec<u8> {
    const W: usize = 64;
    const H: usize = 64;
    let pitch = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT as usize;
    let mut out = vec![0u8; pitch * H];
    for y in 0..H {
        for x in 0..W {
            let o = y * pitch + x * 4;
            out[o..o + 4].copy_from_slice(&rgba);
        }
    }
    out
}

#[test]
fn entry552_32frame_dynamic_chunk_streaming_and_retirement_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("streaming32") else {
        return;
    };

    const FRAMES: u64 = 32;
    const WINDOW: u64 = 4;
    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    const RB_BYTES: u64 = (PITCH * H) as u64;

    // Sizes chosen so a 4-frame live window spans multiple 4 MiB slabs and triggers
    // real standby slab parking and reuse when chunks from 4 frames earlier retire.
    const VB_BYTES: usize = 512 * 1024;
    const IB_BYTES: usize = 128 * 1024;
    const CB_BYTES: usize = 256;
    const TEX_UP_BYTES: usize = (PITCH * H) as usize; // 16 KiB

    const ID_RT: u64 = 552_200;
    const ID_DSV: u64 = 552_201;
    const ID_RB: u64 = 552_202;

    let vs_hlsl = r#"
        cbuffer ChunkCB : register(b0) {
            float4 g_tint;
        };
        struct VSIn {
            float3 pos : POSITION;
            float2 uv : TEXCOORD0;
        };
        struct VSOut {
            float4 pos : SV_Position;
            float2 uv : TEXCOORD0;
            float4 tint : COLOR0;
        };
        VSOut VS_Main(VSIn v) {
            VSOut o;
            o.pos = float4(v.pos, 1.0);
            o.uv = v.uv;
            o.tint = g_tint;
            return o;
        }
    "#;
    let ps_hlsl = r#"
        Texture2D<float4> g_tex : register(t0);
        SamplerState g_samp : register(s0);
        struct PSIn {
            float4 pos : SV_Position;
            float2 uv : TEXCOORD0;
            float4 tint : COLOR0;
        };
        float4 PS_Main(PSIn i) : SV_Target0 {
            return g_tex.SampleLevel(g_samp, i.uv, 0.0) * i.tint;
        }
    "#;

    let (vs_spv, vs_b) =
        compile_hlsl_opt("entry552_stream_vs.hlsl", vs_hlsl, "VS_Main", "vs_6_6", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "entry552_stream_ps.hlsl",
        ps_hlsl,
        "PS_Main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let mut bindings = vs_b.clone();
    bindings.extend(ps_b.clone());

    let mut pso = base_gfx_pso(
        552_210,
        vs_spv,
        ps_spv,
        bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
    );
    pso.vs_inputs = vec![
        ("POSITION".to_string(), 0, 0),
        ("TEXCOORD".to_string(), 0, 1),
    ];
    pso.input_elements = vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "TEXCOORD".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 12,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];
    pso.depth_enable = true;
    pso.depth_write = true;
    pso.depth_func = D3D12_COMPARISON_FUNC_LESS;
    let stream_gfx_psos = [pso];

    let k_cb = binding_kind_code(DxbcBindingKind::ConstantBuffer);
    let k_srv = binding_kind_code(DxbcBindingKind::TextureSrv);
    let k_samp = binding_kind_code(DxbcBindingKind::Sampler);
    let b_cb = find_binding(&vs_b, k_cb, 0, 0);
    let b_tex = find_binding(&ps_b, k_srv, 0, 0);
    let b_samp = find_binding(&ps_b, k_samp, 0, 0);

    let rt_spec = make_tex2d_spec(ID_RT, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true);
    let dsv_spec = make_tex2d_spec(ID_DSV, W, H, 1, DXGI_FORMAT_D32_FLOAT, true, false);
    let rb_spec = make_buffer_spec(ID_RB, RB_BYTES, false, true);

    // Quad A (near, z=0.25): covers NDC x=[-1, 0.25], y=[-0.25, 1] -> top-left (0,0) and center (32,32).
    let vb_a_bytes = pack_stream_quad_vb(-1.0, -0.25, 0.25, 1.0, 0.25, VB_BYTES);
    // Quad B (far, z=0.75): covers NDC x=[-0.25, 1], y=[-1, 0.25] -> center (32,32) and bottom-right (63,63).
    let vb_b_bytes = pack_stream_quad_vb(-0.25, -1.0, 1.0, 0.25, 0.75, VB_BYTES);

    let mut ib_bytes = vec![0u8; IB_BYTES];
    let idx_u16: [u16; 6] = [0, 1, 2, 0, 2, 3];
    for (k, &idx) in idx_u16.iter().enumerate() {
        ib_bytes[k * 2..k * 2 + 2].copy_from_slice(&idx.to_le_bytes());
    }

    let mut frame_ids: Vec<Vec<u64>> = Vec::with_capacity(FRAMES as usize);
    let mut observed_standby_seen = false;
    let mut observed_standby_reused = false;
    let mut steady_tracked_f8 = 0u64;
    let mut steady_resident_f8 = 0u64;
    let mut steady_total_pool_f8 = 0u64;
    let mut steady_tracked_f31 = 0u64;
    let mut steady_resident_f31 = 0u64;
    let mut steady_total_pool_f31 = 0u64;

    for f in 0..FRAMES {
        let base = 552_100_000 + f * 32;
        let vb_a_id = base;
        let vb_a_up = base + 1;
        let ib_a_id = base + 2;
        let ib_a_up = base + 3;
        let cb_a_id = base + 4;
        let tex_a_id = base + 5;
        let tex_a_up = base + 6;

        let vb_b_id = base + 8;
        let vb_b_up = base + 9;
        let ib_b_id = base + 10;
        let ib_b_up = base + 11;
        let cb_b_id = base + 12;
        let tex_b_id = base + 13;
        let tex_b_up = base + 14;

        let col_a: [u8; 4] = [
            ((f * 7 + 40) % 256) as u8,
            ((f * 13 + 120) % 256) as u8,
            ((f * 5 + 190) % 256) as u8,
            255,
        ];
        let col_b: [u8; 4] = [
            ((f * 11 + 200) % 256) as u8,
            ((f * 3 + 60) % 256) as u8,
            ((f * 17 + 30) % 256) as u8,
            255,
        ];
        let clear_u8: [u8; 4] = [
            ((f * 3 + 16) % 200) as u8,
            ((f * 7 + 24) % 200) as u8,
            ((f * 9 + 48) % 200) as u8,
            255,
        ];
        let clear_f32 = [
            clear_u8[0] as f32 / 255.0,
            clear_u8[1] as f32 / 255.0,
            clear_u8[2] as f32 / 255.0,
            1.0,
        ];

        let mut cb_bytes = vec![0u8; CB_BYTES];
        for lane in 0..4usize {
            cb_bytes[lane * 4..lane * 4 + 4].copy_from_slice(&1.0f32.to_le_bytes());
        }
        let tex_a_bytes = pack_rgba8_tex_64(col_a);
        let tex_b_bytes = pack_rgba8_tex_64(col_b);

        let resources = vec![
            rt_spec.clone(),
            dsv_spec.clone(),
            rb_spec.clone(),
            make_buffer_spec(vb_a_id, VB_BYTES as u64, false, false),
            make_buffer_spec(vb_a_up, VB_BYTES as u64, true, false),
            make_buffer_spec(ib_a_id, IB_BYTES as u64, false, false),
            make_buffer_spec(ib_a_up, IB_BYTES as u64, true, false),
            make_buffer_spec(cb_a_id, CB_BYTES as u64, true, false),
            make_tex2d_spec(tex_a_id, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, false),
            make_buffer_spec(tex_a_up, TEX_UP_BYTES as u64, true, false),
            make_buffer_spec(vb_b_id, VB_BYTES as u64, false, false),
            make_buffer_spec(vb_b_up, VB_BYTES as u64, true, false),
            make_buffer_spec(ib_b_id, IB_BYTES as u64, false, false),
            make_buffer_spec(ib_b_up, IB_BYTES as u64, true, false),
            make_buffer_spec(cb_b_id, CB_BYTES as u64, true, false),
            make_tex2d_spec(tex_b_id, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, false),
            make_buffer_spec(tex_b_up, TEX_UP_BYTES as u64, true, false),
        ];

        let uploads = [
            D3d12ExecUploadSlice {
                res_id: vb_a_up,
                offset: 0,
                bytes: &vb_a_bytes,
            },
            D3d12ExecUploadSlice {
                res_id: ib_a_up,
                offset: 0,
                bytes: &ib_bytes,
            },
            D3d12ExecUploadSlice {
                res_id: cb_a_id,
                offset: 0,
                bytes: &cb_bytes,
            },
            D3d12ExecUploadSlice {
                res_id: tex_a_up,
                offset: 0,
                bytes: &tex_a_bytes,
            },
            D3d12ExecUploadSlice {
                res_id: vb_b_up,
                offset: 0,
                bytes: &vb_b_bytes,
            },
            D3d12ExecUploadSlice {
                res_id: ib_b_up,
                offset: 0,
                bytes: &ib_bytes,
            },
            D3d12ExecUploadSlice {
                res_id: cb_b_id,
                offset: 0,
                bytes: &cb_bytes,
            },
            D3d12ExecUploadSlice {
                res_id: tex_b_up,
                offset: 0,
                bytes: &tex_b_bytes,
            },
        ];

        let slots_a = vec![
            ubo_slot(SHADER_STAGE_VERTEX_BIT, b_cb, cb_a_id, CB_BYTES as u64),
            srv_tex2d_slot(
                SHADER_STAGE_PIXEL_BIT,
                b_tex,
                tex_a_id,
                1,
                DXGI_FORMAT_R8G8B8A8_UNORM,
            ),
            sampler_point_slot(SHADER_STAGE_PIXEL_BIT, b_samp),
        ];
        let slots_b = vec![
            ubo_slot(SHADER_STAGE_VERTEX_BIT, b_cb, cb_b_id, CB_BYTES as u64),
            srv_tex2d_slot(
                SHADER_STAGE_PIXEL_BIT,
                b_tex,
                tex_b_id,
                1,
                DXGI_FORMAT_R8G8B8A8_UNORM,
            ),
            sampler_point_slot(SHADER_STAGE_PIXEL_BIT, b_samp),
        ];

        let cmds = vec![
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: vb_a_id,
                dst_offset: 0,
                src_id: vb_a_up,
                src_offset: 0,
                num_bytes: VB_BYTES as u64,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: ib_a_id,
                dst_offset: 0,
                src_id: ib_a_up,
                src_offset: 0,
                num_bytes: IB_BYTES as u64,
            },
            D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: tex_a_id,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: tex_a_up,
                src_offset: 0,
                row_pitch: PITCH,
                width: W,
                height: H,
                depth: 1,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: vb_b_id,
                dst_offset: 0,
                src_id: vb_b_up,
                src_offset: 0,
                num_bytes: VB_BYTES as u64,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: ib_b_id,
                dst_offset: 0,
                src_id: ib_b_up,
                src_offset: 0,
                num_bytes: IB_BYTES as u64,
            },
            D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: tex_b_id,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: tex_b_up,
                src_offset: 0,
                row_pitch: PITCH,
                width: W,
                height: H,
                depth: 1,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: ID_RT,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: clear_f32,
                rects: Vec::new(),
            },
            D3d12ExecCommand::ClearDsv {
                resource_id: ID_DSV,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 1,
                depth: 1.0,
                stencil: 0,
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
                dsv: Some(D3d12ExecRenderTarget::mip(ID_DSV, 0)),
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            // Draw Chunk A (near, z=0.25) first, then Chunk B (far, z=0.75) to prove depth rejects B at center.
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(vb_a_id, 0, 20)],
            },
            D3d12ExecCommand::SetIndexBuffer(Some((ib_a_id, 0, DXGI_FORMAT_R16_UINT))),
            D3d12ExecCommand::DrawIndexedInstanced {
                pso_id: 552_210,
                bindings: slots_a,
                index_count: 6,
                instance_count: 1,
                first_index: 0,
                vertex_offset: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(vb_b_id, 0, 20)],
            },
            D3d12ExecCommand::SetIndexBuffer(Some((ib_b_id, 0, DXGI_FORMAT_R16_UINT))),
            D3d12ExecCommand::DrawIndexedInstanced {
                pso_id: 552_210,
                bindings: slots_b,
                index_count: 6,
                instance_count: 1,
                first_index: 0,
                vertex_offset: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: ID_RB,
                dst_offset: 0,
                row_pitch: PITCH,
                width: W,
                height: H,
                src_tex_id: ID_RT,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let (rec_before, _) = exec.recycled_slab_stats();
        if rec_before > 0 {
            observed_standby_seen = true;
        }

        let res = exec
            .execute_batch_on_queue_slices(
                D3D12_QUEUE_DIRECT,
                &resources,
                &uploads,
                &[],
                if f == 0 { &stream_gfx_psos } else { &[] },
                &[],
                &cmds,
                &[],
                &[],
                false,
                None,
            )
            .unwrap_or_else(|e| panic!("streaming frame {f} submit failed: {e:?}"));

        let (rec_after, _) = exec.recycled_slab_stats();
        if rec_before > 0 && rec_after < rec_before {
            observed_standby_reused = true;
        }

        // Destroy chunks from 4 frames earlier while frame `f` is in flight so deferred
        // retirement is genuinely exercised.
        if f >= WINDOW {
            let old_idx = (f - WINDOW) as usize;
            for old_id in frame_ids[old_idx].drain(..) {
                exec.destroy_resource(old_id);
            }
        }

        if let Some(tv) = res.submitted_timeline_val {
            exec.wait_queue_timeline(res.submitted_queue_slot, tv)
                .unwrap_or_else(|e| panic!("wait frame {f} timeline failed: {e:?}"));
        }

        let rb = exec
            .readback_buffer_slice_nowait(ID_RB, 0, RB_BYTES as usize)
            .unwrap_or_else(|e| panic!("readback frame {f} failed: {e:?}"));

        let px_tl = read_rgba8_pixel(&rb, PITCH as usize, 0, 0);
        let px_tr = read_rgba8_pixel(&rb, PITCH as usize, (W - 1) as usize, 0);
        let px_bl = read_rgba8_pixel(&rb, PITCH as usize, 0, (H - 1) as usize);
        let px_br = read_rgba8_pixel(&rb, PITCH as usize, (W - 1) as usize, (H - 1) as usize);
        let px_ctr = read_rgba8_pixel(&rb, PITCH as usize, (W / 2) as usize, (H / 2) as usize);

        assert_eq!(px_tl, col_a, "{} frame {f} top-left", caps.name);
        assert_eq!(
            px_ctr, col_a,
            "{} frame {f} center (depth winner)",
            caps.name
        );
        assert_eq!(px_br, col_b, "{} frame {f} bottom-right", caps.name);
        assert_eq!(px_tr, clear_u8, "{} frame {f} top-right clear", caps.name);
        assert_eq!(px_bl, clear_u8, "{} frame {f} bottom-left clear", caps.name);

        exec.retire_completed();

        let (rec_cnt, rec_bytes) = exec.recycled_slab_stats();
        if rec_cnt > 0 {
            observed_standby_seen = true;
        }
        let ring = exec.ring_retirement_stats();
        let tracked = exec.tracked_allocated_bytes();

        if matches!(f, 4 | 8 | 12 | 16 | 20 | 24 | 28 | 31) {
            eprintln!(
                "[entry552::streaming32] `{}` f={f:02}: tracked={tracked} active_slabs={} resident={} recycled=({rec_cnt},{rec_bytes}) pending_res={} pending_slabs={}",
                caps.name,
                ring.active_slab_count,
                ring.resident_slab_bytes,
                ring.pending_res_destroys,
                ring.pending_slab_retires
            );
        }

        if f == 8 {
            steady_tracked_f8 = tracked;
            steady_resident_f8 = ring.resident_slab_bytes;
            steady_total_pool_f8 = ring.resident_slab_bytes.saturating_add(rec_bytes);
        }
        if f == 31 {
            steady_tracked_f31 = tracked;
            steady_resident_f31 = ring.resident_slab_bytes;
            steady_total_pool_f31 = ring.resident_slab_bytes.saturating_add(rec_bytes);
        }

        frame_ids.push(vec![
            vb_a_id, vb_a_up, ib_a_id, ib_a_up, cb_a_id, tex_a_id, tex_a_up, vb_b_id, vb_b_up,
            ib_b_id, ib_b_up, cb_b_id, tex_b_id, tex_b_up,
        ]);

        // Mid-stream zone unload at frame 15: drain the 4 live frames so emptied
        // slabs park in standby, then frames 16..=31 pop and reuse them directly.
        if f == 15 {
            for zone_ids in frame_ids.iter_mut().take(16).skip(12) {
                for old_id in zone_ids.drain(..) {
                    exec.destroy_resource(old_id);
                }
            }
            exec.retire_completed();
            let (sby_cnt, sby_bytes) = exec.recycled_slab_stats();
            eprintln!(
                "[entry552::streaming32] `{}` zone unload after f=15: recycled=({sby_cnt},{sby_bytes}) tracked={}",
                caps.name,
                exec.tracked_allocated_bytes()
            );
            if sby_cnt > 0 {
                assert!(sby_bytes > 0);
                observed_standby_seen = true;
            }
        }
    }

    assert!(
        observed_standby_seen,
        "{} expected standby slabs to appear during 32-frame streaming",
        caps.name
    );
    assert!(
        observed_standby_reused,
        "{} expected standby slabs to be reused during 32-frame streaming",
        caps.name
    );
    assert_eq!(
        steady_tracked_f31, steady_tracked_f8,
        "{} expected 0 bytes steady-state tracked VRAM growth between f=8 ({steady_tracked_f8}) and f=31 ({steady_tracked_f31})",
        caps.name
    );
    assert!(
        steady_resident_f31 <= steady_resident_f8,
        "{} expected 0 bytes steady-state resident slab growth between f=8 ({steady_resident_f8}) and f=31 ({steady_resident_f31})",
        caps.name
    );
    assert!(
        steady_total_pool_f31 <= steady_total_pool_f8,
        "{} expected 0 bytes steady-state total slab pool growth between f=8 ({steady_total_pool_f8}) and f=31 ({steady_total_pool_f31})",
        caps.name
    );

    let mut remaining_ids = vec![ID_RT, ID_DSV, ID_RB];
    for mut v in frame_ids {
        remaining_ids.append(&mut v);
    }

    eprintln!(
        "[entry552::streaming32] PASS on `{}`: 32 frames verified, f8==f31 tracked={} resident=({}->{}) pool=({}->{}) standby_reused={observed_standby_reused}",
        caps.name,
        steady_tracked_f31,
        steady_resident_f8,
        steady_resident_f31,
        steady_total_pool_f8,
        steady_total_pool_f31
    );

    assert_zero_leaks(&mut exec, &remaining_ids, true);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: D24S8 & D32S8 selective clears + D32S8 depth SRV via DXGI 21
// ============================================================================

#[test]
fn entry552_d24s8_and_d32s8_selective_clear_and_depth_srv_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("d24s8_d32s8_views") else {
        return;
    };

    const W: u32 = 16;
    const H: u32 = 16;
    const PITCH: u32 = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    const RB_BYTES: u64 = (PITCH * H) as u64;

    // Shared fullscreen/subrect triangle VS driven by constant buffer rect + depth + color.
    let vs_hlsl = r#"
        cbuffer DrawCB : register(b0) {
            float4 g_rect;  // (x0, y0, x1, y1) in NDC
            float4 g_color; // (r, g, b, a)
            float4 g_misc;  // (z, 0, 0, 0)
        };
        struct VSOut {
            float4 pos : SV_Position;
            float4 color : COLOR0;
        };
        VSOut VS_Main(uint vid : SV_VertexID) {
            float2 corners[6] = {
                float2(g_rect.x, g_rect.y),
                float2(g_rect.z, g_rect.y),
                float2(g_rect.z, g_rect.w),
                float2(g_rect.x, g_rect.y),
                float2(g_rect.z, g_rect.w),
                float2(g_rect.x, g_rect.w),
            };
            VSOut o;
            o.pos = float4(corners[vid], g_misc.x, 1.0);
            o.color = g_color;
            return o;
        }
    "#;
    let ps_hlsl = r#"
        struct PSIn {
            float4 pos : SV_Position;
            float4 color : COLOR0;
        };
        float4 PS_Main(PSIn i) : SV_Target0 {
            return i.color;
        }
    "#;
    let (vs_spv, vs_b) = compile_hlsl_opt("entry552_ds_vs.hlsl", vs_hlsl, "VS_Main", "vs_6_6", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "entry552_ds_ps.hlsl",
        ps_hlsl,
        "PS_Main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let mut ds_bindings = vs_b.clone();
    ds_bindings.extend(ps_b.clone());
    let k_cb = binding_kind_code(DxbcBindingKind::ConstantBuffer);
    let b_cb = find_binding(&vs_b, k_cb, 0, 0);

    let mut all_ids = Vec::new();
    let mut cbs_to_upload: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut next_cb_id = 552_350_000u64;
    let mut alloc_cb = |rect: [f32; 4], color: [f32; 4], z: f32| -> u64 {
        let id = next_cb_id;
        next_cb_id += 1;
        let mut bytes = vec![0u8; 256];
        for (i, v) in rect.iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in color.iter().enumerate() {
            bytes[16 + i * 4..20 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        bytes[32..36].copy_from_slice(&z.to_le_bytes());
        all_ids.push(id);
        cbs_to_upload.push((id, bytes));
        id
    };

    // Rects in NDC (D3D12 Y-up -> pixel row 0 is top y=+1, bottom is y=-1).
    let rect_full = [-1.0, -1.0, 1.0, 1.0];
    let rect_left = [-1.0, -1.0, 0.0, 1.0];
    let rect_top = [-1.0, 0.0, 1.0, 1.0];
    let rect_bot = [-1.0, -1.0, 1.0, 0.0];
    let rect_q0_tl = [-1.0, 0.0, 0.0, 1.0];
    let rect_q1_tr = [0.0, 0.0, 1.0, 1.0];
    let rect_q2_bl = [-1.0, -1.0, 0.0, 0.0];
    let rect_q3_br = [0.0, -1.0, 1.0, 0.0];

    let cb_s1_write = alloc_cb(rect_left, [1.0, 1.0, 0.0, 1.0], 0.15);
    let cb_s1_probe = alloc_cb(rect_full, [0.0, 0.0, 1.0, 1.0], 0.20);
    let cb_s2_red = alloc_cb(rect_full, [1.0, 0.0, 0.0, 1.0], 0.50);
    let cb_s2_green = alloc_cb(rect_full, [0.0, 1.0, 0.0, 1.0], 0.50);
    let cb_s2_bad = alloc_cb(rect_full, [1.0, 0.0, 1.0, 1.0], 0.50);
    let cb_s3_top = alloc_cb(rect_top, [0.2, 0.2, 0.2, 1.0], 0.30);
    let cb_s3_bot = alloc_cb(rect_bot, [0.4, 0.4, 0.4, 1.0], 0.70);
    let cb_s3_cyan = alloc_cb(rect_full, [0.0, 1.0, 1.0, 1.0], 0.50);
    let cb_s3_bad = alloc_cb(rect_full, [1.0, 0.5, 0.0, 1.0], 0.50);
    let cb_s4_probe_tl = alloc_cb(rect_full, [1.0, 1.0, 1.0, 1.0], 0.80);
    let cb_s4_probe_tr = alloc_cb(rect_full, [0.0, 1.0, 0.0, 1.0], 0.20);
    let cb_s4_probe_bl = alloc_cb(rect_bot, [0.0, 0.0, 1.0, 1.0], 0.60);
    let cb_s5_merge_ok = alloc_cb(rect_full, [0.0, 1.0, 1.0, 1.0], 0.55);
    let cb_s5_merge_hi = alloc_cb(rect_full, [1.0, 0.0, 0.0, 1.0], 0.70);

    let cb_q0 = alloc_cb(rect_q0_tl, [1.0, 0.0, 0.0, 1.0], 0.125);
    let cb_q1 = alloc_cb(rect_q1_tr, [0.0, 1.0, 0.0, 1.0], 0.375);
    let cb_q2 = alloc_cb(rect_q2_bl, [0.0, 0.0, 1.0, 1.0], 0.625);
    let cb_q3 = alloc_cb(rect_q3_br, [1.0, 1.0, 0.0, 1.0], 0.875);

    let draw_cb = |pso_id: u64, cb_id: u64| D3d12ExecCommand::DrawInstanced {
        pso_id,
        bindings: vec![ubo_slot(SHADER_STAGE_VERTEX_BIT, b_cb, cb_id, 256)],
        vertex_count: 6,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    };

    let stencil_replace = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_REPLACE,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    };
    let stencil_equal = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_EQUAL,
    };

    // Part A: Selective ClearDepthStencilView on BOTH D24_UNORM_S8_UINT (45) and D32_FLOAT_S8X24_UINT (20).
    for (idx, (dsv_fmt, fmt_name)) in [
        (DXGI_FORMAT_D24_UNORM_S8_UINT, "D24_UNORM_S8_UINT"),
        (DXGI_FORMAT_D32_FLOAT_S8X24_UINT, "D32_FLOAT_S8X24_UINT"),
    ]
    .into_iter()
    .enumerate()
    {
        let pso_base = 552_300 + (idx as u64) * 10;
        let res_base = 552_310_000 + (idx as u64) * 100;

        let mut pso_write_ds = base_gfx_pso(
            pso_base,
            vs_spv.clone(),
            ps_spv.clone(),
            ds_bindings.clone(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            dsv_fmt,
        );
        pso_write_ds.depth_enable = true;
        pso_write_ds.depth_write = true;
        pso_write_ds.depth_func = D3D12_COMPARISON_FUNC_LESS;
        pso_write_ds.stencil_enable = true;
        pso_write_ds.front_stencil = stencil_replace;
        pso_write_ds.back_stencil = stencil_replace;

        let mut pso_probe = base_gfx_pso(
            pso_base + 1,
            vs_spv.clone(),
            ps_spv.clone(),
            ds_bindings.clone(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            dsv_fmt,
        );
        pso_probe.depth_enable = true;
        pso_probe.depth_write = false;
        pso_probe.depth_func = D3D12_COMPARISON_FUNC_LESS;
        pso_probe.stencil_enable = true;
        pso_probe.stencil_write_mask = 0;
        pso_probe.front_stencil = stencil_equal;
        pso_probe.back_stencil = stencil_equal;

        let mut pso_depth_only = base_gfx_pso(
            pso_base + 2,
            vs_spv.clone(),
            ps_spv.clone(),
            ds_bindings.clone(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            dsv_fmt,
        );
        pso_depth_only.depth_enable = true;
        pso_depth_only.depth_write = true;
        pso_depth_only.depth_func = D3D12_COMPARISON_FUNC_ALWAYS;
        let part_a_psos = [pso_write_ds, pso_probe, pso_depth_only];

        let rt_id = res_base;
        let dsv_id = res_base + 1;
        let rb_s1 = res_base + 2;
        let rb_s2 = res_base + 3;
        let rb_s3 = res_base + 4;
        let rb_s4 = res_base + 5;
        let rb_s5 = res_base + 6;
        all_ids.extend_from_slice(&[rt_id, dsv_id, rb_s1, rb_s2, rb_s3, rb_s4, rb_s5]);

        let mut resources = vec![
            make_tex2d_spec(rt_id, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
            make_tex2d_spec(dsv_id, W, H, 1, dsv_fmt, true, false),
            make_buffer_spec(rb_s1, RB_BYTES, false, true),
            make_buffer_spec(rb_s2, RB_BYTES, false, true),
            make_buffer_spec(rb_s3, RB_BYTES, false, true),
            make_buffer_spec(rb_s4, RB_BYTES, false, true),
            make_buffer_spec(rb_s5, RB_BYTES, false, true),
        ];
        let mut uploads = Vec::new();
        if idx == 0 {
            for (cb_id, bytes) in &cbs_to_upload {
                resources.push(make_buffer_spec(*cb_id, 256, true, false));
                uploads.push(D3d12ExecUploadSlice {
                    res_id: *cb_id,
                    offset: 0,
                    bytes,
                });
            }
        }

        let rt = D3d12ExecRenderTarget::mip(rt_id, 0);
        let dsv = D3d12ExecRenderTarget::mip(dsv_id, 0);
        let copy_rt = |dst_buf_id: u64| D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: rt_id,
            src_mip: 0,
            src_array_slice: 0,
        };
        let clear_rt_black = D3d12ExecCommand::ClearRtv {
            resource_id: rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        };
        let bind_rt_ds = D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![rt],
            dsv: Some(dsv),
        };

        let cmds = vec![
            // Stage 1: Clear D+S (0.25, 0x3A), write left half (z=0.15, stencil=0x5C), probe z=0.20 & s=0x3A -> right half blue.
            clear_rt_black.clone(),
            D3d12ExecCommand::ClearDsv {
                resource_id: dsv_id,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 3,
                depth: 0.25,
                stencil: 0x3A,
                rects: Vec::new(),
            },
            bind_rt_ds.clone(),
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetStencilRef(0x5C),
            draw_cb(pso_base, cb_s1_write),
            D3d12ExecCommand::SetStencilRef(0x3A),
            draw_cb(pso_base + 1, cb_s1_probe),
            copy_rt(rb_s1),
            // Stage 2: Full-target DEPTH-ONLY clear (0.80, ignored stencil 0xEE). Stencil 0x5C/0x3A MUST survive!
            clear_rt_black.clone(),
            D3d12ExecCommand::ClearDsv {
                resource_id: dsv_id,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 1,
                depth: 0.80,
                stencil: 0xEE,
                rects: Vec::new(),
            },
            bind_rt_ds.clone(),
            D3d12ExecCommand::SetStencilRef(0x5C),
            draw_cb(pso_base + 1, cb_s2_red),
            D3d12ExecCommand::SetStencilRef(0x3A),
            draw_cb(pso_base + 1, cb_s2_green),
            D3d12ExecCommand::SetStencilRef(0xEE),
            draw_cb(pso_base + 1, cb_s2_bad),
            copy_rt(rb_s2),
            // Stage 3: Write top z=0.30, bottom z=0.70, then full-target STENCIL-ONLY clear (0x77, ignored depth 0.05).
            clear_rt_black.clone(),
            bind_rt_ds.clone(),
            draw_cb(pso_base + 2, cb_s3_top),
            draw_cb(pso_base + 2, cb_s3_bot),
            clear_rt_black.clone(),
            D3d12ExecCommand::ClearDsv {
                resource_id: dsv_id,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 2,
                depth: 0.05,
                stencil: 0x77,
                rects: Vec::new(),
            },
            bind_rt_ds.clone(),
            D3d12ExecCommand::SetStencilRef(0x77),
            draw_cb(pso_base + 1, cb_s3_cyan),
            D3d12ExecCommand::SetStencilRef(0x5C),
            draw_cb(pso_base + 1, cb_s3_bad),
            copy_rt(rb_s3),
            // Stage 4: Partial-rect selective clears.
            // TL [0..8, 0..8] depth-only to 0.95 (keeps stencil 0x77).
            // TR [8..16, 0..8] stencil-only to 0x99 (keeps depth 0.30).
            // BL [0..8, 8..16] stays depth 0.70, stencil 0x77.
            clear_rt_black.clone(),
            D3d12ExecCommand::ClearDsv {
                resource_id: dsv_id,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 1,
                depth: 0.95,
                stencil: 0x11,
                rects: vec![[0, 0, 8, 8]],
            },
            D3d12ExecCommand::ClearDsv {
                resource_id: dsv_id,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 2,
                depth: 0.02,
                stencil: 0x99,
                rects: vec![[8, 0, 16, 8]],
            },
            bind_rt_ds.clone(),
            D3d12ExecCommand::SetStencilRef(0x77),
            draw_cb(pso_base + 1, cb_s4_probe_tl), // z=0.80, s=0x77 -> only TL (d=0.95) turns white
            D3d12ExecCommand::SetStencilRef(0x99),
            draw_cb(pso_base + 1, cb_s4_probe_tr), // z=0.20, s=0x99 -> only TR (d=0.30) turns lime
            D3d12ExecCommand::SetStencilRef(0x77),
            draw_cb(pso_base + 1, cb_s4_probe_bl), // z=0.60, s=0x77 -> BL (d=0.70) & TL turn azure
            copy_rt(rb_s4),
            // Stage 5: Pending clear merge: depth-only (0.625) immediately followed by stencil-only (0x42).
            clear_rt_black,
            D3d12ExecCommand::ClearDsv {
                resource_id: dsv_id,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 1,
                depth: 0.625,
                stencil: 0xAA,
                rects: Vec::new(),
            },
            D3d12ExecCommand::ClearDsv {
                resource_id: dsv_id,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 2,
                depth: 0.10,
                stencil: 0x42,
                rects: Vec::new(),
            },
            bind_rt_ds,
            D3d12ExecCommand::SetStencilRef(0x42),
            draw_cb(pso_base + 1, cb_s5_merge_ok), // z=0.55 < 0.625 & s=0x42 -> full spring green
            draw_cb(pso_base + 1, cb_s5_merge_hi), // z=0.70 > 0.625 -> must NOT overwrite!
            copy_rt(rb_s5),
        ];

        let readback_reqs = [
            (rb_s1, RB_BYTES as usize),
            (rb_s2, RB_BYTES as usize),
            (rb_s3, RB_BYTES as usize),
            (rb_s4, RB_BYTES as usize),
            (rb_s5, RB_BYTES as usize),
        ];
        let res = exec
            .execute_batch_on_queue_slices(
                D3D12_QUEUE_DIRECT,
                &resources,
                &uploads,
                &readback_reqs,
                &part_a_psos,
                &[],
                &cmds,
                &[],
                &[],
                true,
                None,
            )
            .unwrap_or_else(|e| panic!("{fmt_name} selective clear batch failed: {e:?}"));

        let p = PITCH as usize;
        let s1 = find_rb(&res.readback_buffers, rb_s1);
        assert_eq!(
            read_rgba8_pixel(s1, p, 3, 8),
            [255, 255, 0, 255],
            "{fmt_name} S1 left"
        );
        assert_eq!(
            read_rgba8_pixel(s1, p, 12, 8),
            [0, 0, 255, 255],
            "{fmt_name} S1 right"
        );

        let s2 = find_rb(&res.readback_buffers, rb_s2);
        assert_eq!(
            read_rgba8_pixel(s2, p, 3, 8),
            [255, 0, 0, 255],
            "{fmt_name} S2 left stencil kept"
        );
        assert_eq!(
            read_rgba8_pixel(s2, p, 12, 8),
            [0, 255, 0, 255],
            "{fmt_name} S2 right stencil kept"
        );

        let s3 = find_rb(&res.readback_buffers, rb_s3);
        assert_eq!(
            read_rgba8_pixel(s3, p, 8, 3),
            [0, 0, 0, 255],
            "{fmt_name} S3 top depth kept"
        );
        assert_eq!(
            read_rgba8_pixel(s3, p, 8, 12),
            [0, 255, 255, 255],
            "{fmt_name} S3 bot depth kept + stencil updated"
        );

        let s4 = find_rb(&res.readback_buffers, rb_s4);
        assert_eq!(
            read_rgba8_pixel(s4, p, 3, 3),
            [255, 255, 255, 255],
            "{fmt_name} S4 TL (d=0.95, s=0x77)"
        );
        assert_eq!(
            read_rgba8_pixel(s4, p, 12, 3),
            [0, 255, 0, 255],
            "{fmt_name} S4 TR (d=0.30, s=0x99)"
        );
        assert_eq!(
            read_rgba8_pixel(s4, p, 3, 12),
            [0, 0, 255, 255],
            "{fmt_name} S4 BL (d=0.70, s=0x77)"
        );
        assert_eq!(
            read_rgba8_pixel(s4, p, 12, 12),
            [0, 0, 255, 255],
            "{fmt_name} S4 BR (d=0.70, s=0x77)"
        );

        let s5 = find_rb(&res.readback_buffers, rb_s5);
        assert_eq!(
            read_rgba8_pixel(s5, p, 8, 8),
            [0, 255, 255, 255],
            "{fmt_name} S5 merged depth+stencil clear"
        );

        eprintln!(
            "[entry552::ds_selective] PASS on `{}` format={fmt_name}",
            caps.name
        );
    }

    // Part B: Transition D32_FLOAT_S8X24_UINT (DXGI 20) to SHADER_RESOURCE and sample
    // depth aspect via R32_FLOAT_X8X24_TYPELESS (DXGI 21) in BOTH ps_6_6 and cs_6_6.
    let ps_depth_hlsl = r#"
        Texture2D<float> g_depth : register(t0);
        SamplerState g_samp : register(s0);
        float4 PS_Depth(float4 pos : SV_Position) : SV_Target0 {
            float2 uv = pos.xy / 16.0;
            float d = g_depth.SampleLevel(g_samp, uv, 0.0);
            return float4(d, 0.0, 0.0, 1.0);
        }
    "#;
    let cs_depth_hlsl = r#"
        Texture2D<float> g_depth : register(t0);
        SamplerState g_samp : register(s0);
        RWStructuredBuffer<float> g_out : register(u0);
        [numthreads(4, 1, 1)]
        void CS_Depth(uint tid : SV_DispatchThreadID) {
            float2 uvs[4] = {
                float2(0.25, 0.25),
                float2(0.75, 0.25),
                float2(0.25, 0.75),
                float2(0.75, 0.75),
            };
            int3 coords[4] = {
                int3(4, 4, 0),
                int3(12, 4, 0),
                int3(4, 12, 0),
                int3(12, 12, 0),
            };
            g_out[tid] = g_depth.SampleLevel(g_samp, uvs[tid], 0.0);
            g_out[tid + 4u] = g_depth.Load(coords[tid]);
        }
    "#;
    let (ps_d_spv, ps_d_b) = compile_hlsl_opt(
        "entry552_depth_srv_ps.hlsl",
        ps_depth_hlsl,
        "PS_Depth",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (cs_d_spv, cs_d_b) = compile_hlsl_opt(
        "entry552_depth_srv_cs.hlsl",
        cs_depth_hlsl,
        "CS_Depth",
        "cs_6_6",
        0,
    );

    let mut pso_d_write = base_gfx_pso(
        552_330,
        vs_spv.clone(),
        ps_spv.clone(),
        ds_bindings.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
    );
    pso_d_write.depth_enable = true;
    pso_d_write.depth_write = true;
    pso_d_write.depth_func = D3D12_COMPARISON_FUNC_ALWAYS;

    let mut srv_ps_bindings = vs_b.clone();
    srv_ps_bindings.extend(ps_d_b.clone());
    let pso_d_sample = base_gfx_pso(
        552_331,
        vs_spv,
        ps_d_spv,
        srv_ps_bindings,
        DXGI_FORMAT_R32_FLOAT,
        0,
    );
    let part_b_gfx_psos = [pso_d_write, pso_d_sample];
    let part_b_cmp_psos = [D3d12ExecComputePsoSpec {
        id: 552_332,
        cs_spirv: cs_d_spv,
        bindings: cs_d_b.clone(),
    }];

    let k_srv_tex = binding_kind_code(DxbcBindingKind::TextureSrv);
    let k_samp = binding_kind_code(DxbcBindingKind::Sampler);
    let k_uav_buf = binding_kind_code(DxbcBindingKind::StructuredUav);

    const ID_DSV32_SRV: u64 = 552_320_000;
    const ID_DUMMY_RT: u64 = 552_320_001;
    const ID_OUT_RT_F32: u64 = 552_320_002;
    const ID_RB_PS_DEPTH: u64 = 552_320_003;
    const ID_CS_DEPTH_OUT: u64 = 552_320_004;
    all_ids.extend_from_slice(&[
        ID_DSV32_SRV,
        ID_DUMMY_RT,
        ID_OUT_RT_F32,
        ID_RB_PS_DEPTH,
        ID_CS_DEPTH_OUT,
    ]);

    let resources = vec![
        make_tex2d_spec(
            ID_DSV32_SRV,
            W,
            H,
            1,
            DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
            true,
            false,
        ),
        make_tex2d_spec(
            ID_DUMMY_RT,
            W,
            H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(ID_OUT_RT_F32, W, H, 1, DXGI_FORMAT_R32_FLOAT, false, true),
        make_buffer_spec(ID_RB_PS_DEPTH, RB_BYTES, false, true),
        make_buffer_spec(ID_CS_DEPTH_OUT, 32, false, true),
    ];

    let ps_slots = vec![
        ubo_slot(SHADER_STAGE_VERTEX_BIT, b_cb, cb_s1_probe, 256),
        srv_tex2d_slot(
            SHADER_STAGE_PIXEL_BIT,
            find_binding(&ps_d_b, k_srv_tex, 0, 0),
            ID_DSV32_SRV,
            1,
            DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        ),
        sampler_point_slot(SHADER_STAGE_PIXEL_BIT, find_binding(&ps_d_b, k_samp, 0, 0)),
    ];
    let cs_slots = vec![
        srv_tex2d_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_d_b, k_srv_tex, 0, 0),
            ID_DSV32_SRV,
            1,
            DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        ),
        sampler_point_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_d_b, k_samp, 0, 0),
        ),
        uav_buf_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_d_b, k_uav_buf, 0, 0),
            ID_CS_DEPTH_OUT,
            32,
        ),
    ];

    let cmds = vec![
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_DSV32_SRV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 3,
            depth: 0.0,
            stencil: 0xAB,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_DUMMY_RT, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(ID_DSV32_SRV, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        draw_cb(552_330, cb_q0),
        draw_cb(552_330, cb_q1),
        draw_cb(552_330, cb_q2),
        draw_cb(552_330, cb_q3),
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_DSV32_SRV,
            before: D3D12_RESOURCE_STATE_DEPTH_WRITE,
            after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        },
        // Sample depth SRV via R32_FLOAT_X8X24_TYPELESS in ps_6_6.
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_OUT_RT_F32, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 552_331,
            bindings: ps_slots,
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_PS_DEPTH,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: ID_OUT_RT_F32,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Sample depth SRV via R32_FLOAT_X8X24_TYPELESS in cs_6_6 (SampleLevel + Load).
        D3d12ExecCommand::Dispatch {
            pso_id: 552_332,
            bindings: cs_slots,
            x: 1,
            y: 1,
            z: 1,
        },
    ];

    let res = exec
        .execute_batch_on_queue_slices(
            D3D12_QUEUE_DIRECT,
            &resources,
            &[],
            &[(ID_RB_PS_DEPTH, RB_BYTES as usize), (ID_CS_DEPTH_OUT, 32)],
            &part_b_gfx_psos,
            &part_b_cmp_psos,
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("D32S8 depth SRV sampling batch failed");

    let expected_q = [0.125f32, 0.375, 0.625, 0.875];
    let ps_rb = find_rb(&res.readback_buffers, ID_RB_PS_DEPTH);
    let sample_f32 = |x: usize, y: usize| -> f32 {
        let o = y * (PITCH as usize) + x * 4;
        f32::from_le_bytes([ps_rb[o], ps_rb[o + 1], ps_rb[o + 2], ps_rb[o + 3]])
    };
    let ps_got = [
        sample_f32(4, 4),
        sample_f32(12, 4),
        sample_f32(4, 12),
        sample_f32(12, 12),
    ];
    let cs_got = bytes_to_f32_vec(find_rb(&res.readback_buffers, ID_CS_DEPTH_OUT));
    assert_eq!(cs_got.len(), 8);

    for q in 0..4 {
        assert!(
            (ps_got[q] - expected_q[q]).abs() <= 1e-4,
            "{} ps_6_6 D32S8 depth SRV q={q}: got={} exp={}",
            caps.name,
            ps_got[q],
            expected_q[q]
        );
        assert!(
            (cs_got[q] - expected_q[q]).abs() <= 1e-4,
            "{} cs_6_6 D32S8 SampleLevel q={q}: got={} exp={}",
            caps.name,
            cs_got[q],
            expected_q[q]
        );
        assert!(
            (cs_got[q + 4] - expected_q[q]).abs() <= 1e-4,
            "{} cs_6_6 D32S8 Load q={q}: got={} exp={}",
            caps.name,
            cs_got[q + 4],
            expected_q[q]
        );
    }

    eprintln!(
        "[entry552::d32s8_depth_srv] PASS on `{}`: ps={ps_got:?} cs_sample={:?} cs_load={:?}",
        caps.name,
        &cs_got[0..4],
        &cs_got[4..8]
    );

    assert_zero_leaks(&mut exec, &all_ids, true);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
