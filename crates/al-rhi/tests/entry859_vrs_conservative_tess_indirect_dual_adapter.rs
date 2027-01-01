//! Entry #859: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84 & #82):
//!
//! 1. **Variable Rate Shading Tier 1 + Tier 2 Shading-Rate Image
//!    (`entry859_vrs_tier1_and_tier2_shading_rate_image_dual_adapter`):**
//!    - Renders a `64x64` gradient + 1-pixel checkerboard scene through real HLSL (`vs_5_0` +
//!      `ps_5_0`) compiled to validated SPIR-V 1.5 across three passes:
//!      - Pass A: Tier-1 per-draw VRS `1x1` (exact `4096/4096` pixel parity vs CPU reference and
//!        100% 1-pixel checkerboard contrast).
//!      - Pass B: Tier-1 per-draw VRS `2x2` (on VRS-capable hardware such as RTX 4060 Ti,
//!        verifies 100% uniform `2x2` coarse shading quads with preserved macro gradient; on
//!        fallback adapters without `VK_KHR_fragment_shading_rate`, verifies graceful fallback).
//!      - Pass C: Tier-2 `R8_UINT` shading-rate image (`SetShadingRateImage` + `OVERRIDE`
//!        combiner) with left half `1x1` (`0x00`) and right half `2x2` (`0x05`), sized dynamically
//!        from `fragment_shading_rate_attachment_texel_size_limits()`. Verifies fine `1x1`
//!        checkerboard on the left half and coarse `2x2` quads on the right half on attachment-VRS
//!        hardware, plus clean fallback and strict zero-leak teardown on both adapters.
//!
//! 2. **Hardware Tessellation (`VS -> HS -> DS -> PS`) + Heightfield Displacement + Depth Test
//!    (`entry859_hardware_tessellation_displacement_depth_dual_adapter`):**
//!    - Renders a flat occluder plane at `z = 0.50` into `64x64` `R8G8B8A8_UNORM` + `D32_FLOAT`,
//!      followed by a 4-control-point quad patch (`D3D_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST`)
//!      subdivided `8x8` in the Hull Shader (`OutputVertices 4`) and displaced along `z` by an
//!      analytic parabolic dome heightfield (`z = 0.75 - 0.50 * h`) in the Domain Shader (`Quads`,
//!      `SpacingEqual`, `VertexOrderCcw`).
//!    - Verifies silhouette/interior coverage (dome peak pokes through `z = 0.50`, outer skirt is
//!      depth-occluded), depth ordering, CPU-reference pixel parity across `4096/4096` pixels, and
//!      strict zero-leak teardown on both RTX 4060 Ti and Lavapipe.
//!
//! 3. **Conservative Rasterization + Multi-Draw `ExecuteIndirect` + Teardown Soak
//!    (`entry859_conservative_raster_multi_draw_indirect_teardown_soak_dual_adapter`):**
//!    - Part A: Sub-pixel triangle inside pixel `(20, 20)` that misses pixel center `(20.5, 20.5)`.
//!      Verifies standard rasterization leaves `(20, 20)` uncovered while `OVERESTIMATE`
//!      conservative rasterization covers `(20, 20)` on capable adapters (both RTX 4060 Ti and
//!      Lavapipe).
//!    - Part B: Multi-draw `ExecuteIndirect` (`SetRootConstants` + `DrawIndexedInstanced`, 6
//!      records with `count_buf_id` clamped to `4`), verifying 4 distinct colored tiles and 2
//!      untouched clamped tiles.
//!    - Part C: Rapid create/submit/destroy lifecycle soak plus placed-heap deferred resource
//!      teardown regression test (Issue #82 `D3d12VkExecutor::drop` order), verifying zero Vulkan
//!      errors, zero dangling handles, and strict zero-leak teardown.

use al_rhi::d3d12_vk_exec::{
    d3d12_shading_rate_combiner_to_vk, d3d12_shading_rate_to_vk_extent,
    resolve_tessellation_patch_control_points, D3d12ExecBoundSlot, D3d12ExecCommand,
    D3d12ExecConservativeRasterMode, D3d12ExecGraphicsPsoSpec, D3d12ExecHeapSpec,
    D3d12ExecIndirectArg, D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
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
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R16_UINT: u32 = 57;
const DXGI_FORMAT_R8_UINT: u32 = 62;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST: u32 = 36;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;

const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;
const D3D12_RESOURCE_STATE_SHADING_RATE_SOURCE: u32 = 0x0100_0000;

const IMG_W: u32 = 64;
const IMG_H: u32 = 64;

struct AdapterCaps {
    device_name: String,
    vendor_id: u32,
    device_id: u32,
    has_fsr: bool,
    has_fsr_att: bool,
    has_fsr_nt: bool,
    fsr_max: [u32; 2],
    fsr_texel_limits: ([u32; 2], [u32; 2], u32),
    has_tess: bool,
    max_patch: u32,
    has_cons: bool,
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
    let dir = std::env::temp_dir().join(format!("al_entry859_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry859 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        vendor_id: info.vendor_id,
        device_id: info.device_id,
        has_fsr: vk_dev.supports_fragment_shading_rate(),
        has_fsr_att: vk_dev.supports_fragment_shading_rate_attachment(),
        has_fsr_nt: vk_dev.supports_fragment_shading_rate_non_trivial_combiners(),
        fsr_max: info.fragment_shading_rate_max_size,
        fsr_texel_limits: vk_dev.fragment_shading_rate_attachment_texel_size_limits(),
        has_tess: vk_dev.supports_tessellation_shader(),
        max_patch: vk_dev.max_tessellation_patch_size(),
        has_cons: vk_dev.supports_conservative_rasterization(),
    };
    eprintln!(
        "[entry859] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} fsr={}(att={},max={:?},texel={:?}) tess={}(max_cp={}) cons={}",
        caps.device_name,
        caps.vendor_id,
        caps.device_id,
        caps.has_fsr,
        caps.has_fsr_att,
        caps.fsr_max,
        caps.fsr_texel_limits,
        caps.has_tess,
        caps.max_patch,
        caps.has_cons,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry859 skip] {label}: executor init failed ({e:?})");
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
fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    depth_enable: bool,
    depth_write: bool,
    depth_func: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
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
        num_rts: 1,
        rtv_formats,
        dsv_format: if depth_enable {
            DXGI_FORMAT_D32_FLOAT
        } else {
            0
        },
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

fn quantize_unorm8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8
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

    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry859 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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

// =============================================================================
// Minimal SPIR-V 1.5 Builder for Hardware Tessellation (VS + TCS + TES + FS)
// =============================================================================

const SPV_MAGIC: u32 = 0x0723_0203;
const SPV_VERSION_1_5: u32 = 0x0001_0500;

const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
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
const OP_F_ADD: u16 = 129;
const OP_F_SUB: u16 = 131;
const OP_F_MUL: u16 = 133;
const OP_VECTOR_TIMES_SCALAR: u16 = 142;
const OP_SELECT: u16 = 169;
const OP_I_EQUAL: u16 = 170;
const OP_F_ORD_GREATER_THAN: u16 = 186;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;

const CAP_SHADER: u32 = 1;
const CAP_TESSELLATION: u32 = 3;
const ADDR_LOGICAL: u32 = 0;
const MEM_GLSL450: u32 = 1;

const EXEC_VERTEX: u32 = 0;
const EXEC_TESS_CONTROL: u32 = 1;
const EXEC_TESS_EVAL: u32 = 2;
const EXEC_FRAGMENT: u32 = 4;

const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const EXEC_MODE_SPACING_EQUAL: u32 = 1;
const EXEC_MODE_VERTEX_ORDER_CCW: u32 = 5;
const EXEC_MODE_QUADS: u32 = 24;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;

const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;

const DEC_BLOCK: u32 = 2;
const DEC_BUILTIN: u32 = 11;
const DEC_PATCH: u32 = 15;
const DEC_LOCATION: u32 = 30;

const BUILTIN_POSITION: u32 = 0;
const BUILTIN_INVOCATION_ID: u32 = 8;
const BUILTIN_TESS_LEVEL_OUTER: u32 = 11;
const BUILTIN_TESS_LEVEL_INNER: u32 = 12;
const BUILTIN_TESS_COORD: u32 = 13;

struct SpvBuilder {
    words: Vec<u32>,
    next_id: u32,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            words: vec![SPV_MAGIC, SPV_VERSION_1_5, 0, 0, 0],
            next_id: 1,
        }
    }

    fn id(&mut self) -> u32 {
        let out = self.next_id;
        self.next_id += 1;
        out
    }

    fn op(&mut self, opcode: u16, operands: &[u32]) {
        let wc = (operands.len() + 1) as u32;
        self.words.push((wc << 16) | u32::from(opcode));
        self.words.extend_from_slice(operands);
    }

    fn op_str(&mut self, opcode: u16, prefix: &[u32], text: &str, suffix: &[u32]) {
        let bytes = text.as_bytes();
        let str_words = (bytes.len() + 4) / 4;
        let wc = (1 + prefix.len() + str_words + suffix.len()) as u32;
        self.words.push((wc << 16) | u32::from(opcode));
        self.words.extend_from_slice(prefix);
        for chunk in 0..str_words {
            let mut word = 0u32;
            for b in 0..4 {
                let idx = chunk * 4 + b;
                if idx < bytes.len() {
                    word |= u32::from(bytes[idx]) << (b * 8);
                }
            }
            self.words.push(word);
        }
        self.words.extend_from_slice(suffix);
    }

    fn finish(mut self) -> Vec<u32> {
        self.words[3] = self.next_id;
        self.words
    }
}

/// VS: reads `vec4 pos` (loc 0) + `vec2 uv` (loc 1) and outputs `gl_Position` + `vec2 uv` (loc 0).
fn build_tess_quad_vs() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let void_ty = b.id();
    let fn_ty = b.id();
    let f32_ty = b.id();
    let v2f_ty = b.id();
    let v4f_ty = b.id();
    let u32_ty = b.id();
    let c0 = b.id();
    let per_vert_ty = b.id();
    let ptr_in_v4f = b.id();
    let ptr_in_v2f = b.id();
    let ptr_out_pv = b.id();
    let ptr_out_v4f = b.id();
    let ptr_out_v2f = b.id();
    let in_pos = b.id();
    let in_uv = b.id();
    let gl_out = b.id();
    let out_uv = b.id();
    let main_fn = b.id();
    let entry_lbl = b.id();
    let pos_val = b.id();
    let uv_val = b.id();
    let pos_ptr = b.id();

    b.op(OP_CAPABILITY, &[CAP_SHADER]);
    b.op(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    b.op_str(
        OP_ENTRY_POINT,
        &[EXEC_VERTEX, main_fn],
        "main",
        &[in_pos, in_uv, gl_out, out_uv],
    );

    b.op(OP_DECORATE, &[in_pos, DEC_LOCATION, 0]);
    b.op(OP_DECORATE, &[in_uv, DEC_LOCATION, 1]);
    b.op(OP_DECORATE, &[out_uv, DEC_LOCATION, 0]);
    b.op(
        OP_MEMBER_DECORATE,
        &[per_vert_ty, 0, DEC_BUILTIN, BUILTIN_POSITION],
    );
    b.op(OP_DECORATE, &[per_vert_ty, DEC_BLOCK]);

    b.op(OP_TYPE_VOID, &[void_ty]);
    b.op(OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
    b.op(OP_TYPE_FLOAT, &[f32_ty, 32]);
    b.op(OP_TYPE_VECTOR, &[v2f_ty, f32_ty, 2]);
    b.op(OP_TYPE_VECTOR, &[v4f_ty, f32_ty, 4]);
    b.op(OP_TYPE_INT, &[u32_ty, 32, 0]);
    b.op(OP_CONSTANT, &[u32_ty, c0, 0]);
    b.op(OP_TYPE_STRUCT, &[per_vert_ty, v4f_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_in_v4f, SC_INPUT, v4f_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_in_v2f, SC_INPUT, v2f_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_out_pv, SC_OUTPUT, per_vert_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_out_v4f, SC_OUTPUT, v4f_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_out_v2f, SC_OUTPUT, v2f_ty]);

    b.op(OP_VARIABLE, &[ptr_in_v4f, in_pos, SC_INPUT]);
    b.op(OP_VARIABLE, &[ptr_in_v2f, in_uv, SC_INPUT]);
    b.op(OP_VARIABLE, &[ptr_out_pv, gl_out, SC_OUTPUT]);
    b.op(OP_VARIABLE, &[ptr_out_v2f, out_uv, SC_OUTPUT]);

    b.op(OP_FUNCTION, &[void_ty, main_fn, 0, fn_ty]);
    b.op(OP_LABEL, &[entry_lbl]);
    b.op(OP_LOAD, &[v4f_ty, pos_val, in_pos]);
    b.op(OP_LOAD, &[v2f_ty, uv_val, in_uv]);
    b.op(OP_ACCESS_CHAIN, &[ptr_out_v4f, pos_ptr, gl_out, c0]);
    b.op(OP_STORE, &[pos_ptr, pos_val]);
    b.op(OP_STORE, &[out_uv, uv_val]);
    b.op(OP_RETURN, &[]);
    b.op(OP_FUNCTION_END, &[]);
    let words = b.finish();
    validate_spirv(&words).expect("build_tess_quad_vs valid SPIR-V");
    words
}

/// TCS (Hull Shader): `OutputVertices 4`, passes through `gl_Position` and `uv`, sets
/// outer[0..4] = 8.0 and inner[0..2] = 8.0 on invocation 0.
fn build_tess_quad_tcs(tess_level: f32) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let void_ty = b.id();
    let bool_ty = b.id();
    let fn_ty = b.id();
    let f32_ty = b.id();
    let v2f_ty = b.id();
    let v4f_ty = b.id();
    let u32_ty = b.id();
    let c0 = b.id();
    let c1 = b.id();
    let c2 = b.id();
    let c3 = b.id();
    let c4 = b.id();
    let f_lvl = b.id();
    let per_vert_ty = b.id();
    let pv_arr4_ty = b.id();
    let uv_arr4_ty = b.id();
    let outer_arr_ty = b.id();
    let inner_arr_ty = b.id();
    let ptr_in_pv_arr = b.id();
    let ptr_out_pv_arr = b.id();
    let ptr_in_uv_arr = b.id();
    let ptr_out_uv_arr = b.id();
    let ptr_in_v4f = b.id();
    let ptr_out_v4f = b.id();
    let ptr_in_v2f = b.id();
    let ptr_out_v2f = b.id();
    let ptr_in_u32 = b.id();
    let ptr_out_outer = b.id();
    let ptr_out_inner = b.id();
    let ptr_out_f32 = b.id();
    let gl_in = b.id();
    let gl_out = b.id();
    let in_uv = b.id();
    let out_uv = b.id();
    let inv_id = b.id();
    let tess_outer = b.id();
    let tess_inner = b.id();
    let main_fn = b.id();
    let entry_lbl = b.id();
    let then_lbl = b.id();
    let merge_lbl = b.id();
    let id_val = b.id();
    let in_pos_ptr = b.id();
    let in_pos_val = b.id();
    let out_pos_ptr = b.id();
    let in_uv_ptr = b.id();
    let in_uv_val = b.id();
    let out_uv_ptr = b.id();
    let is_zero = b.id();
    let o0_ptr = b.id();
    let o1_ptr = b.id();
    let o2_ptr = b.id();
    let o3_ptr = b.id();
    let i0_ptr = b.id();
    let i1_ptr = b.id();

    b.op(OP_CAPABILITY, &[CAP_SHADER]);
    b.op(OP_CAPABILITY, &[CAP_TESSELLATION]);
    b.op(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    b.op_str(
        OP_ENTRY_POINT,
        &[EXEC_TESS_CONTROL, main_fn],
        "main",
        &[gl_in, gl_out, in_uv, out_uv, inv_id, tess_outer, tess_inner],
    );
    b.op(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_OUTPUT_VERTICES, 4]);

    b.op(
        OP_MEMBER_DECORATE,
        &[per_vert_ty, 0, DEC_BUILTIN, BUILTIN_POSITION],
    );
    b.op(OP_DECORATE, &[per_vert_ty, DEC_BLOCK]);
    b.op(OP_DECORATE, &[in_uv, DEC_LOCATION, 0]);
    b.op(OP_DECORATE, &[out_uv, DEC_LOCATION, 0]);
    b.op(OP_DECORATE, &[inv_id, DEC_BUILTIN, BUILTIN_INVOCATION_ID]);
    b.op(OP_DECORATE, &[tess_outer, DEC_PATCH]);
    b.op(
        OP_DECORATE,
        &[tess_outer, DEC_BUILTIN, BUILTIN_TESS_LEVEL_OUTER],
    );
    b.op(OP_DECORATE, &[tess_inner, DEC_PATCH]);
    b.op(
        OP_DECORATE,
        &[tess_inner, DEC_BUILTIN, BUILTIN_TESS_LEVEL_INNER],
    );

    b.op(OP_TYPE_VOID, &[void_ty]);
    b.op(OP_TYPE_BOOL, &[bool_ty]);
    b.op(OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
    b.op(OP_TYPE_FLOAT, &[f32_ty, 32]);
    b.op(OP_TYPE_VECTOR, &[v2f_ty, f32_ty, 2]);
    b.op(OP_TYPE_VECTOR, &[v4f_ty, f32_ty, 4]);
    b.op(OP_TYPE_INT, &[u32_ty, 32, 0]);
    b.op(OP_CONSTANT, &[u32_ty, c0, 0]);
    b.op(OP_CONSTANT, &[u32_ty, c1, 1]);
    b.op(OP_CONSTANT, &[u32_ty, c2, 2]);
    b.op(OP_CONSTANT, &[u32_ty, c3, 3]);
    b.op(OP_CONSTANT, &[u32_ty, c4, 4]);
    b.op(OP_CONSTANT, &[f32_ty, f_lvl, tess_level.to_bits()]);
    b.op(OP_TYPE_STRUCT, &[per_vert_ty, v4f_ty]);
    b.op(OP_TYPE_ARRAY, &[pv_arr4_ty, per_vert_ty, c4]);
    b.op(OP_TYPE_ARRAY, &[uv_arr4_ty, v2f_ty, c4]);
    b.op(OP_TYPE_ARRAY, &[outer_arr_ty, f32_ty, c4]);
    b.op(OP_TYPE_ARRAY, &[inner_arr_ty, f32_ty, c2]);
    b.op(OP_TYPE_POINTER, &[ptr_in_pv_arr, SC_INPUT, pv_arr4_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_out_pv_arr, SC_OUTPUT, pv_arr4_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_in_uv_arr, SC_INPUT, uv_arr4_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_out_uv_arr, SC_OUTPUT, uv_arr4_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_in_v4f, SC_INPUT, v4f_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_out_v4f, SC_OUTPUT, v4f_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_in_v2f, SC_INPUT, v2f_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_out_v2f, SC_OUTPUT, v2f_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_in_u32, SC_INPUT, u32_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_out_outer, SC_OUTPUT, outer_arr_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_out_inner, SC_OUTPUT, inner_arr_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_out_f32, SC_OUTPUT, f32_ty]);

    b.op(OP_VARIABLE, &[ptr_in_pv_arr, gl_in, SC_INPUT]);
    b.op(OP_VARIABLE, &[ptr_out_pv_arr, gl_out, SC_OUTPUT]);
    b.op(OP_VARIABLE, &[ptr_in_uv_arr, in_uv, SC_INPUT]);
    b.op(OP_VARIABLE, &[ptr_out_uv_arr, out_uv, SC_OUTPUT]);
    b.op(OP_VARIABLE, &[ptr_in_u32, inv_id, SC_INPUT]);
    b.op(OP_VARIABLE, &[ptr_out_outer, tess_outer, SC_OUTPUT]);
    b.op(OP_VARIABLE, &[ptr_out_inner, tess_inner, SC_OUTPUT]);

    b.op(OP_FUNCTION, &[void_ty, main_fn, 0, fn_ty]);
    b.op(OP_LABEL, &[entry_lbl]);
    b.op(OP_LOAD, &[u32_ty, id_val, inv_id]);
    b.op(
        OP_ACCESS_CHAIN,
        &[ptr_in_v4f, in_pos_ptr, gl_in, id_val, c0],
    );
    b.op(OP_LOAD, &[v4f_ty, in_pos_val, in_pos_ptr]);
    b.op(
        OP_ACCESS_CHAIN,
        &[ptr_out_v4f, out_pos_ptr, gl_out, id_val, c0],
    );
    b.op(OP_STORE, &[out_pos_ptr, in_pos_val]);

    b.op(OP_ACCESS_CHAIN, &[ptr_in_v2f, in_uv_ptr, in_uv, id_val]);
    b.op(OP_LOAD, &[v2f_ty, in_uv_val, in_uv_ptr]);
    b.op(OP_ACCESS_CHAIN, &[ptr_out_v2f, out_uv_ptr, out_uv, id_val]);
    b.op(OP_STORE, &[out_uv_ptr, in_uv_val]);

    b.op(OP_I_EQUAL, &[bool_ty, is_zero, id_val, c0]);
    b.op(OP_SELECTION_MERGE, &[merge_lbl, 0]);
    b.op(OP_BRANCH_CONDITIONAL, &[is_zero, then_lbl, merge_lbl]);

    b.op(OP_LABEL, &[then_lbl]);
    b.op(OP_ACCESS_CHAIN, &[ptr_out_f32, o0_ptr, tess_outer, c0]);
    b.op(OP_STORE, &[o0_ptr, f_lvl]);
    b.op(OP_ACCESS_CHAIN, &[ptr_out_f32, o1_ptr, tess_outer, c1]);
    b.op(OP_STORE, &[o1_ptr, f_lvl]);
    b.op(OP_ACCESS_CHAIN, &[ptr_out_f32, o2_ptr, tess_outer, c2]);
    b.op(OP_STORE, &[o2_ptr, f_lvl]);
    b.op(OP_ACCESS_CHAIN, &[ptr_out_f32, o3_ptr, tess_outer, c3]);
    b.op(OP_STORE, &[o3_ptr, f_lvl]);
    b.op(OP_ACCESS_CHAIN, &[ptr_out_f32, i0_ptr, tess_inner, c0]);
    b.op(OP_STORE, &[i0_ptr, f_lvl]);
    b.op(OP_ACCESS_CHAIN, &[ptr_out_f32, i1_ptr, tess_inner, c1]);
    b.op(OP_STORE, &[i1_ptr, f_lvl]);
    b.op(OP_BRANCH, &[merge_lbl]);

    b.op(OP_LABEL, &[merge_lbl]);
    b.op(OP_RETURN, &[]);
    b.op(OP_FUNCTION_END, &[]);
    let words = b.finish();
    validate_spirv(&words).expect("build_tess_quad_tcs valid SPIR-V");
    words
}

/// TES (Domain Shader): `Quads`, `SpacingEqual`, `VertexOrderCcw`.
/// Bilinearly interpolates 4 control points (`gl_in[0..4]` and `in_uv[0..4]`) using
/// `gl_TessCoord.xy`, computes parabolic dome heightfield `h = max(0, 1 - 4*((u-0.5)^2+(v-0.5)^2))`,
/// displaces `z = 0.75 - 0.50 * h`, and outputs `vec4(u, v, h, 1.0)`.
fn build_tess_quad_tes_displace() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let void_ty = b.id();
    let bool_ty = b.id();
    let fn_ty = b.id();
    let f32_ty = b.id();
    let v2f_ty = b.id();
    let v3f_ty = b.id();
    let v4f_ty = b.id();
    let u32_ty = b.id();
    let c0 = b.id();
    let c1 = b.id();
    let c2 = b.id();
    let c3 = b.id();
    let c4 = b.id();
    let f0 = b.id();
    let f_half = b.id();
    let f_zbase = b.id();
    let f1 = b.id();
    let f4 = b.id();
    let per_vert_ty = b.id();
    let pv_arr4_ty = b.id();
    let uv_arr4_ty = b.id();
    let ptr_in_pv_arr = b.id();
    let ptr_in_uv_arr = b.id();
    let ptr_out_pv = b.id();
    let ptr_in_v4f = b.id();
    let ptr_in_v2f = b.id();
    let ptr_out_v4f = b.id();
    let ptr_in_v3f = b.id();
    let gl_in = b.id();
    let in_uv = b.id();
    let gl_out = b.id();
    let tess_coord = b.id();
    let out_color = b.id();
    let main_fn = b.id();
    let entry_lbl = b.id();

    b.op(OP_CAPABILITY, &[CAP_SHADER]);
    b.op(OP_CAPABILITY, &[CAP_TESSELLATION]);
    b.op(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    b.op_str(
        OP_ENTRY_POINT,
        &[EXEC_TESS_EVAL, main_fn],
        "main",
        &[gl_in, in_uv, gl_out, tess_coord, out_color],
    );
    b.op(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_QUADS]);
    b.op(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_SPACING_EQUAL]);
    b.op(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_VERTEX_ORDER_CCW]);

    b.op(
        OP_MEMBER_DECORATE,
        &[per_vert_ty, 0, DEC_BUILTIN, BUILTIN_POSITION],
    );
    b.op(OP_DECORATE, &[per_vert_ty, DEC_BLOCK]);
    b.op(OP_DECORATE, &[in_uv, DEC_LOCATION, 0]);
    b.op(OP_DECORATE, &[tess_coord, DEC_BUILTIN, BUILTIN_TESS_COORD]);
    b.op(OP_DECORATE, &[out_color, DEC_LOCATION, 0]);

    b.op(OP_TYPE_VOID, &[void_ty]);
    b.op(OP_TYPE_BOOL, &[bool_ty]);
    b.op(OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
    b.op(OP_TYPE_FLOAT, &[f32_ty, 32]);
    b.op(OP_TYPE_VECTOR, &[v2f_ty, f32_ty, 2]);
    b.op(OP_TYPE_VECTOR, &[v3f_ty, f32_ty, 3]);
    b.op(OP_TYPE_VECTOR, &[v4f_ty, f32_ty, 4]);
    b.op(OP_TYPE_INT, &[u32_ty, 32, 0]);
    b.op(OP_CONSTANT, &[u32_ty, c0, 0]);
    b.op(OP_CONSTANT, &[u32_ty, c1, 1]);
    b.op(OP_CONSTANT, &[u32_ty, c2, 2]);
    b.op(OP_CONSTANT, &[u32_ty, c3, 3]);
    b.op(OP_CONSTANT, &[u32_ty, c4, 4]);
    b.op(OP_CONSTANT, &[f32_ty, f0, 0.0f32.to_bits()]);
    b.op(OP_CONSTANT, &[f32_ty, f_half, 0.5f32.to_bits()]);
    b.op(OP_CONSTANT, &[f32_ty, f_zbase, 0.75f32.to_bits()]);
    b.op(OP_CONSTANT, &[f32_ty, f1, 1.0f32.to_bits()]);
    b.op(OP_CONSTANT, &[f32_ty, f4, 4.0f32.to_bits()]);
    b.op(OP_TYPE_STRUCT, &[per_vert_ty, v4f_ty]);
    b.op(OP_TYPE_ARRAY, &[pv_arr4_ty, per_vert_ty, c4]);
    b.op(OP_TYPE_ARRAY, &[uv_arr4_ty, v2f_ty, c4]);
    b.op(OP_TYPE_POINTER, &[ptr_in_pv_arr, SC_INPUT, pv_arr4_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_in_uv_arr, SC_INPUT, uv_arr4_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_out_pv, SC_OUTPUT, per_vert_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_in_v4f, SC_INPUT, v4f_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_in_v2f, SC_INPUT, v2f_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_out_v4f, SC_OUTPUT, v4f_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_in_v3f, SC_INPUT, v3f_ty]);

    b.op(OP_VARIABLE, &[ptr_in_pv_arr, gl_in, SC_INPUT]);
    b.op(OP_VARIABLE, &[ptr_in_uv_arr, in_uv, SC_INPUT]);
    b.op(OP_VARIABLE, &[ptr_out_pv, gl_out, SC_OUTPUT]);
    b.op(OP_VARIABLE, &[ptr_in_v3f, tess_coord, SC_INPUT]);
    b.op(OP_VARIABLE, &[ptr_out_v4f, out_color, SC_OUTPUT]);

    b.op(OP_FUNCTION, &[void_ty, main_fn, 0, fn_ty]);
    b.op(OP_LABEL, &[entry_lbl]);

    let tc = b.id();
    let u = b.id();
    let v = b.id();
    let one_m_u = b.id();
    let one_m_v = b.id();
    b.op(OP_LOAD, &[v3f_ty, tc, tess_coord]);
    b.op(OP_COMPOSITE_EXTRACT, &[f32_ty, u, tc, 0]);
    b.op(OP_COMPOSITE_EXTRACT, &[f32_ty, v, tc, 1]);
    b.op(OP_F_SUB, &[f32_ty, one_m_u, f1, u]);
    b.op(OP_F_SUB, &[f32_ty, one_m_v, f1, v]);

    // Load 4 control point positions p0..p3
    let mut p_vals = [0u32; 4];
    for (i, c_idx) in [c0, c1, c2, c3].into_iter().enumerate() {
        let ptr_id = b.id();
        let val_id = b.id();
        b.op(OP_ACCESS_CHAIN, &[ptr_in_v4f, ptr_id, gl_in, c_idx, c0]);
        b.op(OP_LOAD, &[v4f_ty, val_id, ptr_id]);
        p_vals[i] = val_id;
    }
    // top = p0*(1-u) + p1*u; bot = p3*(1-u) + p2*u; pos = top*(1-v) + bot*v
    let p0s = b.id();
    let p1s = b.id();
    let top_p = b.id();
    let p3s = b.id();
    let p2s = b.id();
    let bot_p = b.id();
    let top_ps = b.id();
    let bot_ps = b.id();
    let pos_interp = b.id();
    b.op(OP_VECTOR_TIMES_SCALAR, &[v4f_ty, p0s, p_vals[0], one_m_u]);
    b.op(OP_VECTOR_TIMES_SCALAR, &[v4f_ty, p1s, p_vals[1], u]);
    b.op(OP_F_ADD, &[v4f_ty, top_p, p0s, p1s]);
    b.op(OP_VECTOR_TIMES_SCALAR, &[v4f_ty, p3s, p_vals[3], one_m_u]);
    b.op(OP_VECTOR_TIMES_SCALAR, &[v4f_ty, p2s, p_vals[2], u]);
    b.op(OP_F_ADD, &[v4f_ty, bot_p, p3s, p2s]);
    b.op(OP_VECTOR_TIMES_SCALAR, &[v4f_ty, top_ps, top_p, one_m_v]);
    b.op(OP_VECTOR_TIMES_SCALAR, &[v4f_ty, bot_ps, bot_p, v]);
    b.op(OP_F_ADD, &[v4f_ty, pos_interp, top_ps, bot_ps]);

    // Load 4 control point UVs uv0..uv3 and bilinearly interpolate
    let mut uv_vals = [0u32; 4];
    for (i, c_idx) in [c0, c1, c2, c3].into_iter().enumerate() {
        let ptr_id = b.id();
        let val_id = b.id();
        b.op(OP_ACCESS_CHAIN, &[ptr_in_v2f, ptr_id, in_uv, c_idx]);
        b.op(OP_LOAD, &[v2f_ty, val_id, ptr_id]);
        uv_vals[i] = val_id;
    }
    let uv0s = b.id();
    let uv1s = b.id();
    let top_uv = b.id();
    let uv3s = b.id();
    let uv2s = b.id();
    let bot_uv = b.id();
    let top_uvs = b.id();
    let bot_uvs = b.id();
    let uv_interp = b.id();
    b.op(OP_VECTOR_TIMES_SCALAR, &[v2f_ty, uv0s, uv_vals[0], one_m_u]);
    b.op(OP_VECTOR_TIMES_SCALAR, &[v2f_ty, uv1s, uv_vals[1], u]);
    b.op(OP_F_ADD, &[v2f_ty, top_uv, uv0s, uv1s]);
    b.op(OP_VECTOR_TIMES_SCALAR, &[v2f_ty, uv3s, uv_vals[3], one_m_u]);
    b.op(OP_VECTOR_TIMES_SCALAR, &[v2f_ty, uv2s, uv_vals[2], u]);
    b.op(OP_F_ADD, &[v2f_ty, bot_uv, uv3s, uv2s]);
    b.op(OP_VECTOR_TIMES_SCALAR, &[v2f_ty, top_uvs, top_uv, one_m_v]);
    b.op(OP_VECTOR_TIMES_SCALAR, &[v2f_ty, bot_uvs, bot_uv, v]);
    b.op(OP_F_ADD, &[v2f_ty, uv_interp, top_uvs, bot_uvs]);

    let uv_x = b.id();
    let uv_y = b.id();
    let dx = b.id();
    let dy = b.id();
    let dx2 = b.id();
    let dy2 = b.id();
    let r2 = b.id();
    let r2_4 = b.id();
    let raw_h = b.id();
    let h_pos = b.id();
    let h = b.id();
    let h_half = b.id();
    let z_disp = b.id();
    let px = b.id();
    let py = b.id();
    let final_pos = b.id();
    let out_pos_ptr = b.id();
    let col_val = b.id();

    b.op(OP_COMPOSITE_EXTRACT, &[f32_ty, uv_x, uv_interp, 0]);
    b.op(OP_COMPOSITE_EXTRACT, &[f32_ty, uv_y, uv_interp, 1]);
    b.op(OP_F_SUB, &[f32_ty, dx, uv_x, f_half]);
    b.op(OP_F_SUB, &[f32_ty, dy, uv_y, f_half]);
    b.op(OP_F_MUL, &[f32_ty, dx2, dx, dx]);
    b.op(OP_F_MUL, &[f32_ty, dy2, dy, dy]);
    b.op(OP_F_ADD, &[f32_ty, r2, dx2, dy2]);
    b.op(OP_F_MUL, &[f32_ty, r2_4, f4, r2]);
    b.op(OP_F_SUB, &[f32_ty, raw_h, f1, r2_4]);
    b.op(OP_F_ORD_GREATER_THAN, &[bool_ty, h_pos, raw_h, f0]);
    b.op(OP_SELECT, &[f32_ty, h, h_pos, raw_h, f0]);
    b.op(OP_F_MUL, &[f32_ty, h_half, f_half, h]);
    b.op(OP_F_SUB, &[f32_ty, z_disp, f_zbase, h_half]);

    b.op(OP_COMPOSITE_EXTRACT, &[f32_ty, px, pos_interp, 0]);
    b.op(OP_COMPOSITE_EXTRACT, &[f32_ty, py, pos_interp, 1]);
    b.op(
        OP_COMPOSITE_CONSTRUCT,
        &[v4f_ty, final_pos, px, py, z_disp, f1],
    );
    b.op(OP_ACCESS_CHAIN, &[ptr_out_v4f, out_pos_ptr, gl_out, c0]);
    b.op(OP_STORE, &[out_pos_ptr, final_pos]);

    b.op(
        OP_COMPOSITE_CONSTRUCT,
        &[v4f_ty, col_val, uv_x, uv_y, h, f1],
    );
    b.op(OP_STORE, &[out_color, col_val]);
    b.op(OP_RETURN, &[]);
    b.op(OP_FUNCTION_END, &[]);
    let words = b.finish();
    validate_spirv(&words).expect("build_tess_quad_tes_displace valid SPIR-V");
    words
}

/// FS: copies `vec4 in_color` (loc 0) to `vec4 out_color` (loc 0).
fn build_tess_quad_fs() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let void_ty = b.id();
    let fn_ty = b.id();
    let f32_ty = b.id();
    let v4f_ty = b.id();
    let ptr_in_v4f = b.id();
    let ptr_out_v4f = b.id();
    let in_col = b.id();
    let out_col = b.id();
    let main_fn = b.id();
    let entry_lbl = b.id();
    let val = b.id();

    b.op(OP_CAPABILITY, &[CAP_SHADER]);
    b.op(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    b.op_str(
        OP_ENTRY_POINT,
        &[EXEC_FRAGMENT, main_fn],
        "main",
        &[in_col, out_col],
    );
    b.op(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_ORIGIN_UPPER_LEFT]);
    b.op(OP_DECORATE, &[in_col, DEC_LOCATION, 0]);
    b.op(OP_DECORATE, &[out_col, DEC_LOCATION, 0]);

    b.op(OP_TYPE_VOID, &[void_ty]);
    b.op(OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
    b.op(OP_TYPE_FLOAT, &[f32_ty, 32]);
    b.op(OP_TYPE_VECTOR, &[v4f_ty, f32_ty, 4]);
    b.op(OP_TYPE_POINTER, &[ptr_in_v4f, SC_INPUT, v4f_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_out_v4f, SC_OUTPUT, v4f_ty]);

    b.op(OP_VARIABLE, &[ptr_in_v4f, in_col, SC_INPUT]);
    b.op(OP_VARIABLE, &[ptr_out_v4f, out_col, SC_OUTPUT]);

    b.op(OP_FUNCTION, &[void_ty, main_fn, 0, fn_ty]);
    b.op(OP_LABEL, &[entry_lbl]);
    b.op(OP_LOAD, &[v4f_ty, val, in_col]);
    b.op(OP_STORE, &[out_col, val]);
    b.op(OP_RETURN, &[]);
    b.op(OP_FUNCTION_END, &[]);
    let words = b.finish();
    validate_spirv(&words).expect("build_tess_quad_fs valid SPIR-V");
    words
}

// =============================================================================
// Test 1: Variable Rate Shading Tier 1 + Tier 2 Shading-Rate Image
// =============================================================================

#[test]
fn entry859_vrs_tier1_and_tier2_shading_rate_image_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("vrs_tier1_tier2") else {
        return;
    };

    const VS_HLSL: &str = r#"
struct VSOut {
    float4 pos : SV_Position;
};

VSOut main(uint vid : SV_VertexID) {
    VSOut o;
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    o.pos = float4(p, 0.0, 1.0);
    return o;
}
"#;

    const PS_HLSL: &str = r#"
float4 main(float4 sv_pos : SV_Position) : SV_Target {
    float fx = floor(sv_pos.x);
    float fy = floor(sv_pos.y);
    float r = (fx + 0.5) / 64.0;
    float g = (fy + 0.5) / 64.0;
    float parity = fmod(fx + fy, 2.0);
    float b = (parity < 0.5) ? 0.90 : 0.10;
    return float4(r, g, b, 1.0);
}
"#;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry859_vrs_vs",
        VS_HLSL,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry859_vrs_ps",
        PS_HLSL,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    if caps.has_fsr {
        assert_eq!(d3d12_shading_rate_to_vk_extent(1, 1, caps.fsr_max), (1, 1));
        assert_eq!(d3d12_shading_rate_to_vk_extent(2, 2, caps.fsr_max), (2, 2));
        assert_eq!(
            d3d12_shading_rate_combiner_to_vk(1, true, caps.has_fsr_nt),
            1
        );
    }

    // Determine valid Tier-2 shading-rate image dimensions for 64x64 RT.
    let (min_tx, max_tx, _) = caps.fsr_texel_limits;
    let tile_w = if caps.has_fsr_att && min_tx[0] > 0 && max_tx[0] >= min_tx[0] {
        16u32.clamp(min_tx[0], max_tx[0])
    } else {
        16u32
    };
    let tile_h = if caps.has_fsr_att && min_tx[1] > 0 && max_tx[1] >= min_tx[1] {
        16u32.clamp(min_tx[1], max_tx[1])
    } else {
        16u32
    };
    let sri_w = IMG_W.div_ceil(tile_w).max(2);
    let sri_h = IMG_H.div_ceil(tile_h).max(2);
    let sri_pitch = aligned_pitch(sri_w);
    let mut sri_upload_bytes = vec![0u8; (sri_pitch * sri_h) as usize];
    for ty in 0..sri_h {
        for tx in 0..sri_w {
            // Left half = 1x1 (0x00), right half = 2x2 (0x05 = (1 << 2) | 1).
            let rate = if tx < sri_w / 2 { 0x00u8 } else { 0x05u8 };
            sri_upload_bytes[(ty * sri_pitch + tx) as usize] = rate;
        }
    }

    let rt_pitch = aligned_pitch(IMG_W * 4);
    let rt_rb_bytes = u64::from(rt_pitch * IMG_H);

    const ID_RT_1X1: u64 = 859_101;
    const ID_RT_2X2: u64 = 859_102;
    const ID_RT_SRI: u64 = 859_103;
    const ID_SRI_TEX: u64 = 859_104;
    const ID_SRI_UPLOAD: u64 = 859_105;
    const ID_RB_1X1: u64 = 859_106;
    const ID_RB_2X2: u64 = 859_107;
    const ID_RB_SRI: u64 = 859_108;
    const PSO_VRS: u64 = 859_100;

    let res_ids = [
        ID_RT_1X1,
        ID_RT_2X2,
        ID_RT_SRI,
        ID_SRI_TEX,
        ID_SRI_UPLOAD,
        ID_RB_1X1,
        ID_RB_2X2,
        ID_RB_SRI,
    ];
    let resources = vec![
        make_tex2d_spec(
            ID_RT_1X1,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            ID_RT_2X2,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            ID_RT_SRI,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            ID_SRI_TEX,
            sri_w,
            sri_h,
            1,
            DXGI_FORMAT_R8_UINT,
            false,
            false,
        ),
        make_buffer_spec(ID_SRI_UPLOAD, sri_upload_bytes.len() as u64, true, false),
        make_buffer_spec(ID_RB_1X1, rt_rb_bytes, false, true),
        make_buffer_spec(ID_RB_2X2, rt_rb_bytes, false, true),
        make_buffer_spec(ID_RB_SRI, rt_rb_bytes, false, true),
    ];

    let pso = make_gfx_pso(
        PSO_VRS,
        vs_spv,
        ps_spv,
        Vec::new(),
        Vec::new(),
        merge_bindings(&[&vs_b, &ps_b]),
        false,
        false,
        D3D12_COMPARISON_FUNC_NEVER,
    );

    let cmds = vec![
        // Upload Tier-2 R8_UINT shading-rate image.
        barrier_cmd(ID_SRI_TEX, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        D3d12ExecCommand::CopyBufferToTexture {
            src_buf_id: ID_SRI_UPLOAD,
            src_offset: 0,
            row_pitch: sri_pitch,
            width: sri_w,
            height: sri_h,
            depth: 1,
            dst_tex_id: ID_SRI_TEX,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
        },
        barrier_cmd(
            ID_SRI_TEX,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_SHADING_RATE_SOURCE,
        ),
        // Pass A: Tier-1 VRS 1x1
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT_1X1,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT_1X1, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetShadingRateImage(None),
        D3d12ExecCommand::SetShadingRate {
            width: 1,
            height: 1,
            combiners: [0, 0],
        },
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_VRS,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass B: Tier-1 VRS 2x2
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT_2X2,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT_2X2, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetShadingRateImage(None),
        D3d12ExecCommand::SetShadingRate {
            width: 2,
            height: 2,
            combiners: [0, 0],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_VRS,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass C: Tier-2 Shading-Rate Image (left half 1x1, right half 2x2)
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT_SRI,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetShadingRateImage(Some(ID_SRI_TEX)),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT_SRI, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetShadingRate {
            width: 1,
            height: 1,
            combiners: [0, 1], // PASSTHROUGH, OVERRIDE -> attachment rate wins
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_VRS,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::SetShadingRateImage(None),
        // Readbacks
        barrier_cmd(
            ID_RT_1X1,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_1X1,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: ID_RT_1X1,
            src_mip: 0,
            src_array_slice: 0,
        },
        barrier_cmd(
            ID_RT_2X2,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_2X2,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: ID_RT_2X2,
            src_mip: 0,
            src_array_slice: 0,
        },
        barrier_cmd(
            ID_RT_SRI,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_SRI,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: ID_RT_SRI,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(ID_SRI_UPLOAD, sri_upload_bytes.as_slice())],
            &[
                (ID_RB_1X1, rt_rb_bytes as usize),
                (ID_RB_2X2, rt_rb_bytes as usize),
                (ID_RB_SRI, rt_rb_bytes as usize),
            ],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("VRS Tier 1 + Tier 2 batch must succeed");
    assert_eq!(batch.draw_calls, 3);

    let img_1x1 = find_rb(&batch.readback_buffers, ID_RB_1X1);
    let img_2x2 = find_rb(&batch.readback_buffers, ID_RB_2X2);
    let img_sri = find_rb(&batch.readback_buffers, ID_RB_SRI);

    // Verify Pass A (1x1) against exact CPU reference across all 4096 pixels.
    let mut max_lsb_1x1 = 0u8;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let expected = [
                quantize_unorm8((x as f32 + 0.5) / 64.0),
                quantize_unorm8((y as f32 + 0.5) / 64.0),
                quantize_unorm8(if (x + y) % 2 == 0 { 0.90 } else { 0.10 }),
                255u8,
            ];
            let got = read_rgba8(img_1x1, rt_pitch, x, y);
            let diff = max_rgba_diff(got, expected);
            max_lsb_1x1 = max_lsb_1x1.max(diff);
            assert!(
                diff <= 1,
                "1x1 pixel ({x},{y}) mismatch: got={got:?} expected={expected:?}"
            );
        }
    }

    // Helper: count 2x2 quads in a region that are uniform (coarse 2x2) vs alternating (fine 1x1).
    let count_uniform_quads = |img: &[u8], x0: u32, x1: u32| -> (u32, u32) {
        let mut uniform = 0u32;
        let mut total = 0u32;
        for qy in (0..IMG_H).step_by(2) {
            for qx in (x0..x1).step_by(2) {
                let p00 = read_rgba8(img, rt_pitch, qx, qy);
                let p10 = read_rgba8(img, rt_pitch, qx + 1, qy);
                let p01 = read_rgba8(img, rt_pitch, qx, qy + 1);
                let p11 = read_rgba8(img, rt_pitch, qx + 1, qy + 1);
                if p00 == p10 && p00 == p01 && p00 == p11 {
                    uniform += 1;
                }
                total += 1;
            }
        }
        (uniform, total)
    };

    let (u_1x1, t_1x1) = count_uniform_quads(img_1x1, 0, IMG_W);
    let (u_2x2, t_2x2) = count_uniform_quads(img_2x2, 0, IMG_W);
    let (u_sri_left, t_sri_left) = count_uniform_quads(img_sri, 0, IMG_W / 2);
    let (u_sri_right, t_sri_right) = count_uniform_quads(img_sri, IMG_W / 2, IMG_W);

    assert_eq!(u_1x1, 0, "1x1 pass must have 0 uniform 2x2 quads");

    if caps.has_fsr {
        assert_eq!(
            u_2x2, t_2x2,
            "Tier-1 2x2 VRS must produce 100% uniform 2x2 quads on VRS-capable adapter"
        );
        // Macro gradient must still increase from top-left to bottom-right.
        let tl = read_rgba8(img_2x2, rt_pitch, 2, 2);
        let br = read_rgba8(img_2x2, rt_pitch, 60, 60);
        assert!(br[0] > tl[0] + 150 && br[1] > tl[1] + 150);
    } else {
        // Fallback path without VRS: matches 1x1 gradient + checkerboard cleanly.
        assert_eq!(u_2x2, 0);
    }

    if caps.has_fsr && caps.has_fsr_att {
        assert_eq!(
            u_sri_left, 0,
            "Tier-2 SRI left half (0x00 = 1x1) must retain 1x1 checkerboard detail"
        );
        assert_eq!(
            u_sri_right, t_sri_right,
            "Tier-2 SRI right half (0x05 = 2x2) must shade at coarse 2x2 rate"
        );
    } else {
        // Fallback path without attachment VRS: valid shaded pixels across both halves.
        let tl = read_rgba8(img_sri, rt_pitch, 4, 4);
        let br = read_rgba8(img_sri, rt_pitch, 60, 60);
        assert!(br[0] > tl[0] + 150 && br[1] > tl[1] + 150);
    }

    eprintln!(
        "[entry859 PASS] vrs_tier1_tier2 (`{}`): max_lsb_1x1={max_lsb_1x1} quads_uniform 1x1={u_1x1}/{t_1x1} 2x2={u_2x2}/{t_2x2} sri_left={u_sri_left}/{t_sri_left} sri_right={u_sri_right}/{t_sri_right} sri_dims={sri_w}x{sri_h} tile={tile_w}x{tile_h}",
        caps.device_name,
    );

    cleanup_and_check_leaks(&mut exec, &res_ids, "vrs_tier1_tier2");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// =============================================================================
// Test 2: Hardware Tessellation (VS -> HS -> DS -> PS) + Displacement + Depth
// =============================================================================

#[test]
fn entry859_hardware_tessellation_displacement_depth_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("tess_displacement_depth") else {
        return;
    };
    if !caps.has_tess {
        eprintln!(
            "[entry859 skip] tess_displacement_depth: `{}` lacks tessellationShader",
            caps.device_name
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }
    assert!(
        caps.max_patch >= 4,
        "maxTessellationPatchSize must be >= 4 (got {})",
        caps.max_patch
    );
    assert_eq!(
        resolve_tessellation_patch_control_points(
            0,
            D3D_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST,
            caps.max_patch
        ),
        4
    );

    // Flat occluder plane at z = 0.50 (dark slate blue: [0.15, 0.20, 0.30, 1.0]).
    const PLANE_VS_HLSL: &str = r#"
struct VSOut {
    float4 pos : SV_Position;
};

VSOut main(uint vid : SV_VertexID) {
    VSOut o;
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    o.pos = float4(p, 0.50, 1.0);
    return o;
}
"#;
    const PLANE_PS_HLSL: &str = r#"
float4 main() : SV_Target {
    return float4(0.15, 0.20, 0.30, 1.0);
}
"#;
    let (plane_vs_spv, plane_vs_b) = compile_hlsl_stage(
        "entry859_plane_vs",
        PLANE_VS_HLSL,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (plane_ps_spv, plane_ps_b) = compile_hlsl_stage(
        "entry859_plane_ps",
        PLANE_PS_HLSL,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    // 4 quad patch control points covering [-0.85, +0.85]^2 in NDC, CCW winding.
    // Vertex layout: float4 pos (16 B) + float2 uv (8 B) = 24 B stride.
    let patch_verts: [[f32; 6]; 4] = [
        [-0.85, -0.85, 0.0, 1.0, 0.0, 0.0], // p0 (u=0, v=0)
        [0.85, -0.85, 0.0, 1.0, 1.0, 0.0],  // p1 (u=1, v=0)
        [0.85, 0.85, 0.0, 1.0, 1.0, 1.0],   // p2 (u=1, v=1)
        [-0.85, 0.85, 0.0, 1.0, 0.0, 1.0],  // p3 (u=0, v=1)
    ];
    let vb_bytes: Vec<u8> = patch_verts
        .iter()
        .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
        .collect();

    let rt_pitch = aligned_pitch(IMG_W * 4);
    let rt_rb_bytes = u64::from(rt_pitch * IMG_H);

    const ID_VB: u64 = 859_201;
    const ID_RT: u64 = 859_202;
    const ID_DSV: u64 = 859_203;
    const ID_RB: u64 = 859_204;
    const PSO_PLANE: u64 = 859_200;
    const PSO_TESS: u64 = 859_210;

    let res_ids = [ID_VB, ID_RT, ID_DSV, ID_RB];
    let resources = vec![
        make_buffer_spec(ID_VB, vb_bytes.len() as u64, true, false),
        make_tex2d_spec(
            ID_RT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(ID_DSV, IMG_W, IMG_H, 1, DXGI_FORMAT_D32_FLOAT, true, false),
        make_buffer_spec(ID_RB, rt_rb_bytes, false, true),
    ];

    let plane_pso = make_gfx_pso(
        PSO_PLANE,
        plane_vs_spv,
        plane_ps_spv,
        Vec::new(),
        Vec::new(),
        merge_bindings(&[&plane_vs_b, &plane_ps_b]),
        true,
        true,
        D3D12_COMPARISON_FUNC_LESS,
    );

    let tess_pso = make_gfx_pso(
        PSO_TESS,
        build_tess_quad_vs(),
        build_tess_quad_fs(),
        vec![
            ("POSITION".to_string(), 0, 0),
            ("TEXCOORD".to_string(), 0, 1),
        ],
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
                semantic_name: "TEXCOORD".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 16,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        Vec::new(),
        true,
        true,
        D3D12_COMPARISON_FUNC_LESS,
    );
    exec.set_graphics_pso_tessellation(
        PSO_TESS,
        build_tess_quad_tcs(8.0),
        build_tess_quad_tes_displace(),
        4,
    );

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(ID_DSV, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        // Draw 1: Flat depth plane at z = 0.50
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_PLANE,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Draw 2: Hardware-tessellated 8x8 displaced dome patch
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB, 0, 24)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_TESS,
            bindings: Vec::new(),
            vertex_count: 4,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            ID_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(ID_VB, vb_bytes.as_slice())],
            &[(ID_RB, rt_rb_bytes as usize)],
            &[plane_pso, tess_pso],
            &[],
            &cmds,
            None,
        )
        .expect("hardware tessellation + displacement + depth batch must succeed");
    assert_eq!(batch.draw_calls, 2);

    let img = find_rb(&batch.readback_buffers, ID_RB);

    // Analytic CPU reference for the 8x8 bilinearly-tessellated parabolic dome vs z = 0.50 plane.
    let plane_rgba = [
        quantize_unorm8(0.15),
        quantize_unorm8(0.20),
        quantize_unorm8(0.30),
        255u8,
    ];
    let mut dome_pixels = 0u32;
    let mut plane_pixels = 0u32;
    let mut interior_checked = 0u32;
    let mut interior_max_diff = 0u8;

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let got = read_rgba8(img, rt_pitch, x, y);
            // Convert pixel center to D3D12 NDC (+Y up): x_ndc in [-1, 1], y_ndc in [+1, -1].
            let nx = (x as f32 + 0.5) / (IMG_W as f32) * 2.0 - 1.0;
            let ny = 1.0 - (y as f32 + 0.5) / (IMG_H as f32) * 2.0;
            let u = (nx + 0.85) / 1.70;
            let v = (ny + 0.85) / 1.70;

            let is_plane = max_rgba_diff(got, plane_rgba) <= 1;
            if is_plane {
                plane_pixels += 1;
            } else {
                dome_pixels += 1;
            }

            if (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) {
                let dx = u - 0.5;
                let dy = v - 0.5;
                let r = (dx * dx + dy * dy).sqrt();
                // Dome rises above z = 0.50 where h > 0.50 -> r < sqrt(0.125) = 0.35355.
                // Check strict interior (r < 0.28) and strict exterior (r > 0.42) against CPU ref.
                if r < 0.28 {
                    let h = (1.0 - 4.0 * (dx * dx + dy * dy)).max(0.0);
                    let expected = [
                        quantize_unorm8(u),
                        quantize_unorm8(v),
                        quantize_unorm8(h),
                        255u8,
                    ];
                    // Piecewise-linear 8x8 tessellation approximates the quadratic dome within ~5 LSB.
                    let diff = max_rgba_diff(got, expected);
                    interior_max_diff = interior_max_diff.max(diff);
                    interior_checked += 1;
                    assert!(
                        diff <= 8,
                        "dome interior ({x},{y}) r={r:.3} mismatch: got={got:?} expected={expected:?}"
                    );
                } else if r > 0.42 {
                    assert!(
                        is_plane,
                        "dome skirt ({x},{y}) r={r:.3} should be depth-occluded by z=0.50 plane, got={got:?}"
                    );
                }
            } else {
                assert!(
                    is_plane,
                    "outside patch ({x},{y}) should show z=0.50 plane, got={got:?}"
                );
            }
        }
    }

    let center = read_rgba8(img, rt_pitch, 32, 32);
    let corner = read_rgba8(img, rt_pitch, 4, 4);
    assert!(
        center[2] >= 240,
        "dome peak at (32,32) must have high displaced height in blue channel, got={center:?}"
    );
    assert!(
        max_rgba_diff(corner, plane_rgba) <= 1,
        "corner (4,4) must show z=0.50 plane, got={corner:?} expected={plane_rgba:?}"
    );
    assert!(
        (900..=1500).contains(&dome_pixels),
        "displaced dome coverage should be ~1160 pixels (got {dome_pixels})"
    );
    assert_eq!(dome_pixels + plane_pixels, IMG_W * IMG_H);

    eprintln!(
        "[entry859 PASS] tess_displacement_depth (`{}`): dome_px={dome_pixels} plane_px={plane_pixels} center={center:?} corner={corner:?} interior_checked={interior_checked} interior_max_diff={interior_max_diff}",
        caps.device_name,
    );

    cleanup_and_check_leaks(&mut exec, &res_ids, "tess_displacement_depth");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// =============================================================================
// Test 3: Conservative Rasterization + Multi-Draw ExecuteIndirect + Teardown Soak
// =============================================================================

#[test]
fn entry859_conservative_raster_multi_draw_indirect_teardown_soak_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("cons_indirect_teardown") else {
        return;
    };

    // --- Part A: Sub-pixel Conservative Rasterization vs Standard Rasterization ---
    const CONS_VS_HLSL: &str = r#"
struct VSIn {
    float4 pos : POSITION;
};
struct VSOut {
    float4 pos : SV_Position;
};
VSOut main(VSIn v) {
    VSOut o;
    o.pos = v.pos;
    return o;
}
"#;
    const CONS_PS_HLSL: &str = r#"
float4 main() : SV_Target {
    return float4(1.0, 0.5, 0.0, 1.0);
}
"#;
    let (cons_vs_spv, cons_vs_b) = compile_hlsl_stage(
        "entry859_cons_vs",
        CONS_VS_HLSL,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (cons_ps_spv, cons_ps_b) = compile_hlsl_stage(
        "entry859_cons_ps",
        CONS_PS_HLSL,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    // Helpers: pixel coordinates (px, py) in [0, 64] -> D3D12 NDC (x in [-1,1], y in [+1,-1]).
    let px_to_ndc = |p: f32| -> f32 { (p / IMG_W as f32) * 2.0 - 1.0 };
    let py_to_ndc = |p: f32| -> f32 { 1.0 - (p / IMG_H as f32) * 2.0 };
    // Triangle 0: sub-pixel triangle inside pixel (20, 20) avoiding center (20.5, 20.5).
    // Triangle 1: control triangle covering pixel (40, 40) center (40.5, 40.5).
    let cons_verts: [[f32; 4]; 6] = [
        [px_to_ndc(20.08), py_to_ndc(20.08), 0.0, 1.0],
        [px_to_ndc(20.38), py_to_ndc(20.08), 0.0, 1.0],
        [px_to_ndc(20.08), py_to_ndc(20.38), 0.0, 1.0],
        [px_to_ndc(39.0), py_to_ndc(39.0), 0.0, 1.0],
        [px_to_ndc(43.0), py_to_ndc(39.0), 0.0, 1.0],
        [px_to_ndc(39.0), py_to_ndc(43.0), 0.0, 1.0],
    ];
    let cons_vb_bytes: Vec<u8> = cons_verts
        .iter()
        .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
        .collect();

    // --- Part B: Multi-Draw ExecuteIndirect (SetRootConstants + DrawIndexedInstanced) ---
    const IND_VS_HLSL: &str = r#"
cbuffer DrawTransform : register(b0) {
    float4 gRect; // (x0_ndc, y0_ndc, width_ndc, height_ndc)
};
struct VSIn {
    float2 unit_pos : POSITION;
};
struct VSOut {
    float4 pos : SV_Position;
};
VSOut main(VSIn v) {
    VSOut o;
    float2 ndc = gRect.xy + v.unit_pos * gRect.zw;
    o.pos = float4(ndc, 0.0, 1.0);
    return o;
}
"#;
    const IND_PS_HLSL: &str = r#"
cbuffer DrawColor : register(b0) {
    float4 gColor;
};
float4 main() : SV_Target {
    return gColor;
}
"#;
    let (ind_vs_spv, ind_vs_b) = compile_hlsl_stage(
        "entry859_ind_vs",
        IND_VS_HLSL,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ind_ps_spv, ind_ps_b) = compile_hlsl_stage(
        "entry859_ind_ps",
        IND_PS_HLSL,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let vs_b0 = find_binding(&ind_vs_b, &[0], 0);
    let ps_b0 = find_binding(&ind_ps_b, &[0], 0);

    // Unit quad VB (4 vertices) + IB (6 u16 indices).
    let unit_quad_verts: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let ind_vb_bytes: Vec<u8> = unit_quad_verts
        .iter()
        .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
        .collect();
    let quad_indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
    let ind_ib_bytes: Vec<u8> = quad_indices.iter().flat_map(|i| i.to_le_bytes()).collect();

    // 6 indirect records (stride = 64 bytes: 16B VS RC + 16B PS RC + 20B DrawIndexed + 12B pad),
    // clamped by count buffer = 4.
    const NUM_RECORDS: u32 = 6;
    const ACTIVE_COUNT: u32 = 4;
    const INDIRECT_STRIDE: u32 = 64;
    let tile_colors: [[f32; 4]; 6] = [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
        [1.0, 0.0, 1.0, 1.0], // clamped out by count_buf = 4
        [0.0, 1.0, 1.0, 1.0], // clamped out by count_buf = 4
    ];
    let mut ind_arg_bytes = Vec::with_capacity((NUM_RECORDS * INDIRECT_STRIDE) as usize);
    for (i, color) in tile_colors.iter().enumerate() {
        let tx = (i as u32) * 10 + 2; // 8x8 tiles at x = 2, 12, 22, 32, 42, 52; y = 24..32
        let x0 = px_to_ndc(tx as f32);
        let y0 = py_to_ndc(32.0);
        let w_ndc = (8.0 / IMG_W as f32) * 2.0;
        let h_ndc = (8.0 / IMG_H as f32) * 2.0;
        // 16B VS root constants (gRect)
        for f in [x0, y0, w_ndc, h_ndc] {
            ind_arg_bytes.extend_from_slice(&f.to_le_bytes());
        }
        // 16B PS root constants (gColor)
        for &f in color {
            ind_arg_bytes.extend_from_slice(&f.to_le_bytes());
        }
        // 20B D3D12_DRAW_INDEXED_ARGUMENTS: (index_count=6, instance_count=1, first_index=0, vertex_offset=0, first_instance=0)
        for w in [6u32, 1u32, 0u32, 0u32, 0u32] {
            ind_arg_bytes.extend_from_slice(&w.to_le_bytes());
        }
        // 12B padding to stride = 64
        ind_arg_bytes.extend_from_slice(&[0u8; 12]);
    }
    let ind_count_bytes = ACTIVE_COUNT.to_le_bytes().to_vec();

    let rt_pitch = aligned_pitch(IMG_W * 4);
    let rt_rb_bytes = u64::from(rt_pitch * IMG_H);

    const ID_CONS_VB: u64 = 859_301;
    const ID_RT_STD: u64 = 859_302;
    const ID_RT_CONS: u64 = 859_303;
    const ID_RB_STD: u64 = 859_304;
    const ID_RB_CONS: u64 = 859_305;
    const ID_IND_VB: u64 = 859_306;
    const ID_IND_IB: u64 = 859_307;
    const ID_IND_ARGS: u64 = 859_308;
    const ID_IND_COUNT: u64 = 859_309;
    const ID_RT_IND: u64 = 859_310;
    const ID_RB_IND: u64 = 859_311;

    const PSO_STD: u64 = 859_300;
    const PSO_CONS: u64 = 859_301;
    const PSO_IND: u64 = 859_302;

    let res_ids = [
        ID_CONS_VB,
        ID_RT_STD,
        ID_RT_CONS,
        ID_RB_STD,
        ID_RB_CONS,
        ID_IND_VB,
        ID_IND_IB,
        ID_IND_ARGS,
        ID_IND_COUNT,
        ID_RT_IND,
        ID_RB_IND,
    ];
    let resources = vec![
        make_buffer_spec(ID_CONS_VB, cons_vb_bytes.len() as u64, true, false),
        make_tex2d_spec(
            ID_RT_STD,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            ID_RT_CONS,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(ID_RB_STD, rt_rb_bytes, false, true),
        make_buffer_spec(ID_RB_CONS, rt_rb_bytes, false, true),
        make_buffer_spec(ID_IND_VB, ind_vb_bytes.len() as u64, true, false),
        make_buffer_spec(ID_IND_IB, ind_ib_bytes.len() as u64, true, false),
        make_buffer_spec(ID_IND_ARGS, ind_arg_bytes.len() as u64, true, false),
        make_buffer_spec(ID_IND_COUNT, ind_count_bytes.len() as u64, true, false),
        make_tex2d_spec(
            ID_RT_IND,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(ID_RB_IND, rt_rb_bytes, false, true),
    ];

    let cons_vs_inputs = vec![("POSITION".to_string(), 0, 0)];
    let cons_input = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_string(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];
    let pso_std = make_gfx_pso(
        PSO_STD,
        cons_vs_spv.clone(),
        cons_ps_spv.clone(),
        cons_vs_inputs.clone(),
        cons_input.clone(),
        merge_bindings(&[&cons_vs_b, &cons_ps_b]),
        false,
        false,
        D3D12_COMPARISON_FUNC_NEVER,
    );
    let pso_cons = make_gfx_pso(
        PSO_CONS,
        cons_vs_spv,
        cons_ps_spv,
        cons_vs_inputs,
        cons_input,
        merge_bindings(&[&cons_vs_b, &cons_ps_b]),
        false,
        false,
        D3D12_COMPARISON_FUNC_NEVER,
    );
    if caps.has_cons {
        exec.set_graphics_pso_conservative_raster(PSO_CONS, D3d12ExecConservativeRasterMode::On);
    }

    let pso_ind = make_gfx_pso(
        PSO_IND,
        ind_vs_spv,
        ind_ps_spv,
        vec![("POSITION".to_string(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        merge_bindings(&[&ind_vs_b, &ind_ps_b]),
        false,
        false,
        D3D12_COMPARISON_FUNC_NEVER,
    );

    let cmds = vec![
        // Pass 1: Standard rasterization
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT_STD,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT_STD, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_CONS_VB, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_STD,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 2: Conservative rasterization (OVERESTIMATE)
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT_CONS,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT_CONS, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_CONS,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 3: Multi-Draw ExecuteIndirect with SetRootConstants + count_buf_id
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT_IND,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT_IND, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_IND_VB, 0, 8)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((ID_IND_IB, 0, DXGI_FORMAT_R16_UINT))),
        D3d12ExecCommand::ExecuteIndirect {
            pso_id: PSO_IND,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: vs_b0.spirv_binding,
                    kind: vs_b0.kind,
                    stages: SHADER_STAGE_VERTEX_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants {
                        words: vec![0u32; 4],
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: ps_b0.spirv_binding,
                    kind: ps_b0.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants {
                        words: vec![0u32; 4],
                    },
                },
            ],
            args: vec![
                D3d12ExecIndirectArg::SetRootConstants {
                    spirv_binding: vs_b0.spirv_binding,
                    dest_offset_in_32bit_values: 0,
                    num_32bit_values: 4,
                },
                D3d12ExecIndirectArg::SetRootConstants {
                    spirv_binding: ps_b0.spirv_binding,
                    dest_offset_in_32bit_values: 0,
                    num_32bit_values: 4,
                },
                D3d12ExecIndirectArg::DrawIndexedInstanced,
            ],
            arg_buf_id: ID_IND_ARGS,
            arg_offset: 0,
            count_buf_id: Some(ID_IND_COUNT),
            count_offset: 0,
            max_count: NUM_RECORDS,
            stride: INDIRECT_STRIDE,
        },
        // Readbacks
        barrier_cmd(
            ID_RT_STD,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_STD,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: ID_RT_STD,
            src_mip: 0,
            src_array_slice: 0,
        },
        barrier_cmd(
            ID_RT_CONS,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_CONS,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: ID_RT_CONS,
            src_mip: 0,
            src_array_slice: 0,
        },
        barrier_cmd(
            ID_RT_IND,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_IND,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: ID_RT_IND,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[
                (ID_CONS_VB, cons_vb_bytes.as_slice()),
                (ID_IND_VB, ind_vb_bytes.as_slice()),
                (ID_IND_IB, ind_ib_bytes.as_slice()),
                (ID_IND_ARGS, ind_arg_bytes.as_slice()),
                (ID_IND_COUNT, ind_count_bytes.as_slice()),
            ],
            &[
                (ID_RB_STD, rt_rb_bytes as usize),
                (ID_RB_CONS, rt_rb_bytes as usize),
                (ID_RB_IND, rt_rb_bytes as usize),
            ],
            &[pso_std, pso_cons, pso_ind],
            &[],
            &cmds,
            None,
        )
        .expect("conservative raster + multi-draw ExecuteIndirect batch must succeed");

    let img_std = find_rb(&batch.readback_buffers, ID_RB_STD);
    let img_cons = find_rb(&batch.readback_buffers, ID_RB_CONS);
    let img_ind = find_rb(&batch.readback_buffers, ID_RB_IND);

    let orange = [255u8, 128u8, 0u8, 255u8];
    let black = [0u8, 0u8, 0u8, 255u8];

    let std_subpx = read_rgba8(img_std, rt_pitch, 20, 20);
    let std_ctrl = read_rgba8(img_std, rt_pitch, 40, 40);
    let cons_subpx = read_rgba8(img_cons, rt_pitch, 20, 20);
    let cons_ctrl = read_rgba8(img_cons, rt_pitch, 40, 40);

    assert_eq!(
        std_subpx, black,
        "standard raster must NOT cover sub-pixel triangle"
    );
    assert!(
        max_rgba_diff(std_ctrl, orange) <= 1,
        "standard raster must cover control triangle at (40,40), got={std_ctrl:?}"
    );
    assert!(
        max_rgba_diff(cons_ctrl, orange) <= 1,
        "conservative raster must cover control triangle at (40,40), got={cons_ctrl:?}"
    );
    if caps.has_cons {
        assert!(
            max_rgba_diff(cons_subpx, orange) <= 1,
            "conservative raster OVERESTIMATE must cover sub-pixel triangle at (20,20), got={cons_subpx:?}"
        );
    }

    // Verify Multi-Draw ExecuteIndirect tiles 0..4 shaded and tiles 4..6 clamped untouched.
    for (i, color) in tile_colors.iter().enumerate() {
        let cx = (i as u32) * 10 + 6;
        let cy = 28u32;
        let got = read_rgba8(img_ind, rt_pitch, cx, cy);
        if (i as u32) < ACTIVE_COUNT {
            let expected = [
                quantize_unorm8(color[0]),
                quantize_unorm8(color[1]),
                quantize_unorm8(color[2]),
                255u8,
            ];
            assert!(
                max_rgba_diff(got, expected) <= 1,
                "indirect tile {i} at ({cx},{cy}) mismatch: got={got:?} expected={expected:?}"
            );
        } else {
            assert_eq!(
                got, black,
                "clamped indirect tile {i} at ({cx},{cy}) must remain black, got={got:?}"
            );
        }
    }

    // --- Part C: Rapid Create/Submit/Destroy Lifecycle & Placed-Heap Teardown Soak (Issue #82) ---
    let mut soak_ids = Vec::new();
    for iter in 0..16u64 {
        let base = 859_500 + iter * 10;
        let heap_id = 859_900 + iter;
        let placed_buf_id = base + 1;
        let transient_rt_id = base + 2;
        let heap_spec = D3d12ExecHeapSpec {
            id: heap_id,
            size_bytes: 256 * 1024,
            host_visible: true,
        };
        let iter_res = vec![
            D3d12ExecResourceSpec {
                id: placed_buf_id,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 4096,
                    is_upload: true,
                    is_readback: false,
                },
                placed_heap: Some((heap_id, 0)),
            },
            make_tex2d_spec(
                transient_rt_id,
                16,
                16,
                1,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                false,
                true,
            ),
        ];
        let payload = vec![0xA5u8; 64];
        let iter_cmds = vec![D3d12ExecCommand::ClearRtv {
            resource_id: transient_rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [(iter as f32) / 16.0, 0.25, 0.5, 1.0],
            rects: Vec::new(),
        }];
        exec.create_heap(heap_spec)
            .unwrap_or_else(|e| panic!("soak iter {iter} create_heap failed: {e:?}"));
        exec.execute_batch(
            &iter_res,
            &[(placed_buf_id, payload.as_slice())],
            &[],
            &[],
            &[],
            &iter_cmds,
            None,
        )
        .unwrap_or_else(|e| panic!("soak iter {iter} failed: {e:?}"));

        // Immediately destroy resources and heap cleanly across iterations.
        exec.destroy_resource(placed_buf_id);
        exec.destroy_resource(transient_rt_id);
        exec.destroy_heap(heap_id);
        soak_ids.push(placed_buf_id);
        soak_ids.push(transient_rt_id);
    }

    eprintln!(
        "[entry859 PASS] cons_indirect_teardown (`{}`): has_cons={} std_subpx={std_subpx:?} cons_subpx={cons_subpx:?} indirect_tiles={ACTIVE_COUNT}/{NUM_RECORDS} soak_iters=16",
        caps.device_name,
        caps.has_cons,
    );

    cleanup_and_check_leaks(&mut exec, &res_ids, "cons_indirect_teardown");
    // Drop primary executor cleanly.
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);

    // Issue #82 teardown-order regression: drop a fresh executor while a placed resource on a
    // live heap has just been queued for destruction (pending_res_destroys must be destroyed
    // BEFORE self.heaps frees VkDeviceMemory).
    if let Some((mut exec2, _, cache_dir2)) = open_executor("issue82_drop_order") {
        let heap = D3d12ExecHeapSpec {
            id: 859_999,
            size_bytes: 256 * 1024,
            host_visible: true,
        };
        let placed = D3d12ExecResourceSpec {
            id: 859_998,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 4096,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: Some((859_999, 0)),
        };
        let rt = make_tex2d_spec(859_997, 16, 16, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true);
        let data = vec![0x5Au8; 64];
        let cmds = vec![D3d12ExecCommand::ClearRtv {
            resource_id: 859_997,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.1, 0.2, 0.3, 1.0],
            rects: Vec::new(),
        }];
        exec2
            .create_heap(heap)
            .expect("issue82 drop-order create_heap must succeed");
        exec2
            .execute_batch(
                &[placed, rt],
                &[(859_998, data.as_slice())],
                &[],
                &[],
                &[],
                &cmds,
                None,
            )
            .expect("issue82 drop-order setup batch must succeed");
        // Destroy placed resource right before dropping exec2 while heap is still live.
        exec2.destroy_resource(859_998);
        exec2.destroy_resource(859_997);
        drop(exec2);
        let _ = std::fs::remove_dir_all(&cache_dir2);
    }
}
