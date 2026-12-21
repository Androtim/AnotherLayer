//! Entry #466: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E suite covering:
//! 1. Entry #464 source-level scalarized DX12U bitfield ops (`bfi`, `ibfe`, `ubfe`)
//!    across `ms_6_5`, `as_6_5`, and `lib_6_5` directly from HLSL without needing the
//!    RHI vector-bitfield legalizer rewrite, matching CPU ground truth bit-exact.
//! 2. Entry #464 SM 6.6 wave vote, ballot, match, and shuffle intrinsics
//!    (`WaveActiveBallot`, `WaveActiveAllEqual`, `WaveActiveAllTrue`, `WaveActiveAnyTrue`,
//!    `WaveIsFirstLane`, `WaveMatch`, and `WaveReadLaneAt` scalar and vec2/3/4) across
//!    `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5` with subgroup-size-independent
//!    CPU verification.
//! 3. Entry #464 `Interlocked*` atomics on `RWTexture1D`, `RWTexture2D`, `RWTexture3D`,
//!    and `RWTexture2DArray` (`InterlockedAdd`, `And`, `Or`, `Xor`, `Min`, `Max`,
//!    `Exchange`, `CompareExchange`, `CompareStore`) for both `uint` (`R32_UINT`) and
//!    `int` (`R32_SINT`) across `cs_6_6`, `ps_6_6`, `ms_6_5`, and `lib_6_5`.
//! 4. Complex multi-parameter root signatures combining 32-bit inline root constants,
//!    root CBV/SRV/UAV descriptors, SRV/UAV/Sampler descriptor tables, and 4 distinct
//!    static samplers inside one chained compute + graphics workflow.

use al_rhi::d3d12_vk_exec::{
    pack_sbt_buffer, D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec,
    D3d12ExecGraphicsPsoSpec, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecRtAsInputs,
    D3d12ExecRtDispatchTableRegion, D3d12ExecRtGeomSpec, D3d12ExecRtHitGroupSpec,
    D3d12ExecRtPsoSpec, D3d12ExecRtShaderSpec, D3d12ExecRtShaderStage, D3d12ExecRtTriangleGeomSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, SbtAlignment, SbtRecord,
    AS_SPIRV_BINDING_OFFSET, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_R32_SINT: u32 = 43;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CMP_LESS: u32 = 2;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE1D: u32 = 2;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
const D3D12_UAV_DIMENSION_TEXTURE3D: u32 = 8;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_TEXTURE_ADDRESS_MODE_WRAP: u32 = 1;
const D3D12_TEXTURE_ADDRESS_MODE_MIRROR: u32 = 2;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_TEXTURE_ADDRESS_MODE_BORDER: u32 = 4;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_TASK_EXT: u32 = 0x40;
const SHADER_STAGE_MESH_EXT: u32 = 0x80;
const SHADER_STAGE_ALL_RT_KHR: u32 = 0x3F00;

// SPIR-V opcodes for scalar bitfield verification.
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_VECTOR: u16 = 23;
const OP_CONSTANT: u16 = 43;
const OP_BIT_FIELD_INSERT: u16 = 201;
const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
const OP_BIT_FIELD_U_EXTRACT: u16 = 203;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry466_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    info: VulkanAdapterInfo,
    supports_mesh: bool,
    supports_task: bool,
    supports_rt_pipeline: bool,
}

impl Drop for TestEnv {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.cache_dir);
    }
}

fn init_env(label: &str) -> Option<TestEnv> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry466::{label}] SKIP: Vulkan init failed: {e}");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_mesh = vk_dev.supports_mesh_shader();
    let supports_task = vk_dev.supports_task_shader();
    let supports_rt_pipeline = info.capabilities.ray_tracing_pipeline;
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    eprintln!(
        "[entry466::{label}] adapter={} vendor=0x{:x} mesh={} task={} rt={} customBorder={}",
        info.device_name,
        info.vendor_id,
        supports_mesh,
        supports_task,
        supports_rt_pipeline,
        info.custom_border_color,
    );
    Some(TestEnv {
        exec,
        cache_dir,
        info,
        supports_mesh,
        supports_task,
        supports_rt_pipeline,
    })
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

fn convert_bindings(bindings: &[DxbcSpirvBinding]) -> Vec<D3d12ExecShaderBindingSpec> {
    bindings
        .iter()
        .map(|b| D3d12ExecShaderBindingSpec {
            kind: binding_kind_code(b.kind),
            register: b.register,
            space: b.space,
            spirv_binding: b.spirv_binding,
        })
        .collect()
}

fn merge_bindings(groups: &[Vec<D3d12ExecShaderBindingSpec>]) -> Vec<D3d12ExecShaderBindingSpec> {
    let mut merged: Vec<D3d12ExecShaderBindingSpec> = Vec::new();
    for g in groups {
        for b in g {
            if let Some(existing) = merged
                .iter_mut()
                .find(|m| m.spirv_binding == b.spirv_binding)
            {
                assert_eq!(
                    existing.kind, b.kind,
                    "binding conflict at spirv_binding {}: {} vs {}",
                    b.spirv_binding, existing.kind, b.kind
                );
            } else {
                merged.push(*b);
            }
        }
    }
    merged
}

fn find_binding(bindings: &[DxbcSpirvBinding], kind: DxbcBindingKind, reg: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg)
        .unwrap_or_else(|| panic!("missing binding kind={kind:?} reg={reg} in {bindings:?}"))
        .spirv_binding
}

fn compile_hlsl_stage_raw(
    label: &str,
    source: &str,
    entry_point: &str,
    target: &str,
    binding_shift: u32,
) -> (Vec<u32>, Vec<u32>, Vec<DxbcSpirvBinding>) {
    let compiled = compile_hlsl_to_spirv(
        source,
        &HlslCompileOptions {
            source_name: label,
            entry_point,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| {
        panic!("[{label}] compile_hlsl_to_spirv({target}::{entry_point}) failed: {e}")
    });
    let raw_words = compiled.spirv.words.clone();
    validate_spirv(&raw_words)
        .unwrap_or_else(|e| panic!("[{label}] pre-opt validate_spirv({target}) failed: {e}"));
    let (opt_words, _) = optimize_spirv_with_stats(raw_words.clone())
        .unwrap_or_else(|e| panic!("[{label}] optimize_spirv_with_stats({target}) failed: {e}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("[{label}] post-opt validate_spirv({target}) failed: {e}"));
    if binding_shift == 0 {
        (raw_words, opt_words, compiled.bindings)
    } else {
        let mut shifted = opt_words;
        shift_spirv_bindings(&mut shifted, binding_shift);
        let mut shifted_bindings = compiled.bindings;
        for b in &mut shifted_bindings {
            b.spirv_binding = b.spirv_binding.saturating_add(binding_shift);
        }
        validate_spirv(&shifted)
            .unwrap_or_else(|e| panic!("[{label}] shifted validate_spirv({target}) failed: {e}"));
        (raw_words, shifted, shifted_bindings)
    }
}

fn compile_hlsl_stage(
    label: &str,
    source: &str,
    entry_point: &str,
    target: &str,
    binding_shift: u32,
) -> (Vec<u32>, Vec<DxbcSpirvBinding>) {
    let (_, opt, bindings) =
        compile_hlsl_stage_raw(label, source, entry_point, target, binding_shift);
    (opt, bindings)
}

fn iter_spv(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        out.push((op, &words[i + 1..i + wc]));
        i += wc;
    }
    out
}

fn assert_bitfield_ops_scalar(words: &[u32], label: &str) -> (usize, usize, usize) {
    let mut int_types = BTreeSet::new();
    let mut vec_types = BTreeSet::new();
    let mut id_types = BTreeMap::new();
    for (op, ops) in iter_spv(words) {
        match op {
            OP_TYPE_INT if ops.len() >= 2 => {
                int_types.insert(ops[0]);
            }
            OP_TYPE_VECTOR if ops.len() >= 2 => {
                vec_types.insert(ops[0]);
            }
            OP_CONSTANT if ops.len() >= 2 => {
                id_types.insert(ops[1], ops[0]);
            }
            0..=11 | 13..=40 | 47 | 50 | 51 | 56 | 62 | 71..=76 | 99 | 224..=226 | 245..=255 => {}
            _ => {
                if ops.len() >= 2 && (int_types.contains(&ops[0]) || vec_types.contains(&ops[0])) {
                    id_types.insert(ops[1], ops[0]);
                }
            }
        }
    }
    let mut n_ins = 0usize;
    let mut n_sext = 0usize;
    let mut n_uext = 0usize;
    for (op, ops) in iter_spv(words) {
        let (name, res_ty, off_id, cnt_id) = match op {
            OP_BIT_FIELD_INSERT => {
                n_ins += 1;
                ("OpBitFieldInsert", ops[0], ops[4], ops[5])
            }
            OP_BIT_FIELD_S_EXTRACT => {
                n_sext += 1;
                ("OpBitFieldSExtract", ops[0], ops[3], ops[4])
            }
            OP_BIT_FIELD_U_EXTRACT => {
                n_uext += 1;
                ("OpBitFieldUExtract", ops[0], ops[3], ops[4])
            }
            _ => continue,
        };
        assert!(
            int_types.contains(&res_ty) && !vec_types.contains(&res_ty),
            "[{label}] {name} result type %{res_ty} must be scalar integer"
        );
        for (op_name, op_id) in [("Offset", off_id), ("Count", cnt_id)] {
            let ty = id_types
                .get(&op_id)
                .copied()
                .unwrap_or_else(|| panic!("[{label}] {name} {op_name} %{op_id} untyped"));
            assert!(
                int_types.contains(&ty) && !vec_types.contains(&ty),
                "[{label}] {name} {op_name} %{op_id} must be scalar integer, got %{ty}"
            );
        }
    }
    (n_ins, n_sext, n_uext)
}

fn buf_spec(id: u64, size_bytes: u64, is_upload: bool, is_readback: bool) -> D3d12ExecResourceSpec {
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

fn tex_2d(id: u64, width: u32, height: u32, dxgi_format: u32) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth: false,
            is_rtv: true,
        },
        placed_heap: None,
    }
}

fn tex_dim(
    id: u64,
    dimension: u32,
    width: u32,
    height: u32,
    depth_or_array_size: u32,
    dxgi_format: u32,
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
            is_depth: false,
            is_rtv: false,
        },
        placed_heap: None,
    }
}

fn rt_full(id: u64) -> D3d12ExecRenderTarget {
    D3d12ExecRenderTarget {
        resource_id: id,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    }
}

fn default_stencil_desc() -> D3d12ExecStencilOpDesc {
    D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_CMP_ALWAYS,
    }
}

fn base_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_arr = [0u32; 8];
    rtv_arr[0] = rtv_format;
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
        depth_func: D3D12_CMP_LESS,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: default_stencil_desc(),
        back_stencil: default_stencil_desc(),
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
        write_mask: [0xF; 8],
        num_rts: 1,
        rtv_formats: rtv_arr,
        dsv_format: 0,
    }
}

fn mesh_pso(
    id: u64,
    as_spirv: Option<Vec<u32>>,
    ms_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut p = base_gfx_pso(id, Vec::new(), ps_spirv, bindings, rtv_format);
    p.as_spirv = as_spirv;
    p.ms_spirv = Some(ms_spirv);
    p
}

fn cbv_buf_slot(binding: u32, res_id: u64, size: u64, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 0,
        stages,
        payload: D3d12ExecResolvedBinding::UniformBuffer {
            resource_id: res_id,
            offset: 0,
            size,
        },
    }
}

fn inline_const_slot(binding: u32, words: Vec<u32>, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 0,
        stages,
        payload: D3d12ExecResolvedBinding::InlineConstants { words },
    }
}

fn srv_buf_slot(binding: u32, res_id: u64, size: u64, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 2,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: res_id,
            offset: 0,
            size,
        },
    }
}

fn uav_buf_slot(binding: u32, res_id: u64, size: u64, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 4,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: res_id,
            offset: 0,
            size,
        },
    }
}

fn storage_img_slot(
    binding: u32,
    res_id: u64,
    array_size: u32,
    view_dimension: u32,
    stages: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 10,
        stages,
        payload: D3d12ExecResolvedBinding::StorageImage {
            resource_id: res_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size,
            view_dimension,
        },
    }
}

fn tex2d_srv_slot(binding: u32, res_id: u64, dxgi_format: u32, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 1,
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id: res_id,
            most_detailed_mip: 0,
            mip_levels: 1,
            dxgi_format,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: 0x1688,
            first_array_slice: 0,
            array_size: 1,
        },
    }
}

fn sampler_slot(
    binding: u32,
    filter: u32,
    address_mode: u32,
    border_color: u32,
    custom_border_rgba: Option<[f32; 4]>,
    stages: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 3,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter,
            address_u: address_mode,
            address_v: address_mode,
            address_w: address_mode,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 0,
            border_color,
            custom_border_rgba,
            min_lod: 0.0,
            max_lod: 0.0,
        },
    }
}

fn as_slot(binding: u32, res_id: u64, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 11,
        stages,
        payload: D3d12ExecResolvedBinding::AccelerationStructure {
            resource_id: res_id,
            offset: 0,
        },
    }
}

fn readback_bytes(res: &al_rhi::d3d12_vk_exec::D3d12ExecBatchResult, id: u64) -> &[u8] {
    &res.readback_buffers
        .iter()
        .find(|(bid, _)| *bid == id)
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
        .1
}

fn u32_at(buf: &[u8], word_idx: usize) -> u32 {
    let o = word_idx * 4;
    u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]])
}

fn i32_at(buf: &[u8], word_idx: usize) -> i32 {
    u32_at(buf, word_idx) as i32
}

fn f32_at(buf: &[u8], word_idx: usize) -> f32 {
    f32::from_bits(u32_at(buf, word_idx))
}

fn pixel_rgba8(buf: &[u8], row_pitch: u32, x: u32, y: u32) -> [u8; 4] {
    let off = (y * row_pitch + x * 4) as usize;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

fn check_rgba_near(actual: [u8; 4], expected: [u8; 4], tol: u8, label: &str) {
    for c in 0..4 {
        let diff = actual[c].abs_diff(expected[c]);
        assert!(
            diff <= tol,
            "[{label}] ch{c} mismatch: actual={actual:?} expected={expected:?} (tol={tol})"
        );
    }
}

fn pack_u32_slice(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn build_single_tri_rt(
    exec: &mut D3d12VkExecutor,
    info: &VulkanAdapterInfo,
    rt_pso_id: u64,
    shaders: Vec<D3d12ExecRtShaderSpec>,
    base_res_id: u64,
    resources: &mut Vec<D3d12ExecResourceSpec>,
    uploads: &mut Vec<(u64, Vec<u8>)>,
    cmds: &mut Vec<D3d12ExecCommand>,
) -> (u64, u64, SbtLayoutWrap) {
    let hit_groups = vec![D3d12ExecRtHitGroupSpec {
        name: "TriHG".to_owned(),
        group_type: 0,
        closest_hit_export: shaders
            .iter()
            .find(|s| s.stage == D3d12ExecRtShaderStage::ClosestHit)
            .map(|s| s.export_name.clone()),
        any_hit_export: None,
        intersection_export: None,
    }];
    let spec = D3d12ExecRtPsoSpec {
        id: rt_pso_id,
        shaders: shaders.clone(),
        hit_groups,
        max_recursion_depth: 1,
    };
    let handles = exec.ensure_rt_pso(&spec).expect("ensure_rt_pso");
    let align = SbtAlignment::from_adapter_props(
        info.rt_shader_group_handle_size,
        info.rt_shader_group_handle_alignment,
        info.rt_shader_group_base_alignment,
    );
    let rg_name = shaders
        .iter()
        .find(|s| s.stage == D3d12ExecRtShaderStage::RayGeneration)
        .expect("RayGen shader")
        .export_name
        .as_str();
    let ms_name = shaders
        .iter()
        .find(|s| s.stage == D3d12ExecRtShaderStage::Miss)
        .expect("Miss shader")
        .export_name
        .as_str();
    let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
        align,
        SbtRecord::handle_only(&handles[rg_name]),
        &[SbtRecord::handle_only(&handles[ms_name])],
        &[SbtRecord::handle_only(&handles["TriHG"])],
        &[],
    )
    .expect("pack_sbt_buffer");

    let vb_id = base_res_id;
    let blas_id = base_res_id + 1;
    let tlas_id = base_res_id + 2;
    let scratch_id = base_res_id + 3;
    let inst_id = base_res_id + 4;
    let sbt_id = base_res_id + 5;

    let tri_verts: [f32; 9] = [-2.0, -2.0, 2.0, 2.0, -2.0, 2.0, 0.0, 2.0, 2.0];
    let mut vb_bytes = Vec::with_capacity(36);
    for v in tri_verts {
        vb_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let geom = vec![D3d12ExecRtGeomSpec::Triangles(
        D3d12ExecRtTriangleGeomSpec {
            vertex_res_id: vb_id,
            vertex_offset: 0,
            vertex_count: 3,
            vertex_stride: 12,
            vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
            index_res_id: None,
            index_offset: 0,
            index_count: 0,
            index_format: 0,
            opaque: true,
        },
    )];
    let blas_info = exec
        .query_rt_as_prebuild_info_geoms(false, &geom, 0)
        .expect("BLAS prebuild");
    let tlas_info = exec
        .query_rt_as_prebuild_info(true, &[], 1)
        .expect("TLAS prebuild");

    let mut inst_bytes = [0u8; 64];
    for (i, val) in [
        1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    ]
    .iter()
    .enumerate()
    {
        inst_bytes[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
    }
    inst_bytes[48..52].copy_from_slice(&(0xFFu32 << 24).to_le_bytes());

    resources.extend([
        buf_spec(vb_id, 256, true, false),
        buf_spec(
            blas_id,
            blas_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        buf_spec(
            tlas_id,
            tlas_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        buf_spec(
            scratch_id,
            blas_info
                .scratch_data_size_bytes
                .max(tlas_info.scratch_data_size_bytes)
                .max(65536),
            false,
            false,
        ),
        buf_spec(inst_id, 256, true, false),
        buf_spec(sbt_id, sbt_bytes.len().max(256) as u64, true, false),
    ]);
    uploads.push((vb_id, vb_bytes));
    uploads.push((inst_id, inst_bytes.to_vec()));
    uploads.push((sbt_id, sbt_bytes));

    cmds.extend([
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: blas_id,
            dst_offset: 0,
            scratch_res_id: scratch_id,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::BottomLevelGeometries(geom),
        },
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: tlas_id,
            dst_offset: 0,
            scratch_res_id: scratch_id,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                instance_buf_id: inst_id,
                instance_buf_offset: 0,
                instance_count: 1,
                instance_blas_targets: vec![(blas_id, 0)],
            },
        },
    ]);

    (
        tlas_id,
        sbt_id,
        SbtLayoutWrap {
            raygen: D3d12ExecRtDispatchTableRegion {
                res_id: sbt_id,
                offset: sbt_layout.raygen.offset,
                size: sbt_layout.raygen.size,
                stride: sbt_layout.raygen.stride,
            },
            miss: D3d12ExecRtDispatchTableRegion {
                res_id: sbt_id,
                offset: sbt_layout.miss.offset,
                size: sbt_layout.miss.size,
                stride: sbt_layout.miss.stride,
            },
            hit_group: D3d12ExecRtDispatchTableRegion {
                res_id: sbt_id,
                offset: sbt_layout.hit_group.offset,
                size: sbt_layout.hit_group.size,
                stride: sbt_layout.hit_group.stride,
            },
            callable: D3d12ExecRtDispatchTableRegion::default(),
        },
    )
}

struct SbtLayoutWrap {
    raygen: D3d12ExecRtDispatchTableRegion,
    miss: D3d12ExecRtDispatchTableRegion,
    hit_group: D3d12ExecRtDispatchTableRegion,
    callable: D3d12ExecRtDispatchTableRegion,
}

// ============================================================================
// CPU Ground Truth for Entry #464 DX12U Bitfield Ops (bfi, ubfe, ibfe)
// ============================================================================

fn cpu_bfi(width: u32, offset: u32, insert: u32, base: u32) -> u32 {
    let w = width & 0x1F;
    let o = offset & 0x1F;
    if w == 0 {
        return base;
    }
    let eff_w = w.min(32 - o);
    let mask = if eff_w == 32 {
        u32::MAX
    } else {
        ((1u32 << eff_w) - 1) << o
    };
    (base & !mask) | ((insert << o) & mask)
}

fn cpu_ubfe(width: u32, offset: u32, base: u32) -> u32 {
    let w = width & 0x1F;
    let o = offset & 0x1F;
    if w == 0 {
        return 0;
    }
    let eff_w = w.min(32 - o);
    let shifted = base >> o;
    if eff_w == 32 {
        shifted
    } else {
        shifted & ((1u32 << eff_w) - 1)
    }
}

fn cpu_ibfe(width: u32, offset: u32, base: i32) -> i32 {
    let w = width & 0x1F;
    let o = offset & 0x1F;
    if w == 0 {
        return 0;
    }
    let eff_w = w.min(32 - o);
    let shift_left = 32 - (o + eff_w);
    let shift_right = 32 - eff_w;
    (base << shift_left) >> shift_right
}

// ============================================================================
// Test 1: Source-Level Scalarized Bitfield Ops (ms_6_5, as_6_5, lib_6_5)
// ============================================================================

#[test]
fn entry466_scalarized_bitfield_ops_ms_as_lib_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("bitfield_scalar") else {
        return;
    };

    // Exercises scalar, vec2, vec3, vec4 plus width=0, offset+width>32, and MSB sign extension.
    let bf_body = r#"
uint4 w4 = uint4(tid.x == 0u ? 0u : (4u + (tid.x & 3u)), 5u, 12u, 20u);
uint4 o4 = uint4(tid.x == 0u ? 3u : (tid.x & 7u), 2u, 24u, 16u);
uint4 ins4 = uint4(0xA55Au ^ (tid.x * 0x1111u), 0xBEEFu, 0xCAFEu, 0xF00Du);
uint4 baseU4 = uint4(0x12345678u + tid.x * 0x01020304u, 0x87654321u ^ tid.x, 0xF1E2D3C4u, 0x0F0E0D0Cu);
int4 baseI4 = int4(
    asint(0x80F0AA55u ^ (tid.x * 0x01010101u)),
    (int)tid.x - 19,
    asint(0xF8765432u),
    asint(0x7654F210u)
);

uint b1 = bfi(w4.x, o4.x, ins4.x, baseU4.x);
uint2 b2 = bfi(w4.xy, o4.xy, ins4.xy, baseU4.xy);
uint3 b3 = bfi(w4.xyz, o4.xyz, ins4.xyz, baseU4.xyz);
uint4 b4 = bfi(w4, o4, ins4, baseU4);

uint u1 = ubfe(w4.x, o4.x, baseU4.x);
uint2 u2 = ubfe(w4.xy, o4.xy, baseU4.xy);
uint3 u3 = ubfe(w4.xyz, o4.xyz, baseU4.xyz);
uint4 u4 = ubfe(w4, o4, baseU4);

int i1 = ibfe(w4.x, o4.x, baseI4.x);
int2 i2 = ibfe(w4.xy, o4.xy, baseI4.xy);
int3 i3 = ibfe(w4.xyz, o4.xyz, baseI4.xyz);
int4 i4 = ibfe(w4, o4, baseI4);

uint foldB = b1 ^ (b2.x + b2.y * 3u) ^ (b3.x + b3.y * 5u + b3.z * 7u);
uint foldU = u1 ^ (u2.x + u2.y * 3u) ^ (u3.x + u3.y * 5u + u3.z * 7u);
uint foldI = asuint(i1) ^ asuint(i2.x + i2.y * 3) ^ asuint(i3.x + i3.y * 5 + i3.z * 7);

uint baseIdx = (tid.x & 7u) * 4u;
outBuf[baseIdx + 0u] = b4;
outBuf[baseIdx + 1u] = u4;
outBuf[baseIdx + 2u] = asuint(i4);
outBuf[baseIdx + 3u] = uint4(foldB, foldU, foldI, tid.x);
"#;

    let ps_pass_hlsl = r#"
float4 main(float4 pos : SV_Position) : SV_Target0 {
    return float4(0.25, 0.75, 0.5, 1.0);
}
"#;
    let ms_hlsl = format!(
        r#"
struct VOut {{ float4 pos : SV_Position; }};
RWStructuredBuffer<uint4> outBuf : register(u0);
[outputtopology("triangle")]
[numthreads(8, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, out vertices VOut verts[3], out indices uint3 tris[1]) {{
    SetMeshOutputCounts(3, 1);
    {bf_body}
    if (tid.x == 0u) {{
        verts[0].pos = float4(-1.0, -1.0, 0.0, 1.0);
        verts[1].pos = float4( 3.0, -1.0, 0.0, 1.0);
        verts[2].pos = float4(-1.0,  3.0, 0.0, 1.0);
        tris[0] = uint3(0u, 1u, 2u);
    }}
}}
"#
    );
    let as_hlsl = format!(
        r#"
struct Payload {{ uint val; }};
groupshared Payload gPay;
RWStructuredBuffer<uint4> outBuf : register(u0);
[numthreads(8, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    {bf_body}
    gPay.val = tid.x;
    DispatchMesh(1, 1, 1, gPay);
}}
"#
    );
    let ms_consumer_hlsl = r#"
struct Payload { uint val; };
struct VOut { float4 pos : SV_Position; };
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(in payload Payload pay, out vertices VOut verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    verts[0].pos = float4(-1.0, -1.0, 0.0, 1.0);
    verts[1].pos = float4( 3.0, -1.0, 0.0, 1.0);
    verts[2].pos = float4(-1.0,  3.0, 0.0, 1.0);
    tris[0] = uint3(0u, 1u, 2u);
}
"#;
    let lib_hlsl = format!(
        r#"
struct Payload {{ uint hit; }};
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<uint4> outBuf : register(u0);
[shader("raygeneration")]
void RayGen() {{
    uint3 tid = DispatchRaysIndex();
    {bf_body}
    if (tid.x == 0u) {{
        RayDesc ray;
        ray.Origin = float3(0.0, 0.0, 0.0);
        ray.Direction = float3(0.0, 0.0, 1.0);
        ray.TMin = 0.001;
        ray.TMax = 100.0;
        Payload p;
        p.hit = 0u;
        TraceRay(scene, 0u, 0xFFu, 0u, 0u, 0u, ray, p);
        outBuf[32u] = uint4(p.hit, 0x466u, 0u, 1u);
    }}
}}
[shader("closesthit")]
void ClosestHit(inout Payload p, in BuiltInTriangleIntersectionAttributes attr) {{
    uint r = bfi(8u, 8u, 0xABu, 0x00001234u);
    uint u = ubfe(8u, 8u, r);
    int s = ibfe(8u, 0u, asint(0x000000F2u));
    p.hit = r ^ u ^ asuint(s);
}}
[shader("miss")]
void Miss(inout Payload p) {{
    p.hit = 0xDEADu;
}}
"#
    );

    let verify_stage = |buf: &[u8], stage_name: &str| {
        for tid in 0u32..8 {
            let w4 = [if tid == 0 { 0u32 } else { 4 + (tid & 3) }, 5, 12, 20];
            let o4 = [if tid == 0 { 3u32 } else { tid & 7 }, 2, 24, 16];
            let ins4 = [0xA55Au32 ^ (tid * 0x1111), 0xBEEF, 0xCAFE, 0xF00D];
            let base_u4 = [
                0x1234_5678u32.wrapping_add(tid.wrapping_mul(0x0102_0304)),
                0x8765_4321u32 ^ tid,
                0xF1E2_D3C4u32,
                0x0F0E_0D0Cu32,
            ];
            let base_i4 = [
                (0x80F0_AA55u32 ^ tid.wrapping_mul(0x0101_0101)) as i32,
                (tid as i32) - 19,
                0xF876_5432u32 as i32,
                0x7654_F210u32 as i32,
            ];
            let mut b4 = [0u32; 4];
            let mut u4 = [0u32; 4];
            let mut i4 = [0i32; 4];
            for k in 0..4 {
                b4[k] = cpu_bfi(w4[k], o4[k], ins4[k], base_u4[k]);
                u4[k] = cpu_ubfe(w4[k], o4[k], base_u4[k]);
                i4[k] = cpu_ibfe(w4[k], o4[k], base_i4[k]);
            }
            let fold_b = b4[0]
                ^ b4[0].wrapping_add(b4[1].wrapping_mul(3))
                ^ b4[0]
                    .wrapping_add(b4[1].wrapping_mul(5))
                    .wrapping_add(b4[2].wrapping_mul(7));
            let fold_u = u4[0]
                ^ u4[0].wrapping_add(u4[1].wrapping_mul(3))
                ^ u4[0]
                    .wrapping_add(u4[1].wrapping_mul(5))
                    .wrapping_add(u4[2].wrapping_mul(7));
            let fold_i = (i4[0] as u32)
                ^ (i4[0].wrapping_add(i4[1].wrapping_mul(3)) as u32)
                ^ (i4[0]
                    .wrapping_add(i4[1].wrapping_mul(5))
                    .wrapping_add(i4[2].wrapping_mul(7)) as u32);
            let base = (tid as usize) * 16;
            for k in 0..4 {
                assert_eq!(
                    u32_at(buf, base + k),
                    b4[k],
                    "[{stage_name}] tid={tid} bfi[{k}] mismatch"
                );
                assert_eq!(
                    u32_at(buf, base + 4 + k),
                    u4[k],
                    "[{stage_name}] tid={tid} ubfe[{k}] mismatch"
                );
                assert_eq!(
                    i32_at(buf, base + 8 + k),
                    i4[k],
                    "[{stage_name}] tid={tid} ibfe[{k}] mismatch"
                );
            }
            assert_eq!(
                u32_at(buf, base + 12),
                fold_b,
                "[{stage_name}] tid={tid} foldB"
            );
            assert_eq!(
                u32_at(buf, base + 13),
                fold_u,
                "[{stage_name}] tid={tid} foldU"
            );
            assert_eq!(
                u32_at(buf, base + 14),
                fold_i,
                "[{stage_name}] tid={tid} foldI"
            );
            assert_eq!(
                u32_at(buf, base + 15),
                tid,
                "[{stage_name}] tid={tid} marker"
            );
        }
    };

    let mut resources = Vec::new();
    let mut uploads = Vec::new();
    let mut readbacks = Vec::new();
    let mut gfx_psos = Vec::new();
    let mut cmds = Vec::new();
    let mut ran_stages = 0u32;

    const OUT_MS: u64 = 10;
    const OUT_AS: u64 = 11;
    const OUT_LIB: u64 = 12;
    const RT_MS: u64 = 20;
    const RB_RT_MS: u64 = 21;
    let out_bytes = 64 * 16usize; // 64 uint4 slots

    // Compile and assert zero vector bitfield ops straight out of al-shader (pre-opt and post-opt).
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e466_bf_ps",
        ps_pass_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ms_raw, ms_spv, ms_b) =
        compile_hlsl_stage_raw("e466_bf_ms", &ms_hlsl, "main", "ms_6_5", 0);
    assert_eq!(
        assert_bitfield_ops_scalar(&ms_raw, "e466_bf_ms:raw"),
        (10, 10, 10),
        "ms_6_5 raw SPIR-V must emit 10 scalar bfi + 10 ibfe + 10 ubfe directly"
    );
    let ms_opt_counts = assert_bitfield_ops_scalar(&ms_spv, "e466_bf_ms:opt");
    assert!(ms_opt_counts.0 >= 1 && ms_opt_counts.1 >= 1 && ms_opt_counts.2 >= 1);
    let (as_raw, as_spv, as_b) = compile_hlsl_stage_raw(
        "e466_bf_as",
        &as_hlsl,
        "main",
        "as_6_5",
        AS_SPIRV_BINDING_OFFSET,
    );
    assert_eq!(
        assert_bitfield_ops_scalar(&as_raw, "e466_bf_as:raw"),
        (10, 10, 10),
        "as_6_5 raw SPIR-V must emit 10 scalar bfi + 10 ibfe + 10 ubfe directly"
    );
    let as_opt_counts = assert_bitfield_ops_scalar(&as_spv, "e466_bf_as:opt");
    assert!(as_opt_counts.0 >= 1 && as_opt_counts.1 >= 1 && as_opt_counts.2 >= 1);
    let (msc_spv, msc_b) = compile_hlsl_stage("e466_bf_msc", ms_consumer_hlsl, "main", "ms_6_5", 0);
    let (rg_raw, rg_spv, rg_b) =
        compile_hlsl_stage_raw("e466_bf_rg", &lib_hlsl, "RayGen", "lib_6_5", 0);
    assert_eq!(
        assert_bitfield_ops_scalar(&rg_raw, "e466_bf_rg:raw"),
        (10, 10, 10),
        "lib_6_5 RayGen raw SPIR-V must emit 10 scalar bfi + 10 ibfe + 10 ubfe directly"
    );
    let rg_opt_counts = assert_bitfield_ops_scalar(&rg_spv, "e466_bf_rg:opt");
    assert!(rg_opt_counts.0 >= 1 && rg_opt_counts.1 >= 1 && rg_opt_counts.2 >= 1);
    let (ch_raw, ch_spv, ch_b) =
        compile_hlsl_stage_raw("e466_bf_ch", &lib_hlsl, "ClosestHit", "lib_6_5", 0);
    assert_eq!(
        assert_bitfield_ops_scalar(&ch_raw, "e466_bf_ch:raw"),
        (1, 1, 1),
        "lib_6_5 ClosestHit raw SPIR-V must emit scalar bfi + ibfe + ubfe directly"
    );
    let _ = assert_bitfield_ops_scalar(&ch_spv, "e466_bf_ch:opt");
    let (miss_spv, miss_b) = compile_hlsl_stage("e466_bf_miss", &lib_hlsl, "Miss", "lib_6_5", 0);

    if env.supports_mesh {
        resources.push(buf_spec(OUT_MS, out_bytes as u64, true, true));
        resources.push(tex_2d(RT_MS, 4, 4, DXGI_FORMAT_R8G8B8A8_UNORM));
        resources.push(buf_spec(
            RB_RT_MS,
            (D3D12_TEXTURE_DATA_PITCH_ALIGNMENT * 4) as u64,
            false,
            true,
        ));
        uploads.push((OUT_MS, vec![0u8; out_bytes]));
        readbacks.push((OUT_MS, out_bytes));
        readbacks.push((RB_RT_MS, (D3D12_TEXTURE_DATA_PITCH_ALIGNMENT * 4) as usize));

        gfx_psos.push(mesh_pso(
            1,
            None,
            ms_spv,
            ps_spv.clone(),
            merge_bindings(&[convert_bindings(&ms_b), convert_bindings(&ps_b)]),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ));
        cmds.extend([
            D3d12ExecCommand::ClearRtv {
                resource_id: RT_MS,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![rt_full(RT_MS)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
            D3d12ExecCommand::DispatchMesh {
                pso_id: 1,
                bindings: vec![uav_buf_slot(
                    find_binding(&ms_b, DxbcBindingKind::StructuredUav, 0),
                    OUT_MS,
                    out_bytes as u64,
                    SHADER_STAGE_MESH_EXT,
                )],
                x: 1,
                y: 1,
                z: 1,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_RT_MS,
                dst_offset: 0,
                row_pitch: D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
                width: 4,
                height: 4,
                src_tex_id: RT_MS,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
        ran_stages += 1;
    }

    if env.supports_mesh && env.supports_task {
        resources.push(buf_spec(OUT_AS, out_bytes as u64, true, true));
        uploads.push((OUT_AS, vec![0u8; out_bytes]));
        readbacks.push((OUT_AS, out_bytes));

        gfx_psos.push(mesh_pso(
            2,
            Some(as_spv),
            msc_spv,
            ps_spv,
            merge_bindings(&[
                convert_bindings(&as_b),
                convert_bindings(&msc_b),
                convert_bindings(&ps_b),
            ]),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ));
        cmds.extend([
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![rt_full(RT_MS)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
            D3d12ExecCommand::DispatchMesh {
                pso_id: 2,
                bindings: vec![uav_buf_slot(
                    find_binding(&as_b, DxbcBindingKind::StructuredUav, 0),
                    OUT_AS,
                    out_bytes as u64,
                    SHADER_STAGE_TASK_EXT,
                )],
                x: 1,
                y: 1,
                z: 1,
            },
        ]);
        ran_stages += 1;
    }

    if env.supports_rt_pipeline {
        resources.push(buf_spec(OUT_LIB, out_bytes as u64, true, true));
        uploads.push((OUT_LIB, vec![0u8; out_bytes]));
        readbacks.push((OUT_LIB, out_bytes));
        let (tlas_id, _sbt_id, sbt) = build_single_tri_rt(
            &mut env.exec,
            &env.info,
            4660,
            vec![
                D3d12ExecRtShaderSpec {
                    export_name: "RayGen".to_owned(),
                    stage: D3d12ExecRtShaderStage::RayGeneration,
                    spirv: rg_spv,
                    bindings: convert_bindings(&rg_b),
                },
                D3d12ExecRtShaderSpec {
                    export_name: "ClosestHit".to_owned(),
                    stage: D3d12ExecRtShaderStage::ClosestHit,
                    spirv: ch_spv,
                    bindings: convert_bindings(&ch_b),
                },
                D3d12ExecRtShaderSpec {
                    export_name: "Miss".to_owned(),
                    stage: D3d12ExecRtShaderStage::Miss,
                    spirv: miss_spv,
                    bindings: convert_bindings(&miss_b),
                },
            ],
            200,
            &mut resources,
            &mut uploads,
            &mut cmds,
        );
        cmds.push(D3d12ExecCommand::TraceRays {
            pso_id: 4660,
            bindings: vec![
                as_slot(
                    find_binding(&rg_b, DxbcBindingKind::AccelerationStructure, 0),
                    tlas_id,
                    SHADER_STAGE_ALL_RT_KHR,
                ),
                uav_buf_slot(
                    find_binding(&rg_b, DxbcBindingKind::StructuredUav, 0),
                    OUT_LIB,
                    out_bytes as u64,
                    SHADER_STAGE_ALL_RT_KHR,
                ),
            ],
            raygen: sbt.raygen,
            miss: sbt.miss,
            hit_group: sbt.hit_group,
            callable: sbt.callable,
            width: 8,
            height: 1,
            depth: 1,
        });
        ran_stages += 1;
    }

    if ran_stages == 0 {
        eprintln!("[entry466::bitfield_scalar] SKIP: neither mesh nor RT supported");
        return;
    }

    let upload_refs: Vec<(u64, &[u8])> =
        uploads.iter().map(|(id, b)| (*id, b.as_slice())).collect();
    let res = env
        .exec
        .execute_batch(
            &resources,
            &upload_refs,
            &readbacks,
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("entry466_scalarized_bitfield_ops_ms_as_lib_gpu_e2e batch");

    if env.supports_mesh {
        verify_stage(readback_bytes(&res, OUT_MS), "ms_6_5");
        let rt_px = pixel_rgba8(
            readback_bytes(&res, RB_RT_MS),
            D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
            1,
            1,
        );
        check_rgba_near(rt_px, [64, 191, 128, 255], 2, "ms_6_5_rt");
    }
    if env.supports_mesh && env.supports_task {
        verify_stage(readback_bytes(&res, OUT_AS), "as_6_5");
    }
    if env.supports_rt_pipeline {
        let lib_buf = readback_bytes(&res, OUT_LIB);
        verify_stage(lib_buf, "lib_6_5");
        let ch_r = cpu_bfi(8, 8, 0xAB, 0x0000_1234);
        let ch_u = cpu_ubfe(8, 8, ch_r);
        let ch_s = cpu_ibfe(8, 0, 0x0000_00F2u32 as i32) as u32;
        assert_eq!(
            u32_at(lib_buf, 32 * 4),
            ch_r ^ ch_u ^ ch_s,
            "lib_6_5 ClosestHit bitfield"
        );
        assert_eq!(u32_at(lib_buf, 32 * 4 + 1), 0x466, "lib_6_5 marker");
    }
}

// ============================================================================
// Test 2: SM 6.6 Wave Vote, Ballot, Match, and Shuffle across All 5 Stages
// ============================================================================

#[test]
fn entry466_wave_vote_ballot_match_shuffle_all_5_stages_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("wave_ops") else {
        return;
    };

    const MAX_THREADS: usize = 32;
    const STRIDE_VECS: usize = 8; // 8 x uint4 = 32 u32 words per thread
    let out_bytes = MAX_THREADS * STRIDE_VECS * 16;

    // Every active thread writes 8 uint4 words into outBuf[idx * 8 + 0..8]:
    //   [0] = (idx, lane, waveCount, flags)
    //   [1] = activeMask = WaveActiveBallot(true)
    //   [2] = ballotEven = WaveActiveBallot((idx & 1u) == 0u)
    //   [3] = matchU     = WaveMatch(idx & 3u)
    //   [4] = matchF     = WaveMatch(idx == 0u ? asfloat(0x7FC00001u) : (float)(idx & 3u))
    //   [5] = matchV3    = WaveMatch(uint3(idx & 1u, 2u, 3u))
    //   [6] = (shufS1, shufV2.x, shufV2.y, asuint(shufV3.x))
    //   [7] = (asuint(shufV4.x), asuint(shufV4.y), asuint(shufV4.z), asuint(shufV4.w))
    let wave_body = r#"
uint idx = rawIdx & 31u;
uint lane = WaveGetLaneIndex();
uint wcnt = WaveGetLaneCount();
uint4 activeMask = WaveActiveBallot(true);
uint4 ballotEven = WaveActiveBallot((idx & 1u) == 0u);
bool isFirst = WaveIsFirstLane();
bool allPass = WaveActiveAllTrue(idx < 1000u);
bool allEven = WaveActiveAllTrue((idx & 1u) == 0u);
bool anyFail = WaveActiveAnyTrue(idx > 9999u);
bool anyOdd  = WaveActiveAnyTrue((idx & 1u) == 1u);
bool eqConst = WaveActiveAllEqual(42u);
bool2 eqV2 = WaveActiveAllEqual(uint2(idx & 1u, 7u));
bool3 eqV3 = WaveActiveAllEqual(float3((float)idx, 1.0, 2.0));
bool4 eqV4 = WaveActiveAllEqual(int4(5, (int)(idx & 3u), 3, 4));
bool matchBoolOk = (WaveMatch((idx & 1u) == 0u).x == ((((idx & 1u) == 0u) ? ballotEven.x : (activeMask.x & ~ballotEven.x))));

uint flags = (isFirst ? 1u : 0u)
    | (allPass ? 2u : 0u)
    | (allEven ? 4u : 0u)
    | (anyFail ? 8u : 0u)
    | (anyOdd ? 16u : 0u)
    | (eqConst ? 32u : 0u)
    | (eqV2.x ? 64u : 0u)
    | (eqV2.y ? 128u : 0u)
    | (eqV3.x ? 256u : 0u)
    | (eqV3.y ? 512u : 0u)
    | (eqV3.z ? 1024u : 0u)
    | (eqV4.x ? 2048u : 0u)
    | (eqV4.y ? 4096u : 0u)
    | (eqV4.z ? 8192u : 0u)
    | (eqV4.w ? 16384u : 0u)
    | (matchBoolOk ? 32768u : 0u)
    | 0xA5000000u;

uint4 matchU = WaveMatch(idx & 3u);
float fv = (idx == 0u) ? asfloat(0x7FC00001u) : (float)(idx & 3u);
uint4 matchF = WaveMatch(fv);
uint4 matchV3 = WaveMatch(uint3(idx & 1u, 2u, 3u));

uint targetLane = firstbitlow(activeMask.x != 0u ? activeMask.x : activeMask.y);
if (activeMask.x == 0u && activeMask.y != 0u) { targetLane += 32u; }
uint s1 = WaveReadLaneAt(idx + 100u, targetLane);
uint2 s2 = WaveReadLaneAt(uint2(idx * 3u + 1u, idx + 50u), targetLane);
float3 s3 = WaveReadLaneAt(float3((float)(idx + 10u), 2.5, -1.25), targetLane);
int4 s4 = WaveReadLaneAt(int4((int)idx - 5, -7, 13, 99), targetLane);

uint base = idx * 8u;
outBuf[base + 0u] = uint4(idx, lane, wcnt, flags);
outBuf[base + 1u] = activeMask;
outBuf[base + 2u] = ballotEven;
outBuf[base + 3u] = matchU;
outBuf[base + 4u] = matchF;
outBuf[base + 5u] = matchV3;
outBuf[base + 6u] = uint4(s1, s2.x, s2.y, asuint(s3.x));
outBuf[base + 7u] = uint4(asuint(s4.x), asuint(s4.y), asuint(s4.z), asuint(s4.w));
"#;

    let cs_hlsl = format!(
        r#"
RWStructuredBuffer<uint4> outBuf : register(u0);
[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    uint rawIdx = tid.x;
    {wave_body}
}}
"#
    );
    let vs_fs_tri_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);
    return float4(p, 0.0, 1.0);
}
"#;
    let ps_hlsl = format!(
        r#"
RWStructuredBuffer<uint4> outBuf : register(u0);
float4 main(float4 pos : SV_Position) : SV_Target0 {{
    uint rawIdx = (uint)pos.y * 8u + (uint)pos.x;
    {wave_body}
    return float4(0.0, 1.0, 0.0, 1.0);
}}
"#
    );
    let ms_hlsl = format!(
        r#"
struct VOut {{ float4 pos : SV_Position; }};
RWStructuredBuffer<uint4> outBuf : register(u0);
[outputtopology("triangle")]
[numthreads(8, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, out vertices VOut verts[3], out indices uint3 tris[1]) {{
    SetMeshOutputCounts(3, 1);
    uint rawIdx = tid.x;
    {wave_body}
    if (tid.x == 0u) {{
        verts[0].pos = float4(-1.0, -1.0, 0.0, 1.0);
        verts[1].pos = float4( 3.0, -1.0, 0.0, 1.0);
        verts[2].pos = float4(-1.0,  3.0, 0.0, 1.0);
        tris[0] = uint3(0u, 1u, 2u);
    }}
}}
"#
    );
    let ps_dummy_hlsl = r#"
float4 main(float4 pos : SV_Position) : SV_Target0 { return float4(0.0, 0.5, 1.0, 1.0); }
"#;
    let as_hlsl = format!(
        r#"
struct Payload {{ uint val; }};
groupshared Payload gPay;
RWStructuredBuffer<uint4> outBuf : register(u0);
[numthreads(8, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    uint rawIdx = tid.x;
    {wave_body}
    gPay.val = tid.x;
    DispatchMesh(1, 1, 1, gPay);
}}
"#
    );
    let ms_consumer_hlsl = r#"
struct Payload { uint val; };
struct VOut { float4 pos : SV_Position; };
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(in payload Payload pay, out vertices VOut verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    verts[0].pos = float4(-1.0, -1.0, 0.0, 1.0);
    verts[1].pos = float4( 3.0, -1.0, 0.0, 1.0);
    verts[2].pos = float4(-1.0,  3.0, 0.0, 1.0);
    tris[0] = uint3(0u, 1u, 2u);
}
"#;
    let lib_hlsl = format!(
        r#"
struct Payload {{ uint hit; }};
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<uint4> outBuf : register(u0);
[shader("raygeneration")]
void RayGen() {{
    uint3 tid = DispatchRaysIndex();
    uint rawIdx = tid.y * 8u + tid.x;
    {wave_body}
}}
[shader("closesthit")]
void ClosestHit(inout Payload p, in BuiltInTriangleIntersectionAttributes attr) {{
    p.hit = 1u;
}}
[shader("miss")]
void Miss(inout Payload p) {{
    p.hit = 0u;
}}
"#
    );

    let verify_wave_stage = |buf: &[u8], expected_count: usize, label: &str| {
        #[derive(Clone, Copy)]
        struct Rec {
            idx: u32,
            lane: u32,
            flags: u32,
            ballot_even: [u32; 4],
            match_u: [u32; 4],
            match_f: [u32; 4],
            match_v3: [u32; 4],
            shuf_s1: u32,
            shuf_v2: [u32; 2],
            shuf_v3x: f32,
            shuf_v4: [i32; 4],
        }
        let mut by_wave: BTreeMap<[u32; 4], Vec<Rec>> = BTreeMap::new();
        let mut seen = BTreeSet::new();
        for i in 0..expected_count {
            let base = i * STRIDE_VECS * 4;
            let idx = u32_at(buf, base);
            let lane = u32_at(buf, base + 1);
            let wcnt = u32_at(buf, base + 2);
            let flags = u32_at(buf, base + 3);
            assert_eq!(
                flags & 0xFF00_0000,
                0xA500_0000,
                "[{label}] thread {i} did not write wave record (flags=0x{flags:08x})"
            );
            assert_eq!(idx, i as u32, "[{label}] slot {i} idx mismatch");
            assert!(
                wcnt >= 1 && lane < wcnt,
                "[{label}] invalid lane={lane} wcnt={wcnt}"
            );
            let active = [
                u32_at(buf, base + 4),
                u32_at(buf, base + 5),
                u32_at(buf, base + 6),
                u32_at(buf, base + 7),
            ];
            let bit_word = (lane / 32) as usize;
            let bit_mask = 1u32 << (lane % 32);
            assert_ne!(
                active[bit_word] & bit_mask,
                0,
                "[{label}] idx={idx} lane={lane} missing from activeMask {active:?}"
            );
            let rec = Rec {
                idx,
                lane,
                flags,
                ballot_even: [
                    u32_at(buf, base + 8),
                    u32_at(buf, base + 9),
                    u32_at(buf, base + 10),
                    u32_at(buf, base + 11),
                ],
                match_u: [
                    u32_at(buf, base + 12),
                    u32_at(buf, base + 13),
                    u32_at(buf, base + 14),
                    u32_at(buf, base + 15),
                ],
                match_f: [
                    u32_at(buf, base + 16),
                    u32_at(buf, base + 17),
                    u32_at(buf, base + 18),
                    u32_at(buf, base + 19),
                ],
                match_v3: [
                    u32_at(buf, base + 20),
                    u32_at(buf, base + 21),
                    u32_at(buf, base + 22),
                    u32_at(buf, base + 23),
                ],
                shuf_s1: u32_at(buf, base + 24),
                shuf_v2: [u32_at(buf, base + 25), u32_at(buf, base + 26)],
                shuf_v3x: f32_at(buf, base + 27),
                shuf_v4: [
                    i32_at(buf, base + 28),
                    i32_at(buf, base + 29),
                    i32_at(buf, base + 30),
                    i32_at(buf, base + 31),
                ],
            };
            seen.insert(idx);
            by_wave.entry(active).or_default().push(rec);
        }
        assert_eq!(seen.len(), expected_count, "[{label}] missing threads");

        // Validate subgroup-level consistency independently of subgroup width.
        let mut total_waves = 0usize;
        for (wave_key, members) in &by_wave {
            // Multiple waves on a GPU can share the same activeMask (e.g., 0xFF),
            // so partition further by checking duplicate lanes.
            let mut groups: Vec<Vec<Rec>> = Vec::new();
            for &m in members {
                if let Some(g) = groups
                    .iter_mut()
                    .find(|g| g.iter().all(|x| x.lane != m.lane))
                {
                    g.push(m);
                } else {
                    groups.push(vec![m]);
                }
            }
            for g in groups {
                total_waves += 1;
                let mut mask_union = [0u32; 4];
                for m in &g {
                    mask_union[(m.lane / 32) as usize] |= 1u32 << (m.lane % 32);
                }
                assert_eq!(
                    mask_union, *wave_key,
                    "[{label}] union of member lanes mismatch with activeMask {wave_key:?}"
                );
                let min_lane_rec = g.iter().min_by_key(|m| m.lane).expect("nonempty wave");
                let expect_all_even = g.iter().all(|m| (m.idx & 1) == 0);
                let expect_any_odd = g.iter().any(|m| (m.idx & 1) == 1);
                let expect_eq_v2x = g.iter().all(|m| (m.idx & 1) == (min_lane_rec.idx & 1));
                let expect_eq_v3x = g.iter().all(|m| m.idx == min_lane_rec.idx);
                let expect_eq_v4y = g.iter().all(|m| (m.idx & 3) == (min_lane_rec.idx & 3));
                let mut expect_ballot_even = [0u32; 4];
                for m in &g {
                    if (m.idx & 1) == 0 {
                        expect_ballot_even[(m.lane / 32) as usize] |= 1u32 << (m.lane % 32);
                    }
                }
                for m in &g {
                    let is_first = (m.flags & 1) != 0;
                    assert_eq!(
                        is_first,
                        m.lane == min_lane_rec.lane,
                        "[{label}] idx={} WaveIsFirstLane mismatch",
                        m.idx
                    );
                    assert_ne!(m.flags & 2, 0, "[{label}] WaveActiveAllTrue(pass)");
                    assert_eq!((m.flags & 4) != 0, expect_all_even, "[{label}] allEven");
                    assert_eq!(m.flags & 8, 0, "[{label}] WaveActiveAnyTrue(fail)");
                    assert_eq!((m.flags & 16) != 0, expect_any_odd, "[{label}] anyOdd");
                    assert_ne!(m.flags & 32, 0, "[{label}] WaveActiveAllEqual(const)");
                    assert_eq!((m.flags & 64) != 0, expect_eq_v2x, "[{label}] eqV2.x");
                    assert_ne!(m.flags & 128, 0, "[{label}] eqV2.y");
                    assert_eq!((m.flags & 256) != 0, expect_eq_v3x, "[{label}] eqV3.x");
                    assert_ne!(m.flags & 512, 0, "[{label}] eqV3.y");
                    assert_ne!(m.flags & 1024, 0, "[{label}] eqV3.z");
                    assert_ne!(m.flags & 2048, 0, "[{label}] eqV4.x");
                    assert_eq!((m.flags & 4096) != 0, expect_eq_v4y, "[{label}] eqV4.y");
                    assert_ne!(m.flags & 8192, 0, "[{label}] eqV4.z");
                    assert_ne!(m.flags & 16384, 0, "[{label}] eqV4.w");
                    assert_ne!(m.flags & 32768, 0, "[{label}] WaveMatch(bool)");
                    assert_eq!(m.ballot_even, expect_ballot_even, "[{label}] ballotEven");

                    let mut expect_mu = [0u32; 4];
                    let mut expect_mf = [0u32; 4];
                    let mut expect_mv3 = [0u32; 4];
                    let my_f_bits = if m.idx == 0 {
                        0x7FC0_0001u32
                    } else {
                        ((m.idx & 3) as f32).to_bits()
                    };
                    for o in &g {
                        if (o.idx & 3) == (m.idx & 3) {
                            expect_mu[(o.lane / 32) as usize] |= 1u32 << (o.lane % 32);
                        }
                        let o_f_bits = if o.idx == 0 {
                            0x7FC0_0001u32
                        } else {
                            ((o.idx & 3) as f32).to_bits()
                        };
                        if o_f_bits == my_f_bits {
                            expect_mf[(o.lane / 32) as usize] |= 1u32 << (o.lane % 32);
                        }
                        if (o.idx & 1) == (m.idx & 1) {
                            expect_mv3[(o.lane / 32) as usize] |= 1u32 << (o.lane % 32);
                        }
                    }
                    assert_eq!(m.match_u, expect_mu, "[{label}] idx={} matchU", m.idx);
                    assert_eq!(m.match_f, expect_mf, "[{label}] idx={} matchF", m.idx);
                    assert_eq!(m.match_v3, expect_mv3, "[{label}] idx={} matchV3", m.idx);

                    let t = min_lane_rec.idx;
                    assert_eq!(m.shuf_s1, t + 100, "[{label}] shufS1");
                    assert_eq!(m.shuf_v2, [t * 3 + 1, t + 50], "[{label}] shufV2");
                    assert_eq!(
                        m.shuf_v3x.to_bits(),
                        ((t + 10) as f32).to_bits(),
                        "[{label}] shufV3x"
                    );
                    assert_eq!(m.shuf_v4, [(t as i32) - 5, -7, 13, 99], "[{label}] shufV4");
                }
            }
        }
        assert!(total_waves >= 1, "[{label}] expected >=1 wave");
    };

    let mut resources = Vec::new();
    let mut uploads = Vec::new();
    let mut readbacks = Vec::new();
    let mut gfx_psos = Vec::new();
    let mut cmp_psos = Vec::new();
    let mut cmds = Vec::new();

    const OUT_CS: u64 = 10;
    const OUT_PS: u64 = 11;
    const OUT_MS: u64 = 12;
    const OUT_AS: u64 = 13;
    const OUT_LIB: u64 = 14;
    const RT_PS: u64 = 20;

    for id in [OUT_CS, OUT_PS] {
        resources.push(buf_spec(id, out_bytes as u64, true, true));
        uploads.push((id, vec![0u8; out_bytes]));
        readbacks.push((id, out_bytes));
    }
    resources.push(tex_2d(RT_PS, 8, 4, DXGI_FORMAT_R8G8B8A8_UNORM));

    // cs_6_6
    let (cs_spv, cs_b) = compile_hlsl_stage("e466_wv_cs", &cs_hlsl, "main", "cs_6_6", 0);
    cmp_psos.push(D3d12ExecComputePsoSpec {
        id: 1,
        cs_spirv: cs_spv,
        bindings: convert_bindings(&cs_b),
    });
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: 1,
        bindings: vec![uav_buf_slot(
            find_binding(&cs_b, DxbcBindingKind::StructuredUav, 0),
            OUT_CS,
            out_bytes as u64,
            SHADER_STAGE_COMPUTE_BIT,
        )],
        x: 1,
        y: 1,
        z: 1,
    });

    // ps_6_6
    let (vs_spv, vs_b) = compile_hlsl_stage("e466_wv_vs", vs_fs_tri_hlsl, "main", "vs_6_6", 0);
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e466_wv_ps",
        &ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    gfx_psos.push(base_gfx_pso(
        2,
        vs_spv,
        ps_spv,
        merge_bindings(&[convert_bindings(&vs_b), convert_bindings(&ps_b)]),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    ));
    cmds.extend([
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_PS,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![rt_full(RT_PS)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 8.0, 4.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 8, 4]]),
        D3d12ExecCommand::SetTopology(4), // TRIANGLELIST
        D3d12ExecCommand::DrawInstanced {
            pso_id: 2,
            bindings: vec![uav_buf_slot(
                find_binding(&ps_b, DxbcBindingKind::StructuredUav, 0),
                OUT_PS,
                out_bytes as u64,
                SHADER_STAGE_FRAGMENT_BIT,
            )],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    ]);

    let (psd_spv, psd_b) = compile_hlsl_stage(
        "e466_wv_psd",
        ps_dummy_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    if env.supports_mesh {
        resources.push(buf_spec(OUT_MS, out_bytes as u64, true, true));
        uploads.push((OUT_MS, vec![0u8; out_bytes]));
        readbacks.push((OUT_MS, out_bytes));
        let (ms_spv, ms_b) = compile_hlsl_stage("e466_wv_ms", &ms_hlsl, "main", "ms_6_5", 0);
        gfx_psos.push(mesh_pso(
            3,
            None,
            ms_spv,
            psd_spv.clone(),
            merge_bindings(&[convert_bindings(&ms_b), convert_bindings(&psd_b)]),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ));
        cmds.push(D3d12ExecCommand::DispatchMesh {
            pso_id: 3,
            bindings: vec![uav_buf_slot(
                find_binding(&ms_b, DxbcBindingKind::StructuredUav, 0),
                OUT_MS,
                out_bytes as u64,
                SHADER_STAGE_MESH_EXT,
            )],
            x: 1,
            y: 1,
            z: 1,
        });
    }

    if env.supports_mesh && env.supports_task {
        resources.push(buf_spec(OUT_AS, out_bytes as u64, true, true));
        uploads.push((OUT_AS, vec![0u8; out_bytes]));
        readbacks.push((OUT_AS, out_bytes));
        let (as_spv, as_b) = compile_hlsl_stage(
            "e466_wv_as",
            &as_hlsl,
            "main",
            "as_6_5",
            AS_SPIRV_BINDING_OFFSET,
        );
        let (msc_spv, msc_b) =
            compile_hlsl_stage("e466_wv_msc", ms_consumer_hlsl, "main", "ms_6_5", 0);
        gfx_psos.push(mesh_pso(
            4,
            Some(as_spv),
            msc_spv,
            psd_spv,
            merge_bindings(&[
                convert_bindings(&as_b),
                convert_bindings(&msc_b),
                convert_bindings(&psd_b),
            ]),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ));
        cmds.push(D3d12ExecCommand::DispatchMesh {
            pso_id: 4,
            bindings: vec![uav_buf_slot(
                find_binding(&as_b, DxbcBindingKind::StructuredUav, 0),
                OUT_AS,
                out_bytes as u64,
                SHADER_STAGE_TASK_EXT,
            )],
            x: 1,
            y: 1,
            z: 1,
        });
    }

    if env.supports_rt_pipeline {
        resources.push(buf_spec(OUT_LIB, out_bytes as u64, true, true));
        uploads.push((OUT_LIB, vec![0u8; out_bytes]));
        readbacks.push((OUT_LIB, out_bytes));
        let (rg_spv, rg_b) = compile_hlsl_stage("e466_wv_rg", &lib_hlsl, "RayGen", "lib_6_5", 0);
        let (ch_spv, ch_b) =
            compile_hlsl_stage("e466_wv_ch", &lib_hlsl, "ClosestHit", "lib_6_5", 0);
        let (ms_spv, ms_b) = compile_hlsl_stage("e466_wv_msrt", &lib_hlsl, "Miss", "lib_6_5", 0);
        let (tlas_id, _sbt_id, sbt) = build_single_tri_rt(
            &mut env.exec,
            &env.info,
            4661,
            vec![
                D3d12ExecRtShaderSpec {
                    export_name: "RayGen".to_owned(),
                    stage: D3d12ExecRtShaderStage::RayGeneration,
                    spirv: rg_spv,
                    bindings: convert_bindings(&rg_b),
                },
                D3d12ExecRtShaderSpec {
                    export_name: "ClosestHit".to_owned(),
                    stage: D3d12ExecRtShaderStage::ClosestHit,
                    spirv: ch_spv,
                    bindings: convert_bindings(&ch_b),
                },
                D3d12ExecRtShaderSpec {
                    export_name: "Miss".to_owned(),
                    stage: D3d12ExecRtShaderStage::Miss,
                    spirv: ms_spv,
                    bindings: convert_bindings(&ms_b),
                },
            ],
            200,
            &mut resources,
            &mut uploads,
            &mut cmds,
        );
        cmds.push(D3d12ExecCommand::TraceRays {
            pso_id: 4661,
            bindings: vec![
                as_slot(
                    find_binding(&rg_b, DxbcBindingKind::AccelerationStructure, 0),
                    tlas_id,
                    SHADER_STAGE_ALL_RT_KHR,
                ),
                uav_buf_slot(
                    find_binding(&rg_b, DxbcBindingKind::StructuredUav, 0),
                    OUT_LIB,
                    out_bytes as u64,
                    SHADER_STAGE_ALL_RT_KHR,
                ),
            ],
            raygen: sbt.raygen,
            miss: sbt.miss,
            hit_group: sbt.hit_group,
            callable: sbt.callable,
            width: 8,
            height: 4,
            depth: 1,
        });
    }

    let upload_refs: Vec<(u64, &[u8])> =
        uploads.iter().map(|(id, b)| (*id, b.as_slice())).collect();
    let res = env
        .exec
        .execute_batch(
            &resources,
            &upload_refs,
            &readbacks,
            &gfx_psos,
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("entry466_wave_vote_ballot_match_shuffle_all_5_stages_gpu_e2e batch");

    verify_wave_stage(readback_bytes(&res, OUT_CS), 32, "cs_6_6");
    verify_wave_stage(readback_bytes(&res, OUT_PS), 32, "ps_6_6");
    if env.supports_mesh {
        verify_wave_stage(readback_bytes(&res, OUT_MS), 8, "ms_6_5");
    }
    if env.supports_mesh && env.supports_task {
        verify_wave_stage(readback_bytes(&res, OUT_AS), 8, "as_6_5");
    }
    if env.supports_rt_pipeline {
        verify_wave_stage(readback_bytes(&res, OUT_LIB), 32, "lib_6_5");
    }
}

// ============================================================================
// Test 3: Interlocked* Atomics on RWTexture1D/2D/3D/2DArray (4 stages)
// ============================================================================

#[test]
fn entry466_rwtexture_interlocked_atomics_4dims_4stages_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("rwtex_atomics") else {
        return;
    };

    // Each texture has width=10 along X for the 9 atomic ops + 1 CompareStore miss slot:
    //   x=0: InterlockedAdd  (init: 100 / -100, delta: (t+1) / -(t+1))
    //   x=1: InterlockedAnd  (init: 0xFFFF / -1, val: ~(1 << t))
    //   x=2: InterlockedOr   (init: 0x1000 / 0, val: 1 << t)
    //   x=3: InterlockedXor  (init: 0xF0F0 / 0x0F0F, val: 0x11 << (t & 3))
    //   x=4: InterlockedMin  (init: 500 / 10, val: (20+t*3) / -(t+5))
    //   x=5: InterlockedMax  (init: 10 / -500, val: (100+t*7) / -(100-t*15))
    //   x=6: InterlockedExchange (init: 77 / -77, val: 900+t / -900-t)
    //   x=7: InterlockedCompareExchange (init: 42 / -42, cmp: 42 / -42, val: 1000+t / -1000-t)
    //   x=8: InterlockedCompareStore HIT  (init: 55 / -55, cmp: 55 / -55, val: 777 / -777)
    //   x=9: InterlockedCompareStore MISS (init: 66 / -66, cmp: 99 / -99, val: 888 / -888)
    let init_hlsl = r#"
RWTexture1D<uint> tex1u : register(u0);
RWTexture1D<int> tex1i : register(u1);
RWTexture2D<uint> tex2u : register(u2);
RWTexture2D<int> tex2i : register(u3);
RWTexture3D<uint> tex3u : register(u4);
RWTexture3D<int> tex3i : register(u5);
RWTexture2DArray<uint> tex2au : register(u6);
RWTexture2DArray<int> tex2ai : register(u7);
[numthreads(10, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint initU[10] = { 100u, 0xFFFFu, 0x1000u, 0xF0F0u, 500u, 10u, 77u, 42u, 55u, 66u };
    int initI[10]  = { -100, -1, 0, 0x0F0F, 10, -500, -77, -42, -55, -66 };
    tex1u[x] = initU[x];
    tex1i[x] = initI[x];
    tex2u[uint2(x, 1u)] = initU[x];
    tex2i[uint2(x, 1u)] = initI[x];
    tex3u[uint3(x, 1u, 1u)] = initU[x];
    tex3i[uint3(x, 1u, 1u)] = initI[x];
    tex2au[uint3(x, 1u, 2u)] = initU[x];
    tex2ai[uint3(x, 1u, 2u)] = initI[x];
}
"#;

    let readback_hlsl = r#"
RWTexture1D<uint> tex1u : register(u0);
RWTexture1D<int> tex1i : register(u1);
RWTexture2D<uint> tex2u : register(u2);
RWTexture2D<int> tex2i : register(u3);
RWTexture3D<uint> tex3u : register(u4);
RWTexture3D<int> tex3i : register(u5);
RWTexture2DArray<uint> tex2au : register(u6);
RWTexture2DArray<int> tex2ai : register(u7);
RWStructuredBuffer<uint4> dumpBuf : register(u8);
[numthreads(10, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    dumpBuf[x] = uint4(tex1u[x], tex2u[uint2(x, 1u)], tex3u[uint3(x, 1u, 1u)], tex2au[uint3(x, 1u, 2u)]);
    dumpBuf[10u + x] = uint4(
        asuint(tex1i[x]),
        asuint(tex2i[uint2(x, 1u)]),
        asuint(tex3i[uint3(x, 1u, 1u)]),
        asuint(tex2ai[uint3(x, 1u, 2u)])
    );
}
"#;

    let atom_decls = r#"
RWTexture1D<uint> tex1u : register(u0);
RWTexture1D<int> tex1i : register(u1);
RWTexture2D<uint> tex2u : register(u2);
RWTexture2D<int> tex2i : register(u3);
RWTexture3D<uint> tex3u : register(u4);
RWTexture3D<int> tex3i : register(u5);
RWTexture2DArray<uint> tex2au : register(u6);
RWTexture2DArray<int> tex2ai : register(u7);
RWStructuredBuffer<uint4> origBuf : register(u8);
"#;
    let atom_body = r#"
uint t = rawIdx & 7u;
uint bitU = 1u << t;
uint xorV = 0x11u << (t & 3u);
uint o1u = 0u; uint o2u = 0u; uint o3u = 0u; uint oau = 0u;
int o1i = 0; int o2i = 0; int o3i = 0; int oai = 0;

// Add (contended across 8 threads)
InterlockedAdd(tex1u[0u], t + 1u, o1u);
InterlockedAdd(tex2u[uint2(0u, 1u)], t + 1u, o2u);
InterlockedAdd(tex3u[uint3(0u, 1u, 1u)], t + 1u, o3u);
InterlockedAdd(tex2au[uint3(0u, 1u, 2u)], t + 1u, oau);
InterlockedAdd(tex1i[0u], -((int)t + 1), o1i);
InterlockedAdd(tex2i[uint2(0u, 1u)], -((int)t + 1), o2i);
InterlockedAdd(tex3i[uint3(0u, 1u, 1u)], -((int)t + 1), o3i);
InterlockedAdd(tex2ai[uint3(0u, 1u, 2u)], -((int)t + 1), oai);

// And
InterlockedAnd(tex1u[1u], ~bitU);
InterlockedAnd(tex2u[uint2(1u, 1u)], ~bitU);
InterlockedAnd(tex3u[uint3(1u, 1u, 1u)], ~bitU);
InterlockedAnd(tex2au[uint3(1u, 1u, 2u)], ~bitU);
InterlockedAnd(tex1i[1u], ~(1 << (int)t));
InterlockedAnd(tex2i[uint2(1u, 1u)], ~(1 << (int)t));
InterlockedAnd(tex3i[uint3(1u, 1u, 1u)], ~(1 << (int)t));
InterlockedAnd(tex2ai[uint3(1u, 1u, 2u)], ~(1 << (int)t));

// Or
InterlockedOr(tex1u[2u], bitU);
InterlockedOr(tex2u[uint2(2u, 1u)], bitU);
InterlockedOr(tex3u[uint3(2u, 1u, 1u)], bitU);
InterlockedOr(tex2au[uint3(2u, 1u, 2u)], bitU);
InterlockedOr(tex1i[2u], 1 << (int)t);
InterlockedOr(tex2i[uint2(2u, 1u)], 1 << (int)t);
InterlockedOr(tex3i[uint3(2u, 1u, 1u)], 1 << (int)t);
InterlockedOr(tex2ai[uint3(2u, 1u, 2u)], 1 << (int)t);

// Xor
InterlockedXor(tex1u[3u], xorV);
InterlockedXor(tex2u[uint2(3u, 1u)], xorV);
InterlockedXor(tex3u[uint3(3u, 1u, 1u)], xorV);
InterlockedXor(tex2au[uint3(3u, 1u, 2u)], xorV);
InterlockedXor(tex1i[3u], (int)xorV);
InterlockedXor(tex2i[uint2(3u, 1u)], (int)xorV);
InterlockedXor(tex3i[uint3(3u, 1u, 1u)], (int)xorV);
InterlockedXor(tex2ai[uint3(3u, 1u, 2u)], (int)xorV);

// Min (signed negative distinguishes SMin vs UMin)
InterlockedMin(tex1u[4u], 20u + t * 3u);
InterlockedMin(tex2u[uint2(4u, 1u)], 20u + t * 3u);
InterlockedMin(tex3u[uint3(4u, 1u, 1u)], 20u + t * 3u);
InterlockedMin(tex2au[uint3(4u, 1u, 2u)], 20u + t * 3u);
InterlockedMin(tex1i[4u], -((int)t + 5));
InterlockedMin(tex2i[uint2(4u, 1u)], -((int)t + 5));
InterlockedMin(tex3i[uint3(4u, 1u, 1u)], -((int)t + 5));
InterlockedMin(tex2ai[uint3(4u, 1u, 2u)], -((int)t + 5));

// Max (signed negative distinguishes SMax vs UMax)
InterlockedMax(tex1u[5u], 100u + t * 7u);
InterlockedMax(tex2u[uint2(5u, 1u)], 100u + t * 7u);
InterlockedMax(tex3u[uint3(5u, 1u, 1u)], 100u + t * 7u);
InterlockedMax(tex2au[uint3(5u, 1u, 2u)], 100u + t * 7u);
InterlockedMax(tex1i[5u], -(100 - (int)t * 15));
InterlockedMax(tex2i[uint2(5u, 1u)], -(100 - (int)t * 15));
InterlockedMax(tex3i[uint3(5u, 1u, 1u)], -(100 - (int)t * 15));
InterlockedMax(tex2ai[uint3(5u, 1u, 2u)], -(100 - (int)t * 15));

// Exchange (run only on t==3 for deterministic final value + orig)
uint ex1u = 0u; int ex1i = 0;
uint ce1u = 0u; int ce1i = 0;
if (t == 3u) {
    InterlockedExchange(tex1u[6u], 903u, ex1u);
    InterlockedExchange(tex2u[uint2(6u, 1u)], 903u, o2u);
    InterlockedExchange(tex3u[uint3(6u, 1u, 1u)], 903u, o3u);
    InterlockedExchange(tex2au[uint3(6u, 1u, 2u)], 903u, oau);
    InterlockedExchange(tex1i[6u], -903, ex1i);
    InterlockedExchange(tex2i[uint2(6u, 1u)], -903, o2i);
    InterlockedExchange(tex3i[uint3(6u, 1u, 1u)], -903, o3i);
    InterlockedExchange(tex2ai[uint3(6u, 1u, 2u)], -903, oai);
}

// CompareExchange (all 8 contend; exactly one thread sees 42/-42 and swaps!)
InterlockedCompareExchange(tex1u[7u], 42u, 1000u + t, ce1u);
InterlockedCompareExchange(tex2u[uint2(7u, 1u)], 42u, 1000u + t, o2u);
InterlockedCompareExchange(tex3u[uint3(7u, 1u, 1u)], 42u, 1000u + t, o3u);
InterlockedCompareExchange(tex2au[uint3(7u, 1u, 2u)], 42u, 1000u + t, oau);
InterlockedCompareExchange(tex1i[7u], -42, -1000 - (int)t, ce1i);
InterlockedCompareExchange(tex2i[uint2(7u, 1u)], -42, -1000 - (int)t, o2i);
InterlockedCompareExchange(tex3i[uint3(7u, 1u, 1u)], -42, -1000 - (int)t, o3i);
InterlockedCompareExchange(tex2ai[uint3(7u, 1u, 2u)], -42, -1000 - (int)t, oai);

// CompareStore hit and miss
InterlockedCompareStore(tex1u[8u], 55u, 777u);
InterlockedCompareStore(tex2u[uint2(8u, 1u)], 55u, 777u);
InterlockedCompareStore(tex3u[uint3(8u, 1u, 1u)], 55u, 777u);
InterlockedCompareStore(tex2au[uint3(8u, 1u, 2u)], 55u, 777u);
InterlockedCompareStore(tex1i[8u], -55, -777);
InterlockedCompareStore(tex2i[uint2(8u, 1u)], -55, -777);
InterlockedCompareStore(tex3i[uint3(8u, 1u, 1u)], -55, -777);
InterlockedCompareStore(tex2ai[uint3(8u, 1u, 2u)], -55, -777);

InterlockedCompareStore(tex1u[9u], 99u, 888u);
InterlockedCompareStore(tex2u[uint2(9u, 1u)], 99u, 888u);
InterlockedCompareStore(tex3u[uint3(9u, 1u, 1u)], 99u, 888u);
InterlockedCompareStore(tex2au[uint3(9u, 1u, 2u)], 99u, 888u);
InterlockedCompareStore(tex1i[9u], -99, -888);
InterlockedCompareStore(tex2i[uint2(9u, 1u)], -99, -888);
InterlockedCompareStore(tex3i[uint3(9u, 1u, 1u)], -99, -888);
InterlockedCompareStore(tex2ai[uint3(9u, 1u, 2u)], -99, -888);

origBuf[t * 2u + 0u] = uint4(o1u, asuint(o1i), ce1u, asuint(ce1i));
origBuf[t * 2u + 1u] = uint4(ex1u, asuint(ex1i), oau, asuint(oai));
"#;

    let init_spv_b = compile_hlsl_stage("e466_rw_init", init_hlsl, "main", "cs_6_6", 0);
    let read_spv_b = compile_hlsl_stage("e466_rw_read", readback_hlsl, "main", "cs_6_6", 0);

    let cs_hlsl = format!(
        "{atom_decls}\n[numthreads(8, 1, 1)]\nvoid main(uint3 tid : SV_DispatchThreadID) {{\nuint rawIdx = tid.x;\n{atom_body}\n}}\n"
    );
    let vs_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);
    return float4(p, 0.0, 1.0);
}
"#;
    let ps_hlsl = format!(
        "{atom_decls}\nfloat4 main(float4 pos : SV_Position) : SV_Target0 {{\nuint rawIdx = (uint)pos.x;\n{atom_body}\nreturn float4(0.0, 0.5, 1.0, 1.0);\n}}\n"
    );
    let ms_hlsl = format!(
        "struct VOut {{ float4 pos : SV_Position; }};\n{atom_decls}\n[outputtopology(\"triangle\")]\n[numthreads(8, 1, 1)]\nvoid main(uint3 tid : SV_DispatchThreadID, out vertices VOut verts[3], out indices uint3 tris[1]) {{\nSetMeshOutputCounts(3, 1);\nuint rawIdx = tid.x;\n{atom_body}\nif (tid.x == 0u) {{ verts[0].pos = float4(-1.0,-1.0,0.0,1.0); verts[1].pos = float4(3.0,-1.0,0.0,1.0); verts[2].pos = float4(-1.0,3.0,0.0,1.0); tris[0] = uint3(0u,1u,2u); }}\n}}\n"
    );
    let ps_dummy_hlsl =
        "float4 main(float4 pos : SV_Position) : SV_Target0 { return float4(1.0, 0.5, 0.0, 1.0); }";
    let lib_hlsl = format!(
        "struct Payload {{ uint hit; }};\nRaytracingAccelerationStructure scene : register(t0);\n{atom_decls}\n[shader(\"raygeneration\")]\nvoid RayGen() {{\nuint rawIdx = DispatchRaysIndex().x;\n{atom_body}\n}}\n[shader(\"closesthit\")]\nvoid ClosestHit(inout Payload p, in BuiltInTriangleIntersectionAttributes attr) {{ p.hit = 1u; }}\n[shader(\"miss\")]\nvoid Miss(inout Payload p) {{ p.hit = 0u; }}\n"
    );

    let stages_to_run: Vec<&str> = {
        let mut s = vec!["cs_6_6", "ps_6_6"];
        if env.supports_mesh {
            s.push("ms_6_5");
        }
        if env.supports_rt_pipeline {
            s.push("lib_6_5");
        }
        s
    };

    let expected_u: [u32; 10] = [
        100 + 36, // Add: 100 + (1+..+8)
        0xFF00,   // And: 0xFFFF & ~0xFF
        0x10FF,   // Or:  0x1000 | 0xFF
        0xF0F0,   // Xor: each of 0x11,0x22,0x44,0x88 applied twice -> cancels
        20,       // Min: min(500, 20..41)
        149,      // Max: max(10, 100 + 7*7)
        903,      // Exchange by t==3
        0,        // CompareExchange verified in range 1000..1008
        777,      // CompareStore hit
        66,       // CompareStore miss
    ];
    let expected_i: [i32; 10] = [
        -100 - 36, // Add: -100 - (1+..+8)
        !0xFFi32,  // And: -1 & ~0xFF
        0xFF,      // Or:  0 | 0xFF
        0x0F0F,    // Xor: cancels
        -12,       // Min: min(10, -5..-12)
        5,         // Max: max(-500, -(100-7*15)) = +5
        -903,      // Exchange by t==3
        0,         // CompareExchange verified in range -1007..=-1000
        -777,      // CompareStore hit
        -66,       // CompareStore miss
    ];

    for (stage_idx, stage) in stages_to_run.iter().enumerate() {
        let mut resources = Vec::new();
        let mut uploads = Vec::new();
        let mut readbacks = Vec::new();
        let mut gfx_psos = Vec::new();
        let mut cmp_psos = Vec::new();
        let mut cmds = Vec::new();

        // 8 RWTextures (4 dims x u/i) + dumpBuf + origBuf + RT
        let tex_specs = [
            (
                10u64,
                2u32,
                10u32,
                1u32,
                1u32,
                DXGI_FORMAT_R32_UINT,
                D3D12_UAV_DIMENSION_TEXTURE1D,
                1u32,
            ),
            (
                11,
                2,
                10,
                1,
                1,
                DXGI_FORMAT_R32_SINT,
                D3D12_UAV_DIMENSION_TEXTURE1D,
                1,
            ),
            (
                12,
                3,
                10,
                2,
                1,
                DXGI_FORMAT_R32_UINT,
                D3D12_UAV_DIMENSION_TEXTURE2D,
                1,
            ),
            (
                13,
                3,
                10,
                2,
                1,
                DXGI_FORMAT_R32_SINT,
                D3D12_UAV_DIMENSION_TEXTURE2D,
                1,
            ),
            (
                14,
                4,
                10,
                2,
                2,
                DXGI_FORMAT_R32_UINT,
                D3D12_UAV_DIMENSION_TEXTURE3D,
                1,
            ),
            (
                15,
                4,
                10,
                2,
                2,
                DXGI_FORMAT_R32_SINT,
                D3D12_UAV_DIMENSION_TEXTURE3D,
                1,
            ),
            (
                16,
                3,
                10,
                2,
                4,
                DXGI_FORMAT_R32_UINT,
                D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                4,
            ),
            (
                17,
                3,
                10,
                2,
                4,
                DXGI_FORMAT_R32_SINT,
                D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                4,
            ),
        ];
        for &(id, dim, w, h, d, fmt, _, _) in &tex_specs {
            resources.push(tex_dim(id, dim, w, h, d, fmt));
        }
        const DUMP_ID: u64 = 30;
        const ORIG_ID: u64 = 31;
        const RT_ID: u64 = 32;
        let dump_bytes = 20 * 16usize;
        let orig_bytes = 16 * 16usize;
        resources.push(buf_spec(DUMP_ID, dump_bytes as u64, true, true));
        resources.push(buf_spec(ORIG_ID, orig_bytes as u64, true, true));
        resources.push(tex_2d(RT_ID, 8, 1, DXGI_FORMAT_R8G8B8A8_UNORM));
        uploads.push((DUMP_ID, vec![0u8; dump_bytes]));
        uploads.push((ORIG_ID, vec![0u8; orig_bytes]));
        readbacks.push((DUMP_ID, dump_bytes));
        readbacks.push((ORIG_ID, orig_bytes));

        let bind_tex_slots =
            |bindings: &[DxbcSpirvBinding], stages_mask: u32| -> Vec<D3d12ExecBoundSlot> {
                tex_specs
                    .iter()
                    .enumerate()
                    .map(|(reg, &(id, _, _, _, _, _, vdim, arr))| {
                        storage_img_slot(
                            find_binding(bindings, DxbcBindingKind::StorageImage, reg as u32),
                            id,
                            arr,
                            vdim,
                            stages_mask,
                        )
                    })
                    .collect()
            };

        cmp_psos.push(D3d12ExecComputePsoSpec {
            id: 1,
            cs_spirv: init_spv_b.0.clone(),
            bindings: convert_bindings(&init_spv_b.1),
        });
        cmp_psos.push(D3d12ExecComputePsoSpec {
            id: 2,
            cs_spirv: read_spv_b.0.clone(),
            bindings: convert_bindings(&read_spv_b.1),
        });

        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: 1,
            bindings: bind_tex_slots(&init_spv_b.1, SHADER_STAGE_COMPUTE_BIT),
            x: 1,
            y: 1,
            z: 1,
        });

        match *stage {
            "cs_6_6" => {
                let (spv, b) = compile_hlsl_stage("e466_rw_cs", &cs_hlsl, "main", "cs_6_6", 0);
                cmp_psos.push(D3d12ExecComputePsoSpec {
                    id: 3,
                    cs_spirv: spv,
                    bindings: convert_bindings(&b),
                });
                let mut slots = bind_tex_slots(&b, SHADER_STAGE_COMPUTE_BIT);
                slots.push(uav_buf_slot(
                    find_binding(&b, DxbcBindingKind::StructuredUav, 8),
                    ORIG_ID,
                    orig_bytes as u64,
                    SHADER_STAGE_COMPUTE_BIT,
                ));
                cmds.push(D3d12ExecCommand::Dispatch {
                    pso_id: 3,
                    bindings: slots,
                    x: 1,
                    y: 1,
                    z: 1,
                });
            }
            "ps_6_6" => {
                let (vs_spv, vs_b) = compile_hlsl_stage("e466_rw_vs", vs_hlsl, "main", "vs_6_6", 0);
                let (ps_spv, ps_b) = compile_hlsl_stage(
                    "e466_rw_ps",
                    &ps_hlsl,
                    "main",
                    "ps_6_6",
                    PS_SPIRV_BINDING_OFFSET,
                );
                gfx_psos.push(base_gfx_pso(
                    10,
                    vs_spv,
                    ps_spv,
                    merge_bindings(&[convert_bindings(&vs_b), convert_bindings(&ps_b)]),
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                ));
                let mut slots = bind_tex_slots(&ps_b, SHADER_STAGE_FRAGMENT_BIT);
                slots.push(uav_buf_slot(
                    find_binding(&ps_b, DxbcBindingKind::StructuredUav, 8),
                    ORIG_ID,
                    orig_bytes as u64,
                    SHADER_STAGE_FRAGMENT_BIT,
                ));
                cmds.extend([
                    D3d12ExecCommand::ClearRtv {
                        resource_id: RT_ID,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        color: [0.0, 0.0, 0.0, 1.0],
                        rects: Vec::new(),
                    },
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![rt_full(RT_ID)],
                        dsv: None,
                    },
                    D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 8.0, 1.0, 0.0, 1.0]]),
                    D3d12ExecCommand::SetScissors(vec![[0, 0, 8, 1]]),
                    D3d12ExecCommand::SetTopology(4),
                    D3d12ExecCommand::DrawInstanced {
                        pso_id: 10,
                        bindings: slots,
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                ]);
            }
            "ms_6_5" => {
                let (ms_spv, ms_b) =
                    compile_hlsl_stage("e466_rw_ms", &ms_hlsl, "main", "ms_6_5", 0);
                let (psd_spv, psd_b) = compile_hlsl_stage(
                    "e466_rw_psd",
                    ps_dummy_hlsl,
                    "main",
                    "ps_6_6",
                    PS_SPIRV_BINDING_OFFSET,
                );
                gfx_psos.push(mesh_pso(
                    11,
                    None,
                    ms_spv,
                    psd_spv,
                    merge_bindings(&[convert_bindings(&ms_b), convert_bindings(&psd_b)]),
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                ));
                let mut slots = bind_tex_slots(&ms_b, SHADER_STAGE_MESH_EXT);
                slots.push(uav_buf_slot(
                    find_binding(&ms_b, DxbcBindingKind::StructuredUav, 8),
                    ORIG_ID,
                    orig_bytes as u64,
                    SHADER_STAGE_MESH_EXT,
                ));
                cmds.extend([
                    D3d12ExecCommand::ClearRtv {
                        resource_id: RT_ID,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        color: [0.0, 0.0, 0.0, 1.0],
                        rects: Vec::new(),
                    },
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![rt_full(RT_ID)],
                        dsv: None,
                    },
                    D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 8.0, 1.0, 0.0, 1.0]]),
                    D3d12ExecCommand::SetScissors(vec![[0, 0, 8, 1]]),
                    D3d12ExecCommand::DispatchMesh {
                        pso_id: 11,
                        bindings: slots,
                        x: 1,
                        y: 1,
                        z: 1,
                    },
                ]);
            }
            "lib_6_5" => {
                let (rg_spv, rg_b) =
                    compile_hlsl_stage("e466_rw_rg", &lib_hlsl, "RayGen", "lib_6_5", 0);
                let (ch_spv, ch_b) =
                    compile_hlsl_stage("e466_rw_ch", &lib_hlsl, "ClosestHit", "lib_6_5", 0);
                let (ms_spv, ms_b) =
                    compile_hlsl_stage("e466_rw_msrt", &lib_hlsl, "Miss", "lib_6_5", 0);
                let pso_id = 4662 + stage_idx as u64;
                let (tlas_id, _sbt_id, sbt) = build_single_tri_rt(
                    &mut env.exec,
                    &env.info,
                    pso_id,
                    vec![
                        D3d12ExecRtShaderSpec {
                            export_name: "RayGen".to_owned(),
                            stage: D3d12ExecRtShaderStage::RayGeneration,
                            spirv: rg_spv,
                            bindings: convert_bindings(&rg_b),
                        },
                        D3d12ExecRtShaderSpec {
                            export_name: "ClosestHit".to_owned(),
                            stage: D3d12ExecRtShaderStage::ClosestHit,
                            spirv: ch_spv,
                            bindings: convert_bindings(&ch_b),
                        },
                        D3d12ExecRtShaderSpec {
                            export_name: "Miss".to_owned(),
                            stage: D3d12ExecRtShaderStage::Miss,
                            spirv: ms_spv,
                            bindings: convert_bindings(&ms_b),
                        },
                    ],
                    200,
                    &mut resources,
                    &mut uploads,
                    &mut cmds,
                );
                let mut slots = bind_tex_slots(&rg_b, SHADER_STAGE_ALL_RT_KHR);
                slots.push(as_slot(
                    find_binding(&rg_b, DxbcBindingKind::AccelerationStructure, 0),
                    tlas_id,
                    SHADER_STAGE_ALL_RT_KHR,
                ));
                slots.push(uav_buf_slot(
                    find_binding(&rg_b, DxbcBindingKind::StructuredUav, 8),
                    ORIG_ID,
                    orig_bytes as u64,
                    SHADER_STAGE_ALL_RT_KHR,
                ));
                cmds.push(D3d12ExecCommand::TraceRays {
                    pso_id,
                    bindings: slots,
                    raygen: sbt.raygen,
                    miss: sbt.miss,
                    hit_group: sbt.hit_group,
                    callable: sbt.callable,
                    width: 8,
                    height: 1,
                    depth: 1,
                });
            }
            other => unreachable!("{other}"),
        }

        let mut rb_slots = bind_tex_slots(&read_spv_b.1, SHADER_STAGE_COMPUTE_BIT);
        rb_slots.push(uav_buf_slot(
            find_binding(&read_spv_b.1, DxbcBindingKind::StructuredUav, 8),
            DUMP_ID,
            dump_bytes as u64,
            SHADER_STAGE_COMPUTE_BIT,
        ));
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: 2,
            bindings: rb_slots,
            x: 1,
            y: 1,
            z: 1,
        });

        let upload_refs: Vec<(u64, &[u8])> =
            uploads.iter().map(|(id, b)| (*id, b.as_slice())).collect();
        let res = env
            .exec
            .execute_batch(
                &resources,
                &upload_refs,
                &readbacks,
                &gfx_psos,
                &cmp_psos,
                &cmds,
                None,
            )
            .unwrap_or_else(|e| panic!("[rwtex_atomics::{stage}] batch failed: {e}"));

        let dump = readback_bytes(&res, DUMP_ID);
        let orig = readback_bytes(&res, ORIG_ID);
        for x in 0..10usize {
            let u_vals = [
                u32_at(dump, x * 4),
                u32_at(dump, x * 4 + 1),
                u32_at(dump, x * 4 + 2),
                u32_at(dump, x * 4 + 3),
            ];
            let i_vals = [
                i32_at(dump, (10 + x) * 4),
                i32_at(dump, (10 + x) * 4 + 1),
                i32_at(dump, (10 + x) * 4 + 2),
                i32_at(dump, (10 + x) * 4 + 3),
            ];
            if x == 7 {
                for (dim_idx, &v) in u_vals.iter().enumerate() {
                    assert!(
                        (1000..1008).contains(&v),
                        "[{stage}] uint CompareExchange dim={dim_idx} got {v}"
                    );
                }
                for (dim_idx, &v) in i_vals.iter().enumerate() {
                    assert!(
                        (-1007..=-1000).contains(&v),
                        "[{stage}] int CompareExchange dim={dim_idx} got {v}"
                    );
                }
            } else {
                assert_eq!(
                    u_vals, [expected_u[x]; 4],
                    "[{stage}] uint atomic slot x={x} mismatch across 1D/2D/3D/2DArray"
                );
                assert_eq!(
                    i_vals, [expected_i[x]; 4],
                    "[{stage}] int atomic slot x={x} mismatch across 1D/2D/3D/2DArray"
                );
            }
        }
        // Check returned orig values: Add sums, Exchange orig, CompareExchange exactly 1 winner.
        let mut ce_u_winners = 0usize;
        let mut ce_i_winners = 0usize;
        let mut ce_au_winners = 0usize;
        let mut ce_ai_winners = 0usize;
        for t in 0..8usize {
            let ce_u = u32_at(orig, t * 8 + 2);
            let ce_i = i32_at(orig, t * 8 + 3);
            let ce_au = u32_at(orig, t * 8 + 6);
            let ce_ai = i32_at(orig, t * 8 + 7);
            if ce_u == 42 {
                ce_u_winners += 1;
            }
            if ce_i == -42 {
                ce_i_winners += 1;
            }
            if ce_au == 42 {
                ce_au_winners += 1;
            }
            if ce_ai == -42 {
                ce_ai_winners += 1;
            }
            if t == 3 {
                assert_eq!(u32_at(orig, t * 8 + 4), 77, "[{stage}] Exchange uint orig");
                assert_eq!(i32_at(orig, t * 8 + 5), -77, "[{stage}] Exchange int orig");
            }
        }
        assert_eq!(ce_u_winners, 1, "[{stage}] 1D uint CAS winners");
        assert_eq!(ce_i_winners, 1, "[{stage}] 1D int CAS winners");
        assert_eq!(ce_au_winners, 1, "[{stage}] 2DArray uint CAS winners");
        assert_eq!(ce_ai_winners, 1, "[{stage}] 2DArray int CAS winners");
        eprintln!("[entry466::rwtex_atomics::{stage}] PASS (all 9 ops x 4 dims x uint/int)");
    }
}

// ============================================================================
// Test 4: Complex Multi-Parameter Root Signature (Compute + Graphics)
// ============================================================================

#[test]
fn entry466_complex_root_signature_gfx_compute_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("complex_rootsig") else {
        return;
    };

    // Combines in ONE chained compute + graphics batch:
    //   - 32-bit inline root constants (b0: 8 words) in CS, VS, and PS
    //   - Root CBV (b1: UniformBuffer) in CS, VS, and PS
    //   - Root SRV (t0: StructuredBuffer<uint4>) in CS and PS
    //   - Root UAV (u0: RWStructuredBuffer<uint4>) in CS and PS
    //   - SRV descriptor table (t1, t2, t3: Texture2D<float4>)
    //   - UAV descriptor table (u1: RWTexture2D<float4> written by CS, sampled by PS)
    //   - Sampler descriptor table (s0, s1: dynamic point/clamp + linear/wrap)
    //   - 4 static samplers (s2=point/clamp, s3=linear/wrap, s4=point/mirror, s5=linear/border)
    let cs_hlsl = r#"
cbuffer RootConsts : register(b0) {
    uint4 rc0;
    uint4 rc1;
};
cbuffer RootCbv : register(b1) {
    uint4 cb0;
    float4 cbScale;
};
StructuredBuffer<uint4> rootSrv : register(t0);
Texture2D<float4> srvTexA : register(t1);
Texture2D<float4> srvTexB : register(t2);
RWStructuredBuffer<uint4> rootUav : register(u0);
RWTexture2D<float4> uavTex : register(u1);
SamplerState smpTbl0 : register(s0);
SamplerState smpTbl1 : register(s1);
SamplerState staticClamp : register(s2);
SamplerState staticWrap : register(s3);
SamplerState staticMirror : register(s4);
SamplerState staticBorder : register(s5);

[numthreads(4, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    uint4 sVal = rootSrv[i];
    uint4 mixed = sVal + rc0 + (rc1 ^ cb0);
    rootUav[i] = mixed;

    float4 a = srvTexA.SampleLevel(smpTbl0, float2(0.25, 0.25), 0.0);
    float4 b = srvTexB.SampleLevel(smpTbl1, float2(1.25, 0.25), 0.0);
    float4 c = srvTexA.SampleLevel(staticClamp, float2(-0.5, 0.25), 0.0);
    float4 d = srvTexA.SampleLevel(staticWrap, float2(1.75, 0.25), 0.0);
    float4 e = srvTexA.SampleLevel(staticMirror, float2(1.25, 0.25), 0.0);
    float4 f = srvTexA.SampleLevel(staticBorder, float2(1.5, 0.5), 0.0);
    if (i == 0u) { uavTex[uint2(0u, 0u)] = a; }
    if (i == 1u) { uavTex[uint2(1u, 0u)] = b * cbScale; }
    if (i == 2u) { uavTex[uint2(2u, 0u)] = c + d * 0.0; }
    if (i == 3u) { uavTex[uint2(3u, 0u)] = float4(e.r, f.g, f.b, 1.0); }
}
"#;

    let vs_hlsl = r#"
cbuffer RootConsts : register(b0) {
    uint4 rc0;
    uint4 rc1;
};
cbuffer RootCbv : register(b1) {
    uint4 cb0;
    float4 cbScale;
};
struct VSOut {
    float4 pos : SV_Position;
    nointerpolation uint tag : TEXCOORD0;
};
VSOut main(uint vid : SV_VertexID) {
    VSOut o;
    float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);
    o.pos = float4(p, 0.0, 1.0);
    o.tag = rc0.x ^ cb0.x;
    return o;
}
"#;

    let ps_hlsl = r#"
cbuffer RootConsts : register(b0) {
    uint4 rc0;
    uint4 rc1;
};
cbuffer RootCbv : register(b1) {
    uint4 cb0;
    float4 cbScale;
};
StructuredBuffer<uint4> csOutSrv : register(t0);
Texture2D<float4> srvTexA : register(t1);
Texture2D<float4> srvTexB : register(t2);
Texture2D<float4> csUavAsSrv : register(t3);
RWStructuredBuffer<uint4> psUav : register(u0);
SamplerState smpTbl0 : register(s0);
SamplerState smpTbl1 : register(s1);
SamplerState staticClamp : register(s2);
SamplerState staticWrap : register(s3);
SamplerState staticMirror : register(s4);
SamplerState staticBorder : register(s5);

struct PSIn {
    float4 pos : SV_Position;
    nointerpolation uint tag : TEXCOORD0;
};

float4 main(PSIn input) : SV_Target0 {
    uint x = (uint)input.pos.x;
    if (x == 0u) {
        psUav[0u] = csOutSrv[0u] + uint4(input.tag, rc1.w, cb0.w, 1u);
        return csUavAsSrv.SampleLevel(smpTbl0, float2(0.125, 0.5), 0.0);
    }
    if (x == 1u) {
        return srvTexB.SampleLevel(smpTbl1, float2(1.25, 0.5), 0.0);
    }
    if (x == 2u) {
        // Static clamp at u=-0.5 -> samples left texel (red)
        return srvTexA.SampleLevel(staticClamp, float2(-0.5, 0.5), 0.0);
    }
    if (x == 3u) {
        // Static wrap at u=1.75 -> wraps to 0.75 (right texel: blue)
        return srvTexA.SampleLevel(staticWrap, float2(1.75, 0.5), 0.0);
    }
    if (x == 4u) {
        // Static mirror at u=1.25 -> mirrors to 0.75 (right texel: blue)
        return srvTexA.SampleLevel(staticMirror, float2(1.25, 0.5), 0.0);
    }
    if (x == 5u) {
        // Static border at u=1.5 -> border color (opaque white or custom)
        return srvTexA.SampleLevel(staticBorder, float2(1.5, 0.5), 0.0);
    }
    return float4(0.0, 0.0, 0.0, 1.0);
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_stage("e466_rs_cs", cs_hlsl, "main", "cs_6_6", 0);
    let (vs_spv, vs_b) = compile_hlsl_stage("e466_rs_vs", vs_hlsl, "main", "vs_6_6", 0);
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e466_rs_ps",
        ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    const CBV_ID: u64 = 10;
    const SRV_BUF_ID: u64 = 11;
    const CS_UAV_BUF_ID: u64 = 12;
    const PS_UAV_BUF_ID: u64 = 13;
    const TEX_A_ID: u64 = 20;
    const UP_A_ID: u64 = 21;
    const TEX_B_ID: u64 = 22;
    const UP_B_ID: u64 = 23;
    const CS_UAV_TEX_ID: u64 = 24;
    const RT_ID: u64 = 30;
    const RB_RT_ID: u64 = 31;

    // 2x1 Texture A: left=(255,0,0,255) red, right=(0,0,255,255) blue.
    let pitch = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT as usize;
    let mut tex_a_bytes = vec![0u8; pitch];
    tex_a_bytes[0..4].copy_from_slice(&[255, 0, 0, 255]);
    tex_a_bytes[4..8].copy_from_slice(&[0, 0, 255, 255]);
    // 2x1 Texture B: left=(0,255,0,255) green, right=(255,255,0,255) yellow.
    let mut tex_b_bytes = vec![0u8; pitch];
    tex_b_bytes[0..4].copy_from_slice(&[0, 255, 0, 255]);
    tex_b_bytes[4..8].copy_from_slice(&[255, 255, 0, 255]);

    let rc_words: Vec<u32> = vec![10, 20, 30, 40, 0x0F, 0xF0, 0xAA, 0x55];
    let cbv_words: [u32; 8] = [
        0x03,
        0x0C,
        0x33,
        0xCC,
        1.0f32.to_bits(),
        1.0f32.to_bits(),
        1.0f32.to_bits(),
        1.0f32.to_bits(),
    ];
    let srv_words: [u32; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];

    let resources = vec![
        buf_spec(CBV_ID, 256, true, false),
        buf_spec(SRV_BUF_ID, 256, true, false),
        buf_spec(CS_UAV_BUF_ID, 256, true, true),
        buf_spec(PS_UAV_BUF_ID, 256, true, true),
        tex_2d(TEX_A_ID, 2, 1, DXGI_FORMAT_R8G8B8A8_UNORM),
        buf_spec(UP_A_ID, pitch as u64, true, false),
        tex_2d(TEX_B_ID, 2, 1, DXGI_FORMAT_R8G8B8A8_UNORM),
        buf_spec(UP_B_ID, pitch as u64, true, false),
        tex_dim(CS_UAV_TEX_ID, 3, 4, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM),
        tex_2d(RT_ID, 8, 1, DXGI_FORMAT_R8G8B8A8_UNORM),
        buf_spec(RB_RT_ID, pitch as u64, false, true),
    ];
    let cbv_bytes = pack_u32_slice(&cbv_words);
    let srv_bytes = pack_u32_slice(&srv_words);
    let zeros = vec![0u8; 256];
    let uploads: Vec<(u64, &[u8])> = vec![
        (CBV_ID, &cbv_bytes),
        (SRV_BUF_ID, &srv_bytes),
        (CS_UAV_BUF_ID, &zeros),
        (PS_UAV_BUF_ID, &zeros),
        (UP_A_ID, &tex_a_bytes),
        (UP_B_ID, &tex_b_bytes),
    ];
    let readbacks = vec![(CS_UAV_BUF_ID, 64), (PS_UAV_BUF_ID, 16), (RB_RT_ID, pitch)];

    let use_custom_border = env.info.custom_border_color;
    let (border_enum, custom_rgba, expected_border_px) = if use_custom_border {
        (0u32, Some([0.25f32, 0.75, 0.5, 1.0]), [64u8, 191, 128, 255])
    } else {
        (4u32, None, [255u8, 255, 255, 255]) // VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE
    };

    let make_samplers = |bindings: &[DxbcSpirvBinding], mask: u32| -> Vec<D3d12ExecBoundSlot> {
        vec![
            sampler_slot(
                find_binding(bindings, DxbcBindingKind::Sampler, 0),
                D3D12_FILTER_MIN_MAG_MIP_POINT,
                D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                0,
                None,
                mask,
            ),
            sampler_slot(
                find_binding(bindings, DxbcBindingKind::Sampler, 1),
                D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                0,
                None,
                mask,
            ),
            sampler_slot(
                find_binding(bindings, DxbcBindingKind::Sampler, 2),
                D3D12_FILTER_MIN_MAG_MIP_POINT,
                D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                0,
                None,
                mask,
            ),
            sampler_slot(
                find_binding(bindings, DxbcBindingKind::Sampler, 3),
                D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                0,
                None,
                mask,
            ),
            sampler_slot(
                find_binding(bindings, DxbcBindingKind::Sampler, 4),
                D3D12_FILTER_MIN_MAG_MIP_POINT,
                D3D12_TEXTURE_ADDRESS_MODE_MIRROR,
                0,
                None,
                mask,
            ),
            sampler_slot(
                find_binding(bindings, DxbcBindingKind::Sampler, 5),
                D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                D3D12_TEXTURE_ADDRESS_MODE_BORDER,
                border_enum,
                custom_rgba,
                mask,
            ),
        ]
    };

    let mut cs_slots = vec![
        inline_const_slot(
            find_binding(&cs_b, DxbcBindingKind::ConstantBuffer, 0),
            rc_words.clone(),
            SHADER_STAGE_COMPUTE_BIT,
        ),
        cbv_buf_slot(
            find_binding(&cs_b, DxbcBindingKind::ConstantBuffer, 1),
            CBV_ID,
            256,
            SHADER_STAGE_COMPUTE_BIT,
        ),
        srv_buf_slot(
            find_binding(&cs_b, DxbcBindingKind::StructuredSrv, 0),
            SRV_BUF_ID,
            256,
            SHADER_STAGE_COMPUTE_BIT,
        ),
        uav_buf_slot(
            find_binding(&cs_b, DxbcBindingKind::StructuredUav, 0),
            CS_UAV_BUF_ID,
            256,
            SHADER_STAGE_COMPUTE_BIT,
        ),
        tex2d_srv_slot(
            find_binding(&cs_b, DxbcBindingKind::TextureSrv, 1),
            TEX_A_ID,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            SHADER_STAGE_COMPUTE_BIT,
        ),
        tex2d_srv_slot(
            find_binding(&cs_b, DxbcBindingKind::TextureSrv, 2),
            TEX_B_ID,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            SHADER_STAGE_COMPUTE_BIT,
        ),
        storage_img_slot(
            find_binding(&cs_b, DxbcBindingKind::StorageImage, 1),
            CS_UAV_TEX_ID,
            1,
            D3D12_UAV_DIMENSION_TEXTURE2D,
            SHADER_STAGE_COMPUTE_BIT,
        ),
    ];
    cs_slots.extend(make_samplers(&cs_b, SHADER_STAGE_COMPUTE_BIT));

    let mut gfx_slots = vec![
        inline_const_slot(
            find_binding(&vs_b, DxbcBindingKind::ConstantBuffer, 0),
            rc_words.clone(),
            SHADER_STAGE_VERTEX_BIT,
        ),
        cbv_buf_slot(
            find_binding(&vs_b, DxbcBindingKind::ConstantBuffer, 1),
            CBV_ID,
            256,
            SHADER_STAGE_VERTEX_BIT,
        ),
        inline_const_slot(
            find_binding(&ps_b, DxbcBindingKind::ConstantBuffer, 0),
            rc_words.clone(),
            SHADER_STAGE_FRAGMENT_BIT,
        ),
        cbv_buf_slot(
            find_binding(&ps_b, DxbcBindingKind::ConstantBuffer, 1),
            CBV_ID,
            256,
            SHADER_STAGE_FRAGMENT_BIT,
        ),
        srv_buf_slot(
            find_binding(&ps_b, DxbcBindingKind::StructuredSrv, 0),
            CS_UAV_BUF_ID,
            256,
            SHADER_STAGE_FRAGMENT_BIT,
        ),
        uav_buf_slot(
            find_binding(&ps_b, DxbcBindingKind::StructuredUav, 0),
            PS_UAV_BUF_ID,
            256,
            SHADER_STAGE_FRAGMENT_BIT,
        ),
        tex2d_srv_slot(
            find_binding(&ps_b, DxbcBindingKind::TextureSrv, 1),
            TEX_A_ID,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            SHADER_STAGE_FRAGMENT_BIT,
        ),
        tex2d_srv_slot(
            find_binding(&ps_b, DxbcBindingKind::TextureSrv, 2),
            TEX_B_ID,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            SHADER_STAGE_FRAGMENT_BIT,
        ),
        tex2d_srv_slot(
            find_binding(&ps_b, DxbcBindingKind::TextureSrv, 3),
            CS_UAV_TEX_ID,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            SHADER_STAGE_FRAGMENT_BIT,
        ),
    ];
    gfx_slots.extend(make_samplers(&ps_b, SHADER_STAGE_FRAGMENT_BIT));

    let cmp_psos = vec![D3d12ExecComputePsoSpec {
        id: 1,
        cs_spirv: cs_spv,
        bindings: convert_bindings(&cs_b),
    }];
    let gfx_psos = vec![base_gfx_pso(
        2,
        vs_spv,
        ps_spv,
        merge_bindings(&[convert_bindings(&vs_b), convert_bindings(&ps_b)]),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    )];

    let cmds = vec![
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_A_ID,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: UP_A_ID,
            src_offset: 0,
            row_pitch: D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
            width: 2,
            height: 1,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_B_ID,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: UP_B_ID,
            src_offset: 0,
            row_pitch: D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
            width: 2,
            height: 1,
            depth: 1,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 1,
            bindings: cs_slots,
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![rt_full(RT_ID)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 8.0, 1.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 8, 1]]),
        D3d12ExecCommand::SetTopology(4),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 2,
            bindings: gfx_slots,
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_RT_ID,
            dst_offset: 0,
            row_pitch: D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
            width: 8,
            height: 1,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = env
        .exec
        .execute_batch(
            &resources, &uploads, &readbacks, &gfx_psos, &cmp_psos, &cmds, None,
        )
        .expect("entry466_complex_root_signature_gfx_compute_gpu_e2e batch");

    let cs_buf = readback_bytes(&res, CS_UAV_BUF_ID);
    for i in 0..4usize {
        for k in 0..4usize {
            let expected = srv_words[i * 4 + k] + rc_words[k] + (rc_words[4 + k] ^ cbv_words[k]);
            assert_eq!(
                u32_at(cs_buf, i * 4 + k),
                expected,
                "CS rootUav[{i}][{k}] mismatch"
            );
        }
    }
    let ps_buf = readback_bytes(&res, PS_UAV_BUF_ID);
    let tag = rc_words[0] ^ cbv_words[0];
    let expected_ps_uav = [
        (srv_words[0] + rc_words[0] + (rc_words[4] ^ cbv_words[0])) + tag,
        (srv_words[1] + rc_words[1] + (rc_words[5] ^ cbv_words[1])) + rc_words[7],
        (srv_words[2] + rc_words[2] + (rc_words[6] ^ cbv_words[2])) + cbv_words[3],
        (srv_words[3] + rc_words[3] + (rc_words[7] ^ cbv_words[3])) + 1,
    ];
    for (k, &exp) in expected_ps_uav.iter().enumerate() {
        assert_eq!(u32_at(ps_buf, k), exp, "PS rootUav[0][{k}] mismatch");
    }

    let rt = readback_bytes(&res, RB_RT_ID);
    check_rgba_near(
        pixel_rgba8(rt, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT, 0, 0),
        [255, 0, 0, 255],
        2,
        "x0_cs_uav_tex",
    );
    check_rgba_near(
        pixel_rgba8(rt, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT, 1, 0),
        [0, 255, 0, 255],
        2,
        "x1_smp_tbl1_wrap",
    );
    check_rgba_near(
        pixel_rgba8(rt, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT, 2, 0),
        [255, 0, 0, 255],
        2,
        "x2_static_clamp",
    );
    check_rgba_near(
        pixel_rgba8(rt, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT, 3, 0),
        [0, 0, 255, 255],
        2,
        "x3_static_wrap",
    );
    check_rgba_near(
        pixel_rgba8(rt, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT, 4, 0),
        [0, 0, 255, 255],
        2,
        "x4_static_mirror",
    );
    check_rgba_near(
        pixel_rgba8(rt, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT, 5, 0),
        expected_border_px,
        2,
        "x5_static_border",
    );
}
