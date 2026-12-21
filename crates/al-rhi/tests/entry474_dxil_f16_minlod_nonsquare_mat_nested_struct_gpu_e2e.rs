//! Entry #474: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E suite covering:
//! 1. Binary DXIL SM 6.6 `f16`/`i16` math and 16-bit raw buffer loads/stores, plus
//!    `Texture1D`, `Texture1DArray`, and `Texture3D` `Sample`, `SampleBias`, `SampleLevel`,
//!    `SampleGrad`, and `CalculateLevelOfDetail` with `MinLod` clamping live on both adapters.
//! 2. HLSL non-square matrix casts (`float3x4` <-> `float4x3`, `(float2x3)gM44`,
//!    `(float3x2)gM44`, `transpose`, `mul`, `determinant`) and nested struct /
//!    array-of-struct constructors across all 5 stages (`cs_6_6`, `ps_6_6`, `ms_6_5`,
//!    `as_6_5`, `lib_6_5`) on both adapters.
//! 3. Cross-queue timeline-chained `Copy -> Compute -> Direct Graphics -> Copy` readback
//!    handoff across 2D, 3D, and Texture2DArray textures plus buffers with zero intermediate
//!    CPU waits.
//! 4. D3D12 `SetPredication` (`EQUAL_ZERO` and `NOT_EQUAL_ZERO`) across `DrawInstanced`,
//!    `DrawIndexedInstanced`, `DrawIndexedIndirect`, `Dispatch`, `DispatchIndirect`,
//!    `DispatchMesh`, and `CopyBufferRegion` (aligned, unaligned byte range, and overlapping
//!    same-buffer bounce) inside one batch on both adapters.

use al_rhi::d3d12_vk_exec::{
    pack_sbt_buffer, D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec,
    D3d12ExecGraphicsPsoSpec, D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecRtAsInputs,
    D3d12ExecRtDispatchTableRegion, D3d12ExecRtGeomSpec, D3d12ExecRtHitGroupSpec,
    D3d12ExecRtPsoSpec, D3d12ExecRtShaderSpec, D3d12ExecRtShaderStage, D3d12ExecRtTriangleGeomSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, SbtAlignment, SbtRecord,
    AS_SPIRV_BINDING_OFFSET, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::dxbc::{build_dxbc_container, parse_dxbc_container, DxbcProgramStage};
use al_shader::dxil::{lower_dxil_container_to_spirv, wrap_bitcode_as_dxil_chunk, BitcodeWriter};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, WaveTarget,
};
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

// DXGI formats
const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_UINT: u32 = 42;

// D3D12 resource / view dimensions
const D3D12_RESOURCE_DIMENSION_TEXTURE1D: u32 = 2;
const D3D12_RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;
const D3D12_RESOURCE_DIMENSION_TEXTURE3D: u32 = 4;

const D3D12_SRV_DIMENSION_TEXTURE1D: u32 = 2;
const D3D12_SRV_DIMENSION_TEXTURE1DARRAY: u32 = 3;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
const D3D12_SRV_DIMENSION_TEXTURE3D: u32 = 8;

const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
const D3D12_UAV_DIMENSION_TEXTURE3D: u32 = 8;

// D3D12 pipeline / sampler / predication constants
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_PREDICATION_OP_EQUAL_ZERO: u32 = 0;
const D3D12_PREDICATION_OP_NOT_EQUAL_ZERO: u32 = 1;

// Vulkan shader stage bits
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_TASK_EXT: u32 = 0x40;
const SHADER_STAGE_MESH_EXT: u32 = 0x80;
const SHADER_STAGE_ALL_RT_KHR: u32 = 0x3F00;

// SPIR-V inspection constants
const OP_CAPABILITY: u16 = 17;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_QUERY_LOD: u16 = 105;
const OP_U_CONVERT: u16 = 113;
const OP_S_CONVERT: u16 = 114;
const OP_F_CONVERT: u16 = 115;
const CAP_FLOAT16: u32 = 9;
const CAP_INT16: u32 = 22;
const CAP_SAMPLED_1D: u32 = 43;
const CAP_IMAGE_QUERY: u32 = 50;

// LLVM 3.7 bitcode constants
const BLOCKINFO_BLOCK_ID: u32 = 0;
const BLOCKINFO_CODE_SETBID: u32 = 1;
const MODULE_BLOCK_ID: u32 = 8;
const CONSTANTS_BLOCK_ID: u32 = 11;
const FUNCTION_BLOCK_ID: u32 = 12;
const VALUE_SYMTAB_BLOCK_ID: u32 = 14;
const METADATA_BLOCK_ID: u32 = 15;
const TYPE_BLOCK_ID_NEW: u32 = 17;

const MODULE_CODE_VERSION: u32 = 1;
const MODULE_CODE_FUNCTION: u32 = 8;

const TYPE_CODE_NUMENTRY: u32 = 1;
const TYPE_CODE_VOID: u32 = 2;
const TYPE_CODE_FLOAT: u32 = 3;
const TYPE_CODE_INTEGER: u32 = 7;
const TYPE_CODE_POINTER: u32 = 8;
const TYPE_CODE_HALF: u32 = 10;
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;

const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_UNDEF: u32 = 3;
const CST_CODE_INTEGER: u32 = 4;
const CST_CODE_FLOAT: u32 = 6;

const VST_CODE_ENTRY: u32 = 1;

const METADATA_STRING: u32 = 1;
const METADATA_VALUE: u32 = 2;
const METADATA_NODE: u32 = 3;
const METADATA_NAME: u32 = 4;
const METADATA_NAMED_NODE: u32 = 10;

const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_EXTRACTVAL: u32 = 26;
const FUNC_CODE_INST_CALL: u32 = 34;

// DXIL opcodes
const DXOP_SATURATE: u64 = 7;
const DXOP_COS: u64 = 12;
const DXOP_LOG: u64 = 23;
const DXOP_FMAX: u64 = 35;
const DXOP_IMAX: u64 = 37;
const DXOP_UMAX: u64 = 39;
const DXOP_FMAD: u64 = 46;
const DXOP_IMAD: u64 = 48;
const DXOP_DOT2: u64 = 54;
const DXOP_CREATE_HANDLE: u64 = 57;
const DXOP_SAMPLE: u64 = 60;
const DXOP_SAMPLE_BIAS: u64 = 61;
const DXOP_SAMPLE_LEVEL: u64 = 62;
const DXOP_SAMPLE_GRAD: u64 = 63;
const DXOP_CALCULATE_LOD: u64 = 81;
const DXOP_DERIV_FINE_X: u64 = 85;
const DXOP_RAW_BUFFER_LOAD: u64 = 139;
const DXOP_RAW_BUFFER_STORE: u64 = 140;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry474_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    info: VulkanAdapterInfo,
    supports_f16: bool,
    supports_i16: bool,
    supports_storage_16bit: bool,
    supports_mesh: bool,
    supports_task: bool,
    supports_rt_pipeline: bool,
    supports_cond: bool,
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
            eprintln!("[entry474::{label}] SKIP: Vulkan init failed: {e}");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_f16 = vk_dev.supports_shader_float16();
    let supports_i16 = vk_dev.supports_shader_int16();
    let supports_storage_16bit = vk_dev.supports_storage_buffer_16bit_access();
    let supports_mesh = vk_dev.supports_mesh_shader();
    let supports_task = vk_dev.supports_task_shader();
    let supports_rt_pipeline = info.capabilities.ray_tracing_pipeline;
    let supports_cond = vk_dev.supports_conditional_rendering();
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    eprintln!(
        "[entry474::{label}] adapter={} vendor=0x{:x} f16={} i16={} sb16={} mesh={} task={} rt={} cond={}",
        info.device_name,
        info.vendor_id,
        supports_f16,
        supports_i16,
        supports_storage_16bit,
        supports_mesh,
        supports_task,
        supports_rt_pipeline,
        supports_cond,
    );
    Some(TestEnv {
        exec,
        cache_dir,
        info,
        supports_f16,
        supports_i16,
        supports_storage_16bit,
        supports_mesh,
        supports_task,
        supports_rt_pipeline,
        supports_cond,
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

fn compile_hlsl_stage(
    label: &str,
    source: &str,
    entry_point: &str,
    target: &str,
    binding_shift: u32,
) -> (Vec<u32>, Vec<DxbcSpirvBinding>) {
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
    let raw_words = compiled.spirv.words;
    validate_spirv(&raw_words)
        .unwrap_or_else(|e| panic!("[{label}] pre-opt validate_spirv({target}) failed: {e}"));
    let (opt_words, _) = optimize_spirv_with_stats(raw_words)
        .unwrap_or_else(|e| panic!("[{label}] optimize_spirv_with_stats({target}) failed: {e}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("[{label}] post-opt validate_spirv({target}) failed: {e}"));
    if binding_shift == 0 {
        (opt_words, compiled.bindings)
    } else {
        let mut shifted = opt_words;
        shift_spirv_bindings(&mut shifted, binding_shift);
        let mut shifted_bindings = compiled.bindings;
        for b in &mut shifted_bindings {
            b.spirv_binding = b.spirv_binding.saturating_add(binding_shift);
        }
        validate_spirv(&shifted)
            .unwrap_or_else(|e| panic!("[{label}] shifted validate_spirv({target}) failed: {e}"));
        (shifted, shifted_bindings)
    }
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

fn collect_caps(words: &[u32]) -> BTreeSet<u32> {
    iter_spv(words)
        .into_iter()
        .filter_map(|(op, ops)| {
            (op == OP_CAPABILITY)
                .then(|| ops.first().copied())
                .flatten()
        })
        .collect()
}

fn count_op(words: &[u32], target: u16) -> usize {
    iter_spv(words)
        .into_iter()
        .filter(|(op, _)| *op == target)
        .count()
}

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        (((-v) as u64) << 1) | 1
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abbrev: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.as_bytes().iter().map(|&b| u64::from(b)).collect();
    w.write_unabbrev(abbrev, code, &ops);
}

fn md_val(w: &mut BitcodeWriter, abbrev: u32, ty: u64, val: u64) {
    w.write_unabbrev(abbrev, METADATA_VALUE, &[ty, val]);
}

fn md_str(w: &mut BitcodeWriter, abbrev: u32, s: &str) {
    write_str_rec(w, abbrev, METADATA_STRING, s);
}

fn md_node(w: &mut BitcodeWriter, abbrev: u32, ids_1based: &[u64]) {
    w.write_unabbrev(abbrev, METADATA_NODE, ids_1based);
}

fn md_named(w: &mut BitcodeWriter, abbrev: u32, name: &str, nodes_0based: &[u64]) {
    write_str_rec(w, abbrev, METADATA_NAME, name);
    w.write_unabbrev(abbrev, METADATA_NAMED_NODE, nodes_0based);
}

fn lower_dxil_checked(
    bc: &[u8],
    stage: DxbcProgramStage,
    major: u8,
    minor: u8,
    label: &str,
) -> (Vec<u32>, Vec<DxbcSpirvBinding>) {
    let dxil = wrap_bitcode_as_dxil_chunk(stage, major, minor, bc);
    let container = build_dxbc_container(&[(b"DXIL", &dxil)]);
    let parsed = parse_dxbc_container(&container)
        .unwrap_or_else(|e| panic!("[{label}] parse_dxbc_container failed: {e:?}"));
    let lowered = lower_dxil_container_to_spirv(&parsed, label, WaveTarget::Wave32, None)
        .unwrap_or_else(|e| panic!("[{label}] lower_dxil_container_to_spirv failed: {e:?}"));
    validate_spirv(&lowered.spirv.words)
        .unwrap_or_else(|e| panic!("[{label}] pre-opt validate_spirv failed: {e:?}"));
    let (opt, _) = optimize_spirv_with_stats(lowered.spirv.words)
        .unwrap_or_else(|e| panic!("[{label}] opt failed: {e:?}"));
    validate_spirv(&opt)
        .unwrap_or_else(|e| panic!("[{label}] post-opt validate_spirv failed: {e:?}"));
    (opt, lowered.bindings)
}

fn align_up_u32(val: u32, align: u32) -> u32 {
    (val + align - 1) & !(align - 1)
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

#[allow(clippy::too_many_arguments)]
fn tex_spec(
    id: u64,
    dimension: u32,
    width: u32,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    dxgi_format: u32,
    allow_rt: bool,
    _allow_uav: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension,
            width,
            height,
            depth_or_array_size: u32::from(depth_or_array_size),
            mip_levels: u32::from(mip_levels),
            dxgi_format,
            sample_count: 1,
            is_depth: false,
            is_rtv: allow_rt,
        },
        placed_heap: None,
    }
}

fn rt_full(id: u64) -> D3d12ExecRenderTarget {
    D3d12ExecRenderTarget::mip(id, 0)
}

fn default_stencil() -> D3d12ExecStencilOpDesc {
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
    rt_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_arr = [0u32; 8];
    rtv_arr[0] = rt_format;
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
        depth_func: D3D12_CMP_ALWAYS,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: default_stencil(),
        back_stencil: default_stencil(),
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
    rt_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut spec = base_gfx_pso(id, Vec::new(), ps_spirv, bindings, rt_format);
    spec.as_spirv = as_spirv;
    spec.ms_spirv = Some(ms_spirv);
    spec
}

fn cb_slot(binding: u32, resource_id: u64, size: u64, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 0,
        stages,
        payload: D3d12ExecResolvedBinding::UniformBuffer {
            resource_id,
            offset: 0,
            size,
        },
    }
}

fn uav_buf_slot(binding: u32, resource_id: u64, size: u64, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 4,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id,
            offset: 0,
            size,
        },
    }
}

fn srv_buf_slot(binding: u32, resource_id: u64, size: u64, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 2,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id,
            offset: 0,
            size,
        },
    }
}

fn tex_srv_slot(
    binding: u32,
    resource_id: u64,
    format: u32,
    view_dimension: u32,
    mip_levels: u32,
    array_size: u32,
    stages: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 1,
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id,
            most_detailed_mip: 0,
            mip_levels,
            dxgi_format: format,
            view_dimension,
            shader_4_component_mapping: 0x1688, // D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING
            first_array_slice: 0,
            array_size,
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn tex_uav_slot(
    binding: u32,
    resource_id: u64,
    _format: u32,
    view_dimension: u32,
    mip_slice: u32,
    first_array_slice: u32,
    array_size: u32,
    stages: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 10,
        stages,
        payload: D3d12ExecResolvedBinding::StorageImage {
            resource_id,
            mip_slice,
            first_array_slice,
            array_size,
            view_dimension,
        },
    }
}

fn sampler_slot(binding: u32, max_lod: f32, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 3,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
            address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 0,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod,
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

fn u16_at(buf: &[u8], byte_off: usize) -> u16 {
    u16::from_le_bytes([buf[byte_off], buf[byte_off + 1]])
}

fn f32_at(buf: &[u8], word_idx: usize) -> f32 {
    f32::from_bits(u32_at(buf, word_idx))
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x3FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut e = 127i32 - 14;
        let mut m = mant;
        while (m & 0x400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3FF;
        f32::from_bits(sign | ((e as u32) << 23) | (m << 13))
    } else if exp == 31 {
        f32::from_bits(sign | (0xFFu32 << 23) | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (mant << 13))
    }
}

fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 31) & 1) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7FFFFF;
    if exp == 255 {
        return (sign << 15) | (0x1F << 10) | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return (sign << 15) | (0x1F << 10);
    }
    if e <= 0 {
        if e < -10 {
            return sign << 15;
        }
        let m = (mant | 0x800000) >> (1 - e);
        return (sign << 15) | ((m + 0x1000) >> 13) as u16;
    }
    let mut half = (sign << 15) | ((e as u16) << 10) | ((mant >> 13) as u16);
    if (mant & 0x1000) != 0 {
        half = half.wrapping_add(1);
    }
    half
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

fn read_rgba8(buf: &[u8], pitch: usize, x: usize, y: usize) -> [u8; 4] {
    let o = y * pitch + x * 4;
    [buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]
}

const FULLSCREEN_VS_HLSL: &str = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    return float4(p, 0.0, 1.0);
}
"#;

const PASS_THROUGH_PS_HLSL: &str = r#"
struct PSIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 main(PSIn i) : SV_Target0 {
    return i.col;
}
"#;

const PASS_THROUGH_MS_PAYLOAD_HLSL: &str = r#"
struct P { uint dummy; };
struct V {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
[outputtopology("triangle")]
[numthreads(1,1,1)]
void main(uint tid : SV_GroupIndex, in payload P pl, out vertices V v[3], out indices uint3 tri[1]) {
    SetMeshOutputCounts(3, 1);
    float c = float(pl.dummy) * 0.0 + 1.0;
    v[0].pos = float4(-1.0, -1.0, 0.0, 1.0); v[0].col = float4(c, 0.0, 0.0, 1.0);
    v[1].pos = float4( 3.0, -1.0, 0.0, 1.0); v[1].col = float4(c, 0.0, 0.0, 1.0);
    v[2].pos = float4(-1.0,  3.0, 0.0, 1.0); v[2].col = float4(c, 0.0, 0.0, 1.0);
    tri[0] = uint3(0, 1, 2);
}
"#;

const MINIMAL_RT_MISS_HLSL: &str = r#"
struct Payload { float4 color; };
[shader("miss")]
void Miss(inout Payload p) {
    p.color = float4(0.0, 0.0, 0.0, 1.0);
}
"#;

const MINIMAL_RT_CHIT_HLSL: &str = r#"
struct Payload { float4 color; };
struct Attrs { float2 b; };
[shader("closesthit")]
void ClosestHit(inout Payload p, Attrs a) {
    p.color = float4(1.0, a.b.x, a.b.y, 1.0);
}
"#;

struct SbtLayoutWrap {
    raygen: D3d12ExecRtDispatchTableRegion,
    miss: D3d12ExecRtDispatchTableRegion,
    hit_group: D3d12ExecRtDispatchTableRegion,
    callable: D3d12ExecRtDispatchTableRegion,
}

#[allow(clippy::too_many_arguments)]
fn build_single_tri_rt(
    exec: &mut D3d12VkExecutor,
    info: &VulkanAdapterInfo,
    pso_id: u64,
    shaders: Vec<D3d12ExecRtShaderSpec>,
    base_res_id: u64,
    resources: &mut Vec<D3d12ExecResourceSpec>,
    uploads: &mut Vec<(u64, Vec<u8>)>,
    cmds: &mut Vec<D3d12ExecCommand>,
) -> SbtLayoutWrap {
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
        id: pso_id,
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
    let rg_name = spec
        .shaders
        .iter()
        .find(|s| s.stage == D3d12ExecRtShaderStage::RayGeneration)
        .expect("RayGeneration shader")
        .export_name
        .as_str();
    let ms_name = spec
        .shaders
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
    uploads.push((vb_id, pack_f32_slice(&tri_verts)));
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
    }
}

// ============================================================================
// 1. Live GPU E2E for Entry #471 binary DXIL SM 6.6 f16/i16 math + rawBuffer
//    loads/stores + Texture1D/1DArray/3D Sample variants, CalculateLOD, MinLod
// ============================================================================

fn build_dxil_f16_i16_module(include_deriv: bool) -> Vec<u8> {
    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    let mut bw = BitcodeWriter::new();
    let bi = bw.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    bw.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    bw.end_subblock(2, bi);

    let mb = bw.enter_subblock(2, MODULE_BLOCK_ID, 4);
    bw.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = bw.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    bw.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[23]);
    bw.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    bw.write_unabbrev(4, TYPE_CODE_HALF, &[]); // 1
    bw.write_unabbrev(4, TYPE_CODE_INTEGER, &[16]); // 2
    bw.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 3
    bw.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4
    bw.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 5
    bw.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 6
    write_str_rec(&mut bw, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    bw.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 22]); // 7
    write_str_rec(&mut bw, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.f16");
    bw.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1, 3]); // 8
    write_str_rec(&mut bw, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.i16");
    bw.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 2, 2, 2, 3]); // 9
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 10
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 7, 3, 5, 3, 3, 4]); // 11
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 8, 3, 7, 3, 3, 5, 3]); // 12
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 9, 3, 7, 3, 3, 5, 3]); // 13
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 3, 7, 3, 3, 1, 1, 1, 1, 5, 3]); // 14
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 3, 7, 3, 3, 2, 2, 2, 2, 5, 3]); // 15
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 3, 1]); // 16
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 3, 1, 1]); // 17
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 3, 1, 1, 1]); // 18
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 3, 1, 1, 1, 1]); // 19
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 3, 2, 2]); // 20
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 3, 2, 2, 2]); // 21
    bw.write_unabbrev(4, TYPE_CODE_POINTER, &[5, 0]); // 22
    bw.end_subblock(4, tb);

    for fty in [10u64, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21] {
        let is_decl = u64::from(fty != 10);
        bw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[fty, 0, is_decl, 0]);
    }

    let cb = bw.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    for &v in &[
        0u64,
        16, // byte offset 16 for i16 input (output writes f16 at 32, i16 at 48)
        32,
        11, // raw buffer shape kind
        DXOP_CREATE_HANDLE,
        DXOP_RAW_BUFFER_LOAD,
        DXOP_RAW_BUFFER_STORE,
        DXOP_COS,
        DXOP_LOG,
        DXOP_SATURATE,
        DXOP_FMAX,
        DXOP_FMAD,
        DXOP_DOT2,
        DXOP_IMAX,
        DXOP_UMAX,
        DXOP_IMAD,
        DXOP_DERIV_FINE_X,
        48, // byte offset 48 for i16 output
        1,  // i32 1 for metadata range/space/shape
    ] {
        bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v as i64)]);
    }
    // IDs: 12=0, 13=16, 14=32, 15=11, 16=CH, 17=RBL, 18=RBS, 19=COS, 20=LOG, 21=SAT,
    // 22=FMAX, 23=FMAD, 24=DOT2, 25=IMAX, 26=UMAX, 27=IMAD, 28=DFX, 29=48, 30=1
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[5]);
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 31: UAV
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0x3)]); // 32: mask xy
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0xF)]); // 33: mask xyzw
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[4]);
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[0]); // 34: false
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    bw.write_unabbrev(4, CST_CODE_UNDEF, &[]); // 35: undef i32
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 36: align 2
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    bw.write_unabbrev(4, CST_CODE_FLOAT, &[0x3C00]); // 37: 1.0h
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 38: 3i16
    bw.end_subblock(4, cb);

    let st = bw.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0u64, "main"),
        (1, "dx.op.createHandle"),
        (2, "dx.op.rawBufferLoad.f16"),
        (3, "dx.op.rawBufferLoad.i16"),
        (4, "dx.op.rawBufferStore.f16"),
        (5, "dx.op.rawBufferStore.i16"),
        (6, "dx.op.unary.f16"),
        (7, "dx.op.binary.f16"),
        (8, "dx.op.tertiary.f16"),
        (9, "dx.op.dot2.f16"),
        (10, "dx.op.binary.i16"),
        (11, "dx.op.tertiary.i16"),
    ] {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        bw.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    bw.end_subblock(4, st);

    let mdb = bw.enter_subblock(4, METADATA_BLOCK_ID, 4);
    md_val(&mut bw, 4, 3, 12); // 0: i32 0
    md_val(&mut bw, 4, 3, 30); // 1: i32 1
    md_val(&mut bw, 4, 3, 15); // 2: i32 11 (RawBuffer)
    md_str(&mut bw, 4, "u0"); // 3
    md_val(&mut bw, 4, 10, 0); // 4: fn main
    md_node(&mut bw, 4, &[1, 0, 4, 1, 1, 2, 3, 1, 1, 1, 0]); // 5
    md_node(&mut bw, 4, &[6]); // 6: uav list
    md_node(&mut bw, 4, &[0, 7, 0, 0]); // 7: dx.resources
    md_named(&mut bw, 4, "dx.resources", &[7]);
    md_str(&mut bw, 4, "main"); // 8
    md_node(&mut bw, 4, &[5, 9, 0, 8, 0]); // 9
    md_named(&mut bw, 4, "dx.entryPoints", &[9]);
    bw.end_subblock(4, mdb);

    let fb = bw.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    bw.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut cur = 39usize;
    let h_u0 = cur;
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 1),
            rel(cur, 16),
            rel(cur, 31),
            rel(cur, 12),
            rel(cur, 12),
            rel(cur, 34),
        ],
    );
    cur += 1;
    // Load f16x2 at byte offset 0
    let ldf = cur;
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 2),
            rel(cur, 17),
            rel(cur, h_u0),
            rel(cur, 12),
            rel(cur, 35),
            rel(cur, 32),
            rel(cur, 36),
        ],
    );
    cur += 1;
    let f0 = cur;
    bw.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, ldf), 0]);
    cur += 1;
    let f1 = cur;
    bw.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, ldf), 1]);
    cur += 1;

    // c1 = cos(f0) [or deriv.fine.x(f0) on PS], c2 = log2(c1), c3 = saturate(c2)
    // b1 = fmax(c3, f1), t1 = fmad(b1, 1.0h, f0), d1 = dot2(t1, f1, 1.0h, f0)
    let u_op = if include_deriv { 28 } else { 19 };
    let c1 = cur;
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 6), rel(cur, u_op), rel(cur, f0)],
    );
    cur += 1;
    let c2 = cur;
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 6), rel(cur, 20), rel(cur, c1)],
    );
    cur += 1;
    let c3 = cur;
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 6), rel(cur, 21), rel(cur, c2)],
    );
    cur += 1;
    let b1 = cur;
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 7), rel(cur, 22), rel(cur, c3), rel(cur, f1)],
    );
    cur += 1;
    let t1 = cur;
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 8),
            rel(cur, 23),
            rel(cur, b1),
            rel(cur, 37),
            rel(cur, f0),
        ],
    );
    cur += 1;
    let d1 = cur;
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 9),
            rel(cur, 24),
            rel(cur, t1),
            rel(cur, f1),
            rel(cur, 37),
            rel(cur, f0),
        ],
    );
    cur += 1;
    // Store (d1, t1, b1, c3) as f16x4 at byte offset 32
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 4),
            rel(cur, 18),
            rel(cur, h_u0),
            rel(cur, 14),
            rel(cur, 35),
            rel(cur, d1),
            rel(cur, t1),
            rel(cur, b1),
            rel(cur, c3),
            rel(cur, 33),
            rel(cur, 36),
        ],
    );

    // Load i16x2 at byte offset 16
    let ldi = cur;
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 3),
            rel(cur, 17),
            rel(cur, h_u0),
            rel(cur, 13),
            rel(cur, 35),
            rel(cur, 32),
            rel(cur, 36),
        ],
    );
    cur += 1;
    let i0 = cur;
    bw.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, ldi), 0]);
    cur += 1;
    let i1 = cur;
    bw.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, ldi), 1]);
    cur += 1;
    // imx = imax(i0, i1), umx = umax(imx, 3), ima = imad(umx, 3, i0)
    let imx = cur;
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 10), rel(cur, 25), rel(cur, i0), rel(cur, i1)],
    );
    cur += 1;
    let umx = cur;
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 10),
            rel(cur, 26),
            rel(cur, imx),
            rel(cur, 38),
        ],
    );
    cur += 1;
    let ima = cur;
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 11),
            rel(cur, 27),
            rel(cur, umx),
            rel(cur, 38),
            rel(cur, i0),
        ],
    );
    cur += 1;
    // Store (ima, umx, imx, i0) as i16x4 at byte offset 48
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 5),
            rel(cur, 18),
            rel(cur, h_u0),
            rel(cur, 29),
            rel(cur, 35),
            rel(cur, ima),
            rel(cur, umx),
            rel(cur, imx),
            rel(cur, i0),
            rel(cur, 33),
            rel(cur, 36),
        ],
    );
    bw.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    bw.end_subblock(4, fb);
    bw.end_subblock(2, mb);
    bw.finish()
}

fn build_dxil_tex1d_3d_minlod_module(is_ps: bool) -> Vec<u8> {
    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    let mut bw = BitcodeWriter::new();
    let bi = bw.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    bw.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    bw.end_subblock(2, bi);

    let mb = bw.enter_subblock(2, MODULE_BLOCK_ID, 4);
    bw.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = bw.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    bw.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[15]);
    bw.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    bw.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    bw.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    bw.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3
    bw.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4
    bw.write_unabbrev(4, TYPE_CODE_POINTER, &[4, 0]); // 5
    write_str_rec(&mut bw, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    bw.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 5]); // 6
    write_str_rec(&mut bw, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.f32");
    bw.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1, 2]); // 7
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 8
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 4, 2, 2, 3]); // 9
    bw.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 7, 2, 6, 6, 1, 1, 1, 1, 2, 2, 2, 1],
    ); // 10: sample / sampleLevel
    bw.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 7, 2, 6, 6, 1, 1, 1, 1, 2, 2, 2, 1, 1],
    ); // 11: sampleBias
    bw.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 7, 2, 6, 6, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1],
    ); // 12: sampleGrad
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 6, 6, 1, 1, 1, 3]); // 13: calculateLOD
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 6, 2, 2, 1, 1, 1, 1, 4, 2]); // 14: rawBufferStore.f32
    bw.end_subblock(4, tb);

    for (fty, is_decl) in [
        (8u64, 0u64), // 0: main
        (9, 1),       // 1: createHandle
        (10, 1),      // 2: sample.f32
        (11, 1),      // 3: sampleBias.f32
        (10, 1),      // 4: sampleLevel.f32
        (12, 1),      // 5: sampleGrad.f32
        (13, 1),      // 6: calculateLOD
        (14, 1),      // 7: rawBufferStore.f32
    ] {
        bw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[fty, 0, is_decl, 0]);
    }

    let cb = bw.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    for &v in &[
        0u64,
        1,
        2,
        4,
        6,
        11,
        14,
        DXOP_CREATE_HANDLE,
        DXOP_SAMPLE,
        DXOP_SAMPLE_BIAS,
        DXOP_SAMPLE_LEVEL,
        DXOP_SAMPLE_GRAD,
        DXOP_CALCULATE_LOD,
        DXOP_RAW_BUFFER_STORE,
    ] {
        bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v as i64)]);
    }
    // 8=0, 9=1, 10=2, 11=4(Tex3D), 12=6(Tex1DArr), 13=11(RawBuf), 14=14(Smp),
    // 15=CH, 16=SMP, 17=BIAS, 18=LVL, 19=GRAD, 20=LOD, 21=RBS
    bw.write_unabbrev(4, CST_CODE_UNDEF, &[]); // 22: undef i32
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i8
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 23: SRV
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 24: UAV
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 25: Sampler
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0xF)]); // 26: mask xyzw
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[0]); // 27: false
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 28: true
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // float
    bw.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.3125f32.to_bits())]); // 29: u = 0.3125
    bw.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]); // 30: slice/lod = 1.0
    bw.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.375f32.to_bits())]); // 31: w = 0.375
    bw.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(2.0f32.to_bits())]); // 32: min_lod = 2.0
    bw.write_unabbrev(4, CST_CODE_UNDEF, &[]); // 33: undef float
    bw.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.5f32.to_bits())]); // 34: grad/bias = 0.5
    bw.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.0f32.to_bits())]); // 35: 0.0
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32 offsets for rawBufferStore
    for off in [16u64, 32, 48, 64, 80] {
        bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(off as i64)]);
    }
    // 36=16, 37=32, 38=48, 39=64, 40=80
    bw.end_subblock(4, cb);

    let st = bw.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0u64, "main"),
        (1, "dx.op.createHandle"),
        (2, "dx.op.sample.f32"),
        (3, "dx.op.sampleBias.f32"),
        (4, "dx.op.sampleLevel.f32"),
        (5, "dx.op.sampleGrad.f32"),
        (6, "dx.op.calculateLOD"),
        (7, "dx.op.rawBufferStore.f32"),
    ] {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        bw.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    bw.end_subblock(4, st);

    let mdb = bw.enter_subblock(4, METADATA_BLOCK_ID, 4);
    md_val(&mut bw, 4, 2, 8); // 0: i32 0
    md_val(&mut bw, 4, 2, 9); // 1: i32 1
    md_val(&mut bw, 4, 2, 10); // 2: i32 2
    md_val(&mut bw, 4, 2, 11); // 3: i32 4 (Tex3D)
    md_val(&mut bw, 4, 2, 12); // 4: i32 6 (Tex1DArray)
    md_val(&mut bw, 4, 2, 13); // 5: i32 11 (RawBuffer)
    md_val(&mut bw, 4, 2, 14); // 6: i32 14 (Sampler)
    md_str(&mut bw, 4, "t0"); // 7
    md_str(&mut bw, 4, "t1"); // 8
    md_str(&mut bw, 4, "t2"); // 9
    md_str(&mut bw, 4, "u0"); // 10
    md_str(&mut bw, 4, "s0"); // 11
    md_node(&mut bw, 4, &[1, 0, 8, 1, 1, 2, 2, 1, 0]); // 12: t0 Texture1D
    md_node(&mut bw, 4, &[2, 0, 9, 1, 2, 2, 5, 1, 0]); // 13: t1 Texture1DArray
    md_node(&mut bw, 4, &[3, 0, 10, 1, 3, 2, 4, 1, 0]); // 14: t2 Texture3D
    md_node(&mut bw, 4, &[13, 14, 15]); // 15: srv list
    md_node(&mut bw, 4, &[1, 0, 11, 1, 1, 2, 6, 1, 1, 1, 0]); // 16: u0 RawBuffer
    md_node(&mut bw, 4, &[17]); // 17: uav list
    md_node(&mut bw, 4, &[1, 0, 12, 1, 1, 2, 1, 0]); // 18: s0 Sampler
    md_node(&mut bw, 4, &[19]); // 19: smp list
    md_node(&mut bw, 4, &[16, 18, 0, 20]); // 20: dx.resources
    md_named(&mut bw, 4, "dx.resources", &[20]);
    md_str(&mut bw, 4, "main"); // 21
    md_val(&mut bw, 4, 8, 0); // 22: fn main
    md_node(&mut bw, 4, &[23, 22, 0, 21, 0]); // 23
    md_named(&mut bw, 4, "dx.entryPoints", &[23]);
    bw.end_subblock(4, mdb);

    let fb = bw.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    bw.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut cur = 41usize;
    let h_t0 = cur;
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 1),
            rel(cur, 15),
            rel(cur, 23),
            rel(cur, 8),
            rel(cur, 8),
            rel(cur, 27),
        ],
    );
    cur += 1;
    let h_t1 = cur;
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 1),
            rel(cur, 15),
            rel(cur, 23),
            rel(cur, 9),
            rel(cur, 9),
            rel(cur, 27),
        ],
    );
    cur += 1;
    let h_t2 = cur;
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 1),
            rel(cur, 15),
            rel(cur, 23),
            rel(cur, 10),
            rel(cur, 10),
            rel(cur, 27),
        ],
    );
    cur += 1;
    let h_u0 = cur;
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 1),
            rel(cur, 15),
            rel(cur, 24),
            rel(cur, 8),
            rel(cur, 8),
            rel(cur, 27),
        ],
    );
    cur += 1;
    let h_s0 = cur;
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 1),
            rel(cur, 15),
            rel(cur, 25),
            rel(cur, 8),
            rel(cur, 8),
            rel(cur, 27),
        ],
    );
    cur += 1;

    // For each texture, write 2 float4 records:
    //  rec A (off 0/32/64):  (Sample.x, SampleBias.x, SampleLevel(1.0).x, SampleGrad(0.5).x)
    //  rec B (off 16/48/80): (calc_or_grad.x, 0, 0, 0)
    // Coord mapping:
    //  t0 (Tex1D):      u = 0.3125
    //  t1 (Tex1DArray): u = 0.3125, slice = 1.0
    //  t2 (Tex3D):      u = 0.3125, v = 0.375, w = 0.375
    let specs: [(usize, usize, usize, usize, usize); 3] = [
        (h_t0, 35, 35, 8, 36),  // off 0, 16
        (h_t1, 30, 35, 37, 38), // off 32, 48
        (h_t2, 31, 31, 39, 40), // off 64, 80
    ];
    for (ht, coord_y, coord_z, off_a, off_b) in specs {
        let s = cur;
        let clamp_arg = if is_ps { 33 } else { 30 }; // compute Sample MinLod=1.0 -> mip 1
        bw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 2),
                rel(cur, 16),
                rel(cur, ht),
                rel(cur, h_s0),
                rel(cur, 29),
                rel(cur, coord_y),
                rel(cur, coord_z),
                rel(cur, 33),
                rel(cur, 22),
                rel(cur, 22),
                rel(cur, 22),
                rel(cur, clamp_arg),
            ],
        );
        cur += 1;
        let sx = cur;
        bw.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, s), 0]);
        cur += 1;

        // SampleBias(bias=0.5, min_lod=2.0) -> compute clamps to mip 2!
        let sb = cur;
        bw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 3),
                rel(cur, 17),
                rel(cur, ht),
                rel(cur, h_s0),
                rel(cur, 29),
                rel(cur, coord_y),
                rel(cur, coord_z),
                rel(cur, 33),
                rel(cur, 22),
                rel(cur, 22),
                rel(cur, 22),
                rel(cur, 34), // bias 0.5
                rel(cur, 32), // min_lod 2.0
            ],
        );
        cur += 1;
        let sbx = cur;
        bw.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, sb), 0]);
        cur += 1;

        // SampleLevel(lod=1.0) -> mip 1
        let sl = cur;
        bw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 4),
                rel(cur, 18),
                rel(cur, ht),
                rel(cur, h_s0),
                rel(cur, 29),
                rel(cur, coord_y),
                rel(cur, coord_z),
                rel(cur, 33),
                rel(cur, 22),
                rel(cur, 22),
                rel(cur, 22),
                rel(cur, 30), // lod 1.0
            ],
        );
        cur += 1;
        let slx = cur;
        bw.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, sl), 0]);
        cur += 1;

        // SampleGrad(ddx=(0.5,0,0), ddy=(0,0.5,0)) -> dx*w(8)=4 -> mip 2
        let sg = cur;
        bw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 5),
                rel(cur, 19),
                rel(cur, ht),
                rel(cur, h_s0),
                rel(cur, 29),
                rel(cur, coord_y),
                rel(cur, coord_z),
                rel(cur, 33),
                rel(cur, 22),
                rel(cur, 22),
                rel(cur, 22),
                rel(cur, 34), // ddx.x = 0.5
                rel(cur, 35), // ddx.y = 0.0
                rel(cur, 35), // ddx.z = 0.0
                rel(cur, 35), // ddy.x = 0.0
                rel(cur, 34), // ddy.y = 0.5
                rel(cur, 35), // ddy.z = 0.0
                rel(cur, 33), // clamp = undef
            ],
        );
        cur += 1;
        let sgx = cur;
        bw.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, sg), 0]);
        cur += 1;

        let lod_val = if is_ps {
            let l = cur;
            bw.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 6),
                    rel(cur, 20),
                    rel(cur, ht),
                    rel(cur, h_s0),
                    rel(cur, 29),
                    rel(cur, coord_y),
                    rel(cur, coord_z),
                    rel(cur, 28), // bClamped = true
                ],
            );
            cur += 1;
            l
        } else {
            sgx
        };

        // Store rec A
        bw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 7),
                rel(cur, 21),
                rel(cur, h_u0),
                rel(cur, off_a),
                rel(cur, 22),
                rel(cur, sx),
                rel(cur, sbx),
                rel(cur, slx),
                rel(cur, sgx),
                rel(cur, 26),
                rel(cur, 11),
            ],
        );
        // Store rec B
        bw.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 7),
                rel(cur, 21),
                rel(cur, h_u0),
                rel(cur, off_b),
                rel(cur, 22),
                rel(cur, lod_val),
                rel(cur, 35),
                rel(cur, 35),
                rel(cur, 35),
                rel(cur, 26),
                rel(cur, 11),
            ],
        );
    }

    bw.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    bw.end_subblock(4, fb);
    bw.end_subblock(2, mb);
    bw.finish()
}

#[test]
fn entry474_dxil_f16_i16_math_and_tex1d_3d_minlod_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("dxil_f16_minlod") else {
        return;
    };

    // Part A: Binary DXIL SM 6.6 f16/i16 math and 16-bit rawBufferLoad/rawBufferStore.
    if env.supports_f16 && env.supports_i16 && env.supports_storage_16bit {
        let (cs_f16_spv, cs_f16_binds) = lower_dxil_checked(
            &build_dxil_f16_i16_module(false),
            DxbcProgramStage::Compute,
            6,
            6,
            "e474_dxil_f16_cs",
        );
        let (ps_f16_spv_raw, ps_f16_binds_raw) = lower_dxil_checked(
            &build_dxil_f16_i16_module(true),
            DxbcProgramStage::Pixel,
            6,
            6,
            "e474_dxil_f16_ps",
        );
        for (tag, words) in [("cs", &cs_f16_spv), ("ps", &ps_f16_spv_raw)] {
            let caps = collect_caps(words);
            assert!(caps.contains(&CAP_FLOAT16), "{tag} missing Float16 cap");
            assert!(caps.contains(&CAP_INT16), "{tag} missing Int16 cap");
            assert!(
                count_op(words, OP_F_CONVERT) >= 1,
                "{tag} missing OpFConvert"
            );
            assert!(
                count_op(words, OP_U_CONVERT) >= 1,
                "{tag} missing OpUConvert"
            );
            assert!(
                count_op(words, OP_S_CONVERT) >= 1,
                "{tag} missing OpSConvert"
            );
        }

        let (vs_spv, vs_binds) =
            compile_hlsl_stage("e474_dxil_f16_vs", FULLSCREEN_VS_HLSL, "main", "vs_5_1", 0);
        let mut ps_f16_spv = ps_f16_spv_raw;
        shift_spirv_bindings(&mut ps_f16_spv, PS_SPIRV_BINDING_OFFSET);
        let mut ps_f16_binds = ps_f16_binds_raw;
        for b in &mut ps_f16_binds {
            b.spirv_binding = b.spirv_binding.saturating_add(PS_SPIRV_BINDING_OFFSET);
        }
        validate_spirv(&ps_f16_spv).expect("shifted dxil f16 ps SPIR-V valid");

        // Input layout: offset 0 = (0.5h, 1.0h), offset 16 = (-5i16, 2i16).
        let mut seed = vec![0u8; 256];
        seed[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        seed[2..4].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        seed[16..18].copy_from_slice(&(-5i16).to_le_bytes());
        seed[18..20].copy_from_slice(&2i16.to_le_bytes());

        let cs_pso = D3d12ExecComputePsoSpec {
            id: 47401,
            cs_spirv: cs_f16_spv,
            bindings: convert_bindings(&cs_f16_binds),
        };
        let ps_pso = base_gfx_pso(
            47402,
            vs_spv,
            ps_f16_spv,
            merge_bindings(&[convert_bindings(&vs_binds), convert_bindings(&ps_f16_binds)]),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        let cs_u0 = find_binding(&cs_f16_binds, DxbcBindingKind::StructuredUav, 0);
        let ps_u0 = find_binding(&ps_f16_binds, DxbcBindingKind::StructuredUav, 0);

        let resources = vec![
            buf_spec(100, 256, true, true),
            buf_spec(101, 256, true, true),
            tex_spec(
                102,
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                2,
                2,
                1,
                1,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                true,
                false,
            ),
        ];
        let cmds = vec![
            D3d12ExecCommand::Dispatch {
                pso_id: cs_pso.id,
                bindings: vec![uav_buf_slot(cs_u0, 100, 256, SHADER_STAGE_COMPUTE_BIT)],
                x: 1,
                y: 1,
                z: 1,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: 102,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![rt_full(102)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 2.0, 2.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 2, 2]]),
            D3d12ExecCommand::SetTopology(D3D12_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::DrawInstanced {
                pso_id: ps_pso.id,
                bindings: vec![uav_buf_slot(ps_u0, 101, 256, SHADER_STAGE_FRAGMENT_BIT)],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
        ];
        let res = env
            .exec
            .execute_batch(
                &resources,
                &[(100, &seed), (101, &seed)],
                &[(100, 256), (101, 256)],
                &[ps_pso],
                &[cs_pso],
                &cmds,
                None,
            )
            .expect("dxil f16/i16 GPU batch");

        for (tag, buf_id) in [("cs", 100u64), ("ps", 101u64)] {
            let rb = readback_bytes(&res, buf_id);
            let got_d1 = f16_to_f32(u16_at(rb, 32));
            let got_t1 = f16_to_f32(u16_at(rb, 34));
            let got_b1 = f16_to_f32(u16_at(rb, 36));
            let got_c3 = f16_to_f32(u16_at(rb, 38));
            assert!(
                (got_c3 - 0.0).abs() <= 1e-2,
                "{tag} f16 c3 (sat(log2(cos|dfx(0.5)))) = {got_c3}, expected 0.0"
            );
            assert!(
                (got_b1 - 1.0).abs() <= 1e-2,
                "{tag} f16 b1 (fmax(c3, 1.0)) = {got_b1}, expected 1.0"
            );
            assert!(
                (got_t1 - 1.5).abs() <= 1e-2,
                "{tag} f16 t1 (fmad(1.0, 1.0, 0.5)) = {got_t1}, expected 1.5"
            );
            assert!(
                (got_d1 - 2.0).abs() <= 1e-2,
                "{tag} f16 d1 (dot2(1.5, 1.0, 1.0, 0.5)) = {got_d1}, expected 2.0"
            );

            let got_ima = u16_at(rb, 48) as i16;
            let got_umx = u16_at(rb, 50);
            let got_imx = u16_at(rb, 52) as i16;
            let got_i0 = u16_at(rb, 54) as i16;
            assert_eq!(got_i0, -5, "{tag} i16 load i0 mismatch");
            assert_eq!(got_imx, 2, "{tag} i16 imax(-5, 2) mismatch");
            assert_eq!(got_umx, 3, "{tag} i16 umax(2, 3) mismatch");
            assert_eq!(got_ima, 4, "{tag} i16 imad(3, 3, -5) mismatch");
        }
    } else {
        eprintln!("[entry474::dxil_f16_i16] SKIP Part A: adapter lacks f16/i16/storage16bit");
    }

    // Part B: Binary DXIL SM 6.6 Texture1D / Texture1DArray / Texture3D Sample / SampleBias /
    // SampleLevel / SampleGrad / CalculateLevelOfDetail + MinLod clamp live on both adapters.
    let (cs_tex_spv, cs_tex_binds) = lower_dxil_checked(
        &build_dxil_tex1d_3d_minlod_module(false),
        DxbcProgramStage::Compute,
        6,
        6,
        "e474_dxil_tex_cs",
    );
    let (ps_tex_spv_raw, ps_tex_binds_raw) = lower_dxil_checked(
        &build_dxil_tex1d_3d_minlod_module(true),
        DxbcProgramStage::Pixel,
        6,
        6,
        "e474_dxil_tex_ps",
    );
    assert!(collect_caps(&cs_tex_spv).contains(&CAP_SAMPLED_1D));
    assert_eq!(count_op(&cs_tex_spv, OP_IMAGE_SAMPLE_IMPLICIT_LOD), 0);
    assert!(count_op(&cs_tex_spv, OP_IMAGE_SAMPLE_EXPLICIT_LOD) >= 12);
    assert!(collect_caps(&ps_tex_spv_raw).contains(&CAP_SAMPLED_1D));
    assert!(collect_caps(&ps_tex_spv_raw).contains(&CAP_IMAGE_QUERY));
    assert!(count_op(&ps_tex_spv_raw, OP_IMAGE_QUERY_LOD) >= 3);

    let (vs_tex_spv, vs_tex_binds) =
        compile_hlsl_stage("e474_dxil_tex_vs", FULLSCREEN_VS_HLSL, "main", "vs_5_1", 0);
    let mut ps_tex_spv = ps_tex_spv_raw;
    shift_spirv_bindings(&mut ps_tex_spv, PS_SPIRV_BINDING_OFFSET);
    let mut ps_tex_binds = ps_tex_binds_raw;
    for b in &mut ps_tex_binds {
        b.spirv_binding = b.spirv_binding.saturating_add(PS_SPIRV_BINDING_OFFSET);
    }
    validate_spirv(&ps_tex_spv).expect("shifted dxil tex ps SPIR-V valid");

    let t1d_id = 200u64;
    let t1da_id = 201u64;
    let t3d_id = 202u64;
    let out_cs_id = 203u64;
    let out_ps_id = 204u64;
    let rt_id = 205u64;

    let mut resources = vec![
        tex_spec(
            t1d_id,
            D3D12_RESOURCE_DIMENSION_TEXTURE1D,
            8,
            1,
            1,
            3,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            false,
        ),
        tex_spec(
            t1da_id,
            D3D12_RESOURCE_DIMENSION_TEXTURE1D,
            8,
            1,
            4,
            3,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            false,
        ),
        tex_spec(
            t3d_id,
            D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            8,
            4,
            4,
            3,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            false,
        ),
        buf_spec(out_cs_id, 256, false, true),
        buf_spec(out_ps_id, 256, false, true),
        tex_spec(
            rt_id,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            2,
            2,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            true,
            false,
        ),
    ];
    let mut uploads = Vec::new();
    let mut cmds = Vec::new();
    let mut next_up = 300u64;

    // Distinct constant value per mip:
    //  Texture1D:      mip 0 -> 10,  mip 1 -> 20,  mip 2 -> 30
    //  Texture1DArray: mip 0 -> 110, mip 1 -> 120, mip 2 -> 130 (slice 1)
    //  Texture3D:      mip 0 -> 210, mip 1 -> 220, mip 2 -> 230
    for mip in 0..3u32 {
        let w = (8 >> mip).max(1);
        let pitch = align_up_u32(w * 16, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        let mut data = vec![0u8; pitch as usize];
        let val = 10.0 * (mip + 1) as f32;
        for x in 0..w {
            let o = (x * 16) as usize;
            data[o..o + 16].copy_from_slice(&pack_f32_slice(&[val, mip as f32, 1.0, 1.0]));
        }
        let up_id = next_up;
        next_up += 1;
        resources.push(buf_spec(up_id, pitch as u64, true, false));
        uploads.push((up_id, data));
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: t1d_id,
            dst_mip: mip,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: up_id,
            src_offset: 0,
            row_pitch: pitch,
            width: w,
            height: 1,
            depth: 1,
        });
    }
    for slice in 0..4u32 {
        for mip in 0..3u32 {
            let w = (8 >> mip).max(1);
            let pitch = align_up_u32(w * 16, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
            let mut data = vec![0u8; pitch as usize];
            let val = 100.0 + (slice as f32) * 10.0 + (mip as f32) * 10.0;
            for x in 0..w {
                let o = (x * 16) as usize;
                data[o..o + 16].copy_from_slice(&pack_f32_slice(&[
                    val,
                    slice as f32,
                    mip as f32,
                    1.0,
                ]));
            }
            let up_id = next_up;
            next_up += 1;
            resources.push(buf_spec(up_id, pitch as u64, true, false));
            uploads.push((up_id, data));
            cmds.push(D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: t1da_id,
                dst_mip: mip,
                dst_array_slice: slice,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: up_id,
                src_offset: 0,
                row_pitch: pitch,
                width: w,
                height: 1,
                depth: 1,
            });
        }
    }
    for mip in 0..3u32 {
        let w = (8 >> mip).max(1);
        let h = (4 >> mip).max(1);
        let d = (4 >> mip).max(1);
        let pitch = align_up_u32(w * 16, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        let slice_bytes = pitch * h;
        let total = slice_bytes * d;
        let mut data = vec![0u8; total as usize];
        let val = 210.0 + (mip as f32) * 10.0;
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let o = (z * slice_bytes + y * pitch + x * 16) as usize;
                    data[o..o + 16]
                        .copy_from_slice(&pack_f32_slice(&[val, mip as f32, z as f32, 1.0]));
                }
            }
        }
        let up_id = next_up;
        next_up += 1;
        resources.push(buf_spec(up_id, total as u64, true, false));
        uploads.push((up_id, data));
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: t3d_id,
            dst_mip: mip,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: up_id,
            src_offset: 0,
            row_pitch: pitch,
            width: w,
            height: h,
            depth: d,
        });
    }

    let make_tex_slots = |binds: &[DxbcSpirvBinding], out_id: u64, st: u32| {
        vec![
            tex_srv_slot(
                find_binding(binds, DxbcBindingKind::TextureSrv, 0),
                t1d_id,
                DXGI_FORMAT_R32G32B32A32_FLOAT,
                D3D12_SRV_DIMENSION_TEXTURE1D,
                3,
                1,
                st,
            ),
            tex_srv_slot(
                find_binding(binds, DxbcBindingKind::TextureSrv, 1),
                t1da_id,
                DXGI_FORMAT_R32G32B32A32_FLOAT,
                D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
                3,
                4,
                st,
            ),
            tex_srv_slot(
                find_binding(binds, DxbcBindingKind::TextureSrv, 2),
                t3d_id,
                DXGI_FORMAT_R32G32B32A32_FLOAT,
                D3D12_SRV_DIMENSION_TEXTURE3D,
                3,
                1,
                st,
            ),
            sampler_slot(find_binding(binds, DxbcBindingKind::Sampler, 0), 3.0, st),
            uav_buf_slot(
                find_binding(binds, DxbcBindingKind::StructuredUav, 0),
                out_id,
                256,
                st,
            ),
        ]
    };

    let cs_tex_pso = D3d12ExecComputePsoSpec {
        id: 47411,
        cs_spirv: cs_tex_spv,
        bindings: convert_bindings(&cs_tex_binds),
    };
    let ps_tex_pso = base_gfx_pso(
        47412,
        vs_tex_spv,
        ps_tex_spv,
        merge_bindings(&[
            convert_bindings(&vs_tex_binds),
            convert_bindings(&ps_tex_binds),
        ]),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: cs_tex_pso.id,
        bindings: make_tex_slots(&cs_tex_binds, out_cs_id, SHADER_STAGE_COMPUTE_BIT),
        x: 1,
        y: 1,
        z: 1,
    });
    cmds.extend([
        D3d12ExecCommand::ClearRtv {
            resource_id: rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![rt_full(rt_id)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 2.0, 2.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 2, 2]]),
        D3d12ExecCommand::SetTopology(D3D12_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: ps_tex_pso.id,
            bindings: make_tex_slots(&ps_tex_binds, out_ps_id, SHADER_STAGE_FRAGMENT_BIT),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    ]);

    let upload_refs: Vec<(u64, &[u8])> =
        uploads.iter().map(|(id, b)| (*id, b.as_slice())).collect();
    let res = env
        .exec
        .execute_batch(
            &resources,
            &upload_refs,
            &[(out_cs_id, 256), (out_ps_id, 256)],
            &[ps_tex_pso],
            &[cs_tex_pso],
            &cmds,
            None,
        )
        .expect("dxil tex1d/1darray/3d + MinLod GPU batch");

    let cs_rb = readback_bytes(&res, out_cs_id);
    // Compute verifies exact MinLod clamping:
    //  Sample(min_lod=1.0) -> mip 1; SampleBias(bias=0.5, min_lod=2.0) -> mip 2;
    //  SampleLevel(1.0) -> mip 1; SampleGrad(0.5) -> mip 2.
    let expected_cs: [(&str, usize, [f32; 4]); 3] = [
        ("Tex1D", 0, [20.0, 30.0, 20.0, 30.0]),
        ("Tex1DArray", 8, [120.0, 130.0, 120.0, 130.0]),
        ("Tex3D", 16, [220.0, 230.0, 220.0, 230.0]),
    ];
    for (name, base_w, exp) in expected_cs {
        let got = [
            f32_at(cs_rb, base_w),
            f32_at(cs_rb, base_w + 1),
            f32_at(cs_rb, base_w + 2),
            f32_at(cs_rb, base_w + 3),
        ];
        assert!(
            got.iter()
                .zip(exp.iter())
                .all(|(a, b)| (a - b).abs() <= 1e-3),
            "cs {name} mismatch: got={got:?} expected={exp:?}"
        );
    }

    let ps_rb = readback_bytes(&res, out_ps_id);
    // Pixel verifies Sample/SampleBias return valid mip colors, SampleLevel(1.0) == mip 1,
    // SampleGrad(0.5) == mip 2, and CalculateLevelOfDetail is finite >= 0.
    let expected_ps: [(&str, usize, f32, f32, f32, f32); 3] = [
        ("Tex1D", 0, 10.0, 30.0, 20.0, 30.0),
        ("Tex1DArray", 8, 110.0, 130.0, 120.0, 130.0),
        ("Tex3D", 16, 210.0, 230.0, 220.0, 230.0),
    ];
    for (name, base_w, lo, hi, exp_sl, exp_sg) in expected_ps {
        let s = f32_at(ps_rb, base_w);
        let sb = f32_at(ps_rb, base_w + 1);
        let sl = f32_at(ps_rb, base_w + 2);
        let sg = f32_at(ps_rb, base_w + 3);
        let lod = f32_at(ps_rb, base_w + 4);
        assert!(
            s >= lo - 0.1 && s <= hi + 0.1,
            "ps {name} Sample out of mip range [{lo}, {hi}]: {s}"
        );
        assert!(
            sb >= lo - 0.1 && sb <= hi + 0.1,
            "ps {name} SampleBias out of mip range [{lo}, {hi}]: {sb}"
        );
        assert!(
            (sl - exp_sl).abs() <= 1e-3,
            "ps {name} SampleLevel(1.0): got={sl} expected={exp_sl}"
        );
        assert!(
            (sg - exp_sg).abs() <= 1e-3,
            "ps {name} SampleGrad(0.5): got={sg} expected={exp_sg}"
        );
        assert!(
            lod.is_finite() && (0.0..=2.01).contains(&lod),
            "ps {name} CalculateLevelOfDetail out of range: {lod}"
        );
    }
}

// ============================================================================
// 2. Non-square matrix casts (float3x4 <-> float4x3, transpose, mul,
//    determinant) and nested struct / array-of-struct constructors across
//    all 5 stages (cs_6_6, ps_6_6, ms_6_5, as_6_5, lib_6_5)
// ============================================================================

fn wrap_stage_mat(target: &str, decls: &str, body: &str) -> (&'static str, String) {
    match target {
        "cs_6_6" => (
            "main",
            format!(
                "{decls}\n[numthreads(1,1,1)]\nvoid main(uint3 gid : SV_DispatchThreadID) {{\n{body}\n}}"
            ),
        ),
        "ps_6_6" => (
            "main",
            format!(
                "{decls}\nfloat4 main(float4 pos : SV_Position) : SV_Target0 {{\n{body}\n    return float4(0.0, 1.0, 0.0, 1.0);\n}}"
            ),
        ),
        "ms_6_5" => (
            "main",
            format!(
                "{decls}\nstruct V {{ float4 pos : SV_Position; float4 col : COLOR0; }};\n[outputtopology(\"triangle\")]\n[numthreads(1,1,1)]\nvoid main(uint3 gid : SV_GroupID, out vertices V v[3], out indices uint3 tri[1]) {{\n    SetMeshOutputCounts(3, 1);\n{body}\n    v[0].pos = float4(-1.0, -1.0, 0.0, 1.0); v[0].col = float4(0.0, 1.0, 0.0, 1.0);\n    v[1].pos = float4( 3.0, -1.0, 0.0, 1.0); v[1].col = float4(0.0, 1.0, 0.0, 1.0);\n    v[2].pos = float4(-1.0,  3.0, 0.0, 1.0); v[2].col = float4(0.0, 1.0, 0.0, 1.0);\n    tri[0] = uint3(0, 1, 2);\n}}"
            ),
        ),
        "as_6_5" => (
            "main",
            format!(
                "{decls}\nstruct P {{ uint dummy; }};\ngroupshared P sP;\n[numthreads(1,1,1)]\nvoid main(uint3 gid : SV_GroupID) {{\n{body}\n    sP.dummy = gid.x;\n    DispatchMesh(1, 1, 1, sP);\n}}"
            ),
        ),
        _ => (
            "RayGen",
            format!("{decls}\n[shader(\"raygeneration\")]\nvoid RayGen() {{\n{body}\n}}"),
        ),
    }
}

#[test]
fn entry474_nonsquare_matrix_and_nested_struct_ctor_all_5_stages_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("nonsquare_mat_5stage") else {
        return;
    };

    // Pack HLSL cbuffer (row-major by default in al-shader: each matrix row occupies a float4 slot).
    // gM44: 4 rows (offset 0..64)
    let m44: [[f32; 4]; 4] = [
        [2.0, 1.0, 0.0, 3.0],
        [0.0, 3.0, 1.0, 0.0],
        [1.0, 0.0, 2.0, 1.0],
        [0.0, 0.0, 1.0, 4.0],
    ];
    // gM34: 3 rows of float4 (offset 64..112)
    let m34: [[f32; 4]; 3] = [
        [1.0, 2.0, 0.0, 1.0],
        [0.0, 1.0, 3.0, 2.0],
        [2.0, 0.0, 1.0, 0.0],
    ];
    // gM43: 4 rows of float3 (each row 16-byte aligned in cbuffer: offset 112..176)
    let m43: [[f32; 3]; 4] = [
        [1.0, 0.0, 2.0],
        [3.0, 1.0, 0.0],
        [0.0, 2.0, 1.0],
        [1.0, 1.0, 1.0],
    ];
    // gM22: 2 rows of float2 (HLSL cbuffer packs each row at 16-byte boundary: offset 176..208)
    let m22: [[f32; 2]; 2] = [[3.0, 1.0], [2.0, 4.0]];
    // gM33: 3 rows of float3 (offset 208..256)
    let m33: [[f32; 3]; 3] = [[2.0, 0.0, 1.0], [1.0, 3.0, 0.0], [0.0, 1.0, 2.0]];

    // Pack HLSL cbuffer in default column-major order (each column occupies a 16-byte float4 slot):
    // gM44: 4 cols of float4 (offset 0..64)
    // gM34: 4 cols of float3 (offset 64..128)
    // gM43: 3 cols of float4 (offset 128..176)
    // gM22: 2 cols of float2 (offset 176..208)
    // gM33: 3 cols of float3 (offset 208..256)
    let mut cb_bytes = vec![0u8; 256];
    let write_f32 = |buf: &mut [u8], off: usize, v: f32| {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };
    for (r, row) in m44.iter().enumerate() {
        for (c, &v) in row.iter().enumerate() {
            write_f32(&mut cb_bytes, c * 16 + r * 4, v);
        }
    }
    for (r, row) in m34.iter().enumerate() {
        for (c, &v) in row.iter().enumerate() {
            write_f32(&mut cb_bytes, 64 + c * 16 + r * 4, v);
        }
    }
    for (r, row) in m43.iter().enumerate() {
        for (c, &v) in row.iter().enumerate() {
            write_f32(&mut cb_bytes, 128 + c * 16 + r * 4, v);
        }
    }
    for (r, row) in m22.iter().enumerate() {
        for (c, &v) in row.iter().enumerate() {
            write_f32(&mut cb_bytes, 176 + c * 16 + r * 4, v);
        }
    }
    for (r, row) in m33.iter().enumerate() {
        for (c, &v) in row.iter().enumerate() {
            write_f32(&mut cb_bytes, 208 + c * 16 + r * 4, v);
        }
    }

    // Compute exact expected values on CPU:
    // float3x4 c34 = (float3x4)gM44;   -> top 3 rows of m44
    // float4x3 c43 = (float4x3)gM44;   -> left 3 cols of m44
    // float4x3 t43 = transpose(gM34);  -> t43[c][r] = m34[r][c]
    // float3x4 t34 = transpose(gM43);  -> t34[c][r] = m43[r][c]
    // float3x4 add_m = gM34 + (float3x4)1.0 + (float3x4)0.0;
    // float3x3 p33 = mul(add_m, t43);
    // float4x4 p44 = mul(c43, t34);
    let mut t43 = [[0.0f32; 3]; 4];
    for r in 0..3 {
        for c in 0..4 {
            t43[c][r] = m34[r][c];
        }
    }
    let mut t34 = [[0.0f32; 4]; 3];
    for r in 0..4 {
        for c in 0..3 {
            t34[c][r] = m43[r][c];
        }
    }
    let mut p33 = [[0.0f32; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            let mut s = 0.0;
            for k in 0..4 {
                s += (m34[r][k] + 1.0) * t43[k][c];
            }
            p33[r][c] = s;
        }
    }
    let mut p44 = [[0.0f32; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            let mut s = 0.0;
            for k in 0..3 {
                s += m44[r][k] * t34[k][c];
            }
            p44[r][c] = s;
        }
    }
    let det2 = m22[0][0] * m22[1][1] - m22[0][1] * m22[1][0];
    let det3 = m33[0][0] * (m33[1][1] * m33[2][2] - m33[1][2] * m33[2][1])
        - m33[0][1] * (m33[1][0] * m33[2][2] - m33[1][2] * m33[2][0])
        + m33[0][2] * (m33[1][0] * m33[2][1] - m33[1][1] * m33[2][0]);
    let det4 = {
        // Cofactor expansion along row 0 of m44.
        let det3_of = |a: [[f32; 3]; 3]| {
            a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
                - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
        };
        let mut s = 0.0;
        for skip in 0..4 {
            let mut sub = [[0.0f32; 3]; 3];
            for r in 1..4 {
                let mut cc = 0;
                for (c, &val) in m44[r].iter().enumerate() {
                    if c != skip {
                        sub[r - 1][cc] = val;
                        cc += 1;
                    }
                }
            }
            let sign = if skip % 2 == 0 { 1.0 } else { -1.0 };
            s += sign * m44[0][skip] * det3_of(sub);
        }
        s
    };
    let expected_v0 = [p33[0][0], p33[1][2], p33[2][1], p44[0][0] + p44[3][3]];
    let expected_v1 = [det2, det3, det4, m44[2][3] + t43[3][1]];
    // Nested struct & array-of-struct constructor sums:
    //  o_elided = { { 1, 2 }, { 3, 4 } }      -> arr[0]=(1,2), arr[1]=(3,4)
    //  o_braced = { { { 5, 6 }, { 7, 8 } } }  -> arr[0]=(5,6), arr[1]=(7,8)
    //  o_cast   = (Outer){ { 9, 10 }, { 11, 12 } } -> arr[0]=(9,10), arr[1]=(11,12)
    //  o_zero   = (Outer)0                    -> all 0
    //  a_expr   = { s0, s1 }                  -> (1,2), (3,4)
    //  a_flat   = { 1, 2, 3, 4 }              -> (1,2), (3,4)
    //  a_part   = { 1, 2 }                    -> (1,2), (0,0)
    //  pr_part  = { 1, 2 }                    -> first=(1,2), second=(0,0)
    let expected_v2 = [
        4.0 + 5.0 + 11.0 + 0.0, // o_elided.arr[1].b + o_braced.arr[0].a + o_cast.arr[1].a + o_zero.arr[0].a = 20
        1.0 + 4.0 + 1.0 + 2.0,  // a_expr[0].a + a_flat[1].b + a_part[0].a + pr_part.first.b = 8
        10.0 + 8.0,             // o_cast.arr[0].b + o_braced.arr[1].b = 18
        2.0 + 3.0 + 9.0 + 12.0, // o_elided.arr[0].b + o_elided.arr[1].a + o_cast.arr[0].a + o_cast.arr[1].b = 26
    ];

    let decls = r#"
struct Inner {
    float a;
    float b;
};
struct Outer {
    Inner arr[2];
};
struct Pair {
    Inner first;
    Inner second;
};
cbuffer Params : register(b0) {
    float4x4 gM44;
    float3x4 gM34;
    float4x3 gM43;
    float2x2 gM22;
    float3x3 gM33;
};
RWStructuredBuffer<float4> gOut : register(u0);
"#;
    let body = r#"
    float3x4 c34 = (float3x4)gM44;
    float4x3 c43 = (float4x3)gM44;
    float4x3 t43 = transpose(gM34);
    float3x4 t34 = transpose(gM43);
    float3x4 bcast = (float3x4)1.0;
    float3x4 zmat = (float3x4)0.0;
    float3x3 p33 = mul(gM34 + bcast + zmat, t43);
    float4x4 p44 = mul(c43, t34);

    float d2 = determinant(gM22);
    float d3 = determinant(gM33);
    float d4 = determinant(gM44);

    Inner s0 = { 1.0, 2.0 };
    Inner s1 = { 3.0, 4.0 };
    Outer o_elided = { { 1.0, 2.0 }, { 3.0, 4.0 } };
    Outer o_braced = { { { 5.0, 6.0 }, { 7.0, 8.0 } } };
    Outer o_cast = (Outer){ { 9.0, 10.0 }, { 11.0, 12.0 } };
    Outer o_zero = (Outer)0;
    Inner a_expr[2] = { s0, s1 };
    Inner a_flat[2] = { 1.0, 2.0, 3.0, 4.0 };
    Inner a_part[2] = { 1.0, 2.0 };
    Pair pr_part = { 1.0, 2.0 };

    gOut[0] = float4(p33[0][0], p33[1][2], p33[2][1], p44[0][0] + p44[3][3]);
    gOut[1] = float4(d2, d3, d4, c34[2][3] + t43[3][1]);
    gOut[2] = float4(
        o_elided.arr[1].b + o_braced.arr[0].a + o_cast.arr[1].a + o_zero.arr[0].a,
        a_expr[0].a + a_flat[1].b + a_part[0].a + pr_part.first.b,
        o_cast.arr[0].b + o_braced.arr[1].b,
        o_elided.arr[0].b + o_elided.arr[1].a + o_cast.arr[0].a + o_cast.arr[1].b
    );
"#;

    let cb_id = 400u64;
    let mut resources = vec![buf_spec(cb_id, 256, true, false)];
    let mut uploads = vec![(cb_id, cb_bytes)];
    let mut readbacks = Vec::new();
    let mut gfx_psos = Vec::new();
    let mut cmp_psos = Vec::new();
    let mut cmds = Vec::new();
    let mut tested_stages: Vec<(&str, u64)> = Vec::new();

    for (idx, target) in ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"]
        .iter()
        .enumerate()
    {
        if *target == "ms_6_5" && !env.supports_mesh {
            continue;
        }
        if *target == "as_6_5" && !(env.supports_mesh && env.supports_task) {
            continue;
        }
        if *target == "lib_6_5" && !env.supports_rt_pipeline {
            continue;
        }
        let out_id = 500 + idx as u64 * 10;
        let rt_id = out_id + 1;
        let pso_id = 47420 + idx as u64;
        resources.push(buf_spec(out_id, 256, false, true));
        resources.push(tex_spec(
            rt_id,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            2,
            2,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            true,
            false,
        ));
        readbacks.push((out_id, 256usize));
        tested_stages.push((*target, out_id));

        let (entry, src) = wrap_stage_mat(target, decls, body);
        let label = format!("e474_mat_{target}");
        let (spv, binds) = compile_hlsl_stage(&label, &src, entry, target, 0);

        match *target {
            "cs_6_6" => {
                cmp_psos.push(D3d12ExecComputePsoSpec {
                    id: pso_id,
                    cs_spirv: spv,
                    bindings: convert_bindings(&binds),
                });
                cmds.push(D3d12ExecCommand::Dispatch {
                    pso_id,
                    bindings: vec![
                        cb_slot(
                            find_binding(&binds, DxbcBindingKind::ConstantBuffer, 0),
                            cb_id,
                            256,
                            SHADER_STAGE_COMPUTE_BIT,
                        ),
                        uav_buf_slot(
                            find_binding(&binds, DxbcBindingKind::StructuredUav, 0),
                            out_id,
                            256,
                            SHADER_STAGE_COMPUTE_BIT,
                        ),
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                });
            }
            "ps_6_6" => {
                let (vs_spv, vs_binds) = compile_hlsl_stage(
                    &format!("{label}_vs"),
                    FULLSCREEN_VS_HLSL,
                    "main",
                    "vs_5_1",
                    0,
                );
                let (ps_spv, ps_binds) = compile_hlsl_stage(
                    &format!("{label}_ps"),
                    &src,
                    entry,
                    target,
                    PS_SPIRV_BINDING_OFFSET,
                );
                gfx_psos.push(base_gfx_pso(
                    pso_id,
                    vs_spv,
                    ps_spv,
                    merge_bindings(&[convert_bindings(&vs_binds), convert_bindings(&ps_binds)]),
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                ));
                cmds.extend([
                    D3d12ExecCommand::ClearRtv {
                        resource_id: rt_id,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        color: [0.0, 0.0, 0.0, 1.0],
                        rects: Vec::new(),
                    },
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![rt_full(rt_id)],
                        dsv: None,
                    },
                    D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 2.0, 2.0, 0.0, 1.0]]),
                    D3d12ExecCommand::SetScissors(vec![[0, 0, 2, 2]]),
                    D3d12ExecCommand::SetTopology(D3D12_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
                    D3d12ExecCommand::DrawInstanced {
                        pso_id,
                        bindings: vec![
                            cb_slot(
                                find_binding(&ps_binds, DxbcBindingKind::ConstantBuffer, 0),
                                cb_id,
                                256,
                                SHADER_STAGE_FRAGMENT_BIT,
                            ),
                            uav_buf_slot(
                                find_binding(&ps_binds, DxbcBindingKind::StructuredUav, 0),
                                out_id,
                                256,
                                SHADER_STAGE_FRAGMENT_BIT,
                            ),
                        ],
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                ]);
            }
            "ms_6_5" => {
                let (ps_spv, ps_binds) = compile_hlsl_stage(
                    &format!("{label}_ps"),
                    PASS_THROUGH_PS_HLSL,
                    "main",
                    "ps_6_6",
                    PS_SPIRV_BINDING_OFFSET,
                );
                gfx_psos.push(mesh_pso(
                    pso_id,
                    None,
                    spv,
                    ps_spv,
                    merge_bindings(&[convert_bindings(&binds), convert_bindings(&ps_binds)]),
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                ));
                cmds.extend([
                    D3d12ExecCommand::ClearRtv {
                        resource_id: rt_id,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        color: [0.0, 0.0, 0.0, 1.0],
                        rects: Vec::new(),
                    },
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![rt_full(rt_id)],
                        dsv: None,
                    },
                    D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 2.0, 2.0, 0.0, 1.0]]),
                    D3d12ExecCommand::SetScissors(vec![[0, 0, 2, 2]]),
                    D3d12ExecCommand::DispatchMesh {
                        pso_id,
                        bindings: vec![
                            cb_slot(
                                find_binding(&binds, DxbcBindingKind::ConstantBuffer, 0),
                                cb_id,
                                256,
                                SHADER_STAGE_MESH_EXT,
                            ),
                            uav_buf_slot(
                                find_binding(&binds, DxbcBindingKind::StructuredUav, 0),
                                out_id,
                                256,
                                SHADER_STAGE_MESH_EXT,
                            ),
                        ],
                        x: 1,
                        y: 1,
                        z: 1,
                    },
                ]);
            }
            "as_6_5" => {
                let (as_spv, as_binds) = compile_hlsl_stage(
                    &format!("{label}_as"),
                    &src,
                    entry,
                    target,
                    AS_SPIRV_BINDING_OFFSET,
                );
                let (ms_spv, ms_binds) = compile_hlsl_stage(
                    &format!("{label}_ms"),
                    PASS_THROUGH_MS_PAYLOAD_HLSL,
                    "main",
                    "ms_6_5",
                    0,
                );
                let (ps_spv, ps_binds) = compile_hlsl_stage(
                    &format!("{label}_ps"),
                    PASS_THROUGH_PS_HLSL,
                    "main",
                    "ps_6_6",
                    PS_SPIRV_BINDING_OFFSET,
                );
                gfx_psos.push(mesh_pso(
                    pso_id,
                    Some(as_spv),
                    ms_spv,
                    ps_spv,
                    merge_bindings(&[
                        convert_bindings(&as_binds),
                        convert_bindings(&ms_binds),
                        convert_bindings(&ps_binds),
                    ]),
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                ));
                cmds.extend([
                    D3d12ExecCommand::ClearRtv {
                        resource_id: rt_id,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        color: [0.0, 0.0, 0.0, 1.0],
                        rects: Vec::new(),
                    },
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![rt_full(rt_id)],
                        dsv: None,
                    },
                    D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 2.0, 2.0, 0.0, 1.0]]),
                    D3d12ExecCommand::SetScissors(vec![[0, 0, 2, 2]]),
                    D3d12ExecCommand::DispatchMesh {
                        pso_id,
                        bindings: vec![
                            cb_slot(
                                find_binding(&as_binds, DxbcBindingKind::ConstantBuffer, 0),
                                cb_id,
                                256,
                                SHADER_STAGE_TASK_EXT,
                            ),
                            uav_buf_slot(
                                find_binding(&as_binds, DxbcBindingKind::StructuredUav, 0),
                                out_id,
                                256,
                                SHADER_STAGE_TASK_EXT,
                            ),
                        ],
                        x: 1,
                        y: 1,
                        z: 1,
                    },
                ]);
            }
            "lib_6_5" => {
                let (miss_spv, _) = compile_hlsl_stage(
                    &format!("{label}_miss"),
                    MINIMAL_RT_MISS_HLSL,
                    "Miss",
                    "lib_6_5",
                    0,
                );
                let (chit_spv, _) = compile_hlsl_stage(
                    &format!("{label}_chit"),
                    MINIMAL_RT_CHIT_HLSL,
                    "ClosestHit",
                    "lib_6_5",
                    0,
                );
                let rt_shaders = vec![
                    D3d12ExecRtShaderSpec {
                        export_name: entry.to_owned(),
                        stage: D3d12ExecRtShaderStage::RayGeneration,
                        spirv: spv,
                        bindings: convert_bindings(&binds),
                    },
                    D3d12ExecRtShaderSpec {
                        export_name: "Miss".to_owned(),
                        stage: D3d12ExecRtShaderStage::Miss,
                        spirv: miss_spv,
                        bindings: Vec::new(),
                    },
                    D3d12ExecRtShaderSpec {
                        export_name: "ClosestHit".to_owned(),
                        stage: D3d12ExecRtShaderStage::ClosestHit,
                        spirv: chit_spv,
                        bindings: Vec::new(),
                    },
                ];
                let sbt = build_single_tri_rt(
                    &mut env.exec,
                    &env.info,
                    pso_id,
                    rt_shaders,
                    900,
                    &mut resources,
                    &mut uploads,
                    &mut cmds,
                );
                cmds.push(D3d12ExecCommand::TraceRays {
                    pso_id,
                    bindings: vec![
                        cb_slot(
                            find_binding(&binds, DxbcBindingKind::ConstantBuffer, 0),
                            cb_id,
                            256,
                            SHADER_STAGE_ALL_RT_KHR,
                        ),
                        uav_buf_slot(
                            find_binding(&binds, DxbcBindingKind::StructuredUav, 0),
                            out_id,
                            256,
                            SHADER_STAGE_ALL_RT_KHR,
                        ),
                    ],
                    raygen: sbt.raygen,
                    miss: sbt.miss,
                    hit_group: sbt.hit_group,
                    callable: sbt.callable,
                    width: 1,
                    height: 1,
                    depth: 1,
                });
            }
            _ => unreachable!(),
        }
    }

    assert!(!tested_stages.is_empty(), "expected at least one stage");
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
        .expect("5-stage non-square matrix + nested struct GPU batch");

    for (target, out_id) in tested_stages {
        let rb = readback_bytes(&res, out_id);
        let v0 = [f32_at(rb, 0), f32_at(rb, 1), f32_at(rb, 2), f32_at(rb, 3)];
        let v1 = [f32_at(rb, 4), f32_at(rb, 5), f32_at(rb, 6), f32_at(rb, 7)];
        let v2 = [f32_at(rb, 8), f32_at(rb, 9), f32_at(rb, 10), f32_at(rb, 11)];
        assert!(
            v0.iter()
                .zip(expected_v0.iter())
                .all(|(a, b)| (a - b).abs() <= 1e-3),
            "[{target}] v0 mismatch: got={v0:?} expected={expected_v0:?}"
        );
        assert!(
            v1.iter()
                .zip(expected_v1.iter())
                .all(|(a, b)| (a - b).abs() <= 1e-3),
            "[{target}] v1 mismatch: got={v1:?} expected={expected_v1:?}"
        );
        assert!(
            v2.iter()
                .zip(expected_v2.iter())
                .all(|(a, b)| (a - b).abs() <= 1e-3),
            "[{target}] v2 mismatch: got={v2:?} expected={expected_v2:?}"
        );
    }
}

// ============================================================================
// 3. Cross-queue timeline-chained Copy -> Compute -> Direct Graphics -> Copy
//    handoff across 2D, 3D, and Texture2DArray textures + buffers
// ============================================================================

#[test]
fn entry474_cross_queue_timeline_handoff_2d_3d_array_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("cross_queue_handoff") else {
        return;
    };

    const FENCE_ID: u64 = 47430;
    env.exec.create_fence(FENCE_ID, 0).expect("create fence");

    let w2 = 8u32;
    let h2 = 8u32;
    let pitch2 = align_up_u32(w2 * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let sz2 = (pitch2 * h2) as u64;

    let wa = 4u32;
    let ha = 4u32;
    let layers = 4u32;
    let pitcha = align_up_u32(wa * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let slice_sza = pitcha * ha;

    let w3 = 4u32;
    let h3 = 4u32;
    let d3 = 4u32;
    let pitch3 = align_up_u32(w3 * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let slice_sz3 = pitch3 * h3;

    // Buffer IDs & Texture IDs
    const ID_SEED_BUF: u64 = 1000;
    const ID_WORK_BUF: u64 = 1001;
    const ID_MOD_BUF: u64 = 1002;
    const ID_RB_BUF: u64 = 1003;

    const ID_UP_2D: u64 = 1010;
    const ID_SRC_2D: u64 = 1011;
    const ID_CMP_2D: u64 = 1012;
    const ID_GFX_2D: u64 = 1013;
    const ID_RB_2D: u64 = 1014;

    const ID_UP_ARR: u64 = 1020; // 1020..1024
    const ID_SRC_ARR: u64 = 1030;
    const ID_CMP_ARR: u64 = 1031;
    const ID_GFX_ARR: u64 = 1032;
    const ID_RB_ARR_BASE: u64 = 1040; // 1040..1044
    const ID_RB_GFX_ARR: u64 = 1045;

    const ID_UP_3D: u64 = 1050;
    const ID_SRC_3D: u64 = 1051;
    const ID_CMP_3D: u64 = 1052;
    const ID_GFX_3D: u64 = 1053;
    const ID_RB_3D_BASE: u64 = 1060; // 1060..1064
    const ID_RB_GFX_3D: u64 = 1065;

    let mut resources = vec![
        buf_spec(ID_SEED_BUF, 256, true, false),
        buf_spec(ID_WORK_BUF, 256, false, false),
        buf_spec(ID_MOD_BUF, 256, false, false),
        buf_spec(ID_RB_BUF, 256, false, true),
        buf_spec(ID_UP_2D, sz2, true, false),
        tex_spec(
            ID_SRC_2D,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            w2,
            h2,
            1,
            1,
            DXGI_FORMAT_R32_UINT,
            false,
            false,
        ),
        tex_spec(
            ID_CMP_2D,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            w2,
            h2,
            1,
            1,
            DXGI_FORMAT_R32_UINT,
            false,
            true,
        ),
        tex_spec(
            ID_GFX_2D,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            w2,
            h2,
            1,
            1,
            DXGI_FORMAT_R32_UINT,
            true,
            false,
        ),
        buf_spec(ID_RB_2D, sz2, false, true),
        tex_spec(
            ID_SRC_ARR,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            wa,
            ha,
            layers as u16,
            1,
            DXGI_FORMAT_R32_UINT,
            false,
            false,
        ),
        tex_spec(
            ID_CMP_ARR,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            wa,
            ha,
            layers as u16,
            1,
            DXGI_FORMAT_R32_UINT,
            false,
            true,
        ),
        tex_spec(
            ID_GFX_ARR,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            wa,
            ha,
            layers as u16,
            1,
            DXGI_FORMAT_R32_UINT,
            true,
            false,
        ),
        buf_spec(ID_RB_GFX_ARR, u64::from(slice_sza), false, true),
        buf_spec(ID_UP_3D, u64::from(slice_sz3 * d3), true, false),
        tex_spec(
            ID_SRC_3D,
            D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            w3,
            h3,
            d3 as u16,
            1,
            DXGI_FORMAT_R32_UINT,
            false,
            false,
        ),
        tex_spec(
            ID_CMP_3D,
            D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            w3,
            h3,
            d3 as u16,
            1,
            DXGI_FORMAT_R32_UINT,
            false,
            true,
        ),
        tex_spec(
            ID_GFX_3D,
            D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            w3,
            h3,
            d3 as u16,
            1,
            DXGI_FORMAT_R32_UINT,
            true,
            false,
        ),
        buf_spec(ID_RB_GFX_3D, u64::from(slice_sz3), false, true),
    ];
    for s in 0..layers {
        resources.push(buf_spec(
            ID_UP_ARR + u64::from(s),
            u64::from(slice_sza),
            true,
            false,
        ));
        resources.push(buf_spec(
            ID_RB_ARR_BASE + u64::from(s),
            u64::from(slice_sza),
            false,
            true,
        ));
    }
    for z in 0..d3 {
        resources.push(buf_spec(
            ID_RB_3D_BASE + u64::from(z),
            u64::from(slice_sz3),
            false,
            true,
        ));
    }

    // Seed buffer (16 uints)
    let seed_words: Vec<u32> = (0..16u32).map(|i| 100 + i * 5).collect();
    let mut seed_buf_bytes = vec![0u8; 256];
    seed_buf_bytes[..64].copy_from_slice(&pack_u32_slice(&seed_words));

    let mut up_2d = vec![0u8; sz2 as usize];
    for y in 0..h2 {
        for x in 0..w2 {
            let v = 1000 + y * 16 + x;
            let o = (y * pitch2 + x * 4) as usize;
            up_2d[o..o + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    let mut up_arr_slices: Vec<Vec<u8>> = Vec::new();
    for s in 0..layers {
        let mut slice_buf = vec![0u8; slice_sza as usize];
        for y in 0..ha {
            for x in 0..wa {
                let v = 2000 + s * 100 + y * 8 + x;
                let o = (y * pitcha + x * 4) as usize;
                slice_buf[o..o + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        up_arr_slices.push(slice_buf);
    }
    let mut up_3d = vec![0u8; (slice_sz3 * d3) as usize];
    for z in 0..d3 {
        for y in 0..h3 {
            for x in 0..w3 {
                let v = 3000 + z * 100 + y * 8 + x;
                let o = (z * slice_sz3 + y * pitch3 + x * 4) as usize;
                up_3d[o..o + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
    }

    let cs_hlsl = r#"
StructuredBuffer<uint> gInBuf : register(t0);
Texture2D<uint> gIn2D : register(t1);
Texture2DArray<uint> gInArr : register(t2);
Texture3D<uint> gIn3D : register(t3);
RWStructuredBuffer<uint> gOutBuf : register(u0);
RWTexture2D<uint> gOut2D : register(u1);
RWTexture2DArray<uint> gOutArr : register(u2);
RWTexture3D<uint> gOut3D : register(u3);
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.y == 0u && tid.x < 16u) {
        gOutBuf[tid.x] = gInBuf[tid.x] * 3u + 7u;
    }
    if (tid.x < 8u && tid.y < 8u) {
        gOut2D[tid.xy] = gIn2D.Load(int3(int(tid.x), int(tid.y), 0)) + 50u;
    }
    if (tid.x < 4u && tid.y < 4u) {
        for (uint s = 0u; s < 4u; s++) {
            gOutArr[uint3(tid.x, tid.y, s)] = gInArr.Load(int4(int(tid.x), int(tid.y), int(s), 0)) + 20u + s;
        }
        for (uint z = 0u; z < 4u; z++) {
            gOut3D[uint3(tid.x, tid.y, z)] = gIn3D.Load(int4(int(tid.x), int(tid.y), int(z), 0)) + 30u + z;
        }
    }
}
"#;
    let (cs_spv, cs_binds) = compile_hlsl_stage("e474_xq_cs", cs_hlsl, "main", "cs_6_6", 0);
    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 47431,
        cs_spirv: cs_spv,
        bindings: convert_bindings(&cs_binds),
    };

    let ps_hlsl = r#"
StructuredBuffer<uint> gModBuf : register(t0);
Texture2D<uint> gCmp2D : register(t1);
Texture2DArray<uint> gCmpArr : register(t2);
Texture3D<uint> gCmp3D : register(t3);
uint main(float4 pos : SV_Position) : SV_Target0 {
    uint x = (uint)pos.x;
    uint y = (uint)pos.y;
    uint b = gModBuf[x & 15u];
    uint v2 = gCmp2D.Load(int3(int(x & 7u), int(y & 7u), 0));
    uint va = gCmpArr.Load(int4(int(x & 3u), int(y & 3u), 2, 0));
    uint v3 = gCmp3D.Load(int4(int(x & 3u), int(y & 3u), 1, 0));
    return b + v2 + va + v3;
}
"#;
    let (vs_spv, vs_binds) =
        compile_hlsl_stage("e474_xq_vs", FULLSCREEN_VS_HLSL, "main", "vs_5_1", 0);
    let (ps_spv, ps_binds) = compile_hlsl_stage(
        "e474_xq_ps",
        ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let gfx_pso = base_gfx_pso(
        47432,
        vs_spv,
        ps_spv,
        merge_bindings(&[convert_bindings(&vs_binds), convert_bindings(&ps_binds)]),
        DXGI_FORMAT_R32_UINT,
    );

    // Stage 1: Copy queue uploads seed buffer + 2D + Array + 3D textures.
    let mut copy_in_cmds = vec![
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_WORK_BUF,
            dst_offset: 0,
            src_id: ID_SEED_BUF,
            src_offset: 0,
            num_bytes: 64,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_SRC_2D,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_UP_2D,
            src_offset: 0,
            row_pitch: pitch2,
            width: w2,
            height: h2,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_SRC_3D,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_UP_3D,
            src_offset: 0,
            row_pitch: pitch3,
            width: w3,
            height: h3,
            depth: d3,
        },
    ];
    for s in 0..layers {
        copy_in_cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_SRC_ARR,
            dst_mip: 0,
            dst_array_slice: s,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_UP_ARR + u64::from(s),
            src_offset: 0,
            row_pitch: pitcha,
            width: wa,
            height: ha,
            depth: 1,
        });
    }

    // Stage 2: Compute queue transforms buffer + 2D + Array + 3D.
    let cmp_cmds = vec![D3d12ExecCommand::Dispatch {
        pso_id: cmp_pso.id,
        bindings: vec![
            srv_buf_slot(
                find_binding(&cs_binds, DxbcBindingKind::StructuredSrv, 0),
                ID_WORK_BUF,
                256,
                SHADER_STAGE_COMPUTE_BIT,
            ),
            tex_srv_slot(
                find_binding(&cs_binds, DxbcBindingKind::TextureSrv, 1),
                ID_SRC_2D,
                DXGI_FORMAT_R32_UINT,
                D3D12_SRV_DIMENSION_TEXTURE2D,
                1,
                1,
                SHADER_STAGE_COMPUTE_BIT,
            ),
            tex_srv_slot(
                find_binding(&cs_binds, DxbcBindingKind::TextureSrv, 2),
                ID_SRC_ARR,
                DXGI_FORMAT_R32_UINT,
                D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                1,
                layers,
                SHADER_STAGE_COMPUTE_BIT,
            ),
            tex_srv_slot(
                find_binding(&cs_binds, DxbcBindingKind::TextureSrv, 3),
                ID_SRC_3D,
                DXGI_FORMAT_R32_UINT,
                D3D12_SRV_DIMENSION_TEXTURE3D,
                1,
                1,
                SHADER_STAGE_COMPUTE_BIT,
            ),
            uav_buf_slot(
                find_binding(&cs_binds, DxbcBindingKind::StructuredUav, 0),
                ID_MOD_BUF,
                256,
                SHADER_STAGE_COMPUTE_BIT,
            ),
            tex_uav_slot(
                find_binding(&cs_binds, DxbcBindingKind::StorageImage, 1),
                ID_CMP_2D,
                DXGI_FORMAT_R32_UINT,
                D3D12_UAV_DIMENSION_TEXTURE2D,
                0,
                0,
                1,
                SHADER_STAGE_COMPUTE_BIT,
            ),
            tex_uav_slot(
                find_binding(&cs_binds, DxbcBindingKind::StorageImage, 2),
                ID_CMP_ARR,
                DXGI_FORMAT_R32_UINT,
                D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                0,
                0,
                layers,
                SHADER_STAGE_COMPUTE_BIT,
            ),
            tex_uav_slot(
                find_binding(&cs_binds, DxbcBindingKind::StorageImage, 3),
                ID_CMP_3D,
                DXGI_FORMAT_R32_UINT,
                D3D12_UAV_DIMENSION_TEXTURE3D,
                0,
                0,
                d3,
                SHADER_STAGE_COMPUTE_BIT,
            ),
        ],
        x: 2,
        y: 1,
        z: 1,
    }];

    // Stage 3: Direct Graphics queue samples all 4 Compute outputs into 2D, Array slice 2, and 3D slice 1 RTVs.
    let ps_slots = vec![
        srv_buf_slot(
            find_binding(&ps_binds, DxbcBindingKind::StructuredSrv, 0),
            ID_MOD_BUF,
            256,
            SHADER_STAGE_FRAGMENT_BIT,
        ),
        tex_srv_slot(
            find_binding(&ps_binds, DxbcBindingKind::TextureSrv, 1),
            ID_CMP_2D,
            DXGI_FORMAT_R32_UINT,
            D3D12_SRV_DIMENSION_TEXTURE2D,
            1,
            1,
            SHADER_STAGE_FRAGMENT_BIT,
        ),
        tex_srv_slot(
            find_binding(&ps_binds, DxbcBindingKind::TextureSrv, 2),
            ID_CMP_ARR,
            DXGI_FORMAT_R32_UINT,
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            1,
            layers,
            SHADER_STAGE_FRAGMENT_BIT,
        ),
        tex_srv_slot(
            find_binding(&ps_binds, DxbcBindingKind::TextureSrv, 3),
            ID_CMP_3D,
            DXGI_FORMAT_R32_UINT,
            D3D12_SRV_DIMENSION_TEXTURE3D,
            1,
            1,
            SHADER_STAGE_FRAGMENT_BIT,
        ),
    ];
    let gfx_cmds = vec![
        D3d12ExecCommand::SetTopology(D3D12_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        // 2D RTV
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![rt_full(ID_GFX_2D)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w2 as f32, h2 as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w2 as i32, h2 as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: gfx_pso.id,
            bindings: ps_slots.clone(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Array slice 2 RTV
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: ID_GFX_ARR,
                mip_slice: 0,
                first_array_slice: 2,
                array_size: 1,
            }],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, wa as f32, ha as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, wa as i32, ha as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: gfx_pso.id,
            bindings: ps_slots.clone(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // 3D slice 1 RTV
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: ID_GFX_3D,
                mip_slice: 0,
                first_array_slice: 1,
                array_size: 1,
            }],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w3 as f32, h3 as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w3 as i32, h3 as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: gfx_pso.id,
            bindings: ps_slots,
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    ];

    // Stage 4: Copy queue readback of buffer + 2D + all 4 Array slices + Array gfx slice + all 4 3D slices + 3D gfx slice.
    let mut copy_out_cmds = vec![
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_RB_BUF,
            dst_offset: 0,
            src_id: ID_MOD_BUF,
            src_offset: 0,
            num_bytes: 64,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_2D,
            dst_offset: 0,
            row_pitch: pitch2,
            width: w2,
            height: h2,
            src_tex_id: ID_GFX_2D,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_GFX_ARR,
            dst_offset: 0,
            row_pitch: pitcha,
            width: wa,
            height: ha,
            src_tex_id: ID_GFX_ARR,
            src_mip: 0,
            src_array_slice: 2,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_GFX_3D,
            dst_offset: 0,
            row_pitch: pitch3,
            width: w3,
            height: h3,
            src_tex_id: ID_GFX_3D,
            src_mip: 0,
            src_array_slice: 1,
        },
    ];
    let mut readbacks = vec![
        (ID_RB_BUF, 256usize),
        (ID_RB_2D, sz2 as usize),
        (ID_RB_GFX_ARR, slice_sza as usize),
        (ID_RB_GFX_3D, slice_sz3 as usize),
    ];
    for s in 0..layers {
        copy_out_cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_ARR_BASE + u64::from(s),
            dst_offset: 0,
            row_pitch: pitcha,
            width: wa,
            height: ha,
            src_tex_id: ID_CMP_ARR,
            src_mip: 0,
            src_array_slice: s,
        });
        readbacks.push((ID_RB_ARR_BASE + u64::from(s), slice_sza as usize));
    }
    for z in 0..d3 {
        copy_out_cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_3D_BASE + u64::from(z),
            dst_offset: 0,
            row_pitch: pitch3,
            width: w3,
            height: h3,
            src_tex_id: ID_CMP_3D,
            src_mip: 0,
            src_array_slice: z,
        });
        readbacks.push((ID_RB_3D_BASE + u64::from(z), slice_sz3 as usize));
    }

    let mut copy_uploads: Vec<(u64, &[u8])> = vec![
        (ID_SEED_BUF, &seed_buf_bytes),
        (ID_UP_2D, &up_2d),
        (ID_UP_3D, &up_3d),
    ];
    for s in 0..layers {
        copy_uploads.push((ID_UP_ARR + u64::from(s), &up_arr_slices[s as usize]));
    }

    // Strict timeline-chained submission with NO intermediate CPU waits.
    env.exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Copy,
            &resources,
            &copy_uploads,
            &[],
            &[],
            &[],
            &copy_in_cmds,
            &[],
            &[(FENCE_ID, 1)],
            false,
            None,
        )
        .expect("Copy upload queue submit");
    env.exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Compute,
            &[],
            &[],
            &[],
            &[],
            &[cmp_pso],
            &cmp_cmds,
            &[(FENCE_ID, 1)],
            &[(FENCE_ID, 2)],
            false,
            None,
        )
        .expect("Compute queue submit");
    env.exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[],
            &[gfx_pso],
            &[],
            &gfx_cmds,
            &[(FENCE_ID, 2)],
            &[(FENCE_ID, 3)],
            false,
            None,
        )
        .expect("Direct Graphics queue submit");
    let out = env
        .exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Copy,
            &[],
            &[],
            &readbacks,
            &[],
            &[],
            &copy_out_cmds,
            &[(FENCE_ID, 3)],
            &[(FENCE_ID, 4)],
            true,
            None,
        )
        .expect("Copy readback queue submit");

    let done = env
        .exec
        .fence_completed_value(FENCE_ID)
        .expect("fence value");
    assert!(done >= 4, "expected timeline fence >= 4, got {done}");

    // Verify buffer
    let rb_buf = readback_bytes(&out, ID_RB_BUF);
    for (i, &seed) in seed_words.iter().enumerate() {
        assert_eq!(
            u32_at(rb_buf, i),
            seed * 3 + 7,
            "buffer element {i} mismatch"
        );
    }
    // Verify Compute Array slices
    for s in 0..layers {
        let rb = readback_bytes(&out, ID_RB_ARR_BASE + u64::from(s));
        for y in 0..ha {
            for x in 0..wa {
                let got = u32_at(rb, ((y * pitcha + x * 4) / 4) as usize);
                let exp = (2000 + s * 100 + y * 8 + x) + 20 + s;
                assert_eq!(got, exp, "cmp arr s={s} ({x},{y}) mismatch");
            }
        }
    }
    // Verify Compute 3D slices
    for z in 0..d3 {
        let rb = readback_bytes(&out, ID_RB_3D_BASE + u64::from(z));
        for y in 0..h3 {
            for x in 0..w3 {
                let got = u32_at(rb, ((y * pitch3 + x * 4) / 4) as usize);
                let exp = (3000 + z * 100 + y * 8 + x) + 30 + z;
                assert_eq!(got, exp, "cmp 3d z={z} ({x},{y}) mismatch");
            }
        }
    }
    let expected_gfx_sum = |x: u32, y: u32| -> u32 {
        let b = seed_words[(x & 15) as usize] * 3 + 7;
        let v2 = (1000 + (y & 7) * 16 + (x & 7)) + 50;
        let va = (2000 + 2 * 100 + (y & 3) * 8 + (x & 3)) + 20 + 2;
        let v3 = (3000 + 100 + (y & 3) * 8 + (x & 3)) + 30 + 1;
        b + v2 + va + v3
    };
    let rb_2d = readback_bytes(&out, ID_RB_2D);
    for y in 0..h2 {
        for x in 0..w2 {
            let got = u32_at(rb_2d, ((y * pitch2 + x * 4) / 4) as usize);
            assert_eq!(got, expected_gfx_sum(x, y), "gfx 2d ({x},{y}) mismatch");
        }
    }
    let rb_gfx_arr = readback_bytes(&out, ID_RB_GFX_ARR);
    for y in 0..ha {
        for x in 0..wa {
            let got = u32_at(rb_gfx_arr, ((y * pitcha + x * 4) / 4) as usize);
            assert_eq!(
                got,
                expected_gfx_sum(x, y),
                "gfx arr slice 2 ({x},{y}) mismatch"
            );
        }
    }
    let rb_gfx_3d = readback_bytes(&out, ID_RB_GFX_3D);
    for y in 0..h3 {
        for x in 0..w3 {
            let got = u32_at(rb_gfx_3d, ((y * pitch3 + x * 4) / 4) as usize);
            assert_eq!(
                got,
                expected_gfx_sum(x, y),
                "gfx 3d slice 1 ({x},{y}) mismatch"
            );
        }
    }
}

// ============================================================================
// 4. D3D12 SetPredication (EQUAL_ZERO and NOT_EQUAL_ZERO) across
//    DrawInstanced, DrawIndexedInstanced, DrawIndexedIndirect, Dispatch,
//    DispatchIndirect, DispatchMesh, and CopyBufferRegion in ONE batch
// ============================================================================

#[test]
fn entry474_set_predication_all_cmds_single_batch_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("set_predication_all") else {
        return;
    };
    if !env.supports_cond {
        eprintln!(
            "[entry474::set_predication_all] SKIP: adapter lacks VK_EXT_conditional_rendering"
        );
        return;
    }

    let w = 4u32;
    let h = 4u32;
    let pitch = align_up_u32(w * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rt_rb_sz = (pitch * h) as usize;

    let pred_cs_hlsl = r#"
RWStructuredBuffer<uint> gPred : register(u0);
[numthreads(1,1,1)]
void main() {
    gPred[0] = 0u;      // offset 0: == 0
    gPred[1] = 0u;
    gPred[2] = 0x1234u; // offset 8: != 0
    gPred[3] = 0u;
}
"#;
    let write_cs_hlsl = r#"
RWStructuredBuffer<uint> gOut : register(u0);
[numthreads(1,1,1)]
void main() {
    gOut[0] = 0xCAFEBABEu;
}
"#;
    let solid_ps_hlsl = r#"
float4 main(float4 pos : SV_Position) : SV_Target0 {
    return float4(0.0, 1.0, 0.0, 1.0);
}
"#;
    let mesh_hlsl = r#"
struct V { float4 pos : SV_Position; float4 col : COLOR0; };
[outputtopology("triangle")]
[numthreads(1,1,1)]
void main(out vertices V v[3], out indices uint3 tri[1]) {
    SetMeshOutputCounts(3, 1);
    v[0].pos = float4(-1.0, -1.0, 0.0, 1.0); v[0].col = float4(0.0, 1.0, 0.0, 1.0);
    v[1].pos = float4( 3.0, -1.0, 0.0, 1.0); v[1].col = float4(0.0, 1.0, 0.0, 1.0);
    v[2].pos = float4(-1.0,  3.0, 0.0, 1.0); v[2].col = float4(0.0, 1.0, 0.0, 1.0);
    tri[0] = uint3(0, 1, 2);
}
"#;

    let (pred_cs_spv, pred_cs_binds) =
        compile_hlsl_stage("e474_pred_init", pred_cs_hlsl, "main", "cs_6_6", 0);
    let (write_cs_spv, write_cs_binds) =
        compile_hlsl_stage("e474_pred_write", write_cs_hlsl, "main", "cs_6_6", 0);
    let (vs_spv, vs_binds) =
        compile_hlsl_stage("e474_pred_vs", FULLSCREEN_VS_HLSL, "main", "vs_5_1", 0);
    let (ps_spv, ps_binds) = compile_hlsl_stage(
        "e474_pred_ps",
        solid_ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let pred_init_pso = D3d12ExecComputePsoSpec {
        id: 47440,
        cs_spirv: pred_cs_spv,
        bindings: convert_bindings(&pred_cs_binds),
    };
    let write_cs_pso = D3d12ExecComputePsoSpec {
        id: 47441,
        cs_spirv: write_cs_spv,
        bindings: convert_bindings(&write_cs_binds),
    };
    let gfx_pso = base_gfx_pso(
        47442,
        vs_spv,
        ps_spv,
        merge_bindings(&[convert_bindings(&vs_binds), convert_bindings(&ps_binds)]),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    let mut gfx_psos = vec![gfx_pso.clone()];
    let mesh_pso_opt = if env.supports_mesh {
        let (ms_spv, ms_binds) = compile_hlsl_stage("e474_pred_ms", mesh_hlsl, "main", "ms_6_5", 0);
        let (mps_spv, mps_binds) = compile_hlsl_stage(
            "e474_pred_mps",
            PASS_THROUGH_PS_HLSL,
            "main",
            "ps_6_6",
            PS_SPIRV_BINDING_OFFSET,
        );
        let mpso = mesh_pso(
            47443,
            None,
            ms_spv,
            mps_spv,
            merge_bindings(&[convert_bindings(&ms_binds), convert_bindings(&mps_binds)]),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        gfx_psos.push(mpso.clone());
        Some(mpso)
    } else {
        None
    };

    const ID_PRED_BUF: u64 = 2000;
    const ID_IB: u64 = 2001;
    const ID_DI_ARGS: u64 = 2002;
    const ID_CS_ARGS: u64 = 2003;
    const ID_COPY_SRC: u64 = 2004;
    const ID_RT: u64 = 2005;

    let ib_bytes = pack_u32_slice(&[0, 1, 2, 0]);
    // VkDrawIndexedIndirectCommand: indexCount=3, instanceCount=1, firstIndex=0, vertexOffset=0, firstInstance=0
    let di_args_bytes = pack_u32_slice(&[3, 1, 0, 0, 0]);
    // VkDispatchIndirectCommand: x=1, y=1, z=1
    let cs_args_bytes = pack_u32_slice(&[1, 1, 1, 0]);
    let copy_src_bytes: Vec<u8> = (0..64u8).map(|i| 0xA0u8.wrapping_add(i)).collect();
    let copy_sentinel: Vec<u8> = vec![0x55u8; 64];

    let mut resources = vec![
        buf_spec(ID_PRED_BUF, 256, false, false),
        buf_spec(ID_IB, 256, true, false),
        buf_spec(ID_DI_ARGS, 256, true, false),
        buf_spec(ID_CS_ARGS, 256, true, false),
        buf_spec(ID_COPY_SRC, 256, true, false),
        tex_spec(
            ID_RT,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            w,
            h,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            true,
            false,
        ),
    ];
    let mut uploads: Vec<(u64, Vec<u8>)> = vec![
        (ID_IB, ib_bytes),
        (ID_DI_ARGS, di_args_bytes),
        (ID_CS_ARGS, cs_args_bytes),
        (ID_COPY_SRC, copy_src_bytes.clone()),
    ];
    let mut readbacks: Vec<(u64, usize)> = Vec::new();
    let mut cmds = vec![D3d12ExecCommand::Dispatch {
        pso_id: pred_init_pso.id,
        bindings: vec![uav_buf_slot(
            find_binding(&pred_cs_binds, DxbcBindingKind::StructuredUav, 0),
            ID_PRED_BUF,
            256,
            SHADER_STAGE_COMPUTE_BIT,
        )],
        x: 1,
        y: 1,
        z: 1,
    }];

    // 4 predicate combinations: (offset, op, should_execute)
    let pred_modes: [(u64, u32, bool); 4] = [
        (0, D3D12_PREDICATION_OP_EQUAL_ZERO, false),
        (8, D3D12_PREDICATION_OP_EQUAL_ZERO, true),
        (8, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO, false),
        (0, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO, true),
    ];

    let mut next_id = 2100u64;
    let mut alloc_id = || {
        let id = next_id;
        next_id += 1;
        id
    };

    let mut gfx_checks: Vec<(&str, u64, u32, bool, u64)> = Vec::new();
    let mut buf_u32_checks: Vec<(&str, u64, u32, bool, u64)> = Vec::new();
    type CopyCheck<'a> = (&'a str, u64, u32, bool, u64, Vec<u8>);
    let mut copy_checks: Vec<CopyCheck<'_>> = Vec::new();

    let mut push_draw_case = |label: &'static str,
                              draw_cmd: D3d12ExecCommand,
                              off: u64,
                              op: u32,
                              should_exec: bool,
                              resources: &mut Vec<D3d12ExecResourceSpec>,
                              readbacks: &mut Vec<(u64, usize)>,
                              cmds: &mut Vec<D3d12ExecCommand>,
                              rb_id: u64| {
        resources.push(buf_spec(rb_id, rt_rb_sz as u64, false, true));
        readbacks.push((rb_id, rt_rb_sz));
        cmds.extend([
            D3d12ExecCommand::ClearRtv {
                resource_id: ID_RT,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [1.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![rt_full(ID_RT)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
            D3d12ExecCommand::SetTopology(D3D12_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetIndexBuffer(Some((ID_IB, 0, DXGI_FORMAT_R32_UINT))),
            D3d12ExecCommand::SetPredication {
                buffer_res_id: ID_PRED_BUF,
                offset: off,
                op,
            },
            draw_cmd,
            D3d12ExecCommand::SetPredication {
                buffer_res_id: 0,
                offset: 0,
                op: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rb_id,
                dst_offset: 0,
                row_pitch: pitch,
                width: w,
                height: h,
                src_tex_id: ID_RT,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
        gfx_checks.push((label, off, op, should_exec, rb_id));
    };

    let write_u0 = find_binding(&write_cs_binds, DxbcBindingKind::StructuredUav, 0);
    for (off, op, should_exec) in pred_modes {
        // 1. DrawInstanced
        let rb = alloc_id();
        push_draw_case(
            "DrawInstanced",
            D3d12ExecCommand::DrawInstanced {
                pso_id: gfx_pso.id,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            off,
            op,
            should_exec,
            &mut resources,
            &mut readbacks,
            &mut cmds,
            rb,
        );
        // 2. DrawIndexedInstanced
        let rb = alloc_id();
        push_draw_case(
            "DrawIndexedInstanced",
            D3d12ExecCommand::DrawIndexedInstanced {
                pso_id: gfx_pso.id,
                bindings: Vec::new(),
                index_count: 3,
                instance_count: 1,
                first_index: 0,
                vertex_offset: 0,
                first_instance: 0,
            },
            off,
            op,
            should_exec,
            &mut resources,
            &mut readbacks,
            &mut cmds,
            rb,
        );
        // 3. DrawIndexedIndirect
        let rb = alloc_id();
        push_draw_case(
            "DrawIndexedIndirect",
            D3d12ExecCommand::DrawIndexedIndirect {
                pso_id: gfx_pso.id,
                bindings: Vec::new(),
                arg_buf_id: ID_DI_ARGS,
                arg_offset: 0,
                count_buf_id: None,
                count_offset: 0,
                max_count: 1,
                stride: 20,
            },
            off,
            op,
            should_exec,
            &mut resources,
            &mut readbacks,
            &mut cmds,
            rb,
        );
        // 4. DispatchMesh (when adapter supports mesh shaders)
        if let Some(ref mpso) = mesh_pso_opt {
            let rb = alloc_id();
            push_draw_case(
                "DispatchMesh",
                D3d12ExecCommand::DispatchMesh {
                    pso_id: mpso.id,
                    bindings: Vec::new(),
                    x: 1,
                    y: 1,
                    z: 1,
                },
                off,
                op,
                should_exec,
                &mut resources,
                &mut readbacks,
                &mut cmds,
                rb,
            );
        }
        // 5. Dispatch
        let cs_out = alloc_id();
        resources.push(buf_spec(cs_out, 256, true, true));
        uploads.push((cs_out, pack_u32_slice(&[0x1111_2222u32; 4])));
        readbacks.push((cs_out, 16));
        cmds.extend([
            D3d12ExecCommand::SetPredication {
                buffer_res_id: ID_PRED_BUF,
                offset: off,
                op,
            },
            D3d12ExecCommand::Dispatch {
                pso_id: write_cs_pso.id,
                bindings: vec![uav_buf_slot(
                    write_u0,
                    cs_out,
                    256,
                    SHADER_STAGE_COMPUTE_BIT,
                )],
                x: 1,
                y: 1,
                z: 1,
            },
            D3d12ExecCommand::SetPredication {
                buffer_res_id: 0,
                offset: 0,
                op: 0,
            },
        ]);
        buf_u32_checks.push(("Dispatch", off, op, should_exec, cs_out));

        // 6. DispatchIndirect
        let csi_out = alloc_id();
        resources.push(buf_spec(csi_out, 256, true, true));
        uploads.push((csi_out, pack_u32_slice(&[0x1111_2222u32; 4])));
        readbacks.push((csi_out, 16));
        cmds.extend([
            D3d12ExecCommand::SetPredication {
                buffer_res_id: ID_PRED_BUF,
                offset: off,
                op,
            },
            D3d12ExecCommand::DispatchIndirect {
                pso_id: write_cs_pso.id,
                bindings: vec![uav_buf_slot(
                    write_u0,
                    csi_out,
                    256,
                    SHADER_STAGE_COMPUTE_BIT,
                )],
                arg_buf_id: ID_CS_ARGS,
                arg_offset: 0,
            },
            D3d12ExecCommand::SetPredication {
                buffer_res_id: 0,
                offset: 0,
                op: 0,
            },
        ]);
        buf_u32_checks.push(("DispatchIndirect", off, op, should_exec, csi_out));

        // 7a. CopyBufferRegion (aligned 32 bytes)
        let cp_dst = alloc_id();
        resources.push(buf_spec(cp_dst, 256, true, true));
        uploads.push((cp_dst, copy_sentinel.clone()));
        readbacks.push((cp_dst, 64));
        let mut exp_aligned = copy_sentinel.clone();
        if should_exec {
            exp_aligned[0..32].copy_from_slice(&copy_src_bytes[0..32]);
        }
        cmds.extend([
            D3d12ExecCommand::SetPredication {
                buffer_res_id: ID_PRED_BUF,
                offset: off,
                op,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: cp_dst,
                dst_offset: 0,
                src_id: ID_COPY_SRC,
                src_offset: 0,
                num_bytes: 32,
            },
            D3d12ExecCommand::SetPredication {
                buffer_res_id: 0,
                offset: 0,
                op: 0,
            },
        ]);
        copy_checks.push((
            "CopyBufferRegion_aligned",
            off,
            op,
            should_exec,
            cp_dst,
            exp_aligned,
        ));

        // 7b. CopyBufferRegion (unaligned byte offset/length: src[1..10] -> dst[3..12])
        let cp_un = alloc_id();
        resources.push(buf_spec(cp_un, 256, true, true));
        uploads.push((cp_un, copy_sentinel.clone()));
        readbacks.push((cp_un, 64));
        let mut exp_un = copy_sentinel.clone();
        if should_exec {
            exp_un[3..12].copy_from_slice(&copy_src_bytes[1..10]);
        }
        cmds.extend([
            D3d12ExecCommand::SetPredication {
                buffer_res_id: ID_PRED_BUF,
                offset: off,
                op,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: cp_un,
                dst_offset: 3,
                src_id: ID_COPY_SRC,
                src_offset: 1,
                num_bytes: 9,
            },
            D3d12ExecCommand::SetPredication {
                buffer_res_id: 0,
                offset: 0,
                op: 0,
            },
        ]);
        copy_checks.push((
            "CopyBufferRegion_unaligned",
            off,
            op,
            should_exec,
            cp_un,
            exp_un,
        ));

        // 7c. CopyBufferRegion (overlapping same-buffer bounce: buf[0..16] -> buf[8..24])
        let cp_ov = alloc_id();
        let ov_init: Vec<u8> = (0..64u8).map(|i| 0x10u8.wrapping_add(i)).collect();
        resources.push(buf_spec(cp_ov, 256, true, true));
        uploads.push((cp_ov, ov_init.clone()));
        readbacks.push((cp_ov, 64));
        let mut exp_ov = ov_init.clone();
        if should_exec {
            exp_ov[8..24].copy_from_slice(&ov_init[0..16]);
        }
        cmds.extend([
            D3d12ExecCommand::SetPredication {
                buffer_res_id: ID_PRED_BUF,
                offset: off,
                op,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: cp_ov,
                dst_offset: 8,
                src_id: cp_ov,
                src_offset: 0,
                num_bytes: 16,
            },
            D3d12ExecCommand::SetPredication {
                buffer_res_id: 0,
                offset: 0,
                op: 0,
            },
        ]);
        copy_checks.push((
            "CopyBufferRegion_overlap",
            off,
            op,
            should_exec,
            cp_ov,
            exp_ov,
        ));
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
            &[pred_init_pso, write_cs_pso],
            &cmds,
            None,
        )
        .expect("single-batch SetPredication all-commands GPU batch");

    for (label, off, op, should_exec, rb_id) in gfx_checks {
        let px = read_rgba8(readback_bytes(&res, rb_id), pitch as usize, 2, 2);
        let exp = if should_exec {
            [0u8, 255, 0, 255]
        } else {
            [255u8, 0, 0, 255]
        };
        assert!(
            px.iter().zip(exp.iter()).all(|(a, b)| a.abs_diff(*b) <= 1),
            "{label} off={off} op={op} exec={should_exec}: got={px:?} expected={exp:?}"
        );
    }
    for (label, off, op, should_exec, rb_id) in buf_u32_checks {
        let got = u32_at(readback_bytes(&res, rb_id), 0);
        let exp = if should_exec {
            0xCAFE_BABEu32
        } else {
            0x1111_2222u32
        };
        assert_eq!(
            got, exp,
            "{label} off={off} op={op} exec={should_exec}: got=0x{got:08x} expected=0x{exp:08x}"
        );
    }
    for (label, off, op, should_exec, rb_id, exp) in copy_checks {
        let got = readback_bytes(&res, rb_id);
        assert_eq!(
            got,
            exp.as_slice(),
            "{label} off={off} op={op} exec={should_exec}: byte mismatch"
        );
    }
}
