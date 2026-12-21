//! Entry #462: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E suite covering:
//! 1. Entry #461 pure HLSL `NonUniformResourceIndex` + `ResourceDescriptorHeap` /
//!    `SamplerDescriptorHeap` across `ms_6_5`, `as_6_5`, and `lib_6_5`
//!    (`RayGen` / `ClosestHit` / `Miss`) directly from HLSL source.
//! 2. Entry #461 `GetDimensions` (`StructuredBuffer`, `RWStructuredBuffer`,
//!    `ByteAddressBuffer`, `RWByteAddressBuffer`, `RWTexture1D`/`2D`/`3D`/`2DArray`)
//!    and typed `RWTexture` `Load`/`Store` across all 5 stages
//!    (`cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5`).
//! 3. Entry #461 binary DXIL `as_6_5` + `ms_6_5` mesh pipeline with derived GEP
//!    payload unwrapping, multi-row vertex and primitive outputs, `SV_PrimitiveID`,
//!    `PerPrimitiveEXT`, and `SV_CullPrimitive` (`semKind = 30`, custom name)
//!    proving culled triangles emit 0 rasterized pixels while unculled triangles
//!    render exact per-primitive colors.
//! 4. Dynamic topology switching (`POINTLIST`, `LINELIST`, `LINESTRIP`,
//!    `TRIANGLELIST`, `TRIANGLESTRIP`), dynamic `SetBlendFactor`, `SetStencilRef`,
//!    `DispatchMesh`, and `DispatchMeshIndirect` (with and without GPU count buffer)
//!    inside a single uninterrupted multi-draw graphics pass.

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

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D24_UNORM_S8_UINT: u32 = 45;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CMP_LESS: u32 = 2;
const D3D12_CMP_EQUAL: u32 = 3;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_STENCIL_OP_REPLACE: u32 = 3;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_FACTOR: u32 = 14;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE1D: u32 = 2;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
const D3D12_UAV_DIMENSION_TEXTURE3D: u32 = 8;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_TEXTURE_ADDRESS_MODE_WRAP: u32 = 1;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_TASK_EXT: u32 = 0x40;
const SHADER_STAGE_MESH_EXT: u32 = 0x80;
const SHADER_STAGE_ALL_RT_KHR: u32 = 0x3F00;

// SPIR-V inspection constants
const OP_DECORATE: u16 = 71;
const OP_VARIABLE: u16 = 59;
const OP_STORE: u16 = 62;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;
const DEC_BUILTIN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const DEC_PER_PRIMITIVE_EXT: u32 = 5271;
const SC_TASK_PAYLOAD_WORKGROUP_EXT: u32 = 5402;
const BUILTIN_PRIMITIVE_ID: u32 = 7;
const BUILTIN_CULL_PRIMITIVE_EXT: u32 = 5299;

// DXIL opcodes
const DXOP_SET_MESH_OUTPUT_COUNTS: u32 = 168;
const DXOP_EMIT_INDICES: u32 = 169;
const DXOP_GET_MESH_PAYLOAD: u32 = 170;
const DXOP_STORE_VERTEX_OUTPUT: u32 = 171;
const DXOP_STORE_PRIMITIVE_OUTPUT: u32 = 172;
const DXOP_DISPATCH_MESH: u32 = 173;
const DXOP_GROUP_ID: u32 = 94;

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
const MODULE_CODE_GLOBALVAR: u32 = 7;
const MODULE_CODE_FUNCTION: u32 = 8;
const TYPE_CODE_NUMENTRY: u32 = 1;
const TYPE_CODE_VOID: u32 = 2;
const TYPE_CODE_FLOAT: u32 = 3;
const TYPE_CODE_INTEGER: u32 = 7;
const TYPE_CODE_POINTER: u32 = 8;
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;
const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_INTEGER: u32 = 4;
const CST_CODE_FLOAT: u32 = 6;
const METADATA_STRING: u32 = 1;
const METADATA_VALUE: u32 = 2;
const METADATA_NODE: u32 = 3;
const METADATA_NAME: u32 = 4;
const METADATA_NAMED_NODE: u32 = 10;
const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_CMP2: u32 = 28;
const FUNC_CODE_INST_VSELECT: u32 = 29;
const FUNC_CODE_INST_CALL: u32 = 34;
const FUNC_CODE_INST_LOAD: u32 = 20;
const FUNC_CODE_INST_GEP: u32 = 43;
const FUNC_CODE_INST_STORE: u32 = 44;
const VST_CODE_ENTRY: u32 = 1;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry462_{label}_{nanos}"));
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
    supports_descriptor_indexing: bool,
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
            eprintln!("[entry462::{label}] SKIP: Vulkan init failed: {e}");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_mesh = vk_dev.supports_mesh_shader();
    let supports_task = vk_dev.supports_task_shader();
    let supports_rt_pipeline = info.capabilities.ray_tracing_pipeline;
    let supports_descriptor_indexing = info.capabilities.descriptor_indexing;
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    eprintln!(
        "[entry462::{label}] adapter={} vendor=0x{:x} mesh={} task={} rt={} descIdx={}",
        info.device_name,
        info.vendor_id,
        supports_mesh,
        supports_task,
        supports_rt_pipeline,
        supports_descriptor_indexing,
    );
    Some(TestEnv {
        exec,
        cache_dir,
        info,
        supports_mesh,
        supports_task,
        supports_rt_pipeline,
        supports_descriptor_indexing,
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
                    "binding conflict at spirv_binding {}: {:?} vs {:?}",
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

fn find_binding_opt(bindings: &[DxbcSpirvBinding], kind: DxbcBindingKind, reg: u32) -> Option<u32> {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg)
        .map(|b| b.spirv_binding)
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
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("[{label}] pre-opt validate_spirv({target}) failed: {e}"));
    let (opt_words, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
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

fn spv_inst(out: &mut Vec<u32>, op: u16, operands: &[u32]) {
    out.push((((operands.len() + 1) as u32) << 16) | u32::from(op));
    out.extend_from_slice(operands);
}

fn spv_str(out: &mut Vec<u32>, s: &str) {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    for c in bytes.chunks_exact(4) {
        out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abbrev: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.as_bytes().iter().map(|&b| u64::from(b)).collect();
    w.write_unabbrev(abbrev, code, &ops);
}

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v) as u64) << 1 | 1
    }
}

fn check_dxil_opt_roundtrip(words: &[u32], label: &str) -> Vec<u32> {
    validate_spirv(words).unwrap_or_else(|e| panic!("[{label}] pre-opt invalid: {e:?}"));
    let (opt1, _) = optimize_spirv_with_stats(words.to_vec())
        .unwrap_or_else(|e| panic!("[{label}] opt1 failed: {e:?}"));
    validate_spirv(&opt1).unwrap_or_else(|e| panic!("[{label}] post-opt1 invalid: {e:?}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("[{label}] opt2 failed: {e:?}"));
    assert_eq!(opt1, opt2, "[{label}] double-opt not idempotent");
    opt1
}

fn align_up(v: u32, align: u32) -> u32 {
    v.div_ceil(align) * align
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

fn tex_2d_dsv(id: u64, width: u32, height: u32, dxgi_format: u32) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth: true,
            is_rtv: false,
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
    rtv_formats: Vec<u32>,
    dsv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_arr = [0u32; 8];
    for (i, &fmt) in rtv_formats.iter().take(8).enumerate() {
        rtv_arr[i] = fmt;
    }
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
        num_rts: rtv_formats.len() as u32,
        rtv_formats: rtv_arr,
        dsv_format,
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
    let mut p = base_gfx_pso(id, Vec::new(), ps_spirv, bindings, vec![rtv_format], 0);
    p.as_spirv = as_spirv;
    p.ms_spirv = Some(ms_spirv);
    p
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

fn sampler_payload(filter: u32, address_mode: u32) -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
        filter,
        address_u: address_mode,
        address_v: address_mode,
        address_w: address_mode,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: 0,
        border_color: 0,
        custom_border_rgba: None,
        min_lod: 0.0,
        max_lod: 0.0,
    }
}

fn tex2d_srv_payload(resource_id: u64, dxgi_format: u32) -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::TextureSrv {
        resource_id,
        most_detailed_mip: 0,
        mip_levels: 1,
        dxgi_format,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        shader_4_component_mapping: 0x1688, // D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING
        first_array_slice: 0,
        array_size: 1,
    }
}

fn readback_bytes(res: &al_rhi::d3d12_vk_exec::D3d12ExecBatchResult, id: u64) -> &[u8] {
    &res.readback_buffers
        .iter()
        .find(|(bid, _)| *bid == id)
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
        .1
}

fn pixel_rgba8(buf: &[u8], row_pitch: u32, x: u32, y: u32) -> [u8; 4] {
    let off = (y * row_pitch + x * 4) as usize;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

fn u32_at(buf: &[u8], word_idx: usize) -> u32 {
    let o = word_idx * 4;
    u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]])
}

fn f32_at(buf: &[u8], word_idx: usize) -> f32 {
    f32::from_bits(u32_at(buf, word_idx))
}

fn rgba_bytes(r: u8, g: u8, b: u8, a: u8) -> Vec<u8> {
    let pitch = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT as usize;
    let mut out = vec![0u8; pitch * 2];
    for y in 0..2 {
        for x in 0..2 {
            let o = y * pitch + x * 4;
            out[o] = r;
            out[o + 1] = g;
            out[o + 2] = b;
            out[o + 3] = a;
        }
    }
    out
}

fn upload_2x2_tex(
    tex_id: u64,
    up_id: u64,
    rgba: [u8; 4],
    resources: &mut Vec<D3d12ExecResourceSpec>,
    uploads: &mut Vec<(u64, Vec<u8>)>,
    cmds: &mut Vec<D3d12ExecCommand>,
) {
    let bytes = rgba_bytes(rgba[0], rgba[1], rgba[2], rgba[3]);
    resources.push(tex_2d(tex_id, 2, 2, DXGI_FORMAT_R8G8B8A8_UNORM));
    resources.push(buf_spec(up_id, bytes.len() as u64, true, false));
    uploads.push((up_id, bytes));
    cmds.push(D3d12ExecCommand::CopyBufferToTexture {
        dst_tex_id: tex_id,
        dst_mip: 0,
        dst_array_slice: 0,
        dst_x: 0,
        dst_y: 0,
        dst_z: 0,
        src_buf_id: up_id,
        src_offset: 0,
        row_pitch: D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
        width: 2,
        height: 2,
        depth: 1,
    });
}

fn check_rgba_near(actual: [u8; 4], expected: [u8; 4], tol: u8, label: &str) {
    for c in 0..4 {
        let diff = actual[c].abs_diff(expected[c]);
        assert!(
            diff <= tol,
            "[{label}] channel {c} mismatch: actual={actual:?} expected={expected:?} (tol={tol})"
        );
    }
}

fn check_f32_near(actual: f32, expected: f32, tol: f32, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "[{label}] f32 mismatch: actual={actual} expected={expected} (tol={tol})"
    );
}

fn bind_heap_slots(
    bindings: &[DxbcSpirvBinding],
    tex_entries: &[(u32, D3d12ExecResolvedBinding)],
    smp_entries: &[(u32, D3d12ExecResolvedBinding)],
    stages: u32,
) -> Vec<D3d12ExecBoundSlot> {
    let mut out = Vec::new();
    for b in bindings {
        match b.kind {
            DxbcBindingKind::BindlessTextureArray => {
                out.push(D3d12ExecBoundSlot {
                    spirv_binding: b.spirv_binding,
                    kind: 5,
                    stages,
                    payload: D3d12ExecResolvedBinding::DescriptorArray(tex_entries.to_vec()),
                });
            }
            DxbcBindingKind::BindlessSamplerArray => {
                out.push(D3d12ExecBoundSlot {
                    spirv_binding: b.spirv_binding,
                    kind: 7,
                    stages,
                    payload: D3d12ExecResolvedBinding::DescriptorArray(smp_entries.to_vec()),
                });
            }
            _ => {}
        }
    }
    out
}

// ============================================================================
// Test 1: Pure HLSL NonUniformResourceIndex + ResourceDescriptorHeap /
//         SamplerDescriptorHeap across ms_6_5, as_6_5, and lib_6_5
// ============================================================================

#[test]
fn entry462_dx12u_nonuniform_heaps_ms_as_lib_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("nonuniform_heaps") else {
        return;
    };
    if !env.supports_descriptor_indexing {
        eprintln!("[entry462::nonuniform_heaps] SKIP: descriptor_indexing unsupported");
        return;
    }

    let mut resources: Vec<D3d12ExecResourceSpec> = Vec::new();
    let mut uploads: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut readbacks: Vec<(u64, usize)> = Vec::new();
    let mut gfx_psos: Vec<D3d12ExecGraphicsPsoSpec> = Vec::new();
    let mut cmds: Vec<D3d12ExecCommand> = Vec::new();

    // 4 distinct 2x2 RGBA8 textures loaded into ResourceDescriptorHeap slots 0..4:
    //   slot 0: (255,  32,  64, 255)
    //   slot 1: ( 32, 224,  64, 255)
    //   slot 2: ( 32,  64, 255, 255)
    //   slot 3: (224, 192,  32, 255)
    let slot_colors: [[u8; 4]; 4] = [
        [255, 32, 64, 255],
        [32, 224, 64, 255],
        [32, 64, 255, 255],
        [224, 192, 32, 255],
    ];
    let tex_ids = [10u64, 11, 12, 13];
    let up_ids = [20u64, 21, 22, 23];
    for i in 0..4 {
        upload_2x2_tex(
            tex_ids[i],
            up_ids[i],
            slot_colors[i],
            &mut resources,
            &mut uploads,
            &mut cmds,
        );
    }
    let tex_entries: Vec<(u32, D3d12ExecResolvedBinding)> = (0..4u32)
        .map(|i| {
            (
                i,
                tex2d_srv_payload(tex_ids[i as usize], DXGI_FORMAT_R8G8B8A8_UNORM),
            )
        })
        .collect();
    let smp_entries: Vec<(u32, D3d12ExecResolvedBinding)> = vec![
        (
            0,
            sampler_payload(
                D3D12_FILTER_MIN_MAG_MIP_POINT,
                D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            ),
        ),
        (
            1,
            sampler_payload(
                D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                D3D12_TEXTURE_ADDRESS_MODE_WRAP,
            ),
        ),
    ];

    let ps_pass_hlsl = r#"
struct PSIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 main(PSIn input) : SV_Target0 {
    return input.col;
}
"#;
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e462_heap_ps",
        ps_pass_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let pitch = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    const MS_RT_ID: u64 = 100;
    const MS_RB_ID: u64 = 101;
    const AS_RT_ID: u64 = 102;
    const AS_RB_ID: u64 = 103;
    const LIB_OUT_ID: u64 = 104;

    if env.supports_mesh {
        // Pure HLSL ms_6_5 reading ResourceDescriptorHeap + SamplerDescriptorHeap with
        // NonUniformResourceIndex across 2 threads (2 triangles side by side).
        // Non-overlapping left/right quads emitted by 2 threads (4 verts and 2 tris per thread)
        let ms_quad_hlsl = r#"
struct Vert {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

[outputtopology("triangle")]
[numthreads(2, 1, 1)]
void main(uint tid : SV_GroupIndex, out vertices Vert verts[8], out indices uint3 tris[4]) {
    SetMeshOutputCounts(8, 4);
    uint texIdx = NonUniformResourceIndex(tid);
    uint smpIdx = NonUniformResourceIndex(tid & 1u);
    Texture2D<float4> hTex = ResourceDescriptorHeap[texIdx];
    SamplerState hSmp = SamplerDescriptorHeap[smpIdx];
    float4 c = hTex.SampleLevel(hSmp, float2(0.5, 0.5), 0.0);
    float x0 = (tid == 0u) ? -1.0 : 0.0;
    float x1 = (tid == 0u) ? 0.0 : 1.0;
    uint vb = tid * 4u;
    uint tb = tid * 2u;
    verts[vb + 0u].pos = float4(x0, -1.0, 0.0, 1.0);
    verts[vb + 0u].col = c;
    verts[vb + 1u].pos = float4(x1, -1.0, 0.0, 1.0);
    verts[vb + 1u].col = c;
    verts[vb + 2u].pos = float4(x1, 1.0, 0.0, 1.0);
    verts[vb + 2u].col = c;
    verts[vb + 3u].pos = float4(x0, 1.0, 0.0, 1.0);
    verts[vb + 3u].col = c;
    tris[tb + 0u] = uint3(vb + 0u, vb + 1u, vb + 2u);
    tris[tb + 1u] = uint3(vb + 0u, vb + 2u, vb + 3u);
}
"#;
        let (ms_spv, ms_b) = compile_hlsl_stage("e462_heap_ms", ms_quad_hlsl, "main", "ms_6_5", 0);
        let merged = merge_bindings(&[convert_bindings(&ms_b), convert_bindings(&ps_b)]);
        gfx_psos.push(mesh_pso(
            100,
            None,
            ms_spv,
            ps_spv.clone(),
            merged,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ));
        resources.push(tex_2d(MS_RT_ID, 8, 4, DXGI_FORMAT_R8G8B8A8_UNORM));
        resources.push(buf_spec(MS_RB_ID, u64::from(pitch * 4), false, true));
        readbacks.push((MS_RB_ID, (pitch * 4) as usize));
        let ms_slots = bind_heap_slots(
            &ms_b,
            &tex_entries,
            &smp_entries,
            SHADER_STAGE_MESH_EXT | SHADER_STAGE_FRAGMENT_BIT,
        );
        cmds.extend([
            D3d12ExecCommand::ClearRtv {
                resource_id: MS_RT_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![rt_full(MS_RT_ID)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 8.0, 4.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 8, 4]]),
            D3d12ExecCommand::DispatchMesh {
                pso_id: 100,
                bindings: ms_slots,
                x: 1,
                y: 1,
                z: 1,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: MS_RB_ID,
                dst_offset: 0,
                row_pitch: pitch,
                width: 8,
                height: 4,
                src_tex_id: MS_RT_ID,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);

        if env.supports_task {
            // Pure HLSL as_6_5 reading ResourceDescriptorHeap slot 2 + slot 3 with
            // NonUniformResourceIndex and passing both colors via payload to ms_6_5.
            let as_hlsl = r#"
struct Payload {
    float4 cLeft;
    float4 cRight;
};
groupshared Payload sP;

[numthreads(2, 1, 1)]
void main(uint tid : SV_GroupIndex) {
    uint texIdx = NonUniformResourceIndex(tid + 2u);
    uint smpIdx = NonUniformResourceIndex(tid & 1u);
    float4 col = ((Texture2D<float4>)ResourceDescriptorHeap[texIdx]).SampleLevel(
        SamplerDescriptorHeap[smpIdx], float2(0.5, 0.5), 0.0);
    if (tid == 0u) {
        sP.cLeft = col;
    } else {
        sP.cRight = col;
    }
    DispatchMesh(1, 1, 1, sP);
}
"#;
            let ms_from_as_hlsl = r#"
struct Payload {
    float4 cLeft;
    float4 cRight;
};
struct Vert {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(
    in payload Payload p,
    out vertices Vert verts[8],
    out indices uint3 tris[4]
) {
    SetMeshOutputCounts(8, 4);
    verts[0].pos = float4(-1.0, -1.0, 0.0, 1.0); verts[0].col = p.cLeft;
    verts[1].pos = float4( 0.0, -1.0, 0.0, 1.0); verts[1].col = p.cLeft;
    verts[2].pos = float4( 0.0,  1.0, 0.0, 1.0); verts[2].col = p.cLeft;
    verts[3].pos = float4(-1.0,  1.0, 0.0, 1.0); verts[3].col = p.cLeft;
    verts[4].pos = float4( 0.0, -1.0, 0.0, 1.0); verts[4].col = p.cRight;
    verts[5].pos = float4( 1.0, -1.0, 0.0, 1.0); verts[5].col = p.cRight;
    verts[6].pos = float4( 1.0,  1.0, 0.0, 1.0); verts[6].col = p.cRight;
    verts[7].pos = float4( 0.0,  1.0, 0.0, 1.0); verts[7].col = p.cRight;
    tris[0] = uint3(0, 1, 2);
    tris[1] = uint3(0, 2, 3);
    tris[2] = uint3(4, 5, 6);
    tris[3] = uint3(4, 6, 7);
}
"#;
            let (as_spv, as_b) = compile_hlsl_stage(
                "e462_heap_as",
                as_hlsl,
                "main",
                "as_6_5",
                AS_SPIRV_BINDING_OFFSET,
            );
            let (ms2_spv, ms2_b) =
                compile_hlsl_stage("e462_heap_ms2", ms_from_as_hlsl, "main", "ms_6_5", 0);
            let merged_as = merge_bindings(&[
                convert_bindings(&as_b),
                convert_bindings(&ms2_b),
                convert_bindings(&ps_b),
            ]);
            gfx_psos.push(mesh_pso(
                101,
                Some(as_spv),
                ms2_spv,
                ps_spv,
                merged_as,
                DXGI_FORMAT_R8G8B8A8_UNORM,
            ));
            resources.push(tex_2d(AS_RT_ID, 8, 4, DXGI_FORMAT_R8G8B8A8_UNORM));
            resources.push(buf_spec(AS_RB_ID, u64::from(pitch * 4), false, true));
            readbacks.push((AS_RB_ID, (pitch * 4) as usize));
            let as_slots = bind_heap_slots(
                &as_b,
                &tex_entries,
                &smp_entries,
                SHADER_STAGE_TASK_EXT | SHADER_STAGE_MESH_EXT | SHADER_STAGE_FRAGMENT_BIT,
            );
            cmds.extend([
                D3d12ExecCommand::ClearRtv {
                    resource_id: AS_RT_ID,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [0.0, 0.0, 0.0, 1.0],
                    rects: Vec::new(),
                },
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![rt_full(AS_RT_ID)],
                    dsv: None,
                },
                D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 8.0, 4.0, 0.0, 1.0]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, 8, 4]]),
                D3d12ExecCommand::DispatchMesh {
                    pso_id: 101,
                    bindings: as_slots,
                    x: 1,
                    y: 1,
                    z: 1,
                },
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: AS_RB_ID,
                    dst_offset: 0,
                    row_pitch: pitch,
                    width: 8,
                    height: 4,
                    src_tex_id: AS_RT_ID,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ]);
        }
    }

    // Pure HLSL lib_6_5 (RayGen / ClosestHit / Miss) using ResourceDescriptorHeap +
    // SamplerDescriptorHeap with NonUniformResourceIndex.
    if env.supports_rt_pipeline {
        let lib_hlsl = r#"
RaytracingAccelerationStructure gTlas : register(t0);
RWStructuredBuffer<float4> gOut : register(u0);

struct Payload {
    float4 color;
};

[shader("raygeneration")]
void RayGen() {
    uint2 d = DispatchRaysIndex().xy;
    uint idx = d.x & 3u;
    uint sidx = d.x & 1u;
    Texture2D<float4> hTex = ResourceDescriptorHeap[NonUniformResourceIndex(idx)];
    SamplerState hSmp = SamplerDescriptorHeap[NonUniformResourceIndex(sidx)];
    float4 rgCol = hTex.SampleLevel(hSmp, float2(0.5, 0.5), 0.0);

    Payload p;
    p.color = float4(0.0, 0.0, 0.0, 0.0);
    RayDesc ray;
    // Ray 0 hits triangle at x=0, y=0, z=2. Ray 1 misses at x=5.
    ray.Origin = float3((d.x == 0u) ? 0.0 : 5.0, 0.0, 0.0);
    ray.Direction = float3(0.0, 0.0, 1.0);
    ray.TMin = 0.01;
    ray.TMax = 20.0;
    TraceRay(gTlas, 0u, 0xFFu, 0u, 1u, 0u, ray, p);
    gOut[d.x * 2u + 0u] = rgCol;
    gOut[d.x * 2u + 1u] = p.color;
}

[shader("closesthit")]
void ClosestHit(inout Payload p, in BuiltInTriangleIntersectionAttributes attr) {
    uint idx = (PrimitiveIndex() + 2u) & 3u;
    float4 c = ((Texture2D<float4>)ResourceDescriptorHeap[NonUniformResourceIndex(idx)]).SampleLevel(
        SamplerDescriptorHeap[NonUniformResourceIndex(idx & 1u)], float2(0.5, 0.5), 0.0);
    p.color = c;
}

[shader("miss")]
void Miss(inout Payload p) {
    uint idx = 3u;
    Texture2D<float4> hTex = ResourceDescriptorHeap[NonUniformResourceIndex(idx)];
    SamplerState hSmp = SamplerDescriptorHeap[NonUniformResourceIndex(1u)];
    p.color = hTex.SampleLevel(hSmp, float2(0.5, 0.5), 0.0);
}
"#;
        let (rg_spv, rg_b) = compile_hlsl_stage("e462_lib_rg", lib_hlsl, "RayGen", "lib_6_5", 0);
        let (ch_spv, ch_b) =
            compile_hlsl_stage("e462_lib_ch", lib_hlsl, "ClosestHit", "lib_6_5", 0);
        let (ms_spv, ms_b) = compile_hlsl_stage("e462_lib_ms", lib_hlsl, "Miss", "lib_6_5", 0);

        let rt_spec = D3d12ExecRtPsoSpec {
            id: 4620,
            shaders: vec![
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
            hit_groups: vec![D3d12ExecRtHitGroupSpec {
                name: "TriHG".to_owned(),
                group_type: 0, // Triangles
                closest_hit_export: Some("ClosestHit".to_owned()),
                any_hit_export: None,
                intersection_export: None,
            }],
            max_recursion_depth: 1,
        };
        let handles = env
            .exec
            .ensure_rt_pso(&rt_spec)
            .expect("ensure e462 RT PSO");
        let align = SbtAlignment::from_adapter_props(
            env.info.rt_shader_group_handle_size,
            env.info.rt_shader_group_handle_alignment,
            env.info.rt_shader_group_base_alignment,
        );
        let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
            align,
            SbtRecord::handle_only(&handles["RayGen"]),
            &[SbtRecord::handle_only(&handles["Miss"])],
            &[SbtRecord::handle_only(&handles["TriHG"])],
            &[],
        )
        .expect("pack e462 SBT");

        let tri_verts: [f32; 9] = [-2.0, -2.0, 2.0, 2.0, -2.0, 2.0, 0.0, 2.0, 2.0];
        let mut vb_bytes = Vec::with_capacity(36);
        for v in tri_verts {
            vb_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let geom = vec![D3d12ExecRtGeomSpec::Triangles(
            D3d12ExecRtTriangleGeomSpec {
                vertex_res_id: 200,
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
        let blas_info = env
            .exec
            .query_rt_as_prebuild_info_geoms(false, &geom, 0)
            .expect("BLAS prebuild");
        let tlas_info = env
            .exec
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
            buf_spec(200, 256, true, false),
            buf_spec(
                201,
                blas_info.result_data_max_size_bytes.max(4096),
                false,
                false,
            ),
            buf_spec(
                202,
                tlas_info.result_data_max_size_bytes.max(4096),
                false,
                false,
            ),
            buf_spec(
                203,
                blas_info
                    .scratch_data_size_bytes
                    .max(tlas_info.scratch_data_size_bytes)
                    .max(65536),
                false,
                false,
            ),
            buf_spec(204, 256, true, false),
            buf_spec(205, sbt_bytes.len().max(256) as u64, true, false),
            buf_spec(LIB_OUT_ID, 256, true, true),
        ]);
        uploads.push((200, vb_bytes));
        uploads.push((204, inst_bytes.to_vec()));
        uploads.push((205, sbt_bytes));
        uploads.push((LIB_OUT_ID, vec![0u8; 256]));
        readbacks.push((LIB_OUT_ID, 256));

        let mut rt_slots = vec![
            as_slot(
                find_binding(&rg_b, DxbcBindingKind::AccelerationStructure, 0),
                202,
                SHADER_STAGE_ALL_RT_KHR,
            ),
            uav_buf_slot(
                find_binding(&rg_b, DxbcBindingKind::StructuredUav, 0),
                LIB_OUT_ID,
                256,
                SHADER_STAGE_ALL_RT_KHR,
            ),
        ];
        rt_slots.extend(bind_heap_slots(
            &rg_b,
            &tex_entries,
            &smp_entries,
            SHADER_STAGE_ALL_RT_KHR,
        ));
        let empty_tbl = D3d12ExecRtDispatchTableRegion::default();
        cmds.extend([
            D3d12ExecCommand::BuildRaytracingAs {
                dst_res_id: 201,
                dst_offset: 0,
                scratch_res_id: 203,
                scratch_offset: 0,
                inputs: D3d12ExecRtAsInputs::BottomLevelGeometries(geom),
            },
            D3d12ExecCommand::BuildRaytracingAs {
                dst_res_id: 202,
                dst_offset: 0,
                scratch_res_id: 203,
                scratch_offset: 0,
                inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                    instance_buf_id: 204,
                    instance_buf_offset: 0,
                    instance_count: 1,
                    instance_blas_targets: vec![(201, 0)],
                },
            },
            D3d12ExecCommand::TraceRays {
                pso_id: 4620,
                bindings: rt_slots,
                raygen: D3d12ExecRtDispatchTableRegion {
                    res_id: 205,
                    offset: sbt_layout.raygen.offset,
                    size: sbt_layout.raygen.size,
                    stride: sbt_layout.raygen.stride,
                },
                miss: D3d12ExecRtDispatchTableRegion {
                    res_id: 205,
                    offset: sbt_layout.miss.offset,
                    size: sbt_layout.miss.size,
                    stride: sbt_layout.miss.stride,
                },
                hit_group: D3d12ExecRtDispatchTableRegion {
                    res_id: 205,
                    offset: sbt_layout.hit_group.offset,
                    size: sbt_layout.hit_group.size,
                    stride: sbt_layout.hit_group.stride,
                },
                callable: empty_tbl,
                width: 2,
                height: 1,
                depth: 1,
            },
        ]);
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
        .expect("entry462_dx12u_nonuniform_heaps_ms_as_lib_gpu_e2e batch");

    if env.supports_mesh {
        let ms_px = readback_bytes(&res, MS_RB_ID);
        check_rgba_near(
            pixel_rgba8(ms_px, pitch, 1, 2),
            slot_colors[0],
            2,
            "ms_slot0",
        );
        check_rgba_near(
            pixel_rgba8(ms_px, pitch, 6, 2),
            slot_colors[1],
            2,
            "ms_slot1",
        );
        if env.supports_task {
            let as_px = readback_bytes(&res, AS_RB_ID);
            check_rgba_near(
                pixel_rgba8(as_px, pitch, 1, 2),
                slot_colors[2],
                2,
                "as_slot2",
            );
            check_rgba_near(
                pixel_rgba8(as_px, pitch, 6, 2),
                slot_colors[3],
                2,
                "as_slot3",
            );
        }
    }

    if env.supports_rt_pipeline {
        let out = readback_bytes(&res, LIB_OUT_ID);
        let check_vec = |slot: usize, exp: [u8; 4], tag: &str| {
            for (c, &exp_c) in exp.iter().enumerate() {
                check_f32_near(
                    f32_at(out, slot * 4 + c),
                    f32::from(exp_c) / 255.0,
                    0.02,
                    &format!("{tag}.c{c}"),
                );
            }
        };
        check_vec(0, slot_colors[0], "lib_rg_ray0");
        check_vec(1, slot_colors[2], "lib_ch_ray0_prim0_plus2");
        check_vec(2, slot_colors[1], "lib_rg_ray1");
        check_vec(3, slot_colors[3], "lib_ms_ray1_slot3");
    }
}

// ============================================================================
// Test 2: GetDimensions + RWTexture1D/2D/3D/2DArray Load/Store across all 5
//         stages (cs_6_6, ps_6_6, ms_6_5, as_6_5, lib_6_5)
// ============================================================================

#[test]
fn entry462_getdims_rwtex_load_store_all_5_stages_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("getdims_rwtex") else {
        return;
    };

    // Known resource dimensions:
    //   StructuredBuffer<Item>   (stride 32): 5 items = 160 bytes
    //   RWStructuredBuffer<Item> (stride 32): 7 items = 224 bytes
    //   ByteAddressBuffer:                    64 bytes
    //   RWByteAddressBuffer:                  96 bytes
    //   RWTexture1D<float4>:                  8
    //   RWTexture2D<float4>:                  6 x 4
    //   RWTexture3D<float4>:                  4 x 3 x 2
    //   RWTexture2DArray<float4>:             5 x 3 x 4
    const SB_COUNT: u32 = 5;
    const SB_STRIDE: u32 = 32;
    const RWSB_COUNT: u32 = 7;
    const BAB_BYTES: u32 = 64;
    const RWBAB_BYTES: u32 = 96;
    const W1: u32 = 8;
    const W2: u32 = 6;
    const H2: u32 = 4;
    const W3: u32 = 4;
    const H3: u32 = 3;
    const D3: u32 = 2;
    const W2A: u32 = 5;
    const H2A: u32 = 3;
    const EL2A: u32 = 4;

    let init_hlsl = r#"
RWTexture1D<float4> gRw1d : register(u0);
RWTexture2D<float4> gRw2d : register(u1);
RWTexture3D<float4> gRw3d : register(u2);
RWTexture2DArray<float4> gRw2da : register(u3);

[numthreads(1, 1, 1)]
void main() {
    gRw1d[0] = float4(1.0, 2.0, 3.0, 4.0);
    gRw2d[int2(0, 0)] = float4(5.0, 6.0, 7.0, 8.0);
    gRw3d[int3(0, 0, 1)] = float4(9.0, 10.0, 11.0, 12.0);
    gRw2da[int3(0, 0, 2)] = float4(13.0, 14.0, 15.0, 16.0);
}
"#;
    let decls = r#"
struct Item {
    float4 a;
    uint4 b;
};
StructuredBuffer<Item> gSb : register(t0);
RWStructuredBuffer<Item> gRwsb : register(u0);
ByteAddressBuffer gBab : register(t1);
RWByteAddressBuffer gRwbab : register(u1);
RWTexture1D<float4> gRw1d : register(u2);
RWTexture2D<float4> gRw2d : register(u3);
RWTexture3D<float4> gRw3d : register(u4);
RWTexture2DArray<float4> gRw2da : register(u5);

void run_check(uint stage_tag) {
    uint sbN, sbS, rwsbN, rwsbS;
    gSb.GetDimensions(sbN, sbS);
    gRwsb.GetDimensions(rwsbN, rwsbS);
    uint babBytes, rwbabBytes;
    gBab.GetDimensions(babBytes);
    gRwbab.GetDimensions(rwbabBytes);

    uint w1, w2, h2, w3, h3, d3, w2a, h2a, el2a;
    gRw1d.GetDimensions(w1);
    gRw2d.GetDimensions(w2, h2);
    gRw3d.GetDimensions(w3, h3, d3);
    gRw2da.GetDimensions(w2a, h2a, el2a);

    float4 v1 = gRw1d.Load(0);
    float4 v2 = gRw2d.Load(int2(0, 0));
    float4 v3 = gRw3d.Load(int3(0, 0, 1));
    float4 v2a = gRw2da.Load(int3(0, 0, 2));

    float4 bump = float4((float)stage_tag, (float)stage_tag, (float)stage_tag, 0.0);
    gRw1d[0] = v1 + bump;
    gRw2d[int2(0, 0)] = v2 + bump;
    gRw3d[int3(0, 0, 1)] = v3 + bump;
    gRw2da[int3(0, 0, 2)] = v2a + bump;

    float4 r1 = gRw1d[0];
    float4 r2 = gRw2d[int2(0, 0)];
    float4 r3 = gRw3d[int3(0, 0, 1)];
    float4 r2a = gRw2da[int3(0, 0, 2)];

    Item it;
    it.a = r1 + r2 + r3 + r2a;
    it.b = uint4(sbN, sbS, rwsbN, rwsbS);
    gRwsb[0] = it;

    Item it2;
    it2.a = v1 + v2 + v3 + v2a;
    it2.b = uint4(babBytes, rwbabBytes, w1, (w2 << 16) | h2);
    gRwsb[1] = it2;

    gRwbab.Store4(0u, uint4(w3, h3, d3, (w2a << 16) | (h2a << 8) | el2a));
    gRwbab.Store(16u, stage_tag);
}
"#;

    let (init_spv, init_b) = compile_hlsl_stage("e462_rw_init", init_hlsl, "main", "cs_6_6", 0);
    let vs_fs_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);
    return float4(p, 0.0, 1.0);
}
"#;
    let (vs_spv, _) = compile_hlsl_stage("e462_gd_vs", vs_fs_hlsl, "main", "vs_6_0", 0);
    let ps_dummy_hlsl = "float4 main() : SV_Target0 { return float4(0, 1, 0, 1); }";
    let (ps_dummy_spv, _) = compile_hlsl_stage(
        "e462_gd_ps_dummy",
        ps_dummy_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let stages_to_run: Vec<(&str, u32)> = {
        let mut s = vec![("cs_6_6", 1), ("ps_6_6", 2)];
        if env.supports_mesh {
            s.push(("ms_6_5", 3));
            if env.supports_task {
                s.push(("as_6_5", 4));
            }
        }
        if env.supports_rt_pipeline {
            s.push(("lib_6_5", 5));
        }
        s
    };

    for (stage_name, stage_tag) in stages_to_run {
        let pso_id = 10u64 + u64::from(stage_tag);
        let res_base = u64::from(stage_tag) * 100;
        let sb_id = res_base + 1;
        let rwsb_id = res_base + 2;
        let bab_id = res_base + 3;
        let rwbab_id = res_base + 4;
        let rw1d_id = res_base + 5;
        let rw2d_id = res_base + 6;
        let rw3d_id = res_base + 7;
        let rw2da_id = res_base + 8;
        let rt_id = res_base + 9;
        let sbt_id = res_base + 10;
        let init_pso_id = res_base + 1;

        let mut resources = vec![
            buf_spec(sb_id, u64::from(SB_COUNT * SB_STRIDE), false, false),
            buf_spec(rwsb_id, u64::from(RWSB_COUNT * SB_STRIDE), true, true),
            buf_spec(bab_id, u64::from(BAB_BYTES), false, false),
            buf_spec(rwbab_id, u64::from(RWBAB_BYTES), true, true),
            tex_dim(rw1d_id, 2, W1, 1, 1, DXGI_FORMAT_R32G32B32A32_FLOAT),
            tex_dim(rw2d_id, 3, W2, H2, 1, DXGI_FORMAT_R32G32B32A32_FLOAT),
            tex_dim(rw3d_id, 4, W3, H3, D3, DXGI_FORMAT_R32G32B32A32_FLOAT),
            tex_dim(rw2da_id, 3, W2A, H2A, EL2A, DXGI_FORMAT_R32G32B32A32_FLOAT),
            tex_2d(rt_id, 2, 2, DXGI_FORMAT_R8G8B8A8_UNORM),
        ];
        let mut uploads = vec![
            (rwsb_id, vec![0u8; (RWSB_COUNT * SB_STRIDE) as usize]),
            (rwbab_id, vec![0u8; RWBAB_BYTES as usize]),
        ];
        let readbacks: Vec<(u64, usize)> = vec![
            (rwsb_id, (RWSB_COUNT * SB_STRIDE) as usize),
            (rwbab_id, RWBAB_BYTES as usize),
        ];
        let mut cmp_psos = vec![D3d12ExecComputePsoSpec {
            id: init_pso_id,
            cs_spirv: init_spv.clone(),
            bindings: convert_bindings(&init_b),
        }];
        let mut gfx_psos = Vec::new();

        let make_slots = |b: &[DxbcSpirvBinding], stages: u32| -> Vec<D3d12ExecBoundSlot> {
            vec![
                srv_buf_slot(
                    find_binding(b, DxbcBindingKind::StructuredSrv, 0),
                    sb_id,
                    u64::from(SB_COUNT * SB_STRIDE),
                    stages,
                ),
                uav_buf_slot(
                    find_binding(b, DxbcBindingKind::StructuredUav, 0),
                    rwsb_id,
                    u64::from(RWSB_COUNT * SB_STRIDE),
                    stages,
                ),
                srv_buf_slot(
                    find_binding(b, DxbcBindingKind::StructuredSrv, 1),
                    bab_id,
                    u64::from(BAB_BYTES),
                    stages,
                ),
                uav_buf_slot(
                    find_binding(b, DxbcBindingKind::StructuredUav, 1),
                    rwbab_id,
                    u64::from(RWBAB_BYTES),
                    stages,
                ),
                storage_img_slot(
                    find_binding(b, DxbcBindingKind::StorageImage, 2),
                    rw1d_id,
                    1,
                    D3D12_UAV_DIMENSION_TEXTURE1D,
                    stages,
                ),
                storage_img_slot(
                    find_binding(b, DxbcBindingKind::StorageImage, 3),
                    rw2d_id,
                    1,
                    D3D12_UAV_DIMENSION_TEXTURE2D,
                    stages,
                ),
                storage_img_slot(
                    find_binding(b, DxbcBindingKind::StorageImage, 4),
                    rw3d_id,
                    D3,
                    D3D12_UAV_DIMENSION_TEXTURE3D,
                    stages,
                ),
                storage_img_slot(
                    find_binding(b, DxbcBindingKind::StorageImage, 5),
                    rw2da_id,
                    EL2A,
                    D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                    stages,
                ),
            ]
        };

        let mut cmds = vec![D3d12ExecCommand::Dispatch {
            pso_id: init_pso_id,
            bindings: vec![
                storage_img_slot(
                    find_binding(&init_b, DxbcBindingKind::StorageImage, 0),
                    rw1d_id,
                    1,
                    D3D12_UAV_DIMENSION_TEXTURE1D,
                    SHADER_STAGE_COMPUTE_BIT,
                ),
                storage_img_slot(
                    find_binding(&init_b, DxbcBindingKind::StorageImage, 1),
                    rw2d_id,
                    1,
                    D3D12_UAV_DIMENSION_TEXTURE2D,
                    SHADER_STAGE_COMPUTE_BIT,
                ),
                storage_img_slot(
                    find_binding(&init_b, DxbcBindingKind::StorageImage, 2),
                    rw3d_id,
                    D3,
                    D3D12_UAV_DIMENSION_TEXTURE3D,
                    SHADER_STAGE_COMPUTE_BIT,
                ),
                storage_img_slot(
                    find_binding(&init_b, DxbcBindingKind::StorageImage, 3),
                    rw2da_id,
                    EL2A,
                    D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                    SHADER_STAGE_COMPUTE_BIT,
                ),
            ],
            x: 1,
            y: 1,
            z: 1,
        }];

        match stage_name {
            "cs_6_6" => {
                let src = format!(
                    "{decls}\n[numthreads(1,1,1)]\nvoid main() {{ run_check({stage_tag}u); }}"
                );
                let (spv, b) = compile_hlsl_stage("e462_gd_cs", &src, "main", "cs_6_6", 0);
                cmp_psos.push(D3d12ExecComputePsoSpec {
                    id: pso_id,
                    cs_spirv: spv,
                    bindings: convert_bindings(&b),
                });
                cmds.push(D3d12ExecCommand::Dispatch {
                    pso_id,
                    bindings: make_slots(&b, SHADER_STAGE_COMPUTE_BIT),
                    x: 1,
                    y: 1,
                    z: 1,
                });
            }
            "ps_6_6" => {
                let src = format!(
                    "{decls}\nfloat4 main(float4 pos : SV_Position) : SV_Target0 {{ if ((uint)pos.x == 0u && (uint)pos.y == 0u) {{ run_check({stage_tag}u); }} return float4(0,1,0,1); }}"
                );
                let (ps_spv, b) = compile_hlsl_stage(
                    "e462_gd_ps",
                    &src,
                    "main",
                    "ps_6_6",
                    PS_SPIRV_BINDING_OFFSET,
                );
                gfx_psos.push(base_gfx_pso(
                    pso_id,
                    vs_spv.clone(),
                    ps_spv,
                    convert_bindings(&b),
                    vec![DXGI_FORMAT_R8G8B8A8_UNORM],
                    0,
                ));
                cmds.extend([
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![rt_full(rt_id)],
                        dsv: None,
                    },
                    D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 1.0, 1.0, 0.0, 1.0]]),
                    D3d12ExecCommand::SetScissors(vec![[0, 0, 1, 1]]),
                    D3d12ExecCommand::SetTopology(4),
                    D3d12ExecCommand::DrawInstanced {
                        pso_id,
                        bindings: make_slots(&b, SHADER_STAGE_FRAGMENT_BIT),
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                ]);
            }
            "ms_6_5" => {
                let src = format!(
                    "{decls}\nstruct Vert {{ float4 pos : SV_Position; }};\n[outputtopology(\"triangle\")]\n[numthreads(1,1,1)]\nvoid main(out vertices Vert verts[3], out indices uint3 tris[1]) {{ SetMeshOutputCounts(3,1); run_check({stage_tag}u); verts[0].pos=float4(-1,-1,0,1); verts[1].pos=float4(3,-1,0,1); verts[2].pos=float4(-1,3,0,1); tris[0]=uint3(0,1,2); }}"
                );
                let (ms_spv, b) = compile_hlsl_stage("e462_gd_ms", &src, "main", "ms_6_5", 0);
                gfx_psos.push(mesh_pso(
                    pso_id,
                    None,
                    ms_spv,
                    ps_dummy_spv.clone(),
                    convert_bindings(&b),
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                ));
                cmds.extend([
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![rt_full(rt_id)],
                        dsv: None,
                    },
                    D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 1.0, 1.0, 0.0, 1.0]]),
                    D3d12ExecCommand::SetScissors(vec![[0, 0, 1, 1]]),
                    D3d12ExecCommand::DispatchMesh {
                        pso_id,
                        bindings: make_slots(&b, SHADER_STAGE_MESH_EXT | SHADER_STAGE_FRAGMENT_BIT),
                        x: 1,
                        y: 1,
                        z: 1,
                    },
                ]);
            }
            "as_6_5" => {
                let src = format!(
                    "{decls}\nstruct Payload {{ uint ok; }};\ngroupshared Payload sP;\n[numthreads(1,1,1)]\nvoid main() {{ run_check({stage_tag}u); sP.ok = 1u; DispatchMesh(1,1,1,sP); }}"
                );
                let ms_src = r#"
struct Payload { uint ok; };
struct Vert { float4 pos : SV_Position; };
[outputtopology("triangle")]
[numthreads(1,1,1)]
void main(in payload Payload p, out vertices Vert verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    float s = (p.ok == 1u) ? 1.0 : 0.0;
    verts[0].pos = float4(-s, -s, 0.0, 1.0);
    verts[1].pos = float4(3.0 * s, -s, 0.0, 1.0);
    verts[2].pos = float4(-s, 3.0 * s, 0.0, 1.0);
    tris[0] = uint3(0, 1, 2);
}
"#;
                let (as_spv, b) = compile_hlsl_stage(
                    "e462_gd_as",
                    &src,
                    "main",
                    "as_6_5",
                    AS_SPIRV_BINDING_OFFSET,
                );
                let (ms_spv, _) = compile_hlsl_stage("e462_gd_as_ms", ms_src, "main", "ms_6_5", 0);
                gfx_psos.push(mesh_pso(
                    pso_id,
                    Some(as_spv),
                    ms_spv,
                    ps_dummy_spv.clone(),
                    convert_bindings(&b),
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                ));
                cmds.extend([
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![rt_full(rt_id)],
                        dsv: None,
                    },
                    D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 1.0, 1.0, 0.0, 1.0]]),
                    D3d12ExecCommand::SetScissors(vec![[0, 0, 1, 1]]),
                    D3d12ExecCommand::DispatchMesh {
                        pso_id,
                        bindings: make_slots(
                            &b,
                            SHADER_STAGE_TASK_EXT
                                | SHADER_STAGE_MESH_EXT
                                | SHADER_STAGE_FRAGMENT_BIT,
                        ),
                        x: 1,
                        y: 1,
                        z: 1,
                    },
                ]);
            }
            "lib_6_5" => {
                let src = format!(
                    "{decls}\n[shader(\"raygeneration\")]\nvoid RayGen() {{ run_check({stage_tag}u); }}"
                );
                let (rg_spv, b) = compile_hlsl_stage("e462_gd_lib", &src, "RayGen", "lib_6_5", 0);
                let rt_spec = D3d12ExecRtPsoSpec {
                    id: 4621,
                    shaders: vec![D3d12ExecRtShaderSpec {
                        export_name: "RayGen".to_owned(),
                        stage: D3d12ExecRtShaderStage::RayGeneration,
                        spirv: rg_spv,
                        bindings: convert_bindings(&b),
                    }],
                    hit_groups: Vec::new(),
                    max_recursion_depth: 1,
                };
                let handles = env.exec.ensure_rt_pso(&rt_spec).expect("ensure gd RT PSO");
                let align = SbtAlignment::from_adapter_props(
                    env.info.rt_shader_group_handle_size,
                    env.info.rt_shader_group_handle_alignment,
                    env.info.rt_shader_group_base_alignment,
                );
                let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
                    align,
                    SbtRecord::handle_only(&handles["RayGen"]),
                    &[],
                    &[],
                    &[],
                )
                .expect("pack gd SBT");
                resources.push(buf_spec(
                    sbt_id,
                    sbt_bytes.len().max(256) as u64,
                    true,
                    false,
                ));
                uploads.push((sbt_id, sbt_bytes));
                let empty_tbl = D3d12ExecRtDispatchTableRegion::default();
                cmds.push(D3d12ExecCommand::TraceRays {
                    pso_id: 4621,
                    bindings: make_slots(&b, SHADER_STAGE_ALL_RT_KHR),
                    raygen: D3d12ExecRtDispatchTableRegion {
                        res_id: sbt_id,
                        offset: sbt_layout.raygen.offset,
                        size: sbt_layout.raygen.size,
                        stride: sbt_layout.raygen.stride,
                    },
                    miss: empty_tbl,
                    hit_group: empty_tbl,
                    callable: empty_tbl,
                    width: 1,
                    height: 1,
                    depth: 1,
                });
            }
            _ => unreachable!(),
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
            .unwrap_or_else(|e| panic!("[getdims::{stage_name}] execute_batch failed: {e}"));

        let rwsb = readback_bytes(&res, rwsb_id);
        let rwbab = readback_bytes(&res, rwbab_id);

        // Pre-store Load sum: (1+5+9+13, 2+6+10+14, 3+7+11+15, 4+8+12+16) = (28, 32, 36, 40)
        // Post-store read sum adds 4 * (tag, tag, tag, 0)
        let t = stage_tag as f32;
        check_f32_near(
            f32_at(rwsb, 0),
            28.0 + 4.0 * t,
            0.01,
            &format!("{stage_name}.post.x"),
        );
        check_f32_near(
            f32_at(rwsb, 1),
            32.0 + 4.0 * t,
            0.01,
            &format!("{stage_name}.post.y"),
        );
        check_f32_near(
            f32_at(rwsb, 2),
            36.0 + 4.0 * t,
            0.01,
            &format!("{stage_name}.post.z"),
        );
        check_f32_near(f32_at(rwsb, 3), 40.0, 0.01, &format!("{stage_name}.post.w"));

        assert_eq!(u32_at(rwsb, 4), SB_COUNT, "{stage_name} sbN");
        assert_eq!(u32_at(rwsb, 5), SB_STRIDE, "{stage_name} sbS");
        assert_eq!(u32_at(rwsb, 6), RWSB_COUNT, "{stage_name} rwsbN");
        assert_eq!(u32_at(rwsb, 7), SB_STRIDE, "{stage_name} rwsbS");

        check_f32_near(f32_at(rwsb, 8), 28.0, 0.01, &format!("{stage_name}.pre.x"));
        check_f32_near(f32_at(rwsb, 9), 32.0, 0.01, &format!("{stage_name}.pre.y"));
        check_f32_near(f32_at(rwsb, 10), 36.0, 0.01, &format!("{stage_name}.pre.z"));
        check_f32_near(f32_at(rwsb, 11), 40.0, 0.01, &format!("{stage_name}.pre.w"));

        assert_eq!(u32_at(rwsb, 12), BAB_BYTES, "{stage_name} babBytes");
        assert_eq!(u32_at(rwsb, 13), RWBAB_BYTES, "{stage_name} rwbabBytes");
        assert_eq!(u32_at(rwsb, 14), W1, "{stage_name} rw1d.w");
        assert_eq!(u32_at(rwsb, 15), (W2 << 16) | H2, "{stage_name} rw2d.wh");

        assert_eq!(u32_at(rwbab, 0), W3, "{stage_name} rw3d.w");
        assert_eq!(u32_at(rwbab, 1), H3, "{stage_name} rw3d.h");
        assert_eq!(u32_at(rwbab, 2), D3, "{stage_name} rw3d.d");
        assert_eq!(
            u32_at(rwbab, 3),
            (W2A << 16) | (H2A << 8) | EL2A,
            "{stage_name} rw2da.whel"
        );
        assert_eq!(u32_at(rwbab, 4), stage_tag, "{stage_name} stage_tag");
    }
}

// ============================================================================
// Test 3: Binary DXIL as_6_5 + ms_6_5 with derived GEP payload, multi-row
//         vertex/primitive outputs, SV_PrimitiveID, PerPrimitiveEXT, and
//         SV_CullPrimitive (semKind=30)
// ============================================================================

fn build_dxil_as_6_5_gep_payload() -> Vec<u32> {
    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    let mut aw = BitcodeWriter::new();
    let bi = aw.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    aw.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    aw.end_subblock(2, bi);

    let mb = aw.enter_subblock(2, MODULE_BLOCK_ID, 4);
    aw.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types: 0:void, 1:f32, 2:i32, 3:Payload{i32,f32}, 4:Payload addrspace(3)*,
    // 5:()->void, 6:(i32,i32,i32,i32,Payload*)->void, 7:i32 addrspace(3)*, 8:f32 addrspace(3)*
    let tb = aw.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    aw.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[9]);
    aw.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    aw.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    aw.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    write_str_rec(&mut aw, 4, TYPE_CODE_STRUCT_NAME, "struct.Payload");
    aw.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 1]); // 3
    aw.write_unabbrev(4, TYPE_CODE_POINTER, &[3, 3]); // 4
    aw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 5
    aw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 2, 4]); // 6
    aw.write_unabbrev(4, TYPE_CODE_POINTER, &[2, 3]); // 7
    aw.write_unabbrev(4, TYPE_CODE_POINTER, &[1, 3]); // 8
    aw.end_subblock(4, tb);

    aw.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[4, 0, 0]); // 0: @payload
    aw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 0, 0]); // 1: main
    aw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 2: dispatchMesh

    let mcb = aw.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    aw.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 3: 0
    aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 4: 1
    aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 5: 2
    aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 6: 5
    aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 7: 6
    aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(8)]); // 8: 8
    aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(10)]); // 9: 10
    aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(32)]); // 10: 32
    aw.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // f32
    aw.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.5f32.to_bits())]); // 11: 0.5f
    aw.end_subblock(4, mcb);

    let st = aw.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [(1u64, "main"), (2, "dx.op.dispatchMesh.struct.Payload")] {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w_vst(&mut aw, &ops);
    }
    aw.end_subblock(4, st);

    let mdb = aw.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut aw, 4, METADATA_STRING, "as"); // 0
    aw.write_unabbrev(4, METADATA_VALUE, &[2, 7]); // 1: 6
    aw.write_unabbrev(4, METADATA_VALUE, &[2, 6]); // 2: 5
    aw.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // 3
    write_str_rec(&mut aw, 4, METADATA_NAME, "dx.shaderModel");
    aw.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    aw.write_unabbrev(4, METADATA_VALUE, &[2, 4]); // 4: 1
    aw.write_unabbrev(4, METADATA_VALUE, &[2, 8]); // 5: 8 (payloadSize)
    aw.write_unabbrev(4, METADATA_VALUE, &[2, 9]); // 6: 10 (AS state tag)
    aw.write_unabbrev(4, METADATA_VALUE, &[2, 10]); // 7: 32
    aw.write_unabbrev(4, METADATA_NODE, &[8, 5, 5]); // 8: {32,1,1}
    aw.write_unabbrev(4, METADATA_NODE, &[9, 6]); // 9: as_state
    aw.write_unabbrev(4, METADATA_NODE, &[7, 10]); // 10
    aw.write_unabbrev(4, METADATA_VALUE, &[5, 1]); // 11: main
    write_str_rec(&mut aw, 4, METADATA_STRING, "main"); // 12
    aw.write_unabbrev(4, METADATA_NODE, &[12, 13, 0, 0, 11]); // 13
    write_str_rec(&mut aw, 4, METADATA_NAME, "dx.entryPoints");
    aw.write_unabbrev(4, METADATA_NAMED_NODE, &[13]);
    aw.end_subblock(4, mdb);

    let fb = aw.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    aw.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = aw.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    aw.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    aw.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_DISPATCH_MESH))],
    ); // 12
    aw.end_subblock(4, fcb);

    // 13: gep @payload, 0, 0 (derived field pointer!)
    aw.write_unabbrev(
        4,
        FUNC_CODE_INST_GEP,
        &[0, 3, rel(13, 0), rel(13, 3), rel(13, 3)],
    );
    // store i32 2, %13
    aw.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(14, 13), rel(14, 5), 0, 0]);
    // 14: gep @payload, 0, 1
    aw.write_unabbrev(
        4,
        FUNC_CODE_INST_GEP,
        &[0, 3, rel(14, 0), rel(14, 3), rel(14, 4)],
    );
    // store f32 0.5, %14
    aw.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(15, 14), rel(15, 11), 0, 0]);
    // dispatchMesh(173, 2, 1, 1, %13) -> unwraps %13 to root OpVariable!
    aw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(15, 2),
            rel(15, 12),
            rel(15, 5),
            rel(15, 4),
            rel(15, 4),
            rel(15, 13),
        ],
    );
    aw.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    aw.end_subblock(4, fb);
    aw.end_subblock(2, mb);

    let chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Amplification, 6, 5, &aw.finish());
    let dxbc = build_dxbc_container(&[(b"DXIL", chunk.as_slice())]);
    let container = parse_dxbc_container(&dxbc).expect("parse DXIL as_6_5");
    let spv = lower_dxil_container_to_spirv(&container, "main", WaveTarget::Wave32, None)
        .expect("lower binary DXIL as_6_5");
    let opt = check_dxil_opt_roundtrip(&spv.spirv.words, "e462_dxil_as_6_5");

    let insts = iter_spv(&opt);
    let root_vars: BTreeSet<u32> = insts
        .iter()
        .filter(|(op, ops)| {
            *op == OP_VARIABLE && ops.get(2) == Some(&SC_TASK_PAYLOAD_WORKGROUP_EXT)
        })
        .map(|(_, ops)| ops[1])
        .collect();
    let emit_payload = insts
        .iter()
        .find_map(|(op, ops)| (*op == OP_EMIT_MESH_TASKS_EXT).then(|| ops[3]))
        .expect("missing OpEmitMeshTasksEXT in as_6_5");
    assert!(
        root_vars.contains(&emit_payload),
        "OpEmitMeshTasksEXT payload {emit_payload} must be root OpVariable in {root_vars:?}"
    );
    opt
}

fn w_vst(w: &mut BitcodeWriter, ops: &[u64]) {
    w.write_unabbrev(4, VST_CODE_ENTRY, ops);
}

fn build_dxil_ms_6_5_multirow_cull() -> Vec<u32> {
    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    // Binary SM 6.5 DXIL Mesh Shader:
    //   - Reads Payload { i32 tag, f32 scale } via dx.op.getMeshPayload
    //   - Reads groupId.x (0 = left half, 1 = right half)
    //   - Emits 6 vertices and 2 triangles per group:
    //       prim 0: unculled (left outer strip for gx=0, right outer strip for gx=1)
    //       prim 1: CULLED via DXIL semKind=30 ("CUSTOMCULL" = true) covering inner strip!
    //   - Multi-row vertex output TEXCOORD (startRow=1, rows=2 -> locs 1, 2)
    //   - Multi-row prim output PRIMDATA (startRow=1, rows=2 -> collides, relocated to 3, 4)
    //   - SV_PrimitiveID (semKind=10 -> BuiltIn PrimitiveId + PerPrimitiveEXT)
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types:
    //  0: void
    //  1: f32
    //  2: i32
    //  3: i1
    //  4: i8
    //  5: struct.Payload { i32, f32 }
    //  6: Payload addrspace(3)*
    //  7: ()->void
    //  8: (i32,i32,i32)->void (setMeshOutputCounts)
    //  9: (i32,i32,i32,i32,i32)->void (emitIndices)
    // 10: (i32,i32,i32,i8,f32,i32)->void (store*Output.f32)
    // 11: (i32,i32,i32,i8,i1,i32)->void (storePrimitiveOutput.i1)
    // 12: (i32,i32,i32,i8,i32,i32)->void (storePrimitiveOutput.i32)
    // 13: (i32)->Payload* (getMeshPayload)
    // 14: (i32,i32)->i32 (groupId)
    // 15: f32 addrspace(3)*
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[16]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.Payload");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 1]); // 5
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[5, 3]); // 6
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2]); // 8
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 2, 2]); // 9
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 4, 1, 2]); // 10
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 4, 3, 2]); // 11
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 4, 2, 2]); // 12
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2]); // 13
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2]); // 14
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[1, 3]); // 15
    w.end_subblock(4, tb);

    // Functions 0..=8
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 1: setMeshOutputCounts
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 2: emitIndices
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 3: storeVertexOutput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 4: storePrimitiveOutput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 5: storePrimitiveOutput.i1
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 6: storePrimitiveOutput.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 7: getMeshPayload
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 8: groupId

    // Module constants (values 9..=37)
    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    let i32_consts: [i64; 14] = [
        0,  // 9
        1,  // 10
        2,  // 11
        3,  // 12
        4,  // 13
        5,  // 14
        6,  // 15
        9,  // 16: F32 / MS tag
        10, // 17: PrimitiveID semKind
        30, // 18: CullPrimitive semKind
        32, // 19
        16, // 20
        8,  // 21: payloadSize
        7,  // 22: primId base 0 = 7
    ];
    for c in i32_consts {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(c)]);
    }
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(19)]); // 23: primId base 1 = 19
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 24: col 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 25: col 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 26: col 2
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 27: col 3
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 28: false
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 29: true
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // f32
    let f32_consts: [f32; 9] = [
        -1.0,  // 30
        -0.5,  // 31
        -0.45, // 32
        -0.05, // 33
        0.05,  // 34
        0.45,  // 35
        0.5,   // 36
        1.0,   // 37
        0.0,   // 38
    ];
    for f in f32_consts {
        w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(f.to_bits())]);
    }
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(3.0f32.to_bits())]); // 39: 3.0
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.25f32.to_bits())]); // 40: 0.25
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.75f32.to_bits())]); // 41: 0.75
    w.end_subblock(4, mcb);

    let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0u64, "main"),
        (1, "dx.op.setMeshOutputCounts"),
        (2, "dx.op.emitIndices"),
        (3, "dx.op.storeVertexOutput.f32"),
        (4, "dx.op.storePrimitiveOutput.f32"),
        (5, "dx.op.storePrimitiveOutput.i1"),
        (6, "dx.op.storePrimitiveOutput.i32"),
        (7, "dx.op.getMeshPayload.struct.Payload"),
        (8, "dx.op.groupId.i32"),
    ] {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w_vst(&mut w, &ops);
    }
    w.end_subblock(4, st);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "ms"); // 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, 15]); // 1: i32 6
    w.write_unabbrev(4, METADATA_VALUE, &[2, 14]); // 2: i32 5
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // 3: !{!"ms", 6, 5}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);

    w.write_unabbrev(4, METADATA_VALUE, &[2, 9]); // 4: 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, 10]); // 5: 1
    w.write_unabbrev(4, METADATA_VALUE, &[2, 11]); // 6: 2
    w.write_unabbrev(4, METADATA_VALUE, &[2, 12]); // 7: 3
    w.write_unabbrev(4, METADATA_VALUE, &[2, 13]); // 8: 4
    w.write_unabbrev(4, METADATA_VALUE, &[2, 16]); // 9: 9 (F32 / MS tag)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 17]); // 10: 10 (PrimitiveID semKind)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 18]); // 11: 30 (CullPrimitive semKind)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 19]); // 12: 32
    w.write_unabbrev(4, METADATA_VALUE, &[2, 20]); // 13: 16
    w.write_unabbrev(4, METADATA_VALUE, &[2, 14]); // 14: 5 (U32)
    w.write_unabbrev(4, METADATA_NODE, &[5]); // 15: !{i32 0}
    write_str_rec(&mut w, 4, METADATA_STRING, "SV_Position"); // 16
    write_str_rec(&mut w, 4, METADATA_STRING, "TEXCOORD"); // 17
    write_str_rec(&mut w, 4, METADATA_STRING, "PRIMDATA"); // 18
    write_str_rec(&mut w, 4, METADATA_STRING, "CUSTOMCULL"); // 19
    write_str_rec(&mut w, 4, METADATA_STRING, "SV_PrimitiveID"); // 20

    // sig 0: SV_Position (semKind=3, startRow=0, rows=1, cols=4)
    w.write_unabbrev(4, METADATA_NODE, &[5, 17, 10, 8, 16, 6, 6, 9, 5, 5, 0]); // 21
                                                                               // sig 1: TEXCOORD (semKind=0, startRow=1, rows=2 -> locs 1,2, cols=4)
    w.write_unabbrev(4, METADATA_NODE, &[6, 18, 10, 5, 16, 6, 7, 9, 6, 5, 0]); // 22
    w.write_unabbrev(4, METADATA_NODE, &[22, 23]); // 23: vert outputs

    // sig 0: PRIMDATA (semKind=0, startRow=1, rows=2 -> collides -> relocated to locs 3,4)
    w.write_unabbrev(4, METADATA_NODE, &[5, 19, 10, 5, 16, 6, 7, 9, 6, 5, 0]); // 24
                                                                               // sig 1: CUSTOMCULL (semKind=30 -> D3D_NAME_CULLPRIMITIVE=25)
    w.write_unabbrev(4, METADATA_NODE, &[6, 20, 6, 12, 16, 6, 6, 6, 8, 5, 0]); // 25
                                                                               // sig 2: SV_PrimitiveID (semKind=10 -> D3D_NAME_PRIMITIVE_ID=7)
    w.write_unabbrev(4, METADATA_NODE, &[7, 21, 15, 11, 16, 6, 6, 6, 9, 5, 0]); // 26
    w.write_unabbrev(4, METADATA_NODE, &[25, 26, 27]); // 27: prim outputs

    w.write_unabbrev(4, METADATA_VALUE, &[2, 21]); // 28: payloadSize = 8
    w.write_unabbrev(4, METADATA_NODE, &[0, 24, 28]); // 29: sigs
    w.write_unabbrev(4, METADATA_NODE, &[13, 6, 6]); // 30: numthreads (32,1,1)
    w.write_unabbrev(4, METADATA_NODE, &[31, 13, 14, 7, 29]); // 31: ms_state (maxV=32, maxP=16, tri=2, payload=8)
    w.write_unabbrev(4, METADATA_NODE, &[10, 32]); // 32: !{9, ms_state}
    w.write_unabbrev(4, METADATA_VALUE, &[7, 0]); // 33: fn main
    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // 34
    w.write_unabbrev(4, METADATA_NODE, &[34, 35, 30, 0, 33]); // 35: ep
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[35]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_SET_MESH_OUTPUT_COUNTS))],
    ); // 42
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_EMIT_INDICES))],
    ); // 43
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_STORE_VERTEX_OUTPUT))],
    ); // 44
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_STORE_PRIMITIVE_OUTPUT))],
    ); // 45
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_GET_MESH_PAYLOAD))],
    ); // 46
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_GROUP_ID))],
    ); // 47
    w.end_subblock(4, fcb);

    let mut nv = 48usize;
    // 48: %p = getMeshPayload(170)
    let v_payload = nv;
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(nv, 7), rel(nv, 46)]);
    nv += 1;
    // 49: %pscale_ptr = gep %p, 0, 1
    let v_pscale_ptr = nv;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_GEP,
        &[0, 5, rel(nv, v_payload), rel(nv, 9), rel(nv, 10)],
    );
    nv += 1;
    // 50: %pscale = load f32, %pscale_ptr
    let v_pscale = nv;
    w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(nv, v_pscale_ptr), 1, 0, 0]);
    nv += 1;
    // 51: %gx = groupId(94, 0)
    let v_gx = nv;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(nv, 8), rel(nv, 47), rel(nv, 9)],
    );
    nv += 1;
    // 52: %is_g0 = icmp eq %gx, 0 (pred=32 = ICMP_EQ)
    let v_is_g0 = nv;
    w.write_unabbrev(4, FUNC_CODE_INST_CMP2, &[rel(nv, v_gx), rel(nv, 9), 32]);
    nv += 1;

    let emit_select = |w: &mut BitcodeWriter, nv: &mut usize, a_id: usize, b_id: usize| -> usize {
        let out = *nv;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_VSELECT,
            &[rel(*nv, a_id), rel(*nv, b_id), rel(*nv, v_is_g0)],
        );
        *nv += 1;
        out
    };

    // Unculled triangle x coordinates:
    //   g0 (left outer):  [-1.0, -0.5]
    //   g1 (right outer): [ 0.5,  1.0]
    let x0_a = emit_select(&mut w, &mut nv, 30, 36); // -1.0 : 0.5
    let x0_b = emit_select(&mut w, &mut nv, 31, 37); // -0.5 : 1.0
                                                     // Culled triangle x coordinates:
                                                     //   g0 (mid-left):    [-0.45, -0.05]
                                                     //   g1 (mid-right):   [ 0.05,  0.45]
    let x1_a = emit_select(&mut w, &mut nv, 32, 34); // -0.45 : 0.05
    let x1_b = emit_select(&mut w, &mut nv, 33, 35); // -0.05 : 0.45
                                                     // Per-group vert row 1 x (red): 0.25 (g0) vs 0.75 (g1)
    let vrow1_r = emit_select(&mut w, &mut nv, 40, 41);
    // Per-group prim row 1 x (green): 0.75 (g0) vs 0.25 (g1)
    let prow1_g = emit_select(&mut w, &mut nv, 41, 40);
    // Per-group SV_PrimitiveID: 7 (g0) vs 19 (g1)
    let prim0_pid = emit_select(&mut w, &mut nv, 22, 23);

    // setMeshOutputCounts(168, 6, 2)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(nv, 1), rel(nv, 42), rel(nv, 15), rel(nv, 11)],
    );
    // emitIndices(169, 0, 0, 1, 2)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(nv, 2),
            rel(nv, 43),
            rel(nv, 9),
            rel(nv, 9),
            rel(nv, 10),
            rel(nv, 11),
        ],
    );
    // emitIndices(169, 1, 3, 4, 5)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(nv, 2),
            rel(nv, 43),
            rel(nv, 10),
            rel(nv, 12),
            rel(nv, 13),
            rel(nv, 14),
        ],
    );

    let store_vert_f32 =
        |w: &mut BitcodeWriter, sig: usize, row: usize, col: usize, val: usize, vtx: usize| {
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(nv, 3),
                    rel(nv, 44),
                    rel(nv, sig),
                    rel(nv, row),
                    rel(nv, col),
                    rel(nv, val),
                    rel(nv, vtx),
                ],
            );
        };

    // Oversized strip triangles: left/right edges cover all rows at mid-y=0
    let store_pos = |w: &mut BitcodeWriter, vtx: usize, x_id: usize, y_id: usize| {
        store_vert_f32(w, 9, 9, 24, x_id, vtx);
        store_vert_f32(w, 9, 9, 25, y_id, vtx);
        store_vert_f32(w, 9, 9, 26, 38, vtx); // z = 0.0
        store_vert_f32(w, 9, 9, 27, 37, vtx); // w = 1.0
    };
    // Oversized strip triangles: left/right edges cover all rows at mid-y=0
    store_pos(&mut w, 9, x0_a, 30);
    store_pos(&mut w, 10, x0_b, 30);
    store_pos(&mut w, 11, x0_a, 39);
    store_pos(&mut w, 12, x1_a, 30);
    store_pos(&mut w, 13, x1_b, 30);
    store_pos(&mut w, 14, x1_a, 39);

    // Multi-row vertex output TEXCOORD (sig=1, row=1 -> Location 2): r=vrow1_r, g=0, b=pscale, a=1
    for vtx in [9usize, 10, 11, 12, 13, 14] {
        store_vert_f32(&mut w, 10, 10, 24, vrow1_r, vtx);
        store_vert_f32(&mut w, 10, 10, 25, 38, vtx);
        store_vert_f32(&mut w, 10, 10, 26, v_pscale, vtx);
        store_vert_f32(&mut w, 10, 10, 27, 37, vtx);
    }

    // Multi-row prim output PRIMDATA (sig=0, row=1 -> relocated Location 4, PerPrimitiveEXT):
    for (pidx, gval) in [(9usize, prow1_g), (10, 37)] {
        for (col, val) in [(24usize, 38usize), (25, gval), (26, 38), (27, 37)] {
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(nv, 4),
                    rel(nv, 45),
                    rel(nv, 9),
                    rel(nv, 10),
                    rel(nv, col),
                    rel(nv, val),
                    rel(nv, pidx),
                ],
            );
        }
    }

    // CUSTOMCULL (sig=1, semKind=30 -> CullPrimitiveEXT): prim 0 = false (28), prim 1 = true (29)
    for (pidx, cull_val) in [(9usize, 28usize), (10, 29)] {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(nv, 5),
                rel(nv, 45),
                rel(nv, 10),
                rel(nv, 9),
                rel(nv, 24),
                rel(nv, cull_val),
                rel(nv, pidx),
            ],
        );
    }

    // SV_PrimitiveID (sig=2, semKind=10 -> PrimitiveId): prim 0 = 7 or 19, prim 1 = 23
    for (pidx, pid_val) in [(9usize, prim0_pid), (10, 23)] {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(nv, 6),
                rel(nv, 45),
                rel(nv, 11),
                rel(nv, 9),
                rel(nv, 24),
                rel(nv, pid_val),
                rel(nv, pidx),
            ],
        );
    }

    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Mesh, 6, 5, &w.finish());
    let dxbc = build_dxbc_container(&[(b"DXIL", chunk.as_slice())]);
    let container = parse_dxbc_container(&dxbc).expect("parse DXIL ms_6_5");
    let spv = lower_dxil_container_to_spirv(&container, "main", WaveTarget::Wave32, None)
        .expect("lower binary DXIL ms_6_5");
    let opt = check_dxil_opt_roundtrip(&spv.spirv.words, "e462_dxil_ms_6_5");

    let insts = iter_spv(&opt);
    assert!(insts.iter().any(|(op, _)| *op == OP_SET_MESH_OUTPUTS_EXT));
    let cull_var = insts
        .iter()
        .find_map(|(op, ops)| {
            (*op == OP_DECORATE
                && ops.get(1) == Some(&DEC_BUILTIN)
                && ops.get(2) == Some(&BUILTIN_CULL_PRIMITIVE_EXT))
            .then(|| ops[0])
        })
        .expect("missing CullPrimitiveEXT");
    assert!(insts.iter().any(|(op, ops)| *op == OP_DECORATE
        && ops.first() == Some(&cull_var)
        && ops.get(1) == Some(&DEC_PER_PRIMITIVE_EXT)));
    let pid_var = insts
        .iter()
        .find_map(|(op, ops)| {
            (*op == OP_DECORATE
                && ops.get(1) == Some(&DEC_BUILTIN)
                && ops.get(2) == Some(&BUILTIN_PRIMITIVE_ID))
            .then(|| ops[0])
        })
        .expect("missing PrimitiveId");
    assert!(insts.iter().any(|(op, ops)| *op == OP_DECORATE
        && ops.first() == Some(&pid_var)
        && ops.get(1) == Some(&DEC_PER_PRIMITIVE_EXT)));
    let locs: BTreeSet<u32> = insts
        .iter()
        .filter(|(op, ops)| *op == OP_DECORATE && ops.get(1) == Some(&DEC_LOCATION))
        .map(|(_, ops)| ops[2])
        .collect();
    for expected in [1u32, 2, 3, 4] {
        assert!(
            locs.contains(&expected),
            "missing location {expected} in {locs:?}"
        );
    }
    assert!(insts.iter().filter(|(op, _)| *op == OP_STORE).count() >= 6);
    opt
}

fn build_perprim_fs_spirv() -> Vec<u32> {
    // Fragment shader matching DXIL ms_6_5 outputs:
    //   Input Location 2 (vertex row 1): (vrow1_r, 0, pscale, 1)
    //   Input Location 4 PerPrimitiveEXT (prim row 1): (0, prow1_g, 0, 1)
    //   Input BuiltIn PrimitiveId Flat: u32 prim_id
    // Output Location 0: vec4(vrow1_r, prow1_g, float(prim_id)/32.0 + 0.25*pscale, 1.0)
    let mut fs = vec![0x0723_0203u32, 0x0001_0500, 0, 64, 0];
    spv_inst(&mut fs, 17, &[1]); // Shader
    spv_inst(&mut fs, 17, &[5283]); // MeshShadingEXT
    let mut ext = Vec::new();
    spv_str(&mut ext, "SPV_EXT_mesh_shader");
    spv_inst(&mut fs, 10, &ext);
    spv_inst(&mut fs, 14, &[0, 1]); // Logical GLSL450
    let mut ep = vec![4, 1]; // Fragment
    spv_str(&mut ep, "main");
    ep.extend_from_slice(&[10, 11, 12, 13]);
    spv_inst(&mut fs, 15, &ep);
    spv_inst(&mut fs, 16, &[1, 7]); // OriginUpperLeft
    spv_inst(&mut fs, 71, &[10, 30, 0]); // out Color loc 0
    spv_inst(&mut fs, 71, &[11, 30, 2]); // in vert row 1 loc 2
    spv_inst(&mut fs, 71, &[12, 30, 4]); // in prim row 1 loc 4
    spv_inst(&mut fs, 71, &[12, 5271]); // PerPrimitiveEXT
    spv_inst(&mut fs, 71, &[13, 11, 7]); // BuiltIn PrimitiveId
    spv_inst(&mut fs, 71, &[13, 14]); // Flat
    spv_inst(&mut fs, 19, &[2]); // void
    spv_inst(&mut fs, 33, &[3, 2]); // fn()
    spv_inst(&mut fs, 22, &[4, 32]); // f32
    spv_inst(&mut fs, 23, &[5, 4, 4]); // vec4
    spv_inst(&mut fs, 21, &[6, 32, 0]); // u32
    spv_inst(&mut fs, 32, &[7, 3, 5]); // ptr Output vec4
    spv_inst(&mut fs, 32, &[8, 1, 5]); // ptr Input vec4
    spv_inst(&mut fs, 32, &[9, 1, 6]); // ptr Input u32
    spv_inst(&mut fs, 59, &[7, 10, 3]); // outColor
    spv_inst(&mut fs, 59, &[8, 11, 1]); // inV2
    spv_inst(&mut fs, 59, &[8, 12, 1]); // inP4
    spv_inst(&mut fs, 59, &[9, 13, 1]); // inPid
    spv_inst(&mut fs, 43, &[4, 14, 1.0f32.to_bits()]);
    spv_inst(&mut fs, 43, &[4, 15, (1.0f32 / 32.0).to_bits()]);
    spv_inst(&mut fs, 43, &[4, 16, 0.25f32.to_bits()]);
    spv_inst(&mut fs, 54, &[2, 1, 0, 3]); // OpFunction
    spv_inst(&mut fs, 248, &[20]); // OpLabel
    spv_inst(&mut fs, 61, &[5, 21, 11]); // v2 = load inV2
    spv_inst(&mut fs, 61, &[5, 22, 12]); // p4 = load inP4
    spv_inst(&mut fs, 61, &[6, 23, 13]); // pid = load inPid
    spv_inst(&mut fs, 81, &[4, 24, 21, 0]); // r = v2.x
    spv_inst(&mut fs, 81, &[4, 25, 22, 1]); // g = p4.y
    spv_inst(&mut fs, 81, &[4, 26, 21, 2]); // pscale = v2.z
    spv_inst(&mut fs, 112, &[4, 27, 23]); // pid_f = ConvertUToF(pid)
    spv_inst(&mut fs, 133, &[4, 28, 27, 15]); // pid_f * (1/32)
    spv_inst(&mut fs, 133, &[4, 29, 26, 16]); // pscale * 0.25
    spv_inst(&mut fs, 129, &[4, 30, 28, 29]); // b = pid_f/32 + pscale*0.25
    spv_inst(&mut fs, 80, &[5, 31, 24, 25, 30, 14]); // out = vec4(r, g, b, 1)
    spv_inst(&mut fs, 62, &[10, 31]); // store outColor
    spv_inst(&mut fs, 253, &[]); // OpReturn
    spv_inst(&mut fs, 56, &[]); // OpFunctionEnd
    validate_spirv(&fs).expect("validate perprim FS SPIR-V");
    fs
}

#[test]
fn entry462_dxil_as_ms_multirow_primid_cull_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("dxil_mesh_cull") else {
        return;
    };
    if !(env.supports_mesh && env.supports_task) {
        eprintln!("[entry462::dxil_mesh_cull] SKIP: mesh+task unsupported");
        return;
    }

    let as_spv = build_dxil_as_6_5_gep_payload();
    let ms_spv = build_dxil_ms_6_5_multirow_cull();
    let fs_spv = build_perprim_fs_spirv();

    const RT_ID: u64 = 300;
    const RB_ID: u64 = 301;
    let w = 32u32;
    let h = 16u32;
    let pitch = align_up(w * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let clear = [10u8, 20u8, 30u8, 255u8];

    let resources = vec![
        tex_2d(RT_ID, w, h, DXGI_FORMAT_R8G8B8A8_UNORM),
        buf_spec(RB_ID, u64::from(pitch * h), false, true),
    ];
    let gfx_psos = vec![mesh_pso(
        300,
        Some(as_spv),
        ms_spv,
        fs_spv,
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    )];
    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [
                f32::from(clear[0]) / 255.0,
                f32::from(clear[1]) / 255.0,
                f32::from(clear[2]) / 255.0,
                1.0,
            ],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![rt_full(RT_ID)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        D3d12ExecCommand::DispatchMesh {
            pso_id: 300,
            bindings: Vec::new(),
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_ID,
            dst_offset: 0,
            row_pitch: pitch,
            width: w,
            height: h,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];
    let res = env
        .exec
        .execute_batch(
            &resources,
            &[],
            &[(RB_ID, (pitch * h) as usize)],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("entry462_dxil_as_ms_multirow_primid_cull_gpu_e2e batch");

    let px = readback_bytes(&res, RB_ID);
    // Expected left unculled (gx=0):
    //   r = 0.25 -> 64, g = 0.75 -> 191, b = 7/32 + 0.5*0.25 = 0.34375 -> 88
    // Expected right unculled (gx=1):
    //   r = 0.75 -> 191, g = 0.25 -> 64, b = 19/32 + 0.5*0.25 = 0.71875 -> 183
    let left_exp = [64u8, 191, 88, 255];
    let right_exp = [191u8, 64, 183, 255];
    // Sample clearly inside left outer strip (x=2, y=13) and right outer strip (x=25, y=13)
    // Wait: both D3D and Vulkan cover x=1..4 at y=13 (y_ndc ~ -0.625) and y=2 (y_ndc ~ +0.75).
    // Find actual hit pixels inside x in [0..7] and x in [24..31] and assert ZERO hit pixels in x in [9..22].
    let mut left_hits = 0usize;
    let mut right_hits = 0usize;
    let mut mid_hits = 0usize;
    for y in 0..h {
        for x in 0..w {
            let p = pixel_rgba8(px, pitch, x, y);
            let is_clear = p.iter().zip(clear.iter()).all(|(a, b)| a.abs_diff(*b) <= 1);
            if x <= 7 && !is_clear {
                check_rgba_near(p, left_exp, 3, &format!("left({x},{y})"));
                left_hits += 1;
            } else if (9..=22).contains(&x) && !is_clear {
                mid_hits += 1;
            } else if x >= 24 && !is_clear {
                check_rgba_near(p, right_exp, 3, &format!("right({x},{y})"));
                right_hits += 1;
            }
        }
    }
    assert!(
        left_hits >= 16,
        "expected >= 16 left unculled pixels, got {left_hits}"
    );
    assert!(
        right_hits >= 16,
        "expected >= 16 right unculled pixels, got {right_hits}"
    );
    assert_eq!(
        mid_hits, 0,
        "SV_CullPrimitive (semKind=30) must emit 0 rasterized pixels in middle strip, got {mid_hits}"
    );
}

// ============================================================================
// Test 4: Dynamic topology switching (POINTLIST, LINELIST, LINESTRIP,
//         TRIANGLELIST, TRIANGLESTRIP) + dynamic SetBlendFactor + SetStencilRef
//         + DispatchMesh + DispatchMeshIndirect in a single graphics pass
// ============================================================================

#[test]
fn entry462_dynamic_topo_blend_stencil_mesh_single_pass_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("dyn_state_single_pass") else {
        return;
    };

    // Vertex-buffer-free topology-specific VS using VertexID + a small constant buffer for distinct colors.
    let vs_topo_hlsl = r#"
cbuffer Params : register(b0) {
    float4 gColor;
    uint gMode;
    uint3 gPad;
};
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut main(uint vid : SV_VertexID) {
    VSOut o;
    o.col = gColor;
    if (gMode == 0u) {
        // POINTLIST: single point at center
        o.pos = float4(0.0, 0.0, 0.0, 1.0);
    } else if (gMode == 1u) {
        // LINELIST: horizontal line through center y=0
        float x = (vid == 0u) ? -0.9 : 0.9;
        o.pos = float4(x, 0.0, 0.0, 1.0);
    } else if (gMode == 2u) {
        // LINESTRIP: 3-vertex corner through center (0,0)
        float2 p = (vid == 0u) ? float2(-0.9, 0.0) : ((vid == 1u) ? float2(0.0, 0.0) : float2(0.9, 0.0));
        o.pos = float4(p, 0.0, 1.0);
    } else if (gMode == 3u) {
        // TRIANGLELIST: fullscreen triangle
        float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);
        o.pos = float4(p, 0.0, 1.0);
    } else {
        // TRIANGLESTRIP: fullscreen 4-vertex quad
        float2 p = float2((vid & 1u) ? 1.0 : -1.0, (vid & 2u) ? 1.0 : -1.0);
        o.pos = float4(p, 0.0, 1.0);
    }
    return o;
}
"#;
    let ps_hlsl = r#"
struct PSIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 main(PSIn input) : SV_Target0 {
    return input.col;
}
"#;
    let (vs_spv, vs_b) = compile_hlsl_stage("e462_dyn_vs", vs_topo_hlsl, "main", "vs_6_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e462_dyn_ps",
        ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let merged = merge_bindings(&[convert_bindings(&vs_b), convert_bindings(&ps_b)]);
    let cb_binding = find_binding(&vs_b, DxbcBindingKind::ConstantBuffer, 0);

    // 9 side-by-side 8x8 regions in a single 72x8 RGBA8 render target + D24S8 depth-stencil.
    //   0: POINTLIST
    //   1: LINELIST
    //   2: LINESTRIP
    //   3: TRIANGLELIST + SetBlendFactor([0.25, 0.50, 0.75, 1.0])
    //   4: TRIANGLESTRIP + SetBlendFactor([0.80, 0.20, 0.40, 1.0])
    //   5: Stencil write (ref=0x5A), then mismatch draw (ref=0x3C -> skipped), then match (ref=0x5A)
    //   6: DispatchMesh direct
    //   7: DispatchMeshIndirect (no count buffer)
    //   8: DispatchMeshIndirect (with GPU count buffer = 1)
    let tile = 8u32;
    let num_tiles = 9u32;
    let w = tile * num_tiles;
    let h = tile;
    let pitch = align_up(w * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);

    const RT_ID: u64 = 400;
    const DS_ID: u64 = 401;
    const RB_ID: u64 = 402;
    const ARG_ID: u64 = 403;
    const CNT_ID: u64 = 404;

    let mut resources = vec![
        tex_2d(RT_ID, w, h, DXGI_FORMAT_R8G8B8A8_UNORM),
        tex_2d_dsv(DS_ID, w, h, DXGI_FORMAT_D24_UNORM_S8_UINT),
        buf_spec(RB_ID, u64::from(pitch * h), false, true),
        buf_spec(ARG_ID, 256, true, false),
        buf_spec(CNT_ID, 256, true, false),
    ];
    let mut uploads = vec![
        (
            ARG_ID,
            [1u32, 1, 1, 0]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<u8>>(),
        ),
        (
            CNT_ID,
            [1u32, 0, 0, 0]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<u8>>(),
        ),
    ];
    let mut gfx_psos = Vec::new();

    // PSO 1: Plain solid draw (for POINTLIST, LINELIST, LINESTRIP)
    gfx_psos.push(base_gfx_pso(
        1,
        vs_spv.clone(),
        ps_spv.clone(),
        merged.clone(),
        vec![DXGI_FORMAT_R8G8B8A8_UNORM],
        DXGI_FORMAT_D24_UNORM_S8_UINT,
    ));

    // PSO 2: Dynamic BLEND_FACTOR * src + ZERO * dst
    let mut blend_pso = base_gfx_pso(
        2,
        vs_spv.clone(),
        ps_spv.clone(),
        merged.clone(),
        vec![DXGI_FORMAT_R8G8B8A8_UNORM],
        DXGI_FORMAT_D24_UNORM_S8_UINT,
    );
    blend_pso.blend_enable[0] = true;
    blend_pso.src_blend[0] = D3D12_BLEND_FACTOR;
    blend_pso.dst_blend[0] = D3D12_BLEND_ZERO;
    blend_pso.blend_op[0] = D3D12_BLEND_OP_ADD;
    blend_pso.src_blend_alpha[0] = D3D12_BLEND_ONE;
    blend_pso.dst_blend_alpha[0] = D3D12_BLEND_ZERO;
    blend_pso.blend_op_alpha[0] = D3D12_BLEND_OP_ADD;
    gfx_psos.push(blend_pso);

    // PSO 3: Stencil write (ALWAYS -> REPLACE with dynamic ref)
    let mut st_write = base_gfx_pso(
        3,
        vs_spv.clone(),
        ps_spv.clone(),
        merged.clone(),
        vec![DXGI_FORMAT_R8G8B8A8_UNORM],
        DXGI_FORMAT_D24_UNORM_S8_UINT,
    );
    st_write.stencil_enable = true;
    st_write.front_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_REPLACE,
        func: D3D12_CMP_ALWAYS,
    };
    st_write.back_stencil = st_write.front_stencil;
    gfx_psos.push(st_write);

    // PSO 4: Stencil test (EQUAL against dynamic ref, KEEP)
    let mut st_test = base_gfx_pso(
        4,
        vs_spv,
        ps_spv.clone(),
        merged,
        vec![DXGI_FORMAT_R8G8B8A8_UNORM],
        DXGI_FORMAT_D24_UNORM_S8_UINT,
    );
    st_test.stencil_enable = true;
    st_test.front_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_CMP_EQUAL,
    };
    st_test.back_stencil = st_test.front_stencil;
    gfx_psos.push(st_test);

    // Inline CBV helper using distinct constant buffers (ids 410..425)
    let mut next_cb_id = 410u64;
    let mut push_cb = |col: [f32; 4], mode: u32| -> Vec<D3d12ExecBoundSlot> {
        let id = next_cb_id;
        next_cb_id += 1;
        let mut words = Vec::with_capacity(8);
        for v in col {
            words.extend_from_slice(&v.to_le_bytes());
        }
        words.extend_from_slice(&mode.to_le_bytes());
        for _ in 0..3 {
            words.extend_from_slice(&0u32.to_le_bytes());
        }
        resources.push(buf_spec(id, 256, true, false));
        uploads.push((id, words));
        vec![D3d12ExecBoundSlot {
            spirv_binding: cb_binding,
            kind: 0,
            stages: SHADER_STAGE_VERTEX_BIT | SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::UniformBuffer {
                resource_id: id,
                offset: 0,
                size: 32,
            },
        }]
    };

    let cb_pt = push_cb([1.0, 0.0, 0.0, 1.0], 0);
    let cb_ll = push_cb([0.0, 1.0, 0.0, 1.0], 1);
    let cb_ls = push_cb([0.0, 0.0, 1.0, 1.0], 2);
    let cb_tl = push_cb([1.0, 1.0, 1.0, 1.0], 3);
    let cb_ts = push_cb([1.0, 1.0, 1.0, 1.0], 4);
    let cb_st_seed = push_cb([0.1, 0.1, 0.1, 1.0], 3);
    let cb_st_bad = push_cb([1.0, 0.0, 1.0, 1.0], 3); // must NOT pass stencil!
    let cb_st_ok = push_cb([0.2, 0.9, 0.8, 1.0], 3); // must pass stencil!

    let set_tile = |i: u32| -> [D3d12ExecCommand; 2] {
        let x = (i * tile) as f32;
        [
            D3d12ExecCommand::SetViewports(vec![[x, 0.0, tile as f32, h as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[
                (i * tile) as i32,
                0,
                ((i + 1) * tile) as i32,
                h as i32,
            ]]),
        ]
    };

    // Single uninterrupted graphics pass: 1 ClearRtv + 1 ClearDsv + 1 SetRenderTargets + all draws!
    let mut cmds = vec![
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
            clear_flags: 0x3, // DEPTH | STENCIL
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![rt_full(RT_ID)],
            dsv: Some(rt_full(DS_ID)),
        },
    ];

    // Tile 0: POINTLIST
    cmds.extend(set_tile(0));
    cmds.push(D3d12ExecCommand::SetTopology(1));
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: 1,
        bindings: cb_pt,
        vertex_count: 1,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });

    // Tile 1: LINELIST
    cmds.extend(set_tile(1));
    cmds.push(D3d12ExecCommand::SetTopology(2));
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: 1,
        bindings: cb_ll,
        vertex_count: 2,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });

    // Tile 2: LINESTRIP
    cmds.extend(set_tile(2));
    cmds.push(D3d12ExecCommand::SetTopology(3));
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: 1,
        bindings: cb_ls,
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });

    // Tile 3: TRIANGLELIST + dynamic SetBlendFactor([0.25, 0.50, 0.75, 1.0])
    cmds.extend(set_tile(3));
    cmds.push(D3d12ExecCommand::SetTopology(4));
    cmds.push(D3d12ExecCommand::SetBlendFactor([0.25, 0.50, 0.75, 1.0]));
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: 2,
        bindings: cb_tl,
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });

    // Tile 4: TRIANGLESTRIP + dynamic SetBlendFactor([0.80, 0.20, 0.40, 1.0])
    cmds.extend(set_tile(4));
    cmds.push(D3d12ExecCommand::SetTopology(5));
    cmds.push(D3d12ExecCommand::SetBlendFactor([0.80, 0.20, 0.40, 1.0]));
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: 2,
        bindings: cb_ts,
        vertex_count: 4,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });

    // Tile 5: Stencil write 0x5A -> test EQUAL 0x5A (pass) -> test EQUAL 0x3C (fail, must NOT overwrite!)
    cmds.extend(set_tile(5));
    cmds.push(D3d12ExecCommand::SetTopology(4));
    cmds.push(D3d12ExecCommand::SetStencilRef(0x5A));
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: 3,
        bindings: cb_st_seed,
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: 4,
        bindings: cb_st_ok,
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    cmds.push(D3d12ExecCommand::SetStencilRef(0x3C));
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: 4,
        bindings: cb_st_bad,
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });

    // Tiles 6, 7, 8: DispatchMesh direct + DispatchMeshIndirect + DispatchMeshIndirect(count)
    if env.supports_mesh {
        let ms_hlsl = r#"
cbuffer MeshCol : register(b0) {
    float4 gCol;
};
struct Vert {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(out vertices Vert verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    verts[0].pos = float4(-1.0, -1.0, 0.0, 1.0); verts[0].col = gCol;
    verts[1].pos = float4( 3.0, -1.0, 0.0, 1.0); verts[1].col = gCol;
    verts[2].pos = float4(-1.0,  3.0, 0.0, 1.0); verts[2].col = gCol;
    tris[0] = uint3(0, 1, 2);
}
"#;
        let (ms_spv, ms_b) = compile_hlsl_stage("e462_dyn_ms", ms_hlsl, "main", "ms_6_5", 0);
        let ms_merged = merge_bindings(&[convert_bindings(&ms_b), convert_bindings(&ps_b)]);
        let mut mp = mesh_pso(
            5,
            None,
            ms_spv,
            ps_spv,
            ms_merged,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        mp.dsv_format = DXGI_FORMAT_D24_UNORM_S8_UINT;
        gfx_psos.push(mp);

        let ms_cb_binding = find_binding_opt(&ms_b, DxbcBindingKind::ConstantBuffer, 0)
            .expect("mesh cbuffer binding");
        let mut push_mcb = |col: [f32; 4]| -> Vec<D3d12ExecBoundSlot> {
            let id = next_cb_id;
            next_cb_id += 1;
            let bytes: Vec<u8> = col.into_iter().flat_map(f32::to_le_bytes).collect();
            resources.push(buf_spec(id, 256, true, false));
            uploads.push((id, bytes));
            vec![D3d12ExecBoundSlot {
                spirv_binding: ms_cb_binding,
                kind: 0,
                stages: SHADER_STAGE_MESH_EXT | SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: id,
                    offset: 0,
                    size: 16,
                },
            }]
        };
        let mcb_dir = push_mcb([0.9, 0.6, 0.1, 1.0]);
        let mcb_ind = push_mcb([0.4, 0.2, 0.9, 1.0]);
        let mcb_cnt = push_mcb([0.2, 0.8, 0.3, 1.0]);

        cmds.extend(set_tile(6));
        cmds.push(D3d12ExecCommand::DispatchMesh {
            pso_id: 5,
            bindings: mcb_dir,
            x: 1,
            y: 1,
            z: 1,
        });

        cmds.extend(set_tile(7));
        cmds.push(D3d12ExecCommand::DispatchMeshIndirect {
            pso_id: 5,
            bindings: mcb_ind,
            arg_buf_id: ARG_ID,
            arg_offset: 0,
            count_buf_id: None,
            count_offset: 0,
            draw_count: 1,
            stride: 12,
        });

        cmds.extend(set_tile(8));
        cmds.push(D3d12ExecCommand::DispatchMeshIndirect {
            pso_id: 5,
            bindings: mcb_cnt,
            arg_buf_id: ARG_ID,
            arg_offset: 0,
            count_buf_id: Some(CNT_ID),
            count_offset: 0,
            draw_count: 1,
            stride: 12,
        });
    }

    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RB_ID,
        dst_offset: 0,
        row_pitch: pitch,
        width: w,
        height: h,
        src_tex_id: RT_ID,
        src_mip: 0,
        src_array_slice: 0,
    });

    let upload_refs: Vec<(u64, &[u8])> =
        uploads.iter().map(|(id, b)| (*id, b.as_slice())).collect();
    let res = env
        .exec
        .execute_batch(
            &resources,
            &upload_refs,
            &[(RB_ID, (pitch * h) as usize)],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("entry462_dynamic_topo_blend_stencil_mesh_single_pass_gpu_e2e batch");

    let px = readback_bytes(&res, RB_ID);
    let count_tile_hits = |t: u32, exp: [u8; 4], tol: u8| -> usize {
        let mut hits = 0usize;
        for y in 0..h {
            for x in (t * tile)..((t + 1) * tile) {
                let p = pixel_rgba8(px, pitch, x, y);
                if p.iter().zip(exp.iter()).all(|(a, b)| a.abs_diff(*b) <= tol) {
                    hits += 1;
                }
            }
        }
        hits
    };

    // Tile 0: POINTLIST (red)
    assert!(
        count_tile_hits(0, [255, 0, 0, 255], 4) >= 1,
        "POINTLIST tile 0 must rasterize >= 1 red pixel"
    );
    // Tile 1: LINELIST (green)
    assert!(
        count_tile_hits(1, [0, 255, 0, 255], 4) >= 4,
        "LINELIST tile 1 must rasterize >= 4 green pixels"
    );
    // Tile 2: LINESTRIP (blue)
    assert!(
        count_tile_hits(2, [0, 0, 255, 255], 4) >= 4,
        "LINESTRIP tile 2 must rasterize >= 4 blue pixels"
    );
    // Tile 3: TRIANGLELIST + BlendFactor [0.25, 0.50, 0.75, 1.0]
    check_rgba_near(
        pixel_rgba8(px, pitch, 3 * tile + 4, 4),
        [64, 128, 191, 255],
        3,
        "tile3_trilist_blend1",
    );
    // Tile 4: TRIANGLESTRIP + BlendFactor [0.80, 0.20, 0.40, 1.0]
    check_rgba_near(
        pixel_rgba8(px, pitch, 4 * tile + 4, 4),
        [204, 51, 102, 255],
        3,
        "tile4_tristrip_blend2",
    );
    // Tile 5: Stencil pass (0x5A -> teal) must survive mismatch (0x3C -> magenta)
    check_rgba_near(
        pixel_rgba8(px, pitch, 5 * tile + 4, 4),
        [51, 230, 204, 255],
        3,
        "tile5_stencil_ref",
    );
    if env.supports_mesh {
        check_rgba_near(
            pixel_rgba8(px, pitch, 6 * tile + 4, 4),
            [230, 153, 26, 255],
            3,
            "tile6_dispatch_mesh",
        );
        check_rgba_near(
            pixel_rgba8(px, pitch, 7 * tile + 4, 4),
            [102, 51, 230, 255],
            3,
            "tile7_dispatch_mesh_indirect",
        );
        check_rgba_near(
            pixel_rgba8(px, pitch, 8 * tile + 4, 4),
            [51, 204, 77, 255],
            3,
            "tile8_dispatch_mesh_indirect_count",
        );
    }
}
