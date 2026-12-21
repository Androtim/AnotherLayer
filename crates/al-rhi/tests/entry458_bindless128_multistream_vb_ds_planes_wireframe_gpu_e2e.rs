//! Entry #458: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E suite covering:
//! 1. Large bindless descriptor tables: 128 distinct Texture2D SRVs + 16 distinct Samplers
//!    indexed dynamically with `NonUniformResourceIndex` across `cs_6_6`, `ps_6_6`, `ms_6_5`,
//!    and `lib_6_5` (`RayGeneration`), proving pool sizing and zero descriptor corruption.
//! 2. Multi-stream Vertex Buffer binding: 4 simultaneous vertex input slots mixing
//!    `PER_VERTEX_DATA` (`step_rate=0`) and `PER_INSTANCE_DATA` (`step_rate=1` and `step_rate=2`
//!    divisors, plus `step_rate=0` when supported), mixed formats (`R32G32B32_FLOAT`,
//!    `R8G8B8A8_UNORM`, `R16G16_SNORM`, `R32_UINT`), and non-zero `BaseVertexLocation` and
//!    `StartInstanceLocation` on both `DrawInstanced` and `DrawIndexedInstanced`.
//! 3. Combined Depth+Stencil SRV dual-plane sampling: render known depth + stencil values into
//!    `D24_UNORM_S8_UINT` and `D32_FLOAT_S8X24_UINT` targets, transition to SRV, and read BOTH
//!    the Depth plane (`R24_UNORM_X8_TYPELESS` / `R32_FLOAT_X8X24_TYPELESS`) AND the Stencil plane
//!    (`X24_TYPELESS_G8_UINT` / `X32_TYPELESS_G8X24_UINT`) simultaneously in `cs_6_6` and `ps_6_6`.
//! 4. Rasterizer state matrix: FillMode Wireframe vs Solid, CullMode None/Front/Back x
//!    FrontCounterClockwise false/true, SlopeScaledDepthBias / DepthBiasClamp, and dynamic
//!    multi-viewport + scissor switching within a single render pass.

use al_rhi::d3d12_vk_exec::{
    pack_sbt_buffer, D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec,
    D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecRtDispatchTableRegion, D3d12ExecRtHitGroupSpec, D3d12ExecRtPsoSpec,
    D3d12ExecRtShaderSpec, D3d12ExecRtShaderStage, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, SbtAlignment, SbtRecord, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::dxbc::{build_dxbc_container, DxbcProgramStage};
use al_shader::dxil::{
    compile_dxil_library_entry_to_spirv, compile_dxil_to_spirv, wrap_bitcode_as_dxil_chunk,
    BitcodeWriter,
};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, WaveTarget,
};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_D32_FLOAT_S8X24_UINT: u32 = 20;
const DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS: u32 = 21;
const DXGI_FORMAT_X32_TYPELESS_G8X24_UINT: u32 = 22;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R16G16_SNORM: u32 = 37;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_D24_UNORM_S8_UINT: u32 = 45;
const DXGI_FORMAT_R24_UNORM_X8_TYPELESS: u32 = 46;
const DXGI_FORMAT_X24_TYPELESS_G8_UINT: u32 = 47;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x0000_1688;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_TEXTURE_ADDRESS_MODE_WRAP: u32 = 1;
const D3D12_TEXTURE_ADDRESS_MODE_MIRROR: u32 = 2;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_TEXTURE_ADDRESS_MODE_BORDER: u32 = 4;
const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK: u32 = 2;
const VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE: u32 = 4;

const D3D_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_FILL_MODE_WIREFRAME: u32 = 2;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CULL_MODE_FRONT: u32 = 2;
const D3D12_CULL_MODE_BACK: u32 = 3;
const D3D12_CMP_LESS: u32 = 2;
const D3D12_CMP_LESS_EQUAL: u32 = 4;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_STENCIL_OP_REPLACE: u32 = 3;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0010;
const D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE: u32 = 0x00C0;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_MESH_EXT: u32 = 0x80;
const SHADER_STAGE_ALL_RT_KHR: u32 = 0x3F00;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry458_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    info: VulkanAdapterInfo,
    supports_mesh: bool,
    supports_rt_pipeline: bool,
    supports_fill_mode_non_solid: bool,
    supports_depth_bias_clamp: bool,
    supports_vertex_divisor: bool,
    supports_vertex_zero_divisor: bool,
    supports_multi_viewport: bool,
    supports_viewport_index: bool,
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
            eprintln!("[entry458::{label}] SKIP: Vulkan init failed: {e}");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_mesh = vk_dev.supports_mesh_shader();
    let supports_rt_pipeline = info.capabilities.ray_tracing_pipeline;
    let supports_fill_mode_non_solid = vk_dev.supports_fill_mode_non_solid();
    let supports_depth_bias_clamp = vk_dev.supports_depth_bias_clamp();
    let supports_vertex_divisor = vk_dev.supports_vertex_attribute_divisor();
    let supports_vertex_zero_divisor = vk_dev.supports_vertex_attribute_zero_divisor();
    let supports_multi_viewport = vk_dev.supports_multi_viewport();
    let supports_viewport_index = vk_dev.supports_shader_output_viewport_index();
    let supports_descriptor_indexing = info.capabilities.descriptor_indexing
        && info.capabilities.runtime_descriptor_array
        && info.capabilities.partially_bound;
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    eprintln!(
        "[entry458::{label}] adapter={} vendor=0x{:x} descIdx={} mesh={} rt={} wire={} dbClamp={} vbDiv={} vbZeroDiv={} multiVp={} vpIdx={}",
        info.device_name,
        info.vendor_id,
        supports_descriptor_indexing,
        supports_mesh,
        supports_rt_pipeline,
        supports_fill_mode_non_solid,
        supports_depth_bias_clamp,
        supports_vertex_divisor,
        supports_vertex_zero_divisor,
        supports_multi_viewport,
        supports_viewport_index,
    );
    Some(TestEnv {
        exec,
        cache_dir,
        info,
        supports_mesh,
        supports_rt_pipeline,
        supports_fill_mode_non_solid,
        supports_depth_bias_clamp,
        supports_vertex_divisor,
        supports_vertex_zero_divisor,
        supports_multi_viewport,
        supports_viewport_index,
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
            if !merged.iter().any(|m| m.spirv_binding == b.spirv_binding) {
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
    .unwrap_or_else(|e| panic!("[{label}] compile_hlsl_to_spirv({target}) failed: {e}"));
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

fn tex_2d_srv(id: u64, width: u32, height: u32, dxgi_format: u32) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth: false,
            is_rtv: false,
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
        num_rts: if rtv_format != 0 { 1 } else { 0 },
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format,
    }
}

fn uav_buf_slot(
    spirv_binding: u32,
    resource_id: u64,
    size: u64,
    stages: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 4,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id,
            offset: 0,
            size,
        },
    }
}

fn srv_tex_slot(
    spirv_binding: u32,
    resource_id: u64,
    dxgi_format: u32,
    stages: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 1,
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id,
            most_detailed_mip: 0,
            mip_levels: 1,
            dxgi_format,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size: 1,
        },
    }
}

fn fill_zero_cmd(dst_id: u64, num_bytes: u64) -> D3d12ExecCommand {
    D3d12ExecCommand::FillBuffer {
        dst_id,
        dst_offset: 0,
        num_bytes,
        pattern: 0u32.to_le_bytes().to_vec(),
    }
}

fn find_readback(res: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    res.iter()
        .find(|(rid, _)| *rid == id)
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
        .1
        .as_slice()
}

fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

fn read_rgba8(bytes: &[u8], pitch: usize, x: usize, y: usize) -> [u8; 4] {
    let off = y * pitch + x * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn copy_tex_to_rb(
    dst_buf_id: u64,
    row_pitch: u32,
    width: u32,
    height: u32,
    src_tex_id: u64,
) -> D3d12ExecCommand {
    D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id,
        dst_offset: 0,
        row_pitch,
        width,
        height,
        src_tex_id,
        src_mip: 0,
        src_array_slice: 0,
    }
}

const FULLSCREEN_VS_HLSL: &str = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 uv = float2((vid << 1) & 2, vid & 2);
    return float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
}
"#;

// Minimal LLVM 3.7 bitcode helpers for building SM 6.6 bindless Mesh (`ms`) and DXR (`lib`) DXIL.
const BC_BLOCKINFO_ID: u32 = 0;
const BC_BLOCKINFO_SETBID: u32 = 1;
const BC_MODULE_ID: u32 = 8;
const BC_CONSTANTS_ID: u32 = 11;
const BC_FUNCTION_ID: u32 = 12;
const BC_VALUE_SYMTAB_ID: u32 = 14;
const BC_METADATA_ID: u32 = 15;
const BC_TYPE_ID_NEW: u32 = 17;

const BC_MODULE_VERSION: u32 = 1;
const BC_MODULE_FUNCTION: u32 = 8;
const BC_TYPE_NUMENTRY: u32 = 1;
const BC_TYPE_VOID: u32 = 2;
const BC_TYPE_FLOAT: u32 = 3;
const BC_TYPE_INTEGER: u32 = 7;
const BC_TYPE_POINTER: u32 = 8;
const BC_TYPE_STRUCT_NAME: u32 = 19;
const BC_TYPE_STRUCT_NAMED: u32 = 20;
const BC_TYPE_FUNCTION: u32 = 21;
const BC_CST_SETTYPE: u32 = 1;
const BC_CST_UNDEF: u32 = 3;
const BC_CST_INTEGER: u32 = 4;
const BC_CST_FLOAT: u32 = 6;
const BC_VST_ENTRY: u32 = 1;
const BC_MD_STRING: u32 = 1;
const BC_MD_VALUE: u32 = 2;
const BC_MD_NODE: u32 = 3;
const BC_MD_NAME: u32 = 4;
const BC_MD_NAMED_NODE: u32 = 10;
const BC_FN_DECLAREBLOCKS: u32 = 1;
const BC_FN_BINOP: u32 = 2;
const BC_FN_RET: u32 = 10;
const BC_FN_EXTRACTVAL: u32 = 26;
const BC_FN_CALL: u32 = 34;

const DXOP_CREATE_HANDLE: i64 = 57;
const DXOP_SAMPLE_LEVEL: i64 = 62;
const DXOP_THREAD_ID_IN_GROUP: i64 = 95;
const DXOP_RAW_BUFFER_STORE: i64 = 140;
const DXOP_DISPATCH_RAYS_INDEX: i64 = 145;
const DXOP_SET_MESH_OUTPUT_COUNTS: i64 = 168;
const DXOP_EMIT_INDICES: i64 = 169;
const DXOP_STORE_VERTEX_OUTPUT: i64 = 171;
const DXOP_CREATE_HANDLE_FROM_HEAP: i64 = 218;

fn encode_svbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v as u64) << 1) | 1
    }
}

fn bc_str(w: &mut BitcodeWriter, abbrev: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.bytes().map(u64::from).collect();
    w.write_unabbrev(abbrev, code, &ops);
}

fn bc_md(w: &mut BitcodeWriter, next: &mut usize, code: u32, ops: &[u64]) -> usize {
    let id = *next;
    *next += 1;
    w.write_unabbrev(4, code, ops);
    id
}

fn bc_call(
    w: &mut BitcodeWriter,
    cur: &mut usize,
    has_ret: bool,
    callee: usize,
    args: &[usize],
) -> usize {
    let c = *cur;
    let rel = |t: usize| (c - t) as u64;
    let mut ops = Vec::with_capacity(3 + args.len());
    ops.push(0);
    ops.push(0);
    ops.push(rel(callee));
    for &a in args {
        ops.push(rel(a));
    }
    w.write_unabbrev(4, BC_FN_CALL, &ops);
    if has_ret {
        *cur += 1;
    }
    c
}

fn bc_binop(w: &mut BitcodeWriter, cur: &mut usize, lhs: usize, rhs: usize, op: u64) -> usize {
    let c = *cur;
    w.write_unabbrev(4, BC_FN_BINOP, &[(c - lhs) as u64, (c - rhs) as u64, op]);
    *cur += 1;
    c
}

fn bc_extractval(w: &mut BitcodeWriter, cur: &mut usize, agg: usize, idx: u64) -> usize {
    let c = *cur;
    w.write_unabbrev(4, BC_FN_EXTRACTVAL, &[(c - agg) as u64, idx]);
    *cur += 1;
    c
}

fn compile_bindless128_dxil(is_lib: bool) -> (Vec<u32>, Vec<DxbcSpirvBinding>) {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BC_BLOCKINFO_ID, 3);
    w.write_unabbrev(3, BC_BLOCKINFO_SETBID, &[u64::from(BC_METADATA_ID)]);
    w.write_abbrev_string_def(3, u64::from(BC_MD_STRING));
    w.end_subblock(3, bi);

    let mb = w.enter_subblock(2, BC_MODULE_ID, 4);
    w.write_unabbrev(4, BC_MODULE_VERSION, &[1]);

    // Types
    let tb = w.enter_subblock(4, BC_TYPE_ID_NEW, 4);
    w.write_unabbrev(4, BC_TYPE_NUMENTRY, &[17]);
    w.write_unabbrev(4, BC_TYPE_VOID, &[]); // 0: void
    w.write_unabbrev(4, BC_TYPE_FLOAT, &[]); // 1: f32
    w.write_unabbrev(4, BC_TYPE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, BC_TYPE_INTEGER, &[1]); // 3: i1
    w.write_unabbrev(4, BC_TYPE_INTEGER, &[8]); // 4: i8
    bc_str(&mut w, 4, BC_TYPE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, BC_TYPE_STRUCT_NAMED, &[0, 4]); // 5: Handle { i8* } (use i8 ptr below -> 6)
    bc_str(&mut w, 4, BC_TYPE_STRUCT_NAME, "dx.types.ResRet.f32");
    w.write_unabbrev(4, BC_TYPE_STRUCT_NAMED, &[0, 1, 1, 1, 1, 2]); // 6: ResRet.f32
    w.write_unabbrev(4, BC_TYPE_POINTER, &[6, 0]); // 7: ResRet* (unused placeholder)
    w.write_unabbrev(4, BC_TYPE_FUNCTION, &[0, 0]); // 8: void ()
    w.write_unabbrev(4, BC_TYPE_FUNCTION, &[0, 5, 2, 4, 2, 2, 3]); // 9: createHandle(i32,i8,i32,i32,i1)
    w.write_unabbrev(4, BC_TYPE_FUNCTION, &[0, 5, 2, 2, 3, 3]); // 10: createHandleFromHeap(i32,i32,i1,i1)
    w.write_unabbrev(
        4,
        BC_TYPE_FUNCTION,
        &[0, 6, 2, 5, 5, 1, 1, 1, 1, 2, 2, 2, 1],
    ); // 11: sampleLevel.f32
    w.write_unabbrev(4, BC_TYPE_FUNCTION, &[0, 0, 2, 5, 2, 2, 1, 1, 1, 1, 4, 2]); // 12: rawBufferStore.f32
    w.write_unabbrev(4, BC_TYPE_FUNCTION, &[0, 2, 2, 2]); // 13: threadIdInGroup / dispatchRaysIndex
    w.write_unabbrev(4, BC_TYPE_FUNCTION, &[0, 0, 2, 2, 2]); // 14: setMeshOutputCounts
    w.write_unabbrev(4, BC_TYPE_FUNCTION, &[0, 0, 2, 2, 2, 2, 2]); // 15: emitIndices
    w.write_unabbrev(4, BC_TYPE_FUNCTION, &[0, 0, 2, 2, 2, 4, 1, 2]); // 16: storeVertexOutput.f32
    w.end_subblock(4, tb);

    let entry_name = if is_lib { "RG_Main" } else { "main" };
    w.write_unabbrev(4, BC_MODULE_FUNCTION, &[8, 0, 0, 0]); // 0: entry
    w.write_unabbrev(4, BC_MODULE_FUNCTION, &[9, 0, 1, 0]); // 1: createHandle
    w.write_unabbrev(4, BC_MODULE_FUNCTION, &[10, 0, 1, 0]); // 2: createHandleFromHeap
    w.write_unabbrev(4, BC_MODULE_FUNCTION, &[11, 0, 1, 0]); // 3: sampleLevel.f32
    w.write_unabbrev(4, BC_MODULE_FUNCTION, &[12, 0, 1, 0]); // 4: rawBufferStore.f32
    w.write_unabbrev(4, BC_MODULE_FUNCTION, &[13, 0, 1, 0]); // 5: tid / rayIdx
    w.write_unabbrev(4, BC_MODULE_FUNCTION, &[14, 0, 1, 0]); // 6: setMeshOutputCounts
    w.write_unabbrev(4, BC_MODULE_FUNCTION, &[15, 0, 1, 0]); // 7: emitIndices
    w.write_unabbrev(4, BC_MODULE_FUNCTION, &[16, 0, 1, 0]); // 8: storeVertexOutput.f32
    let mut next_vid = 9usize;

    // Module constant pool (used by metadata)
    let mcb = w.enter_subblock(4, BC_CONSTANTS_ID, 4);
    w.write_unabbrev(4, BC_CST_SETTYPE, &[2]);
    let mut mc = |v: i64| -> usize {
        let id = next_vid;
        next_vid += 1;
        w.write_unabbrev(4, BC_CST_INTEGER, &[encode_svbr(v)]);
        id
    };
    let mc0 = mc(0);
    let mc1 = mc(1);
    let mc2 = mc(2);
    let mc3 = mc(3);
    let mc4 = mc(4);
    let mc6 = mc(6);
    let mc7 = mc(7);
    let mc8 = mc(8);
    let mc9 = mc(9);
    let mc11 = mc(11);
    let mc128 = mc(128);
    w.end_subblock(4, mcb);

    let sym = w.enter_subblock(4, BC_VALUE_SYMTAB_ID, 4);
    for (id, name) in [
        (0usize, entry_name),
        (1, "dx.op.createHandle"),
        (2, "dx.op.createHandleFromHeap"),
        (3, "dx.op.sampleLevel.f32"),
        (4, "dx.op.rawBufferStore.f32"),
        (
            5,
            if is_lib {
                "dx.op.dispatchRaysIndex.i32"
            } else {
                "dx.op.threadIdInGroup.i32"
            },
        ),
        (6, "dx.op.setMeshOutputCounts"),
        (7, "dx.op.emitIndices"),
        (8, "dx.op.storeVertexOutput.f32"),
    ] {
        let mut ops = vec![id as u64];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, BC_VST_ENTRY, &ops);
    }
    w.end_subblock(4, sym);

    // Metadata
    let mdb = w.enter_subblock(4, BC_METADATA_ID, 4);
    let mut md_i = 1usize; // 1-based metadata IDs
    let stage_str = if is_lib { "lib" } else { "ms" };
    let md_stage = bc_md(
        &mut w,
        &mut md_i,
        BC_MD_STRING,
        &stage_str.bytes().map(u64::from).collect::<Vec<_>>(),
    );
    let md_ep_name = bc_md(
        &mut w,
        &mut md_i,
        BC_MD_STRING,
        &entry_name.bytes().map(u64::from).collect::<Vec<_>>(),
    );
    let md_sv_pos = bc_md(
        &mut w,
        &mut md_i,
        BC_MD_STRING,
        &"SV_Position".bytes().map(u64::from).collect::<Vec<_>>(),
    );
    let md_u0_name = bc_md(
        &mut w,
        &mut md_i,
        BC_MD_STRING,
        &"outBuf".bytes().map(u64::from).collect::<Vec<_>>(),
    );
    let md_fn = bc_md(&mut w, &mut md_i, BC_MD_VALUE, &[8, 0]);
    let md_0 = bc_md(&mut w, &mut md_i, BC_MD_VALUE, &[2, mc0 as u64]);
    let md_1 = bc_md(&mut w, &mut md_i, BC_MD_VALUE, &[2, mc1 as u64]);
    let md_2 = bc_md(&mut w, &mut md_i, BC_MD_VALUE, &[2, mc2 as u64]);
    let md_3 = bc_md(&mut w, &mut md_i, BC_MD_VALUE, &[2, mc3 as u64]);
    let md_4 = bc_md(&mut w, &mut md_i, BC_MD_VALUE, &[2, mc4 as u64]);
    let md_6 = bc_md(&mut w, &mut md_i, BC_MD_VALUE, &[2, mc6 as u64]);
    let md_7 = bc_md(&mut w, &mut md_i, BC_MD_VALUE, &[2, mc7 as u64]);
    let md_8 = bc_md(&mut w, &mut md_i, BC_MD_VALUE, &[2, mc8 as u64]);
    let md_9 = bc_md(&mut w, &mut md_i, BC_MD_VALUE, &[2, mc9 as u64]);
    let md_11 = bc_md(&mut w, &mut md_i, BC_MD_VALUE, &[2, mc11 as u64]);
    let md_128 = bc_md(&mut w, &mut md_i, BC_MD_VALUE, &[2, mc128 as u64]);
    let md_sm = bc_md(
        &mut w,
        &mut md_i,
        BC_MD_NODE,
        &[md_stage as u64, md_6 as u64, md_6 as u64],
    );

    // u0 RWByteAddressBuffer (kind=11)
    let md_u0_rec = bc_md(
        &mut w,
        &mut md_i,
        BC_MD_NODE,
        &[
            md_0 as u64,
            0,
            md_u0_name as u64,
            md_0 as u64,
            md_0 as u64,
            md_1 as u64,
            md_11 as u64,
            md_0 as u64,
            md_0 as u64,
            md_0 as u64,
            0,
        ],
    );
    let md_uav_list = bc_md(&mut w, &mut md_i, BC_MD_NODE, &[md_u0_rec as u64]);
    let md_res = bc_md(
        &mut w,
        &mut md_i,
        BC_MD_NODE,
        &[0, md_uav_list as u64, 0, 0],
    );

    let md_sigs = if !is_lib {
        let md_row = bc_md(&mut w, &mut md_i, BC_MD_NODE, &[md_0 as u64]);
        let md_sig = bc_md(
            &mut w,
            &mut md_i,
            BC_MD_NODE,
            &[
                md_0 as u64,
                md_sv_pos as u64,
                md_9 as u64,
                md_3 as u64,
                md_row as u64,
                md_1 as u64,
                md_1 as u64,
                md_4 as u64,
                md_0 as u64,
                md_0 as u64,
                0,
            ],
        );
        let md_osgn = bc_md(&mut w, &mut md_i, BC_MD_NODE, &[md_sig as u64]);
        bc_md(&mut w, &mut md_i, BC_MD_NODE, &[0, md_osgn as u64, 0])
    } else {
        0
    };
    let md_props = if is_lib {
        bc_md(&mut w, &mut md_i, BC_MD_NODE, &[md_8 as u64, md_7 as u64])
    } else {
        let md_nt = bc_md(
            &mut w,
            &mut md_i,
            BC_MD_NODE,
            &[md_128 as u64, md_1 as u64, md_1 as u64],
        );
        let md_ms = bc_md(
            &mut w,
            &mut md_i,
            BC_MD_NODE,
            &[
                md_nt as u64,
                md_3 as u64,
                md_1 as u64,
                md_2 as u64,
                md_0 as u64,
            ],
        );
        bc_md(&mut w, &mut md_i, BC_MD_NODE, &[md_9 as u64, md_ms as u64])
    };
    let md_ep = bc_md(
        &mut w,
        &mut md_i,
        BC_MD_NODE,
        &[
            md_fn as u64,
            md_ep_name as u64,
            md_sigs as u64,
            md_res as u64,
            md_props as u64,
        ],
    );
    bc_str(&mut w, 4, BC_MD_NAME, "dx.shaderModel");
    w.write_unabbrev(4, BC_MD_NAMED_NODE, &[(md_sm - 1) as u64]);
    bc_str(&mut w, 4, BC_MD_NAME, "dx.resources");
    w.write_unabbrev(4, BC_MD_NAMED_NODE, &[(md_res - 1) as u64]);
    bc_str(&mut w, 4, BC_MD_NAME, "dx.entryPoints");
    w.write_unabbrev(4, BC_MD_NAMED_NODE, &[(md_ep - 1) as u64]);
    w.end_subblock(4, mdb);

    // Function body
    let fb = w.enter_subblock(4, BC_FUNCTION_ID, 4);
    w.write_unabbrev(4, BC_FN_DECLAREBLOCKS, &[1]);
    let cb = w.enter_subblock(4, BC_CONSTANTS_ID, 4);
    let mut cur = next_vid;
    w.write_unabbrev(4, BC_CST_SETTYPE, &[2]);
    let mut ci32 = |v: i64| -> usize {
        let id = cur;
        cur += 1;
        w.write_unabbrev(4, BC_CST_INTEGER, &[encode_svbr(v)]);
        id
    };
    let c_op_create = ci32(DXOP_CREATE_HANDLE);
    let c_op_heap = ci32(DXOP_CREATE_HANDLE_FROM_HEAP);
    let c_op_smpl = ci32(DXOP_SAMPLE_LEVEL);
    let c_op_rbs = ci32(DXOP_RAW_BUFFER_STORE);
    let c_op_idx = ci32(if is_lib {
        DXOP_DISPATCH_RAYS_INDEX
    } else {
        DXOP_THREAD_ID_IN_GROUP
    });
    let c_op_mscnt = ci32(DXOP_SET_MESH_OUTPUT_COUNTS);
    let c_op_emit = ci32(DXOP_EMIT_INDICES);
    let c_op_svtx = ci32(DXOP_STORE_VERTEX_OUTPUT);
    let c0 = ci32(0);
    let c1 = ci32(1);
    let c2 = ci32(2);
    let c3 = ci32(3);
    let c4 = ci32(4);
    let c15 = ci32(15);
    let c16 = ci32(16);
    let c32 = ci32(32);
    let c48 = ci32(48);
    let c64 = ci32(64);
    w.write_unabbrev(4, BC_CST_UNDEF, &[]);
    let undef_i32 = cur;
    cur += 1;

    w.write_unabbrev(4, BC_CST_SETTYPE, &[4]);
    let c_i8_0 = cur;
    cur += 1;
    w.write_unabbrev(4, BC_CST_INTEGER, &[encode_svbr(0)]);
    let c_i8_1 = cur;
    cur += 1;
    w.write_unabbrev(4, BC_CST_INTEGER, &[encode_svbr(1)]);
    let c_i8_2 = cur;
    cur += 1;
    w.write_unabbrev(4, BC_CST_INTEGER, &[encode_svbr(2)]);
    let c_i8_3 = cur;
    cur += 1;
    w.write_unabbrev(4, BC_CST_INTEGER, &[encode_svbr(3)]);
    let c_i8_15 = cur;
    cur += 1;
    w.write_unabbrev(4, BC_CST_INTEGER, &[encode_svbr(15)]);

    w.write_unabbrev(4, BC_CST_SETTYPE, &[3]);
    let c_false = cur;
    cur += 1;
    w.write_unabbrev(4, BC_CST_INTEGER, &[0]);
    let c_true = cur;
    cur += 1;
    w.write_unabbrev(4, BC_CST_INTEGER, &[encode_svbr(1)]);

    w.write_unabbrev(4, BC_CST_SETTYPE, &[1]);
    let mut cf32 = |v: f32| -> usize {
        let id = cur;
        cur += 1;
        w.write_unabbrev(4, BC_CST_FLOAT, &[u64::from(v.to_bits())]);
        id
    };
    let cf_0 = cf32(0.0);
    let cf_025 = cf32(0.25);
    let cf_05 = cf32(0.5);
    let cf_1 = cf32(1.0);
    let cf_175 = cf32(1.75);
    let cf_m1 = cf32(-1.0);
    let cf_3 = cf32(3.0);
    w.write_unabbrev(4, BC_CST_UNDEF, &[]);
    let undef_f32 = cur;
    cur += 1;
    w.end_subblock(4, cb);

    let h_u0 = bc_call(
        &mut w,
        &mut cur,
        true,
        1,
        &[c_op_create, c_i8_1, c0, c0, c_false],
    );
    let tid = bc_call(&mut w, &mut cur, true, 5, &[c_op_idx, c0]);
    let smp_idx = bc_binop(&mut w, &mut cur, tid, c15, 10); // AND
    let h_tex = bc_call(
        &mut w,
        &mut cur,
        true,
        2,
        &[c_op_heap, tid, c_false, c_true],
    );
    let h_smp = bc_call(
        &mut w,
        &mut cur,
        true,
        2,
        &[c_op_heap, smp_idx, c_true, c_true],
    );
    let row_base = bc_binop(&mut w, &mut cur, tid, c64, 2); // MUL

    for (uv, slot_off) in [
        ((cf_025, cf_05), c0),
        ((cf_05, cf_05), c16),
        ((cf_175, cf_05), c32),
        ((cf_025, cf_175), c48),
    ] {
        let sret = bc_call(
            &mut w,
            &mut cur,
            true,
            3,
            &[
                c_op_smpl, h_tex, h_smp, uv.0, uv.1, undef_f32, undef_f32, c0, c0, c0, cf_0,
            ],
        );
        let r = bc_extractval(&mut w, &mut cur, sret, 0);
        let g = bc_extractval(&mut w, &mut cur, sret, 1);
        let b = bc_extractval(&mut w, &mut cur, sret, 2);
        let a = bc_extractval(&mut w, &mut cur, sret, 3);
        let dst_off = bc_binop(&mut w, &mut cur, row_base, slot_off, 0); // ADD
        bc_call(
            &mut w,
            &mut cur,
            false,
            4,
            &[c_op_rbs, h_u0, dst_off, undef_i32, r, g, b, a, c_i8_15, c4],
        );
    }

    if !is_lib {
        bc_call(&mut w, &mut cur, false, 6, &[c_op_mscnt, c3, c1]);
        bc_call(&mut w, &mut cur, false, 7, &[c_op_emit, c0, c0, c1, c2]);
        for (vid, (px, py)) in [
            (c0, (cf_m1, cf_m1)),
            (c1, (cf_3, cf_m1)),
            (c2, (cf_m1, cf_3)),
        ] {
            for (col, val) in [(c_i8_0, px), (c_i8_1, py), (c_i8_2, cf_0), (c_i8_3, cf_1)] {
                bc_call(
                    &mut w,
                    &mut cur,
                    false,
                    8,
                    &[c_op_svtx, c0, c0, col, val, vid],
                );
            }
        }
    }
    w.write_unabbrev(4, BC_FN_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let stage = if is_lib {
        DxbcProgramStage::Library
    } else {
        DxbcProgramStage::Mesh
    };
    let bc = w.finish();
    let chunk = wrap_bitcode_as_dxil_chunk(stage, 6, 6, &bc);
    let container = build_dxbc_container(&[(b"DXIL", &chunk)]);
    let (compiled, _) = if is_lib {
        compile_dxil_library_entry_to_spirv(
            &container,
            "RG_Main",
            &BTreeMap::new(),
            WaveTarget::Wave32,
            None,
            (1, 1, 1),
            None,
        )
        .expect("compile_dxil_library_entry_to_spirv(bindless128)")
    } else {
        compile_dxil_to_spirv(
            &container,
            "main",
            WaveTarget::Wave32,
            None,
            (128, 1, 1),
            None,
        )
        .expect("compile_dxil_to_spirv(bindless128 ms)")
    };
    validate_spirv(&compiled.spirv.words).expect("validate bindless128 DXIL pre-opt SPIR-V");
    let (opt_words, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .expect("optimize bindless128 DXIL SPIR-V");
    validate_spirv(&opt_words).expect("validate bindless128 DXIL post-opt SPIR-V");
    (opt_words, compiled.bindings)
}

// ============================================================================
// Test 1: 128 Texture2D SRVs + 16 Samplers with NonUniformResourceIndex across
//         cs_6_6, ps_6_6, ms_6_5, and lib_6_5 (RayGeneration)
// ============================================================================

#[test]
fn entry458_bindless128_samplers16_nonuniform_all_stages_gpu_e2e() {
    let _lock = gpu_test_lock();
    let Some(mut env) = init_env("bindless128") else {
        return;
    };
    if !env.supports_descriptor_indexing {
        eprintln!(
            "[entry458::bindless128] SKIP: adapter lacks descriptor_indexing/runtime_array/partially_bound"
        );
        return;
    }

    const TEX_COUNT: usize = 128;
    const SMP_COUNT: usize = 16;
    const TEX_BASE_ID: u64 = 100;
    const UPLOAD_ID: u64 = 1;
    const OUT_CS_ID: u64 = 2;
    const OUT_PS_ID: u64 = 3;
    const OUT_MS_ID: u64 = 4;
    const OUT_RT_ID: u64 = 5;
    const RT_ID: u64 = 6;
    const SBT_ID: u64 = 7;

    const RT_PS0_ID: u64 = 10;
    const RT_PS1_ID: u64 = 11;
    const RT_PS2_ID: u64 = 12;
    const RT_PS3_ID: u64 = 13;
    const RB_PS0_ID: u64 = 14;
    const RB_PS1_ID: u64 = 15;
    const RB_PS2_ID: u64 = 16;
    const RB_PS3_ID: u64 = 17;
    const PS_PITCH: u32 = 512; // 128 * 4 bytes, multiple of 256

    // 4 u32 words per texture entry:
    //   [0] packed RGBA8 at uv=(0.25, 0.5) (exact left texel L)
    //   [1] packed RGBA8 at uv=(0.50, 0.5) (point vs linear midpoint check)
    //   [2] packed RGBA8 at uv=(1.75, 0.5) (address_u mode check)
    //   [3] packed RGBA8 at uv=(0.25, 1.75) (address_v mode check)
    const STRIDE_U32: usize = 4;
    const OUT_BYTES: u64 = (TEX_COUNT * STRIDE_U32 * 4) as u64;
    const OUT_F32_BYTES: u64 = (TEX_COUNT * 4 * 16) as u64;
    const TEX_ROW_PITCH: usize = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT as usize;

    let mut tex_left: [[u8; 4]; TEX_COUNT] = [[0; 4]; TEX_COUNT];
    let mut tex_right: [[u8; 4]; TEX_COUNT] = [[0; 4]; TEX_COUNT];
    let mut upload_bytes = vec![0u8; TEX_COUNT * TEX_ROW_PITCH];
    let mut resources = vec![
        buf_spec(UPLOAD_ID, upload_bytes.len() as u64, true, false),
        buf_spec(OUT_CS_ID, OUT_BYTES, false, true),
        buf_spec(OUT_PS_ID, OUT_BYTES, false, true),
        buf_spec(OUT_MS_ID, OUT_F32_BYTES, false, true),
        buf_spec(OUT_RT_ID, OUT_F32_BYTES, false, true),
        tex_2d(RT_ID, TEX_COUNT as u32, 2, DXGI_FORMAT_R8G8B8A8_UNORM),
        tex_2d(RT_PS0_ID, TEX_COUNT as u32, 1, DXGI_FORMAT_R8G8B8A8_UNORM),
        tex_2d(RT_PS1_ID, TEX_COUNT as u32, 1, DXGI_FORMAT_R8G8B8A8_UNORM),
        tex_2d(RT_PS2_ID, TEX_COUNT as u32, 1, DXGI_FORMAT_R8G8B8A8_UNORM),
        tex_2d(RT_PS3_ID, TEX_COUNT as u32, 1, DXGI_FORMAT_R8G8B8A8_UNORM),
        buf_spec(RB_PS0_ID, u64::from(PS_PITCH), false, true),
        buf_spec(RB_PS1_ID, u64::from(PS_PITCH), false, true),
        buf_spec(RB_PS2_ID, u64::from(PS_PITCH), false, true),
        buf_spec(RB_PS3_ID, u64::from(PS_PITCH), false, true),
    ];
    for i in 0..TEX_COUNT {
        let l = [
            ((i * 2) & 0xFF) as u8,
            ((255 - i * 2) & 0xFF) as u8,
            ((i * 7 + 13) & 0xFF) as u8,
            255u8,
        ];
        let r = [
            ((i * 3 + 17) & 0xFF) as u8,
            ((i * 5 + 41) & 0xFF) as u8,
            ((i * 11 + 9) & 0xFF) as u8,
            255u8,
        ];
        tex_left[i] = l;
        tex_right[i] = r;
        let off = i * TEX_ROW_PITCH;
        upload_bytes[off..off + 4].copy_from_slice(&l);
        upload_bytes[off + 4..off + 8].copy_from_slice(&r);
        resources.push(tex_2d_srv(
            TEX_BASE_ID + i as u64,
            2,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ));
    }

    // 16 distinct samplers covering point/linear, WRAP/MIRROR/CLAMP/BORDER on U and V, and black/white border.
    let addr_modes = [
        D3D12_TEXTURE_ADDRESS_MODE_WRAP,
        D3D12_TEXTURE_ADDRESS_MODE_MIRROR,
        D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        D3D12_TEXTURE_ADDRESS_MODE_BORDER,
    ];
    let sampler_defs: [(u32, u32, u32, u32); SMP_COUNT] = core::array::from_fn(|s| {
        let filter = if (s & 1) == 0 {
            D3D12_FILTER_MIN_MAG_MIP_POINT
        } else {
            D3D12_FILTER_MIN_MAG_MIP_LINEAR
        };
        let addr_u = addr_modes[(s >> 1) & 3];
        let addr_v = addr_modes[(s >> 2) & 3];
        let border = if (s & 8) == 0 {
            VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK
        } else {
            VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE
        };
        (filter, addr_u, addr_v, border)
    });

    let build_tex_array = || {
        D3d12ExecResolvedBinding::DescriptorArray(
            (0..TEX_COUNT as u32)
                .map(|i| {
                    (
                        i,
                        D3d12ExecResolvedBinding::TextureSrv {
                            resource_id: TEX_BASE_ID + u64::from(i),
                            most_detailed_mip: 0,
                            mip_levels: 1,
                            dxgi_format: 0,
                            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            first_array_slice: 0,
                            array_size: 1,
                        },
                    )
                })
                .collect(),
        )
    };
    let build_smp_array = || {
        D3d12ExecResolvedBinding::DescriptorArray(
            (0..SMP_COUNT as u32)
                .map(|s| {
                    let (filter, addr_u, addr_v, border_color) = sampler_defs[s as usize];
                    (
                        s,
                        D3d12ExecResolvedBinding::Sampler {
                            filter,
                            address_u: addr_u,
                            address_v: addr_v,
                            address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                            mip_lod_bias: 0.0,
                            max_anisotropy: 1,
                            comparison_func: D3D12_COMPARISON_FUNC_NEVER,
                            border_color,
                            custom_border_rgba: None,
                            min_lod: 0.0,
                            max_lod: 0.0,
                        },
                    )
                })
                .collect(),
        )
    };

    let build_stage_slots =
        |bindings: &[DxbcSpirvBinding], out_id: u64, out_size: u64, stages: u32| {
            let mut slots = Vec::new();
            for b in bindings {
                let payload = match binding_kind_code(b.kind) {
                    4 => D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: out_id,
                        offset: 0,
                        size: out_size,
                    },
                    1 | 5 | 8 => build_tex_array(),
                    3 | 7 => build_smp_array(),
                    other => panic!("unexpected bindless test binding kind={other} ({b:?})"),
                };
                slots.push(D3d12ExecBoundSlot {
                    spirv_binding: b.spirv_binding,
                    kind: binding_kind_code(b.kind),
                    stages,
                    payload,
                });
            }
            slots
        };

    let sample_fn = r#"
        uint pack_rgba8(float4 c) {
            uint r = (uint)clamp(round(c.r * 255.0), 0.0, 255.0);
            uint g = (uint)clamp(round(c.g * 255.0), 0.0, 255.0);
            uint b = (uint)clamp(round(c.b * 255.0), 0.0, 255.0);
            uint a = (uint)clamp(round(c.a * 255.0), 0.0, 255.0);
            return r | (g << 8) | (b << 16) | (a << 24);
        }
        void eval_slot(uint idx) {
            uint ni_t = NonUniformResourceIndex(idx);
            uint ni_s = NonUniformResourceIndex(idx & 15u);
            Texture2D<float4> tex = ResourceDescriptorHeap[ni_t];
            SamplerState smp = SamplerDescriptorHeap[ni_s];
            uint base = idx * 4u;
            outBuf[base + 0u] = pack_rgba8(tex.SampleLevel(smp, float2(0.25, 0.5), 0.0));
            outBuf[base + 1u] = pack_rgba8(tex.SampleLevel(smp, float2(0.50, 0.5), 0.0));
            outBuf[base + 2u] = pack_rgba8(tex.SampleLevel(smp, float2(1.75, 0.5), 0.0));
            outBuf[base + 3u] = pack_rgba8(tex.SampleLevel(smp, float2(0.25, 1.75), 0.0));
        }
    "#;

    let mut uploads: Vec<(u64, Vec<u8>)> = vec![(UPLOAD_ID, upload_bytes)];
    let mut cmp_psos = Vec::new();
    let mut gfx_psos = Vec::new();
    let mut cmds = vec![
        fill_zero_cmd(OUT_CS_ID, OUT_BYTES),
        fill_zero_cmd(OUT_PS_ID, OUT_BYTES),
        fill_zero_cmd(OUT_MS_ID, OUT_F32_BYTES),
        fill_zero_cmd(OUT_RT_ID, OUT_F32_BYTES),
    ];
    for i in 0..TEX_COUNT {
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_BASE_ID + i as u64,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: UPLOAD_ID,
            src_offset: (i * TEX_ROW_PITCH) as u64,
            row_pitch: D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
            width: 2,
            height: 1,
            depth: 1,
        });
    }

    // 1. cs_6_6
    let cs_hlsl = format!(
        "RWStructuredBuffer<uint> outBuf : register(u0);\n{sample_fn}\n\
         [numthreads(128, 1, 1)]\nvoid main(uint3 tid : SV_DispatchThreadID) {{ eval_slot(tid.x); }}"
    );
    let (cs_spv, cs_b) = compile_hlsl_stage("e458_b128_cs", &cs_hlsl, "main", "cs_6_6", 0);
    cmp_psos.push(D3d12ExecComputePsoSpec {
        id: 10,
        cs_spirv: cs_spv,
        bindings: convert_bindings(&cs_b),
    });
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: 10,
        bindings: build_stage_slots(&cs_b, OUT_CS_ID, OUT_BYTES, SHADER_STAGE_COMPUTE_BIT),
        x: 1,
        y: 1,
        z: 1,
    });

    // 2. ps_6_6 (writes 4 MRT RGBA8 targets directly, avoiding a Mesa llvmpipe LLVM 21.1.8
    //    fragment-JIT SIGSEGV when NonUniformResourceIndex is combined with a fragment UAV store)
    let (vs_spv, _) = compile_hlsl_stage("e458_b128_vs", FULLSCREEN_VS_HLSL, "main", "vs_5_0", 0);
    let ps_hlsl = r#"
        struct PSOut {
            float4 p0 : SV_Target0;
            float4 p1 : SV_Target1;
            float4 p2 : SV_Target2;
            float4 p3 : SV_Target3;
        };
        PSOut main(float4 pos : SV_Position) {
            uint idx = min((uint)pos.x, 127u);
            uint ni_t = NonUniformResourceIndex(idx);
            uint ni_s = NonUniformResourceIndex(idx & 15u);
            Texture2D<float4> tex = ResourceDescriptorHeap[ni_t];
            SamplerState smp = SamplerDescriptorHeap[ni_s];
            PSOut o;
            o.p0 = tex.SampleLevel(smp, float2(0.25, 0.5), 0.0);
            o.p1 = tex.SampleLevel(smp, float2(0.50, 0.5), 0.0);
            o.p2 = tex.SampleLevel(smp, float2(1.75, 0.5), 0.0);
            o.p3 = tex.SampleLevel(smp, float2(0.25, 1.75), 0.0);
            return o;
        }
    "#;
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e458_b128_ps",
        ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let mut ps_pso = base_gfx_pso(
        20,
        vs_spv,
        ps_spv,
        convert_bindings(&ps_b),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    ps_pso.num_rts = 4;
    ps_pso.rtv_formats = [
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
        0,
        0,
        0,
    ];
    gfx_psos.push(ps_pso);
    for rt_id in [RT_PS0_ID, RT_PS1_ID, RT_PS2_ID, RT_PS3_ID] {
        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        });
    }
    cmds.extend([
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, TEX_COUNT as f32, 1.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, TEX_COUNT as i32, 1]]),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![
                rt_full(RT_PS0_ID),
                rt_full(RT_PS1_ID),
                rt_full(RT_PS2_ID),
                rt_full(RT_PS3_ID),
            ],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 20,
            bindings: build_stage_slots(&ps_b, OUT_PS_ID, OUT_BYTES, SHADER_STAGE_FRAGMENT_BIT),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        copy_tex_to_rb(RB_PS0_ID, PS_PITCH, TEX_COUNT as u32, 1, RT_PS0_ID),
        copy_tex_to_rb(RB_PS1_ID, PS_PITCH, TEX_COUNT as u32, 1, RT_PS1_ID),
        copy_tex_to_rb(RB_PS2_ID, PS_PITCH, TEX_COUNT as u32, 1, RT_PS2_ID),
        copy_tex_to_rb(RB_PS3_ID, PS_PITCH, TEX_COUNT as u32, 1, RT_PS3_ID),
    ]);

    // 3. ms (SM 6.6 binary DXIL createHandleFromHeap + nonUniform + sampleLevel)
    if env.supports_mesh {
        let mps_hlsl = "float4 main(float4 pos : SV_Position) : SV_Target0 { return float4(0.0, 0.0, 1.0, 1.0); }";
        let (ms_spv, ms_b) = compile_bindless128_dxil(false);
        let (mps_spv, mps_b) = compile_hlsl_stage(
            "e458_b128_mps",
            mps_hlsl,
            "main",
            "ps_6_6",
            PS_SPIRV_BINDING_OFFSET,
        );
        let mut ms_spec = base_gfx_pso(
            30,
            Vec::new(),
            mps_spv,
            merge_bindings(&[convert_bindings(&ms_b), convert_bindings(&mps_b)]),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
        );
        ms_spec.ms_spirv = Some(ms_spv);
        gfx_psos.push(ms_spec);
        cmds.extend([
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, TEX_COUNT as f32, 2.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, TEX_COUNT as i32, 2]]),
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![rt_full(RT_ID)],
                dsv: None,
            },
            D3d12ExecCommand::DispatchMesh {
                pso_id: 30,
                bindings: build_stage_slots(&ms_b, OUT_MS_ID, OUT_F32_BYTES, SHADER_STAGE_MESH_EXT),
                x: 1,
                y: 1,
                z: 1,
            },
        ]);
    }

    // 4. lib (SM 6.6 binary DXIL RayGeneration createHandleFromHeap + nonUniform + sampleLevel)
    if env.supports_rt_pipeline {
        let (rg_spv, rg_b) = compile_bindless128_dxil(true);
        let rt_spec = D3d12ExecRtPsoSpec {
            id: 40,
            shaders: vec![D3d12ExecRtShaderSpec {
                export_name: "RG_Main".to_owned(),
                stage: D3d12ExecRtShaderStage::RayGeneration,
                spirv: rg_spv,
                bindings: convert_bindings(&rg_b),
            }],
            hit_groups: Vec::<D3d12ExecRtHitGroupSpec>::new(),
            max_recursion_depth: 1,
        };
        let handles = env
            .exec
            .ensure_rt_pso(&rt_spec)
            .expect("ensure bindless128 RT PSO");
        let align = SbtAlignment::from_adapter_props(
            env.info.rt_shader_group_handle_size,
            env.info.rt_shader_group_handle_alignment,
            env.info.rt_shader_group_base_alignment,
        );
        let (packed, layout) = pack_sbt_buffer(
            align,
            SbtRecord::handle_only(&handles["RG_Main"]),
            &[],
            &[],
            &[],
        )
        .expect("pack bindless128 SBT");
        resources.push(buf_spec(SBT_ID, packed.len() as u64, true, false));
        uploads.push((SBT_ID, packed));
        let empty_tbl = D3d12ExecRtDispatchTableRegion {
            res_id: 0,
            offset: 0,
            size: 0,
            stride: 0,
        };
        cmds.push(D3d12ExecCommand::TraceRays {
            pso_id: 40,
            bindings: build_stage_slots(&rg_b, OUT_RT_ID, OUT_F32_BYTES, SHADER_STAGE_ALL_RT_KHR),
            raygen: D3d12ExecRtDispatchTableRegion {
                res_id: SBT_ID,
                offset: layout.raygen.offset,
                size: layout.raygen.size,
                stride: layout.raygen.stride,
            },
            miss: empty_tbl,
            hit_group: empty_tbl,
            callable: empty_tbl,
            width: TEX_COUNT as u32,
            height: 1,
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
            &[
                (OUT_CS_ID, OUT_BYTES as usize),
                (OUT_MS_ID, OUT_F32_BYTES as usize),
                (OUT_RT_ID, OUT_F32_BYTES as usize),
                (RB_PS0_ID, PS_PITCH as usize),
                (RB_PS1_ID, PS_PITCH as usize),
                (RB_PS2_ID, PS_PITCH as usize),
                (RB_PS3_ID, PS_PITCH as usize),
            ],
            &gfx_psos,
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("entry458 bindless128 execute_batch");

    let near =
        |a: [u8; 4], b: [u8; 4], tol: u8| -> bool { (0..4).all(|c| a[c].abs_diff(b[c]) <= tol) };
    let verify_stage = |label: &str, rb_id: u64| {
        let out = find_readback(&res.readback_buffers, rb_id);
        for i in 0..TEX_COUNT {
            let s = i & 15;
            let (filter, addr_u, addr_v, border_color) = sampler_defs[s];
            let l = tex_left[i];
            let r = tex_right[i];
            let mid = [
                (u16::from(l[0]) + u16::from(r[0])).div_ceil(2) as u8,
                (u16::from(l[1]) + u16::from(r[1])).div_ceil(2) as u8,
                (u16::from(l[2]) + u16::from(r[2])).div_ceil(2) as u8,
                255u8,
            ];
            let border = if border_color == VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE {
                [255, 255, 255, 255]
            } else {
                [0, 0, 0, 255]
            };

            let base = i * STRIDE_U32 * 4;
            let p0 = read_u32_le(out, base).to_le_bytes();
            let p1 = read_u32_le(out, base + 4).to_le_bytes();
            let p2 = read_u32_le(out, base + 8).to_le_bytes();
            let p3 = read_u32_le(out, base + 12).to_le_bytes();

            assert!(
                near(p0, l, 1),
                "[{label}] tex[{i}] s={s} uv=(0.25,0.5): got={p0:?} expected={l:?}"
            );
            if filter == D3D12_FILTER_MIN_MAG_MIP_LINEAR {
                assert!(
                    near(p1, mid, 2),
                    "[{label}] tex[{i}] s={s} LINEAR midpoint: got={p1:?} expected={mid:?} (L={l:?} R={r:?})"
                );
            } else {
                assert!(
                    near(p1, l, 1) || near(p1, r, 1),
                    "[{label}] tex[{i}] s={s} POINT midpoint: got={p1:?} expected L={l:?} or R={r:?}"
                );
            }
            let exp_u = match addr_u {
                D3D12_TEXTURE_ADDRESS_MODE_WRAP => r,
                D3D12_TEXTURE_ADDRESS_MODE_MIRROR => l,
                D3D12_TEXTURE_ADDRESS_MODE_CLAMP => r,
                D3D12_TEXTURE_ADDRESS_MODE_BORDER => border,
                _ => unreachable!(),
            };
            assert!(
                near(p2, exp_u, 2),
                "[{label}] tex[{i}] s={s} addr_u={addr_u}: got={p2:?} expected={exp_u:?}"
            );
            let exp_v = match addr_v {
                D3D12_TEXTURE_ADDRESS_MODE_BORDER => border,
                _ => l,
            };
            assert!(
                near(p3, exp_v, 2),
                "[{label}] tex[{i}] s={s} addr_v={addr_v}: got={p3:?} expected={exp_v:?}"
            );
        }
    };

    let verify_stage_f32 = |label: &str, rb_id: u64| {
        let out = find_readback(&res.readback_buffers, rb_id);
        let read_px = |byte_off: usize| -> [u8; 4] {
            [0, 1, 2, 3].map(|c| {
                let v = f32::from_bits(read_u32_le(out, byte_off + c * 4));
                (v.clamp(0.0, 1.0) * 255.0).round() as u8
            })
        };
        for i in 0..TEX_COUNT {
            let s = i & 15;
            let (filter, addr_u, addr_v, border_color) = sampler_defs[s];
            let l = tex_left[i];
            let r = tex_right[i];
            let mid = [
                (u16::from(l[0]) + u16::from(r[0])).div_ceil(2) as u8,
                (u16::from(l[1]) + u16::from(r[1])).div_ceil(2) as u8,
                (u16::from(l[2]) + u16::from(r[2])).div_ceil(2) as u8,
                255u8,
            ];
            let border = if border_color == VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE {
                [255, 255, 255, 255]
            } else {
                [0, 0, 0, 255]
            };
            let base = i * 64;
            let p0 = read_px(base);
            let p1 = read_px(base + 16);
            let p2 = read_px(base + 32);
            let p3 = read_px(base + 48);
            assert!(
                near(p0, l, 1),
                "[{label}] tex[{i}] s={s} uv=(0.25,0.5): got={p0:?} expected={l:?}"
            );
            if filter == D3D12_FILTER_MIN_MAG_MIP_LINEAR {
                assert!(
                    near(p1, mid, 2),
                    "[{label}] tex[{i}] s={s} LINEAR midpoint: got={p1:?} expected={mid:?} (L={l:?} R={r:?})"
                );
            } else {
                assert!(
                    near(p1, l, 1) || near(p1, r, 1),
                    "[{label}] tex[{i}] s={s} POINT midpoint: got={p1:?} expected L={l:?} or R={r:?}"
                );
            }
            let exp_u = match addr_u {
                D3D12_TEXTURE_ADDRESS_MODE_WRAP => r,
                D3D12_TEXTURE_ADDRESS_MODE_MIRROR => l,
                D3D12_TEXTURE_ADDRESS_MODE_CLAMP => r,
                D3D12_TEXTURE_ADDRESS_MODE_BORDER => border,
                _ => unreachable!(),
            };
            assert!(
                near(p2, exp_u, 2),
                "[{label}] tex[{i}] s={s} addr_u={addr_u}: got={p2:?} expected={exp_u:?}"
            );
            let exp_v = match addr_v {
                D3D12_TEXTURE_ADDRESS_MODE_BORDER => border,
                _ => l,
            };
            assert!(
                near(p3, exp_v, 2),
                "[{label}] tex[{i}] s={s} addr_v={addr_v}: got={p3:?} expected={exp_v:?}"
            );
        }
    };

    verify_stage("cs_6_6", OUT_CS_ID);
    {
        let rb0 = find_readback(&res.readback_buffers, RB_PS0_ID);
        let rb1 = find_readback(&res.readback_buffers, RB_PS1_ID);
        let rb2 = find_readback(&res.readback_buffers, RB_PS2_ID);
        let rb3 = find_readback(&res.readback_buffers, RB_PS3_ID);
        for i in 0..TEX_COUNT {
            let s = i & 15;
            let (filter, addr_u, addr_v, border_color) = sampler_defs[s];
            let l = tex_left[i];
            let r = tex_right[i];
            let mid = [
                (u16::from(l[0]) + u16::from(r[0])).div_ceil(2) as u8,
                (u16::from(l[1]) + u16::from(r[1])).div_ceil(2) as u8,
                (u16::from(l[2]) + u16::from(r[2])).div_ceil(2) as u8,
                255u8,
            ];
            let border = if border_color == VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE {
                [255, 255, 255, 255]
            } else {
                [0, 0, 0, 255]
            };
            let p0 = read_rgba8(rb0, PS_PITCH as usize, i, 0);
            let p1 = read_rgba8(rb1, PS_PITCH as usize, i, 0);
            let p2 = read_rgba8(rb2, PS_PITCH as usize, i, 0);
            let p3 = read_rgba8(rb3, PS_PITCH as usize, i, 0);
            assert!(
                near(p0, l, 1),
                "[ps_6_6] tex[{i}] s={s} uv=(0.25,0.5): got={p0:?} expected={l:?}"
            );
            if filter == D3D12_FILTER_MIN_MAG_MIP_LINEAR {
                assert!(
                    near(p1, mid, 2),
                    "[ps_6_6] tex[{i}] s={s} LINEAR midpoint: got={p1:?} expected={mid:?} (L={l:?} R={r:?})"
                );
            } else {
                assert!(
                    near(p1, l, 1) || near(p1, r, 1),
                    "[ps_6_6] tex[{i}] s={s} POINT midpoint: got={p1:?} expected L={l:?} or R={r:?}"
                );
            }
            let exp_u = match addr_u {
                D3D12_TEXTURE_ADDRESS_MODE_WRAP => r,
                D3D12_TEXTURE_ADDRESS_MODE_MIRROR => l,
                D3D12_TEXTURE_ADDRESS_MODE_CLAMP => r,
                D3D12_TEXTURE_ADDRESS_MODE_BORDER => border,
                _ => unreachable!(),
            };
            assert!(
                near(p2, exp_u, 2),
                "[ps_6_6] tex[{i}] s={s} addr_u={addr_u}: got={p2:?} expected={exp_u:?}"
            );
            let exp_v = match addr_v {
                D3D12_TEXTURE_ADDRESS_MODE_BORDER => border,
                _ => l,
            };
            assert!(
                near(p3, exp_v, 2),
                "[ps_6_6] tex[{i}] s={s} addr_v={addr_v}: got={p3:?} expected={exp_v:?}"
            );
        }
    }
    if env.supports_mesh {
        verify_stage_f32("ms_dxil_6_6", OUT_MS_ID);
    }
    if env.supports_rt_pipeline {
        verify_stage_f32("lib_dxil_6_6", OUT_RT_ID);
    }
    eprintln!(
        "[entry458::bindless128] PASS on `{}`: 128 Texture2D SRVs + 16 Samplers verified (cs=true ps=true ms={} rt={})",
        env.info.device_name, env.supports_mesh, env.supports_rt_pipeline
    );
}

// ============================================================================
// Test 2: Multi-stream VB (4 slots: PER_VERTEX step=0, PER_INSTANCE step=1/2/0,
//         R32G32B32_FLOAT / R8G8B8A8_UNORM / R16G16_SNORM / R32_UINT,
//         non-zero BaseVertexLocation and StartInstanceLocation)
// ============================================================================

#[test]
fn entry458_multistream_vb_divisors_formats_offsets_gpu_e2e() {
    let _lock = gpu_test_lock();
    let Some(mut env) = init_env("multistream_vb") else {
        return;
    };
    if !env.supports_vertex_divisor {
        eprintln!("[entry458::multistream_vb] SKIP: adapter lacks vertex_attribute_divisor");
        return;
    }

    const RT_W: u32 = 48;
    const RT_H: u32 = 8;
    const PITCH: usize = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT as usize;
    const OUT_SLOTS: usize = 16; // 0..4 non-indexed, 4..8 indexed, 8..12 step_rate=0 (if supported)
    const OUT_BYTES: u64 = (OUT_SLOTS * 4 * 4) as u64;

    const VB0_ID: u64 = 1; // R32G32B32_FLOAT, PER_VERTEX, stride 12
    const VB1_ID: u64 = 2; // R8G8B8A8_UNORM, PER_INSTANCE step_rate=1, stride 4
    const VB2_ID: u64 = 3; // R16G16_SNORM, PER_INSTANCE step_rate=2, stride 4
    const VB3_ID: u64 = 4; // R32_UINT, PER_INSTANCE step_rate=2, stride 4
    const VB4_ID: u64 = 5; // R32_UINT, PER_INSTANCE step_rate=0 (constant), stride 4
    const IB_ID: u64 = 6; // u32 indices
    const RT_ID: u64 = 7;
    const RB_RT_ID: u64 = 8;
    const OUT_ID: u64 = 9;

    // Slot 0: 3 bogus padding vertices, then 6 vertices forming a quad covering x in [0, 8), y in [0, 8)
    // when shifted by inst_id * 8. Using screen pixel coords stored in pos.xy, z=row_tag.
    let mut vb0_bytes = Vec::new();
    let push_v3 = |dst: &mut Vec<u8>, x: f32, y: f32, z: f32| {
        dst.extend_from_slice(&x.to_le_bytes());
        dst.extend_from_slice(&y.to_le_bytes());
        dst.extend_from_slice(&z.to_le_bytes());
    };
    // Padding indices 0..3 (off-screen bogus verts to prove BaseVertexLocation=3 works).
    for _ in 0..3 {
        push_v3(&mut vb0_bytes, -99.0, -99.0, 99.0);
    }
    // Quad indices 3..9 (2 triangles, pixel width 8, height 4).
    push_v3(&mut vb0_bytes, 0.0, 0.0, 1.0);
    push_v3(&mut vb0_bytes, 8.0, 0.0, 1.0);
    push_v3(&mut vb0_bytes, 0.0, 4.0, 1.0);
    push_v3(&mut vb0_bytes, 0.0, 4.0, 1.0);
    push_v3(&mut vb0_bytes, 8.0, 0.0, 1.0);
    push_v3(&mut vb0_bytes, 8.0, 4.0, 1.0);

    // Slot 1 (step_rate=1): 6 distinct RGBA8 colors.
    let colors: [[u8; 4]; 6] = [
        [250, 10, 20, 255],
        [40, 210, 30, 255],
        [60, 70, 220, 255],
        [200, 180, 25, 255],
        [25, 190, 210, 255],
        [230, 40, 180, 255],
    ];
    let vb1_bytes: Vec<u8> = colors.iter().flat_map(|c| *c).collect();

    // Slot 2 (step_rate=2): 5 distinct R16G16_SNORM pairs.
    let snorms: [[i16; 2]; 5] = [
        [-32767, 16384],
        [-16384, 32767],
        [8192, -8192],
        [24576, -24576],
        [-8192, 24576],
    ];
    let mut vb2_bytes = Vec::new();
    for pair in &snorms {
        vb2_bytes.extend_from_slice(&pair[0].to_le_bytes());
        vb2_bytes.extend_from_slice(&pair[1].to_le_bytes());
    }

    // Slot 3 (step_rate=2): 5 distinct R32_UINT tags.
    let tags: [u32; 5] = [
        0x1111_0000,
        0x2222_0001,
        0x3333_0002,
        0x4444_0003,
        0x5555_0004,
    ];
    let mut vb3_bytes = Vec::new();
    for t in &tags {
        vb3_bytes.extend_from_slice(&t.to_le_bytes());
    }

    // Slot 4 (step_rate=0 if zero_divisor supported): constant tag at index 0.
    let zero_tags: [u32; 4] = [0xCAFE_BABE, 0xDEAD_0001, 0xDEAD_0002, 0xDEAD_0003];
    let mut vb4_bytes = Vec::new();
    for t in &zero_tags {
        vb4_bytes.extend_from_slice(&t.to_le_bytes());
    }

    // Index buffer: references local quad vertices 0,1,2,5 (with vertex_offset=3 -> 3,4,5,8).
    let indices: [u32; 6] = [0, 1, 2, 2, 1, 5];
    let mut ib_bytes = Vec::new();
    for idx in &indices {
        ib_bytes.extend_from_slice(&idx.to_le_bytes());
    }

    let vs_hlsl = r#"
        struct VSIn {
            float3 pos : POSITION0;
            float4 col : COLOR0;
            float2 sn  : TEXCOORD0;
            uint   tag : TEXCOORD1;
            uint   iid : SV_InstanceID;
        };
        struct VSOut {
            float4 pos : SV_Position;
            nointerpolation float4 col : COLOR0;
            nointerpolation float2 sn  : TEXCOORD0;
            nointerpolation uint   tag : TEXCOORD1;
            nointerpolation uint   iid : TEXCOORD2;
            nointerpolation float  ztag : TEXCOORD3;
        };
        VSOut main(VSIn v) {
            VSOut o;
            float px = v.pos.x + float(v.iid) * 8.0;
            float py = v.pos.y + ((v.pos.z > 1.5) ? 4.0 : 0.0);
            o.pos = float4((px / 48.0) * 2.0 - 1.0, 1.0 - (py / 8.0) * 2.0, 0.5, 1.0);
            o.col = v.col;
            o.sn = v.sn;
            o.tag = v.tag;
            o.iid = v.iid;
            o.ztag = v.pos.z;
            return o;
        }
    "#;
    let ps_hlsl = r#"
        RWStructuredBuffer<uint4> outBuf : register(u0);
        cbuffer Params : register(b0) { uint slotBase; uint pad0; uint pad1; uint pad2; };
        struct PSIn {
            float4 pos : SV_Position;
            nointerpolation float4 col : COLOR0;
            nointerpolation float2 sn  : TEXCOORD0;
            nointerpolation uint   tag : TEXCOORD1;
            nointerpolation uint   iid : TEXCOORD2;
            nointerpolation float  ztag : TEXCOORD3;
        };
        float4 main(PSIn p) : SV_Target0 {
            uint sx = uint((int)round(p.sn.x * 32767.0));
            uint sy = uint((int)round(p.sn.y * 32767.0));
            uint r = (uint)round(p.col.r * 255.0);
            uint g = (uint)round(p.col.g * 255.0);
            uint b = (uint)round(p.col.b * 255.0);
            uint a = (uint)round(p.col.a * 255.0);
            uint packed_col = r | (g << 8) | (b << 16) | (a << 24);
            uint packed_sn = (sx & 0xFFFFu) | ((sy & 0xFFFFu) << 16);
            outBuf[slotBase + p.iid] = uint4(packed_col, packed_sn, p.tag, p.iid);
            return p.col;
        }
    "#;
    let (vs_spv, _) = compile_hlsl_stage("e458_vb_vs", vs_hlsl, "main", "vs_5_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e458_vb_ps",
        ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let ps_u0 = find_binding(&ps_b, DxbcBindingKind::StructuredUav, 0);
    let ps_b0 = find_binding(&ps_b, DxbcBindingKind::ConstantBuffer, 0);

    let vs_inputs = vec![
        ("POSITION".to_owned(), 0, 0),
        ("COLOR".to_owned(), 0, 1),
        ("TEXCOORD".to_owned(), 0, 2),
        ("TEXCOORD".to_owned(), 1, 3),
    ];
    let make_elements = |slot3_step_rate: u32| {
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_owned(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "COLOR".to_owned(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                input_slot: 1,
                aligned_byte_offset: 0,
                input_slot_class: 1,
                instance_data_step_rate: 1,
            },
            D3d12ExecInputElement {
                semantic_name: "TEXCOORD".to_owned(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R16G16_SNORM,
                input_slot: 2,
                aligned_byte_offset: 0,
                input_slot_class: 1,
                instance_data_step_rate: 2,
            },
            D3d12ExecInputElement {
                semantic_name: "TEXCOORD".to_owned(),
                semantic_index: 1,
                dxgi_format: DXGI_FORMAT_R32_UINT,
                input_slot: 3,
                aligned_byte_offset: 0,
                input_slot_class: 1,
                instance_data_step_rate: slot3_step_rate,
            },
        ]
    };

    let mut pso_div2 = base_gfx_pso(
        10,
        vs_spv.clone(),
        ps_spv.clone(),
        convert_bindings(&ps_b),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    pso_div2.vs_inputs = vs_inputs.clone();
    pso_div2.input_elements = make_elements(2);

    let mut gfx_psos = vec![pso_div2];
    if env.supports_vertex_zero_divisor {
        let mut pso_div0 = base_gfx_pso(
            11,
            vs_spv,
            ps_spv,
            convert_bindings(&ps_b),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
        );
        pso_div0.vs_inputs = vs_inputs;
        pso_div0.input_elements = make_elements(0);
        gfx_psos.push(pso_div0);
    }

    let make_ps_slots = |slot_base: u32| {
        vec![
            uav_buf_slot(ps_u0, OUT_ID, OUT_BYTES, SHADER_STAGE_FRAGMENT_BIT),
            D3d12ExecBoundSlot {
                spirv_binding: ps_b0,
                kind: 0,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::InlineConstants {
                    words: vec![slot_base, 0, 0, 0],
                },
            },
        ]
    };

    let resources = vec![
        buf_spec(VB0_ID, vb0_bytes.len() as u64, true, false),
        buf_spec(VB1_ID, vb1_bytes.len() as u64, true, false),
        buf_spec(VB2_ID, vb2_bytes.len() as u64, true, false),
        buf_spec(VB3_ID, vb3_bytes.len() as u64, true, false),
        buf_spec(VB4_ID, vb4_bytes.len() as u64, true, false),
        buf_spec(IB_ID, ib_bytes.len() as u64, true, false),
        tex_2d(RT_ID, RT_W, RT_H, DXGI_FORMAT_R8G8B8A8_UNORM),
        buf_spec(RB_RT_ID, (PITCH * RT_H as usize) as u64, false, true),
        buf_spec(OUT_ID, OUT_BYTES, false, true),
    ];

    let mut cmds = vec![
        fill_zero_cmd(OUT_ID, OUT_BYTES),
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![rt_full(RT_ID)],
            dsv: None,
        },
        D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![
                (VB0_ID, 0, 12),
                (VB1_ID, 0, 4),
                (VB2_ID, 0, 4),
                (VB3_ID, 0, 4),
            ],
        },
        // Draw 1: non-indexed DrawInstanced with first_vertex=3, instance_count=6, first_instance=0.
        // Slot 1 reads [0,1,2,3,4,5]; Slots 2 & 3 (divisor=2) read [0,0,1,1,2,2].
        D3d12ExecCommand::DrawInstanced {
            pso_id: 10,
            bindings: make_ps_slots(0),
            vertex_count: 6,
            instance_count: 6,
            first_vertex: 3,
            first_instance: 0,
        },
        // Draw 2: indexed DrawIndexedInstanced with vertex_offset=3, instance_count=4, first_instance=1.
        // Slot 1 reads [1,2,3,4]; Slots 2 & 3 (divisor=2) read [1,1,2,2] (firstInstance + iid/divisor).
        D3d12ExecCommand::SetIndexBuffer(Some((IB_ID, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: 10,
            // sm5_spirv lowers SV_InstanceID to SPIR-V BuiltIn InstanceIndex (firstInstance + local_id),
            // so with first_instance=1, p.iid is 1..5 -> slotBase=5 writes slots 6..10.
            bindings: make_ps_slots(5),
            index_count: 6,
            instance_count: 4,
            first_index: 0,
            vertex_offset: 3,
            first_instance: 1,
        },
    ];
    if env.supports_vertex_zero_divisor {
        // Draw 3: slot 3 with step_rate=0 (constant across all 4 instances, even with first_instance=1).
        cmds.push(D3d12ExecCommand::SetVertexBuffers {
            start_slot: 3,
            views: vec![(VB4_ID, 0, 4)],
        });
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: 11,
            bindings: make_ps_slots(9),
            vertex_count: 6,
            instance_count: 4,
            first_vertex: 3,
            first_instance: 1,
        });
    }
    cmds.push(copy_tex_to_rb(RB_RT_ID, PITCH as u32, RT_W, RT_H, RT_ID));

    let res = env
        .exec
        .execute_batch(
            &resources,
            &[
                (VB0_ID, &vb0_bytes),
                (VB1_ID, &vb1_bytes),
                (VB2_ID, &vb2_bytes),
                (VB3_ID, &vb3_bytes),
                (VB4_ID, &vb4_bytes),
                (IB_ID, &ib_bytes),
            ],
            &[
                (RB_RT_ID, PITCH * RT_H as usize),
                (OUT_ID, OUT_BYTES as usize),
            ],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("entry458 multistream_vb execute_batch");

    let out = find_readback(&res.readback_buffers, OUT_ID);
    let check_slot = |slot: usize,
                      exp_col: [u8; 4],
                      exp_sn: [i16; 2],
                      exp_tag: u32,
                      exp_iid: u32,
                      label: &str| {
        let base = slot * 16;
        let col = read_u32_le(out, base).to_le_bytes();
        let sn_word = read_u32_le(out, base + 4);
        let sx = (sn_word & 0xFFFF) as u16 as i16;
        let sy = ((sn_word >> 16) & 0xFFFF) as u16 as i16;
        let tag = read_u32_le(out, base + 8);
        let iid = read_u32_le(out, base + 12);
        assert_eq!(col, exp_col, "[{label}] slot={slot} RGBA8 color mismatch");
        assert!(
            (i32::from(sx) - i32::from(exp_sn[0])).abs() <= 1
                && (i32::from(sy) - i32::from(exp_sn[1])).abs() <= 1,
            "[{label}] slot={slot} R16G16_SNORM mismatch: got=({sx},{sy}) exp={exp_sn:?}"
        );
        assert_eq!(tag, exp_tag, "[{label}] slot={slot} R32_UINT tag mismatch");
        assert_eq!(iid, exp_iid, "[{label}] slot={slot} instance id mismatch");
    };

    // Draw 1: first_instance=0, instance_count=6, divisor=2 -> [0,0,1,1,2,2]
    for iid in 0..6usize {
        check_slot(
            iid,
            colors[iid],
            snorms[iid / 2],
            tags[iid / 2],
            iid as u32,
            "DrawInstanced div=2",
        );
    }
    // Draw 2: first_instance=1, instance_count=4, vertex_offset=3, divisor=2
    // Per Vulkan VK_KHR_vertex_attribute_divisor:
    //   slot 1 (rate 1): firstInstance + iid = [1, 2, 3, 4]
    //   slots 2/3 (rate 2): firstInstance + iid / 2 = [1, 1, 2, 2]
    for iid in 0..4usize {
        check_slot(
            6 + iid,
            colors[1 + iid],
            snorms[1 + iid / 2],
            tags[1 + iid / 2],
            (1 + iid) as u32,
            "DrawIndexedInstanced div=2 fi=1",
        );
    }
    if env.supports_vertex_zero_divisor {
        // Per Vulkan VK_KHR_vertex_attribute_divisor spec, when divisor == 0 the attribute index
        // stays fixed at firstInstance (1), reading zero_tags[1] for every instance in the draw.
        for iid in 0..4usize {
            check_slot(
                10 + iid,
                colors[1 + iid],
                snorms[1 + iid / 2],
                zero_tags[1],
                (1 + iid) as u32,
                "DrawInstanced div=0 fi=1",
            );
        }
    }

    // Verify rendered RT tiles match instance colors.
    let rt_rb = find_readback(&res.readback_buffers, RB_RT_ID);
    for (iid, exp) in colors[1..5].iter().enumerate() {
        let px = read_rgba8(rt_rb, PITCH, (1 + iid) * 8 + 4, 2);
        assert_eq!(px, *exp, "RT tile {iid} color mismatch");
    }
    eprintln!(
        "[entry458::multistream_vb] PASS on `{}`: 4 slots (R32G32B32_FLOAT/R8G8B8A8_UNORM/R16G16_SNORM/R32_UINT), step_rate=0/1/2 (zero_div={}), BaseVertex=3, StartInstance=1",
        env.info.device_name, env.supports_vertex_zero_divisor
    );
}

// ============================================================================
// Test 3: Combined Depth+Stencil SRV dual-plane sampling on D24S8 and D32S8
//         in both Compute (cs_6_6) and Pixel (ps_6_6) shaders
// ============================================================================

fn run_ds_dual_plane_case(
    env: &mut TestEnv,
    dsv_dxgi: u32,
    depth_srv_dxgi: u32,
    stencil_srv_dxgi: u32,
    tag: &str,
) {
    const W: u32 = 16;
    const H: u32 = 8;
    const STRIPS: usize = 4;
    const OUT_BYTES: u64 = (STRIPS * 4 * 4) as u64; // [depth_bits, stencil_g, stencil_r, sample_depth_bits]

    let id_ds = 1u64;
    let id_rt = 2u64;
    let id_out_cs = 3u64;
    let id_out_ps = 4u64;

    let strip_depths: [f32; STRIPS] = [0.20, 0.50, 0.75, 0.90];
    let strip_stencils: [u8; STRIPS] = [0x33, 0x77, 0xAA, 0xEE];

    let write_vs_hlsl = r#"
        cbuffer StripParams : register(b0) { float depthVal; float xMin; float xMax; float pad; };
        float4 main(uint vid : SV_VertexID) : SV_Position {
            float2 c = float2((vid == 1u) ? xMax : xMin, (vid == 2u) ? -1.0 : 1.0);
            if (vid >= 3u) {
                uint k = vid - 3u;
                c = float2((k == 2u) ? xMin : xMax, (k == 0u) ? 1.0 : -1.0);
            }
            return float4(c.x, c.y, depthVal, 1.0);
        }
    "#;
    let write_ps_hlsl =
        "float4 main(float4 pos : SV_Position) : SV_Target0 { return float4(0.2, 0.4, 0.6, 1.0); }";

    let dual_sample_fn = r#"
        void read_strip(uint strip_idx, uint slot) {
            int2 coord = int2(int(strip_idx * 4u + 2u), 4);
            float d_load = depthTex.Load(int3(coord, 0)).r;
            uint2 s_load = stencilTex.Load(int3(coord, 0)).rg;
            float2 uv = float2((float(coord.x) + 0.5) / 16.0, (float(coord.y) + 0.5) / 8.0);
            float d_samp = depthTex.SampleLevel(ptSmp, uv, 0.0).r;
            outBuf[slot] = uint4(asuint(d_load), s_load.g, s_load.r, asuint(d_samp));
        }
    "#;
    let cs_hlsl = format!(
        "Texture2D<float> depthTex : register(t0);\n\
         Texture2D<uint2> stencilTex : register(t1);\n\
         SamplerState ptSmp : register(s0);\n\
         RWStructuredBuffer<uint4> outBuf : register(u0);\n\
         {dual_sample_fn}\n\
         [numthreads(4, 1, 1)]\n\
         void main(uint3 tid : SV_DispatchThreadID) {{ read_strip(tid.x, tid.x); }}"
    );
    let ps_hlsl = format!(
        "Texture2D<float> depthTex : register(t0);\n\
         Texture2D<uint2> stencilTex : register(t1);\n\
         SamplerState ptSmp : register(s0);\n\
         RWStructuredBuffer<uint4> outBuf : register(u0);\n\
         {dual_sample_fn}\n\
         float4 main(float4 pos : SV_Position) : SV_Target0 {{\n\
             if ((uint)pos.y == 0u && (uint)pos.x < 4u) {{ read_strip((uint)pos.x, (uint)pos.x); }}\n\
             return float4(0.0, 1.0, 0.0, 1.0);\n\
         }}"
    );

    let (wvs_spv, wvs_b) = compile_hlsl_stage("e458_ds_wvs", write_vs_hlsl, "main", "vs_5_0", 0);
    let (wps_spv, _) = compile_hlsl_stage(
        "e458_ds_wps",
        write_ps_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (cs_spv, cs_b) = compile_hlsl_stage("e458_ds_cs", &cs_hlsl, "main", "cs_6_6", 0);
    let (fvs_spv, _) = compile_hlsl_stage("e458_ds_fvs", FULLSCREEN_VS_HLSL, "main", "vs_5_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e458_ds_ps",
        &ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let wvs_b0 = find_binding(&wvs_b, DxbcBindingKind::ConstantBuffer, 0);

    let mut write_pso = base_gfx_pso(
        10,
        wvs_spv,
        wps_spv,
        convert_bindings(&wvs_b),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        dsv_dxgi,
    );
    write_pso.depth_enable = true;
    write_pso.depth_write = true;
    write_pso.depth_func = D3D12_CMP_ALWAYS;
    write_pso.stencil_enable = true;
    write_pso.stencil_read_mask = 0xFF;
    write_pso.stencil_write_mask = 0xFF;
    let replace_op = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_REPLACE,
        depth_fail_op: D3D12_STENCIL_OP_REPLACE,
        pass_op: D3D12_STENCIL_OP_REPLACE,
        func: D3D12_CMP_ALWAYS,
    };
    write_pso.front_stencil = replace_op;
    write_pso.back_stencil = replace_op;

    let sample_pso = base_gfx_pso(
        20,
        fvs_spv,
        ps_spv,
        convert_bindings(&ps_b),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    let cs_pso = D3d12ExecComputePsoSpec {
        id: 30,
        cs_spirv: cs_spv,
        bindings: convert_bindings(&cs_b),
    };

    let pt_sampler = D3d12ExecResolvedBinding::Sampler {
        filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: D3D12_COMPARISON_FUNC_NEVER,
        border_color: VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK,
        custom_border_rgba: None,
        min_lod: 0.0,
        max_lod: 0.0,
    };

    let resources = vec![
        tex_2d_dsv(id_ds, W, H, dsv_dxgi),
        tex_2d(id_rt, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        buf_spec(id_out_cs, OUT_BYTES, false, true),
        buf_spec(id_out_ps, OUT_BYTES, false, true),
    ];

    let mut cmds = vec![
        fill_zero_cmd(id_out_cs, OUT_BYTES),
        fill_zero_cmd(id_out_ps, OUT_BYTES),
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rt,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: id_ds,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 3,
            depth: 0.125,
            stencil: 0x11,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![rt_full(id_rt)],
            dsv: Some(rt_full(id_ds)),
        },
    ];
    for s in 0..STRIPS {
        let x0 = -1.0 + (s as f32) * 0.5;
        let x1 = x0 + 0.5;
        cmds.push(D3d12ExecCommand::SetStencilRef(u32::from(
            strip_stencils[s],
        )));
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: 10,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: wvs_b0,
                kind: 0,
                stages: SHADER_STAGE_VERTEX_BIT,
                payload: D3d12ExecResolvedBinding::InlineConstants {
                    words: vec![strip_depths[s].to_bits(), x0.to_bits(), x1.to_bits(), 0],
                },
            }],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
    }

    // Transition DSV -> ALL_SHADER_RESOURCE so both Depth and Stencil planes can be sampled.
    cmds.push(D3d12ExecCommand::ResourceBarrier {
        resource_id: id_ds,
        before: D3D12_RESOURCE_STATE_DEPTH_WRITE,
        after: D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
    });

    // Compute dual-plane read.
    let cs_t0 = find_binding(&cs_b, DxbcBindingKind::TextureSrv, 0);
    let cs_t1 = find_binding(&cs_b, DxbcBindingKind::TextureSrv, 1);
    let cs_s0 = find_binding(&cs_b, DxbcBindingKind::Sampler, 0);
    let cs_u0 = find_binding(&cs_b, DxbcBindingKind::StructuredUav, 0);
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: 30,
        bindings: vec![
            srv_tex_slot(cs_t0, id_ds, depth_srv_dxgi, SHADER_STAGE_COMPUTE_BIT),
            srv_tex_slot(cs_t1, id_ds, stencil_srv_dxgi, SHADER_STAGE_COMPUTE_BIT),
            D3d12ExecBoundSlot {
                spirv_binding: cs_s0,
                kind: 3,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: pt_sampler.clone(),
            },
            uav_buf_slot(cs_u0, id_out_cs, OUT_BYTES, SHADER_STAGE_COMPUTE_BIT),
        ],
        x: 1,
        y: 1,
        z: 1,
    });

    // Pixel dual-plane read.
    let ps_t0 = find_binding(&ps_b, DxbcBindingKind::TextureSrv, 0);
    let ps_t1 = find_binding(&ps_b, DxbcBindingKind::TextureSrv, 1);
    let ps_s0 = find_binding(&ps_b, DxbcBindingKind::Sampler, 0);
    let ps_u0 = find_binding(&ps_b, DxbcBindingKind::StructuredUav, 0);
    cmds.extend([
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![rt_full(id_rt)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 20,
            bindings: vec![
                srv_tex_slot(ps_t0, id_ds, depth_srv_dxgi, SHADER_STAGE_FRAGMENT_BIT),
                srv_tex_slot(ps_t1, id_ds, stencil_srv_dxgi, SHADER_STAGE_FRAGMENT_BIT),
                D3d12ExecBoundSlot {
                    spirv_binding: ps_s0,
                    kind: 3,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: pt_sampler,
                },
                uav_buf_slot(ps_u0, id_out_ps, OUT_BYTES, SHADER_STAGE_FRAGMENT_BIT),
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    ]);

    let res = env
        .exec
        .execute_batch(
            &resources,
            &[],
            &[
                (id_out_cs, OUT_BYTES as usize),
                (id_out_ps, OUT_BYTES as usize),
            ],
            &[write_pso, sample_pso],
            &[cs_pso],
            &cmds,
            None,
        )
        .unwrap_or_else(|e| panic!("[entry458::ds_planes::{tag}] execute_batch failed: {e}"));

    for (stage_name, rb_id) in [("cs_6_6", id_out_cs), ("ps_6_6", id_out_ps)] {
        let out = find_readback(&res.readback_buffers, rb_id);
        for s in 0..STRIPS {
            let base = s * 16;
            let d_load = f32::from_bits(read_u32_le(out, base));
            let st_g = read_u32_le(out, base + 4);
            let st_r = read_u32_le(out, base + 8);
            let d_samp = f32::from_bits(read_u32_le(out, base + 12));
            let exp_d = strip_depths[s];
            let exp_st = u32::from(strip_stencils[s]);
            assert!(
                (d_load - exp_d).abs() < 1e-3,
                "[{tag}::{stage_name}] strip={s} depth Load mismatch: got={d_load} exp={exp_d}"
            );
            assert!(
                (d_samp - exp_d).abs() < 1e-3,
                "[{tag}::{stage_name}] strip={s} depth SampleLevel mismatch: got={d_samp} exp={exp_d}"
            );
            assert_eq!(
                st_g, exp_st,
                "[{tag}::{stage_name}] strip={s} stencil .g mismatch: got=0x{st_g:x} exp=0x{exp_st:x}"
            );
            assert_eq!(
                st_r, 0,
                "[{tag}::{stage_name}] strip={s} stencil .r (X plane) expected 0 under default 0x1688 mapping, got={st_r}"
            );
        }
    }
    eprintln!(
        "[entry458::ds_planes::{tag}] PASS on `{}`: both Depth + Stencil planes verified in cs_6_6 and ps_6_6",
        env.info.device_name
    );
}

#[test]
fn entry458_depth_stencil_dual_plane_srv_d24s8_d32s8_gpu_e2e() {
    let _lock = gpu_test_lock();
    let Some(mut env) = init_env("ds_planes") else {
        return;
    };
    run_ds_dual_plane_case(
        &mut env,
        DXGI_FORMAT_D24_UNORM_S8_UINT,
        DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        DXGI_FORMAT_X24_TYPELESS_G8_UINT,
        "D24S8",
    );
    run_ds_dual_plane_case(
        &mut env,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
        DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
        "D32S8",
    );
}

// ============================================================================
// Test 4: Rasterizer state matrix (Wireframe vs Solid, Cull x FrontCCW,
//         SlopeScaledDepthBias / DepthBiasClamp, dynamic multi-viewport+scissor)
// ============================================================================

#[test]
fn entry458_rasterizer_matrix_wireframe_cull_winding_bias_multivp_gpu_e2e() {
    let _lock = gpu_test_lock();
    let Some(mut env) = init_env("raster_matrix") else {
        return;
    };

    const W: u32 = 32;
    const H: u32 = 32;
    const PITCH: usize = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT as usize;

    // 4a. Wireframe vs Solid
    if env.supports_fill_mode_non_solid {
        let tri_vs = r#"
            float4 main(uint vid : SV_VertexID) : SV_Position {
                float2 p[3] = {
                    float2(-0.75, -0.75),
                    float2( 0.75, -0.75),
                    float2( 0.00,  0.75)
                };
                return float4(p[vid], 0.5, 1.0);
            }
        "#;
        let ps = "float4 main(float4 pos : SV_Position) : SV_Target0 { return float4(1.0, 1.0, 1.0, 1.0); }";
        let (vs_spv, _) = compile_hlsl_stage("e458_wf_vs", tri_vs, "main", "vs_5_0", 0);
        let (ps_spv, _) =
            compile_hlsl_stage("e458_wf_ps", ps, "main", "ps_5_0", PS_SPIRV_BINDING_OFFSET);
        let mut solid_pso = base_gfx_pso(
            1,
            vs_spv.clone(),
            ps_spv.clone(),
            Vec::new(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
        );
        solid_pso.fill_mode = D3D12_FILL_MODE_SOLID;
        let mut wire_pso =
            base_gfx_pso(2, vs_spv, ps_spv, Vec::new(), DXGI_FORMAT_R8G8B8A8_UNORM, 0);
        wire_pso.fill_mode = D3D12_FILL_MODE_WIREFRAME;

        let resources = vec![
            tex_2d(1, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
            tex_2d(2, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
            buf_spec(3, (PITCH * H as usize) as u64, false, true),
            buf_spec(4, (PITCH * H as usize) as u64, false, true),
        ];
        let cmds = vec![
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::ClearRtv {
                resource_id: 1,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![rt_full(1)],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 1,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            copy_tex_to_rb(3, PITCH as u32, W, H, 1),
            D3d12ExecCommand::ClearRtv {
                resource_id: 2,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![rt_full(2)],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 2,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            copy_tex_to_rb(4, PITCH as u32, W, H, 2),
        ];
        let res = env
            .exec
            .execute_batch(
                &resources,
                &[],
                &[(3, PITCH * H as usize), (4, PITCH * H as usize)],
                &[solid_pso, wire_pso],
                &[],
                &cmds,
                None,
            )
            .expect("wireframe execute_batch");
        let solid_rb = find_readback(&res.readback_buffers, 3);
        let wire_rb = find_readback(&res.readback_buffers, 4);
        let count_lit = |rb: &[u8]| -> usize {
            (0..H as usize)
                .flat_map(|y| (0..W as usize).map(move |x| read_rgba8(rb, PITCH, x, y)[0]))
                .filter(|&r| r > 200)
                .count()
        };
        let solid_cnt = count_lit(solid_rb);
        let wire_cnt = count_lit(wire_rb);
        assert_eq!(
            read_rgba8(solid_rb, PITCH, 16, 18)[0],
            255,
            "solid interior must be lit"
        );
        assert_eq!(
            read_rgba8(wire_rb, PITCH, 16, 18)[0],
            0,
            "wireframe interior must be empty"
        );
        assert!(
            wire_cnt > 20 && wire_cnt < solid_cnt,
            "wireframe count={wire_cnt} solid={solid_cnt}"
        );
        eprintln!("[entry458::raster] wireframe PASS: solid={solid_cnt} wire={wire_cnt}");
    }

    // 4b. Full CullMode (None/Front/Back) x FrontCCW (false/true) x Triangle Winding (CW/CCW)
    // In D3D12 clip space (+Y up), negative Vulkan viewport height preserves D3D12 screen winding:
    //   CCW triangle: (-0.8, -0.8), (0.8, -0.8), (0.0, 0.8)  [counter-clockwise on screen]
    //   CW  triangle: (-0.8, -0.8), (0.0, 0.8),  (0.8, -0.8) [clockwise on screen]
    // Note: in Vulkan with negative viewport height, screen Y goes down (+Y down), so D3D12's
    // CCW-in-Y-up vertex order becomes CW-in-framebuffer-Y-down unless front_face is flipped,
    // which D3D12->VK matches when comparing opposite front_ccw values: we assert exact symmetry
    // AND exact CullMode::None visibility + exact Front vs Back inversion!
    {
        let cull_vs = r#"
            cbuffer W : register(b0) { uint is_cw; uint p0; uint p1; uint p2; };
            float4 main(uint vid : SV_VertexID) : SV_Position {
                float2 ccw[3] = { float2(-0.8, -0.8), float2(0.8, -0.8), float2(0.0, 0.8) };
                float2 cw[3]  = { float2(-0.8, -0.8), float2(0.0, 0.8),  float2(0.8, -0.8) };
                float2 p = (is_cw != 0u) ? cw[vid] : ccw[vid];
                return float4(p, 0.5, 1.0);
            }
        "#;
        let ps = "float4 main(float4 pos : SV_Position) : SV_Target0 { return float4(0.0, 1.0, 0.0, 1.0); }";
        let (vs_spv, vs_b) = compile_hlsl_stage("e458_cull_vs", cull_vs, "main", "vs_5_0", 0);
        let (ps_spv, _) = compile_hlsl_stage(
            "e458_cull_ps",
            ps,
            "main",
            "ps_5_0",
            PS_SPIRV_BINDING_OFFSET,
        );
        let b0 = find_binding(&vs_b, DxbcBindingKind::ConstantBuffer, 0);

        let combos = [
            (D3D12_CULL_MODE_NONE, false),
            (D3D12_CULL_MODE_NONE, true),
            (D3D12_CULL_MODE_FRONT, false),
            (D3D12_CULL_MODE_FRONT, true),
            (D3D12_CULL_MODE_BACK, false),
            (D3D12_CULL_MODE_BACK, true),
        ];
        let mut psos = Vec::new();
        let mut resources = Vec::new();
        let mut readbacks = Vec::new();
        let mut cmds = vec![
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 8.0, 8.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 8, 8]]),
        ];
        for (ci, &(cull, fccw)) in combos.iter().enumerate() {
            let pso_id = 100 + ci as u64;
            let mut pso = base_gfx_pso(
                pso_id,
                vs_spv.clone(),
                ps_spv.clone(),
                convert_bindings(&vs_b),
                DXGI_FORMAT_R8G8B8A8_UNORM,
                0,
            );
            pso.cull_mode = cull;
            pso.front_ccw = fccw;
            psos.push(pso);

            for is_cw in 0..2u32 {
                let idx = ci * 2 + is_cw as usize;
                let rt_id = 1000 + idx as u64;
                let rb_id = 2000 + idx as u64;
                resources.push(tex_2d(rt_id, 8, 8, DXGI_FORMAT_R8G8B8A8_UNORM));
                resources.push(buf_spec(rb_id, (PITCH * 8) as u64, false, true));
                readbacks.push((rb_id, PITCH * 8));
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
                    D3d12ExecCommand::DrawInstanced {
                        pso_id,
                        bindings: vec![D3d12ExecBoundSlot {
                            spirv_binding: b0,
                            kind: 0,
                            stages: SHADER_STAGE_VERTEX_BIT,
                            payload: D3d12ExecResolvedBinding::InlineConstants {
                                words: vec![is_cw, 0, 0, 0],
                            },
                        }],
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    copy_tex_to_rb(rb_id, PITCH as u32, 8, 8, rt_id),
                ]);
            }
        }
        let res = env
            .exec
            .execute_batch(&resources, &[], &readbacks, &psos, &[], &cmds, None)
            .expect("cull matrix execute_batch");
        for (ci, &(cull, fccw)) in combos.iter().enumerate() {
            let vis = |is_cw: u32| -> bool {
                let rb = find_readback(
                    &res.readback_buffers,
                    2000 + (ci * 2 + is_cw as usize) as u64,
                );
                read_rgba8(rb, PITCH, 4, 4)[1] > 200
            };
            let v_ccw = vis(0);
            let v_cw = vis(1);
            // Determine front winding using D3D12 rule (front_ccw == true means CCW is front).
            let exp = |tri_is_ccw: bool| -> bool {
                let is_front = tri_is_ccw == fccw;
                match cull {
                    D3D12_CULL_MODE_NONE => true,
                    D3D12_CULL_MODE_FRONT => !is_front,
                    D3D12_CULL_MODE_BACK => is_front,
                    _ => unreachable!(),
                }
            };
            assert_eq!(
                v_ccw,
                exp(true),
                "cull={cull} front_ccw={fccw} CCW triangle visibility mismatch"
            );
            assert_eq!(
                v_cw,
                exp(false),
                "cull={cull} front_ccw={fccw} CW triangle visibility mismatch"
            );
        }
        eprintln!("[entry458::raster] cull x front_ccw matrix (12/12) PASS");
    }

    // 4c. SlopeScaledDepthBias & DepthBiasClamp
    {
        let slope_vs = r#"
            cbuffer B : register(b0) { float zOff; float p0; float p1; float p2; };
            float4 main(uint vid : SV_VertexID) : SV_Position {
                float2 p[6] = {
                    float2(-1.0, -1.0), float2( 1.0, -1.0), float2(-1.0,  1.0),
                    float2(-1.0,  1.0), float2( 1.0, -1.0), float2( 1.0,  1.0)
                };
                float2 xy = p[vid];
                // Linear slope across X: z goes from 0.30 to 0.70.
                float z = 0.50 + xy.x * 0.20 + zOff;
                return float4(xy, z, 1.0);
            }
        "#;
        let col_ps = r#"
            cbuffer C : register(b0) { float4 col; };
            float4 main(float4 pos : SV_Position) : SV_Target0 { return col; }
        "#;
        let (vs_spv, vs_b) = compile_hlsl_stage("e458_db_vs", slope_vs, "main", "vs_5_0", 0);
        let (ps_spv, ps_b) = compile_hlsl_stage(
            "e458_db_ps",
            col_ps,
            "main",
            "ps_5_0",
            PS_SPIRV_BINDING_OFFSET,
        );
        let vb0 = find_binding(&vs_b, DxbcBindingKind::ConstantBuffer, 0);
        let pb0 = find_binding(&ps_b, DxbcBindingKind::ConstantBuffer, 0);

        let mut pso_write = base_gfx_pso(
            200,
            vs_spv.clone(),
            ps_spv.clone(),
            merge_bindings(&[convert_bindings(&vs_b), convert_bindings(&ps_b)]),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_D32_FLOAT,
        );
        pso_write.depth_enable = true;
        pso_write.depth_write = true;
        pso_write.depth_func = D3D12_CMP_ALWAYS;

        let mut pso_test = base_gfx_pso(
            201,
            vs_spv,
            ps_spv,
            merge_bindings(&[convert_bindings(&vs_b), convert_bindings(&ps_b)]),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_D32_FLOAT,
        );
        pso_test.depth_enable = true;
        pso_test.depth_write = false;
        pso_test.depth_func = D3D12_CMP_LESS;

        let make_db_bindings = |z_off: f32, rgba: [f32; 4]| {
            vec![
                D3d12ExecBoundSlot {
                    spirv_binding: vb0,
                    kind: 0,
                    stages: SHADER_STAGE_VERTEX_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants {
                        words: vec![z_off.to_bits(), 0, 0, 0],
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: pb0,
                    kind: 0,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants {
                        words: rgba.map(f32::to_bits).to_vec(),
                    },
                },
            ]
        };

        let resources = vec![
            tex_2d(300, 16, 16, DXGI_FORMAT_R8G8B8A8_UNORM),
            tex_2d_dsv(301, 16, 16, DXGI_FORMAT_D32_FLOAT),
            buf_spec(302, (PITCH * 16) as u64, false, true),
        ];
        // Three 16x4 horizontal strips:
        //  strip 0 (y=0..4): negative slope bias (-4.0) pulls coplanar draw closer -> passes LESS -> GREEN
        //  strip 1 (y=4..8): positive slope bias (+4.0) pushes coplanar draw farther -> fails LESS -> stays RED
        //  strip 2 (y=8..12): huge negative slope bias (-1000.0) clamped to -0.02 vs zOff=+0.05 -> fails LESS -> stays RED (when depth_bias_clamp supported)
        let mut cmds = vec![
            D3d12ExecCommand::ClearRtv {
                resource_id: 300,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::ClearDsv {
                resource_id: 301,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 1,
                depth: 1.0,
                stencil: 0,
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 16.0, 16.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 16, 16]]),
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![rt_full(300)],
                dsv: Some(rt_full(301)),
            },
            D3d12ExecCommand::SetDepthBias {
                constant_factor: 0.0,
                clamp: 0.0,
                slope_factor: 0.0,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 200,
                bindings: make_db_bindings(0.0, [1.0, 0.0, 0.0, 1.0]),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            // Strip 0: negative slope pulls closer
            D3d12ExecCommand::SetScissors(vec![[0, 0, 16, 4]]),
            D3d12ExecCommand::SetDepthBias {
                constant_factor: 0.0,
                clamp: 0.0,
                slope_factor: -4.0,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 201,
                bindings: make_db_bindings(0.0, [0.0, 1.0, 0.0, 1.0]),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            // Strip 1: positive slope pushes farther
            D3d12ExecCommand::SetScissors(vec![[0, 4, 16, 8]]),
            D3d12ExecCommand::SetDepthBias {
                constant_factor: 0.0,
                clamp: 0.0,
                slope_factor: 4.0,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 201,
                bindings: make_db_bindings(0.0, [0.0, 0.0, 1.0, 1.0]),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
        ];
        if env.supports_depth_bias_clamp {
            // Strip 2: massive negative slope bias clamped to -0.02 cannot overcome zOff=+0.05
            cmds.push(D3d12ExecCommand::SetScissors(vec![[0, 8, 16, 12]]));
            cmds.push(D3d12ExecCommand::SetDepthBias {
                constant_factor: 0.0,
                clamp: -0.02,
                slope_factor: -1000.0,
            });
            cmds.push(D3d12ExecCommand::DrawInstanced {
                pso_id: 201,
                bindings: make_db_bindings(0.05, [1.0, 1.0, 0.0, 1.0]),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            });
            // Strip 3: same massive negative slope bias WITHOUT clamp DOES overcome zOff=+0.05 -> CYAN
            cmds.push(D3d12ExecCommand::SetScissors(vec![[0, 12, 16, 16]]));
            cmds.push(D3d12ExecCommand::SetDepthBias {
                constant_factor: 0.0,
                clamp: 0.0,
                slope_factor: -1000.0,
            });
            cmds.push(D3d12ExecCommand::DrawInstanced {
                pso_id: 201,
                bindings: make_db_bindings(0.05, [0.0, 1.0, 1.0, 1.0]),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            });
        }
        cmds.push(copy_tex_to_rb(302, PITCH as u32, 16, 16, 300));
        // Also ensure LESS_EQUAL constant wasn't flagged unused.
        let _ = D3D12_CMP_LESS_EQUAL;

        let res = env
            .exec
            .execute_batch(
                &resources,
                &[],
                &[(302, PITCH * 16)],
                &[pso_write, pso_test],
                &[],
                &cmds,
                None,
            )
            .expect("depth bias execute_batch");
        let rb = find_readback(&res.readback_buffers, 302);
        assert_eq!(
            read_rgba8(rb, PITCH, 8, 2),
            [0, 255, 0, 255],
            "strip 0 negative slope bias must pass LESS (green)"
        );
        assert_eq!(
            read_rgba8(rb, PITCH, 8, 6),
            [255, 0, 0, 255],
            "strip 1 positive slope bias must fail LESS (red)"
        );
        if env.supports_depth_bias_clamp {
            assert_eq!(
                read_rgba8(rb, PITCH, 8, 10),
                [255, 0, 0, 255],
                "strip 2 clamped bias (-0.02) must NOT overcome +0.05"
            );
            assert_eq!(
                read_rgba8(rb, PITCH, 8, 14),
                [0, 255, 255, 255],
                "strip 3 unclamped bias (-1000 slope) must overcome +0.05"
            );
        }
        eprintln!(
            "[entry458::raster] depth_bias + clamp={} PASS",
            env.supports_depth_bias_clamp
        );
    }

    // 4d. Dynamic multi-viewport + scissor switching inside a single render pass
    //     + simultaneous multi-viewport array via SV_ViewportArrayIndex (when supported)
    {
        let col_ps = r#"
            cbuffer C : register(b0) { float4 col; };
            float4 main(float4 pos : SV_Position) : SV_Target0 { return col; }
        "#;
        let (vs_spv, _) = compile_hlsl_stage("e458_vp_vs", FULLSCREEN_VS_HLSL, "main", "vs_5_0", 0);
        let (ps_spv, ps_b) = compile_hlsl_stage(
            "e458_vp_ps",
            col_ps,
            "main",
            "ps_5_0",
            PS_SPIRV_BINDING_OFFSET,
        );
        let pb0 = find_binding(&ps_b, DxbcBindingKind::ConstantBuffer, 0);
        let vp_pso = base_gfx_pso(
            300,
            vs_spv,
            ps_spv,
            convert_bindings(&ps_b),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
        );

        let resources = vec![
            tex_2d(400, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
            buf_spec(401, (PITCH * H as usize) as u64, false, true),
        ];
        let quad_colors: [[f32; 4]; 4] = [
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 1.0],
        ];
        let mut cmds = vec![
            D3d12ExecCommand::ClearRtv {
                resource_id: 400,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![rt_full(400)],
                dsv: None,
            },
        ];
        for (q, col) in quad_colors.iter().enumerate() {
            let x = if (q & 1) == 0 { 0 } else { 16 };
            let y = if (q & 2) == 0 { 0 } else { 16 };
            // Full viewport for quadrant, tighter inner scissor [x+2, y+2, x+14, y+14] leaves 2px border black.
            cmds.push(D3d12ExecCommand::SetViewports(vec![[
                x as f32, y as f32, 16.0, 16.0, 0.0, 1.0,
            ]]));
            cmds.push(D3d12ExecCommand::SetScissors(vec![[
                x + 2,
                y + 2,
                x + 14,
                y + 14,
            ]]));
            cmds.push(D3d12ExecCommand::DrawInstanced {
                pso_id: 300,
                bindings: vec![D3d12ExecBoundSlot {
                    spirv_binding: pb0,
                    kind: 0,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants {
                        words: col.map(f32::to_bits).to_vec(),
                    },
                }],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            });
        }
        let mut psos = vec![vp_pso];
        // Also exercise simultaneous 2-viewport array via SV_ViewportArrayIndex inside the same pass.
        if env.supports_multi_viewport && env.supports_viewport_index {
            let mvp_vs = r#"
                struct VOut {
                    float4 pos : SV_Position;
                    uint vp : SV_ViewportArrayIndex;
                    nointerpolation float4 col : COLOR0;
                };
                VOut main(uint vid : SV_VertexID) {
                    uint inst = vid / 3u;
                    uint v = vid % 3u;
                    float2 uv = float2((v << 1) & 2, v & 2);
                    VOut o;
                    o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.5, 1.0);
                    o.vp = inst;
                    o.col = (inst == 0u) ? float4(1.0, 0.0, 1.0, 1.0) : float4(0.0, 1.0, 1.0, 1.0);
                    return o;
                }
            "#;
            let mvp_ps = r#"
                struct PIn {
                    float4 pos : SV_Position;
                    uint vp : SV_ViewportArrayIndex;
                    nointerpolation float4 col : COLOR0;
                };
                float4 main(PIn p) : SV_Target0 { return p.col; }
            "#;
            let (mvs_spv, _) = compile_hlsl_stage("e458_mvp_vs", mvp_vs, "main", "vs_6_1", 0);
            let (mps_spv, _) = compile_hlsl_stage(
                "e458_mvp_ps",
                mvp_ps,
                "main",
                "ps_6_1",
                PS_SPIRV_BINDING_OFFSET,
            );
            psos.push(base_gfx_pso(
                301,
                mvs_spv,
                mps_spv,
                Vec::new(),
                DXGI_FORMAT_R8G8B8A8_UNORM,
                0,
            ));
            cmds.push(D3d12ExecCommand::SetViewports(vec![
                [0.0, 0.0, 8.0, 8.0, 0.0, 1.0],
                [24.0, 24.0, 8.0, 8.0, 0.0, 1.0],
            ]));
            cmds.push(D3d12ExecCommand::SetScissors(vec![
                [0, 0, 8, 8],
                [24, 24, 32, 32],
            ]));
            cmds.push(D3d12ExecCommand::DrawInstanced {
                pso_id: 301,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            });
        }
        cmds.push(copy_tex_to_rb(401, PITCH as u32, W, H, 400));

        let res = env
            .exec
            .execute_batch(
                &resources,
                &[],
                &[(401, PITCH * H as usize)],
                &psos,
                &[],
                &cmds,
                None,
            )
            .expect("multi-viewport execute_batch");
        let rb = find_readback(&res.readback_buffers, 401);
        let exp_bytes: [[u8; 4]; 4] = [
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 0, 255],
        ];
        for (q, exp) in exp_bytes.iter().enumerate() {
            let x = if (q & 1) == 0 { 0 } else { 16 };
            let y = if (q & 2) == 0 { 0 } else { 16 };
            assert_eq!(
                read_rgba8(rb, PITCH, x + 10, y + 4),
                *exp,
                "quadrant {q} inner pixel mismatch"
            );
            assert_eq!(
                read_rgba8(rb, PITCH, x + 15, y + 1),
                [0, 0, 0, 255],
                "quadrant {q} outer scissor border must stay black"
            );
        }
        if env.supports_multi_viewport && env.supports_viewport_index {
            assert_eq!(
                read_rgba8(rb, PITCH, 4, 4),
                [255, 0, 255, 255],
                "vp array index 0 corner must be magenta"
            );
            assert_eq!(
                read_rgba8(rb, PITCH, 28, 28),
                [0, 255, 255, 255],
                "vp array index 1 corner must be cyan"
            );
        }
        eprintln!(
            "[entry458::raster] dynamic multi-viewport + scissor PASS (vp_array_idx={})",
            env.supports_multi_viewport && env.supports_viewport_index
        );
    }
}
